//! Zero-cost expression carriers ([`Int32Expr`], [`BigIntExpr`], [`I64PairExpr`]) and
//! pack/unpack/cast/float/byte conversion helpers for 64-bit scalar-pair lowering.

use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt, UnOp as JsUnOp};

use super::super::{ast_util, value, JsCx};
use super::helpers::{
    HELPER_BITS_TO_F64, HELPER_F2I, HELPER_F64_TO_BITS, HELPER_HI, HELPER_I64_F32, HELPER_U64_F32,
};

/// The `(lo, hi)` variable names for a named 64-bit SSA binding or temporary.
pub fn pair_names(base: &str) -> (String, String) {
    (format!("{base}$lo"), format!("{base}$hi"))
}

/// Zero-cost carrier for a JavaScript expression normalized to a signed 32-bit `Int32`
/// (`-2^31..=2^31 - 1`, equivalent to `expr | 0`).
///
/// Distinct from [`BigIntExpr`] and raw [`Expr`] so 32-bit `i64_pair` lanes cannot be silently
/// mixed with `BigInt` expressions or unnormalized doubles.
#[repr(transparent)]
#[derive(Clone, Debug, PartialEq)]
pub struct Int32Expr(Expr);

impl Int32Expr {
    /// Wraps an expression already known to evaluate to a normalized signed 32-bit `Int32`.
    #[inline]
    #[must_use]
    pub fn from_i32(expr: Expr) -> Self {
        Self(expr)
    }

    /// Normalizes an arbitrary numeric JS expression to signed `Int32` via `expr | 0`.
    #[inline]
    #[must_use]
    pub fn wrap(expr: Expr) -> Self {
        Self(jsast::i32_wrap(expr))
    }

    /// Builds a signed 32-bit integer numeric literal.
    #[inline]
    #[must_use]
    pub fn lit(val: i32) -> Self {
        Self(jsast::num(f64::from(val)))
    }

    /// Builds the constant `0` signed 32-bit lane.
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self::lit(0)
    }

    /// References a local/global variable known to hold a signed 32-bit `Int32`.
    #[inline]
    #[must_use]
    pub fn ident(name: impl Into<String>) -> Self {
        Self(jsast::id(name))
    }

    /// Coerces a boolean JS condition to a signed `Int32` `0 | 1` via branchless `cond | 0`
    /// (lowering to `cset` on ARM64 in V8 TurboFan instead of a branch diamond, while still
    /// producing a Smi `0`/`1` for downstream integer arithmetic).
    #[inline]
    #[must_use]
    pub fn from_bool(cond: Expr) -> Self {
        match cond {
            Expr::Bool(b) => Self::lit(if b { 1 } else { 0 }),
            other => Self(jsast::i32_wrap(other)),
        }
    }

    /// If this lane is a compile-time constant 32-bit integer, returns its signed `i32` bits.
    #[inline]
    #[must_use]
    pub fn const_val(&self) -> Option<i32> {
        const_i32(&self.0)
    }

    /// Whether this lane is the compile-time constant `0`.
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.const_val() == Some(0)
    }

    /// Whether this lane is safe to re-read multiple times without side effects or cost.
    #[inline]
    #[must_use]
    pub fn is_trivial(&self) -> bool {
        is_trivial(&self.0)
    }

    /// Reinterprets this signed 32-bit lane as an unsigned `u32` JS number (`expr >>> 0`).
    #[inline]
    #[must_use]
    pub fn into_u32_expr(self) -> Expr {
        jsast::u32_wrap(self.0)
    }

    /// Captures this lane into a `$tN` temporary in `stmts` unless already trivial.
    #[inline]
    #[must_use]
    pub fn materialize(self, cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>) -> Self {
        if self.is_trivial() {
            self
        } else {
            Self(materialize(cx, stmts, self.0))
        }
    }

    /// Borrows the underlying JS AST expression.
    #[inline]
    #[must_use]
    pub fn as_expr(&self) -> &Expr {
        &self.0
    }

    /// Unwraps the underlying JS AST expression.
    #[inline]
    #[must_use]
    pub fn into_expr(self) -> Expr {
        self.0
    }
}

/// Zero-cost carrier for a JavaScript expression holding a canonical `BigInt` value.
///
/// Distinct from [`Int32Expr`] and [`I64PairExpr`] so 64-bit `(lo, hi)` pairs and JS `BigInt`
/// expressions cannot be silently mixed across arithmetic, cast, and array-unpacking boundaries.
#[repr(transparent)]
#[derive(Clone, Debug, PartialEq)]
pub struct BigIntExpr(Expr);

impl BigIntExpr {
    /// Wraps an expression known to evaluate to a JavaScript `BigInt`.
    #[inline]
    #[must_use]
    pub fn from_bigint(expr: Expr) -> Self {
        Self(expr)
    }

    /// Whether this expression is safe to evaluate multiple times without side effects or cost.
    #[inline]
    #[must_use]
    pub fn is_trivial(&self) -> bool {
        is_trivial(&self.0)
    }

    /// Captures this `BigInt` expression into a `$tN` temporary unless already trivial.
    #[inline]
    #[must_use]
    pub fn materialize(self, cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>) -> Self {
        Self(materialize(cx, stmts, self.0))
    }

    /// Unpacks a trivial canonical `BigInt` expression into a signed-`Int32` [`I64PairExpr`].
    #[must_use]
    pub fn unpack_to_pair(self) -> I64PairExpr {
        let as_int_n = |arg: Expr| {
            jsast::call(
                jsast::member(jsast::id("BigInt"), "asIntN"),
                vec![jsast::num(32.0), arg],
            )
        };
        let lo = Int32Expr::wrap(jsast::to_number(as_int_n(self.0.clone())));
        let hi_shifted = jsast::binary(JsBinOp::Shr, self.0, jsast::bigint(32u32));
        let hi = Int32Expr::wrap(jsast::to_number(as_int_n(hi_shifted)));
        I64PairExpr::new(lo, hi)
    }

    /// Materializes `self` if non-trivial and unpacks it into a signed-`Int32` [`I64PairExpr`].
    #[must_use]
    pub fn materialize_and_unpack(self, cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>) -> I64PairExpr {
        self.materialize(cx, stmts).unpack_to_pair()
    }

    /// Unwraps the underlying JS AST expression.
    #[inline]
    #[must_use]
    pub fn into_expr(self) -> Expr {
        self.0
    }
}

/// Zero-cost carrier for a 64-bit integer lowered as two normalized signed-`Int32` lanes `(lo, hi)`.
///
/// Distinct from [`BigIntExpr`] so `(lo, hi)` arithmetic, bitwise, shift, comparison, div/rem,
/// array-element, and coercion helpers never confuse a 32-bit lane with a `BigInt` expression.
#[derive(Clone, Debug, PartialEq)]
pub struct I64PairExpr {
    pub lo: Int32Expr,
    pub hi: Int32Expr,
}

impl I64PairExpr {
    /// Constructs a 64-bit pair from its normalized low and high [`Int32Expr`] lanes.
    #[inline]
    #[must_use]
    pub fn new(lo: Int32Expr, hi: Int32Expr) -> Self {
        Self { lo, hi }
    }

    /// Wraps a raw `(lo, hi)` expression tuple known to hold normalized signed-`Int32` lanes.
    #[inline]
    #[must_use]
    pub fn from_pair((lo, hi): (Expr, Expr)) -> Self {
        Self {
            lo: Int32Expr::from_i32(lo),
            hi: Int32Expr::from_i32(hi),
        }
    }

    /// Splits a raw 64-bit bit pattern into normalized signed-`Int32` literal lanes.
    #[inline]
    #[must_use]
    pub fn literal(raw: u128) -> Self {
        let lo = (raw as u32) as i32;
        let hi = ((raw as u64) >> 32) as i32;
        Self::new(Int32Expr::lit(lo), Int32Expr::lit(hi))
    }

    /// Builds the constant `0` 64-bit pair `(0, 0)`.
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self::new(Int32Expr::zero(), Int32Expr::zero())
    }

    /// If both lanes are compile-time constants, returns the combined 64-bit bit pattern.
    #[inline]
    #[must_use]
    pub fn const_u64(&self) -> Option<u64> {
        let lo = self.lo.const_val()?;
        let hi = self.hi.const_val()?;
        Some(u64::from(lo as u32) | (u64::from(hi as u32) << 32))
    }

    /// Whether both lanes are the compile-time constant `0`.
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.lo.is_zero() && self.hi.is_zero()
    }

    /// Whether this pair is the compile-time constant `1` (`(1, 0)`).
    #[inline]
    #[must_use]
    pub fn is_one(&self) -> bool {
        self.lo.const_val() == Some(1) && self.hi.is_zero()
    }

    /// Materializes either lane that is non-trivial into a `$tN` temporary.
    #[inline]
    #[must_use]
    pub fn materialize(self, cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>) -> Self {
        Self::new(
            self.lo.materialize(cx, stmts),
            self.hi.materialize(cx, stmts),
        )
    }

    /// If this pair came directly from `unpack_bigint_exprs(X)` on a trivial `BigInt` expression
    /// `X` (i.e. `(Number(BigInt.asIntN(32, X)) [| 0], Number(BigInt.asIntN(32, X >> 32n)) [| 0])`),
    /// returns `Some(&X)` so comparisons and repacks can avoid redundant `BigInt.asIntN` splits.
    #[must_use]
    pub fn as_unpacked_bigint(&self) -> Option<&Expr> {
        let lo_src = match_number_bigint_as_int_n_32(self.lo.as_expr())?;
        let hi_arg = match_number_bigint_as_int_n_32(self.hi.as_expr())?;
        let Expr::Binary(JsBinOp::Shr, hi_src, shift) = hi_arg else {
            return None;
        };
        if !matches!(shift.as_ref(), Expr::BigInt(s) if s == "32") {
            return None;
        }
        (is_trivial(lo_src) && hi_src.as_ref() == lo_src).then_some(lo_src)
    }

    /// Packs normalized signed-`Int32` `(lo, hi)` into a canonical 64-bit [`BigIntExpr`].
    ///
    /// Uses `BigInt("32")` under `EcmaTarget::Es2018` via `jsast::bigint(32u32)` so both ES2018
    /// and latest JS syntax targets validate cleanly.
    #[must_use]
    pub fn into_bigint(self, signed: bool) -> BigIntExpr {
        if let Some(v) = self.const_u64() {
            return BigIntExpr::from_bigint(value::wide_int_literal(signed, 64, u128::from(v)));
        }
        if let Some(src) = self.as_unpacked_bigint() {
            return BigIntExpr::from_bigint(jsast::bigint_mask(signed, 64, src.clone()));
        }
        // When `hi === 0` (e.g. zero-extended `u32 -> u64` hash values), the 64-bit value lies
        // in `0..=0xFFFF_FFFF`, whose exact BigInt representation is `BigInt(lo >>> 0)` for both
        // signed and unsigned interpretations (bit 63 is 0), avoiding `BigInt(0) << 32n | ...`.
        if self.hi.is_zero() {
            return BigIntExpr::from_bigint(jsast::call(
                jsast::id("BigInt"),
                vec![self.lo.into_u32_expr()],
            ));
        }
        let hi_word = if signed {
            self.hi.into_expr()
        } else {
            self.hi.into_u32_expr()
        };
        let hi_big = jsast::call(jsast::id("BigInt"), vec![hi_word]);
        let shifted_hi = jsast::binary(JsBinOp::Shl, hi_big, jsast::bigint(32u32));
        if self.lo.is_zero() {
            return BigIntExpr::from_bigint(shifted_hi);
        }
        let lo_u32 = jsast::call(jsast::id("BigInt"), vec![self.lo.into_u32_expr()]);
        BigIntExpr::from_bigint(jsast::binary(JsBinOp::BitOr, shifted_hi, lo_u32))
    }

    /// Unpacks a trivial canonical [`BigIntExpr`] into a signed-`Int32` [`I64PairExpr`].
    #[inline]
    #[must_use]
    pub fn from_bigint_to_pair(src: BigIntExpr) -> Self {
        src.unpack_to_pair()
    }

    /// Unwraps into the raw `(lo, hi)` JS AST expression tuple.
    #[inline]
    #[must_use]
    pub fn into_pair(self) -> (Expr, Expr) {
        (self.lo.into_expr(), self.hi.into_expr())
    }
}

fn strip_i32_or0(expr: &Expr) -> &Expr {
    match expr {
        Expr::Binary(JsBinOp::BitOr, lhs, rhs) if const_i32(rhs) == Some(0) => lhs,
        other => other,
    }
}

fn match_number_bigint_as_int_n_32(expr: &Expr) -> Option<&Expr> {
    let Expr::Call(num_callee, num_args) = strip_i32_or0(expr) else {
        return None;
    };
    if !matches!(num_callee.as_ref(), Expr::Ident(n) if n == "Number") {
        return None;
    }
    let [jsast::ArgOrElem::Value(inner)] = num_args.as_slice() else {
        return None;
    };
    let Expr::Call(as_int_callee, as_int_args) = inner else {
        return None;
    };
    let Expr::Member(obj, prop) = as_int_callee.as_ref() else {
        return None;
    };
    if !matches!(obj.as_ref(), Expr::Ident(n) if n == "BigInt") || prop != "asIntN" {
        return None;
    }
    let [jsast::ArgOrElem::Value(width), jsast::ArgOrElem::Value(arg)] = as_int_args.as_slice()
    else {
        return None;
    };
    (const_i32(width) == Some(32)).then_some(arg)
}

/// Splits a raw 64-bit bit pattern into normalized signed `Int32` literals `(lo, hi)`.
pub fn literal_pair(raw: u128) -> (Expr, Expr) {
    I64PairExpr::literal(raw).into_pair()
}

/// If `expr` is an integer numeric literal in signed/unsigned 32-bit range, returns its `i32` bits.
pub fn const_i32(expr: &Expr) -> Option<i32> {
    if let Some(v) = ast_util::exact_int_lit(expr) {
        return i32::try_from(v)
            .ok()
            .or_else(|| u32::try_from(v).ok().map(|u| u as i32));
    }
    match expr {
        Expr::Unary(JsUnOp::Neg, inner) => const_i32(inner).map(i32::wrapping_neg),
        Expr::Unary(JsUnOp::BitNot, inner) => const_i32(inner).map(|v| !v),
        Expr::Binary(JsBinOp::BitOr, lhs, rhs) if const_i32(rhs) == Some(0) => const_i32(lhs),
        _ => None,
    }
}

/// Whether `expr` is safe to evaluate multiple times without side effects or cost.
pub fn is_trivial(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Ident(_) | Expr::Num(_) | Expr::Bool(_) | Expr::Undefined
    )
}

/// Captures `expr` into a `$tN` temporary in `stmts` unless it is already trivial.
pub fn materialize(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, expr: Expr) -> Expr {
    cx.bind_atom(expr, stmts)
}

/// Materializes `(lo, hi)` only when either lane is non-trivial.
pub fn materialize_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    pair: (Expr, Expr),
) -> (Expr, Expr) {
    I64PairExpr::from_pair(pair)
        .materialize(cx, stmts)
        .into_pair()
}

/// Packs normalized signed-`Int32` `(lo, hi)` into a canonical 64-bit JS `BigInt`.
///
/// Uses `BigInt("32")` under `EcmaTarget::Es2018` via `jsast::bigint(32u32)` so both ES2018 and
/// latest JS syntax targets validate cleanly.
pub fn pack_bigint(signed: bool, lo: Expr, hi: Expr) -> Expr {
    I64PairExpr::from_pair((lo, hi))
        .into_bigint(signed)
        .into_expr()
}

/// Extracts `(lo_expr, hi_expr)` from a canonical `BigInt` expression `src` (already trivial).
pub fn unpack_bigint_exprs(src: Expr) -> (Expr, Expr) {
    I64PairExpr::from_bigint_to_pair(BigIntExpr::from_bigint(src)).into_pair()
}

/// Emits statements unpacking a canonical `BigInt` expression `src` into `(dst_lo, dst_hi)`.
#[expect(
    dead_code,
    reason = "i64 pair unpacking helper retained for lowering tests and extensions"
)]
pub fn emit_unpack_bigint(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    dst_lo: &str,
    dst_hi: &str,
) {
    let pair = BigIntExpr::from_bigint(src).materialize_and_unpack(cx, stmts);
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(dst_lo),
        pair.lo.into_expr(),
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(dst_hi),
        pair.hi.into_expr(),
    ));
}

/// Assigns `pair` into `(dst_lo, dst_hi)` without clobbering either lane if the other lane's
/// expression reads it (for example in-place `x = x + y` or `x = x.rotate_left(k)`).
pub fn emit_assign_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    dst_lo: &str,
    dst_hi: &str,
    pair: I64PairExpr,
) {
    let lo = pair.lo.into_expr();
    let hi = pair.hi.into_expr();
    let hi_reads_dst_lo = ast_util::expr_mentions_ident(&hi, dst_lo);
    if !hi_reads_dst_lo {
        stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst_lo), lo));
        stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst_hi), hi));
        return;
    }
    if ast_util::expr_has_call(&lo) {
        let (bind_lo, tmp_lo) = cx.temp(lo);
        stmts.push(bind_lo);
        stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst_hi), hi));
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(dst_lo),
            tmp_lo,
        ));
        return;
    }
    if !ast_util::expr_mentions_ident(&lo, dst_hi) {
        stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst_hi), hi));
        stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst_lo), lo));
        return;
    }
    let (bind_hi, tmp_hi) = cx.temp(hi);
    stmts.push(bind_hi);
    stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst_lo), lo));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(dst_hi),
        tmp_hi,
    ));
}

/// Assigns `(lo, hi)` into `(dst_lo, dst_hi)` without clobbering either lane if the other lane's
/// expression reads it (for example in-place `x = x + y` or `x = x.rotate_left(k)`).
pub fn emit_assign_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    dst_lo: &str,
    dst_hi: &str,
    pair: (Expr, Expr),
) {
    emit_assign_pair_typed(cx, stmts, dst_lo, dst_hi, I64PairExpr::from_pair(pair));
}

/// Emits `expr` as a statement when it may have side effects (calls, assignments, raw JS).
pub(super) fn discard_effect(stmts: &mut Vec<Stmt>, expr: Expr) {
    if !jsast::is_droppable(&expr) {
        stmts.push(Stmt::ExprStmt(expr));
    }
}

pub(super) fn discard_i32_effect(stmts: &mut Vec<Stmt>, expr: Int32Expr) {
    discard_effect(stmts, expr.into_expr());
}

pub(super) fn discard_pair_effects(stmts: &mut Vec<Stmt>, pair: I64PairExpr) {
    discard_i32_effect(stmts, pair.lo);
    discard_i32_effect(stmts, pair.hi);
}

/// Returns `val` directly if `dropped` is droppable, otherwise `(dropped, val)`.
pub(super) fn keep_effect_i32(dropped: Expr, val: Int32Expr) -> Int32Expr {
    if jsast::is_droppable(&dropped) {
        val
    } else {
        Int32Expr::from_i32(jsast::seq(vec![dropped, val.into_expr()]))
    }
}

fn cast_to_i64_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    from_signed: bool,
    from_is_bool: bool,
    from_is_128: bool,
    val: Expr,
) -> I64PairExpr {
    if from_is_bool {
        return I64PairExpr::new(Int32Expr::from_bool(val), Int32Expr::zero());
    }
    if from_is_128 {
        return BigIntExpr::from_bigint(val).materialize_and_unpack(cx, stmts);
    }
    let lo = Int32Expr::wrap(val).materialize(cx, stmts);
    let hi = if from_signed {
        Int32Expr::from_i32(jsast::binary(
            JsBinOp::Shr,
            lo.as_expr().clone(),
            jsast::num(31.0),
        ))
    } else {
        Int32Expr::zero()
    };
    I64PairExpr::new(lo, hi)
}

/// Widens a small integer / `bool` / `char` / `BigInt` (`i128`/`u128`) into `(lo, hi)`.
pub fn cast_to_i64_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    from_signed: bool,
    from_bits: u32,
    from_is_bool: bool,
    from_is_128: bool,
    val: Expr,
) -> (Expr, Expr) {
    let _ = from_bits;
    cast_to_i64_pair_typed(cx, stmts, from_signed, from_is_bool, from_is_128, val).into_pair()
}

fn i64_pair_to_float_typed(signed: bool, float_bits: u32, pair: I64PairExpr) -> Expr {
    if float_bits == 32 {
        let helper = if signed {
            HELPER_I64_F32
        } else {
            HELPER_U64_F32
        };
        return jsast::call(
            jsast::id(helper),
            vec![pair.lo.into_expr(), pair.hi.into_expr()],
        );
    }
    let hi_num = if signed {
        pair.hi.into_expr()
    } else {
        pair.hi.into_u32_expr()
    };
    let hi_scaled = jsast::binary(JsBinOp::Mul, hi_num, jsast::num(4294967296.0));
    jsast::binary(JsBinOp::Add, hi_scaled, pair.lo.into_u32_expr())
}

/// Converts a 64-bit `(lo, hi)` pair into `f32` or `f64` with ZERO `BigInt` and without
/// `f64` intermediate double-rounding on `f32`.
pub fn i64_pair_to_float(signed: bool, float_bits: u32, pair: (Expr, Expr)) -> Expr {
    i64_pair_to_float_typed(signed, float_bits, I64PairExpr::from_pair(pair))
}

fn float_to_i64_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    val: Expr,
) -> I64PairExpr {
    let call = jsast::call(jsast::id(HELPER_F2I), vec![val, jsast::boolean(signed)]);
    let (bind, lo) = cx.temp(call);
    stmts.push(bind);
    I64PairExpr::new(Int32Expr::from_i32(lo), Int32Expr::ident(HELPER_HI))
}

/// Converts an `f32`/`f64` expression into `(lo, hi)` using Rust saturating float-to-int rules.
pub fn float_to_i64_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    val: Expr,
) -> (Expr, Expr) {
    float_to_i64_pair_typed(cx, stmts, signed, val).into_pair()
}

fn is_known_u8_byte(cx: Option<&JsCx<'_>>, temp_aliases: &[(&str, &Expr)], e: &Expr) -> bool {
    match e {
        Expr::Binary(JsBinOp::BitAnd, l, r) => {
            const_i32(r).is_some_and(|m| (0..=255).contains(&m))
                || const_i32(l).is_some_and(|m| (0..=255).contains(&m))
        }
        Expr::Binary(JsBinOp::UShr, _, r) => const_i32(r).is_some_and(|s| (24..=31).contains(&s)),
        Expr::Ident(name) => {
            let Some(cx) = cx else {
                return false;
            };
            cx.unique_ssa_ident_value(name)
                .and_then(|v| cx.ty_of(v).ok())
                .is_some_and(|ty| {
                    !cx.table.crosses_transparent_union(ty)
                        && super::super::value::is_u8(cx.table, ty)
                })
        }
        Expr::Index(base, _) => {
            let Some(cx) = cx else {
                return false;
            };
            let resolved_base = match base.as_ref() {
                Expr::Ident(name) => temp_aliases
                    .iter()
                    .rev()
                    .find(|(k, _)| *k == name.as_str())
                    .map_or(base.as_ref(), |(_, rhs)| *rhs),
                other => other,
            };
            match resolved_base {
                Expr::Ident(id) => cx
                    .unique_ssa_ident_value(id)
                    .and_then(|v| cx.ty_of(v).ok())
                    .is_some_and(|ty| {
                        !cx.table.crosses_transparent_union(ty)
                            && matches!(
                                super::super::value::kind(cx.table, cx.table.peeled(ty)),
                                Some(mires_object::jir::types::TypeKind::Array { element, .. })
                                    if !cx.table.crosses_transparent_union(*element)
                                        && super::super::value::is_u8(cx.table, *element)
                            )
                    }),
                Expr::Member(obj, prop) if prop == mires_jsast::ptr::BUF => {
                    let Expr::Ident(id) = obj.as_ref() else {
                        return false;
                    };
                    if cx.byte_views.raw_byte_derefs() {
                        return false;
                    }
                    cx.unique_ssa_ident_value(id)
                        .and_then(|v| cx.ty_of(v).ok())
                        .is_some_and(|ty| {
                            !super::super::value::is_raw(cx.table, ty)
                                && !cx.table.crosses_transparent_union(ty)
                                && super::super::value::pointee_of(cx.table, ty).is_some_and(|pt| {
                                    !cx.table.crosses_transparent_union(pt)
                                        && match super::super::value::kind(
                                            cx.table,
                                            cx.table.peeled(pt),
                                        ) {
                                            Some(
                                                mires_object::jir::types::TypeKind::Slice(el)
                                                | mires_object::jir::types::TypeKind::Array {
                                                    element: el,
                                                    ..
                                                },
                                            ) => {
                                                !cx.table.crosses_transparent_union(*el)
                                                    && super::super::value::is_u8(cx.table, *el)
                                            }
                                            _ => false,
                                        }
                                })
                        })
                }
                _ => false,
            }
        }
        _ => false,
    }
}

fn pack_8_bytes_typed_with(
    cx: Option<&JsCx<'_>>,
    temp_aliases: &[(&str, &Expr)],
    known_u8: bool,
    bytes: [Expr; 8],
) -> I64PairExpr {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = bytes;
    let mask_u8 = |e: Expr| -> Expr {
        if let Some(c) = const_i32(&e) {
            jsast::num(f64::from(c & 255))
        } else if known_u8 || is_known_u8_byte(cx, temp_aliases, &e) {
            e
        } else {
            jsast::binary(JsBinOp::BitAnd, e, jsast::num(255.0))
        }
    };
    let combine4 = |x0: Expr, x1: Expr, x2: Expr, x3: Expr| -> Int32Expr {
        let x0 = mask_u8(x0);
        let x1 = mask_u8(x1);
        let x2 = mask_u8(x2);
        let s1 = jsast::binary(JsBinOp::Shl, x1, jsast::num(8.0));
        let s2 = jsast::binary(JsBinOp::Shl, x2, jsast::num(16.0));
        let s3 = jsast::binary(JsBinOp::Shl, x3, jsast::num(24.0));
        let lo2 = jsast::binary(JsBinOp::BitOr, x0, s1);
        let hi2 = jsast::binary(JsBinOp::BitOr, s2, s3);
        Int32Expr::from_i32(jsast::binary(JsBinOp::BitOr, lo2, hi2))
    };
    I64PairExpr::new(combine4(b0, b1, b2, b3), combine4(b4, b5, b6, b7))
}

fn order_8_bytes(bytes: [Expr; 8], big_endian: bool) -> [Expr; 8] {
    if big_endian {
        let [b0, b1, b2, b3, b4, b5, b6, b7] = bytes;
        [b7, b6, b5, b4, b3, b2, b1, b0]
    } else {
        bytes
    }
}

/// Packs 8 byte expressions `[b0..b7]` (little- or big-endian) directly into signed `Int32`
/// `(lo, hi)`, eliding `& 255` masks when `known_u8` proves every byte is already in `0..=255`.
pub fn pack_8_bytes_with(bytes: [Expr; 8], known_u8: bool, big_endian: bool) -> (Expr, Expr) {
    pack_8_bytes_typed_with(None, &[], known_u8, order_8_bytes(bytes, big_endian)).into_pair()
}

/// Packs 8 byte (`u8`) expressions `[b0..b7]` (little endian) directly into signed `Int32` `(lo, hi)`.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "convenience wrapper preserved for i64_pair unit tests"
    )
)]
pub fn pack_8_bytes(bytes: [Expr; 8]) -> (Expr, Expr) {
    pack_8_bytes_with(bytes, false, false)
}

/// Converts a `[u8; 8]` array expression into `(lo, hi)` with ZERO `BigInt` or `.slice()`.
/// Peels `Expr::Seq(prefix, [b0..b7])` and bare `[b0..b7]` literals directly so inline window reads
/// (`try_inline_read_array`) pack straight from the backing buffer with zero array allocation.
pub fn bytes_expr_to_i64_pair_with(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    arr: Expr,
    known_u8: bool,
    big_endian: bool,
) -> (Expr, Expr) {
    let can_peel_array = |elems: &[jsast::ArgOrElem]| -> bool {
        elems.len() == 8
            && elems.iter().all(|e| {
                e.as_value()
                    .is_some_and(super::super::ast_util::is_side_effect_free_expr)
            })
    };
    match arr {
        Expr::Array(elems) if can_peel_array(&elems) => {
            let bytes: [Expr; 8] = elems
                .into_iter()
                .map(|e| e.into_value().expect("verified non-spread"))
                .collect::<Vec<_>>()
                .try_into()
                .expect("verified 8 elements");
            pack_8_bytes_typed_with(Some(cx), &[], known_u8, order_8_bytes(bytes, big_endian))
                .into_pair()
        }
        Expr::Seq(mut items)
            if items.last().is_some_and(
                |tail| matches!(tail, Expr::Array(elems) if can_peel_array(elems)),
            ) =>
        {
            let Some(Expr::Array(elems)) = items.pop() else {
                unreachable!()
            };
            let temp_aliases: Vec<(&str, &Expr)> = items
                .iter()
                .filter_map(|item| match item {
                    Expr::Assign(jsast::AssignTarget::Ident(name), rhs) => {
                        Some((name.as_str(), rhs.as_ref()))
                    }
                    _ => None,
                })
                .collect();
            let bytes: [Expr; 8] = elems
                .into_iter()
                .map(|e| e.into_value().expect("verified non-spread"))
                .collect::<Vec<_>>()
                .try_into()
                .expect("verified 8 elements");
            let pair = pack_8_bytes_typed_with(
                Some(cx),
                &temp_aliases,
                known_u8,
                order_8_bytes(bytes, big_endian),
            )
            .into_pair();
            for pre in items {
                stmts.push(jsast::expr_stmt(pre));
            }
            pair
        }
        other => {
            let arr = materialize(cx, stmts, other);
            let idx = |i: usize| jsast::index(arr.clone(), jsast::num(i as f64));
            let bytes = order_8_bytes(
                [
                    idx(0),
                    idx(1),
                    idx(2),
                    idx(3),
                    idx(4),
                    idx(5),
                    idx(6),
                    idx(7),
                ],
                big_endian,
            );
            pack_8_bytes_typed_with(Some(cx), &[], known_u8, bytes).into_pair()
        }
    }
}

/// Converts a `[u8; 8]` array expression (little endian) into `(lo, hi)` with ZERO `BigInt`.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "convenience wrapper preserved for i64_pair unit tests"
    )
)]
pub fn bytes_expr_to_i64_pair(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, arr: Expr) -> (Expr, Expr) {
    bytes_expr_to_i64_pair_with(cx, stmts, arr, false, false)
}

/// Converts a `[u8; 8]` array expression (big endian) into `(lo, hi)` with ZERO `BigInt`.
pub fn bytes_expr_to_i64_pair_be(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    arr: Expr,
    known_u8: bool,
) -> (Expr, Expr) {
    bytes_expr_to_i64_pair_with(cx, stmts, arr, known_u8, true)
}

fn i64_pair_to_bytes_expr_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    pair: I64PairExpr,
    big_endian: bool,
) -> Expr {
    let pair = pair.materialize(cx, stmts);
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
    if big_endian {
        jsast::array(vec![
            extract(&pair.hi, 3),
            extract(&pair.hi, 2),
            extract(&pair.hi, 1),
            extract(&pair.hi, 0),
            extract(&pair.lo, 3),
            extract(&pair.lo, 2),
            extract(&pair.lo, 1),
            extract(&pair.lo, 0),
        ])
    } else {
        jsast::array(vec![
            extract(&pair.lo, 0),
            extract(&pair.lo, 1),
            extract(&pair.lo, 2),
            extract(&pair.lo, 3),
            extract(&pair.hi, 0),
            extract(&pair.hi, 1),
            extract(&pair.hi, 2),
            extract(&pair.hi, 3),
        ])
    }
}

/// Converts a 64-bit `(lo, hi)` pair into a little-endian `[u8; 8]` array literal with ZERO `BigInt`.
pub fn i64_pair_to_bytes_expr(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    pair: (Expr, Expr),
) -> Expr {
    i64_pair_to_bytes_expr_typed(cx, stmts, I64PairExpr::from_pair(pair), false)
}

/// Converts a 64-bit `(lo, hi)` pair into a big-endian `[u8; 8]` array literal with ZERO `BigInt`.
pub fn i64_pair_to_bytes_expr_be(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    pair: (Expr, Expr),
) -> Expr {
    i64_pair_to_bytes_expr_typed(cx, stmts, I64PairExpr::from_pair(pair), true)
}

fn f64_to_bits_pair_typed(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, val: Expr) -> I64PairExpr {
    let call = jsast::call(jsast::id(HELPER_F64_TO_BITS), vec![val]);
    let (bind, lo) = cx.temp(call);
    stmts.push(bind);
    I64PairExpr::new(Int32Expr::from_i32(lo), Int32Expr::ident(HELPER_HI))
}

/// Bit-casts an `f64` expression to `(lo, hi)` via reusable 8-byte buffer views.
pub fn f64_to_bits_pair(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, val: Expr) -> (Expr, Expr) {
    f64_to_bits_pair_typed(cx, stmts, val).into_pair()
}

fn bits_pair_to_f64_typed(pair: I64PairExpr) -> Expr {
    jsast::call(
        jsast::id(HELPER_BITS_TO_F64),
        vec![pair.lo.into_expr(), pair.hi.into_expr()],
    )
}

/// Bit-casts a 64-bit `(lo, hi)` pair back to `f64`.
pub fn bits_pair_to_f64(pair: (Expr, Expr)) -> Expr {
    bits_pair_to_f64_typed(I64PairExpr::from_pair(pair))
}
