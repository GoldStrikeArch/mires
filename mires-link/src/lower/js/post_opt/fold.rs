//! Expression & constant folding, algebraic simplification, bit-op / ternary / boolean
//! simplification, and constant switch folding.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{
    self, ArgOrElem, ArrowBody, AssignTarget, BinOp, CompoundOp, Expr, Stmt, UnOp, Visit, VisitMut,
};
use mires_jsast::ptr;
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::{
    exact_f64_lit, exact_i32, exact_int_lit, exact_u32, expr_has_side_effect, expr_mentions_ident,
    expr_reads_ident, has_unlabeled_switch_break, is_one_num, is_pos_zero, is_pure_math_callee,
    math_member, negate_bool_expr, num_expr_i32, rt_shim_member, to_i32_bits,
    visit_local_writes_stmts, TypedArrayKind,
};

/// Compact dense bitset over function-local variable IDs (`0..N`): inline `[u64; 2]` for up to
/// 128 locals (zero heap allocations on clone/set-ops for the vast majority of functions), with
/// automatic `Vec<u64>` fallback for larger functions.
#[derive(Clone, Debug, Eq, PartialEq)]
enum SmallBitSet {
    Inline([u64; 2]),
    Heap(Vec<u64>),
}

impl SmallBitSet {
    #[inline]
    fn new(len: usize) -> Self {
        if len <= 128 {
            Self::Inline([0, 0])
        } else {
            Self::Heap(vec![0; len.div_ceil(64)])
        }
    }

    #[inline]
    const fn empty_inline() -> Self {
        Self::Inline([0, 0])
    }

    #[inline]
    fn words(&self) -> &[u64] {
        match self {
            Self::Inline(w) => w,
            Self::Heap(v) => v,
        }
    }

    #[inline]
    fn words_mut(&mut self) -> &mut [u64] {
        match self {
            Self::Inline(w) => w,
            Self::Heap(v) => v,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.words().iter().all(|&w| w == 0)
    }

    #[inline]
    fn contains(&self, id: u32) -> bool {
        let idx = (id as usize) >> 6;
        let bit = 1u64 << (id & 63);
        self.words().get(idx).is_some_and(|&w| (w & bit) != 0)
    }

    #[inline]
    fn insert(&mut self, id: u32) {
        let idx = (id as usize) >> 6;
        let bit = 1u64 << (id & 63);
        if let Some(w) = self.words_mut().get_mut(idx) {
            *w |= bit;
        }
    }

    #[inline]
    fn remove(&mut self, id: u32) {
        let idx = (id as usize) >> 6;
        let bit = 1u64 << (id & 63);
        if let Some(w) = self.words_mut().get_mut(idx) {
            *w &= !bit;
        }
    }

    #[inline]
    fn or_assign(&mut self, other: &Self) {
        for (a, &b) in self.words_mut().iter_mut().zip(other.words()) {
            *a |= b;
        }
    }

    #[inline]
    fn and_assign(&mut self, other: &Self) {
        for (a, &b) in self.words_mut().iter_mut().zip(other.words()) {
            *a &= b;
        }
    }

    #[inline]
    fn and_not_assign(&mut self, other: &Self) {
        for (a, &b) in self.words_mut().iter_mut().zip(other.words()) {
            *a &= !b;
        }
    }

    /// Returns `true` iff `self` has at least one bit set that is NOT set in `base`.
    #[inline]
    fn has_extra_beyond(&self, base: &Self) -> bool {
        self.words()
            .iter()
            .zip(base.words())
            .any(|(&w, &b)| (w & !b) != 0)
    }

    /// Returns `true` iff `self` has at least one bit set that is in neither `base` nor `excluded`.
    #[inline]
    fn has_any_unchecked(&self, base: &Self, excluded: &Self) -> bool {
        self.words()
            .iter()
            .zip(base.words())
            .zip(excluded.words())
            .any(|((&w, &b), &e)| (w & !b & !e) != 0)
    }

    /// Sets every bit in `self` whose index is `< len` and NOT set in `written`.
    #[inline]
    fn or_complement_of(&mut self, written: &Self, len: usize) {
        let full_words = len >> 6;
        let rem = len & 63;
        let dst = self.words_mut();
        let src = written.words();
        for i in 0..full_words {
            dst[i] |= !src[i];
        }
        if rem > 0 {
            let mask = (1u64 << rem) - 1;
            dst[full_words] |= (!src[full_words]) & mask;
        }
    }
}

/// Dense `u32` interner borrowing `&str` keys from a function's `local_names: &HashSet<String>`.
struct LocalIdMap<'a> {
    by_name: HashMap<&'a str, u32>,
    len: usize,
}

impl<'a> LocalIdMap<'a> {
    fn new(local_names: &'a HashSet<String>) -> Self {
        if local_names.is_empty() {
            return Self::empty();
        }
        let mut by_name = HashMap::with_capacity(local_names.len());
        for (idx, name) in local_names.iter().enumerate() {
            let Ok(id) = u32::try_from(idx) else {
                break;
            };
            by_name.insert(name.as_str(), id);
        }
        let len = by_name.len();
        Self { by_name, len }
    }

    fn empty() -> Self {
        Self {
            by_name: HashMap::new(),
            len: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn get(&self, name: &str) -> Option<u32> {
        self.by_name.get(name).copied()
    }

    #[inline]
    fn view<'b>(&'b self, bits: &'b SmallBitSet) -> LocalSetRef<'b> {
        if self.len == 0 || bits.is_empty() {
            LocalSetRef::EMPTY
        } else {
            LocalSetRef {
                ids: Some(self),
                bits: Some(bits),
            }
        }
    }
}

#[derive(Clone, Copy)]
struct LocalSetRef<'a> {
    ids: Option<&'a LocalIdMap<'a>>,
    bits: Option<&'a SmallBitSet>,
}

impl LocalSetRef<'_> {
    const EMPTY: Self = Self {
        ids: None,
        bits: None,
    };

    #[inline]
    fn is_empty(self) -> bool {
        self.bits.is_none()
    }

    #[inline]
    fn contains(self, name: &str) -> bool {
        let (Some(ids), Some(bits)) = (self.ids, self.bits) else {
            return false;
        };
        ids.get(name).is_some_and(|id| bits.contains(id))
    }
}

#[derive(Clone, Copy, Debug)]
enum SimpleLitRef<'a> {
    Num(f64),
    Str(&'a str),
    Bool(bool),
    Null,
    Undefined,
}

impl<'a> SimpleLitRef<'a> {
    fn from_expr(expr: &'a Expr) -> Option<Self> {
        match expr {
            Expr::Num(n) if n.is_finite() => Some(Self::Num(*n)),
            Expr::Unary(UnOp::Neg, inner) => match inner.as_ref() {
                Expr::Num(n) if n.is_finite() => Some(Self::Num(-*n)),
                _ => None,
            },
            Expr::Str(s) if s.len() <= 32 => Some(Self::Str(s.as_str())),
            Expr::Bool(b) => Some(Self::Bool(*b)),
            Expr::Null => Some(Self::Null),
            Expr::Undefined => Some(Self::Undefined),
            _ => None,
        }
    }

    fn strict_eq(self, other: Self) -> bool {
        match (self, other) {
            (Self::Num(a), Self::Num(b)) => a == b,
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Null, Self::Null) => true,
            (Self::Undefined, Self::Undefined) => true,
            _ => false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum SimpleLit {
    Num(f64),
    Str(String),
    Bool(bool),
    Null,
    Undefined,
}

impl SimpleLit {
    pub(super) fn from_expr(expr: &Expr) -> Option<Self> {
        match expr {
            Expr::Num(n) if n.is_finite() => Some(Self::Num(*n)),
            Expr::Unary(UnOp::Neg, inner) => match inner.as_ref() {
                Expr::Num(n) if n.is_finite() => Some(Self::Num(-*n)),
                _ => None,
            },
            Expr::Str(s) if s.len() <= 32 => Some(Self::Str(s.clone())),
            Expr::Bool(b) => Some(Self::Bool(*b)),
            Expr::Null => Some(Self::Null),
            Expr::Undefined => Some(Self::Undefined),
            _ => None,
        }
    }

    pub(super) fn to_expr(&self) -> Expr {
        match self {
            Self::Num(n) => {
                if *n < 0.0 {
                    Expr::Unary(UnOp::Neg, Box::new(Expr::Num(-*n)))
                } else {
                    Expr::Num(*n)
                }
            }
            Self::Str(s) => Expr::Str(s.clone()),
            Self::Bool(b) => Expr::Bool(*b),
            Self::Null => Expr::Null,
            Self::Undefined => Expr::Undefined,
        }
    }
}

fn is_bool_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Bool(_) | Expr::Unary(UnOp::Not, _) => true,
        Expr::Binary(op, l, r) => match op {
            BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge
            | BinOp::Instanceof
            | BinOp::StrictEq
            | BinOp::StrictNe
            | BinOp::Eq
            | BinOp::Ne => true,
            BinOp::And | BinOp::Or => is_bool_expr(l) && is_bool_expr(r),
            _ => false,
        },
        Expr::Cond(_, t, e) => is_bool_expr(t) && is_bool_expr(e),
        _ => false,
    }
}

/// Matches `Number(BigInt.asIntN(bits, x))` (`signed = true`) or
/// `Number(BigInt.asUintN(bits, x))` (`signed = false`) with an exact `bits` in `1..=64`.
fn number_bigint_as_n(expr: &Expr) -> Option<(bool, u32)> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    if !matches!(callee.as_ref(), Expr::Ident(id) if id == "Number") {
        return None;
    }
    let [ArgOrElem::Value(inner)] = args.as_slice() else {
        return None;
    };
    let Expr::Call(inner_callee, inner_args) = inner else {
        return None;
    };
    let [ArgOrElem::Value(bits_arg), ArgOrElem::Value(_)] = inner_args.as_slice() else {
        return None;
    };
    let Expr::Member(obj, prop) = inner_callee.as_ref() else {
        return None;
    };
    if !matches!(obj.as_ref(), Expr::Ident(id) if id == "BigInt") {
        return None;
    }
    let signed = match prop.as_str() {
        "asIntN" => true,
        "asUintN" => false,
        _ => return None,
    };
    let bits = exact_u32(bits_arg)?;
    (1..=64).contains(&bits).then_some((signed, bits))
}

/// Extracts an exact constant `i128` value from a BigInt literal (`64n`, `-1n`) or
/// `BigInt(<int_lit | numeric_str | bigint_lit>)` call.
fn exact_bigint_lit(expr: &Expr) -> Option<i128> {
    match expr {
        Expr::BigInt(digits) => digits.parse::<i128>().ok(),
        Expr::Unary(UnOp::Neg, inner) => match inner.as_ref() {
            Expr::BigInt(digits) => digits.parse::<i128>().ok().and_then(i128::checked_neg),
            _ => None,
        },
        Expr::Call(callee, args) if matches!(callee.as_ref(), Expr::Ident(id) if id == "BigInt") => {
            let [ArgOrElem::Value(arg)] = args.as_slice() else {
                return None;
            };
            match arg {
                Expr::BigInt(digits) => digits.parse::<i128>().ok(),
                Expr::Str(digits) => digits.parse::<i128>().ok(),
                other => exact_int_lit(other).map(i128::from),
            }
        }
        _ => None,
    }
}

/// Returns `true` iff `expr` is proven to evaluate to a JS `Number` (never `BigInt`, `String`,
/// `Object`, or `undefined`), so unary/binary bitwise ops on it cannot evaluate to `BigInt`.
fn is_proven_number_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_) | Expr::Unary(UnOp::Pos, _) | Expr::Binary(BinOp::UShr, _, _) => true,
        Expr::Unary(UnOp::Neg | UnOp::BitNot, inner) => is_proven_number_expr(inner),
        Expr::Binary(
            BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Rem,
            l,
            r,
        ) => is_proven_number_expr(l) || is_proven_number_expr(r),
        Expr::Binary(BinOp::Add, l, r) => is_proven_number_expr(l) && is_proven_number_expr(r),
        Expr::Cond(_, t, e) => is_proven_number_expr(t) && is_proven_number_expr(e),
        Expr::Call(callee, args) => {
            math_member(callee).is_some()
                || number_bigint_as_n(expr).is_some()
                || matches!(callee.as_ref(), Expr::Ident(name) if name == "Number")
                || (matches!(args.as_slice(), [ArgOrElem::Value(_)])
                    && matches!(callee.as_ref(), Expr::Member(_, m) if m == "charCodeAt"))
        }
        _ => false,
    }
}

pub(in super::super) fn is_already_i32_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Num(n) => {
            n.is_finite()
                && n.fract() == 0.0
                && !(*n == 0.0 && n.is_sign_negative())
                && (-2147483648.0..=2147483647.0).contains(n)
        }
        Expr::Unary(UnOp::Neg, inner) => match inner.as_ref() {
            Expr::Num(n) => {
                let v = -*n;
                v.is_finite()
                    && v.fract() == 0.0
                    && *n != 0.0
                    && (-2147483648.0..=2147483647.0).contains(&v)
            }
            _ => false,
        },
        Expr::Unary(UnOp::BitNot, inner) => is_proven_number_expr(inner),
        Expr::Binary(
            BinOp::BitOr | BinOp::BitAnd | BinOp::BitXor | BinOp::Shl | BinOp::Shr,
            l,
            r,
        ) => is_proven_number_expr(l) || is_proven_number_expr(r),
        Expr::Binary(BinOp::UShr, _, r) => exact_u32(r).is_some_and(|k| (k & 31) >= 1),
        Expr::Cond(_, t, e) => is_already_i32_expr(t) && is_already_i32_expr(e),
        Expr::Call(callee, args) => {
            matches!(
                (math_member(callee), args.as_slice()),
                (Some("imul"), [ArgOrElem::Value(_), ArgOrElem::Value(_)])
                    | (Some("clz32"), [ArgOrElem::Value(_)])
            ) || number_bigint_as_n(expr).is_some_and(|(signed, bits)| {
                (signed && (1..=32).contains(&bits)) || (!signed && (1..=31).contains(&bits))
            })
        }
        _ => false,
    }
}

/// Returns `true` iff `expr` is provably an exact integer in `[0, 0x7fff_ffff]` (never `-0.0`,
/// `NaN`, or negative), where signed `Int32` and unsigned `Uint32` are identical.
pub(in super::super) fn is_proven_nonneg_i31(expr: &Expr) -> bool {
    match expr {
        Expr::Num(n) => {
            n.is_finite()
                && n.fract() == 0.0
                && !(*n == 0.0 && n.is_sign_negative())
                && *n >= 0.0
                && *n <= 2147483647.0
        }
        Expr::Binary(BinOp::BitAnd, l, r) => is_proven_nonneg_i31(l) || is_proven_nonneg_i31(r),
        Expr::Binary(BinOp::UShr, _, r) => exact_u32(r).is_some_and(|k| (k & 31) >= 1),
        Expr::Binary(BinOp::BitOr | BinOp::BitXor, l, r) => {
            is_proven_nonneg_i31(l) && is_proven_nonneg_i31(r)
        }
        Expr::Cond(_, t, e) => is_proven_nonneg_i31(t) && is_proven_nonneg_i31(e),
        Expr::Call(callee, args) => {
            (matches!(args.as_slice(), [ArgOrElem::Value(_)])
                && math_member(callee) == Some("clz32"))
                || number_bigint_as_n(expr)
                    .is_some_and(|(signed, bits)| !signed && (1..=31).contains(&bits))
        }
        _ => false,
    }
}

fn is_proven_u32_int(expr: &Expr) -> bool {
    is_proven_nonneg_i31(expr)
        || exact_u32(expr).is_some()
        || matches!(expr, Expr::Binary(BinOp::UShr, _, _))
        || number_bigint_as_n(expr)
            .is_some_and(|(signed, bits)| !signed && (1..=32).contains(&bits))
}

/// Returns `true` iff `expr` is guaranteed to evaluate to an exact integer (never a string, bool,
/// `-0.0`, or object), so `0 + expr` and `expr + 0` are strictly equal to `expr`.
pub(super) fn is_guaranteed_int_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Num(n) => {
            n.is_finite()
                && n.fract() == 0.0
                && !(*n == 0.0 && n.is_sign_negative())
                && *n >= -2147483648.0
                && *n <= 4294967295.0
        }
        Expr::Unary(UnOp::BitNot, inner) => is_proven_number_expr(inner),
        Expr::Binary(
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr,
            l,
            r,
        ) => is_proven_number_expr(l) || is_proven_number_expr(r),
        Expr::Binary(BinOp::UShr, _, _) => true,
        Expr::Binary(BinOp::Add | BinOp::Sub, l, r) => {
            (is_already_i32_expr(l) || matches!(l.as_ref(), Expr::Binary(BinOp::UShr, _, _)))
                && (is_already_i32_expr(r) || matches!(r.as_ref(), Expr::Binary(BinOp::UShr, _, _)))
        }
        Expr::Call(callee, args) => {
            matches!(
                (math_member(callee), args.as_slice()),
                (Some("imul"), [ArgOrElem::Value(_), ArgOrElem::Value(_)])
                    | (Some("clz32"), [ArgOrElem::Value(_)])
            ) || number_bigint_as_n(expr).is_some_and(|(_, bits)| (1..=32).contains(&bits))
        }
        Expr::Cond(_, t, e) => is_guaranteed_int_expr(t) && is_guaranteed_int_expr(e),
        _ => false,
    }
}

fn is_proven_number_expr_with(expr: &Expr, int_locals: LocalSetRef<'_>) -> bool {
    if is_proven_number_expr(expr) {
        return true;
    }
    if int_locals.is_empty() {
        return false;
    }
    match expr {
        Expr::Ident(id) => int_locals.contains(id),
        Expr::Unary(UnOp::Neg | UnOp::BitNot, inner) => {
            is_proven_number_expr_with(inner, int_locals)
        }
        Expr::Binary(
            BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Rem,
            l,
            r,
        ) => is_proven_number_expr_with(l, int_locals) || is_proven_number_expr_with(r, int_locals),
        Expr::Binary(BinOp::Add, l, r) => {
            is_proven_number_expr_with(l, int_locals) && is_proven_number_expr_with(r, int_locals)
        }
        Expr::Cond(_, t, e) => {
            is_proven_number_expr_with(t, int_locals) && is_proven_number_expr_with(e, int_locals)
        }
        _ => false,
    }
}

/// Returns `true` iff `expr` is guaranteed to evaluate to an exact integer (or a proven non-`-0.0`
/// numeric local / arithmetic over proven non-`-0.0` numbers, never a string, bool, `-0.0`,
/// BigInt, or object), so `0 + expr`, `expr + 0`, and `expr - 0` are `Object.is`-identical to
/// `expr`.
fn is_guaranteed_int_expr_with(expr: &Expr, int_locals: LocalSetRef<'_>) -> bool {
    if is_guaranteed_int_expr(expr) {
        return true;
    }
    if int_locals.is_empty() {
        return false;
    }
    match expr {
        Expr::Ident(id) => int_locals.contains(id),
        Expr::Unary(UnOp::BitNot, inner) => is_proven_number_expr_with(inner, int_locals),
        Expr::Binary(
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr,
            l,
            r,
        ) => is_proven_number_expr_with(l, int_locals) || is_proven_number_expr_with(r, int_locals),
        Expr::Binary(BinOp::Add | BinOp::Sub, l, r) => {
            is_guaranteed_int_expr_with(l, int_locals) && is_guaranteed_int_expr_with(r, int_locals)
        }
        Expr::Cond(_, t, e) => {
            is_guaranteed_int_expr_with(t, int_locals) && is_guaranteed_int_expr_with(e, int_locals)
        }
        _ => false,
    }
}

/// Returns `true` iff `expr` inside `arr[0 + expr]` / `arr[expr + 0]` (or `(0 + expr) >>> 0` /
/// `(0 + expr) | 0`) is proven to be a non-`-0.0` JS `Number` expression (rejecting arbitrary
/// `Ident`/`Member`/string/BigInt/bool/object expressions where `0 + expr` coerces differently).
fn is_numeric_index_subexpr_with(expr: &Expr, int_locals: LocalSetRef<'_>) -> bool {
    if is_guaranteed_int_expr_with(expr, int_locals) {
        return true;
    }
    match expr {
        Expr::Num(n) => n.is_finite() && !(*n == 0.0 && n.is_sign_negative()),
        Expr::Unary(UnOp::Neg, inner) => is_numeric_index_subexpr_with(inner, int_locals),
        Expr::Binary(BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem, l, r) => {
            is_numeric_index_subexpr_with(l, int_locals)
                && is_numeric_index_subexpr_with(r, int_locals)
        }
        Expr::Cond(_, t, e) => {
            is_numeric_index_subexpr_with(t, int_locals)
                && is_numeric_index_subexpr_with(e, int_locals)
        }
        Expr::Call(callee, args) => {
            math_member(callee).is_some()
                || (matches!(args.as_slice(), [ArgOrElem::Value(_)])
                    && matches!(callee.as_ref(), Expr::Member(_, m) if m == "charCodeAt"))
        }
        _ => false,
    }
}

/// Returns `true` iff `expr` is a pure, side-effect-free, repeatable operand safe to evaluate once
/// instead of twice in strict-equality folding (`if (E1 === E2) { p = true } else { p = E1 === E2 }`).
pub(super) fn is_pure_repeatable_eq_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_)
        | Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined => true,
        Expr::Member(obj, _) | Expr::Unary(_, obj) => is_pure_repeatable_eq_expr(obj),
        Expr::Index(obj, idx) | Expr::Binary(_, obj, idx) => {
            is_pure_repeatable_eq_expr(obj) && is_pure_repeatable_eq_expr(idx)
        }
        Expr::Call(..)
        | Expr::New(..)
        | Expr::Assign(..)
        | Expr::CompoundAssign(..)
        | Expr::Cond(..)
        | Expr::Object(..)
        | Expr::Array(..)
        | Expr::Seq(..)
        | Expr::Arrow(..)
        | Expr::Raw(_) => false,
    }
}

pub(super) fn is_pure_index_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) | Expr::Num(_) => true,
        Expr::Unary(UnOp::Neg | UnOp::BitNot, inner) => is_pure_index_expr(inner),
        Expr::Binary(
            BinOp::Add
            | BinOp::Sub
            | BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::UShr,
            l,
            r,
        ) => is_pure_index_expr(l) && is_pure_index_expr(r),
        _ => false,
    }
}

fn strip_zero_ushr(expr: &Expr) -> Expr {
    match expr {
        Expr::Binary(BinOp::UShr, l, r) if exact_i32(r) == Some(0) => (**l).clone(),
        other => other.clone(),
    }
}

/// Unwraps double negation `!!x -> x` in contexts that implicitly apply `ToBoolean`
/// (`if (cond)`, `while (cond)`, `cond ? a : b`).
fn unwrap_double_not_cond(cond: &mut Expr) -> bool {
    let mut changed = false;
    while matches!(
        cond,
        Expr::Unary(UnOp::Not, inner) if matches!(inner.as_ref(), Expr::Unary(UnOp::Not, _))
    ) {
        let taken = std::mem::replace(cond, Expr::Undefined);
        let Expr::Unary(UnOp::Not, inner) = taken else {
            unreachable!()
        };
        let Expr::Unary(UnOp::Not, inner2) = *inner else {
            unreachable!()
        };
        *cond = *inner2;
        changed = true;
    }
    changed
}

fn is_pos_zero_or_zero_local(expr: &Expr, zero_locals: LocalSetRef<'_>) -> bool {
    is_pos_zero(expr)
        || (!zero_locals.is_empty() && matches!(expr, Expr::Ident(id) if zero_locals.contains(id)))
}

fn strip_zero_add_index(
    idx: &mut Expr,
    zero_locals: LocalSetRef<'_>,
    int_locals: LocalSetRef<'_>,
) -> bool {
    match idx {
        Expr::Ident(id) if !zero_locals.is_empty() && zero_locals.contains(id) => {
            *idx = Expr::Num(0.0);
            true
        }
        Expr::Binary(BinOp::Add, il, ir)
            if is_pos_zero_or_zero_local(il, zero_locals)
                && is_numeric_index_subexpr_with(ir, int_locals) =>
        {
            let taken = std::mem::replace(idx, Expr::Undefined);
            let Expr::Binary(BinOp::Add, _, ir) = taken else {
                unreachable!()
            };
            *idx = *ir;
            true
        }
        Expr::Binary(BinOp::Add, il, ir)
            if is_pos_zero_or_zero_local(ir, zero_locals)
                && is_numeric_index_subexpr_with(il, int_locals) =>
        {
            let taken = std::mem::replace(idx, Expr::Undefined);
            let Expr::Binary(BinOp::Add, il, _) = taken else {
                unreachable!()
            };
            *idx = *il;
            true
        }
        _ => false,
    }
}

/// Folds subexpressions of an assignment target without turning the LHS itself into a non-lvalue
/// (enforced structurally by [`AssignTarget`]).
fn fold_assign_target(
    lhs: &mut AssignTarget,
    zero_locals: LocalSetRef<'_>,
    int_locals: LocalSetRef<'_>,
    immutable_slices: &HashSet<String>,
) -> bool {
    match lhs {
        AssignTarget::Ident(_) => false,
        AssignTarget::Member { object: obj, .. } => {
            fold_expr_with_locals(obj, zero_locals, int_locals, immutable_slices)
        }
        AssignTarget::Index(arr, idx) => {
            let mut changed = fold_expr_with_locals(arr, zero_locals, int_locals, immutable_slices);
            changed |= fold_expr_with_locals(idx, zero_locals, int_locals, immutable_slices);
            changed |= strip_zero_add_index(idx, zero_locals, int_locals);
            changed
        }
    }
}

/// Whether a discarded sibling element in `[e0, e1, ...][k]` or `({ a: e0, b: e1 }).a` can be
/// dropped without observable side effects. Extends `!expr_has_side_effect` with pure 2-arg
/// `__rt.sfp(p, len)` slice-record construction while explicitly rejecting spreads.
fn is_pure_discardable_elem(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Ident(_)
        | Expr::Arrow(..) => true,
        Expr::Member(obj, _) | Expr::Unary(_, obj) => is_pure_discardable_elem(obj),
        Expr::Index(obj, idx) | Expr::Binary(_, obj, idx) => {
            is_pure_discardable_elem(obj) && is_pure_discardable_elem(idx)
        }
        Expr::Cond(c, t, e) => {
            is_pure_discardable_elem(c)
                && is_pure_discardable_elem(t)
                && is_pure_discardable_elem(e)
        }
        Expr::Array(items) => items
            .iter()
            .all(|it| it.as_value().is_some_and(is_pure_discardable_elem)),
        Expr::Seq(items) => items.iter().all(is_pure_discardable_elem),
        Expr::Object(entries) => entries.iter().all(|(_, v)| is_pure_discardable_elem(v)),
        Expr::Call(callee, args) => {
            let pure_callee = is_pure_math_callee(callee)
                || (args.len() == 2 && rt_shim_member(callee) == Some(ShimHelper::Sfp));
            pure_callee
                && args
                    .iter()
                    .all(|a| a.as_value().is_some_and(is_pure_discardable_elem))
        }
        Expr::New(..) | Expr::Assign(..) | Expr::CompoundAssign(..) | Expr::Raw(_) => false,
    }
}

fn take_pure_array_elem(items: &mut [ArgOrElem], k: usize) -> Option<Expr> {
    if k >= items.len() {
        return None;
    }
    let valid = items.iter().enumerate().all(|(j, it)| {
        it.as_value()
            .is_some_and(|e| j == k || is_pure_discardable_elem(e))
    });
    if valid {
        Some(std::mem::replace(items[k].expr_mut(), Expr::Undefined))
    } else {
        None
    }
}

/// Folds `"lit".length` -> UTF-16 code-unit length, `({ k1: v1, k2: v2 }).k1` -> `v1`,
/// `[e0, e1, ...][k]` -> `e_k` when discarded siblings are pure (including `__rt.sfp`),
/// and normalizes `arr[0 + idx]` / `arr[idx + 0]` -> `arr[idx]`.
fn fold_member(obj: &mut Expr, prop: &str) -> Option<Expr> {
    match obj {
        Expr::Str(s) if prop == "length" => Some(Expr::Num(s.encode_utf16().count() as f64)),
        Expr::Object(entries) => {
            let mut found_idx: Option<usize> = None;
            for (idx, (k, v)) in entries.iter().enumerate() {
                if k == prop {
                    if found_idx.is_some() {
                        return None;
                    }
                    found_idx = Some(idx);
                } else if !is_pure_discardable_elem(v) {
                    return None;
                }
            }
            found_idx.map(|idx| std::mem::replace(&mut entries[idx].1, Expr::Undefined))
        }
        _ => None,
    }
}

fn fold_index(
    arr: &mut Expr,
    idx: &mut Expr,
    changed: &mut bool,
    zero_locals: LocalSetRef<'_>,
    int_locals: LocalSetRef<'_>,
) -> Option<Expr> {
    *changed |= strip_zero_add_index(idx, zero_locals, int_locals);
    let k = exact_u32(idx)? as usize;
    match arr {
        Expr::Array(items) => take_pure_array_elem(items, k),
        Expr::Seq(seq_items) if !seq_items.is_empty() => {
            let Expr::Array(items) = seq_items.last_mut()? else {
                return None;
            };
            let selected = take_pure_array_elem(items, k)?;
            let mut out = std::mem::take(seq_items);
            *out.last_mut().expect("non-empty seq") = selected;
            Some(jsast::seq(out))
        }
        _ => None,
    }
}

fn strip_u32_or_i32_wrap(expr: &Expr) -> &Expr {
    match expr {
        Expr::Binary(BinOp::UShr | BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => l.as_ref(),
        other => other,
    }
}

fn is_recv_length_minus_start(expr: &Expr, recv: &str, start: &Expr) -> bool {
    let Expr::Binary(BinOp::Sub, lhs, rhs) = strip_u32_or_i32_wrap(expr) else {
        return false;
    };
    matches!(
        lhs.as_ref(),
        Expr::Member(obj, prop) if prop == "length" && matches!(obj.as_ref(), Expr::Ident(id) if id == recv)
    ) && rhs.as_ref() == start
}

fn is_full_tail_slice_end(end: &Expr, recv: &str, start: &Expr) -> bool {
    if is_pos_zero(start) {
        if let Expr::Binary(BinOp::UShr, l, r) = end {
            if exact_i32(r) == Some(0)
                && matches!(
                    l.as_ref(),
                    Expr::Member(obj, prop) if prop == "length" && matches!(obj.as_ref(), Expr::Ident(id) if id == recv)
                )
            {
                return true;
            }
        }
    }
    let Expr::Binary(BinOp::Add, a, b) = strip_u32_or_i32_wrap(end) else {
        return false;
    };
    (a.as_ref() == start && is_recv_length_minus_start(b, recv, start))
        || (b.as_ref() == start && is_recv_length_minus_start(a, recv, start))
}

/// Folds `Math.imul(c1, c2)` -> exact i32 product, `Math.imul(x, 0)` / `Math.imul(0, x)` -> `0`
/// when `x` is side-effect-free, `Math.imul(x, 1)` / `Math.imul(1, x)` -> `x | 0`,
/// `Math.imul(x, -1)` / `Math.imul(-1, x)` -> `-x | 0`, `"lit".charCodeAt(k)` -> constant UTF-16
/// code unit, `d.slice(k, k + (d.length - k >>> 0) >>> 0)` -> `d.slice(k)`,
/// `__rt.resolve_addr(const < 4096[, pure])` -> `const`, and nested 2-arg
/// `__rt.{sfp,slice_from_parts}(__rt.{sfp,slice_from_parts}(p, inner_len), outer_len)` ->
/// `__rt.{sfp,slice_from_parts}(p, outer_len)` when pure and semantically identical.
fn fold_call(
    callee: &mut Expr,
    args: &mut [ArgOrElem],
    zero_locals: LocalSetRef<'_>,
    int_locals: LocalSetRef<'_>,
    immutable_slices: &HashSet<String>,
) -> Option<Expr> {
    if let Expr::Arrow(params, ArrowBody::Expr(body)) = callee {
        if let ([param], [ArgOrElem::Value(arg)]) = (params.as_slice(), args) {
            if let Some(folded) = fold_single_arg_arrow_iife(
                param,
                body,
                arg,
                zero_locals,
                int_locals,
                immutable_slices,
            ) {
                return Some(folded);
            }
        }
        return None;
    }
    let Expr::Member(recv, method) = callee else {
        return None;
    };
    let m = method.as_str();
    if m == "imul" {
        if !matches!(recv.as_ref(), Expr::Ident(id) if id == "Math") {
            return None;
        }
        let [ArgOrElem::Value(arg0), ArgOrElem::Value(arg1)] = args else {
            return None;
        };
        let coerce_i32 = |arg: &mut Expr| {
            let owned = std::mem::replace(arg, Expr::Undefined);
            if is_already_i32_expr(&owned) {
                owned
            } else {
                Expr::Binary(BinOp::BitOr, Box::new(owned), Box::new(Expr::Num(0.0)))
            }
        };
        let neg_i32 = |arg: &mut Expr| {
            let owned = std::mem::replace(arg, Expr::Undefined);
            Expr::Binary(
                BinOp::BitOr,
                Box::new(Expr::Unary(UnOp::Neg, Box::new(owned))),
                Box::new(Expr::Num(0.0)),
            )
        };
        return match (to_i32_bits(arg0), to_i32_bits(arg1)) {
            (Some(a), Some(b)) => Some(num_expr_i32(a.wrapping_mul(b))),
            (None, Some(0)) if !expr_has_side_effect(arg0) => Some(Expr::Num(0.0)),
            (Some(0), None) if !expr_has_side_effect(arg1) => Some(Expr::Num(0.0)),
            (None, Some(1)) => Some(coerce_i32(arg0)),
            (Some(1), None) => Some(coerce_i32(arg1)),
            (None, Some(-1)) => Some(neg_i32(arg0)),
            (Some(-1), None) => Some(neg_i32(arg1)),
            _ => None,
        };
    }
    if m == "charCodeAt" {
        if let [ArgOrElem::Value(arg0)] = args {
            if let (Expr::Str(s), Some(idx)) = (recv.as_ref(), exact_u32(arg0)) {
                if let Some(cu) = s.encode_utf16().nth(idx as usize) {
                    return Some(Expr::Num(f64::from(cu)));
                }
            }
        }
        return None;
    }
    if m == "slice" {
        if let [ArgOrElem::Value(arg0), ArgOrElem::Value(arg1)] = args {
            if let Expr::Ident(recv_id) = recv.as_ref() {
                if is_pure_index_expr(arg0)
                    && is_proven_u32_int(arg0)
                    && is_full_tail_slice_end(arg1, recv_id, arg0)
                {
                    let arg0_owned = std::mem::replace(arg0, Expr::Undefined);
                    return Some(jsast::method_call(
                        Expr::Ident(recv_id.clone()),
                        "slice",
                        vec![arg0_owned],
                    ));
                }
            }
        }
        return None;
    }
    if !matches!(recv.as_ref(), Expr::Ident(id) if id == "__rt") {
        return None;
    }
    if m == ShimHelper::ResolveAddr.name() || m == ShimHelper::ResolveFnAddr.name() {
        match args {
            [ArgOrElem::Value(addr)] => {
                if matches!(addr, Expr::Num(n) if (0.0..4096.0).contains(n)) {
                    return Some(std::mem::replace(addr, Expr::Undefined));
                }
                if let Some(u) = exact_u32(addr).filter(|&u| u < 4096) {
                    return Some(Expr::Num(f64::from(u)));
                }
            }
            [ArgOrElem::Value(addr), ArgOrElem::Value(size)] if !expr_has_side_effect(size) => {
                if matches!(addr, Expr::Num(n) if (0.0..4096.0).contains(n)) {
                    return Some(std::mem::replace(addr, Expr::Undefined));
                }
                if let Some(u) = exact_u32(addr).filter(|&u| u < 4096) {
                    return Some(Expr::Num(f64::from(u)));
                }
            }
            _ => {}
        }
        return None;
    }
    if m == ShimHelper::SliceFromParts.name() || m == ShimHelper::Sfp.name() {
        let outer_name = if m == ShimHelper::SliceFromParts.name() {
            ShimHelper::SliceFromParts.name()
        } else {
            ShimHelper::Sfp.name()
        };
        return fold_nested_slice_from_parts(callee, outer_name, args);
    }
    if m == ShimHelper::ByteSliceRef.name() {
        return fold_nested_byte_slice_ref(callee, args);
    }
    None
}

fn slice_rewrap_len_safe(inner_p: &Expr, inner_len: &Expr, outer_len: &Expr) -> bool {
    !expr_has_side_effect(inner_len)
        && (inner_len == outer_len
            || (is_pos_zero(inner_len) && !matches!(inner_p, Expr::Undefined))
            || exact_u32(outer_len).is_some_and(|n| n > 0))
}

fn fold_nested_slice_from_parts(
    callee: &mut Expr,
    outer_name: &str,
    args: &mut [ArgOrElem],
) -> Option<Expr> {
    match args {
        [ArgOrElem::Value(Expr::Call(inner_callee, inner_args)), ArgOrElem::Value(outer_len)] => {
            if !matches!(
                rt_shim_member(inner_callee),
                Some(ShimHelper::SliceFromParts | ShimHelper::Sfp)
            ) {
                return None;
            }
            let [ArgOrElem::Value(inner_p), ArgOrElem::Value(inner_len)] =
                inner_args.as_mut_slice()
            else {
                return None;
            };
            if !slice_rewrap_len_safe(inner_p, inner_len, outer_len) {
                return None;
            }
            let p_owned = std::mem::replace(inner_p, Expr::Undefined);
            let len_owned = std::mem::replace(outer_len, Expr::Undefined);
            let callee_owned = std::mem::replace(callee, Expr::Undefined);
            Some(Expr::Call(
                Box::new(callee_owned),
                vec![ArgOrElem::Value(p_owned), ArgOrElem::Value(len_owned)],
            ))
        }
        [ArgOrElem::Value(Expr::Call(inner_callee, inner_args)), ArgOrElem::Value(outer_len), ArgOrElem::Value(outer_byte)]
            if outer_name == ShimHelper::SliceFromParts.name()
                && exact_i32(outer_byte) == Some(1) =>
        {
            if rt_shim_member(inner_callee) != Some(ShimHelper::SliceFromParts) {
                return None;
            }
            let [ArgOrElem::Value(inner_p), ArgOrElem::Value(inner_len), ArgOrElem::Value(inner_byte)] =
                inner_args.as_mut_slice()
            else {
                return None;
            };
            if exact_i32(inner_byte) != Some(1)
                || !slice_rewrap_len_safe(inner_p, inner_len, outer_len)
            {
                return None;
            }
            let p_owned = std::mem::replace(inner_p, Expr::Undefined);
            let len_owned = std::mem::replace(outer_len, Expr::Undefined);
            let byte_owned = std::mem::replace(outer_byte, Expr::Undefined);
            let callee_owned = std::mem::replace(callee, Expr::Undefined);
            Some(Expr::Call(
                Box::new(callee_owned),
                vec![
                    ArgOrElem::Value(p_owned),
                    ArgOrElem::Value(len_owned),
                    ArgOrElem::Value(byte_owned),
                ],
            ))
        }
        _ => None,
    }
}

/// Folds `byte_slice_ref(slice_from_parts(byte_slice_ref(slice_from_parts(p, inner_len, 1)), outer_len, 1))`
/// into a single `byte_slice_ref(slice_from_parts(p, outer_len, 1))` for unsigned (`u8`) byte slices
/// when both inner and outer `slice_from_parts` are byte-scaled (`1`) and `inner_len` is safely
/// droppable.
fn fold_nested_byte_slice_ref(callee: &mut Expr, args: &mut [ArgOrElem]) -> Option<Expr> {
    let has_false_arg = match args {
        [ArgOrElem::Value(_)] => false,
        [ArgOrElem::Value(_), ArgOrElem::Value(Expr::Bool(false))] => true,
        _ => return None,
    };
    let ArgOrElem::Value(Expr::Call(outer_sfp_callee, outer_sfp_args)) = &mut args[0] else {
        return None;
    };
    if rt_shim_member(outer_sfp_callee) != Some(ShimHelper::SliceFromParts) {
        return None;
    }
    let [ArgOrElem::Value(Expr::Call(inner_bsr_callee, inner_bsr_args)), ArgOrElem::Value(outer_len), ArgOrElem::Value(outer_byte)] =
        outer_sfp_args.as_mut_slice()
    else {
        return None;
    };
    if exact_i32(outer_byte) != Some(1)
        || rt_shim_member(inner_bsr_callee) != Some(ShimHelper::ByteSliceRef)
    {
        return None;
    }
    let inner_bsr_unsigned = matches!(
        inner_bsr_args.as_slice(),
        [ArgOrElem::Value(_)] | [ArgOrElem::Value(_), ArgOrElem::Value(Expr::Bool(false))]
    );
    if !inner_bsr_unsigned {
        return None;
    }
    let ArgOrElem::Value(Expr::Call(inner_sfp_callee, inner_sfp_args)) = &mut inner_bsr_args[0]
    else {
        return None;
    };
    if rt_shim_member(inner_sfp_callee) != Some(ShimHelper::SliceFromParts) {
        return None;
    }
    let [ArgOrElem::Value(inner_p), ArgOrElem::Value(inner_len), ArgOrElem::Value(inner_byte)] =
        inner_sfp_args.as_mut_slice()
    else {
        return None;
    };
    if exact_i32(inner_byte) != Some(1) || !slice_rewrap_len_safe(inner_p, inner_len, outer_len) {
        return None;
    }
    let p_owned = std::mem::replace(inner_p, Expr::Undefined);
    let len_owned = std::mem::replace(outer_len, Expr::Undefined);
    let byte_owned = std::mem::replace(outer_byte, Expr::Undefined);
    let sfp_callee_owned = std::mem::replace(outer_sfp_callee.as_mut(), Expr::Undefined);
    let bsr_callee_owned = std::mem::replace(callee, Expr::Undefined);
    let single_sfp = Expr::Call(
        Box::new(sfp_callee_owned),
        vec![
            ArgOrElem::Value(p_owned),
            ArgOrElem::Value(len_owned),
            ArgOrElem::Value(byte_owned),
        ],
    );
    let mut out_args = vec![ArgOrElem::Value(single_sfp)];
    if has_false_arg {
        out_args.push(ArgOrElem::Value(Expr::Bool(false)));
    }
    Some(Expr::Call(Box::new(bsr_callee_owned), out_args))
}

/// Folds pure single-argument arrow IIFEs:
/// 1. Zero-guard identity IIFEs `(e => e === 0 ? 0 : e)(arg)` / `(e => e !== 0 ? e : 0)(arg)`
///    (and `0 + e` / `e + 0` / `e >>> 0` variants) when `arg` is proven non-`-0.0` numeric/int.
/// 2. Pure 0-use / single-use arrow beta-reduction `(p => body)(arg)` when evaluation order and
///    purity are strictly preserved.
fn fold_single_arg_arrow_iife(
    param: &str,
    body: &mut Expr,
    arg: &mut Expr,
    zero_locals: LocalSetRef<'_>,
    int_locals: LocalSetRef<'_>,
    immutable_slices: &HashSet<String>,
) -> Option<Expr> {
    // 1. Identity zero-guard IIFE: `(e => e === 0 ? 0 : e)(arg)` -> `arg` (for non-`-0.0` int).
    if let Expr::Cond(cond, then_e, else_e) = body {
        let eq_zero = match cond.as_ref() {
            Expr::Binary(op @ (BinOp::StrictEq | BinOp::StrictNe), l, r) => {
                let is_eq = *op == BinOp::StrictEq;
                let matches_p_zero = (matches!(l.as_ref(), Expr::Ident(id) if id == param)
                    && exact_f64_lit(r).is_some_and(|v| v == 0.0))
                    || (matches!(r.as_ref(), Expr::Ident(id) if id == param)
                        && exact_f64_lit(l).is_some_and(|v| v == 0.0));
                matches_p_zero.then_some(is_eq)
            }
            _ => None,
        };
        if let Some(is_eq) = eq_zero {
            let (zero_arm, nonzero_arm) = if is_eq {
                (then_e.as_ref(), else_e.as_ref())
            } else {
                (else_e.as_ref(), then_e.as_ref())
            };
            if is_pos_zero(zero_arm) {
                let is_param_ident = |e: &Expr| matches!(e, Expr::Ident(id) if id == param);
                let is_param_or_add_zero = is_param_ident(nonzero_arm)
                    || matches!(
                        nonzero_arm,
                        Expr::Binary(BinOp::Add, l, r)
                            if (is_pos_zero(l) && is_param_ident(r))
                                || (is_pos_zero(r) && is_param_ident(l))
                    );
                if is_param_or_add_zero
                    && is_guaranteed_int_expr_with_slices(arg, int_locals, immutable_slices)
                {
                    return Some(std::mem::replace(arg, Expr::Undefined));
                }
                if let Expr::Binary(BinOp::UShr, inner, sh) = nonzero_arm {
                    if is_param_ident(inner)
                        && exact_i32(sh) == Some(0)
                        && is_proven_number_expr_with(arg, int_locals)
                    {
                        let arg_owned = std::mem::replace(arg, Expr::Undefined);
                        let mut ushr = Expr::Binary(
                            BinOp::UShr,
                            Box::new(arg_owned),
                            Box::new(Expr::Num(0.0)),
                        );
                        fold_expr_with_locals(&mut ushr, zero_locals, int_locals, immutable_slices);
                        return Some(ushr);
                    }
                }
            }
        }
    }

    // 2. General pure 0-use / single-use arrow IIFE beta-reduction.
    #[derive(Clone, Copy, Eq, PartialEq)]
    enum IifeParamUse {
        None,
        UnconditionalPure,
        Deferred,
        Blocked,
    }
    struct IifeScan<'a> {
        param: &'a str,
        state: IifeParamUse,
        conditional_depth: usize,
        seen_side_effect: bool,
        mutated_idents: HashSet<String>,
    }
    impl Visit for IifeScan<'_> {
        fn visit_stmt(&mut self, _: &Stmt) {
            self.state = IifeParamUse::Blocked;
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.state == IifeParamUse::Blocked {
                return;
            }
            match expr {
                Expr::Arrow(..) | Expr::Raw(_) => {
                    self.state = IifeParamUse::Blocked;
                }
                Expr::Ident(id) if id == self.param => {
                    self.state = match self.state {
                        IifeParamUse::None => {
                            if self.conditional_depth > 0 || self.seen_side_effect {
                                IifeParamUse::Deferred
                            } else {
                                IifeParamUse::UnconditionalPure
                            }
                        }
                        IifeParamUse::UnconditionalPure
                        | IifeParamUse::Deferred
                        | IifeParamUse::Blocked => IifeParamUse::Blocked,
                    };
                }
                Expr::Cond(c, t, e) => {
                    self.visit_expr(c);
                    self.conditional_depth += 1;
                    self.visit_expr(t);
                    self.visit_expr(e);
                    self.conditional_depth -= 1;
                }
                Expr::Binary(BinOp::And | BinOp::Or, l, r) => {
                    self.visit_expr(l);
                    self.conditional_depth += 1;
                    self.visit_expr(r);
                    self.conditional_depth -= 1;
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(id) = lhs {
                        if id == self.param {
                            self.state = IifeParamUse::Blocked;
                            return;
                        }
                        self.mutated_idents.insert(id.clone());
                    } else {
                        jsast::walk_assign_target(self, lhs);
                    }
                    self.visit_expr(rhs);
                    self.seen_side_effect = true;
                }
                Expr::Call(..) | Expr::New(..) => {
                    jsast::walk_expr(self, expr);
                    self.seen_side_effect = true;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut scan = IifeScan {
        param,
        state: IifeParamUse::None,
        conditional_depth: 0,
        seen_side_effect: false,
        mutated_idents: HashSet::new(),
    };
    scan.visit_expr(body);
    match scan.state {
        IifeParamUse::Blocked => return None,
        IifeParamUse::None => {
            if !expr_has_side_effect(arg) {
                return Some(std::mem::replace(body, Expr::Undefined));
            }
            return None;
        }
        IifeParamUse::UnconditionalPure | IifeParamUse::Deferred => {}
    }
    // Single use of `param`: allow pure literals/unmutated idents anywhere, or pure repeatable
    // expressions in unconditional position with no prior side effect and no mutated free ident.
    let arg_is_nonthrowing_atom = match arg {
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined => true,
        Expr::Ident(id) => !scan.mutated_idents.contains(id),
        _ => false,
    };
    let can_beta_reduce = if arg_is_nonthrowing_atom {
        true
    } else if scan.state == IifeParamUse::UnconditionalPure
        && !expr_has_side_effect(arg)
        && is_pure_repeatable_eq_expr(arg)
    {
        let mut reads_mutated = false;
        if !scan.mutated_idents.is_empty() {
            struct CheckReads<'a>(&'a HashSet<String>, bool);
            impl Visit for CheckReads<'_> {
                fn visit_expr(&mut self, expr: &Expr) {
                    if self.1 {
                        return;
                    }
                    if let Expr::Ident(id) = expr {
                        if self.0.contains(id) {
                            self.1 = true;
                            return;
                        }
                    }
                    jsast::walk_expr(self, expr);
                }
            }
            let mut cr = CheckReads(&scan.mutated_idents, false);
            cr.visit_expr(arg);
            reads_mutated = cr.1;
        }
        !reads_mutated
    } else {
        false
    };
    if !can_beta_reduce {
        return None;
    }
    let arg_owned = std::mem::replace(arg, Expr::Undefined);
    let mut body_owned = std::mem::replace(body, Expr::Undefined);
    struct SubstOne<'a> {
        param: &'a str,
        repl: Option<Expr>,
    }
    impl VisitMut for SubstOne<'_> {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Ident(id) if id == self.param) {
                if let Some(repl) = self.repl.take() {
                    *expr = repl;
                }
                return;
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    SubstOne {
        param,
        repl: Some(arg_owned),
    }
    .visit_expr_mut(&mut body_owned);
    fold_expr_with_locals(&mut body_owned, zero_locals, int_locals, immutable_slices);
    Some(body_owned)
}

/// Folds `!true`, `!false`, `!!bool_expr`, `!(a === b)` -> `a !== b`, and `!(a !== b)` -> `a === b`.
fn fold_unary(op: UnOp, inner: &mut Expr) -> Option<Expr> {
    if op != UnOp::Not {
        return None;
    }
    match inner {
        Expr::Bool(b) => Some(Expr::Bool(!*b)),
        Expr::Unary(UnOp::Not, inner2) if is_bool_expr(inner2) => {
            Some(std::mem::replace(inner2.as_mut(), Expr::Undefined))
        }
        Expr::Binary(BinOp::StrictEq, l, r) => Some(Expr::Binary(
            BinOp::StrictNe,
            Box::new(std::mem::replace(l.as_mut(), Expr::Undefined)),
            Box::new(std::mem::replace(r.as_mut(), Expr::Undefined)),
        )),
        Expr::Binary(BinOp::StrictNe, l, r) => Some(Expr::Binary(
            BinOp::StrictEq,
            Box::new(std::mem::replace(l.as_mut(), Expr::Undefined)),
            Box::new(std::mem::replace(r.as_mut(), Expr::Undefined)),
        )),
        _ => None,
    }
}

/// True iff `expr` is `s.$o` or `s.$l` on a proven immutable Mires slice descriptor `s` (`&[T]` /
/// `&mut [T]`), which is guaranteed to be a non-negative exact integer (`u32`, never `-0.0` or a
/// string field key).
fn is_immutable_slice_int_prop(expr: &Expr, immutable_slices: &HashSet<String>) -> bool {
    !immutable_slices.is_empty()
        && matches!(
            expr,
            Expr::Member(obj, prop)
                if (prop == ptr::OFF || prop == ptr::LEN)
                    && matches!(obj.as_ref(), Expr::Ident(s) if immutable_slices.contains(s))
        )
}

fn is_guaranteed_int_expr_with_slices(
    expr: &Expr,
    int_locals: LocalSetRef<'_>,
    immutable_slices: &HashSet<String>,
) -> bool {
    is_guaranteed_int_expr_with(expr, int_locals)
        || is_immutable_slice_int_prop(expr, immutable_slices)
}

fn is_pure_non_neg_zero_num(
    expr: &Expr,
    zero_locals: LocalSetRef<'_>,
    int_locals: LocalSetRef<'_>,
    immutable_slices: &HashSet<String>,
) -> bool {
    match expr {
        Expr::Num(n) => n.is_finite() && !(*n == 0.0 && n.is_sign_negative()),
        Expr::Unary(UnOp::Neg, inner) => {
            matches!(inner.as_ref(), Expr::Num(n) if n.is_finite() && *n > 0.0)
        }
        Expr::Ident(id) => zero_locals.contains(id) || int_locals.contains(id),
        other => is_immutable_slice_int_prop(other, immutable_slices),
    }
}

/// Folds `true ? a : b`, `false ? a : b`, `!bool_expr ? 0 : 1` (keeping Smi ternary
/// `bool ? 1 : 0` rather than Oddball `bool | 0`), and zero-offset ternaries:
/// - `x === 0 ? base : base + x` -> `base + x` (or `x` when `base` is `+0` and `x` is proven
///   non-`-0.0` numeric/integer), and `!== 0` / commuted variants.
/// - `x === 0 ? 0 : x` -> `x` when `x` is proven non-`-0.0` numeric/integer.
/// - `x === 0 ? base : (base + x) >>> 0` / `x === 0 ? 0 : x >>> 0` -> `(base + x) >>> 0` / `x >>> 0`.
fn fold_cond(
    cond: &mut Expr,
    then_e: &mut Expr,
    else_e: &mut Expr,
    zero_locals: LocalSetRef<'_>,
    int_locals: LocalSetRef<'_>,
    immutable_slices: &HashSet<String>,
) -> Option<Expr> {
    match cond {
        Expr::Bool(true) => return Some(std::mem::replace(then_e, Expr::Undefined)),
        Expr::Bool(false) => return Some(std::mem::replace(else_e, Expr::Undefined)),
        Expr::Unary(UnOp::Not, inner)
            if is_bool_expr(inner)
                && exact_i32(then_e) == Some(0)
                && exact_i32(else_e) == Some(1) =>
        {
            return Some(jsast::cond(
                std::mem::replace(inner.as_mut(), Expr::Undefined),
                Expr::Num(1.0),
                Expr::Num(0.0),
            ));
        }
        _ => {}
    }

    let (x, is_eq) = match &*cond {
        Expr::Binary(op @ (BinOp::StrictEq | BinOp::StrictNe), l, r) => {
            let is_eq = *op == BinOp::StrictEq;
            if exact_f64_lit(r).is_some_and(|v| v == 0.0)
                || is_pos_zero_or_zero_local(r, zero_locals)
            {
                (l.as_ref(), is_eq)
            } else if exact_f64_lit(l).is_some_and(|v| v == 0.0)
                || is_pos_zero_or_zero_local(l, zero_locals)
            {
                (r.as_ref(), is_eq)
            } else {
                return None;
            }
        }
        _ => return None,
    };
    if !is_pure_index_expr(x) {
        return None;
    }
    let (zero_arm, nonzero_arm) = if is_eq {
        (then_e, else_e)
    } else {
        (else_e, then_e)
    };

    // `x === 0 ? 0 : x` -> `x` when `x` is proven non-`-0.0` numeric/integer (note: inner `0 + x`
    // may already have folded to `x` bottom-up before `fold_cond` sees the ternary).
    if is_pos_zero_or_zero_local(zero_arm, zero_locals)
        && nonzero_arm == x
        && is_guaranteed_int_expr_with(x, int_locals)
    {
        return Some(std::mem::replace(nonzero_arm, Expr::Undefined));
    }

    // `x === 0 ? base : base + x` (or `x + base`) -> `base + x` (or `x` when `base == 0` and
    // `x` is proven non-`-0.0` numeric/integer). Sound for every JS value of `x` (including
    // `-0.0`, `NaN`, strings, BigInt, objects) because `base` is a pure finite non-`-0.0` number.
    if is_pure_non_neg_zero_num(zero_arm, zero_locals, int_locals, immutable_slices) {
        if let Expr::Binary(BinOp::Add, nl, nr) = nonzero_arm {
            let matches_add = (nl.as_ref() == &*zero_arm && nr.as_ref() == x)
                || (nl.as_ref() == x && nr.as_ref() == &*zero_arm);
            if matches_add {
                if let Some(folded) = fold_add_sub(
                    BinOp::Add,
                    nl,
                    nr,
                    zero_locals,
                    int_locals,
                    immutable_slices,
                ) {
                    return Some(folded);
                }
                return Some(std::mem::replace(nonzero_arm, Expr::Undefined));
            }
        }
    }

    // `x === 0 ? 0 : x >>> 0` and `x === 0 ? base : (base + x) >>> 0` (for exact `u32` `base`).
    if let Expr::Binary(BinOp::UShr, inner, sh) = nonzero_arm {
        if exact_i32(sh) == Some(0) {
            if is_pos_zero_or_zero_local(zero_arm, zero_locals) && inner.as_ref() == x {
                return Some(std::mem::replace(nonzero_arm, Expr::Undefined));
            }
            if is_pos_zero_or_zero_local(zero_arm, zero_locals) || exact_u32(zero_arm).is_some() {
                if let Expr::Binary(BinOp::Add, nl, nr) = inner.as_ref() {
                    let matches_add = (nl.as_ref() == &*zero_arm && nr.as_ref() == x)
                        || (nl.as_ref() == x && nr.as_ref() == &*zero_arm);
                    if matches_add {
                        return Some(std::mem::replace(nonzero_arm, Expr::Undefined));
                    }
                }
            }
        }
    }

    None
}

fn fold_cond_lit_strict_eq(
    is_eq: bool,
    cond: &mut Expr,
    then_e: &Expr,
    else_e: &Expr,
    rhs: &Expr,
) -> Option<Expr> {
    let t_lit = SimpleLitRef::from_expr(then_e)?;
    let e_lit = SimpleLitRef::from_expr(else_e)?;
    let r_lit = SimpleLitRef::from_expr(rhs)?;
    let t_match = t_lit.strict_eq(r_lit) ^ !is_eq;
    let e_match = e_lit.strict_eq(r_lit) ^ !is_eq;
    match (t_match, e_match) {
        (true, true) => (!expr_has_side_effect(cond)).then_some(Expr::Bool(true)),
        (false, false) => (!expr_has_side_effect(cond)).then_some(Expr::Bool(false)),
        (true, false) => {
            let owned = std::mem::replace(cond, Expr::Undefined);
            if is_bool_expr(&owned) {
                Some(owned)
            } else {
                Some(Expr::Unary(
                    UnOp::Not,
                    Box::new(Expr::Unary(UnOp::Not, Box::new(owned))),
                ))
            }
        }
        (false, true) => {
            let mut owned = std::mem::replace(cond, Expr::Undefined);
            if let Some(folded) = fold_unary(UnOp::Not, &mut owned) {
                Some(folded)
            } else {
                Some(Expr::Unary(UnOp::Not, Box::new(owned)))
            }
        }
    }
}

fn fold_strict_eq_ne(is_eq: bool, l: &mut Expr, r: &mut Expr) -> Option<Expr> {
    if let (Some(a), Some(b)) = (SimpleLitRef::from_expr(l), SimpleLitRef::from_expr(r)) {
        let eq = a.strict_eq(b);
        return Some(Expr::Bool(if is_eq { eq } else { !eq }));
    }
    if let Expr::Cond(cond, t, e) = l {
        if let Some(folded) = fold_cond_lit_strict_eq(is_eq, cond, t, e, r) {
            return Some(folded);
        }
    }
    if let Expr::Cond(cond, t, e) = r {
        if let Some(folded) = fold_cond_lit_strict_eq(is_eq, cond, t, e, l) {
            return Some(folded);
        }
    }
    let identity_bool = is_eq;
    match (&*l, &*r) {
        (_, Expr::Bool(b)) if is_bool_expr(l) => {
            let b = *b;
            let mut owned = std::mem::replace(l, Expr::Undefined);
            Some(if b == identity_bool {
                owned
            } else {
                fold_unary(UnOp::Not, &mut owned)
                    .unwrap_or_else(|| Expr::Unary(UnOp::Not, Box::new(owned)))
            })
        }
        (Expr::Bool(b), _) if is_bool_expr(r) => {
            let b = *b;
            let mut owned = std::mem::replace(r, Expr::Undefined);
            Some(if b == identity_bool {
                owned
            } else {
                fold_unary(UnOp::Not, &mut owned)
                    .unwrap_or_else(|| Expr::Unary(UnOp::Not, Box::new(owned)))
            })
        }
        _ => None,
    }
}

fn fold_add_sub(
    op: BinOp,
    l: &mut Expr,
    r: &mut Expr,
    zero_locals: LocalSetRef<'_>,
    int_locals: LocalSetRef<'_>,
    immutable_slices: &HashSet<String>,
) -> Option<Expr> {
    match op {
        BinOp::Add => match (exact_i32(l), exact_i32(r)) {
            (Some(a), Some(b)) => {
                let s = (a as i64) + (b as i64);
                if (-2147483648..=2147483647).contains(&s) {
                    Some(num_expr_i32(s as i32))
                } else if (0..=4294967295).contains(&s) {
                    Some(Expr::Num(s as f64))
                } else {
                    None
                }
            }
            _ if is_pos_zero_or_zero_local(l, zero_locals)
                && is_guaranteed_int_expr_with_slices(r, int_locals, immutable_slices) =>
            {
                Some(std::mem::replace(r, Expr::Undefined))
            }
            _ if is_pos_zero_or_zero_local(r, zero_locals)
                && is_guaranteed_int_expr_with_slices(l, int_locals, immutable_slices) =>
            {
                Some(std::mem::replace(l, Expr::Undefined))
            }
            _ => None,
        },
        BinOp::Sub => match (exact_i32(l), exact_i32(r)) {
            (Some(a), Some(b)) => {
                let d = (a as i64) - (b as i64);
                if (-2147483648..=2147483647).contains(&d) {
                    Some(num_expr_i32(d as i32))
                } else {
                    None
                }
            }
            _ if is_pos_zero_or_zero_local(r, zero_locals)
                && is_guaranteed_int_expr_with_slices(l, int_locals, immutable_slices) =>
            {
                Some(std::mem::replace(l, Expr::Undefined))
            }
            _ => None,
        },
        _ => None,
    }
}

fn fold_bit_or_zero(
    other: &Expr,
    zero_locals: LocalSetRef<'_>,
    int_locals: LocalSetRef<'_>,
) -> Option<Expr> {
    if is_already_i32_expr(other) {
        return Some(other.clone());
    }
    let wrap_i32 = |inner: &Expr| {
        fold_bit_or_zero(inner, zero_locals, int_locals).unwrap_or_else(|| {
            Expr::Binary(
                BinOp::BitOr,
                Box::new(inner.clone()),
                Box::new(Expr::Num(0.0)),
            )
        })
    };
    match other {
        Expr::Binary(BinOp::UShr, inner, zero) if exact_i32(zero) == Some(0) => {
            Some(if is_already_i32_expr(inner) {
                (**inner).clone()
            } else {
                Expr::Binary(BinOp::BitOr, inner.clone(), Box::new(Expr::Num(0.0)))
            })
        }
        Expr::Binary(BinOp::Sub, zero, rhs)
            if is_pos_zero_or_zero_local(zero, zero_locals)
                && !matches!(rhs.as_ref(), Expr::Unary(UnOp::Neg, _)) =>
        {
            Some(Expr::Binary(
                BinOp::BitOr,
                Box::new(Expr::Unary(UnOp::Neg, rhs.clone())),
                Box::new(Expr::Num(0.0)),
            ))
        }
        Expr::Binary(BinOp::Sub, lhs, zero) if is_pos_zero_or_zero_local(zero, zero_locals) => {
            Some(wrap_i32(lhs))
        }
        Expr::Binary(BinOp::Add, zero, rhs)
            if is_pos_zero_or_zero_local(zero, zero_locals)
                && is_numeric_index_subexpr_with(rhs, int_locals) =>
        {
            Some(wrap_i32(rhs))
        }
        Expr::Binary(BinOp::Add, lhs, zero)
            if is_pos_zero_or_zero_local(zero, zero_locals)
                && is_numeric_index_subexpr_with(lhs, int_locals) =>
        {
            Some(wrap_i32(lhs))
        }
        _ => None,
    }
}

fn fold_nested_bit_and(other: &Expr, outer_mask: i32) -> Option<Expr> {
    let Expr::Binary(BinOp::BitAnd, a, b) = other else {
        return None;
    };
    if let Some(m) = to_i32_bits(b) {
        Some(Expr::Binary(
            BinOp::BitAnd,
            Box::new((**a).clone()),
            Box::new(num_expr_i32(m & outer_mask)),
        ))
    } else {
        to_i32_bits(a).map(|m| {
            Expr::Binary(
                BinOp::BitAnd,
                Box::new((**b).clone()),
                Box::new(num_expr_i32(m & outer_mask)),
            )
        })
    }
}

fn fold_ushr(
    l: &Expr,
    r: &Expr,
    zero_locals: LocalSetRef<'_>,
    int_locals: LocalSetRef<'_>,
) -> Option<Expr> {
    if let (Some(a), Some(b)) = (to_i32_bits(l), to_i32_bits(r)) {
        return Some(Expr::Num(((a as u32).wrapping_shr(b as u32)) as f64));
    }
    if exact_i32(r) != Some(0) {
        if let Expr::Binary(BinOp::UShr | BinOp::BitOr, inner, z) = l {
            if exact_i32(z) == Some(0) {
                return Some(Expr::Binary(
                    BinOp::UShr,
                    Box::new((**inner).clone()),
                    Box::new(r.clone()),
                ));
            }
        }
        return None;
    }
    if matches!(l, Expr::Binary(BinOp::UShr, _, _))
        || is_proven_nonneg_i31(l)
        || number_bigint_as_n(l).is_some_and(|(signed, bits)| !signed && (1..=32).contains(&bits))
    {
        return Some(l.clone());
    }
    let wrap_u32 = |inner: &Expr| {
        fold_ushr(inner, r, zero_locals, int_locals).unwrap_or_else(|| {
            Expr::Binary(
                BinOp::UShr,
                Box::new(inner.clone()),
                Box::new(Expr::Num(0.0)),
            )
        })
    };
    match l {
        Expr::Binary(BinOp::BitOr, inner, zero) if exact_i32(zero) == Some(0) => {
            return Some(wrap_u32(inner));
        }
        Expr::Binary(BinOp::Sub, lhs, zero) if is_pos_zero_or_zero_local(zero, zero_locals) => {
            return Some(wrap_u32(lhs));
        }
        Expr::Binary(BinOp::Add, zero, rhs)
            if is_pos_zero_or_zero_local(zero, zero_locals)
                && is_numeric_index_subexpr_with(rhs, int_locals) =>
        {
            return Some(wrap_u32(rhs));
        }
        Expr::Binary(BinOp::Add, lhs, zero)
            if is_pos_zero_or_zero_local(zero, zero_locals)
                && is_numeric_index_subexpr_with(lhs, int_locals) =>
        {
            return Some(wrap_u32(lhs));
        }
        Expr::Binary(BinOp::Div, dl, dr) => {
            return match (exact_u32(dl), exact_u32(dr)) {
                (Some(a), Some(b)) if b > 0 => Some(Expr::Num((a / b) as f64)),
                (_, Some(c)) if c >= 2 && c.is_power_of_two() && is_proven_u32_int(dl) => {
                    Some(Expr::Binary(
                        BinOp::UShr,
                        Box::new(strip_zero_ushr(dl)),
                        Box::new(Expr::Num(f64::from(c.trailing_zeros()))),
                    ))
                }
                _ => None,
            };
        }
        _ => {}
    }
    None
}

fn fold_rel_cmp(op: BinOp, l: &Expr, r: &Expr) -> Option<Expr> {
    let matches_ord = |ord: Ordering| match op {
        BinOp::Lt => ord.is_lt(),
        BinOp::Le => ord.is_le(),
        BinOp::Gt => ord.is_gt(),
        BinOp::Ge => ord.is_ge(),
        _ => unreachable!(),
    };
    if let (Some(a), Some(b)) = (exact_u32(l), exact_u32(r)) {
        return Some(Expr::Bool(matches_ord(a.cmp(&b))));
    }
    if let (Some(a), Some(b)) = (exact_i32(l), exact_i32(r)) {
        return Some(Expr::Bool(matches_ord(a.cmp(&b))));
    }
    None
}

/// Matches `typeof <ident> === "number"` (in either operand order) and returns the identifier name.
fn match_typeof_number<'a>(expr: &'a Expr, expect_eq: bool) -> Option<&'a str> {
    if !expect_eq {
        if let Expr::Unary(UnOp::Not, inner) = expr {
            return match_typeof_number(inner, true);
        }
    }
    let Expr::Binary(op, l, r) = expr else {
        return None;
    };
    let ok_op = if expect_eq {
        matches!(op, BinOp::StrictEq | BinOp::Eq)
    } else {
        matches!(op, BinOp::StrictNe | BinOp::Ne)
    };
    if !ok_op {
        return None;
    }
    let check = |ty_expr: &'a Expr, lit: &'a Expr| -> Option<&'a str> {
        let Expr::Unary(UnOp::TypeOf, target) = ty_expr else {
            return None;
        };
        let Expr::Ident(name) = target.as_ref() else {
            return None;
        };
        matches!(lit, Expr::Str(s) if s == "number").then_some(name.as_str())
    };
    check(l, r).or_else(|| check(r, l))
}

fn match_number_method_ident(expr: &Expr, method: &str, ident: &str) -> bool {
    let Expr::Call(callee, args) = expr else {
        return false;
    };
    let Expr::Member(recv, prop) = callee.as_ref() else {
        return false;
    };
    if !matches!(recv.as_ref(), Expr::Ident(id) if id == "Number") || prop != method {
        return false;
    }
    matches!(
        args.as_slice(),
        [ArgOrElem::Value(Expr::Ident(arg))] if arg == ident
    )
}

fn match_math_floor_ne_ident(expr: &Expr, ident: &str) -> bool {
    let Expr::Binary(BinOp::StrictNe, l, r) = expr else {
        return false;
    };
    let is_floor = |e: &Expr| -> bool {
        let Expr::Call(callee, args) = e else {
            return false;
        };
        math_member(callee) == Some("floor")
            && matches!(args.as_slice(), [ArgOrElem::Value(Expr::Ident(a))] if a == ident)
    };
    (is_floor(l) && matches!(r.as_ref(), Expr::Ident(a) if a == ident))
        || (is_floor(r) && matches!(l.as_ref(), Expr::Ident(a) if a == ident))
}

/// Matches a lower-bound comparison `ident >= c` (or `c <= ident`) when `positive == true`,
/// or its negation `ident < c` / `c > ident` / `!(ident >= c)` / `!(c <= ident)` when `positive == false`.
fn match_bound_cmp(expr: &Expr, ident: &str, is_lower: bool, positive: bool) -> Option<f64> {
    if !positive {
        if let Expr::Unary(UnOp::Not, inner) = expr {
            return match_bound_cmp(inner, ident, is_lower, true);
        }
    }
    let Expr::Binary(op, l, r) = expr else {
        return None;
    };
    let (want_lr, want_rl) = match (is_lower, positive) {
        (true, true) => (BinOp::Ge, BinOp::Le),
        (false, true) => (BinOp::Le, BinOp::Ge),
        (true, false) => (BinOp::Lt, BinOp::Gt),
        (false, false) => (BinOp::Gt, BinOp::Lt),
    };
    if *op == want_lr && matches!(l.as_ref(), Expr::Ident(a) if a == ident) {
        return exact_f64_lit(r);
    }
    if *op == want_rl && matches!(r.as_ref(), Expr::Ident(a) if a == ident) {
        return exact_f64_lit(l);
    }
    None
}

fn exact_int32_check_expr(ident: &str, signed: bool, eq: bool) -> Expr {
    let coerced = if signed {
        jsast::binary(BinOp::BitOr, jsast::id(ident), Expr::Num(0.0))
    } else {
        jsast::binary(BinOp::UShr, jsast::id(ident), Expr::Num(0.0))
    };
    jsast::binary(
        if eq { BinOp::StrictEq } else { BinOp::StrictNe },
        coerced,
        jsast::id(ident),
    )
}

fn flatten_logical<'a>(op: BinOp, expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    if let Expr::Binary(inner_op, l, r) = expr {
        if *inner_op == op {
            flatten_logical(op, l, out);
            flatten_logical(op, r, out);
            return;
        }
    }
    out.push(expr);
}

fn rebuild_logical(op: BinOp, mut terms: Vec<Expr>) -> Expr {
    let mut iter = terms.drain(..);
    let first = iter.next().expect("non-empty logical chain");
    iter.fold(first, |acc, rhs| jsast::binary(op, acc, rhs))
}

/// Folds `typeof x === "number" && Number.isInteger(x) && x >= MIN && x <= MAX` for exact
/// 32-bit signed (`i32`: `-2147483648..=2147483647`) and unsigned (`u32`: `0..=4294967295`) ranges
/// into `typeof x === "number" && (x | 0) === x` / `typeof x === "number" && (x >>> 0) === x`,
/// and the corresponding De Morgan `||` guard chains into `typeof x !== "number" || (x | 0) !== x`
/// / `typeof x !== "number" || (x >>> 0) !== x`.
///
/// Always keeps the leading `typeof x === "number"` / `typeof x !== "number"` guard so BigInt,
/// Symbol, and objects with `valueOf` never throw or run user code inside `| 0` / `>>> 0`.
fn fold_exact_int32_logical_chain(op: BinOp, l: &Expr, r: &Expr) -> Option<Expr> {
    let mut terms: Vec<&Expr> = Vec::new();
    flatten_logical(op, l, &mut terms);
    flatten_logical(op, r, &mut terms);
    if terms.len() < 4 {
        return None;
    }
    let is_and = op == BinOp::And;
    let mut i = 0usize;
    let mut rewritten: Option<Vec<Expr>> = None;
    while i < terms.len() {
        if let Some(ident) = match_typeof_number(terms[i], is_and) {
            // Check 4-term `Number.isInteger(x)` pattern (for both `&&` and `||`).
            if i + 3 < terms.len() {
                let mut saw_is_int = false;
                let mut lo: Option<f64> = None;
                let mut hi: Option<f64> = None;
                let mut ok = true;
                for &t in &terms[i + 1..=i + 3] {
                    let is_int = if is_and {
                        match_number_method_ident(t, "isInteger", ident)
                    } else {
                        matches!(t, Expr::Unary(UnOp::Not, inner) if match_number_method_ident(inner, "isInteger", ident))
                    };
                    if is_int && !saw_is_int {
                        saw_is_int = true;
                    } else if lo.is_none() {
                        if let Some(c) = match_bound_cmp(t, ident, true, is_and) {
                            lo = Some(c);
                        } else if hi.is_none() {
                            if let Some(c) = match_bound_cmp(t, ident, false, is_and) {
                                hi = Some(c);
                            } else {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    } else if hi.is_none() {
                        if let Some(c) = match_bound_cmp(t, ident, false, is_and) {
                            hi = Some(c);
                        } else {
                            ok = false;
                            break;
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                let signed_opt = if ok && saw_is_int {
                    match (lo, hi) {
                        (Some(a), Some(b)) if a == -2147483648.0 && b == 2147483647.0 => Some(true),
                        (Some(a), Some(b)) if a == 0.0 && b == 4294967295.0 => Some(false),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(signed) = signed_opt {
                    let out = rewritten
                        .get_or_insert_with(|| terms[..i].iter().map(|e| (*e).clone()).collect());
                    out.push(if is_and {
                        terms[i].clone()
                    } else {
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::unary(UnOp::TypeOf, jsast::id(ident)),
                            jsast::string("number"),
                        )
                    });
                    out.push(exact_int32_check_expr(ident, signed, is_and));
                    i += 4;
                    continue;
                }
            }
            // Check 5-term `!Number.isFinite(x) || Math.floor(x) !== x || x < MIN || x > MAX`
            // pattern for `||` guards.
            if !is_and && i + 4 < terms.len() {
                let mut saw_finite = false;
                let mut saw_floor = false;
                let mut lo: Option<f64> = None;
                let mut hi: Option<f64> = None;
                let mut ok = true;
                for &t in &terms[i + 1..=i + 4] {
                    if !saw_finite
                        && matches!(t, Expr::Unary(UnOp::Not, inner) if match_number_method_ident(inner, "isFinite", ident))
                    {
                        saw_finite = true;
                    } else if !saw_floor && match_math_floor_ne_ident(t, ident) {
                        saw_floor = true;
                    } else if lo.is_none() {
                        if let Some(c) = match_bound_cmp(t, ident, true, false) {
                            lo = Some(c);
                        } else if hi.is_none() {
                            if let Some(c) = match_bound_cmp(t, ident, false, false) {
                                hi = Some(c);
                            } else {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    } else if hi.is_none() {
                        if let Some(c) = match_bound_cmp(t, ident, false, false) {
                            hi = Some(c);
                        } else {
                            ok = false;
                            break;
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                let signed_opt = if ok && saw_finite && saw_floor {
                    match (lo, hi) {
                        (Some(a), Some(b)) if a == -2147483648.0 && b == 2147483647.0 => Some(true),
                        (Some(a), Some(b)) if a == 0.0 && b == 4294967295.0 => Some(false),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(signed) = signed_opt {
                    let out = rewritten
                        .get_or_insert_with(|| terms[..i].iter().map(|e| (*e).clone()).collect());
                    out.push(jsast::binary(
                        BinOp::StrictNe,
                        jsast::unary(UnOp::TypeOf, jsast::id(ident)),
                        jsast::string("number"),
                    ));
                    out.push(exact_int32_check_expr(ident, signed, false));
                    i += 5;
                    continue;
                }
            }
        }
        if let Some(out) = rewritten.as_mut() {
            out.push(terms[i].clone());
        }
        i += 1;
    }
    rewritten.map(|out| rebuild_logical(op, out))
}

fn fold_binary(
    op: BinOp,
    l: &mut Expr,
    r: &mut Expr,
    zero_locals: LocalSetRef<'_>,
    int_locals: LocalSetRef<'_>,
    immutable_slices: &HashSet<String>,
) -> Option<Expr> {
    match op {
        BinOp::StrictEq => fold_strict_eq_ne(true, l, r),
        BinOp::StrictNe => fold_strict_eq_ne(false, l, r),
        BinOp::Add | BinOp::Sub => {
            fold_add_sub(op, l, r, zero_locals, int_locals, immutable_slices)
        }
        BinOp::And => match (&*l, &*r) {
            (Expr::Bool(true), _) => Some(std::mem::replace(r, Expr::Undefined)),
            (Expr::Bool(false), _) => Some(Expr::Bool(false)),
            (_, Expr::Bool(true)) if is_bool_expr(l) => Some(std::mem::replace(l, Expr::Undefined)),
            _ => fold_exact_int32_logical_chain(BinOp::And, l, r),
        },
        BinOp::Or => match (&*l, &*r) {
            (Expr::Bool(false) | Expr::Null | Expr::Undefined, _) => {
                Some(std::mem::replace(r, Expr::Undefined))
            }
            (Expr::Bool(true), _) => Some(Expr::Bool(true)),
            (Expr::Array(_) | Expr::Object(_), _) => Some(std::mem::replace(l, Expr::Undefined)),
            (_, Expr::Bool(false)) if is_bool_expr(l) => {
                Some(std::mem::replace(l, Expr::Undefined))
            }
            _ => fold_exact_int32_logical_chain(BinOp::Or, l, r),
        },
        BinOp::BitOr => match (to_i32_bits(l), to_i32_bits(r)) {
            (Some(a), Some(b)) => Some(num_expr_i32(a | b)),
            (None, Some(0)) => fold_bit_or_zero(l, zero_locals, int_locals),
            (Some(0), None) => fold_bit_or_zero(r, zero_locals, int_locals),
            _ => exact_bigint_lit(l)
                .zip(exact_bigint_lit(r))
                .map(|(a, b)| jsast::bigint(a | b)),
        },
        BinOp::BitAnd => match (to_i32_bits(l), to_i32_bits(r)) {
            (Some(a), Some(b)) => Some(num_expr_i32(a & b)),
            (None, Some(m2)) => fold_nested_bit_and(l, m2),
            (Some(m1), None) => fold_nested_bit_and(r, m1),
            _ => exact_bigint_lit(l)
                .zip(exact_bigint_lit(r))
                .map(|(a, b)| jsast::bigint(a & b)),
        },
        BinOp::BitXor => match (to_i32_bits(l), to_i32_bits(r)) {
            (Some(a), Some(b)) => Some(num_expr_i32(a ^ b)),
            _ => exact_bigint_lit(l)
                .zip(exact_bigint_lit(r))
                .map(|(a, b)| jsast::bigint(a ^ b)),
        },
        BinOp::Shl => match (to_i32_bits(l), to_i32_bits(r)) {
            (Some(a), Some(b)) => Some(num_expr_i32(a.wrapping_shl(b as u32))),
            _ => None,
        },
        BinOp::Shr => match (to_i32_bits(l), to_i32_bits(r)) {
            (Some(a), Some(b)) => Some(num_expr_i32(a.wrapping_shr(b as u32))),
            _ => None,
        },
        BinOp::UShr => fold_ushr(l, r, zero_locals, int_locals),
        BinOp::Rem => match (exact_u32(l), exact_u32(r)) {
            (Some(a), Some(b)) if b > 0 => Some(Expr::Num((a % b) as f64)),
            (_, Some(c)) if c >= 2 && c.is_power_of_two() && is_proven_u32_int(l) => {
                Some(Expr::Binary(
                    BinOp::BitAnd,
                    Box::new(strip_zero_ushr(l)),
                    Box::new(Expr::Num(f64::from(c - 1))),
                ))
            }
            _ => None,
        },
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => fold_rel_cmp(op, l, r),
        _ => None,
    }
}

fn fold_expr_with_locals(
    expr: &mut Expr,
    zero_locals: LocalSetRef<'_>,
    int_locals: LocalSetRef<'_>,
    immutable_slices: &HashSet<String>,
) -> bool {
    let mut changed = false;
    let replacement: Option<Expr> = match expr {
        Expr::Ident(_)
        | Expr::Num(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined
        | Expr::BigInt(_)
        | Expr::Raw(_) => return false,
        Expr::Member(obj, prop) => {
            changed |= fold_expr_with_locals(obj, zero_locals, int_locals, immutable_slices);
            fold_member(obj, prop)
        }
        Expr::Index(arr, idx) => {
            changed |= fold_expr_with_locals(arr, zero_locals, int_locals, immutable_slices);
            changed |= fold_expr_with_locals(idx, zero_locals, int_locals, immutable_slices);
            fold_index(arr, idx, &mut changed, zero_locals, int_locals)
        }
        Expr::Call(callee, args) => {
            changed |= fold_expr_with_locals(callee, zero_locals, int_locals, immutable_slices);
            for a in args.iter_mut() {
                changed |=
                    fold_expr_with_locals(a.expr_mut(), zero_locals, int_locals, immutable_slices);
            }
            fold_call(callee, args, zero_locals, int_locals, immutable_slices)
        }
        Expr::New(c, args) => {
            changed |= fold_expr_with_locals(c, zero_locals, int_locals, immutable_slices);
            for a in args.iter_mut() {
                changed |=
                    fold_expr_with_locals(a.expr_mut(), zero_locals, int_locals, immutable_slices);
            }
            None
        }
        Expr::Unary(op, inner) => {
            changed |= fold_expr_with_locals(inner, zero_locals, int_locals, immutable_slices);
            fold_unary(*op, inner)
        }
        Expr::Binary(op, l, r) => {
            changed |= fold_expr_with_locals(l, zero_locals, int_locals, immutable_slices);
            changed |= fold_expr_with_locals(r, zero_locals, int_locals, immutable_slices);
            fold_binary(*op, l, r, zero_locals, int_locals, immutable_slices)
        }
        Expr::Assign(l, r) | Expr::CompoundAssign(_, l, r) => {
            changed |= fold_assign_target(l, zero_locals, int_locals, immutable_slices);
            changed |= fold_expr_with_locals(r, zero_locals, int_locals, immutable_slices);
            None
        }
        Expr::Cond(c, t, e) => {
            changed |= fold_expr_with_locals(c, zero_locals, int_locals, immutable_slices);
            changed |= unwrap_double_not_cond(c);
            changed |= fold_expr_with_locals(t, zero_locals, int_locals, immutable_slices);
            changed |= fold_expr_with_locals(e, zero_locals, int_locals, immutable_slices);
            fold_cond(c, t, e, zero_locals, int_locals, immutable_slices)
        }
        Expr::Object(entries) => {
            for (_, v) in entries.iter_mut() {
                changed |= fold_expr_with_locals(v, zero_locals, int_locals, immutable_slices);
            }
            None
        }
        Expr::Array(items) => {
            for item in items.iter_mut() {
                changed |= fold_expr_with_locals(
                    item.expr_mut(),
                    zero_locals,
                    int_locals,
                    immutable_slices,
                );
            }
            None
        }
        Expr::Seq(items) => {
            for item in items.iter_mut() {
                changed |= fold_expr_with_locals(item, zero_locals, int_locals, immutable_slices);
            }
            None
        }
        Expr::Arrow(_, ArrowBody::Expr(b)) => {
            let empty = HashSet::new();
            changed |= fold_expr_with_locals(b, LocalSetRef::EMPTY, LocalSetRef::EMPTY, &empty);
            None
        }
        Expr::Arrow(_, ArrowBody::Block(stmts)) => {
            let empty = HashSet::new();
            for s in stmts.iter_mut() {
                changed |= fold_stmt(s, &empty);
            }
            None
        }
    };
    if let Some(repl) = replacement {
        *expr = repl;
        changed = true;
    }
    changed
}

#[cfg(test)]
pub(super) fn fold_expr(expr: &mut Expr) -> bool {
    let empty = HashSet::new();
    fold_expr_with_locals(expr, LocalSetRef::EMPTY, LocalSetRef::EMPTY, &empty)
}

fn stmt_definitely_exits_switch(stmt: &Stmt) -> bool {
    matches!(
        stmt,
        Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(_) | Stmt::Throw(_)
    )
}

fn try_fold_constant_switch(disc: &Expr, cases: &[jsast::SwitchCase]) -> Option<Vec<Stmt>> {
    let lit = SimpleLitRef::from_expr(disc)?;
    let mut default_idx: Option<usize> = None;
    let mut matched_idx: Option<usize> = None;
    for (idx, case) in cases.iter().enumerate() {
        match case {
            jsast::SwitchCase::Default { .. } => {
                default_idx = Some(idx);
            }
            jsast::SwitchCase::Cases { .. } => {
                for test in case.tests() {
                    let t_lit = SimpleLitRef::from_expr(test)?;
                    if matched_idx.is_none() && lit.strict_eq(t_lit) {
                        matched_idx = Some(idx);
                    }
                }
            }
        }
    }
    let start = match matched_idx.or(default_idx) {
        Some(i) => i,
        None => return Some(Vec::new()),
    };
    let mut collected: Vec<Stmt> = Vec::new();
    for case in &cases[start..] {
        let mut stmts = case.body().to_vec();
        let trailing_unlabeled_break = matches!(stmts.last(), Some(Stmt::Break(None)));
        if trailing_unlabeled_break {
            stmts.pop();
        }
        if has_unlabeled_switch_break(&stmts) {
            return None;
        }
        let exits =
            trailing_unlabeled_break || stmts.last().is_some_and(stmt_definitely_exits_switch);
        collected.extend(stmts);
        if exits {
            break;
        }
    }
    Some(collected)
}

fn modular_int_typed_array_bits(ctor: &str) -> Option<u8> {
    match TypedArrayKind::from_ctor_name(ctor)? {
        TypedArrayKind::U8 | TypedArrayKind::I8 => Some(8),
        TypedArrayKind::U16 | TypedArrayKind::I16 => Some(16),
        TypedArrayKind::U32 | TypedArrayKind::I32 => Some(32),
        _ => None,
    }
}

pub(super) fn is_modular_int_typed_array_ctor(ctor: &str) -> bool {
    modular_int_typed_array_bits(ctor).is_some()
}

struct FusedFoldPreScan {
    zero_locals: SmallBitSet,
    base_int_locals: SmallBitSet,
    flow_unsafe_locals: SmallBitSet,
    int_typed_arrays: Vec<u8>,
    has_int_typed_arrays: bool,
    has_raw: bool,
}

/// Single-pass fused AST pre-scan computing all four local-analysis facts for
/// [`fold_stmt_list_with_slices`] using dense `u32` local IDs and [`SmallBitSet`]s:
/// 1. `zero_locals` (dominating single-write `+0.0` locals),
/// 2. `base_int_locals` (dominating proven non-`-0.0` numeric/integer locals + nested slice props),
/// 3. `flow_unsafe_locals` + `has_raw` (closure-captured / redeclared / shadowed locals),
/// 4. `int_typed_arrays` (modular integer TypedArray locals mapped to bit-width 8/16/32).
#[expect(
    clippy::too_many_lines,
    reason = "single fused AST pass replaces 4 separate full-AST pre-scans while preserving exact semantics"
)]
fn fused_fold_prescan(
    stmts: &[Stmt],
    local_ids: &LocalIdMap<'_>,
    local_names: &HashSet<String>,
    known_has_int_typed_array_new: Option<bool>,
    immutable_slices: &HashSet<String>,
) -> FusedFoldPreScan {
    let n = local_ids.len();
    if n == 0 {
        return FusedFoldPreScan {
            zero_locals: SmallBitSet::empty_inline(),
            base_int_locals: SmallBitSet::empty_inline(),
            flow_unsafe_locals: SmallBitSet::empty_inline(),
            int_typed_arrays: Vec::new(),
            has_int_typed_arrays: false,
            has_raw: false,
        };
    }

    // Top-level O(top_stmts) pre-scan: record first top-level definition index for zero/int
    // candidates and top-level declaration counts for modular integer TypedArray candidates.
    let mut zero_def_stmt_idx = vec![usize::MAX; n];
    let mut int_def_stmt_idx = vec![usize::MAX; n];
    let mut top_level_decls = vec![0usize; n];
    let want_ta_scan = known_has_int_typed_array_new != Some(false);
    let mut any_top_level_decl = false;
    let last_top = stmts.len().saturating_sub(1);

    for (i, stmt) in stmts.iter().enumerate() {
        let can_dominate = i < last_top;
        match stmt {
            Stmt::Let(name, None) => {
                if want_ta_scan {
                    if let Some(id) = local_ids.get(name) {
                        top_level_decls[id as usize] += 1;
                        any_top_level_decl = true;
                    }
                }
            }
            Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                if let Some(id) = local_ids.get(name) {
                    let idx = id as usize;
                    if want_ta_scan {
                        top_level_decls[idx] += 1;
                        any_top_level_decl = true;
                    }
                    if can_dominate {
                        if int_def_stmt_idx[idx] == usize::MAX {
                            int_def_stmt_idx[idx] = i;
                        }
                        if zero_def_stmt_idx[idx] == usize::MAX && is_pos_zero(rhs) {
                            zero_def_stmt_idx[idx] = i;
                        }
                    }
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    if let Some(id) = local_ids.get(name) {
                        let idx = id as usize;
                        if want_ta_scan {
                            top_level_decls[idx] += 1;
                            any_top_level_decl = true;
                        }
                        if let Some(rhs) = init {
                            if can_dominate {
                                if int_def_stmt_idx[idx] == usize::MAX {
                                    int_def_stmt_idx[idx] = i;
                                }
                                if zero_def_stmt_idx[idx] == usize::MAX && is_pos_zero(rhs) {
                                    zero_def_stmt_idx[idx] = i;
                                }
                            }
                        }
                    }
                }
            }
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) if can_dominate => {
                if let Some(id) = local_ids.get(name) {
                    let idx = id as usize;
                    if int_def_stmt_idx[idx] == usize::MAX {
                        int_def_stmt_idx[idx] = i;
                    }
                    if zero_def_stmt_idx[idx] == usize::MAX && is_pos_zero(rhs) {
                        zero_def_stmt_idx[idx] = i;
                    }
                }
            }
            _ => {}
        }
    }

    let track_ta = want_ta_scan && any_top_level_decl;

    enum IntWrite<'a> {
        Assign(&'a Expr),
        CompoundAddSub(&'a Expr),
    }

    struct ScanFlags(u8);
    impl ScanFlags {
        const TRACK_TA: u8 = 1 << 0;
        const SAW_TA_NEW: u8 = 1 << 1;
        const SAW_NESTED_SLICE_ASSIGN: u8 = 1 << 2;
        const IN_CLOSURE: u8 = 1 << 3;
        const HAS_RAW: u8 = 1 << 4;
        #[inline]
        fn has(&self, bit: u8) -> bool {
            (self.0 & bit) != 0
        }
        #[inline]
        fn set(&mut self, bit: u8) {
            self.0 |= bit;
        }
        #[inline]
        fn set_to(&mut self, bit: u8, val: bool) {
            if val {
                self.0 |= bit;
            } else {
                self.0 &= !bit;
            }
        }
    }

    struct Scan<'a> {
        local_ids: &'a LocalIdMap<'a>,
        local_names: &'a HashSet<String>,
        immutable_slices: &'a HashSet<String>,
        int_def_stmt_idx: &'a [usize],
        writes: Vec<usize>,
        reads: Vec<usize>,
        first_read_stmt_idx: Vec<usize>,
        non_closure_decls: Vec<usize>,
        in_closure_mask: SmallBitSet,
        shadowed_mask: SmallBitSet,
        flow_unsafe: SmallBitSet,
        int_writes: Vec<Vec<IntWrite<'a>>>,
        int_invalid_write: SmallBitSet,
        ta_has_write: SmallBitSet,
        ta_disqualified: SmallBitSet,
        ta_direct_bits: Vec<u8>,
        ta_deps: Vec<Vec<u32>>,
        cur_stmt_idx: usize,
        flags: ScanFlags,
    }

    impl<'a> Scan<'a> {
        #[inline]
        fn note_decl(&mut self, name: &str) {
            if let Some(id) = self.local_ids.get(name) {
                if self.flags.has(ScanFlags::IN_CLOSURE) {
                    self.flow_unsafe.insert(id);
                } else {
                    let c = &mut self.non_closure_decls[id as usize];
                    *c += 1;
                    if *c > 1 {
                        self.flow_unsafe.insert(id);
                    }
                }
            }
        }

        #[inline]
        fn note_shadow(&mut self, name: &str, in_cl: bool) {
            if let Some(id) = self.local_ids.get(name) {
                self.shadowed_mask.insert(id);
                self.flow_unsafe.insert(id);
                if in_cl {
                    self.in_closure_mask.insert(id);
                }
            }
        }

        #[inline]
        fn note_read(&mut self, name: &str) {
            if let Some(id) = self.local_ids.get(name) {
                let idx = id as usize;
                self.reads[idx] += 1;
                if self.cur_stmt_idx < self.first_read_stmt_idx[idx] {
                    self.first_read_stmt_idx[idx] = self.cur_stmt_idx;
                }
                if self.flags.has(ScanFlags::IN_CLOSURE) {
                    self.in_closure_mask.insert(id);
                    self.flow_unsafe.insert(id);
                }
            }
        }

        fn note_ta_rhs(&mut self, id: u32, rhs: &Expr) {
            let idx = id as usize;
            self.ta_has_write.insert(id);
            match rhs {
                Expr::New(callee, _)
                    if matches!(
                        callee.as_ref(),
                        Expr::Ident(ctor)
                            if is_modular_int_typed_array_ctor(ctor)
                                && !self.local_names.contains(ctor)
                    ) =>
                {
                    if let Expr::Ident(ctor) = callee.as_ref() {
                        if let Some(bits) = modular_int_typed_array_bits(ctor) {
                            let prev = self.ta_direct_bits[idx];
                            if prev != 0 && prev != bits {
                                self.ta_disqualified.insert(id);
                            } else {
                                self.ta_direct_bits[idx] = bits;
                            }
                        }
                    }
                }
                Expr::Ident(src) => {
                    if let Some(src_id) = self.local_ids.get(src) {
                        self.ta_deps[idx].push(src_id);
                    } else {
                        self.ta_disqualified.insert(id);
                    }
                }
                Expr::Call(callee, _)
                    if matches!(
                        callee.as_ref(),
                        Expr::Member(obj, m)
                            if (m == "slice" || m == "subarray")
                                && matches!(obj.as_ref(), Expr::Ident(_))
                    ) =>
                {
                    if let Expr::Member(obj, _) = callee.as_ref() {
                        if let Expr::Ident(src) = obj.as_ref() {
                            if let Some(src_id) = self.local_ids.get(src) {
                                self.ta_deps[idx].push(src_id);
                            } else {
                                self.ta_disqualified.insert(id);
                            }
                        }
                    }
                }
                _ => {
                    self.ta_disqualified.insert(id);
                }
            }
        }

        fn note_assign(&mut self, name: &str, rhs: &'a Expr, is_assign_stmt: bool) {
            if let Some(id) = self.local_ids.get(name) {
                let idx = id as usize;
                self.writes[idx] += 1;
                if self.flags.has(ScanFlags::IN_CLOSURE) {
                    self.in_closure_mask.insert(id);
                    self.flow_unsafe.insert(id);
                } else {
                    if self.flags.has(ScanFlags::TRACK_TA) {
                        self.note_ta_rhs(id, rhs);
                    }
                    if is_assign_stmt
                        && !self.flags.has(ScanFlags::SAW_NESTED_SLICE_ASSIGN)
                        && !self.immutable_slices.is_empty()
                        && is_immutable_slice_int_prop(rhs, self.immutable_slices)
                    {
                        self.flags.set(ScanFlags::SAW_NESTED_SLICE_ASSIGN);
                    }
                }
                if self.int_def_stmt_idx[idx] != usize::MAX {
                    self.int_writes[idx].push(IntWrite::Assign(rhs));
                }
            }
        }

        fn note_compound(&mut self, name: &str, op: CompoundOp, rhs: &'a Expr) {
            if let Some(id) = self.local_ids.get(name) {
                let idx = id as usize;
                self.writes[idx] += 1;
                self.reads[idx] += 1;
                if self.cur_stmt_idx < self.first_read_stmt_idx[idx] {
                    self.first_read_stmt_idx[idx] = self.cur_stmt_idx;
                }
                if self.flags.has(ScanFlags::IN_CLOSURE) {
                    self.in_closure_mask.insert(id);
                    self.flow_unsafe.insert(id);
                } else if self.flags.has(ScanFlags::TRACK_TA) {
                    self.ta_disqualified.insert(id);
                }
                if self.int_def_stmt_idx[idx] != usize::MAX {
                    if matches!(op, CompoundOp::Add | CompoundOp::Sub) {
                        self.int_writes[idx].push(IntWrite::CompoundAddSub(rhs));
                    } else {
                        self.int_invalid_write.insert(id);
                    }
                }
            }
        }

        fn enter_closure(&mut self, params: &[String], body: impl FnOnce(&mut Self)) {
            for p in params {
                self.note_shadow(p, true);
            }
            let prev = self.flags.has(ScanFlags::IN_CLOSURE);
            self.flags.set(ScanFlags::IN_CLOSURE);
            body(self);
            self.flags.set_to(ScanFlags::IN_CLOSURE, prev);
        }

        fn scan_stmt(&mut self, stmt: &'a Stmt) {
            if self.flags.has(ScanFlags::HAS_RAW) {
                return;
            }
            match stmt {
                Stmt::Let(n, None) => self.note_decl(n),
                Stmt::Let(n, Some(e)) | Stmt::Const(n, e) => {
                    self.note_decl(n);
                    self.note_assign(n, e, false);
                    self.scan_expr(e);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        self.note_decl(n);
                        if let Some(e) = init {
                            self.note_assign(n, e, false);
                            self.scan_expr(e);
                        }
                    }
                }
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) => {
                    self.note_assign(n, rhs, true);
                    self.scan_expr(rhs);
                }
                Stmt::ExprStmt(e) | Stmt::Throw(e) => self.scan_expr(e),
                Stmt::Return(Some(e)) => self.scan_expr(e),
                Stmt::Return(None)
                | Stmt::Break(_)
                | Stmt::Continue(_)
                | Stmt::Import { .. }
                | Stmt::Comment(_)
                | Stmt::Loc(_) => {}
                Stmt::If(c, t, e) => {
                    self.scan_expr(c);
                    for s in t {
                        self.scan_stmt(s);
                    }
                    if let Some(eb) = e {
                        for s in eb {
                            self.scan_stmt(s);
                        }
                    }
                }
                Stmt::While(c, b) => {
                    self.scan_expr(c);
                    for s in b {
                        self.scan_stmt(s);
                    }
                }
                Stmt::LoopForever(b) | Stmt::Block(b) => {
                    for s in b {
                        self.scan_stmt(s);
                    }
                }
                Stmt::Labeled(_, inner) => self.scan_stmt(inner),
                Stmt::Switch(disc, cases) => {
                    self.scan_expr(disc);
                    for case in cases {
                        for t in case.tests() {
                            self.scan_expr(t);
                        }
                        for s in case.body() {
                            self.scan_stmt(s);
                        }
                    }
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    let in_cl = self.flags.has(ScanFlags::IN_CLOSURE);
                    self.note_shadow(binding, in_cl);
                    if self.flags.has(ScanFlags::TRACK_TA) && !in_cl {
                        if let Some(id) = self.local_ids.get(binding) {
                            self.ta_disqualified.insert(id);
                        }
                    }
                    for s in body {
                        self.scan_stmt(s);
                    }
                    for s in handler {
                        self.scan_stmt(s);
                    }
                }
                Stmt::FunctionDecl { name, params, body } => {
                    let in_cl = self.flags.has(ScanFlags::IN_CLOSURE);
                    self.note_shadow(name, in_cl);
                    if self.flags.has(ScanFlags::TRACK_TA) && !in_cl {
                        if let Some(id) = self.local_ids.get(name) {
                            self.ta_disqualified.insert(id);
                        }
                    }
                    self.enter_closure(params, |s| {
                        for st in body {
                            s.scan_stmt(st);
                        }
                    });
                }
            }
        }

        fn scan_target(&mut self, lhs: &'a AssignTarget) {
            match lhs {
                AssignTarget::Ident(_) => {}
                AssignTarget::Member { object: obj, .. } => self.scan_expr(obj),
                AssignTarget::Index(arr, idx) => {
                    self.scan_expr(arr);
                    self.scan_expr(idx);
                }
            }
        }

        fn scan_expr(&mut self, expr: &'a Expr) {
            if self.flags.has(ScanFlags::HAS_RAW) {
                return;
            }
            match expr {
                Expr::Raw(_) => self.flags.set(ScanFlags::HAS_RAW),
                Expr::Ident(n) => self.note_read(n),
                Expr::Num(_)
                | Expr::BigInt(_)
                | Expr::Str(_)
                | Expr::Bool(_)
                | Expr::Null
                | Expr::Undefined => {}
                Expr::Member(obj, _) | Expr::Unary(_, obj) => self.scan_expr(obj),
                Expr::Index(a, b) | Expr::Binary(_, a, b) => {
                    self.scan_expr(a);
                    self.scan_expr(b);
                }
                Expr::Cond(c, t, e) => {
                    self.scan_expr(c);
                    self.scan_expr(t);
                    self.scan_expr(e);
                }
                Expr::Call(callee, args) => {
                    self.scan_expr(callee);
                    for a in args {
                        self.scan_expr(a.expr());
                    }
                }
                Expr::New(callee, args) => {
                    if self.flags.has(ScanFlags::TRACK_TA)
                        && !self.flags.has(ScanFlags::IN_CLOSURE)
                        && !self.flags.has(ScanFlags::SAW_TA_NEW)
                        && matches!(
                            callee.as_ref(),
                            Expr::Ident(id) if is_modular_int_typed_array_ctor(id)
                        )
                    {
                        self.flags.set(ScanFlags::SAW_TA_NEW);
                    }
                    self.scan_expr(callee);
                    for a in args {
                        self.scan_expr(a.expr());
                    }
                }
                Expr::Array(items) => {
                    for it in items {
                        self.scan_expr(it.expr());
                    }
                }
                Expr::Object(entries) => {
                    for (_, v) in entries {
                        self.scan_expr(v);
                    }
                }
                Expr::Seq(items) => {
                    for it in items {
                        self.scan_expr(it);
                    }
                }
                Expr::Assign(lhs, rhs) => {
                    if let AssignTarget::Ident(n) = lhs {
                        self.note_assign(n, rhs, false);
                    } else {
                        self.scan_target(lhs);
                    }
                    self.scan_expr(rhs);
                }
                Expr::CompoundAssign(op, lhs, rhs) => {
                    if let AssignTarget::Ident(n) = lhs {
                        self.note_compound(n, *op, rhs);
                    } else {
                        self.scan_target(lhs);
                    }
                    self.scan_expr(rhs);
                }
                Expr::Arrow(params, body) => self.enter_closure(params, |s| match body {
                    ArrowBody::Expr(e) => s.scan_expr(e),
                    ArrowBody::Block(stmts) => {
                        for st in stmts {
                            s.scan_stmt(st);
                        }
                    }
                }),
            }
        }
    }

    let mut scan = Scan {
        local_ids,
        local_names,
        immutable_slices,
        int_def_stmt_idx: &int_def_stmt_idx,
        writes: vec![0; n],
        reads: vec![0; n],
        first_read_stmt_idx: vec![usize::MAX; n],
        non_closure_decls: vec![0; n],
        in_closure_mask: SmallBitSet::new(n),
        shadowed_mask: SmallBitSet::new(n),
        flow_unsafe: SmallBitSet::new(n),
        int_writes: (0..n).map(|_| Vec::new()).collect(),
        int_invalid_write: SmallBitSet::new(n),
        ta_has_write: SmallBitSet::new(n),
        ta_disqualified: SmallBitSet::new(n),
        ta_direct_bits: if track_ta { vec![0; n] } else { Vec::new() },
        ta_deps: if track_ta {
            (0..n).map(|_| Vec::new()).collect()
        } else {
            Vec::new()
        },
        cur_stmt_idx: 0,
        flags: ScanFlags(if track_ta { ScanFlags::TRACK_TA } else { 0 }),
    };

    for (i, stmt) in stmts.iter().enumerate() {
        scan.cur_stmt_idx = i;
        scan.scan_stmt(stmt);
        if scan.flags.has(ScanFlags::HAS_RAW) {
            return FusedFoldPreScan {
                zero_locals: SmallBitSet::new(n),
                base_int_locals: SmallBitSet::new(n),
                flow_unsafe_locals: scan.flow_unsafe,
                int_typed_arrays: Vec::new(),
                has_int_typed_arrays: false,
                has_raw: true,
            };
        }
    }

    // 1. Resolve `zero_locals`.
    let mut zero_locals = SmallBitSet::new(n);
    for idx in 0..n {
        let id = idx as u32;
        if zero_def_stmt_idx[idx] != usize::MAX
            && scan.writes[idx] == 1
            && scan.reads[idx] >= 1
            && scan.non_closure_decls[idx] <= 1
            && !scan.in_closure_mask.contains(id)
            && !scan.shadowed_mask.contains(id)
            && scan.first_read_stmt_idx[idx] > zero_def_stmt_idx[idx]
        {
            zero_locals.insert(id);
        }
    }

    // 2. Resolve `base_int_locals` via greatest fixed point over dominating-initialized locals.
    let mut base_int_locals = SmallBitSet::new(n);
    let mut active_int: Vec<u32> = Vec::new();
    for idx in 0..n {
        let id = idx as u32;
        if int_def_stmt_idx[idx] != usize::MAX
            && !scan.int_writes[idx].is_empty()
            && !scan.int_invalid_write.contains(id)
            && scan.reads[idx] >= 1
            && scan.non_closure_decls[idx] <= 1
            && !scan.in_closure_mask.contains(id)
            && !scan.shadowed_mask.contains(id)
            && scan.first_read_stmt_idx[idx] > int_def_stmt_idx[idx]
        {
            base_int_locals.insert(id);
            active_int.push(id);
        }
    }
    if !active_int.is_empty() {
        let mut to_drop: Vec<u32> = Vec::new();
        loop {
            to_drop.clear();
            {
                let int_view = local_ids.view(&base_int_locals);
                active_int.retain(|&id| {
                    let ok = scan.int_writes[id as usize].iter().all(|w| match w {
                        IntWrite::Assign(rhs) | IntWrite::CompoundAddSub(rhs) => {
                            is_guaranteed_int_expr_with_slices(rhs, int_view, immutable_slices)
                        }
                    });
                    if !ok {
                        to_drop.push(id);
                    }
                    ok
                });
            }
            if to_drop.is_empty() {
                break;
            }
            for id in &to_drop {
                base_int_locals.remove(*id);
            }
        }
    }

    // Also include single-write hoisted slice `$o`/`$l` aliases defined inside nested blocks whose
    // every read occurs strictly in the trailing statements of that defining block (using an O(S)
    // backward suffix scan per block and reusing the fused walk's read/write/closure counts).
    if scan.flags.has(ScanFlags::SAW_NESTED_SLICE_ASSIGN) && stmts.len() >= 2 {
        struct NestedSliceCtx<'a> {
            local_ids: &'a LocalIdMap<'a>,
            immutable_slices: &'a HashSet<String>,
            writes: &'a [usize],
            reads: &'a [usize],
            in_closure_mask: &'a SmallBitSet,
            shadowed_mask: &'a SmallBitSet,
        }
        fn verify_nested_slice_int_block(
            block: &[Stmt],
            ctx: &NestedSliceCtx<'_>,
            proven: &mut SmallBitSet,
        ) {
            let mut block_defs: Vec<(usize, u32)> = Vec::new();
            let mut watched: HashMap<u32, usize> = HashMap::new();
            let mut watched_totals: Vec<usize> = Vec::new();
            if block.len() >= 2 {
                for (i, stmt) in block[..block.len() - 1].iter().enumerate() {
                    if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) = stmt {
                        if let Some(id) = ctx.local_ids.get(n) {
                            let idx = id as usize;
                            if !proven.contains(id)
                                && ctx.writes[idx] == 1
                                && ctx.reads[idx] >= 1
                                && !ctx.in_closure_mask.contains(id)
                                && !ctx.shadowed_mask.contains(id)
                                && is_immutable_slice_int_prop(rhs, ctx.immutable_slices)
                            {
                                watched.entry(id).or_insert_with(|| {
                                    let slot = watched_totals.len();
                                    watched_totals.push(ctx.reads[idx]);
                                    slot
                                });
                                block_defs.push((i, id));
                            }
                        }
                    }
                }
            }
            if !block_defs.is_empty() {
                struct BlockReadCount<'a> {
                    local_ids: &'a LocalIdMap<'a>,
                    watched: &'a HashMap<u32, usize>,
                    counts: &'a mut [usize],
                }
                impl Visit for BlockReadCount<'_> {
                    fn visit_expr(&mut self, expr: &Expr) {
                        match expr {
                            Expr::Ident(id_name) => {
                                if let Some(id) = self.local_ids.get(id_name) {
                                    if let Some(&slot) = self.watched.get(&id) {
                                        self.counts[slot] += 1;
                                    }
                                }
                            }
                            Expr::Assign(lhs, rhs) => {
                                jsast::walk_assign_target(self, lhs);
                                self.visit_expr(rhs);
                            }
                            _ => jsast::walk_expr(self, expr),
                        }
                    }
                }
                let mut suffix_counts = vec![0usize; watched_totals.len()];
                let mut cursor = block_defs.len();
                let min_i = block_defs[0].0;
                for j in (min_i..block.len()).rev() {
                    while cursor > 0 && block_defs[cursor - 1].0 == j {
                        cursor -= 1;
                        let id = block_defs[cursor].1;
                        let slot = watched[&id];
                        if suffix_counts[slot] == watched_totals[slot] {
                            proven.insert(id);
                        }
                    }
                    if j > min_i {
                        let mut counter = BlockReadCount {
                            local_ids: ctx.local_ids,
                            watched: &watched,
                            counts: &mut suffix_counts,
                        };
                        counter.visit_stmt(&block[j]);
                    }
                }
            }
            for stmt in block {
                match stmt {
                    Stmt::FunctionDecl { .. } => {}
                    Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => {
                        verify_nested_slice_int_block(b, ctx, proven);
                    }
                    Stmt::If(_, tb, eb) => {
                        verify_nested_slice_int_block(tb, ctx, proven);
                        if let Some(e) = eb {
                            verify_nested_slice_int_block(e, ctx, proven);
                        }
                    }
                    Stmt::Labeled(_, inner) => verify_nested_slice_int_block(
                        std::slice::from_ref(inner.as_ref()),
                        ctx,
                        proven,
                    ),
                    Stmt::Switch(_, cases) => {
                        for c in cases {
                            verify_nested_slice_int_block(c.body(), ctx, proven);
                        }
                    }
                    Stmt::TryCatch { body, handler, .. } => {
                        verify_nested_slice_int_block(body, ctx, proven);
                        verify_nested_slice_int_block(handler, ctx, proven);
                    }
                    _ => {}
                }
            }
        }
        let nested_ctx = NestedSliceCtx {
            local_ids,
            immutable_slices,
            writes: &scan.writes,
            reads: &scan.reads,
            in_closure_mask: &scan.in_closure_mask,
            shadowed_mask: &scan.shadowed_mask,
        };
        verify_nested_slice_int_block(stmts, &nested_ctx, &mut base_int_locals);
    }

    // 3. Resolve modular integer TypedArray locals on dense `u32` IDs.
    let mut int_typed_arrays: Vec<u8> = Vec::new();
    let mut has_int_typed_arrays = false;
    if track_ta
        && known_has_int_typed_array_new.unwrap_or_else(|| scan.flags.has(ScanFlags::SAW_TA_NEW))
    {
        // `None` = disqualified / not a candidate; `Some(0)` = candidate awaiting bit-width;
        // `Some(8 | 16 | 32)` = resolved modular integer TypedArray bit-width.
        let mut ta_state: Vec<Option<u8>> = vec![None; n];
        let mut any_ta_cand = false;
        let mut any_ta_dep = false;
        for idx in 0..n {
            let id = idx as u32;
            if scan.ta_has_write.contains(id)
                && top_level_decls[idx] == 1
                && scan.non_closure_decls[idx] == 1
                && !scan.ta_disqualified.contains(id)
                && !scan.in_closure_mask.contains(id)
                && !scan.shadowed_mask.contains(id)
            {
                ta_state[idx] = Some(scan.ta_direct_bits[idx]);
                any_ta_cand = true;
                if !scan.ta_deps[idx].is_empty() {
                    any_ta_dep = true;
                }
            }
        }
        if any_ta_cand {
            if any_ta_dep {
                loop {
                    let mut changed = false;
                    let snapshot = ta_state.clone();
                    for idx in 0..n {
                        let Some(mut cur_bits) = ta_state[idx] else {
                            continue;
                        };
                        if scan.ta_deps[idx].is_empty() {
                            continue;
                        }
                        let mut drop_cand = false;
                        for &src_id in &scan.ta_deps[idx] {
                            let Some(src_bits) = snapshot[src_id as usize] else {
                                drop_cand = true;
                                break;
                            };
                            if src_bits != 0 {
                                if cur_bits == 0 {
                                    cur_bits = src_bits;
                                    changed = true;
                                } else if cur_bits != src_bits {
                                    drop_cand = true;
                                    break;
                                }
                            }
                        }
                        if drop_cand {
                            ta_state[idx] = None;
                            changed = true;
                        } else {
                            ta_state[idx] = Some(cur_bits);
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }
            int_typed_arrays = ta_state.into_iter().map(|st| st.unwrap_or(0)).collect();
            has_int_typed_arrays = int_typed_arrays.iter().any(|&b| b != 0);
        }
    }

    FusedFoldPreScan {
        zero_locals,
        base_int_locals,
        flow_unsafe_locals: scan.flow_unsafe,
        int_typed_arrays,
        has_int_typed_arrays,
        has_raw: false,
    }
}

/// Simplifies discarded-result stores into a proven modular integer TypedArray (`Uint32Array`,
/// `Int32Array`, `Uint16Array`, `Int16Array`, `Uint8Array`, `Int8Array`), since
/// `IntegerIndexedElementSet` implicitly performs modular `ToUintN`/`ToIntN` truncation:
/// - `arr[i] = x >>> 0` -> `arr[i] = x` (or `(a + b) | 0` for unguarded arithmetic).
/// - `u8_or_i8[i] = x & 255` -> `u8_or_i8[i] = x` (likewise `& 65535` on 16-bit views).
/// - `u8_or_i8[i] = (x << 24) >> 24` -> `u8_or_i8[i] = x` (likewise `<< 16 >> 16` on 16-bit views).
fn simplify_typed_array_store_ushr(
    expr: &mut Expr,
    local_ids: &LocalIdMap<'_>,
    int_typed_arrays: &[u8],
    zero_locals: LocalSetRef<'_>,
    int_locals: LocalSetRef<'_>,
    immutable_slices: &HashSet<String>,
) -> bool {
    let Expr::Assign(AssignTarget::Index(arr, _), rhs) = expr else {
        return false;
    };
    let Expr::Ident(arr_name) = arr.as_ref() else {
        return false;
    };
    let Some(arr_id) = local_ids.get(arr_name) else {
        return false;
    };
    let bits = int_typed_arrays.get(arr_id as usize).copied().unwrap_or(0);
    if bits == 0 {
        return false;
    }
    let mut changed = false;
    loop {
        if bits < 32 {
            let low_mask = (1i32 << bits) - 1;
            let stripped_mask = match rhs.as_ref() {
                Expr::Binary(BinOp::BitAnd, l, r) => {
                    if to_i32_bits(r).is_some_and(|m| (m & low_mask) == low_mask) {
                        Some((**l).clone())
                    } else if to_i32_bits(l).is_some_and(|m| (m & low_mask) == low_mask) {
                        Some((**r).clone())
                    } else {
                        None
                    }
                }
                Expr::Binary(BinOp::Shr, l, r) => {
                    let shift = i32::from(32 - bits);
                    if exact_i32(r) == Some(shift) {
                        if let Expr::Binary(BinOp::Shl, inner, lshift) = l.as_ref() {
                            if exact_i32(lshift) == Some(shift) {
                                Some((**inner).clone())
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(inner) = stripped_mask {
                **rhs = inner;
                changed = true;
                continue;
            }
        }
        let Expr::Binary(BinOp::UShr, inner, zero) = rhs.as_ref() else {
            break;
        };
        if exact_i32(zero) != Some(0) {
            break;
        }
        if is_already_i32_expr(inner)
            || matches!(
                inner.as_ref(),
                Expr::Ident(_)
                    | Expr::Unary(UnOp::BitNot, _)
                    | Expr::Binary(
                        BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr,
                        _,
                        _
                    )
            )
        {
            **rhs = (**inner).clone();
        } else {
            let mut coerced = Expr::Binary(BinOp::BitOr, inner.clone(), Box::new(Expr::Num(0.0)));
            fold_expr_with_locals(&mut coerced, zero_locals, int_locals, immutable_slices);
            **rhs = coerced;
        }
        changed = true;
        break;
    }
    changed
}

/// Folds redundant strict-equality `if/else` diamonds such as
/// `if (E1 === E2) { p = true; } else { p = E1 === E2; }` into `p = E1 === E2;`
/// (plus `!==` and swapped-branch duals) when `E1` and `E2` are pure repeatable expressions.
fn try_fold_duplicate_strict_eq_if(stmt: &Stmt, local_names: &HashSet<String>) -> Option<Stmt> {
    let Stmt::If(cond, then_b, Some(else_b)) = stmt else {
        return None;
    };
    let Expr::Binary(cond_op @ (BinOp::StrictEq | BinOp::StrictNe), c1, c2) = cond else {
        return None;
    };
    if !is_pure_repeatable_eq_expr(c1) || !is_pure_repeatable_eq_expr(c2) {
        return None;
    }
    let match_arms =
        |bool_arm: &[Stmt], cmp_arm: &[Stmt], effective_cond_op: BinOp| -> Option<Stmt> {
            let [Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(p1), then_rhs))] = bool_arm else {
                return None;
            };
            let Expr::Bool(then_bool) = then_rhs.as_ref() else {
                return None;
            };
            let [Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(p2), else_rhs))] = cmp_arm else {
                return None;
            };
            if p1 != p2 || !local_names.contains(p1) {
                return None;
            }
            let Expr::Binary(else_op @ (BinOp::StrictEq | BinOp::StrictNe), e1, e2) =
                else_rhs.as_ref()
            else {
                return None;
            };
            if *then_bool != (effective_cond_op == *else_op) {
                return None;
            }
            let same_operands = (e1 == c1 && e2 == c2) || (e1 == c2 && e2 == c1);
            if !same_operands {
                return None;
            }
            Some(Stmt::ExprStmt(Expr::Assign(
                AssignTarget::Ident(p1.clone()),
                Box::new(Expr::Binary(*else_op, c1.clone(), c2.clone())),
            )))
        };
    let flipped_cond = if *cond_op == BinOp::StrictEq {
        BinOp::StrictNe
    } else {
        BinOp::StrictEq
    };
    match_arms(then_b, else_b, *cond_op).or_else(|| match_arms(else_b, then_b, flipped_cond))
}

/// Analyzes a boolean `if` condition to determine whether it is strictly pure (zero side effects,
/// zero type-coercion / `valueOf` calls) and either:
/// - `Ok(None)`: can never throw for any JS values, or
/// - `Ok(Some(ident))`: can only throw `TypeError` if local `ident` is `null`/`undefined` via
///   direct `ident.<prop>` reads.
/// - `Err(())`: fail closed (may have side effects, coerce, or dereference multiple/nested objects).
fn cond_required_deref_obj<'a>(
    expr: &'a Expr,
    local_names: &HashSet<String>,
) -> Result<Option<&'a str>, ()> {
    fn merge<'a>(a: Option<&'a str>, b: Option<&'a str>) -> Result<Option<&'a str>, ()> {
        match (a, b) {
            (None, x) | (x, None) => Ok(x),
            (Some(x), Some(y)) if x == y => Ok(Some(x)),
            _ => Err(()),
        }
    }
    match expr {
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined => Ok(None),
        Expr::Unary(UnOp::Neg, inner) if matches!(inner.as_ref(), Expr::Num(_)) => Ok(None),
        Expr::Ident(id) if local_names.contains(id) => Ok(None),
        Expr::Member(obj, _) => match obj.as_ref() {
            Expr::Ident(id) if local_names.contains(id) => Ok(Some(id.as_str())),
            _ => Err(()),
        },
        Expr::Unary(UnOp::Not | UnOp::TypeOf, inner) => cond_required_deref_obj(inner, local_names),
        Expr::Binary(BinOp::StrictEq | BinOp::StrictNe | BinOp::And | BinOp::Or, l, r) => {
            let lo = cond_required_deref_obj(l, local_names)?;
            let ro = cond_required_deref_obj(r, local_names)?;
            merge(lo, ro)
        }
        Expr::Cond(c, t, e) => {
            let co = cond_required_deref_obj(c, local_names)?;
            let to = cond_required_deref_obj(t, local_names)?;
            let eo = cond_required_deref_obj(e, local_names)?;
            merge(merge(co, to)?, eo)
        }
        _ => Err(()),
    }
}

#[inline]
fn is_strictly_nonthrowing_pure_expr(expr: &Expr, local_names: &HashSet<String>) -> bool {
    matches!(cond_required_deref_obj(expr, local_names), Ok(None))
}

fn block_declares_any_ident(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| {
        matches!(
            s,
            Stmt::Let(..) | Stmt::Const(..) | Stmt::Lets(..) | Stmt::FunctionDecl { .. }
        )
    })
}

fn block_declares_ident(stmts: &[Stmt], var: &str) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Let(n, _) | Stmt::Const(n, _) | Stmt::FunctionDecl { name: n, .. } => n == var,
        Stmt::Lets(decls) => decls.iter().any(|(n, _)| n == var),
        _ => false,
    })
}

/// Returns `true` iff evaluating `expr` unconditionally dereferences `obj` (throwing `TypeError`
/// when `obj` is `null`/`undefined`) before any side effect or other potentially-throwing step.
fn expr_unconditionally_derefs_ident_first(
    expr: &Expr,
    obj: &str,
    local_names: &HashSet<String>,
) -> bool {
    match expr {
        Expr::Member(base, _) => {
            matches!(base.as_ref(), Expr::Ident(id) if id == obj)
                || expr_unconditionally_derefs_ident_first(base, obj, local_names)
        }
        Expr::Index(base, idx) => {
            if expr_unconditionally_derefs_ident_first(base, obj, local_names) {
                return true;
            }
            if matches!(base.as_ref(), Expr::Ident(id) if id == obj) {
                return is_strictly_nonthrowing_pure_expr(idx, local_names);
            }
            is_strictly_nonthrowing_pure_expr(base, local_names)
                && expr_unconditionally_derefs_ident_first(idx, obj, local_names)
        }
        Expr::Unary(_, inner) => expr_unconditionally_derefs_ident_first(inner, obj, local_names),
        Expr::Binary(op, l, r) => {
            if expr_unconditionally_derefs_ident_first(l, obj, local_names) {
                return true;
            }
            !matches!(op, BinOp::And | BinOp::Or)
                && is_strictly_nonthrowing_pure_expr(l, local_names)
                && expr_unconditionally_derefs_ident_first(r, obj, local_names)
        }
        Expr::Cond(c, t, e) => {
            expr_unconditionally_derefs_ident_first(c, obj, local_names)
                || (is_strictly_nonthrowing_pure_expr(c, local_names)
                    && expr_unconditionally_derefs_ident_first(t, obj, local_names)
                    && expr_unconditionally_derefs_ident_first(e, obj, local_names))
        }
        Expr::Array(items) => {
            for item in items {
                let Some(e) = item.as_value() else {
                    return false;
                };
                if expr_unconditionally_derefs_ident_first(e, obj, local_names) {
                    return true;
                }
                if !is_strictly_nonthrowing_pure_expr(e, local_names) {
                    return false;
                }
            }
            false
        }
        Expr::Object(entries) => {
            for (_, v) in entries {
                if expr_unconditionally_derefs_ident_first(v, obj, local_names) {
                    return true;
                }
                if !is_strictly_nonthrowing_pure_expr(v, local_names) {
                    return false;
                }
            }
            false
        }
        Expr::Seq(items) => {
            for item in items {
                if expr_unconditionally_derefs_ident_first(item, obj, local_names) {
                    return true;
                }
                if !is_strictly_nonthrowing_pure_expr(item, local_names) {
                    return false;
                }
            }
            false
        }
        Expr::Call(callee, _) => expr_unconditionally_derefs_ident_first(callee, obj, local_names),
        _ => false,
    }
}

/// Returns `true` iff `stmt` unconditionally dereferences `obj` before any side effect or other
/// throw, honoring JS `AssignTarget` evaluation order (`rhs` runs before `PutValue`).
fn stmt_unconditionally_derefs_ident_first(
    stmt: &Stmt,
    obj: &str,
    local_names: &HashSet<String>,
) -> bool {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => match lhs {
            AssignTarget::Ident(_) => {
                expr_unconditionally_derefs_ident_first(rhs, obj, local_names)
            }
            AssignTarget::Member { object, .. } => {
                if expr_unconditionally_derefs_ident_first(object, obj, local_names) {
                    return true;
                }
                if matches!(object.as_ref(), Expr::Ident(id) if id == obj) {
                    return is_strictly_nonthrowing_pure_expr(rhs, local_names);
                }
                is_strictly_nonthrowing_pure_expr(object, local_names)
                    && expr_unconditionally_derefs_ident_first(rhs, obj, local_names)
            }
            AssignTarget::Index(arr, idx) => {
                if expr_unconditionally_derefs_ident_first(arr, obj, local_names) {
                    return true;
                }
                if !is_strictly_nonthrowing_pure_expr(arr, local_names) {
                    return false;
                }
                if expr_unconditionally_derefs_ident_first(idx, obj, local_names) {
                    return true;
                }
                if !is_strictly_nonthrowing_pure_expr(idx, local_names) {
                    return false;
                }
                expr_unconditionally_derefs_ident_first(rhs, obj, local_names)
                    || (matches!(arr.as_ref(), Expr::Ident(id) if id == obj)
                        && is_strictly_nonthrowing_pure_expr(rhs, local_names))
            }
        },
        Stmt::Return(Some(expr)) => expr_unconditionally_derefs_ident_first(expr, obj, local_names),
        _ => false,
    }
}

/// Returns `true` when `if (cond) { then_b } else { else_b }` has structurally identical arms and
/// `cond` is either strictly non-throwing or only dereferences a single local object `obj` that
/// the shared arm unconditionally dereferences first.
fn can_fold_identical_branch_if(
    cond: &Expr,
    then_b: &[Stmt],
    else_b: &[Stmt],
    local_names: &HashSet<String>,
) -> bool {
    if then_b.is_empty() || then_b != else_b || block_declares_any_ident(then_b) {
        return false;
    }
    let Ok(req_obj) = cond_required_deref_obj(cond, local_names) else {
        return false;
    };
    match req_obj {
        None => true,
        Some(obj) => then_b
            .iter()
            .find(|s| !matches!(s, Stmt::Loc(_) | Stmt::Comment(_)))
            .is_some_and(|first| stmt_unconditionally_derefs_ident_first(first, obj, local_names)),
    }
}

fn can_prepend_rc_to_obj_expr(expr: &Expr, var: &str) -> bool {
    match expr {
        Expr::Object(entries) => {
            !entries.iter().any(|(k, _)| k == "$rc" || k == "__proto__")
                && entries.iter().all(|(_, v)| !expr_mentions_ident(v, var))
        }
        Expr::Cond(cond, t, e) => {
            !expr_mentions_ident(cond, var)
                && can_prepend_rc_to_obj_expr(t, var)
                && can_prepend_rc_to_obj_expr(e, var)
        }
        _ => false,
    }
}

fn prepend_rc_to_obj_expr(expr: &mut Expr) {
    match expr {
        Expr::Object(entries) => {
            entries.insert(0, (jsast::PropKey::from_raw("$rc"), jsast::num(1)));
        }
        Expr::Cond(_, t, e) => {
            prepend_rc_to_obj_expr(t);
            prepend_rc_to_obj_expr(e);
        }
        _ => unreachable!("guarded by can_prepend_rc_to_obj_expr"),
    }
}

fn stmt_is_safe_intervening_for_rc_init(
    stmt: &Stmt,
    var: &str,
    local_names: &HashSet<String>,
) -> bool {
    match stmt {
        Stmt::Loc(_) | Stmt::Comment(_) => true,
        Stmt::Let(n, None) => n != var,
        Stmt::Let(n, Some(e)) | Stmt::Const(n, e) => {
            n != var
                && !expr_mentions_ident(e, var)
                && is_strictly_nonthrowing_pure_expr(e, local_names)
        }
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), e)) => {
            n != var
                && local_names.contains(n)
                && !expr_mentions_ident(e, var)
                && is_strictly_nonthrowing_pure_expr(e, local_names)
        }
        _ => false,
    }
}

fn can_fold_trailing_rc_init_in_block(
    block: &[Stmt],
    var: &str,
    allow_inner_decl: bool,
    local_names: &HashSet<String>,
    depth: u8,
) -> bool {
    if depth == 0 || (!allow_inner_decl && block_declares_ident(block, var)) {
        return false;
    }
    for stmt in block.iter().rev() {
        match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) if n == var => {
                return local_names.contains(var) && can_prepend_rc_to_obj_expr(rhs, var);
            }
            Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) if allow_inner_decl && n == var => {
                return can_prepend_rc_to_obj_expr(rhs, var);
            }
            Stmt::Block(inner) => {
                return can_fold_trailing_rc_init_in_block(
                    inner,
                    var,
                    false,
                    local_names,
                    depth - 1,
                );
            }
            Stmt::If(_, then_b, Some(else_b)) => {
                let then_exits = stmt_list_always_exits(then_b);
                let else_exits = stmt_list_always_exits(else_b);
                if then_exits && else_exits {
                    return false;
                }
                let then_ok = then_exits
                    || can_fold_trailing_rc_init_in_block(
                        then_b,
                        var,
                        false,
                        local_names,
                        depth - 1,
                    );
                let else_ok = else_exits
                    || can_fold_trailing_rc_init_in_block(
                        else_b,
                        var,
                        false,
                        local_names,
                        depth - 1,
                    );
                return then_ok && else_ok;
            }
            Stmt::Switch(_, cases) => {
                if !cases
                    .iter()
                    .any(|c| matches!(c, jsast::SwitchCase::Default { .. }))
                {
                    return false;
                }
                let mut any_reaches_join = false;
                for (ci, case) in cases.iter().enumerate() {
                    let body = case.body();
                    if block_declares_ident(body, var) {
                        return false;
                    }
                    if !has_unlabeled_switch_break(body) && stmt_list_always_exits(body) {
                        continue;
                    }
                    let active = if matches!(body.last(), Some(Stmt::Break(None))) {
                        &body[..body.len() - 1]
                    } else if ci + 1 == cases.len() {
                        body
                    } else {
                        return false;
                    };
                    if has_unlabeled_switch_break(active)
                        || !can_fold_trailing_rc_init_in_block(
                            active,
                            var,
                            false,
                            local_names,
                            depth - 1,
                        )
                    {
                        return false;
                    }
                    any_reaches_join = true;
                }
                return any_reaches_join;
            }
            other if stmt_is_safe_intervening_for_rc_init(other, var, local_names) => continue,
            _ => return false,
        }
    }
    false
}

fn apply_trailing_rc_init_in_block(
    block: &mut [Stmt],
    var: &str,
    allow_inner_decl: bool,
    local_names: &HashSet<String>,
    depth: u8,
) {
    debug_assert!(depth > 0);
    for stmt in block.iter_mut().rev() {
        match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) if n == var => {
                prepend_rc_to_obj_expr(rhs);
                return;
            }
            Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) if allow_inner_decl && n == var => {
                prepend_rc_to_obj_expr(rhs);
                return;
            }
            Stmt::Block(inner) => {
                apply_trailing_rc_init_in_block(inner, var, false, local_names, depth - 1);
                return;
            }
            Stmt::If(_, then_b, Some(else_b)) => {
                if !stmt_list_always_exits(then_b) {
                    apply_trailing_rc_init_in_block(then_b, var, false, local_names, depth - 1);
                }
                if !stmt_list_always_exits(else_b) {
                    apply_trailing_rc_init_in_block(else_b, var, false, local_names, depth - 1);
                }
                return;
            }
            Stmt::Switch(_, cases) => {
                let n_cases = cases.len();
                for (ci, case) in cases.iter_mut().enumerate() {
                    let body = case.body_mut();
                    if !has_unlabeled_switch_break(body) && stmt_list_always_exits(body) {
                        continue;
                    }
                    let end = if matches!(body.last(), Some(Stmt::Break(None))) {
                        body.len() - 1
                    } else {
                        debug_assert_eq!(ci + 1, n_cases);
                        body.len()
                    };
                    apply_trailing_rc_init_in_block(
                        &mut body[..end],
                        var,
                        false,
                        local_names,
                        depth - 1,
                    );
                }
                return;
            }
            other if stmt_is_safe_intervening_for_rc_init(other, var, local_names) => continue,
            _ => unreachable!("guarded by can_fold_trailing_rc_init_in_block"),
        }
    }
    unreachable!("guarded by can_fold_trailing_rc_init_in_block");
}

/// Folds `v = { ... }; v.$rc = 1;` (and dominating multi-branch `if`/`else if`/`else`/`switch`
/// joins where every reaching path assigns an object literal to `v`) into inline `{ $rc: 1, ... }`,
/// keeping V8's in-object hidden class monomorphic and eliminating out-of-object `PropertyArray`.
fn try_fold_trailing_rc_init(
    prefix: &mut [Stmt],
    var: &str,
    local_names: &HashSet<String>,
) -> bool {
    const MAX_DEPTH: u8 = 16;
    if !can_fold_trailing_rc_init_in_block(prefix, var, true, local_names, MAX_DEPTH) {
        return false;
    }
    apply_trailing_rc_init_in_block(prefix, var, true, local_names, MAX_DEPTH);
    true
}

/// Returns `true` iff `expr` is provably a JS `string` value at runtime (so `+` with `expr` is
/// guaranteed to perform string concatenation, never numeric addition).
fn is_proven_string_expr(expr: &Expr, proven_str_locals: &HashSet<String>) -> bool {
    match expr {
        Expr::Str(_) => true,
        Expr::Ident(id) => proven_str_locals.contains(id),
        Expr::Binary(BinOp::Add, l, r) => {
            is_proven_string_expr(l, proven_str_locals)
                || is_proven_string_expr(r, proven_str_locals)
        }
        Expr::Cond(_, t, e) => {
            is_proven_string_expr(t, proven_str_locals)
                && is_proven_string_expr(e, proven_str_locals)
        }
        Expr::Call(callee, _) => match callee.as_ref() {
            Expr::Ident(name) => name == "String",
            Expr::Member(obj, prop) => {
                matches!(obj.as_ref(), Expr::Ident(o) if o == "String")
                    && matches!(prop.as_str(), "fromCharCode" | "fromCodePoint")
            }
            _ => false,
        },
        _ => false,
    }
}

/// Returns `true` iff `expr` contains no property/index reads (and no calls/assignments/throws)
/// so it cannot alias a member write (`x.s += ...`) or throw if reordered before an assignment.
fn is_pure_non_throwing_append_rhs(expr: &Expr, local_names: &HashSet<String>) -> bool {
    match expr {
        Expr::Str(_) | Expr::Num(_) | Expr::Bool(_) | Expr::Null | Expr::Undefined => true,
        Expr::Ident(id) => local_names.contains(id),
        Expr::Binary(BinOp::Add, l, r) => {
            is_pure_non_throwing_append_rhs(l, local_names)
                && is_pure_non_throwing_append_rhs(r, local_names)
        }
        _ => false,
    }
}

/// Combines two proven-string operands with `+`, eagerly folding adjacent string literals
/// (`"a" + "b"` -> `"ab"`, `(x + "a") + "b"` -> `x + "ab"`).
fn combine_string_add(lhs: Expr, rhs: Expr) -> Expr {
    match (lhs, rhs) {
        (Expr::Str(mut a), Expr::Str(b)) => {
            a.push_str(&b);
            Expr::Str(a)
        }
        (Expr::Binary(BinOp::Add, prev, tail), Expr::Str(b))
            if matches!(tail.as_ref(), Expr::Str(_)) =>
        {
            if let Expr::Str(mut a) = *tail {
                a.push_str(&b);
                jsast::binary(BinOp::Add, *prev, Expr::Str(a))
            } else {
                unreachable!()
            }
        }
        (l, r) => jsast::binary(BinOp::Add, l, r),
    }
}

/// Base local identifier of a pure repeatable string-append target (`x` or `x.prop` where `x` is a
/// local variable and `prop != "__proto__"`). Returns `(base_ident, is_member)`.
fn string_append_target_base<'a>(
    target: &'a AssignTarget,
    local_names: &HashSet<String>,
) -> Option<(&'a str, bool)> {
    match target {
        AssignTarget::Ident(x) if local_names.contains(x) => Some((x.as_str(), false)),
        AssignTarget::Member { object, prop } if prop != "__proto__" => {
            if let Expr::Ident(x) = object.as_ref() {
                if local_names.contains(x) {
                    return Some((x.as_str(), true));
                }
            }
            None
        }
        _ => None,
    }
}

/// Updates straight-line `proven_str_locals` tracking after executing `stmt`.
fn update_proven_str_locals_for_stmt(
    stmt: &Stmt,
    local_names: &HashSet<String>,
    proven_str_locals: &mut HashSet<String>,
) {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs))
            if local_names.contains(name) =>
        {
            let is_str = is_proven_string_expr(rhs, proven_str_locals);
            if expr_has_side_effect(rhs) {
                proven_str_locals.clear();
            }
            if is_str {
                proven_str_locals.insert(name.clone());
            } else {
                proven_str_locals.remove(name);
            }
        }
        Stmt::ExprStmt(Expr::CompoundAssign(CompoundOp::Add, AssignTarget::Ident(name), rhs))
            if local_names.contains(name) =>
        {
            let is_str =
                proven_str_locals.contains(name) || is_proven_string_expr(rhs, proven_str_locals);
            if expr_has_side_effect(rhs) {
                proven_str_locals.clear();
            }
            if is_str {
                proven_str_locals.insert(name.clone());
            } else {
                proven_str_locals.remove(name);
            }
        }
        Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) if local_names.contains(name) => {
            let is_str = is_proven_string_expr(rhs, proven_str_locals);
            if expr_has_side_effect(rhs) {
                proven_str_locals.clear();
            }
            if is_str {
                proven_str_locals.insert(name.clone());
            } else {
                proven_str_locals.remove(name);
            }
        }
        Stmt::Comment(_) | Stmt::Loc(_) => {}
        _ => {
            // Conservatively invalidate locals written by control-flow / complex statements.
            let res = visit_local_writes_stmts(std::slice::from_ref(stmt), |name, _, _| {
                proven_str_locals.remove(name);
            });
            if res.has_raw {
                proven_str_locals.clear();
            }
        }
    }
}

fn stmt_list_always_exits(stmts: &[Stmt]) -> bool {
    let Some(last) = stmts.last() else {
        return false;
    };
    match last {
        Stmt::Return(_) | Stmt::Throw(_) | Stmt::Break(_) | Stmt::Continue(_) => true,
        Stmt::Block(b) => stmt_list_always_exits(b),
        Stmt::If(_, tb, Some(eb)) => stmt_list_always_exits(tb) && stmt_list_always_exits(eb),
        _ => false,
    }
}

fn visit_assigned_idents_in_expr(expr: &Expr, mut f: impl FnMut(&str)) {
    struct AssignFinder<F>(F);
    impl<F: FnMut(&str)> Visit for AssignFinder<F> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(AssignTarget::Ident(id), rhs)
                | Expr::CompoundAssign(_, AssignTarget::Ident(id), rhs) => {
                    (self.0)(id);
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    AssignFinder(&mut f).visit_expr(expr);
}

struct StmtFolder<'a> {
    local_names: &'a HashSet<String>,
    local_ids: &'a LocalIdMap<'a>,
    zero_locals: &'a SmallBitSet,
    base_int_locals: &'a SmallBitSet,
    cur_int_locals: SmallBitSet,
    non_int_writes: SmallBitSet,
    /// Union of `pre_loop \ base_int_locals` across all currently enclosing loops; when empty,
    /// `non_int_writes` is never observed and need not be updated.
    enclosing_loop_flow_mask: SmallBitSet,
    /// Locals already proven not written anywhere in an enclosing control-flow subtree, avoiding
    /// repeated O(D·N) write re-walks on nested `While`/`LoopForever`/`Switch`/`Labeled`/`TryCatch`.
    known_unwritten: SmallBitSet,
    /// Union of unchecked `entry \ base_int_locals` across enclosing `Labeled`/`TryCatch` frames
    /// requiring post-fold write tracking (eliminating post-fold `visit_local_writes_stmts` re-walks).
    post_write_interest: SmallBitSet,
    /// Bottom-up accumulated post-fold writes for the current statement/block when
    /// `post_write_interest` is non-empty.
    post_writes: SmallBitSet,
    /// Stashed `(then_writes, else_writes)` for the most recently folded `Stmt::If` when
    /// `post_write_interest` is non-empty, so `visit_block_mut` picks the surviving branch in O(1)
    /// when splicing `if (true)` / `if (false)`.
    last_if_branch_writes: Option<(SmallBitSet, SmallBitSet)>,
    flow_unsafe_locals: &'a SmallBitSet,
    allow_flow_ints: bool,
    immutable_slices: &'a HashSet<String>,
    int_typed_arrays: &'a [u8],
    has_int_typed_arrays: bool,
    changed: bool,
}

impl StmtFolder<'_> {
    #[inline]
    fn can_flow_track_id(&self, id: u32) -> bool {
        self.allow_flow_ints && !self.flow_unsafe_locals.contains(id)
    }

    #[inline]
    fn invalidate_flow_id(&mut self, id: u32) {
        if !self.base_int_locals.contains(id) {
            self.cur_int_locals.remove(id);
            if self.allow_flow_ints {
                self.non_int_writes.insert(id);
            }
        }
    }

    #[inline]
    fn note_post_write_id(&mut self, id: u32) {
        if !self.post_write_interest.is_empty() && self.post_write_interest.contains(id) {
            self.post_writes.insert(id);
        }
    }

    /// Invalidates flow-sensitive bits written inside `stmts` and returns an updated
    /// `known_unwritten` mask if `stmts` was scanned (proving every unwritten local stays unwritten
    /// throughout nested control flow inside `stmts`).
    fn invalidate_flow_writes_in_stmts(&mut self, stmts: &[Stmt]) -> Option<SmallBitSet> {
        if !self.allow_flow_ints
            || !self
                .cur_int_locals
                .has_any_unchecked(self.base_int_locals, &self.known_unwritten)
        {
            return None;
        }
        let n = self.local_ids.len();
        let mut written = SmallBitSet::new(n);
        let local_ids = self.local_ids;
        let res = visit_local_writes_stmts(stmts, |name, _, _| {
            if let Some(id) = local_ids.get(name) {
                written.insert(id);
            }
        });
        if res.has_raw {
            self.cur_int_locals = self.base_int_locals.clone();
            return None;
        }
        self.cur_int_locals.and_not_assign(&written);
        self.cur_int_locals.or_assign(self.base_int_locals);
        let mut next_unwritten = self.known_unwritten.clone();
        next_unwritten.or_complement_of(&written, n);
        Some(next_unwritten)
    }

    /// Folds `expr` under `self.cur_int_locals`, stripping any non-base local mutated inside
    /// `expr` itself so embedded `(x = "foo", 0 + x)` never observes stale flow facts, then
    /// invalidates those mutated locals in `self.cur_int_locals` and records them in
    /// `self.non_int_writes` for enclosing loop-exit soundness.
    fn fold_expr_flow(&mut self, expr: &mut Expr) {
        let zero_ref = self.local_ids.view(self.zero_locals);
        if !self.allow_flow_ints {
            let base_ref = self.local_ids.view(self.base_int_locals);
            self.changed |= fold_expr_with_locals(expr, zero_ref, base_ref, self.immutable_slices);
            return;
        }
        let has_extra = self.cur_int_locals.has_extra_beyond(self.base_int_locals);
        let need_pre_scan = has_extra || !self.enclosing_loop_flow_mask.is_empty();
        let need_post_writes = !self.post_write_interest.is_empty();

        if !need_pre_scan && !need_post_writes {
            let base_ref = self.local_ids.view(self.base_int_locals);
            self.changed |= fold_expr_with_locals(expr, zero_ref, base_ref, self.immutable_slices);
            return;
        }

        let mut pre_post_writes = if need_pre_scan && need_post_writes {
            Some(SmallBitSet::new(self.local_ids.len()))
        } else {
            None
        };
        if need_pre_scan {
            let local_ids = self.local_ids;
            let base = self.base_int_locals;
            let interest = &self.post_write_interest;
            let cur = &mut self.cur_int_locals;
            let non_int = &mut self.non_int_writes;
            visit_assigned_idents_in_expr(expr, |name| {
                if let Some(id) = local_ids.get(name) {
                    if !base.contains(id) {
                        cur.remove(id);
                        non_int.insert(id);
                    }
                    if let Some(pw) = pre_post_writes.as_mut() {
                        if interest.contains(id) {
                            pw.insert(id);
                        }
                    }
                }
            });
        }
        let cur_ref = self.local_ids.view(&self.cur_int_locals);
        let expr_changed = fold_expr_with_locals(expr, zero_ref, cur_ref, self.immutable_slices);
        self.changed |= expr_changed;

        if need_post_writes {
            if let Some(pw) = pre_post_writes.filter(|_| !expr_changed) {
                self.post_writes.or_assign(&pw);
            } else {
                let local_ids = self.local_ids;
                let interest = &self.post_write_interest;
                let post_writes = &mut self.post_writes;
                visit_assigned_idents_in_expr(expr, |name| {
                    if let Some(id) = local_ids.get(name) {
                        if interest.contains(id) {
                            post_writes.insert(id);
                        }
                    }
                });
            }
        }
    }

    fn update_assigned_flow(&mut self, id: u32, rhs: &Expr) {
        self.note_post_write_id(id);
        if self.can_flow_track_id(id)
            && is_guaranteed_int_expr_with_slices(
                rhs,
                self.local_ids.view(&self.cur_int_locals),
                self.immutable_slices,
            )
        {
            self.cur_int_locals.insert(id);
        } else {
            self.invalidate_flow_id(id);
        }
    }

    fn fold_loop_flow(&mut self, cond: Option<&mut Expr>, body: &mut Vec<Stmt>) {
        if let Some(c) = cond.as_deref() {
            if self.allow_flow_ints
                && (self.cur_int_locals.has_extra_beyond(self.base_int_locals)
                    || !self.enclosing_loop_flow_mask.is_empty())
            {
                let local_ids = self.local_ids;
                let base = self.base_int_locals;
                let cur = &mut self.cur_int_locals;
                let non_int = &mut self.non_int_writes;
                visit_assigned_idents_in_expr(c, |name| {
                    if let Some(id) = local_ids.get(name) {
                        if !base.contains(id) {
                            cur.remove(id);
                            non_int.insert(id);
                        }
                    }
                });
            }
        }
        let pre_loop = self.cur_int_locals.clone();
        let prev_unwritten = self.known_unwritten.clone();
        if let Some(next_unwritten) = self.invalidate_flow_writes_in_stmts(body) {
            self.known_unwritten = next_unwritten;
        }
        let loop_entry = self.cur_int_locals.clone();
        let prev_non_int = std::mem::replace(
            &mut self.non_int_writes,
            SmallBitSet::new(self.local_ids.len()),
        );
        let prev_loop_mask = self.enclosing_loop_flow_mask.clone();
        if self.allow_flow_ints {
            let mut pre_extra = pre_loop.clone();
            pre_extra.and_not_assign(self.base_int_locals);
            self.enclosing_loop_flow_mask.or_assign(&pre_extra);
        }
        if let Some(c) = cond {
            self.fold_expr_flow(c);
            self.changed |= unwrap_double_not_cond(c);
        }
        self.visit_block_mut(body);
        self.known_unwritten = prev_unwritten;
        self.enclosing_loop_flow_mask = prev_loop_mask;
        let body_non_int = std::mem::replace(&mut self.non_int_writes, prev_non_int);
        self.cur_int_locals = loop_entry;
        if self.allow_flow_ints {
            let mut preserved = pre_loop;
            preserved.and_not_assign(&body_non_int);
            preserved.and_not_assign(self.flow_unsafe_locals);
            self.cur_int_locals.or_assign(&preserved);
            self.non_int_writes.or_assign(&body_non_int);
        }
    }

    fn fold_post_write_scope(&mut self, entry: &mut SmallBitSet, f: impl FnOnce(&mut Self)) {
        if self.allow_flow_ints
            && entry.has_any_unchecked(self.base_int_locals, &self.known_unwritten)
        {
            let prev_interest = self.post_write_interest.clone();
            let prev_writes = std::mem::replace(
                &mut self.post_writes,
                SmallBitSet::new(self.local_ids.len()),
            );
            let mut extra = entry.clone();
            extra.and_not_assign(self.base_int_locals);
            extra.and_not_assign(&self.known_unwritten);
            self.post_write_interest.or_assign(&extra);
            f(self);
            self.post_write_interest = prev_interest;
            let child_writes = std::mem::replace(&mut self.post_writes, prev_writes);
            self.post_writes.or_assign(&child_writes);
            entry.and_not_assign(&child_writes);
            entry.or_assign(self.base_int_locals);
        } else {
            f(self);
        }
    }

    fn fold_stmt_flow(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Block(b) => self.visit_block_mut(b),
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                let target_id = self.local_ids.get(name);
                self.fold_expr_flow(rhs);
                if let Some(id) = target_id {
                    self.update_assigned_flow(id, rhs);
                }
            }
            Stmt::ExprStmt(Expr::CompoundAssign(op, AssignTarget::Ident(name), rhs)) => {
                let op = *op;
                let target_id = self.local_ids.get(name);
                let was_int = target_id.is_some_and(|id| self.cur_int_locals.contains(id));
                self.fold_expr_flow(rhs);
                if let Some(id) = target_id {
                    self.note_post_write_id(id);
                    if matches!(op, CompoundOp::Add | CompoundOp::Sub)
                        && was_int
                        && self.can_flow_track_id(id)
                        && is_guaranteed_int_expr_with_slices(
                            rhs,
                            self.local_ids.view(&self.cur_int_locals),
                            self.immutable_slices,
                        )
                    {
                        self.cur_int_locals.insert(id);
                    } else {
                        self.invalidate_flow_id(id);
                    }
                }
            }
            Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                let target_id = self.local_ids.get(name);
                self.fold_expr_flow(rhs);
                if let Some(id) = target_id {
                    self.update_assigned_flow(id, rhs);
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls.iter_mut() {
                    let target_id = self.local_ids.get(name);
                    if let Some(rhs) = init {
                        self.fold_expr_flow(rhs);
                        if let Some(id) = target_id {
                            self.update_assigned_flow(id, rhs);
                        }
                    } else if let Some(id) = target_id {
                        self.note_post_write_id(id);
                        self.invalidate_flow_id(id);
                    }
                }
            }
            Stmt::If(cond, tb, eb) => {
                self.fold_expr_flow(cond);
                self.changed |= unwrap_double_not_cond(cond);
                let entry = self.cur_int_locals.clone();
                let track_post = !self.post_write_interest.is_empty();
                let prev_writes = track_post.then(|| {
                    std::mem::replace(
                        &mut self.post_writes,
                        SmallBitSet::new(self.local_ids.len()),
                    )
                });
                self.visit_block_mut(tb);
                let then_writes = track_post.then(|| {
                    std::mem::replace(
                        &mut self.post_writes,
                        SmallBitSet::new(self.local_ids.len()),
                    )
                });
                let after_then = std::mem::replace(&mut self.cur_int_locals, entry.clone());
                let then_exits = stmt_list_always_exits(tb);
                if let Some(else_b) = eb {
                    self.visit_block_mut(else_b);
                    let else_exits = stmt_list_always_exits(else_b);
                    if then_exits && !else_exits {
                        // Keep `self.cur_int_locals` from `else_b`.
                    } else if !then_exits && else_exits {
                        self.cur_int_locals = after_then;
                    } else {
                        self.cur_int_locals.and_assign(&after_then);
                        self.cur_int_locals.or_assign(self.base_int_locals);
                    }
                } else if then_exits {
                    self.cur_int_locals = entry;
                } else {
                    self.cur_int_locals.and_assign(&after_then);
                    self.cur_int_locals.or_assign(self.base_int_locals);
                }
                if let (Some(prev_w), Some(tw)) = (prev_writes, then_writes) {
                    let ew = std::mem::replace(&mut self.post_writes, prev_w);
                    self.post_writes.or_assign(&tw);
                    self.post_writes.or_assign(&ew);
                    self.last_if_branch_writes = Some((tw, ew));
                }
            }
            Stmt::While(cond, body) => self.fold_loop_flow(Some(cond), body),
            Stmt::LoopForever(body) => self.fold_loop_flow(None, body),
            Stmt::Labeled(_, inner) => {
                let mut entry = self.cur_int_locals.clone();
                self.fold_post_write_scope(&mut entry, |s| s.visit_stmt_mut(inner));
                self.cur_int_locals = entry;
            }
            Stmt::Switch(disc, cases) => {
                self.fold_expr_flow(disc);
                let prev_unwritten = self.known_unwritten.clone();
                if self.allow_flow_ints
                    && self
                        .cur_int_locals
                        .has_any_unchecked(self.base_int_locals, &self.known_unwritten)
                {
                    let n = self.local_ids.len();
                    let mut written = SmallBitSet::new(n);
                    let mut any_raw = false;
                    let local_ids = self.local_ids;
                    for case in cases.iter() {
                        for t in case.tests() {
                            visit_assigned_idents_in_expr(t, |name| {
                                if let Some(id) = local_ids.get(name) {
                                    written.insert(id);
                                }
                            });
                        }
                        let res = visit_local_writes_stmts(case.body(), |name, _, _| {
                            if let Some(id) = local_ids.get(name) {
                                written.insert(id);
                            }
                        });
                        any_raw |= res.has_raw;
                    }
                    if any_raw {
                        self.cur_int_locals = self.base_int_locals.clone();
                    } else {
                        self.cur_int_locals.and_not_assign(&written);
                        self.cur_int_locals.or_assign(self.base_int_locals);
                        self.known_unwritten.or_complement_of(&written, n);
                    }
                }
                let switch_entry = self.cur_int_locals.clone();
                for case in cases.iter_mut() {
                    for t in case.tests_mut() {
                        self.fold_expr_flow(t);
                    }
                    self.cur_int_locals = switch_entry.clone();
                    self.visit_block_mut(case.body_mut());
                }
                self.known_unwritten = prev_unwritten;
                self.cur_int_locals = switch_entry;
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                let mut entry = self.cur_int_locals.clone();
                self.fold_post_write_scope(&mut entry, |s| s.visit_block_mut(body));
                if let Some(bid) = self.local_ids.get(binding) {
                    self.note_post_write_id(bid);
                }
                self.cur_int_locals = entry.clone();
                self.fold_post_write_scope(&mut entry, |s| s.visit_block_mut(handler));
                self.cur_int_locals = entry;
            }
            Stmt::ExprStmt(e) | Stmt::Throw(e) => self.fold_expr_flow(e),
            Stmt::Return(Some(e)) => self.fold_expr_flow(e),
            Stmt::Let(name, None) => {
                if let Some(id) = self.local_ids.get(name) {
                    self.note_post_write_id(id);
                    self.invalidate_flow_id(id);
                }
            }
            Stmt::Return(None)
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => {}
        }
    }
}

impl StmtFolder<'_> {
    fn record_post_writes_in_stmts(&mut self, stmts: &[Stmt]) {
        if self.post_write_interest.is_empty() {
            return;
        }
        let local_ids = self.local_ids;
        let interest = &self.post_write_interest;
        let post_writes = &mut self.post_writes;
        visit_local_writes_stmts(stmts, |name, _, _| {
            if let Some(id) = local_ids.get(name) {
                if interest.contains(id) {
                    post_writes.insert(id);
                }
            }
        });
    }

    fn try_merge_adjacent_string_append(
        &mut self,
        stmts: &mut Vec<Stmt>,
        i: usize,
        proven_str_locals: &HashSet<String>,
    ) -> bool {
        if i + 1 >= stmts.len() {
            return false;
        }
        match &stmts[i] {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(x), e0))
                if self.local_names.contains(x) =>
            {
                let can_merge = matches!(
                    &stmts[i + 1],
                    Stmt::ExprStmt(Expr::CompoundAssign(
                        CompoundOp::Add,
                        AssignTarget::Ident(x2),
                        e1,
                    )) if x2 == x
                        && is_pure_non_throwing_append_rhs(e1, self.local_names)
                        && !expr_reads_ident(e1, x)
                        && (is_proven_string_expr(e0, proven_str_locals)
                            || is_proven_string_expr(e1, proven_str_locals))
                );
                if !can_merge {
                    return false;
                }
                let next = stmts.remove(i + 1);
                let Stmt::ExprStmt(Expr::CompoundAssign(CompoundOp::Add, _, e1)) = next else {
                    unreachable!()
                };
                if let Stmt::ExprStmt(Expr::Assign(_, e0_mut)) = &mut stmts[i] {
                    let prev_e0 = std::mem::replace(e0_mut.as_mut(), Expr::Undefined);
                    let mut combined = combine_string_add(prev_e0, *e1);
                    fold_expr_with_locals(
                        &mut combined,
                        self.local_ids.view(self.zero_locals),
                        self.local_ids.view(&self.cur_int_locals),
                        self.immutable_slices,
                    );
                    *e0_mut.as_mut() = combined;
                }
                self.changed = true;
                true
            }
            Stmt::ExprStmt(Expr::CompoundAssign(CompoundOp::Add, t1, e1))
                if !expr_has_side_effect(e1) =>
            {
                let can_merge = string_append_target_base(t1, self.local_names).is_some_and(
                    |(base, is_member)| {
                        matches!(
                            &stmts[i + 1],
                            Stmt::ExprStmt(Expr::CompoundAssign(CompoundOp::Add, t2, e2))
                                if t2 == t1
                                    && !expr_has_side_effect(e2)
                                    && !expr_reads_ident(e2, base)
                                    && (!is_member
                                        || is_pure_non_throwing_append_rhs(
                                            e2,
                                            self.local_names,
                                        ))
                                    && (is_proven_string_expr(e1, proven_str_locals)
                                        || (!is_member
                                            && proven_str_locals.contains(base)
                                            && is_proven_string_expr(e2, proven_str_locals)))
                        )
                    },
                );
                if !can_merge {
                    return false;
                }
                let next = stmts.remove(i + 1);
                let Stmt::ExprStmt(Expr::CompoundAssign(CompoundOp::Add, _, e2)) = next else {
                    unreachable!()
                };
                if let Stmt::ExprStmt(Expr::CompoundAssign(CompoundOp::Add, _, e1_mut)) =
                    &mut stmts[i]
                {
                    let prev_e1 = std::mem::replace(e1_mut.as_mut(), Expr::Undefined);
                    let mut combined = combine_string_add(prev_e1, *e2);
                    fold_expr_with_locals(
                        &mut combined,
                        self.local_ids.view(self.zero_locals),
                        self.local_ids.view(&self.cur_int_locals),
                        self.immutable_slices,
                    );
                    *e1_mut.as_mut() = combined;
                }
                self.changed = true;
                true
            }
            _ => false,
        }
    }

    fn try_fold_trailing_rc_stmt(&mut self, stmts: &mut Vec<Stmt>, i: usize) -> bool {
        let Stmt::ExprStmt(Expr::Assign(AssignTarget::Member { object, prop }, rhs)) = &stmts[i]
        else {
            return false;
        };
        if i == 0 || prop != "$rc" || !is_one_num(rhs) {
            return false;
        }
        let Expr::Ident(var) = object.as_ref() else {
            return false;
        };
        let var_name = var.clone();
        if try_fold_trailing_rc_init(&mut stmts[..i], &var_name, self.local_names) {
            stmts.remove(i);
            self.changed = true;
            return true;
        }
        false
    }
}

impl VisitMut for StmtFolder<'_> {
    fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
        let mut proven_str_locals: HashSet<String> = HashSet::new();
        let track_post = !self.post_write_interest.is_empty();
        let mut i = 0;
        while i < stmts.len() {
            self.last_if_branch_writes = None;
            let saved_block_writes = track_post.then(|| {
                std::mem::replace(
                    &mut self.post_writes,
                    SmallBitSet::new(self.local_ids.len()),
                )
            });
            self.visit_stmt_mut(&mut stmts[i]);
            let stmt_writes =
                saved_block_writes.map(|prev| std::mem::replace(&mut self.post_writes, prev));
            match &stmts[i] {
                // Eliminate no-op local self-assignments `x = x;` (exposing empty `then`/`else`
                // arms such as `if (x < y) { x = x; } else x = y;`).
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(a), rhs)) if matches!(rhs.as_ref(), Expr::Ident(b) if a == b && self.local_names.contains(a)) =>
                {
                    stmts.remove(i);
                    self.changed = true;
                    continue;
                }
                Stmt::Switch(disc, cases) => {
                    if let Some(inlined) = try_fold_constant_switch(disc, cases) {
                        let count = inlined.len();
                        stmts.splice(i..=i, inlined);
                        self.changed = true;
                        self.record_post_writes_in_stmts(&stmts[i..i + count]);
                        for s in &stmts[i..i + count] {
                            update_proven_str_locals_for_stmt(
                                s,
                                self.local_names,
                                &mut proven_str_locals,
                            );
                        }
                        i += count;
                        continue;
                    }
                }
                Stmt::If(Expr::Bool(_), _, _) => {
                    let taken = std::mem::replace(&mut stmts[i], Stmt::Block(Vec::new()));
                    let Stmt::If(Expr::Bool(b), then_b, else_b) = taken else {
                        unreachable!()
                    };
                    if let Some((tw, ew)) = self.last_if_branch_writes.take() {
                        self.post_writes.or_assign(if b { &tw } else { &ew });
                    }
                    let replacement = if b {
                        then_b
                    } else {
                        else_b.unwrap_or_default()
                    };
                    let count = replacement.len();
                    stmts.splice(i..=i, replacement);
                    self.changed = true;
                    for s in &stmts[i..i + count] {
                        update_proven_str_locals_for_stmt(
                            s,
                            self.local_names,
                            &mut proven_str_locals,
                        );
                    }
                    i += count;
                    continue;
                }
                Stmt::If(cond, then_b, else_b)
                    if then_b.is_empty() && else_b.as_ref().is_none_or(Vec::is_empty) =>
                {
                    if expr_has_side_effect(cond) {
                        if let Some(sw) = stmt_writes {
                            self.post_writes.or_assign(&sw);
                        }
                        let taken = std::mem::replace(&mut stmts[i], Stmt::Block(Vec::new()));
                        let Stmt::If(cond, _, _) = taken else {
                            unreachable!()
                        };
                        stmts[i] = Stmt::ExprStmt(cond);
                        update_proven_str_locals_for_stmt(
                            &stmts[i],
                            self.local_names,
                            &mut proven_str_locals,
                        );
                        self.changed = true;
                        i += 1;
                    } else {
                        stmts.remove(i);
                        self.changed = true;
                    }
                    continue;
                }
                Stmt::If(_, then_b, Some(else_b)) if then_b.is_empty() && !else_b.is_empty() => {
                    let taken = std::mem::replace(&mut stmts[i], Stmt::Block(Vec::new()));
                    let Stmt::If(cond, _, Some(else_b)) = taken else {
                        unreachable!()
                    };
                    let mut neg = negate_bool_expr(&cond);
                    fold_expr_with_locals(
                        &mut neg,
                        self.local_ids.view(self.zero_locals),
                        self.local_ids.view(&self.cur_int_locals),
                        self.immutable_slices,
                    );
                    unwrap_double_not_cond(&mut neg);
                    stmts[i] = Stmt::If(neg, else_b, None);
                    self.changed = true;
                    continue;
                }
                Stmt::If(_, _, Some(else_b)) if else_b.is_empty() => {
                    if let Stmt::If(_, _, eb) = &mut stmts[i] {
                        *eb = None;
                    }
                    self.changed = true;
                    continue;
                }
                Stmt::If(cond, then_b, Some(else_b)) => {
                    if can_fold_identical_branch_if(cond, then_b, else_b, self.local_names) {
                        let taken = std::mem::replace(&mut stmts[i], Stmt::Block(Vec::new()));
                        let Stmt::If(_, then_b, Some(_)) = taken else {
                            unreachable!()
                        };
                        stmts.splice(i..=i, then_b);
                        self.changed = true;
                        continue;
                    }
                    if let Some(folded) =
                        try_fold_duplicate_strict_eq_if(&stmts[i], self.local_names)
                    {
                        stmts[i] = folded;
                        self.changed = true;
                        continue;
                    }
                }
                // Fold `v = { ... }; v.$rc = 1;` (and dominating multi-branch joins) into
                // `v = { $rc: 1, ... };` so intrusive `$rc` stays an in-object V8 property.
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Member { prop, .. }, _))
                    if i > 0 && prop == "$rc" =>
                {
                    if self.try_fold_trailing_rc_stmt(stmts, i) {
                        continue;
                    }
                }
                // Merge adjacent identical early-exit `if` guards:
                // `if (c1) { throw/return ... } if (c2) { throw/return ... }` -> `if (c1 || c2) { ... }`.
                Stmt::If(_, then1, None)
                    if i + 1 < stmts.len()
                        && matches!(then1.as_slice(), [Stmt::Throw(_) | Stmt::Return(_)])
                        && matches!(&stmts[i + 1], Stmt::If(_, then2, None) if then2 == then1) =>
                {
                    let next = stmts.remove(i + 1);
                    let Stmt::If(c2, _, None) = next else {
                        unreachable!()
                    };
                    if let Stmt::If(c1, _, None) = &mut stmts[i] {
                        let prev_c1 = std::mem::replace(c1, Expr::Undefined);
                        let mut combined = jsast::binary(BinOp::Or, prev_c1, c2);
                        fold_expr_with_locals(
                            &mut combined,
                            self.local_ids.view(self.zero_locals),
                            self.local_ids.view(&self.cur_int_locals),
                            self.immutable_slices,
                        );
                        *c1 = combined;
                    }
                    self.changed = true;
                    continue;
                }
                // Coalesce `x = e0; x += e1;` -> `x = e0 + e1;` and consecutive string appends
                // `t += e1; t += e2;` -> `t += e1 + e2;` when string concatenation is proven.
                Stmt::ExprStmt(
                    Expr::Assign(AssignTarget::Ident(_), _)
                    | Expr::CompoundAssign(CompoundOp::Add, _, _),
                ) if i + 1 < stmts.len() => {
                    if self.try_merge_adjacent_string_append(stmts, i, &proven_str_locals) {
                        continue;
                    }
                }
                _ => {}
            }
            if let Some(sw) = stmt_writes {
                self.post_writes.or_assign(&sw);
            }
            update_proven_str_locals_for_stmt(&stmts[i], self.local_names, &mut proven_str_locals);
            i += 1;
        }
    }

    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if matches!(stmt, Stmt::FunctionDecl { .. }) {
            return;
        }
        self.fold_stmt_flow(stmt);
        if self.has_int_typed_arrays {
            if let Stmt::ExprStmt(expr) = stmt {
                let zero_ref = self.local_ids.view(self.zero_locals);
                let cur_ref = self.local_ids.view(&self.cur_int_locals);
                match expr {
                    Expr::Assign(..) => {
                        self.changed |= simplify_typed_array_store_ushr(
                            expr,
                            self.local_ids,
                            self.int_typed_arrays,
                            zero_ref,
                            cur_ref,
                            self.immutable_slices,
                        );
                    }
                    Expr::Seq(items) => {
                        for item in items {
                            self.changed |= simplify_typed_array_store_ushr(
                                item,
                                self.local_ids,
                                self.int_typed_arrays,
                                zero_ref,
                                cur_ref,
                                self.immutable_slices,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        self.fold_expr_flow(expr);
    }
}

fn fold_stmt(stmt: &mut Stmt, local_names: &HashSet<String>) -> bool {
    let empty_slices = HashSet::new();
    let local_ids = LocalIdMap::empty();
    let empty_bits = SmallBitSet::empty_inline();
    let mut folder = StmtFolder {
        local_names,
        local_ids: &local_ids,
        zero_locals: &empty_bits,
        base_int_locals: &empty_bits,
        cur_int_locals: SmallBitSet::empty_inline(),
        non_int_writes: SmallBitSet::empty_inline(),
        enclosing_loop_flow_mask: SmallBitSet::empty_inline(),
        known_unwritten: SmallBitSet::empty_inline(),
        post_write_interest: SmallBitSet::empty_inline(),
        post_writes: SmallBitSet::empty_inline(),
        last_if_branch_writes: None,
        flow_unsafe_locals: &empty_bits,
        allow_flow_ints: false,
        immutable_slices: &empty_slices,
        int_typed_arrays: &[],
        has_int_typed_arrays: false,
        changed: false,
    };
    folder.visit_stmt_mut(stmt);
    folder.changed
}

#[cfg(test)]
pub(super) fn fold_stmt_list_with_hint(
    stmts: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
    known_has_int_typed_array_new: Option<bool>,
) -> bool {
    let empty = HashSet::new();
    fold_stmt_list_with_slices(stmts, local_names, known_has_int_typed_array_new, &empty)
}

pub(super) fn fold_stmt_list_with_slices(
    stmts: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
    known_has_int_typed_array_new: Option<bool>,
    immutable_slices: &HashSet<String>,
) -> bool {
    let local_ids = LocalIdMap::new(local_names);
    let prescan = fused_fold_prescan(
        stmts,
        &local_ids,
        local_names,
        known_has_int_typed_array_new,
        immutable_slices,
    );
    let n = local_ids.len();
    let cur_int_locals = prescan.base_int_locals.clone();
    let mut folder = StmtFolder {
        local_names,
        local_ids: &local_ids,
        zero_locals: &prescan.zero_locals,
        base_int_locals: &prescan.base_int_locals,
        cur_int_locals,
        non_int_writes: SmallBitSet::new(n),
        enclosing_loop_flow_mask: SmallBitSet::new(n),
        known_unwritten: SmallBitSet::new(n),
        post_write_interest: SmallBitSet::new(n),
        post_writes: SmallBitSet::new(n),
        last_if_branch_writes: None,
        flow_unsafe_locals: &prescan.flow_unsafe_locals,
        allow_flow_ints: n > 0 && !prescan.has_raw,
        immutable_slices,
        int_typed_arrays: &prescan.int_typed_arrays,
        has_int_typed_arrays: prescan.has_int_typed_arrays,
        changed: false,
    };
    folder.visit_block_mut(stmts);
    folder.changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opts::EcmaTarget;

    fn fold_str(mut expr: Expr) -> String {
        fold_expr(&mut expr);
        jsast::expr_to_string(&expr)
    }

    fn imul(a: Expr, b: Expr) -> Expr {
        jsast::call(jsast::member(jsast::id("Math"), "imul"), vec![a, b])
    }

    fn num_bigint_as(method: &str, bits: f64, v: Expr) -> Expr {
        jsast::call(
            jsast::id("Number"),
            vec![jsast::call(
                jsast::member(jsast::id("BigInt"), method),
                vec![jsast::num(bits), v],
            )],
        )
    }

    #[test]
    fn folds_math_imul_zero_one_neg_one_and_preserves_side_effects() {
        // `Math.imul(0, e) + Math.imul(t, v) + Math.imul(c, 0)` (foldhash pattern).
        let hash_sum = jsast::binary(
            BinOp::Add,
            jsast::binary(
                BinOp::Add,
                imul(jsast::num(0), jsast::id("e")),
                imul(jsast::id("t"), jsast::id("v")),
            ),
            imul(jsast::id("c"), jsast::num(0)),
        );
        assert_eq!(fold_str(hash_sum), "Math.imul(t, v)");

        // Impure operand must NOT be dropped by `Math.imul(0, f())`.
        let impure = imul(jsast::num(0), jsast::call(jsast::id("f"), vec![]));
        assert_eq!(fold_str(impure), "Math.imul(0, f())");

        // `Math.imul(1, x)` -> `x | 0`, `Math.imul(-1, x)` -> `-x | 0`.
        assert_eq!(fold_str(imul(jsast::num(1), jsast::id("x"))), "x | 0");
        assert_eq!(fold_str(imul(jsast::num(-1), jsast::id("x"))), "-x | 0");
        assert_eq!(
            fold_str(imul(jsast::num(1), imul(jsast::id("a"), jsast::id("b")))),
            "Math.imul(a, b)"
        );
    }

    #[test]
    fn folds_truthy_array_object_or_and_const_bigint_bitwise() {
        // `[] || []` -> `[]`, `{ a: 1 } || fallback` -> `{ a: 1 }`.
        assert_eq!(
            fold_str(jsast::binary(
                BinOp::Or,
                jsast::array(Vec::new()),
                jsast::array(Vec::new())
            )),
            "[]"
        );
        assert_eq!(
            fold_str(jsast::binary(
                BinOp::Or,
                jsast::object_of(vec![("a", jsast::num(1))]),
                jsast::id("fallback")
            )),
            "{ a: 1 }"
        );
        assert_eq!(
            fold_str(jsast::binary(BinOp::Or, Expr::Null, jsast::id("fallback"))),
            "fallback"
        );
        assert_eq!(
            fold_str(jsast::binary(
                BinOp::Or,
                Expr::Undefined,
                jsast::id("fallback")
            )),
            "fallback"
        );

        // `BigInt(64) & 127n` -> `64n` (and prints `BigInt("64")` under ES2018).
        let mut bi_mask = jsast::binary(
            BinOp::BitAnd,
            jsast::call(jsast::id("BigInt"), vec![jsast::num(64)]),
            jsast::bigint(127),
        );
        fold_expr(&mut bi_mask);
        assert_eq!(jsast::expr_to_string(&bi_mask), "64n");
        assert_eq!(
            jsast::expr_to_string_styled_for_target(
                &bi_mask,
                jsast::Style::Readable,
                EcmaTarget::Es2020
            ),
            "64n"
        );
        assert_eq!(
            jsast::expr_to_string_styled_for_target(
                &bi_mask,
                jsast::Style::Readable,
                EcmaTarget::Es2018
            ),
            "BigInt(\"64\")"
        );
        assert_eq!(
            fold_str(jsast::binary(
                BinOp::BitAnd,
                jsast::call(jsast::id("BigInt"), vec![jsast::num(200)]),
                jsast::bigint(127)
            )),
            "72n"
        );
        assert_eq!(
            fold_str(jsast::binary(
                BinOp::BitOr,
                jsast::call(jsast::id("BigInt"), vec![jsast::num(3)]),
                jsast::bigint(4)
            )),
            "7n"
        );
        assert_eq!(
            fold_str(jsast::binary(
                BinOp::BitXor,
                jsast::call(jsast::id("BigInt"), vec![jsast::num(5)]),
                jsast::bigint(3)
            )),
            "6n"
        );
    }

    #[test]
    fn folds_redundant_int32_coercion_on_number_bigint_as_n() {
        // `Number(BigInt.asIntN(32, f)) | 0` -> `Number(BigInt.asIntN(32, f))`.
        assert_eq!(
            fold_str(jsast::binary(
                BinOp::BitOr,
                num_bigint_as("asIntN", 32.0, jsast::id("f")),
                jsast::num(0)
            )),
            "Number(BigInt.asIntN(32, f))"
        );
        // `Number(BigInt.asUintN(32, f)) >>> 0` -> `Number(BigInt.asUintN(32, f))`.
        assert_eq!(
            fold_str(jsast::binary(
                BinOp::UShr,
                num_bigint_as("asUintN", 32.0, jsast::id("f")),
                jsast::num(0)
            )),
            "Number(BigInt.asUintN(32, f))"
        );
        // `Number(BigInt.asUintN(31, f)) | 0` is already in `[0, 2^31 - 1]` -> strips `| 0`.
        assert_eq!(
            fold_str(jsast::binary(
                BinOp::BitOr,
                num_bigint_as("asUintN", 31.0, jsast::id("f")),
                jsast::num(0)
            )),
            "Number(BigInt.asUintN(31, f))"
        );
        // Soundness: signed 32-bit `asIntN(32, f) >>> 0` and unsigned 32-bit `asUintN(32, f) | 0`
        // MUST keep their coercions!
        assert_eq!(
            fold_str(jsast::binary(
                BinOp::UShr,
                num_bigint_as("asIntN", 32.0, jsast::id("f")),
                jsast::num(0)
            )),
            "Number(BigInt.asIntN(32, f)) >>> 0"
        );
        assert_eq!(
            fold_str(jsast::binary(
                BinOp::BitOr,
                num_bigint_as("asUintN", 32.0, jsast::id("f")),
                jsast::num(0)
            )),
            "Number(BigInt.asUintN(32, f)) | 0"
        );
    }

    #[test]
    fn folds_sfp_array_index_zero_add_sub_wraps_str_length_and_tail_slice() {
        // 1. `[__rt.sfp(l, e), __rt.sfp(e === 0 ? l : { $b: l.$b, $o: l.$o + e }, J - e >>> 0)][0]`
        use super::super::super::ast_util::call_rt;
        use mires_jsast::ptr;
        let offset_l = jsast::cond(
            jsast::binary(BinOp::StrictEq, jsast::id("e"), Expr::Num(0.0)),
            jsast::id("l"),
            ptr::slot(
                ptr::slot_buf(jsast::id("l")),
                jsast::binary(BinOp::Add, ptr::slot_off(jsast::id("l")), jsast::id("e")),
            ),
        );
        let mut sfp_idx = jsast::index(
            jsast::array(vec![
                call_rt(ShimHelper::Sfp, vec![jsast::id("l"), jsast::id("e")]),
                call_rt(
                    ShimHelper::Sfp,
                    vec![
                        offset_l,
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Sub, jsast::id("J"), jsast::id("e")),
                            Expr::Num(0.0),
                        ),
                    ],
                ),
            ]),
            Expr::Num(0.0),
        );
        assert!(fold_expr(&mut sfp_idx));
        assert_eq!(jsast::expr_to_string(&sfp_idx), "__rt.sfp(l, e)");

        // Spread and impure siblings must NOT fold.
        let mut spread_idx = jsast::index(
            jsast::array_with_elems(vec![
                ArgOrElem::Spread(jsast::id("a")),
                ArgOrElem::Value(jsast::id("b")),
            ]),
            Expr::Num(0.0),
        );
        assert!(!fold_expr(&mut spread_idx));
        let mut impure_idx = jsast::index(
            jsast::array(vec![
                jsast::id("a"),
                jsast::call(jsast::id("side_effect"), Vec::new()),
            ]),
            Expr::Num(0.0),
        );
        assert!(!fold_expr(&mut impure_idx));

        // 2. `0 + (x | 0) >>> 0`, `(x | 0) - 0 >>> 0`, `0 + (x >>> 0) | 0`.
        let x_i32 = jsast::binary(BinOp::BitOr, jsast::id("x"), Expr::Num(0.0));
        let x_u32 = jsast::binary(BinOp::UShr, jsast::id("x"), Expr::Num(0.0));
        let mut add0_ushr = jsast::binary(
            BinOp::UShr,
            jsast::binary(BinOp::Add, Expr::Num(0.0), x_i32.clone()),
            Expr::Num(0.0),
        );
        assert!(fold_expr(&mut add0_ushr));
        assert_eq!(jsast::expr_to_string(&add0_ushr), "x >>> 0");

        let mut sub0_ushr = jsast::binary(
            BinOp::UShr,
            jsast::binary(BinOp::Sub, x_i32, Expr::Num(0.0)),
            Expr::Num(0.0),
        );
        assert!(fold_expr(&mut sub0_ushr));
        assert_eq!(jsast::expr_to_string(&sub0_ushr), "x >>> 0");

        let mut add0_or = jsast::binary(
            BinOp::BitOr,
            jsast::binary(BinOp::Add, Expr::Num(0.0), x_u32),
            Expr::Num(0.0),
        );
        assert!(fold_expr(&mut add0_or));
        assert_eq!(jsast::expr_to_string(&add0_or), "x | 0");

        // 3. `"+".length` -> `1`, `"+".charCodeAt(0)` -> `43`.
        let mut str_len = jsast::member(jsast::string("+"), "length");
        assert!(fold_expr(&mut str_len));
        assert_eq!(str_len, Expr::Num(1.0));

        let mut str_cc = jsast::method_call(jsast::string("+"), "charCodeAt", vec![Expr::Num(0.0)]);
        assert!(fold_expr(&mut str_cc));
        assert_eq!(str_cc, Expr::Num(43.0));

        // 4. `d.slice(k >>> 0, (k >>> 0) + (d.length - (k >>> 0) >>> 0) >>> 0)` -> `d.slice(k >>> 0)`.
        let k_u32 = jsast::binary(BinOp::UShr, jsast::id("k"), Expr::Num(0.0));
        let tail_end = jsast::binary(
            BinOp::UShr,
            jsast::binary(
                BinOp::Add,
                k_u32.clone(),
                jsast::binary(
                    BinOp::UShr,
                    jsast::binary(
                        BinOp::Sub,
                        jsast::member(jsast::id("d"), "length"),
                        k_u32.clone(),
                    ),
                    Expr::Num(0.0),
                ),
            ),
            Expr::Num(0.0),
        );
        let mut tail_slice = jsast::method_call(jsast::id("d"), "slice", vec![k_u32, tail_end]);
        assert!(fold_expr(&mut tail_slice));
        assert_eq!(jsast::expr_to_string(&tail_slice), "d.slice(k >>> 0)");
    }

    #[test]
    fn does_not_fold_unproven_numeric_or_bigint_bitwise() {
        // Unknown `Ident` / `Member` may be string, NaN, undefined, or BigInt -> must NOT fold.
        let mut unk_add_ushr = jsast::binary(
            BinOp::UShr,
            jsast::binary(BinOp::Add, Expr::Num(0.0), jsast::id("x")),
            Expr::Num(0.0),
        );
        assert!(!fold_expr(&mut unk_add_ushr));

        let mut unk_mem_or = jsast::binary(
            BinOp::BitOr,
            jsast::binary(
                BinOp::Add,
                Expr::Num(0.0),
                jsast::member(jsast::id("p"), "$o"),
            ),
            Expr::Num(0.0),
        );
        assert!(!fold_expr(&mut unk_mem_or));

        let mut unk_idx = jsast::index(
            jsast::id("arr"),
            jsast::binary(BinOp::Add, Expr::Num(0.0), jsast::id("x")),
        );
        assert!(!fold_expr(&mut unk_idx));

        let unk_tail_end = jsast::binary(
            BinOp::UShr,
            jsast::binary(
                BinOp::Add,
                jsast::id("k"),
                jsast::binary(
                    BinOp::UShr,
                    jsast::binary(
                        BinOp::Sub,
                        jsast::member(jsast::id("d"), "length"),
                        jsast::id("k"),
                    ),
                    Expr::Num(0.0),
                ),
            ),
            Expr::Num(0.0),
        );
        let mut unk_tail_slice =
            jsast::method_call(jsast::id("d"), "slice", vec![jsast::id("k"), unk_tail_end]);
        assert!(!fold_expr(&mut unk_tail_slice));

        // Unproven bitwise ops could operate on BigInt -> NOT proven i32/int.
        for expr in [
            Expr::Unary(UnOp::BitNot, Box::new(jsast::id("a"))),
            jsast::binary(BinOp::BitAnd, jsast::id("a"), jsast::id("b")),
            jsast::binary(BinOp::BitOr, jsast::id("a"), jsast::id("b")),
            jsast::binary(BinOp::BitXor, jsast::id("a"), jsast::id("b")),
            jsast::binary(BinOp::Shl, jsast::id("a"), jsast::id("b")),
            jsast::binary(BinOp::Shr, jsast::id("a"), jsast::id("b")),
        ] {
            assert!(
                !is_already_i32_expr(&expr),
                "unproven bitwise must not be i32: {}",
                jsast::expr_to_string(&expr)
            );
            assert!(
                !is_guaranteed_int_expr(&expr),
                "unproven bitwise must not be guaranteed int: {}",
                jsast::expr_to_string(&expr)
            );
        }

        // Proven numeric bitwise ops stay classified as i32/int.
        for expr in [
            Expr::Unary(
                UnOp::BitNot,
                Box::new(jsast::binary(BinOp::UShr, jsast::id("a"), Expr::Num(0.0))),
            ),
            jsast::binary(BinOp::BitAnd, jsast::id("a"), Expr::Num(255.0)),
            jsast::binary(BinOp::BitOr, jsast::id("a"), Expr::Num(0.0)),
            jsast::binary(
                BinOp::BitXor,
                jsast::binary(BinOp::UShr, jsast::id("a"), Expr::Num(0.0)),
                jsast::id("b"),
            ),
        ] {
            assert!(is_already_i32_expr(&expr));
            assert!(is_guaranteed_int_expr(&expr));
        }
    }

    #[test]
    fn folds_resolve_addr_below_4096_and_nested_slice_from_parts() {
        let rt_call = |helper: ShimHelper, args: Vec<Expr>| {
            jsast::call(jsast::member(jsast::id("__rt"), helper.name()), args)
        };

        // 1. `__rt.resolve_addr(const < 4096, size)` -> `const`.
        let mut dangling = rt_call(
            ShimHelper::ResolveAddr,
            vec![Expr::Num(8.0), Expr::Num(8.0)],
        );
        assert!(fold_expr(&mut dangling));
        assert_eq!(dangling, Expr::Num(8.0));

        let mut zero = rt_call(
            ShimHelper::ResolveAddr,
            vec![Expr::Num(0.0), Expr::Num(4.0)],
        );
        assert!(fold_expr(&mut zero));
        assert_eq!(zero, Expr::Num(0.0));

        let mut fn_dangling = rt_call(ShimHelper::ResolveFnAddr, vec![Expr::Num(8.0)]);
        assert!(fold_expr(&mut fn_dangling));
        assert_eq!(fn_dangling, Expr::Num(8.0));

        let mut fn_live = rt_call(ShimHelper::ResolveFnAddr, vec![Expr::Num(4096.0)]);
        assert!(!fold_expr(&mut fn_live));
        assert!(jsast::expr_to_string(&fn_live).contains("resolve_fn_addr"));

        // 2. Boundary: `>= 4096` and side-effecting size MUST NOT fold.
        let mut live = rt_call(
            ShimHelper::ResolveAddr,
            vec![Expr::Num(4096.0), Expr::Num(4.0)],
        );
        assert!(!fold_expr(&mut live));
        assert!(jsast::expr_to_string(&live).contains("resolve_addr"));

        let mut side_sz = rt_call(
            ShimHelper::ResolveAddr,
            vec![Expr::Num(4.0), jsast::call(jsast::id("side"), Vec::new())],
        );
        assert!(!fold_expr(&mut side_sz));

        // 3. Nested 2-arg `slice_from_parts(slice_from_parts(p, n), n)` -> `slice_from_parts(p, n)`.
        let mut nested_same = rt_call(
            ShimHelper::SliceFromParts,
            vec![
                rt_call(
                    ShimHelper::SliceFromParts,
                    vec![jsast::id("p"), jsast::id("n")],
                ),
                jsast::id("n"),
            ],
        );
        assert!(fold_expr(&mut nested_same));
        assert_eq!(
            jsast::expr_to_string(&nested_same),
            "__rt.slice_from_parts(p, n)"
        );

        // 4. Nested `sfp(sfp(p, m), 4)` (positive const outer len) -> `sfp(p, 4)`.
        let mut nested_pos = rt_call(
            ShimHelper::Sfp,
            vec![
                rt_call(ShimHelper::Sfp, vec![jsast::id("p"), jsast::id("m")]),
                Expr::Num(4.0),
            ],
        );
        assert!(fold_expr(&mut nested_pos));
        assert_eq!(jsast::expr_to_string(&nested_pos), "__rt.sfp(p, 4)");

        // 5. Soundness: 3-arg byte `slice_from_parts` and `inner_len > 0` with `outer_len = 0` must NOT fold.
        let mut nested_byte = rt_call(
            ShimHelper::SliceFromParts,
            vec![
                rt_call(
                    ShimHelper::SliceFromParts,
                    vec![jsast::id("p"), jsast::id("n"), Expr::Num(1.0)],
                ),
                jsast::id("n"),
            ],
        );
        assert!(!fold_expr(&mut nested_byte));

        let mut nested_zero_outer = rt_call(
            ShimHelper::SliceFromParts,
            vec![
                rt_call(
                    ShimHelper::SliceFromParts,
                    vec![jsast::id("p"), Expr::Num(4.0)],
                ),
                Expr::Num(0.0),
            ],
        );
        assert!(!fold_expr(&mut nested_zero_outer));
    }

    #[test]
    fn folds_nested_byte_slice_from_parts_and_byte_slice_ref_fail_closed() {
        let rt_call = |helper: ShimHelper, args: Vec<Expr>| {
            jsast::call(jsast::member(jsast::id("__rt"), helper.name()), args)
        };

        // 1. Positive: 3-arg byte `slice_from_parts(slice_from_parts(p, n, 1), n, 1)` -> single call.
        let mut byte_same = rt_call(
            ShimHelper::SliceFromParts,
            vec![
                rt_call(
                    ShimHelper::SliceFromParts,
                    vec![jsast::id("p"), jsast::id("n"), Expr::Num(1.0)],
                ),
                jsast::id("n"),
                Expr::Num(1.0),
            ],
        );
        assert!(fold_expr(&mut byte_same));
        assert_eq!(
            jsast::expr_to_string(&byte_same),
            "__rt.slice_from_parts(p, n, 1)"
        );

        // 2. Positive: 3-arg byte with positive const outer len -> single call.
        let mut byte_pos = rt_call(
            ShimHelper::SliceFromParts,
            vec![
                rt_call(
                    ShimHelper::SliceFromParts,
                    vec![jsast::id("p"), jsast::id("m"), Expr::Num(1.0)],
                ),
                Expr::Num(8.0),
                Expr::Num(1.0),
            ],
        );
        assert!(fold_expr(&mut byte_pos));
        assert_eq!(
            jsast::expr_to_string(&byte_pos),
            "__rt.slice_from_parts(p, 8, 1)"
        );

        // 3. Positive: nested `byte_slice_ref(slice_from_parts(byte_slice_ref(slice_from_parts(p, m, 1)), 4, 1))`.
        let mut nested_bsr = rt_call(
            ShimHelper::ByteSliceRef,
            vec![rt_call(
                ShimHelper::SliceFromParts,
                vec![
                    rt_call(
                        ShimHelper::ByteSliceRef,
                        vec![rt_call(
                            ShimHelper::SliceFromParts,
                            vec![jsast::id("p"), jsast::id("m"), Expr::Num(1.0)],
                        )],
                    ),
                    Expr::Num(4.0),
                    Expr::Num(1.0),
                ],
            )],
        );
        assert!(fold_expr(&mut nested_bsr));
        assert_eq!(
            jsast::expr_to_string(&nested_bsr),
            "__rt.byte_slice_ref(__rt.slice_from_parts(p, 4, 1))"
        );

        // 4. Positive: nested `byte_slice_ref(..., false)` with equal symbolic lengths.
        let mut nested_bsr_false = rt_call(
            ShimHelper::ByteSliceRef,
            vec![
                rt_call(
                    ShimHelper::SliceFromParts,
                    vec![
                        rt_call(
                            ShimHelper::ByteSliceRef,
                            vec![
                                rt_call(
                                    ShimHelper::SliceFromParts,
                                    vec![jsast::id("p"), jsast::id("n"), Expr::Num(1.0)],
                                ),
                                Expr::Bool(false),
                            ],
                        ),
                        jsast::id("n"),
                        Expr::Num(1.0),
                    ],
                ),
                Expr::Bool(false),
            ],
        );
        assert!(fold_expr(&mut nested_bsr_false));
        assert_eq!(
            jsast::expr_to_string(&nested_bsr_false),
            "__rt.byte_slice_ref(__rt.slice_from_parts(p, n, 1), false)"
        );

        // 5. Negative: side-effecting `inner_len` MUST NOT fold.
        let mut side_inner = rt_call(
            ShimHelper::SliceFromParts,
            vec![
                rt_call(
                    ShimHelper::SliceFromParts,
                    vec![
                        jsast::id("p"),
                        jsast::call(jsast::id("side"), Vec::new()),
                        Expr::Num(1.0),
                    ],
                ),
                Expr::Num(4.0),
                Expr::Num(1.0),
            ],
        );
        assert!(!fold_expr(&mut side_inner));

        // 6. Negative: `inner_len > 0` with `outer_len == 0` MUST NOT fold.
        let mut zero_outer = rt_call(
            ShimHelper::ByteSliceRef,
            vec![rt_call(
                ShimHelper::SliceFromParts,
                vec![
                    rt_call(
                        ShimHelper::ByteSliceRef,
                        vec![rt_call(
                            ShimHelper::SliceFromParts,
                            vec![jsast::id("p"), Expr::Num(4.0), Expr::Num(1.0)],
                        )],
                    ),
                    Expr::Num(0.0),
                    Expr::Num(1.0),
                ],
            )],
        );
        assert!(!fold_expr(&mut zero_outer));

        // 7. Negative: inner 2-arg (not byte-scaled `1`) or signed `-1` / `byte_slice_ref(..., true)` MUST NOT fold.
        let mut inner_unscaled = rt_call(
            ShimHelper::SliceFromParts,
            vec![
                rt_call(
                    ShimHelper::SliceFromParts,
                    vec![jsast::id("p"), jsast::id("n")],
                ),
                jsast::id("n"),
                Expr::Num(1.0),
            ],
        );
        assert!(!fold_expr(&mut inner_unscaled));

        let mut signed_byte = rt_call(
            ShimHelper::SliceFromParts,
            vec![
                rt_call(
                    ShimHelper::SliceFromParts,
                    vec![jsast::id("p"), jsast::id("n"), Expr::Num(-1.0)],
                ),
                jsast::id("n"),
                Expr::Num(1.0),
            ],
        );
        assert!(!fold_expr(&mut signed_byte));

        let mut signed_bsr = rt_call(
            ShimHelper::ByteSliceRef,
            vec![rt_call(
                ShimHelper::SliceFromParts,
                vec![
                    rt_call(
                        ShimHelper::ByteSliceRef,
                        vec![
                            rt_call(
                                ShimHelper::SliceFromParts,
                                vec![jsast::id("p"), jsast::id("n"), Expr::Num(1.0)],
                            ),
                            Expr::Bool(true),
                        ],
                    ),
                    jsast::id("n"),
                    Expr::Num(1.0),
                ],
            )],
        );
        assert!(!fold_expr(&mut signed_bsr));
    }

    #[test]
    fn folds_exact_i32_and_u32_host_accepts_chains_with_node_equivalence() {
        let typeof_eq = |x: &str| {
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, jsast::id(x)),
                jsast::string("number"),
            )
        };
        let is_int = |x: &str| {
            jsast::call(
                jsast::member(jsast::id("Number"), "isInteger"),
                vec![jsast::id(x)],
            )
        };
        let i32_and = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::And, typeof_eq("x"), is_int("x")),
                jsast::binary(BinOp::Ge, jsast::id("x"), Expr::Num(-2147483648.0)),
            ),
            jsast::binary(BinOp::Le, jsast::id("x"), Expr::Num(2147483647.0)),
        );
        let i32_folded = fold_str(i32_and);
        assert_eq!(i32_folded, "typeof x === \"number\" && (x | 0) === x");

        let u32_and = jsast::binary(
            BinOp::And,
            typeof_eq("x"),
            jsast::binary(
                BinOp::And,
                is_int("x"),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::Ge, jsast::id("x"), Expr::Num(0.0)),
                    jsast::binary(BinOp::Le, jsast::id("x"), Expr::Num(4294967295.0)),
                ),
            ),
        );
        let u32_folded = fold_str(u32_and);
        assert_eq!(u32_folded, "typeof x === \"number\" && x >>> 0 === x");

        // Adjacent guard `if` statements merge and collapse to a single `typeof !== "number" || (x | 0) !== x`.
        let bad = vec![jsast::throw(jsast::rt_call("host_bad_read", vec![]))];
        let mut stmts = vec![
            jsast::if_(jsast::not(typeof_eq("x")), bad.clone()),
            jsast::if_(jsast::not(is_int("x")), bad.clone()),
            jsast::if_(
                jsast::not(jsast::binary(
                    BinOp::Ge,
                    jsast::id("x"),
                    Expr::Num(-2147483648.0),
                )),
                bad.clone(),
            ),
            jsast::if_(
                jsast::not(jsast::binary(
                    BinOp::Le,
                    jsast::id("x"),
                    Expr::Num(2147483647.0),
                )),
                bad,
            ),
        ];
        assert!(fold_stmt_list_with_hint(
            &mut stmts,
            &HashSet::new(),
            Some(false)
        ));
        assert_eq!(stmts.len(), 1);
        assert_eq!(
            jsast::stmt_to_string(&stmts[0]).trim(),
            "if (typeof x !== \"number\" || (x | 0) !== x) {\n  throw __rt.host_bad_read();\n}"
        );

        // Non-32-bit range (e.g. i16) MUST NOT fold to `(x | 0) === x`.
        let i16_and = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::And, typeof_eq("x"), is_int("x")),
                jsast::binary(BinOp::Ge, jsast::id("x"), Expr::Num(-32768.0)),
            ),
            jsast::binary(BinOp::Le, jsast::id("x"), Expr::Num(32767.0)),
        );
        assert!(fold_str(i16_and).contains("Number.isInteger"));

        // Exhaustive Node.js equivalence check covering NaN, +/-Infinity, 1.5, -1, -0,
        // 2147483648, 4294967296, BigInt, Symbol, and throwing `valueOf`.
        let script = format!(
            r#"'use strict';
const assert = require('node:assert/strict');
const i32Ref = (x) => typeof x === 'number' && Number.isInteger(x) && x >= -2147483648 && x <= 2147483647;
const i32Opt = (x) => {i32_folded};
const u32Ref = (x) => typeof x === 'number' && Number.isInteger(x) && x >= 0 && x <= 4294967295;
const u32Opt = (x) => {u32_folded};
const samples = [
  NaN, Infinity, -Infinity, 1.5, -1.5, -0, 0, 1, -1, 42,
  -2147483649, -2147483648, 2147483647, 2147483648,
  4294967295, 4294967296, Number.MAX_SAFE_INTEGER, Number.MIN_SAFE_INTEGER,
  null, undefined, true, false, '', '0', '42', 0n, 1n, Symbol('s'),
  {{ valueOf() {{ throw new Error('side effect'); }} }},
];
for (const v of samples) {{
  assert.strictEqual(i32Opt(v), i32Ref(v), `i32 mismatch for ${{String(v)}}`);
  assert.strictEqual(u32Opt(v), u32Ref(v), `u32 mismatch for ${{String(v)}}`);
}}
"#
        );
        let out = std::process::Command::new("node")
            .args(["-e", &script])
            .output()
            .expect("node executes");
        assert!(
            out.status.success(),
            "node equivalence failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn folds_zero_offset_index_ternary_and_preserves_js_semantics() {
        // 1. Unknown param `t`: `t === 0 ? 0 : 0 + t` folds to `0 + t` (branch eliminated,
        //    preserving string/BigInt/NaN semantics without stripping `0 +`).
        let unk_tern = jsast::cond(
            jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Num(0.0)),
            Expr::Num(0.0),
            jsast::binary(BinOp::Add, Expr::Num(0.0), jsast::id("t")),
        );
        assert_eq!(fold_str(unk_tern), "0 + t");

        // 2. Non-zero finite base `4` and `!== 0` / `>>> 0` variants.
        assert_eq!(
            fold_str(jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Num(0.0)),
                Expr::Num(4.0),
                jsast::binary(BinOp::Add, Expr::Num(4.0), jsast::id("t")),
            )),
            "4 + t"
        );
        assert_eq!(
            fold_str(jsast::cond(
                jsast::binary(BinOp::StrictNe, Expr::Num(0.0), jsast::id("t")),
                jsast::binary(BinOp::Add, Expr::Num(0.0), jsast::id("t")),
                Expr::Num(0.0),
            )),
            "0 + t"
        );
        assert_eq!(
            fold_str(jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Num(0.0)),
                Expr::Num(0.0),
                jsast::binary(BinOp::UShr, jsast::id("t"), Expr::Num(0.0)),
            )),
            "t >>> 0"
        );
        assert_eq!(
            fold_str(jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Num(0.0)),
                Expr::Num(4.0),
                jsast::binary(
                    BinOp::UShr,
                    jsast::binary(BinOp::Add, Expr::Num(4.0), jsast::id("t")),
                    Expr::Num(0.0),
                ),
            )),
            "4 + t >>> 0"
        );

        // 3. Proven integer local loop counter `t`: `i[t === 0 ? 0 : 0 + t]` folds all the way to `i[t]`.
        let mut loop_stmts = vec![
            Stmt::Let("t".to_owned(), Some(Expr::Num(0.0))),
            Stmt::Let("s".to_owned(), Some(Expr::Num(0.0))),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("t"), jsast::id("n")),
                vec![
                    Stmt::ExprStmt(Expr::CompoundAssign(
                        CompoundOp::Add,
                        AssignTarget::ident("s"),
                        Box::new(jsast::index(
                            jsast::id("i"),
                            jsast::cond(
                                jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Num(0.0)),
                                Expr::Num(0.0),
                                jsast::binary(BinOp::Add, Expr::Num(0.0), jsast::id("t")),
                            ),
                        )),
                    )),
                    Stmt::ExprStmt(Expr::CompoundAssign(
                        CompoundOp::Add,
                        AssignTarget::ident("t"),
                        Box::new(Expr::Num(1.0)),
                    )),
                ],
            ),
            Stmt::Return(Some(jsast::id("s"))),
        ];
        let locals: HashSet<String> = ["t".to_owned(), "s".to_owned()].into_iter().collect();
        assert!(fold_stmt_list_with_hint(
            &mut loop_stmts,
            &locals,
            Some(false)
        ));
        let printed = jsast::stmt_to_string(&jsast::function(
            "f",
            vec!["i".to_owned(), "n".to_owned()],
            loop_stmts,
        ));
        assert!(
            printed.contains("i[t]") && !printed.contains("?"),
            "proven int loop index ternary must fold to i[t]:\n{printed}"
        );

        // 4. Negative (soundness): `-0.0` base, impure call `f()`, unknown base `s`, non-dominating
        //    local init, and local overwritten by unknown param MUST fail closed.
        let neg_zero_base = jsast::cond(
            jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Num(0.0)),
            Expr::Num(-0.0),
            jsast::binary(BinOp::Add, Expr::Num(-0.0), jsast::id("t")),
        );
        assert!(
            fold_str(neg_zero_base).contains("?"),
            "-0.0 base must NOT fold because -0 + +0 === +0 !== -0"
        );
        let impure_x = jsast::cond(
            jsast::binary(
                BinOp::StrictEq,
                jsast::call(jsast::id("f"), Vec::new()),
                Expr::Num(0.0),
            ),
            Expr::Num(0.0),
            jsast::binary(
                BinOp::Add,
                Expr::Num(0.0),
                jsast::call(jsast::id("f"), Vec::new()),
            ),
        );
        assert!(
            fold_str(impure_x).contains("?"),
            "impure call in zero-offset ternary must NOT fold"
        );
        let unknown_base = jsast::cond(
            jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Num(0.0)),
            jsast::id("s"),
            jsast::binary(BinOp::Add, jsast::id("s"), jsast::id("t")),
        );
        assert!(
            fold_str(unknown_base).contains("?"),
            "unknown (possibly string) base `s` must NOT fold"
        );

        // Non-dominating local init `let t; if (c) { t = 0; } return i[0 + t];` MUST NOT strip `0 +`.
        let mut non_dom = vec![
            Stmt::Let("t".to_owned(), None),
            Stmt::If(
                jsast::id("c"),
                vec![jsast::assign_stmt(AssignTarget::ident("t"), Expr::Num(0.0))],
                None,
            ),
            Stmt::Return(Some(jsast::index(
                jsast::id("i"),
                jsast::binary(BinOp::Add, Expr::Num(0.0), jsast::id("t")),
            ))),
        ];
        let locals_t: HashSet<String> = ["t".to_owned()].into_iter().collect();
        fold_stmt_list_with_hint(&mut non_dom, &locals_t, Some(false));
        let printed_nd = jsast::stmt_to_string(&jsast::function(
            "nd",
            vec!["c".to_owned(), "i".to_owned()],
            non_dom,
        ));
        assert!(
            printed_nd.contains("i[0 + t]"),
            "non-dominating local init must NOT strip `0 +`:\n{printed_nd}"
        );

        // Local overwritten by unknown param `t = p` MUST NOT strip `0 +`.
        let mut poisoned = vec![
            Stmt::Let("t".to_owned(), Some(Expr::Num(0.0))),
            Stmt::If(
                jsast::id("c"),
                vec![jsast::assign_stmt(AssignTarget::ident("t"), jsast::id("p"))],
                None,
            ),
            Stmt::Return(Some(jsast::index(
                jsast::id("i"),
                jsast::binary(BinOp::Add, Expr::Num(0.0), jsast::id("t")),
            ))),
        ];
        fold_stmt_list_with_hint(&mut poisoned, &locals_t, Some(false));
        let printed_p = jsast::stmt_to_string(&jsast::function(
            "po",
            vec!["c".to_owned(), "p".to_owned(), "i".to_owned()],
            poisoned,
        ));
        assert!(
            printed_p.contains("i[0 + t]"),
            "local overwritten with unknown param must NOT strip `0 +`:\n{printed_p}"
        );
    }

    #[test]
    fn folds_duplicate_strict_eq_if_and_preserves_side_effects() {
        let locals: HashSet<String> = ["p".to_owned()].into_iter().collect();
        let e1 = jsast::member(jsast::id("a"), "x");
        let e2 = jsast::index(jsast::id("b"), Expr::Num(0.0));

        // Positive 1: `if (a.x === b[0]) { p = true; } else { p = b[0] === a.x; }` -> `p = a.x === b[0];`
        let mut stmts = vec![Stmt::If(
            jsast::binary(BinOp::StrictEq, e1.clone(), e2.clone()),
            vec![jsast::assign_stmt(
                AssignTarget::ident("p"),
                Expr::Bool(true),
            )],
            Some(vec![jsast::assign_stmt(
                AssignTarget::ident("p"),
                jsast::binary(BinOp::StrictEq, e2.clone(), e1.clone()),
            )]),
        )];
        assert!(fold_stmt_list_with_hint(&mut stmts, &locals, Some(false)));
        assert_eq!(stmts.len(), 1);
        assert_eq!(jsast::stmt_to_string(&stmts[0]).trim(), "p = a.x === b[0];");

        // Positive 2: `!==` swapped arms: `if (a.x !== b[0]) { p = a.x === b[0]; } else { p = true; }` -> `p = a.x === b[0];`
        let mut stmts_ne = vec![Stmt::If(
            jsast::binary(BinOp::StrictNe, e1.clone(), e2.clone()),
            vec![jsast::assign_stmt(
                AssignTarget::ident("p"),
                jsast::binary(BinOp::StrictEq, e1, e2),
            )],
            Some(vec![jsast::assign_stmt(
                AssignTarget::ident("p"),
                Expr::Bool(true),
            )]),
        )];
        assert!(fold_stmt_list_with_hint(
            &mut stmts_ne,
            &locals,
            Some(false)
        ));
        assert_eq!(stmts_ne.len(), 1);
        assert_eq!(
            jsast::stmt_to_string(&stmts_ne[0]).trim(),
            "p = a.x === b[0];"
        );

        // Negative 1: impure call `f() === b` MUST NOT fold.
        let f_call = jsast::call(jsast::id("f"), Vec::new());
        let mut stmts_impure = vec![Stmt::If(
            jsast::binary(BinOp::StrictEq, f_call.clone(), jsast::id("b")),
            vec![jsast::assign_stmt(
                AssignTarget::ident("p"),
                Expr::Bool(true),
            )],
            Some(vec![jsast::assign_stmt(
                AssignTarget::ident("p"),
                jsast::binary(BinOp::StrictEq, f_call, jsast::id("b")),
            )]),
        )];
        assert!(!fold_stmt_list_with_hint(
            &mut stmts_impure,
            &locals,
            Some(false)
        ));
        assert!(matches!(stmts_impure[0], Stmt::If(..)));

        // Negative 2: wrong polarity (`if (a === b) { p = false; } else { p = a === b; }`) MUST NOT fold to `p = a === b`.
        let mut stmts_wrong = vec![Stmt::If(
            jsast::binary(BinOp::StrictEq, jsast::id("a"), jsast::id("b")),
            vec![jsast::assign_stmt(
                AssignTarget::ident("p"),
                Expr::Bool(false),
            )],
            Some(vec![jsast::assign_stmt(
                AssignTarget::ident("p"),
                jsast::binary(BinOp::StrictEq, jsast::id("a"), jsast::id("b")),
            )]),
        )];
        assert!(!fold_stmt_list_with_hint(
            &mut stmts_wrong,
            &locals,
            Some(false)
        ));
        assert!(matches!(stmts_wrong[0], Stmt::If(..)));
    }

    #[test]
    fn folds_intrusive_rc_init_straight_line_multi_branch_and_fails_closed() {
        let locals: HashSet<String> = [
            "v".to_owned(),
            "c".to_owned(),
            "d".to_owned(),
            "y".to_owned(),
        ]
        .into_iter()
        .collect();
        let rc_assign = |var: &str| {
            jsast::assign_stmt(AssignTarget::member(jsast::id(var), "$rc"), jsast::num(1))
        };

        // 1. Straight-line `v = { TAG: 0, a: 1 }; v.$rc = 1;` -> `v = { $rc: 1, TAG: 0, a: 1 };`
        let mut straight = vec![
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::object_of(vec![("TAG", jsast::num(0)), ("a", jsast::num(1))]),
            ),
            rc_assign("v"),
        ];
        assert!(fold_stmt_list_with_hint(
            &mut straight,
            &locals,
            Some(false)
        ));
        assert_eq!(straight.len(), 1);
        assert_eq!(
            jsast::stmt_to_string(&straight[0]).trim(),
            "v = { $rc: 1, TAG: 0, a: 1 };"
        );

        // 2. Straight-line `const c = { k: 2 }; c.$rc = 1;` -> `const c = { $rc: 1, k: 2 };`
        let mut const_init = vec![
            jsast::const_("c", jsast::object_of(vec![("k", jsast::num(2))])),
            rc_assign("c"),
        ];
        assert!(fold_stmt_list_with_hint(
            &mut const_init,
            &HashSet::new(),
            Some(false)
        ));
        assert_eq!(const_init.len(), 1);
        assert_eq!(
            jsast::stmt_to_string(&const_init[0]).trim(),
            "const c = { $rc: 1, k: 2 };"
        );

        // 3. Dominating `if / else if / else` join -> `$rc: 1` prepended in every branch.
        let mut multi_branch = vec![
            jsast::if_else(
                jsast::id("c"),
                vec![jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::object_of(vec![("TAG", jsast::num(0)), ("x", jsast::num(10))]),
                )],
                vec![jsast::if_else(
                    jsast::id("d"),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("v"),
                        jsast::object_of(vec![("TAG", jsast::num(1)), ("y", jsast::num(20))]),
                    )],
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("v"),
                        jsast::object_of(vec![("TAG", jsast::num(2))]),
                    )],
                )],
            ),
            rc_assign("v"),
        ];
        assert!(fold_stmt_list_with_hint(
            &mut multi_branch,
            &locals,
            Some(false)
        ));
        assert_eq!(multi_branch.len(), 1);
        let printed_mb = jsast::stmt_to_string(&multi_branch[0]);
        assert!(
            printed_mb.contains("{ $rc: 1, TAG: 0, x: 10 }")
                && printed_mb.contains("{ $rc: 1, TAG: 1, y: 20 }")
                && printed_mb.contains("{ $rc: 1, TAG: 2 }")
                && !printed_mb.contains(".$rc = 1"),
            "multi-branch join must inline $rc: 1 in every arm:\n{printed_mb}"
        );

        // 4. Exhaustive `switch` with `default` + `break;` -> `$rc: 1` prepended in every case.
        let mut sw = vec![
            Stmt::Switch(
                jsast::id("c"),
                vec![
                    jsast::SwitchCase::Cases {
                        first: jsast::num(0),
                        rest: Vec::new(),
                        body: vec![
                            jsast::assign_stmt(
                                AssignTarget::ident("v"),
                                jsast::object_of(vec![("TAG", jsast::num(0))]),
                            ),
                            Stmt::Break(None),
                        ],
                    },
                    jsast::SwitchCase::Default {
                        body: vec![jsast::assign_stmt(
                            AssignTarget::ident("v"),
                            jsast::object_of(vec![("TAG", jsast::num(1))]),
                        )],
                    },
                ],
            ),
            rc_assign("v"),
        ];
        assert!(fold_stmt_list_with_hint(&mut sw, &locals, Some(false)));
        assert_eq!(sw.len(), 1);
        let printed_sw = jsast::stmt_to_string(&sw[0]);
        assert!(
            printed_sw.contains("{ $rc: 1, TAG: 0 }")
                && printed_sw.contains("{ $rc: 1, TAG: 1 }")
                && !printed_sw.contains(".$rc = 1"),
            "exhaustive switch join must inline $rc: 1:\n{printed_sw}"
        );

        // 5. Early-exiting arm + else arm literal + `v.$rc = 1;` -> folds into else arm.
        let mut early_exit = vec![
            jsast::if_else(
                jsast::id("c"),
                vec![Stmt::Return(Some(jsast::num(0)))],
                vec![jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::object_of(vec![("a", jsast::num(7))]),
                )],
            ),
            rc_assign("v"),
        ];
        assert!(fold_stmt_list_with_hint(
            &mut early_exit,
            &locals,
            Some(false)
        ));
        assert_eq!(early_exit.len(), 1);
        assert!(jsast::stmt_to_string(&early_exit[0]).contains("{ $rc: 1, a: 7 }"));

        // 6. Negative fail-closed cases: existing `$rc`, literal reading `v`, missing `else`,
        //    non-literal arm, intervening side-effecting call, and lexical shadowing.
        let negatives: Vec<Vec<Stmt>> = vec![
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::object_of(vec![("$rc", jsast::num(2)), ("a", jsast::num(1))]),
                ),
                rc_assign("v"),
            ],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::object_of(vec![("prev", jsast::id("v"))]),
                ),
                rc_assign("v"),
            ],
            vec![
                jsast::if_(
                    jsast::id("c"),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("v"),
                        jsast::object_of(vec![("a", jsast::num(1))]),
                    )],
                ),
                rc_assign("v"),
            ],
            vec![
                jsast::if_else(
                    jsast::id("c"),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("v"),
                        jsast::object_of(vec![("a", jsast::num(1))]),
                    )],
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("v"),
                        jsast::call(jsast::id("make"), vec![]),
                    )],
                ),
                rc_assign("v"),
            ],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::object_of(vec![("a", jsast::num(1))]),
                ),
                jsast::expr_stmt(jsast::call(jsast::id("side_effect"), vec![])),
                rc_assign("v"),
            ],
            vec![
                jsast::if_else(
                    jsast::id("c"),
                    vec![Stmt::Let(
                        "v".to_owned(),
                        Some(jsast::object_of(vec![("a", jsast::num(1))])),
                    )],
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("v"),
                        jsast::object_of(vec![("b", jsast::num(2))]),
                    )],
                ),
                rc_assign("v"),
            ],
        ];
        for (idx, mut neg) in negatives.into_iter().enumerate() {
            assert!(
                !fold_stmt_list_with_hint(&mut neg, &locals, Some(false)),
                "negative $rc fold case #{idx} must fail closed"
            );
            assert!(
                neg.last()
                    .is_some_and(|s| jsast::stmt_to_string(s).contains(".$rc = 1")),
                "negative $rc fold case #{idx} must retain v.$rc = 1"
            );
        }
    }

    #[test]
    fn folds_identical_branch_enum_diamond_and_preserves_throw_semantics() {
        let locals: HashSet<String> = [
            "g".to_owned(),
            "w".to_owned(),
            "flag".to_owned(),
            "a".to_owned(),
            "b".to_owned(),
        ]
        .into_iter()
        .collect();
        let g_tag_eq = |n: f64| {
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(jsast::id("g"), "TAG"),
                Expr::Num(n),
            )
        };
        let assign_g_val = jsast::assign_stmt(
            AssignTarget::ident("w"),
            jsast::member(jsast::id("g"), "value"),
        );

        // 1. `d3-force` pattern: `if (g.TAG === 0) { w = g.value; } else { w = g.value; }` -> `w = g.value;`
        let mut d3 = vec![jsast::if_else(
            g_tag_eq(0.0),
            vec![assign_g_val.clone()],
            vec![assign_g_val.clone()],
        )];
        assert!(fold_stmt_list_with_hint(&mut d3, &locals, Some(false)));
        assert_eq!(d3.len(), 1);
        assert_eq!(jsast::stmt_to_string(&d3[0]).trim(), "w = g.value;");

        // 2. 3-arm `else if` enum chain collapses bottom-up into a single `w = g.value;`.
        let mut chain = vec![jsast::if_else(
            g_tag_eq(0.0),
            vec![assign_g_val.clone()],
            vec![jsast::if_else(
                g_tag_eq(1.0),
                vec![assign_g_val.clone()],
                vec![assign_g_val],
            )],
        )];
        assert!(fold_stmt_list_with_hint(&mut chain, &locals, Some(false)));
        assert_eq!(chain.len(), 1);
        assert_eq!(jsast::stmt_to_string(&chain[0]).trim(), "w = g.value;");

        // 3. Identical `return g.value;` with `!==` condition.
        let ret_g = Stmt::Return(Some(jsast::member(jsast::id("g"), "value")));
        let mut ret_if = vec![jsast::if_else(
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(jsast::id("g"), "TAG"),
                Expr::Num(1.0),
            ),
            vec![ret_g.clone()],
            vec![ret_g],
        )];
        assert!(fold_stmt_list_with_hint(&mut ret_if, &locals, Some(false)));
        assert_eq!(ret_if.len(), 1);
        assert_eq!(jsast::stmt_to_string(&ret_if[0]).trim(), "return g.value;");

        // 4. Pure non-throwing condition (`flag === 0`) folds even when arm does not deref.
        let assign_const = jsast::assign_stmt(AssignTarget::ident("w"), Expr::Num(42.0));
        let mut pure_if = vec![jsast::if_else(
            jsast::binary(BinOp::StrictEq, jsast::id("flag"), Expr::Num(0.0)),
            vec![assign_const.clone()],
            vec![assign_const.clone()],
        )];
        assert!(fold_stmt_list_with_hint(&mut pure_if, &locals, Some(false)));
        assert_eq!(pure_if.len(), 1);
        assert_eq!(jsast::stmt_to_string(&pure_if[0]).trim(), "w = 42;");

        // 5. Write `g.x = 1;` with pure non-throwing RHS derefs `g` first on `PutValue`.
        let write_g_pure =
            jsast::assign_stmt(AssignTarget::member(jsast::id("g"), "x"), Expr::Num(1.0));
        let mut write_pure = vec![jsast::if_else(
            g_tag_eq(0.0),
            vec![write_g_pure.clone()],
            vec![write_g_pure],
        )];
        assert!(fold_stmt_list_with_hint(
            &mut write_pure,
            &locals,
            Some(false)
        ));
        assert_eq!(write_pure.len(), 1);
        assert_eq!(jsast::stmt_to_string(&write_pure[0]).trim(), "g.x = 1;");

        // 6. Fail-closed negatives:
        //    (a) `g` not dereferenced in shared arm (`if (g.TAG === 0) w = 42 else w = 42`)
        //    (b) `g.x = f()` runs `f()` BEFORE `PutValue` throws on `g === null`
        //    (c) impure condition `f() === 0`
        //    (d) coercing relational condition `a < b` (can call `valueOf` or throw on Symbol)
        //    (e) `g` only dereferenced on short-circuit RHS (`w = a && g.value`)
        //    (f) block-scoped `let` inside arm
        let write_g_impure = jsast::assign_stmt(
            AssignTarget::member(jsast::id("g"), "x"),
            jsast::call(jsast::id("f"), vec![]),
        );
        let short_circuit = jsast::assign_stmt(
            AssignTarget::ident("w"),
            jsast::binary(
                BinOp::And,
                jsast::id("a"),
                jsast::member(jsast::id("g"), "value"),
            ),
        );
        let let_arm = vec![
            Stmt::Let("t".to_owned(), Some(jsast::member(jsast::id("g"), "value"))),
            jsast::assign_stmt(AssignTarget::ident("w"), jsast::id("t")),
        ];
        let negatives: Vec<Stmt> = vec![
            jsast::if_else(
                g_tag_eq(0.0),
                vec![assign_const.clone()],
                vec![assign_const.clone()],
            ),
            jsast::if_else(
                g_tag_eq(0.0),
                vec![write_g_impure.clone()],
                vec![write_g_impure],
            ),
            jsast::if_else(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::call(jsast::id("f"), vec![]),
                    Expr::Num(0.0),
                ),
                vec![assign_const.clone()],
                vec![assign_const.clone()],
            ),
            jsast::if_else(
                jsast::binary(BinOp::Lt, jsast::id("a"), jsast::id("b")),
                vec![assign_const.clone()],
                vec![assign_const],
            ),
            jsast::if_else(
                g_tag_eq(0.0),
                vec![short_circuit.clone()],
                vec![short_circuit],
            ),
            jsast::if_else(g_tag_eq(0.0), let_arm.clone(), let_arm),
        ];
        for (idx, neg) in negatives.into_iter().enumerate() {
            let mut v = vec![neg];
            assert!(
                !fold_stmt_list_with_hint(&mut v, &locals, Some(false)),
                "negative identical-branch diamond case #{idx} must fail closed"
            );
            assert!(matches!(v[0], Stmt::If(..)));
        }

        // 7. Node.js equivalence check across objects, primitives, `null`, and `undefined`.
        let script = r#"'use strict';
const assert = require('node:assert/strict');
const orig = (g) => { let w; if (g.TAG === 0) { w = g.value; } else { w = g.value; } return w; };
const opt  = (g) => { let w; w = g.value; return w; };
for (const sample of [{ TAG: 0, value: 11 }, { TAG: 1, value: 22 }, { TAG: 2, value: 33 }, 42, 'hi']) {
  assert.strictEqual(opt(sample), orig(sample));
}
for (const bad of [null, undefined]) {
  assert.throws(() => orig(bad), TypeError);
  assert.throws(() => opt(bad), TypeError);
}
"#;
        let out = std::process::Command::new("node")
            .args(["-e", script])
            .output()
            .expect("node executes");
        assert!(
            out.status.success(),
            "node equivalence failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn preserves_signed_negative_zero_in_add_sub_and_rem_folds() {
        let neg_zero_lit = Expr::Num(-0.0);
        let unary_neg_zero = Expr::Unary(UnOp::Neg, Box::new(Expr::Num(0.0)));
        let pos_zero = Expr::Num(0.0);

        // Nightly fuzz seed 1346 regression: `-0.0 - 0.0`, `(-0) - 0`, `-0.0 + -0.0`, and `-0.0 % 2`
        // all evaluate to `-0.0` in IEEE-754 / JS and must NOT fold to `+0.0`.
        let must_not_fold = [
            jsast::binary(BinOp::Sub, neg_zero_lit.clone(), pos_zero.clone()),
            jsast::binary(BinOp::Sub, unary_neg_zero.clone(), pos_zero.clone()),
            jsast::binary(BinOp::Add, neg_zero_lit.clone(), neg_zero_lit.clone()),
            jsast::binary(BinOp::Add, unary_neg_zero.clone(), unary_neg_zero.clone()),
            jsast::binary(BinOp::Rem, neg_zero_lit, Expr::Num(2.0)),
            jsast::binary(BinOp::Rem, unary_neg_zero, Expr::Num(2.0)),
        ];
        let mut checks = Vec::new();
        for (idx, orig) in must_not_fold.iter().enumerate() {
            let mut folded = orig.clone();
            assert!(
                !fold_expr(&mut folded),
                "signed-zero case #{idx} ({}) must not fold (got {})",
                jsast::expr_to_string(orig),
                jsast::expr_to_string(&folded)
            );
            checks.push(format!(
                "assert.ok(Object.is({}, -0), 'case #{idx} must evaluate to -0');",
                jsast::expr_to_string(&folded)
            ));
        }

        // Positive zero `0 - 0` and `0 + 0` still fold to `+0.0`.
        for op in [BinOp::Sub, BinOp::Add] {
            let mut expr = jsast::binary(op, pos_zero.clone(), pos_zero.clone());
            assert!(fold_expr(&mut expr));
            assert!(
                matches!(expr, Expr::Num(n) if n == 0.0 && !n.is_sign_negative()),
                "0 {op:?} 0 must fold to +0.0, got {expr:?}"
            );
            checks.push(format!(
                "assert.ok(Object.is({}, 0), 'pos zero fold must evaluate to +0');",
                jsast::expr_to_string(&expr)
            ));
        }

        let script = format!(
            "'use strict';\nconst assert = require('node:assert/strict');\n{}\n",
            checks.join("\n")
        );
        let out = std::process::Command::new("node")
            .args(["-e", &script])
            .output()
            .expect("node executes");
        assert!(
            out.status.success(),
            "node signed-zero check failed:\n{script}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn small_bitset_inline_and_heap_overflow_parity() {
        // Exercise both `SmallBitSet::Inline` (<= 128 locals) and `SmallBitSet::Heap` (> 128 locals).
        for count in [16usize, 145usize] {
            let mut locals = HashSet::new();
            let mut stmts = Vec::new();
            for i in 0..count {
                let name = format!("v{i}");
                locals.insert(name.clone());
                stmts.push(Stmt::Let(name, Some(Expr::Num(0.0))));
            }
            locals.insert("ta".to_owned());
            stmts.push(Stmt::Let(
                "ta".to_owned(),
                Some(Expr::New(
                    Box::new(jsast::id("Uint8Array")),
                    vec![ArgOrElem::Value(Expr::Num(4.0))],
                )),
            ));
            // Flow-sensitive local `f` starts as int `0`, folded inside `arr[0 + f]`, then
            // overwritten with unknown `p` so trailing `arr[0 + f]` MUST stay `0 + f`.
            locals.insert("f".to_owned());
            stmts.push(Stmt::Let("f".to_owned(), None));
            stmts.push(jsast::assign_stmt(AssignTarget::ident("f"), Expr::Num(0.0)));
            stmts.push(Stmt::ExprStmt(jsast::assign(
                AssignTarget::index(
                    jsast::id("ta"),
                    jsast::binary(BinOp::Add, Expr::Num(0.0), jsast::id("f")),
                ),
                jsast::binary(
                    BinOp::BitAnd,
                    jsast::id(format!("v{}", count - 1)),
                    Expr::Num(255.0),
                ),
            )));
            stmts.push(jsast::assign_stmt(AssignTarget::ident("f"), jsast::id("p")));
            stmts.push(Stmt::Return(Some(jsast::index(
                jsast::id("ta"),
                jsast::binary(BinOp::Add, Expr::Num(0.0), jsast::id("f")),
            ))));

            assert!(fold_stmt_list_with_hint(&mut stmts, &locals, None));
            let printed =
                jsast::stmt_to_string(&jsast::function("f_fn", vec!["p".to_owned()], stmts));
            assert!(
                printed.contains("ta[f] = "),
                "count={count}: flow-sensitive `0 + f` must fold before clobber:\n{printed}"
            );
            assert!(
                !printed.contains("& 255"),
                "count={count}: Uint8Array `& 255` must simplify via fused prescan:\n{printed}"
            );
            assert!(
                printed.contains("return ta[0 + f];"),
                "count={count}: post-clobber `0 + f` must remain intact:\n{printed}"
            );
        }
    }

    #[test]
    fn nested_labeled_try_while_flow_int_invalidation_exactness() {
        let locals: HashSet<String> = ["x".to_owned(), "y".to_owned(), "z".to_owned()]
            .into_iter()
            .collect();
        // `x` is flow-sensitive (starts as `0`, later set to param `p` outside), `y` is written
        // inside a dead `if (false) { y = p; }` folded away inside `Labeled`, `z` is genuinely
        // written inside `Labeled` + `TryCatch`.
        let mut stmts = vec![
            Stmt::Let("x".to_owned(), None),
            Stmt::Let("y".to_owned(), None),
            Stmt::Let("z".to_owned(), None),
            jsast::assign_stmt(AssignTarget::ident("x"), Expr::Num(0.0)),
            jsast::assign_stmt(AssignTarget::ident("y"), Expr::Num(1.0)),
            jsast::assign_stmt(AssignTarget::ident("z"), Expr::Num(2.0)),
            Stmt::Labeled(
                "L0".to_owned(),
                Box::new(Stmt::Block(vec![
                    Stmt::While(
                        jsast::id("c"),
                        vec![Stmt::While(
                            jsast::id("c2"),
                            vec![Stmt::ExprStmt(jsast::index(
                                jsast::id("arr"),
                                jsast::binary(BinOp::Add, Expr::Num(0.0), jsast::id("x")),
                            ))],
                        )],
                    ),
                    // Dead branch folded away during visit: `y` MUST stay flow-int after `L0`.
                    Stmt::If(
                        Expr::Bool(false),
                        vec![jsast::assign_stmt(AssignTarget::ident("y"), jsast::id("p"))],
                        None,
                    ),
                    // No-op self-assign removed: `y` MUST stay flow-int.
                    jsast::assign_stmt(AssignTarget::ident("y"), jsast::id("y")),
                    // Genuine write inside `TryCatch`: `z` MUST be invalidated after `L0`.
                    Stmt::TryCatch {
                        body: vec![jsast::assign_stmt(AssignTarget::ident("z"), jsast::id("p"))],
                        binding: "e".to_owned(),
                        handler: vec![],
                    },
                ])),
            ),
            Stmt::ExprStmt(jsast::index(
                jsast::id("arr"),
                jsast::binary(BinOp::Add, Expr::Num(0.0), jsast::id("x")),
            )),
            Stmt::ExprStmt(jsast::index(
                jsast::id("arr"),
                jsast::binary(BinOp::Add, Expr::Num(0.0), jsast::id("y")),
            )),
            Stmt::ExprStmt(jsast::index(
                jsast::id("arr"),
                jsast::binary(BinOp::Add, Expr::Num(0.0), jsast::id("z")),
            )),
            // Non-int writes at end keep `x`/`y`/`z` out of `base_int_locals` so flow tracking runs.
            jsast::assign_stmt(AssignTarget::ident("x"), jsast::id("p")),
            jsast::assign_stmt(AssignTarget::ident("y"), jsast::id("p")),
        ];

        assert!(fold_stmt_list_with_hint(&mut stmts, &locals, Some(false)));
        let printed = jsast::stmt_to_string(&jsast::function(
            "g",
            vec![
                "arr".to_owned(),
                "c".to_owned(),
                "c2".to_owned(),
                "p".to_owned(),
            ],
            stmts,
        ));
        assert!(
            printed.contains("arr[x];") && !printed.contains("0 + x"),
            "unwritten `x` across nested while/labeled must fold `0 + x` -> `x`:\n{printed}"
        );
        assert!(
            printed.contains("arr[y];") && !printed.contains("0 + y"),
            "`y` whose only write in Labeled was dead `if (false)` + `y = y` must stay flow-int:\n{printed}"
        );
        assert!(
            printed.contains("arr[0 + z];"),
            "`z` written inside TryCatch in Labeled must be invalidated:\n{printed}"
        );
    }
}
