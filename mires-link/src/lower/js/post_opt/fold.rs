//! Expression & constant folding, algebraic simplification, bit-op / ternary / boolean
//! simplification, and constant switch folding.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{
    self, ArgOrElem, ArrowBody, AssignTarget, BinOp, CompoundOp, Expr, Stmt, UnOp, Visit, VisitMut,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::{
    any_local_expr_in_stmts, exact_f64_lit, exact_i32, exact_int_lit, exact_u32,
    expr_has_side_effect, has_unlabeled_switch_break, is_pos_zero, is_pure_math_callee,
    math_member, negate_bool_expr, num_expr_i32, rt_shim_member, scan_local_rw_usage, to_i32_bits,
    visit_local_writes_stmts, LocalWrite, TypedArrayKind,
};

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

fn is_proven_number_expr_with(expr: &Expr, int_locals: &HashSet<String>) -> bool {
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
fn is_guaranteed_int_expr_with(expr: &Expr, int_locals: &HashSet<String>) -> bool {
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
fn is_numeric_index_subexpr_with(expr: &Expr, int_locals: &HashSet<String>) -> bool {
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

fn is_pos_zero_or_zero_local(expr: &Expr, zero_locals: &HashSet<String>) -> bool {
    is_pos_zero(expr)
        || (!zero_locals.is_empty() && matches!(expr, Expr::Ident(id) if zero_locals.contains(id)))
}

fn strip_zero_add_index(
    idx: &mut Expr,
    zero_locals: &HashSet<String>,
    int_locals: &HashSet<String>,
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
    zero_locals: &HashSet<String>,
    int_locals: &HashSet<String>,
) -> bool {
    match lhs {
        AssignTarget::Ident(_) => false,
        AssignTarget::Member { object: obj, .. } => {
            fold_expr_with_locals(obj, zero_locals, int_locals)
        }
        AssignTarget::Index(arr, idx) => {
            let mut changed = fold_expr_with_locals(arr, zero_locals, int_locals);
            changed |= fold_expr_with_locals(idx, zero_locals, int_locals);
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
    zero_locals: &HashSet<String>,
    int_locals: &HashSet<String>,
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
fn fold_call(callee: &mut Expr, args: &mut [ArgOrElem]) -> Option<Expr> {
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

/// Folds `!true`, `!false`, and `!!bool_expr`.
fn fold_unary(op: UnOp, inner: &mut Expr) -> Option<Expr> {
    if op != UnOp::Not {
        return None;
    }
    match inner {
        Expr::Bool(b) => Some(Expr::Bool(!*b)),
        Expr::Unary(UnOp::Not, inner2) if is_bool_expr(inner2) => {
            Some(std::mem::replace(inner2.as_mut(), Expr::Undefined))
        }
        _ => None,
    }
}

fn is_pure_non_neg_zero_num(
    expr: &Expr,
    zero_locals: &HashSet<String>,
    int_locals: &HashSet<String>,
) -> bool {
    match expr {
        Expr::Num(n) => n.is_finite() && !(*n == 0.0 && n.is_sign_negative()),
        Expr::Unary(UnOp::Neg, inner) => {
            matches!(inner.as_ref(), Expr::Num(n) if n.is_finite() && *n > 0.0)
        }
        Expr::Ident(id) => zero_locals.contains(id) || int_locals.contains(id),
        _ => false,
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
    zero_locals: &HashSet<String>,
    int_locals: &HashSet<String>,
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
    if is_pure_non_neg_zero_num(zero_arm, zero_locals, int_locals) {
        if let Expr::Binary(BinOp::Add, nl, nr) = nonzero_arm {
            let matches_add = (nl.as_ref() == &*zero_arm && nr.as_ref() == x)
                || (nl.as_ref() == x && nr.as_ref() == &*zero_arm);
            if matches_add {
                if let Some(folded) = fold_add_sub(BinOp::Add, nl, nr, zero_locals, int_locals) {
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

fn fold_strict_eq_ne(is_eq: bool, l: &mut Expr, r: &mut Expr) -> Option<Expr> {
    if let (Some(a), Some(b)) = (SimpleLitRef::from_expr(l), SimpleLitRef::from_expr(r)) {
        let eq = a.strict_eq(b);
        return Some(Expr::Bool(if is_eq { eq } else { !eq }));
    }
    let identity_bool = is_eq;
    match (&*l, &*r) {
        (_, Expr::Bool(b)) if is_bool_expr(l) => {
            let b = *b;
            let owned = std::mem::replace(l, Expr::Undefined);
            Some(if b == identity_bool {
                owned
            } else {
                Expr::Unary(UnOp::Not, Box::new(owned))
            })
        }
        (Expr::Bool(b), _) if is_bool_expr(r) => {
            let b = *b;
            let owned = std::mem::replace(r, Expr::Undefined);
            Some(if b == identity_bool {
                owned
            } else {
                Expr::Unary(UnOp::Not, Box::new(owned))
            })
        }
        _ => None,
    }
}

fn fold_add_sub(
    op: BinOp,
    l: &mut Expr,
    r: &mut Expr,
    zero_locals: &HashSet<String>,
    int_locals: &HashSet<String>,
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
                && is_guaranteed_int_expr_with(r, int_locals) =>
            {
                Some(std::mem::replace(r, Expr::Undefined))
            }
            _ if is_pos_zero_or_zero_local(r, zero_locals)
                && is_guaranteed_int_expr_with(l, int_locals) =>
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
                && is_guaranteed_int_expr_with(l, int_locals) =>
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
    zero_locals: &HashSet<String>,
    int_locals: &HashSet<String>,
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
    zero_locals: &HashSet<String>,
    int_locals: &HashSet<String>,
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
    zero_locals: &HashSet<String>,
    int_locals: &HashSet<String>,
) -> Option<Expr> {
    match op {
        BinOp::StrictEq => fold_strict_eq_ne(true, l, r),
        BinOp::StrictNe => fold_strict_eq_ne(false, l, r),
        BinOp::Add | BinOp::Sub => fold_add_sub(op, l, r, zero_locals, int_locals),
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
    zero_locals: &HashSet<String>,
    int_locals: &HashSet<String>,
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
            changed |= fold_expr_with_locals(obj, zero_locals, int_locals);
            fold_member(obj, prop)
        }
        Expr::Index(arr, idx) => {
            changed |= fold_expr_with_locals(arr, zero_locals, int_locals);
            changed |= fold_expr_with_locals(idx, zero_locals, int_locals);
            fold_index(arr, idx, &mut changed, zero_locals, int_locals)
        }
        Expr::Call(callee, args) => {
            changed |= fold_expr_with_locals(callee, zero_locals, int_locals);
            for a in args.iter_mut() {
                changed |= fold_expr_with_locals(a.expr_mut(), zero_locals, int_locals);
            }
            fold_call(callee, args)
        }
        Expr::New(c, args) => {
            changed |= fold_expr_with_locals(c, zero_locals, int_locals);
            for a in args.iter_mut() {
                changed |= fold_expr_with_locals(a.expr_mut(), zero_locals, int_locals);
            }
            None
        }
        Expr::Unary(op, inner) => {
            changed |= fold_expr_with_locals(inner, zero_locals, int_locals);
            fold_unary(*op, inner)
        }
        Expr::Binary(op, l, r) => {
            changed |= fold_expr_with_locals(l, zero_locals, int_locals);
            changed |= fold_expr_with_locals(r, zero_locals, int_locals);
            fold_binary(*op, l, r, zero_locals, int_locals)
        }
        Expr::Assign(l, r) | Expr::CompoundAssign(_, l, r) => {
            changed |= fold_assign_target(l, zero_locals, int_locals);
            changed |= fold_expr_with_locals(r, zero_locals, int_locals);
            None
        }
        Expr::Cond(c, t, e) => {
            changed |= fold_expr_with_locals(c, zero_locals, int_locals);
            changed |= unwrap_double_not_cond(c);
            changed |= fold_expr_with_locals(t, zero_locals, int_locals);
            changed |= fold_expr_with_locals(e, zero_locals, int_locals);
            fold_cond(c, t, e, zero_locals, int_locals)
        }
        Expr::Object(entries) => {
            for (_, v) in entries.iter_mut() {
                changed |= fold_expr_with_locals(v, zero_locals, int_locals);
            }
            None
        }
        Expr::Array(items) => {
            for item in items.iter_mut() {
                changed |= fold_expr_with_locals(item.expr_mut(), zero_locals, int_locals);
            }
            None
        }
        Expr::Seq(items) => {
            for item in items.iter_mut() {
                changed |= fold_expr_with_locals(item, zero_locals, int_locals);
            }
            None
        }
        Expr::Arrow(_, ArrowBody::Expr(b)) => {
            let empty = HashSet::new();
            changed |= fold_expr_with_locals(b, &empty, &empty);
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
    fold_expr_with_locals(expr, &empty, &empty)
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

/// Collects non-parameter local variables declared at the top level of `stmts` whose EVERY
/// assignment in `stmts` produces a modular integer TypedArray (`Uint32Array`, `Int32Array`,
/// `Uint16Array`, `Int16Array`, `Uint8Array`, or `Int8Array` — excluding `Uint8ClampedArray` and
/// float/BigInt views), mapped to their exact element bit-width (`8`, `16`, or `32`).
fn collect_modular_int_typed_arrays(
    stmts: &[Stmt],
    local_names: &HashSet<String>,
    known_has_new: Option<bool>,
) -> HashMap<String, u8> {
    if local_names.is_empty() || !known_has_new.unwrap_or_else(|| {
        any_local_expr_in_stmts(stmts, |e| {
            matches!(
                e,
                Expr::New(c, _)
                    if matches!(c.as_ref(), Expr::Ident(id) if is_modular_int_typed_array_ctor(id))
            )
        })
    }) {
        return HashMap::new();
    }
    let mut declared_counts: HashMap<&str, usize> = HashMap::new();
    for stmt in stmts {
        match stmt {
            Stmt::Let(n, _) | Stmt::Const(n, _) => {
                *declared_counts.entry(n.as_str()).or_default() += 1;
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    *declared_counts.entry(n.as_str()).or_default() += 1;
                }
            }
            _ => {}
        }
    }
    if declared_counts.is_empty() {
        return HashMap::new();
    }
    let mut disqualified: HashSet<&str> = HashSet::new();
    let mut has_write: HashSet<&str> = HashSet::new();
    let mut total_decls: HashMap<&str, usize> = HashMap::new();
    let mut direct_bits: HashMap<&str, u8> = HashMap::new();
    let mut deps: HashMap<&str, Vec<&str>> = HashMap::new();
    let scan = visit_local_writes_stmts(stmts, |name, kind, ctx| {
        if !local_names.contains(name) {
            return;
        }
        let Some(&key) = local_names.get(name).map(|s| s.as_str()).as_ref() else {
            return;
        };
        if ctx.scope.in_closure() {
            if ctx.scope.targets_outer() {
                disqualified.insert(key);
            }
            return;
        }
        match kind {
            LocalWrite::LetUninit => {
                *total_decls.entry(key).or_default() += 1;
            }
            LocalWrite::CatchBinding | LocalWrite::CompoundAssign | LocalWrite::FunctionDecl => {
                disqualified.insert(key);
            }
            LocalWrite::LetInit(rhs) | LocalWrite::ConstInit(rhs) | LocalWrite::Assign(rhs) => {
                if matches!(kind, LocalWrite::LetInit(_) | LocalWrite::ConstInit(_)) {
                    *total_decls.entry(key).or_default() += 1;
                }
                has_write.insert(key);
                match rhs {
                    Expr::New(callee, _)
                        if matches!(
                            callee.as_ref(),
                            Expr::Ident(ctor)
                                if is_modular_int_typed_array_ctor(ctor)
                                    && !local_names.contains(ctor)
                        ) =>
                    {
                        if let Expr::Ident(ctor) = callee.as_ref() {
                            if let Some(bits) = modular_int_typed_array_bits(ctor) {
                                if let Some(&prev) = direct_bits.get(key) {
                                    if prev != bits {
                                        disqualified.insert(key);
                                    }
                                } else {
                                    direct_bits.insert(key, bits);
                                }
                            }
                        }
                    }
                    Expr::Ident(src) => {
                        if let Some(src_key) = local_names.get(src.as_str()) {
                            deps.entry(key).or_default().push(src_key.as_str());
                        } else {
                            disqualified.insert(key);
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
                                if let Some(src_key) = local_names.get(src.as_str()) {
                                    deps.entry(key).or_default().push(src_key.as_str());
                                } else {
                                    disqualified.insert(key);
                                }
                            }
                        }
                    }
                    _ => {
                        disqualified.insert(key);
                    }
                }
            }
        }
    });
    if scan.has_raw {
        return HashMap::new();
    }
    let candidates: HashSet<String> = has_write
        .into_iter()
        .filter(|&n| {
            declared_counts.get(n).copied().unwrap_or(0) == 1
                && total_decls.get(n).copied().unwrap_or(0) == 1
                && !disqualified.contains(n)
        })
        .map(str::to_owned)
        .collect();
    if candidates.is_empty() {
        return HashMap::new();
    }
    // Check nested block shadowing (`let`/`const` inside child blocks) on surviving candidates only.
    let rw = scan_local_rw_usage(stmts, Some(&candidates));
    if rw.has_raw {
        return HashMap::new();
    }
    let mut proven: HashMap<String, Option<u8>> = candidates
        .into_iter()
        .filter(|n| {
            rw.usage
                .get(n)
                .is_some_and(|u| !u.shadowed && !u.in_closure)
        })
        .map(|n| {
            let bits = direct_bits.get(n.as_str()).copied();
            (n, bits)
        })
        .collect();
    if !deps.is_empty() && !proven.is_empty() {
        loop {
            let mut changed = false;
            let snapshot = proven.clone();
            let mut to_remove: Vec<String> = Vec::new();
            for (name, bits) in &mut proven {
                let Some(sources) = deps.get(name.as_str()) else {
                    continue;
                };
                for &s in sources {
                    let Some(&src_bits) = snapshot.get(s) else {
                        to_remove.push(name.clone());
                        break;
                    };
                    if let Some(sb) = src_bits {
                        match *bits {
                            None => {
                                *bits = Some(sb);
                                changed = true;
                            }
                            Some(cur) if cur != sb => {
                                to_remove.push(name.clone());
                                break;
                            }
                            Some(_) => {}
                        }
                    }
                }
            }
            if !to_remove.is_empty() {
                changed = true;
                for name in to_remove {
                    proven.remove(&name);
                }
            }
            if !changed {
                break;
            }
        }
    }
    proven
        .into_iter()
        .filter_map(|(name, bits)| bits.map(|b| (name, b)))
        .collect()
}

/// Collects single-write local variables initialized to `+0.0` at top-level whose definition
/// strictly dominates every read in `stmts`, enabling `q + k -> k` and `arr[q + idx] -> arr[idx]`
/// folding even for `let q = 0;` / `const q = 0;` bindings.
fn collect_const_zero_locals(stmts: &[Stmt], local_names: &HashSet<String>) -> HashSet<String> {
    if local_names.is_empty() || stmts.len() < 2 {
        return HashSet::new();
    }
    // Cheap top-level pre-filter: only top-level bindings initialized to `+0.0` with at least one
    // trailing statement can qualify. Avoids any AST walk on the vast majority of functions.
    struct ZeroCandInfo {
        def_stmt_idx: usize,
        writes: usize,
        reads: usize,
        decls: usize,
        first_read_stmt_idx: usize,
        in_closure: bool,
        shadowed: bool,
    }
    let mut cands: HashMap<&str, ZeroCandInfo> = HashMap::new();
    for (i, stmt) in stmts[..stmts.len() - 1].iter().enumerate() {
        let mut add = |name: &str, rhs: &Expr| {
            if is_pos_zero(rhs) && local_names.contains(name) {
                if let Some(key) = local_names.get(name) {
                    cands.entry(key.as_str()).or_insert(ZeroCandInfo {
                        def_stmt_idx: i,
                        writes: 0,
                        reads: 0,
                        decls: 0,
                        first_read_stmt_idx: usize::MAX,
                        in_closure: false,
                        shadowed: false,
                    });
                }
            }
        };
        match stmt {
            Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => add(name, rhs),
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    if let Some(rhs) = init {
                        add(name, rhs);
                    }
                }
            }
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => add(name, rhs),
            _ => {}
        }
    }
    if cands.is_empty() {
        return HashSet::new();
    }
    struct ZeroScan<'a> {
        cands: HashMap<&'a str, ZeroCandInfo>,
        cur_stmt_idx: usize,
        in_closure: bool,
        has_raw: bool,
    }
    impl ZeroScan<'_> {
        fn note_write(&mut self, name: &str) {
            if let Some(u) = self.cands.get_mut(name) {
                u.writes += 1;
                u.in_closure |= self.in_closure;
            }
        }
        fn note_read(&mut self, name: &str) {
            if let Some(u) = self.cands.get_mut(name) {
                u.reads += 1;
                if self.cur_stmt_idx < u.first_read_stmt_idx {
                    u.first_read_stmt_idx = self.cur_stmt_idx;
                }
                u.in_closure |= self.in_closure;
            }
        }
        fn note_decl(&mut self, name: &str) {
            if !self.in_closure {
                if let Some(u) = self.cands.get_mut(name) {
                    u.decls += 1;
                }
            }
        }
        fn note_shadow(&mut self, name: &str, in_cl: bool) {
            if let Some(u) = self.cands.get_mut(name) {
                u.shadowed = true;
                u.in_closure |= in_cl;
            }
        }
        fn enter_closure(&mut self, params: &[String], body: impl FnOnce(&mut Self)) {
            for p in params {
                self.note_shadow(p, true);
            }
            let prev = self.in_closure;
            self.in_closure = true;
            body(self);
            self.in_closure = prev;
        }
    }
    impl Visit for ZeroScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.has_raw {
                return;
            }
            match stmt {
                Stmt::Let(n, None) => self.note_decl(n),
                Stmt::Let(n, Some(e)) | Stmt::Const(n, e) => {
                    self.note_decl(n);
                    self.note_write(n);
                    self.visit_expr(e);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        self.note_decl(n);
                        if let Some(e) = init {
                            self.note_write(n);
                            self.visit_expr(e);
                        }
                    }
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    self.note_shadow(binding, self.in_closure);
                    self.visit_stmts(body);
                    self.visit_stmts(handler);
                }
                Stmt::FunctionDecl { name, params, body } => {
                    self.note_shadow(name, self.in_closure);
                    self.enter_closure(params, |s| s.visit_stmts(body));
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.has_raw {
                return;
            }
            match expr {
                Expr::Raw(_) => self.has_raw = true,
                Expr::Ident(n) => self.note_read(n),
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(n) = lhs {
                        self.note_write(n);
                        if matches!(expr, Expr::CompoundAssign(..)) {
                            self.note_read(n);
                        }
                    } else {
                        self.visit_assign_target(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::Arrow(params, body) => self.enter_closure(params, |s| match body {
                    ArrowBody::Expr(e) => s.visit_expr(e),
                    ArrowBody::Block(stmts) => s.visit_stmts(stmts),
                }),
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut scan = ZeroScan {
        cands,
        cur_stmt_idx: 0,
        in_closure: false,
        has_raw: false,
    };
    for (i, stmt) in stmts.iter().enumerate() {
        scan.cur_stmt_idx = i;
        scan.visit_stmt(stmt);
        if scan.has_raw {
            return HashSet::new();
        }
    }
    scan.cands
        .into_iter()
        .filter_map(|(name, u)| {
            (u.writes == 1
                && u.reads >= 1
                && u.decls <= 1
                && !u.in_closure
                && !u.shadowed
                && u.first_read_stmt_idx > u.def_stmt_idx)
                .then(|| name.to_owned())
        })
        .collect()
}

/// Collects non-parameter local variables with a dominating top-level initialization whose EVERY
/// write in `stmts` produces a proven non-`-0.0` JS `Number` (typically loop counters and integer
/// indices initialized to `0` and updated by `+`/`-`/`+=`/`-=`/bitwise ops).
#[expect(
    clippy::too_many_lines,
    reason = "single-pass AST write/read collector paired with greatest-fixed-point numeric pruning"
)]
fn collect_proven_int_locals(stmts: &[Stmt], local_names: &HashSet<String>) -> HashSet<String> {
    if local_names.is_empty() || stmts.len() < 2 {
        return HashSet::new();
    }
    enum IntWrite<'a> {
        Assign(&'a Expr),
        CompoundAddSub(&'a Expr),
    }
    struct IntCandInfo<'a> {
        def_stmt_idx: usize,
        writes: Vec<IntWrite<'a>>,
        has_invalid_write: bool,
        reads: usize,
        decls: usize,
        first_read_stmt_idx: usize,
        in_closure: bool,
        shadowed: bool,
    }
    let mut cands: HashMap<&str, IntCandInfo<'_>> = HashMap::new();
    for (i, stmt) in stmts[..stmts.len() - 1].iter().enumerate() {
        let mut add = |name: &str| {
            if let Some(key) = local_names.get(name) {
                cands.entry(key.as_str()).or_insert(IntCandInfo {
                    def_stmt_idx: i,
                    writes: Vec::new(),
                    has_invalid_write: false,
                    reads: 0,
                    decls: 0,
                    first_read_stmt_idx: usize::MAX,
                    in_closure: false,
                    shadowed: false,
                });
            }
        };
        match stmt {
            Stmt::Let(name, Some(_)) | Stmt::Const(name, _) => add(name),
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    if init.is_some() {
                        add(name);
                    }
                }
            }
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), _)) => add(name),
            _ => {}
        }
    }
    if cands.is_empty() {
        return HashSet::new();
    }

    struct IntScan<'a> {
        cands: HashMap<&'a str, IntCandInfo<'a>>,
        cur_stmt_idx: usize,
        in_closure: bool,
        has_raw: bool,
    }
    impl<'a> IntScan<'a> {
        fn note_assign(&mut self, name: &str, rhs: &'a Expr) {
            if let Some(u) = self.cands.get_mut(name) {
                u.writes.push(IntWrite::Assign(rhs));
                u.in_closure |= self.in_closure;
            }
        }
        fn note_compound(&mut self, name: &str, op: CompoundOp, rhs: &'a Expr) {
            if let Some(u) = self.cands.get_mut(name) {
                if matches!(op, CompoundOp::Add | CompoundOp::Sub) {
                    u.writes.push(IntWrite::CompoundAddSub(rhs));
                } else {
                    u.has_invalid_write = true;
                }
                u.in_closure |= self.in_closure;
            }
        }
        fn note_read(&mut self, name: &str) {
            if let Some(u) = self.cands.get_mut(name) {
                u.reads += 1;
                if self.cur_stmt_idx < u.first_read_stmt_idx {
                    u.first_read_stmt_idx = self.cur_stmt_idx;
                }
                u.in_closure |= self.in_closure;
            }
        }
        fn note_decl(&mut self, name: &str) {
            if !self.in_closure {
                if let Some(u) = self.cands.get_mut(name) {
                    u.decls += 1;
                }
            }
        }
        fn note_shadow(&mut self, name: &str, in_cl: bool) {
            if let Some(u) = self.cands.get_mut(name) {
                u.shadowed = true;
                u.in_closure |= in_cl;
            }
        }
        fn enter_closure(&mut self, params: &[String], body: impl FnOnce(&mut Self)) {
            for p in params {
                self.note_shadow(p, true);
            }
            let prev = self.in_closure;
            self.in_closure = true;
            body(self);
            self.in_closure = prev;
        }
        fn scan_stmt(&mut self, stmt: &'a Stmt) {
            if self.has_raw {
                return;
            }
            match stmt {
                Stmt::Let(n, None) => self.note_decl(n),
                Stmt::Let(n, Some(e)) | Stmt::Const(n, e) => {
                    self.note_decl(n);
                    self.note_assign(n, e);
                    self.scan_expr(e);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        self.note_decl(n);
                        if let Some(e) = init {
                            self.note_assign(n, e);
                            self.scan_expr(e);
                        }
                    }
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
                    self.note_shadow(binding, self.in_closure);
                    for s in body {
                        self.scan_stmt(s);
                    }
                    for s in handler {
                        self.scan_stmt(s);
                    }
                }
                Stmt::FunctionDecl { name, params, body } => {
                    self.note_shadow(name, self.in_closure);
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
            if self.has_raw {
                return;
            }
            match expr {
                Expr::Raw(_) => self.has_raw = true,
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
                Expr::Call(callee, args) | Expr::New(callee, args) => {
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
                        self.note_assign(n, rhs);
                    } else {
                        self.scan_target(lhs);
                    }
                    self.scan_expr(rhs);
                }
                Expr::CompoundAssign(op, lhs, rhs) => {
                    if let AssignTarget::Ident(n) = lhs {
                        self.note_compound(n, *op, rhs);
                        self.note_read(n);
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

    let mut scan = IntScan {
        cands,
        cur_stmt_idx: 0,
        in_closure: false,
        has_raw: false,
    };
    for (i, stmt) in stmts.iter().enumerate() {
        scan.cur_stmt_idx = i;
        scan.scan_stmt(stmt);
        if scan.has_raw {
            return HashSet::new();
        }
    }

    // Greatest fixed point over dominating-initialized candidates: because every candidate has
    // `first_read_stmt_idx > def_stmt_idx`, the initial-value dependency graph is acyclic.
    let mut active: Vec<(&str, Vec<IntWrite<'_>>)> = scan
        .cands
        .into_iter()
        .filter_map(|(name, u)| {
            (!u.writes.is_empty()
                && !u.has_invalid_write
                && u.reads >= 1
                && u.decls <= 1
                && !u.in_closure
                && !u.shadowed
                && u.first_read_stmt_idx > u.def_stmt_idx)
                .then_some((name, u.writes))
        })
        .collect();
    let mut proven: HashSet<String> = active.iter().map(|(n, _)| (*n).to_owned()).collect();
    loop {
        let mut removed = false;
        active.retain(|(name, writes)| {
            let ok = writes.iter().all(|w| match w {
                IntWrite::Assign(rhs) | IntWrite::CompoundAddSub(rhs) => {
                    is_guaranteed_int_expr_with(rhs, &proven)
                }
            });
            if !ok {
                proven.remove(*name);
                removed = true;
            }
            ok
        });
        if !removed {
            break;
        }
    }
    proven
}

/// Simplifies discarded-result stores into a proven modular integer TypedArray (`Uint32Array`,
/// `Int32Array`, `Uint16Array`, `Int16Array`, `Uint8Array`, `Int8Array`), since
/// `IntegerIndexedElementSet` implicitly performs modular `ToUintN`/`ToIntN` truncation:
/// - `arr[i] = x >>> 0` -> `arr[i] = x` (or `(a + b) | 0` for unguarded arithmetic).
/// - `u8_or_i8[i] = x & 255` -> `u8_or_i8[i] = x` (likewise `& 65535` on 16-bit views).
/// - `u8_or_i8[i] = (x << 24) >> 24` -> `u8_or_i8[i] = x` (likewise `<< 16 >> 16` on 16-bit views).
fn simplify_typed_array_store_ushr(
    expr: &mut Expr,
    int_typed_arrays: &HashMap<String, u8>,
    zero_locals: &HashSet<String>,
    int_locals: &HashSet<String>,
) -> bool {
    let Expr::Assign(AssignTarget::Index(arr, _), rhs) = expr else {
        return false;
    };
    let Expr::Ident(arr_name) = arr.as_ref() else {
        return false;
    };
    let Some(&bits) = int_typed_arrays.get(arr_name) else {
        return false;
    };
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
            fold_expr_with_locals(&mut coerced, zero_locals, int_locals);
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

struct StmtFolder<'a> {
    local_names: &'a HashSet<String>,
    zero_locals: &'a HashSet<String>,
    int_locals: &'a HashSet<String>,
    int_typed_arrays: &'a HashMap<String, u8>,
    changed: bool,
}

impl VisitMut for StmtFolder<'_> {
    fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
        let mut i = 0;
        while i < stmts.len() {
            self.visit_stmt_mut(&mut stmts[i]);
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
                        i += count;
                        continue;
                    }
                }
                Stmt::If(Expr::Bool(_), _, _) => {
                    let taken = std::mem::replace(&mut stmts[i], Stmt::Block(Vec::new()));
                    let Stmt::If(Expr::Bool(b), then_b, else_b) = taken else {
                        unreachable!()
                    };
                    let replacement = if b {
                        then_b
                    } else {
                        else_b.unwrap_or_default()
                    };
                    let count = replacement.len();
                    stmts.splice(i..=i, replacement);
                    self.changed = true;
                    i += count;
                    continue;
                }
                Stmt::If(cond, then_b, else_b)
                    if then_b.is_empty() && else_b.as_ref().is_none_or(Vec::is_empty) =>
                {
                    if expr_has_side_effect(cond) {
                        let taken = std::mem::replace(&mut stmts[i], Stmt::Block(Vec::new()));
                        let Stmt::If(cond, _, _) = taken else {
                            unreachable!()
                        };
                        stmts[i] = Stmt::ExprStmt(cond);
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
                    fold_expr_with_locals(&mut neg, self.zero_locals, self.int_locals);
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
                Stmt::If(_, _, Some(_)) => {
                    if let Some(folded) =
                        try_fold_duplicate_strict_eq_if(&stmts[i], self.local_names)
                    {
                        stmts[i] = folded;
                        self.changed = true;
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
                        fold_expr_with_locals(&mut combined, self.zero_locals, self.int_locals);
                        *c1 = combined;
                    }
                    self.changed = true;
                    continue;
                }
                _ => {}
            }
            i += 1;
        }
    }

    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if matches!(stmt, Stmt::FunctionDecl { .. }) {
            return;
        }
        jsast::walk_stmt_mut(self, stmt);
        if let Stmt::If(cond, _, _) | Stmt::While(cond, _) = stmt {
            self.changed |= unwrap_double_not_cond(cond);
        }
        if !self.int_typed_arrays.is_empty() {
            if let Stmt::ExprStmt(expr) = stmt {
                match expr {
                    Expr::Assign(..) => {
                        self.changed |= simplify_typed_array_store_ushr(
                            expr,
                            self.int_typed_arrays,
                            self.zero_locals,
                            self.int_locals,
                        );
                    }
                    Expr::Seq(items) => {
                        for item in items {
                            self.changed |= simplify_typed_array_store_ushr(
                                item,
                                self.int_typed_arrays,
                                self.zero_locals,
                                self.int_locals,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        self.changed |= fold_expr_with_locals(expr, self.zero_locals, self.int_locals);
    }
}

fn fold_stmt(stmt: &mut Stmt, local_names: &HashSet<String>) -> bool {
    let empty = HashSet::new();
    let empty_ta = HashMap::new();
    let mut folder = StmtFolder {
        local_names,
        zero_locals: &empty,
        int_locals: &empty,
        int_typed_arrays: &empty_ta,
        changed: false,
    };
    folder.visit_stmt_mut(stmt);
    folder.changed
}

pub(super) fn fold_stmt_list_with_hint(
    stmts: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
    known_has_int_typed_array_new: Option<bool>,
) -> bool {
    let zero_locals = collect_const_zero_locals(stmts, local_names);
    let int_locals = collect_proven_int_locals(stmts, local_names);
    let int_typed_arrays =
        collect_modular_int_typed_arrays(stmts, local_names, known_has_int_typed_array_new);
    let mut folder = StmtFolder {
        local_names,
        zero_locals: &zero_locals,
        int_locals: &int_locals,
        int_typed_arrays: &int_typed_arrays,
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
}
