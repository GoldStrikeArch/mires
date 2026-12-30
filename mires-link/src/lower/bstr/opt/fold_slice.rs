//! Folds byte-slice roundtrips over `__rt.bstr_bytes` directly into `.slice(...)`, and folds
//! constant `__rt.bstr_char` / `__rt.bstr_of` / `__rt.bstr_in` / `__rt.bstr_out` expressions.

use mires_jsast::ptr;
use mires_runtime::rt_helper::ShimHelper;

use crate::jsast::{self, BinOp, Expr, UnOp};

use super::super::super::js::ast_util::{
    exact_u32, exact_u8, expr_has_side_effect, ident_member, is_simple_atom, is_zero_num,
};
use super::super::{byte_string, ByteStrExpr};
use super::{rt_shim_call, strip_u32_wrap, unwrap_rt_unary};

const MAX_ASCII_EXPR_DEPTH: u8 = 16;

fn is_provably_u7(expr: &Expr, depth: u8) -> bool {
    if depth >= MAX_ASCII_EXPR_DEPTH {
        return false;
    }
    if let Some(n) = exact_u32(expr) {
        return n < 128;
    }
    match expr {
        Expr::Binary(BinOp::BitAnd, l, r) => {
            exact_u32(l).is_some_and(|m| m < 128) || exact_u32(r).is_some_and(|m| m < 128)
        }
        Expr::Binary(BinOp::UShr, _, r) => exact_u32(r).is_some_and(|s| (25..=31).contains(&s)),
        Expr::Cond(_, t, f) => is_provably_u7(t, depth + 1) && is_provably_u7(f, depth + 1),
        Expr::Seq(items) => items.last().is_some_and(|e| is_provably_u7(e, depth + 1)),
        _ => false,
    }
}

/// Returns `true` iff `expr` is guaranteed to evaluate to a JS `number` primitive.
fn is_provably_js_number(expr: &Expr, depth: u8) -> bool {
    if depth >= MAX_ASCII_EXPR_DEPTH {
        return false;
    }
    match expr {
        Expr::Num(_) => true,
        Expr::Unary(UnOp::Neg | UnOp::BitNot, inner) => is_provably_js_number(inner, depth + 1),
        Expr::Binary(BinOp::UShr, _, _) => true,
        Expr::Binary(
            BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Rem
            | BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr,
            l,
            r,
        ) => is_provably_js_number(l, depth + 1) || is_provably_js_number(r, depth + 1),
        Expr::Binary(BinOp::Add, l, r) => {
            is_provably_js_number(l, depth + 1) && is_provably_js_number(r, depth + 1)
        }
        Expr::Cond(_, t, f) | Expr::Binary(BinOp::And | BinOp::Or, t, f) => {
            is_provably_js_number(t, depth + 1) && is_provably_js_number(f, depth + 1)
        }
        Expr::Seq(items) => items
            .last()
            .is_some_and(|e| is_provably_js_number(e, depth + 1)),
        Expr::Member(obj, prop) if prop == "length" => {
            matches!(obj.as_ref(), Expr::Array(_) | Expr::Str(_))
                || is_provably_ascii_js_str_depth(obj, depth + 1)
        }
        Expr::Call(callee, _) => match callee.as_ref() {
            Expr::Ident(id) => id == "Number",
            Expr::Member(obj, prop) => match obj.as_ref() {
                Expr::Ident(base) if base == "Math" => matches!(
                    prop.as_str(),
                    "abs"
                        | "acos"
                        | "acosh"
                        | "asin"
                        | "asinh"
                        | "atan"
                        | "atan2"
                        | "atanh"
                        | "cbrt"
                        | "ceil"
                        | "clz32"
                        | "cos"
                        | "cosh"
                        | "exp"
                        | "expm1"
                        | "floor"
                        | "fround"
                        | "hypot"
                        | "imul"
                        | "log"
                        | "log10"
                        | "log1p"
                        | "log2"
                        | "max"
                        | "min"
                        | "pow"
                        | "random"
                        | "round"
                        | "sign"
                        | "sin"
                        | "sinh"
                        | "sqrt"
                        | "tan"
                        | "tanh"
                        | "trunc"
                ),
                Expr::Ident(base) if base == "Number" => {
                    matches!(prop.as_str(), "parseInt" | "parseFloat")
                }
                _ => false,
            },
            _ => false,
        },
        _ => false,
    }
}

/// Returns `true` iff `expr` is guaranteed to evaluate to a non-nullish JS scalar
/// (`number | bigint | boolean`), whose `ToString` / `.toString()` representation is strictly
/// ASCII. Fails closed on arbitrary identifiers, member reads, and objects.
fn is_provably_non_nullish_ascii_scalar(expr: &Expr, depth: u8) -> bool {
    if depth >= MAX_ASCII_EXPR_DEPTH {
        return false;
    }
    if is_provably_js_number(expr, depth) {
        return true;
    }
    match expr {
        Expr::Bool(_) | Expr::BigInt(_) => true,
        Expr::Unary(UnOp::Not | UnOp::Neg | UnOp::BitNot, _) => true,
        Expr::Binary(
            BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Rem
            | BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::Eq
            | BinOp::Ne
            | BinOp::StrictEq
            | BinOp::StrictNe
            | BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge
            | BinOp::Instanceof,
            _,
            _,
        ) => true,
        Expr::Binary(BinOp::Add, l, r) => {
            is_provably_non_nullish_ascii_scalar(l, depth + 1)
                && is_provably_non_nullish_ascii_scalar(r, depth + 1)
        }
        Expr::Cond(_, t, f) | Expr::Binary(BinOp::And | BinOp::Or, t, f) => {
            is_provably_non_nullish_ascii_scalar(t, depth + 1)
                && is_provably_non_nullish_ascii_scalar(f, depth + 1)
        }
        Expr::Seq(items) => items
            .last()
            .is_some_and(|e| is_provably_non_nullish_ascii_scalar(e, depth + 1)),
        Expr::Call(callee, _) => match callee.as_ref() {
            Expr::Ident(id) => matches!(id.as_str(), "Boolean" | "BigInt" | "Number"),
            Expr::Member(obj, prop) => match obj.as_ref() {
                Expr::Ident(base) if base == "BigInt" => {
                    matches!(prop.as_str(), "asIntN" | "asUintN")
                }
                Expr::Ident(base) if base == "Number" => matches!(
                    prop.as_str(),
                    "isFinite" | "isInteger" | "isNaN" | "isSafeInteger"
                ),
                Expr::Ident(base) if base == "Array" => prop == "isArray",
                Expr::Ident(base) if base == "ArrayBuffer" => prop == "isView",
                _ => false,
            },
            _ => false,
        },
        _ => false,
    }
}

/// Returns `true` iff `expr` is guaranteed to evaluate to a JS primitive scalar
/// (`number | bigint | boolean | null | undefined`) whose string conversion is strictly ASCII.
fn is_provably_ascii_js_scalar(expr: &Expr, depth: u8) -> bool {
    if depth >= MAX_ASCII_EXPR_DEPTH {
        return false;
    }
    matches!(expr, Expr::Null | Expr::Undefined)
        || is_provably_non_nullish_ascii_scalar(expr, depth)
}

/// Returns `true` iff `expr` is guaranteed to evaluate to a JS `string` whose UTF-16 code units
/// are all `< 128` (strictly ASCII), making `__rt.bstr_in(expr)` / `__rt.bstr_out(expr)` an exact
/// identity. Fails closed on unknown variables, host strings, and object expressions.
pub(super) fn is_provably_ascii_js_str(expr: &Expr) -> bool {
    is_provably_ascii_js_str_depth(expr, 0)
}

fn is_provably_ascii_js_str_depth(expr: &Expr, depth: u8) -> bool {
    if depth >= MAX_ASCII_EXPR_DEPTH {
        return false;
    }
    match expr {
        Expr::Str(s) => s.bytes().all(|b| b < 128),
        Expr::Unary(UnOp::TypeOf, _) => true,
        Expr::Binary(BinOp::Add, l, r) => {
            let l_str = is_provably_ascii_js_str_depth(l, depth + 1);
            let r_str = is_provably_ascii_js_str_depth(r, depth + 1);
            (l_str && (r_str || is_provably_ascii_js_scalar(r, depth + 1)))
                || (r_str && is_provably_ascii_js_scalar(l, depth + 1))
        }
        Expr::Binary(BinOp::And | BinOp::Or, l, r) | Expr::Cond(_, l, r) => {
            is_provably_ascii_js_str_depth(l, depth + 1)
                && is_provably_ascii_js_str_depth(r, depth + 1)
        }
        Expr::Seq(items) => items
            .last()
            .is_some_and(|e| is_provably_ascii_js_str_depth(e, depth + 1)),
        Expr::Call(callee, args) => is_provably_ascii_js_str_call(expr, callee, args, depth + 1),
        _ => false,
    }
}

fn is_provably_ascii_js_str_call(
    expr: &Expr,
    callee: &Expr,
    args: &[jsast::ArgOrElem],
    depth: u8,
) -> bool {
    if let Some((helper, helper_args)) = rt_shim_call(expr) {
        return match helper {
            ShimHelper::F64DisplayStr
            | ShimHelper::F32DisplayStr
            | ShimHelper::FmtFloatFixed
            | ShimHelper::FmtIntHex
            | ShimHelper::FmtIntDec => true,
            ShimHelper::BstrChar => matches!(
                helper_args,
                [jsast::ArgOrElem::Value(n)] if is_provably_u7(n, depth)
            ),
            ShimHelper::BstrIn
            | ShimHelper::BstrOut
            | ShimHelper::HstrIn
            | ShimHelper::BstrSlice
            | ShimHelper::BstrTrim
            | ShimHelper::BstrTrimStart
            | ShimHelper::BstrTrimEnd
            | ShimHelper::StrTrimAscii
            | ShimHelper::StrTrimAsciiStart
            | ShimHelper::StrTrimAsciiEnd
            | ShimHelper::BstrToLowercase
            | ShimHelper::BstrToUppercase
            | ShimHelper::HostStrToLowercase
            | ShimHelper::HostStrToUppercase => matches!(
                helper_args.first(),
                Some(jsast::ArgOrElem::Value(a0)) if is_provably_ascii_js_str_depth(a0, depth)
            ),
            _ => false,
        };
    }

    match callee {
        Expr::Ident(id) if id == "String" => match args {
            [] => true,
            [jsast::ArgOrElem::Value(arg)] => {
                is_provably_ascii_js_str_depth(arg, depth)
                    || is_provably_ascii_js_scalar(arg, depth)
            }
            _ => false,
        },
        Expr::Member(obj, method) => {
            if matches!(obj.as_ref(), Expr::Ident(base) if base == "String")
                && method == "fromCharCode"
            {
                return args
                    .iter()
                    .all(|a| a.as_value().is_some_and(|e| is_provably_u7(e, depth)));
            }
            match method.as_str() {
                "toString" => {
                    let valid_radix = args.is_empty()
                        || matches!(
                            args,
                            [jsast::ArgOrElem::Value(r)]
                                if exact_u32(r).is_some_and(|rad| (2..=36).contains(&rad))
                        );
                    (valid_radix && is_provably_non_nullish_ascii_scalar(obj, depth))
                        || (args.is_empty() && is_provably_ascii_js_str_depth(obj, depth))
                }
                "toFixed" | "toExponential" | "toPrecision" => is_provably_js_number(obj, depth),
                "toUpperCase" | "toLowerCase" | "trim" | "trimStart" | "trimEnd" | "slice"
                | "substring" | "repeat" | "charAt" => is_provably_ascii_js_str_depth(obj, depth),
                "padStart" | "padEnd" => {
                    is_provably_ascii_js_str_depth(obj, depth)
                        && match args {
                            [jsast::ArgOrElem::Value(_)] => true,
                            [jsast::ArgOrElem::Value(_), jsast::ArgOrElem::Value(pad)] => {
                                is_provably_ascii_js_str_depth(pad, depth)
                                    || is_provably_ascii_js_scalar(pad, depth)
                            }
                            _ => false,
                        }
                }
                "concat" => {
                    is_provably_ascii_js_str_depth(obj, depth)
                        && args.iter().all(|a| {
                            a.as_value().is_some_and(|e| {
                                is_provably_ascii_js_str_depth(e, depth)
                                    || is_provably_ascii_js_scalar(e, depth)
                            })
                        })
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// Folds constant byte-string helper calls:
/// - `__rt.bstr_char(N)` for a constant valid Unicode scalar `N` -> UTF-8 byte-string literal;
/// - `__rt.bstr_of(buf, off, 0)` with side-effect-free `buf`/`off` -> `""`;
/// - `__rt.bstr_of([b0, b1, ...], off, len)` with constant in-bounds byte literals -> literal;
/// - `__rt.bstr_in("ASCII")` / `__rt.bstr_out("ASCII")` -> `"ASCII"`.
pub(super) fn try_fold_bstr_const_expr(expr: &Expr) -> Option<Expr> {
    match rt_shim_call(expr)? {
        (ShimHelper::BstrChar, [jsast::ArgOrElem::Value(n)]) => {
            let ch = char::from_u32(exact_u32(n)?)?;
            let mut buf = [0u8; 4];
            Some(
                ByteStrExpr::from_encoded_literal(byte_string(ch.encode_utf8(&mut buf)))
                    .into_expr(),
            )
        }
        (
            ShimHelper::BstrOf,
            [jsast::ArgOrElem::Value(buf), jsast::ArgOrElem::Value(off), jsast::ArgOrElem::Value(len)],
        ) => {
            if is_zero_num(len) && !expr_has_side_effect(buf) && !expr_has_side_effect(off) {
                return Some(ByteStrExpr::empty().into_expr());
            }
            let Expr::Array(elems) = buf else {
                return None;
            };
            if elems.iter().any(jsast::ArgOrElem::is_spread) {
                return None;
            }
            let start = exact_u32(off)? as usize;
            let count = exact_u32(len)? as usize;
            let end = start.checked_add(count)?;
            let slice = elems.get(start..end)?;
            let out: String = slice
                .iter()
                .map(|e| e.as_value().and_then(exact_u8).map(char::from))
                .collect::<Option<_>>()?;
            Some(ByteStrExpr::from_encoded_literal(out).into_expr())
        }
        (
            ShimHelper::BstrIn | ShimHelper::BstrOut | ShimHelper::HstrIn,
            [jsast::ArgOrElem::Value(s)],
        ) if is_provably_ascii_js_str(s) => Some(s.clone()),
        (ShimHelper::HstrIn, [jsast::ArgOrElem::Value(s)])
            if unwrap_rt_unary(s, ShimHelper::HstrIn).is_some()
                || unwrap_rt_unary(s, ShimHelper::BstrOut).is_some() =>
        {
            Some(s.clone())
        }
        (ShimHelper::BstrIn, [jsast::ArgOrElem::Value(s)]) => {
            let inner = unwrap_rt_unary(s, ShimHelper::HstrIn)?;
            Some(jsast::call(
                super::rt_member_expr(ShimHelper::BstrIn),
                vec![inner.clone()],
            ))
        }
        (ShimHelper::BstrOut, [jsast::ArgOrElem::Value(s)]) => {
            let inner = unwrap_rt_unary(s, ShimHelper::BstrIn)?;
            Some(jsast::call(
                super::rt_member_expr(ShimHelper::HstrIn),
                vec![inner.clone()],
            ))
        }
        (ShimHelper::BstrSlice, [jsast::ArgOrElem::Value(s), jsast::ArgOrElem::Value(start)]) => {
            if is_zero_num(start) {
                return Some(s.clone());
            }
            if let (Expr::Str(lit), Some(a)) = (s, exact_u32(start)) {
                if lit.chars().all(|c| (c as u32) <= 0xff) {
                    let a = a as usize;
                    let len = lit.chars().count();
                    if a <= len {
                        let sub: String = lit.chars().skip(a).collect();
                        return Some(ByteStrExpr::from_encoded_literal(sub).into_expr());
                    }
                }
            }
            None
        }
        (
            ShimHelper::BstrSlice,
            [jsast::ArgOrElem::Value(s), jsast::ArgOrElem::Value(start), jsast::ArgOrElem::Value(end)],
        ) => {
            if start == end && !expr_has_side_effect(s) && !expr_has_side_effect(start) {
                return Some(ByteStrExpr::empty().into_expr());
            }
            if is_zero_num(start)
                && is_simple_atom(s)
                && matches!(end, Expr::Member(obj, prop) if prop == "length" && obj.as_ref() == s)
            {
                return Some(s.clone());
            }
            if let (Expr::Str(lit), Some(a), Some(b)) = (s, exact_u32(start), exact_u32(end)) {
                if lit.chars().all(|c| (c as u32) <= 0xff) {
                    let (a, b) = (a as usize, b as usize);
                    let len = lit.chars().count();
                    if a <= b && b <= len {
                        let sub: String = lit.chars().skip(a).take(b - a).collect();
                        return Some(ByteStrExpr::from_encoded_literal(sub).into_expr());
                    }
                }
            }
            None
        }
        _ => None,
    }
}

struct BstrSfpParts<'a> {
    ptr: &'a Expr,
    len: &'a Expr,
    /// When a side-effecting `len` RHS was bound to a temp ahead of `ptr`, preserve
    /// `(temp_name, rhs)` before evaluating `ptr`.
    pre_len_bind: Option<(&'a str, &'a Expr)>,
}

/// Unwraps a slice-from-parts expression feeding `__rt.bstr_of`:
/// - `__rt.{sfp,slice_from_parts}(ptr, len)`
/// - `__rt.slice_from_parts(ptr, len, 1)`
/// - `__rt.slice_from_parts(__rt.pod_field_byte(ptr, len), len, 1)`
/// - `($tL = len_rhs, __rt.slice_from_parts(__rt.pod_field_byte(ptr, $tL), $tL, 1))`
fn match_bstr_sfp_parts(expr: &Expr) -> Option<BstrSfpParts<'_>> {
    if let Some((len_temp, len_rhs, call_expr)) = match_temp_seq(expr) {
        if let Some((
            ShimHelper::SliceFromParts,
            [jsast::ArgOrElem::Value(ptr_arg), jsast::ArgOrElem::Value(len_arg), jsast::ArgOrElem::Value(Expr::Num(tag))],
        )) = rt_shim_call(call_expr)
        {
            if *tag == 1.0 && matches!(len_arg, Expr::Ident(id) if id == len_temp) {
                if let Some((
                    ShimHelper::PodFieldByte,
                    [jsast::ArgOrElem::Value(inner_ptr), jsast::ArgOrElem::Value(Expr::Ident(pod_id))],
                )) = rt_shim_call(ptr_arg)
                {
                    if pod_id == len_temp {
                        return if !expr_has_side_effect(len_rhs) {
                            Some(BstrSfpParts {
                                ptr: inner_ptr,
                                len: len_rhs,
                                pre_len_bind: None,
                            })
                        } else {
                            Some(BstrSfpParts {
                                ptr: inner_ptr,
                                len: len_arg,
                                pre_len_bind: Some((len_temp, len_rhs)),
                            })
                        };
                    }
                }
            }
        }
    }
    match rt_shim_call(expr)? {
        (
            ShimHelper::Sfp | ShimHelper::SliceFromParts,
            [jsast::ArgOrElem::Value(sfp_ptr), jsast::ArgOrElem::Value(len_expr)],
        ) => Some(BstrSfpParts {
            ptr: sfp_ptr,
            len: len_expr,
            pre_len_bind: None,
        }),
        (
            ShimHelper::SliceFromParts,
            [jsast::ArgOrElem::Value(ptr_arg), jsast::ArgOrElem::Value(len_expr), jsast::ArgOrElem::Value(Expr::Num(tag))],
        ) if *tag == 1.0 => {
            if let Some((
                ShimHelper::PodFieldByte,
                [jsast::ArgOrElem::Value(inner_ptr), jsast::ArgOrElem::Value(pod_len)],
            )) = rt_shim_call(ptr_arg)
            {
                if pod_len == len_expr && !expr_has_side_effect(pod_len) {
                    return Some(BstrSfpParts {
                        ptr: inner_ptr,
                        len: len_expr,
                        pre_len_bind: None,
                    });
                }
                return None;
            }
            Some(BstrSfpParts {
                ptr: ptr_arg,
                len: len_expr,
                pre_len_bind: None,
            })
        }
        _ => None,
    }
}

/// Maximum slice length for which `__rt.bstr_slice` never propagates `_bsub_prop`, so bare
/// `s.slice(...)` is strictly equivalent and faster.
const BSTR_SLICE_PROPAGATE_MIN: u32 = 64;

fn slice_statically_short(len_expr: &Expr, start_val: &Expr, end_val: &Expr) -> bool {
    if let Some(len) = exact_u32(strip_u32_wrap(len_expr)) {
        return len <= BSTR_SLICE_PROPAGATE_MIN;
    }
    if let (Some(start), Some(end)) = (
        exact_u32(strip_u32_wrap(start_val)),
        exact_u32(strip_u32_wrap(end_val)),
    ) {
        return end.saturating_sub(start) <= BSTR_SLICE_PROPAGATE_MIN;
    }
    false
}

/// Folds `(h = __rt.{sfp,slice_from_parts}(offset(bstr_bytes(S), D), L), __rt.bstr_of(h.$b, h.$o, h.$l))`
/// (and its `RawByteDerefs` 3-arg `PodFieldByte` twin produced by `core::str::traits::SliceIndex::get_unchecked`,
/// `str::split`, `str::lines`, etc.) directly into `__rt.bstr_slice(S, D, E)` (or bare
/// `S.slice(D, E)` when the slice is statically known `<= 64` bytes) with zero byte-array
/// allocation.
pub(super) fn try_fold_bstr_slice_roundtrip(expr: &Expr) -> Option<Expr> {
    try_fold_bstr_slice_roundtrip_with(expr, true)
}

/// Parameterized entry point for [`try_fold_bstr_slice_roundtrip`] that emits `__rt.bstr_slice`
/// (propagating parent `_bstr_memo` byte views for slices not statically known `<= 64` bytes) when
/// `use_bstr_slice` is `true`, or bare `.slice(...)` when `false` or statically short (`<= 64`).
pub(super) fn try_fold_bstr_slice_roundtrip_with(
    expr: &Expr,
    use_bstr_slice: bool,
) -> Option<Expr> {
    let (h_name, sfp_rhs, bstr_of_expr) = match_temp_seq(expr)?;
    let (
        ShimHelper::BstrOf,
        [jsast::ArgOrElem::Value(arg_buf), jsast::ArgOrElem::Value(arg_off), jsast::ArgOrElem::Value(arg_len)],
    ) = rt_shim_call(bstr_of_expr)?
    else {
        return None;
    };
    if ident_member(arg_buf, ptr::BUF) != Some(h_name)
        || ident_member(arg_off, ptr::OFF) != Some(h_name)
        || ident_member(arg_len, ptr::LEN) != Some(h_name)
    {
        return None;
    }
    let BstrSfpParts {
        ptr: sfp_ptr,
        len: len_expr,
        pre_len_bind,
    } = match_bstr_sfp_parts(sfp_rhs)?;
    let (s_expr, j_temp, start_expr) = match_bstr_bytes_ptr(sfp_ptr)?;

    let mut seq = Vec::new();
    if let Some((len_temp, len_rhs)) = pre_len_bind {
        seq.push(jsast::assign(
            jsast::AssignTarget::ident(len_temp),
            len_rhs.clone(),
        ));
    }
    let recv = if is_simple_atom(s_expr) {
        s_expr.clone()
    } else {
        let j = j_temp?;
        seq.push(jsast::assign(jsast::AssignTarget::ident(j), s_expr.clone()));
        jsast::id(j)
    };

    let (start_val, end_val) = match start_expr {
        None => (jsast::num(0.0), len_expr.clone()),
        Some(start) => {
            let start_val = if is_simple_atom(start) {
                start.clone()
            } else {
                seq.push(jsast::assign(
                    jsast::AssignTarget::ident(h_name),
                    start.clone(),
                ));
                jsast::id(h_name)
            };
            let end_val = match match_end_minus_start(len_expr, start) {
                Some(end) => end.clone(),
                None => jsast::binary(BinOp::Add, start_val.clone(), len_expr.clone()),
            };
            (start_val, end_val)
        }
    };
    let emit_bstr_slice = use_bstr_slice && !slice_statically_short(len_expr, &start_val, &end_val);
    let call = if emit_bstr_slice {
        jsast::call(
            super::rt_member_expr(ShimHelper::BstrSlice),
            vec![recv, start_val, end_val],
        )
    } else {
        jsast::method_call(recv, "slice", vec![start_val, end_val])
    };
    if seq.is_empty() {
        Some(call)
    } else {
        seq.push(call);
        Some(Expr::Seq(seq))
    }
}

/// Matches a 2-element sequence `($tN = lhs_rhs, tail)` where `$tN` is a compiler temp.
fn match_temp_seq(expr: &Expr) -> Option<(&str, &Expr, &Expr)> {
    let Expr::Seq(items) = expr else {
        return None;
    };
    let [Expr::Assign(jsast::AssignTarget::Ident(name), rhs), tail] = items.as_slice() else {
        return None;
    };
    name.starts_with("$t")
        .then_some((name.as_str(), rhs.as_ref(), tail))
}

/// Extracts `(s_expr, optional_temp_name, optional_offset)` from a pointer built over
/// `__rt.bstr_bytes(s_expr)` (with or without a `+ start` offset).
fn match_bstr_bytes_ptr(expr: &Expr) -> Option<(&Expr, Option<&str>, Option<&Expr>)> {
    if let Some((g_name, base_rhs, tail)) = match_temp_seq(expr) {
        if let Some(s) = unwrap_rt_unary(base_rhs, ShimHelper::BstrBytes) {
            if is_buf_off_copy(tail, g_name) {
                return Some((s, Some(g_name), None));
            }
        }
        if let Some((s, j_temp)) = match_base_bstr_bytes(base_rhs) {
            if let Some(start) = match_offset_of(tail, g_name) {
                return Some((s, j_temp.or(Some(g_name)), Some(start)));
            }
        }
    }
    let (s, j_temp) = match_base_bstr_bytes(expr)?;
    Some((s, j_temp, None))
}

fn is_buf_off_copy(expr: &Expr, var: &str) -> bool {
    let Expr::Object(entries) = expr else {
        return false;
    };
    entries.len() == 2
        && entries[0].0 == ptr::BUF
        && ident_member(&entries[0].1, ptr::BUF) == Some(var)
        && entries[1].0 == ptr::OFF
        && ident_member(&entries[1].1, ptr::OFF) == Some(var)
}

fn match_base_bstr_bytes(expr: &Expr) -> Option<(&Expr, Option<&str>)> {
    if let Some(s) = unwrap_rt_unary(expr, ShimHelper::BstrBytes) {
        return Some((s, None));
    }
    let (j_name, rhs, tail) = match_temp_seq(expr)?;
    let s = unwrap_rt_unary(rhs, ShimHelper::BstrBytes)?;
    is_buf_off_copy(tail, j_name).then_some((s, Some(j_name)))
}

fn match_offset_of<'a>(expr: &'a Expr, base: &str) -> Option<&'a Expr> {
    // Either `D === 0 ? base : { $b: base.$b, $o: base.$o + D, ... }`
    // or `{ $b: base.$b, $o: base.$o + D, ... }`.
    if let Expr::Cond(cond, then_e, else_e) = expr {
        if !matches!(then_e.as_ref(), Expr::Ident(n) if n == base) {
            return None;
        }
        let Expr::Binary(BinOp::StrictEq, l, r) = cond.as_ref() else {
            return None;
        };
        if !is_zero_num(r) {
            return None;
        }
        let obj_start = match_offset_obj(else_e, base)?;
        return (l.as_ref() == obj_start).then_some(obj_start);
    }
    match_offset_obj(expr, base)
}

fn match_offset_obj<'a>(expr: &'a Expr, base: &str) -> Option<&'a Expr> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if !(2..=3).contains(&entries.len())
        || entries[0].0 != ptr::BUF
        || ident_member(&entries[0].1, ptr::BUF) != Some(base)
        || entries[1].0 != ptr::OFF
    {
        return None;
    }
    let Expr::Binary(BinOp::Add, l, r) = strip_u32_wrap(&entries[1].1) else {
        return None;
    };
    if ident_member(l, ptr::OFF) != Some(base) {
        return None;
    }
    if entries.len() == 3
        && (entries[2].0 != ptr::SCALE || ident_member(&entries[2].1, ptr::SCALE) != Some(base))
    {
        return None;
    }
    Some(r.as_ref())
}

fn match_end_minus_start<'a>(len_expr: &'a Expr, start: &Expr) -> Option<&'a Expr> {
    let Expr::Binary(BinOp::Sub, end, sub_rhs) = strip_u32_wrap(len_expr) else {
        return None;
    };
    (sub_rhs.as_ref() == start).then_some(end.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::bstr::opt::rt_member_expr;

    fn call_rt(helper: ShimHelper, args: Vec<Expr>) -> Expr {
        jsast::call(rt_member_expr(helper), args)
    }

    fn offset_bstr_bytes(s: Expr, start: Expr) -> Expr {
        Expr::Seq(vec![
            jsast::assign(
                jsast::AssignTarget::ident("$t2"),
                call_rt(ShimHelper::BstrBytes, vec![s]),
            ),
            jsast::cond(
                jsast::binary(BinOp::StrictEq, start.clone(), jsast::num(0.0)),
                jsast::id("$t2"),
                jsast::object_of(vec![
                    (ptr::BUF, jsast::member(jsast::id("$t2"), ptr::BUF)),
                    (
                        ptr::OFF,
                        jsast::binary(BinOp::Add, jsast::member(jsast::id("$t2"), ptr::OFF), start),
                    ),
                    (ptr::SCALE, jsast::member(jsast::id("$t2"), ptr::SCALE)),
                ]),
            ),
        ])
    }

    fn wrap_bstr_of(sfp_rhs: Expr) -> Expr {
        Expr::Seq(vec![
            jsast::assign(jsast::AssignTarget::ident("$t0"), sfp_rhs),
            call_rt(
                ShimHelper::BstrOf,
                vec![
                    jsast::member(jsast::id("$t0"), ptr::BUF),
                    jsast::member(jsast::id("$t0"), ptr::OFF),
                    jsast::member(jsast::id("$t0"), ptr::LEN),
                ],
            ),
        ])
    }

    #[test]
    fn folds_raw_byte_derefs_pod_field_byte_slice_roundtrip() {
        let ptr_expr = offset_bstr_bytes(jsast::id("s"), jsast::id("d"));
        let sfp_direct = call_rt(
            ShimHelper::SliceFromParts,
            vec![
                call_rt(
                    ShimHelper::PodFieldByte,
                    vec![ptr_expr.clone(), jsast::id("n")],
                ),
                jsast::id("n"),
                jsast::num(1.0),
            ],
        );
        let folded = try_fold_bstr_slice_roundtrip(&wrap_bstr_of(sfp_direct))
            .expect("3-arg PodFieldByte roundtrip must fold");
        assert_eq!(
            jsast::expr_to_string(&folded),
            "__rt.bstr_slice(s, d, d + n)"
        );

        // Hoisted len temp `($t1 = (e - d) >>> 0, slice_from_parts(pod_field_byte(ptr, $t1), $t1, 1))`.
        let len_rhs = jsast::binary(
            BinOp::UShr,
            jsast::binary(BinOp::Sub, jsast::id("e"), jsast::id("d")),
            jsast::num(0.0),
        );
        let sfp_hoisted = Expr::Seq(vec![
            jsast::assign(jsast::AssignTarget::ident("$t1"), len_rhs),
            call_rt(
                ShimHelper::SliceFromParts,
                vec![
                    call_rt(
                        ShimHelper::PodFieldByte,
                        vec![ptr_expr.clone(), jsast::id("$t1")],
                    ),
                    jsast::id("$t1"),
                    jsast::num(1.0),
                ],
            ),
        ]);
        let folded_hoisted = try_fold_bstr_slice_roundtrip(&wrap_bstr_of(sfp_hoisted))
            .expect("hoisted-len PodFieldByte roundtrip must fold");
        assert_eq!(
            jsast::expr_to_string(&folded_hoisted),
            "__rt.bstr_slice(s, d, e)"
        );

        // Statically short slice (`<= 64` bytes) keeps bare `.slice(...)`; `> 64` uses `__rt.bstr_slice`.
        let sfp_short = call_rt(ShimHelper::Sfp, vec![ptr_expr.clone(), jsast::num(64.0)]);
        let folded_short = try_fold_bstr_slice_roundtrip(&wrap_bstr_of(sfp_short))
            .expect("const 64-byte slice must fold");
        assert_eq!(jsast::expr_to_string(&folded_short), "s.slice(d, d + 64)");

        let sfp_long = call_rt(ShimHelper::Sfp, vec![ptr_expr.clone(), jsast::num(65.0)]);
        let folded_long = try_fold_bstr_slice_roundtrip(&wrap_bstr_of(sfp_long))
            .expect("const 65-byte slice must fold");
        assert_eq!(
            jsast::expr_to_string(&folded_long),
            "__rt.bstr_slice(s, d, d + 65)"
        );

        // Negative: signed byte tag (-1) must not fold.
        let sfp_signed = call_rt(
            ShimHelper::SliceFromParts,
            vec![
                call_rt(ShimHelper::PodFieldByte, vec![ptr_expr, jsast::id("n")]),
                jsast::id("n"),
                jsast::num(-1.0),
            ],
        );
        assert!(
            try_fold_bstr_slice_roundtrip(&wrap_bstr_of(sfp_signed)).is_none(),
            "signed byte tag -1 must not fold to str.slice"
        );
    }

    #[test]
    fn folds_bstr_slice_roundtrip_with_helper_and_const_bstr_slice() {
        let ptr_expr = offset_bstr_bytes(jsast::id("s"), jsast::id("d"));
        let sfp = call_rt(ShimHelper::Sfp, vec![ptr_expr, jsast::id("n")]);
        let folded = try_fold_bstr_slice_roundtrip_with(&wrap_bstr_of(sfp), true)
            .expect("roundtrip with use_bstr_slice=true must fold");
        assert_eq!(
            jsast::expr_to_string(&folded),
            "__rt.bstr_slice(s, d, d + n)"
        );

        let lit_sub = call_rt(
            ShimHelper::BstrSlice,
            vec![jsast::string("abcdef"), jsast::num(1.0), jsast::num(4.0)],
        );
        assert_eq!(
            try_fold_bstr_const_expr(&lit_sub).map(|e| jsast::expr_to_string(&e)),
            Some("\"bcd\"".to_owned())
        );

        let zero_from = call_rt(ShimHelper::BstrSlice, vec![jsast::id("s"), jsast::num(0.0)]);
        assert_eq!(
            try_fold_bstr_const_expr(&zero_from).map(|e| jsast::expr_to_string(&e)),
            Some("s".to_owned())
        );

        let full_len = call_rt(
            ShimHelper::BstrSlice,
            vec![
                jsast::id("s"),
                jsast::num(0.0),
                jsast::member(jsast::id("s"), "length"),
            ],
        );
        assert_eq!(
            try_fold_bstr_const_expr(&full_len).map(|e| jsast::expr_to_string(&e)),
            Some("s".to_owned())
        );

        let empty_same = call_rt(
            ShimHelper::BstrSlice,
            vec![jsast::id("s"), jsast::id("i"), jsast::id("i")],
        );
        assert_eq!(
            try_fold_bstr_const_expr(&empty_same).map(|e| jsast::expr_to_string(&e)),
            Some("\"\"".to_owned())
        );
    }

    #[test]
    fn folds_provably_ascii_js_expressions_through_bstr_out_and_in() {
        let wrap_out = |arg: Expr| call_rt(ShimHelper::BstrOut, vec![arg]);
        let wrap_in = |arg: Expr| call_rt(ShimHelper::BstrIn, vec![arg]);

        // Concatenation of ASCII literal + numeric/boolean expressions folds away `__rt.bstr_out`.
        let concat_num = jsast::binary(
            BinOp::Add,
            jsast::string("translateY("),
            jsast::binary(
                BinOp::Add,
                jsast::call(
                    jsast::id("String"),
                    vec![jsast::binary(BinOp::UShr, jsast::id("x"), jsast::num(0.0))],
                ),
                jsast::string("px)"),
            ),
        );
        assert_eq!(
            try_fold_bstr_const_expr(&wrap_out(concat_num.clone()))
                .map(|e| jsast::expr_to_string(&e)),
            Some(jsast::expr_to_string(&concat_num))
        );

        // Numeric shim formatters and `.toString(16).toUpperCase().padStart(8, "0")` fold cleanly.
        let fmt_f64 = call_rt(ShimHelper::F64DisplayStr, vec![jsast::id("v")]);
        assert_eq!(
            try_fold_bstr_const_expr(&wrap_out(fmt_f64.clone())).map(|e| jsast::expr_to_string(&e)),
            Some(jsast::expr_to_string(&fmt_f64))
        );
        let hex_pad = jsast::method_call(
            jsast::method_call(
                jsast::method_call(
                    jsast::binary(BinOp::UShr, jsast::id("n"), jsast::num(0.0)),
                    "toString",
                    vec![jsast::num(16.0)],
                ),
                "toUpperCase",
                vec![],
            ),
            "padStart",
            vec![jsast::num(8.0), jsast::string("0")],
        );
        assert_eq!(
            try_fold_bstr_const_expr(&wrap_in(hex_pad.clone())).map(|e| jsast::expr_to_string(&e)),
            Some(jsast::expr_to_string(&hex_pad))
        );

        // Ternary with two ASCII arms folds; ternary with one unknown ident fails closed.
        let cond_ascii = jsast::cond(jsast::id("c"), jsast::string("yes"), jsast::string("no"));
        assert!(try_fold_bstr_const_expr(&wrap_out(cond_ascii)).is_some());
        let cond_unknown = jsast::cond(jsast::id("c"), jsast::string("yes"), jsast::id("s"));
        assert!(try_fold_bstr_const_expr(&wrap_out(cond_unknown)).is_none());

        // Negative cases MUST fail closed: unknown ident in `+`, `String(unknown)`, non-ASCII lit,
        // and `{ s, cap }` returning `nstr_*` helpers.
        let unknown_concat = jsast::binary(BinOp::Add, jsast::string("id-"), jsast::id("u"));
        assert!(try_fold_bstr_const_expr(&wrap_out(unknown_concat)).is_none());
        let string_unknown = jsast::call(jsast::id("String"), vec![jsast::id("u")]);
        assert!(try_fold_bstr_const_expr(&wrap_out(string_unknown)).is_none());
        let non_ascii = jsast::string("café");
        assert!(try_fold_bstr_const_expr(&wrap_out(non_ascii)).is_none());
        let nstr_obj = call_rt(ShimHelper::NstrAsciiLower, vec![jsast::string("ABC")]);
        assert!(try_fold_bstr_const_expr(&wrap_out(nstr_obj)).is_none());

        // `__rt.hstr_in` ASCII elision, idempotence, and UTF-8 round-trip folding.
        let wrap_hstr = |arg: Expr| call_rt(ShimHelper::HstrIn, vec![arg]);
        assert_eq!(
            try_fold_bstr_const_expr(&wrap_hstr(jsast::string("hello")))
                .map(|e| jsast::expr_to_string(&e)),
            Some("\"hello\"".to_owned())
        );
        assert_eq!(
            try_fold_bstr_const_expr(&wrap_hstr(wrap_hstr(jsast::id("s"))))
                .map(|e| jsast::expr_to_string(&e)),
            Some("__rt.hstr_in(s)".to_owned())
        );
        assert_eq!(
            try_fold_bstr_const_expr(&wrap_hstr(wrap_out(jsast::id("s"))))
                .map(|e| jsast::expr_to_string(&e)),
            Some("__rt.bstr_out(s)".to_owned())
        );
        assert_eq!(
            try_fold_bstr_const_expr(&wrap_in(wrap_hstr(jsast::id("s"))))
                .map(|e| jsast::expr_to_string(&e)),
            Some("__rt.bstr_in(s)".to_owned())
        );
        assert_eq!(
            try_fold_bstr_const_expr(&wrap_out(wrap_in(jsast::id("s"))))
                .map(|e| jsast::expr_to_string(&e)),
            Some("__rt.hstr_in(s)".to_owned())
        );
    }
}
