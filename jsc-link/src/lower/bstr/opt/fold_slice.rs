//! Folds byte-slice roundtrips over `__rt.bstr_bytes` directly into `.slice(...)`, and folds
//! constant `__rt.bstr_char` / `__rt.bstr_of` / `__rt.bstr_in` / `__rt.bstr_out` expressions.

use jsc_runtime::rt_helper::ShimHelper;
use mires_jsast::ptr;

use crate::jsast::{self, BinOp, Expr};

use super::super::super::js::ast_util::{
    exact_u32, exact_u8, expr_has_side_effect, ident_member, is_simple_atom, is_zero_num,
};
use super::super::{byte_string, ByteStrExpr};
use super::{is_ascii_str_lit, rt_shim_call, strip_u32_wrap, unwrap_rt_unary};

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
        (ShimHelper::BstrIn | ShimHelper::BstrOut, [jsast::ArgOrElem::Value(s)])
            if is_ascii_str_lit(s) =>
        {
            Some(s.clone())
        }
        _ => None,
    }
}

/// Folds `(h = __rt.{sfp,slice_from_parts}(offset(bstr_bytes(S), D), L), __rt.bstr_of(h.$b, h.$o, h.$l))`
/// (produced by `core::str::traits::SliceIndex::get_unchecked`, `str::split`, `str::lines`, etc.)
/// directly into `S.slice(D, E)` / `S.slice(D, D + L)` with zero byte-array allocation.
pub(super) fn try_fold_bstr_slice_roundtrip(expr: &Expr) -> Option<Expr> {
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
    let (
        ShimHelper::Sfp | ShimHelper::SliceFromParts,
        [jsast::ArgOrElem::Value(sfp_ptr), jsast::ArgOrElem::Value(len_expr)],
    ) = rt_shim_call(sfp_rhs)?
    else {
        return None;
    };
    let (s_expr, j_temp, start_expr) = match_bstr_bytes_ptr(sfp_ptr)?;

    let mut seq = Vec::new();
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
    let call = jsast::method_call(recv, "slice", vec![start_val, end_val]);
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
