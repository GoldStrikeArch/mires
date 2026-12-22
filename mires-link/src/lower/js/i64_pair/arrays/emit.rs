//! JS AST emission helpers for scalar-slot, paired-`Int32Array`, and interleaved
//! `Int32Array(2 * N)` `[u64; N]` / `[i64; N]` operations.

use std::collections::BTreeMap;

use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};

use super::super::super::{ast_util, JsCx};
use super::super::carriers::{discard_effect, materialize, BigIntExpr, I64PairExpr};

/// Emits `(lo_arr[idx] = lo; hi_arr[idx] = hi;)` while snapshotting `hi` first if it reads
/// `lo_arr` (avoiding clobbering `lo_arr` before reading it on self-updates like `w[i] = w[j]`).
pub(in crate::lower::js) fn emit_assign_typed_array_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    lo_arr: &str,
    hi_arr: &str,
    idx: Expr,
    pair: I64PairExpr,
) {
    let idx = materialize(cx, stmts, idx);
    let lo = pair.lo.into_expr();
    let hi_raw = pair.hi.into_expr();
    let hi = if ast_util::expr_mentions_ident(&hi_raw, lo_arr) {
        let (bind, tmp) = cx.temp(hi_raw);
        stmts.push(bind);
        tmp
    } else {
        hi_raw
    };
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::index(jsast::id(lo_arr), idx.clone()),
        lo,
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::index(jsast::id(hi_arr), idx),
        hi,
    ));
}

/// Emits parallel scalar-slot assignments `[(dst_name, src_expr), ...]` safely without clobbering
/// any slot read by a later assignment (e.g. `*state = [a1, a, b, c, e1, e, f, g]`).
pub(in crate::lower::js) fn emit_parallel_scalar_assigns(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    mut assigns: Vec<(String, Expr)>,
) {
    assigns.retain(|(dst, src)| !matches!(src, Expr::Ident(id) if id == dst));
    let mut pre: Vec<Stmt> = Vec::new();
    for j in 1..assigns.len() {
        if assigns[..j]
            .iter()
            .any(|(d, _)| ast_util::expr_mentions_ident(&assigns[j].1, d))
        {
            let tmp_name = cx.alloc_temp();
            let expr = std::mem::replace(&mut assigns[j].1, jsast::id(tmp_name.clone()));
            pre.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(tmp_name),
                expr,
            ));
        }
    }
    stmts.extend(pre);
    for (dst, src) in assigns {
        stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst), src));
    }
}

/// Unpacks a canonical `BigInt[]` expression into accessed `(arr$k$lo, arr$k$hi)` scalar slots.
pub(in crate::lower::js) fn emit_unpack_bigint_array_to_slots(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    len: usize,
    slots: &BTreeMap<usize, (String, String)>,
) {
    if slots.is_empty() {
        discard_effect(stmts, src);
        return;
    }
    if let Expr::Array(mut elems) = src {
        if elems.len() == len && !elems.iter().any(jsast::ArgOrElem::is_spread) {
            let elem_tmp = cx.alloc_temp();
            let elem_id = BigIntExpr::from_bigint(jsast::id(elem_tmp.clone()));
            for (k, elem) in elems.drain(..).enumerate() {
                let elem = elem.into_expr();
                let Some((lo_name, hi_name)) = slots.get(&k) else {
                    discard_effect(stmts, elem);
                    continue;
                };
                let elem = BigIntExpr::from_bigint(elem);
                let pair = if elem.is_trivial() {
                    elem.unpack_to_pair()
                } else {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(elem_tmp.clone()),
                        elem.into_expr(),
                    ));
                    elem_id.clone().unpack_to_pair()
                };
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(lo_name),
                    pair.lo.into_expr(),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(hi_name),
                    pair.hi.into_expr(),
                ));
            }
            return;
        }
        // Fallback if length did not match `len`.
        let src = materialize(cx, stmts, Expr::Array(elems));
        emit_unpack_materialized_to_slots(cx, stmts, src, slots);
        return;
    }
    let src = materialize(cx, stmts, src);
    emit_unpack_materialized_to_slots(cx, stmts, src, slots);
}

fn emit_unpack_materialized_to_slots(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    slots: &BTreeMap<usize, (String, String)>,
) {
    let elem_name = cx.alloc_temp();
    let elem_tmp = BigIntExpr::from_bigint(jsast::id(elem_name.clone()));
    for (&k, (lo_name, hi_name)) in slots {
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(elem_name.clone()),
            jsast::index(src.clone(), jsast::num(k as f64)),
        ));
        let pair = elem_tmp.clone().unpack_to_pair();
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(lo_name),
            pair.lo.into_expr(),
        ));
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(hi_name),
            pair.hi.into_expr(),
        ));
    }
}

/// Unpacks a canonical `BigInt[]` expression into paired `Int32Array(len)` locals via a compact
/// `while` loop.
pub(in crate::lower::js) fn emit_unpack_bigint_array_to_typed_arrays(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    len: usize,
    lo_arr: &str,
    hi_arr: &str,
) {
    let src = materialize(cx, stmts, src);
    let alloc = || jsast::new(jsast::id("Int32Array"), vec![jsast::num(len as f64)]);
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(lo_arr),
        alloc(),
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(hi_arr),
        alloc(),
    ));
    let idx_name = cx.alloc_temp();
    let idx = jsast::id(idx_name.clone());
    let elem_name = cx.alloc_temp();
    let elem = BigIntExpr::from_bigint(jsast::id(elem_name.clone()));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(idx_name.clone()),
        jsast::num(0.0),
    ));
    let pair = elem.unpack_to_pair();
    let body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident(elem_name),
            jsast::index(src, idx.clone()),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id(lo_arr), idx.clone()),
            pair.lo.into_expr(),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id(hi_arr), idx.clone()),
            pair.hi.into_expr(),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(idx_name),
            jsast::i32_wrap(jsast::binary(JsBinOp::Add, idx.clone(), jsast::num(1.0))),
        ),
    ];
    stmts.push(jsast::while_(
        jsast::binary(JsBinOp::Lt, idx, jsast::num(len as f64)),
        body,
    ));
}

/// Unpacks a canonical `BigInt[]` expression into a fresh interleaved `Int32Array(2 * len)` local
/// via a compact `while` loop.
pub(in crate::lower::js) fn emit_unpack_bigint_array_to_interleaved(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    len: usize,
    arr: &str,
) {
    let src = materialize(cx, stmts, src);
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(arr),
        jsast::new(jsast::id("Int32Array"), vec![jsast::num((len * 2) as f64)]),
    ));
    let idx_name = cx.alloc_temp();
    let off_name = cx.alloc_temp();
    let idx = jsast::id(idx_name.clone());
    let off = jsast::id(off_name.clone());
    let elem_name = cx.alloc_temp();
    let elem = BigIntExpr::from_bigint(jsast::id(elem_name.clone()));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(idx_name.clone()),
        jsast::num(0.0),
    ));
    let pair = elem.unpack_to_pair();
    let body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident(elem_name),
            jsast::index(src, idx.clone()),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(off_name),
            jsast::binary(JsBinOp::Shl, idx.clone(), jsast::num(1.0)),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id(arr), off.clone()),
            pair.lo.into_expr(),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(
                jsast::id(arr),
                jsast::binary(JsBinOp::BitOr, off, jsast::num(1.0)),
            ),
            pair.hi.into_expr(),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(idx_name),
            jsast::i32_wrap(jsast::binary(JsBinOp::Add, idx.clone(), jsast::num(1.0))),
        ),
    ];
    stmts.push(jsast::while_(
        jsast::binary(JsBinOp::Lt, idx, jsast::num(len as f64)),
        body,
    ));
}

fn expr_may_read_heap_or_ident(expr: &Expr, target_ident: Option<&str>) -> bool {
    struct Visitor<'a> {
        target_ident: Option<&'a str>,
    }
    impl jsast::TryVisit for Visitor<'_> {
        type Break = ();
        fn visit_expr(&mut self, e: &Expr) -> std::ops::ControlFlow<()> {
            match e {
                Expr::Index(..) | Expr::Member(..) | Expr::Call(..) | Expr::New(..) => {
                    return std::ops::ControlFlow::Break(());
                }
                Expr::Ident(name) if self.target_ident == Some(name.as_str()) => {
                    return std::ops::ControlFlow::Break(());
                }
                _ => {}
            }
            jsast::try_walk_expr(self, e)
        }
    }
    jsast::TryVisit::visit_expr(&mut Visitor { target_ident }, expr).is_break()
}

/// Emits an interleaved `Int32Array(2 * N)` element store (`arr[2*k] = lo; arr[2*k+1] = hi;` for
/// constant `k`, or `let o = idx << 1; arr[o] = lo; arr[o | 1] = hi;` for dynamic `idx`),
/// snapshotting `hi` first whenever it could read `arr` (self-read safety).
pub(in crate::lower::js) fn emit_assign_interleaved_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    arr: Expr,
    const_idx: Option<usize>,
    dyn_idx: Option<Expr>,
    pair: I64PairExpr,
) {
    let arr = materialize(cx, stmts, arr);
    let arr_ident = match &arr {
        Expr::Ident(id) => Some(id.as_str()),
        _ => None,
    };
    let (lo, hi_raw) = pair.into_pair();
    let (lo_idx, hi_idx) = match const_idx {
        Some(k) => (jsast::num((2 * k) as f64), jsast::num((2 * k + 1) as f64)),
        None => {
            let idx = dyn_idx.expect("interleaved dynamic store requires index expression");
            let off_expr = jsast::binary(JsBinOp::Shl, idx, jsast::num(1.0));
            let (bind_off, off) = cx.temp(off_expr);
            stmts.push(bind_off);
            let hi_off = jsast::binary(JsBinOp::BitOr, off.clone(), jsast::num(1.0));
            (off, hi_off)
        }
    };
    let hi = if expr_may_read_heap_or_ident(&hi_raw, arr_ident) {
        let (bind, tmp) = cx.temp(hi_raw);
        stmts.push(bind);
        tmp
    } else {
        hi_raw
    };
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::index(arr.clone(), lo_idx),
        lo,
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::index(arr, hi_idx),
        hi,
    ));
}

/// Unpacks an interleaved `Int32Array(2 * N)` directly into accessed `(d$k$lo, d$k$hi)` scalar
/// slots (`d$k$lo = src[2*k] | 0; d$k$hi = src[2*k + 1] | 0;`), with zero BigInt and zero `.slice()`.
pub(in crate::lower::js) fn emit_unpack_interleaved_to_slots(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    slots: &BTreeMap<usize, (String, String)>,
) {
    if slots.is_empty() {
        discard_effect(stmts, src);
        return;
    }
    let src = materialize(cx, stmts, src);
    let mut assigns = Vec::with_capacity(slots.len() * 2);
    for (&k, (lo_name, hi_name)) in slots {
        assigns.push((
            lo_name.clone(),
            jsast::i32_wrap(jsast::index(src.clone(), jsast::num((2 * k) as f64))),
        ));
        assigns.push((
            hi_name.clone(),
            jsast::i32_wrap(jsast::index(src.clone(), jsast::num((2 * k + 1) as f64))),
        ));
    }
    emit_parallel_scalar_assigns(cx, stmts, assigns);
}

/// Unpacks an interleaved `Int32Array(2 * N)` into paired `Int32Array(N)` locals `(lo_arr, hi_arr)`.
pub(in crate::lower::js) fn emit_unpack_interleaved_to_typed_arrays(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    len: usize,
    lo_arr: &str,
    hi_arr: &str,
) {
    let src = materialize(cx, stmts, src);
    let alloc = || jsast::new(jsast::id("Int32Array"), vec![jsast::num(len as f64)]);
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(lo_arr),
        alloc(),
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(hi_arr),
        alloc(),
    ));
    if len <= 4 {
        for k in 0..len {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id(lo_arr), jsast::num(k as f64)),
                jsast::index(src.clone(), jsast::num((2 * k) as f64)),
            ));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id(hi_arr), jsast::num(k as f64)),
                jsast::index(src.clone(), jsast::num((2 * k + 1) as f64)),
            ));
        }
        return;
    }
    let idx_name = cx.alloc_temp();
    let off_name = cx.alloc_temp();
    let idx = jsast::id(idx_name.clone());
    let off = jsast::id(off_name.clone());
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(idx_name.clone()),
        jsast::num(0.0),
    ));
    let body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident(off_name),
            jsast::binary(JsBinOp::Shl, idx.clone(), jsast::num(1.0)),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id(lo_arr), idx.clone()),
            jsast::index(src.clone(), off.clone()),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id(hi_arr), idx.clone()),
            jsast::index(src, jsast::binary(JsBinOp::BitOr, off, jsast::num(1.0))),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(idx_name),
            jsast::i32_wrap(jsast::binary(JsBinOp::Add, idx.clone(), jsast::num(1.0))),
        ),
    ];
    stmts.push(jsast::while_(
        jsast::binary(JsBinOp::Lt, idx, jsast::num(len as f64)),
        body,
    ));
}

/// Writes `[(lo0, hi0), ...]` in-place into an existing interleaved `Int32Array(2 * N)`,
/// snapshotting any later lane expression that could read from `dst` before any mutation occurs.
pub(in crate::lower::js) fn emit_pack_elems_to_interleaved(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    dst: Expr,
    elem_pairs: Vec<I64PairExpr>,
) {
    let dst = materialize(cx, stmts, dst);
    let dst_ident = match &dst {
        Expr::Ident(id) => Some(id.as_str()),
        _ => None,
    };
    let mut elem_pairs: Vec<(Expr, Expr)> =
        elem_pairs.into_iter().map(I64PairExpr::into_pair).collect();
    let mut pre = Vec::new();
    for (k, (lo, hi)) in elem_pairs.iter_mut().enumerate() {
        if k > 0 && expr_may_read_heap_or_ident(lo, dst_ident) {
            let tmp_name = cx.alloc_temp();
            let expr = std::mem::replace(lo, jsast::id(tmp_name.clone()));
            pre.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(tmp_name),
                expr,
            ));
        }
        if expr_may_read_heap_or_ident(hi, dst_ident) {
            let tmp_name = cx.alloc_temp();
            let expr = std::mem::replace(hi, jsast::id(tmp_name.clone()));
            pre.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(tmp_name),
                expr,
            ));
        }
    }
    stmts.extend(pre);
    for (k, (lo, hi)) in elem_pairs.into_iter().enumerate() {
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::index(dst.clone(), jsast::num((2 * k) as f64)),
            lo,
        ));
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::index(dst.clone(), jsast::num((2 * k + 1) as f64)),
            hi,
        ));
    }
}

/// Writes paired `Int32Array(N)` locals `(s_lo, s_hi)` in-place into an interleaved
/// `Int32Array(2 * N)`.
pub(in crate::lower::js) fn emit_pack_typed_arrays_to_interleaved(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    dst: Expr,
    len: usize,
    s_lo: &str,
    s_hi: &str,
) {
    let dst = materialize(cx, stmts, dst);
    if len <= 8 {
        for k in 0..len {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(dst.clone(), jsast::num((2 * k) as f64)),
                jsast::index(jsast::id(s_lo), jsast::num(k as f64)),
            ));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(dst.clone(), jsast::num((2 * k + 1) as f64)),
                jsast::index(jsast::id(s_hi), jsast::num(k as f64)),
            ));
        }
        return;
    }
    let idx_name = cx.alloc_temp();
    let off_name = cx.alloc_temp();
    let idx = jsast::id(idx_name.clone());
    let off = jsast::id(off_name.clone());
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(idx_name.clone()),
        jsast::num(0.0),
    ));
    let body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident(off_name),
            jsast::binary(JsBinOp::Shl, idx.clone(), jsast::num(1.0)),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(dst.clone(), off.clone()),
            jsast::index(jsast::id(s_lo), idx.clone()),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::index(dst, jsast::binary(JsBinOp::BitOr, off, jsast::num(1.0))),
            jsast::index(jsast::id(s_hi), idx.clone()),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(idx_name),
            jsast::i32_wrap(jsast::binary(JsBinOp::Add, idx.clone(), jsast::num(1.0))),
        ),
    ];
    stmts.push(jsast::while_(
        jsast::binary(JsBinOp::Lt, idx, jsast::num(len as f64)),
        body,
    ));
}

/// Fills an existing interleaved `Int32Array(2 * N)` in-place with repeated `(lo, hi)` lanes.
pub(in crate::lower::js) fn emit_pack_repeat_to_interleaved(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    dst: Expr,
    len: usize,
    pair: I64PairExpr,
) {
    let dst = materialize(cx, stmts, dst);
    let dst_ident = match &dst {
        Expr::Ident(id) => Some(id.as_str()),
        _ => None,
    };
    if let (Some(cl), Some(ch)) = (pair.lo.const_val(), pair.hi.const_val()) {
        if cl == ch
            && jsast::is_droppable(pair.lo.as_expr())
            && jsast::is_droppable(pair.hi.as_expr())
        {
            stmts.push(jsast::expr_stmt(jsast::method_call(
                dst,
                "fill",
                vec![jsast::num(f64::from(cl))],
            )));
            return;
        }
    }
    let (mut lo, mut hi) = pair.into_pair();
    if expr_may_read_heap_or_ident(&lo, dst_ident) || (len > 1 && !ast_util::is_pure_atom(&lo)) {
        let (bind, tmp) = cx.temp(lo);
        stmts.push(bind);
        lo = tmp;
    }
    if expr_may_read_heap_or_ident(&hi, dst_ident) || (len > 1 && !ast_util::is_pure_atom(&hi)) {
        let (bind, tmp) = cx.temp(hi);
        stmts.push(bind);
        hi = tmp;
    }
    if len <= 8 {
        for k in 0..len {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(dst.clone(), jsast::num((2 * k) as f64)),
                lo.clone(),
            ));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(dst.clone(), jsast::num((2 * k + 1) as f64)),
                hi.clone(),
            ));
        }
        return;
    }
    let idx_name = cx.alloc_temp();
    let idx = jsast::id(idx_name.clone());
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(idx_name.clone()),
        jsast::num(0.0),
    ));
    let body = vec![
        jsast::assign_stmt(jsast::AssignTarget::index(dst.clone(), idx.clone()), lo),
        jsast::assign_stmt(
            jsast::AssignTarget::index(
                dst,
                jsast::binary(JsBinOp::BitOr, idx.clone(), jsast::num(1.0)),
            ),
            hi,
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(idx_name),
            jsast::i32_wrap(jsast::binary(JsBinOp::Add, idx.clone(), jsast::num(2.0))),
        ),
    ];
    stmts.push(jsast::while_(
        jsast::binary(JsBinOp::Lt, idx, jsast::num((len * 2) as f64)),
        body,
    ));
}
