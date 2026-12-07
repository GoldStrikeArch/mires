//! Bulk memory copy, TypedArray inline copy, and local scalar byte-copy intrinsic lowerings.

use jsc_runtime::rt_helper::ShimHelper;
use mires_jir_ssa::repr::{OpKind, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr;
use rcgjs_object::jir::semantic::{BinaryOp, CastKind, ConstTree};
use rcgjs_object::jir::types::{IntWidth, TypeId, TypeKind};

use super::super::{shim_call, value, JsCx, Res};
use super::{Intrinsic, Outcome};

impl Intrinsic<'_, '_> {
    /// Bulk copy intrinsics (`copy`, `copy_nonoverlapping`, and volatile siblings).
    pub(super) fn mem_copy(&mut self, name: &str) -> Res<Option<Outcome>> {
        Ok(Some(match name {
            "copy" | "copy_nonoverlapping" => self.copy(name, name == "copy", false)?,
            "volatile_copy_memory" | "volatile_copy_nonoverlapping_memory" => {
                self.copy(name, name == "volatile_copy_memory", true)?
            }
            _ => return Ok(None),
        }))
    }

    /// `copy` and `copy_nonoverlapping`, and their volatile spellings.
    fn copy(&mut self, name: &str, overlapping: bool, volatile: bool) -> Res<Outcome> {
        let (source, target) = if volatile { (1, 0) } else { (0, 1) };
        let Some(pointee) = self.pointee_of(source)? else {
            return Ok(self.not_a_pointer(name));
        };
        if !volatile
            && self.cx.bstr_enabled()
            && value::is_u8(self.cx.table, pointee)
            && self
                .args
                .get(source)
                .is_some_and(|v| self.cx.byte_view(*v).is_some())
        {
            let src_val = self.args[source];
            let bv = self.cx.byte_view(src_val).unwrap();
            let base = self.cx.byte_view_base_expr(bv, src_val)?;
            let off = self.cx.byte_view_off_expr(src_val)?;
            let dst = self.arg(target)?;
            let count = self.arg(2)?;
            return Ok(Outcome::Done(vec![jsast::expr_stmt(shim_call(
                ShimHelper::BstrCopyTo,
                vec![base, off, dst, count],
            ))]));
        }
        let count_is_one = self.args.get(2).is_some_and(|v| {
            self.cx.def_of(*v).is_some_and(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Scalar { bits: 1, .. })
                )
            })
        });
        if !volatile
            && count_is_one
            && self
                .args
                .get(source)
                .is_some_and(|v| self.cx.is_direct_ref_copy_cast(*v))
        {
            let src_ref = self.arg(source)?;
            let dst = self.arg(target)?;
            return Ok(Outcome::Done(
                self.cx.ptr_copy_one_from_ref(pointee, dst, src_ref)?,
            ));
        }
        let (dst, src) = (self.arg(target)?, self.arg(source)?);
        if !volatile
            && !overlapping
            && !count_is_one
            && self.can_inline_ta_copy_nonoverlapping(source, target, pointee)
        {
            return self.inline_ta_copy_nonoverlapping(source, target, pointee, dst, src);
        }
        let count = self.arg(2)?;
        Ok(Outcome::Done(self.cx.ptr_copy(
            pointee,
            dst,
            src,
            count,
            overlapping,
            count_is_one,
        )))
    }

    /// Whether a non-overlapping, non-volatile `copy_nonoverlapping` on numeric scalar `pointee`
    /// can emit an inline Tier-A same-type `TypedArray` fast path (avoiding `{ buf, off }` slot
    /// allocations and `$rt_copy_nonoverlapping` dispatch on small copies).
    fn can_inline_ta_copy_nonoverlapping(
        &self,
        source: usize,
        target: usize,
        pointee: TypeId,
    ) -> bool {
        let table = self.cx.table;
        let heap = self.cx.heap();
        if !(heap.has_typed_heap()
            && !self.cx.byte_views.raw_byte_derefs()
            && self.cx.byte_views.elide_scale_scalar())
        {
            return false;
        }
        if self.cx.opts.link.profile == Some(rcgjs_object::opts::Profile::ReleaseSize)
            && self.constant_u32(2) != Some(0)
        {
            return false;
        }
        if table.is_zst(pointee)
            || table.needs_clone(pointee)
            || !value::is_slot_pointee(table, pointee)
        {
            return false;
        }
        if crate::analysis::heap::peeled_typed_array_kind(table, self.cx.interns, pointee).is_none()
        {
            return false;
        }
        let (Ok(src_ty), Ok(dst_ty)) = (self.arg_ty(source), self.arg_ty(target)) else {
            return false;
        };
        table.pointer_form(src_ty) == Some(rcgjs_object::jir::types::PointerForm::Slot)
            && table.pointer_form(dst_ty) == Some(rcgjs_object::jir::types::PointerForm::Slot)
    }

    fn inline_ta_copy_nonoverlapping(
        &mut self,
        source: usize,
        target: usize,
        pointee: TypeId,
        dst: Expr,
        src: Expr,
    ) -> Res<Outcome> {
        let const_count = self.constant_u32(2);
        if const_count == Some(0) {
            return Ok(Outcome::Done(Vec::new()));
        }
        let count = self.arg(2)?;
        let dst_is_plain = self
            .args
            .get(target)
            .copied()
            .zip(self.args.get(2).copied())
            .is_some_and(|(v, c)| is_plain_unscaled_slot_val(self.cx, v, c, pointee));
        let src_is_plain = self
            .args
            .get(source)
            .copied()
            .zip(self.args.get(2).copied())
            .is_some_and(|(v, c)| is_plain_unscaled_slot_val(self.cx, v, c, pointee));
        let is_zero = |e: &Expr| {
            matches!(e, Expr::Num(n) if *n == 0.0) || matches!(e, Expr::RawNum(s) if s == "0")
        };
        let mut body = Vec::new();
        let (db, doff, dst_fallback, dst_scale_guard) =
            extract_ta_copy_slot(self.cx, dst, dst_is_plain, &mut body);
        let (sb, soff, src_fallback, src_scale_guard) =
            extract_ta_copy_slot(self.cx, src, src_is_plain, &mut body);
        let n = if is_ta_copy_atom(&count) {
            count
        } else {
            self.temp(count)
        };

        let add_const_offset = |base: &Expr, k: u32| -> Expr {
            if is_zero(base) {
                jsast::num(f64::from(k))
            } else if k == 0 {
                base.clone()
            } else {
                jsast::binary(BinOp::Add, base.clone(), jsast::num(f64::from(k)))
            }
        };

        let build_unrolled = |c: u32| -> Vec<Stmt> {
            (0..c)
                .map(|k| {
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(db.clone(), add_const_offset(&doff, k)),
                        jsast::index(sb.clone(), add_const_offset(&soff, k)),
                    )
                })
                .collect()
        };

        let build_loop = |cx: &mut JsCx<'_>| -> Vec<Stmt> {
            let (bind_i, idx_name) = cx.temp_var(jsast::num(0));
            let idx = jsast::id(idx_name.clone());
            let d_idx = if is_zero(&doff) {
                idx.clone()
            } else {
                jsast::binary(BinOp::Add, doff.clone(), idx.clone())
            };
            let s_idx = if is_zero(&soff) {
                idx.clone()
            } else {
                jsast::binary(BinOp::Add, soff.clone(), idx.clone())
            };
            vec![
                bind_i,
                jsast::while_(
                    jsast::binary(BinOp::Lt, idx, n.clone()),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::index(db.clone(), d_idx),
                            jsast::index(sb.clone(), s_idx),
                        ),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Add,
                            jsast::AssignTarget::ident(idx_name),
                            jsast::num(1),
                        )),
                    ],
                ),
            ]
        };

        let build_bulk_set = || -> Stmt {
            let end = if is_zero(&soff) {
                n.clone()
            } else {
                jsast::binary(BinOp::Add, soff.clone(), n.clone())
            };
            let sub = jsast::method_call(sb.clone(), "subarray", vec![soff.clone(), end]);
            let src_view = if is_zero(&soff) {
                jsast::cond(
                    jsast::binary(
                        BinOp::StrictEq,
                        n.clone(),
                        jsast::member(sb.clone(), "length"),
                    ),
                    sb.clone(),
                    sub,
                )
            } else {
                sub
            };
            jsast::expr_stmt(jsast::method_call(
                db.clone(),
                "set",
                vec![src_view, doff.clone()],
            ))
        };

        let heap = self.cx.heap();
        let needs_blk_check = heap.is_blk_registered_typed_heap() || heap.raw_alloc_reachable;
        let is_byte_scalar = value::size_of(self.cx.table, pointee) == Some(1);
        let blk_guards = if needs_blk_check {
            let (db_blk_bind, db_blk) = self
                .cx
                .temp(shim_call(ShimHelper::BlkGet, vec![db.clone()]));
            let (sb_blk_bind, sb_blk) = self
                .cx
                .temp(shim_call(ShimHelper::BlkGet, vec![sb.clone()]));
            body.push(db_blk_bind);
            body.push(sb_blk_bind);
            Some((db_blk, sb_blk))
        } else {
            None
        };

        let fast_cond = build_ta_copy_fast_cond(
            &db,
            &sb,
            &n,
            const_count,
            dst_scale_guard.clone(),
            src_scale_guard.clone(),
            blk_guards.as_ref(),
        );

        let fast_branch = match const_count {
            Some(c) if c <= 4 => build_unrolled(c),
            Some(c) if c <= 32 => build_loop(self.cx),
            Some(_) => vec![build_bulk_set()],
            None => vec![jsast::if_else(
                jsast::binary(BinOp::Le, n.clone(), jsast::num(32)),
                build_loop(self.cx),
                vec![build_bulk_set()],
            )],
        };
        let fallback_branch = vec![jsast::expr_stmt(shim_call(
            ShimHelper::CopyNonoverlapping,
            vec![dst_fallback, src_fallback, n.clone()],
        ))];
        let else_branch = if is_byte_scalar && const_count.is_none_or(|c| c <= 128) {
            let plain_cond = build_plain_byte_array_copy_cond(
                &db,
                &sb,
                &n,
                const_count,
                dst_scale_guard,
                src_scale_guard,
                blk_guards.as_ref(),
            );
            let plain_branch = match const_count {
                Some(c) if c <= 4 => build_unrolled(c),
                _ => build_loop(self.cx),
            };
            vec![jsast::if_else(plain_cond, plain_branch, fallback_branch)]
        } else {
            fallback_branch
        };
        body.push(jsast::if_else(fast_cond, fast_branch, else_branch));

        if const_count.is_some() {
            Ok(Outcome::Done(body))
        } else {
            Ok(Outcome::Done(vec![jsast::if_(
                jsast::binary(BinOp::Gt, n, jsast::num(0)),
                body,
            )]))
        }
    }
}

fn is_ta_copy_atom(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_) | Expr::Bool(_)
    )
}

fn extract_ta_copy_slot(
    cx: &mut JsCx<'_>,
    expr: Expr,
    is_plain_slot: bool,
    body: &mut Vec<Stmt>,
) -> (Expr, Expr, Expr, Option<Expr>) {
    let unwrapped = super::unwrap_safe_slot(&expr).or_else(|| {
        is_plain_slot
            .then(|| unwrap_ident_offset_slot(&expr))
            .flatten()
    });
    if let Some((b_raw, o_raw)) = unwrapped {
        let b = if matches!(b_raw, Expr::Ident(_)) {
            b_raw
        } else {
            let (bind, id) = cx.temp(b_raw);
            body.push(bind);
            id
        };
        let o = if is_ta_copy_atom(&o_raw) {
            o_raw
        } else {
            let (bind, id) = cx.temp(o_raw);
            body.push(bind);
            id
        };
        let fallback = ptr::slot(b.clone(), o.clone());
        return (b, o, fallback, None);
    }
    let slot = if matches!(expr, Expr::Ident(_)) {
        expr
    } else {
        let (bind, id) = cx.temp(expr);
        body.push(bind);
        id
    };
    let (b_bind, b) = cx.temp(jsast::member(slot.clone(), ptr::BUF));
    let (o_bind, o) = cx.temp(jsast::member(slot.clone(), ptr::OFF));
    body.push(b_bind);
    body.push(o_bind);
    if is_plain_slot {
        (b.clone(), o.clone(), ptr::slot(b, o), None)
    } else {
        (b, o, slot.clone(), Some(slot))
    }
}

fn build_ta_copy_fast_cond(
    db: &Expr,
    sb: &Expr,
    n: &Expr,
    const_count: Option<u32>,
    dst_scale_guard: Option<Expr>,
    src_scale_guard: Option<Expr>,
    blk_guards: Option<&(Expr, Expr)>,
) -> Expr {
    let is_view = |buf: Expr| jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![buf]);
    let is_array = |buf: Expr| jsast::method_call(jsast::id("Array"), "isArray", vec![buf]);
    let same_ta_src = jsast::binary(
        BinOp::And,
        is_view(sb.clone()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(db.clone(), "constructor"),
            jsast::member(sb.clone(), "constructor"),
        ),
    );
    let same_ta_src = if let Some((_, sb_blk)) = blk_guards {
        let sb_ok = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::StrictEq, sb_blk.clone(), jsast::undefined()),
            jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(sb_blk.clone(), "typed"),
                    jsast::undefined(),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(sb_blk.clone(), "typed"),
                    sb.clone(),
                ),
            ),
        );
        jsast::binary(BinOp::And, same_ta_src, sb_ok)
    } else {
        same_ta_src
    };
    let arr_src = if let Some((_, sb_blk)) = blk_guards {
        jsast::binary(
            BinOp::And,
            is_array(sb.clone()),
            jsast::binary(BinOp::StrictEq, sb_blk.clone(), jsast::undefined()),
        )
    } else {
        is_array(sb.clone())
    };
    let src_ok = match const_count {
        Some(c) if c <= 32 => jsast::binary(BinOp::Or, same_ta_src, arr_src),
        Some(_) => same_ta_src,
        None => jsast::binary(
            BinOp::Or,
            same_ta_src,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Le, n.clone(), jsast::num(32)),
                arr_src,
            ),
        ),
    };
    let mut dst_ok = is_view(db.clone());
    if let Some((db_blk, _)) = blk_guards {
        let db_ok = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::StrictEq, db_blk.clone(), jsast::undefined()),
            jsast::binary(
                BinOp::And,
                jsast::unary(jsast::UnOp::Not, jsast::member(db_blk.clone(), "fresh")),
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(db_blk.clone(), "typed"),
                        jsast::undefined(),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(db_blk.clone(), "typed"),
                        db.clone(),
                    ),
                ),
            ),
        );
        dst_ok = jsast::binary(BinOp::And, dst_ok, db_ok);
    }
    let mut fast_cond = jsast::binary(BinOp::And, dst_ok, src_ok);
    if let Some(slot) = src_scale_guard {
        fast_cond = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(slot, ptr::SCALE),
                jsast::undefined(),
            ),
            fast_cond,
        );
    }
    if let Some(slot) = dst_scale_guard {
        fast_cond = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(slot, ptr::SCALE),
                jsast::undefined(),
            ),
            fast_cond,
        );
    }
    fast_cond
}

/// Condition for the inline non-`_blk` plain JS byte-array copy fast path (`[MaybeUninit<u8>; N]` /
/// `[u8; N]` stack buffers with `n <= 128`).
fn build_plain_byte_array_copy_cond(
    db: &Expr,
    sb: &Expr,
    n: &Expr,
    const_count: Option<u32>,
    dst_scale_guard: Option<Expr>,
    src_scale_guard: Option<Expr>,
    blk_guards: Option<&(Expr, Expr)>,
) -> Expr {
    let is_array = |buf: Expr| jsast::method_call(jsast::id("Array"), "isArray", vec![buf]);
    let mut cond = jsast::binary(BinOp::And, is_array(db.clone()), is_array(sb.clone()));
    if const_count.is_none() {
        cond = jsast::binary(
            BinOp::And,
            cond,
            jsast::binary(BinOp::Le, n.clone(), jsast::num(128)),
        );
    }
    if let Some((db_blk, sb_blk)) = blk_guards {
        cond = jsast::binary(
            BinOp::And,
            cond,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictEq, db_blk.clone(), jsast::undefined()),
                jsast::binary(BinOp::StrictEq, sb_blk.clone(), jsast::undefined()),
            ),
        );
    }
    if let Some(slot) = src_scale_guard {
        cond = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(slot, ptr::SCALE),
                jsast::undefined(),
            ),
            cond,
        );
    }
    if let Some(slot) = dst_scale_guard {
        cond = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(slot, ptr::SCALE),
                jsast::undefined(),
            ),
            cond,
        );
    }
    cond
}

/// Unwraps an inlined zero-guarded pointer-offset ternary `d === 0 ? k : { $b: k.$b, $o: k.$o + d }`
/// when the base `k` is already proven to be a plain unscaled slot object.
fn unwrap_ident_offset_slot(expr: &Expr) -> Option<(Expr, Expr)> {
    let Expr::Cond(cond, then_expr, else_expr) = expr else {
        return None;
    };
    if !matches!(
        cond.as_ref(),
        Expr::Binary(BinOp::StrictEq, _, zero) if **zero == jsast::num(0)
    ) {
        return None;
    }
    let Expr::Ident(base_id) = then_expr.as_ref() else {
        return None;
    };
    let Expr::Object(fields) = else_expr.as_ref() else {
        return None;
    };
    if fields.len() != 2 {
        return None;
    }
    let buf = fields.iter().find(|(k, _)| k == ptr::BUF).map(|(_, v)| v)?;
    let off = fields.iter().find(|(k, _)| k == ptr::OFF).map(|(_, v)| v)?;
    let buf_matches = matches!(
        buf,
        Expr::Member(obj, prop)
            if prop == ptr::BUF && matches!(obj.as_ref(), Expr::Ident(id) if id == base_id)
    );
    let off_matches = matches!(
        off,
        Expr::Binary(BinOp::Add, l, r)
            if matches!(
                l.as_ref(),
                Expr::Member(obj, prop)
                    if prop == ptr::OFF && matches!(obj.as_ref(), Expr::Ident(id) if id == base_id)
            ) && super::super::ast_util::is_side_effect_free_expr(r)
    );
    if !buf_matches || !off_matches {
        return None;
    }
    Some((buf.clone(), off.clone()))
}

fn peel_copy_move(cx: &JsCx<'_>, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        match cx.def_of(v).map(|op| &op.kind) {
            Some(OpKind::Copy(u) | OpKind::Move(u)) => v = *u,
            _ => break,
        }
    }
    v
}

fn same_copied_val(cx: &JsCx<'_>, a: ValueId, b: ValueId) -> bool {
    peel_copy_move(cx, a) == peel_copy_move(cx, b)
}

fn val_is_slice_len_of(cx: &JsCx<'_>, len_val: ValueId, slice_val: ValueId) -> bool {
    let target = peel_copy_move(cx, slice_val);
    let v = peel_copy_move(cx, len_val);
    match cx.def_of(v).map(|op| &op.kind) {
        Some(OpKind::Unary {
            op: rcgjs_object::jir::semantic::UnaryOp::PtrMetadata,
            v: inner,
            ..
        }) => peel_copy_move(cx, *inner) == target,
        Some(OpKind::Intrinsic { name, args, .. })
            if cx.interns.str(*name) == Some("ptr_metadata") && args.len() == 1 =>
        {
            peel_copy_move(cx, args[0]) == target
        }
        _ => false,
    }
}

/// Whether `ty` has the same JS numeric element bit-representation as scalar `target_peeled`
/// (exact same peeled scalar type, or same-width `8`/`16`/`32`-bit integer pair such as `u8`/`i8`
/// where JS TypedArray assignment preserves the exact two's-complement bit pattern).
fn same_scalar_elem(
    table: &rcgjs_object::jir::types::TypeTable,
    ty: TypeId,
    target_peeled: TypeId,
) -> bool {
    let p = table.peeled(ty);
    if p == target_peeled {
        return true;
    }
    matches!(
        (value::kind(table, p), value::kind(table, target_peeled)),
        (
            Some(TypeKind::Integer { width: a, .. }),
            Some(TypeKind::Integer { width: b, .. })
        ) if a == b && matches!(a, IntWidth::W8 | IntWidth::W16 | IntWidth::W32)
    )
}

/// Fail-closed intra-function check: returns `true` when `val` is statically guaranteed (whenever
/// `count_val > 0`) to evaluate to a non-null plain JS `{ $b, $o }` (or `{ $b, $o, $l }`) slot
/// object for scalar `pointee` with no `$s` byte-scale property and never a numeric address.
///
/// When `true`, `inline_ta_copy_nonoverlapping` can pass `{ $b: db, $o: doff }` to the cold
/// `__rt.copy_nonoverlapping` fallback and omit runtime `.$s === undefined` checks, unblocking
/// SROA and `fold_sfp_deref_only` on the original slot/slice wrapper locals.
fn is_plain_unscaled_slot_val(
    cx: &JsCx<'_>,
    val: ValueId,
    count_val: ValueId,
    pointee: TypeId,
) -> bool {
    let table = cx.table;
    let target_peeled = table.peeled(pointee);
    let mut cur = val;
    for _ in 0..8 {
        let Some(op) = cx.def_of(cur) else {
            if cx.byte_view(cur).is_some() {
                return false;
            }
            let ty = table.peeled(cx.func.values[cur].ty);
            return matches!(value::kind(table, ty), Some(TypeKind::Reference { .. }))
                && value::pointee_of(table, ty).is_some_and(|pt| {
                    matches!(
                        value::kind(table, table.peeled(pt)),
                        Some(TypeKind::Slice(el)) if same_scalar_elem(table, *el, target_peeled)
                    )
                });
        };
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) => cur = *u,
            OpKind::Aggregate { ty, fields, .. }
                if fields.len() == 1
                    && table.peeled(*ty) == table.peeled(cx.func.values[fields[0]].ty) =>
            {
                cur = fields[0];
            }
            OpKind::Field { base, field: 0, .. }
                if table.peeled(cx.func.values[cur].ty)
                    == table.peeled(cx.func.values[*base].ty) =>
            {
                cur = *base;
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                ..
            } => cur = *l,
            OpKind::Intrinsic { name, args, .. }
                if matches!(cx.interns.str(*name), Some("offset" | "arith_offset"))
                    && !args.is_empty() =>
            {
                cur = args[0];
            }
            OpKind::SliceView { ptr, len } => {
                let elem_ok = value::pointee_of(table, table.peeled(cx.func.values[cur].ty))
                    .is_some_and(|pt| {
                        matches!(
                            value::kind(table, table.peeled(pt)),
                            Some(TypeKind::Slice(el)) if same_scalar_elem(table, *el, target_peeled)
                        )
                    });
                if elem_ok
                    && (same_copied_val(cx, *len, count_val)
                        || val_is_slice_len_of(cx, count_val, cur))
                {
                    return true;
                }
                cur = *ptr;
            }
            OpKind::Call {
                semantic:
                    rcgjs_object::jir::semantic::CallSemantic::Standard(
                        rcgjs_object::jir::semantic::StandardOperation::NativeVecAsPtr
                        | rcgjs_object::jir::semantic::StandardOperation::NativeVecAsMutPtr
                        | rcgjs_object::jir::semantic::StandardOperation::NativeVecAsSlice
                        | rcgjs_object::jir::semantic::StandardOperation::NativeVecAsMutSlice
                        | rcgjs_object::jir::semantic::StandardOperation::VecAsSlice
                        | rcgjs_object::jir::semantic::StandardOperation::VecAsMutSlice,
                    ),
                ..
            } => {
                if !cx.heap().native_vec_enabled {
                    return false;
                }
                return value::pointee_of(table, table.peeled(cx.func.values[cur].ty)).is_some_and(
                    |pt| match value::kind(table, table.peeled(pt)) {
                        Some(TypeKind::Slice(el)) => same_scalar_elem(table, *el, target_peeled),
                        _ => same_scalar_elem(table, pt, target_peeled),
                    },
                );
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                v,
                from,
                to,
            } => {
                let from_peeled = table.peeled(*from);
                let to_peeled = table.peeled(*to);
                let (Some(from_pt), Some(to_pt)) = (
                    value::pointee_of(table, from_peeled),
                    value::pointee_of(table, to_peeled),
                ) else {
                    return false;
                };
                let from_pt_peeled = table.peeled(from_pt);
                let to_pt_peeled = table.peeled(to_pt);
                let to_matches = same_scalar_elem(table, to_pt_peeled, target_peeled)
                    || matches!(
                        value::kind(table, to_pt_peeled),
                        Some(TypeKind::Slice(el2)) if same_scalar_elem(table, *el2, target_peeled)
                    );
                if !to_matches {
                    return false;
                }
                let from_is_ref = matches!(
                    value::kind(table, from_peeled),
                    Some(TypeKind::Reference { .. })
                );
                if from_is_ref && cx.byte_view(*v).is_none() {
                    match value::kind(table, from_pt_peeled) {
                        Some(TypeKind::Slice(el))
                            if same_scalar_elem(table, *el, target_peeled) =>
                        {
                            return true;
                        }
                        Some(TypeKind::Array {
                            element: el,
                            length,
                        }) if *length > 0 && same_scalar_elem(table, *el, target_peeled) => {
                            return true;
                        }
                        _ => {}
                    }
                }
                let from_matches = match value::kind(table, from_pt_peeled) {
                    Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) => {
                        same_scalar_elem(table, *el, target_peeled)
                    }
                    _ => same_scalar_elem(table, from_pt_peeled, target_peeled),
                };
                if !from_matches {
                    return false;
                }
                cur = *v;
            }
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                return match (root, path.as_slice()) {
                    (mires_jir_ssa::repr::Root::Cell(cell), []) => {
                        same_scalar_elem(table, cx.func.cells[*cell].ty, target_peeled)
                    }
                    (
                        mires_jir_ssa::repr::Root::Cell(cell),
                        [mires_jir_ssa::repr::Proj::Index(_)
                        | mires_jir_ssa::repr::Proj::ConstantIndex { .. }],
                    ) => matches!(
                        value::kind(table, table.peeled(cx.func.cells[*cell].ty)),
                        Some(TypeKind::Array { element: el, .. } | TypeKind::Slice(el))
                            if same_scalar_elem(table, *el, target_peeled)
                    ),
                    (
                        mires_jir_ssa::repr::Root::Value(base),
                        [mires_jir_ssa::repr::Proj::Deref, mires_jir_ssa::repr::Proj::Index(_)
                        | mires_jir_ssa::repr::Proj::ConstantIndex { .. }],
                    ) => {
                        if cx.byte_view(*base).is_some() {
                            return false;
                        }
                        let base_ty = table.peeled(cx.func.values[*base].ty);
                        matches!(
                            value::kind(table, base_ty),
                            Some(TypeKind::Reference { .. })
                        ) && value::pointee_of(table, base_ty).is_some_and(|pt| {
                            matches!(
                                value::kind(table, table.peeled(pt)),
                                Some(
                                    TypeKind::Slice(el) | TypeKind::Array { element: el, .. }
                                ) if same_scalar_elem(table, *el, target_peeled)
                            )
                        })
                    }
                    _ => false,
                };
            }
            _ => return false,
        }
    }
    false
}

/// Resolves `v` through trivial `Copy`/`Move` chains to an integer constant `1..=8`.
fn small_const_copy_count(cx: &JsCx<'_>, mut v: ValueId) -> Option<u64> {
    let mut seen = std::collections::BTreeSet::new();
    while seen.insert(v) {
        let op = cx.def_of(v)?;
        match op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => v = inner,
            OpKind::Const(ConstTree::Scalar { bits, .. }) if (1..=8).contains(&bits) => {
                return Some(bits as u64);
            }
            _ => return None,
        }
    }
    None
}

fn byte_ptr_signedness(cx: &JsCx<'_>, ty: TypeId) -> Option<bool> {
    let p = value::pointee_of(cx.table, ty)?;
    match value::kind(cx.table, cx.table.peeled(p)) {
        Some(TypeKind::Integer {
            signed,
            width: IntWidth::W8,
        }) => Some(*signed),
        _ => None,
    }
}

/// Walks `v` backwards through `Copy`/`Move` and same-sign byte-pointer casts looking for `target`.
fn traces_to_byte_cast(cx: &JsCx<'_>, mut v: ValueId, target: ValueId) -> bool {
    let mut seen = std::collections::BTreeSet::new();
    while seen.insert(v) {
        if v == target {
            return true;
        }
        let Some(op) = cx.def_of(v) else {
            return false;
        };
        match op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => v = inner,
            OpKind::Cast {
                v: inner, from, to, ..
            } if byte_ptr_signedness(cx, from).is_some()
                && byte_ptr_signedness(cx, from) == byte_ptr_signedness(cx, to) =>
            {
                v = inner;
            }
            _ => return false,
        }
    }
    false
}

/// Lowers verified `LocalScalarByteCopy` `copy_nonoverlapping(src, dst, count)` sites inline to
/// direct little-endian bitwise loads/stores on the byte buffer, avoiding `__rt.scale_scalar` and
/// `__rt.copy_nonoverlapping`.
pub(super) fn try_lower_local_scalar_byte_copy(
    cx: &mut JsCx<'_>,
    src_val: ValueId,
    dst_val: ValueId,
    count_val: ValueId,
) -> Res<Option<Vec<Stmt>>> {
    let Some(count) = small_const_copy_count(cx, count_val) else {
        return Ok(None);
    };
    let (Ok(src_ty), Ok(dst_ty)) = (cx.ty_of(src_val), cx.ty_of(dst_val)) else {
        return Ok(None);
    };
    let (Some(src_signed), Some(dst_signed)) = (
        byte_ptr_signedness(cx, src_ty),
        byte_ptr_signedness(cx, dst_ty),
    ) else {
        return Ok(None);
    };

    let copies = crate::analysis::byte_views::find_local_scalar_byte_copies(cx.func, cx.interns);
    if copies.is_empty() {
        return Ok(None);
    }

    let matched = copies.into_iter().find_map(|copy| {
        if copy.copy_count != count {
            return None;
        }
        match copy.kind {
            crate::analysis::byte_views::LocalScalarByteCopyKind::LoadFromBytes
                if traces_to_byte_cast(cx, dst_val, copy.cast_val) =>
            {
                Some((copy, src_val, src_signed))
            }
            crate::analysis::byte_views::LocalScalarByteCopyKind::StoreToBytes
                if traces_to_byte_cast(cx, src_val, copy.cast_val) =>
            {
                Some((copy, dst_val, dst_signed))
            }
            _ => None,
        }
    });
    let Some((copy, other_val, other_signed)) = matched else {
        return Ok(None);
    };

    if let Some(bv) = cx.byte_view(other_val) {
        if !matches!(
            copy.kind,
            crate::analysis::byte_views::LocalScalarByteCopyKind::LoadFromBytes
        ) || copy.copy_count * 8 != u64::from(copy.bits)
        {
            return Ok(None);
        }
        let base_raw = cx.byte_view_base_expr(bv, other_val)?;
        let off_raw = cx.byte_view_off_expr(other_val)?;
        let cell_target = cx.cell_target(copy.cell)?;
        let mut stmts = Vec::new();
        let reuse = copy.copy_count > 1;
        let base = if !reuse || matches!(base_raw, Expr::Ident(_)) {
            base_raw
        } else {
            let (bb, b) = cx.temp(base_raw);
            stmts.push(bb);
            b
        };
        let off = if !reuse || matches!(off_raw, Expr::Ident(_) | Expr::Num(_)) {
            off_raw
        } else {
            let (bo, o) = cx.temp(off_raw);
            stmts.push(bo);
            o
        };
        let read_k = |k: u64| {
            let idx = if k == 0 {
                off.clone()
            } else if let Expr::Num(n) = off {
                jsast::num(n + k as f64)
            } else {
                jsast::u32_wrap(jsast::binary(BinOp::Add, off.clone(), jsast::num(k as f64)))
            };
            jsast::method_call(base.clone(), "charCodeAt", vec![idx])
        };
        let combine_32 = |start: u64, bits: u32, signed: bool| match bits {
            16 => {
                let raw = jsast::binary(
                    BinOp::BitOr,
                    read_k(start),
                    jsast::binary(BinOp::Shl, read_k(start + 1), jsast::num(8)),
                );
                if signed {
                    jsast::binary(
                        BinOp::Shr,
                        jsast::binary(BinOp::Shl, raw, jsast::num(16)),
                        jsast::num(16),
                    )
                } else {
                    raw
                }
            }
            32 => {
                let lo16 = jsast::binary(
                    BinOp::BitOr,
                    read_k(start),
                    jsast::binary(BinOp::Shl, read_k(start + 1), jsast::num(8)),
                );
                let lo24 = jsast::binary(
                    BinOp::BitOr,
                    lo16,
                    jsast::binary(BinOp::Shl, read_k(start + 2), jsast::num(16)),
                );
                let raw = jsast::binary(
                    BinOp::BitOr,
                    lo24,
                    jsast::binary(BinOp::Shl, read_k(start + 3), jsast::num(24)),
                );
                if signed {
                    raw
                } else {
                    jsast::u32_wrap(raw)
                }
            }
            _ => unreachable!("handled by caller"),
        };
        let loaded = match copy.bits {
            16 | 32 => combine_32(0, copy.bits, copy.signed),
            64 => {
                let lo = combine_32(0, 32, true);
                let hi = combine_32(4, 32, true);
                super::super::i64_pair::pack_bigint(copy.signed, lo, hi)
            }
            _ => return Ok(None),
        };
        stmts.push(jsast::assign_stmt(cell_target, loaded));
        return Ok(Some(stmts));
    }

    let other_expr = cx.expr_of(other_val)?;
    let cell_target = cx.cell_target(copy.cell)?;
    let mut stmts = Vec::new();

    if cx.byte_views.raw_byte_derefs() {
        return lower_local_scalar_byte_copy_guarded(
            cx,
            copy,
            other_expr,
            cell_target,
            other_signed,
        );
    }

    // Fast `!raw_byte_derefs` path: `other_expr` is guaranteed to be a flat byte slot `{ $b, $o }`.
    let candidate = super::super::ptr::unwrap_offset_cond(other_expr);
    let (buf_raw, off_raw) = if let Some((b, o)) = super::unwrap_safe_slot(&candidate) {
        (b, o)
    } else if matches!(candidate, Expr::Ident(_)) {
        (ptr::slot_buf(candidate.clone()), ptr::slot_off(candidate))
    } else {
        let (bp, p) = cx.temp(candidate);
        stmts.push(bp);
        (ptr::slot_buf(p.clone()), ptr::slot_off(p))
    };
    let reuse = copy.copy_count > 1;
    let buf = if !reuse || matches!(buf_raw, Expr::Ident(_)) {
        buf_raw
    } else {
        let (bb, b) = cx.temp(buf_raw);
        stmts.push(bb);
        b
    };
    let off = if !reuse || matches!(off_raw, Expr::Ident(_) | Expr::Num(_)) {
        off_raw
    } else {
        let (bo, o) = cx.temp(off_raw);
        stmts.push(bo);
        o
    };

    match copy.kind {
        crate::analysis::byte_views::LocalScalarByteCopyKind::LoadFromBytes => {
            let loaded = match copy.bits {
                16 | 32 => super::super::ptr::le_byte_load_32(
                    &buf,
                    &off,
                    0,
                    copy.bits,
                    copy.signed,
                    other_signed,
                    false,
                ),
                64 => {
                    let (lo, hi) =
                        super::super::ptr::le_byte_load_64_pair(&buf, &off, other_signed);
                    super::super::i64_pair::pack_bigint(copy.signed, lo, hi)
                }
                _ => return Ok(None),
            };
            stmts.push(jsast::assign_stmt(cell_target, loaded));
        }
        crate::analysis::byte_views::LocalScalarByteCopyKind::StoreToBytes => {
            let cell_expr = cell_target.into_expr();
            let (lo_id, hi_id) = if copy.bits == 64 {
                let (bv, v) = cx.temp(cell_expr);
                stmts.push(bv);
                let (lo_e, hi_e) = super::super::i64_pair::unpack_bigint_exprs(v);
                let (bl, l) = cx.temp(lo_e);
                stmts.push(bl);
                let h = if copy.copy_count > 4 {
                    let (bh, h) = cx.temp(hi_e);
                    stmts.push(bh);
                    Some(h)
                } else {
                    None
                };
                (l, h)
            } else if copy.copy_count > 1 {
                let (bv, v) = cx.temp(cell_expr);
                stmts.push(bv);
                (v, None)
            } else {
                (cell_expr, None)
            };
            stmts.extend(super::super::ptr::le_byte_store_stmts(
                &buf,
                &off,
                &lo_id,
                hi_id.as_ref(),
                copy.copy_count,
                other_signed,
            ));
        }
    }
    Ok(Some(stmts))
}

/// Guarded `raw_byte_derefs == true` lowering for a verified `LocalScalarByteCopy`, using the
/// inline bitwise LE fast path on flat byte buffers and falling back to `__rt.read_byte` /
/// `__rt.write_byte` on byte-view Proxies or scaled pointers.
fn lower_local_scalar_byte_copy_guarded(
    cx: &mut JsCx<'_>,
    copy: crate::analysis::byte_views::LocalScalarByteCopy,
    other_expr: Expr,
    cell_target: jsast::AssignTarget,
    other_signed: bool,
) -> Res<Option<Vec<Stmt>>> {
    let mut stmts = Vec::new();
    let p = if matches!(other_expr, Expr::Ident(_)) {
        other_expr
    } else {
        let (bind_p, id_p) = cx.temp(other_expr);
        stmts.push(bind_p);
        id_p
    };
    let buf_var = cx.alloc_temp();
    let off_var = cx.alloc_temp();
    let buf_id = jsast::id(buf_var.clone());
    let off_id = jsast::id(off_var.clone());
    let guard = super::super::ptr::flat_byte_buf_guard(
        cx,
        &p,
        &buf_var,
        &off_var,
        copy.copy_count,
        other_signed,
    );
    let (fast_stmts, slow_stmts) = match copy.kind {
        crate::analysis::byte_views::LocalScalarByteCopyKind::LoadFromBytes => {
            let fast_val = match copy.bits {
                16 | 32 => super::super::ptr::le_byte_load_32(
                    &buf_id,
                    &off_id,
                    0,
                    copy.bits,
                    copy.signed,
                    true,
                    false,
                ),
                64 => {
                    let (lo, hi) = super::super::ptr::le_byte_load_64_pair(&buf_id, &off_id, true);
                    super::super::i64_pair::pack_bigint(copy.signed, lo, hi)
                }
                _ => return Ok(None),
            };
            let fast = vec![jsast::assign_stmt(cell_target.clone(), fast_val)];
            let read_k = |k: u64| {
                let pk = if k == 0 {
                    p.clone()
                } else {
                    shim_call(
                        ShimHelper::Offset,
                        vec![p.clone(), jsast::num(k as f64), jsast::num(1)],
                    )
                };
                shim_call(ShimHelper::ReadByte, vec![pk])
            };
            let combine_32 = |base: u64, bits: u32, signed: bool| match bits {
                16 => {
                    let raw = jsast::binary(
                        BinOp::BitOr,
                        read_k(base),
                        jsast::binary(BinOp::Shl, read_k(base + 1), jsast::num(8)),
                    );
                    if signed {
                        jsast::binary(
                            BinOp::Shr,
                            jsast::binary(BinOp::Shl, raw, jsast::num(16)),
                            jsast::num(16),
                        )
                    } else {
                        raw
                    }
                }
                32 => {
                    let lo16 = jsast::binary(
                        BinOp::BitOr,
                        read_k(base),
                        jsast::binary(BinOp::Shl, read_k(base + 1), jsast::num(8)),
                    );
                    let lo24 = jsast::binary(
                        BinOp::BitOr,
                        lo16,
                        jsast::binary(BinOp::Shl, read_k(base + 2), jsast::num(16)),
                    );
                    let raw = jsast::binary(
                        BinOp::BitOr,
                        lo24,
                        jsast::binary(BinOp::Shl, read_k(base + 3), jsast::num(24)),
                    );
                    if signed {
                        raw
                    } else {
                        jsast::u32_wrap(raw)
                    }
                }
                _ => unreachable!(),
            };
            let slow_val = match copy.bits {
                16 | 32 => combine_32(0, copy.bits, copy.signed),
                64 => {
                    let lo = combine_32(0, 32, true);
                    let hi = combine_32(4, 32, true);
                    super::super::i64_pair::pack_bigint(copy.signed, lo, hi)
                }
                _ => unreachable!(),
            };
            let slow = vec![jsast::assign_stmt(cell_target, slow_val)];
            (fast, slow)
        }
        crate::analysis::byte_views::LocalScalarByteCopyKind::StoreToBytes => {
            let (bind_v, v_id) = cx.temp(cell_target.into_expr());
            stmts.push(bind_v);
            let (lo_id, hi_id) = if copy.bits == 64 {
                let (lo_e, hi_e) = super::super::i64_pair::unpack_bigint_exprs(v_id);
                let (bl, l) = cx.temp(lo_e);
                stmts.push(bl);
                let h = if copy.copy_count > 4 {
                    let (bh, h) = cx.temp(hi_e);
                    stmts.push(bh);
                    Some(h)
                } else {
                    None
                };
                (l, h)
            } else {
                (v_id, None)
            };
            let fast = super::super::ptr::le_byte_store_stmts(
                &buf_id,
                &off_id,
                &lo_id,
                hi_id.as_ref(),
                copy.copy_count,
                other_signed,
            );
            let mut slow = Vec::with_capacity(copy.copy_count as usize);
            for k in 0..copy.copy_count {
                let word = if k < 4 {
                    &lo_id
                } else {
                    hi_id.as_ref().expect("hi lane required for k >= 4")
                };
                let shift = (k % 4) * 8;
                let byte_val = if shift == 0 {
                    jsast::binary(BinOp::BitAnd, word.clone(), jsast::num(255))
                } else if shift == 24 {
                    jsast::binary(BinOp::UShr, word.clone(), jsast::num(24))
                } else {
                    jsast::binary(
                        BinOp::BitAnd,
                        jsast::binary(BinOp::UShr, word.clone(), jsast::num(shift as f64)),
                        jsast::num(255),
                    )
                };
                let pk = if k == 0 {
                    p.clone()
                } else {
                    shim_call(
                        ShimHelper::Offset,
                        vec![p.clone(), jsast::num(k as f64), jsast::num(1)],
                    )
                };
                slow.push(jsast::expr_stmt(shim_call(
                    ShimHelper::WriteByte,
                    vec![pk, byte_val],
                )));
            }
            (fast, slow)
        }
    };
    stmts.push(jsast::if_else(guard, fast_stmts, slow_stmts));
    Ok(Some(stmts))
}
