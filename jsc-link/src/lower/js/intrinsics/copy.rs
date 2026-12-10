//! Bulk memory copy, TypedArray inline copy, and local scalar byte-copy intrinsic lowerings.

use jsc_runtime::rt_helper::ShimHelper;
use mires_jir_ssa::repr::{OpKind, ValueId};
use mires_jsast::jsast::{self, ArgOrElem, BinOp, Expr, Stmt, UnOp};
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
        if !volatile
            && !overlapping
            && !count_is_one
            && self.can_inline_guarded_byte_copy_nonoverlapping(source, target, pointee)
        {
            return self.inline_guarded_byte_copy_nonoverlapping(source, pointee, dst, src);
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
        let is_zero = |e: &Expr| matches!(e, Expr::Num(n) if *n == 0.0);
        let mut body = Vec::new();
        let (db, doff, dst_fallback, dst_scale_guard) =
            extract_ta_copy_slot(self.cx, dst, dst_is_plain, &mut body);
        let n = if is_ta_copy_atom(&count) {
            count
        } else {
            self.temp(count)
        };

        let heap = self.cx.heap();
        let needs_blk_check = heap.is_blk_registered_typed_heap() || heap.raw_alloc_reachable;
        let is_byte_scalar = value::size_of(self.cx.table, pointee) == Some(1);

        if let Some(elems) = const_count
            .filter(|&c| c <= 8)
            .and_then(|c| extract_fresh_array_literal(&src, c))
        {
            let elems = capture_nondroppable_elems(self.cx, elems, &mut body);
            let db_blk = if needs_blk_check {
                let (db_blk_bind, db_blk) = self
                    .cx
                    .temp(shim_call(ShimHelper::BlkGet, vec![db.clone()]));
                body.push(db_blk_bind);
                Some(db_blk)
            } else {
                None
            };
            let fast_cond =
                build_ta_copy_dst_only_cond(&db, dst_scale_guard.clone(), db_blk.as_ref(), true);
            let fast_branch = build_direct_array_stores(self.cx, &db, &doff, &elems);
            let fallback_branch = vec![jsast::expr_stmt(shim_call(
                ShimHelper::CopyNonoverlapping,
                vec![
                    dst_fallback,
                    ptr::slot(jsast::array(elems.clone()), jsast::num(0)),
                    n,
                ],
            ))];
            let else_branch = if is_byte_scalar {
                let plain_cond =
                    build_ta_copy_dst_only_cond(&db, dst_scale_guard, db_blk.as_ref(), false);
                let plain_branch = build_direct_array_stores(self.cx, &db, &doff, &elems);
                vec![jsast::if_else(plain_cond, plain_branch, fallback_branch)]
            } else {
                fallback_branch
            };
            body.push(jsast::if_else(fast_cond, fast_branch, else_branch));
            return Ok(Outcome::Done(body));
        }

        let (sb, soff, src_fallback, src_scale_guard) =
            extract_ta_copy_slot(self.cx, src, src_is_plain, &mut body);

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

    /// Whether a 1-byte (`u8`/`i8`) `copy_nonoverlapping` that could not use the proxy-free Tier-A
    /// fast path (e.g. `raw_byte_derefs() == true`, `!elide_scale_scalar()`, or `!has_typed_heap()`)
    /// can emit a fail-closed runtime-guarded inline byte-buffer copy (and fuse fresh `[u8; N]`
    /// array literals directly into element stores).
    fn can_inline_guarded_byte_copy_nonoverlapping(
        &self,
        source: usize,
        target: usize,
        pointee: TypeId,
    ) -> bool {
        let table = self.cx.table;
        if !self.cx.opts.is_optimized() {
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
        if !matches!(
            value::kind(table, table.peeled(pointee)),
            Some(TypeKind::Integer {
                width: IntWidth::W8,
                ..
            })
        ) {
            return false;
        }
        let (Ok(src_ty), Ok(dst_ty)) = (self.arg_ty(source), self.arg_ty(target)) else {
            return false;
        };
        table.pointer_form(src_ty) == Some(rcgjs_object::jir::types::PointerForm::Slot)
            && table.pointer_form(dst_ty) == Some(rcgjs_object::jir::types::PointerForm::Slot)
    }

    fn inline_guarded_byte_copy_nonoverlapping(
        &mut self,
        source: usize,
        pointee: TypeId,
        dst: Expr,
        src: Expr,
    ) -> Res<Outcome> {
        let const_count = self.constant_u32(2);
        if const_count == Some(0) {
            return Ok(Outcome::Done(Vec::new()));
        }
        let count = self.arg(2)?;
        let signed = matches!(
            value::kind(self.cx.table, self.cx.table.peeled(pointee)),
            Some(TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            })
        );
        let ta_ctor = if signed { "Int8Array" } else { "Uint8Array" };
        let heap = self.cx.heap();
        let needs_blk_check = heap.is_blk_registered_typed_heap()
            || heap.raw_alloc_reachable
            || !heap.has_typed_heap();

        let n = if is_ta_copy_atom(&count) {
            count
        } else {
            self.temp(count)
        };
        let mut body = Vec::new();
        let dst_ep = build_guarded_byte_endpoint(
            self.cx,
            dst,
            &n,
            const_count,
            ta_ctor,
            true,
            needs_blk_check,
            &mut body,
        );

        let clear_fresh_stmt = |blk_id: &Option<Expr>| -> Option<Stmt> {
            let blk = blk_id.as_ref()?;
            Some(jsast::if_(
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, blk.clone(), jsast::undefined()),
                    jsast::member(blk.clone(), "fresh"),
                ),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::member(blk.clone(), "fresh"),
                    Expr::Bool(false),
                )],
            ))
        };

        if let Some(elems) = const_count
            .filter(|&c| c <= 8)
            .and_then(|c| extract_fresh_array_literal(&src, c))
        {
            let elems = capture_nondroppable_elems(self.cx, elems, &mut body);
            let mut fast_branch = Vec::new();
            if let Some(stmt) = clear_fresh_stmt(&dst_ep.blk_id) {
                fast_branch.push(stmt);
            }
            fast_branch.extend(build_direct_array_stores(
                self.cx,
                &dst_ep.buf,
                &dst_ep.off,
                &elems,
            ));
            let fallback_branch = vec![jsast::expr_stmt(shim_call(
                ShimHelper::CopyNonoverlapping,
                vec![
                    dst_ep.fallback,
                    ptr::slot(jsast::array(elems), jsast::num(0)),
                    n,
                ],
            ))];
            body.push(jsast::if_else(dst_ep.guard, fast_branch, fallback_branch));
            return Ok(Outcome::Done(body));
        }

        let ssa_fresh_src = const_count.filter(|&c| c <= 8).is_some_and(|c| {
            self.args
                .get(source)
                .is_some_and(|&v| is_fresh_local_byte_array_val(self.cx, v, c, signed))
        });
        let (sb, soff, src_fallback, src_guard) = if ssa_fresh_src {
            if let Some((sb_raw, _)) =
                super::unwrap_safe_slot(&src).filter(|(_, o)| is_zero_expr(o))
            {
                let sb = if matches!(sb_raw, Expr::Ident(_)) {
                    sb_raw
                } else {
                    let (bind, id) = self.cx.temp(sb_raw);
                    body.push(bind);
                    id
                };
                let fb = ptr::slot(sb.clone(), jsast::num(0));
                (sb, jsast::num(0), fb, None)
            } else {
                let src_ep = build_guarded_byte_endpoint(
                    self.cx,
                    src,
                    &n,
                    const_count,
                    ta_ctor,
                    false,
                    needs_blk_check,
                    &mut body,
                );
                (src_ep.buf, src_ep.off, src_ep.fallback, Some(src_ep.guard))
            }
        } else {
            let src_ep = build_guarded_byte_endpoint(
                self.cx,
                src,
                &n,
                const_count,
                ta_ctor,
                false,
                needs_blk_check,
                &mut body,
            );
            (src_ep.buf, src_ep.off, src_ep.fallback, Some(src_ep.guard))
        };

        let fast_cond = match src_guard {
            Some(sg) => jsast::binary(BinOp::And, dst_ep.guard, sg),
            None => dst_ep.guard,
        };

        let db = dst_ep.buf;
        let doff = dst_ep.off;
        let mut fast_branch = Vec::new();
        if let Some(stmt) = clear_fresh_stmt(&dst_ep.blk_id) {
            fast_branch.push(stmt);
        }
        let build_unrolled = |c: u32| -> Vec<Stmt> {
            (0..c)
                .map(|k| {
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(db.clone(), add_const_off(&doff, k)),
                        jsast::index(sb.clone(), add_const_off(&soff, k)),
                    )
                })
                .collect()
        };
        let build_loop = |cx: &mut JsCx<'_>| -> Vec<Stmt> {
            let (bind_i, idx_name) = cx.temp_var(jsast::num(0));
            let idx = jsast::id(idx_name.clone());
            let d_idx = if is_zero_expr(&doff) {
                idx.clone()
            } else {
                jsast::binary(BinOp::Add, doff.clone(), idx.clone())
            };
            let s_idx = if is_zero_expr(&soff) {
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
            let end = if is_zero_expr(&soff) {
                n.clone()
            } else {
                jsast::binary(BinOp::Add, soff.clone(), n.clone())
            };
            let sub = jsast::method_call(sb.clone(), "subarray", vec![soff.clone(), end]);
            let full_cond = if is_zero_expr(&soff) {
                jsast::binary(
                    BinOp::StrictEq,
                    n.clone(),
                    jsast::member(sb.clone(), "length"),
                )
            } else {
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictEq, soff.clone(), jsast::num(0)),
                    jsast::binary(
                        BinOp::StrictEq,
                        n.clone(),
                        jsast::member(sb.clone(), "length"),
                    ),
                )
            };
            let src_view = jsast::cond(full_cond, sb.clone(), sub);
            jsast::expr_stmt(jsast::method_call(
                db.clone(),
                "set",
                vec![src_view, doff.clone()],
            ))
        };
        let both_views = jsast::binary(
            BinOp::And,
            jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![db.clone()]),
            jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![sb.clone()]),
        );

        match const_count {
            Some(c) if c <= 8 => fast_branch.extend(build_unrolled(c)),
            Some(c) if c <= 32 => fast_branch.extend(build_loop(self.cx)),
            Some(_) => fast_branch.push(jsast::if_else(
                both_views,
                vec![build_bulk_set()],
                build_loop(self.cx),
            )),
            None => fast_branch.push(jsast::if_else(
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::Gt, n.clone(), jsast::num(32)),
                    both_views,
                ),
                vec![build_bulk_set()],
                build_loop(self.cx),
            )),
        }

        let fallback_branch = vec![jsast::expr_stmt(shim_call(
            ShimHelper::CopyNonoverlapping,
            vec![dst_ep.fallback, src_fallback, n.clone()],
        ))];
        body.push(jsast::if_else(fast_cond, fast_branch, fallback_branch));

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

fn is_zero_expr(e: &Expr) -> bool {
    matches!(e, Expr::Num(n) if *n == 0.0)
}

fn add_const_off(base: &Expr, k: u32) -> Expr {
    if is_zero_expr(base) {
        jsast::num(f64::from(k))
    } else if k == 0 {
        base.clone()
    } else {
        jsast::binary(BinOp::Add, base.clone(), jsast::num(f64::from(k)))
    }
}

fn extract_fresh_array_literal(src: &Expr, expected_len: u32) -> Option<Vec<Expr>> {
    let (buf, off) = super::unwrap_safe_slot(src)?;
    if !is_zero_expr(&off) {
        return None;
    }
    let Expr::Array(items) = buf else {
        return None;
    };
    if items.len() != expected_len as usize {
        return None;
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let ArgOrElem::Value(expr) = item else {
            return None;
        };
        out.push(expr);
    }
    Some(out)
}

fn is_mem_free_pure(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_)
        | Expr::Num(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Str(_)
        | Expr::BigInt(_) => true,
        Expr::Unary(_, inner) => is_mem_free_pure(inner),
        Expr::Binary(_, l, r) => is_mem_free_pure(l) && is_mem_free_pure(r),
        Expr::Cond(c, t, f) => is_mem_free_pure(c) && is_mem_free_pure(t) && is_mem_free_pure(f),
        _ => false,
    }
}

fn capture_nondroppable_elems(
    cx: &mut JsCx<'_>,
    elems: Vec<Expr>,
    body: &mut Vec<Stmt>,
) -> Vec<Expr> {
    if elems.iter().all(jsast::is_droppable) {
        return elems;
    }
    elems
        .into_iter()
        .map(|e| {
            if is_ta_copy_atom(&e) {
                e
            } else {
                let (bind, id) = cx.temp(e);
                body.push(bind);
                id
            }
        })
        .collect()
}

fn build_direct_array_stores(
    cx: &mut JsCx<'_>,
    db: &Expr,
    doff: &Expr,
    elems: &[Expr],
) -> Vec<Stmt> {
    let mut stmts = Vec::with_capacity(elems.len() * 2);
    let values: Vec<Expr> = if elems.iter().skip(1).all(is_mem_free_pure) {
        elems.to_vec()
    } else {
        elems
            .iter()
            .map(|e| {
                if is_mem_free_pure(e) {
                    e.clone()
                } else {
                    let (bind, id) = cx.temp(e.clone());
                    stmts.push(bind);
                    id
                }
            })
            .collect()
    };
    for (k, val) in values.into_iter().enumerate() {
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::index(db.clone(), add_const_off(doff, k as u32)),
            val,
        ));
    }
    stmts
}

fn build_ta_copy_dst_only_cond(
    db: &Expr,
    dst_scale_guard: Option<Expr>,
    db_blk: Option<&Expr>,
    typed_array: bool,
) -> Expr {
    let mut cond = if typed_array {
        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![db.clone()])
    } else {
        jsast::method_call(jsast::id("Array"), "isArray", vec![db.clone()])
    };
    if let Some(blk) = db_blk {
        let blk_ok = if typed_array {
            jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictEq, blk.clone(), jsast::undefined()),
                jsast::binary(
                    BinOp::And,
                    jsast::unary(UnOp::Not, jsast::member(blk.clone(), "fresh")),
                    jsast::binary(
                        BinOp::Or,
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(blk.clone(), "typed"),
                            jsast::undefined(),
                        ),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(blk.clone(), "typed"),
                            db.clone(),
                        ),
                    ),
                ),
            )
        } else {
            jsast::binary(BinOp::StrictEq, blk.clone(), jsast::undefined())
        };
        cond = jsast::binary(BinOp::And, cond, blk_ok);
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

struct GuardedByteEndpoint {
    buf: Expr,
    off: Expr,
    fallback: Expr,
    guard: Expr,
    blk_id: Option<Expr>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-endpoint guard builder threading slot, bounds, TA ctor, and heap/profile flags"
)]
fn build_guarded_byte_endpoint(
    cx: &mut JsCx<'_>,
    expr: Expr,
    n: &Expr,
    const_count: Option<u32>,
    ta_ctor: &str,
    is_dst: bool,
    needs_blk_check: bool,
    body: &mut Vec<Stmt>,
) -> GuardedByteEndpoint {
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let rt_prop = |name: &str| jsast::member(jsast::id("__rt"), name);

    let (buf, off, fallback, slot_prefix) =
        if let Some((b_raw, o_raw)) = super::unwrap_safe_slot(&expr) {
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
            let fb = ptr::slot(b.clone(), o.clone());
            (b, o, fb, None)
        } else {
            let slot = if matches!(expr, Expr::Ident(_)) {
                expr
            } else {
                let (bind, id) = cx.temp(expr);
                body.push(bind);
                id
            };
            let buf_var = cx.alloc_temp();
            let off_var = cx.alloc_temp();
            let is_slot_obj = and(
                and(
                    jsast::binary(BinOp::StrictNe, slot.clone(), jsast::null()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, slot.clone()),
                        jsast::string("object"),
                    ),
                ),
                and(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(slot.clone(), ptr::SCALE),
                        jsast::undefined(),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(slot.clone(), ptr::WINDOW),
                        jsast::undefined(),
                    ),
                ),
            );
            (
                jsast::id(buf_var.clone()),
                jsast::id(off_var.clone()),
                slot.clone(),
                Some((slot, buf_var, off_var, is_slot_obj)),
            )
        };

    let is_ta = and(
        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![buf.clone()]),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(buf.clone(), "constructor"),
            jsast::id(ta_ctor),
        ),
    );
    let mut is_arr = jsast::method_call(jsast::id("Array"), "isArray", vec![buf.clone()]);
    if is_dst && const_count.is_none_or(|c| c <= 1) {
        is_arr = and(
            is_arr,
            jsast::binary(
                BinOp::Gt,
                jsast::member(buf.clone(), "length"),
                jsast::num(1),
            ),
        );
    }
    let buf_ok = and(
        jsast::binary(BinOp::Or, is_ta, is_arr),
        jsast::binary(
            BinOp::StrictEq,
            jsast::index(buf.clone(), rt_prop("_view_sym")),
            jsast::undefined(),
        ),
    );

    let off_plus_n = if is_zero_expr(&off) {
        n.clone()
    } else {
        jsast::binary(BinOp::Add, off.clone(), n.clone())
    };
    let bounds_ok = if is_zero_expr(&off) {
        jsast::binary(BinOp::Le, off_plus_n, jsast::member(buf.clone(), "length"))
    } else {
        and(
            and(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, off.clone()),
                    jsast::string("number"),
                ),
                jsast::binary(BinOp::Ge, off.clone(), jsast::num(0)),
            ),
            jsast::binary(BinOp::Le, off_plus_n, jsast::member(buf.clone(), "length")),
        )
    };

    let mut guard = if let Some((slot, buf_var, off_var, is_slot_obj)) = slot_prefix {
        let bind_buf = jsast::seq(vec![
            jsast::assign(
                jsast::AssignTarget::ident(buf_var),
                jsast::member(slot.clone(), ptr::BUF),
            ),
            buf_ok,
        ]);
        let bind_off = jsast::seq(vec![
            jsast::assign(
                jsast::AssignTarget::ident(off_var),
                jsast::member(slot, ptr::OFF),
            ),
            bounds_ok,
        ]);
        and(and(is_slot_obj, bind_buf), bind_off)
    } else {
        and(buf_ok, bounds_ok)
    };

    let blk_id = if needs_blk_check {
        let blk_var = cx.alloc_temp();
        let blk = jsast::id(blk_var.clone());
        let not_freed_or_retyped = and(
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf.clone(), rt_prop("_freed")),
                Expr::Bool(true),
            ),
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf.clone(), rt_prop("_retyped")),
                Expr::Bool(true),
            ),
        );
        let blk_live = and(
            and(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(blk.clone(), "es"),
                    jsast::num(1),
                ),
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(blk.clone(), "typed"),
                        jsast::undefined(),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(blk.clone(), "typed"),
                        buf.clone(),
                    ),
                ),
            ),
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(blk.clone(), "split"),
                jsast::undefined(),
            ),
        );
        let blk_check = jsast::seq(vec![
            jsast::assign(
                jsast::AssignTarget::ident(blk_var),
                shim_call(ShimHelper::BlkGet, vec![buf.clone()]),
            ),
            jsast::cond(
                jsast::binary(BinOp::StrictEq, blk.clone(), jsast::undefined()),
                not_freed_or_retyped,
                blk_live,
            ),
        ]);
        guard = and(guard, blk_check);
        Some(blk)
    } else {
        guard = and(
            guard,
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf.clone(), rt_prop("_retyped")),
                Expr::Bool(true),
            ),
        );
        None
    };

    GuardedByteEndpoint {
        buf,
        off,
        fallback,
        guard,
        blk_id,
    }
}

/// Fail-closed typed-SSA check: returns `true` when `val` is statically guaranteed to point to
/// offset 0 of a fresh, unboxed, non-`MaybeUninit`, non-view, non-heap local `[u8; expected_len]`
/// (or `[i8; expected_len]` when `signed`) array.
fn is_fresh_local_byte_array_val(
    cx: &JsCx<'_>,
    mut val: ValueId,
    expected_len: u32,
    signed: bool,
) -> bool {
    let table = cx.table;
    let is_exact_byte_arr = |ty: TypeId| -> bool {
        matches!(
            value::kind(table, ty),
            Some(TypeKind::Array { element, length })
                if *length == u64::from(expected_len)
                    && matches!(
                        value::kind(table, *element),
                        Some(TypeKind::Integer { signed: s, width: IntWidth::W8 }) if *s == signed
                    )
        )
    };
    for _ in 0..8 {
        let Some(op) = cx.def_of(val) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) => val = *u,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                v,
                ..
            } => val = *v,
            OpKind::SliceView { ptr, .. } => val = *ptr,
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }
                if path.is_empty() =>
            {
                return match root {
                    mires_jir_ssa::repr::Root::Cell(cell) => {
                        !cx.cell_boxed(*cell) && is_exact_byte_arr(cx.func.cells[*cell].ty)
                    }
                    mires_jir_ssa::repr::Root::Value(inner) => {
                        is_exact_byte_arr(cx.func.values[*inner].ty)
                            && cx.def_of(*inner).is_some_and(|def| {
                                matches!(
                                    def.kind,
                                    OpKind::Aggregate { .. }
                                        | OpKind::Repeat { .. }
                                        | OpKind::Const(_)
                                        | OpKind::Cast {
                                            kind: CastKind::Transmute,
                                            ..
                                        }
                                )
                            })
                    }
                };
            }
            _ => return false,
        }
    }
    false
}

fn is_ta_copy_atom(e: &Expr) -> bool {
    matches!(e, Expr::Ident(_) | Expr::Num(_) | Expr::Bool(_))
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

#[cfg(test)]
mod tests {
    use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RTerm, Root, ValueDef, ValueId};
    use mires_jsast::jsast;
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::{ItemSummary, JsName};
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::origin::{CallerLocation, OriginId};
    use rcgjs_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CastKind, ConstTree, DefinitionId, FnBody, ItemId,
        Signature,
    };
    use rcgjs_object::jir::types::{
        IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeId, TypeKind,
    };

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::{LowerInput, NestedClone};
    use crate::opts::{Opts, Profile};

    fn mk_desc(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                int,
                is_indirect: false,
                needs_clone: false,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers guarded byte copy_nonoverlapping, fresh [u8; 4] store fusion, ReleaseSize gate, and Node execution across heap/view/freed/retyped cases"
    )]
    fn guarded_byte_copy_and_fresh_array_fusion_execute_soundly_in_node() {
        let mut interns = Interns::new();
        let copy_name = interns.intern_str("copy_nonoverlapping");

        let unit = TypeId(1);
        let u8_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let ptr_const_u8 = TypeId(4);
        let ptr_mut_u8 = TypeId(5);
        let arr_u8_4 = TypeId(6);
        let ref_arr_u8_4 = TypeId(7);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        let mut u8_d = mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        );
        u8_d.js.byte_element = true;
        interns.types.insert(u8_d);
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        let mk_ptr = |id: u128, pointee: TypeId, mutable: bool| {
            let mut d = mk_desc(id, TypeKind::RawPointer { pointee, mutable }, 4);
            d.js.pointer_form = Some(PointerForm::Slot);
            d
        };
        interns.types.insert(mk_ptr(4, u8_ty, false));
        interns.types.insert(mk_ptr(5, u8_ty, true));

        let mut arr_d = mk_desc(
            6,
            TypeKind::Array {
                element: u8_ty,
                length: 4,
            },
            4,
        );
        arr_d.js.is_indirect = true;
        arr_d.js.needs_clone = true;
        interns.types.insert(arr_d);

        let mut ref_arr_d = mk_desc(
            7,
            TypeKind::Reference {
                pointee: arr_u8_4,
                mutable: false,
            },
            4,
        );
        ref_arr_d.js.pointer_form = Some(PointerForm::Thin);
        interns.types.insert(ref_arr_d);

        let no_typed_heap = HeapPlan::default();

        let lower_with = |fn_name: &str, func: &Func, profile: Profile| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(fn_name), None);
            let js_name = JsName::new(fn_name.to_owned());
            let opts = Opts::from_link(crate::opts::LinkOpts {
                optimizer: crate::opts::OptimizerConfig::on(),
                profile: Some(profile),
                ..crate::opts::LinkOpts::default()
            });
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                phase: crate::lower::LoweringPhase::CostTrial { abi: None },
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                byte_views: ByteViewPlan::RawByteDerefs,
                heap: Some(&no_typed_heap),
                nested_clone: NestedClone::default(),
                str_repr: crate::lower::StrWireRepr::Bytes,
                track_panic_unwind: false,
            };
            let verified = func
                .clone()
                .into_verified_carriers::<crate::jir::repr::AnyStage>(
                    input.table,
                    crate::opt::observed_carriers(func),
                )
                .expect("valid func");
            jsast::stmt_to_string(
                &crate::lower::lower_func(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        // 1. Dynamic `copy_nonoverlapping::<u8>(src, dst, n)` under `raw_byte_derefs() == true`
        //    and `!has_typed_heap()`.
        let f_dyn = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 950,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![ptr_const_u8, ptr_mut_u8, usize_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: ptr_const_u8,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: ptr_mut_u8,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: usize_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: copy_name,
                        types: vec![u8_ty],
                        fallback: None,
                        args: vec![ValueId(0), ValueId(1), ValueId(2)],
                        track_caller: CallerLocation::None,
                    },
                }],
                term: RTerm::Return(None),
            }]),
        };

        let js_dyn = lower_with("copy_bytes_dyn", &f_dyn, Profile::ReleaseSpeed);
        assert!(
            js_dyn.contains("Uint8Array")
                && js_dyn.contains("__rt._view_sym")
                && js_dyn.contains("__rt._blk_get(")
                && js_dyn.contains(".subarray(")
                && js_dyn.contains("__rt.copy_nonoverlapping("),
            "expected guarded inline byte copy under raw_byte_derefs + !has_typed_heap:\n{js_dyn}"
        );

        let js_dyn_size = lower_with("copy_bytes_dyn_size", &f_dyn, Profile::ReleaseSize);
        assert!(
            js_dyn_size.contains("__rt.copy_nonoverlapping(")
                && !js_dyn_size.contains("ArrayBuffer.isView("),
            "ReleaseSize must skip guarded inline copy expansion:\n{js_dyn_size}"
        );

        // 2. Fresh `[u8; 4]` literal fused straight into `dst` stores (`put_u32` shape).
        let f_fresh4 = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 951,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![ptr_mut_u8, u8_ty, u8_ty, u8_ty, u8_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 5,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: ptr_mut_u8,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: u8_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: u8_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: u8_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: u8_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: arr_u8_4,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: ref_arr_u8_4,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: ptr_const_u8,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: usize_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(5)),
                        origin: OriginId(0),
                        kind: OpKind::Aggregate {
                            ty: arr_u8_4,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(1), ValueId(2), ValueId(3), ValueId(4)],
                        },
                    },
                    Op {
                        result: Some(ValueId(6)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Value(ValueId(5)),
                            path: Vec::new(),
                            mutable: false,
                        },
                    },
                    Op {
                        result: Some(ValueId(7)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(6),
                            from: ref_arr_u8_4,
                            to: ptr_const_u8,
                        },
                    },
                    Op {
                        result: Some(ValueId(8)),
                        origin: OriginId(0),
                        kind: OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Intrinsic {
                            name: copy_name,
                            types: vec![u8_ty],
                            fallback: None,
                            args: vec![ValueId(7), ValueId(0), ValueId(8)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };

        let js_fresh4 = lower_with("put_u8x4", &f_fresh4, Profile::ReleaseSpeed);
        assert!(
            js_fresh4.contains("Uint8Array") && !js_fresh4.contains("while ("),
            "expected unrolled fresh [u8; 4] direct stores:\n{js_fresh4}"
        );

        let script = format!(
            "{shim}\n{js_dyn}\n{js_fresh4}\n\
             // 1. Uint8Array -> Uint8Array (<=32 and >32)\n\
             const srcTa = new Uint8Array(64);\n\
             for (let i = 0; i < 64; i++) srcTa[i] = (i * 7 + 3) & 255;\n\
             const dstTa = __rt.t_alloc_ta_blk(64, 0);\n\
             copy_bytes_dyn({{ $b: srcTa, $o: 5 }}, {{ $b: dstTa.$b, $o: 2 }}, 10);\n\
             for (let i = 0; i < 10; i++) if (dstTa.$b[2 + i] !== srcTa[5 + i]) throw new Error('ta small');\n\
             copy_bytes_dyn({{ $b: srcTa, $o: 0 }}, {{ $b: dstTa.$b, $o: 0 }}, 64);\n\
             for (let i = 0; i < 64; i++) if (dstTa.$b[i] !== srcTa[i]) throw new Error('ta bulk');\n\
             // 2. Fresh [u8; 4] direct stores into Uint8Array & fresh alloc Array (clears fresh)\n\
             put_u8x4({{ $b: dstTa.$b, $o: 4 }}, 0xde, 0xad, 0xbe, 0xef);\n\
             if (dstTa.$b[4] !== 0xde || dstTa.$b[5] !== 0xad || dstTa.$b[6] !== 0xbe || dstTa.$b[7] !== 0xef) throw new Error('fresh4 ta');\n\
             const freshArr = __rt.alloc(16, 1);\n\
             if (!__rt._blk_get(freshArr.$b).fresh) throw new Error('expected fresh');\n\
             put_u8x4(freshArr, 1, 2, 3, 4);\n\
             if (__rt._blk_get(freshArr.$b).fresh) throw new Error('fresh must be cleared');\n\
             if (freshArr.$b[0] !== 1 || freshArr.$b[3] !== 4) throw new Error('fresh4 arr');\n\
             // 3. n === 0 with null/0 pointers is a safe no-op\n\
             copy_bytes_dyn(null, 0, 0);\n\
             // 4. _flatten_view Proxy falls back cleanly\n\
             const rows = [[0, 0], [0, 0]];\n\
             const flat = __rt.unwindow({{ $b: rows, $o: 0 }}, 2);\n\
             put_u8x4(flat, 10, 20, 30, 40);\n\
             if (rows[0][0] !== 10 || rows[1][1] !== 40) throw new Error('proxy fallback');\n\
             // 5. Freed Uint8Array MUST fall back and abort fail-closed\n\
             const dead = __rt.alloc_zeroed(8, 1);\n\
             __rt.dealloc(dead, 8, 1);\n\
             let threw = false;\n\
             try {{ put_u8x4(dead, 1, 2, 3, 4); }} catch (e) {{ threw = /freed/.test(String(e)); }}\n\
             if (!threw) throw new Error('freed must abort');\n\
             // 6. Retyped alloc_zeroed Uint8Array MUST fall back (scalar aliases live bytes; non-scalar aborts)\n\
             const z = __rt.alloc_zeroed(64, 1);\n\
             const u32 = __rt.unscale_scalar(z, 4, () => 0, 'u32');\n\
             put_u8x4(z, 0x78, 0x56, 0x34, 0x12);\n\
             if (u32.$b[0] !== 0x12345678) throw new Error('retyped alias: ' + u32.$b[0].toString(16));\n\
             const zNonScalar = __rt.alloc_zeroed(16, 1);\n\
             const objBlk = __rt.unscale(zNonScalar, 4, () => ({{ x: 0 }}));\n\
             let retypeAborted = false;\n\
             try {{ put_u8x4(zNonScalar, 1, 2, 3, 4); }} catch (e) {{ retypeAborted = /scale/.test(String(e)); }}\n\
             if (!retypeAborted) throw new Error('non-scalar retyped must abort');\n\
             // 7. Out-of-bounds length aborts fail-closed\n\
             let oob = false;\n\
             try {{ copy_bytes_dyn({{ $b: srcTa, $o: 0 }}, {{ $b: new Uint8Array(2), $o: 0 }}, 4); }} catch (e) {{ oob = true; }}\n\
             if (!oob) throw new Error('oob must abort');\n\
             __rt.dealloc(dstTa, 64, 1);\n\
             __rt.dealloc(freshArr, 16, 1);\n\
             __rt.dealloc(u32, 64, 4);\n\
             __rt.dealloc(objBlk, 16, 4);\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }
}
