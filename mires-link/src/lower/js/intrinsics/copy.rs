//! Bulk memory copy, TypedArray inline copy, and local scalar byte-copy intrinsic lowerings.

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{CellId, Dominators, Func, OpKind, Proj, RBlockId, Root, ValueId};
use mires_jsast::jsast::{self, ArgOrElem, ArrowBody, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr;
use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue};
use mires_object::jir::types::{IntRepr, IntWidth, TypeId, TypeKind, TypeTable};
use mires_runtime::rt_helper::ShimHelper;

use super::super::i64_pair::FusedBeBytesRole;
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
        let src_val = self.args.get(source).copied();
        let dst_val = self.args.get(target).copied();
        let const_count = self.constant_copy_count(2);
        let count_is_zero = const_count == Some(0);
        let count_is_one = const_count == Some(1);
        if !volatile && count_is_zero && self.cx.opts.is_optimized() {
            let (dst, src) = (self.arg(target)?, self.arg(source)?);
            let mut stmts = Vec::new();
            if !jsast::is_droppable(&src) {
                stmts.push(jsast::expr_stmt(src));
            }
            if !jsast::is_droppable(&dst) {
                stmts.push(jsast::expr_stmt(dst));
            }
            return Ok(Outcome::Done(stmts));
        }
        let both_w2 = self.cx.ptr_world_of_val(dst_val).is_world2_linear()
            && self.cx.ptr_world_of_val(src_val).is_world2_linear();
        if both_w2 {
            let (dst, src, count) = (self.arg(target)?, self.arg(source)?, self.arg(2)?);
            return Ok(Outcome::Done(self.cx.ptr_copy_val(
                pointee,
                dst,
                src,
                dst_val,
                src_val,
                count,
                overlapping,
                count_is_one,
            )));
        }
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
        if !volatile && count_is_one && self.can_inline_copy_one(source, target, pointee) {
            return self.inline_copy_one(pointee, dst, src, dst_val, src_val, overlapping);
        }
        if !volatile && !count_is_one && self.can_inline_ta_copy(source, target, pointee) {
            return self.inline_ta_copy(source, target, pointee, dst, src, overlapping);
        }
        if !volatile && !count_is_one && self.can_inline_guarded_byte_copy(source, target, pointee)
        {
            return self.inline_guarded_byte_copy(source, target, pointee, dst, src, overlapping);
        }
        let count = self.arg(2)?;
        Ok(Outcome::Done(self.cx.ptr_copy_val(
            pointee,
            dst,
            src,
            dst_val,
            src_val,
            count,
            overlapping,
            count_is_one,
        )))
    }

    /// Resolves a compile-time constant `usize` copy count, peeling `Copy`/`Move` hops.
    fn constant_copy_count(&self, index: usize) -> Option<u64> {
        let mut cur = *self.args.get(index)?;
        for _ in 0..8 {
            let op = self.cx.def_of(cur)?;
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, .. }) => return u64::try_from(*bits).ok(),
                OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                _ => return None,
            }
        }
        None
    }

    /// Whether a non-volatile 1-element `copy` / `copy_nonoverlapping` on `pointee` can lower
    /// directly to a typed element read + write using per-component pointer-world and byte-view
    /// soundness facts (avoiding `__rt.copy_nonoverlapping` / `_copy_slow` even when unrelated
    /// parts of the program use raw allocations or byte views).
    fn can_inline_copy_one(&self, source: usize, target: usize, pointee: TypeId) -> bool {
        if !self.cx.opts.is_optimized() {
            return false;
        }
        let table = self.cx.table;
        if table.is_zst(pointee)
            || self.cx.soa_layout(pointee).is_some()
            || !value::is_slot_pointee(table, pointee)
            || self.cx.flat_array_shape(pointee).is_some()
            || matches!(
                value::kind(table, table.peeled(pointee)),
                Some(TypeKind::Array { .. })
            )
        {
            return false;
        }
        let src_sum = self.cx.ptr_summary_of_val(self.args.get(source).copied());
        let dst_sum = self.cx.ptr_summary_of_val(self.args.get(target).copied());
        if src_sum.world.is_world2_linear()
            || dst_sum.world.is_world2_linear()
            || src_sum.world.needs_w2_guard()
            || dst_sum.world.needs_w2_guard()
            || src_sum.has_int_to_ptr
            || dst_sum.has_int_to_ptr
            || src_sum.byte_view.raw_byte_derefs()
            || dst_sum.byte_view.raw_byte_derefs()
            || !src_sum.byte_view.elide_scale_scalar()
            || !dst_sum.byte_view.elide_scale_scalar()
        {
            return false;
        }
        let (Ok(src_ty), Ok(dst_ty)) = (self.arg_ty(source), self.arg_ty(target)) else {
            return false;
        };
        table.pointer_form(src_ty) == Some(mires_object::jir::types::PointerForm::Slot)
            && table.pointer_form(dst_ty) == Some(mires_object::jir::types::PointerForm::Slot)
    }

    /// Whether a slot destination pointer is provably backed by a numeric index (`typeof $o ===
    /// "number"`), so direct `dst.$b[dst.$o] = val` can never hit `Object.prototype.__proto__`
    /// even when an unrelated `"__proto__"` string exists in `interns`.
    fn is_numeric_slot_dst(&self, dst: &Expr, dst_val: Option<ValueId>) -> bool {
        if let Some(slot) = super::unwrap_safe_slot(dst) {
            if matches!(
                slot.off,
                Expr::Num(_)
                    | Expr::Binary(BinOp::Add | BinOp::Sub | BinOp::BitOr | BinOp::UShr, _, _)
            ) {
                return true;
            }
        }
        let Some(mut cur) = dst_val else {
            return false;
        };
        for _ in 0..8 {
            let Some(def) = self.cx.def_of(cur) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(inner)
                | OpKind::Move(inner)
                | OpKind::Cast {
                    kind: CastKind::Subtype | CastKind::PtrToPtr | CastKind::PointerCoercion,
                    v: inner,
                    ..
                } => cur = *inner,
                OpKind::SliceView { .. }
                | OpKind::Binary {
                    op: BinaryOp::Offset,
                    ..
                } => return true,
                OpKind::Call { semantic, .. } => {
                    return matches!(
                        semantic,
                        mires_object::jir::semantic::CallSemantic::Standard(
                            mires_object::jir::semantic::StandardOperation::VecAsSlice
                                | mires_object::jir::semantic::StandardOperation::VecAsMutSlice
                                | mires_object::jir::semantic::StandardOperation::NativeVecAsSlice
                                | mires_object::jir::semantic::StandardOperation::NativeVecAsMutSlice
                        )
                    );
                }
                OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                    return matches!(
                        path.last(),
                        Some(Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. })
                    );
                }
                _ => return false,
            }
        }
        false
    }

    fn inline_copy_one(
        &mut self,
        pointee: TypeId,
        dst: Expr,
        src: Expr,
        dst_val: Option<ValueId>,
        src_val: Option<ValueId>,
        overlapping: bool,
    ) -> Res<Outcome> {
        let mut stmts = Vec::new();
        let src_elem = self.cx.deref_read_val(pointee, src, src_val);
        let value = if self.cx.table.needs_clone(pointee) {
            let (bind, tmp) = self.cx.temp(src_elem);
            stmts.push(bind);
            let policy = if self.cx.opts.profile == Some(mires_object::opts::Profile::ReleaseSize) {
                value::ClonePolicy::Size
            } else {
                value::ClonePolicy::Speed
            };
            self.cx.clone_value_with_policy(pointee, tmp, policy)
        } else if overlapping || !jsast::is_droppable(&dst) {
            let (bind, tmp) = self.cx.temp(src_elem);
            stmts.push(bind);
            tmp
        } else {
            src_elem
        };
        if !self.cx.table.is_indirect(pointee)
            && self.cx.interns.contains_str("__proto__")
            && !self.is_numeric_slot_dst(&dst, dst_val)
        {
            let (db, doff) = if let Some(slot) = super::unwrap_safe_slot(&dst) {
                (slot.buf, slot.off)
            } else if matches!(dst, Expr::Ident(_)) {
                (ptr::slot_buf(dst.clone()), ptr::slot_off(dst))
            } else {
                let (bind_d, d_id) = self.cx.temp(dst);
                stmts.push(bind_d);
                (ptr::slot_buf(d_id.clone()), ptr::slot_off(d_id))
            };
            stmts.push(jsast::expr_stmt(shim_call(
                ShimHelper::Put,
                vec![db, doff, value],
            )));
            return Ok(Outcome::Done(stmts));
        }
        stmts.extend(self.cx.deref_write_val(pointee, dst, dst_val, value)?);
        Ok(Outcome::Done(stmts))
    }

    /// Whether a non-volatile `copy` / `copy_nonoverlapping` on numeric scalar `pointee`
    /// can emit an inline Tier-A same-type `TypedArray` fast path (avoiding `{ buf, off }` slot
    /// allocations and `$rt_copy` / `$rt_copy_nonoverlapping` dispatch on small copies).
    fn can_inline_ta_copy(&self, source: usize, target: usize, pointee: TypeId) -> bool {
        let src_w = self.cx.ptr_world_of_val(self.args.get(source).copied());
        let dst_w = self.cx.ptr_world_of_val(self.args.get(target).copied());
        if src_w.is_world2_linear()
            || dst_w.is_world2_linear()
            || src_w.needs_w2_guard()
            || dst_w.needs_w2_guard()
        {
            return false;
        }
        let table = self.cx.table;
        let heap = self.cx.heap();
        if !(heap.has_typed_heap()
            && !self.cx.byte_views.raw_byte_derefs()
            && self.cx.byte_views.elide_scale_scalar())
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
        if !(table.pointer_form(src_ty) == Some(mires_object::jir::types::PointerForm::Slot)
            && table.pointer_form(dst_ty) == Some(mires_object::jir::types::PointerForm::Slot))
        {
            return false;
        }
        if self.cx.opts.profile == Some(mires_object::opts::Profile::ReleaseSize)
            && self.constant_u32(2) != Some(0)
            && !self.can_elide_ta_copy_fallback(source, target, pointee)
        {
            return false;
        }
        true
    }

    /// Strict fail-closed check: returns `true` iff both endpoints are provably plain unscaled
    /// numeric scalar slots of exact `pointee` under unregistered Tier-A typed heap (no `_blk`
    /// registration, no raw allocator, no raw byte derefs, and no scalar byte-view proxies), so
    /// `inline_ta_copy_nonoverlapping` can omit the `__rt.copy_nonoverlapping` fallback entirely.
    fn can_elide_ta_copy_fallback(&self, source: usize, target: usize, pointee: TypeId) -> bool {
        let heap = self.cx.heap();
        if !(heap.has_typed_heap()
            && !heap.is_blk_registered_typed_heap()
            && !heap.raw_alloc_reachable
            && !self.cx.byte_views.raw_byte_derefs()
            && self.cx.byte_views.elide_scale_scalar())
        {
            return false;
        }
        let Some(count_val) = self.args.get(2).copied() else {
            return false;
        };
        let dst_ok = self
            .args
            .get(target)
            .copied()
            .is_some_and(|v| is_plain_unscaled_slot_val(self.cx, v, count_val, pointee, true));
        let src_ok = self
            .args
            .get(source)
            .copied()
            .is_some_and(|v| is_plain_unscaled_slot_val(self.cx, v, count_val, pointee, true));
        dst_ok && src_ok
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches fresh-array store fusion, fallback-elided Tier-A fast paths, and guarded TypedArray/byte-array fallbacks"
    )]
    fn inline_ta_copy(
        &mut self,
        source: usize,
        target: usize,
        pointee: TypeId,
        dst: Expr,
        src: Expr,
        overlapping: bool,
    ) -> Res<Outcome> {
        let const_count = self.constant_u32(2);
        if const_count == Some(0) {
            return Ok(Outcome::Done(Vec::new()));
        }
        let count = self.arg(2)?;
        let count_val = self.args.get(2).copied();
        let dst_exact_plain = self
            .args
            .get(target)
            .copied()
            .zip(count_val)
            .is_some_and(|(v, c)| is_plain_unscaled_slot_val(self.cx, v, c, pointee, true));
        let src_exact_plain = self
            .args
            .get(source)
            .copied()
            .zip(count_val)
            .is_some_and(|(v, c)| is_plain_unscaled_slot_val(self.cx, v, c, pointee, true));
        let dst_is_plain = dst_exact_plain
            || self
                .args
                .get(target)
                .copied()
                .zip(count_val)
                .is_some_and(|(v, c)| is_plain_unscaled_slot_val(self.cx, v, c, pointee, false));
        let src_is_plain = src_exact_plain
            || self
                .args
                .get(source)
                .copied()
                .zip(count_val)
                .is_some_and(|(v, c)| is_plain_unscaled_slot_val(self.cx, v, c, pointee, false));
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
        let elide_fallback_env = heap.has_typed_heap()
            && !needs_blk_check
            && !self.cx.byte_views.raw_byte_derefs()
            && self.cx.byte_views.elide_scale_scalar();
        let is_byte_scalar = value::size_of(self.cx.table, pointee) == Some(1);

        let fresh_elems = if !overlapping {
            if let Some(c) = const_count.filter(|&c| c <= 8) {
                let signed_byte = matches!(
                    value::kind(self.cx.table, self.cx.table.peeled(pointee)),
                    Some(TypeKind::Integer {
                        signed: true,
                        width: IntWidth::W8,
                    })
                );
                let byte_signed = is_byte_scalar.then_some(signed_byte);
                extract_fresh_array_literal(&src, c, byte_signed)
                    .or_else(|| {
                        self.take_prelude_fresh_array_elems(&src, &dst_fallback, &n, c, byte_signed)
                    })
                    .or_else(|| {
                        is_byte_scalar
                            .then(|| {
                                self.args.get(source).and_then(|&sv| {
                                    extract_ssa_fresh_array_elems(
                                        self.cx,
                                        self.args,
                                        sv,
                                        &src,
                                        c,
                                        signed_byte,
                                        &mut body,
                                    )
                                })
                            })
                            .flatten()
                    })
            } else {
                None
            }
        } else {
            None
        };
        if let Some(elems) = fresh_elems {
            let elems = capture_nondroppable_elems(self.cx, elems, &mut body);
            if elide_fallback_env && dst_exact_plain && src_exact_plain && dst_scale_guard.is_none()
            {
                body.extend(build_direct_array_stores(self.cx, &db, &doff, &elems));
                return Ok(Outcome::Done(body));
            }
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

        let build_unrolled = |cx: &mut JsCx<'_>, c: u32| -> Vec<Stmt> {
            if !overlapping {
                return (0..c)
                    .map(|k| {
                        jsast::assign_stmt(
                            jsast::AssignTarget::index(db.clone(), add_const_offset(&doff, k)),
                            jsast::index(sb.clone(), add_const_offset(&soff, k)),
                        )
                    })
                    .collect();
            }
            // Overlapping small copy (`slice::copy_within` etc.): read every source element into
            // temps before writing any destination slot so arbitrary forward/backward overlap and
            // aliased `ArrayBuffer` views produce exact `memmove` semantics.
            let mut stmts = Vec::with_capacity((c as usize) * 2);
            let mut temps = Vec::with_capacity(c as usize);
            for k in 0..c {
                let (bind, val) = cx.temp(jsast::index(sb.clone(), add_const_offset(&soff, k)));
                stmts.push(bind);
                temps.push(val);
            }
            for (k, val) in temps.into_iter().enumerate() {
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(db.clone(), add_const_offset(&doff, k as u32)),
                    val,
                ));
            }
            stmts
        };

        let build_loop = |cx: &mut JsCx<'_>| -> Vec<Stmt> {
            build_copy_loop(cx, &db, &doff, &sb, &soff, &n, overlapping)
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

        let elide_fallback = elide_fallback_env
            && dst_exact_plain
            && src_exact_plain
            && dst_scale_guard.is_none()
            && src_scale_guard.is_none();

        let fallback_helper = if overlapping {
            ShimHelper::Copy
        } else {
            ShimHelper::CopyNonoverlapping
        };
        if elide_fallback {
            let is_size = self.cx.opts.profile == Some(mires_object::opts::Profile::ReleaseSize);
            emit_elided_ta_copy(
                self.cx,
                const_count,
                is_size,
                &db,
                &sb,
                &n,
                build_unrolled,
                build_loop,
                build_bulk_set,
                &mut body,
            );
        } else {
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
                Some(c) if c <= 4 => build_unrolled(self.cx, c),
                Some(c) if c <= 32 => build_loop(self.cx),
                Some(_) => vec![build_bulk_set()],
                None => vec![jsast::if_else(
                    jsast::binary(BinOp::Le, n.clone(), jsast::num(32)),
                    build_loop(self.cx),
                    vec![build_bulk_set()],
                )],
            };
            let fallback_branch = vec![jsast::expr_stmt(shim_call(
                fallback_helper,
                vec![dst_fallback, src_fallback, n.clone()],
            ))];
            let else_branch = if is_byte_scalar {
                let plain_cond = build_plain_byte_array_copy_cond(
                    &db,
                    &sb,
                    dst_scale_guard,
                    src_scale_guard,
                    blk_guards.as_ref(),
                );
                let plain_branch = match const_count {
                    Some(c) if c <= 4 => build_unrolled(self.cx, c),
                    _ => build_loop(self.cx),
                };
                vec![jsast::if_else(plain_cond, plain_branch, fallback_branch)]
            } else {
                fallback_branch
            };
            body.push(jsast::if_else(fast_cond, fast_branch, else_branch));
        }

        if const_count.is_some() {
            Ok(Outcome::Done(body))
        } else {
            Ok(Outcome::Done(vec![jsast::if_(
                jsast::binary(BinOp::Gt, n, jsast::num(0)),
                body,
            )]))
        }
    }

    /// Whether a 1-byte (`u8`/`i8`) `copy` / `copy_nonoverlapping` that could not use the
    /// proxy-free Tier-A fast path can emit a fail-closed runtime-guarded inline byte-buffer copy.
    fn can_inline_guarded_byte_copy(&self, source: usize, target: usize, pointee: TypeId) -> bool {
        let src_w = self.cx.ptr_world_of_val(self.args.get(source).copied());
        let dst_w = self.cx.ptr_world_of_val(self.args.get(target).copied());
        if src_w.is_world2_linear()
            || dst_w.is_world2_linear()
            || src_w.needs_w2_guard()
            || dst_w.needs_w2_guard()
        {
            return false;
        }
        let table = self.cx.table;
        if !self.cx.opts.is_optimized() {
            return false;
        }
        if self.cx.opts.profile == Some(mires_object::opts::Profile::ReleaseSize)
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
        table.pointer_form(src_ty) == Some(mires_object::jir::types::PointerForm::Slot)
            && table.pointer_form(dst_ty) == Some(mires_object::jir::types::PointerForm::Slot)
    }

    fn inline_guarded_byte_copy(
        &mut self,
        source: usize,
        target: usize,
        pointee: TypeId,
        dst: Expr,
        src: Expr,
        overlapping: bool,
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
        let (dst_unwrapped, dst_wrapper) = self.unwrap_dst_slice_wrapper(
            dst,
            target,
            &src,
            &n,
            DstSliceUnwrapCfg {
                const_count,
                signed,
                needs_blk_check,
            },
        );
        let dst_input = if dst_wrapper.is_none() {
            self.unwrap_byte_offset_input(dst_unwrapped, target, &[&src, &n])
        } else {
            dst_unwrapped
        };
        let mut dst_ep = build_guarded_byte_endpoint(
            self.cx,
            dst_input,
            &n,
            const_count,
            ta_ctor,
            true,
            needs_blk_check,
            dst_wrapper.is_some(),
            &mut body,
        );
        if let Some(wrapper) = dst_wrapper {
            dst_ep.fallback = wrapper.rewrap(dst_ep.fallback);
        }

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

        let fresh_elems = if !overlapping {
            if let Some(c) = const_count.filter(|&c| c <= 8) {
                extract_fresh_array_literal(&src, c, Some(signed))
                    .or_else(|| {
                        self.take_prelude_fresh_array_elems(
                            &src,
                            &dst_ep.fallback,
                            &n,
                            c,
                            Some(signed),
                        )
                    })
                    .or_else(|| {
                        self.args.get(source).and_then(|&sv| {
                            extract_ssa_fresh_array_elems(
                                self.cx, self.args, sv, &src, c, signed, &mut body,
                            )
                        })
                    })
            } else {
                None
            }
        } else {
            None
        };
        if let Some(elems) = fresh_elems {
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

        let (sb, soff, src_fallback, src_guard) = self.lower_guarded_byte_src(
            source,
            src,
            &dst_ep.fallback,
            &n,
            const_count,
            signed,
            ta_ctor,
            needs_blk_check,
            &mut body,
        );

        let mut fast_cond = match src_guard {
            Some(sg) => jsast::binary(BinOp::And, dst_ep.guard, sg),
            None => dst_ep.guard,
        };
        if self.cx.byte_views.raw_byte_derefs() {
            fast_cond = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(jsast::id("__rt"), "_opaque_bytes"),
                    jsast::null(),
                ),
                fast_cond,
            );
        }

        let db = dst_ep.buf;
        let doff = dst_ep.off;
        let mut fast_branch = Vec::new();
        if let Some(stmt) = clear_fresh_stmt(&dst_ep.blk_id) {
            fast_branch.push(stmt);
        }
        let build_unrolled = |cx: &mut JsCx<'_>, c: u32| -> Vec<Stmt> {
            if !overlapping {
                return (0..c)
                    .map(|k| {
                        jsast::assign_stmt(
                            jsast::AssignTarget::index(db.clone(), add_const_off(&doff, k)),
                            jsast::index(sb.clone(), add_const_off(&soff, k)),
                        )
                    })
                    .collect();
            }
            let mut stmts = Vec::with_capacity((c as usize) * 2);
            let mut temps = Vec::with_capacity(c as usize);
            for k in 0..c {
                let (bind, val) = cx.temp(jsast::index(sb.clone(), add_const_off(&soff, k)));
                stmts.push(bind);
                temps.push(val);
            }
            for (k, val) in temps.into_iter().enumerate() {
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(db.clone(), add_const_off(&doff, k as u32)),
                    val,
                ));
            }
            stmts
        };
        let build_loop = |cx: &mut JsCx<'_>| -> Vec<Stmt> {
            build_copy_loop(cx, &db, &doff, &sb, &soff, &n, overlapping)
        };
        let build_bulk_set = || -> Stmt { emit_typed_array_bulk_set(&db, &doff, &sb, &soff, &n) };
        let both_views = jsast::binary(
            BinOp::And,
            jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![db.clone()]),
            jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![sb.clone()]),
        );

        match const_count {
            Some(c) if c <= 8 => fast_branch.extend(build_unrolled(self.cx, c)),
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

        let fallback_helper = if overlapping {
            ShimHelper::Copy
        } else {
            ShimHelper::CopyNonoverlapping
        };
        let fallback_branch = vec![jsast::expr_stmt(shim_call(
            fallback_helper,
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

    #[expect(
        clippy::too_many_arguments,
        reason = "src endpoint helper threading copy count, TA ctor, signedness, and blk check flags"
    )]
    fn lower_guarded_byte_src(
        &mut self,
        source: usize,
        src: Expr,
        dst_fallback: &Expr,
        n: &Expr,
        const_count: Option<u32>,
        signed: bool,
        ta_ctor: &str,
        needs_blk_check: bool,
        body: &mut Vec<Stmt>,
    ) -> (Expr, Expr, Expr, Option<Expr>) {
        let ssa_fresh_src = const_count.is_some_and(|c| {
            self.args
                .get(source)
                .is_some_and(|&v| is_fresh_local_byte_array_val(self.cx, v, c, signed))
        });
        if ssa_fresh_src {
            if let Some(slot) = super::unwrap_safe_slot(&src).filter(|s| is_zero_expr(&s.off)) {
                let sb_raw = slot.buf;
                let sb = if matches!(sb_raw, Expr::Ident(_)) {
                    sb_raw
                } else {
                    let (bind, id) = self.cx.temp(sb_raw);
                    body.push(bind);
                    id
                };
                let fb = ptr::slot(sb.clone(), jsast::num(0));
                return (sb, jsast::num(0), fb, None);
            }
            if matches!(&src, Expr::Ident(_)) {
                let (bind, sb) = self.cx.temp(ptr::slot_buf(src));
                body.push(bind);
                let fb = ptr::slot(sb.clone(), jsast::num(0));
                return (sb, jsast::num(0), fb, None);
            }
        }
        let src_input =
            self.unwrap_byte_offset_input(GuardedByteInput::Slot(src), source, &[dst_fallback, n]);
        let src_ep = build_guarded_byte_endpoint(
            self.cx,
            src_input,
            n,
            const_count,
            ta_ctor,
            false,
            needs_blk_check,
            false,
            body,
        );
        (src_ep.buf, src_ep.off, src_ep.fallback, Some(src_ep.guard))
    }

    fn take_prelude_fresh_array_elems(
        &mut self,
        src: &Expr,
        dst_expr: &Expr,
        n_expr: &Expr,
        expected_len: u32,
        expected_byte_signed: Option<bool>,
    ) -> Option<Vec<Expr>> {
        let super::super::ptr::SlotParts {
            buf: Expr::Ident(buf_name),
            off,
        } = super::unwrap_safe_slot(src)?
        else {
            return None;
        };
        if !is_zero_expr(&off)
            || expr_mentions_ident(dst_expr, &buf_name)
            || expr_mentions_ident(n_expr, &buf_name)
        {
            return None;
        }
        let idx = find_unique_prelude_temp(&self.prelude, &buf_name)?;
        let rhs = match_prelude_temp_assign(&self.prelude[idx], &buf_name)?.clone();
        let has_trailing = idx + 1 < self.prelude.len();
        if let Some(items) = match_fresh_array_or_byte_ta_items(&rhs, expected_byte_signed) {
            if items.len() != expected_len as usize {
                return None;
            }
            let mut raw_elems = Vec::with_capacity(items.len());
            for item in items {
                let ArgOrElem::Value(expr) = item else {
                    return None;
                };
                raw_elems.push(expr.clone());
            }
            let mut replacement = Vec::new();
            let captured = raw_elems
                .into_iter()
                .map(|e| {
                    if is_ta_copy_atom(&e) || (!has_trailing && jsast::is_droppable(&e)) {
                        e
                    } else {
                        let (bind, id) = self.cx.temp(e);
                        replacement.push(bind);
                        id
                    }
                })
                .collect();
            self.prelude.splice(idx..=idx, replacement);
            return Some(captured);
        }
        // Also peel single-arg pure byte-unpacking arrow IIFEs `(a => [a & 255, ...])(arg)` emitted
        // by `unsize.rs::int_to_array` for scalar-int -> `[u8; N]` / `[i8; N]` transmutes.
        let Expr::Call(callee, call_args) = &rhs else {
            return None;
        };
        let Expr::Arrow(params, ArrowBody::Expr(arrow_body)) = callee.as_ref() else {
            return None;
        };
        let ([param], [ArgOrElem::Value(arg)]) = (params.as_slice(), call_args.as_slice()) else {
            return None;
        };
        let items = match_fresh_array_or_byte_ta_items(arrow_body, expected_byte_signed)?;
        if items.len() != expected_len as usize {
            return None;
        }
        let mut raw_elems = Vec::with_capacity(items.len());
        for item in items {
            let ArgOrElem::Value(expr) = item else {
                return None;
            };
            if !is_mem_free_pure(expr) {
                return None;
            }
            raw_elems.push(expr.clone());
        }
        let mut replacement = Vec::new();
        let arg_expr = if matches!(arg, Expr::Num(_) | Expr::Bool(_))
            || matches!(arg, Expr::Ident(id) if !prelude_writes_ident(&self.prelude[idx + 1..], id))
        {
            arg.clone()
        } else {
            let (bind, id) = self.cx.temp(arg.clone());
            replacement.push(bind);
            id
        };
        let elems = raw_elems
            .into_iter()
            .map(|e| subst_pure_ident(e, param, &arg_expr))
            .collect();
        self.prelude.splice(idx..=idx, replacement);
        Some(elems)
    }

    fn unwrap_dst_slice_wrapper(
        &mut self,
        dst: Expr,
        target: usize,
        src: &Expr,
        n: &Expr,
        cfg: DstSliceUnwrapCfg,
    ) -> (GuardedByteInput, Option<DstSliceWrapper>) {
        let DstSliceUnwrapCfg {
            const_count,
            signed,
            needs_blk_check,
        } = cfg;
        // Soundness: when `const_count` is `None`, the outer `if (n > 0)` skips both fast and
        // fallback branches on `n === 0`. Only bypass `slice_from_parts(p, len, tag)` when either
        // `const_count > 0` (body always executes, so invalid `p` enters fallback) or
        // `byte_slice_ref` is absent and `len == n` (so `n === 0` implies `len === 0`, where
        // `slice_from_parts(p, 0, tag)` never throws or mutates block state).
        let len_safe = |w: &DstSliceWrapper| {
            const_count.is_some_and(|c| c > 0)
                || (w.byte_slice_ref_signed.is_none()
                    && w.len == *n
                    && w.pod_field_byte_len.as_ref().is_none_or(|l| l == n))
        };
        let target_is_byte_offset = self
            .args
            .get(target)
            .is_some_and(|&v| ssa_is_one_byte_offset(self.cx, v));
        if let Some((inner_p, wrapper)) = match_slice_wrapper_expr(&dst, signed, needs_blk_check) {
            if len_safe(&wrapper)
                && jsast::is_droppable(&wrapper.len)
                && wrapper
                    .pod_field_byte_len
                    .as_ref()
                    .is_none_or(jsast::is_droppable)
            {
                let input = if target_is_byte_offset {
                    if let Some((base, delta, keep_scale)) = match_one_byte_ptr_add_expr(&inner_p) {
                        GuardedByteInput::ByteOffset(DeferredByteOffset {
                            base,
                            delta,
                            keep_scale,
                        })
                    } else {
                        GuardedByteInput::Slot(inner_p)
                    }
                } else {
                    GuardedByteInput::Slot(inner_p)
                };
                return (input, Some(wrapper));
            }
            return (GuardedByteInput::Slot(dst), None);
        }
        let Expr::Ident(ref t_name) = dst else {
            return (GuardedByteInput::Slot(dst), None);
        };
        let Some(idx) = find_unique_prelude_temp(&self.prelude, t_name) else {
            return (GuardedByteInput::Slot(dst), None);
        };
        if expr_mentions_ident(src, t_name) || expr_mentions_ident(n, t_name) {
            return (GuardedByteInput::Slot(dst), None);
        }
        let Some(rhs) = match_prelude_temp_assign(&self.prelude[idx], t_name) else {
            return (GuardedByteInput::Slot(dst), None);
        };
        let Some((inner_p, mut wrapper)) = match_slice_wrapper_expr(rhs, signed, needs_blk_check)
        else {
            return (GuardedByteInput::Slot(dst), None);
        };
        if !len_safe(&wrapper) {
            return (GuardedByteInput::Slot(dst), None);
        }
        let has_trailing = idx + 1 < self.prelude.len();
        let mut replacement = Vec::new();
        let input = if target_is_byte_offset && match_one_byte_ptr_add_expr(&inner_p).is_some() {
            let (base_raw, delta_raw, keep_scale) =
                match_one_byte_ptr_add_expr(&inner_p).expect("checked above");
            let base = if matches!(&base_raw, Expr::Ident(_)) {
                base_raw
            } else {
                let (bind, id) = self.cx.temp(base_raw);
                replacement.push(bind);
                id
            };
            let delta =
                if is_ta_copy_atom(&delta_raw) && (!has_trailing || is_mem_free_pure(&delta_raw)) {
                    delta_raw
                } else {
                    let (bind, id) = self.cx.temp(delta_raw);
                    replacement.push(bind);
                    id
                };
            GuardedByteInput::ByteOffset(DeferredByteOffset {
                base,
                delta,
                keep_scale,
            })
        } else {
            let p_expr = if matches!(&inner_p, Expr::Ident(_))
                || (!has_trailing
                    && super::unwrap_safe_slot(&inner_p).is_some_and(|s| {
                        matches!(s.buf, Expr::Ident(_)) && is_ta_copy_atom(&s.off)
                    })) {
                inner_p
            } else {
                let (bind, id) = self.cx.temp(inner_p);
                replacement.push(bind);
                id
            };
            GuardedByteInput::Slot(p_expr)
        };
        if !is_ta_copy_atom(&wrapper.len)
            && (!jsast::is_droppable(&wrapper.len)
                || (has_trailing && !is_mem_free_pure(&wrapper.len)))
        {
            let (bind, id) = self.cx.temp(wrapper.len);
            replacement.push(bind);
            wrapper.len = id;
        }
        if let Some(pfb_len) = wrapper.pod_field_byte_len.take() {
            let pfb_len = if !is_ta_copy_atom(&pfb_len)
                && (!jsast::is_droppable(&pfb_len) || (has_trailing && !is_mem_free_pure(&pfb_len)))
            {
                let (bind, id) = self.cx.temp(pfb_len);
                replacement.push(bind);
                id
            } else {
                pfb_len
            };
            wrapper.pod_field_byte_len = Some(pfb_len);
        }
        self.prelude.splice(idx..=idx, replacement);
        (input, Some(wrapper))
    }

    /// When SSA proves `arg_idx` originates from a 1-byte `BinaryOp::Offset` (`ptr.add(delta)`),
    /// unwraps the eagerly lowered `{ $b: p.$b, $o: p.$o + d [, $s: p.$s] }` wrapper (inline or
    /// unique prelude temp) so `build_guarded_byte_endpoint` validates `p` directly and only
    /// allocates the offset object in the cold fallback branch.
    fn unwrap_byte_offset_input(
        &mut self,
        input: GuardedByteInput,
        arg_idx: usize,
        others: &[&Expr],
    ) -> GuardedByteInput {
        let GuardedByteInput::Slot(expr) = input else {
            return input;
        };
        if !self
            .args
            .get(arg_idx)
            .is_some_and(|&v| ssa_is_one_byte_offset(self.cx, v))
        {
            return GuardedByteInput::Slot(expr);
        }
        if let Some((base, delta, keep_scale)) = match_one_byte_ptr_add_expr(&expr) {
            return GuardedByteInput::ByteOffset(DeferredByteOffset {
                base,
                delta,
                keep_scale,
            });
        }
        let Expr::Ident(ref t_name) = expr else {
            return GuardedByteInput::Slot(expr);
        };
        let Some(idx) = find_unique_prelude_temp(&self.prelude, t_name) else {
            return GuardedByteInput::Slot(expr);
        };
        if others.iter().any(|e| expr_mentions_ident(e, t_name)) {
            return GuardedByteInput::Slot(expr);
        }
        let Some(rhs) = match_prelude_temp_assign(&self.prelude[idx], t_name) else {
            return GuardedByteInput::Slot(expr);
        };
        let Some((base_raw, delta_raw, keep_scale)) = match_one_byte_ptr_add_expr(rhs) else {
            return GuardedByteInput::Slot(expr);
        };
        let has_trailing = idx + 1 < self.prelude.len();
        let mut replacement = Vec::new();
        let base = if matches!(&base_raw, Expr::Ident(_)) {
            base_raw
        } else {
            let (bind, id) = self.cx.temp(base_raw);
            replacement.push(bind);
            id
        };
        let delta =
            if is_ta_copy_atom(&delta_raw) && (!has_trailing || is_mem_free_pure(&delta_raw)) {
                delta_raw
            } else {
                let (bind, id) = self.cx.temp(delta_raw);
                replacement.push(bind);
                id
            };
        self.prelude.splice(idx..=idx, replacement);
        GuardedByteInput::ByteOffset(DeferredByteOffset {
            base,
            delta,
            keep_scale,
        })
    }
}

struct DstSliceUnwrapCfg {
    const_count: Option<u32>,
    signed: bool,
    needs_blk_check: bool,
}

struct DeferredByteOffset {
    base: Expr,
    delta: Expr,
    keep_scale: bool,
}

impl DeferredByteOffset {
    fn materialize(&self) -> Expr {
        let mut fields = vec![
            (ptr::BUF, jsast::member(self.base.clone(), ptr::BUF)),
            (
                ptr::OFF,
                jsast::binary(
                    BinOp::Add,
                    jsast::member(self.base.clone(), ptr::OFF),
                    self.delta.clone(),
                ),
            ),
        ];
        if self.keep_scale {
            fields.push((ptr::SCALE, jsast::member(self.base.clone(), ptr::SCALE)));
        }
        let obj = jsast::object_of(fields);
        if matches!(self.delta, Expr::Num(n) if n != 0.0) {
            obj
        } else {
            jsast::cond(
                jsast::binary(BinOp::StrictEq, self.delta.clone(), jsast::num(0)),
                self.base.clone(),
                obj,
            )
        }
    }
}

enum GuardedByteInput {
    Slot(Expr),
    ByteOffset(DeferredByteOffset),
}

fn ssa_is_one_byte_offset(cx: &JsCx<'_>, mut val: ValueId) -> bool {
    let table = cx.table;
    for _ in 0..8 {
        let Some(op) = cx.def_of(val) else {
            return false;
        };
        let cur_ty = cx.func.values[val].ty;
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) => val = *u,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                v,
                ..
            } => val = *v,
            OpKind::Aggregate { ty, fields, .. }
                if table
                    .get(*ty)
                    .and_then(|d| d.js.transparent)
                    .is_some_and(|tf| {
                        fields.get(tf.field as usize).is_some()
                            && table.peeled(*ty)
                                == table.peeled(cx.func.values[fields[tf.field as usize]].ty)
                    }) =>
            {
                let fi = table.get(*ty).and_then(|d| d.js.transparent).unwrap().field as usize;
                val = fields[fi];
            }
            OpKind::Aggregate { ty, fields, .. }
                if fields.len() == 1
                    && table.peeled(*ty) == table.peeled(cx.func.values[fields[0]].ty) =>
            {
                val = fields[0];
            }
            OpKind::Field { base, field, .. }
                if (*field == 0
                    || table
                        .get(cx.func.values[*base].ty)
                        .and_then(|d| d.js.transparent)
                        .is_some_and(|tf| tf.field == *field))
                    && table.peeled(cur_ty) == table.peeled(cx.func.values[*base].ty) =>
            {
                val = *base;
            }
            OpKind::SliceView { ptr, .. } => val = *ptr,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } => {
                let ptr_ty = table.peeled(cx.func.values[*l].ty);
                let r_ty = cx.func.values[*r].ty;
                return value::pointee_of(table, ptr_ty).and_then(|pt| value::size_of(table, pt))
                    == Some(1)
                    && !table.is_indirect(r_ty)
                    && table.int_info(r_ty).is_some_and(|(_, bits)| bits <= 32);
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(cx.interns.str(*name), Some("offset" | "arith_offset"))
                    && args.len() >= 2 =>
            {
                let ptr_ty = table.peeled(cx.func.values[args[0]].ty);
                let r_ty = cx.func.values[args[1]].ty;
                return value::pointee_of(table, ptr_ty).and_then(|pt| value::size_of(table, pt))
                    == Some(1)
                    && !table.is_indirect(r_ty)
                    && table.int_info(r_ty).is_some_and(|(_, bits)| bits <= 32);
            }
            _ => return false,
        }
    }
    false
}

fn is_pure_offset_base(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) => true,
        Expr::Member(obj, _) => is_pure_offset_base(obj),
        _ => false,
    }
}

fn match_one_byte_ptr_add_obj<'a>(
    fields: &'a [(String, Expr)],
    expected_base: Option<&Expr>,
    expected_delta: Option<&Expr>,
) -> Option<(&'a Expr, &'a Expr, bool)> {
    let keep_scale = match fields.len() {
        2 => false,
        3 => true,
        _ => return None,
    };
    let buf = fields.iter().find(|(k, _)| k == ptr::BUF).map(|(_, v)| v)?;
    let off = fields.iter().find(|(k, _)| k == ptr::OFF).map(|(_, v)| v)?;
    let Expr::Member(base, b_prop) = buf else {
        return None;
    };
    if b_prop != ptr::BUF || !is_pure_offset_base(base) {
        return None;
    }
    if let Some(exp) = expected_base {
        if base.as_ref() != exp {
            return None;
        }
    }
    let Expr::Binary(BinOp::Add, off_lhs, delta) = off else {
        return None;
    };
    if !matches!(off_lhs.as_ref(), Expr::Member(o_base, o_prop) if o_prop == ptr::OFF && o_base == base)
    {
        return None;
    }
    if let Some(exp_d) = expected_delta {
        if delta.as_ref() != exp_d {
            return None;
        }
    } else if !matches!(delta.as_ref(), Expr::Num(n) if n.is_finite() && *n != 0.0) {
        return None;
    }
    if keep_scale {
        let scale = fields
            .iter()
            .find(|(k, _)| k == ptr::SCALE)
            .map(|(_, v)| v)?;
        if !matches!(scale, Expr::Member(s_base, s_prop) if s_prop == ptr::SCALE && s_base == base)
        {
            return None;
        }
    }
    Some((base.as_ref(), delta.as_ref(), keep_scale))
}

fn match_one_byte_ptr_add_expr(expr: &Expr) -> Option<(Expr, Expr, bool)> {
    match expr {
        Expr::Cond(cond, then_expr, else_expr) => {
            let Expr::Binary(BinOp::StrictEq, delta_cond, zero) = cond.as_ref() else {
                return None;
            };
            if !is_zero_expr(zero)
                || !is_pure_offset_base(then_expr)
                || !is_mem_free_pure(delta_cond)
            {
                return None;
            }
            let Expr::Object(fields) = else_expr.as_ref() else {
                return None;
            };
            let (base, delta, keep_scale) =
                match_one_byte_ptr_add_obj(fields, Some(then_expr), Some(delta_cond))?;
            Some((base.clone(), delta.clone(), keep_scale))
        }
        Expr::Object(fields) => {
            let (base, delta, keep_scale) = match_one_byte_ptr_add_obj(fields, None, None)?;
            Some((base.clone(), delta.clone(), keep_scale))
        }
        _ => None,
    }
}

enum SliceCallKind {
    Sfp,
    SliceFromParts { byte_tag: Option<i32> },
}

struct DstSliceWrapper {
    kind: SliceCallKind,
    len: Expr,
    pod_field_byte_len: Option<Expr>,
    byte_slice_ref_signed: Option<bool>,
}

impl DstSliceWrapper {
    fn rewrap(self, p: Expr) -> Expr {
        let p = match self.pod_field_byte_len {
            Some(pfb_len) => shim_call(ShimHelper::PodFieldByte, vec![p, pfb_len]),
            None => p,
        };
        let slice = match self.kind {
            SliceCallKind::Sfp => shim_call(ShimHelper::Sfp, vec![p, self.len]),
            SliceCallKind::SliceFromParts { byte_tag } => {
                let mut args = vec![p, self.len];
                if let Some(tag) = byte_tag {
                    args.push(jsast::num(f64::from(tag)));
                }
                shim_call(ShimHelper::SliceFromParts, args)
            }
        };
        match self.byte_slice_ref_signed {
            None => slice,
            Some(false) => shim_call(ShimHelper::ByteSliceRef, vec![slice]),
            Some(true) => shim_call(ShimHelper::ByteSliceRef, vec![slice, Expr::Bool(true)]),
        }
    }
}

fn exact_small_int(expr: &Expr) -> Option<i32> {
    match expr {
        Expr::Num(n) if n.is_finite() && n.fract() == 0.0 && *n >= -1.0 && *n <= 1.0 => {
            Some(*n as i32)
        }
        Expr::Unary(UnOp::Neg, inner) => match inner.as_ref() {
            Expr::Num(n) if *n == 1.0 => Some(-1),
            _ => None,
        },
        _ => None,
    }
}

fn match_slice_wrapper_expr(
    expr: &Expr,
    signed: bool,
    needs_blk_check: bool,
) -> Option<(Expr, DstSliceWrapper)> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    let expected_tag = if signed { -1 } else { 1 };
    let (inner_call, byte_slice_ref_signed) = if super::super::match_shim_member(callee)
        == Some(ShimHelper::ByteSliceRef)
    {
        if !needs_blk_check {
            return None;
        }
        match args.as_slice() {
            [ArgOrElem::Value(inner)] if !signed => (inner, Some(false)),
            [ArgOrElem::Value(inner), ArgOrElem::Value(Expr::Bool(flag))] if *flag == signed => {
                (inner, Some(*flag))
            }
            _ => return None,
        }
    } else {
        (expr, None)
    };
    let Expr::Call(inner_callee, inner_args) = inner_call else {
        return None;
    };
    let peel_pod_field_byte = |p: &Expr| -> (Expr, Option<Expr>) {
        if let Expr::Call(p_callee, p_args) = p {
            if super::super::match_shim_member(p_callee) == Some(ShimHelper::PodFieldByte) {
                if let [ArgOrElem::Value(inner_p), ArgOrElem::Value(pfb_len)] = p_args.as_slice() {
                    return (inner_p.clone(), Some(pfb_len.clone()));
                }
            }
        }
        (p.clone(), None)
    };
    match super::super::match_shim_member(inner_callee) {
        Some(ShimHelper::Sfp) => {
            let [ArgOrElem::Value(p), ArgOrElem::Value(len)] = inner_args.as_slice() else {
                return None;
            };
            let (p_unwrapped, pod_field_byte_len) = peel_pod_field_byte(p);
            Some((
                p_unwrapped,
                DstSliceWrapper {
                    kind: SliceCallKind::Sfp,
                    len: len.clone(),
                    pod_field_byte_len,
                    byte_slice_ref_signed,
                },
            ))
        }
        Some(ShimHelper::SliceFromParts) => match inner_args.as_slice() {
            [ArgOrElem::Value(p), ArgOrElem::Value(len)] => {
                let (p_unwrapped, pod_field_byte_len) = peel_pod_field_byte(p);
                Some((
                    p_unwrapped,
                    DstSliceWrapper {
                        kind: SliceCallKind::SliceFromParts { byte_tag: None },
                        len: len.clone(),
                        pod_field_byte_len,
                        byte_slice_ref_signed,
                    },
                ))
            }
            [ArgOrElem::Value(p), ArgOrElem::Value(len), ArgOrElem::Value(tag)]
                if exact_small_int(tag) == Some(expected_tag) =>
            {
                let (p_unwrapped, pod_field_byte_len) = peel_pod_field_byte(p);
                Some((
                    p_unwrapped,
                    DstSliceWrapper {
                        kind: SliceCallKind::SliceFromParts {
                            byte_tag: Some(expected_tag),
                        },
                        len: len.clone(),
                        pod_field_byte_len,
                        byte_slice_ref_signed,
                    },
                ))
            }
            _ => None,
        },
        _ => None,
    }
}

fn match_prelude_temp_assign<'a>(stmt: &'a Stmt, target_name: &str) -> Option<&'a Expr> {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(jsast::AssignTarget::Ident(name), rhs))
            if name == target_name =>
        {
            Some(rhs)
        }
        Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) if name == target_name => Some(rhs),
        _ => None,
    }
}

fn find_unique_prelude_temp(prelude: &[Stmt], target_name: &str) -> Option<usize> {
    let mut found = None;
    for (idx, stmt) in prelude.iter().enumerate() {
        let (lhs_name, rhs) = match stmt {
            Stmt::ExprStmt(Expr::Assign(jsast::AssignTarget::Ident(name), rhs)) => {
                (name, rhs.as_ref())
            }
            Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => (name, rhs),
            _ => return None,
        };
        if lhs_name == target_name {
            if found.replace(idx).is_some() || expr_mentions_ident(rhs, target_name) {
                return None;
            }
        } else if expr_mentions_ident(rhs, target_name) {
            return None;
        }
    }
    found
}

fn expr_mentions_ident(root: &Expr, target: &str) -> bool {
    let mut stack = vec![root];
    while let Some(expr) = stack.pop() {
        match expr {
            Expr::Ident(name) if name == target => return true,
            Expr::Unary(_, inner) => stack.push(inner),
            Expr::Binary(_, l, r) | Expr::Index(l, r) => {
                stack.push(l);
                stack.push(r);
            }
            Expr::Member(obj, _) => stack.push(obj),
            Expr::Cond(c, t, f) => {
                stack.push(c);
                stack.push(t);
                stack.push(f);
            }
            Expr::Call(callee, args) | Expr::New(callee, args) => {
                stack.push(callee);
                for arg in args {
                    stack.push(arg.expr());
                }
            }
            Expr::Object(entries) => {
                for (_, v) in entries {
                    stack.push(v);
                }
            }
            Expr::Array(items) => {
                for item in items {
                    stack.push(item.expr());
                }
            }
            Expr::Seq(items) => {
                for item in items {
                    stack.push(item);
                }
            }
            Expr::Assign(t, rhs) | Expr::CompoundAssign(_, t, rhs) => {
                match t {
                    jsast::AssignTarget::Ident(n) if n == target => return true,
                    jsast::AssignTarget::Ident(_) => {}
                    jsast::AssignTarget::Member(obj, _) => stack.push(obj),
                    jsast::AssignTarget::Index(obj, idx) => {
                        stack.push(obj);
                        stack.push(idx);
                    }
                }
                stack.push(rhs);
            }
            Expr::Arrow(params, jsast::ArrowBody::Expr(body)) => {
                if !params.iter().any(|p| p == target) {
                    stack.push(body);
                }
            }
            Expr::Arrow(_, jsast::ArrowBody::Block(_)) | Expr::Raw(_) => return true,
            _ => {}
        }
    }
    false
}

fn is_zero_expr(e: &Expr) -> bool {
    matches!(e, Expr::Num(n) if *n == 0.0)
}

fn emit_typed_array_bulk_set(db: &Expr, doff: &Expr, sb: &Expr, soff: &Expr, n: &Expr) -> Stmt {
    let end = if is_zero_expr(soff) {
        n.clone()
    } else {
        jsast::binary(BinOp::Add, soff.clone(), n.clone())
    };
    let sub = jsast::method_call(sb.clone(), "subarray", vec![soff.clone(), end]);
    let full_cond = if is_zero_expr(soff) {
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

fn match_fresh_array_or_byte_ta_items(
    expr: &Expr,
    expected_byte_signed: Option<bool>,
) -> Option<&[ArgOrElem]> {
    match expr {
        Expr::Array(items) => Some(items.as_slice()),
        Expr::New(callee, args) => {
            let signed = expected_byte_signed?;
            let expected_ctor = if signed { "Int8Array" } else { "Uint8Array" };
            if matches!(callee.as_ref(), Expr::Ident(name) if name == expected_ctor) {
                if let [ArgOrElem::Value(Expr::Array(items))] = args.as_slice() {
                    return Some(items.as_slice());
                }
            }
            None
        }
        _ => None,
    }
}

fn prelude_writes_ident(stmts: &[Stmt], target: &str) -> bool {
    stmts.iter().any(|stmt| match stmt {
        Stmt::ExprStmt(Expr::Assign(jsast::AssignTarget::Ident(name), _))
        | Stmt::Let(name, _)
        | Stmt::Const(name, _) => name == target,
        _ => true,
    })
}

fn subst_pure_ident(expr: Expr, param: &str, replacement: &Expr) -> Expr {
    match expr {
        Expr::Ident(ref name) if name == param => replacement.clone(),
        Expr::Unary(op, inner) => {
            Expr::Unary(op, Box::new(subst_pure_ident(*inner, param, replacement)))
        }
        Expr::Binary(op, l, r) => Expr::Binary(
            op,
            Box::new(subst_pure_ident(*l, param, replacement)),
            Box::new(subst_pure_ident(*r, param, replacement)),
        ),
        Expr::Cond(c, t, f) => Expr::Cond(
            Box::new(subst_pure_ident(*c, param, replacement)),
            Box::new(subst_pure_ident(*t, param, replacement)),
            Box::new(subst_pure_ident(*f, param, replacement)),
        ),
        other => other,
    }
}

fn extract_fresh_array_literal(
    src: &Expr,
    expected_len: u32,
    expected_byte_signed: Option<bool>,
) -> Option<Vec<Expr>> {
    let super::super::ptr::SlotParts { buf, off } = super::unwrap_safe_slot(src)?;
    if !is_zero_expr(&off) {
        return None;
    }
    let items = match_fresh_array_or_byte_ta_items(&buf, expected_byte_signed)?;
    if items.len() != expected_len as usize {
        return None;
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let ArgOrElem::Value(expr) = item else {
            return None;
        };
        out.push(expr.clone());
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

fn build_guarded_slot_obj_check(slot: &Expr, check_elem_size: bool) -> Expr {
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let mut no_tags = and(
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
    );
    if check_elem_size {
        no_tags = and(
            no_tags,
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(slot.clone(), ptr::PtrProp::ElemSize),
                jsast::undefined(),
            ),
        );
    }
    and(
        and(
            jsast::binary(BinOp::StrictNe, slot.clone(), jsast::null()),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, slot.clone()),
                jsast::string("object"),
            ),
        ),
        no_tags,
    )
}

fn build_guarded_blk_check(
    cx: &mut JsCx<'_>,
    buf: &Expr,
    needs_blk_check: bool,
) -> (Expr, Option<Expr>) {
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let rt_prop = |name: &str| jsast::member(jsast::id("__rt"), name);
    if !needs_blk_check {
        let not_retyped = jsast::binary(
            BinOp::StrictNe,
            jsast::index(buf.clone(), rt_prop("_retyped")),
            Expr::Bool(true),
        );
        return (not_retyped, None);
    }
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
    (blk_check, Some(blk))
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-endpoint guard builder threading slot, bounds, TA ctor, and heap/profile flags"
)]
fn build_guarded_byte_endpoint(
    cx: &mut JsCx<'_>,
    input: GuardedByteInput,
    n: &Expr,
    const_count: Option<u32>,
    ta_ctor: &str,
    is_dst: bool,
    needs_blk_check: bool,
    check_elem_size: bool,
    body: &mut Vec<Stmt>,
) -> GuardedByteEndpoint {
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let rt_prop = |name: &str| jsast::member(jsast::id("__rt"), name);

    let (buf, off, fallback, slot_prefix) = match input {
        GuardedByteInput::Slot(expr) => {
            if let Some(super::super::ptr::SlotParts {
                buf: b_raw,
                off: o_raw,
            }) = super::unwrap_safe_slot(&expr)
            {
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
                let is_slot_obj = build_guarded_slot_obj_check(&slot, check_elem_size);
                (
                    jsast::id(buf_var.clone()),
                    jsast::id(off_var.clone()),
                    slot.clone(),
                    Some((slot, buf_var, off_var, is_slot_obj, None)),
                )
            }
        }
        GuardedByteInput::ByteOffset(deferred) => {
            let slot = if matches!(deferred.base, Expr::Ident(_)) {
                deferred.base
            } else {
                let (bind, id) = cx.temp(deferred.base);
                body.push(bind);
                id
            };
            let delta = if is_ta_copy_atom(&deferred.delta) {
                deferred.delta
            } else {
                let (bind, id) = cx.temp(deferred.delta);
                body.push(bind);
                id
            };
            let buf_var = cx.alloc_temp();
            let off_var = cx.alloc_temp();
            let is_slot_obj = build_guarded_slot_obj_check(&slot, check_elem_size);
            let fb = DeferredByteOffset {
                base: slot.clone(),
                delta: delta.clone(),
                keep_scale: deferred.keep_scale,
            }
            .materialize();
            (
                jsast::id(buf_var.clone()),
                jsast::id(off_var.clone()),
                fb,
                Some((slot, buf_var, off_var, is_slot_obj, Some(delta))),
            )
        }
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
    let range_ok = and(
        jsast::binary(BinOp::Ge, off.clone(), jsast::num(0)),
        jsast::binary(
            BinOp::Le,
            off_plus_n.clone(),
            jsast::member(buf.clone(), "length"),
        ),
    );
    let bounds_ok = if is_zero_expr(&off) {
        jsast::binary(BinOp::Le, off_plus_n, jsast::member(buf.clone(), "length"))
    } else {
        and(
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, off.clone()),
                jsast::string("number"),
            ),
            range_ok.clone(),
        )
    };

    let mut guard = if let Some((slot, buf_var, off_var, is_slot_obj, deferred_delta)) = slot_prefix
    {
        let bind_buf = jsast::seq(vec![
            jsast::assign(
                jsast::AssignTarget::ident(buf_var),
                jsast::member(slot.clone(), ptr::BUF),
            ),
            buf_ok,
        ]);
        let bind_off = if let Some(delta) = deferred_delta {
            // Check `typeof base.$o === "number"` BEFORE adding `delta` so non-numeric `$o`
            // (`null + 4 === 4`, `true + 4 === 5`, `"k" + 4 === "k4"`) fails closed to fallback.
            let add_and_check = jsast::seq(vec![
                jsast::assign(
                    jsast::AssignTarget::ident(off_var.clone()),
                    jsast::binary(BinOp::Add, off.clone(), delta),
                ),
                range_ok,
            ]);
            jsast::seq(vec![
                jsast::assign(
                    jsast::AssignTarget::ident(off_var),
                    jsast::member(slot, ptr::OFF),
                ),
                and(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, off.clone()),
                        jsast::string("number"),
                    ),
                    add_and_check,
                ),
            ])
        } else {
            jsast::seq(vec![
                jsast::assign(
                    jsast::AssignTarget::ident(off_var),
                    jsast::member(slot, ptr::OFF),
                ),
                bounds_ok,
            ])
        };
        and(and(is_slot_obj, bind_buf), bind_off)
    } else {
        and(buf_ok, bounds_ok)
    };

    let (blk_guard, blk_id) = build_guarded_blk_check(cx, &buf, needs_blk_check);
    guard = and(guard, blk_guard);

    GuardedByteEndpoint {
        buf,
        off,
        fallback,
        guard,
        blk_id,
    }
}

fn is_exact_byte_int(
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
    signed: bool,
) -> bool {
    matches!(
        value::kind(table, ty),
        Some(TypeKind::Integer {
            signed: s,
            width: IntWidth::W8,
        }) if *s == signed
    )
}

fn is_exact_byte_arr(
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
    min_len: u32,
    signed: bool,
) -> bool {
    matches!(
        value::kind(table, ty),
        Some(TypeKind::Array { element, length })
            if *length >= u64::from(min_len) && is_exact_byte_int(table, *element, signed)
    )
}

fn is_byte_ptr_or_slice_or_arr_ref(
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
    min_len: u32,
    signed: bool,
) -> bool {
    let Some(pt) = value::pointee_of(table, table.peeled(ty)) else {
        return false;
    };
    is_exact_byte_int(table, pt, signed)
        || matches!(
            value::kind(table, table.peeled(pt)),
            Some(TypeKind::Slice(el)) if is_exact_byte_int(table, *el, signed)
        )
        || is_exact_byte_arr(table, pt, min_len, signed)
}

fn is_zero_offset_arr_path(path: &[Proj], min_len: u32) -> bool {
    match path {
        [] => true,
        [Proj::ConstantIndex {
            offset: 0,
            from_end: false,
            ..
        }] => true,
        [Proj::Subslice {
            from: 0,
            to,
            from_end: false,
        }] => *to >= u64::from(min_len),
        _ => false,
    }
}

fn is_zero_offset_deref_reborrow(path: &[Proj], min_len: u32) -> bool {
    matches!(path.first(), Some(Proj::Deref)) && is_zero_offset_arr_path(&path[1..], min_len)
}

fn trace_fresh_byte_array_root(
    cx: &JsCx<'_>,
    mut val: ValueId,
    expected_len: u32,
    signed: bool,
    mut chain: Option<&mut BTreeSet<ValueId>>,
) -> Option<(ValueId, Root)> {
    let table = cx.table;
    for _ in 0..16 {
        if let Some(set) = chain.as_deref_mut() {
            set.insert(val);
        }
        let op = cx.def_of(val)?;
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) => val = *u,
            OpKind::Cast {
                kind:
                    CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Transmute
                    | CastKind::Subtype,
                v,
                from,
                to,
            } if is_byte_ptr_or_slice_or_arr_ref(table, *from, expected_len, signed)
                && is_byte_ptr_or_slice_or_arr_ref(table, *to, expected_len, signed) =>
            {
                val = *v;
            }
            OpKind::SliceView { ptr, .. }
                if is_byte_ptr_or_slice_or_arr_ref(
                    table,
                    cx.func.values[val].ty,
                    expected_len,
                    signed,
                ) =>
            {
                val = *ptr;
            }
            OpKind::Field {
                base,
                variant: None,
                field: 0,
            } if table.peeled(cx.func.values[val].ty) == table.peeled(cx.func.values[*base].ty) => {
                val = *base;
            }
            OpKind::Aggregate {
                variant: 0,
                active_field: None,
                fields,
                ..
            } if fields.len() == 1
                && table.peeled(cx.func.values[val].ty)
                    == table.peeled(cx.func.values[fields[0]].ty) =>
            {
                val = fields[0];
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } if cx.def_of(*r).is_some_and(|def| {
                matches!(def.kind, OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
            }) =>
            {
                val = *l;
            }
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                if let Root::Value(inner) = root {
                    if is_zero_offset_deref_reborrow(path, expected_len)
                        && is_byte_ptr_or_slice_or_arr_ref(
                            table,
                            cx.func.values[*inner].ty,
                            expected_len,
                            signed,
                        )
                    {
                        val = *inner;
                        continue;
                    }
                }
                if is_zero_offset_arr_path(path, expected_len) {
                    return Some((val, *root));
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// Fail-closed typed-SSA check: returns `true` when `val` is statically guaranteed to point to
/// offset 0 of a fresh, unboxed, non-`MaybeUninit`, non-view, non-heap local `[u8; N]`
/// (or `[i8; N]` when `signed`) array with `N >= expected_len`.
fn is_fresh_local_byte_array_val(
    cx: &JsCx<'_>,
    val: ValueId,
    expected_len: u32,
    signed: bool,
) -> bool {
    let table = cx.table;
    let Some((_, root)) = trace_fresh_byte_array_root(cx, val, expected_len, signed, None) else {
        return false;
    };
    match root {
        Root::Cell(cell) => {
            !cx.cell_boxed(cell)
                && is_exact_byte_arr(table, cx.func.cells[cell].ty, expected_len, signed)
        }
        Root::Value(mut inner) => {
            for _ in 0..4 {
                match cx.def_of(inner).map(|def| &def.kind) {
                    Some(OpKind::Copy(u) | OpKind::Move(u)) => inner = *u,
                    _ => break,
                }
            }
            is_exact_byte_arr(table, cx.func.values[inner].ty, expected_len, signed)
                && cx.def_of(inner).is_some_and(|def| match &def.kind {
                    OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Const(_)
                    | OpKind::Cast {
                        kind: CastKind::Transmute,
                        ..
                    } => true,
                    OpKind::Intrinsic { name, .. } => {
                        matches!(
                            cx.interns.str(*name),
                            Some("transmute" | "transmute_unchecked")
                        )
                    }
                    OpKind::CellLoad(cell) => {
                        !cx.cell_boxed(*cell)
                            && is_exact_byte_arr(
                                table,
                                cx.func.cells[*cell].ty,
                                expected_len,
                                signed,
                            )
                    }
                    _ => false,
                })
        }
    }
}

fn locate_unique_intrinsic_op(func: &Func, target_args: &[ValueId]) -> Option<(RBlockId, usize)> {
    let mut found = None;
    for (blk_id, block) in func.blocks.iter_enumerated() {
        for (idx, op) in block.all_ops().enumerate() {
            if matches!(&op.kind, OpKind::Intrinsic { args, .. } if args.as_slice() == target_args)
                && found.replace((blk_id, idx)).is_some()
            {
                return None;
            }
        }
    }
    found
}

fn locate_def_pos(func: &Func, target: ValueId) -> Option<(RBlockId, usize)> {
    for (blk_id, block) in func.blocks.iter_enumerated() {
        for (idx, op) in block.plain_ops.iter().enumerate() {
            if op.result == Some(target) {
                return Some((blk_id, idx));
            }
        }
    }
    None
}

fn is_side_effect_free_between_op(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::SpillRead(_)
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
    )
}

fn count_value_uses(func: &Func, target: ValueId) -> u32 {
    let mut count = 0u32;
    for block in &func.blocks {
        block.for_each_use(|v| {
            if v == target {
                count = count.saturating_add(1);
            }
        });
    }
    count
}

enum FreshArraySource {
    Aggregate(Vec<ValueId>),
    TransmuteScalar {
        src_val: ValueId,
        bits: u32,
        big_endian: bool,
    },
}

fn is_exact_byte_arr_len(table: &TypeTable, ty: TypeId, expected_len: u32, signed: bool) -> bool {
    if table.crosses_transparent_union(ty) {
        return false;
    }
    let Some(TypeKind::Array { element, length }) = table.get(ty).map(|d| &d.kind) else {
        return false;
    };
    *length == u64::from(expected_len)
        && matches!(
            table.get(*element).map(|d| &d.kind),
            Some(TypeKind::Integer {
                signed: s,
                width: IntWidth::W8,
            }) if *s == signed
        )
}

fn classify_fresh_byte_array_producer(
    cx: &JsCx<'_>,
    val: ValueId,
    expected_len: u32,
    signed: bool,
) -> Option<FreshArraySource> {
    if let Some(role) = cx.env.i64_analysis.fused_be_bytes.get(&val).copied() {
        match role {
            FusedBeBytesRole::ToBe32 { src_val, .. } if !signed && expected_len == 4 => {
                return Some(FreshArraySource::TransmuteScalar {
                    src_val,
                    bits: 32,
                    big_endian: true,
                });
            }
            FusedBeBytesRole::ToBe64 { src_val, .. }
                if !signed && expected_len == 8 && cx.is_i64_pair_value(src_val) =>
            {
                return Some(FreshArraySource::TransmuteScalar {
                    src_val,
                    bits: 64,
                    big_endian: true,
                });
            }
            _ => {}
        }
    }
    let table = cx.table;
    match &cx.def_of(val)?.kind {
        OpKind::Aggregate {
            variant: 0,
            active_field: None,
            fields,
            ..
        } if fields.len() == expected_len as usize
            && is_exact_byte_arr_len(table, cx.func.values[val].ty, expected_len, signed) =>
        {
            Some(FreshArraySource::Aggregate(fields.clone()))
        }
        OpKind::Cast {
            kind: CastKind::Transmute,
            from,
            to,
            v,
        } if is_exact_byte_arr_len(table, *to, expected_len, signed) => {
            if table.is_indirect(*from) {
                return None;
            }
            let (_, bits) = table.int_info(*from)?;
            if bits != expected_len * 8 || !matches!(bits, 8 | 16 | 32 | 64) {
                return None;
            }
            if bits == 64 && !cx.is_i64_pair_value(*v) {
                return None;
            }
            Some(FreshArraySource::TransmuteScalar {
                src_val: *v,
                bits,
                big_endian: false,
            })
        }
        OpKind::Intrinsic {
            name, types, args, ..
        } if args.len() == 1
            && types.len() == 2
            && matches!(
                cx.interns.str(*name),
                Some("transmute" | "transmute_unchecked")
            )
            && is_exact_byte_arr_len(table, types[1], expected_len, signed) =>
        {
            let from = types[0];
            if table.is_indirect(from) {
                return None;
            }
            let (_, bits) = table.int_info(from)?;
            if bits != expected_len * 8 || !matches!(bits, 8 | 16 | 32 | 64) {
                return None;
            }
            if bits == 64 && !cx.is_i64_pair_value(args[0]) {
                return None;
            }
            Some(FreshArraySource::TransmuteScalar {
                src_val: args[0],
                bits,
                big_endian: false,
            })
        }
        _ => None,
    }
}

fn find_single_init_cell_producer(
    cx: &JsCx<'_>,
    cell: CellId,
    root_view_val: ValueId,
    expected_len: u32,
    signed: bool,
) -> Option<(RBlockId, usize, FreshArraySource)> {
    if cx.cell_boxed(cell)
        || !is_exact_byte_arr_len(cx.table, cx.func.cells[cell].ty, expected_len, signed)
    {
        return None;
    }
    let mut store_pos = None;
    let mut stored_val = None;
    let mut view_count = 0u32;
    for (blk_id, block) in cx.func.blocks.iter_enumerated() {
        for (idx, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::CellAlloc(c) if *c == cell => {}
                OpKind::CellStore { cell: c, v } if *c == cell => {
                    if idx >= block.plain_ops.len() || store_pos.replace((blk_id, idx)).is_some() {
                        return None;
                    }
                    stored_val = Some(*v);
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } if *c == cell => {
                    if op.result != Some(root_view_val) {
                        return None;
                    }
                    view_count += 1;
                }
                OpKind::CellLoad(c) if *c == cell => return None,
                OpKind::Drop {
                    root: Root::Cell(c),
                    ..
                } if *c == cell => return None,
                _ => {}
            }
        }
    }
    if view_count != 1 {
        return None;
    }
    let (store_blk, store_idx) = store_pos?;
    let mut prod_val = stored_val?;
    for _ in 0..4 {
        match cx.def_of(prod_val).map(|def| &def.kind) {
            Some(OpKind::Copy(u) | OpKind::Move(u)) => prod_val = *u,
            _ => break,
        }
    }
    let producer = classify_fresh_byte_array_producer(cx, prod_val, expected_len, signed)?;
    Some((store_blk, store_idx, producer))
}

fn is_droppable_fresh_array_buf(buf: &Expr, signed: bool) -> bool {
    if let Some(items) = match_fresh_array_or_byte_ta_items(buf, Some(signed)) {
        return items
            .iter()
            .all(|item| matches!(item, ArgOrElem::Value(e) if jsast::is_droppable(e)));
    }
    let Expr::Call(callee, call_args) = buf else {
        return false;
    };
    let Expr::Arrow(params, ArrowBody::Expr(arrow_body)) = callee.as_ref() else {
        return false;
    };
    let ([_], [ArgOrElem::Value(arg)]) = (params.as_slice(), call_args.as_slice()) else {
        return false;
    };
    if !is_mem_free_pure(arg) {
        return false;
    }
    let Some(items) = match_fresh_array_or_byte_ta_items(arrow_body, Some(signed)) else {
        return false;
    };
    items
        .iter()
        .all(|item| matches!(item, ArgOrElem::Value(e) if is_mem_free_pure(e)))
}

fn is_droppable_copy_src_expr(src_expr: &Expr, signed: bool) -> bool {
    jsast::is_droppable(src_expr)
        || super::unwrap_safe_slot(src_expr).is_some_and(|slot| {
            is_zero_expr(&slot.off) && is_droppable_fresh_array_buf(&slot.buf, signed)
        })
}

fn is_safe_ssa_elem_expr(
    cx: &JsCx<'_>,
    val: ValueId,
    require_unique_ident: bool,
    depth: u8,
) -> bool {
    if depth > 4 {
        return false;
    }
    if !cx.is_inline(val) {
        if cx.is_i64_pair_value(val) {
            return true;
        }
        return cx.name_of(val).is_some_and(|name| {
            !require_unique_ident || cx.unique_ssa_ident_value(name) == Some(val)
        });
    }
    if require_unique_ident && cx.is_i64_pair_value(val) {
        return false;
    }
    match cx.def_of(val).map(|def| &def.kind) {
        Some(OpKind::Const(ConstTree::Scalar { .. })) => true,
        Some(OpKind::Copy(u) | OpKind::Move(u) | OpKind::Unary { v: u, .. }) => {
            is_safe_ssa_elem_expr(cx, *u, require_unique_ident, depth + 1)
        }
        Some(OpKind::Cast {
            kind: CastKind::IntToInt,
            v: u,
            ..
        }) => is_safe_ssa_elem_expr(cx, *u, require_unique_ident, depth + 1),
        Some(OpKind::Binary { op, l, r, .. })
            if !matches!(op, BinaryOp::Div | BinaryOp::Rem | BinaryOp::Offset) =>
        {
            is_safe_ssa_elem_expr(cx, *l, require_unique_ident, depth + 1)
                && is_safe_ssa_elem_expr(cx, *r, require_unique_ident, depth + 1)
        }
        _ => false,
    }
}

fn unpack_scalar_int_to_byte_elems(
    cx: &mut JsCx<'_>,
    src_val: ValueId,
    bits: u32,
    big_endian: bool,
    signed: bool,
    body: &mut Vec<Stmt>,
) -> Option<Vec<Expr>> {
    let src_ty = cx.ty_of(src_val).ok()?;
    if cx.table.is_indirect(src_ty) {
        return None;
    }
    let make_byte = |word: &Expr, byte_idx: u32, is_top_32: bool| -> Expr {
        let shifted = if byte_idx == 0 {
            word.clone()
        } else {
            jsast::binary(
                BinOp::UShr,
                word.clone(),
                jsast::num(f64::from(byte_idx * 8)),
            )
        };
        let raw = if is_top_32 && !signed {
            shifted
        } else {
            jsast::binary(BinOp::BitAnd, shifted, jsast::num(255.0))
        };
        if signed {
            value::mask(IntRepr::Number, true, 8, raw)
        } else {
            raw
        }
    };
    let mut prelude = Vec::new();
    let elems = if bits == 64 {
        if !cx.is_i64_pair_value(src_val) {
            return None;
        }
        let (lo_raw, hi_raw) = cx.pair_of(src_val).ok()?.into_pair();
        if !is_mem_free_pure(&lo_raw) || !is_mem_free_pure(&hi_raw) {
            return None;
        }
        let lo_s = value::strip_32bit_wrap(lo_raw);
        let hi_s = value::strip_32bit_wrap(hi_raw);
        let lo = if is_ta_copy_atom(&lo_s) {
            lo_s
        } else {
            let (bind, id) = cx.temp(lo_s);
            prelude.push(bind);
            id
        };
        let hi = if is_ta_copy_atom(&hi_s) {
            hi_s
        } else {
            let (bind, id) = cx.temp(hi_s);
            prelude.push(bind);
            id
        };
        if big_endian {
            vec![
                make_byte(&hi, 3, true),
                make_byte(&hi, 2, false),
                make_byte(&hi, 1, false),
                make_byte(&hi, 0, false),
                make_byte(&lo, 3, true),
                make_byte(&lo, 2, false),
                make_byte(&lo, 1, false),
                make_byte(&lo, 0, false),
            ]
        } else {
            vec![
                make_byte(&lo, 0, false),
                make_byte(&lo, 1, false),
                make_byte(&lo, 2, false),
                make_byte(&lo, 3, true),
                make_byte(&hi, 0, false),
                make_byte(&hi, 1, false),
                make_byte(&hi, 2, false),
                make_byte(&hi, 3, true),
            ]
        }
    } else {
        let raw = value::strip_32bit_wrap(cx.expr_of(src_val).ok()?);
        if !is_mem_free_pure(&raw) {
            return None;
        }
        let word = if bits > 8 && !is_ta_copy_atom(&raw) {
            let (bind, id) = cx.temp(raw);
            prelude.push(bind);
            id
        } else {
            raw
        };
        match (bits, big_endian) {
            (8, false) => vec![make_byte(&word, 0, false)],
            (16, false) => vec![make_byte(&word, 0, false), make_byte(&word, 1, false)],
            (32, false) => vec![
                make_byte(&word, 0, false),
                make_byte(&word, 1, false),
                make_byte(&word, 2, false),
                make_byte(&word, 3, true),
            ],
            (32, true) => vec![
                make_byte(&word, 3, true),
                make_byte(&word, 2, false),
                make_byte(&word, 1, false),
                make_byte(&word, 0, false),
            ],
            _ => return None,
        }
    };
    body.extend(prelude);
    Some(elems)
}

/// Extracts element expressions directly from a single-use `Aggregate([b0..bk])`, scalar-int ->
/// byte-array `Transmute`, or non-escaping single-init local `Cell` (same-block or dominating
/// cross-block) when `src_expr` is droppable and every extracted operand is memory-free pure.
fn extract_ssa_fresh_array_elems(
    cx: &mut JsCx<'_>,
    copy_args: &[ValueId],
    src_val: ValueId,
    src_expr: &Expr,
    expected_len: u32,
    signed: bool,
    body: &mut Vec<Stmt>,
) -> Option<Vec<Expr>> {
    if !is_droppable_copy_src_expr(src_expr, signed) {
        return None;
    }
    let mut chain = BTreeSet::new();
    let (root_view_val, root) =
        trace_fresh_byte_array_root(cx, src_val, expected_len, signed, Some(&mut chain))?;
    for &v in &chain {
        if count_value_uses(cx.func, v) != 1 {
            return None;
        }
    }
    let (copy_blk, copy_idx) = locate_unique_intrinsic_op(cx.func, copy_args)?;
    let (def_blk, def_idx, producer) = match root {
        Root::Value(mut inner) => {
            for _ in 0..4 {
                if count_value_uses(cx.func, inner) != 1 {
                    return None;
                }
                match cx.def_of(inner).map(|def| &def.kind) {
                    Some(OpKind::Copy(u) | OpKind::Move(u)) => inner = *u,
                    _ => break,
                }
            }
            let producer = classify_fresh_byte_array_producer(cx, inner, expected_len, signed)?;
            let (blk, idx) = locate_def_pos(cx.func, inner)?;
            (blk, idx, producer)
        }
        Root::Cell(cell) => {
            find_single_init_cell_producer(cx, cell, root_view_val, expected_len, signed)?
        }
    };
    let cross_block = def_blk != copy_blk;
    if !cross_block {
        if def_idx >= copy_idx {
            return None;
        }
        let plain = &cx.func.blocks[copy_blk].plain_ops;
        if copy_idx > plain.len()
            || !plain[def_idx + 1..copy_idx]
                .iter()
                .all(|op| is_side_effect_free_between_op(&op.kind))
        {
            return None;
        }
    } else {
        // Every path from function entry to `copy_blk` executes `def_blk`, so no edge copy
        // writing a dominating block parameter can intervene without re-executing `def_blk`, and
        // single-use / single-init invariants guarantee the array itself is never mutated.
        let doms = Dominators::of(cx.func);
        if !doms.dominates(def_blk, copy_blk) {
            return None;
        }
    }
    let is_scalar_int = |cx: &JsCx<'_>, v: ValueId| -> bool {
        cx.ty_of(v)
            .ok()
            .is_some_and(|ty| !cx.table.is_indirect(ty) && cx.table.int_info(ty).is_some())
    };
    match producer {
        FreshArraySource::Aggregate(fields) => {
            if !fields.iter().all(|&f| {
                (!cross_block || is_scalar_int(cx, f))
                    && is_safe_ssa_elem_expr(cx, f, cross_block, 0)
            }) {
                return None;
            }
            let mut elems = Vec::with_capacity(fields.len());
            for f in fields {
                let expr = cx.expr_of(f).ok()?;
                if !is_mem_free_pure(&expr) {
                    return None;
                }
                elems.push(expr);
            }
            Some(elems)
        }
        FreshArraySource::TransmuteScalar {
            src_val,
            bits,
            big_endian,
        } => {
            if !is_scalar_int(cx, src_val) || !is_safe_ssa_elem_expr(cx, src_val, cross_block, 0) {
                return None;
            }
            unpack_scalar_int_to_byte_elems(cx, src_val, bits, big_endian, signed, body)
        }
    }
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
    if let Some(super::super::ptr::SlotParts {
        buf: b_raw,
        off: o_raw,
    }) = unwrapped
    {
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
/// `[u8; N]` stack buffers).
fn build_plain_byte_array_copy_cond(
    db: &Expr,
    sb: &Expr,
    dst_scale_guard: Option<Expr>,
    src_scale_guard: Option<Expr>,
    blk_guards: Option<&(Expr, Expr)>,
) -> Expr {
    let is_array = |buf: Expr| jsast::method_call(jsast::id("Array"), "isArray", vec![buf]);
    let mut cond = jsast::binary(BinOp::And, is_array(db.clone()), is_array(sb.clone()));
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
fn unwrap_ident_offset_slot(expr: &Expr) -> Option<super::super::ptr::SlotParts> {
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
    Some(super::super::ptr::SlotParts::new(buf.clone(), off.clone()))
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
            op: mires_object::jir::semantic::UnaryOp::PtrMetadata,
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
    table: &mires_object::jir::types::TypeTable,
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

fn build_copy_loop(
    cx: &mut JsCx<'_>,
    db: &Expr,
    doff: &Expr,
    sb: &Expr,
    soff: &Expr,
    n: &Expr,
    overlapping: bool,
) -> Vec<Stmt> {
    let forward = |cx: &mut JsCx<'_>| -> Vec<Stmt> {
        let (bind_i, idx_name) = cx.temp_var(jsast::num(0));
        let idx = jsast::id(idx_name.clone());
        let d_idx = if is_zero_expr(doff) {
            idx.clone()
        } else {
            jsast::binary(BinOp::Add, doff.clone(), idx.clone())
        };
        let s_idx = if is_zero_expr(soff) {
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
    if !overlapping {
        return forward(cx);
    }
    let backward = |cx: &mut JsCx<'_>| -> Vec<Stmt> {
        let (bind_i, idx_name) = cx.temp_var(n.clone());
        let idx = jsast::id(idx_name.clone());
        let d_idx = if is_zero_expr(doff) {
            idx.clone()
        } else {
            jsast::binary(BinOp::Add, doff.clone(), idx.clone())
        };
        let s_idx = if is_zero_expr(soff) {
            idx.clone()
        } else {
            jsast::binary(BinOp::Add, soff.clone(), idx.clone())
        };
        vec![
            bind_i,
            jsast::while_(
                jsast::binary(BinOp::Gt, idx, jsast::num(0)),
                vec![
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Sub,
                        jsast::AssignTarget::ident(idx_name),
                        jsast::num(1),
                    )),
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(db.clone(), d_idx),
                        jsast::index(sb.clone(), s_idx),
                    ),
                ],
            ),
        ]
    };
    let dst_byte_pos = if is_zero_expr(doff) {
        jsast::member(db.clone(), "byteOffset")
    } else {
        jsast::binary(
            BinOp::Add,
            jsast::member(db.clone(), "byteOffset"),
            jsast::binary(
                BinOp::Mul,
                doff.clone(),
                jsast::member(db.clone(), "BYTES_PER_ELEMENT"),
            ),
        )
    };
    let src_byte_pos = if is_zero_expr(soff) {
        jsast::member(sb.clone(), "byteOffset")
    } else {
        jsast::binary(
            BinOp::Add,
            jsast::member(sb.clone(), "byteOffset"),
            jsast::binary(
                BinOp::Mul,
                soff.clone(),
                jsast::member(sb.clone(), "BYTES_PER_ELEMENT"),
            ),
        )
    };
    let same_buf_gt = jsast::binary(
        BinOp::And,
        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![db.clone()]),
        jsast::binary(
            BinOp::And,
            jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![sb.clone()]),
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(db.clone(), "buffer"),
                    jsast::member(sb.clone(), "buffer"),
                ),
                jsast::binary(BinOp::Gt, dst_byte_pos, src_byte_pos),
            ),
        ),
    );
    let overlap_backward = jsast::cond(
        jsast::binary(BinOp::StrictEq, db.clone(), sb.clone()),
        jsast::binary(BinOp::Gt, doff.clone(), soff.clone()),
        same_buf_gt,
    );
    let bwd = backward(cx);
    let fwd = forward(cx);
    vec![jsast::if_else(overlap_backward, bwd, fwd)]
}

#[expect(
    clippy::too_many_arguments,
    reason = "emits fallback-elided TypedArray copy fast path over shared unroll/loop/bulk builders"
)]
fn emit_elided_ta_copy(
    cx: &mut JsCx<'_>,
    const_count: Option<u32>,
    is_size: bool,
    db: &Expr,
    sb: &Expr,
    n: &Expr,
    build_unrolled: impl FnOnce(&mut JsCx<'_>, u32) -> Vec<Stmt>,
    mut build_loop: impl FnMut(&mut JsCx<'_>) -> Vec<Stmt>,
    build_bulk_set: impl FnOnce() -> Stmt,
    body: &mut Vec<Stmt>,
) {
    let same_ta_cond = || {
        let is_view = |buf: Expr| jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![buf]);
        jsast::binary(
            BinOp::And,
            is_view(db.clone()),
            jsast::binary(
                BinOp::And,
                is_view(sb.clone()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(db.clone(), "constructor"),
                    jsast::member(sb.clone(), "constructor"),
                ),
            ),
        )
    };
    match const_count {
        Some(c) if c <= 4 => body.extend(build_unrolled(cx, c)),
        Some(c) if c <= 32 => body.extend(build_loop(cx)),
        Some(_) if is_size => body.extend(build_loop(cx)),
        Some(_) => body.push(jsast::if_else(
            same_ta_cond(),
            vec![build_bulk_set()],
            build_loop(cx),
        )),
        None if is_size => body.extend(build_loop(cx)),
        None => body.push(jsast::if_else(
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Gt, n.clone(), jsast::num(32)),
                same_ta_cond(),
            ),
            vec![build_bulk_set()],
            build_loop(cx),
        )),
    }
}

fn is_plain_slice_or_arr_ref_ty(
    table: &TypeTable,
    ty: TypeId,
    target_peeled: TypeId,
    exact_elem: bool,
) -> bool {
    let elem_matches = |el: TypeId| {
        if exact_elem {
            table.peeled(el) == target_peeled
        } else {
            same_scalar_elem(table, el, target_peeled)
        }
    };
    let p = table.peeled(ty);
    matches!(value::kind(table, p), Some(TypeKind::Reference { .. }))
        && value::pointee_of(table, p).is_some_and(|pt| {
            match value::kind(table, table.peeled(pt)) {
                Some(TypeKind::Slice(el)) => elem_matches(*el),
                Some(TypeKind::Array {
                    element: el,
                    length,
                }) if *length > 0 => elem_matches(*el),
                _ => false,
            }
        })
}

/// Fail-closed intra-function check: returns `true` when `val` is statically guaranteed (whenever
/// `count_val > 0`) to evaluate to a non-null plain JS `{ $b, $o }` (or `{ $b, $o, $l }`) slot
/// object for scalar `pointee` with no `$s` byte-scale property and never a numeric address.
///
/// When `exact_elem` is `true`, every matched element type must have the exact peeled `pointee`
/// (rejecting cross-signed `u8`/`i8` or `u32`/`i32` casts) and `OpKind::SliceView` is traced back
/// to its underlying pointer rather than trusted blindly, making fallback elision fail closed.
fn is_plain_unscaled_slot_val(
    cx: &JsCx<'_>,
    val: ValueId,
    count_val: ValueId,
    pointee: TypeId,
    exact_elem: bool,
) -> bool {
    let table = cx.table;
    let target_peeled = table.peeled(pointee);
    let elem_matches = |ty: TypeId| -> bool {
        if exact_elem {
            table.peeled(ty) == target_peeled
        } else {
            same_scalar_elem(table, ty, target_peeled)
        }
    };
    let is_plain_slice_or_arr_ref =
        |ty: TypeId| is_plain_slice_or_arr_ref_ty(table, ty, target_peeled, exact_elem);
    let mut cur = val;
    for _ in 0..16 {
        if cx.byte_view(cur).is_some() {
            return false;
        }
        let cur_ty = cx.func.values[cur].ty;
        let Some(op) = cx.def_of(cur) else {
            return is_plain_slice_or_arr_ref(cur_ty);
        };
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) => cur = *u,
            OpKind::Aggregate { ty, fields, .. }
                if table
                    .get(*ty)
                    .and_then(|d| d.js.transparent)
                    .is_some_and(|tf| {
                        fields.get(tf.field as usize).is_some()
                            && table.peeled(*ty)
                                == table.peeled(cx.func.values[fields[tf.field as usize]].ty)
                    }) =>
            {
                let fi = table.get(*ty).and_then(|d| d.js.transparent).unwrap().field as usize;
                cur = fields[fi];
            }
            OpKind::Aggregate { ty, fields, .. }
                if fields.len() == 1
                    && table.peeled(*ty) == table.peeled(cx.func.values[fields[0]].ty) =>
            {
                cur = fields[0];
            }
            OpKind::Field { base, field, .. }
                if (*field == 0
                    || table
                        .get(cx.func.values[*base].ty)
                        .and_then(|d| d.js.transparent)
                        .is_some_and(|tf| tf.field == *field))
                    && table.peeled(cur_ty) == table.peeled(cx.func.values[*base].ty) =>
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
                if !exact_elem {
                    let elem_ok =
                        value::pointee_of(table, table.peeled(cur_ty)).is_some_and(|pt| {
                            matches!(
                                value::kind(table, table.peeled(pt)),
                                Some(TypeKind::Slice(el)) if elem_matches(*el)
                            )
                        });
                    if elem_ok
                        && (same_copied_val(cx, *len, count_val)
                            || val_is_slice_len_of(cx, count_val, cur))
                    {
                        return true;
                    }
                }
                cur = *ptr;
            }
            OpKind::Call {
                semantic:
                    mires_object::jir::semantic::CallSemantic::Standard(
                        mires_object::jir::semantic::StandardOperation::NativeVecAsPtr
                        | mires_object::jir::semantic::StandardOperation::NativeVecAsMutPtr
                        | mires_object::jir::semantic::StandardOperation::NativeVecAsSlice
                        | mires_object::jir::semantic::StandardOperation::NativeVecAsMutSlice
                        | mires_object::jir::semantic::StandardOperation::VecAsSlice
                        | mires_object::jir::semantic::StandardOperation::VecAsMutSlice,
                    ),
                args,
                ..
            } => {
                if !super::call_receiver_is_native_vec(cx, args) {
                    return false;
                }
                return value::pointee_of(table, table.peeled(cur_ty)).is_some_and(|pt| {
                    match value::kind(table, table.peeled(pt)) {
                        Some(TypeKind::Slice(el)) => elem_matches(*el),
                        _ => elem_matches(pt),
                    }
                });
            }
            OpKind::Call {
                semantic:
                    mires_object::jir::semantic::CallSemantic::Standard(
                        mires_object::jir::semantic::StandardOperation::TypedAlloc
                        | mires_object::jir::semantic::StandardOperation::TypedRealloc,
                    ),
                ..
            } => {
                if !cx.heap().is_unregistered_typed_heap() {
                    return false;
                }
                return value::pointee_of(table, table.peeled(cur_ty)).is_some_and(|pt| {
                    elem_matches(pt)
                        && crate::analysis::heap::peeled_typed_array_kind(table, cx.interns, pt)
                            .is_some()
                        && crate::analysis::heap::ta_zero_is_numeric_zero(table, cx.interns, pt)
                });
            }
            OpKind::Call { .. }
            | OpKind::Field { .. }
            | OpKind::CellLoad(_)
            | OpKind::Deref(_)
            | OpKind::Const(_) => {
                return is_plain_slice_or_arr_ref(cur_ty);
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
                let to_matches = elem_matches(to_pt_peeled)
                    || matches!(
                        value::kind(table, to_pt_peeled),
                        Some(TypeKind::Slice(el2)) if elem_matches(*el2)
                    );
                if !to_matches {
                    return false;
                }
                let from_is_ref = matches!(
                    value::kind(table, from_peeled),
                    Some(TypeKind::Reference { .. })
                );
                if from_is_ref
                    && cx.byte_view(*v).is_none()
                    && (!exact_elem
                        || !matches!(
                            cx.def_of(*v).map(|o| &o.kind),
                            Some(OpKind::SliceView { .. })
                        ))
                {
                    match value::kind(table, from_pt_peeled) {
                        Some(TypeKind::Slice(el)) if elem_matches(*el) => {
                            return true;
                        }
                        Some(TypeKind::Array {
                            element: el,
                            length,
                        }) if *length > 0 && elem_matches(*el) => {
                            return true;
                        }
                        _ => {}
                    }
                }
                let from_matches = match value::kind(table, from_pt_peeled) {
                    Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) => {
                        elem_matches(*el)
                    }
                    _ => elem_matches(from_pt_peeled),
                };
                if !from_matches {
                    return false;
                }
                cur = *v;
            }
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                match (root, path.as_slice()) {
                    (Root::Cell(cell), []) => {
                        let cty = cx.func.cells[*cell].ty;
                        return elem_matches(cty)
                            || matches!(
                                value::kind(table, table.peeled(cty)),
                                Some(TypeKind::Array {
                                    element: el,
                                    length,
                                }) if *length > 0 && elem_matches(*el)
                            );
                    }
                    (
                        Root::Cell(cell),
                        [Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. }],
                    ) => {
                        return matches!(
                            value::kind(table, table.peeled(cx.func.cells[*cell].ty)),
                            Some(TypeKind::Array { element: el, .. } | TypeKind::Slice(el))
                                if elem_matches(*el)
                        );
                    }
                    (
                        Root::Cell(cell),
                        [Proj::Deref]
                        | [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. }],
                    ) => {
                        return is_plain_slice_or_arr_ref(cx.func.cells[*cell].ty);
                    }
                    (
                        Root::Value(base),
                        [Proj::Deref]
                        | [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. }],
                    ) => {
                        if cx.byte_view(*base).is_some() {
                            return false;
                        }
                        let base_ty = table.peeled(cx.func.values[*base].ty);
                        let base_pt_ok = value::pointee_of(table, base_ty).is_some_and(|pt| {
                            match value::kind(table, table.peeled(pt)) {
                                Some(TypeKind::Slice(el)) => elem_matches(*el),
                                Some(TypeKind::Array {
                                    element: el,
                                    length,
                                }) if *length > 0 => elem_matches(*el),
                                _ => false,
                            }
                        });
                        if !base_pt_ok {
                            return false;
                        }
                        cur = *base;
                    }
                    _ => return false,
                }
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
        let combine_i32 = |start: u64| {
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
            super::super::i64_pair::Int32Expr::bit_or(
                lo24,
                jsast::binary(BinOp::Shl, read_k(start + 3), jsast::num(24)),
            )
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
                let raw = combine_i32(start);
                if signed {
                    raw.into_expr()
                } else {
                    raw.into_u32_expr()
                }
            }
            _ => unreachable!("handled by caller"),
        };
        let loaded = match copy.bits {
            16 | 32 => combine_32(0, copy.bits, copy.signed),
            64 => super::super::i64_pair::I64PairExpr::new(combine_i32(0), combine_i32(4))
                .into_bigint(copy.signed)
                .into_expr(),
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
    let (buf_raw, off_raw) = if let Some(slot) = super::unwrap_safe_slot(&candidate) {
        (slot.buf, slot.off)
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
                64 => super::super::ptr::le_byte_load_64_pair(&buf, &off, other_signed)
                    .into_bigint(copy.signed)
                    .into_expr(),
                _ => return Ok(None),
            };
            stmts.push(jsast::assign_stmt(cell_target, loaded));
        }
        crate::analysis::byte_views::LocalScalarByteCopyKind::StoreToBytes => {
            let cell_expr = cell_target.into_expr();
            let (lo_id, hi_id) = if copy.bits == 64 {
                let (bv, v) = cx.temp(cell_expr);
                stmts.push(bv);
                let (lo_e, hi_e) = super::super::i64_pair::BigIntExpr::from_bigint(v)
                    .unpack_to_pair()
                    .into_pair();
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
                64 => super::super::ptr::le_byte_load_64_pair(&buf_id, &off_id, true)
                    .into_bigint(copy.signed)
                    .into_expr(),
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
            let combine_i32 = |base: u64| {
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
                super::super::i64_pair::Int32Expr::bit_or(
                    lo24,
                    jsast::binary(BinOp::Shl, read_k(base + 3), jsast::num(24)),
                )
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
                    let raw = combine_i32(base);
                    if signed {
                        raw.into_expr()
                    } else {
                        raw.into_u32_expr()
                    }
                }
                _ => unreachable!(),
            };
            let slow_val = match copy.bits {
                16 | 32 => combine_32(0, copy.bits, copy.signed),
                64 => super::super::i64_pair::I64PairExpr::new(combine_i32(0), combine_i32(4))
                    .into_bigint(copy.signed)
                    .into_expr(),
                _ => unreachable!(),
            };
            let slow = vec![jsast::assign_stmt(cell_target, slow_val)];
            (fast, slow)
        }
        crate::analysis::byte_views::LocalScalarByteCopyKind::StoreToBytes => {
            let (bind_v, v_id) = cx.temp(cell_target.into_expr());
            stmts.push(bind_v);
            let (lo_id, hi_id) = if copy.bits == 64 {
                let (lo_e, hi_e) = super::super::i64_pair::BigIntExpr::from_bigint(v_id)
                    .unpack_to_pair()
                    .into_pair();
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
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CastKind, ConstTree, DefinitionId, FnBody, ItemId,
        Signature,
    };
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeId, TypeKind,
    };

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::{LowerInput, NestedClone};
    use crate::opts::Profile;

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
            let opts = crate::opts::Opts {
                optimizer: crate::opts::OptimizerConfig::on(),
                profile: Some(profile),
                ..crate::opts::Opts::default()
            };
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
                phase: crate::lower::LoweringPhase::BuildOnly,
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

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end unit test covering fresh local byte array copy and slice folding"
    )]
    fn bytes_tight_loop_unsize_cell_fusion_ident_fresh_src_and_dst_slice_unwrap() {
        use std::num::NonZeroU64;

        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::jir::interns::Interns;
        use crate::jir::origin::{CallerLocation, OriginId};
        use crate::jir::repr::{
            Carrier, CellDef, CellId, Func, Op, OpKind, RBlock, RTerm, Root, ValueDef, ValueId,
        };
        use crate::jir::semantic::{
            AbiSignature, BinaryOp, Body, BodySemantic, CastKind, ConstTree, DefinitionId, FnBody,
            ItemId, Signature,
        };
        use crate::jir::summary::ItemSummary;
        use crate::jir::types::{
            IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeId, TypeKind,
        };
        use crate::lower::js::{host, unsize};
        use crate::lower::{LowerInput, LoweringPhase, NestedClone, StrWireRepr};
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::opts::Profile;

        let mut interns = Interns::new();
        let copy_name = interns.intern_str("copy_nonoverlapping");
        let transmute_name = interns.intern_str("transmute");

        let mk_desc = |id: u128, kind: TypeKind, size: u64| {
            let int = match &kind {
                TypeKind::Integer { signed, width } => Some(IntFacts {
                    signed: *signed,
                    width: *width,
                }),
                _ => None,
            };
            TypeDescriptor {
                id: TypeId(id),
                name: None,
                kind,
                layout: if size == u64::MAX {
                    LayoutFacts::default()
                } else {
                    LayoutFacts::sized(size, NonZeroU64::new(size.clamp(1, 8)).unwrap())
                },
                js: JsFacts {
                    int,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: TypeId(id),
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            }
        };

        let unit = TypeId(1);
        let u8_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let ptr_const_u8 = TypeId(4);
        let ptr_mut_u8 = TypeId(5);
        let arr_u8_4 = TypeId(6);
        let ref_arr_u8_4 = TypeId(7);
        let slice_u8 = TypeId(8);
        let ref_slice_u8 = TypeId(9);
        let ptr_mut_slice_u8 = TypeId(10);
        let u32_ty = TypeId(11);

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
        let mk_ptr = |id: u128, pointee: TypeId, mutable: bool, form: PointerForm, sz: u64| {
            let mut d = mk_desc(id, TypeKind::RawPointer { pointee, mutable }, sz);
            d.js.pointer_form = Some(form);
            d
        };
        let mk_ref = |id: u128, pointee: TypeId, mutable: bool, form: PointerForm, sz: u64| {
            let mut d = mk_desc(id, TypeKind::Reference { pointee, mutable }, sz);
            d.js.pointer_form = Some(form);
            d
        };
        interns
            .types
            .insert(mk_ptr(4, u8_ty, false, PointerForm::Slot, 4));
        interns
            .types
            .insert(mk_ptr(5, u8_ty, true, PointerForm::Slot, 4));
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
        interns
            .types
            .insert(mk_ref(7, arr_u8_4, false, PointerForm::Thin, 4));
        interns
            .types
            .insert(mk_desc(8, TypeKind::Slice(u8_ty), u64::MAX));
        interns
            .types
            .insert(mk_ref(9, slice_u8, false, PointerForm::FatSlice, 8));
        interns
            .types
            .insert(mk_ptr(10, slice_u8, true, PointerForm::FatSlice, 8));
        interns.types.insert(mk_desc(
            11,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));

        let no_typed_heap = HeapPlan::default();
        let lower_fn = |fn_name: &str, func: &Func| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(fn_name), None);
            let js_name = JsName::new(fn_name.to_owned());
            let opts = crate::opts::Opts {
                optimizer: crate::opts::OptimizerConfig::on(),
                profile: Some(Profile::ReleaseSpeed),
                ..crate::opts::Opts::default()
            };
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
                phase: LoweringPhase::BuildOnly,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                byte_views: ByteViewPlan::RawByteDerefs,
                heap: Some(&no_typed_heap),
                nested_clone: NestedClone::default(),
                str_repr: StrWireRepr::Bytes,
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
        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_item = |hash: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: hash,
            },
            instantiation: 0,
        };

        // 1. Positive: single-init Cell Aggregate([b0..b3]) -> unsize &[u8; 4] -> &[u8] -> *const u8
        //    fuses directly into element stores with only 1 `_blk_get` (dst only).
        let f_cell_unsize = Func {
            item: mk_item(960),
            sig: Signature {
                arguments: vec![ptr_mut_u8, u8_ty, u8_ty, u8_ty, u8_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 5,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::from(vec![CellDef {
                ty: arr_u8_4,
                boxed: false,
                origin: OriginId(0),
            }]),
            values: IndexVec::from(vec![
                vdef(ptr_mut_u8),
                vdef(u8_ty),
                vdef(u8_ty),
                vdef(u8_ty),
                vdef(u8_ty),
                vdef(arr_u8_4),
                vdef(ref_arr_u8_4),
                vdef(ref_slice_u8),
                vdef(ptr_const_u8),
                vdef(usize_ty),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4)],
                plain_ops: vec![
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::CellAlloc(CellId(0)),
                    },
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
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::CellStore {
                            cell: CellId(0),
                            v: ValueId(5),
                        },
                    },
                    Op {
                        result: Some(ValueId(6)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Cell(CellId(0)),
                            path: Vec::new(),
                            mutable: false,
                        },
                    },
                    Op {
                        result: Some(ValueId(7)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(6),
                            from: ref_arr_u8_4,
                            to: ref_slice_u8,
                        },
                    },
                    Op {
                        result: Some(ValueId(8)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(7),
                            from: ref_slice_u8,
                            to: ptr_const_u8,
                        },
                    },
                    Op {
                        result: Some(ValueId(9)),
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
                            args: vec![ValueId(8), ValueId(0), ValueId(9)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };
        let js_cell_unsize = lower_fn("put_cell_unsize", &f_cell_unsize);
        assert_eq!(
            js_cell_unsize.matches("__rt._blk_get(").count(),
            1,
            "single-init Cell Aggregate unsize must skip src _blk_get:\n{js_cell_unsize}"
        );
        assert!(
            !js_cell_unsize.contains("while ("),
            "single-init Cell Aggregate must emit unrolled direct stores:\n{js_cell_unsize}"
        );

        // 2. Positive: `transmute::<u32, [u8; 4]>` -> unsize `&[u8]` -> Ident `ssa_fresh_src`
        //    omits src guard & `_blk_get` (only 1 `_blk_get` for dst).
        let f_transmute_ident = Func {
            item: mk_item(961),
            sig: Signature {
                arguments: vec![ptr_mut_u8, u32_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(ptr_mut_u8),
                vdef(u32_ty),
                vdef(arr_u8_4),
                vdef(ref_arr_u8_4),
                vdef(ref_slice_u8),
                vdef(ptr_const_u8),
                vdef(usize_ty),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Intrinsic {
                            name: transmute_name,
                            types: vec![u32_ty, arr_u8_4],
                            fallback: None,
                            args: vec![ValueId(1)],
                            track_caller: CallerLocation::None,
                        },
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Value(ValueId(2)),
                            path: Vec::new(),
                            mutable: false,
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(3),
                            from: ref_arr_u8_4,
                            to: ref_slice_u8,
                        },
                    },
                    Op {
                        result: Some(ValueId(5)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(4),
                            from: ref_slice_u8,
                            to: ptr_const_u8,
                        },
                    },
                    Op {
                        result: Some(ValueId(6)),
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
                            args: vec![ValueId(5), ValueId(0), ValueId(6)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };
        let js_transmute = lower_fn("put_u32_transmute", &f_transmute_ident);
        assert_eq!(
            js_transmute.matches("__rt._blk_get(").count(),
            1,
            "transmute([u8; 4]) Ident src must skip src _blk_get:\n{js_transmute}"
        );

        // 3. Positive: `dst = SliceView(p, n)` under RawByteDerefs unwraps `p` onto the guarded
        //    fast path (with `$es === undefined`), deferring `slice_from_parts` to the cold fallback.
        let f_dst_slice = Func {
            item: mk_item(962),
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
                vdef(ptr_const_u8),
                vdef(ptr_mut_u8),
                vdef(usize_ty),
                vdef(ptr_mut_slice_u8),
                vdef(ptr_mut_u8),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::SliceView {
                            ptr: ValueId(1),
                            len: ValueId(2),
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(3),
                            from: ptr_mut_slice_u8,
                            to: ptr_mut_u8,
                        },
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Intrinsic {
                            name: copy_name,
                            types: vec![u8_ty],
                            fallback: None,
                            args: vec![ValueId(0), ValueId(4), ValueId(2)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };
        let js_dst_slice = lower_fn("copy_dst_slice_unwrap", &f_dst_slice);
        assert!(
            js_dst_slice.contains(".$es === undefined"),
            "unwrapped dst SliceView must guard `$es === undefined` on hot path:\n{js_dst_slice}"
        );
        let sfp_pos = js_dst_slice
            .find("__rt.slice_from_parts(")
            .expect("cold fallback must retain slice_from_parts");
        let if_pos = js_dst_slice
            .find("if (")
            .expect("guarded copy must have fast-path if");
        assert!(
            sfp_pos > if_pos,
            "slice_from_parts must be deferred past the hot-path guard into fallback:\n{js_dst_slice}"
        );

        // 4. Negative: non-zero Offset(1) on fresh `[u8; 4]` MUST NOT drop src guard.
        let f_nonzero_off = Func {
            item: mk_item(963),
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
                vdef(ptr_mut_u8),
                vdef(u8_ty),
                vdef(u8_ty),
                vdef(u8_ty),
                vdef(u8_ty),
                vdef(arr_u8_4),
                vdef(ref_arr_u8_4),
                vdef(ptr_const_u8),
                vdef(usize_ty),
                vdef(ptr_const_u8),
                vdef(usize_ty),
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
                        kind: OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                    },
                    Op {
                        result: Some(ValueId(9)),
                        origin: OriginId(0),
                        kind: OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(7),
                            r: ValueId(8),
                            ty: ptr_const_u8,
                        },
                    },
                    Op {
                        result: Some(ValueId(10)),
                        origin: OriginId(0),
                        kind: OpKind::Const(ConstTree::Scalar { bits: 3, bytes: 4 }),
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Intrinsic {
                            name: copy_name,
                            types: vec![u8_ty],
                            fallback: None,
                            args: vec![ValueId(9), ValueId(0), ValueId(10)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };
        let js_nonzero_off = lower_fn("copy_nonzero_off", &f_nonzero_off);
        assert_eq!(
            js_nonzero_off.matches("__rt._blk_get(").count(),
            2,
            "non-zero offset src must fail closed and keep both dst and src guards:\n{js_nonzero_off}"
        );

        // 5. Negative: dynamic copy where dst slice len != count MUST NOT hoist slice_from_parts
        //    into `if (n > 0)`.
        let f_dst_len_mismatch = Func {
            item: mk_item(964),
            sig: Signature {
                arguments: vec![ptr_const_u8, ptr_mut_u8, usize_ty, usize_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 4,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(ptr_const_u8),
                vdef(ptr_mut_u8),
                vdef(usize_ty),
                vdef(usize_ty),
                vdef(ptr_mut_slice_u8),
                vdef(ptr_mut_u8),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::SliceView {
                            ptr: ValueId(1),
                            len: ValueId(3),
                        },
                    },
                    Op {
                        result: Some(ValueId(5)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(4),
                            from: ptr_mut_slice_u8,
                            to: ptr_mut_u8,
                        },
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Intrinsic {
                            name: copy_name,
                            types: vec![u8_ty],
                            fallback: None,
                            args: vec![ValueId(0), ValueId(5), ValueId(2)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };
        let js_mismatch = lower_fn("copy_dst_len_mismatch", &f_dst_len_mismatch);
        let sfp_pos_m = js_mismatch
            .find("__rt.slice_from_parts(")
            .expect("mismatch must call slice_from_parts");
        let if_pos_m = js_mismatch
            .find("if (")
            .expect("mismatch must have guard if");
        assert!(
            sfp_pos_m < if_pos_m,
            "mismatched dynamic slice len must keep slice_from_parts outside `if (n > 0)`:\n{js_mismatch}"
        );

        // Execute all positive + negative lowered functions in Node against the live shim!
        let script = format!(
            "{shim}\n{js_cell_unsize}\n{js_dst_slice}\n{js_nonzero_off}\n{js_mismatch}\n\
             const dst = __rt.t_alloc_ta_blk(16, 0);\n\
             put_cell_unsize({{ $b: dst.$b, $o: 2 }}, 0xaa, 0xbb, 0xcc, 0xdd);\n\
             if (dst.$b[2] !== 0xaa || dst.$b[5] !== 0xdd) throw new Error('cell unsize');\n\
             copy_nonzero_off({{ $b: dst.$b, $o: 8 }}, 10, 20, 30, 40);\n\
             if (dst.$b[8] !== 20 || dst.$b[9] !== 30 || dst.$b[10] !== 40) throw new Error('nonzero off');\n\
             const src = new Uint8Array([1, 2, 3, 4, 5, 6]);\n\
             copy_dst_slice_unwrap({{ $b: src, $o: 1 }}, {{ $b: dst.$b, $o: 0 }}, 4);\n\
             if (dst.$b[0] !== 2 || dst.$b[3] !== 5) throw new Error('dst slice fast');\n\
             // $es erased pointer must fall back cleanly to slice_from_parts + copy_nonoverlapping\n\
             const u32buf = new Uint32Array(2);\n\
             const erased = __rt.erase({{ $b: u32buf, $o: 0 }}, 4, 'u32');\n\
             copy_dst_slice_unwrap({{ $b: new Uint8Array([0x78, 0x56, 0x34, 0x12]), $o: 0 }}, erased, 4);\n\
             if (u32buf[0] !== 0x12345678) throw new Error('es fallback: ' + u32buf[0].toString(16));\n\
             // Mismatched slice len > 0 with count === 0 on scaled slot must STILL throw\n\
             let threw = false;\n\
             try {{ copy_dst_len_mismatch({{ $b: src, $o: 0 }}, {{ $b: u32buf, $o: 0, $s: 4 }}, 0, 4); }}\n\
             catch (e) {{ threw = true; }}\n\
             if (!threw) throw new Error('mismatch len > 0 on scaled slot must throw');\n\
             __rt.dealloc(dst, 16, 1);\n\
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

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end unit test verifying UninitSlice transparent-wrapper chain in RawByteDerefs and ProxyFree modes"
    )]
    fn uninit_slice_transparent_wrapper_chain_unwraps_into_cold_fallback_and_proxy_free() {
        use std::num::NonZeroU64;

        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::{HeapPlan, TypedHeapMode};
        use crate::jir::interns::Interns;
        use crate::jir::origin::{CallerLocation, OriginId};
        use crate::jir::repr::{
            Carrier, Func, Op, OpKind, Proj, RBlock, RTerm, Root, ValueDef, ValueId,
        };
        use crate::jir::semantic::{
            AbiSignature, Body, BodySemantic, CastKind, ConstTree, DefinitionId, FnBody, ItemId,
            Signature,
        };
        use crate::jir::summary::ItemSummary;
        use crate::jir::types::{
            AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
            PointerForm, TransparentField, TypeDescriptor, TypeId, TypeKind,
        };
        use crate::lower::js::{host, unsize};
        use crate::lower::{LowerInput, LoweringPhase, NestedClone, StrWireRepr};
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::opts::Profile;

        let mut interns = Interns::new();
        let copy_name = interns.intern_str("copy_nonoverlapping");
        let mu_name = interns.intern_str("MaybeUninit");
        let uninit_slice_name = interns.intern_str("UninitSlice");
        let val_field_name = interns.intern_str("value");
        let inner_field_name = interns.intern_str("0");

        let mk_desc = |id: u128, kind: TypeKind, size: u64| {
            let int = match &kind {
                TypeKind::Integer { signed, width } => Some(IntFacts {
                    signed: *signed,
                    width: *width,
                }),
                _ => None,
            };
            TypeDescriptor {
                id: TypeId(id),
                name: None,
                kind,
                layout: if size == u64::MAX {
                    LayoutFacts::unsized_layout(0, NonZeroU64::MIN)
                } else if size == 0 {
                    LayoutFacts::zst()
                } else {
                    LayoutFacts::sized(size, NonZeroU64::new(size.clamp(1, 8)).unwrap())
                },
                js: JsFacts {
                    int,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: TypeId(id),
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            }
        };
        let mk_ptr = |id: u128, pointee: TypeId, mutable: bool, form: PointerForm, sz: u64| {
            let mut d = mk_desc(id, TypeKind::RawPointer { pointee, mutable }, sz);
            d.js.pointer_form = Some(form);
            d
        };
        let mk_ref = |id: u128, pointee: TypeId, mutable: bool, form: PointerForm, sz: u64| {
            let mut d = mk_desc(id, TypeKind::Reference { pointee, mutable }, sz);
            d.js.pointer_form = Some(form);
            d
        };

        let unit = TypeId(1);
        let u8_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let ptr_const_u8 = TypeId(4);
        let ptr_mut_u8 = TypeId(5);
        let mu_u8 = TypeId(6);
        let ptr_mut_mu_u8 = TypeId(7);
        let slice_mu_u8 = TypeId(8);
        let ref_mut_slice_mu_u8 = TypeId(9);
        let ptr_mut_slice_mu_u8 = TypeId(10);
        let uninit_slice = TypeId(11);
        let ref_mut_uninit_slice = TypeId(12);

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
        interns
            .types
            .insert(mk_ptr(4, u8_ty, false, PointerForm::Slot, 4));
        interns
            .types
            .insert(mk_ptr(5, u8_ty, true, PointerForm::Slot, 4));

        let mut mu_d = mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: vec![u8_ty],
                kind: AdtKind::Union {
                    name: mu_name,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(inner_field_name),
                            ty: unit,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(val_field_name),
                            ty: u8_ty,
                            offset: 0,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            1,
        );
        mu_d.js.transparent = Some(TransparentField {
            field: 1,
            ty: u8_ty,
        });
        mu_d.js.peeled = u8_ty;
        mu_d.js.crosses_transparent_union = true;
        mu_d.js.byte_element = true;
        interns.types.insert(mu_d);

        interns
            .types
            .insert(mk_ptr(7, mu_u8, true, PointerForm::Slot, 4));
        let mut sl_mu_d = mk_desc(8, TypeKind::Slice(mu_u8), u64::MAX);
        sl_mu_d.js.is_indirect = true;
        interns.types.insert(sl_mu_d);
        interns
            .types
            .insert(mk_ref(9, slice_mu_u8, true, PointerForm::FatSlice, 8));
        interns
            .types
            .insert(mk_ptr(10, slice_mu_u8, true, PointerForm::FatSlice, 8));

        let mut us_d = mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: uninit_slice_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: slice_mu_u8,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            u64::MAX,
        );
        us_d.js.is_indirect = true;
        us_d.js.transparent = Some(TransparentField {
            field: 0,
            ty: slice_mu_u8,
        });
        us_d.js.peeled = slice_mu_u8;
        interns.types.insert(us_d);
        interns
            .types
            .insert(mk_ref(12, uninit_slice, true, PointerForm::FatSlice, 8));

        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 970,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![ptr_const_u8, ptr_mut_mu_u8, usize_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(ptr_const_u8),         // v0: src
                vdef(ptr_mut_mu_u8),        // v1: dst *mut MaybeUninit<u8>
                vdef(usize_ty),             // v2: cap_rem
                vdef(ref_mut_slice_mu_u8),  // v3: SliceView(&mut [MaybeUninit<u8>])
                vdef(ref_mut_uninit_slice), // v4: Cast(Transmute) -> &mut UninitSlice
                vdef(ref_mut_uninit_slice), // v5: BorrowView([Deref]) -> &mut UninitSlice
                vdef(ptr_mut_slice_mu_u8), // v6: RawView([Deref, Field(0)]) -> *mut [MaybeUninit<u8>]
                vdef(ptr_mut_u8),          // v7: Cast(PtrToPtr) -> *mut u8
                vdef(usize_ty),            // v8: Const(4)
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::SliceView {
                            ptr: ValueId(1),
                            len: ValueId(2),
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(3),
                            from: ref_mut_slice_mu_u8,
                            to: ref_mut_uninit_slice,
                        },
                    },
                    Op {
                        result: Some(ValueId(5)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Value(ValueId(4)),
                            path: vec![Proj::Deref],
                            mutable: true,
                        },
                    },
                    Op {
                        result: Some(ValueId(6)),
                        origin: OriginId(0),
                        kind: OpKind::RawView {
                            root: Root::Value(ValueId(5)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: slice_mu_u8,
                                },
                            ],
                            mutable: true,
                        },
                    },
                    Op {
                        result: Some(ValueId(7)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(6),
                            from: ptr_mut_slice_mu_u8,
                            to: ptr_mut_u8,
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
                            args: vec![ValueId(0), ValueId(7), ValueId(8)],
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };

        let lower_mode = |fn_name: &str, byte_views: ByteViewPlan, heap: &HeapPlan| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(fn_name), None);
            let js_name = JsName::new(fn_name.to_owned());
            let opts = crate::opts::Opts {
                optimizer: crate::opts::OptimizerConfig::on(),
                profile: Some(Profile::ReleaseSpeed),
                ..crate::opts::Opts::default()
            };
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
                phase: LoweringPhase::BuildOnly,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                byte_views,
                heap: Some(heap),
                nested_clone: NestedClone::default(),
                str_repr: StrWireRepr::Bytes,
                track_panic_unwind: false,
            };
            let verified = func
                .clone()
                .into_verified_carriers::<crate::jir::repr::AnyStage>(
                    input.table,
                    crate::opt::observed_carriers(&func),
                )
                .expect("valid func");
            jsast::stmt_to_string(
                &crate::lower::lower_func(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        // 1. RawByteDerefs: hot path guards `$es === undefined` and defers `slice_from_parts` +
        //    `byte_slice_ref` into the cold fallback past `if (`.
        let js_raw = lower_mode(
            "copy_uninit_raw",
            ByteViewPlan::RawByteDerefs,
            &HeapPlan::default(),
        );
        assert!(
            js_raw.contains(".$es === undefined"),
            "UninitSlice dst must guard `$es === undefined` on hot path:\n{js_raw}"
        );
        let if_pos = js_raw.find("if (").expect("must emit fast-path if");
        let sfp_pos = js_raw
            .find("__rt.slice_from_parts(")
            .expect("cold fallback must retain slice_from_parts");
        assert!(
            sfp_pos > if_pos,
            "UninitSlice slice_from_parts must be deferred past `if (`:\n{js_raw}"
        );
        if let Some(bsr_pos) = js_raw.find("__rt.byte_slice_ref(") {
            assert!(
                bsr_pos > if_pos,
                "UninitSlice byte_slice_ref must be deferred past `if (`:\n{js_raw}"
            );
        }

        // 2. ProxyFree + unregistered typed heap: `unwrap_copy_slice_view_arg` unwraps completely.
        let typed_heap = HeapPlan {
            typed_heap_enabled: true,
            typed_heap_mode: TypedHeapMode::Unregistered,
            ..HeapPlan::default()
        };
        let js_proxy_free = lower_mode(
            "copy_uninit_pf",
            ByteViewPlan::ProxyFreeElideScalar,
            &typed_heap,
        );
        assert!(
            !js_proxy_free.contains("__rt.sfp(")
                && !js_proxy_free.contains("__rt.slice_from_parts("),
            "ProxyFree UninitSlice must unwrap slice view completely:\n{js_proxy_free}"
        );

        // 3. Execute RawByteDerefs lowered code in Node (fast path + `$es` fallback).
        let script = format!(
            "{shim}\n{js_raw}\n\
             const dst = __rt.t_alloc_ta_blk(16, 0);\n\
             const src = new Uint8Array([0x11, 0x22, 0x33, 0x44]);\n\
             copy_uninit_raw({{ $b: src, $o: 0 }}, {{ $b: dst.$b, $o: 4 }}, 12);\n\
             if (dst.$b[4] !== 0x11 || dst.$b[5] !== 0x22 || dst.$b[6] !== 0x33 || dst.$b[7] !== 0x44)\n\
               throw new Error('uninit fast path mismatch');\n\
             const u32buf = new Uint32Array(2);\n\
             const erased = __rt.erase({{ $b: u32buf, $o: 0 }}, 4, 'u32');\n\
             copy_uninit_raw({{ $b: new Uint8Array([0x78, 0x56, 0x34, 0x12]), $o: 0 }}, erased, 8);\n\
             if (u32buf[0] !== 0x12345678) throw new Error('uninit es fallback: ' + u32buf[0].toString(16));\n\
             __rt.dealloc(dst, 16, 1);\n\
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

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end unit test covering u32::to_be_bytes, u16::to_le_bytes, u64::to_le_bytes cross-block fusion, and mutated-array fail-closed"
    )]
    fn transmute_and_cross_block_bytes_fuse_into_direct_stores_without_array_alloc() {
        use std::num::NonZeroU64;

        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::jir::interns::Interns;
        use crate::jir::origin::{CallerLocation, OriginId};
        use crate::jir::repr::{
            BlockTarget, FuncBuilder, OpKind, RCallee, RTerm, Root, SwitchCase,
        };
        use crate::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId,
            FnBody, ItemId, Signature,
        };
        use crate::jir::summary::ItemSummary;
        use crate::jir::types::{
            FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
            TypeDescriptor, TypeId, TypeKind,
        };
        use crate::lower::js::{host, unsize};
        use crate::lower::{LowerInput, LoweringPhase, NestedClone, StrWireRepr};
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::opts::Profile;

        const O: OriginId = OriginId(0);
        let mut interns = Interns::new();
        let copy_sym = interns.intern_str("copy_nonoverlapping");
        let bswap_sym = interns.intern_str("bswap");
        let grow_sym = interns.intern_str("grow_buf");

        let mk_desc = |id: u128, kind: TypeKind, size: u64| {
            let int = match &kind {
                TypeKind::Integer { signed, width } => Some(IntFacts {
                    signed: *signed,
                    width: *width,
                }),
                _ => None,
            };
            TypeDescriptor {
                id: TypeId(id),
                name: None,
                kind,
                layout: if size == u64::MAX {
                    LayoutFacts::unsized_layout(0, NonZeroU64::MIN)
                } else if size == 0 {
                    LayoutFacts::zst()
                } else {
                    LayoutFacts::sized(size, NonZeroU64::new(size.clamp(1, 8)).unwrap())
                },
                js: JsFacts {
                    int,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: TypeId(id),
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            }
        };
        let mk_arr = |id: u128, elem: TypeId, len: u64| {
            let mut d = mk_desc(
                id,
                TypeKind::Array {
                    element: elem,
                    length: len,
                },
                len,
            );
            d.js.is_indirect = true;
            d.js.needs_clone = true;
            d.js.fields = (0..len as u32)
                .map(|i| FieldDescriptor {
                    key: FieldKey::Index(i),
                    ty: elem,
                    offset: u64::from(i),
                })
                .collect();
            d
        };
        let mk_ref = |id: u128, pointee: TypeId, form: PointerForm, sz: u64| {
            let mut d = mk_desc(
                id,
                TypeKind::Reference {
                    pointee,
                    mutable: false,
                },
                sz,
            );
            d.js.pointer_form = Some(form);
            d
        };
        let mk_ptr = |id: u128, pointee: TypeId, mutable: bool, form: PointerForm, sz: u64| {
            let mut d = mk_desc(id, TypeKind::RawPointer { pointee, mutable }, sz);
            d.js.pointer_form = Some(form);
            d
        };

        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let u8_ty = TypeId(3);
        let u16_ty = TypeId(4);
        let u32_ty = TypeId(5);
        let u64_ty = TypeId(6);
        let usize_ty = TypeId(7);
        let ptr_const_u8 = TypeId(8);
        let ptr_mut_u8 = TypeId(9);
        let slice_u8 = TypeId(10);
        let ref_slice_u8 = TypeId(11);
        let arr2 = TypeId(12);
        let arr4 = TypeId(13);
        let arr8 = TypeId(14);
        let ref_arr2 = TypeId(15);
        let ref_arr4 = TypeId(16);
        let ref_arr8 = TypeId(17);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(2, TypeKind::Bool, 1));
        let mut u8_d = mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        );
        u8_d.js.byte_element = true;
        interns.types.insert(u8_d);
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            2,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            8,
        ));
        interns.types.insert(mk_desc(
            7,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        interns
            .types
            .insert(mk_ptr(8, u8_ty, false, PointerForm::Slot, 4));
        interns
            .types
            .insert(mk_ptr(9, u8_ty, true, PointerForm::Slot, 4));
        let mut sl_d = mk_desc(10, TypeKind::Slice(u8_ty), u64::MAX);
        sl_d.js.is_indirect = true;
        interns.types.insert(sl_d);
        interns
            .types
            .insert(mk_ref(11, slice_u8, PointerForm::FatSlice, 8));
        interns.types.insert(mk_arr(12, u8_ty, 2));
        interns.types.insert(mk_arr(13, u8_ty, 4));
        interns.types.insert(mk_arr(14, u8_ty, 8));
        interns.types.insert(mk_ref(15, arr2, PointerForm::Thin, 4));
        interns.types.insert(mk_ref(16, arr4, PointerForm::Thin, 4));
        interns.types.insert(mk_ref(17, arr8, PointerForm::Thin, 4));

        let mk_item = |hash: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: hash,
            },
            instantiation: 0,
        };
        let heap = HeapPlan::default();
        let lower_fn = |fn_name: &str, func: &Func| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(fn_name), None);
            let js_name = JsName::new(fn_name.to_owned());
            let opts = crate::opts::Opts {
                optimizer: crate::opts::OptimizerConfig::on(),
                profile: Some(Profile::ReleaseSpeed),
                ..crate::opts::Opts::default()
            };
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
                phase: LoweringPhase::BuildOnly,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                byte_views: ByteViewPlan::RawByteDerefs,
                heap: Some(&heap),
                nested_clone: NestedClone::default(),
                str_repr: StrWireRepr::Bytes,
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

        // 1. Positive: `u32::to_be_bytes` (`bswap` + `Cast(Transmute)`) in `bb0` BEFORE a reserve
        //    branch, with `copy_nonoverlapping` in post-merge `copy_bb` (cross-block fallback).
        let f_u32_be_branch = {
            let sig = Signature {
                arguments: vec![ptr_mut_u8, u32_ty, bool_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(mk_item(971), sig);
            let entry = FuncBuilder::ENTRY;
            let dst = b.param(ptr_mut_u8, O);
            let n = b.param(u32_ty, O);
            let has_cap = b.param(bool_ty, O);
            let grow_bb = b.block();
            let copy_bb = b.block();

            let swapped = b.op(
                entry,
                OpKind::Intrinsic {
                    name: bswap_sym,
                    types: vec![u32_ty],
                    fallback: None,
                    args: vec![n],
                    track_caller: CallerLocation::None,
                },
                u32_ty,
                O,
            );
            let arr = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: swapped,
                    from: u32_ty,
                    to: arr4,
                },
                arr4,
                O,
            );
            let arr_ref = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(arr),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_arr4,
                O,
            );
            let sl = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: arr_ref,
                    from: ref_arr4,
                    to: ref_slice_u8,
                },
                ref_slice_u8,
                O,
            );
            let src_ptr = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: sl,
                    from: ref_slice_u8,
                    to: ptr_const_u8,
                },
                ptr_const_u8,
                O,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: has_cap,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(0, grow_bb)],
                    default: BlockTarget::bare(copy_bb),
                },
            );
            let _ = b.op(
                grow_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(972),
                        link_name: grow_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                unit,
                O,
            );
            b.terminate(grow_bb, RTerm::Goto(BlockTarget::bare(copy_bb)));

            let c4 = b.op(
                copy_bb,
                OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
                usize_ty,
                O,
            );
            b.effect(
                copy_bb,
                OpKind::Intrinsic {
                    name: copy_sym,
                    types: vec![u8_ty],
                    fallback: None,
                    args: vec![src_ptr, dst, c4],
                    track_caller: CallerLocation::None,
                },
                O,
            );
            b.terminate(copy_bb, RTerm::Return(None));
            b.finish()
        };
        let js_u32_be = lower_fn("put_u32_be_branch", &f_u32_be_branch);
        assert_eq!(
            js_u32_be.matches("__rt._blk_get(").count(),
            1,
            "cross-block u32::to_be_bytes must skip src _blk_get:\n{js_u32_be}"
        );
        assert!(
            !js_u32_be.contains("while ("),
            "cross-block u32::to_be_bytes must emit direct byte stores:\n{js_u32_be}"
        );

        // 2. Positive: `u16::to_le_bytes` (`Cast(Transmute)`) inlines with zero `(a => [...])` IIFE.
        let f_u16_le = {
            let sig = Signature {
                arguments: vec![ptr_mut_u8, u16_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(mk_item(973), sig);
            let entry = FuncBuilder::ENTRY;
            let dst = b.param(ptr_mut_u8, O);
            let n = b.param(u16_ty, O);
            let arr = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: n,
                    from: u16_ty,
                    to: arr2,
                },
                arr2,
                O,
            );
            let arr_ref = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(arr),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_arr2,
                O,
            );
            let sl = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: arr_ref,
                    from: ref_arr2,
                    to: ref_slice_u8,
                },
                ref_slice_u8,
                O,
            );
            let src_ptr = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: sl,
                    from: ref_slice_u8,
                    to: ptr_const_u8,
                },
                ptr_const_u8,
                O,
            );
            let c2 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                usize_ty,
                O,
            );
            b.effect(
                entry,
                OpKind::Intrinsic {
                    name: copy_sym,
                    types: vec![u8_ty],
                    fallback: None,
                    args: vec![src_ptr, dst, c2],
                    track_caller: CallerLocation::None,
                },
                O,
            );
            b.terminate(entry, RTerm::Return(None));
            b.finish()
        };
        let js_u16_le = lower_fn("put_u16_le", &f_u16_le);
        assert!(
            !js_u16_le.contains("=>"),
            "u16::to_le_bytes must eliminate int_to_array arrow IIFE:\n{js_u16_le}"
        );
        assert_eq!(
            js_u16_le.matches("__rt._blk_get(").count(),
            1,
            "u16::to_le_bytes must skip src _blk_get:\n{js_u16_le}"
        );
        assert!(
            !js_u16_le.contains("while ("),
            "u16::to_le_bytes must emit direct byte stores:\n{js_u16_le}"
        );

        // 3. Positive: `u64::to_le_bytes` (`i64_pair` `Cast(Transmute)`) across a reserve branch.
        let f_u64_le_branch = {
            let sig = Signature {
                arguments: vec![ptr_mut_u8, u64_ty, bool_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(mk_item(974), sig);
            let entry = FuncBuilder::ENTRY;
            let dst = b.param(ptr_mut_u8, O);
            let n = b.param(u64_ty, O);
            let has_cap = b.param(bool_ty, O);
            let grow_bb = b.block();
            let copy_bb = b.block();

            let arr = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: n,
                    from: u64_ty,
                    to: arr8,
                },
                arr8,
                O,
            );
            let arr_ref = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(arr),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_arr8,
                O,
            );
            let sl = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: arr_ref,
                    from: ref_arr8,
                    to: ref_slice_u8,
                },
                ref_slice_u8,
                O,
            );
            let src_ptr = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: sl,
                    from: ref_slice_u8,
                    to: ptr_const_u8,
                },
                ptr_const_u8,
                O,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: has_cap,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(0, grow_bb)],
                    default: BlockTarget::bare(copy_bb),
                },
            );
            let _ = b.op(
                grow_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(975),
                        link_name: grow_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                unit,
                O,
            );
            b.terminate(grow_bb, RTerm::Goto(BlockTarget::bare(copy_bb)));

            let c8 = b.op(
                copy_bb,
                OpKind::Const(ConstTree::Scalar { bits: 8, bytes: 4 }),
                usize_ty,
                O,
            );
            b.effect(
                copy_bb,
                OpKind::Intrinsic {
                    name: copy_sym,
                    types: vec![u8_ty],
                    fallback: None,
                    args: vec![src_ptr, dst, c8],
                    track_caller: CallerLocation::None,
                },
                O,
            );
            b.terminate(copy_bb, RTerm::Return(None));
            b.finish()
        };
        let js_u64_le = lower_fn("put_u64_le_branch", &f_u64_le_branch);
        assert_eq!(
            js_u64_le.matches("__rt._blk_get(").count(),
            1,
            "cross-block u64::to_le_bytes must skip src _blk_get:\n{js_u64_le}"
        );
        assert!(
            !js_u64_le.contains("while ("),
            "cross-block u64::to_le_bytes must emit direct byte stores:\n{js_u64_le}"
        );

        // 4. Negative: mutated `[u8; 4]` (SetField) MUST fail closed and preserve mutated byte 0.
        let f_mut_arr = {
            let sig = Signature {
                arguments: vec![ptr_mut_u8, u8_ty, u8_ty, u8_ty, u8_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 5,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(mk_item(976), sig);
            let entry = FuncBuilder::ENTRY;
            let dst = b.param(ptr_mut_u8, O);
            let b0 = b.param(u8_ty, O);
            let b1 = b.param(u8_ty, O);
            let b2 = b.param(u8_ty, O);
            let b3 = b.param(u8_ty, O);
            let arr = b.op(
                entry,
                OpKind::Aggregate {
                    ty: arr4,
                    variant: 0,
                    active_field: None,
                    fields: vec![b0, b1, b2, b3],
                },
                arr4,
                O,
            );
            let zero = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                u8_ty,
                O,
            );
            b.effect(
                entry,
                OpKind::SetField {
                    base: arr,
                    variant: None,
                    field: 0,
                    v: zero,
                },
                O,
            );
            let arr_ref = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(arr),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_arr4,
                O,
            );
            let sl = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: arr_ref,
                    from: ref_arr4,
                    to: ref_slice_u8,
                },
                ref_slice_u8,
                O,
            );
            let src_ptr = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: sl,
                    from: ref_slice_u8,
                    to: ptr_const_u8,
                },
                ptr_const_u8,
                O,
            );
            let c4 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
                usize_ty,
                O,
            );
            b.effect(
                entry,
                OpKind::Intrinsic {
                    name: copy_sym,
                    types: vec![u8_ty],
                    fallback: None,
                    args: vec![src_ptr, dst, c4],
                    track_caller: CallerLocation::None,
                },
                O,
            );
            b.terminate(entry, RTerm::Return(None));
            b.finish()
        };
        let js_mut_arr = lower_fn("put_mutated_arr", &f_mut_arr);

        let script = format!(
            "{shim}\nfunction grow_buf() {{}}\n\
             {js_u32_be}\n{js_u16_le}\n{js_u64_le}\n{js_mut_arr}\n\
             const dst = __rt.t_alloc_ta_blk(32, 0);\n\
             put_u32_be_branch({{ $b: dst.$b, $o: 0 }}, 0x12345678, true);\n\
             if (dst.$b[0] !== 0x12 || dst.$b[1] !== 0x34 || dst.$b[2] !== 0x56 || dst.$b[3] !== 0x78)\n\
               throw new Error('u32 be fast: ' + Array.from(dst.$b.slice(0, 4)));\n\
             put_u32_be_branch({{ $b: dst.$b, $o: 4 }}, 0xdeadbeef, false);\n\
             if (dst.$b[4] !== 0xde || dst.$b[5] !== 0xad || dst.$b[6] !== 0xbe || dst.$b[7] !== 0xef)\n\
               throw new Error('u32 be grow: ' + Array.from(dst.$b.slice(4, 8)));\n\
             put_u16_le({{ $b: dst.$b, $o: 8 }}, 0x1234);\n\
             if (dst.$b[8] !== 0x34 || dst.$b[9] !== 0x12)\n\
               throw new Error('u16 le: ' + Array.from(dst.$b.slice(8, 10)));\n\
             put_u64_le_branch({{ $b: dst.$b, $o: 10 }}, BigInt('0x0102030405060708'), true);\n\
             for (let i = 0; i < 8; i++) {{\n\
               if (dst.$b[10 + i] !== 8 - i) throw new Error('u64 le byte ' + i + ': ' + dst.$b[10 + i]);\n\
             }}\n\
             put_mutated_arr({{ $b: dst.$b, $o: 20 }}, 0xaa, 0xbb, 0xcc, 0xdd);\n\
             if (dst.$b[20] !== 0 || dst.$b[21] !== 0xbb || dst.$b[22] !== 0xcc || dst.$b[23] !== 0xdd)\n\
               throw new Error('mutated arr: ' + Array.from(dst.$b.slice(20, 24)));\n\
             __rt.dealloc(dst, 32, 1);\n\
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

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers Tier-A NativeVec<i32> fallback elision across ReleaseSpeed/ReleaseSize, Node execution, and all fail-closed negatives"
    )]
    fn tier_a_native_vec_copy_elides_fallback_and_fails_closed() {
        use mires_jir_ssa::repr::{FuncBuilder, Proj, RCallee};
        use mires_object::jir::semantic::{CallSemantic, StandardOperation};
        use mires_object::jir::types::{
            AdtKind, AdtMeta, AllocatorIdentity, FieldDescriptor, FieldKey, LayoutFacts,
            RepresentationCandidate,
        };

        let mut interns = Interns::new();
        let copy_sym = interns.intern_str("copy_nonoverlapping");
        let as_mut_ptr_sym = interns.intern_str("mires_vec_as_mut_ptr");
        let as_slice_sym = interns.intern_str("mires_vec_as_slice");
        let index_slice_sym = interns.intern_str("slice_range_to_inclusive");
        let vec_name = interns.intern_str("Vec");
        let struct_name = interns.intern_str("Holder");

        const O: OriginId = OriginId(0);
        let unit = TypeId(1);
        let i32_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let ptr_const_i32 = TypeId(4);
        let ptr_mut_i32 = TypeId(5);
        let slice_i32 = TypeId(6);
        let ref_slice_i32 = TypeId(7);
        let raw_slice_i32 = TypeId(8);
        let vec_i32 = TypeId(9);
        let ref_vec_i32 = TypeId(10);
        let ref_mut_vec_i32 = TypeId(11);
        let u32_ty = TypeId(12);
        let slice_u32 = TypeId(13);
        let ref_slice_u32 = TypeId(14);
        let holder_ty = TypeId(15);
        let ref_holder = TypeId(16);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        let mk_slot_ptr = |id: u128, pointee: TypeId, mutable: bool| {
            let mut d = mk_desc(id, TypeKind::RawPointer { pointee, mutable }, 4);
            d.js.pointer_form = Some(PointerForm::Slot);
            d
        };
        interns.types.insert(mk_slot_ptr(4, i32_ty, false));
        interns.types.insert(mk_slot_ptr(5, i32_ty, true));

        let mut sl = mk_desc(6, TypeKind::Slice(i32_ty), 0);
        sl.js.is_indirect = true;
        sl.js.needs_clone = true;
        sl.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap());
        interns.types.insert(sl);

        let mut rsl = mk_desc(
            7,
            TypeKind::Reference {
                pointee: slice_i32,
                mutable: false,
            },
            8,
        );
        rsl.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(rsl);

        let mut raw_sl = mk_desc(
            8,
            TypeKind::RawPointer {
                pointee: slice_i32,
                mutable: false,
            },
            8,
        );
        raw_sl.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(raw_sl);

        let mut vdesc = mk_desc(
            9,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 801,
                },
                args: vec![i32_ty],
                kind: AdtKind::Struct {
                    name: vec_name,
                    fields: Vec::new(),
                },
                meta: AdtMeta {
                    candidate: RepresentationCandidate::Vec,
                    allocator: AllocatorIdentity::Global,
                    ..AdtMeta::default()
                },
            },
            12,
        );
        vdesc.js.is_indirect = true;
        vdesc.js.needs_clone = true;
        interns.types.insert(vdesc);

        for (id, mutable) in [(10, false), (11, true)] {
            let mut r = mk_desc(
                id,
                TypeKind::Reference {
                    pointee: vec_i32,
                    mutable,
                },
                4,
            );
            r.js.pointer_form = Some(PointerForm::Thin);
            interns.types.insert(r);
        }

        interns.types.insert(mk_desc(
            12,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        let mut sl_u32 = mk_desc(13, TypeKind::Slice(u32_ty), 0);
        sl_u32.js.is_indirect = true;
        sl_u32.js.needs_clone = true;
        sl_u32.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap());
        interns.types.insert(sl_u32);
        let mut rsl_u32 = mk_desc(
            14,
            TypeKind::Reference {
                pointee: slice_u32,
                mutable: false,
            },
            8,
        );
        rsl_u32.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(rsl_u32);

        let mut hdesc = mk_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 802,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: struct_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: i32_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            4,
        );
        hdesc.js.is_indirect = true;
        hdesc.js.fields = vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: i32_ty,
            offset: 0,
        }];
        interns.types.insert(hdesc);
        let mut rh = mk_desc(
            16,
            TypeKind::Reference {
                pointee: holder_ty,
                mutable: false,
            },
            4,
        );
        rh.js.pointer_form = Some(PointerForm::Thin);
        interns.types.insert(rh);

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 1,
        };
        let tier_a_heap = HeapPlan {
            typed_heap_enabled: true,
            native_vec_enabled: true,
            raw_alloc_reachable: false,
            non_rc_raw_alloc_reachable: false,
            any_boxed: false,
            all_non_adt_boxed: false,
            all_adts_boxed: false,
            ..HeapPlan::default()
        };

        let lower = |name: &str,
                     func: &Func,
                     heap: &HeapPlan,
                     byte_views: ByteViewPlan,
                     profile: Profile|
         -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
            let opts = crate::opts::Opts {
                optimizer: crate::opts::OptimizerConfig::on(),
                profile: Some(profile),
                ..crate::opts::Opts::default()
            };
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
                phase: crate::lower::LoweringPhase::BuildOnly,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                byte_views,
                heap: Some(heap),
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
                .expect("test func must verify");
            jsast::stmt_to_string(
                &crate::lower::lower_func(&input, &verified)
                    .expect("lower_func failed")
                    .decl,
            )
        };

        // 1. Positive: `NativeVec<i32>` dst + `&positions[..=cursor]` (`Call -> RawView([Deref]) ->
        //    Cast(*const [i32] -> *const i32)`) src.
        let f_subslice_to_vec = {
            let sig = Signature {
                arguments: vec![ref_vec_i32, ref_mut_vec_i32, usize_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(mk_item(980), sig);
            let e = FuncBuilder::ENTRY;
            let src_vec = b.param(ref_vec_i32, O);
            let dst_vec = b.param(ref_mut_vec_i32, O);
            let n = b.param(usize_ty, O);
            let full_sl = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(981),
                        link_name: as_slice_sym,
                    },
                    args: vec![src_vec],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                },
                ref_slice_i32,
                O,
            );
            let sub_sl = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(982),
                        link_name: index_slice_sym,
                    },
                    args: vec![full_sl, n],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                ref_slice_i32,
                O,
            );
            let raw_sl_v = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(sub_sl),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                raw_slice_i32,
                O,
            );
            let src_ptr = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_sl_v,
                    from: raw_slice_i32,
                    to: ptr_const_i32,
                },
                ptr_const_i32,
                O,
            );
            let dst_ptr = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(983),
                        link_name: as_mut_ptr_sym,
                    },
                    args: vec![dst_vec],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                },
                ptr_mut_i32,
                O,
            );
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: copy_sym,
                    types: vec![i32_ty],
                    fallback: None,
                    args: vec![src_ptr, dst_ptr, n],
                    track_caller: CallerLocation::None,
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };

        let js_speed = lower(
            "copy_speed",
            &f_subslice_to_vec,
            &tier_a_heap,
            ByteViewPlan::ProxyFreeElideScalar,
            Profile::ReleaseSpeed,
        );
        assert!(
            !js_speed.contains("__rt.copy_nonoverlapping("),
            "Tier-A NativeVec<i32> copy must elide __rt.copy_nonoverlapping in ReleaseSpeed:\n{js_speed}"
        );
        assert!(
            !js_speed.contains(".$s"),
            "Tier-A NativeVec<i32> copy must not emit .$s scale guard:\n{js_speed}"
        );
        assert!(
            js_speed.contains(".subarray(") && js_speed.contains("while ("),
            "ReleaseSpeed elided copy must keep bulk .set + fallback while loop:\n{js_speed}"
        );

        let js_size = lower(
            "copy_size",
            &f_subslice_to_vec,
            &tier_a_heap,
            ByteViewPlan::ProxyFreeElideScalar,
            Profile::ReleaseSize,
        );
        assert!(
            !js_size.contains("__rt.copy_nonoverlapping("),
            "Tier-A NativeVec<i32> copy must elide __rt.copy_nonoverlapping in ReleaseSize:\n{js_size}"
        );
        assert!(
            js_size.contains("while (") && !js_size.contains(".subarray("),
            "ReleaseSize elided copy must emit compact while loop only:\n{js_size}"
        );

        // Execute both ReleaseSpeed and ReleaseSize outputs in Node over TypedArray & JS Array.
        let script = format!(
            "{shim}\n\
             function slice_range_to_inclusive(sl, n) {{ return {{ $b: sl.$b, $o: sl.$o + 1, $l: n }}; }}\n\
             {js_speed}\n{js_size}\n\
             const taSrc = {{ buf: new Int32Array(80), len: 80 }};\n\
             for (let i = 0; i < 80; i++) taSrc.buf[i] = (i - 20) * 7;\n\
             const arrSrc = {{ buf: Array.from(taSrc.buf), len: 80 }};\n\
             for (const [fn, label] of [[copy_speed, 'speed'], [copy_size, 'size']]) {{\n\
               for (const [src, kind] of [[taSrc, 'ta'], [arrSrc, 'arr']]) {{\n\
                 for (const n of [0, 1, 5, 32, 64]) {{\n\
                   const dst = {{ buf: new Int32Array(80), len: 80 }};\n\
                   fn(src, dst, n);\n\
                   for (let i = 0; i < n; i++) {{\n\
                     if (dst.buf[i] !== src.buf[i + 1]) throw new Error(label + '/' + kind + '/' + n + '@' + i);\n\
                   }}\n\
                   if (dst.buf[n] !== 0) throw new Error('overwrite ' + label + '/' + kind + '/' + n);\n\
                 }}\n\
               }}\n\
             }}\n\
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

        // 2. Negative: `raw_alloc_reachable == true` MUST keep `__rt.copy_nonoverlapping`.
        let mut raw_alloc_heap = tier_a_heap.clone();
        raw_alloc_heap.raw_alloc_reachable = true;
        let js_raw_alloc = lower(
            "copy_raw_alloc",
            &f_subslice_to_vec,
            &raw_alloc_heap,
            ByteViewPlan::ProxyFreeElideScalar,
            Profile::ReleaseSpeed,
        );
        assert!(
            js_raw_alloc.contains("__rt.copy_nonoverlapping("),
            "raw_alloc_reachable == true must retain __rt.copy_nonoverlapping:\n{js_raw_alloc}"
        );

        // 3. Negative: `raw_byte_derefs() == true` MUST keep `__rt.copy_nonoverlapping`.
        let js_raw_bv = lower(
            "copy_raw_bv",
            &f_subslice_to_vec,
            &tier_a_heap,
            ByteViewPlan::RawByteDerefs,
            Profile::ReleaseSpeed,
        );
        assert!(
            js_raw_bv.contains("__rt.copy_nonoverlapping("),
            "raw_byte_derefs() == true must retain __rt.copy_nonoverlapping:\n{js_raw_bv}"
        );

        // 4. Negative: unknown `*const i32` raw pointer parameter (both direct and via SliceView)
        //    MUST keep `__rt.copy_nonoverlapping`.
        let f_unknown_ptr = {
            let sig = Signature {
                arguments: vec![ptr_const_i32, ref_mut_vec_i32, usize_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(mk_item(984), sig);
            let e = FuncBuilder::ENTRY;
            let raw_src = b.param(ptr_const_i32, O);
            let dst_vec = b.param(ref_mut_vec_i32, O);
            let n = b.param(usize_ty, O);
            let sv = b.op(
                e,
                OpKind::SliceView {
                    ptr: raw_src,
                    len: n,
                },
                ref_slice_i32,
                O,
            );
            let src_ptr = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: sv,
                    from: ref_slice_i32,
                    to: ptr_const_i32,
                },
                ptr_const_i32,
                O,
            );
            let dst_ptr = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(985),
                        link_name: as_mut_ptr_sym,
                    },
                    args: vec![dst_vec],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                },
                ptr_mut_i32,
                O,
            );
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: copy_sym,
                    types: vec![i32_ty],
                    fallback: None,
                    args: vec![src_ptr, dst_ptr, n],
                    track_caller: CallerLocation::None,
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };
        let js_unknown = lower(
            "copy_unknown_ptr",
            &f_unknown_ptr,
            &tier_a_heap,
            ByteViewPlan::ProxyFreeElideScalar,
            Profile::ReleaseSpeed,
        );
        assert!(
            js_unknown.contains("__rt.copy_nonoverlapping("),
            "unknown *const i32 param (even via SliceView) must retain __rt.copy_nonoverlapping:\n{js_unknown}"
        );

        // 5. Negative: cross-signed `&[u32] -> *const i32` and struct-field `&raw const holder.0`
        //    MUST keep `__rt.copy_nonoverlapping`.
        let f_cross_sign = {
            let sig = Signature {
                arguments: vec![ref_slice_u32, ref_mut_vec_i32, usize_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(mk_item(986), sig);
            let e = FuncBuilder::ENTRY;
            let src_u32 = b.param(ref_slice_u32, O);
            let dst_vec = b.param(ref_mut_vec_i32, O);
            let n = b.param(usize_ty, O);
            let src_ptr = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: src_u32,
                    from: ref_slice_u32,
                    to: ptr_const_i32,
                },
                ptr_const_i32,
                O,
            );
            let dst_ptr = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(987),
                        link_name: as_mut_ptr_sym,
                    },
                    args: vec![dst_vec],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                },
                ptr_mut_i32,
                O,
            );
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: copy_sym,
                    types: vec![i32_ty],
                    fallback: None,
                    args: vec![src_ptr, dst_ptr, n],
                    track_caller: CallerLocation::None,
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };
        let js_cross_sign = lower(
            "copy_cross_sign",
            &f_cross_sign,
            &tier_a_heap,
            ByteViewPlan::ProxyFreeElideScalar,
            Profile::ReleaseSpeed,
        );
        assert!(
            js_cross_sign.contains("__rt.copy_nonoverlapping("),
            "cross-signed &[u32] -> *const i32 copy must retain __rt.copy_nonoverlapping:\n{js_cross_sign}"
        );

        let f_struct_field = {
            let sig = Signature {
                arguments: vec![ref_holder, ref_mut_vec_i32, usize_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(mk_item(988), sig);
            let e = FuncBuilder::ENTRY;
            let holder = b.param(ref_holder, O);
            let dst_vec = b.param(ref_mut_vec_i32, O);
            let n = b.param(usize_ty, O);
            let src_ptr = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(holder),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: i32_ty,
                        },
                    ],
                    mutable: false,
                },
                ptr_const_i32,
                O,
            );
            let dst_ptr = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(989),
                        link_name: as_mut_ptr_sym,
                    },
                    args: vec![dst_vec],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                },
                ptr_mut_i32,
                O,
            );
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: copy_sym,
                    types: vec![i32_ty],
                    fallback: None,
                    args: vec![src_ptr, dst_ptr, n],
                    track_caller: CallerLocation::None,
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };
        let js_field = lower(
            "copy_struct_field",
            &f_struct_field,
            &tier_a_heap,
            ByteViewPlan::ProxyFreeElideScalar,
            Profile::ReleaseSpeed,
        );
        assert!(
            js_field.contains("__rt.copy_nonoverlapping("),
            "struct field pointer copy must retain __rt.copy_nonoverlapping:\n{js_field}"
        );
    }

    #[test]
    fn const_one_and_zero_copy_inline_without_copy_shim_and_respect_per_component_guards() {
        use mires_jir_ssa::repr::FuncBuilder;

        const O: OriginId = OriginId(0);
        let mut interns = Interns::new();
        // Verify an unrelated `"__proto__"` string literal in CGU `interns` does NOT block
        // 1-element copy inlining (fallback uses `__rt._put` for unknown-offset direct slots).
        let _unrelated_proto = interns.intern_str("__proto__");
        let copy_nonoverlap_sym = interns.intern_str("copy_nonoverlapping");
        let copy_sym = interns.intern_str("copy");

        let unit = TypeId(1);
        let i32_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let ptr_const_i32 = TypeId(4);
        let ptr_mut_i32 = TypeId(5);
        let ref_i32 = TypeId(6);
        let ref_mut_i32 = TypeId(7);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        let mk_ptr = |id: u128, kind: TypeKind| {
            let mut d = mk_desc(id, kind, 4);
            d.js.pointer_form = Some(PointerForm::Slot);
            d
        };
        interns.types.insert(mk_ptr(
            4,
            TypeKind::RawPointer {
                pointee: i32_ty,
                mutable: false,
            },
        ));
        interns.types.insert(mk_ptr(
            5,
            TypeKind::RawPointer {
                pointee: i32_ty,
                mutable: true,
            },
        ));
        interns.types.insert(mk_ptr(
            6,
            TypeKind::Reference {
                pointee: i32_ty,
                mutable: false,
            },
        ));
        interns.types.insert(mk_ptr(
            7,
            TypeKind::Reference {
                pointee: i32_ty,
                mutable: true,
            },
        ));

        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let opts = crate::opts::Opts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSize),
            ..crate::opts::Opts::default()
        };

        let build_copy = |sym: mires_object::jir::StrId, count: u128, hash: u64| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_i32, ref_mut_i32],
                    result: unit,
                },
            );
            let e = FuncBuilder::ENTRY;
            let src_ref = b.param(ref_i32, O);
            let dst_ref = b.param(ref_mut_i32, O);
            let src = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: src_ref,
                    from: ref_i32,
                    to: ptr_const_i32,
                },
                ptr_const_i32,
                O,
            );
            let dst = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: dst_ref,
                    from: ref_mut_i32,
                    to: ptr_mut_i32,
                },
                ptr_mut_i32,
                O,
            );
            let n = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: count,
                    bytes: 4,
                }),
                usize_ty,
                O,
            );
            let n_copy = b.op(e, OpKind::Copy(n), usize_ty, O);
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: sym,
                    types: vec![i32_ty],
                    fallback: None,
                    args: vec![src, dst, n_copy],
                    track_caller: CallerLocation::None,
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };

        let lower_one =
            |name: &str, func: &Func, byte_views: ByteViewPlan, has_int_to_ptr: bool| {
                let js_name = JsName::new(name.to_owned());
                let summary = ItemSummary::synthetic_available(JsName::from(name), None);
                let dummy_body = Body::Function(FnBody {
                    item: func.item,
                    signature: func.sig.clone(),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
                // Global heap has non-Rc raw allocs enabled (BlkRegistered), yet our component is
                // pure World1Managed so per-component inlining must still fire.
                let heap = HeapPlan {
                    non_rc_raw_alloc_reachable: true,
                    ..HeapPlan::default()
                };
                let input = LowerInput {
                    name: &js_name,
                    body: crate::item::BodyRef::Decoded(&dummy_body),
                    origins: None,
                    interns: &interns,
                    table: &interns.types,
                    summary: &summary,
                    opts: &opts,
                    items: &items,
                    drop_glue: host::EMPTY_DROP_GLUE,
                    vtables: &vtables,
                    byte_views,
                    heap: Some(&heap),
                    str_repr: crate::lower::StrWireRepr::Bytes,
                    phase: crate::lower::LoweringPhase::BuildOnly,
                    call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                    track_panic_unwind: false,
                    nested_clone: NestedClone::default(),
                };
                let verified = func
                    .clone()
                    .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                    .expect("func verifies")
                    .into_abi_rewritten_unchanged();
                let plans = crate::lower::LowerPassPlans {
                    has_int_to_ptr,
                    ..crate::lower::LowerPassPlans::default()
                };
                let lowered = crate::lower::lower_func_with_pass_plans(&input, &verified, plans)
                    .expect("lowers");
                jsast::stmt_to_string(&lowered.decl)
            };

        let f_nonoverlap_1 = build_copy(copy_nonoverlap_sym, 1, 1001);
        let js_nonoverlap_1 = lower_one(
            "copy_nonoverlap_1",
            &f_nonoverlap_1,
            ByteViewPlan::ProxyFreeElideScalar,
            false,
        );
        assert!(
            !js_nonoverlap_1.contains("__rt.copy_nonoverlapping("),
            "constant 1-element copy_nonoverlapping must inline without shim:\n{js_nonoverlap_1}"
        );

        let f_overlap_1 = build_copy(copy_sym, 1, 1002);
        let js_overlap_1 = lower_one(
            "copy_overlap_1",
            &f_overlap_1,
            ByteViewPlan::ProxyFreeElideScalar,
            false,
        );
        assert!(
            !js_overlap_1.contains("__rt.copy("),
            "constant 1-element overlapping copy must inline without shim:\n{js_overlap_1}"
        );

        let f_zero = build_copy(copy_nonoverlap_sym, 0, 1003);
        let js_zero = lower_one(
            "copy_zero",
            &f_zero,
            ByteViewPlan::ProxyFreeElideScalar,
            false,
        );
        assert!(
            !js_zero.contains("__rt.copy_nonoverlapping("),
            "constant 0-element copy_nonoverlapping must lower as no-op:\n{js_zero}"
        );

        // Negative: raw byte derefs + int_to_ptr must retain `__rt.copy_nonoverlapping`.
        let js_guard = lower_one(
            "copy_nonoverlap_1_full",
            &f_nonoverlap_1,
            ByteViewPlan::RawByteDerefs,
            true,
        );
        assert!(
            js_guard.contains("__rt.copy_nonoverlapping("),
            "1-element copy must retain shim when byte views / int_to_ptr are active:\n{js_guard}"
        );
    }
}
