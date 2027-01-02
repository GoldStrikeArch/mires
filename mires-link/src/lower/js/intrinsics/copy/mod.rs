//! Bulk memory copy, TypedArray inline copy, and local scalar byte-copy intrinsic lowerings.

mod fresh_array;
mod guarded_byte;
mod local_scalar;
mod slot_analysis;
mod ta_copy;

#[cfg(test)]
mod tests;

use mires_jir_ssa::repr::{OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::index_vec::Idx;
use mires_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, ConstTree, StandardOperation};
use mires_object::jir::types::{
    AdtKind, FloatWidth, IntWidth, PointerForm, RepresentationCandidate, TypeId, TypeKind,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::{shim_call, value, JsCx, Res};
use super::{Intrinsic, Outcome};

pub(super) use local_scalar::try_lower_local_scalar_byte_copy;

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
        let src_world = self.cx.ptr_world_of_val(src_val);
        let dst_world = self.cx.ptr_world_of_val(dst_val);
        let both_w2 = dst_world.is_world2_linear() && src_world.is_world2_linear();
        if both_w2 {
            let (dst, src, count) = (self.arg(target)?, self.arg(source)?, self.arg(2)?);
            let dst = super::super::ptr::PtrOperand::with_val(self.cx, dst, dst_val);
            let src = super::super::ptr::PtrOperand::with_val(self.cx, src, src_val);
            return Ok(Outcome::Done(self.cx.ptr_copy_val(
                pointee,
                dst,
                src,
                count,
                overlapping,
                count_is_one,
            )));
        }
        let any_w2_involved = dst_world.is_world2_linear()
            || src_world.is_world2_linear()
            || dst_world.needs_w2_guard()
            || src_world.needs_w2_guard();
        if !volatile && any_w2_involved && self.is_w2_typed_copy_pointee(pointee, count_is_one) {
            return self.lower_w2_typed_copy(pointee, source, target, count_is_one, overlapping);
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
        if !volatile && overlapping {
            if let Some(outcome) = self.try_lower_vec_move_shift_copy(
                source,
                target,
                pointee,
                &dst,
                &src,
                count_is_one,
            )? {
                return Ok(outcome);
            }
        }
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
        let dst = super::super::ptr::PtrOperand::with_val(self.cx, dst, dst_val);
        let src = super::super::ptr::PtrOperand::with_val(self.cx, src, src_val);
        Ok(Outcome::Done(self.cx.ptr_copy_val(
            pointee,
            dst,
            src,
            count,
            overlapping,
            count_is_one,
        )))
    }

    /// Whether a cross-world or W2-guarded `copy`/`copy_nonoverlapping` on `pointee` should lower
    /// through typed element read/write (handling arbitrary-stride W2-POD structs like 19-byte
    /// packed headers, byte arrays, `f32`/`f64`, and signed integers without hitting `_w2.copy`'s
    /// 1/2/4/8 unsigned-stride assumptions). Bulk `u8` (`!count_is_one`) stays on `ptr_copy_val` so
    /// `_w2.copy` uses fast `Uint8Array.set(subarray)`, and `bool` stays on `ptr_copy_val` so its
    /// `-1` sentinel preserves untyped raw bytes across World-1/World-2 instead of coercing `!== 0`.
    fn is_w2_typed_copy_pointee(&self, pointee: TypeId, count_is_one: bool) -> bool {
        let table = self.cx.table;
        if table.is_zst(pointee) || self.cx.soa_layout(pointee).is_some() {
            return false;
        }
        if super::super::place::is_w2_pod_aggregate(table, pointee) {
            return true;
        }
        let peeled = table.peeled(pointee);
        if table.is_indirect(peeled) {
            return false;
        }
        match value::kind(table, peeled) {
            Some(TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            }) => count_is_one,
            Some(
                TypeKind::Char
                | TypeKind::Float(FloatWidth::F32 | FloatWidth::F64)
                | TypeKind::Integer {
                    width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32 | IntWidth::W64,
                    ..
                },
            ) => true,
            _ => false,
        }
    }

    fn lower_w2_typed_copy(
        &mut self,
        pointee: TypeId,
        source: usize,
        target: usize,
        count_is_one: bool,
        overlapping: bool,
    ) -> Res<Outcome> {
        let src_val = self.args.get(source).copied();
        let dst_val = self.args.get(target).copied();
        let src_world = self.cx.ptr_world_of_val(src_val);
        let dst_world = self.cx.ptr_world_of_val(dst_val);
        if count_is_one {
            let (dst, src) = (self.arg(target)?, self.arg(source)?);
            let mut stmts = Vec::new();
            let src_elem = if src_val.is_some_and(|v| self.cx.is_direct_ref_copy_cast(v)) {
                src
            } else {
                self.cx.deref_read_val(pointee, src, src_val)
            };
            let val = if self.cx.table.needs_clone(pointee)
                && !dst_world.is_world2_linear()
                && !src_world.is_world2_linear()
            {
                let (bind, tmp) = self.cx.temp(src_elem);
                stmts.push(bind);
                self.cx.clone_value(pointee, tmp)
            } else if overlapping || !jsast::is_droppable(&dst) {
                let (bind, tmp) = self.cx.temp(src_elem);
                stmts.push(bind);
                tmp
            } else {
                src_elem
            };
            stmts.extend(self.cx.deref_write_val(pointee, dst, dst_val, val)?);
            return Ok(Outcome::Done(stmts));
        }
        let (dst, src, count) = (self.arg(target)?, self.arg(source)?, self.arg(2)?);
        let size = value::size_of(self.cx.table, pointee).unwrap_or(1);
        let mut stmts = Vec::new();
        let d = self.cx.bind_atom(&mut stmts, dst).into_expr();
        let s = self.cx.bind_atom(&mut stmts, src).into_expr();
        let n = self.cx.bind_atom(&mut stmts, count).into_expr();

        let step_ptr =
            |base: &Expr, idx: &Expr, world: crate::analysis::ptr_world::PtrWorldKind| {
                let byte_delta = if size == 1 {
                    idx.clone()
                } else {
                    jsast::call(
                        jsast::member(jsast::id("Math"), "imul"),
                        vec![idx.clone(), jsast::num(size as f64)],
                    )
                };
                let w2_step = jsast::binary(
                    BinOp::UShr,
                    jsast::binary(BinOp::Add, base.clone(), byte_delta),
                    jsast::num(0),
                );
                let w1_step = shim_call(
                    ShimHelper::Offset,
                    vec![base.clone(), idx.clone(), jsast::num(size as f64)],
                );
                if world.is_world2_linear() {
                    w2_step
                } else if world.needs_w2_guard() {
                    jsast::cond(super::super::JsCx::world2_ptr_guard(base), w2_step, w1_step)
                } else {
                    w1_step
                }
            };

        let idx_name = self.cx.alloc_temp();
        let idx_id = jsast::id(idx_name.clone());
        let s_i = step_ptr(&s, &idx_id, src_world);
        let d_i = step_ptr(&d, &idx_id, dst_world);
        let elem_read = if src_world.is_world2_linear() {
            self.cx
                .try_emit_world2_scalar_read_val(pointee, &s_i, None, true)
                .unwrap_or_else(|| self.cx.deref_read_val(pointee, s_i, None))
        } else {
            self.cx.deref_read_val(pointee, s_i, None)
        };
        let (bind_v, v_id) = self.cx.temp(elem_read);
        let mut loop_body = vec![bind_v];
        if dst_world.is_world2_linear() {
            if let Some(w_stmts) = self
                .cx
                .try_emit_world2_scalar_write_val(pointee, &d_i, None, &v_id, true)
            {
                loop_body.extend(w_stmts);
            } else {
                loop_body.extend(self.cx.deref_write_val(pointee, d_i, None, v_id)?);
            }
        } else {
            loop_body.extend(self.cx.deref_write_val(pointee, d_i, None, v_id)?);
        }
        loop_body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(idx_name.clone()),
            jsast::binary(BinOp::Add, idx_id.clone(), jsast::num(1)),
        ));
        let disjoint_loop = vec![
            jsast::let_(idx_name, jsast::num(0)),
            jsast::while_(jsast::binary(BinOp::Lt, idx_id, n.clone()), loop_body),
        ];

        let provably_disjoint = (src_world.is_world2_linear() && !dst_world.needs_w2_guard())
            || (dst_world.is_world2_linear() && !src_world.needs_w2_guard());
        if provably_disjoint {
            stmts.extend(disjoint_loop);
            return Ok(Outcome::Done(stmts));
        }
        let d_is_w2 = super::super::JsCx::world2_ptr_guard(&d);
        let s_is_w2 = super::super::JsCx::world2_ptr_guard(&s);
        let both_w2_cond = jsast::binary(BinOp::And, d_is_w2.clone(), s_is_w2.clone());
        let both_w1_cond = jsast::binary(
            BinOp::And,
            jsast::unary(jsast::UnOp::Not, d_is_w2),
            jsast::unary(jsast::UnOp::Not, s_is_w2),
        );
        let doff = jsast::binary(BinOp::BitAnd, d.clone(), jsast::num(0x7fff_ffff_u32));
        let (bind_soff, soff) = self.cx.temp(jsast::binary(
            BinOp::BitAnd,
            s.clone(),
            jsast::num(0x7fff_ffff_u32),
        ));
        let bytes = if size == 1 {
            n.clone()
        } else {
            jsast::call(
                jsast::member(jsast::id("Math"), "imul"),
                vec![n.clone(), jsast::num(size as f64)],
            )
        };
        let both_w2_body = vec![
            bind_soff,
            jsast::expr_stmt(jsast::method_call(
                jsast::member(jsast::id("__rt"), ShimHelper::W2U8.name()),
                "copyWithin",
                vec![doff, soff.clone(), jsast::binary(BinOp::Add, soff, bytes)],
            )),
        ];
        let d_op = super::super::ptr::PtrOperand::from_expr(self.cx, d);
        let s_op = super::super::ptr::PtrOperand::from_expr(self.cx, s);
        let both_w1_body = self
            .cx
            .ptr_copy_val(pointee, d_op, s_op, n, overlapping, false);
        stmts.push(jsast::if_else(
            both_w2_cond,
            both_w2_body,
            vec![jsast::if_else(both_w1_cond, both_w1_body, disjoint_loop)],
        ));
        Ok(Outcome::Done(stmts))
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
                OpKind::NativeVec(nv) => {
                    return matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                    );
                }
                OpKind::SoaVec(soa) => {
                    return matches!(
                        soa.action,
                        mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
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
            let policy = if self.cx.opts.profile() == Some(mires_object::opts::Profile::ReleaseSize)
            {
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

    /// Lowers a proven `Vec::remove` (left-shift by 1) or `Vec::swap_remove` (1-element tail
    /// move) overlapping `ptr::copy` on a plain `needs_clone` struct element WITHOUT a per-element
    /// deep-clone closure, clearing the single vacated tail slot to `undefined`.
    ///
    /// Soundness:
    /// 1. `can_direct_plain_store(pointee)` proves `!needs_box_tracking`, `!needs_in_place_overwrite`,
    ///    and no `__proto__` hazard — moving JS references between buffer slots never leaves stale
    ///    `_boxes` entries.
    /// 2. The enclosing block performs NO memory reads, calls, drops, or other stores after this
    ///    `copy`, EXCEPT decrementing `(*param0).len` from `old_len` to `old_len - 1`, and then
    ///    immediately returns — so the vacated slot `buf[old_len - 1]` is dead in Rust.
    /// 3. Clearing the vacated tail slot to `undefined` (guarded by `Array.isArray`, `!_view_sym`,
    ///    and `< length`) guarantees zero aliasing with live shifted elements on any subsequent
    ///    `Vec::push` / `__rt._put` / `__rt.overwrite` and releases references for GC.
    fn try_lower_vec_move_shift_copy(
        &mut self,
        source: usize,
        target: usize,
        pointee: TypeId,
        dst: &Expr,
        src: &Expr,
        count_is_one: bool,
    ) -> Res<Option<Outcome>> {
        if !self.cx.opts.is_optimized() {
            return Ok(None);
        }
        let table = self.cx.table;
        if !table.needs_clone(pointee)
            || !self.cx.can_direct_plain_store(pointee)
            || table.is_zst(pointee)
            || self.cx.soa_layout(pointee).is_some()
            || !value::is_slot_pointee(table, pointee)
            || self.cx.flat_array_shape(pointee).is_some()
            || matches!(
                value::kind(table, table.peeled(pointee)),
                Some(TypeKind::Array { .. })
            )
        {
            return Ok(None);
        }
        let (Some(&src_val), Some(&dst_val), Some(&count_val)) = (
            self.args.get(source),
            self.args.get(target),
            self.args.get(2),
        ) else {
            return Ok(None);
        };
        let src_sum = self.cx.ptr_summary_of_val(Some(src_val));
        let dst_sum = self.cx.ptr_summary_of_val(Some(dst_val));
        if src_sum.world.is_world2_linear()
            || dst_sum.world.is_world2_linear()
            || src_sum.world.needs_w2_guard()
            || dst_sum.world.needs_w2_guard()
        {
            return Ok(None);
        }
        let (Ok(src_ty), Ok(dst_ty)) = (self.arg_ty(source), self.arg_ty(target)) else {
            return Ok(None);
        };
        if table.pointer_form(src_ty) != Some(PointerForm::Slot)
            || table.pointer_form(dst_ty) != Some(PointerForm::Slot)
        {
            return Ok(None);
        }

        let Some((vec_param, len_field)) = vec_param0_len_field(self.cx, pointee) else {
            return Ok(None);
        };
        let Some((bid, op_idx)) = find_unique_copy_op(self.cx, self.args) else {
            return Ok(None);
        };
        let Some((old_len, new_len)) =
            verify_post_copy_len_shrink(self.cx, bid, op_idx, vec_param, len_field)
        else {
            return Ok(None);
        };

        // Case A: `Vec::remove` left shift by 1 (`src == dst + 1`, `count == (old_len - idx) - 1`).
        if let Some((s_base, s_off)) = match_ptr_offset(self.cx, src_val) {
            if peel_ptr_hops(self.cx, s_base) == peel_ptr_hops(self.cx, dst_val)
                && const_u64_val(self.cx, s_off) == Some(1)
                && count_matches_vec_remove_tail(self.cx, dst_val, count_val, old_len, new_len)
            {
                let count = self.arg(2)?;
                let mut stmts = Vec::with_capacity(4);
                let d_id = bind_ident_or_temp(self.cx, dst.clone(), &mut stmts);
                let n_id = bind_ident_or_temp(self.cx, count, &mut stmts);
                stmts.push(jsast::expr_stmt(shim_call(
                    ShimHelper::Copy,
                    vec![d_id.clone(), src.clone(), n_id.clone()],
                )));
                stmts.push(guarded_clear_slot_stmt(d_id, Some(n_id)));
                return Ok(Some(Outcome::Done(stmts)));
            }
        }

        // Case B: `Vec::swap_remove` 1-element tail move (`count == 1`, `src == base + new_len`,
        // `dst == base + idx` or `base`).
        if count_is_one {
            if let Some((s_base, s_off)) = match_ptr_offset(self.cx, src_val) {
                let off_is_new_len = peel_copy_move(self.cx, s_off)
                    == peel_copy_move(self.cx, new_len)
                    || match_sub_operands(self.cx, s_off).is_some_and(|(l, r)| {
                        peel_copy_move(self.cx, l) == old_len
                            && const_u64_val(self.cx, r) == Some(1)
                    });
                let dst_base = match_ptr_offset(self.cx, dst_val)
                    .map(|(b, _)| b)
                    .unwrap_or(dst_val);
                if off_is_new_len
                    && peel_ptr_hops(self.cx, dst_base) == peel_ptr_hops(self.cx, s_base)
                {
                    let mut stmts = Vec::with_capacity(3);
                    let s_id = bind_ident_or_temp(self.cx, src.clone(), &mut stmts);
                    stmts.push(jsast::expr_stmt(shim_call(
                        ShimHelper::Copy,
                        vec![dst.clone(), s_id.clone(), jsast::num(1)],
                    )));
                    stmts.push(guarded_clear_slot_stmt(s_id, None));
                    return Ok(Some(Outcome::Done(stmts)));
                }
            }
        }

        Ok(None)
    }
}

fn bind_ident_or_temp(cx: &mut JsCx<'_>, expr: Expr, stmts: &mut Vec<Stmt>) -> Expr {
    if matches!(expr, Expr::Ident(_)) {
        expr
    } else {
        let (bind, id) = cx.temp(expr);
        stmts.push(bind);
        id
    }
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

fn peel_ptr_hops(cx: &JsCx<'_>, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        match cx.def_of(v).map(|op| &op.kind) {
            Some(
                OpKind::Copy(u)
                | OpKind::Move(u)
                | OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: u,
                    ..
                },
            ) => v = *u,
            _ => break,
        }
    }
    v
}

fn const_u64_val(cx: &JsCx<'_>, v: ValueId) -> Option<u64> {
    let v = peel_copy_move(cx, v);
    match cx.def_of(v).map(|op| &op.kind) {
        Some(OpKind::Const(ConstTree::Scalar { bits, .. })) => u64::try_from(*bits).ok(),
        _ => None,
    }
}

fn match_ptr_offset(cx: &JsCx<'_>, v: ValueId) -> Option<(ValueId, ValueId)> {
    let v = peel_ptr_hops(cx, v);
    match cx.def_of(v).map(|op| &op.kind) {
        Some(OpKind::Binary {
            op: BinaryOp::Offset,
            l,
            r,
            ..
        }) => Some((*l, *r)),
        Some(OpKind::Intrinsic { name, args, .. })
            if matches!(cx.interns.str(*name), Some("offset" | "arith_offset"))
                && args.len() == 2 =>
        {
            Some((args[0], args[1]))
        }
        _ => None,
    }
}

fn match_sub_operands(cx: &JsCx<'_>, v: ValueId) -> Option<(ValueId, ValueId)> {
    let v = peel_copy_move(cx, v);
    match cx.def_of(v).map(|op| &op.kind) {
        Some(OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            r,
            ..
        }) => Some((*l, *r)),
        Some(OpKind::Field {
            base,
            variant: None,
            field: 0,
        }) => match cx.def_of(peel_copy_move(cx, *base)).map(|op| &op.kind) {
            Some(OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l,
                r,
                ..
            }) => Some((*l, *r)),
            _ => None,
        },
        _ => None,
    }
}

fn vec_param0_len_field(cx: &JsCx<'_>, pointee: TypeId) -> Option<(ValueId, u32)> {
    let entry = cx.func.blocks.get(RBlockId::new(0))?;
    let vec_param = *entry.params.first()?;
    let param_ty = cx.func.ty(vec_param)?;
    let TypeKind::Reference {
        pointee: vec_ty,
        mutable: true,
    } = value::kind(cx.table, cx.table.peeled(param_ty))?
    else {
        return None;
    };
    let vec_peeled = cx.table.peeled(*vec_ty);
    if cx.heap().is_native_vec_ty(cx.table, vec_peeled) {
        return None;
    }
    let desc = cx.table.get(vec_peeled)?;
    if desc.candidate() != RepresentationCandidate::Vec {
        return None;
    }
    let TypeKind::Adt {
        args,
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    let elem_ty = *args.first()?;
    if cx.table.peeled(elem_ty) != cx.table.peeled(pointee) {
        return None;
    }
    let len_field = fields.iter().enumerate().find_map(|(i, f)| {
        (value::key_name(cx.interns, f.key).as_deref() == Some("len"))
            .then(|| u32::try_from(i).ok())
            .flatten()
    })?;
    Some((vec_param, len_field))
}

fn find_unique_copy_op(cx: &JsCx<'_>, target_args: &[ValueId]) -> Option<(RBlockId, usize)> {
    let mut found = None;
    for (bid, block) in cx.func.blocks.iter_enumerated() {
        for (idx, op) in block.plain_ops.iter().enumerate() {
            if let OpKind::Intrinsic { name, args, .. } = &op.kind {
                if cx.interns.str(*name) == Some("copy") && args.as_slice() == target_args {
                    if found.is_some() {
                        return None;
                    }
                    found = Some((bid, idx));
                }
            }
        }
    }
    found
}

fn is_vec_len_field_ptr(cx: &JsCx<'_>, ptr: ValueId, vec_param: ValueId, len_field: u32) -> bool {
    let ptr = peel_ptr_hops(cx, ptr);
    match cx.def_of(ptr).map(|op| &op.kind) {
        Some(OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }) => {
            matches!(root, Root::Value(v) if peel_ptr_hops(cx, *v) == vec_param)
                && matches!(
                    path.as_slice(),
                    [Proj::Deref, Proj::Field { field, .. }] if *field == len_field
                )
        }
        _ => false,
    }
}

fn is_vec_len_read(cx: &JsCx<'_>, val: ValueId, vec_param: ValueId, len_field: u32) -> bool {
    let v = peel_copy_move(cx, val);
    match cx.def_of(v).map(|op| &op.kind) {
        Some(OpKind::Deref(ptr)) => is_vec_len_field_ptr(cx, *ptr, vec_param, len_field),
        Some(OpKind::Field {
            base,
            variant: None,
            field,
        }) if *field == len_field => {
            match cx.def_of(peel_copy_move(cx, *base)).map(|op| &op.kind) {
                Some(OpKind::Deref(ptr)) => peel_ptr_hops(cx, *ptr) == vec_param,
                _ => false,
            }
        }
        Some(OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::VecLen),
            args,
            ..
        }) => args
            .first()
            .is_some_and(|a| peel_ptr_hops(cx, *a) == vec_param),
        Some(OpKind::NativeVec(nv)) => matches!(
            nv.action,
            mires_jir_ssa::repr::NativeVecAction::Len { vec }
                if peel_ptr_hops(cx, vec) == vec_param
        ),
        _ => false,
    }
}

fn verify_post_copy_len_shrink(
    cx: &JsCx<'_>,
    bid: RBlockId,
    op_idx: usize,
    vec_param: ValueId,
    len_field: u32,
) -> Option<(ValueId, ValueId)> {
    let block = cx.func.blocks.get(bid)?;
    let term_ok = match &block.term {
        RTerm::Return(_) => true,
        RTerm::Goto(target) if target.block != bid => {
            cx.func.blocks.get(target.block).is_some_and(|next| {
                next.plain_ops.is_empty() && matches!(next.term, RTerm::Return(_))
            })
        }
        _ => false,
    };
    if !term_ok {
        return None;
    }

    let mut stored_new_len = None;
    for op in &block.plain_ops[op_idx + 1..] {
        match &op.kind {
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Field { .. }
            | OpKind::Aggregate { .. }
            | OpKind::Discriminant(_) => {}
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                let is_len_view = matches!(root, Root::Value(v) if peel_ptr_hops(cx, *v) == vec_param)
                    && matches!(
                        path.as_slice(),
                        [Proj::Deref, Proj::Field { field, .. }] if *field == len_field
                    );
                if !is_len_view {
                    return None;
                }
            }
            OpKind::StoreThrough { ptr, v } => {
                if stored_new_len.is_some() || !is_vec_len_field_ptr(cx, *ptr, vec_param, len_field)
                {
                    return None;
                }
                stored_new_len = Some(*v);
            }
            _ => return None,
        }
    }

    let new_len = stored_new_len?;
    let (lhs, rhs) = match_sub_operands(cx, new_len)?;
    if const_u64_val(cx, rhs) != Some(1) || !is_vec_len_read(cx, lhs, vec_param, len_field) {
        return None;
    }
    Some((peel_copy_move(cx, lhs), new_len))
}

fn count_matches_vec_remove_tail(
    cx: &JsCx<'_>,
    dst_val: ValueId,
    count_val: ValueId,
    old_len: ValueId,
    new_len: ValueId,
) -> bool {
    let idx_opt = match_ptr_offset(cx, dst_val).map(|(_, idx)| peel_copy_move(cx, idx));
    let zero_idx = idx_opt.is_none() || idx_opt.and_then(|v| const_u64_val(cx, v)) == Some(0);
    if zero_idx {
        if peel_copy_move(cx, count_val) == peel_copy_move(cx, new_len) {
            return true;
        }
        if let Some((l, r)) = match_sub_operands(cx, count_val) {
            if peel_copy_move(cx, l) == old_len && const_u64_val(cx, r) == Some(1) {
                return true;
            }
        }
    }
    let Some(idx) = idx_opt else {
        return false;
    };
    let Some((l, r)) = match_sub_operands(cx, count_val) else {
        return false;
    };
    // `(old_len - idx) - 1`
    if const_u64_val(cx, r) == Some(1) {
        if let Some((ol, sub_idx)) = match_sub_operands(cx, l) {
            if peel_copy_move(cx, ol) == old_len && peel_copy_move(cx, sub_idx) == idx {
                return true;
            }
        }
    }
    // `new_len - idx` or `(old_len - 1) - idx`
    if peel_copy_move(cx, r) == idx {
        if peel_copy_move(cx, l) == peel_copy_move(cx, new_len) {
            return true;
        }
        if let Some((ol, one)) = match_sub_operands(cx, l) {
            if peel_copy_move(cx, ol) == old_len && const_u64_val(cx, one) == Some(1) {
                return true;
            }
        }
    }
    false
}

/// Emits a guarded `slot.$b[slot.$o (+ count)] = undefined` to clear a vacated Vec tail slot
/// without ever writing out of bounds, into TypedArrays, or into runtime view proxies.
fn guarded_clear_slot_stmt(slot_id: Expr, delta: Option<Expr>) -> Stmt {
    let buf = ptr::slot_buf(slot_id.clone());
    let off = ptr::slot_off(slot_id.clone());
    let idx = match delta {
        Some(n) => jsast::binary(BinOp::Add, off.clone(), n),
        None => off.clone(),
    };
    let cond = [
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(jsast::UnOp::TypeOf, slot_id.clone()),
            jsast::string("object"),
        ),
        jsast::binary(BinOp::StrictNe, slot_id.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(slot_id, ptr::SCALE),
            jsast::undefined(),
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(jsast::UnOp::TypeOf, off),
            jsast::string("number"),
        ),
        jsast::method_call(jsast::id("Array"), "isArray", vec![buf.clone()]),
        jsast::binary(
            BinOp::StrictEq,
            jsast::index(buf.clone(), jsast::member(jsast::id("__rt"), "_view_sym")),
            jsast::undefined(),
        ),
        jsast::binary(BinOp::Ge, idx.clone(), jsast::num(0)),
        jsast::binary(BinOp::Lt, idx.clone(), jsast::member(buf.clone(), "length")),
    ]
    .into_iter()
    .reduce(|acc, e| jsast::binary(BinOp::And, acc, e))
    .unwrap();
    jsast::if_(
        cond,
        vec![jsast::assign_stmt(
            jsast::AssignTarget::index(buf, idx),
            jsast::undefined(),
        )],
    )
}

#[cfg(test)]
mod vec_move_tests {
    use std::collections::BTreeSet;

    use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlock, RTerm, Root};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{AbiSignature, BinaryOp, ConstTree, DefinitionId, Signature};
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntWidth, NominalAbi, PinnedBoundary,
        PointerForm, StructCandidate, StructMeta, TypeId, TypeKind,
    };

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::{HeapPlan, TrackedSet};
    use crate::opts::Profile;

    use super::tests::{assert_node_ok, lower_test_func, mk_desc, vdef};

    struct VecMoveFixture {
        interns: Interns,
        copy_name: mires_object::jir::interns::StrId,
        unit: TypeId,
        usize_ty: TypeId,
        elem_ty: TypeId,
        elem_def: DefinitionId,
        ptr_const_elem: TypeId,
        ptr_mut_elem: TypeId,
        ref_mut_vec: TypeId,
        ref_mut_usize: TypeId,
    }

    fn build_fixture() -> VecMoveFixture {
        let mut interns = Interns::new();
        let copy_name = interns.intern_str("copy");
        let f_a = interns.intern_str("a");
        let f_b = interns.intern_str("b");
        let f_buf = interns.intern_str("buf");
        let f_len = interns.intern_str("len");

        let unit = TypeId(1);
        let usize_ty = TypeId(2);
        let elem_ty = TypeId(3);
        let ptr_const_elem = TypeId(4);
        let ptr_mut_elem = TypeId(5);
        let vec_ty = TypeId(6);
        let ref_mut_vec = TypeId(7);
        let ref_mut_usize = TypeId(8);
        let elem_def = DefinitionId {
            crate_id: 1,
            local_hash: 77,
        };

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        let mut elem_d = mk_desc(
            3,
            TypeKind::Adt {
                def: elem_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: f_a,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_a),
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_b),
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]
                    .into(),
                    meta: StructMeta::default(),
                },
            },
            8,
        );
        elem_d.js.is_indirect = true;
        elem_d.js.needs_clone = true;
        interns.types.insert(elem_d);

        for (id, mutable) in [(4, false), (5, true)] {
            let mut pd = mk_desc(
                id,
                TypeKind::RawPointer {
                    pointee: elem_ty,
                    mutable,
                },
                4,
            );
            pd.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
            interns.types.insert(pd);
        }

        let mut vec_d = mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 10,
                },
                args: vec![elem_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: f_buf,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_buf),
                            ty: ptr_mut_elem,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_len),
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]
                    .into(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            8,
        );
        vec_d.js.is_indirect = true;
        vec_d.js.needs_clone = true;
        interns.types.insert(vec_d);

        let mut rvec = mk_desc(
            7,
            TypeKind::Reference {
                pointee: vec_ty,
                mutable: true,
            },
            4,
        );
        rvec.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(rvec);

        let mut rusize = mk_desc(
            8,
            TypeKind::Reference {
                pointee: usize_ty,
                mutable: true,
            },
            4,
        );
        rusize.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(rusize);

        VecMoveFixture {
            interns,
            copy_name,
            unit,
            usize_ty,
            elem_ty,
            elem_def,
            ptr_const_elem,
            ptr_mut_elem,
            ref_mut_vec,
            ref_mut_usize,
        }
    }

    fn build_vec_remove_func(fx: &VecMoveFixture, extra_post_deref: bool) -> Func {
        let mut values = IndexVec::new();
        let v_vec = values.push(vdef(fx.ref_mut_vec)); // 0
        let v_idx = values.push(vdef(fx.usize_ty)); // 1
        let v_buf = values.push(vdef(fx.ptr_mut_elem)); // 2: simulated as_mut_ptr()
        let v_len_ptr = values.push(vdef(fx.ref_mut_usize)); // 3
        let v_old_len = values.push(vdef(fx.usize_ty)); // 4
        let v_dst = values.push(vdef(fx.ptr_mut_elem)); // 5
        let v_ret = values.push(vdef(fx.elem_ty)); // 6
        let v_one = values.push(vdef(fx.usize_ty)); // 7
        let v_src = values.push(vdef(fx.ptr_mut_elem)); // 8
        let v_rem = values.push(vdef(fx.usize_ty)); // 9
        let v_cnt = values.push(vdef(fx.usize_ty)); // 10
        let v_new_len = values.push(vdef(fx.usize_ty)); // 11
        let v_extra = extra_post_deref.then(|| values.push(vdef(fx.elem_ty)));

        let op = |kind, result| Op {
            result,
            origin: OriginId(0),
            kind,
        };
        let mut plain_ops = vec![
            op(
                OpKind::BorrowView {
                    root: Root::Value(v_vec),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: fx.usize_ty,
                        },
                    ],
                    mutable: true,
                },
                Some(v_len_ptr),
            ),
            op(OpKind::Deref(v_len_ptr), Some(v_old_len)),
            op(
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: v_buf,
                    r: v_idx,
                    ty: fx.ptr_mut_elem,
                },
                Some(v_dst),
            ),
            op(OpKind::Deref(v_dst), Some(v_ret)),
            op(
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                Some(v_one),
            ),
            op(
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: v_dst,
                    r: v_one,
                    ty: fx.ptr_mut_elem,
                },
                Some(v_src),
            ),
            op(
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: v_old_len,
                    r: v_idx,
                    ty: fx.usize_ty,
                },
                Some(v_rem),
            ),
            op(
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: v_rem,
                    r: v_one,
                    ty: fx.usize_ty,
                },
                Some(v_cnt),
            ),
            op(
                OpKind::Intrinsic {
                    name: fx.copy_name,
                    types: vec![fx.elem_ty],
                    fallback: None,
                    args: vec![v_src, v_dst, v_cnt],
                    track_caller: CallerLocation::None,
                },
                None,
            ),
            op(
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: v_old_len,
                    r: v_one,
                    ty: fx.usize_ty,
                },
                Some(v_new_len),
            ),
            op(
                OpKind::StoreThrough {
                    ptr: v_len_ptr,
                    v: v_new_len,
                },
                None,
            ),
        ];
        if let Some(ve) = v_extra {
            plain_ops.push(op(OpKind::Deref(v_src), Some(ve)));
        }

        let mut blocks = IndexVec::new();
        blocks.push(RBlock {
            params: vec![v_vec, v_idx, v_buf],
            plain_ops,
            term: RTerm::Return(Some(v_ret)),
        });
        Func {
            item: mires_object::jir::semantic::ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 901,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![fx.ref_mut_vec, fx.usize_ty, fx.ptr_mut_elem],
                result: fx.elem_ty,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
            values,
            cells: IndexVec::new(),
            blocks,
        }
    }

    fn build_vec_swap_remove_func(fx: &VecMoveFixture) -> Func {
        let mut values = IndexVec::new();
        let v_vec = values.push(vdef(fx.ref_mut_vec)); // 0
        let v_idx = values.push(vdef(fx.usize_ty)); // 1
        let v_buf = values.push(vdef(fx.ptr_mut_elem)); // 2
        let v_len_ptr = values.push(vdef(fx.ref_mut_usize)); // 3
        let v_old_len = values.push(vdef(fx.usize_ty)); // 4
        let v_one = values.push(vdef(fx.usize_ty)); // 5
        let v_new_len = values.push(vdef(fx.usize_ty)); // 6
        let v_dst = values.push(vdef(fx.ptr_mut_elem)); // 7
        let v_ret = values.push(vdef(fx.elem_ty)); // 8
        let v_src = values.push(vdef(fx.ptr_mut_elem)); // 9

        let op = |kind, result| Op {
            result,
            origin: OriginId(0),
            kind,
        };
        let mut blocks = IndexVec::new();
        blocks.push(RBlock {
            params: vec![v_vec, v_idx, v_buf],
            plain_ops: vec![
                op(
                    OpKind::BorrowView {
                        root: Root::Value(v_vec),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: fx.usize_ty,
                            },
                        ],
                        mutable: true,
                    },
                    Some(v_len_ptr),
                ),
                op(OpKind::Deref(v_len_ptr), Some(v_old_len)),
                op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    Some(v_one),
                ),
                op(
                    OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: v_old_len,
                        r: v_one,
                        ty: fx.usize_ty,
                    },
                    Some(v_new_len),
                ),
                op(
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: v_buf,
                        r: v_idx,
                        ty: fx.ptr_mut_elem,
                    },
                    Some(v_dst),
                ),
                op(OpKind::Deref(v_dst), Some(v_ret)),
                op(
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: v_buf,
                        r: v_new_len,
                        ty: fx.ptr_mut_elem,
                    },
                    Some(v_src),
                ),
                op(
                    OpKind::Intrinsic {
                        name: fx.copy_name,
                        types: vec![fx.elem_ty],
                        fallback: None,
                        args: vec![v_src, v_dst, v_one],
                        track_caller: CallerLocation::None,
                    },
                    None,
                ),
                op(
                    OpKind::StoreThrough {
                        ptr: v_len_ptr,
                        v: v_new_len,
                    },
                    None,
                ),
            ],
            term: RTerm::Return(Some(v_ret)),
        });
        Func {
            item: mires_object::jir::semantic::ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 902,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![fx.ref_mut_vec, fx.usize_ty, fx.ptr_mut_elem],
                result: fx.elem_ty,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
            values,
            cells: IndexVec::new(),
            blocks,
        }
    }

    #[test]
    fn vec_remove_and_swap_remove_elide_deep_clone_and_clear_vacated_slot() {
        let fx = build_fixture();
        let f_rem = build_vec_remove_func(&fx, false);
        let f_swap = build_vec_swap_remove_func(&fx);
        let f_post_deref = build_vec_remove_func(&fx, true);

        let heap_plain = HeapPlan::default().with_boxed_defs(TrackedSet::Exact(BTreeSet::new()));
        let js_rem = lower_test_func(
            &fx.interns,
            "vec_rem",
            &f_rem,
            ByteViewPlan::default(),
            &heap_plain,
            Profile::ReleaseSpeed,
        );
        assert!(
            js_rem.contains("__rt.copy(")
                && !js_rem.contains("=> ({")
                && js_rem.contains("= undefined"),
            "Vec::remove must elide deep clone and clear vacated slot:\n{js_rem}"
        );

        let js_swap = lower_test_func(
            &fx.interns,
            "vec_swap",
            &f_swap,
            ByteViewPlan::default(),
            &heap_plain,
            Profile::ReleaseSpeed,
        );
        assert!(
            js_swap.contains("__rt.copy(")
                && !js_swap.contains("=> ({")
                && js_swap.contains("= undefined"),
            "Vec::swap_remove must elide deep clone and clear vacated slot:\n{js_swap}"
        );

        // Negative 1: post-copy Deref must fail closed and retain clone closure.
        let js_post_deref = lower_test_func(
            &fx.interns,
            "vec_rem_post_deref",
            &f_post_deref,
            ByteViewPlan::default(),
            &heap_plain,
            Profile::ReleaseSpeed,
        );
        assert!(
            js_post_deref.contains("=> ({"),
            "post-copy Deref must fail closed and retain clone closure:\n{js_post_deref}"
        );

        // Negative 2: tracked box element (`needs_box_tracking == true`) must fail closed.
        let heap_tracked =
            HeapPlan::default().with_boxed_defs(TrackedSet::Exact(BTreeSet::from([fx.elem_def])));
        let js_tracked = lower_test_func(
            &fx.interns,
            "vec_rem_tracked",
            &f_rem,
            ByteViewPlan::default(),
            &heap_tracked,
            Profile::ReleaseSpeed,
        );
        assert!(
            js_tracked.contains("=> ({"),
            "needs_box_tracking element must fail closed and retain clone closure:\n{js_tracked}"
        );

        // Negative 3: arbitrary `ptr::copy` without `&mut Vec` len shrink must retain clone closure.
        let mut values = IndexVec::new();
        let p_src = values.push(vdef(fx.ptr_const_elem));
        let p_dst = values.push(vdef(fx.ptr_mut_elem));
        let p_cnt = values.push(vdef(fx.usize_ty));
        let mut blocks = IndexVec::new();
        blocks.push(RBlock {
            params: vec![p_src, p_dst, p_cnt],
            plain_ops: vec![Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Intrinsic {
                    name: fx.copy_name,
                    types: vec![fx.elem_ty],
                    fallback: None,
                    args: vec![p_src, p_dst, p_cnt],
                    track_caller: CallerLocation::None,
                },
            }],
            term: RTerm::Return(None),
        });
        let f_plain_copy = Func {
            item: mires_object::jir::semantic::ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 903,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![fx.ptr_const_elem, fx.ptr_mut_elem, fx.usize_ty],
                result: fx.unit,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
            values,
            cells: IndexVec::new(),
            blocks,
        };
        let js_plain_copy = lower_test_func(
            &fx.interns,
            "plain_copy",
            &f_plain_copy,
            ByteViewPlan::default(),
            &heap_plain,
            Profile::ReleaseSpeed,
        );
        assert!(
            js_plain_copy.contains("=> ({"),
            "non-Vec copy must fail closed and retain clone closure:\n{js_plain_copy}"
        );

        // Live Node.js soundness check: shifted elements move without aliasing vacated slots,
        // and subsequent writes via `__rt._put` into the vacated tail slot never mutate live items.
        assert_node_ok(&format!(
            "{}\n{js_rem}\n{js_swap}\n\
             const buf = [{{a:1,b:10}},{{a:2,b:20}},{{a:3,b:30}},{{a:4,b:40}},undefined,undefined];\n\
             const v = {{ buf: {{ $b: buf, $o: 0 }}, len: 4 }};\n\
             const r1 = vec_rem(v, 1, v.buf);\n\
             if (r1.a !== 2 || v.len !== 3) throw new Error('bad remove middle');\n\
             if (buf[0].a !== 1 || buf[1].a !== 3 || buf[2].a !== 4 || buf[3] !== undefined) throw new Error('bad shift/clear');\n\
             if (buf.length !== 6) throw new Error('capacity altered');\n\
             __rt._put(buf, 3, {{a:99,b:990}});\n\
             if (buf[2].a !== 4) throw new Error('aliasing corruption after remove');\n\
             const rLast = vec_rem(v, 2, v.buf);\n\
             if (rLast.a !== 4 || v.len !== 2 || buf[2] !== undefined) throw new Error('bad remove last');\n\
             const sbuf = [{{a:10,b:1}},{{a:20,b:2}},{{a:30,b:3}},undefined];\n\
             const sv = {{ buf: {{ $b: sbuf, $o: 0 }}, len: 3 }};\n\
             const sr1 = vec_swap(sv, 0, sv.buf);\n\
             if (sr1.a !== 10 || sv.len !== 2 || sbuf[0].a !== 30 || sbuf[1].a !== 20 || sbuf[2] !== undefined) throw new Error('bad swap_remove');\n\
             __rt._put(sbuf, 2, {{a:77,b:7}});\n\
             if (sbuf[0].a !== 30) throw new Error('aliasing corruption after swap_remove');\n\
             const srLast = vec_swap(sv, 1, sv.buf);\n\
             if (srLast.a !== 20 || sv.len !== 1 || sbuf[1] !== undefined) throw new Error('bad swap_remove last');\n\
             console.log('OK');\n",
            crate::runtime_shim::SHIM
        ));
    }
}
