//! Bulk memory copy, TypedArray inline copy, and local scalar byte-copy intrinsic lowerings.

mod fresh_array;
mod guarded_byte;
mod local_scalar;
mod slot_analysis;
mod ta_copy;

#[cfg(test)]
mod tests;

use mires_jir_ssa::repr::{OpKind, Proj, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_jsast::ptr;
use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree};
use mires_object::jir::types::{TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::{shim_call, value, Res};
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
        let both_w2 = self.cx.ptr_world_of_val(dst_val).is_world2_linear()
            && self.cx.ptr_world_of_val(src_val).is_world2_linear();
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
}
