//! Phase C JavaScript lowering for first-class typed SSA
//! [`mires_jir_ssa::repr::OpKind::NativeRc`] operations.
//!
//! Dispatches exhaustively over all 34 [`NativeRcAction`] variants directly into the shared
//! mechanical builders in [`crate::lower::js::call::native_rc`] (including all
//! `MIRES_DYNAMIC_WITNESS` refcount assertions), while handling [`NativeRcTier::CountFree`] with
//! zero `$rc`/`$wc` fields and no-op drops.

use mires_jir_ssa::repr::{
    NativeRcAction, NativeRcMeta, NativeRcOp, NativeRcPointeeShape, NativeRcTier, Op, ValueId,
};
use mires_jsast::jsast::{self, BinOp};
use mires_jsast::ptr;
use mires_object::jir::types::TypeId;

use crate::jir::decline::OpClass;

use super::super::ast_util::TypedArrayKind;
use super::super::call::native_rc::{
    classify_native_rc_pointee, find_ephemeral_ptr_eq_weak_ops_for_lowering,
    is_intrusive_native_rc_pointee_in_plans, NativeRcDropOptions, NativeRcPointee, RcCountQuery,
};
use super::super::call::Lowered;
use super::super::{decline, value, JsCx, Res};

fn pointee_matches_shape(shape: NativeRcPointeeShape, pointee: &NativeRcPointee) -> bool {
    match (shape, pointee) {
        (NativeRcPointeeShape::Sized, NativeRcPointee::Sized { .. })
        | (NativeRcPointeeShape::Str, NativeRcPointee::Str)
        | (NativeRcPointeeShape::Dyn, NativeRcPointee::Dyn) => true,
        (
            NativeRcPointeeShape::Slice { elem_ty },
            NativeRcPointee::Slice {
                elem_ty: resolved, ..
            },
        ) => elem_ty == *resolved,
        _ => false,
    }
}

impl JsCx<'_> {
    fn native_rc_handle_from_ref(&self, recv: ValueId, meta: NativeRcMeta) -> Res<TypeId> {
        let recv_ty = self.ty_of(recv)?;
        value::pointee_of(self.table, recv_ty)
            .or(meta.handle_ty)
            .ok_or_else(|| decline(OpClass::Call, "NativeRc op missing receiver handle type"))
    }

    fn native_rc_handle_from_result(&self, op: &Op, meta: NativeRcMeta) -> Res<TypeId> {
        if let Some(res) = op.result {
            return self.ty_of(res);
        }
        meta.handle_ty
            .ok_or_else(|| decline(OpClass::Call, "NativeRc op missing result handle type"))
    }

    fn validate_downcast_target(&self, target_rc_ty: TypeId) -> Res<()> {
        let Some(target_pointee_ty) = self
            .heap()
            .native_rc_or_weak_pointee(self.table, target_rc_ty)
            .or_else(|| {
                crate::analysis::heap::native_rc::global_rc_or_arc_parts(self.table, target_rc_ty)
                    .map(|p| p.pointee_ty)
            })
        else {
            return Err(decline(
                OpClass::Call,
                "NativeRc::DowncastUnchecked target is not an Rc/Arc handle",
            ));
        };
        let Some(NativeRcPointee::Sized { ty, field_keys, .. }) = classify_native_rc_pointee(
            self.table,
            self.interns,
            self.utf16_str_enabled(),
            target_pointee_ty,
        ) else {
            return Err(decline(
                OpClass::Call,
                "NativeRc::DowncastUnchecked requires Sized target pointee",
            ));
        };
        if field_keys.is_some()
            && is_intrusive_native_rc_pointee_in_plans(self.table, self.plans, ty)
        {
            return Err(decline(
                OpClass::Call,
                "NativeRc::DowncastUnchecked cannot target an intrusive NativeRc pointee",
            ));
        }
        Ok(())
    }

    fn resolve_native_rc_pointee(&self, meta: NativeRcMeta) -> Res<NativeRcPointee> {
        let Some(pointee) = classify_native_rc_pointee(
            self.table,
            self.interns,
            self.utf16_str_enabled(),
            meta.pointee_ty,
        ) else {
            return Err(decline(
                OpClass::Call,
                "NativeRc pointee type is unsupported for JS lowering",
            ));
        };
        if !pointee_matches_shape(meta.pointee, &pointee) {
            return Err(decline(
                OpClass::Call,
                "NativeRc pointee metadata disagrees with TypeTable classification",
            ));
        }
        if meta.is_intrusive()
            && !matches!(
                pointee,
                NativeRcPointee::Sized {
                    field_keys: Some(_),
                    ..
                }
            )
        {
            return Err(decline(
                OpClass::Call,
                "intrusive NativeRc op requires a Sized struct pointee with field keys",
            ));
        }
        Ok(pointee)
    }

    fn lower_counted_downgrade(
        &mut self,
        op: &Op,
        meta: NativeRcMeta,
        pointee: &NativeRcPointee,
        recv: ValueId,
    ) -> Res<Lowered> {
        let Some(res_v) = op.result else {
            return Err(decline(
                OpClass::Call,
                "NativeRc::Downgrade missing result value",
            ));
        };
        let rc_ty = self.native_rc_handle_from_ref(recv, meta)?;
        let weak_ty = self.ty_of(res_v)?;
        let ephemeral = meta.ephemeral_weak
            || find_ephemeral_ptr_eq_weak_ops_for_lowering(self.func, self.table)
                .elided_downgrade_vals
                .contains(&res_v);
        self.emit_native_rc_downgrade(rc_ty, weak_ty, pointee, recv, ephemeral)
    }

    fn lower_counted_weak_drop(
        &mut self,
        meta: NativeRcMeta,
        pointee: &NativeRcPointee,
        recv: ValueId,
    ) -> Res<Lowered> {
        let weak_ty = self.native_rc_handle_from_ref(recv, meta)?;
        let ephemeral = meta.ephemeral_weak
            || find_ephemeral_ptr_eq_weak_ops_for_lowering(self.func, self.table)
                .elided_weak_drop_args
                .contains(&recv);
        self.emit_native_weak_drop(weak_ty, pointee, meta.is_intrusive(), ephemeral, recv)
    }

    fn lower_counted_weak_upgrade(
        &mut self,
        op: &Op,
        meta: NativeRcMeta,
        pointee: &NativeRcPointee,
        recv: ValueId,
    ) -> Res<Lowered> {
        let Some(res_v) = op.result else {
            return Err(decline(
                OpClass::Call,
                "NativeRc::WeakUpgrade missing result value",
            ));
        };
        let weak_ty = self.native_rc_handle_from_ref(recv, meta)?;
        let res_ty = self.ty_of(res_v)?;
        let Some(rc_ty) = self.option_some_payload_ty(res_ty) else {
            return Err(decline(
                OpClass::Call,
                "NativeRc::WeakUpgrade result is not Option<Rc<T>>",
            ));
        };
        self.emit_native_weak_upgrade(weak_ty, rc_ty, res_ty, pointee, recv)
    }

    fn drop_options_for_meta(meta: NativeRcMeta) -> NativeRcDropOptions {
        NativeRcDropOptions {
            is_intrusive: meta.is_intrusive(),
            count_observed: meta.count_observed(),
            drop_is_noop: meta.drop_is_noop,
        }
    }

    /// Lowers a committed [`mires_jir_ssa::repr::OpKind::NativeRc`] operation into prelude
    /// statements and an optional value expression.
    pub(in super::super) fn lower_native_rc_op(
        &mut self,
        op: &Op,
        rc: &NativeRcOp,
    ) -> Res<Lowered> {
        let meta = rc.meta;
        let pointee = self.resolve_native_rc_pointee(meta)?;
        if meta.is_count_free() {
            return self.lower_count_free_native_rc_op(op, rc, pointee);
        }

        let is_intrusive = meta.is_intrusive();
        match rc.action {
            NativeRcAction::New { val } => {
                let rc_ty = self.native_rc_handle_from_result(op, meta)?;
                self.emit_native_rc_new(rc_ty, pointee, is_intrusive, val)
            }
            NativeRcAction::FromVec { vec } => {
                let rc_ty = self.native_rc_handle_from_result(op, meta)?;
                self.emit_native_rc_from_vec(rc_ty, pointee, vec)
            }
            NativeRcAction::FromSliceCopy { slice } => {
                let rc_ty = self.native_rc_handle_from_result(op, meta)?;
                self.emit_native_rc_from_slice_copy(rc_ty, pointee, slice)
            }
            NativeRcAction::FromStr { s } => {
                let rc_ty = self.native_rc_handle_from_result(op, meta)?;
                self.emit_native_rc_from_str(rc_ty, s)
            }
            NativeRcAction::FromString { s } => {
                let rc_ty = self.native_rc_handle_from_result(op, meta)?;
                self.emit_native_rc_from_string(rc_ty, s)
            }
            NativeRcAction::NewCyclicAlloc => {
                let weak_ty = self.native_rc_handle_from_result(op, meta)?;
                self.emit_native_rc_new_cyclic_alloc(weak_ty, pointee, is_intrusive)
            }
            NativeRcAction::NewCyclicInit { weak, val } => {
                let weak_ty = self.ty_of(weak)?;
                let rc_ty = self.native_rc_handle_from_result(op, meta)?;
                self.emit_native_rc_new_cyclic_init(
                    (weak_ty, rc_ty),
                    pointee,
                    is_intrusive,
                    (weak, val),
                )
            }
            NativeRcAction::WeakNew => {
                let weak_ty = self.native_rc_handle_from_result(op, meta)?;
                self.emit_native_weak_new(weak_ty, pointee)
            }
            NativeRcAction::Clone { recv } => {
                let rc_ty = self.native_rc_handle_from_ref(recv, meta)?;
                self.emit_native_rc_clone(rc_ty, &pointee, recv)
            }
            NativeRcAction::Drop { recv } => {
                let rc_ty = self.native_rc_handle_from_ref(recv, meta)?;
                self.emit_native_rc_drop(rc_ty, pointee, Self::drop_options_for_meta(meta), recv)
            }
            NativeRcAction::Downgrade { recv } => {
                self.lower_counted_downgrade(op, meta, &pointee, recv)
            }
            NativeRcAction::DetachWeak { recv } => {
                let rc_ty = self.native_rc_handle_from_ref(recv, meta)?;
                self.emit_native_rc_detach_weak(rc_ty, pointee, is_intrusive, recv)?
                    .ok_or_else(|| {
                        decline(
                            OpClass::Call,
                            "NativeRc::DetachWeak is forbidden on intrusive NativeRc",
                        )
                    })
            }
            NativeRcAction::TryTake { rc: rc_val } => {
                let Some(res_v) = op.result else {
                    return Err(decline(
                        OpClass::Call,
                        "NativeRc::TryTake missing result value",
                    ));
                };
                let rc_ty = self.ty_of(rc_val)?;
                let res_ty = self.ty_of(res_v)?;
                self.emit_native_rc_try_take(rc_ty, res_ty, pointee, is_intrusive, rc_val)
            }
            NativeRcAction::DowncastUnchecked {
                rc: rc_val,
                target_rc_ty,
            } => {
                let src_ty = self.ty_of(rc_val)?;
                let res_ty = op
                    .result
                    .map(|r| self.ty_of(r))
                    .transpose()?
                    .unwrap_or(target_rc_ty);
                self.validate_downcast_target(res_ty)?;
                self.emit_native_rc_downcast_unchecked(src_ty, res_ty, rc_val)
            }
            NativeRcAction::WeakClone { recv } => {
                let weak_ty = self.native_rc_handle_from_ref(recv, meta)?;
                self.emit_native_weak_clone(weak_ty, &pointee, recv)
            }
            NativeRcAction::WeakDrop { recv } => self.lower_counted_weak_drop(meta, &pointee, recv),
            NativeRcAction::WeakUpgrade { recv } => {
                self.lower_counted_weak_upgrade(op, meta, &pointee, recv)
            }
            NativeRcAction::Deref { recv } => {
                let rc_ty = self.native_rc_handle_from_ref(recv, meta)?;
                self.emit_native_rc_deref_or_get_mut(rc_ty, pointee, is_intrusive, recv, false)?
                    .ok_or_else(|| decline(OpClass::Call, "NativeRc::Deref could not be lowered"))
            }
            NativeRcAction::GetMutUnchecked { recv } => {
                let rc_ty = self.native_rc_handle_from_ref(recv, meta)?;
                self.emit_native_rc_deref_or_get_mut(rc_ty, pointee, is_intrusive, recv, true)?
                    .ok_or_else(|| {
                        decline(
                            OpClass::Call,
                            "NativeRc::GetMutUnchecked is forbidden on intrusive NativeRc",
                        )
                    })
            }
            NativeRcAction::StrongCount { recv } => {
                let rc_ty = self.native_rc_handle_from_ref(recv, meta)?;
                self.emit_native_rc_counts_and_unique(
                    rc_ty,
                    &pointee,
                    RcCountQuery::StrongCount,
                    recv,
                )
            }
            NativeRcAction::WeakCount { recv } => {
                let rc_ty = self.native_rc_handle_from_ref(recv, meta)?;
                self.emit_native_rc_counts_and_unique(
                    rc_ty,
                    &pointee,
                    RcCountQuery::WeakCount,
                    recv,
                )
            }
            NativeRcAction::IsUnique { recv } => {
                let rc_ty = self.native_rc_handle_from_ref(recv, meta)?;
                self.emit_native_rc_counts_and_unique(rc_ty, &pointee, RcCountQuery::IsUnique, recv)
            }
            NativeRcAction::PtrEq {
                lhs,
                rhs,
                check_meta,
            } => {
                let rc_ty = self.native_rc_handle_from_ref(lhs, meta)?;
                self.emit_native_rc_ptr_eq(rc_ty, &pointee, lhs, rhs, check_meta)
            }
            NativeRcAction::WeakStrongCount { recv } => {
                let weak_ty = self.native_rc_handle_from_ref(recv, meta)?;
                self.emit_native_weak_counts(weak_ty, &pointee, false, recv)
            }
            NativeRcAction::WeakWeakCount { recv } => {
                let weak_ty = self.native_rc_handle_from_ref(recv, meta)?;
                self.emit_native_weak_counts(weak_ty, &pointee, true, recv)
            }
            NativeRcAction::WeakPtrEq { lhs, rhs } => {
                let weak_ty = self.native_rc_handle_from_ref(lhs, meta)?;
                self.emit_native_weak_ptr_eq(weak_ty, &pointee, lhs, rhs)
            }
            NativeRcAction::AsPtr { recv } => {
                let rc_ty = self.native_rc_handle_from_ref(recv, meta)?;
                self.emit_native_rc_as_ptr_or_into_raw(rc_ty, pointee, meta.tier, recv, false)
            }
            NativeRcAction::IntoRaw { rc: rc_val } => {
                let rc_ty = self.ty_of(rc_val)?;
                self.emit_native_rc_as_ptr_or_into_raw(rc_ty, pointee, meta.tier, rc_val, true)
            }
            NativeRcAction::FromRaw { ptr: ptr_v } => {
                let rc_ty = self.native_rc_handle_from_result(op, meta)?;
                self.emit_native_rc_from_raw(rc_ty, pointee, is_intrusive, ptr_v)
            }
            NativeRcAction::IncStrong { ptr: ptr_v } => self.emit_native_rc_raw_count(
                meta.pointee_ty,
                pointee,
                Self::drop_options_for_meta(meta),
                ptr_v,
                true,
            ),
            NativeRcAction::DecStrong { ptr: ptr_v } => self.emit_native_rc_raw_count(
                meta.pointee_ty,
                pointee,
                Self::drop_options_for_meta(meta),
                ptr_v,
                false,
            ),
            NativeRcAction::WeakAsPtr { recv } => {
                let weak_ty = self.native_rc_handle_from_ref(recv, meta)?;
                self.emit_native_weak_as_ptr_or_into_raw(weak_ty, pointee, meta.tier, recv, false)
            }
            NativeRcAction::WeakIntoRaw { weak } => {
                let weak_ty = self.ty_of(weak)?;
                self.emit_native_weak_as_ptr_or_into_raw(weak_ty, pointee, meta.tier, weak, true)
            }
            NativeRcAction::WeakFromRaw { ptr: ptr_v } => {
                let weak_ty = self.native_rc_handle_from_result(op, meta)?;
                self.emit_native_weak_from_raw(weak_ty, pointee, is_intrusive, ptr_v)
            }
        }
    }

    /// Lowers a [`NativeRcTier::CountFree`] op (zero `$rc`/`$wc` fields, no-op drop).
    fn lower_count_free_native_rc_op(
        &mut self,
        op: &Op,
        rc: &NativeRcOp,
        pointee: NativeRcPointee,
    ) -> Res<Lowered> {
        let meta = rc.meta;
        debug_assert_eq!(meta.tier, NativeRcTier::CountFree);
        match rc.action {
            NativeRcAction::New { val } => {
                let rc_ty = self.native_rc_handle_from_result(op, meta)?;
                let NativeRcPointee::Sized { indirect, zst, .. } = pointee else {
                    return Err(decline(
                        OpClass::Call,
                        "CountFree NativeRc::New requires Sized pointee",
                    ));
                };
                let mut prelude = Vec::new();
                let v_expr = self.expr_of(val)?;
                let target = if zst {
                    if !jsast::is_droppable(&v_expr) {
                        prelude.push(jsast::expr_stmt(v_expr));
                    }
                    ptr::slot(jsast::array(vec![jsast::undefined()]), jsast::num(0))
                } else if indirect {
                    v_expr
                } else {
                    ptr::slot(jsast::array(vec![v_expr]), jsast::num(0))
                };
                Ok(Lowered::Value(
                    prelude,
                    self.wrap_native_rc_val(rc_ty, target),
                ))
            }
            NativeRcAction::FromVec { vec } => {
                let rc_ty = self.native_rc_handle_from_result(op, meta)?;
                self.emit_count_free_from_vec(rc_ty, pointee, vec)
            }
            NativeRcAction::FromSliceCopy { slice } => {
                let rc_ty = self.native_rc_handle_from_result(op, meta)?;
                self.emit_count_free_from_slice_copy(rc_ty, pointee, slice)
            }
            NativeRcAction::FromStr { s } => {
                let rc_ty = self.native_rc_handle_from_result(op, meta)?;
                let mut prelude = Vec::new();
                let target = if self.is_fat_str() {
                    let s_expr = self.materialize_slice_arg(s)?;
                    let s_ref = self.bind_ident_or_temp(s_expr, &mut prelude);
                    let (copy_stmts, dst_id, l_id) =
                        self.build_slice_copy_to_fresh_buf(s_ref, Some(TypedArrayKind::U8), None);
                    prelude.extend(copy_stmts);
                    ptr::fat_slice(dst_id, jsast::num(0), l_id)
                } else {
                    self.expr_of(s)?
                };
                Ok(Lowered::Value(
                    prelude,
                    self.wrap_native_rc_val(rc_ty, target),
                ))
            }
            NativeRcAction::FromString { s } => {
                let rc_ty = self.native_rc_handle_from_result(op, meta)?;
                if !self.heap().native_string_enabled() {
                    return Err(decline(
                        OpClass::Call,
                        "CountFree NativeRc::FromString requires NativeString",
                    ));
                }
                let raw = self.expr_of(s)?;
                let s_field = jsast::member(raw, "s");
                let target = if self.is_fat_str() {
                    self.str_to_bytes_mut(s_field)
                } else {
                    s_field
                };
                Ok(Lowered::value(self.wrap_native_rc_val(rc_ty, target)))
            }
            NativeRcAction::Clone { recv } => {
                let rc_ty = self.native_rc_handle_from_ref(recv, meta)?;
                let r_expr = self.expr_of(recv)?;
                let mut prelude = Vec::new();
                let carrier = self.unwrap_native_rc_ref(rc_ty, r_expr, &mut prelude);
                Ok(Lowered::Value(
                    prelude,
                    self.wrap_native_rc_val(rc_ty, carrier),
                ))
            }
            NativeRcAction::Drop { .. } => Ok(Lowered::Done(Vec::new())),
            NativeRcAction::Deref { recv } => {
                let rc_ty = self.native_rc_handle_from_ref(recv, meta)?;
                let r_expr = self.expr_of(recv)?;
                let mut prelude = Vec::new();
                let carrier = self.unwrap_native_rc_ref(rc_ty, r_expr, &mut prelude);
                Ok(Lowered::Value(prelude, carrier))
            }
            NativeRcAction::DowncastUnchecked {
                rc: rc_val,
                target_rc_ty,
            } => {
                let src_ty = self.ty_of(rc_val)?;
                let res_ty = op
                    .result
                    .map(|r| self.ty_of(r))
                    .transpose()?
                    .unwrap_or(target_rc_ty);
                self.emit_native_rc_downcast_unchecked(src_ty, res_ty, rc_val)
            }
            NativeRcAction::PtrEq {
                lhs,
                rhs,
                check_meta,
            } => {
                let rc_ty = self.native_rc_handle_from_ref(lhs, meta)?;
                self.emit_count_free_ptr_eq(rc_ty, &pointee, lhs, rhs, check_meta)
            }
            NativeRcAction::AsPtr { recv } => {
                let rc_ty = self.native_rc_handle_from_ref(recv, meta)?;
                self.emit_count_free_raw_ptr(rc_ty, meta.pointee_ty, &pointee, recv, false)
            }
            NativeRcAction::IntoRaw { rc: rc_val } => {
                let rc_ty = self.ty_of(rc_val)?;
                self.emit_count_free_raw_ptr(rc_ty, meta.pointee_ty, &pointee, rc_val, true)
            }
            NativeRcAction::NewCyclicAlloc
            | NativeRcAction::NewCyclicInit { .. }
            | NativeRcAction::WeakNew
            | NativeRcAction::Downgrade { .. }
            | NativeRcAction::DetachWeak { .. }
            | NativeRcAction::TryTake { .. }
            | NativeRcAction::WeakClone { .. }
            | NativeRcAction::WeakDrop { .. }
            | NativeRcAction::WeakUpgrade { .. }
            | NativeRcAction::GetMutUnchecked { .. }
            | NativeRcAction::StrongCount { .. }
            | NativeRcAction::WeakCount { .. }
            | NativeRcAction::IsUnique { .. }
            | NativeRcAction::WeakStrongCount { .. }
            | NativeRcAction::WeakWeakCount { .. }
            | NativeRcAction::WeakPtrEq { .. }
            | NativeRcAction::FromRaw { .. }
            | NativeRcAction::IncStrong { .. }
            | NativeRcAction::DecStrong { .. }
            | NativeRcAction::WeakAsPtr { .. }
            | NativeRcAction::WeakIntoRaw { .. }
            | NativeRcAction::WeakFromRaw { .. } => Err(decline(
                OpClass::Call,
                "action is forbidden under NativeRcTier::CountFree",
            )),
        }
    }

    fn emit_count_free_from_vec(
        &mut self,
        rc_ty: TypeId,
        pointee: NativeRcPointee,
        v_arg: ValueId,
    ) -> Res<Lowered> {
        let NativeRcPointee::Slice {
            elem_ty,
            elem_zst,
            elem_utf16_str,
            ..
        } = pointee
        else {
            return Err(decline(
                OpClass::Call,
                "CountFree NativeRc::FromVec requires Slice pointee",
            ));
        };
        let vec_ty = self.ty_of(v_arg)?;
        if !self.heap().is_native_vec_ty(self.table, vec_ty)
            || self.soa_vec_layout(vec_ty).is_some()
        {
            return Err(decline(
                OpClass::Call,
                "CountFree NativeRc::FromVec requires a non-SoA NativeVec source",
            ));
        }
        let v_expr = self.expr_of(v_arg)?;
        if elem_utf16_str {
            return Ok(Lowered::value(
                self.wrap_native_rc_val(rc_ty, jsast::member(v_expr, "buf")),
            ));
        }
        let is_bare = self.is_bare_arr_vec(vec_ty);
        let mut prelude = Vec::new();
        let v_ref = self.bind_ident_or_temp(v_expr, &mut prelude);
        let buf = if elem_zst {
            let align = self
                .table
                .get(elem_ty)
                .and_then(|d| d.layout.align())
                .unwrap_or(1)
                .max(1);
            jsast::num(align as f64)
        } else if is_bare {
            v_ref.clone()
        } else {
            jsast::member(v_ref.clone(), "buf")
        };
        let len_prop = if is_bare { "length" } else { "len" };
        let target = ptr::fat_slice(buf, jsast::num(0), jsast::member(v_ref, len_prop));
        Ok(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(rc_ty, target),
        ))
    }

    fn emit_count_free_from_slice_copy(
        &mut self,
        rc_ty: TypeId,
        pointee: NativeRcPointee,
        s_arg: ValueId,
    ) -> Res<Lowered> {
        let NativeRcPointee::Slice {
            elem_ty,
            elem_zst,
            elem_indirect,
            elem_ta,
            elem_utf16_str,
        } = pointee
        else {
            return Err(decline(
                OpClass::Call,
                "CountFree NativeRc::FromSliceCopy requires Slice pointee",
            ));
        };
        if elem_utf16_str {
            let s_expr = self.expr_of(s_arg)?;
            return Ok(Lowered::value(self.wrap_native_rc_val(rc_ty, s_expr)));
        }
        let s_expr = self.materialize_slice_arg(s_arg)?;
        if elem_zst {
            let align = self
                .table
                .get(elem_ty)
                .and_then(|d| d.layout.align())
                .unwrap_or(1)
                .max(1);
            let target = ptr::fat_slice(
                jsast::num(align as f64),
                jsast::num(0),
                ptr::slot_len(s_expr),
            );
            return Ok(Lowered::value(self.wrap_native_rc_val(rc_ty, target)));
        }
        let mut prelude = Vec::new();
        let s_ref = self.bind_ident_or_temp(s_expr, &mut prelude);
        let elem_needs_clone = elem_indirect
            || self.table.needs_clone(elem_ty)
            || self.table.needs_clone(self.table.peeled(elem_ty));
        let clone_ty = elem_needs_clone.then_some(elem_ty);
        let (copy_stmts, dst_id, l_id) =
            self.build_slice_copy_to_fresh_buf(s_ref, elem_ta, clone_ty);
        prelude.extend(copy_stmts);
        let target = ptr::fat_slice(dst_id, jsast::num(0), l_id);
        Ok(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(rc_ty, target),
        ))
    }

    fn emit_count_free_ptr_eq(
        &mut self,
        rc_ty: TypeId,
        pointee: &NativeRcPointee,
        lhs: ValueId,
        rhs: ValueId,
        check_meta: bool,
    ) -> Res<Lowered> {
        let a_expr = self.expr_of(lhs)?;
        let b_expr = self.expr_of(rhs)?;
        let mut prelude = Vec::new();
        let a_car = self.unwrap_native_rc_ref(rc_ty, a_expr, &mut prelude);
        let b_car = self.unwrap_native_rc_ref(rc_ty, b_expr, &mut prelude);
        let eq = match pointee {
            NativeRcPointee::Sized { indirect: true, .. }
            | NativeRcPointee::Slice {
                elem_utf16_str: true,
                ..
            } => jsast::binary(BinOp::StrictEq, a_car, b_car),
            NativeRcPointee::Str if !self.is_fat_str() => {
                jsast::binary(BinOp::StrictEq, a_car, b_car)
            }
            NativeRcPointee::Sized {
                indirect: false, ..
            } => {
                let a_id = self.bind_ident_or_temp(a_car, &mut prelude);
                let b_id = self.bind_ident_or_temp(b_car, &mut prelude);
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(BinOp::StrictEq, a_id.clone(), b_id.clone()),
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::StrictEq,
                            ptr::slot_buf(a_id.clone()),
                            ptr::slot_buf(b_id.clone()),
                        ),
                        jsast::binary(BinOp::StrictEq, ptr::slot_off(a_id), ptr::slot_off(b_id)),
                    ),
                )
            }
            NativeRcPointee::Slice {
                elem_utf16_str: false,
                ..
            }
            | NativeRcPointee::Str => {
                let a_id = self.bind_ident_or_temp(a_car, &mut prelude);
                let b_id = self.bind_ident_or_temp(b_car, &mut prelude);
                let buf_and_off = jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictEq,
                        ptr::slot_buf(a_id.clone()),
                        ptr::slot_buf(b_id.clone()),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        ptr::slot_off(a_id.clone()),
                        ptr::slot_off(b_id.clone()),
                    ),
                );
                let content_eq = if check_meta {
                    jsast::binary(
                        BinOp::And,
                        buf_and_off,
                        jsast::binary(
                            BinOp::StrictEq,
                            ptr::slot_len(a_id.clone()),
                            ptr::slot_len(b_id.clone()),
                        ),
                    )
                } else {
                    buf_and_off
                };
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(BinOp::StrictEq, a_id.clone(), b_id),
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::Gt, ptr::slot_len(a_id), jsast::num(0)),
                        content_eq,
                    ),
                )
            }
            NativeRcPointee::Dyn => jsast::binary(
                BinOp::StrictEq,
                jsast::member(a_car, ptr::PTR),
                jsast::member(b_car, ptr::PTR),
            ),
        };
        Ok(Lowered::Value(prelude, eq))
    }

    fn emit_count_free_raw_ptr(
        &mut self,
        rc_ty: TypeId,
        pointee_ty: TypeId,
        pointee: &NativeRcPointee,
        arg0: ValueId,
        by_value: bool,
    ) -> Res<Lowered> {
        let raw_expr = self.expr_of(arg0)?;
        let mut prelude = Vec::new();
        let carrier = if by_value {
            self.unwrap_native_rc_val(rc_ty, raw_expr, &mut prelude).0
        } else {
            self.unwrap_native_rc_ref(rc_ty, raw_expr, &mut prelude)
        };
        let out = match pointee {
            NativeRcPointee::Slice {
                elem_utf16_str: true,
                ..
            } => {
                return Err(decline(
                    OpClass::Call,
                    "raw pointer conversion on CountFree Utf16Str Rc<[u16]> is unsupported",
                ));
            }
            NativeRcPointee::Str if !self.is_fat_str() => self.str_to_bytes_mut(carrier),
            NativeRcPointee::Sized { .. } => self.ref_to_raw(pointee_ty, carrier),
            NativeRcPointee::Slice {
                elem_utf16_str: false,
                ..
            }
            | NativeRcPointee::Str
            | NativeRcPointee::Dyn => carrier,
        };
        Ok(Lowered::Value(prelude, out))
    }
}
