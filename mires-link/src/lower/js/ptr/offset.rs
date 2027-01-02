//! Pointer arithmetic, comparison, address/copy lowering, ref/raw conversions, fat-slice
//! builders, and `unwindow` folding.

use std::collections::BTreeSet;

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{OpKind, Proj, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr::{self, BUF, LEN, META, OFF, PTR};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, StandardOperation};
use mires_object::jir::types::{
    AdtKind, FieldIdx, FieldKey, IntWidth, RepresentationCandidate, TypeId, TypeKind, TypeTable,
    VariantIdx,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::{expr_has_side_effect, is_zero_num};
use super::super::value::{self, is_slot_pointee, size_of, CLONE_PARAM};
use super::super::{decline, match_shim_member, shim_call, JsCx, Res};
use super::cast::{type_fp, CAST_DEPTH};
use super::{
    is_non_object_literal, parse_slot_literal, peel_seq, peel_seq_ref, prop_access,
    ptr_addr_stride, sequenced, sequenced_vec, unwrap_offset_cond, unwrap_rt_box, FatSliceExpr,
    PtrForm, PtrOperand, RawPtrExpr, RefExpr, ScaledSlotExpr, SlotExpr, SlotLiteralKind,
    WindowSlotExpr,
};

/// Request parameters for [`JsCx::try_build_windowed_chunk_slice`].
struct WindowedChunkSliceReq<'e> {
    result_val: Option<ValueId>,
    data_val: Option<ValueId>,
    pointee: TypeId,
    element: TypeId,
    arr_elem: TypeId,
    length: u64,
    data: &'e Expr,
    meta: &'e Expr,
}

/// Request parameters for [`JsCx::build_fat_for_value`], bundling optional SSA provenance
/// (`result_val`, `data_val`) and source pointer type (`data_ty`) with the fat-pointer halves.
pub(in super::super) struct FatPtrBuildSpec {
    result_val: Option<ValueId>,
    data_val: Option<ValueId>,
    pointee: TypeId,
    mutable: bool,
    data_ty: Option<TypeId>,
    data: Expr,
    meta: Expr,
}

impl FatPtrBuildSpec {
    #[inline]
    #[must_use]
    pub(in super::super) fn with_data_ty(mut self, data_ty: Option<TypeId>) -> Self {
        self.data_ty = data_ty;
        self
    }

    #[inline]
    #[must_use]
    pub(in super::super) fn with_result_val(mut self, result_val: Option<ValueId>) -> Self {
        self.result_val = result_val;
        self
    }

    #[inline]
    #[must_use]
    pub(in super::super) fn with_data_val(mut self, data_val: Option<ValueId>) -> Self {
        self.data_val = data_val;
        self
    }
}

impl<'a> JsCx<'a> {
    /// Computes `(p + count * size) >>> 0` (or `(p + count) >>> 0` when `size == 1`) for a
    /// World-2 linear address `p`.
    fn world2_offset_expr(p: Expr, count: Expr, size: u64) -> Expr {
        let delta = if size == 1 {
            count
        } else if let Expr::Num(n) = count {
            let scaled = n * (size as f64);
            if scaled.is_finite()
                && scaled.fract() == 0.0
                && scaled >= f64::from(i32::MIN)
                && scaled <= f64::from(i32::MAX)
            {
                jsast::num(scaled)
            } else {
                jsast::call(
                    jsast::member(jsast::id("Math"), "imul"),
                    vec![Expr::Num(n), jsast::num(size as f64)],
                )
            }
        } else {
            jsast::call(
                jsast::member(jsast::id("Math"), "imul"),
                vec![count, jsast::num(size as f64)],
            )
        };
        jsast::binary(
            BinOp::UShr,
            jsast::binary(BinOp::Add, p, delta),
            jsast::num(0),
        )
    }

    /// `pointer.add(count)` (`ptr.rs::add`).
    #[cfg(test)]
    pub fn ptr_add(&mut self, pointee: TypeId, pointer: Expr, count: Expr) -> Expr {
        self.ptr_add_val(pointee, pointer, None, count)
    }

    /// `ValueId`-preserving variant of [`Self::ptr_add`] so expression fusion never loses
    /// `World2Linear` provenance.
    pub(in super::super) fn ptr_add_val(
        &mut self,
        pointee: TypeId,
        pointer: Expr,
        ptr_val: Option<ValueId>,
        count: Expr,
    ) -> Expr {
        self.ptr_add_raw(pointee, RawPtrExpr::from_expr(pointer), ptr_val, count)
            .into_expr()
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches raw pointer arithmetic across World-2, window, scaled, prefix/field, and plain slots"
    )]
    fn ptr_add_raw(
        &mut self,
        pointee: TypeId,
        pointer: RawPtrExpr,
        ptr_val: Option<ValueId>,
        count: Expr,
    ) -> RawPtrExpr {
        if count == jsast::num(0) {
            return pointer;
        }
        let size = size_of(self.table, pointee);
        if size == Some(0) {
            return pointer;
        }
        let ptr_summary = self.ptr_summary_of_val_or_expr(ptr_val, pointer.as_expr());
        let elem_size = size.unwrap_or(1);
        if ptr_summary.world.is_world2_linear() {
            return RawPtrExpr::from_expr(Self::world2_offset_expr(
                pointer.into_expr(),
                count,
                elem_size,
            ));
        }
        let needs_w2_guard = ptr_summary.world.needs_w2_guard();
        let is_array = self.flat_array_shape(pointee).is_some()
            || self.byte_layout_union_size(pointee).is_some();
        let mut ptr_expr = pointer.into_expr();
        // A plain `{ $b, $o }` or fat-slice `{ $b, $o, $l }` literal with a numeric `$o` and no
        // `$w`/`$s`/`$f`/`$pr`/`$es` provenance fields is never dangling, so emit a monomorphic
        // `{ $b, $o }` slot directly instead of `count === 0 ? pointer : slot` (which mixes a
        // 3-property slice hidden class with a 2-property slot hidden class in hot loops).
        if is_array && !needs_w2_guard {
            let (prefix, tail) = peel_seq(ptr_expr);
            if let Some(lit) = parse_slot_literal(&tail) {
                let const_width = match lit.kind {
                    SlotLiteralKind::Window { width } => match width {
                        Expr::Num(w) if w.is_finite() && *w >= 1.0 && w.fract() == 0.0 => {
                            Some(*w as u64)
                        }
                        _ => None,
                    },
                    SlotLiteralKind::Extended if lit.extras_droppable => {
                        if let Expr::Object(entries) = &tail {
                            let mut found_w = None;
                            let mut ok = true;
                            for (k, v) in entries {
                                match k.as_str() {
                                    BUF | OFF | LEN => {}
                                    other if other == ptr::WINDOW => {
                                        if let Expr::Num(w) = v {
                                            if w.is_finite() && *w >= 1.0 && w.fract() == 0.0 {
                                                found_w = Some(*w as u64);
                                            } else {
                                                ok = false;
                                            }
                                        } else {
                                            ok = false;
                                        }
                                    }
                                    _ => ok = false,
                                }
                            }
                            if ok {
                                found_w
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(w) = const_width {
                    if lit.extras_droppable
                        && jsast::is_droppable(lit.off)
                        && self.is_definitely_number_expr(lit.off)
                    {
                        let buf = lit.buf.clone();
                        let step = if w == 1 {
                            count
                        } else if let Expr::Num(n) = count {
                            let prod = n * (w as f64);
                            if prod.is_finite() && prod.fract() == 0.0 {
                                jsast::num(prod)
                            } else {
                                jsast::binary(BinOp::Mul, Expr::Num(n), jsast::num(w as f64))
                            }
                        } else {
                            jsast::binary(BinOp::Mul, count, jsast::num(w as f64))
                        };
                        let off = if is_zero_num(lit.off) {
                            step
                        } else {
                            jsast::binary(BinOp::Add, lit.off.clone(), step)
                        };
                        return RawPtrExpr::from_expr(sequenced_vec(
                            prefix,
                            ptr::window_slot(buf, off, w),
                        ));
                    }
                }
            }
            ptr_expr = sequenced_vec(prefix, tail);
        }
        if !is_array && !needs_w2_guard {
            let (prefix, tail) = peel_seq(ptr_expr);
            if let Some(lit) = parse_slot_literal(&tail) {
                let plain_or_slice = matches!(
                    lit.kind,
                    SlotLiteralKind::Plain | SlotLiteralKind::Slice { .. }
                );
                if plain_or_slice
                    && lit.extras_droppable
                    && jsast::is_droppable(lit.off)
                    && self.is_definitely_number_expr(lit.off)
                {
                    let buf = lit.buf.clone();
                    let off = if is_zero_num(lit.off) {
                        count
                    } else {
                        jsast::binary(BinOp::Add, lit.off.clone(), count)
                    };
                    return RawPtrExpr::from_expr(sequenced_vec(prefix, ptr::slot(buf, off)));
                }
            }
            ptr_expr = sequenced_vec(prefix, tail);
        }
        let count_nonzero_const = matches!(count, Expr::Num(n) if n != 0.0);
        let keep_scale = size == Some(1) && !self.plans.byte_views.elide_scale_scalar();
        let static_prefix_or_field =
            !is_array && Self::is_statically_prefix_or_field_slot_expr(&ptr_expr);
        let ident_val = ptr_val.or_else(|| match &ptr_expr {
            Expr::Ident(name) => self.unique_ssa_ident_value(name),
            _ => None,
        });
        let may_be_prefix_or_field = !is_array
            && !ident_val.is_some_and(|v| self.is_deferred_unscale_scalar(v))
            && (static_prefix_or_field
                || Self::is_maybe_prefix_expr(&ptr_expr)
                || ident_val.is_some_and(|v| self.may_be_prefix_or_field_slot_val(v)));
        let reads: &[&str] = if is_array {
            &[BUF, OFF, ptr::WINDOW]
        } else if keep_scale {
            &[BUF, OFF, ptr::SCALE]
        } else {
            &[BUF, OFF]
        };
        let (p_setup, pointer) =
            if (needs_w2_guard || may_be_prefix_or_field) && !matches!(ptr_expr, Expr::Ident(_)) {
                let (setup, id) = self.reread(ptr_expr, &[]);
                (setup, id)
            } else {
                self.reread(ptr_expr, reads)
            };
        let byte_view_free_for_ptr = self.plans.byte_views.proxy_free()
            || (size != Some(1) && ptr_summary.byte_view.elide_scale_scalar());
        let pointer_proven_numeric_slot = !is_array
            && !keep_scale
            && !needs_w2_guard
            && !may_be_prefix_or_field
            && byte_view_free_for_ptr
            && ident_val.is_some_and(|v| self.is_proven_numeric_off_slot_val(v));
        let (c_setup, count) = if count_nonzero_const
            || (pointer_proven_numeric_slot && !expr_has_side_effect(&count))
        {
            (None, count)
        } else {
            self.reread(count, &[])
        };
        let slot: RawPtrExpr = if is_array {
            let plain = SlotExpr::from_expr(pointer.clone()).offset_elements(count.clone());
            let win = WindowSlotExpr::from_expr(pointer.clone()).offset_windows(count.clone());
            RawPtrExpr::from_expr(jsast::cond(
                jsast::binary(
                    BinOp::StrictNe,
                    ptr::slot_window(pointer.clone()),
                    jsast::undefined(),
                ),
                win.into_expr(),
                plain.into_expr(),
            ))
        } else if keep_scale {
            ScaledSlotExpr::from_expr(pointer.clone())
                .offset_bytes(count.clone())
                .into_raw()
        } else {
            SlotExpr::from_expr(pointer.clone())
                .offset_elements(count.clone())
                .into_raw()
        };
        let step_expr = if static_prefix_or_field {
            RawPtrExpr::from_expr(pointer.clone())
                .offset_wrapping(count.clone(), elem_size)
                .into_expr()
        } else if may_be_prefix_or_field {
            let prop_undef = |prop: ptr::PtrProp| {
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(pointer.clone(), prop.as_str()),
                    jsast::undefined(),
                )
            };
            let mut numeric_non_prefix = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, ptr::slot_off(pointer.clone())),
                        jsast::string("number"),
                    ),
                    prop_undef(ptr::PtrProp::Provenance),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        prop_undef(ptr::PtrProp::FieldParent),
                        prop_undef(ptr::PtrProp::FieldOwned),
                    ),
                    jsast::binary(
                        BinOp::And,
                        prop_undef(ptr::PtrProp::ByteOff),
                        jsast::binary(
                            BinOp::And,
                            prop_undef(ptr::PtrProp::ElemSize),
                            prop_undef(ptr::PtrProp::PrefixView),
                        ),
                    ),
                ),
            );
            if !keep_scale {
                numeric_non_prefix = jsast::binary(
                    BinOp::And,
                    numeric_non_prefix,
                    prop_undef(ptr::PtrProp::Scale),
                );
            }
            jsast::cond(
                numeric_non_prefix,
                slot.into_expr(),
                RawPtrExpr::from_expr(pointer.clone())
                    .offset_wrapping(count.clone(), elem_size)
                    .into_expr(),
            )
        } else {
            slot.into_expr()
        };
        let w1_result = if count_nonzero_const || pointer_proven_numeric_slot {
            step_expr
        } else {
            jsast::cond(
                jsast::binary(BinOp::StrictEq, count.clone(), jsast::num(0)),
                pointer.clone(),
                step_expr,
            )
        };
        let result = if needs_w2_guard {
            let w2_expr = Self::world2_offset_expr(pointer.clone(), count, elem_size);
            jsast::cond(Self::world2_ptr_guard(&pointer), w2_expr, w1_result)
        } else {
            w1_result
        };
        let mut seq = Vec::new();
        if let Some(s) = p_setup {
            seq.push(s);
        }
        if let Some(s) = c_setup {
            seq.push(s);
        }
        RawPtrExpr::from_expr(sequenced_vec(seq, result))
    }

    /// `pointer.wrapping_add(count)` (`ptr.rs::wrapping_add`, test helper).
    #[cfg(test)]
    pub fn ptr_wrapping_add(&mut self, pointee: TypeId, pointer: Expr, count: Expr) -> Expr {
        self.ptr_wrapping_add_val(pointee, pointer, None, count)
    }

    /// `pointer.wrapping_add(count)` (`ptr.rs::wrapping_add`) with `ValueId` provenance so
    /// expression fusion never loses `World2Linear`.
    pub(in super::super) fn ptr_wrapping_add_val(
        &mut self,
        pointee: TypeId,
        pointer: Expr,
        ptr_val: Option<ValueId>,
        count: Expr,
    ) -> Expr {
        self.ptr_wrapping_add_raw(pointee, RawPtrExpr::from_expr(pointer), ptr_val, count)
            .into_expr()
    }

    fn ptr_wrapping_add_raw(
        &mut self,
        pointee: TypeId,
        pointer: RawPtrExpr,
        ptr_val: Option<ValueId>,
        count: Expr,
    ) -> RawPtrExpr {
        if count == jsast::num(0) {
            return pointer;
        }
        let size = size_of(self.table, pointee).unwrap_or(1);
        if size == 0 {
            return pointer;
        }
        let ptr_summary = self.ptr_summary_of_val_or_expr(ptr_val, pointer.as_expr());
        if ptr_summary.world.is_world2_linear() {
            return RawPtrExpr::from_expr(Self::world2_offset_expr(
                pointer.into_expr(),
                count,
                size,
            ));
        }
        if self.opts.is_optimized() && self.is_proven_zero_ptr_expr(pointer.as_expr()) && size > 0 {
            if size == 1 {
                return RawPtrExpr::from_expr(if self.is_definitely_number_expr(&count) {
                    count
                } else {
                    jsast::binary(BinOp::Mul, count, jsast::num(1))
                });
            }
            return RawPtrExpr::from_expr(jsast::binary(
                BinOp::Mul,
                count,
                jsast::num(size as f64),
            ));
        }
        if size > 0
            && (self.flat_array_shape(pointee).is_some()
                || self.byte_layout_union_size(pointee).is_some())
        {
            let (p_setup, p) = self.reread(pointer.into_expr(), &[BUF, OFF, ptr::WINDOW]);
            let (c_setup, c) = self.reread(count, &[]);
            let is_win = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, p.clone(), jsast::null()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(jsast::UnOp::TypeOf, p.clone()),
                        jsast::string("object"),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    ptr::slot_window(p.clone()),
                    jsast::undefined(),
                ),
            );
            let win_slot = WindowSlotExpr::from_expr(p.clone()).offset_windows(c.clone());
            let fallback = RawPtrExpr::from_expr(p).offset_wrapping(c, size);
            let mut seq = Vec::new();
            if let Some(s) = p_setup {
                seq.push(s);
            }
            if let Some(s) = c_setup {
                seq.push(s);
            }
            let res = jsast::cond(is_win, win_slot.into_expr(), fallback.into_expr());
            return RawPtrExpr::from_expr(sequenced_vec(seq, res));
        }
        pointer.offset_wrapping(count, size)
    }

    /// `a.offset_from(b)` (`ptr.rs::offset_from`) with `ValueId` provenance.
    pub(in super::super) fn ptr_offset_from_val(
        &self,
        pointee: TypeId,
        lhs: Expr,
        rhs: Expr,
        lhs_val: Option<ValueId>,
        rhs_val: Option<ValueId>,
    ) -> Expr {
        let lhs_op = PtrOperand::with_val(self, lhs, lhs_val);
        let rhs_op = PtrOperand::with_val(self, rhs, rhs_val);
        self.ptr_offset_from_operands(pointee, lhs_op, rhs_op)
    }

    pub(in super::super) fn ptr_offset_from_operands(
        &self,
        pointee: TypeId,
        lhs: PtrOperand,
        rhs: PtrOperand,
    ) -> Expr {
        let Some(size) = size_of(self.table, pointee) else {
            return lhs.into_raw().offset_from(rhs.into_raw());
        };
        if size == 0 {
            return jsast::binary(BinOp::Sub, lhs.into_expr(), rhs.into_expr());
        }
        let lhs_w = lhs.world();
        let rhs_w = rhs.world();
        if lhs_w.is_world2_linear() && rhs_w.is_world2_linear() {
            let diff = jsast::binary(
                BinOp::BitOr,
                jsast::binary(BinOp::Sub, lhs.into_expr(), rhs.into_expr()),
                jsast::num(0),
            );
            return if size == 1 {
                diff
            } else {
                jsast::binary(
                    BinOp::BitOr,
                    jsast::binary(BinOp::Div, diff, jsast::num(size as f64)),
                    jsast::num(0),
                )
            };
        }
        if size > 1 {
            return shim_call(
                ShimHelper::OffsetFrom,
                vec![lhs.into_expr(), rhs.into_expr(), jsast::num(size as f64)],
            );
        }
        lhs.into_raw().offset_from(rhs.into_raw())
    }

    /// `lhs == rhs` on two pointers (`ptr.rs::eq`).
    pub fn ptr_eq(&self, pointer_ty: TypeId, lhs: Expr, rhs: Expr) -> Expr {
        let lhs_op = PtrOperand::from_expr(self, lhs);
        let rhs_op = PtrOperand::from_expr(self, rhs);
        self.ptr_eq_operands(pointer_ty, lhs_op, rhs_op)
    }

    /// `lhs == rhs` on two typed [`PtrOperand`]s, dispatching on [`PtrForm::of`] and querying
    /// `fn_ptr_world` by `ValueId` without `ident_ptr_world` string fallback when `ValueId`s are
    /// present.
    pub(in super::super) fn ptr_eq_operands(
        &self,
        pointer_ty: TypeId,
        lhs: PtrOperand,
        rhs: PtrOperand,
    ) -> Expr {
        match PtrForm::of(self, pointer_ty) {
            PtrForm::FatSlice { .. } => lhs.into_fat_slice().eq(rhs.into_fat_slice()),
            PtrForm::FatMeta { .. } => lhs.into_raw().fat_eq(rhs.into_raw()),
            PtrForm::ThinStr
            | PtrForm::Zst { .. }
            | PtrForm::SoaElem { .. }
            | PtrForm::Window { .. }
            | PtrForm::Slot { .. }
            | PtrForm::ThinRef { .. }
            | PtrForm::Opaque => {
                if lhs.is_world2_linear() && rhs.is_world2_linear() {
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::binary(BinOp::UShr, lhs.into_expr(), jsast::num(0)),
                        jsast::binary(BinOp::UShr, rhs.into_expr(), jsast::num(0)),
                    )
                } else {
                    lhs.into_raw().eq(rhs.into_raw())
                }
            }
        }
    }

    /// `lhs < rhs` and its siblings on two typed [`PtrOperand`]s, dispatching on [`PtrForm::of`].
    pub(in super::super) fn ptr_cmp_operands(
        &self,
        pointer_ty: TypeId,
        op: BinOp,
        lhs: PtrOperand,
        rhs: PtrOperand,
    ) -> Expr {
        match PtrForm::of(self, pointer_ty) {
            PtrForm::FatSlice { elem_ty } => {
                let elem_size = elem_ty.and_then(|e| size_of(self.table, e)).unwrap_or(1);
                lhs.into_fat_slice()
                    .cmp(op, rhs.into_fat_slice(), elem_size)
            }
            PtrForm::FatMeta { .. } => lhs.into_raw().fat_cmp(op, rhs.into_raw()),
            form @ (PtrForm::ThinStr
            | PtrForm::Zst { .. }
            | PtrForm::SoaElem { .. }
            | PtrForm::Window { .. }
            | PtrForm::Slot { .. }
            | PtrForm::ThinRef { .. }
            | PtrForm::Opaque) => {
                if lhs.is_world2_linear() && rhs.is_world2_linear() {
                    jsast::binary(
                        op,
                        jsast::binary(BinOp::UShr, lhs.into_expr(), jsast::num(0)),
                        jsast::binary(BinOp::UShr, rhs.into_expr(), jsast::num(0)),
                    )
                } else {
                    let elem_size = form
                        .pointee()
                        .and_then(|pt| size_of(self.table, pt))
                        .unwrap_or(1);
                    lhs.into_raw().cmp(op, rhs.into_raw(), elem_size)
                }
            }
        }
    }

    /// The address of `pointer` (`ptr.rs::addr`), exposing provenance for `with_exposed_provenance`.
    pub fn ptr_addr(&self, pointee: TypeId, pointer: Expr) -> Expr {
        let ptr_op = PtrOperand::from_expr(self, pointer);
        self.ptr_addr_operand(pointee, ptr_op)
    }

    /// Typed [`PtrOperand`] counterpart to [`Self::ptr_addr`].
    pub(in super::super) fn ptr_addr_operand(&self, pointee: TypeId, pointer: PtrOperand) -> Expr {
        if pointer.is_world2_linear() {
            return jsast::binary(BinOp::UShr, pointer.into_expr(), jsast::num(0));
        }
        let stride = ptr_addr_stride(self.table, pointee);
        pointer.into_raw().addr(stride)
    }

    /// Strict-provenance address of `pointer` (`ptr.addr()` / `mem::transmute::<*const T, usize>`):
    /// returns the exact same synthetic address without registering a `WeakRef` in `_live_addrs`.
    pub fn ptr_addr_noexpose(&self, pointee: TypeId, pointer: Expr) -> Expr {
        let ptr_op = PtrOperand::from_expr(self, pointer);
        self.ptr_addr_noexpose_operand(pointee, ptr_op)
    }

    /// Typed [`PtrOperand`] counterpart to [`Self::ptr_addr_noexpose`].
    pub(in super::super) fn ptr_addr_noexpose_operand(
        &self,
        pointee: TypeId,
        pointer: PtrOperand,
    ) -> Expr {
        if pointer.is_world2_linear() {
            return jsast::binary(BinOp::UShr, pointer.into_expr(), jsast::num(0));
        }
        let stride = ptr_addr_stride(self.table, pointee);
        pointer.into_raw().addr_noexpose(stride)
    }

    /// Whether a single-element `copy`/`copy_nonoverlapping` for `pointee` can lower directly to
    /// an inline slot load/store (zero shim calls, zero slot-record allocations).
    pub(in super::super) fn can_inline_copy_one(&self, pointee: TypeId) -> bool {
        let heap = self.heap();
        heap.is_unregistered_typed_heap()
            && !heap.non_rc_raw_alloc_reachable()
            && !self.plans.byte_views.raw_byte_derefs()
            && self.plans.byte_views.elide_scale_scalar()
            && !heap.needs_box_tracking(self.table, pointee)
            && !self.interns.contains_str("__proto__")
            && self.soa_layout(pointee).is_none()
            && is_slot_pointee(self.table, pointee)
            && self.flat_array_shape(pointee).is_none()
    }

    /// Lowers a single-element `copy`/`copy_nonoverlapping` whose `src` is a bare indirect
    /// reference (eliding `__rt.box`) directly into a clone + `deref_write` into `dst`.
    pub fn ptr_copy_one_from_ref(
        &mut self,
        pointee: TypeId,
        dst: Expr,
        src_ref: Expr,
    ) -> Res<Vec<Stmt>> {
        if self.table.is_zst(pointee) {
            return Ok(Vec::new());
        }
        if let Some(layout) = self.soa_layout(pointee) {
            return Ok(self.soa_ptr_copy(layout, dst, src_ref, jsast::num(1), true));
        }
        let mut stmts = Vec::new();
        let src_val = if self.table.needs_clone(pointee) {
            let (bind, tmp) = self.temp(src_ref);
            stmts.push(bind);
            self.clone_value(pointee, tmp)
        } else {
            src_ref
        };
        let dst_expr = if matches!(dst, Expr::Ident(_))
            || matches!(unwrap_offset_cond(dst.clone()), Expr::Object(_))
        {
            dst
        } else {
            let (bind, id) = self.temp(dst);
            stmts.push(bind);
            id
        };
        stmts.extend(self.deref_write(pointee, dst_expr, src_val)?);
        Ok(stmts)
    }

    /// `ptr::copy`/`copy_nonoverlapping` as a statement (`ptr.rs::copy`).
    #[expect(
        dead_code,
        reason = "public non-ValueId ptr_copy entry retained alongside ptr_copy_val"
    )]
    pub fn ptr_copy(
        &mut self,
        pointee: TypeId,
        dst: Expr,
        src: Expr,
        count: Expr,
        overlapping: bool,
        count_is_one: bool,
    ) -> Vec<Stmt> {
        let dst = PtrOperand::from_expr(self, dst);
        let src = PtrOperand::from_expr(self, src);
        self.ptr_copy_val(pointee, dst, src, count, overlapping, count_is_one)
    }

    /// [`PtrOperand`]-preserving variant of [`Self::ptr_copy`]: emits direct
    /// `__rt._w2_u8.copyWithin` with exact `size_of(pointee)` byte scaling for `World2Linear`
    /// pointers, and passes element stride `es` to `copy`/`copy_nonoverlapping` for
    /// `MixedStraddling` World-2 pointers.
    pub(in super::super) fn ptr_copy_val(
        &mut self,
        pointee: TypeId,
        dst: PtrOperand,
        src: PtrOperand,
        count: Expr,
        overlapping: bool,
        count_is_one: bool,
    ) -> Vec<Stmt> {
        if self.table.is_zst(pointee) {
            return Vec::new();
        }
        if let Some(layout) = self.soa_layout(pointee) {
            return self.soa_ptr_copy(
                layout,
                dst.into_expr(),
                src.into_expr(),
                count,
                count_is_one,
            );
        }
        let size = size_of(self.table, pointee).unwrap_or(1);
        let dst_w = dst.world();
        let src_w = src.world();
        let dst = dst.into_expr();
        let src = src.into_expr();
        if dst_w.is_world2_linear() && src_w.is_world2_linear() {
            if count == jsast::num(0) {
                return Vec::new();
            }
            let mut stmts = Vec::new();
            let doff = jsast::binary(BinOp::BitAnd, dst, jsast::num(0x7fff_ffff_u32));
            let (bind_s, soff) = self.temp(jsast::binary(
                BinOp::BitAnd,
                src,
                jsast::num(0x7fff_ffff_u32),
            ));
            stmts.push(bind_s);
            let bytes = if count_is_one || count == jsast::num(1) {
                jsast::num(size as f64)
            } else if size == 1 {
                count
            } else {
                jsast::call(
                    jsast::member(jsast::id("Math"), "imul"),
                    vec![count, jsast::num(size as f64)],
                )
            };
            stmts.push(jsast::expr_stmt(jsast::method_call(
                jsast::member(jsast::id("__rt"), ShimHelper::W2U8.name()),
                "copyWithin",
                vec![doff, soff.clone(), jsast::binary(BinOp::Add, soff, bytes)],
            )));
            return stmts;
        }
        let w2_guarded = dst_w.needs_w2_guard()
            || src_w.needs_w2_guard()
            || dst_w.is_world2_linear()
            || src_w.is_world2_linear();
        if !w2_guarded
            && (count_is_one || count == jsast::num(1))
            && self.can_inline_copy_one(pointee)
        {
            let src_elem = SlotExpr::from_expr(src).read(self);
            let (mut dst_stmts, dst_target) = SlotExpr::from_expr(dst).element_target(self);
            if self.table.needs_clone(pointee) {
                let (bind, val) = self.temp(src_elem);
                let cloned = self.clone_value(pointee, val);
                let mut out = Vec::with_capacity(dst_stmts.len() + 2);
                out.push(bind);
                out.extend(dst_stmts);
                out.push(jsast::assign_stmt(dst_target, cloned));
                return out;
            }
            dst_stmts.push(jsast::assign_stmt(dst_target, src_elem));
            return dst_stmts;
        }
        let helper = if overlapping {
            ShimHelper::Copy
        } else {
            ShimHelper::CopyNonoverlapping
        };
        let is_bool_pointee = matches!(
            value::kind(self.table, self.table.peeled(pointee)),
            Some(TypeKind::Bool)
        );
        let stride_arg = if w2_guarded {
            if size > 1 {
                Some(jsast::num(size as f64))
            } else if is_bool_pointee {
                Some(jsast::num(-1.0))
            } else {
                None
            }
        } else {
            None
        };
        let mut args = vec![dst, src, count];
        if self.table.needs_clone(pointee) {
            args.push(jsast::arrow(
                vec![CLONE_PARAM.to_string()],
                self.clone_value(pointee, jsast::id(CLONE_PARAM)),
            ));
            if self.can_direct_plain_store(pointee) {
                args.push(Expr::Bool(true));
            } else if stride_arg.is_some() {
                args.push(jsast::undefined());
            }
        } else if stride_arg.is_some() {
            args.push(jsast::undefined());
            args.push(jsast::undefined());
        }
        if let Some(stride) = stride_arg {
            args.push(stride);
        }
        vec![jsast::expr_stmt(shim_call(helper, args))]
    }

    /// `&value as *const T` (`ptr.rs::ref_to_raw`).
    pub fn ref_to_raw(&self, pointee: TypeId, reference: Expr) -> Expr {
        self.ref_to_raw_typed(pointee, RefExpr::from_expr(reference))
            .into_expr()
    }

    fn ref_to_raw_typed(&self, pointee: TypeId, reference: RefExpr) -> RawPtrExpr {
        if self.soa_layout(pointee).is_some() {
            return RawPtrExpr::from_expr(reference.into_expr());
        }
        if self.table.unsized_tail(pointee).is_some() {
            return RawPtrExpr::from_expr(shim_call(
                ShimHelper::TailRaw,
                vec![reference.into_expr()],
            ));
        }
        if !is_slot_pointee(self.table, pointee) || !self.table.is_indirect(pointee) {
            return RawPtrExpr::from_expr(reference.into_expr());
        }
        reference.into_raw_indirect().into_raw()
    }

    /// `&*raw` (`ptr.rs::raw_to_ref`).
    pub fn raw_to_ref(&mut self, pointee: TypeId, raw: Expr) -> Expr {
        self.raw_to_ref_typed(pointee, RawPtrExpr::from_expr(raw))
            .into_expr()
    }

    fn raw_to_ref_typed(&mut self, pointee: TypeId, raw: RawPtrExpr) -> RefExpr {
        if self.soa_layout(pointee).is_some() {
            return RefExpr::from_expr(raw.into_expr());
        }
        if self.table.unsized_tail(pointee).is_some() {
            let heap = self.heap();
            if heap.is_unregistered_typed_heap()
                && !heap.raw_alloc_reachable()
                && !heap.needs_box_tracking(self.table, pointee)
                && !heap.is_rc_retyped(self.table.peeled(pointee))
                && !crate::analysis::heap::leaf_unsized_tail_ty(self.table, pointee)
                    .is_some_and(|t| heap.is_rc_retyped(self.table.peeled(t)))
            {
                let rp_id = jsast::id("$rp");
                let s_id = jsast::id("$s");
                let is_obj = jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::StrictNe, s_id.clone(), jsast::null()),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(jsast::UnOp::TypeOf, s_id.clone()),
                            jsast::string("object"),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(s_id.clone(), ptr::SCALE),
                        jsast::undefined(),
                    ),
                );
                let record = jsast::cond(
                    is_obj,
                    jsast::index(ptr::slot_buf(s_id.clone()), ptr::slot_off(s_id.clone())),
                    s_id,
                );
                return RefExpr::from_expr(jsast::call(
                    jsast::arrow_block(
                        vec!["$rp".to_owned()],
                        vec![
                            jsast::const_("$s", jsast::member(rp_id.clone(), PTR)),
                            jsast::ret(jsast::object_of(vec![
                                (PTR, record),
                                (META, jsast::member(rp_id, META)),
                            ])),
                        ],
                    ),
                    vec![raw.into_expr()],
                ));
            }
            return RefExpr::from_expr(shim_call(ShimHelper::TailRef, vec![raw.into_expr()]));
        }
        if self.needs_byte_slice_ref() {
            if let Some(TypeKind::Slice(element)) =
                value::kind(self.table, self.table.peeled(pointee))
            {
                if let Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    signed,
                }) = value::kind(self.table, self.table.peeled(*element))
                {
                    return RefExpr::from_expr(
                        raw.into_fat_slice_unchecked()
                            .byte_slice_ref(*signed)
                            .into_expr(),
                    );
                }
            }
        }
        if !is_slot_pointee(self.table, pointee) || !self.table.is_indirect(pointee) {
            return RefExpr::from_expr(raw.into_expr());
        }
        if let Some((element, length)) = self.flat_array_shape(pointee) {
            return RefExpr::from_expr(self.raw_array_to_ref(
                pointee,
                element,
                length,
                raw.into_expr(),
            ));
        }
        // Indirect POD aggregates (e.g. `GenericArray<u8, N>`, `Atomic<T>`) may be dereferenced
        // through `&mut *raw_ptr` on uninitialized slots (`MaybeUninit`, `Vec::with_capacity` +
        // `set_len` + `fill_with`). Lazily materialize the aggregate skeleton when reading
        // `undefined` so downstream in-place writes and `box`/`pod_byte_view` alias the slot.
        if let Some(dag) = self.pod_init_dag(pointee) {
            match unwrap_rt_box(unwrap_offset_cond(raw.into_expr())) {
                Ok((prefix, inner)) => return RefExpr::from_expr(sequenced_vec(prefix, inner)),
                Err(raw) => {
                    return RefExpr::from_expr(self.emit_pod_init_ref_guarded(raw, dag));
                }
            }
        }
        RefExpr::from_expr(raw.into_slot_unchecked().read(self))
    }

    /// Emits `__rt.pod_init_ref(raw, dag)` with an inline fast-path guard in `ReleaseSpeed` so
    /// already-initialized numeric slots skip the runtime helper call (`typeof off !== "string"`
    /// preserves polluted-prototype safety for string-keyed field slots).
    pub(in super::super) fn emit_pod_init_ref_guarded(&mut self, raw: Expr, dag: Expr) -> Expr {
        if self.opts.is_optimized()
            && self.opts.profile() != Some(mires_object::opts::Profile::ReleaseSize)
        {
            let (mut prefix, target) = super::slot_element_target_parts(self, raw);
            if let jsast::AssignTarget::Index(buf_box, off_box) = target {
                let buf = if matches!(buf_box.as_ref(), Expr::Ident(_)) {
                    *buf_box
                } else {
                    let tmp = self.alloc_temp();
                    prefix.push(jsast::assign(
                        jsast::AssignTarget::Ident(tmp.clone()),
                        *buf_box,
                    ));
                    jsast::id(tmp)
                };
                let off_is_numeric = matches!(
                    off_box.as_ref(),
                    Expr::Num(_)
                        | Expr::Binary(BinOp::Add | BinOp::Sub | BinOp::BitOr | BinOp::UShr, _, _)
                );
                let off = if matches!(off_box.as_ref(), Expr::Ident(_) | Expr::Num(_)) {
                    *off_box
                } else {
                    let tmp = self.alloc_temp();
                    prefix.push(jsast::assign(
                        jsast::AssignTarget::Ident(tmp.clone()),
                        *off_box,
                    ));
                    jsast::id(tmp)
                };
                let val_tmp = self.alloc_temp();
                let read_assign = jsast::assign(
                    jsast::AssignTarget::Ident(val_tmp.clone()),
                    jsast::index(buf.clone(), off.clone()),
                );
                let defined = jsast::binary(BinOp::StrictNe, read_assign, jsast::undefined());
                let cond = if off_is_numeric {
                    defined
                } else {
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::unary(UnOp::TypeOf, off.clone()),
                            jsast::string("string"),
                        ),
                        defined,
                    )
                };
                let slow = shim_call(ShimHelper::PodInitRef, vec![ptr::slot(buf, off), dag]);
                return sequenced_vec(prefix, jsast::cond(cond, jsast::id(val_tmp), slow));
            }
            return sequenced_vec(prefix, target.into_expr());
        }
        shim_call(ShimHelper::PodInitRef, vec![raw, dag])
    }

    /// Emits `__rt.pod_init_slot(value, dag)` (returning `value`) with an inline fast-path guard
    /// in `ReleaseSpeed` so already-initialized numeric slots and null/dangling numeric pointers
    /// skip the runtime helper call while preserving polluted-prototype safety on string keys.
    pub(super) fn emit_pod_init_slot_value_guarded(&mut self, value: Expr, dag: Expr) -> Expr {
        if self.opts.is_optimized()
            && self.opts.profile() != Some(mires_object::opts::Profile::ReleaseSize)
        {
            let (setup, slot) = self.reread(value, &[]);
            let is_slot_obj = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, slot.clone(), jsast::null()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, slot.clone()),
                        jsast::string("object"),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    ptr::slot_buf(slot.clone()),
                    jsast::undefined(),
                ),
            );
            let needs_init = jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, ptr::slot_off(slot.clone())),
                    jsast::string("string"),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::index(ptr::slot_buf(slot.clone()), ptr::slot_off(slot.clone())),
                    jsast::undefined(),
                ),
            );
            let guard = jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::And, is_slot_obj, needs_init),
                shim_call(ShimHelper::PodInitSlot, vec![slot.clone(), dag]),
            );
            let mut seq = Vec::new();
            if let Some(s) = setup {
                seq.push(s);
            }
            seq.push(guard);
            return sequenced_vec(seq, slot);
        }
        shim_call(ShimHelper::PodInitSlot, vec![value, dag])
    }

    /// Returns the POD DAG descriptor for lazy slot materialization (`__rt.pod_init_ref` /
    /// `__rt.pod_init_slot`) when `ty` is an indirect POD aggregate (homogeneous bytes, POD
    /// scalars such as `Atomic<T>`, or uniform POD elements).
    pub(in super::super) fn pod_init_dag(&self, ty: TypeId) -> Option<Expr> {
        if let Some((
            super::super::pod_codec::PodByteKind::HomogeneousBytes
            | super::super::pod_codec::PodByteKind::PodScalars,
            _,
            dag,
        )) = self.classify_pod_byte_dag(ty)
        {
            return Some(dag);
        }
        self.classify_pod_elem_dag_auto(ty).map(|(_, _, dag)| dag)
    }

    /// The zero element factory `__rt.unscale`/`retype` take (`alloc_support.rs::zero_factory`).
    pub(in super::super) fn zero_factory(&self, ty: TypeId) -> Expr {
        match self.zero_value_for_heap_plan(ty, self.heap()) {
            Some(value) => jsast::arrow(Vec::new(), value),
            None => jsast::null(),
        }
    }

    /// Zero factory when `ty` is zeroable, otherwise `{ $u: () => <uninit shell> }` for indirect
    /// non-zeroable aggregates (e.g. `RcInner<&[T; N]>`) so fresh non-zeroed heap blocks can
    /// materialize an object shell on first retype while `alloc_zeroed` still fails closed.
    pub(in super::super) fn zero_or_uninit_factory(&self, ty: TypeId) -> Expr {
        if let Some(value) = self.zero_value_for_heap_plan(ty, self.heap()) {
            return jsast::arrow(Vec::new(), value);
        }
        if self.table.is_indirect(ty) {
            if let Some(shell) = super::super::call::typed_heap::uninit_shell(
                self.table,
                self.interns,
                ty,
                0,
                self.heap(),
                self.plans.soa,
                self.plans.pod_flat,
            ) {
                return jsast::object_of(vec![(
                    ptr::PtrProp::UninitFactory.as_str(),
                    jsast::arrow(Vec::new(), shell),
                )]);
            }
        }
        jsast::null()
    }

    /// The header factory `__rt.retype_rc` takes (`alloc_support.rs::header_factory`).
    pub(super) fn header_factory(&self, ty: TypeId) -> Expr {
        let table = self.table;
        let Some(tail) = table.unsized_tail(ty) else {
            return jsast::null();
        };
        let peeled = table.peeled(ty);
        let Some(fields) = table.adt_fields(peeled) else {
            return jsast::null();
        };
        let mut entries = Vec::new();
        for (index, field) in fields.iter().enumerate() {
            if index as u32 == tail.field.as_u32() || table.is_zst(field.ty) {
                continue;
            }
            let (Some(zero), Some(key)) = (
                self.zero_value_for_heap_plan(field.ty, self.heap()),
                value::key_name(self.interns, field.key),
            ) else {
                return jsast::null();
            };
            entries.push((key, zero));
        }
        jsast::arrow(Vec::new(), jsast::object(entries))
    }

    /// Builds a [`FatPtrBuildSpec`] for [`Self::build_fat_for_value`].
    #[inline]
    #[must_use]
    pub(in super::super) fn fat_ptr_spec(
        pointee: TypeId,
        mutable: bool,
        data: Expr,
        meta: Expr,
    ) -> FatPtrBuildSpec {
        FatPtrBuildSpec {
            result_val: None,
            data_val: None,
            pointee,
            mutable,
            data_ty: None,
            data,
            meta,
        }
    }

    /// A fat pointer built from its two halves (`ptr.rs::build_fat`).
    ///
    /// `AggregateKind::RawPtr` accepts any thin pointer as its data operand, so rustc's MIR
    /// optimizer routinely folds away intermediate `PtrToPtr` casts such as
    /// `*mut MaybeUninit<[T; N]> -> *mut MaybeUninit<T>` before building `*mut [MaybeUninit<T>]`.
    /// When `data_ty` is known, convert `data` from its actual pointee to the target data pointer's
    /// pointee through [`Self::cast_pointer`] before wrapping it in a slice, `str`, or thin result.
    pub fn build_fat(
        &mut self,
        pointee: TypeId,
        mutable: bool,
        data_ty: Option<TypeId>,
        data: Expr,
        meta: Expr,
    ) -> Res<Expr> {
        self.build_fat_for_value(
            Self::fat_ptr_spec(pointee, mutable, data, meta).with_data_ty(data_ty),
        )
    }

    /// Attempts to emit a Proxy-free windowed `{ $b, $o, $l, $w }` slice for a `&[[E; N]]`
    /// chunk-slice construction when per-value/inter-procedural escape analysis proves it stays
    /// windowed.
    fn try_build_windowed_chunk_slice(&mut self, req: WindowedChunkSliceReq<'_>) -> Option<Expr> {
        let WindowedChunkSliceReq {
            result_val,
            data_val,
            pointee,
            element,
            arr_elem,
            length,
            data,
            meta,
        } = req;
        let table = self.table;
        if !(self.opts.is_optimized()
            && length > 0
            && !self.plans.byte_views.raw_byte_derefs()
            && !table.is_indirect(arr_elem)
            && !table.is_zst(arr_elem)
            && self.flat_array_shape(arr_elem).is_none())
        {
            return None;
        }
        let stays_windowed = match result_val {
            Some(seed) => self.chunk_slice_stays_windowed(seed, element),
            None => self.all_chunk_slices_stay_windowed(pointee, element),
        };
        if !stays_windowed {
            return None;
        }
        if let Some((prefix, buf, off)) = extract_window_slot(data, length) {
            let obj = jsast::object_of(vec![
                (BUF, buf),
                (OFF, off),
                (LEN, meta.clone()),
                (ptr::WINDOW, jsast::num(length as f64)),
            ]);
            return Some(sequenced_vec(prefix, obj));
        }
        if data_val
            .is_some_and(|dv| self.is_proven_windowed_chunk_ptr(dv, element, arr_elem, length))
        {
            let (setup, slot) = self.reread(data.clone(), &[BUF, OFF]);
            let obj = jsast::object_of(vec![
                (BUF, ptr::slot_buf(slot.clone())),
                (OFF, ptr::slot_off(slot)),
                (LEN, meta.clone()),
                (ptr::WINDOW, jsast::num(length as f64)),
            ]);
            return Some(sequenced(setup, obj));
        }
        None
    }

    /// Per-SSA-value entry point for [`Self::build_fat`], enabling per-value chunk-slice windowing
    /// and SSA provenance checks on `data_val` when called from `OpKind::SliceView`.
    pub(in super::super) fn build_fat_for_value(&mut self, spec: FatPtrBuildSpec) -> Res<Expr> {
        let FatPtrBuildSpec {
            result_val,
            data_val,
            pointee,
            mutable,
            data_ty,
            data,
            meta,
        } = spec;
        let table = self.table;
        let data_is_mut_str = data_ty.is_some_and(|dt| self.is_fat_str_ptr(dt));
        let (from_pointee, data) = if data_is_mut_str {
            let u8_ty = crate::plan::pod_flat::PodFlatPlan::find_byte_type_id(
                table,
                crate::plan::pod_flat::PodFlatElem::U8,
            );
            (
                u8_ty,
                FatSliceExpr::from_expr(data)
                    .into_data_slot(self)
                    .into_expr(),
            )
        } else {
            (data_ty.and_then(|ty| value::pointee_of(table, ty)), data)
        };
        let raw_data = |data: Expr| -> Expr {
            if let (Some(dt), Some(fp)) = (data_ty, from_pointee) {
                if matches!(value::kind(table, dt), Some(TypeKind::Reference { .. }))
                    && self.flat_array_shape(fp).is_none()
                    && !matches!(
                        value::kind(table, fp),
                        Some(TypeKind::Slice(_) | TypeKind::Str)
                    )
                {
                    return self.ref_to_raw(fp, data);
                }
            }
            data
        };
        match value::kind(table, pointee) {
            Some(TypeKind::Dynamic { .. }) => Ok(ptr::fat_dyn(data, meta)),
            Some(TypeKind::Slice(element)) => {
                // Zero-sized elements occupy zero bytes; route through `slice_from_parts(..., 0)`
                // so `undefined`, dangling ints, scaled struct-field slots, and field slots keep
                // their exact provenance, byte offset, and logical length without ever constructing
                // a poisoned `{ $b: undefined }` slice.
                if table.is_zst(*element) {
                    Ok(shim_call(
                        ShimHelper::SliceFromParts,
                        vec![data, meta, jsast::num(0)],
                    ))
                } else if let Some((arr_elem, length)) = self.flat_array_shape(*element) {
                    let data = match from_pointee {
                        Some(fp)
                            if table.peeled(fp) != table.peeled(*element)
                                && self.flat_array_shape(fp).is_some() =>
                        {
                            self.cast_pointer_materialized(fp, *element, data)?
                        }
                        _ => data,
                    };
                    if let Some(windowed) =
                        self.try_build_windowed_chunk_slice(WindowedChunkSliceReq {
                            result_val,
                            data_val,
                            pointee,
                            element: *element,
                            arr_elem,
                            length,
                            data: &data,
                            meta: &meta,
                        })
                    {
                        return Ok(windowed);
                    }
                    let mut args = vec![data, meta, jsast::num(length as f64)];
                    if let Some(es) = size_of(table, arr_elem) {
                        if es > 1 {
                            args.push(jsast::num(es as f64));
                        }
                    }
                    Ok(shim_call(ShimHelper::ChunkSlice, args))
                } else if let Some(size) = self.byte_layout_union_size(*element) {
                    let data = match from_pointee {
                        Some(fp) if table.peeled(fp) != table.peeled(*element) => {
                            self.cast_slice_data(fp, *element, raw_data(data))?
                        }
                        _ => data,
                    };
                    Ok(shim_call(
                        ShimHelper::ChunkSlice,
                        vec![data, meta, jsast::num(size as f64)],
                    ))
                } else {
                    let byte_tag = match value::kind(table, *element) {
                        Some(TypeKind::Integer {
                            signed: false,
                            width: IntWidth::W8,
                        }) => Some(1.0),
                        Some(TypeKind::Integer {
                            signed: true,
                            width: IntWidth::W8,
                        }) => Some(-1.0),
                        _ => None,
                    };
                    let data = match from_pointee {
                        Some(fp) => self.cast_slice_data(fp, *element, raw_data(data))?,
                        None if data_is_mut_str => {
                            let size = size_of(table, *element).unwrap_or(1);
                            let signed_byte = matches!(
                                value::kind(table, table.peeled(*element)),
                                Some(TypeKind::Integer {
                                    signed: true,
                                    width: IntWidth::W8,
                                })
                            );
                            RawPtrExpr::from_expr(data)
                                .thin(size, signed_byte)
                                .into_expr()
                        }
                        None => data,
                    };
                    let (data_prefix, data) = if self.opts.is_optimized()
                        && (byte_tag.is_none() || self.plans.byte_views.proxy_free())
                    {
                        match self.try_inline_non_byte_slice_from_parts(&data, &meta) {
                            NonByteSliceInline::Direct(inlined) => return Ok(inlined),
                            NonByteSliceInline::Unwrapped(prefix, inner) => (prefix, inner),
                            NonByteSliceInline::Fallback => (Vec::new(), data),
                        }
                    } else {
                        (Vec::new(), data)
                    };
                    let use_sfp =
                        self.heap().has_typed_heap() && self.plans.byte_views.proxy_free();
                    if use_sfp {
                        Ok(sequenced_vec(
                            data_prefix,
                            FatSliceExpr::from_parts(RawPtrExpr::from_expr(data), meta, None, true)
                                .into_expr(),
                        ))
                    } else {
                        let (setup, meta_ref) = if byte_tag.is_some()
                            && self.plans.byte_views.raw_byte_derefs()
                            && from_pointee.is_none_or(|fp| size_of(table, fp) == Some(1))
                        {
                            self.reread(meta, &[])
                        } else {
                            (None, meta)
                        };
                        let data = if byte_tag.is_some()
                            && self.plans.byte_views.raw_byte_derefs()
                            && from_pointee.is_none_or(|fp| size_of(table, fp) == Some(1))
                        {
                            shim_call(ShimHelper::PodFieldByte, vec![data, meta_ref.clone()])
                        } else {
                            data
                        };
                        let slice = FatSliceExpr::from_parts(
                            RawPtrExpr::from_expr(data),
                            meta_ref,
                            byte_tag,
                            false,
                        );
                        let mut prefix = data_prefix;
                        if let Some(s) = setup {
                            prefix.push(s);
                        }
                        Ok(sequenced_vec(prefix, slice.into_expr()))
                    }
                }
            }
            Some(TypeKind::Str) => {
                let data = match from_pointee {
                    Some(fp) => self.cast_to_byte_ptr(fp, raw_data(data), 0)?,
                    None => data,
                };
                if mutable {
                    let use_sfp =
                        self.heap().has_typed_heap() && self.plans.byte_views.proxy_free();
                    Ok(FatSliceExpr::from_parts(
                        RawPtrExpr::from_expr(data),
                        meta,
                        Some(1.0),
                        use_sfp,
                    )
                    .into_expr())
                } else {
                    let (setup, data) = self.reread(data, &[BUF, OFF]);
                    let decoded = shim_call(
                        ShimHelper::BstrOf,
                        vec![ptr::slot_buf(data.clone()), ptr::slot_off(data), meta],
                    );
                    Ok(sequenced(setup, decoded))
                }
            }
            _ if table.get(pointee).is_some_and(|d| d.layout.is_sized()) => match from_pointee {
                Some(fp) => self.cast_pointer_materialized(fp, pointee, raw_data(data)),
                None => {
                    let size = size_of(table, pointee).unwrap_or(0);
                    let signed_byte = matches!(
                        value::kind(table, table.peeled(pointee)),
                        Some(TypeKind::Integer {
                            signed: true,
                            width: IntWidth::W8,
                        })
                    );
                    Ok(RawPtrExpr::from_expr(data)
                        .thin(size, signed_byte)
                        .into_expr())
                }
            },
            _ => self.build_fat_custom_dst(pointee, data, meta),
        }
    }

    fn build_fat_custom_dst(&self, pointee: TypeId, data: Expr, meta: Expr) -> Res<Expr> {
        let table = self.table;
        let tail_kind = crate::analysis::heap::leaf_unsized_tail_ty(table, pointee)
            .and_then(|tail_ty| value::kind(table, tail_ty).cloned());
        match tail_kind {
            Some(TypeKind::Slice(element)) => match size_of(table, element) {
                Some(element_size) => Ok(shim_call(
                    ShimHelper::RetypeRc,
                    vec![
                        data,
                        self.header_factory(pointee),
                        jsast::num(element_size as f64),
                        meta,
                    ],
                )),
                None => Err(decline(
                    OpClass::Rvalue,
                    "a fat pointer to a struct whose slice tail element has no size cannot be rebuilt from a thin data pointer",
                )),
            },
            Some(TypeKind::Str) => Ok(shim_call(
                ShimHelper::RetypeRc,
                vec![
                    data,
                    self.header_factory(pointee),
                    jsast::num(1.0),
                    meta,
                ],
            )),
            Some(TypeKind::Dynamic { .. }) => {
                // A raw pointer to a custom DST struct with a `dyn Trait` leaf tail (e.g.
                // `RefCell<dyn Trait>`, `CustomDst<dyn Trait>`, `RcInner<RefCell<dyn Trait>>`)
                // keeps its slot carrier `{ $b, $o }` when `$o >= 0`, so only negative
                // field-back offsets (e.g. `Rc::from_raw` / `Weak::from_raw` `byte_sub`)
                // route through `__rt.dyn_from_raw` to recover the enclosing container slot.
                let d_id = jsast::id("$d");
                let m_id = jsast::id("$m");
                let is_neg_off = jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::StrictNe, d_id.clone(), jsast::null()),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, d_id.clone()),
                            jsast::string("object"),
                        ),
                    ),
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, ptr::slot_off(d_id.clone())),
                            jsast::string("number"),
                        ),
                        jsast::binary(BinOp::Lt, ptr::slot_off(d_id.clone()), jsast::num(0)),
                    ),
                );
                let body = jsast::cond(
                    is_neg_off,
                    shim_call(ShimHelper::DynFromRaw, vec![d_id.clone(), m_id.clone()]),
                    ptr::fat_dyn(d_id, m_id),
                );
                Ok(jsast::call(
                    jsast::arrow(vec!["$d".to_owned(), "$m".to_owned()], body),
                    vec![data, meta],
                ))
            }
            _ => Err(decline(
                OpClass::Rvalue,
                "a fat pointer to a struct without a slice, `str`, or `dyn` tail cannot be rebuilt from a thin data pointer",
            )),
        }
    }

    /// Converts the thin data operand of a `Slice(element)` fat-pointer build from `from_pointee`
    /// to `element`.
    ///
    /// A 1-byte source pointer (`*mut u8` from `Global::allocate` / `Rc::allocate_for_slice` or a
    /// folded byte offset) uses `__rt.thin` rather than `__rt.unscale*` so a fresh heap block is
    /// not prematurely retyped or zero-filled before a subsequent `__rt.retype_rc` reshapes it,
    /// while scaled byte views (`p.sc !== undefined`) are still unscaled to element units.
    fn cast_slice_data(&mut self, from_pointee: TypeId, element: TypeId, data: Expr) -> Res<Expr> {
        let table = self.table;
        let mut from = table.peeled(from_pointee);
        let mut depth = 0;
        while let Some(TypeKind::Slice(inner)) = value::kind(table, from) {
            from = table.peeled(*inner);
            depth += 1;
            if depth >= CAST_DEPTH {
                break;
            }
        }
        let to = table.peeled(element);
        if from == to {
            return Ok(data);
        }
        if size_of(table, from) == Some(1) && !table.is_indirect(from) {
            if let Some(size) = size_of(table, to) {
                if size > 1 {
                    let wrap_w1 = |this: &mut Self, expr: Expr| -> Expr {
                        let d = if !this.plans.byte_views.elide_scale_scalar() {
                            shim_call(
                                ShimHelper::PodFieldUnwrap,
                                vec![
                                    expr,
                                    jsast::num(size as f64),
                                    jsast::num(type_fp(table, to) as f64),
                                ],
                            )
                        } else {
                            expr
                        };
                        RawPtrExpr::from_expr(d).thin(size, false).into_expr()
                    };
                    if !matches!(
                        self.plans.heap.world2_mode(),
                        crate::analysis::heap::World2Mode::Off
                    ) {
                        // A raw World-2 linear address (`typeof d === "number" && (d | 0) < 0`)
                        // has no World-1 `block.typed` metadata, so `__rt.thin(d, size)` leaves
                        // it as a bare number and `slice_from_parts` would wrap it in `w2.u8`
                        // bytes instead of a `size`-byte typed view. Route World-2 addresses
                        // through full pointer materialization (`unscale_scalar` / `pod_unbyte_view`).
                        let (setup, id) = self.reread(data, &[]);
                        let w2_expr =
                            self.cast_pointer_materialized(from_pointee, element, id.clone())?;
                        let w1_expr = wrap_w1(self, id.clone());
                        return Ok(sequenced(
                            setup,
                            jsast::cond(Self::world2_ptr_guard(&id), w2_expr, w1_expr),
                        ));
                    }
                    return Ok(wrap_w1(self, data));
                }
            }
        }
        self.cast_pointer_materialized(from_pointee, element, data)
    }

    /// Lowers `__rt.unwindow(value, length)` directly to `{ $b: x.f, $o: 0 }` when `value` is a
    /// statically-known field slot `{ $b: x, $o: "f" }` or owned field slot `{ $b: x, $o: k, $f: 1 }`
    /// for a fixed-size `[T; N]` field (never a slice of arrays), or `{ $b: buf, $o: off }` for a
    /// window slot `{ $b: buf, $o: off, $w: N }`.
    pub(super) fn lower_unwindow(value: WindowSlotExpr, length: u64) -> SlotExpr {
        let (prefix, tail) = peel_seq(value.into_expr());
        if let Some(slot) = parse_slot_literal(&tail) {
            match slot.kind {
                // 1. Window slot `{ $b: buf, $o: off, $w: N }` -> `{ $b: buf, $o: off }`.
                SlotLiteralKind::Window {
                    width: Expr::Num(_),
                } => {
                    return SlotExpr::from_expr(sequenced_vec(
                        prefix,
                        SlotExpr::new(slot.buf.clone(), slot.off.clone()).into_expr(),
                    ));
                }
                // 2. Owned field slot `{ $b: x, $o: k, $f: 1 }` (struct/tuple/enum owned `[T; N]`
                //    field, never a slice of arrays) -> `{ $b: x.f, $o: 0 }` / `{ $b: x[k], $o: 0 }`.
                SlotLiteralKind::OwnedField { .. } if !is_non_object_literal(slot.buf) => {
                    if let Expr::Str(name) = slot.off {
                        let arr = prop_access(slot.buf.clone(), name);
                        return SlotExpr::from_expr(sequenced_vec(
                            prefix,
                            SlotExpr::new(arr, jsast::num(0.0)).into_expr(),
                        ));
                    }
                    if matches!(slot.off, Expr::Num(_)) {
                        let arr = jsast::index(slot.buf.clone(), slot.off.clone());
                        return SlotExpr::from_expr(sequenced_vec(
                            prefix,
                            SlotExpr::new(arr, jsast::num(0.0)).into_expr(),
                        ));
                    }
                }
                // 3. String-keyed field slot `{ $b: x, $o: "f" }` (from `&x.f as *const [T; N]` or
                //    `project_field`) -> `{ $b: x.f, $o: 0 }`.
                SlotLiteralKind::Plain if !is_non_object_literal(slot.buf) => {
                    if let Expr::Str(name) = slot.off {
                        let arr = prop_access(slot.buf.clone(), name);
                        return SlotExpr::from_expr(sequenced_vec(
                            prefix,
                            SlotExpr::new(arr, jsast::num(0.0)).into_expr(),
                        ));
                    }
                }
                _ => {}
            }
        }
        let orig = sequenced_vec(prefix, tail);
        let args = if length > 0 {
            vec![orig, jsast::num(length as f64)]
        } else {
            vec![orig]
        };
        SlotExpr::from_expr(shim_call(ShimHelper::Unwindow, args))
    }

    fn unique_ident_raw_ty(&self, name: &str) -> Option<TypeId> {
        if let Some(v) = self.unique_ssa_ident_value(name) {
            return Some(self.func.values[v].ty);
        }
        if self.plan.names.values().any(|n| n == name)
            || self.plan.copy_temps.iter().any(|n| n == name)
        {
            return None;
        }
        let mut found = None;
        for (&cell, cname) in &self.plan.cell_names {
            if cname == name {
                if found.is_some() || self.func.cells[cell].boxed {
                    return None;
                }
                found = Some(self.func.cells[cell].ty);
            }
        }
        found
    }

    /// True iff `raw_ty` (never crossing a transparent union) is an owned `[E; N]` / `PodFlat`
    /// buffer or a safe `&[E; N]` / `&mut [E; N]` / `&PodFlat` / `&mut PodFlat` reference (never
    /// a raw `*const`/`*mut` pointer).
    fn is_flat_buf_or_safe_ref_ty(&self, raw_ty: TypeId) -> bool {
        let table = self.table;
        if table.crosses_transparent_union(raw_ty) {
            return false;
        }
        if self.flat_array_shape(raw_ty).is_some() {
            return true;
        }
        matches!(
            value::kind(table, table.peeled(raw_ty)),
            Some(TypeKind::Reference { pointee, .. })
                if !table.crosses_transparent_union(*pointee)
                    && self.flat_array_shape(*pointee).is_some()
        )
    }

    fn is_standalone_flat_buf_ident(&self, name: &str) -> bool {
        !self.heap().any_boxed()
            && self.unique_ident_raw_ty(name).is_some_and(|raw_ty| {
                self.is_flat_buf_or_safe_ref_ty(raw_ty)
                    && !self.heap().ty_needs_box_tracking(self.table, raw_ty)
            })
    }

    /// Matches an SSA value defined by an owned-field `OpKind::RawView` projecting a non-union,
    /// non-`PodFlat` struct/tuple field of `flat_array_shape` (`len > 0`) that `raw_view` lowers
    /// to `{ $b: obj, $o: key, $f: 1 }` (never `pod_elem_view`, `field_ptr`, `FlatSub`, or SoA).
    fn match_owned_field_raw_view_val(&self, mut v: ValueId) -> Option<OwnedFieldRawViewInfo> {
        let table = self.table;
        for _ in 0..8 {
            let def = self.def_of(v)?;
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => {
                    v = *src;
                    continue;
                }
                OpKind::RawView { root, path, .. } => {
                    if self.byte_view(v).is_some() {
                        return None;
                    }
                    if let Root::Value(rv) = root {
                        if self.byte_view(*rv).is_some() {
                            return None;
                        }
                        if self.plans.soa.is_some_and(|s| !s.is_empty())
                            && (self.state.has_soa_elem_or_sub(*rv) || self.is_inline(*rv))
                        {
                            return None;
                        }
                    }
                    let mut cur_ty = self.func.root_ty(*root)?;
                    if table.crosses_transparent_union(cur_ty) {
                        return None;
                    }
                    let field_projs = if matches!(path.first(), Some(Proj::Deref)) {
                        let Some(TypeKind::Reference { pointee, .. }) =
                            value::kind(table, table.peeled(cur_ty))
                        else {
                            return None;
                        };
                        if table.crosses_transparent_union(*pointee) {
                            return None;
                        }
                        cur_ty = *pointee;
                        &path[1..]
                    } else {
                        path.as_slice()
                    };
                    if field_projs.is_empty() {
                        return None;
                    }
                    let mut agg_tys = Vec::with_capacity(field_projs.len());
                    let mut last_key = None;
                    for proj in field_projs {
                        let Proj::Field {
                            field,
                            ty: field_ty,
                        } = *proj
                        else {
                            return None;
                        };
                        if table.crosses_transparent_union(cur_ty) || !table.is_indirect(cur_ty) {
                            return None;
                        }
                        let peeled_cur = table.peeled(cur_ty);
                        if self.pod_flat_layout(peeled_cur).is_some()
                            || self.soa_layout(peeled_cur).is_some()
                            || table.unsized_tail(peeled_cur).is_some()
                        {
                            return None;
                        }
                        let desc = table.get(peeled_cur)?;
                        if desc.candidate() != RepresentationCandidate::None
                            || !matches!(
                                desc.kind,
                                TypeKind::Adt {
                                    kind: AdtKind::Struct { .. },
                                    ..
                                } | TypeKind::Tuple(_)
                            )
                        {
                            return None;
                        }
                        let field_desc =
                            table.field(cur_ty, None, mires_object::jir::types::FieldIdx(field))?;
                        if matches!(field_desc.key, FieldKey::Transparent)
                            || table.is_zst(field_ty)
                            || table.crosses_transparent_union(field_ty)
                        {
                            return None;
                        }
                        agg_tys.push(cur_ty);
                        last_key = Some(field_desc.key);
                        cur_ty = field_ty;
                    }
                    let leaf_ty = cur_ty;
                    if !table.is_indirect(leaf_ty)
                        || !is_slot_pointee(table, leaf_ty)
                        || self.soa_layout(leaf_ty).is_some()
                        || !self
                            .flat_array_shape(leaf_ty)
                            .is_some_and(|(_, len)| len > 0)
                    {
                        return None;
                    }
                    if agg_tys.iter().any(|&agg_ty| {
                        self.classify_pod_elem_dag(agg_ty, leaf_ty, true)
                            .is_some_and(|(count, _)| count >= 2)
                    }) {
                        return None;
                    }
                    let key = last_key?;
                    match key {
                        FieldKey::Name(id) => {
                            let prop = self.interns.str(id)?;
                            if prop.is_empty() || prop == "__proto__" {
                                return None;
                            }
                        }
                        FieldKey::Index(_) => {}
                        FieldKey::Transparent => return None,
                    }
                    let direct_root_ident = if field_projs.len() == 1 {
                        if let Root::Value(rv) = *root {
                            self.plan
                                .names
                                .get(&rv)
                                .filter(|n| self.unique_ssa_ident_value(n) == Some(rv))
                                .cloned()
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    return Some(OwnedFieldRawViewInfo {
                        direct_root_ident,
                        key,
                    });
                }
                _ => return None,
            }
        }
        None
    }

    fn fold_unfused_owned_field_ident(&self, name: &str) -> Option<Expr> {
        let v = self.unique_ssa_ident_value(name)?;
        let info = self.match_owned_field_raw_view_val(v)?;
        let base = match info.direct_root_ident {
            Some(root_name) => jsast::id(root_name),
            None => ptr::slot_buf(jsast::id(name)),
        };
        match info.key {
            FieldKey::Name(id) => Some(prop_access(base, self.interns.str(id)?)),
            FieldKey::Index(idx) => Some(jsast::index(base, jsast::num(f64::from(idx)))),
            FieldKey::Transparent => None,
        }
    }

    fn is_proven_owned_field_raw_view_access(
        &self,
        obj: &Expr,
        prop: Option<&str>,
        index: Option<u32>,
    ) -> bool {
        let Expr::Member(inner, member) = obj else {
            return false;
        };
        if member != BUF {
            return false;
        }
        let Expr::Ident(name) = inner.as_ref() else {
            return false;
        };
        let Some(v) = self.unique_ssa_ident_value(name) else {
            return false;
        };
        let Some(info) = self.match_owned_field_raw_view_val(v) else {
            return false;
        };
        match (info.key, prop, index) {
            (FieldKey::Name(id), Some(p), None) => self.interns.str(id) == Some(p),
            (FieldKey::Index(i), None, Some(idx)) => i == idx,
            _ => false,
        }
    }

    /// Context-aware [`Self::lower_unwindow`] that additionally folds bare standalone arrays /
    /// `PodFlat` buffers, safe `&[E; N]` / `&PodFlat` refs, unfused owned-field `RawView` idents,
    /// and `__rt.box(inner)` on provably non-`_element_view` / non-`_boxes` standalone buffers
    /// directly to `{ $b: inner, $o: 0 }`.
    pub(in super::super) fn lower_unwindow_cx(
        &self,
        value: WindowSlotExpr,
        length: u64,
    ) -> SlotExpr {
        let (prefix, tail) = peel_seq(value.into_expr());
        let is_standalone_flat_buf = |expr: &Expr| -> bool {
            match expr {
                Expr::Array(_) | Expr::New(..) => true,
                Expr::Ident(name) => self.is_standalone_flat_buf_ident(name),
                Expr::Member(obj, prop) if !self.heap().any_boxed() => {
                    self.is_proven_array_struct_field_expr(obj, prop, 0)
                }
                _ => false,
            }
        };
        if is_standalone_flat_buf(&tail) {
            return SlotExpr::from_expr(sequenced_vec(
                prefix,
                SlotExpr::new(tail, jsast::num(0.0)).into_expr(),
            ));
        }
        if let Expr::Ident(name) = &tail {
            if let Some(arr_expr) = self.fold_unfused_owned_field_ident(name) {
                return SlotExpr::from_expr(sequenced_vec(
                    prefix,
                    SlotExpr::new(arr_expr, jsast::num(0.0)).into_expr(),
                ));
            }
        }
        let orig = sequenced_vec(prefix, tail);
        match unwrap_rt_box(orig) {
            Ok((box_prefix, inner)) if is_standalone_flat_buf(&inner) => {
                SlotExpr::from_expr(sequenced_vec(
                    box_prefix,
                    SlotExpr::new(inner, jsast::num(0.0)).into_expr(),
                ))
            }
            Ok((box_prefix, inner)) => {
                let rebuilt = sequenced_vec(box_prefix, shim_call(ShimHelper::Box, vec![inner]));
                Self::lower_unwindow(WindowSlotExpr::from_expr(rebuilt), length)
            }
            Err(orig) => Self::lower_unwindow(WindowSlotExpr::from_expr(orig), length),
        }
    }

    fn is_proven_zero_ptr_value(&self, mut val: mires_jir_ssa::repr::ValueId) -> bool {
        use mires_jir_ssa::repr::{OpKind, RBlockId};
        use mires_object::jir::semantic::{CastKind, ConstTree};
        for _ in 0..8 {
            let Some((blk, idx)) = self.defs.get(val).and_then(|d| *d) else {
                return false;
            };
            let Some(op) = self
                .func
                .blocks
                .get(RBlockId(blk))
                .and_then(|b| b.op(idx as usize))
            else {
                return false;
            };
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits: 0, .. }) => return true,
                OpKind::Copy(inner) | OpKind::Move(inner) => val = *inner,
                OpKind::Cast {
                    kind:
                        CastKind::PointerWithExposedProvenance
                        | CastKind::PtrToPtr
                        | CastKind::Transmute
                        | CastKind::Subtype,
                    v,
                    ..
                } => val = *v,
                OpKind::Aggregate {
                    active_field: None,
                    fields,
                    ..
                } if fields.len() == 1 => val = fields[0],
                _ => return false,
            }
        }
        false
    }

    fn is_proven_zero_ptr_expr(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Num(n) => *n == 0.0,
            Expr::Ident(name) => self
                .unique_ssa_ident_value(name)
                .is_some_and(|v| self.is_proven_zero_ptr_value(v)),
            _ => false,
        }
    }

    fn is_definitely_number_value(&self, mut val: mires_jir_ssa::repr::ValueId) -> bool {
        use mires_jir_ssa::repr::{OpKind, RBlockId};
        use mires_object::jir::semantic::{CastKind, ConstTree};
        for _ in 0..8 {
            let peeled = self.table.peeled(self.func.values[val].ty);
            if self
                .table
                .int_info(peeled)
                .is_some_and(|(_, bits)| bits <= 32)
                || matches!(
                    value::kind(self.table, peeled),
                    Some(TypeKind::Float { .. })
                )
            {
                return true;
            }
            let Some((blk, idx)) = self.defs.get(val).and_then(|d| *d) else {
                return false;
            };
            let Some(op) = self
                .func
                .blocks
                .get(RBlockId(blk))
                .and_then(|b| b.op(idx as usize))
            else {
                return false;
            };
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, width })
                    if width.bytes() <= 4 && *bits < 4096 =>
                {
                    return true;
                }
                OpKind::Copy(inner) | OpKind::Move(inner) => val = *inner,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Transmute | CastKind::Subtype,
                    v,
                    ..
                } => val = *v,
                _ => return false,
            }
        }
        false
    }

    fn is_non_zst_slice_ref_ty(&self, ty: TypeId) -> bool {
        let table = self.table;
        if table.crosses_transparent_union(ty) {
            return false;
        }
        matches!(
            value::kind(table, table.peeled(ty)),
            Some(TypeKind::Reference { pointee, .. })
                if !table.crosses_transparent_union(*pointee)
                    && matches!(
                        value::kind(table, table.peeled(*pointee)),
                        Some(TypeKind::Slice(el))
                            if !table.is_zst(*el) && !table.crosses_transparent_union(*el)
                    )
        )
    }

    fn is_safe_slice_ref_param_buf(&self, v: ValueId) -> bool {
        self.plans.byte_views.proxy_free()
            && self.func.params().contains(&v)
            && self.byte_view(v).is_none()
            && self.is_non_zst_slice_ref_ty(self.func.values[v].ty)
    }

    pub(super) fn is_definitely_number_expr(&self, expr: &Expr) -> bool {
        if is_definitely_number_expr(expr) {
            return true;
        }
        match expr {
            Expr::Ident(name) => {
                if self
                    .unique_ssa_ident_value(name)
                    .is_some_and(|v| self.is_definitely_number_value(v))
                {
                    return true;
                }
                if let Some(base) = name
                    .strip_suffix("$off")
                    .or_else(|| name.strip_suffix("$len"))
                {
                    if let Some(v) = self.unique_ssa_ident_value(base) {
                        if value::pointee_of(self.table, self.func.values[v].ty).is_some_and(|pt| {
                            matches!(
                                value::kind(self.table, self.table.peeled(pt)),
                                Some(TypeKind::Slice(el)) if !self.table.is_zst(*el)
                            )
                        }) {
                            return true;
                        }
                    }
                }
                false
            }
            Expr::Member(obj, prop) if prop == OFF => {
                let Expr::Ident(name) = obj.as_ref() else {
                    return false;
                };
                self.unique_ssa_ident_value(name)
                    .is_some_and(|v| self.is_proven_numeric_off_slot_val(v))
            }
            Expr::Binary(BinOp::Add, l, r) => {
                self.is_definitely_number_expr(l) && self.is_definitely_number_expr(r)
            }
            _ => false,
        }
    }

    /// True iff `expr` is statically guaranteed to evaluate to a genuine JS buffer object
    /// (`Array`/`TypedArray` — never a numeric dangling/minted address, `null`/`undefined`, or an
    /// `_unscale_refuse_of` view).
    fn is_proven_object_buf(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Array(_) | Expr::New(..) => true,
            Expr::Member(obj, prop) if prop == "buf" => !is_non_object_literal(obj),
            Expr::Ident(name) => {
                if self
                    .unique_ident_raw_ty(name)
                    .is_some_and(|raw_ty| self.is_flat_buf_or_safe_ref_ty(raw_ty))
                {
                    return true;
                }
                if let Some(base) = name.strip_suffix("$buf") {
                    if self
                        .unique_ssa_ident_value(base)
                        .is_some_and(|v| self.is_safe_slice_ref_param_buf(v))
                    {
                        return true;
                    }
                }
                false
            }
            Expr::Member(obj, prop) if prop == BUF => {
                let Expr::Ident(name) = obj.as_ref() else {
                    return false;
                };
                self.unique_ssa_ident_value(name)
                    .is_some_and(|v| self.is_proven_object_slice_val(v))
            }
            Expr::Member(obj, prop) => {
                self.is_proven_array_struct_field_expr(obj, prop, 0)
                    || self.is_proven_owned_field_raw_view_access(obj, Some(prop), None)
            }
            Expr::Index(obj, idx) => {
                matches!(idx.as_ref(), Expr::Num(n) if *n >= 0.0 && n.fract() == 0.0 && *n <= f64::from(u32::MAX))
                    && self.is_proven_owned_field_raw_view_access(
                        obj,
                        None,
                        match idx.as_ref() {
                            Expr::Num(n) => Some(*n as u32),
                            _ => None,
                        },
                    )
            }
            _ => false,
        }
    }

    /// Resolves the peeled Rust struct/ADT type of a bare JS object expression (`obj` or `&obj`)
    /// up to `depth`, returning `None` if `obj` may be a slot, union, or non-object.
    fn resolve_bare_struct_ty(&self, expr: &Expr, depth: u8) -> Option<TypeId> {
        if depth > 4 {
            return None;
        }
        let table = self.table;
        match expr {
            Expr::Ident(name) => {
                let raw_ty = self.unique_ident_raw_ty(name)?;
                if table.crosses_transparent_union(raw_ty) {
                    return None;
                }
                let peeled = table.peeled(raw_ty);
                match value::kind(table, peeled)? {
                    TypeKind::Reference { pointee, .. } => {
                        if table.crosses_transparent_union(*pointee) {
                            return None;
                        }
                        let pt = table.peeled(*pointee);
                        (table.is_indirect(pt) && self.pod_flat_layout(pt).is_none()).then_some(pt)
                    }
                    TypeKind::Adt {
                        kind: mires_object::jir::types::AdtKind::Struct { .. },
                        ..
                    } if table.is_indirect(peeled) && self.pod_flat_layout(peeled).is_none() => {
                        Some(peeled)
                    }
                    _ => None,
                }
            }
            Expr::Member(parent, prop) => {
                let parent_ty = self.resolve_bare_struct_ty(parent, depth + 1)?;
                let fields = table.struct_fields(parent_ty)?;
                let field = fields.iter().find(|f| {
                    value::key_name(self.interns, f.key).as_deref() == Some(prop.as_str())
                })?;
                if table.crosses_transparent_union(field.ty) {
                    return None;
                }
                let fty = table.peeled(field.ty);
                (table.is_indirect(fty) && self.pod_flat_layout(fty).is_none()).then_some(fty)
            }
            _ => None,
        }
    }

    /// True iff `obj.prop` accesses a non-union `TypeKind::Array` or `PodFlat` field of a bare
    /// indirect struct (guaranteed to hold a genuine JS `Array`/`TypedArray` buffer).
    fn is_proven_array_struct_field_expr(&self, obj: &Expr, prop: &str, depth: u8) -> bool {
        let Some(struct_ty) = self.resolve_bare_struct_ty(obj, depth) else {
            return false;
        };
        let Some(fields) = self.table.struct_fields(struct_ty) else {
            return false;
        };
        let Some(field) = fields
            .iter()
            .find(|f| value::key_name(self.interns, f.key).as_deref() == Some(prop))
        else {
            return false;
        };
        if self.table.crosses_transparent_union(field.ty) {
            return false;
        }
        self.flat_array_shape(field.ty).is_some()
    }

    fn ptr_cast_elem(&self, ty: TypeId) -> Option<TypeId> {
        let table = self.table;
        if table.crosses_transparent_union(ty) {
            return None;
        }
        let pt = value::pointee_of(table, ty)?;
        if table.crosses_transparent_union(pt) {
            return None;
        }
        let peeled = table.peeled(pt);
        if let Some((elem, _)) = self.flat_array_shape(peeled) {
            return Some(table.peeled(elem));
        }
        match value::kind(table, peeled) {
            Some(TypeKind::Slice(elem)) => Some(table.peeled(*elem)),
            _ => Some(peeled),
        }
    }

    /// True iff casting `from -> to` preserves element width/compatibility without emitting
    /// `__rt.unscale*` (which can produce an `_unscale_refuse_of` buffer).
    fn is_non_unscaling_ptr_cast(&self, from: TypeId, to: TypeId) -> bool {
        let (Some(fe), Some(te)) = (self.ptr_cast_elem(from), self.ptr_cast_elem(to)) else {
            return false;
        };
        if fe == te {
            return true;
        }
        matches!(
            (value::kind(self.table, fe), value::kind(self.table, te)),
            (
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                }),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                }),
            )
        )
    }

    /// True iff `args` is a single `&Vec<T, Global>` / `&mut Vec<T, Global>` receiver actively
    /// lowered as a non-ZST, non-UTF16-string `NativeVec` (never a disqualified `Vec` whose
    /// `as_ptr()` can return a dangling numeric address).
    fn is_active_native_vec_call(&self, args: &[ValueId]) -> bool {
        let [vec_arg] = args else {
            return false;
        };
        let Some(vec_ty) = value::pointee_of(self.table, self.func.values[*vec_arg].ty) else {
            return false;
        };
        matches!(
            self.vec_tier(vec_ty),
            crate::plan::vec_repr::VecTier::Native {
                zst: false,
                utf16_str: false,
                ..
            } | crate::plan::vec_repr::VecTier::Soa { .. }
        )
    }

    fn is_active_native_vec_meta(&self, meta: mires_jir_ssa::repr::NativeVecMeta) -> bool {
        !matches!(
            meta.storage,
            crate::plan::vec_repr::NativeVecStorage::Zst
                | crate::plan::vec_repr::NativeVecStorage::Utf16Str
        ) && !(self.utf16_str_enabled()
            && crate::analysis::utf16_str::is_u16_ty(self.table, meta.elem_ty))
    }

    /// Pushes all incoming edge arguments for a non-entry block parameter `v` onto `work`.
    /// Returns `false` if `v` is an entry parameter or has no incoming edges.
    fn push_non_entry_param_edges(&self, v: ValueId, work: &mut Vec<ValueId>) -> bool {
        for (blk_id, blk) in self.func.blocks.iter_enumerated() {
            if blk_id.0 == 0 {
                continue;
            }
            if let Some(pos) = blk.params.iter().position(|&p| p == v) {
                let mut any_edge = false;
                for pred in &self.func.blocks {
                    for (target, args) in pred.term.edges() {
                        if target == blk_id {
                            let Some(&arg) = args.get(pos) else {
                                return false;
                            };
                            any_edge = true;
                            work.push(arg);
                        }
                    }
                }
                return any_edge;
            }
        }
        false
    }

    /// True iff `v` evaluates to a `{ $b, $o, ... }` slot/slice record whose `$o` is statically
    /// guaranteed to be a JS number (never a bare array, string-keyed field slot, UTF-16 string
    /// slice, World-2 linear address, or byte-view string).
    #[expect(
        clippy::too_many_lines,
        reason = "worklist provenance check over all slot-producing OpKind variants including NativeVec"
    )]
    fn is_proven_numeric_off_slot_val(&self, start: ValueId) -> bool {
        let table = self.table;
        let is_non_zst_slice_ptr = |ty: TypeId| -> bool {
            value::pointee_of(table, ty).is_some_and(|pt| {
                !self.is_utf16_str_slice_ty(pt)
                    && matches!(
                        value::kind(table, table.peeled(pt)),
                        Some(TypeKind::Slice(el)) if !table.is_zst(*el)
                    )
            })
        };
        let is_safe_numeric_slice_ref = |v: ValueId| -> bool {
            let def = self.func.values[v];
            if def.carrier != mires_jir_ssa::repr::Carrier::Baseline
                || self.byte_view(v).is_some()
                || self.ptr_summary_of_val(Some(v)).world.is_world2_linear()
            {
                return false;
            }
            self.is_non_zst_slice_ref_ty(def.ty)
                && value::pointee_of(table, def.ty)
                    .is_some_and(|pt| !self.is_utf16_str_slice_ty(pt))
        };

        let mut work = vec![start];
        let mut seen = BTreeSet::new();
        let mut steps = 0usize;
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if steps >= 16 {
                return false;
            }
            steps += 1;
            if self.byte_view(v).is_some()
                || self.func.values[v].carrier != mires_jir_ssa::repr::Carrier::Baseline
                || self.ptr_summary_of_val(Some(v)).world.is_world2_linear()
            {
                return false;
            }
            // Any safe baseline non-ZST `&[T]` / `&mut [T]` slice reference (from a parameter,
            // block parameter, struct field, deref, cell load, or call) is always lowered as a
            // `{ $b, $o: number, $l: number }` record — never a bare integer or string-keyed slot.
            if is_safe_numeric_slice_ref(v) {
                continue;
            }
            let Some(def) = self.def_of(v) else {
                // Non-entry block parameters of raw pointers are proven numeric-off iff every
                // incoming edge (excluding self-cycles already in `seen`) is proven numeric-off.
                if !self.push_non_entry_param_edges(v, &mut work) {
                    return false;
                }
                continue;
            };
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => work.push(*src),
                OpKind::Const(_) => {
                    if !is_non_zst_slice_ptr(self.func.values[v].ty) {
                        return false;
                    }
                }
                OpKind::SliceView { .. } => {
                    if !is_non_zst_slice_ptr(self.func.values[v].ty) {
                        return false;
                    }
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            sem @ (StandardOperation::NativeVecAsSlice
                            | StandardOperation::NativeVecAsMutSlice
                            | StandardOperation::NativeVecAsPtr
                            | StandardOperation::NativeVecAsMutPtr
                            | StandardOperation::VecAsSlice
                            | StandardOperation::VecAsMutSlice),
                        ),
                    args,
                    ..
                } => {
                    if !matches!(
                        sem,
                        StandardOperation::VecAsSlice | StandardOperation::VecAsMutSlice
                    ) && !self.is_active_native_vec_call(args)
                    {
                        return false;
                    }
                    let ok = value::pointee_of(table, self.func.values[v].ty).is_some_and(|pt| {
                        !self.is_utf16_str_slice_ty(pt)
                            && match value::kind(table, table.peeled(pt)) {
                                Some(TypeKind::Slice(el)) => !table.is_zst(*el),
                                _ => !table.is_zst(pt),
                            }
                    });
                    if !ok {
                        return false;
                    }
                }
                OpKind::NativeVec(nv)
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsPtr { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                    ) =>
                {
                    if !self.is_active_native_vec_meta(nv.meta) {
                        return false;
                    }
                    let ok = value::pointee_of(table, self.func.values[v].ty).is_some_and(|pt| {
                        !self.is_utf16_str_slice_ty(pt)
                            && match value::kind(table, table.peeled(pt)) {
                                Some(TypeKind::Slice(el)) => !table.is_zst(*el),
                                _ => !table.is_zst(pt),
                            }
                    });
                    if !ok {
                        return false;
                    }
                }
                OpKind::SoaVec(soa) => match soa.action {
                    mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::PushMut { .. } => {}
                    mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { slice, .. } => {
                        work.push(slice);
                    }
                    _ => return false,
                },
                OpKind::Intrinsic { name, args, .. }
                    if self.interns.str(*name) == Some("aggregate_raw_ptr")
                        && args.len() == 2
                        && is_non_zst_slice_ptr(self.func.values[v].ty) =>
                {
                    work.push(args[0]);
                }
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l,
                    ..
                } => {
                    if value::pointee_of(table, self.func.values[v].ty)
                        .is_none_or(|pt| table.is_zst(pt))
                    {
                        return false;
                    }
                    work.push(*l);
                }
                OpKind::Intrinsic { name, args, .. }
                    if matches!(self.interns.str(*name), Some("offset" | "arith_offset"))
                        && !args.is_empty() =>
                {
                    if value::pointee_of(table, self.func.values[v].ty)
                        .is_none_or(|pt| table.is_zst(pt))
                    {
                        return false;
                    }
                    work.push(args[0]);
                }
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                } => {
                    let Some(tf) = table.transparent_field(*ty) else {
                        return false;
                    };
                    let Some(&inner) = fields.get(tf.field.as_usize()) else {
                        return false;
                    };
                    work.push(inner);
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    let Some(tf) = table.transparent_field(self.func.values[*base].ty) else {
                        return false;
                    };
                    if tf.field.as_u32() != *field {
                        return false;
                    }
                    work.push(*base);
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: src,
                    from,
                    to,
                } => {
                    if !table.crosses_transparent_union(*from)
                        && value::pointee_of(table, *from).is_some_and(|fp| {
                            !table.crosses_transparent_union(fp)
                                && self.flat_array_shape(fp).is_some()
                        })
                        && is_non_zst_slice_ptr(*to)
                    {
                        continue;
                    }
                    if !self.is_non_unscaling_ptr_cast(*from, *to) {
                        return false;
                    }
                    work.push(*src);
                }
                OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => work.push(*src),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: src,
                    from,
                    to,
                } => {
                    if !self.is_non_unscaling_ptr_cast(*from, *to) || self.byte_view(*src).is_some()
                    {
                        return false;
                    }
                    let from_is_flat = !table.crosses_transparent_union(*from)
                        && value::pointee_of(table, *from).is_some_and(|fp| {
                            !table.crosses_transparent_union(fp)
                                && self.flat_array_shape(fp).is_some()
                        });
                    let to_is_flat = value::pointee_of(table, *to)
                        .is_some_and(|tp| self.flat_array_shape(tp).is_some());
                    if from_is_flat && !to_is_flat {
                        continue;
                    }
                    work.push(*src);
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: src,
                    from,
                    to,
                } => {
                    if !self.is_non_unscaling_ptr_cast(*from, *to) || self.byte_view(*src).is_some()
                    {
                        return false;
                    }
                    work.push(*src);
                }
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    ..
                } if matches!(
                    path.as_slice(),
                    [] | [Proj::Deref]
                        | [Proj::Subslice { .. }]
                        | [Proj::Deref, Proj::Subslice { .. }]
                ) && is_non_zst_slice_ptr(self.func.values[v].ty) =>
                {
                    work.push(*src);
                }
                _ => return false,
            }
        }
        true
    }

    /// True iff `v` traces through pure slice/pointer forwarding ops to a guaranteed object buffer
    /// (a Rust array value, `PodFlat` value, safe `&[E; N]` / `&PodFlat` ref, `NativeVec::as_slice`,
    /// or constant slice).
    fn is_proven_object_slice_val(&self, mut v: ValueId) -> bool {
        let table = self.table;
        for _ in 0..8 {
            if self.is_flat_buf_or_safe_ref_ty(self.func.values[v].ty) {
                return true;
            }
            let Some(def) = self.def_of(v) else {
                return self.is_safe_slice_ref_param_buf(v);
            };
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                OpKind::Const(_) => {
                    return matches!(
                        value::kind(table, table.peeled(self.func.values[v].ty)),
                        Some(TypeKind::Reference { .. })
                    ) || self.flat_array_shape(self.func.values[v].ty).is_some();
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion | CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: src,
                    from,
                    to,
                } => {
                    if !self.is_non_unscaling_ptr_cast(*from, *to) {
                        return false;
                    }
                    if !table.crosses_transparent_union(*from)
                        && matches!(
                            value::kind(table, table.peeled(*from)),
                            Some(TypeKind::Reference { pointee, .. })
                                if !table.crosses_transparent_union(*pointee)
                                    && self.flat_array_shape(*pointee).is_some()
                        )
                    {
                        return true;
                    }
                    if self.byte_view(*src).is_some() {
                        return false;
                    }
                    if !self.plans.byte_views.raw_byte_derefs()
                        || (!table.crosses_transparent_union(*from)
                            && value::pointee_of(table, *from).is_some_and(|pt| {
                                !table.crosses_transparent_union(pt)
                                    && self.flat_array_shape(pt).is_some()
                            }))
                    {
                        v = *src;
                    } else {
                        return false;
                    }
                }
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l,
                    ..
                } => v = *l,
                OpKind::Intrinsic { name, args, .. }
                    if matches!(self.interns.str(*name), Some("offset" | "arith_offset"))
                        && !args.is_empty() =>
                {
                    v = args[0];
                }
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    ..
                } if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) => {
                    if self.is_flat_buf_or_safe_ref_ty(self.func.values[*src].ty) {
                        return true;
                    }
                    v = *src;
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if path.is_empty() => {
                    return self.is_flat_buf_or_safe_ref_ty(self.func.cells[*c].ty);
                }
                OpKind::RawView { .. } if self.match_owned_field_raw_view_val(v).is_some() => {
                    return true;
                }
                OpKind::SliceView { ptr, .. } => {
                    v = *ptr;
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::NativeVecAsSlice
                            | StandardOperation::NativeVecAsMutSlice
                            | StandardOperation::NativeVecAsPtr
                            | StandardOperation::NativeVecAsMutPtr,
                        ),
                    args,
                    ..
                } => return self.is_active_native_vec_call(args),
                OpKind::NativeVec(nv)
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsPtr { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                    ) =>
                {
                    return self.is_active_native_vec_meta(nv.meta);
                }
                OpKind::SoaVec(soa) => match soa.action {
                    mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::PushMut { .. } => return true,
                    mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { slice, .. } => {
                        v = slice;
                    }
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    /// True iff SSA value `v` is proven to evaluate to a plain `{ $b, $o }` / `{ $b, $o, $l }`
    /// slot carrying neither `$s` (scaled non-scalar byte stride) nor `$es` (erased element size).
    fn is_proven_unscaled_unerased_slot_val(&self, mut v: ValueId) -> bool {
        if !self.plans.byte_views.elide_scale_scalar() {
            return false;
        }
        let table = self.table;
        for _ in 0..16 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l,
                    ..
                } => v = *l,
                OpKind::Intrinsic { name, args, .. }
                    if matches!(self.interns.str(*name), Some("offset" | "arith_offset"))
                        && !args.is_empty() =>
                {
                    v = args[0];
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                    v: src,
                    from,
                    to,
                } => {
                    if table.crosses_transparent_union(*from)
                        || table.crosses_transparent_union(*to)
                    {
                        return false;
                    }
                    let (Some(from_pt), Some(to_pt)) = (
                        value::pointee_of(table, *from),
                        value::pointee_of(table, *to),
                    ) else {
                        return false;
                    };
                    let from_peeled = table.peeled(from_pt);
                    let to_peeled = table.peeled(to_pt);
                    if table.is_zst(from_peeled)
                        || table.is_zst(to_peeled)
                        || table.unsized_tail(from_peeled).is_some()
                        || table.unsized_tail(to_peeled).is_some()
                    {
                        return false;
                    }
                    let same_pointee = from_peeled == to_peeled;
                    let flat_to_byte = (self.pod_flat_layout(from_pt).is_some()
                        || self
                            .flat_array_shape(from_pt)
                            .is_some_and(|(e, _)| size_of(table, table.peeled(e)) == Some(1)))
                        && matches!(
                            value::kind(table, to_peeled),
                            Some(TypeKind::Integer {
                                width: IntWidth::W8,
                                ..
                            })
                        );
                    if same_pointee || flat_to_byte {
                        v = *src;
                    } else {
                        return false;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    ..
                } if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) => {
                    if self.is_flat_buf_or_safe_ref_ty(self.func.values[*src].ty) {
                        return true;
                    }
                    v = *src;
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if path.is_empty() => {
                    return self.is_flat_buf_or_safe_ref_ty(self.func.cells[*c].ty);
                }
                OpKind::SliceView { ptr, .. } => {
                    v = *ptr;
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::NativeVecAsSlice
                            | StandardOperation::NativeVecAsMutSlice
                            | StandardOperation::NativeVecAsPtr
                            | StandardOperation::NativeVecAsMutPtr,
                        ),
                    args,
                    ..
                } => return self.is_active_native_vec_call(args),
                OpKind::NativeVec(nv)
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsPtr { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                    ) =>
                {
                    return self.is_active_native_vec_meta(nv.meta);
                }
                OpKind::SoaVec(soa) => match soa.action {
                    mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::PushMut { .. } => return true,
                    mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { slice, .. } => {
                        v = slice;
                    }
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    fn is_statically_prefix_or_field_slot_expr(expr: &Expr) -> bool {
        let (_, tail) = peel_seq_ref(expr);
        match tail {
            Expr::Call(callee, _) => match_shim_member(callee) == Some(ShimHelper::Prefix),
            Expr::Object(entries) => entries.iter().any(|(k, v)| {
                (k == OFF && matches!(v, Expr::Str(_)))
                    || k == ptr::PtrProp::Provenance.as_str()
                    || k == ptr::PtrProp::FieldParent.as_str()
                    || k == ptr::PtrProp::ByteOff.as_str()
            }),
            _ => false,
        }
    }

    fn is_maybe_prefix_expr(expr: &Expr) -> bool {
        let (_, tail) = peel_seq_ref(expr);
        if Self::is_statically_prefix_or_field_slot_expr(tail) {
            return true;
        }
        if let Expr::Call(callee, args) = tail {
            match match_shim_member(callee) {
                Some(ShimHelper::Scale) => return true,
                Some(ShimHelper::UninitCast)
                    if args
                        .get(3)
                        .and_then(jsast::ArgOrElem::as_value)
                        .is_some_and(|e| !matches!(e, Expr::Null)) =>
                {
                    return true;
                }
                _ => {}
            }
        }
        false
    }

    /// True when whole-program heap analysis reports escaping prefix/field-slot pointers, OR when
    /// any indirect type is boxed (`any_boxed`, which also covers conservative `DEFAULT_HEAP_PLAN`
    /// in unoptimized `dev` builds and `_track_field` + `__rt.box` field slots).
    #[inline]
    fn program_may_have_escaping_field_slot_ptrs(&self) -> bool {
        self.heap().has_escaping_field_slot_ptrs() || self.heap().any_boxed()
    }

    /// Pushes all `CellStore` sources of `cell` onto `work`, returning `false` (fail-closed) if
    /// `cell` is mutably or raw address-taken anywhere in the function.
    fn push_cell_store_sources(
        &self,
        cell: mires_jir_ssa::repr::CellId,
        work: &mut Vec<ValueId>,
    ) -> bool {
        for blk in &self.func.blocks {
            for op in blk.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell: c, v: sv } if *c == cell => work.push(*sv),
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        mutable: true,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } if *c == cell => return false,
                    _ => {}
                }
            }
        }
        true
    }

    /// Walks `BorrowView` / `RawView` projections to decide whether the resulting pointer may be a
    /// `$pr` prefix pointer or string-keyed field slot, pushing any upstream pointer value onto
    /// `work` when reborrowing. Returns `true` to fail closed.
    fn view_may_be_prefix_or_field_slot(
        &self,
        root: &Root,
        path: &[Proj],
        work: &mut Vec<ValueId>,
    ) -> bool {
        let table = self.table;
        let start_ty = match root {
            Root::Value(rv) => self.ty_of(*rv).ok(),
            Root::Cell(c) => self.cell_ty(*c).ok(),
        };
        let Some(mut cur_ty) = start_ty else {
            return true;
        };
        let mut variant: Option<u32> = None;
        let mut has_named_field = false;
        let mut saw_index_last = false;
        let mut deref_count = 0u32;
        for step in path {
            match *step {
                Proj::Deref => {
                    deref_count = deref_count.saturating_add(1);
                    has_named_field = false;
                    saw_index_last = false;
                    variant = None;
                    let Some(pt) = value::pointee_of(table, cur_ty) else {
                        return true;
                    };
                    cur_ty = pt;
                }
                Proj::Downcast { variant: v } => variant = Some(v),
                Proj::Field { field, ty } => {
                    let is_transparent = table.transparent_field(cur_ty).is_some()
                        || table
                            .field(cur_ty, variant.map(VariantIdx), FieldIdx(field))
                            .is_some_and(|f| matches!(f.key, FieldKey::Transparent));
                    if !is_transparent {
                        has_named_field = true;
                        saw_index_last = false;
                    }
                    cur_ty = ty;
                    variant = None;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    has_named_field = false;
                    saw_index_last = true;
                    variant = None;
                    let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                        value::kind(table, table.peeled(cur_ty))
                    else {
                        return true;
                    };
                    cur_ty = *element;
                }
                Proj::Subslice { .. } => {
                    has_named_field = false;
                    saw_index_last = true;
                    variant = None;
                }
            }
        }
        if has_named_field {
            return true;
        }
        if saw_index_last {
            return false;
        }
        match deref_count {
            0 => match root {
                Root::Cell(c) => {
                    !self.func.cells[*c].boxed
                        && table.is_indirect(table.peeled(cur_ty))
                        && self.program_may_have_escaping_field_slot_ptrs()
                }
                Root::Value(src) => {
                    if path.is_empty() {
                        work.push(*src);
                        false
                    } else if table.is_indirect(table.peeled(cur_ty))
                        && self.program_may_have_escaping_field_slot_ptrs()
                    {
                        true
                    } else {
                        work.push(*src);
                        false
                    }
                }
            },
            1 => match root {
                Root::Value(src) => {
                    work.push(*src);
                    false
                }
                Root::Cell(c) => !self.push_cell_store_sources(*c, work),
            },
            _ => true,
        }
    }

    /// True iff a cross-type pointer cast `from -> to` preserves the underlying slot/slice
    /// representation without creating a `$pr` prefix pointer, reprojected field slot, or exotic
    /// view (same peeled pointee, same-element slice/array decay or array-to-slice coercion,
    /// `str <-> [u8]` / `u8`, or same-width direct integer signedness cast).
    fn is_non_prefix_forwarding_ptr_cast(&self, from: TypeId, to: TypeId) -> bool {
        let table = self.table;
        let (Some(fp_raw), Some(tp_raw)) = (
            value::pointee_of(table, table.peeled(from)),
            value::pointee_of(table, table.peeled(to)),
        ) else {
            return false;
        };
        let fp = table.peeled(fp_raw);
        let tp = table.peeled(tp_raw);
        if table.unsized_tail(fp).is_some()
            || matches!(value::kind(table, fp), Some(TypeKind::Dynamic { .. }))
        {
            return false;
        }
        if fp == tp {
            return true;
        }
        let is_byte_int = |ty: TypeId| {
            matches!(
                value::kind(table, table.peeled(ty)),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                })
            )
        };
        match (value::kind(table, fp), value::kind(table, tp)) {
            (Some(TypeKind::Slice(el)), _) if table.peeled(*el) == tp => true,
            (
                Some(TypeKind::Array {
                    element: el,
                    length,
                }),
                _,
            ) if *length > 0 && table.peeled(*el) == tp => true,
            (Some(TypeKind::Array { element: e1, .. }), Some(TypeKind::Slice(e2)))
                if table.peeled(*e1) == table.peeled(*e2) =>
            {
                true
            }
            (Some(TypeKind::Str), Some(TypeKind::Slice(el))) if is_byte_int(*el) => true,
            (Some(TypeKind::Str), _) if is_byte_int(tp) => true,
            (Some(TypeKind::Slice(el)), Some(TypeKind::Str)) if is_byte_int(*el) => true,
            (
                Some(TypeKind::Integer { width: w1, .. }),
                Some(TypeKind::Integer { width: w2, .. }),
            ) if w1 == w2
                && !table.is_indirect(fp)
                && !table.is_indirect(tp)
                && !table.crosses_transparent_union(fp_raw)
                && !table.crosses_transparent_union(tp_raw) =>
            {
                true
            }
            _ => false,
        }
    }

    /// Traces field `field` read from struct `base` through local `Copy`/`Move`/block-param/
    /// `CellLoad`/`Aggregate` chains, pushing each known aggregate field value onto `work`.
    /// Returns `true` if `base` may come from an unknown non-aggregate source and must fail closed
    /// when `has_escaping_field_slot_ptrs()` is active.
    fn trace_struct_field_sources(
        &self,
        base: ValueId,
        field: u32,
        work: &mut Vec<ValueId>,
    ) -> bool {
        let mut agg_work = vec![base];
        let mut agg_seen = BTreeSet::new();
        let mut agg_steps = 0usize;
        let mut saw_unknown = false;
        while let Some(cur) = agg_work.pop() {
            if !agg_seen.insert(cur) {
                continue;
            }
            if agg_steps >= 16 {
                saw_unknown = true;
                break;
            }
            agg_steps += 1;
            let Some(def) = self.def_of(cur) else {
                if !self.push_non_entry_param_edges(cur, &mut agg_work) {
                    saw_unknown = true;
                }
                continue;
            };
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => agg_work.push(*src),
                OpKind::Aggregate { fields, .. } => {
                    if let Some(&fv) = fields.get(field as usize) {
                        work.push(fv);
                    } else {
                        return true;
                    }
                }
                OpKind::CellLoad(cell) => {
                    if !self.push_cell_store_sources(*cell, &mut agg_work) {
                        saw_unknown = true;
                    }
                }
                _ => saw_unknown = true,
            }
        }
        saw_unknown && self.program_may_have_escaping_field_slot_ptrs()
    }

    /// True iff SSA value `start` may evaluate at runtime to a `$pr` prefix pointer (from
    /// `cast_aggregate` / `ShimHelper::Prefix` / `UninitCast` fallback / `ShimHelper::Thin`) or a
    /// string-keyed struct field slot (`RawView` / `BorrowView` ending in a non-transparent
    /// `Proj::Field`), so `ptr_add` must guard against string concatenation (`"length" + 1`) and
    /// dropping `$pr` instead of blindly emitting `{ $b: p.$b, $o: p.$o + count }`.
    fn may_be_prefix_or_field_slot_val(&self, start: ValueId) -> bool {
        let table = self.table;
        let mut work = vec![start];
        let mut seen = BTreeSet::new();
        let mut steps = 0usize;
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if steps >= 32 {
                return true;
            }
            steps += 1;
            if self.is_proven_numeric_off_slot_val(v) {
                continue;
            }
            let Some(def) = self.def_of(v) else {
                let mut found = false;
                for (blk_id, blk) in self.func.blocks.iter_enumerated() {
                    if let Some(pos) = blk.params.iter().position(|&p| p == v) {
                        found = true;
                        if blk_id.0 == 0 {
                            if self.program_may_have_escaping_field_slot_ptrs() {
                                // Unproven raw-pointer function parameter (not proven numeric-off)
                                // may arrive as a `$pr` prefix pointer or struct/tuple field slot
                                // when the program creates escaping prefix/field-slot pointers.
                                return true;
                            }
                            break;
                        }
                        let mut any_edge = false;
                        for pred in &self.func.blocks {
                            for (target, args) in pred.term.edges() {
                                if target == blk_id {
                                    let Some(&arg) = args.get(pos) else {
                                        return true;
                                    };
                                    any_edge = true;
                                    work.push(arg);
                                }
                            }
                        }
                        if !any_edge {
                            return true;
                        }
                        break;
                    }
                }
                if !found {
                    return true;
                }
                continue;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                }
                | OpKind::SliceView { ptr: src, .. } => work.push(*src),
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l,
                    ..
                } => work.push(*l),
                OpKind::Intrinsic { name, args, .. } => match self.interns.str(*name) {
                    Some("offset" | "arith_offset" | "black_box" | "aggregate_raw_ptr") => {
                        let Some(&a0) = args.first() else {
                            return true;
                        };
                        work.push(a0);
                    }
                    Some("select_unpredictable") => {
                        if args.len() < 3 {
                            return true;
                        }
                        work.push(args[1]);
                        work.push(args[2]);
                    }
                    Some("read_via_copy" | "volatile_load" | "atomic_load") => {
                        if self.program_may_have_escaping_field_slot_ptrs() {
                            return true;
                        }
                    }
                    _ => return true,
                },
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                    if self.view_may_be_prefix_or_field_slot(root, path, &mut work) {
                        return true;
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                    v: src,
                    from,
                    to,
                } => {
                    if self.is_non_prefix_forwarding_ptr_cast(*from, *to) {
                        work.push(*src);
                    } else {
                        return true;
                    }
                }
                OpKind::Cast {
                    kind:
                        CastKind::PointerWithExposedProvenance
                        | CastKind::PointerExposeProvenance
                        | CastKind::IntToInt
                        | CastKind::FloatToInt
                        | CastKind::FloatToFloat
                        | CastKind::IntToFloat
                        | CastKind::FnPtrToPtr
                        | CastKind::DynUpcast { .. },
                    ..
                } => return true,
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                } => {
                    let Some(tf) = table.transparent_field(*ty) else {
                        return true;
                    };
                    let Some(&inner) = fields.get(tf.field.as_usize()) else {
                        return true;
                    };
                    work.push(inner);
                }
                OpKind::Aggregate { .. } => return true,
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    if variant.is_none()
                        && table
                            .transparent_field(self.func.values[*base].ty)
                            .is_some_and(|tf| tf.field.as_u32() == *field)
                    {
                        work.push(*base);
                    } else if self.trace_struct_field_sources(*base, *field, &mut work) {
                        return true;
                    }
                }
                OpKind::CellLoad(cell) => {
                    if !self.push_cell_store_sources(*cell, &mut work) {
                        return true;
                    }
                }
                OpKind::Const(_) | OpKind::CellAlloc(_) => {}
                OpKind::Call { semantic, args, .. } => match semantic {
                    CallSemantic::Standard(
                        StandardOperation::NativeVecAsSlice
                        | StandardOperation::NativeVecAsMutSlice
                        | StandardOperation::NativeVecAsPtr
                        | StandardOperation::NativeVecAsMutPtr,
                    ) => {
                        if !self.is_active_native_vec_call(args)
                            && self.program_may_have_escaping_field_slot_ptrs()
                        {
                            return true;
                        }
                    }
                    CallSemantic::Standard(
                        StandardOperation::VecAsSlice | StandardOperation::VecAsMutSlice,
                    ) => {}
                    CallSemantic::Standard(
                        StandardOperation::NativeRcAsPtr
                        | StandardOperation::NativeRcIntoRaw
                        | StandardOperation::NativeWeakAsPtr
                        | StandardOperation::NativeWeakIntoRaw,
                    ) => return true,
                    _ => {
                        if self.program_may_have_escaping_field_slot_ptrs() {
                            return true;
                        }
                    }
                },
                OpKind::NativeRc(_) => return true,
                OpKind::NativeVec(nv) => {
                    let is_active_view = matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsPtr { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                    ) && self.is_active_native_vec_meta(nv.meta);
                    if !is_active_view && self.program_may_have_escaping_field_slot_ptrs() {
                        return true;
                    }
                }
                OpKind::SoaVec(soa) => match soa.action {
                    mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::PushMut { .. } => {}
                    mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { slice, .. } => {
                        work.push(slice);
                    }
                    _ => {
                        if self.program_may_have_escaping_field_slot_ptrs() {
                            return true;
                        }
                    }
                },
                OpKind::Deref(_)
                | OpKind::Host { .. }
                | OpKind::SpillRead(_)
                | OpKind::NativeMap(_) => {
                    if self.program_may_have_escaping_field_slot_ptrs() {
                        return true;
                    }
                }
                OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Repeat { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetField { .. }
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellStore { .. }
                | OpKind::StoreThrough { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillWrite { .. }
                | OpKind::VtableEq { .. } => return true,
            }
        }
        false
    }

    /// True iff SSA value `v` is proven to trace strictly to a fresh non-view backing buffer
    /// (active `NativeVec`, static/const slice, or local non-union stack array cell), never a
    /// `_view_sym`-tagged proxy/subarray/unscale-refuse view.
    fn is_proven_non_view_slot_val(&self, mut v: ValueId) -> bool {
        let table = self.table;
        for _ in 0..8 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                }
                | OpKind::SliceView { ptr: src, .. } => v = *src,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l,
                    ..
                } => v = *l,
                OpKind::Intrinsic { name, args, .. }
                    if matches!(self.interns.str(*name), Some("offset" | "arith_offset"))
                        && !args.is_empty() =>
                {
                    v = args[0];
                }
                OpKind::Const(_) => {
                    return matches!(
                        value::kind(table, table.peeled(self.func.values[v].ty)),
                        Some(TypeKind::Reference { .. })
                    ) || self.flat_array_shape(self.func.values[v].ty).is_some();
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if path.is_empty() => {
                    let cell_ty = self.func.cells[*c].ty;
                    return !table.crosses_transparent_union(cell_ty)
                        && self.flat_array_shape(cell_ty).is_some();
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::NativeVecAsSlice
                            | StandardOperation::NativeVecAsMutSlice
                            | StandardOperation::NativeVecAsPtr
                            | StandardOperation::NativeVecAsMutPtr,
                        ),
                    args,
                    ..
                } => return self.is_active_native_vec_call(args),
                OpKind::NativeVec(nv)
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsPtr { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                    ) =>
                {
                    return self.is_active_native_vec_meta(nv.meta);
                }
                OpKind::SoaVec(soa) => match soa.action {
                    mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::PushMut { .. } => return true,
                    mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { slice, .. } => {
                        v = slice;
                    }
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    /// True iff `buf` is a proven JS object buffer that cannot be a `_view_sym`-tagged exotic view
    /// (requiring strictly fresh/owned buffers whenever `!self.plans.byte_views.proxy_free()`).
    fn is_proven_non_view_object_buf(&self, buf: &Expr) -> bool {
        if self.plans.byte_views.proxy_free() {
            return self.is_proven_object_buf(buf);
        }
        match buf {
            Expr::Array(_) | Expr::New(..) => true,
            Expr::Member(obj, prop) if prop == "buf" => !is_non_object_literal(obj),
            Expr::Ident(name) => self.unique_ident_raw_ty(name).is_some_and(|raw_ty| {
                !self.table.crosses_transparent_union(raw_ty)
                    && self.flat_array_shape(raw_ty).is_some()
            }),
            Expr::Member(obj, prop) if prop == BUF => {
                let Expr::Ident(name) = obj.as_ref() else {
                    return false;
                };
                self.unique_ssa_ident_value(name)
                    .is_some_and(|v| self.is_proven_non_view_slot_val(v))
            }
            _ => false,
        }
    }

    /// True iff `expr` is proven to evaluate to a plain `{ $b, $o }` / `{ $b, $o, $l }` slot
    /// carrying no `$s`, `$es`, `$pr`, `$f`, `$bo`, `$fp`, or `_view_sym` buffer.
    fn is_proven_plain_non_exotic_slot_expr(&self, expr: &Expr) -> bool {
        let (_, tail) = peel_seq_ref(expr);
        if let Some(slot) = parse_slot_literal(tail) {
            return matches!(
                slot.kind,
                SlotLiteralKind::Plain | SlotLiteralKind::Slice { .. }
            ) && slot.extras_droppable
                && self.is_definitely_number_expr(slot.off)
                && self.is_proven_non_view_object_buf(slot.buf);
        }
        if let Expr::Ident(name) = tail {
            return self.unique_ssa_ident_value(name).is_some_and(|v| {
                self.is_proven_object_slice_val(v)
                    && self.is_proven_numeric_off_slot_val(v)
                    && self.is_proven_unscaled_unerased_slot_val(v)
                    && !self.may_be_prefix_or_field_slot_val(v)
                    && (self.plans.byte_views.proxy_free() || self.is_proven_non_view_slot_val(v))
            });
        }
        false
    }

    /// Inlines non-byte `__rt.{sfp,slice_from_parts}(data, meta)` when `data` is already a pure
    /// inline `{ $b, $o }` or `{ $b, $o, $l }` literal over a proven non-view object buffer with a
    /// numeric offset (or a proven object-backed slot ident with matching runtime guards), and
    /// unwraps redundant nested 2-arg `slice_from_parts` / `sfp` calls.
    fn try_inline_non_byte_slice_from_parts(&self, data: &Expr, meta: &Expr) -> NonByteSliceInline {
        let mut prefix = Vec::new();
        let mut cur = data;
        let mut unwrapped_nested = false;
        for _ in 0..4 {
            let (step_prefix, tail) = peel_seq_ref(cur);
            prefix.extend(step_prefix.iter().cloned());
            if let Expr::Call(callee, args) = tail {
                if matches!(
                    match_shim_member(callee),
                    Some(ShimHelper::Sfp | ShimHelper::SliceFromParts)
                ) {
                    if let [jsast::ArgOrElem::Value(inner_p), jsast::ArgOrElem::Value(inner_len)] =
                        args.as_slice()
                    {
                        let same_len = inner_len == meta;
                        let meta_pos = matches!(meta, Expr::Num(n) if *n > 0.0 && n.is_finite());
                        let diff_len_safe = self.plans.byte_views.proxy_free()
                            && (is_zero_num(inner_len) || meta_pos)
                            && self.is_proven_plain_non_exotic_slot_expr(inner_p);
                        if jsast::is_droppable(inner_len) && (same_len || diff_len_safe) {
                            cur = inner_p;
                            unwrapped_nested = true;
                            continue;
                        }
                    }
                }
            }
            if let Some(slot) = parse_slot_literal(tail) {
                let kind_ok = matches!(
                    slot.kind,
                    SlotLiteralKind::Plain | SlotLiteralKind::Slice { .. }
                ) && slot.extras_droppable;
                if kind_ok
                    && self.is_definitely_number_expr(slot.off)
                    && self.is_proven_non_view_object_buf(slot.buf)
                {
                    let lit = ptr::fat_slice(slot.buf.clone(), slot.off.clone(), meta.clone());
                    return NonByteSliceInline::Direct(sequenced_vec(prefix, lit));
                }
            }
            if let Expr::Ident(name) = tail {
                if let Some(v) = self.unique_ssa_ident_value(name).filter(|&v| {
                    self.is_proven_object_slice_val(v) && self.is_proven_numeric_off_slot_val(v)
                }) {
                    let view_free =
                        self.plans.byte_views.proxy_free() || self.is_proven_non_view_slot_val(v);
                    if !view_free {
                        return if unwrapped_nested {
                            NonByteSliceInline::Unwrapped(prefix, tail.clone())
                        } else {
                            NonByteSliceInline::Fallback
                        };
                    }
                    let lit = ptr::fat_slice(
                        ptr::slot_buf(tail.clone()),
                        ptr::slot_off(tail.clone()),
                        meta.clone(),
                    );
                    let out = if self.is_proven_unscaled_unerased_slot_val(v)
                        && !self.may_be_prefix_or_field_slot_val(v)
                        && !self.plans.byte_views.raw_byte_derefs()
                    {
                        lit
                    } else {
                        let prop_undef = |prop: ptr::PtrProp| {
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::member(tail.clone(), prop.as_str()),
                                jsast::undefined(),
                            )
                        };
                        let plain_slot = jsast::binary(
                            BinOp::And,
                            jsast::binary(
                                BinOp::And,
                                jsast::binary(
                                    BinOp::And,
                                    prop_undef(ptr::PtrProp::Scale),
                                    prop_undef(ptr::PtrProp::ElemSize),
                                ),
                                jsast::binary(
                                    BinOp::And,
                                    prop_undef(ptr::PtrProp::Provenance),
                                    jsast::unary(
                                        UnOp::Not,
                                        jsast::member(
                                            tail.clone(),
                                            ptr::PtrProp::FieldOwned.as_str(),
                                        ),
                                    ),
                                ),
                            ),
                            jsast::binary(
                                BinOp::And,
                                prop_undef(ptr::PtrProp::ByteOff),
                                prop_undef(ptr::PtrProp::FieldParent),
                            ),
                        );
                        let fallback =
                            shim_call(ShimHelper::SliceFromParts, vec![tail.clone(), meta.clone()]);
                        jsast::cond(plain_slot, lit, fallback)
                    };
                    return NonByteSliceInline::Direct(sequenced_vec(prefix, out));
                }
            }
            return if unwrapped_nested {
                NonByteSliceInline::Unwrapped(prefix, tail.clone())
            } else {
                NonByteSliceInline::Fallback
            };
        }
        NonByteSliceInline::Fallback
    }
}

struct OwnedFieldRawViewInfo {
    direct_root_ident: Option<String>,
    key: FieldKey,
}

fn is_definitely_number_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_) => true,
        Expr::Unary(UnOp::Neg | UnOp::BitNot, _) => true,
        Expr::Binary(
            BinOp::Sub
            | BinOp::Mul
            | BinOp::BitOr
            | BinOp::BitAnd
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::UShr,
            _,
            _,
        ) => true,
        Expr::Seq(items) => items.last().is_some_and(is_definitely_number_expr),
        _ => false,
    }
}

/// Outcome of [`JsCx::try_inline_non_byte_slice_from_parts`].
enum NonByteSliceInline {
    Direct(Expr),
    Unwrapped(Vec<Expr>, Expr),
    Fallback,
}

/// Extracts `(prefix, buf, off)` from a syntactic window slot `{ $b: buf, $o: off, $w: expected_width }`
/// or windowed chunk slice `{ $b: buf, $o: off, $l: droppable, $w: expected_width }`.
pub(super) fn extract_window_slot(
    expr: &Expr,
    expected_width: u64,
) -> Option<(Vec<Expr>, Expr, Expr)> {
    let (prefix, tail) = peel_seq_ref(expr);
    let expected = jsast::num(expected_width as f64);
    let slot = parse_slot_literal(tail)?;
    match slot.kind {
        SlotLiteralKind::Window { width } if *width == expected => {
            Some((prefix.to_vec(), slot.buf.clone(), slot.off.clone()))
        }
        SlotLiteralKind::Extended if slot.extras_droppable => {
            let Expr::Object(entries) = tail else {
                return None;
            };
            let mut has_expected_w = false;
            for (k, v) in entries {
                match k.as_str() {
                    BUF | OFF | LEN => {}
                    other if other == ptr::WINDOW => {
                        if *v != expected {
                            return None;
                        }
                        has_expected_w = true;
                    }
                    _ => return None,
                }
            }
            has_expected_w.then(|| (prefix.to_vec(), slot.buf.clone(), slot.off.clone()))
        }
        _ => None,
    }
}

/// Decomposed `ptr_add_raw` expression for an array (`is_array = true`) pointer so
/// `raw_array_to_ref_for` can guard and compute `base.$o + count * base.$w` on the fast path
/// without allocating a transient `{ $b, $o, $w }` slot object.
pub(super) struct WindowPtrAdd {
    pub(super) prefix: Vec<Expr>,
    pub(super) base: Expr,
    pub(super) count: Expr,
    pub(super) fallback_slot: Expr,
}

/// Matches the array-pointer offset shape emitted by [`JsCx::ptr_add_raw`]:
/// `[prefix...,] [count === 0 ? base :] (base.$w !== void 0 ? { $b: base.$b, $o: base.$o + count * base.$w, $w: base.$w } : { $b: base.$b, $o: base.$o + count })`.
pub(super) fn extract_window_ptr_add(expr: &Expr) -> Option<WindowPtrAdd> {
    let (prefix, tail) = peel_seq_ref(expr);
    let (inner, zero_guard) = match tail {
        Expr::Cond(c, t, e) => match c.as_ref() {
            Expr::Binary(BinOp::StrictEq, lhs, rhs) if is_zero_num(rhs) => {
                (e.as_ref(), Some((t.as_ref(), lhs.as_ref())))
            }
            _ => (tail, None),
        },
        _ => (tail, None),
    };
    let Expr::Cond(win_cond, win_arm, plain_arm) = inner else {
        return None;
    };
    let Expr::Binary(BinOp::StrictNe, win_lhs, win_rhs) = win_cond.as_ref() else {
        return None;
    };
    if !matches!(win_rhs.as_ref(), Expr::Undefined) {
        return None;
    }
    let Expr::Member(base, win_prop) = win_lhs.as_ref() else {
        return None;
    };
    if win_prop != ptr::WINDOW || !matches!(base.as_ref(), Expr::Ident(_)) {
        return None;
    }
    if let Some((zg_base, _)) = zero_guard {
        if zg_base != base.as_ref() {
            return None;
        }
    }
    let expected_buf = ptr::slot_buf(base.as_ref().clone());
    let expected_off = ptr::slot_off(base.as_ref().clone());
    let expected_win = ptr::slot_window(base.as_ref().clone());

    let win_lit = parse_slot_literal(win_arm)?;
    let SlotLiteralKind::Window { width } = win_lit.kind else {
        return None;
    };
    if win_lit.buf != &expected_buf || width != &expected_win {
        return None;
    }
    let Expr::Binary(BinOp::Add, w_off_l, w_off_r) = win_lit.off else {
        return None;
    };
    if w_off_l.as_ref() != &expected_off {
        return None;
    }
    let Expr::Binary(BinOp::Mul, count_w, mul_w) = w_off_r.as_ref() else {
        return None;
    };
    if mul_w.as_ref() != &expected_win || !matches!(count_w.as_ref(), Expr::Ident(_) | Expr::Num(_))
    {
        return None;
    }
    if let Some((_, zg_count)) = zero_guard {
        if zg_count != count_w.as_ref() {
            return None;
        }
    }

    let plain_lit = parse_slot_literal(plain_arm)?;
    if !matches!(plain_lit.kind, SlotLiteralKind::Plain) || plain_lit.buf != &expected_buf {
        return None;
    }
    let Expr::Binary(BinOp::Add, p_off_l, p_off_r) = plain_lit.off else {
        return None;
    };
    if p_off_l.as_ref() != &expected_off || p_off_r.as_ref() != count_w.as_ref() {
        return None;
    }

    Some(WindowPtrAdd {
        prefix: prefix.to_vec(),
        base: base.as_ref().clone(),
        count: count_w.as_ref().clone(),
        fallback_slot: tail.clone(),
    })
}

/// True iff `ty` and every transitively embedded by-value field/element contains NO
/// `UnsafeCell`/`SyncUnsafeCell` (i.e. `ty: Freeze`) and NO `Union` or transparent union
/// (such as `MaybeUninit<U>`), and every type descriptor is known and sized.
///
/// Because `PodByteDagBuilder` peels transparent unions (`MaybeUninit<U> -> U`) and
/// `UnsafeCell<U> -> U`, this check walks every **unpeeled** transparent wrapper step
/// before descending into peeled fields, failing closed on missing descriptors, unions,
/// opaque ADTs, coroutines, unsized types, and `UnsafeCell`.
pub(in super::super) fn is_deeply_freeze_and_uninit_free(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> bool {
    let mut stack = vec![ty];
    let mut seen = BTreeSet::new();
    while let Some(mut cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        // Walk unpeeled transparent wrappers one step at a time, rejecting
        // transparent unions (`MaybeUninit<T>`) and `UnsafeCell` before peeling.
        for _ in 0..32 {
            let Some(desc) = table.get(cur) else {
                return false;
            };
            if table.crosses_transparent_union(cur)
                || crate::analysis::heap::is_unsafe_cell_descriptor(desc, interns)
            {
                return false;
            }
            if matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. } | AdtKind::Opaque,
                    ..
                } | TypeKind::Opaque
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Slice(_)
                    | TypeKind::Str
                    | TypeKind::Foreign(_)
                    | TypeKind::Coroutine(_)
            ) {
                return false;
            }
            if let Some(tf) = desc.js.transparent {
                if tf.ty == cur {
                    break;
                }
                cur = tf.ty;
                seen.insert(cur);
            } else {
                break;
            }
        }
        let Some(desc) = table.get(cur) else {
            return false;
        };
        if desc.js.transparent.is_some() || !desc.layout.is_sized() {
            return false;
        }
        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::FnDef { .. } => {}
            TypeKind::Array { element, .. } => {
                stack.push(*element);
            }
            TypeKind::Tuple(elems) => {
                for &elem in elems {
                    stack.push(elem);
                }
            }
            TypeKind::Pattern(base) => {
                stack.push(*base);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for f in fields {
                    stack.push(f.ty);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                for v in variants {
                    for f in &v.fields {
                        stack.push(f.ty);
                    }
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for &u in upvars {
                    stack.push(u);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Opaque
            | TypeKind::Coroutine(_)
            | TypeKind::Slice(_)
            | TypeKind::Str
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => return false,
        }
    }
    true
}

#[cfg(test)]
mod offset_tests {
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{FuncBuilder, OpKind, Proj, RTerm, Root};
    use mires_jsast::jsast::{self, Expr};
    use mires_jsast::ptr;
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, CastKind, DefinitionId, ItemId, Signature,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
    };
    use mires_object::opts::Opts;

    use super::super::super::JsCx;

    #[test]
    fn ptr_add_emits_monomorphic_slot_for_plain_and_slice_literals_and_guards_provenance() {
        let u8_ty = TypeId(1);
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: u8_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: u8_ty,
                byte_element: true,
                shape: mires_object::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                is_freeze: false,
            },
        });
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: u8_ty,
                abi: AbiSignature::default(),
            },
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let opts = Opts::default();
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("offset_test"), None);
        let mut cx = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );

        // Fat slice literal `{ $b: b, $o: 0, $l: 64 }.add(count)` -> monomorphic `{ $b: b, $o: count }`
        let slice_lit = ptr::fat_slice(jsast::id("b"), jsast::num(0), jsast::num(64));
        let added = cx.ptr_add(u8_ty, slice_lit, jsast::id("count"));
        let added_js = jsast::expr_to_string(&added);
        assert_eq!(added_js, "{ $b: b, $o: count }");

        // Plain slot literal with non-zero numeric offset `{ $b: b, $o: 4 }.add(count)`
        let plain_lit = ptr::slot(jsast::id("b"), jsast::num(4));
        let plain_added = jsast::expr_to_string(&cx.ptr_add(u8_ty, plain_lit, jsast::id("count")));
        assert_eq!(plain_added, "{ $b: b, $o: 4 + count }");

        // String field key `$o: "x"` must NOT drop the zero guard (would turn `"x" + 0` into `"x0"`).
        let field_lit = ptr::slot(jsast::id("obj"), jsast::string("x"));
        let field_js = jsast::expr_to_string(&cx.ptr_add(u8_ty, field_lit, jsast::id("count")));
        assert!(
            field_js.contains("count === 0 ?"),
            "string-keyed slot must retain zero guard: {field_js}"
        );

        // Provenance fields (`$s`, `$w`, `$pr`, `$es`) must keep the safe guarded path.
        for (prop, val) in [
            (ptr::SCALE, jsast::num(4)),
            (ptr::WINDOW, jsast::num(8)),
            (ptr::PtrProp::Provenance.as_str(), jsast::id("parent")),
            (ptr::PtrProp::ElemSize.as_str(), jsast::num(4)),
        ] {
            let lit = jsast::object_of(vec![
                (ptr::BUF, jsast::id("b")),
                (ptr::OFF, jsast::num(0)),
                (prop, val),
            ]);
            let js = jsast::expr_to_string(&cx.ptr_add(u8_ty, lit, jsast::id("count")));
            assert!(
                js.contains("count === 0 ?"),
                "provenance property {prop} must retain safe guarded path: {js}"
            );
        }

        // Impure buffer expression in `{ $b: get_buf(), $o: 0, $l: 64 }` is evaluated exactly once.
        let impure_slice = ptr::fat_slice(
            jsast::call(jsast::id("get_buf"), Vec::new()),
            jsast::num(0),
            jsast::num(64),
        );
        let impure_js = jsast::expr_to_string(&cx.ptr_add(u8_ty, impure_slice, jsast::id("count")));
        assert_eq!(impure_js, "{ $b: get_buf(), $o: count }");
        assert_eq!(impure_js.matches("get_buf").count(), 1);

        // Arbitrary non-literal identifier pointer retains the zero guard.
        let ident_js =
            jsast::expr_to_string(&cx.ptr_add(u8_ty, Expr::Ident("p".to_owned()), jsast::id("c")));
        assert!(ident_js.contains("c === 0 ?"), "{ident_js}");
    }

    #[test]
    fn ptr_add_and_slice_view_on_safe_flat_slice_param_elide_sfp_and_polymorphism() {
        use mires_jir_ssa::repr::OpKind;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::{BinaryOp, Body, BodySemantic, CastKind, FnBody};
        use mires_object::jir::types::PointerForm;

        use crate::lower::plan::NO_ORIGIN;

        let u8_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let slice_u8_ty = TypeId(3);
        let ref_slice_u8_ty = TypeId(4);
        let raw_ptr_u8_ty = TypeId(5);
        let mut interns = Interns::new();
        let mk_js =
            |peeled: TypeId, int: Option<IntFacts>, pf: Option<PointerForm>, byte_el: bool| {
                JsFacts {
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled,
                    byte_element: byte_el,
                    shape: if let Some(__v) = int {
                        mires_object::jir::types::JsShape::Int(__v)
                    } else if let Some(__v) = pf {
                        mires_object::jir::types::JsShape::Pointer(__v)
                    } else {
                        mires_object::jir::types::JsShape::Plain
                    },
                    is_freeze: false,
                }
            };
        interns.intern_type(TypeDescriptor {
            id: u8_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: mk_js(
                u8_ty,
                Some(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                None,
                true,
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(
                usize_ty,
                Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                None,
                false,
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: slice_u8_ty,
            name: None,
            kind: TypeKind::Slice(u8_ty),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
            js: mk_js(slice_u8_ty, None, None, false),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_slice_u8_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_u8_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: mk_js(ref_slice_u8_ty, None, Some(PointerForm::FatSlice), false),
        });
        interns.intern_type(TypeDescriptor {
            id: raw_ptr_u8_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(raw_ptr_u8_ty, None, Some(PointerForm::Slot), false),
        });

        let lower_subslice = |param_is_ref_slice: bool| -> String {
            let arg0_ty = if param_is_ref_slice {
                ref_slice_u8_ty
            } else {
                raw_ptr_u8_ty
            };
            let item = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: if param_is_ref_slice { 11 } else { 12 },
                },
                instantiation: 0,
            };
            let mut b = FuncBuilder::new(
                item,
                Signature {
                    arguments: vec![arg0_ty, usize_ty, usize_ty],
                    result: ref_slice_u8_ty,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p0 = b.param(arg0_ty, NO_ORIGIN);
            let g = b.param(usize_ty, NO_ORIGIN);
            let h = b.param(usize_ty, NO_ORIGIN);
            let raw = if param_is_ref_slice {
                b.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p0,
                        from: ref_slice_u8_ty,
                        to: raw_ptr_u8_ty,
                    },
                    raw_ptr_u8_ty,
                    NO_ORIGIN,
                )
            } else {
                p0
            };
            let added = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: raw,
                    r: g,
                    ty: raw_ptr_u8_ty,
                },
                raw_ptr_u8_ty,
                NO_ORIGIN,
            );
            let sub = b.op(
                e,
                OpKind::SliceView { ptr: added, len: h },
                ref_slice_u8_ty,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(sub)));
            let func = b.finish();
            let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
            let structured = crate::lower::structure::structure_raw(&func, &plan, &interns.types)
                .expect("structure subslice_test");
            let js_name = JsName::new("subslice_test".to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let body = Body::Function(FnBody {
                item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let _plans_1 = crate::lower::WholeProgramPlans {
                items: crate::lower::js::host::EMPTY_ITEMS,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &crate::lower::js::unsize::EMPTY_VTABLES,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &_plans_1,
                ascii: None,
            };
            let lowered = crate::lower::js::function::lower_raw(
                &input,
                &func,
                &plan,
                structured.region,
                crate::lower::LoweringPhase::SizeProbe,
            )
            .expect("lower subslice_test");
            jsast::stmt_to_string(&lowered.decl)
        };

        // Positive: safe `&[u8]` slice param emits monomorphic `{ $b: ..., $o: ... + ..., $l: ... }`
        // with ZERO `=== 0 ?` polymorphism and ZERO `__rt.sfp` / `__rt.slice_from_parts` calls!
        let safe_js = lower_subslice(true);
        assert!(
            !safe_js.contains("__rt.sfp")
                && !safe_js.contains("__rt.slice_from_parts")
                && !safe_js.contains("=== 0 ?"),
            "safe &[u8] slice param subslice must elide __rt.sfp/__rt.slice_from_parts and zero-branch polymorphism:\n{safe_js}"
        );
        assert!(
            safe_js.contains("$b:") && safe_js.contains("$l:"),
            "expected direct fat-slice object literal:\n{safe_js}"
        );

        // Negative: raw `*const u8` param can be a dangling address or scaled slot -> must retain helper call.
        let raw_js = lower_subslice(false);
        assert!(
            raw_js.contains("__rt.sfp") || raw_js.contains("__rt.slice_from_parts"),
            "raw *const u8 param must fail closed and retain slice_from_parts/sfp:\n{raw_js}"
        );
    }

    #[test]
    fn ptr_add_window_slot_and_raw_array_to_ref_avoid_fast_path_slot_allocation() {
        let u8_ty = TypeId(1);
        let arr4_ty = TypeId(2);
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: u8_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: u8_ty,
                byte_element: true,
                shape: mires_object::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                is_freeze: false,
            },
        });
        interns.intern_type(TypeDescriptor {
            id: arr4_ty,
            name: None,
            kind: TypeKind::Array {
                element: u8_ty,
                length: 4,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::MIN),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: arr4_ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        });

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 42,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: u8_ty,
            },
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let plan = crate::lower::plan::Plan::default();
        let summary = ItemSummary::synthetic_available(JsName::from("f"), None);
        let opts = Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
        let proxy_free_plans = crate::lower::WholeProgramPlans {
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &proxy_free_plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        cx.state
            .ptr_use_index(cx.env.func, cx.env.table, cx.env.interns)
            .array_refs_identity_free
            .insert(arr4_ty, true);

        // 1. `ptr_add` on an identifier holding a windowed slice `[u8; 4]` followed by
        //    `raw_array_to_ref` must check `i` directly without allocating `{ $b, $o, $w }`
        //    before the fast-path `i.$b.subarray(...)`.
        let stepped = cx.ptr_add(arr4_ty, jsast::id("i"), jsast::id("q"));
        assert!(
            super::extract_window_ptr_add(&stepped).is_some(),
            "ptr_add on [u8; 4] must decompose via extract_window_ptr_add: {}",
            jsast::expr_to_string(&stepped)
        );
        let arr_ref = cx.raw_array_to_ref(arr4_ty, u8_ty, 4, stepped);
        let arr_ref_js = jsast::expr_to_string(&arr_ref);
        let sub_pos = arr_ref_js
            .find("i.$b.subarray(")
            .unwrap_or_else(|| panic!("expected fast-path i.$b.subarray: {arr_ref_js}"));
        let alloc_pos = arr_ref_js
            .find("{ $b:")
            .unwrap_or_else(|| panic!("expected cold fallback slot allocation: {arr_ref_js}"));
        assert!(
            sub_pos < alloc_pos,
            "fast-path subarray must precede cold fallback slot allocation:\n{arr_ref_js}"
        );

        // 2. `ptr_add` on a literal window slot `{ $b: buf, $o: 0, $w: 4 }` folds directly into a
        //    monomorphic window slot literal without `=== 0 ?` or `$w !== void 0 ?` checks.
        let lit_stepped = cx.ptr_add(
            arr4_ty,
            ptr::window_slot(jsast::id("buf"), jsast::num(0.0), 4),
            jsast::id("idx"),
        );
        let lit_js = jsast::expr_to_string(&lit_stepped);
        assert_eq!(lit_js, "{ $b: buf, $o: idx * 4, $w: 4 }");
    }

    #[test]
    fn ptr_add_on_prefix_or_field_slot_routes_through_rt_offset_and_runs_in_node() {
        use mires_jir_ssa::repr::{OpKind, Proj, Root};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{BinaryOp, CastKind};
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, NominalAbi, PinnedBoundary, PointerForm, StructMeta,
        };
        use mires_runtime::rt_helper::ShimHelper;

        const O: OriginId = OriginId(0);
        let usize_ty = TypeId(1);
        let agg_ty = TypeId(2);
        let ptr_agg_ty = TypeId(3);
        let ptr_usize_ty = TypeId(4);

        let mut interns = Interns::new();
        let s_agg = interns.intern_str("Header");
        let f_len = interns.intern_str("length");
        let f_cap = interns.intern_str("cap");
        let mk_js =
            |id: TypeId, is_indirect: bool, shape: mires_object::jir::types::JsShape| JsFacts {
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape,
                is_freeze: false,
            };
        interns.intern_type(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(
                usize_ty,
                false,
                mires_object::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: agg_ty,
            name: Some(s_agg),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 800,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_agg,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_len),
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_cap),
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: mk_js(agg_ty, true, mires_object::jir::types::JsShape::Plain),
        });
        for (id, pointee) in [(ptr_agg_ty, agg_ty), (ptr_usize_ty, usize_ty)] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: mk_js(
                    id,
                    false,
                    mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
                ),
            });
        }

        // Build SSA function where `d = p as *const usize` (prefix cast) and `f = &raw const (*p).length`.
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 801,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ptr_agg_ty],
                result: ptr_usize_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p = b.param(ptr_agg_ty, O);
        let d = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p,
                from: ptr_agg_ty,
                to: ptr_usize_ty,
            },
            ptr_usize_ty,
            O,
        );
        let f_ptr = b.op(
            e,
            OpKind::RawView {
                root: Root::Value(p),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: usize_ty,
                    },
                ],
                mutable: false,
            },
            ptr_usize_ty,
            O,
        );
        let one = b.op(
            e,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            usize_ty,
            O,
        );
        let stepped_d = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: d,
                r: one,
                ty: ptr_usize_ty,
            },
            ptr_usize_ty,
            O,
        );
        b.terminate(e, RTerm::Return(Some(stepped_d)));
        let func = b.finish();

        let opts = Opts::default();
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("prefix_offset"), None);
        let mut cx = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );

        // 1. Direct `__rt.prefix(...)` expression with `.add(1)` must route directly through `__rt.offset`.
        let prefix_expr = super::super::super::shim_call(
            ShimHelper::Prefix,
            vec![jsast::id("p"), jsast::string("length"), jsast::num(8)],
        );
        let direct_js = jsast::expr_to_string(&cx.ptr_add(usize_ty, prefix_expr, jsast::num(1)));
        assert!(
            direct_js.contains("__rt.offset(") && !direct_js.contains("$o + 1"),
            "direct __rt.prefix.add(1) must route through __rt.offset instead of $o + 1:\n{direct_js}"
        );

        // 2. Named SSA value `d` produced by prefix cast (`*const Header -> *const usize`) must
        //    guard `typeof d.$o === "number" && d.$pr === undefined` with `__rt.offset` fallback.
        let cast_js = jsast::expr_to_string(&cx.ptr_add_val(
            usize_ty,
            jsast::id("d"),
            Some(d),
            jsast::num(1),
        ));
        assert!(
            cast_js.contains("typeof d.$o === \"number\"")
                && cast_js.contains("d.$pr === undefined")
                && cast_js.contains("__rt.offset(d, 1, 4)"),
            "prefix-cast SSA ptr.add(1) must guard numeric non-$pr slot and fall back to __rt.offset:\n{cast_js}"
        );

        // 3. Named SSA field pointer `f_ptr` (`&raw const (*p).length`) must also guard with `__rt.offset`.
        let field_val_js = jsast::expr_to_string(&cx.ptr_add_val(
            usize_ty,
            jsast::id("f"),
            Some(f_ptr),
            jsast::num(1),
        ));
        assert!(
            field_val_js.contains("typeof f.$o === \"number\"")
                && field_val_js.contains("__rt.offset(f, 1, 4)"),
            "field-slot SSA ptr.add(1) must guard numeric offset:\n{field_val_js}"
        );

        // 4. Execute in Node against the real shim:
        //    - `$pr` prefix pointer throws fail-closed abort instead of creating `"length1"`
        //    - numeric-offset scratch slot takes fast inline `{ $b: d.$b, $o: d.$o + 1 }`.
        let shim = mires_runtime::runtime_shim::SHIM;
        let script = format!(
            r#"'use strict';
const assert = require('node:assert/strict');
{shim}
const stepCast = (d) => ({cast_js});
const baseSlot = {{ $b: [{{ length: 10, cap: 20 }}], $o: 0 }};
const pref = __rt.prefix(baseSlot, "length", 8);
assert.throws(
  () => stepCast(pref),
  /pointer arithmetic cannot leave a zero-offset aggregate field/,
  "prefix.add(1) must abort rather than silently concatenate 'length1'"
);
const numSlot = {{ $b: [11, 22, 33], $o: 0 }};
const moved = stepCast(numSlot);
assert.equal(moved.$o, 1);
assert.equal(moved.$b[moved.$o], 22);
"#
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn proven_numeric_slice_ptr_add_skips_reread_temp_and_zero_guard() {
        let u32_ty = TypeId(1);
        let slice_u32_ty = TypeId(2);
        let ref_slice_u32_ty = TypeId(3);
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(u32_ty),
        });
        use crate::jir::types::{JsShape, PointerForm};
        use crate::lower::plan::NO_ORIGIN;

        interns.intern_type(TypeDescriptor {
            id: slice_u32_ty,
            name: None,
            kind: TypeKind::Slice(u32_ty),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(slice_u32_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_slice_u32_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_u32_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(ref_slice_u32_ty)
            },
        });
        let sig = Signature {
            arguments: vec![ref_slice_u32_ty, u32_ty],
            result: u32_ty,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            sig,
        );
        let p_slice = fb.param(ref_slice_u32_ty, NO_ORIGIN);
        let p_idx = fb.param(u32_ty, NO_ORIGIN);
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p_idx)));
        let func = fb.finish();

        let opts = Opts::default();
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("slice_off"), None);
        let plans = crate::lower::WholeProgramPlans {
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        // Pure dynamic offset (`p >>> 0`) on a proven numeric-offset `&[u32]` must emit direct
        // `{ $b: s.$b, $o: s.$o + (p >>> 0) }` with no temp reread Seq and no `=== 0 ?` branch.
        let count = jsast::binary(jsast::BinOp::UShr, jsast::id("p"), jsast::num(0));
        let expr = cx.ptr_add_val(u32_ty, jsast::id("s"), Some(p_slice), count);
        let js = jsast::expr_to_string(&expr);
        assert!(
            !js.contains("=== 0 ?") && !js.contains(" = "),
            "proven numeric slice offset must avoid zero guard and temp reread:\n{js}"
        );
        assert!(
            js.contains("$b: s.$b") && js.contains("$o: s.$o + (p >>> 0)"),
            "expected direct object literal with inlined pure count:\n{js}"
        );
    }

    #[test]
    fn field_slice_and_loop_ptr_param_emit_monomorphic_slot_while_entry_raw_ptr_keeps_guard() {
        use crate::jir::types::{FieldDescriptor, JsShape, PointerForm, StructMeta};
        use crate::lower::plan::NO_ORIGIN;
        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::types::{AdtKind, NominalAbi, PinnedBoundary};

        let u32_ty = TypeId(1);
        let slice_u32_ty = TypeId(2);
        let ref_slice_u32_ty = TypeId(3);
        let ptr_slice_u32_ty = TypeId(4);
        let ptr_u32_ty = TypeId(5);
        let holder_ty = TypeId(6);
        let bool_ty = TypeId(7);

        let mut interns = Interns::new();
        let f_items = interns.intern_str("items");
        let holder_name = interns.intern_str("Holder");
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(u32_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: JsFacts::plain(bool_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: slice_u32_ty,
            name: None,
            kind: TypeKind::Slice(u32_ty),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(slice_u32_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_slice_u32_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_u32_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(ref_slice_u32_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: ptr_slice_u32_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: slice_u32_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(ptr_slice_u32_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: ptr_u32_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(ptr_u32_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: holder_ty,
            name: Some(holder_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 42,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: holder_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f_items),
                        ty: ref_slice_u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(holder_ty)
            },
        });

        let sig = Signature {
            arguments: vec![holder_ty, ptr_u32_ty, u32_ty, bool_ty],
            result: u32_ty,
            abi: AbiSignature {
                parameters: 4,
                ..AbiSignature::default()
            },
        };
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                instantiation: 0,
            },
            sig,
        );
        let entry = FuncBuilder::ENTRY;
        let loop_bb = fb.block();
        let exit_bb = fb.block();
        let p_holder = fb.param(holder_ty, NO_ORIGIN);
        let p_raw = fb.param(ptr_u32_ty, NO_ORIGIN);
        let p_idx = fb.param(u32_ty, NO_ORIGIN);
        let p_cond = fb.param(bool_ty, NO_ORIGIN);

        let field_slice = fb.op(
            entry,
            OpKind::Field {
                base: p_holder,
                variant: None,
                field: 0,
            },
            ref_slice_u32_ty,
            NO_ORIGIN,
        );
        let raw_slice = fb.op(
            entry,
            OpKind::RawView {
                root: Root::Value(field_slice),
                path: vec![Proj::Deref],
                mutable: false,
            },
            ptr_slice_u32_ty,
            NO_ORIGIN,
        );
        let start_ptr = fb.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_slice,
                from: ptr_slice_u32_ty,
                to: ptr_u32_ty,
            },
            ptr_u32_ty,
            NO_ORIGIN,
        );
        let loop_ptr = fb.block_param(loop_bb, ptr_u32_ty, NO_ORIGIN);
        fb.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(loop_bb, vec![start_ptr])),
        );

        let one = fb.op(
            loop_bb,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            u32_ty,
            NO_ORIGIN,
        );
        let next_ptr = fb.op(
            loop_bb,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: loop_ptr,
                r: one,
                ty: ptr_u32_ty,
            },
            ptr_u32_ty,
            NO_ORIGIN,
        );
        fb.terminate(
            loop_bb,
            RTerm::Switch {
                scrut: p_cond,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase::new(
                    1,
                    BlockTarget::new(loop_bb, vec![next_ptr]),
                )],
                default: BlockTarget::bare(exit_bb),
            },
        );
        fb.terminate(exit_bb, RTerm::Return(Some(p_idx)));
        let func = fb.finish();

        let opts = Opts::default();
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("field_slice_off"), None);
        let plans = crate::lower::WholeProgramPlans {
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        // Positive 1: `&[u32]` read via `OpKind::Field` -> Cast(*const u32) emits monomorphic
        // `{ $b: k.$b, $o: k.$o + j }` without `j === 0 ? k : ...` polymorphism!
        let from_field_js = jsast::expr_to_string(&cx.ptr_add_val(
            u32_ty,
            jsast::id("k"),
            Some(start_ptr),
            jsast::id("j"),
        ));
        assert!(
            !from_field_js.contains("=== 0 ?") && from_field_js.contains("$b: k.$b"),
            "field-loaded slice ptr_add must emit monomorphic slot without === 0 guard:\n{from_field_js}"
        );

        // Positive 2: loop-carried raw pointer block parameter seeded from `start_ptr` and
        // stepped by `Offset(loop_ptr, 1)` emits monomorphic `{ $b: p.$b, $o: p.$o + j }`.
        let from_loop_js = jsast::expr_to_string(&cx.ptr_add_val(
            u32_ty,
            jsast::id("p"),
            Some(loop_ptr),
            jsast::id("j"),
        ));
        assert!(
            !from_loop_js.contains("=== 0 ?") && from_loop_js.contains("$b: p.$b"),
            "loop-carried slice-derived raw ptr must emit monomorphic slot:\n{from_loop_js}"
        );

        // Negative (fail-closed): arbitrary entry `*const u32` parameter may be a dangling integer
        // (e.g. `NonNull::dangling() = 4`), so `j === 0 ? raw : ...` guard MUST be preserved!
        let from_raw_js = jsast::expr_to_string(&cx.ptr_add_val(
            u32_ty,
            jsast::id("raw"),
            Some(p_raw),
            jsast::id("j"),
        ));
        assert!(
            from_raw_js.contains("=== 0 ?"),
            "arbitrary raw pointer entry param may be dangling and must preserve === 0 guard:\n{from_raw_js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies every fail-closed path of may_be_prefix_or_field_slot_val across budget, casts, fields, calls, derefs, select_unpredictable, and address-taken cells"
    )]
    fn may_be_prefix_or_field_slot_val_fails_closed_across_budget_casts_fields_calls_deref_and_select(
    ) {
        use crate::analysis::heap::{HeapPlan, RawAllocReach, ThinSummaryHeapInput, TypedHeapMode};
        use crate::jir::types::{FieldDescriptor, JsShape, PointerForm, StructMeta};
        use crate::lower::plan::NO_ORIGIN;
        use mires_jir_ssa::repr::{BlockTarget, RCallee, SwitchCase};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::CallSemantic;
        use mires_object::jir::types::{AdtKind, FloatWidth, NominalAbi, PinnedBoundary};

        let u32_ty = TypeId(1);
        let i32_ty = TypeId(2);
        let f32_ty = TypeId(3);
        let bool_ty = TypeId(4);
        let ptr_u32_ty = TypeId(5);
        let ptr_i32_ty = TypeId(6);
        let ptr_f32_ty = TypeId(7);
        let ptr_ptr_u32_ty = TypeId(8);
        let pair_ty = TypeId(9);
        let ref_pair_ty = TypeId(10);
        let holder_ty = TypeId(11);
        let slice_u32_ty = TypeId(12);
        let ref_slice_u32_ty = TypeId(13);

        let mut interns = Interns::new();
        let s_pair = interns.intern_str("Pair");
        let s_a = interns.intern_str("a");
        let s_b = interns.intern_str("b");
        let s_holder = interns.intern_str("PtrHolder");
        let s_p = interns.intern_str("p");
        let s_select = interns.intern_str("select_unpredictable");
        let s_helper = interns.intern_str("ext_ptr_helper");

        let nz4 = NonZeroU64::new(4).unwrap();
        for (id, signed) in [(u32_ty, false), (i32_ty, true)] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer {
                    signed,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts::plain(id),
            });
        }
        interns.intern_type(TypeDescriptor {
            id: f32_ty,
            name: None,
            kind: TypeKind::Float(FloatWidth::F32),
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(f32_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: JsFacts::plain(bool_ty),
        });
        for (id, pt) in [
            (ptr_u32_ty, u32_ty),
            (ptr_i32_ty, i32_ty),
            (ptr_f32_ty, f32_ty),
            (ptr_ptr_u32_ty, ptr_u32_ty),
        ] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: pt,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(id)
                },
            });
        }
        interns.intern_type(TypeDescriptor {
            id: pair_ty,
            name: Some(s_pair),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 901,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_pair,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_a),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_b),
                            ty: u32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(pair_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: ref_pair_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: pair_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(ref_pair_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: holder_ty,
            name: Some(s_holder),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 902,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_holder,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_p),
                        ty: ptr_u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(holder_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: slice_u32_ty,
            name: None,
            kind: TypeKind::Slice(u32_ty),
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: JsFacts::plain(slice_u32_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_slice_u32_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_u32_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(ref_slice_u32_ty)
            },
        });

        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 903,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![
                    ref_pair_ty,
                    holder_ty,
                    ptr_ptr_u32_ty,
                    ref_slice_u32_ty,
                    bool_ty,
                    ptr_u32_ty,
                ],
                result: ptr_u32_ty,
                abi: AbiSignature {
                    parameters: 6,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let b_true = fb.block();
        let b_false = fb.block();
        let b_join = fb.block();
        let p_pair = fb.param(ref_pair_ty, NO_ORIGIN);
        let p_holder = fb.param(holder_ty, NO_ORIGIN);
        let p_ptr_ptr = fb.param(ptr_ptr_u32_ty, NO_ORIGIN);
        let p_slice = fb.param(ref_slice_u32_ty, NO_ORIGIN);
        let p_cond = fb.param(bool_ty, NO_ORIGIN);
        let p_raw = fb.param(ptr_u32_ty, NO_ORIGIN);

        let field_raw = fb.op(
            e,
            OpKind::RawView {
                root: Root::Value(p_pair),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: u32_ty,
                    },
                ],
                mutable: false,
            },
            ptr_u32_ty,
            NO_ORIGIN,
        );
        let slice_raw = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_slice,
                from: ref_slice_u32_ty,
                to: ptr_u32_ty,
            },
            ptr_u32_ty,
            NO_ORIGIN,
        );

        // (a) 35-step copy chain over a raw param exceeds 32-step budget -> must fail closed.
        let mut long_chain = p_raw;
        for _ in 0..35 {
            long_chain = fb.op(e, OpKind::Copy(long_chain), ptr_u32_ty, NO_ORIGIN);
        }

        // (b) Cross-type casts:
        //     - `*const u32 -> *const f32` (different scalar repr) must fail closed (`true`)
        //     - `*const u32 -> *const i32` over `field_raw` must trace `src` (`true`)
        //     - `*const u32 -> *const i32` over `slice_raw` stays numeric (`false`)
        let cast_to_f32 = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_raw,
                from: ptr_u32_ty,
                to: ptr_f32_ty,
            },
            ptr_f32_ty,
            NO_ORIGIN,
        );
        let field_cast_i32 = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: field_raw,
                from: ptr_u32_ty,
                to: ptr_i32_ty,
            },
            ptr_i32_ty,
            NO_ORIGIN,
        );
        let slice_cast_i32 = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: slice_raw,
                from: ptr_u32_ty,
                to: ptr_i32_ty,
            },
            ptr_i32_ty,
            NO_ORIGIN,
        );

        // (c) `Field` on non-Aggregate param, `Call`, `Deref`, `select_unpredictable`, and
        //     mutably-borrowed `CellLoad`.
        let param_holder_field = fb.op(
            e,
            OpKind::Field {
                base: p_holder,
                variant: None,
                field: 0,
            },
            ptr_u32_ty,
            NO_ORIGIN,
        );
        let call_ptr = fb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 999,
                        },
                        instantiation: 0,
                    },
                    link_name: s_helper,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ptr_u32_ty,
            NO_ORIGIN,
        );
        let deref_ptr = fb.op(e, OpKind::Deref(p_ptr_ptr), ptr_u32_ty, NO_ORIGIN);
        let sel_ptr = fb.op(
            e,
            OpKind::Intrinsic {
                name: s_select,
                types: vec![ptr_u32_ty],
                fallback: None,
                args: vec![p_cond, slice_raw, field_raw],
                track_caller: CallerLocation::None,
            },
            ptr_u32_ty,
            NO_ORIGIN,
        );
        let cell = fb.cell(ptr_u32_ty, true, NO_ORIGIN);
        fb.effect(e, OpKind::CellAlloc(cell), NO_ORIGIN);
        fb.effect(e, OpKind::CellStore { cell, v: slice_raw }, NO_ORIGIN);
        let _cell_raw = fb.op(
            e,
            OpKind::RawView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            ptr_ptr_u32_ty,
            NO_ORIGIN,
        );
        let loaded_cell_ptr = fb.op(e, OpKind::CellLoad(cell), ptr_u32_ty, NO_ORIGIN);

        fb.terminate(
            e,
            RTerm::Switch {
                scrut: p_cond,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase::new(1, BlockTarget::bare(b_true))],
                default: BlockTarget::bare(b_false),
            },
        );
        let agg_field = fb.op(
            b_true,
            OpKind::Aggregate {
                ty: holder_ty,
                variant: 0,
                active_field: None,
                fields: vec![field_raw],
            },
            holder_ty,
            NO_ORIGIN,
        );
        fb.terminate(
            b_true,
            RTerm::Goto(BlockTarget::new(b_join, vec![agg_field])),
        );
        let agg_slice = fb.op(
            b_false,
            OpKind::Aggregate {
                ty: holder_ty,
                variant: 0,
                active_field: None,
                fields: vec![slice_raw],
            },
            holder_ty,
            NO_ORIGIN,
        );
        fb.terminate(
            b_false,
            RTerm::Goto(BlockTarget::new(b_join, vec![agg_slice])),
        );
        let joined_holder = fb.block_param(b_join, holder_ty, NO_ORIGIN);
        let joined_holder_field = fb.op(
            b_join,
            OpKind::Field {
                base: joined_holder,
                variant: None,
                field: 0,
            },
            ptr_u32_ty,
            NO_ORIGIN,
        );
        fb.terminate(b_join, RTerm::Return(Some(joined_holder_field)));
        let func = fb.finish();

        let opts = Opts::default();
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("c1_may_prefix"), None);

        // Mode 1: clean whole-program plan (`has_escaping_field_slot_ptrs == false`, `any_boxed == false`).
        let heap_clean = HeapPlan::from_thin_summary(ThinSummaryHeapInput {
            typed_heap_mode: TypedHeapMode::Unregistered,
            native_vec_enabled: true,
            native_string_enabled: true,
            raw_alloc_reach: RawAllocReach::None,
            any_boxed: false,
            fat_str: false,
        });
        assert!(!heap_clean.has_escaping_field_slot_ptrs() && !heap_clean.any_boxed());
        let plans_clean = crate::lower::WholeProgramPlans {
            heap: &heap_clean,
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            ..crate::lower::WholeProgramPlans::default()
        };
        let cx_clean = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_clean,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert!(
            cx_clean.may_be_prefix_or_field_slot_val(long_chain),
            "exceeding 32-step worklist budget must fail closed (true)"
        );
        assert!(
            cx_clean.may_be_prefix_or_field_slot_val(cast_to_f32),
            "cross-repr Cast *const u32 -> *const f32 must fail closed (true)"
        );
        assert!(
            cx_clean.may_be_prefix_or_field_slot_val(field_cast_i32),
            "*const u32 -> *const i32 over field RawView must trace src (true)"
        );
        assert!(
            !cx_clean.may_be_prefix_or_field_slot_val(slice_cast_i32),
            "*const u32 -> *const i32 over proven numeric slice must stay false"
        );
        assert!(
            cx_clean.may_be_prefix_or_field_slot_val(sel_ptr),
            "select_unpredictable with one field-slot arm must return true"
        );
        assert!(
            cx_clean.may_be_prefix_or_field_slot_val(loaded_cell_ptr),
            "CellLoad of raw address-taken cell must fail closed (true)"
        );
        assert!(
            cx_clean.may_be_prefix_or_field_slot_val(joined_holder_field),
            "Field on joined Aggregate containing a field-slot arm must return true"
        );
        assert!(
            !cx_clean.may_be_prefix_or_field_slot_val(param_holder_field),
            "Field on param struct stays fast when has_escaping_field_slot_ptrs == false"
        );

        // Mode 2: `has_escaping_field_slot_ptrs == true` (with `any_boxed == false`) -> entry
        // param, non-Aggregate Field, Call, and Deref MUST ALL fail closed (`true`).
        let mut heap_escaping = heap_clean.clone();
        let mut snap = heap_escaping.b1_facade_snapshot();
        snap.flags |= 1 << 7; // HeapPlanFlags::ESCAPING_FIELD_SLOT_PTRS
        heap_escaping.apply_b1_facade_snapshot(snap);
        assert!(heap_escaping.has_escaping_field_slot_ptrs() && !heap_escaping.any_boxed());
        let plans_escaping = crate::lower::WholeProgramPlans {
            heap: &heap_escaping,
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            ..crate::lower::WholeProgramPlans::default()
        };
        let cx_escaping = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_escaping,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert!(
            cx_escaping.may_be_prefix_or_field_slot_val(p_raw),
            "entry raw ptr param must fail closed when has_escaping_field_slot_ptrs == true"
        );
        assert!(
            cx_escaping.may_be_prefix_or_field_slot_val(param_holder_field),
            "Field on param struct must fail closed when has_escaping_field_slot_ptrs == true"
        );
        assert!(
            cx_escaping.may_be_prefix_or_field_slot_val(call_ptr),
            "Call result must fail closed when has_escaping_field_slot_ptrs == true"
        );
        assert!(
            cx_escaping.may_be_prefix_or_field_slot_val(deref_ptr),
            "Deref result must fail closed when has_escaping_field_slot_ptrs == true"
        );

        // Mode 3: Conservative `HeapPlan::default()` (used by unoptimized `dev` builds) has
        // `any_boxed() == true` and MUST fail closed on entry raw params, non-Aggregate Fields,
        // Calls, and Derefs.
        let plans_dev = crate::lower::WholeProgramPlans {
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            ..crate::lower::WholeProgramPlans::default()
        };
        let cx_dev = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_dev,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert!(
            cx_dev.may_be_prefix_or_field_slot_val(p_raw)
                && cx_dev.may_be_prefix_or_field_slot_val(param_holder_field)
                && cx_dev.may_be_prefix_or_field_slot_val(call_ptr)
                && cx_dev.may_be_prefix_or_field_slot_val(deref_ptr),
            "conservative dev HeapPlan::default() must fail closed on unproven entry/field/call/deref pointers"
        );
    }

    #[test]
    fn try_inline_non_byte_slice_from_parts_guards_metadata_views_and_nested_unwrap() {
        use super::super::super::shim_call;
        use super::NonByteSliceInline;
        use crate::jir::types::{JsShape, PointerForm};
        use crate::lower::plan::NO_ORIGIN;
        use mires_runtime::rt_helper::ShimHelper;

        let u32_ty = TypeId(1);
        let slice_u32_ty = TypeId(2);
        let ref_slice_u32_ty = TypeId(3);
        let ptr_u32_ty = TypeId(4);
        let nz4 = NonZeroU64::new(4).unwrap();

        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(u32_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: slice_u32_ty,
            name: None,
            kind: TypeKind::Slice(u32_ty),
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: JsFacts::plain(slice_u32_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_slice_u32_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_u32_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(ref_slice_u32_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: ptr_u32_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(ptr_u32_ty)
            },
        });

        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 904,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ref_slice_u32_ty],
                result: ptr_u32_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_slice = fb.param(ref_slice_u32_ty, NO_ORIGIN);
        let raw_p = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_slice,
                from: ref_slice_u32_ty,
                to: ptr_u32_ty,
            },
            ptr_u32_ty,
            NO_ORIGIN,
        );
        fb.terminate(e, RTerm::Return(Some(raw_p)));
        let func = fb.finish();

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let mut plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        plan.names.insert(p_slice, "s".to_owned());
        plan.names.insert(raw_p, "p".to_owned());
        let summary = ItemSummary::synthetic_available(JsName::from("c1_sfp"), None);

        // 1. Under `ProxyFreeElideScalar`, `p` (from `&[u32] -> *const u32`, not
        //    `is_proven_unscaled_unerased_slot_val`) emits guarded fast-path checking all 6
        //    metadata properties matching `runtime/shim/01_slots_boxes.js:518-529`.
        let plans_pf = crate::lower::WholeProgramPlans {
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            ..crate::lower::WholeProgramPlans::default()
        };
        let cx_pf = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_pf,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let NonByteSliceInline::Direct(guarded_expr) =
            cx_pf.try_inline_non_byte_slice_from_parts(&jsast::id("p"), &jsast::num(2))
        else {
            panic!("expected guarded Direct inline for proxy-free slice-derived ident");
        };
        let guarded_js = jsast::expr_to_string(&guarded_expr);
        for needle in [
            "p.$s === undefined",
            "p.$es === undefined",
            "p.$pr === undefined",
            "!p.$f",
            "p.$bo === undefined",
            "p.$fp === undefined",
            "__rt.slice_from_parts(p, 2)",
        ] {
            assert!(
                guarded_js.contains(needle),
                "guarded slice_from_parts fast path missing `{needle}`:\n{guarded_js}"
            );
        }

        // 2. Under `!proxy_free()` (`DirectInline` / `RawByteDerefs`), `Expr::Ident` AND
        //    `{ $b: s.$b, $o: 0 }` must bail out to `Fallback` so `_view_sym` checks are never
        //    bypassed.
        for bv in [
            crate::analysis::byte_views::ByteViewPlan::DirectInline,
            crate::analysis::byte_views::ByteViewPlan::RawByteDerefs,
        ] {
            let plans_bv = crate::lower::WholeProgramPlans {
                byte_views: bv,
                ..crate::lower::WholeProgramPlans::default()
            };
            let cx_bv = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans_bv,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            assert!(
                matches!(
                    cx_bv.try_inline_non_byte_slice_from_parts(&jsast::id("p"), &jsast::num(2)),
                    NonByteSliceInline::Fallback
                ),
                "{bv:?}: unproven ident must bail out to Fallback to preserve _view_sym checks"
            );
            let slot_lit = ptr::slot(ptr::slot_buf(jsast::id("s")), jsast::num(0));
            assert!(
                matches!(
                    cx_bv.try_inline_non_byte_slice_from_parts(&slot_lit, &jsast::num(2)),
                    NonByteSliceInline::Fallback
                ),
                "{bv:?}: slot literal over unproven s.$b must bail out to Fallback"
            );
        }

        // 3. Nested `slice_from_parts(slice_from_parts(q, 0), 2)` with unproven `q` must NOT
        //    unwrap (inner length 0 != meta 2 and `q` may carry `$s` / exotic tags), whereas
        //    same-length `slice_from_parts(slice_from_parts(q, 2), 2)` DOES unwrap.
        let nested_zero = shim_call(
            ShimHelper::SliceFromParts,
            vec![jsast::id("q"), jsast::num(0)],
        );
        assert!(
            matches!(
                cx_pf.try_inline_non_byte_slice_from_parts(&nested_zero, &jsast::num(2)),
                NonByteSliceInline::Fallback
            ),
            "meta_pos must not unwrap inner slice_from_parts(unproven_q, 0)"
        );
        let nested_same = shim_call(
            ShimHelper::SliceFromParts,
            vec![jsast::id("q"), jsast::num(2)],
        );
        assert!(
            matches!(
                cx_pf.try_inline_non_byte_slice_from_parts(&nested_same, &jsast::num(2)),
                NonByteSliceInline::Unwrapped(_, Expr::Ident(ref n)) if n == "q"
            ),
            "same-length nested slice_from_parts(q, 2) -> 2 should unwrap to q"
        );

        // 4. Verify in Node against `SHIM` that the guarded fast-path preserves `$pr`, `$s`,
        //    `$es`, `$f`, `$bo`, and `$fp` via `__rt.slice_from_parts`.
        let shim = mires_runtime::runtime_shim::SHIM;
        let script = format!(
            r#"'use strict';
const assert = require('node:assert/strict');
{shim}
const mkSlice = (p) => ({guarded_js});
const plain = mkSlice({{ $b: [10, 20], $o: 0 }});
assert.deepEqual(plain, {{ $b: [10, 20], $o: 0, $l: 2 }});
const prefParent = {{ $b: [{{ a: 1, b: 2 }}], $o: 0 }};
const pref = mkSlice({{ $b: prefParent.$b[0], $o: 0, $pr: prefParent, $ps: 8 }});
assert.equal(pref.$pr, prefParent);
assert.equal(pref.$l, 2);
const owned = mkSlice({{ $b: {{ a: 7 }}, $o: 0, $f: 1, $bo: 0 }});
assert.notEqual(owned.$b, undefined);
assert.equal(owned.$b[__rt._view_sym], 1);
const erased = mkSlice({{ $b: [1, 2], $o: 0, $es: 4 }});
assert.equal(erased.$es, 4);
const back = mkSlice({{ $b: undefined, $fp: {{ a: 1 }}, $fk: "a", $bo: 4 }});
assert.equal(back.$fp.a, 1);
"#
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
