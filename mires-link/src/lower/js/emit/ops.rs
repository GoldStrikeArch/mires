//! General JIR op, call, effect, and assertion/panic lowering.

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{CellId, Op, OpKind, RAssertMessage, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_object::item::JsName;
use mires_object::jir::origin::CallerLocation;
use mires_object::jir::semantic::{BinaryOp, CoroutineDesugaring, CoroutineKind, TypeId};
use mires_object::jir::types::{AdtKind, EnumRepr, IntRepr, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::call::Lowered;
use super::super::place::JsPlace;
use super::super::value;
use super::super::{decline, shim_call, JsCx, Res, CALLER_LOCATION_PARAM};
use super::spill_name_of;

#[derive(Clone, Copy, Eq, PartialEq)]
enum TypeofUnionDiscrSrc {
    Value(ValueId),
    RefDeref(ValueId),
}

impl TypeofUnionDiscrSrc {
    #[inline]
    const fn val(self) -> ValueId {
        match self {
            Self::Value(v) | Self::RefDeref(v) => v,
        }
    }
}

impl<'a> JsCx<'a> {
    /// The statements one op becomes: nothing for an inlined value (its expression is cached), an
    /// assignment for a named one, the effect's statements otherwise.
    #[cfg(test)]
    pub fn op_stmts(&mut self, op: &Op) -> Res<Vec<Stmt>> {
        let mut out = Vec::new();
        self.op_stmts_into(op, &mut out)?;
        Ok(out)
    }

    /// Appends the statements one op becomes directly into `out`, avoiding temporary single-element
    /// `Vec<Stmt>` heap allocations on the common assignment and effect paths.
    pub(super) fn op_stmts_into(&mut self, op: &Op, out: &mut Vec<Stmt>) -> Res<()> {
        if !self.scalar_entries.is_empty() {
            if let Some(stmts) = self.try_scalar_entry_op_stmts(op)? {
                out.extend(stmts);
                return Ok(());
            }
        }
        if let Some(stmts) = self.try_sentinel_or_virtual_op_stmts(op)? {
            out.extend(stmts);
            return Ok(());
        }
        if !self.pair_arrays().is_empty() {
            if let Some(stmts) = self.try_pair_array_op_stmts(op)? {
                out.extend(stmts);
                return Ok(());
            }
        }
        if self.has_i128_limbs() {
            if let Some(stmts) = self.try_i128_op_stmts(op)? {
                out.extend(stmts);
                return Ok(());
            }
        }
        if self.has_i64_ops() {
            if self.opts.is_optimized() && self.try_emit_f64_total_cmp_fast_path(op, out)? {
                return Ok(());
            }
            if let Some(stmts) = self.try_i64_op_stmts(op)? {
                out.extend(stmts);
                return Ok(());
            }
        }
        if self.has_scalar_compare_eq_skipped() {
            if let Some(result) = op.result {
                if self.scalar_compare_eq().skipped_ops.contains(&result) {
                    return Ok(());
                }
            }
        }
        if self.utf16_str_enabled() {
            if let Some(result) = op.result {
                if self.utf16_chains.skipped_values.contains(&result) {
                    if let Some(&vec_ref) = self.utf16_chains.as_mut_slice_len_roots.get(&result) {
                        if self.is_inline(vec_ref) && self.state.get_expr(vec_ref).is_none() {
                            let e = self.expr_of(vec_ref)?;
                            if !matches!(e, Expr::Ident(_)) {
                                let (bind, id) = self.temp(e);
                                out.push(bind);
                                self.cache_expr(vec_ref, id);
                            } else {
                                self.cache_expr(vec_ref, e);
                            }
                        }
                    }
                    return Ok(());
                }
            }
        }
        if !self.heap().split_i64_fields().is_empty() {
            if let Some(stmts) = self.try_scalarize_split_i64_view(op)? {
                out.extend(stmts);
                return Ok(());
            }
        }
        if !self.plan.physical_slices.is_empty() || !self.plan.physical_slots.is_empty() {
            if let Some(stmts) = self.try_physical_lane_op_stmts(op)? {
                out.extend(stmts);
                return Ok(());
            }
        }
        if self.has_ptr_to_int_ops() {
            if let Some(stmts) = self.try_ptr_to_int_op_stmts(op)? {
                out.extend(stmts);
                return Ok(());
            }
        }
        if self.opts.is_optimized() && self.try_emit_direct_native_rc_deref(op, out)? {
            return Ok(());
        }
        // A call, an intrinsic, a host operation and a drop are lowered as statements plus a
        // value (`call.rs`): whatever the lowering has to run before the result is bound.
        if matches!(
            op.kind,
            OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
        ) && !self.is_byte_view_intrinsic(op)
        {
            return self.emit_call_like_op_stmts_into(op, out);
        }
        match op.result {
            Some(result) => self.emit_value_op_stmts_into(op, result, out),
            None => self.effect_stmts_into(op, out),
        }
    }

    fn emit_call_like_op_stmts_into(&mut self, op: &Op, out: &mut Vec<Stmt>) -> Res<()> {
        if let Some(result) = op.result.filter(|result| self.is_inline(*result)) {
            // Spelled at its one use site (`JsCx::expr_of`) — but the statements its lowering
            // needs have no position there, so they are emitted here, at the definition, and
            // the value is cached for the use to read back. The plan promises the use is in
            // the same block after the definition with only commuting ops in between, so
            // that is evaluating in order.
            let (prelude, value, virtual_tagged) = match self.lower_call_like(op)? {
                Lowered::Value(prelude, value) => (prelude, value, false),
                Lowered::Virtual(prelude, value) => (prelude, value, true),
                Lowered::Pair(prelude, pair) => {
                    if self.is_bigint_native(result) {
                        let signed =
                            super::super::i64_pair::i64_signedness(self.table, self.ty_of(result)?)
                                .unwrap_or(false);
                        let packed = pair.into_bigint(signed).into_expr();
                        self.cache_expr(result, packed);
                        out.extend(prelude);
                        return Ok(());
                    }
                    out.extend(self.bind_i64_pair_result(result, prelude, pair)?);
                    return Ok(());
                }
                Lowered::Done(stmts) => {
                    if self.is_i128_limbs_value(result) && self.state.i128_limbs(result).is_some() {
                        out.extend(stmts);
                        return Ok(());
                    }
                    return Err(decline(
                        OpClass::Call,
                        "an inlined call whose lowering produces no value",
                    ));
                }
            };
            if self.is_i64_pair_value(result) {
                let mut pair_prelude = prelude;
                let pair = super::super::i64_pair::BigIntExpr::from_bigint(value)
                    .materialize_and_unpack(self, &mut pair_prelude);
                out.extend(self.bind_i64_pair_result(result, pair_prelude, pair)?);
                return Ok(());
            }
            if self.is_i128_limbs_value(result) {
                let mut limbs_prelude = prelude;
                let limbs = super::super::i128_limbs::I128LimbsExpr::unpack_bigint_stmts(
                    self,
                    &mut limbs_prelude,
                    super::super::i64_pair::BigIntExpr::from_bigint(value),
                );
                out.extend(self.bind_i128_limbs_result(result, limbs_prelude, limbs)?);
                return Ok(());
            }
            if virtual_tagged {
                self.bind_tagged_expr(result, value);
                out.extend(prelude);
                return Ok(());
            }
            let repeated = self.reads_pointer_twice(result)?;
            if prelude.is_empty() && !repeated {
                return Ok(());
            }
            out.extend(prelude);
            let value = if repeated {
                let (bind, name) = self.temp(value);
                out.push(bind);
                name
            } else {
                value
            };
            self.cache_expr(result, value);
            return Ok(());
        }
        self.call_stmts_into(op, out)
    }

    fn emit_value_op_stmts_into(
        &mut self,
        op: &Op,
        result: ValueId,
        out: &mut Vec<Stmt>,
    ) -> Res<()> {
        let result_ty = self.ty_of(result)?;
        if self.has_i64_values() && self.is_i64_pair_value(result) {
            out.extend(self.emit_i64_value_op_stmts(op, result, result_ty)?);
            return Ok(());
        }
        if self.has_i128_limbs() && self.is_i128_limbs_value(result) {
            out.extend(self.emit_i128_value_op_stmts(op, result, result_ty)?);
            return Ok(());
        }
        // An inline value is spelled at its use site (`JsCx::expr_of`).
        if self.is_inline(result) {
            return Ok(());
        }
        if self.plans.soa.is_some() {
            if let Some(stmts) = self.try_scalarize_soa_view(op, result)? {
                out.extend(stmts);
                return Ok(());
            }
        }
        let expr = self.op_expr(op, result)?;
        self.record_allocation_origin(result, &expr);
        // A zero-sized value reads as `undefined` everywhere (`expr_of`), so its assignment has
        // nothing to say; a host operation (which may observe JS getters even as a member/index
        // expression) or an expression carrying an inlined side-effectful operand
        // (`!jsast::is_droppable(&expr)`) still runs.
        if self.is_zst_value(result)
            && !self.op_may_have_droppable_host_effect(op)
            && jsast::is_droppable(&expr)
        {
            return Ok(());
        }
        let Some(name) = self.name_of(result) else {
            // A value nobody reads and the plan did not name: evaluated only for its effects.
            // Host operations/calls may observe JS getters even when lowered to a member/index
            // expression, whereas pure inline-lowered `Call`/`Intrinsic` results (such as
            // `NativeVecAsSlice` -> `{$b, $o, $l}`) with `jsast::is_droppable(&expr)` have no
            // observable JS effect to retain.
            if self.op_may_have_droppable_host_effect(op) || !jsast::is_droppable(&expr) {
                out.push(jsast::expr_stmt(expr));
            }
            return Ok(());
        };
        let expr = if self.is_soa_boxed_value(result) {
            if let Some(layout) = self.soa_layout(result_ty) {
                self.soa_box_one_expr(layout, expr, out)
            } else {
                expr
            }
        } else {
            expr
        };
        out.push(jsast::assign_stmt(jsast::AssignTarget::ident(name), expr));
        Ok(())
    }

    pub(super) fn bind_scalar_result(
        &mut self,
        result: ValueId,
        mut stmts: Vec<Stmt>,
        expr: Expr,
        has_effect: bool,
    ) -> Res<Vec<Stmt>> {
        if self.is_inline(result) {
            self.cache_expr(result, expr);
            return Ok(stmts);
        }
        if let Some(name) = self.name_of(result) {
            stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(name), expr));
        } else if has_effect || !super::super::i64_pair::is_trivial(&expr) {
            stmts.push(jsast::expr_stmt(expr));
        }
        Ok(stmts)
    }

    /// The expression of a value-producing op.
    #[expect(
        clippy::too_many_lines,
        reason = "single exhaustive OpKind expression dispatch across scalar, place, cast, and carrier arms"
    )]
    pub(in crate::lower::js) fn op_expr(&mut self, op: &Op, result: ValueId) -> Res<Expr> {
        let table = self.table;
        let result_ty = self.ty_of(result)?;
        // Every zero-sized value is `undefined` (`rvalue.rs:35-37`), whatever op produced it —
        // except a call, whose effects run either way, and a view, which describes a place even
        // when the SSA builder uses its zero-sized pointee type as a placeholder.
        let zst = self.is_zst_value(result)
            && !matches!(
                op.kind,
                OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
            );
        if zst {
            // The operands are values, so reading them has no effect to preserve.
            return Ok(jsast::undefined());
        }
        if let Some(expr) = self.byte_view_op_expr(op, result)? {
            return Ok(expr);
        }
        match &op.kind {
            OpKind::Const(tree) => {
                if self.is_local_i32_u32_array(result) {
                    if let mires_object::jir::semantic::ConstTree::Aggregate(fields) = tree {
                        return Ok(jsast::new(
                            jsast::id("Int32Array"),
                            vec![jsast::num(fields.len() as f64)],
                        ));
                    }
                }
                if let Some(expr) = self.soa_const_expr(tree, result_ty)? {
                    return Ok(expr);
                }
                let expr = self.const_expr(tree, result_ty)?;
                let expr =
                    value::strip_zst_struct_fields(self.table, self.interns, result_ty, expr);
                Ok(self.normalize_uniform_enum_expr(result_ty, expr))
            }
            OpKind::Copy(v) => self.emit_copy_op(*v, result),
            OpKind::Move(v) => {
                if self.is_word32_u32(result) {
                    Ok(self.word32_of(*v)?.into_expr())
                } else {
                    self.expr_of(*v)
                }
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => self.emit_aggregate_op(result, *ty, *variant, *active_field, fields),
            OpKind::Repeat { v, count } => {
                if let Some(info) = self.flat_i64_array_info(result_ty) {
                    if *count != info.len as u64 {
                        return Err(decline(
                            OpClass::Rvalue,
                            format!(
                                "FlatI64Array repeat count mismatch: got {count}, expected {}",
                                info.len
                            ),
                        ));
                    }
                    return self.lower_flat_i64_array_repeat(info, *v);
                }
                if let Some((layout, len)) = self.soa_array_layout(result_ty) {
                    if *count != len {
                        return Err(decline(
                            OpClass::Rvalue,
                            format!("SoA array repeat count mismatch: got {count}, expected {len}"),
                        ));
                    }
                    let elem_expr = self.expr_of(*v)?;
                    return self.soa_array_repeat_expr(layout, len, elem_expr);
                }
                let element_ty = self.ty_of(*v)?;
                if self.is_local_i32_u32_array(result) {
                    let elem_expr = self.expr_of(*v)?;
                    let arr = jsast::new(jsast::id("Int32Array"), vec![jsast::num(*count as f64)]);
                    if super::super::rvalue::is_typed_array_zero_elem(
                        &elem_expr,
                        false,
                        self.table.crosses_transparent_union(element_ty),
                    ) {
                        return Ok(arr);
                    }
                    let fill_val =
                        super::super::word32::Word32Expr::coerce_from_expr(elem_expr).into_expr();
                    return Ok(jsast::method_call(arr, "fill", vec![fill_val]));
                }
                let is_constant = self.is_inline(*v)
                    && self
                        .def_of(*v)
                        .is_some_and(|def| matches!(def.kind, OpKind::Const(_)));
                let elem_expr = self.expr_of(*v)?;
                Ok(self.repeat(element_ty, elem_expr, *count, is_constant))
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => self.emit_field_op(*base, *variant, *field, result, result_ty),
            OpKind::Discriminant(base) => self.emit_discriminant_op(*base, result, result_ty),
            OpKind::CellLoad(cell) => {
                if self.is_soa_boxed_cell(*cell) {
                    let ty = self.cell_ty(*cell)?;
                    if let Some(layout) = self.soa_layout(ty) {
                        let name = self.cell_name(*cell)?.to_owned();
                        return Ok(self.soa_read_elem(layout, jsast::id(name), jsast::num(0)));
                    }
                }
                self.cell_expr(*cell)
            }
            OpKind::BorrowView {
                root,
                path,
                mutable,
            } => {
                if !*mutable {
                    if let (Root::Value(src), [mires_jir_ssa::repr::Proj::Deref]) =
                        (root, path.as_slice())
                    {
                        if self.is_by_value_opt_ref_unwrap(*src) {
                            return self.expr_of(*src);
                        }
                        if let Some(folded) =
                            self.try_fold_const_encoded_str_materialization(*src, result_ty)
                        {
                            return Ok(folded);
                        }
                    }
                }
                self.borrow_view_for(Some(result), root, path, *mutable)
            }
            OpKind::RawView {
                root,
                path,
                mutable,
            } => {
                if self.is_direct_ref_copy_cast(result) || self.is_direct_swap_bare_arg(result) {
                    match (root, path.as_slice()) {
                        (Root::Value(v), [mires_jir_ssa::repr::Proj::Deref]) => {
                            return self.expr_of(*v);
                        }
                        (Root::Value(v), []) if self.is_direct_swap_bare_arg(result) => {
                            return self.expr_of(*v);
                        }
                        (Root::Cell(cell), []) if self.is_direct_swap_bare_arg(result) => {
                            return self.cell_expr(*cell);
                        }
                        _ => {}
                    }
                }
                self.raw_view_for(Some(result), root, path, *mutable)
            }
            OpKind::SliceView { ptr: pointer, len } => {
                self.emit_slice_view_op(*pointer, *len, result, result_ty)
            }
            OpKind::Deref(pointer) => self.emit_deref_op(*pointer, result),
            OpKind::Binary { op: bin, l, r, ty } => {
                self.emit_binary_op(*bin, *l, *r, *ty, result, result_ty)
            }
            OpKind::Unary { op: un, v, ty } => {
                if *un == mires_object::jir::semantic::UnaryOp::PtrMetadata {
                    if let Some(&vec_ref) = self.utf16_chains.as_mut_slice_len_roots.get(v) {
                        return Ok(jsast::member(self.expr_of(vec_ref)?, "len"));
                    }
                    if self.is_host_utf16()
                        && self.heap().native_string_enabled()
                        && !self.is_fat_str()
                    {
                        let v_ty = self.ty_of(*v)?;
                        let is_str_or_u8_slice_ref = value::is_const_str_ptr(table, v_ty)
                            || value::pointee_of(table, v_ty).is_some_and(|pt| {
                                matches!(
                                    value::kind(table, table.peeled(pt)),
                                    Some(TypeKind::Slice(el)) if value::is_u8(table, table.peeled(*el))
                                )
                            });
                        if is_str_or_u8_slice_ref
                            && crate::analysis::host_str_region::is_elided_fresh_chars_len_meta(
                                self.func,
                                self.interns,
                                result,
                                *v,
                            )
                        {
                            return Ok(jsast::num(0));
                        }
                    }
                    if let Some(len) = self.state.loop_hoist.slice_len(*v) {
                        return Ok(len.clone());
                    }
                }
                let is_32_num = table.int_repr(*ty) == IntRepr::Number
                    && table.int_info(*ty).is_some_and(|(_, bits)| bits == 32);
                let operand = if matches!(
                    un,
                    mires_object::jir::semantic::UnaryOp::Not
                        | mires_object::jir::semantic::UnaryOp::Neg
                ) && is_32_num
                {
                    self.bit32_of(*v)?
                } else {
                    self.expr_of(*v)?
                };
                let int32_only = self.uses_i32_wrap(result);
                self.unary(*un, *ty, operand, int32_only)
            }
            OpKind::VtableEq { fat, vtable } => {
                let vtable_name = self.interns.str(*vtable).ok_or_else(|| {
                    decline(OpClass::Vtable, "VtableEq references unknown vtable symbol")
                })?;
                let fat_expr = self.expr_of(*fat)?;
                Ok(jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(fat_expr, mires_jsast::ptr::META),
                    jsast::id(vtable_name),
                ))
            }
            OpKind::Cast { kind, v, from, to } => {
                if self.heap().native_string_enabled()
                    && !self.is_fat_str()
                    && matches!(
                        kind,
                        mires_object::jir::semantic::CastKind::Transmute
                            | mires_object::jir::semantic::CastKind::PtrToPtr
                    )
                    && value::is_const_str_ptr(table, *from)
                    && !value::is_const_str_ptr(table, *to)
                    && (crate::analysis::host_str_region::find_fused_str_joins(
                        self.func,
                        self.interns,
                    )
                    .elided_sep_casts
                    .get(&result)
                    .is_some_and(|&join_item| {
                        self.abi_plan()
                            .is_none_or(|abi| abi.call_signature(join_item).is_none())
                    }) || (self.is_host_utf16()
                        && crate::analysis::host_str_region::is_elided_fresh_chars_len_cast(
                            self.func,
                            self.interns,
                            result,
                        )))
                {
                    Ok(jsast::undefined())
                } else if let Some(super::super::ptr::PtrToIntRootPlan::AlignMask {
                    source,
                    mask,
                    ..
                }) = self.ptr_to_int().roots.get(&result).copied()
                {
                    self.emit_ptr_align_mask_expr(source, mask)
                } else if let Some(super::super::ptr::PtrToIntRootPlan::OddTagOnly {
                    source,
                    signed,
                    ..
                }) = self.ptr_to_int().roots.get(&result).copied()
                {
                    self.emit_ptr_odd_tag_only_expr(source, signed)
                } else if self.is_direct_ref_copy_cast(result)
                    || self.is_direct_swap_bare_arg(result)
                {
                    self.expr_of(*v)
                } else if matches!(
                    kind,
                    mires_object::jir::semantic::CastKind::Transmute
                        | mires_object::jir::semantic::CastKind::PointerCoercion
                        | mires_object::jir::semantic::CastKind::PtrToPtr
                        | mires_object::jir::semantic::CastKind::Subtype
                ) && !crate::lower::bstr::is_str_pointer(table, *from)
                    && crate::lower::bstr::is_str_pointer(table, *to)
                {
                    if let Some(folded) =
                        self.try_fold_const_encoded_str_materialization(*v, result_ty)
                    {
                        Ok(folded)
                    } else {
                        let operand = self.expr_of(*v)?;
                        let norm = self.u32_norm(result);
                        self.cast_with_norm_val(*kind, *from, *to, operand, Some(*v), norm)
                    }
                } else if *kind == mires_object::jir::semantic::CastKind::IntToInt
                    && table.int_repr(*from) == IntRepr::Number
                    && table.int_info(*from) == Some((false, 32))
                    && table.int_repr(*to) == IntRepr::Number
                    && !value::is_char(table, *to)
                {
                    match table.int_info(*to) {
                        Some((false, 32)) if self.is_word32_u32(result) => {
                            Ok(self.word32_of(*v)?.into_expr())
                        }
                        Some((false, 32)) if self.is_smi_i31_u32(result) => self.expr_of_raw(*v),
                        Some((true, 32)) => Ok(self.word32_of(*v)?.into_expr()),
                        Some((_, bits)) if bits < 32 => {
                            let operand = self.bit32_of(*v)?;
                            let norm = self.u32_norm(result);
                            self.cast_with_norm_val(*kind, *from, *to, operand, Some(*v), norm)
                        }
                        _ => {
                            let operand = self.expr_of(*v)?;
                            let norm = self.u32_norm(result);
                            self.cast_with_norm_val(*kind, *from, *to, operand, Some(*v), norm)
                        }
                    }
                } else if matches!(
                    kind,
                    mires_object::jir::semantic::CastKind::PtrToPtr
                        | mires_object::jir::semantic::CastKind::FnPtrToPtr
                ) && !crate::lower::bstr::is_str_pointer(table, *from)
                    && !crate::lower::bstr::is_str_pointer(table, *to)
                    && value::pointee_of(table, *from)
                        .zip(value::pointee_of(table, *to))
                        .is_some_and(|(fp, tp)| {
                            self.can_elide_pod_init_slot_cast(result, *v, *from, *to, fp, tp)
                        })
                {
                    let operand = self.expr_of(*v)?;
                    let from_pointee = value::pointee_of(table, *from).expect("checked above");
                    Ok(
                        if !value::is_raw(table, *from) && value::is_raw(table, *to) {
                            self.ref_to_raw(from_pointee, operand)
                        } else {
                            operand
                        },
                    )
                } else if *kind == mires_object::jir::semantic::CastKind::PointerCoercion {
                    if let Some(direct) = self.try_emit_box_array_unsize(result, *v, *from, *to)? {
                        Ok(direct)
                    } else {
                        let operand = self.expr_of(*v)?;
                        let norm = self.u32_norm(result);
                        self.cast_with_norm_val(*kind, *from, *to, operand, Some(*v), norm)
                    }
                } else {
                    let operand = self.expr_of(*v)?;
                    let norm = self.u32_norm(result);
                    self.cast_with_norm_val(*kind, *from, *to, operand, Some(*v), norm)
                }
            }
            OpKind::Call { .. } | OpKind::Intrinsic { .. } | OpKind::Host { .. } => {
                self.call_expr(op)
            }
            OpKind::NativeMap(_) => match self.lower_native_map_op(op)? {
                Lowered::Value(prelude, value) if prelude.is_empty() => Ok(value),
                _ => Err(decline(
                    OpClass::Statement,
                    "inline NativeMap op unexpectedly required prelude statements",
                )),
            },
            OpKind::NativeRc(rc) => match self.lower_native_rc_op(op, rc)? {
                Lowered::Value(prelude, value) if prelude.is_empty() => Ok(value),
                _ => Err(decline(
                    OpClass::Statement,
                    "inline NativeRc op unexpectedly required prelude statements",
                )),
            },
            OpKind::NativeVec(nv) => match self.lower_native_vec_op(op, nv)? {
                Lowered::Value(prelude, value) if prelude.is_empty() => Ok(value),
                _ => Err(decline(
                    OpClass::Statement,
                    "inline NativeVec op unexpectedly required prelude statements",
                )),
            },
            OpKind::SoaVec(soa) => match self.lower_soa_vec_op(op, soa)? {
                Lowered::Value(prelude, value) if prelude.is_empty() => Ok(value),
                _ => Err(decline(
                    OpClass::Statement,
                    "inline SoaVec op unexpectedly required prelude statements",
                )),
            },
            // A spill register: a module-scope `let` the flat direct-call ABI writes on the way
            // out of a callee and the caller reads back (`mires_link::plan::abi_flat`).
            OpKind::SpillRead(index) => Ok(jsast::id(spill_name_of(self.spills(), index.get()))),
            OpKind::SetField { .. }
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillWrite { .. } => {
                Err(decline(OpClass::Statement, "an effect op carries a result"))
            }
        }
    }

    fn emit_copy_op(&mut self, v: ValueId, result: ValueId) -> Res<Expr> {
        if self.is_word32_u32(result) {
            return Ok(self.word32_of(v)?.into_expr());
        }
        let value = self.expr_of(v)?;
        // A carried overflow pair is a scalar (`rvalue::carried_overflow_pairs`), and nothing
        // mutates one: its copy is the same value.
        if self.carried_pairs.contains_key(&result) {
            return Ok(value);
        }
        let ty = self.ty_of(v)?;
        // A committed carrier is cloned at its own shape: the baseline field-wise clone reads a
        // structure the value no longer has.
        match self.func.values[v].carrier {
            mires_jir_ssa::repr::Carrier::FmtKernel
            | mires_jir_ssa::repr::Carrier::NativeMap
            | mires_jir_ssa::repr::Carrier::NativeRc => Ok(value),
            _ => Ok(if self.table.needs_clone(ty) {
                if self.opts.is_optimized() && self.can_elide_dead_source_copy(v, result) {
                    value
                } else {
                    let policy =
                        if self.opts.profile() == Some(mires_object::opts::Profile::ReleaseSize) {
                            value::ClonePolicy::Size
                        } else {
                            value::ClonePolicy::Speed
                        };
                    self.clone_value_for_heap(ty, value, policy)
                }
            } else {
                value
            }),
        }
    }

    /// Heap-aware structural clone that consults `HeapPlan::is_bare_arr_vec` for direct and
    /// struct-embedded global `Vec<T, Global>` values so non-bare `Vec`s never emit conservative
    /// `Array.isArray(d) ? d : { buf: d.buf, len: d.len }` IIFE checks.
    pub(in super::super) fn clone_value_for_heap(
        &self,
        ty: TypeId,
        val: Expr,
        policy: value::ClonePolicy,
    ) -> Expr {
        if self.nested_clone.native_vec {
            if let Some(cloned) = self.try_clone_vec_aware(ty, &val, policy, 0) {
                return cloned;
            }
        }
        self.clone_value_with_policy(ty, val, policy)
    }

    fn try_clone_vec_aware(
        &self,
        ty: TypeId,
        val: &Expr,
        policy: value::ClonePolicy,
        depth: u8,
    ) -> Option<Expr> {
        use mires_object::jir::types::{AllocatorIdentity, RepresentationCandidate};

        if depth >= 4 || !self.table.needs_clone(ty) {
            return None;
        }
        let peeled = self.table.peeled(ty);
        if peeled != ty {
            return None;
        }
        if self.pod_flat_layout(peeled).is_some()
            || self.flat_i64_array_info(peeled).is_some()
            || self.soa_array_layout(peeled).is_some()
            || self.struct_has_split_i64_fields(peeled)
            || self
                .flat_fields_plan()
                .is_some_and(|p| p.get(self.table, peeled).is_some())
        {
            return None;
        }
        let desc = self.table.get(peeled)?;
        if desc.candidate() == RepresentationCandidate::Vec
            && desc.allocator() == AllocatorIdentity::Global
        {
            if matches!(val, Expr::Array(_)) {
                return Some(val.clone());
            }
            return match self.direct_vec_tier(peeled) {
                crate::plan::vec_repr::VecTier::Baseline => None,
                crate::plan::vec_repr::VecTier::Native { bare: true, .. } => Some(val.clone()),
                crate::plan::vec_repr::VecTier::Native { bare: false, .. }
                | crate::plan::vec_repr::VecTier::Soa { .. } => {
                    Some(if matches!(val, Expr::Ident(_)) {
                        jsast::object_of(vec![
                            ("buf", jsast::member(val.clone(), "buf")),
                            ("len", jsast::member(val.clone(), "len")),
                        ])
                    } else {
                        jsast::call(
                            jsast::arrow(
                                vec!["$cv".to_owned()],
                                jsast::object_of(vec![
                                    ("buf", jsast::member(jsast::id("$cv"), "buf")),
                                    ("len", jsast::member(jsast::id("$cv"), "len")),
                                ]),
                            ),
                            vec![val.clone()],
                        )
                    })
                }
            };
        }
        if policy == value::ClonePolicy::Size
            || desc.candidate() != RepresentationCandidate::None
            || matches!(
                desc.boundary_kind(),
                mires_object::jir::types::BoundaryKind::StdHashMap
                    | mires_object::jir::types::BoundaryKind::StdHashSet
                    | mires_object::jir::types::BoundaryKind::HostHashMap
            )
            || self
                .plans
                .repr
                .native_map_iters
                .is_some_and(|iters| iters.contains(&peeled))
        {
            return None;
        }
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            return None;
        };
        let has_native_vec_field = fields.iter().any(|f| {
            let fp = self.table.peeled(f.ty);
            fp == f.ty && self.direct_vec_tier(fp).is_native_or_soa()
        });
        if !has_native_vec_field {
            return None;
        }
        let omit_zst = value::can_omit_zst_struct_fields(self.table, self.interns, peeled);
        let build = |src: Expr| -> Option<Expr> {
            let mut entries = Vec::with_capacity(fields.len());
            for field in fields {
                if omit_zst && self.table.is_zst(field.ty) {
                    continue;
                }
                let key = value::key_name(self.interns, field.key)?;
                if key == jsast::PROTO_KEY {
                    return None;
                }
                let read = jsast::member(src.clone(), key.clone());
                let cloned = if !self.table.needs_clone(field.ty) {
                    read
                } else {
                    let fp = self.table.peeled(field.ty);
                    match (fp == field.ty).then(|| self.direct_vec_tier(fp)) {
                        Some(crate::plan::vec_repr::VecTier::Native { bare: true, .. }) => read,
                        Some(
                            crate::plan::vec_repr::VecTier::Native { bare: false, .. }
                            | crate::plan::vec_repr::VecTier::Soa { .. },
                        ) => jsast::object_of(vec![
                            ("buf", jsast::member(read.clone(), "buf")),
                            ("len", jsast::member(read, "len")),
                        ]),
                        Some(crate::plan::vec_repr::VecTier::Baseline) | None => {
                            if let Some(inner) =
                                self.try_clone_vec_aware(field.ty, &read, policy, depth + 1)
                            {
                                inner
                            } else {
                                self.clone_value_with_policy(field.ty, read, policy)
                            }
                        }
                    }
                };
                entries.push((key, cloned));
            }
            Some(jsast::object(entries))
        };
        if matches!(val, Expr::Ident(_)) {
            build(val.clone())
        } else {
            let body = build(jsast::id("$cs"))?;
            Some(jsast::call(
                jsast::arrow(vec!["$cs".to_owned()], body),
                vec![val.clone()],
            ))
        }
    }

    /// Returns `true` when `result = OpKind::Copy(v)` is provably a dead/last-use ownership
    /// transfer of a uniquely owned parameter, local, or `CellLoad` (`Payload`, `Issue`,
    /// `NodeKind`, `Vec`, aggregates) with zero surviving borrows/aliases, zero subsequent reads
    /// on any reachable path before clean rebind, and at most one execution per definition.
    fn can_elide_dead_source_copy(&mut self, v: ValueId, result: ValueId) -> bool {
        use mires_jir_ssa::repr::{Carrier, RBlockId};
        use mires_object::jir::types::PinnedBoundary;

        let v_def = self.func.values[v];
        let res_def = self.func.values[result];
        if v_def.carrier != Carrier::Baseline
            || res_def.carrier != Carrier::Baseline
            || v_def.ty != res_def.ty
            || self.state.special_value(v).is_some()
            || self.state.special_value(result).is_some()
        {
            return false;
        }
        let ty = v_def.ty;
        let Some(desc) = self.table.get(ty) else {
            return false;
        };
        if !desc.layout.is_sized()
            || desc.js.crosses_transparent_union
            || desc.boundary() != PinnedBoundary::None
            || crate::opt::copy_elide::is_ptr_or_ref(self.table, ty)
        {
            return false;
        }

        // Locate `(copy_bb, copy_idx)` of `result = OpKind::Copy(v)`.
        let mut copy_loc: Option<(RBlockId, usize)> = None;
        let mut cell_load_loc: Option<(mires_jir_ssa::repr::CellId, RBlockId, usize)> = None;
        for (bb, block) in self.func.blocks.iter_enumerated() {
            for (oi, op) in block.plain_ops.iter().enumerate() {
                if op.result == Some(result) && matches!(op.kind, OpKind::Copy(s) if s == v) {
                    copy_loc = Some((bb, oi));
                }
                if op.result == Some(v) {
                    if let OpKind::CellLoad(cell) = op.kind {
                        cell_load_loc = Some((cell, bb, oi));
                    }
                }
            }
        }
        let Some((copy_bb, copy_idx)) = copy_loc else {
            return false;
        };

        let mut fresh_cache = crate::opt::copy_elide::FreshOwnedTypeCache::default();
        if let Some((cell, load_bb, load_idx)) = cell_load_loc {
            return self.can_elide_dead_cell_load_copy(
                v,
                cell,
                ty,
                (load_bb, load_idx),
                (copy_bb, copy_idx),
                &mut fresh_cache,
            );
        }

        let Some(origin_bb) =
            self.fresh_owned_source_origin(v, &mut fresh_cache, 0, &mut Vec::new())
        else {
            return false;
        };

        let n_blocks = self.func.blocks.len();
        let preds = self.cfg_preds();
        let mut reachable_after = vec![false; n_blocks];
        let mut work: Vec<RBlockId> = Vec::new();
        for succ in self.func.blocks[copy_bb].term.successors() {
            if succ != origin_bb
                && (succ.0 as usize) < n_blocks
                && !reachable_after[succ.0 as usize]
            {
                reachable_after[succ.0 as usize] = true;
                work.push(succ);
            }
        }
        while let Some(cur) = work.pop() {
            for succ in self.func.blocks[cur].term.successors() {
                if succ != origin_bb
                    && (succ.0 as usize) < n_blocks
                    && !reachable_after[succ.0 as usize]
                {
                    reachable_after[succ.0 as usize] = true;
                    work.push(succ);
                }
            }
        }
        // `copy_bb` must execute at most once per definition of `v` at `origin_bb`.
        if reachable_after[copy_bb.0 as usize] {
            return false;
        }

        let mut can_reach_copy = vec![false; n_blocks];
        if copy_bb != origin_bb {
            let mut back_work: Vec<RBlockId> = Vec::new();
            for &pred in &preds[copy_bb.0 as usize] {
                if !can_reach_copy[pred.0 as usize] {
                    can_reach_copy[pred.0 as usize] = true;
                    if pred != origin_bb {
                        back_work.push(pred);
                    }
                }
            }
            while let Some(cur) = back_work.pop() {
                for &pred in &preds[cur.0 as usize] {
                    if !can_reach_copy[pred.0 as usize] {
                        can_reach_copy[pred.0 as usize] = true;
                        if pred != origin_bb {
                            back_work.push(pred);
                        }
                    }
                }
            }
        }

        let mut borrow_seeds: Vec<ValueId> = Vec::new();
        // Audit every use of `v` across blocks that can execute on a dynamic path through `copy_bb`.
        for (bb, block) in self.func.blocks.iter_enumerated() {
            let b_idx = bb.0 as usize;
            let in_copy_bb = bb == copy_bb;
            let after_copy = reachable_after[b_idx];
            let before_copy = can_reach_copy[b_idx];
            if !in_copy_bb && !after_copy && !before_copy {
                continue;
            }
            for (oi, op) in block.plain_ops.iter().enumerate() {
                if in_copy_bb && oi == copy_idx {
                    continue;
                }
                let mut uses_v = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        uses_v = true;
                    }
                });
                if !uses_v {
                    continue;
                }
                if Self::is_noop_val_drop(op, v) {
                    continue;
                }
                if after_copy || (in_copy_bb && oi > copy_idx) {
                    return false;
                }
                if self.is_pure_scalar_val_obs(op, v) {
                    continue;
                }
                if let OpKind::SetField { base, v: rhs, .. } = &op.kind {
                    if *base == v && *rhs != v {
                        let rhs_ty = self.func.values[*rhs].ty;
                        let rhs_safe = !self.table.needs_clone(rhs_ty)
                            || (self.non_scalar_use_count(*rhs) == 1
                                && self
                                    .fresh_owned_source_origin(
                                        *rhs,
                                        &mut fresh_cache,
                                        0,
                                        &mut Vec::new(),
                                    )
                                    .is_some_and(|rhs_origin| {
                                        rhs_origin == bb
                                            || !self.can_reach_without(bb, bb, rhs_origin)
                                    }));
                        if rhs_safe {
                            continue;
                        }
                    }
                }
                if let OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } = &op.kind
                {
                    if *r == v
                        && !path
                            .iter()
                            .any(|p| matches!(p, mires_jir_ssa::repr::Proj::Index(i) if *i == v))
                    {
                        if let Some(bres) = op.result {
                            borrow_seeds.push(bres);
                            continue;
                        }
                    }
                }
                return false;
            }
            if let Some(inv_op) = block.invoke_op() {
                let mut uses_v = false;
                inv_op.kind.for_each_use(|u| {
                    if u == v {
                        uses_v = true;
                    }
                });
                if uses_v {
                    return false;
                }
            }
            let mut term_uses_v = false;
            block.term.for_each_use(|u| {
                if u == v {
                    term_uses_v = true;
                }
            });
            if term_uses_v {
                return false;
            }
        }
        if !borrow_seeds.is_empty() {
            let after_limit: Vec<Option<usize>> = reachable_after
                .iter()
                .map(|&a| a.then_some(usize::MAX))
                .collect();
            let allow_needs_drop_calls = desc.layout.needs_drop();
            if !self.aliases_die_before_copy(
                &borrow_seeds,
                copy_bb,
                copy_idx,
                &after_limit,
                &can_reach_copy,
                allow_needs_drop_calls,
            ) {
                return false;
            }
        }
        true
    }

    fn cfg_preds(&self) -> Vec<Vec<mires_jir_ssa::repr::RBlockId>> {
        let n_blocks = self.func.blocks.len();
        let mut preds: Vec<Vec<mires_jir_ssa::repr::RBlockId>> = vec![Vec::new(); n_blocks];
        for (bb, block) in self.func.blocks.iter_enumerated() {
            for succ in block.term.successors() {
                if (succ.0 as usize) < n_blocks {
                    preds[succ.0 as usize].push(bb);
                }
            }
        }
        preds
    }

    fn is_noop_val_drop(op: &Op, v: ValueId) -> bool {
        matches!(
            &op.kind,
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: mires_object::jir::semantic::DropGlue::None,
            } if *r == v && path.is_empty()
        )
    }

    fn is_pure_scalar_val_obs(&self, op: &Op, v: ValueId) -> bool {
        match &op.kind {
            OpKind::Discriminant(base) => *base == v,
            OpKind::Field { base, .. } => {
                *base == v
                    && op
                        .result
                        .is_some_and(|r| !self.table.needs_clone(self.func.values[r].ty))
            }
            _ => Self::is_noop_val_drop(op, v),
        }
    }

    /// Counts non-scalar, non-noop-drop uses of `val` across the whole function.
    fn non_scalar_use_count(&self, val: ValueId) -> usize {
        let mut count = 0usize;
        for block in &self.func.blocks {
            for op in &block.plain_ops {
                let mut uses = false;
                op.kind.for_each_use(|u| {
                    if u == val {
                        uses = true;
                    }
                });
                if uses && !self.is_pure_scalar_val_obs(op, val) {
                    count += 1;
                }
            }
            if let Some(inv_op) = block.invoke_op() {
                let mut uses = false;
                inv_op.kind.for_each_use(|u| {
                    if u == val {
                        uses = true;
                    }
                });
                if uses {
                    count += 1;
                }
            }
            let mut term_uses = false;
            block.term.for_each_use(|u| {
                if u == val {
                    term_uses = true;
                }
            });
            if term_uses {
                count += 1;
            }
        }
        count
    }

    /// Returns `true` iff `target` is reachable from `from`'s successors without entering `stop`.
    fn can_reach_without(
        &self,
        from: mires_jir_ssa::repr::RBlockId,
        target: mires_jir_ssa::repr::RBlockId,
        stop: mires_jir_ssa::repr::RBlockId,
    ) -> bool {
        let n_blocks = self.func.blocks.len();
        let mut seen = vec![false; n_blocks];
        let mut work: Vec<mires_jir_ssa::repr::RBlockId> = Vec::new();
        for succ in self.func.blocks[from].term.successors() {
            let si = succ.0 as usize;
            if succ != stop && si < n_blocks && !seen[si] {
                if succ == target {
                    return true;
                }
                seen[si] = true;
                work.push(succ);
            }
        }
        while let Some(cur) = work.pop() {
            for succ in self.func.blocks[cur].term.successors() {
                let si = succ.0 as usize;
                if succ != stop && si < n_blocks && !seen[si] {
                    if succ == target {
                        return true;
                    }
                    seen[si] = true;
                    work.push(succ);
                }
            }
        }
        false
    }

    /// Returns `Some(origin_bb)` when `v` is provably a freshly owned baseline value originating
    /// in `origin_bb` (move-only `needs_drop` entry parameter, `Copy`, `Call`/`Invoke` returning a
    /// fresh owned/container type, `read_via_copy`/`volatile_load`, moved `Vec::into_iter()`
    /// element `Deref`, disjoint `Aggregate` of fresh fields, `Repeat` of non-clone,
    /// `Move`/`Transmute` of single-use fresh, disjoint `Field` of fresh aggregate, or merge block
    /// param whose every incoming edge passes a single-use fresh value recreated before re-entry).
    /// Fails closed (`None`) on cycles, depth overflow, or unverified sources.
    fn fresh_owned_source_origin(
        &self,
        v: ValueId,
        fresh_cache: &mut crate::opt::copy_elide::FreshOwnedTypeCache,
        depth: u8,
        visiting: &mut Vec<ValueId>,
    ) -> Option<mires_jir_ssa::repr::RBlockId> {
        use mires_jir_ssa::repr::{Carrier, RBlockId, RCallee, RTerm};
        use mires_object::jir::semantic::{CallSemantic, CastKind};
        use mires_object::jir::types::PinnedBoundary;

        if depth >= 8 || visiting.contains(&v) {
            return None;
        }
        let v_def = self.func.values.get(v)?;
        if v_def.carrier != Carrier::Baseline || self.state.special_value(v).is_some() {
            return None;
        }
        let ty = v_def.ty;
        let desc = self.table.get(ty)?;
        if !desc.layout.is_sized()
            || desc.js.crosses_transparent_union
            || desc.boundary() != PinnedBoundary::None
            || crate::opt::copy_elide::is_ptr_or_ref(self.table, ty)
        {
            return None;
        }

        // Entry parameter: strictly require a move-only (`needs_drop`) uniquely owned type and no
        // CFG back-edge to `ENTRY`.
        if self.func.blocks[RBlockId(0)].params.contains(&v) {
            if !desc.layout.needs_drop()
                || !fresh_cache.is_fresh_owned_or_container_ty(self.table, ty)
            {
                return None;
            }
            let entry_has_pred = self
                .func
                .blocks
                .iter()
                .any(|b| b.term.successors().contains(&RBlockId(0)));
            return (!entry_has_pred).then_some(RBlockId(0));
        }

        visiting.push(v);
        let result = (|| {
            for (bb, block) in self.func.blocks.iter_enumerated() {
                if bb.0 != 0 {
                    if let Some(pos) = block.params.iter().position(|&p| p == v) {
                        // Merge block parameter (including loop-body merges): every incoming edge
                        // `pred_bb -> bb` must pass a single-use fresh value whose `arg_origin`
                        // separates `bb` from `pred_bb`, so re-entering `bb` always re-executes a
                        // fresh definition on whichever edge is taken.
                        let mut incoming = 0usize;
                        for (pred_bb, pred_blk) in self.func.blocks.iter_enumerated() {
                            for (target, args) in pred_blk.term.edges() {
                                if target != bb {
                                    continue;
                                }
                                incoming += 1;
                                if pred_bb == bb {
                                    return None;
                                }
                                let &arg = args.get(pos)?;
                                if arg == v || self.non_scalar_use_count(arg) != 1 {
                                    return None;
                                }
                                let arg_origin = self.fresh_owned_source_origin(
                                    arg,
                                    fresh_cache,
                                    depth + 1,
                                    visiting,
                                )?;
                                if arg_origin == bb
                                    || self.can_reach_without(bb, pred_bb, arg_origin)
                                {
                                    return None;
                                }
                            }
                        }
                        return (incoming > 0).then_some(bb);
                    }
                }
                for op in &block.plain_ops {
                    if op.result != Some(v) {
                        continue;
                    }
                    return match &op.kind {
                        OpKind::Copy(_) => Some(bb),
                        OpKind::Move(inner)
                        | OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: inner,
                            ..
                        } => {
                            if self.non_scalar_use_count(*inner) != 1 {
                                return None;
                            }
                            self.fresh_owned_source_origin(*inner, fresh_cache, depth + 1, visiting)
                        }
                        OpKind::Field {
                            base,
                            variant,
                            field,
                        } => {
                            let base_ty = self.func.values[*base].ty;
                            if !crate::opt::copy_elide::is_disjoint_field_aggregate_ty(
                                self.table, base_ty,
                            ) || !self.base_has_disjoint_field_use(*base, *variant, *field, v)
                            {
                                return None;
                            }
                            self.fresh_owned_source_origin(*base, fresh_cache, depth + 1, visiting)
                        }
                        OpKind::Aggregate {
                            active_field: None,
                            fields,
                            ..
                        } => {
                            if !crate::opt::copy_elide::is_disjoint_field_aggregate_ty(
                                self.table, ty,
                            ) {
                                return None;
                            }
                            for &f in fields {
                                let fty = self.func.values[f].ty;
                                if !self.table.needs_clone(fty) || self.table.is_zst(fty) {
                                    continue;
                                }
                                if self.non_scalar_use_count(f) != 1 {
                                    return None;
                                }
                                let f_origin = self.fresh_owned_source_origin(
                                    f,
                                    fresh_cache,
                                    depth + 1,
                                    visiting,
                                )?;
                                if f_origin != bb && self.can_reach_without(bb, bb, f_origin) {
                                    return None;
                                }
                            }
                            Some(bb)
                        }
                        OpKind::Repeat { v: elem, .. } => {
                            let ety = self.func.values[*elem].ty;
                            (!self.table.needs_clone(ety) || self.table.is_zst(ety)).then_some(bb)
                        }
                        OpKind::Call {
                            callee:
                                RCallee::Direct { .. }
                                | RCallee::Indirect { .. }
                                | RCallee::Virtual { .. },
                            semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
                            ..
                        } => fresh_cache
                            .is_fresh_owned_or_container_ty(self.table, ty)
                            .then_some(bb),
                        OpKind::Intrinsic { name, .. } => matches!(
                            self.interns.str(*name),
                            Some(
                                "read"
                                    | "read_via_copy"
                                    | "volatile_load"
                                    | "unaligned_volatile_load"
                            )
                        )
                        .then_some(bb),
                        OpKind::Deref(elem_ptr) => {
                            self.vec_into_iter_moved_elem_origin(v, *elem_ptr, ty, bb)
                        }
                        _ => None,
                    };
                }
                if let RTerm::Invoke { op, normal, unwind } = &block.term {
                    if op.result == Some(v) {
                        let ok = normal.block != bb
                            && normal.block != unwind.block
                            && matches!(
                                &op.kind,
                                OpKind::Call {
                                    callee: RCallee::Direct { .. }
                                        | RCallee::Indirect { .. }
                                        | RCallee::Virtual { .. },
                                    semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
                                    ..
                                }
                            )
                            && fresh_cache.is_fresh_owned_or_container_ty(self.table, ty);
                        return ok.then_some(normal.block);
                    }
                }
            }
            None
        })();
        visiting.pop();
        result
    }

    /// Structural match for `alloc::vec::into_iter::IntoIter<T, Global>` yielding `elem_ty`
    /// (requires `needs_drop()` and exact fields `buf`, `cap`, `pos`, `end`, so `slice::Iter` and
    /// unrelated iterators never match). Returns `Some((buf_field, pos_field, end_field))`.
    fn vec_into_iter_fields(&self, iter_ty: TypeId, elem_ty: TypeId) -> Option<(u32, u32, u32)> {
        let peeled = self.table.peeled(iter_ty);
        let desc = self.table.get(peeled)?;
        if !desc.layout.needs_drop() {
            return None;
        }
        let TypeKind::Adt {
            args,
            kind: AdtKind::Struct { name, fields, .. },
            ..
        } = &desc.kind
        else {
            return None;
        };
        if self.interns.str(*name) != Some("IntoIter") {
            return None;
        }
        if args.first().copied().map(|a| self.table.peeled(a)) != Some(self.table.peeled(elem_ty)) {
            return None;
        }
        let mut buf_f = None;
        let mut pos_f = None;
        let mut end_f = None;
        let mut has_cap = false;
        for (idx, field) in fields.iter().enumerate() {
            let mires_object::jir::types::FieldKey::Name(sym) = field.key else {
                continue;
            };
            match self.interns.str(sym) {
                Some("buf") => buf_f = Some(idx as u32),
                Some("pos") => pos_f = Some(idx as u32),
                Some("end") => end_f = Some(idx as u32),
                Some("cap") => has_cap = true,
                _ => {}
            }
        }
        has_cap.then_some((buf_f?, pos_f?, end_f?))
    }

    /// Fail-closed verifier for `v = OpKind::Deref(elem_ptr)` loading a moved-out element from a
    /// uniquely owned `Vec::into_iter()` buffer slot whose cursor strictly advances (`+ 1` per
    /// iteration, bounded by `end`) so each element slot is read at most once.
    #[expect(
        clippy::too_many_lines,
        reason = "audits IntoIter ownership, non-escape of iterator and buffer, and strict monotonic +1 cursor progression"
    )]
    fn vec_into_iter_moved_elem_origin(
        &self,
        deref_val: ValueId,
        elem_ptr: ValueId,
        elem_ty: TypeId,
        deref_bb: mires_jir_ssa::repr::RBlockId,
    ) -> Option<mires_jir_ssa::repr::RBlockId> {
        use mires_jir_ssa::repr::{Proj, RBlockId, RCallee, RTerm};
        use mires_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue};

        let find_op = |val: ValueId| -> Option<(RBlockId, usize, &Op)> {
            for (bb, block) in self.func.blocks.iter_enumerated() {
                for (oi, op) in block.plain_ops.iter().enumerate() {
                    if op.result == Some(val) {
                        return Some((bb, oi, op));
                    }
                }
            }
            None
        };

        let peel_ptr = |mut cur: ValueId| -> ValueId {
            for _ in 0..8 {
                let Some((_, _, op)) = find_op(cur) else {
                    break;
                };
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => cur = *s,
                    OpKind::Cast {
                        kind:
                            CastKind::PtrToPtr
                            | CastKind::PointerCoercion
                            | CastKind::Subtype
                            | CastKind::Transmute,
                        v: s,
                        ..
                    } => cur = *s,
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } if self
                        .table
                        .transparent_field(self.func.values[*base].ty)
                        .is_some_and(|tf| tf.field.0 == *field) =>
                    {
                        cur = *base;
                    }
                    _ => break,
                }
            }
            cur
        };

        let peel_int = |mut cur: ValueId| -> ValueId {
            for _ in 0..6 {
                let Some((_, _, op)) = find_op(cur) else {
                    break;
                };
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => cur = *s,
                    _ => break,
                }
            }
            cur
        };

        let is_const_pos = |val: ValueId, want: u128| -> bool {
            let p = peel_int(val);
            matches!(
                find_op(p).map(|(_, _, op)| &op.kind),
                Some(OpKind::Const(ConstTree::Scalar { bits, .. })) if *bits == want
            )
        };

        let is_add_const_ge_1 = |val: ValueId, base_idx: ValueId| -> bool {
            let p = peel_int(val);
            let add_pair = match find_op(p).map(|(_, _, op)| &op.kind) {
                Some(OpKind::Binary {
                    op: BinaryOp::Add | BinaryOp::AddUnchecked,
                    l,
                    r,
                    ..
                }) => Some((*l, *r)),
                Some(OpKind::Field {
                    base,
                    variant: None,
                    field: 0,
                }) => match find_op(peel_int(*base)).map(|(_, _, op)| &op.kind) {
                    Some(OpKind::Binary {
                        op: BinaryOp::AddWithOverflow,
                        l,
                        r,
                        ..
                    }) => Some((*l, *r)),
                    _ => None,
                },
                _ => None,
            };
            let Some((l, r)) = add_pair else {
                return false;
            };
            let (lp, rp) = (peel_int(l), peel_int(r));
            let const_ge_1 = |c: ValueId| -> bool {
                matches!(
                    find_op(c).map(|(_, _, op)| &op.kind),
                    Some(OpKind::Const(ConstTree::Scalar { bits, .. })) if *bits >= 1
                )
            };
            (lp == base_idx && const_ge_1(rp)) || (rp == base_idx && const_ge_1(lp))
        };

        let ptr_p = peel_ptr(elem_ptr);
        let (_, _, offset_op) = find_op(ptr_p)?;
        let (raw_buf, raw_idx) = match &offset_op.kind {
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } => (*l, *r),
            OpKind::Intrinsic { name, args, .. }
                if matches!(self.interns.str(*name), Some("offset" | "arith_offset"))
                    && args.len() == 2 =>
            {
                (args[0], args[1])
            }
            OpKind::RawView {
                root: Root::Value(b),
                path,
                ..
            }
            | OpKind::BorrowView {
                root: Root::Value(b),
                path,
                ..
            } if matches!(path.as_slice(), [Proj::Index(_)]) => {
                let Proj::Index(i) = path[0] else {
                    return None;
                };
                (*b, i)
            }
            _ => return None,
        };

        let buf_src = peel_ptr(raw_buf);
        let idx_val = peel_int(raw_idx);

        // Verify `buf_src` derives exclusively from an owned `IntoIter<T, Global>` cell or value
        // that never escapes and whose buffer is only dereferenced at this single site.
        enum IterSource {
            Cell {
                cell: mires_jir_ssa::repr::CellId,
                buf_f: u32,
                pos_f: u32,
                end_f: u32,
            },
            Val {
                iter_val: ValueId,
                buf_f: u32,
            },
        }

        let iter_source = match find_op(buf_src).map(|(_, _, op)| &op.kind)? {
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                let base_ty = self.func.values[*base].ty;
                let (buf_f, pos_f, end_f) = self.vec_into_iter_fields(base_ty, elem_ty)?;
                if *field != buf_f {
                    return None;
                }
                if let Some((_, _, load_op)) = find_op(*base) {
                    if let OpKind::CellLoad(cell) = load_op.kind {
                        IterSource::Cell {
                            cell,
                            buf_f,
                            pos_f,
                            end_f,
                        }
                    } else {
                        IterSource::Val {
                            iter_val: *base,
                            buf_f,
                        }
                    }
                } else {
                    IterSource::Val {
                        iter_val: *base,
                        buf_f,
                    }
                }
            }
            OpKind::Deref(buf_ptr) => {
                let bp = peel_ptr(*buf_ptr);
                let (_, _, bv_op) = find_op(bp)?;
                let (Root::Cell(cell), path) = (match &bv_op.kind {
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                        (root, path)
                    }
                    _ => return None,
                }) else {
                    return None;
                };
                let cell_ty = self.func.cells.get(*cell)?.ty;
                let (buf_f, pos_f, end_f) = self.vec_into_iter_fields(cell_ty, elem_ty)?;
                if !matches!(path.first(), Some(Proj::Field { field, .. }) if *field == buf_f) {
                    return None;
                }
                IterSource::Cell {
                    cell: *cell,
                    buf_f,
                    pos_f,
                    end_f,
                }
            }
            _ => return None,
        };

        let is_owned_iter_init = |val: ValueId| -> bool {
            let vty = self.func.values[val].ty;
            if self.vec_into_iter_fields(vty, elem_ty).is_none() {
                return false;
            }
            if self.func.blocks[RBlockId(0)].params.contains(&val) {
                return !self
                    .func
                    .blocks
                    .iter()
                    .any(|b| b.term.successors().contains(&RBlockId(0)));
            }
            for block in &self.func.blocks {
                for op in &block.plain_ops {
                    if op.result != Some(val) {
                        continue;
                    }
                    return matches!(
                        &op.kind,
                        OpKind::Call {
                            callee: RCallee::Direct { .. }
                                | RCallee::Indirect { .. }
                                | RCallee::Virtual { .. },
                            semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
                            ..
                        }
                    );
                }
                if let RTerm::Invoke { op, normal, unwind } = &block.term {
                    if op.result == Some(val) {
                        return normal.block != unwind.block
                            && matches!(
                                &op.kind,
                                OpKind::Call {
                                    callee: RCallee::Direct { .. }
                                        | RCallee::Indirect { .. }
                                        | RCallee::Virtual { .. },
                                    semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
                                    ..
                                }
                            );
                    }
                }
            }
            false
        };

        // Track every SSA value derived from `buf` to verify it is only dereferenced at `deref_val`.
        let mut buf_seeds: std::collections::BTreeSet<ValueId> = std::collections::BTreeSet::new();
        buf_seeds.insert(buf_src);
        let mut pos_read_vals: std::collections::BTreeSet<ValueId> =
            std::collections::BTreeSet::new();
        let mut pos_write_sites: Vec<(RBlockId, ValueId)> = Vec::new();
        let mut end_vals: std::collections::BTreeSet<ValueId> = std::collections::BTreeSet::new();

        match iter_source {
            IterSource::Cell {
                cell,
                buf_f,
                pos_f,
                end_f,
            } => {
                let mut store_count = 0usize;
                for (bb, block) in self.func.blocks.iter_enumerated() {
                    for op in &block.plain_ops {
                        match &op.kind {
                            OpKind::CellAlloc(c) if *c == cell => {}
                            OpKind::Drop {
                                root: Root::Cell(c),
                                ..
                            } if *c == cell => {}
                            OpKind::CellStore { cell: c, v: init } if *c == cell => {
                                store_count += 1;
                                if store_count > 1
                                    || !is_owned_iter_init(*init)
                                    || self.non_scalar_use_count(*init) != 1
                                {
                                    return None;
                                }
                            }
                            OpKind::CellLoad(c) if *c == cell => {
                                let loaded = op.result?;
                                // Every use of `loaded` must be a direct field read or no-op drop.
                                for ub in &self.func.blocks {
                                    for uop in &ub.plain_ops {
                                        let mut uses = false;
                                        uop.kind.for_each_use(|u| {
                                            if u == loaded {
                                                uses = true;
                                            }
                                        });
                                        if !uses || Self::is_noop_val_drop(uop, loaded) {
                                            continue;
                                        }
                                        let OpKind::Field {
                                            base,
                                            variant: None,
                                            field,
                                        } = uop.kind
                                        else {
                                            return None;
                                        };
                                        if base != loaded {
                                            return None;
                                        }
                                        if let Some(fres) = uop.result {
                                            if field == buf_f {
                                                buf_seeds.insert(fres);
                                            } else if field == pos_f {
                                                pos_read_vals.insert(fres);
                                            } else if field == end_f {
                                                end_vals.insert(fres);
                                            }
                                        }
                                    }
                                    if ub.invoke_op().is_some_and(|io| {
                                        let mut u = false;
                                        io.kind.for_each_use(|x| u |= x == loaded);
                                        u
                                    }) {
                                        return None;
                                    }
                                    let mut tu = false;
                                    ub.term.for_each_use(|x| tu |= x == loaded);
                                    if tu {
                                        return None;
                                    }
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Cell(c),
                                path,
                                mutable,
                            }
                            | OpKind::RawView {
                                root: Root::Cell(c),
                                path,
                                mutable,
                            } if *c == cell => {
                                let bv_res = op.result?;
                                let Some(Proj::Field { field, .. }) = path.first() else {
                                    return None;
                                };
                                for (ubb, ub) in self.func.blocks.iter_enumerated() {
                                    for uop in &ub.plain_ops {
                                        let mut uses = false;
                                        uop.kind.for_each_use(|u| {
                                            if u == bv_res {
                                                uses = true;
                                            }
                                        });
                                        if !uses || Self::is_noop_val_drop(uop, bv_res) {
                                            continue;
                                        }
                                        match &uop.kind {
                                            OpKind::Deref(p) if *p == bv_res => {
                                                if let Some(dres) = uop.result {
                                                    if *field == buf_f {
                                                        buf_seeds.insert(dres);
                                                    } else if *field == pos_f {
                                                        pos_read_vals.insert(dres);
                                                    } else if *field == end_f {
                                                        end_vals.insert(dres);
                                                    }
                                                }
                                            }
                                            OpKind::StoreThrough { ptr, v: rhs }
                                                if *ptr == bv_res
                                                    && *rhs != bv_res
                                                    && *mutable
                                                    && *field == pos_f
                                                    && path.len() == 1 =>
                                            {
                                                pos_write_sites.push((ubb, *rhs));
                                            }
                                            _ => return None,
                                        }
                                    }
                                    if ub.invoke_op().is_some_and(|io| {
                                        let mut u = false;
                                        io.kind.for_each_use(|x| u |= x == bv_res);
                                        u
                                    }) {
                                        return None;
                                    }
                                    let mut tu = false;
                                    ub.term.for_each_use(|x| tu |= x == bv_res);
                                    if tu {
                                        return None;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Some(inv_op) = block.invoke_op() {
                        if matches!(
                            &inv_op.kind,
                            OpKind::Drop {
                                root: Root::Cell(c),
                                ..
                            } if *c == cell
                        ) {
                            // Dropping remaining unyielded elements on unwind/exit is safe.
                        } else if matches!(
                            &inv_op.kind,
                            OpKind::BorrowView { root: Root::Cell(c), .. }
                                | OpKind::RawView { root: Root::Cell(c), .. }
                                | OpKind::CellLoad(c)
                                | OpKind::CellStore { cell: c, .. }
                                if *c == cell
                        ) {
                            return None;
                        }
                    }
                    let _ = bb;
                }
                if store_count != 1 {
                    return None;
                }
            }
            IterSource::Val { iter_val, buf_f } => {
                if !is_owned_iter_init(iter_val) {
                    return None;
                }
                for block in &self.func.blocks {
                    for op in &block.plain_ops {
                        let mut uses = false;
                        op.kind.for_each_use(|u| {
                            if u == iter_val {
                                uses = true;
                            }
                        });
                        if !uses {
                            continue;
                        }
                        if matches!(
                            &op.kind,
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                ..
                            } if *r == iter_val && path.is_empty()
                        ) {
                            continue;
                        }
                        let OpKind::Field {
                            base,
                            variant: None,
                            field,
                        } = op.kind
                        else {
                            return None;
                        };
                        if base != iter_val {
                            return None;
                        }
                        if field == buf_f {
                            if let Some(fres) = op.result {
                                buf_seeds.insert(fres);
                            }
                        }
                    }
                    if let Some(inv_op) = block.invoke_op() {
                        let mut uses = false;
                        inv_op.kind.for_each_use(|u| {
                            if u == iter_val {
                                uses = true;
                            }
                        });
                        if uses
                            && !matches!(
                                &inv_op.kind,
                                OpKind::Drop {
                                    root: Root::Value(r),
                                    path,
                                    ..
                                } if *r == iter_val && path.is_empty()
                            )
                        {
                            return None;
                        }
                    }
                    let mut tu = false;
                    block.term.for_each_use(|u| tu |= u == iter_val);
                    if tu {
                        return None;
                    }
                }
            }
        }

        // Verify `buf_seeds` (and all derived pointers/casts/offsets) never escape and are ONLY
        // dereferenced by `deref_val`.
        let mut seen_buf: std::collections::BTreeSet<ValueId> = buf_seeds.clone();
        let mut queue: std::collections::VecDeque<ValueId> = buf_seeds.into_iter().collect();
        let mut deref_count = 0usize;
        while let Some(cur) = queue.pop_front() {
            for block in &self.func.blocks {
                for op in &block.plain_ops {
                    let mut uses = false;
                    op.kind.for_each_use(|u| {
                        if u == cur {
                            uses = true;
                        }
                    });
                    if !uses || Self::is_noop_val_drop(op, cur) {
                        continue;
                    }
                    match &op.kind {
                        OpKind::Deref(p) if *p == cur && op.result == Some(deref_val) => {
                            deref_count += 1;
                        }
                        OpKind::Copy(x) | OpKind::Move(x) if *x == cur => {
                            let r = op.result?;
                            if seen_buf.insert(r) {
                                queue.push_back(r);
                            }
                        }
                        OpKind::Field {
                            base,
                            variant: None,
                            field,
                        } if *base == cur
                            && self
                                .table
                                .transparent_field(self.func.values[*base].ty)
                                .is_some_and(|tf| tf.field.0 == *field) =>
                        {
                            let r = op.result?;
                            if seen_buf.insert(r) {
                                queue.push_back(r);
                            }
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr
                                | CastKind::PointerCoercion
                                | CastKind::Subtype
                                | CastKind::Transmute,
                            v: x,
                            ..
                        } if *x == cur => {
                            let r = op.result?;
                            if seen_buf.insert(r) {
                                queue.push_back(r);
                            }
                        }
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l,
                            r,
                            ..
                        } if *l == cur && *r != cur => {
                            let res = op.result?;
                            if seen_buf.insert(res) {
                                queue.push_back(res);
                            }
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if matches!(
                                self.interns.str(*name),
                                Some("offset" | "arith_offset")
                            ) && args.len() == 2
                                && args[0] == cur
                                && args[1] != cur =>
                        {
                            let res = op.result?;
                            if seen_buf.insert(res) {
                                queue.push_back(res);
                            }
                        }
                        OpKind::RawView {
                            root: Root::Value(b),
                            path,
                            ..
                        }
                        | OpKind::BorrowView {
                            root: Root::Value(b),
                            path,
                            ..
                        } if *b == cur
                            && !path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(i) if *i == cur)) =>
                        {
                            let res = op.result?;
                            if seen_buf.insert(res) {
                                queue.push_back(res);
                            }
                        }
                        OpKind::Drop {
                            root: Root::Value(r),
                            glue: DropGlue::None,
                            ..
                        } if *r == cur => {}
                        _ => return None,
                    }
                }
                if block.invoke_op().is_some_and(|io| {
                    let mut u = false;
                    io.kind.for_each_use(|x| u |= x == cur);
                    u
                }) {
                    return None;
                }
                let mut tu = false;
                block.term.for_each_use(|x| tu |= x == cur);
                if tu {
                    return None;
                }
            }
        }
        if deref_count != 1 {
            return None;
        }

        // Verify strict monotonic cursor progression (`pos` advances by `>= 1` per iteration with
        // an upper-bound exit guard so no element slot can ever be read twice).
        // Form A: `idx_val` is a loop-header block parameter `pos` incremented on every backedge.
        for (hdr, blk) in self.func.blocks.iter_enumerated() {
            if hdr.0 == 0 {
                continue;
            }
            let Some(pos) = blk.params.iter().position(|&p| p == idx_val) else {
                continue;
            };
            if self.can_reach_without(deref_bb, deref_bb, hdr) {
                return None;
            }
            let mut saw_outside = false;
            let mut saw_back = false;
            for (pred_bb, pred_blk) in self.func.blocks.iter_enumerated() {
                let is_in_loop =
                    pred_bb == hdr || self.can_reach_without(hdr, pred_bb, RBlockId(0));
                for (target, args) in pred_blk.term.edges() {
                    if target != hdr {
                        continue;
                    }
                    let &arg = args.get(pos)?;
                    if is_in_loop {
                        if !is_add_const_ge_1(arg, idx_val) {
                            return None;
                        }
                        saw_back = true;
                    } else {
                        if !is_const_pos(arg, 0) {
                            return None;
                        }
                        saw_outside = true;
                    }
                }
            }
            // Require a loop-exit guard comparing `idx_val` in `hdr` so `idx_val` cannot wrap.
            let has_exit_guard = matches!(
                &blk.term,
                RTerm::Switch { scrut, .. }
                    if matches!(
                        find_op(peel_int(*scrut)).map(|(_, _, op)| &op.kind),
                        Some(OpKind::Binary {
                            op: BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Ge,
                            l,
                            r,
                            ..
                        }) if peel_int(*l) == idx_val || peel_int(*r) == idx_val
                    )
            );
            if saw_outside && saw_back && has_exit_guard {
                return Some(deref_bb);
            }
            return None;
        }

        // Form B: `idx_val` was loaded from `iter_cell.pos` and `iter_cell.pos` has a single
        // unconditional `idx_val + 1` write dominating every re-entry into `deref_bb`, guarded by
        // an exit check against `end`.
        if pos_read_vals.contains(&idx_val) && pos_write_sites.len() == 1 {
            let (step_bb, written_val) = pos_write_sites[0];
            if is_add_const_ge_1(written_val, idx_val)
                && !self.can_reach_without(deref_bb, deref_bb, step_bb)
            {
                let (pos_bb, _, _) = find_op(idx_val)?;
                let has_exit_guard = matches!(
                    &self.func.blocks[pos_bb].term,
                    RTerm::Switch { scrut, .. }
                        if matches!(
                            find_op(peel_int(*scrut)).map(|(_, _, op)| &op.kind),
                            Some(OpKind::Binary {
                                op: BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Ge,
                                l,
                                r,
                                ..
                            }) if (peel_int(*l) == idx_val && end_vals.contains(&peel_int(*r)))
                                || (peel_int(*r) == idx_val && end_vals.contains(&peel_int(*l)))
                        )
                );
                if has_exit_guard {
                    return Some(deref_bb);
                }
            }
        }

        None
    }

    /// Returns `true` iff every use of `base` across `self.func` is either `field_res = Field(base,
    /// variant, field)`, a disjoint cloning `Field` on a different `(variant, field)`, a pure
    /// scalar/tag observation (`Discriminant` or `!needs_clone` `Field`), or `DropGlue::None`.
    fn base_has_disjoint_field_use(
        &self,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
        field_res: ValueId,
    ) -> bool {
        for block in &self.func.blocks {
            for op in &block.plain_ops {
                let mut uses_base = false;
                op.kind.for_each_use(|u| {
                    if u == base {
                        uses_base = true;
                    }
                });
                if !uses_base {
                    continue;
                }
                if op.result == Some(field_res) {
                    continue;
                }
                if self.is_pure_scalar_val_obs(op, base) {
                    continue;
                }
                if let OpKind::Field {
                    base: b,
                    variant: v2,
                    field: f2,
                } = op.kind
                {
                    if b == base && (v2, f2) != (variant, field) {
                        continue;
                    }
                }
                return false;
            }
            if let Some(inv_op) = block.invoke_op() {
                let mut uses = false;
                inv_op.kind.for_each_use(|u| {
                    if u == base {
                        uses = true;
                    }
                });
                if uses {
                    return false;
                }
            }
            let mut term_uses = false;
            block.term.for_each_use(|u| {
                if u == base {
                    term_uses = true;
                }
            });
            if term_uses {
                return false;
            }
        }
        true
    }

    /// Fail-closed verifier for `v = OpKind::CellLoad(cell); result = OpKind::Copy(v)`.
    ///
    /// Proves:
    /// 1. `cell` has exact type `ty`, is not SoA-boxed, and every `CellStore(cell, stored)` writes
    ///    a uniquely owned value (not an aliased `Copy` entry parameter or deref).
    /// 2. `v` is loaded in `copy_bb` strictly before `copy_idx` with no intervening effect op and
    ///    only used at `(copy_bb, copy_idx)` (plus optional pure scalar reads / noop drops).
    /// 3. On every CFG path after `(copy_bb, copy_idx)`, `cell` is never read, borrowed, dropped
    ///    with observable glue, or overwritten in-place before either function exit or a clean
    ///    rebind `CellStore` (`cell_boxed || !cell_preserves_identity`).
    /// 4. Every `BorrowView` or earlier `CellLoad` of `cell` on any path reaching `(copy_bb,
    ///    copy_idx)` (and all transitively derived references/cloning projections) dies strictly
    ///    before `(copy_bb, copy_idx)` and never escapes; any `RawView` fails closed immediately.
    fn can_elide_dead_cell_load_copy(
        &mut self,
        v: ValueId,
        cell: mires_jir_ssa::repr::CellId,
        ty: TypeId,
        (load_bb, load_idx): (mires_jir_ssa::repr::RBlockId, usize),
        (copy_bb, copy_idx): (mires_jir_ssa::repr::RBlockId, usize),
        fresh_cache: &mut crate::opt::copy_elide::FreshOwnedTypeCache,
    ) -> bool {
        use mires_jir_ssa::repr::RBlockId;
        use mires_object::jir::semantic::DropGlue;

        if self.func.cells.get(cell).map(|c| c.ty) != Some(ty) || self.is_soa_boxed_cell(cell) {
            return false;
        }
        if load_bb != copy_bb || load_idx >= copy_idx {
            return false;
        }
        // Require no effect/write barrier between `CellLoad(cell)` and `Copy(v)` in `copy_bb`, and
        // no uses of `v` other than `(copy_bb, copy_idx)` (and pure scalar obs / noop drops).
        if self.func.blocks[copy_bb].plain_ops[load_idx + 1..copy_idx]
            .iter()
            .any(|op| !crate::opt::copy_elide::is_pure_op_no_memory_write(&op.kind))
        {
            return false;
        }
        if self.non_scalar_use_count(v) != 1 {
            return false;
        }

        // Audit every `CellStore { cell, v: stored }`: require >= 1 store, and every stored value
        // must be uniquely freshly owned with no other escaping uses (only `CellStore(cell, s)`
        // and pure scalar observations) and recreated before any loop re-executes `store_bb`.
        let mut store_count = 0usize;
        for (store_bb, block) in self.func.blocks.iter_enumerated() {
            for op in &block.plain_ops {
                if let OpKind::CellStore { cell: c, v: stored } = op.kind {
                    if c != cell {
                        continue;
                    }
                    store_count += 1;
                    let Some(stored_origin) =
                        self.fresh_owned_source_origin(stored, fresh_cache, 0, &mut Vec::new())
                    else {
                        return false;
                    };
                    if stored_origin != store_bb
                        && self.can_reach_without(store_bb, store_bb, stored_origin)
                    {
                        return false;
                    }
                    if self.non_scalar_use_count(stored) != 1 {
                        return false;
                    }
                }
            }
        }
        if store_count == 0 {
            return false;
        }

        // Whether `CellStore(cell, new_val)` cleanly rebinds `cell` to a fresh JS object rather
        // than overwriting the previous JS object's fields in place (`cell_preserves_identity`).
        let cell_rebinds_cleanly = self.cell_boxed(cell) || !self.cell_preserves_identity(cell, ty);

        let op_touches_cell = |op: &Op| -> bool {
            match &op.kind {
                OpKind::CellAlloc(_) => false,
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue: DropGlue::None,
                    ..
                } if *c == cell => false,
                OpKind::CellLoad(c) | OpKind::CellStore { cell: c, .. } => *c == cell,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::Drop {
                    root: Root::Cell(c),
                    ..
                } => *c == cell,
                _ => false,
            }
        };

        let n_blocks = self.func.blocks.len();
        // `after_limit[b] = Some(lim)` records that ops `0..lim` of block `b` (or the whole block
        // including its invoke/terminator when `lim == usize::MAX`) are reachable after `(copy_bb,
        // copy_idx)` before any clean-rebind `CellStore(cell, _)`.
        let mut after_limit: Vec<Option<usize>> = vec![None; n_blocks];
        let mut after_work: Vec<RBlockId> = Vec::new();

        // Scan remainder of `copy_bb` after `copy_idx`.
        let mut rebound_in_copy_bb = false;
        for op in &self.func.blocks[copy_bb].plain_ops[copy_idx + 1..] {
            if cell_rebinds_cleanly
                && matches!(op.kind, OpKind::CellStore { cell: c, .. } if c == cell)
            {
                rebound_in_copy_bb = true;
                break;
            }
            if op_touches_cell(op) {
                return false;
            }
        }
        if !rebound_in_copy_bb {
            if let Some(inv_op) = self.func.blocks[copy_bb].invoke_op() {
                if op_touches_cell(inv_op) {
                    return false;
                }
            }
            for succ in self.func.blocks[copy_bb].term.successors() {
                let si = succ.0 as usize;
                if si < n_blocks && after_limit[si].is_none() {
                    after_limit[si] = Some(usize::MAX);
                    after_work.push(succ);
                }
            }
        }

        while let Some(b) = after_work.pop() {
            let block = &self.func.blocks[b];
            let mut rebound_at: Option<usize> = None;
            for (oi, op) in block.plain_ops.iter().enumerate() {
                if cell_rebinds_cleanly
                    && matches!(op.kind, OpKind::CellStore { cell: c, .. } if c == cell)
                {
                    rebound_at = Some(oi);
                    break;
                }
                if b == copy_bb && oi == copy_idx {
                    return false;
                }
                if op_touches_cell(op) {
                    return false;
                }
            }
            if let Some(lim) = rebound_at {
                after_limit[b.0 as usize] = Some(lim);
                continue;
            }
            if let Some(inv_op) = block.invoke_op() {
                if op_touches_cell(inv_op) {
                    return false;
                }
            }
            for succ in block.term.successors() {
                let si = succ.0 as usize;
                if si < n_blocks && after_limit[si].is_none() {
                    after_limit[si] = Some(usize::MAX);
                    after_work.push(succ);
                }
            }
        }

        // Backward reachability to `copy_bb` (all blocks that can execute before `copy_bb`).
        let preds = self.cfg_preds();
        let mut can_reach_copy = vec![false; n_blocks];
        let mut back_work: Vec<RBlockId> = Vec::new();
        for &pred in &preds[copy_bb.0 as usize] {
            let pi = pred.0 as usize;
            if pi < n_blocks && !can_reach_copy[pi] {
                can_reach_copy[pi] = true;
                back_work.push(pred);
            }
        }
        while let Some(cur) = back_work.pop() {
            for &pred in &preds[cur.0 as usize] {
                let pi = pred.0 as usize;
                if pi < n_blocks && !can_reach_copy[pi] {
                    can_reach_copy[pi] = true;
                    back_work.push(pred);
                }
            }
        }

        // Collect all borrows and earlier `CellLoad`s of `cell` on any path reaching `(copy_bb,
        // copy_idx)`. Any `RawView` fails closed immediately; every `BorrowView` / `CellLoad`
        // (and all transitively derived refs/cloning projections) must die strictly before
        // `(copy_bb, copy_idx)`.
        let mut alias_seeds: Vec<ValueId> = Vec::new();
        for (bb, block) in self.func.blocks.iter_enumerated() {
            let in_copy_bb = bb == copy_bb;
            if !in_copy_bb && !can_reach_copy[bb.0 as usize] {
                continue;
            }
            let limit = if in_copy_bb {
                copy_idx
            } else {
                block.plain_ops.len()
            };
            for op in &block.plain_ops[..limit] {
                match &op.kind {
                    OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } if *c == cell => return false,
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    } if *c == cell => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        alias_seeds.push(res);
                    }
                    OpKind::CellLoad(c) if *c == cell => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if res != v {
                            alias_seeds.push(res);
                        }
                    }
                    _ => {}
                }
            }
        }

        if alias_seeds.is_empty() {
            return true;
        }
        let allow_needs_drop_calls = self.table.get(ty).is_some_and(|d| d.layout.needs_drop());
        self.aliases_die_before_copy(
            &alias_seeds,
            copy_bb,
            copy_idx,
            &after_limit,
            &can_reach_copy,
            allow_needs_drop_calls,
        )
    }

    /// Proves that every value in `seeds` (borrows or earlier loads of a cell/value) and every
    /// transitively derived reference/pointer/cloning-projection dies strictly before `(copy_bb,
    /// copy_idx)`, never escapes to memory/host/return/throw/raw-pointer, and has zero uses at or
    /// after `(copy_bb, copy_idx)` or in any pre-rebind region in `after_limit`.
    #[expect(
        clippy::too_many_lines,
        reason = "iterative transitive alias-escape and death-before-copy verifier"
    )]
    fn aliases_die_before_copy(
        &self,
        seeds: &[ValueId],
        copy_bb: mires_jir_ssa::repr::RBlockId,
        copy_idx: usize,
        after_limit: &[Option<usize>],
        can_reach_copy: &[bool],
        allow_needs_drop_calls: bool,
    ) -> bool {
        use mires_jir_ssa::repr::{RCallee, RTerm};
        use mires_object::jir::semantic::{CallSemantic, CastKind, DropGlue, UnaryOp};

        let mut ref_cache = crate::opt::copy_elide::RefTypeCache::default();
        let mut seen: std::collections::BTreeSet<ValueId> = std::collections::BTreeSet::new();
        let mut queue: std::collections::VecDeque<ValueId> = std::collections::VecDeque::new();
        for &s in seeds {
            if seen.insert(s) {
                queue.push_back(s);
            }
        }

        let other_arg_can_smuggle_ref =
            |arg: ValueId, ref_cache: &mut crate::opt::copy_elide::RefTypeCache| -> bool {
                let ty = self.table.peeled(self.func.values[arg].ty);
                match self.table.get(ty).map(|d| &d.kind) {
                    Some(TypeKind::RawPointer { .. }) => true,
                    Some(TypeKind::Reference {
                        pointee,
                        mutable: true,
                    }) => {
                        crate::opt::copy_elide::is_ptr_or_ref(self.table, *pointee)
                            || ref_cache.contains_reference(self.table, *pointee)
                    }
                    _ => false,
                }
            };

        while let Some(cur) = queue.pop_front() {
            let cur_is_ref =
                crate::opt::copy_elide::is_ptr_or_ref(self.table, self.func.values[cur].ty);
            for (bb, block) in self.func.blocks.iter_enumerated() {
                let b_idx = bb.0 as usize;
                let in_copy_bb = bb == copy_bb;
                let block_after_lim = after_limit[b_idx];
                let term_after = block_after_lim == Some(usize::MAX);
                let before_copy = can_reach_copy[b_idx];

                for (oi, op) in block.plain_ops.iter().enumerate() {
                    let mut uses_cur = false;
                    op.kind.for_each_use(|u| {
                        if u == cur {
                            uses_cur = true;
                        }
                    });
                    if !uses_cur {
                        continue;
                    }
                    if matches!(
                        &op.kind,
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue: DropGlue::None,
                        } if *r == cur && path.is_empty()
                    ) {
                        continue;
                    }
                    if block_after_lim.is_some_and(|lim| oi < lim) || (in_copy_bb && oi >= copy_idx)
                    {
                        return false;
                    }
                    if !in_copy_bb && !before_copy {
                        // Use on a mutually exclusive branch cannot affect `copy_bb`.
                        continue;
                    }
                    match &op.kind {
                        OpKind::Discriminant(_)
                        | OpKind::Unary {
                            op: UnaryOp::PtrMetadata,
                            ..
                        } => {}
                        OpKind::Copy(x) if *x == cur => {
                            let Some(r) = op.result else {
                                return false;
                            };
                            let rty = self.func.values[r].ty;
                            if (cur_is_ref
                                || crate::opt::copy_elide::is_ptr_or_ref(self.table, rty)
                                || ref_cache.contains_reference(self.table, rty))
                                && seen.insert(r)
                            {
                                queue.push_back(r);
                            }
                        }
                        OpKind::Move(x) if *x == cur => {
                            let Some(r) = op.result else {
                                return false;
                            };
                            if seen.insert(r) {
                                queue.push_back(r);
                            }
                        }
                        OpKind::Field { base, .. } if *base == cur => {
                            if let Some(r) = op.result {
                                let rty = self.func.values[r].ty;
                                if (self.table.needs_clone(rty)
                                    || ref_cache.contains_reference(self.table, rty)
                                    || crate::opt::copy_elide::is_ptr_or_ref(self.table, rty))
                                    && seen.insert(r)
                                {
                                    queue.push_back(r);
                                }
                            }
                        }
                        OpKind::Deref(x) if *x == cur => {
                            if let Some(r) = op.result {
                                let rty = self.func.values[r].ty;
                                if (self.table.needs_clone(rty)
                                    || ref_cache.contains_reference(self.table, rty)
                                    || crate::opt::copy_elide::is_ptr_or_ref(self.table, rty))
                                    && seen.insert(r)
                                {
                                    queue.push_back(r);
                                }
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(x),
                            path,
                            ..
                        } if *x == cur
                            && !path.iter().any(
                                |p| matches!(p, mires_jir_ssa::repr::Proj::Index(i) if *i == cur),
                            ) =>
                        {
                            let Some(r) = op.result else {
                                return false;
                            };
                            if seen.insert(r) {
                                queue.push_back(r);
                            }
                        }
                        OpKind::SliceView { ptr, len } if *ptr == cur && *len != cur => {
                            let Some(r) = op.result else {
                                return false;
                            };
                            if seen.insert(r) {
                                queue.push_back(r);
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion | CastKind::Subtype,
                            v: x,
                            to,
                            ..
                        } if *x == cur
                            && !matches!(
                                self.table.get(self.table.peeled(*to)).map(|d| &d.kind),
                                Some(TypeKind::RawPointer { .. })
                            ) =>
                        {
                            let Some(r) = op.result else {
                                return false;
                            };
                            if seen.insert(r) {
                                queue.push_back(r);
                            }
                        }
                        // Writing a non-aliasing value through a borrow/base mutates the cell
                        // itself before `copy_idx` without leaking the borrow.
                        OpKind::StoreThrough { ptr, v: rhs } if *ptr == cur && *rhs != cur => {
                            if seen.contains(rhs) {
                                return false;
                            }
                        }
                        OpKind::SetField { base, v: rhs, .. } if *base == cur && *rhs != cur => {
                            if seen.contains(rhs)
                                || self.table.needs_clone(self.func.values[*rhs].ty)
                            {
                                return false;
                            }
                        }
                        OpKind::SetDiscriminant { base, .. } if *base == cur => {}
                        OpKind::Call {
                            callee:
                                RCallee::Direct { .. }
                                | RCallee::Indirect { .. }
                                | RCallee::Virtual { .. },
                            args,
                            semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
                            ..
                        } if cur_is_ref
                            && (allow_needs_drop_calls
                                || args.iter().all(|&a| {
                                    a == cur || !other_arg_can_smuggle_ref(a, &mut ref_cache)
                                })) =>
                        {
                            if let Some(r) = op.result {
                                let rty = self.func.values[r].ty;
                                if matches!(
                                    self.table.get(self.table.peeled(rty)).map(|d| &d.kind),
                                    Some(TypeKind::RawPointer { .. })
                                ) {
                                    return false;
                                }
                                if (ref_cache.contains_reference(self.table, rty)
                                    || crate::opt::copy_elide::is_ptr_or_ref(self.table, rty))
                                    && seen.insert(r)
                                {
                                    queue.push_back(r);
                                }
                            }
                        }
                        _ => return false,
                    }
                }

                if let Some(inv_op) = block.invoke_op() {
                    let mut uses_cur = false;
                    inv_op.kind.for_each_use(|u| {
                        if u == cur {
                            uses_cur = true;
                        }
                    });
                    if uses_cur {
                        if term_after || in_copy_bb {
                            return false;
                        }
                        if before_copy {
                            let ok = cur_is_ref
                                && matches!(
                                    &inv_op.kind,
                                    OpKind::Call {
                                        callee: RCallee::Direct { .. }
                                            | RCallee::Indirect { .. }
                                            | RCallee::Virtual { .. },
                                        args,
                                        semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
                                        ..
                                    } if allow_needs_drop_calls
                                        || args.iter().all(|&a| a == cur || !other_arg_can_smuggle_ref(a, &mut ref_cache))
                                );
                            if !ok {
                                return false;
                            }
                            if let Some(r) = inv_op.result {
                                let rty = self.func.values[r].ty;
                                if matches!(
                                    self.table.get(self.table.peeled(rty)).map(|d| &d.kind),
                                    Some(TypeKind::RawPointer { .. })
                                ) {
                                    return false;
                                }
                                if (ref_cache.contains_reference(self.table, rty)
                                    || crate::opt::copy_elide::is_ptr_or_ref(self.table, rty))
                                    && seen.insert(r)
                                {
                                    queue.push_back(r);
                                }
                            }
                        }
                    }
                }

                match &block.term {
                    RTerm::Goto(target) => {
                        for (arg_idx, &arg) in target.args.iter().enumerate() {
                            if arg == cur {
                                if term_after || in_copy_bb {
                                    return false;
                                }
                                if before_copy {
                                    let t_idx = target.block.0 as usize;
                                    if after_limit[t_idx].is_some() {
                                        return false;
                                    }
                                    let Some(&param) =
                                        self.func.blocks[target.block].params.get(arg_idx)
                                    else {
                                        return false;
                                    };
                                    if seen.insert(param) {
                                        queue.push_back(param);
                                    }
                                }
                            }
                        }
                    }
                    RTerm::Switch {
                        scrut,
                        cases,
                        default,
                        ..
                    } => {
                        if *scrut == cur && (term_after || in_copy_bb) {
                            return false;
                        }
                        for target in cases
                            .iter()
                            .map(|c| &c.target)
                            .chain(std::iter::once(default))
                        {
                            for (arg_idx, &arg) in target.args.iter().enumerate() {
                                if arg == cur {
                                    if term_after || in_copy_bb {
                                        return false;
                                    }
                                    if before_copy {
                                        let t_idx = target.block.0 as usize;
                                        if after_limit[t_idx].is_some() {
                                            return false;
                                        }
                                        let Some(&param) =
                                            self.func.blocks[target.block].params.get(arg_idx)
                                        else {
                                            return false;
                                        };
                                        if seen.insert(param) {
                                            queue.push_back(param);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    RTerm::Invoke { normal, unwind, .. } => {
                        for target in [normal, unwind] {
                            for (arg_idx, &arg) in target.args.iter().enumerate() {
                                if arg == cur {
                                    if term_after || in_copy_bb {
                                        return false;
                                    }
                                    if before_copy {
                                        let t_idx = target.block.0 as usize;
                                        if after_limit[t_idx].is_some() {
                                            return false;
                                        }
                                        let Some(&param) =
                                            self.func.blocks[target.block].params.get(arg_idx)
                                        else {
                                            return false;
                                        };
                                        if seen.insert(param) {
                                            queue.push_back(param);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    RTerm::Return(Some(r)) | RTerm::Throw(Some(r)) if *r == cur => {
                        if term_after || in_copy_bb || before_copy {
                            return false;
                        }
                    }
                    RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
                }
            }
        }
        true
    }

    fn emit_aggregate_op(
        &mut self,
        result: ValueId,
        ty: TypeId,
        variant: u32,
        active_field: Option<u32>,
        fields: &[ValueId],
    ) -> Res<Expr> {
        if let Some(&src) = self.plan.reuse_err_sources.get(&result) {
            if self.state.special_value(src).is_none() {
                return self.expr_of(src);
            }
        }
        if self.utf16_str_enabled() && self.utf16_chains.empty_u16_vec_aggs.contains(&result) {
            if self.utf16_chains.typed_array_u16_values.contains(&result) {
                return Ok(jsast::object_of(vec![
                    (
                        "buf",
                        shim_call(
                            ShimHelper::NvEt,
                            vec![jsast::num(f64::from(
                                super::super::ast_util::TypedArrayKind::U16.raw_tag(),
                            ))],
                        ),
                    ),
                    ("len", jsast::num(0)),
                ]));
            }
            return Ok(jsast::object_of(vec![
                ("buf", jsast::string("")),
                ("len", jsast::num(0)),
            ]));
        }
        let encode_utf16_src = if self.utf16_str_enabled() {
            self.utf16_chains.encode_utf16_aggs.get(&result).copied()
        } else if crate::analysis::utf16_str::is_encode_utf16_struct_ty(
            self.table,
            self.interns,
            ty,
        ) && self.can_intercept_encode_utf16(result)
        {
            crate::analysis::utf16_str::match_func_str_encode_utf16_aggregate(
                self.func,
                self.interns,
                ty,
                variant,
                fields,
            )
        } else {
            None
        };
        if let Some(s_v) = encode_utf16_src {
            if let Some(expr) = self.lower_str_encode_utf16_aggregate_expr(ty, s_v)? {
                return Ok(expr);
            }
        }
        if self.is_host_utf16() && self.heap().native_string_enabled() && !self.is_fat_str() {
            if let Some(s_v) = crate::analysis::host_str_region::match_fresh_str_chars_aggregate(
                self.func,
                self.interns,
                ty,
                variant,
                active_field,
                fields,
            ) {
                if value::is_const_str_ptr(self.table, self.ty_of(s_v)?) {
                    let s_expr = self.expr_of(s_v)?;
                    let (setup_expr, s_id) = match s_expr {
                        Expr::Ident(_) | Expr::Str(_) => (None, s_expr),
                        other => {
                            let tmp = self.alloc_temp();
                            (
                                Some(jsast::assign(
                                    jsast::AssignTarget::ident(tmp.clone()),
                                    other,
                                )),
                                jsast::id(tmp),
                            )
                        }
                    };
                    let chars_obj = jsast::object_of(vec![
                        ("s", s_id.clone()),
                        ("i", jsast::num(0)),
                        ("e", jsast::member(s_id, "length")),
                    ]);
                    return Ok(match setup_expr {
                        Some(bind) => jsast::seq(vec![bind, chars_obj]),
                        None => chars_obj,
                    });
                }
            }
        }
        if self.is_local_i32_u32_array(result) {
            return Ok(jsast::new(
                jsast::id("Int32Array"),
                vec![jsast::num(fields.len() as f64)],
            ));
        }
        if self
            .table
            .get(ty)
            .is_some_and(|d| d.js.transparent.is_none())
        {
            if let Some(info) = self.flat_i64_array_info(ty) {
                return self.lower_flat_i64_array_aggregate(info, fields);
            }
            if let Some((layout, len)) = self.soa_array_layout(ty) {
                let elems = fields
                    .iter()
                    .map(|f| self.expr_of(*f))
                    .collect::<Res<Vec<_>>>()?;
                return self.soa_array_aggregate_expr(layout, len, elems);
            }
            if variant == 0 && active_field.is_none() && self.struct_has_split_i64_fields(ty) {
                let expr = self.lower_split_i64_struct_aggregate(ty, fields, false)?;
                return Ok(value::strip_zst_struct_fields(
                    self.table,
                    self.interns,
                    ty,
                    expr,
                ));
            }
        }
        let data_ty = fields.first().map(|field| self.ty_of(*field)).transpose()?;
        let values = fields
            .iter()
            .enumerate()
            .map(|(fi, field)| {
                if variant == 0 && active_field.is_none() && self.is_smi_u32_field(ty, fi as u32) {
                    Ok(self.word32_of(*field)?.into_expr())
                } else {
                    self.expr_of(*field)
                }
            })
            .collect::<Res<Vec<_>>>()?;
        let expr = self.aggregate(ty, variant, active_field, values, data_ty)?;
        let expr = value::strip_zst_struct_fields(self.table, self.interns, ty, expr);
        Ok(self.normalize_uniform_enum_expr(ty, expr))
    }

    /// Normalizes an internal `EnumRepr::IntTag { fieldless: false }` variant object literal
    /// (`variants.len() >= 2`, `1..=12` plain non-ZST payload keys) to a single uniform V8 Hidden
    /// Class (padding absent payload keys with `undefined`) and hoists fieldless variants of deeply
    /// immutable (`!needs_clone`) enums into shared module-level singletons (`$es_h<hash>`).
    fn normalize_uniform_enum_expr(&mut self, ty: TypeId, expr: Expr) -> Expr {
        if !self.opts.is_optimized() {
            return expr;
        }
        let peeled = self.table.peeled(ty);
        let Some(desc) = self.table.get(peeled) else {
            return expr;
        };
        if !matches!(
            self.table.enum_repr(peeled),
            Some(EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false }
            ))
        ) || desc.tag_key().is_some()
        {
            return expr;
        }
        let is_multi_variant = matches!(
            &desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } if variants.len() >= 2
        );
        if !is_multi_variant {
            return expr;
        }

        let normalized = match expr {
            Expr::Object(entries) => {
                let Some((tag_key, tag_val)) = entries.first() else {
                    return Expr::Object(entries);
                };
                if tag_key != "TAG" || !matches!(tag_val, Expr::Num(_)) {
                    return Expr::Object(entries);
                }
                value::pad_uniform_int_tag_expr(
                    self.table,
                    self.interns,
                    peeled,
                    Expr::Object(entries),
                )
            }
            other @ Expr::New(..) => other,
            other => return other,
        };

        // Shared fieldless singleton hoisting when `plan::enum_repr` proved deep immutability
        // (`!needs_clone`) and we are lowering inside a linked module (`!self.items.is_empty()`).
        if !self.table.needs_clone(peeled) && !self.plans.items.is_empty() {
            let is_fieldless_const = matches!(
                &normalized,
                Expr::Object(final_entries)
                    if final_entries
                        .first()
                        .is_some_and(|(k, v)| k == "TAG" && matches!(v, Expr::Num(_)))
                        && final_entries[1..].iter().all(|(_, v)| {
                            matches!(
                                v,
                                Expr::Undefined
                                    | Expr::Null
                                    | Expr::Bool(_)
                                    | Expr::Num(_)
                                    | Expr::Str(_)
                            )
                        })
            );
            if is_fieldless_const {
                let key = jsast::expr_to_string(&normalized);
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for b in key.as_bytes() {
                    h ^= u64::from(*b);
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
                let name = format!("$es_h{h:016x}");
                self.state
                    .hoisted_consts
                    .entry(mires_object::item::JsName::new(name.clone()))
                    .or_insert(normalized);
                return jsast::id(name);
            }
        }

        normalized
    }

    fn emit_discriminant_op(
        &mut self,
        base: ValueId,
        result: ValueId,
        result_ty: TypeId,
    ) -> Res<Expr> {
        if !self.scalar_entries.is_empty() {
            if let Some(expr) = self.try_scalar_entry_discriminant(base, result, result_ty) {
                return Ok(expr);
            }
        }
        let table = self.table;
        self.ensure_virtual_carriers();
        if self.state.has_special_values() {
            match self.state.special_value(base) {
                Some(super::super::SpecialValueRepr::VirtualSentinel(vs)) => {
                    let shape_ty = vs.shape.ty;
                    let err_variant = vs.shape.err_variant;
                    let ok_variant = vs.shape.ok_variant;
                    let resolved = self.resolve_virtual_sentinel(base);
                    let super::super::VirtualSentinelRep::Slot { lane_vars, .. } =
                        self.virtual_sentinel(resolved).expect("checked").rep
                    else {
                        return Err(decline(
                            OpClass::Rvalue,
                            "virtual sentinel discriminant read has no backing slot",
                        ));
                    };
                    let val_var = lane_vars[0].clone();
                    if self.plan.tag_values.contains(&result) {
                        return Ok(jsast::id(val_var));
                    }
                    let Some(se) = self.sentinel_err_expr() else {
                        return Err(decline(
                            OpClass::Rvalue,
                            "virtual sentinel discriminant missing sentinel binding",
                        ));
                    };
                    let discr_repr = table.int_repr(result_ty);
                    return Ok(jsast::cond(
                        jsast::binary(BinOp::StrictEq, jsast::id(val_var), se),
                        value::discriminant_literal_for(
                            table,
                            shape_ty,
                            err_variant,
                            Some(result_ty),
                            discr_repr,
                        ),
                        value::discriminant_literal_for(
                            table,
                            shape_ty,
                            ok_variant,
                            Some(result_ty),
                            discr_repr,
                        ),
                    ));
                }
                Some(super::super::SpecialValueRepr::VirtualNicheProduct(vnp)) => {
                    let shape_ty = vnp.shape.ty;
                    let none_variant = vnp.shape.none_variant;
                    let some_variant = vnp.shape.some_variant;
                    let resolved = self.resolve_virtual_niche_product(base);
                    let super::super::VirtualNicheProductRep::Slot { lane_vars } =
                        self.virtual_niche_product(resolved).expect("checked").rep
                    else {
                        return Err(decline(
                            OpClass::Rvalue,
                            "virtual niche product discriminant read has no backing slot",
                        ));
                    };
                    if self.plan.tag_values.contains(&result) {
                        return Ok(jsast::id(lane_vars[0].clone()));
                    }
                    let Some(se) = self.sentinel_err_expr() else {
                        return Err(decline(
                            OpClass::Rvalue,
                            "virtual niche product discriminant missing sentinel binding",
                        ));
                    };
                    let discr_repr = table.int_repr(result_ty);
                    return Ok(jsast::cond(
                        jsast::binary(BinOp::StrictEq, jsast::id(lane_vars[0].clone()), se),
                        value::discriminant_literal_for(
                            table,
                            shape_ty,
                            none_variant,
                            Some(result_ty),
                            discr_repr,
                        ),
                        value::discriminant_literal_for(
                            table,
                            shape_ty,
                            some_variant,
                            Some(result_ty),
                            discr_repr,
                        ),
                    ));
                }
                Some(super::super::SpecialValueRepr::VirtualByValueOptRef(vb)) => {
                    let shape = vb.shape;
                    let resolved = self.resolve_virtual_by_value_opt_ref(base);
                    let super::super::VirtualByValueOptRefRep::Slot { val_var } = self
                        .virtual_by_value_opt_ref(resolved)
                        .expect("checked")
                        .rep
                    else {
                        return Err(decline(
                            OpClass::Rvalue,
                            "virtual by-value opt ref discriminant read has no backing slot",
                        ));
                    };
                    if self.plan.tag_values.contains(&result) {
                        return Ok(jsast::id(val_var));
                    }
                    let discr_repr = table.int_repr(result_ty);
                    return Ok(jsast::cond(
                        jsast::binary(BinOp::StrictEq, jsast::id(val_var), jsast::null()),
                        value::discriminant_literal_for(
                            table,
                            shape.ty,
                            shape.none_variant,
                            Some(result_ty),
                            discr_repr,
                        ),
                        value::discriminant_literal_for(
                            table,
                            shape.ty,
                            shape.some_variant,
                            Some(result_ty),
                            discr_repr,
                        ),
                    ));
                }
                Some(super::super::SpecialValueRepr::VirtualTagged(vt)) => {
                    let shape_ty = vt.shape.ty;
                    let resolved = self.resolve_virtual_tagged(base);
                    let super::super::VirtualTaggedRep::Slot { lane_vars } =
                        self.virtual_tagged(resolved).expect("checked").rep
                    else {
                        return Err(decline(
                            OpClass::Rvalue,
                            "virtual tagged discriminant read has no backing slot",
                        ));
                    };
                    let tag_var = lane_vars[0].clone();
                    if self.plan.tag_values.contains(&result) {
                        return Ok(jsast::id(tag_var));
                    }
                    let discr_repr = table.int_repr(result_ty);
                    return value::discriminant_number_from_tag(
                        table,
                        self.interns,
                        shape_ty,
                        jsast::id(tag_var),
                        Some(result_ty),
                        discr_repr,
                    )
                    .ok_or_else(|| {
                        decline(
                            OpClass::Rvalue,
                            "virtual tagged discriminant mapping failed",
                        )
                    });
                }
                Some(super::super::SpecialValueRepr::TaggedExpr(virt_expr)) => {
                    let base_ty = self.ty_of(base)?;
                    let peeled = table.peeled(base_ty);
                    if matches!(
                        table.enum_repr(peeled),
                        Some(
                            mires_object::jir::types::EnumRepr::Wire(
                                mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }
                            ) | mires_object::jir::types::EnumRepr::Specialized(
                                mires_object::jir::types::SpecializedEnumRepr::IntTag {
                                    fieldless: false,
                                }
                            )
                        )
                    ) {
                        if let Expr::Object(entries) = virt_expr {
                            if entries.iter().all(|(_, e)| jsast::is_droppable(e)) {
                                if let Some((_, tag_expr)) =
                                    entries.iter().find(|(k, _)| k == value::TAG)
                                {
                                    let tag_expr = tag_expr.clone();
                                    if self.plan.tag_values.contains(&result) {
                                        return Ok(tag_expr);
                                    }
                                    if let Some(num_expr) = value::discriminant_number_for(
                                        table,
                                        self.interns,
                                        peeled,
                                        virt_expr.clone(),
                                        Some(result_ty),
                                        table.int_repr(result_ty),
                                    ) {
                                        return Ok(num_expr);
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(info) = self.null_niche_i64_info(base) {
            let pair = self.null_niche_pair_of(base)?;
            let or_expr = super::super::i64_pair::null_niche_or_expr(pair);
            if self.plan.tag_values.contains(&result) {
                return Ok(or_expr);
            }
            let discr_repr = table.int_repr(result_ty);
            let none_lit = value::discriminant_literal_for(
                table,
                info.enum_ty,
                info.none_variant,
                Some(result_ty),
                discr_repr,
            );
            let some_lit = value::discriminant_literal_for(
                table,
                info.enum_ty,
                info.some_variant,
                Some(result_ty),
                discr_repr,
            );
            if let Some(v) = super::super::i64_pair::const_i32(&or_expr) {
                return Ok(if v == 0 { none_lit } else { some_lit });
            }
            return Ok(jsast::cond(
                jsast::binary(BinOp::StrictEq, or_expr, jsast::num(0.0)),
                none_lit,
                some_lit,
            ));
        }
        let base_ty = self.ty_of(base)?;
        let as_tag = self.plan.tag_values.contains(&result);
        let base_expr = self.expr_of(base)?;
        self.discriminant(base_ty, base_expr, result_ty, as_tag)
    }

    fn emit_binary_op(
        &mut self,
        bin: BinaryOp,
        l: ValueId,
        r: ValueId,
        ty: TypeId,
        result: ValueId,
        result_ty: TypeId,
    ) -> Res<Expr> {
        if !self.carried_pairs.is_empty() {
            if let Some(&pair) = self.carried_pairs.get(&result) {
                let (lhs, rhs) = (self.expr_of(l)?, self.expr_of(r)?);
                return self.carried_pair_value(pair.carrier, bin, ty, lhs, rhs);
            }
        }
        if !self.ptr_to_int().addr_diffs.is_empty() {
            if let Some(&info) = self.ptr_to_int().addr_diffs.get(&result) {
                return self.emit_addr_diff_expr(info);
            }
        }
        if !self.ptr_to_int().addr_zero_eqs.is_empty() {
            if let Some(&info) = self.ptr_to_int().addr_zero_eqs.get(&result) {
                return self.emit_addr_zero_eq_expr(info);
            }
        }
        if !self.ptr_to_int().align_masked_values.is_empty()
            && matches!(bin, BinaryOp::BitAnd | BinaryOp::Rem)
            && self.table.int_repr(result_ty) == IntRepr::Number
        {
            if let Some((res_signed, res_bits)) = self.table.int_info(result_ty) {
                if res_bits <= 32 {
                    let const_u32 = |v: ValueId| -> Option<u32> {
                        let raw = self.const_scalar_i32(v)? as u32;
                        Some(if res_bits < 32 {
                            raw & ((1u32 << res_bits) - 1)
                        } else {
                            raw
                        })
                    };
                    match bin {
                        BinaryOp::BitAnd => {
                            if let (Some(&m_val), Some(m_use)) =
                                (self.ptr_to_int().align_masked_values.get(&l), const_u32(r))
                            {
                                if (m_val & !m_use) == 0 {
                                    return self.expr_of(l);
                                }
                            }
                            if let (Some(&m_val), Some(m_use)) =
                                (self.ptr_to_int().align_masked_values.get(&r), const_u32(l))
                            {
                                if (m_val & !m_use) == 0 {
                                    return self.expr_of(r);
                                }
                            }
                        }
                        BinaryOp::Rem if !res_signed => {
                            if let (Some(&m_val), Some(c)) =
                                (self.ptr_to_int().align_masked_values.get(&l), const_u32(r))
                            {
                                if matches!(c, 2 | 4 | 8 | 16) && (m_val & !(c - 1)) == 0 {
                                    return self.expr_of(l);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if self.opts.is_optimized() && matches!(bin, BinaryOp::Eq | BinaryOp::Ne) {
            if value::is_pointer(self.table, ty) {
                if let Some(expr) = self.try_emit_fast_thin_ptr_eq(bin, l, r, ty)? {
                    return Ok(expr);
                }
            } else if let Some(expr) = self.try_emit_fast_typeof_union_eq(bin, l, r, result)? {
                return Ok(expr);
            }
        }
        let rhs_ty = self.ty_of(r)?;
        let is_num = self.table.int_repr(ty) == IntRepr::Number;
        let is_u32 = is_num && self.table.int_info(ty) == Some((false, 32));
        let is_32 = is_num && self.table.int_info(ty).is_some_and(|(_, bits)| bits == 32);
        let (lhs, rhs) = match bin {
            BinaryOp::Eq | BinaryOp::Ne
                if is_u32 && (self.is_word32_u32(l) || self.is_word32_u32(r)) =>
            {
                (
                    self.word32_of(l)?.into_expr(),
                    self.word32_of(r)?.into_expr(),
                )
            }
            BinaryOp::Add
            | BinaryOp::AddUnchecked
            | BinaryOp::Sub
            | BinaryOp::SubUnchecked
            | BinaryOp::Mul
            | BinaryOp::MulUnchecked
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
                if is_32 =>
            {
                (self.bit32_of(l)?, self.bit32_of(r)?)
            }
            BinaryOp::Shl | BinaryOp::ShlUnchecked | BinaryOp::Shr | BinaryOp::ShrUnchecked => (
                if is_32 {
                    self.bit32_of(l)?
                } else {
                    self.expr_of(l)?
                },
                if is_num {
                    self.bit32_of(r)?
                } else {
                    self.expr_of(r)?
                },
            ),
            BinaryOp::Div | BinaryOp::Rem
                if is_u32
                    && self
                        .const_u32_bits(r)
                        .is_some_and(|c| c >= 2 && (c as u32).is_power_of_two()) =>
            {
                (self.bit32_of(l)?, self.expr_of(r)?)
            }
            _ => (self.expr_of(l)?, self.expr_of(r)?),
        };
        self.binary(super::super::rvalue::BinaryArgs {
            op: bin,
            ty,
            rhs_ty,
            result_ty,
            lhs,
            rhs,
            lhs_val: Some(l),
            rhs_val: Some(r),
            norm: self.u32_norm(result),
        })
    }

    /// Lowers provably proxy-free, World-1 thin raw-pointer equality without pulling
    /// `__rt.ptr_eq` / `_ptr_eq_slow`:
    /// 1. Two safe `&T -> *const T` coercions on the same plain indirect struct `T` (e.g.
    ///    `ptr::eq(vtable_a, vtable_b)` on `&RawWakerVTable`) compare bare JS references via `===`.
    /// 2. Comparing `core::task::wake::RawWaker::data` (`*const ()`) fields across two World-1,
    ///    proxy-free, int-to-ptr-free components compares identity or plain `{ $b, $o, $bo, $s, $pr }`
    ///    slots inline.
    fn try_emit_fast_thin_ptr_eq(
        &mut self,
        bin: BinaryOp,
        l: ValueId,
        r: ValueId,
        ty: TypeId,
    ) -> Res<Option<Expr>> {
        if super::super::ptr::PtrForm::of(self, ty).is_fat() {
            return Ok(None);
        }

        let l_sum = self.ptr_summary_of_val(Some(l));
        let r_sum = self.ptr_summary_of_val(Some(r));
        if l_sum.world.is_world2_linear()
            || r_sum.world.is_world2_linear()
            || l_sum.world.needs_w2_guard()
            || r_sum.world.needs_w2_guard()
            || l_sum.byte_view.raw_byte_derefs()
            || r_sum.byte_view.raw_byte_derefs()
            || l_sum.has_int_to_ptr
            || r_sum.has_int_to_ptr
        {
            return Ok(None);
        }

        // Case 1: `ptr::eq(&s1, &s2)` where both operands are `&T -> *const T` coercions on the
        // same plain indirect struct `T` (`PointerForm::Thin`, never byte-viewed, never SoA/PodFlat).
        if let (Some((l_ref, l_pt)), Some((r_ref, r_pt))) = (
            self.plain_indirect_struct_ref_to_raw(l),
            self.plain_indirect_struct_ref_to_raw(r),
        ) {
            if l_pt == r_pt {
                let lhs = self.expr_of(l_ref)?;
                let rhs = self.expr_of(r_ref)?;
                let op = if bin == BinaryOp::Eq {
                    BinOp::StrictEq
                } else {
                    BinOp::StrictNe
                };
                return Ok(Some(jsast::binary(op, lhs, rhs)));
            }
        }

        // Case 2: `RawWaker::data` (`*const ()`) equality inside `Waker::will_wake` /
        // `Waker::clone_from` / `RawWaker::eq`.
        let is_zst_ptr = value::pointee_of(self.table, ty).is_some_and(|pt| self.table.is_zst(pt));
        if is_zst_ptr && self.is_raw_waker_data_field(l) && self.is_raw_waker_data_field(r) {
            let lhs = self.expr_of(l)?;
            let rhs = self.expr_of(r)?;
            let eq = super::super::ptr::RawPtrExpr::from_expr(lhs)
                .eq_plain_slot_or_ident(super::super::ptr::RawPtrExpr::from_expr(rhs), self);
            return Ok(Some(if bin == BinaryOp::Eq {
                eq
            } else {
                jsast::not(eq)
            }));
        }

        Ok(None)
    }

    /// Lowers `Discriminant(a) == Discriminant(b)` (and `!=`) on a `TypeofUnion` enum:
    /// 1. When all variants are pairwise-disjoint non-float JS primitives (`u32`/`i32`/`char`/
    ///    `bool`/`&str`/`null`) AND `result` solely guards a pure `PartialEq` diamond comparing
    ///    those same operands' payloads via `===`, emits `a === b` / `a !== b` directly (zero
    ///    `typeof` calls on the common mismatch path).
    /// 2. Otherwise, when every variant has a unique JS `typeof` tag (no `StringOrObject`, and
    ///    not both `Null` and `Object`), emits `typeof a === typeof b` / `typeof a !== typeof b`
    ///    instead of `(typeof a === ... ? 0 : 1) === (typeof b === ... ? 0 : 1)`.
    fn try_emit_fast_typeof_union_eq(
        &mut self,
        bin: BinaryOp,
        l: ValueId,
        r: ValueId,
        result: ValueId,
    ) -> Res<Option<Expr>> {
        use mires_jir_ssa::repr::Carrier;

        let Some((src_a, ty_a)) = self.typeof_union_discr_source(l) else {
            return Ok(None);
        };
        let Some((src_b, ty_b)) = self.typeof_union_discr_source(r) else {
            return Ok(None);
        };
        let enum_ty = self.table.peeled(ty_a);
        if enum_ty != self.table.peeled(ty_b) {
            return Ok(None);
        }
        if self.func.values[src_a.val()].carrier != Carrier::Baseline
            || self.func.values[src_b.val()].carrier != Carrier::Baseline
            || self.state.special_value(src_a.val()).is_some()
            || self.state.special_value(src_b.val()).is_some()
        {
            return Ok(None);
        }

        let js_op = if bin == BinaryOp::Eq {
            BinOp::StrictEq
        } else {
            BinOp::StrictNe
        };

        if let Some(tu) = self
            .table
            .enum_repr(enum_ty)
            .and_then(|repr| repr.typeof_union())
        {
            if super::super::rvalue::typeof_union_is_disjoint_non_float_primitives(
                self.table,
                enum_ty,
                tu,
                self.bstr_enabled(),
            ) && self
                .typeof_union_discr_cmp_guards_pure_eq(result, bin, src_a, src_b, enum_ty, tu)
            {
                let lhs = self.emit_typeof_union_src(src_a, enum_ty)?;
                let rhs = self.emit_typeof_union_src(src_b, enum_ty)?;
                return Ok(Some(jsast::binary(js_op, lhs, rhs)));
            }

            if super::super::rvalue::typeof_union_has_unique_typeof_tags(tu)
                && self.typeof_union_src_safe_for_standalone_typeof(l, src_a)
                && self.typeof_union_src_safe_for_standalone_typeof(r, src_b)
            {
                let lhs = self.emit_typeof_union_src(src_a, enum_ty)?;
                let rhs = self.emit_typeof_union_src(src_b, enum_ty)?;
                return Ok(Some(jsast::binary(
                    js_op,
                    jsast::unary(mires_jsast::jsast::UnOp::TypeOf, lhs),
                    jsast::unary(mires_jsast::jsast::UnOp::TypeOf, rhs),
                )));
            }
            return Ok(None);
        }

        // Extend `===` fusion to `NullNiche` over pairwise-disjoint non-null, non-float JS
        // primitives or `TypeofUnion` (`Option<Key>` over `{null, u32/i32, &str}`): ONLY when
        // `result` solely guards a pure structural `PartialEq` diamond (never standalone
        // `mem::discriminant` equality, where `Some(1)` and `Some(2)` share one discriminant).
        if let Some((none_variant, some_variant, some_field)) =
            super::super::rvalue::null_niche_of_disjoint_non_float_primitives(
                self.table,
                enum_ty,
                self.bstr_enabled(),
            )
        {
            if self.null_niche_discr_cmp_guards_pure_eq(
                result,
                bin,
                src_a,
                src_b,
                enum_ty,
                none_variant.as_u32(),
                some_variant.as_u32(),
                some_field,
            ) {
                let lhs = self.emit_typeof_union_src(src_a, enum_ty)?;
                let rhs = self.emit_typeof_union_src(src_b, enum_ty)?;
                return Ok(Some(jsast::binary(js_op, lhs, rhs)));
            }
        }

        Ok(None)
    }

    /// Follows zero-cost JS-identity `BorrowView` projections from `cur_ty`:
    /// - single-field transparent wrappers (`desc.js.transparent`), and
    /// - `NullNiche`/`SentinelNiche` `[Downcast(some_variant), Field(some_field)]` unwraps (whose
    ///   runtime JS representation on the `Some` arm IS the enum value itself).
    fn peel_identity_borrow_path(
        &self,
        mut cur_ty: TypeId,
        mut path: &[mires_jir_ssa::repr::Proj],
    ) -> Option<TypeId> {
        use mires_jir_ssa::repr::Proj;
        use mires_object::jir::types::SpecializedEnumRepr;

        while !path.is_empty() {
            let desc = self.table.get(cur_ty)?;
            if desc.js.is_indirect || desc.js.crosses_transparent_union {
                return None;
            }
            if let [Proj::Field { field, ty }, rest @ ..] = path {
                let tf = desc.js.transparent?;
                if tf.field.as_u32() != *field || tf.ty != *ty || tf.ty == cur_ty {
                    return None;
                }
                cur_ty = tf.ty;
                path = rest;
                continue;
            }
            if let [Proj::Downcast { variant }, Proj::Field { field, ty }, rest @ ..] = path {
                let peeled = self.table.peeled(cur_ty);
                let some_v = match self.table.enum_repr(peeled) {
                    Some(EnumRepr::Specialized(
                        SpecializedEnumRepr::NullNiche { some_variant, .. }
                        | SpecializedEnumRepr::SentinelNiche { some_variant, .. },
                    )) => some_variant,
                    _ => return None,
                };
                if some_v.as_u32() != *variant {
                    return None;
                }
                let variants = self.table.variants(peeled);
                let sv = variants.get(some_v.as_usize())?;
                let mut payload: Option<(u32, TypeId)> = None;
                for (idx, f) in sv.fields.iter().enumerate() {
                    if self.table.is_zst(f.ty) {
                        continue;
                    }
                    if payload.is_some() {
                        return None;
                    }
                    payload = Some((idx as u32, f.ty));
                }
                let (pf, pty) = payload?;
                if pf != *field || pty != *ty || self.table.is_indirect(pty) {
                    return None;
                }
                cur_ty = pty;
                path = rest;
                continue;
            }
            return None;
        }
        Some(cur_ty)
    }

    fn val_name_is_exclusive(&self, val: ValueId) -> bool {
        let Some(name) = self.name_of(val) else {
            return false;
        };
        for (v, _) in self.func.values.iter_enumerated() {
            if v != val && self.name_of(v) == Some(name) {
                return false;
            }
        }
        !self.plan.cell_names.values().any(|n| n == name)
            && !self.plan.copy_temps.iter().any(|n| n == name)
    }

    fn typeof_union_src_safe_for_standalone_typeof(
        &self,
        discr_val: ValueId,
        src: TypeofUnionDiscrSrc,
    ) -> bool {
        if self.is_inline(discr_val) {
            return true;
        }
        match src {
            TypeofUnionDiscrSrc::Value(root) => {
                self.func.params().contains(&root) || self.val_name_is_exclusive(root)
            }
            TypeofUnionDiscrSrc::RefDeref(_) => false,
        }
    }

    fn typeof_union_discr_source(&self, mut v: ValueId) -> Option<(TypeofUnionDiscrSrc, TypeId)> {
        use mires_jir_ssa::repr::Proj;
        use mires_object::jir::semantic::CastKind;

        let peel_identity_chain = |mut x: ValueId, require_non_inline: bool| -> Option<ValueId> {
            for _ in 0..4 {
                let can_step = match self.def_of(x).map(|d| &d.kind) {
                    Some(OpKind::Copy(inner) | OpKind::Move(inner)) => Some(*inner),
                    Some(OpKind::Field {
                        base,
                        variant,
                        field,
                    }) => {
                        let base_ty = self.func.values[*base].ty;
                        let field_ty = self.func.values[x].ty;
                        let proj_ok = match *variant {
                            None => self
                                .peel_identity_borrow_path(
                                    base_ty,
                                    &[Proj::Field {
                                        field: *field,
                                        ty: field_ty,
                                    }],
                                )
                                .is_some(),
                            Some(var) => self
                                .peel_identity_borrow_path(
                                    base_ty,
                                    &[
                                        Proj::Downcast { variant: var },
                                        Proj::Field {
                                            field: *field,
                                            ty: field_ty,
                                        },
                                    ],
                                )
                                .is_some(),
                        };
                        proj_ok.then_some(*base)
                    }
                    _ => None,
                };
                if let Some(next) = can_step {
                    if !require_non_inline || self.is_inline(x) || !self.is_inline(next) {
                        x = next;
                        continue;
                    }
                }
                break;
            }
            if require_non_inline && self.is_inline(x) {
                None
            } else {
                Some(x)
            }
        };
        for _ in 0..4 {
            let def = self.def_of(v)?;
            match &def.kind {
                OpKind::Copy(inner) | OpKind::Move(inner) => {
                    if !self.is_inline(v) && self.is_inline(*inner) {
                        return None;
                    }
                    v = *inner;
                }
                OpKind::Discriminant(base) => {
                    // Trace `Discriminant(base)` through JS-identity `Copy`/`Move` and
                    // transparent / `NullNiche` `Field` unwraps (including LICM-hoisted non-inline
                    // discriminants whose unwrapped source resolves to a bound non-inline local).
                    let base_ty = self.func.values[*base].ty;
                    let root = peel_identity_chain(*base, !self.is_inline(v))?;
                    return Some((TypeofUnionDiscrSrc::Value(root), base_ty));
                }
                OpKind::Intrinsic {
                    name, types, args, ..
                } if self.interns.str(*name) == Some("discriminant_value") => {
                    let &enum_ty = types.first()?;
                    let &orig_ptr_v = args.first()?;
                    let mut ptr_v = orig_ptr_v;
                    for _ in 0..4 {
                        let Some(pdef) = self.def_of(ptr_v) else {
                            break;
                        };
                        match &pdef.kind {
                            OpKind::Copy(inner)
                            | OpKind::Move(inner)
                            | OpKind::Cast {
                                kind: CastKind::Subtype,
                                v: inner,
                                ..
                            } => ptr_v = *inner,
                            OpKind::BorrowView {
                                root: Root::Value(inner),
                                path,
                                mutable: false,
                            } if matches!(path.as_slice(), [Proj::Deref]) => ptr_v = *inner,
                            _ => break,
                        }
                    }
                    // If `ptr_v` is an immutable `BorrowView(Value(val), path)` where `path` is
                    // empty or peels exclusively through JS-identity transparent / `NullNiche` /
                    // `SentinelNiche` projections (`[Downcast(Some), Field(0)]`), read `val`
                    // directly — including when `v` was LICM-hoisted out of a loop, provided `val`
                    // resolves to a bound non-inline SSA local.
                    if let Some(pdef) = self.def_of(ptr_v) {
                        if let OpKind::BorrowView {
                            root: Root::Value(val),
                            path,
                            mutable: false,
                        } = &pdef.kind
                        {
                            let val_ty = self.func.values[*val].ty;
                            if self
                                .peel_identity_borrow_path(val_ty, path)
                                .is_some_and(|reached| {
                                    self.table.peeled(reached) == self.table.peeled(enum_ty)
                                })
                            {
                                if !self.is_inline(v) {
                                    if let Some(root) = peel_identity_chain(*val, true) {
                                        return Some((TypeofUnionDiscrSrc::Value(root), enum_ty));
                                    }
                                    return None;
                                }
                                if !self.is_inline(ptr_v) || !self.is_inline(*val) {
                                    let root = peel_identity_chain(*val, false).unwrap_or(*val);
                                    return Some((TypeofUnionDiscrSrc::Value(root), enum_ty));
                                }
                            }
                            if let [Proj::Deref, rest @ ..] = path.as_slice() {
                                if let Some(pointee) = self.table.pointee(val_ty) {
                                    if self.peel_identity_borrow_path(pointee, rest).is_some_and(
                                        |reached| {
                                            self.table.peeled(reached) == self.table.peeled(enum_ty)
                                        },
                                    ) && self.is_inline(v)
                                        && !self.is_inline(*val)
                                    {
                                        return Some((
                                            TypeofUnionDiscrSrc::RefDeref(*val),
                                            enum_ty,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    if self.is_inline(v) && !self.is_inline(orig_ptr_v) {
                        return Some((TypeofUnionDiscrSrc::RefDeref(orig_ptr_v), enum_ty));
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    fn emit_typeof_union_src(&mut self, src: TypeofUnionDiscrSrc, enum_ty: TypeId) -> Res<Expr> {
        match src {
            TypeofUnionDiscrSrc::Value(v) => self.expr_of(v),
            TypeofUnionDiscrSrc::RefDeref(ptr_v) => {
                let ptr = self.expr_of(ptr_v)?;
                Ok(self.deref_read_val(enum_ty, ptr, Some(ptr_v)))
            }
        }
    }

    /// Returns `true` when `cmp_val` (`Discriminant(a) == Discriminant(b)` or `!=`) is ONLY used
    /// as the scrutinee of a `Switch` whose mismatch arm immediately produces `false` (for `==`)
    /// or `true` (for `!=`), and whose matching arm purely compares `a` and `b`'s payloads via
    /// `==`/`!=`/`StrEq`/`StrNe` (or `true`/`false` for a `Null` unit variant) on every variant.
    #[expect(
        clippy::too_many_lines,
        reason = "fail-closed structural verifier proving TypeofUnion discriminant check solely guards a pure PartialEq diamond"
    )]
    fn typeof_union_discr_cmp_guards_pure_eq(
        &self,
        cmp_val: ValueId,
        bin: BinaryOp,
        src_a: TypeofUnionDiscrSrc,
        src_b: TypeofUnionDiscrSrc,
        enum_ty: TypeId,
        tu: mires_object::jir::types::TypeofUnionRepr,
    ) -> bool {
        use mires_jir_ssa::repr::{RBlockId, RTerm};
        use mires_object::jir::semantic::{CallSemantic, ConstTree, DropGlue, StandardOperation};
        use mires_object::jir::types::TypeofTag;

        // Verify `cmp_val` has exactly ONE use in the entire function: the `Switch` scrutinee
        // of its own block.
        let mut switch_bb: Option<RBlockId> = None;
        let mut total_uses = 0usize;
        for (bb, block) in self.func.blocks.iter_enumerated() {
            for op in block.all_ops() {
                op.kind.for_each_use(|u| {
                    if u == cmp_val {
                        total_uses += 1;
                    }
                });
            }
            block.term.for_each_use(|u| {
                if u == cmp_val {
                    total_uses += 1;
                }
            });
            if matches!(block.term, RTerm::Switch { scrut, .. } if scrut == cmp_val) {
                switch_bb = Some(bb);
            }
        }
        if total_uses != 1 {
            return false;
        }
        let Some(bb0) = switch_bb else {
            return false;
        };
        let RTerm::Switch { cases, default, .. } = &self.func.blocks[bb0].term else {
            return false;
        };
        if cases.len() != 1 {
            return false;
        }
        let c0 = &cases[0];
        let (mismatch_target, match_target) = match (bin, c0.value) {
            (BinaryOp::Eq, 0) => (&c0.target, default),
            (BinaryOp::Eq, 1) => (default, &c0.target),
            (BinaryOp::Ne, 0) => (default, &c0.target),
            (BinaryOp::Ne, 1) => (&c0.target, default),
            _ => return false,
        };
        if !match_target.args.is_empty() {
            return false;
        }
        let mismatch_bool = bin == BinaryOp::Ne;
        let expected_bin = if bin == BinaryOp::Eq {
            BinaryOp::Eq
        } else {
            BinaryOp::Ne
        };

        let const_bool_of = |v: ValueId| -> Option<bool> {
            match self.def_of(v)?.kind {
                OpKind::Const(ConstTree::Scalar { bits, .. }) => Some(bits != 0),
                _ => None,
            }
        };

        // Resolve where the mismatch arm exits: `Return(const)`, `Goto(join, [const])`, or a
        // direct-branch mismatch block `DirectBranch(false_bb)` (e.g. an inlined `is_match`
        // guard where `else` branches straight to `break f` while the match arm checks `n === f`
        // and branches to that same `false_bb` on failure).
        #[derive(Clone, Copy, Eq, PartialEq)]
        enum ExitKind {
            Return,
            GotoJoin(RBlockId),
            DirectBranch(RBlockId),
        }
        let follow_empty_goto = |mut bb: RBlockId| -> RBlockId {
            for _ in 0..4 {
                let blk = &self.func.blocks[bb];
                if !blk.plain_ops.iter().all(|op| {
                    matches!(
                        op.kind,
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                    )
                }) {
                    break;
                }
                if let RTerm::Goto(t) = &blk.term {
                    if t.args.is_empty() && t.block != bb {
                        bb = t.block;
                        continue;
                    }
                }
                break;
            }
            bb
        };
        let mismatch_exit = if !mismatch_target.args.is_empty() {
            if mismatch_target.args.len() != 1
                || const_bool_of(mismatch_target.args[0]) != Some(mismatch_bool)
            {
                return false;
            }
            ExitKind::GotoJoin(mismatch_target.block)
        } else {
            let mb = &self.func.blocks[mismatch_target.block];
            let pure_const_block = mb.plain_ops.iter().all(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(_)
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                )
            });
            match &mb.term {
                RTerm::Return(Some(v))
                    if pure_const_block && const_bool_of(*v) == Some(mismatch_bool) =>
                {
                    ExitKind::Return
                }
                RTerm::Goto(t)
                    if pure_const_block
                        && t.args.len() == 1
                        && const_bool_of(t.args[0]) == Some(mismatch_bool) =>
                {
                    ExitKind::GotoJoin(t.block)
                }
                _ => ExitKind::DirectBranch(follow_empty_goto(mismatch_target.block)),
            }
        };

        // Helper: trace a value to `src_a` or `src_b` (through `Copy`/`Move`/`Subtype`/`Deref`/
        // `Field`, peeling JS-identity transparent and `NullNiche`/`SentinelNiche` wrappers).
        let matches_src = |mut v: ValueId,
                           src: TypeofUnionDiscrSrc,
                           variant: Option<u32>|
         -> bool {
            use mires_jir_ssa::repr::Proj;
            use mires_object::jir::semantic::CastKind;

            let mut saw_field = false;
            for _ in 0..12 {
                match src {
                    TypeofUnionDiscrSrc::Value(target) if v == target => {
                        return variant.is_none() || saw_field;
                    }
                    _ => {}
                }
                let Some(def) = self.def_of(v) else {
                    return false;
                };
                match &def.kind {
                    OpKind::Copy(inner)
                    | OpKind::Move(inner)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: inner,
                        ..
                    } => v = *inner,
                    OpKind::Field {
                        base,
                        variant: fv,
                        field,
                    } => {
                        if !saw_field {
                            if let Some(want_v) = variant {
                                let want_fi = tu
                                    .variant(mires_object::jir::types::VariantIdx(want_v))
                                    .and_then(|tv| tv.field_idx())
                                    .map(|fi| fi.as_u32());
                                if *fv == Some(want_v)
                                    && want_fi == Some(*field)
                                    && self.table.peeled(self.func.values[*base].ty) == enum_ty
                                {
                                    saw_field = true;
                                    v = *base;
                                    continue;
                                }
                            }
                        }
                        // Allow peeling a transparent or `NullNiche`/`SentinelNiche` identity
                        // `Field` wrapper above `enum_ty` (e.g. `Option<Key>.Some.0`).
                        let base_ty = self.func.values[*base].ty;
                        let field_ty = self.func.values[v].ty;
                        let id_step = match fv {
                            None => self.peel_identity_borrow_path(
                                base_ty,
                                &[Proj::Field {
                                    field: *field,
                                    ty: field_ty,
                                }],
                            ),
                            Some(dv) => self.peel_identity_borrow_path(
                                base_ty,
                                &[
                                    Proj::Downcast { variant: *dv },
                                    Proj::Field {
                                        field: *field,
                                        ty: field_ty,
                                    },
                                ],
                            ),
                        };
                        if id_step.is_some() {
                            v = *base;
                            continue;
                        }
                        return false;
                    }
                    OpKind::Deref(ptr) => {
                        let mut cur_ptr = *ptr;
                        let mut resolved_val: Option<ValueId> = None;
                        for _ in 0..6 {
                            if let TypeofUnionDiscrSrc::RefDeref(target_ptr) = src {
                                if cur_ptr == target_ptr {
                                    return variant.is_none() || saw_field;
                                }
                            }
                            let Some(pdef) = self.def_of(cur_ptr) else {
                                return false;
                            };
                            match &pdef.kind {
                                OpKind::Copy(inner)
                                | OpKind::Move(inner)
                                | OpKind::Cast {
                                    kind: CastKind::Subtype,
                                    v: inner,
                                    ..
                                } => cur_ptr = *inner,
                                OpKind::BorrowView {
                                    root: Root::Value(base),
                                    path,
                                    mutable: false,
                                } => {
                                    if path.is_empty() {
                                        resolved_val = Some(*base);
                                        break;
                                    }
                                    if matches!(path.as_slice(), [Proj::Deref]) {
                                        cur_ptr = *base;
                                        continue;
                                    }
                                    if !saw_field {
                                        if let (
                                            Some(want_v),
                                            [Proj::Deref, Proj::Downcast { variant: dv, .. }, Proj::Field { field: pf, .. }],
                                        ) = (variant, path.as_slice())
                                        {
                                            let want_fi = tu
                                                .variant(mires_object::jir::types::VariantIdx(
                                                    want_v,
                                                ))
                                                .and_then(|tv| tv.field_idx())
                                                .map(|fi| fi.as_u32());
                                            if *dv == want_v && want_fi == Some(*pf) {
                                                saw_field = true;
                                                cur_ptr = *base;
                                                continue;
                                            }
                                        }
                                        if let (
                                            Some(want_v),
                                            [prefix @ .., Proj::Downcast { variant: dv, .. }, Proj::Field { field: pf, .. }],
                                        ) = (variant, path.as_slice())
                                        {
                                            let want_fi = tu
                                                .variant(mires_object::jir::types::VariantIdx(
                                                    want_v,
                                                ))
                                                .and_then(|tv| tv.field_idx())
                                                .map(|fi| fi.as_u32());
                                            if *dv == want_v
                                                && want_fi == Some(*pf)
                                                && self
                                                    .peel_identity_borrow_path(
                                                        self.func.values[*base].ty,
                                                        prefix,
                                                    )
                                                    .is_some_and(|r| {
                                                        self.table.peeled(r) == enum_ty
                                                    })
                                            {
                                                saw_field = true;
                                                resolved_val = Some(*base);
                                                break;
                                            }
                                        }
                                    }
                                    if (variant.is_none() || saw_field)
                                        && self
                                            .peel_identity_borrow_path(
                                                self.func.values[*base].ty,
                                                path,
                                            )
                                            .is_some()
                                    {
                                        resolved_val = Some(*base);
                                        break;
                                    }
                                    return false;
                                }
                                _ => return false,
                            }
                        }
                        if let Some(next_v) = resolved_val {
                            v = next_v;
                            continue;
                        }
                        return false;
                    }
                    _ => return false,
                }
            }
            false
        };

        let switch_mismatches_to =
            |sw_bb: RBlockId, expected_scrut: ValueId, false_bb: RBlockId| -> bool {
                let RTerm::Switch {
                    scrut,
                    cases: sc,
                    default: sd,
                    ..
                } = &self.func.blocks[sw_bb].term
                else {
                    return false;
                };
                if *scrut != expected_scrut || sc.len() != 1 {
                    return false;
                }
                let sc0 = &sc[0];
                let mismatch_arm = match (mismatch_bool, sc0.value) {
                    (false, 0) | (true, 1) => &sc0.target,
                    (false, 1) | (true, 0) => sd,
                    _ => return false,
                };
                mismatch_arm.args.is_empty() && follow_empty_goto(mismatch_arm.block) == false_bb
            };

        let is_pure_arm_eq = |arm_bb: RBlockId, variant: Option<u32>| -> bool {
            let blk = &self.func.blocks[arm_bb];
            let yielded = match (&blk.term, mismatch_exit) {
                (RTerm::Return(Some(v)), ExitKind::Return) => *v,
                (RTerm::Goto(t), ExitKind::GotoJoin(join))
                    if t.block == join && t.args.len() == 1 =>
                {
                    t.args[0]
                }
                (RTerm::Switch { scrut, .. }, ExitKind::DirectBranch(false_bb))
                    if switch_mismatches_to(arm_bb, *scrut, false_bb) =>
                {
                    *scrut
                }
                (RTerm::Goto(t), ExitKind::DirectBranch(false_bb))
                    if t.args.len() == 1
                        && self.func.blocks[t.block].params.len() == 1
                        && self.func.blocks[t.block].plain_ops.iter().all(|op| {
                            matches!(
                                op.kind,
                                OpKind::Drop {
                                    glue: DropGlue::None,
                                    ..
                                }
                            )
                        })
                        && switch_mismatches_to(
                            t.block,
                            self.func.blocks[t.block].params[0],
                            false_bb,
                        ) =>
                {
                    t.args[0]
                }
                _ => return false,
            };
            // Every op in the arm must be pure (no writes, throws, or arbitrary calls).
            for op in &blk.plain_ops {
                match &op.kind {
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast {
                        kind: mires_object::jir::semantic::CastKind::Subtype,
                        ..
                    }
                    | OpKind::Field { .. }
                    | OpKind::Deref(_)
                    | OpKind::BorrowView { mutable: false, .. }
                    | OpKind::Binary {
                        op: BinaryOp::Eq | BinaryOp::Ne,
                        ..
                    }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(StandardOperation::StrEq | StandardOperation::BstrEq),
                        ..
                    } => {}
                    _ => return false,
                }
            }
            if let Some(v_idx) = variant {
                if tu
                    .variant(mires_object::jir::types::VariantIdx(v_idx))
                    .is_some_and(|tv| tv.tag == TypeofTag::Null)
                {
                    return const_bool_of(yielded) == Some(!mismatch_bool);
                }
            }
            let Some(ydef) = self.def_of(yielded) else {
                return false;
            };
            match &ydef.kind {
                OpKind::Binary {
                    op: b,
                    l: al,
                    r: ar,
                    ..
                } if *b == expected_bin => {
                    (matches_src(*al, src_a, variant) && matches_src(*ar, src_b, variant))
                        || (matches_src(*al, src_b, variant) && matches_src(*ar, src_a, variant))
                }
                OpKind::Call {
                    args,
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } if args.len() == 2
                    && matches!(std_op, StandardOperation::StrEq | StandardOperation::BstrEq)
                    && expected_bin == BinaryOp::Eq =>
                {
                    (matches_src(args[0], src_a, variant) && matches_src(args[1], src_b, variant))
                        || (matches_src(args[0], src_b, variant)
                            && matches_src(args[1], src_a, variant))
                }
                _ => false,
            }
        };

        // Case A: `match_target.block` directly computes `a == b` (already collapsed).
        if is_pure_arm_eq(match_target.block, None) {
            return true;
        }

        // Case B: `match_target.block` switches on `Discriminant(a)` (or `Discriminant(b)`) and
        // every variant arm purely computes `a_payload == b_payload` (or `true` for `Null`).
        let mb = &self.func.blocks[match_target.block];
        if !mb.plain_ops.iter().all(|op| {
            matches!(
                op.kind,
                OpKind::Discriminant(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast {
                        kind: mires_object::jir::semantic::CastKind::Subtype,
                        ..
                    }
                    | OpKind::Deref(_)
                    | OpKind::BorrowView { mutable: false, .. }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
            ) || matches!(
                &op.kind,
                OpKind::Intrinsic { name, .. }
                    if self.interns.str(*name) == Some("discriminant_value")
            )
        }) {
            return false;
        }
        let RTerm::Switch {
            scrut,
            cases: m_cases,
            default: m_def,
            ..
        } = &mb.term
        else {
            return false;
        };
        let Some((sw_src, sw_ty)) = self.typeof_union_discr_source(*scrut) else {
            return false;
        };
        if self.table.peeled(sw_ty) != enum_ty || (sw_src != src_a && sw_src != src_b) {
            return false;
        }
        let mut covered = 0u8;
        for c in m_cases {
            if !c.target.args.is_empty() {
                return false;
            }
            let Some(v_idx) = self.typeof_union_variant_for_discr(enum_ty, c.value) else {
                return false;
            };
            if !is_pure_arm_eq(c.target.block, Some(v_idx)) {
                return false;
            }
            covered |= 1u8 << v_idx;
        }
        let all_mask = (1u8 << tu.len()) - 1;
        let remaining = all_mask & !covered;
        if remaining == 0 {
            return matches!(self.func.blocks[m_def.block].term, RTerm::Unreachable);
        }
        if remaining.count_ones() == 1 && m_def.args.is_empty() {
            let v_idx = remaining.trailing_zeros();
            return is_pure_arm_eq(m_def.block, Some(v_idx));
        }
        false
    }

    /// Structural verifier for `Discriminant(opt_a) == Discriminant(opt_b)` (or `!=`) on a
    /// `NullNiche` enum whose payload is a disjoint non-null non-float primitive or `TypeofUnion`:
    /// returns `true` iff `cmp_val` solely guards a pure structural `PartialEq` diamond whose
    /// `none_variant` arm yields `!mismatch_bool` and whose `some_variant` arm purely compares the
    /// unwrapped payloads (either directly via `==`/`!=`/`StrEq`/`BstrEq` or via an inner
    /// `TypeofUnion` `PartialEq` diamond on those same unwrapped payloads).
    #[expect(
        clippy::too_many_arguments,
        reason = "fail-closed structural verifier for NullNiche(TypeofUnion | primitive) PartialEq diamonds"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies single-use Switch, mismatch exit, none arm, and some-arm payload equality or nested TypeofUnion diamond"
    )]
    fn null_niche_discr_cmp_guards_pure_eq(
        &self,
        cmp_val: ValueId,
        bin: BinaryOp,
        src_a: TypeofUnionDiscrSrc,
        src_b: TypeofUnionDiscrSrc,
        enum_ty: TypeId,
        none_variant: u32,
        some_variant: u32,
        some_field: u32,
    ) -> bool {
        use mires_jir_ssa::repr::{RBlockId, RTerm};
        use mires_object::jir::semantic::{CallSemantic, ConstTree, DropGlue, StandardOperation};

        let mut switch_bb: Option<RBlockId> = None;
        let mut total_uses = 0usize;
        for (bb, block) in self.func.blocks.iter_enumerated() {
            for op in block.all_ops() {
                op.kind.for_each_use(|u| {
                    if u == cmp_val {
                        total_uses += 1;
                    }
                });
            }
            block.term.for_each_use(|u| {
                if u == cmp_val {
                    total_uses += 1;
                }
            });
            if matches!(block.term, RTerm::Switch { scrut, .. } if scrut == cmp_val) {
                switch_bb = Some(bb);
            }
        }
        if total_uses != 1 {
            return false;
        }
        let Some(bb0) = switch_bb else {
            return false;
        };
        let RTerm::Switch { cases, default, .. } = &self.func.blocks[bb0].term else {
            return false;
        };
        if cases.len() != 1 {
            return false;
        }
        let c0 = &cases[0];
        let (mismatch_target, match_target) = match (bin, c0.value) {
            (BinaryOp::Eq, 0) => (&c0.target, default),
            (BinaryOp::Eq, 1) => (default, &c0.target),
            (BinaryOp::Ne, 0) => (default, &c0.target),
            (BinaryOp::Ne, 1) => (&c0.target, default),
            _ => return false,
        };
        if !match_target.args.is_empty() {
            return false;
        }
        let mismatch_bool = bin == BinaryOp::Ne;
        let expected_bin = if bin == BinaryOp::Eq {
            BinaryOp::Eq
        } else {
            BinaryOp::Ne
        };
        let const_bool_of = |v: ValueId| -> Option<bool> {
            match self.def_of(v)?.kind {
                OpKind::Const(ConstTree::Scalar { bits, .. }) => Some(bits != 0),
                _ => None,
            }
        };

        #[derive(Clone, Copy, Eq, PartialEq)]
        enum ExitKind {
            Return,
            GotoJoin(RBlockId),
            DirectBranch(RBlockId),
        }
        let follow_empty_goto = |mut bb: RBlockId| -> RBlockId {
            for _ in 0..4 {
                let blk = &self.func.blocks[bb];
                if !blk.plain_ops.iter().all(|op| {
                    matches!(
                        op.kind,
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                    )
                }) {
                    break;
                }
                if let RTerm::Goto(t) = &blk.term {
                    if t.args.is_empty() && t.block != bb {
                        bb = t.block;
                        continue;
                    }
                }
                break;
            }
            bb
        };
        let switch_mismatches_to =
            |sw_bb: RBlockId, expected_scrut: ValueId, false_bb: RBlockId| -> bool {
                let RTerm::Switch {
                    scrut,
                    cases: sc,
                    default: sd,
                    ..
                } = &self.func.blocks[sw_bb].term
                else {
                    return false;
                };
                if *scrut != expected_scrut || sc.len() != 1 {
                    return false;
                }
                let sc0 = &sc[0];
                let mismatch_arm = match (mismatch_bool, sc0.value) {
                    (false, 0) | (true, 1) => &sc0.target,
                    (false, 1) | (true, 0) => sd,
                    _ => return false,
                };
                mismatch_arm.args.is_empty() && follow_empty_goto(mismatch_arm.block) == false_bb
            };
        let mismatch_exit = if !mismatch_target.args.is_empty() {
            if mismatch_target.args.len() != 1
                || const_bool_of(mismatch_target.args[0]) != Some(mismatch_bool)
            {
                return false;
            }
            ExitKind::GotoJoin(mismatch_target.block)
        } else {
            let mb = &self.func.blocks[mismatch_target.block];
            let pure_const_block = mb.plain_ops.iter().all(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(_)
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                )
            });
            match &mb.term {
                RTerm::Return(Some(v))
                    if pure_const_block && const_bool_of(*v) == Some(mismatch_bool) =>
                {
                    ExitKind::Return
                }
                RTerm::Goto(t)
                    if pure_const_block
                        && t.args.len() == 1
                        && const_bool_of(t.args[0]) == Some(mismatch_bool) =>
                {
                    ExitKind::GotoJoin(t.block)
                }
                _ => ExitKind::DirectBranch(follow_empty_goto(mismatch_target.block)),
            }
        };

        // Match block must switch on `Discriminant(opt_a)` or `Discriminant(opt_b)` with
        // separate `none_variant` and `some_variant` arms.
        let mb = &self.func.blocks[match_target.block];
        if !mb.plain_ops.iter().all(|op| {
            matches!(
                op.kind,
                OpKind::Discriminant(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast {
                        kind: mires_object::jir::semantic::CastKind::Subtype,
                        ..
                    }
                    | OpKind::Deref(_)
                    | OpKind::BorrowView { mutable: false, .. }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
            ) || matches!(
                &op.kind,
                OpKind::Intrinsic { name, .. }
                    if self.interns.str(*name) == Some("discriminant_value")
            )
        }) {
            return false;
        }
        let RTerm::Switch {
            scrut,
            cases: m_cases,
            default: m_def,
            ..
        } = &mb.term
        else {
            return false;
        };
        let Some((sw_src, sw_ty)) = self.typeof_union_discr_source(*scrut) else {
            return false;
        };
        if self.table.peeled(sw_ty) != enum_ty || (sw_src != src_a && sw_src != src_b) {
            return false;
        }
        let mut none_bb: Option<RBlockId> = None;
        let mut some_bb: Option<RBlockId> = None;
        for c in m_cases {
            if !c.target.args.is_empty() {
                return false;
            }
            let Some(v_idx) = self.typeof_union_variant_for_discr(enum_ty, c.value) else {
                return false;
            };
            if v_idx == none_variant {
                none_bb = Some(c.target.block);
            } else if v_idx == some_variant {
                some_bb = Some(c.target.block);
            } else {
                return false;
            }
        }
        if none_bb.is_none() && m_def.args.is_empty() {
            none_bb = Some(m_def.block);
        } else if some_bb.is_none() && m_def.args.is_empty() {
            some_bb = Some(m_def.block);
        }
        let (Some(none_bb), Some(some_bb)) = (none_bb, some_bb) else {
            return false;
        };

        // Verify `none_bb` purely yields `!mismatch_bool` (or branches directly past `false_bb`).
        let nb = &self.func.blocks[none_bb];
        let none_ok = match mismatch_exit {
            ExitKind::Return | ExitKind::GotoJoin(_) => {
                nb.plain_ops.iter().all(|op| {
                    matches!(
                        op.kind,
                        OpKind::Const(_)
                            | OpKind::Copy(_)
                            | OpKind::Move(_)
                            | OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            }
                    )
                }) && match (&nb.term, mismatch_exit) {
                    (RTerm::Return(Some(v)), ExitKind::Return) => {
                        const_bool_of(*v) == Some(!mismatch_bool)
                    }
                    (RTerm::Goto(t), ExitKind::GotoJoin(join))
                        if t.block == join && t.args.len() == 1 =>
                    {
                        const_bool_of(t.args[0]) == Some(!mismatch_bool)
                    }
                    _ => false,
                }
            }
            ExitKind::DirectBranch(false_bb) => {
                let nb_pure_const = nb.plain_ops.iter().all(|op| {
                    matches!(
                        op.kind,
                        OpKind::Const(_)
                            | OpKind::Copy(_)
                            | OpKind::Move(_)
                            | OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            }
                    )
                });
                match &nb.term {
                    RTerm::Goto(t)
                        if nb_pure_const
                            && t.args.len() == 1
                            && const_bool_of(t.args[0]) == Some(!mismatch_bool)
                            && self.func.blocks[t.block].params.len() == 1
                            && self.func.blocks[t.block].plain_ops.iter().all(|op| {
                                matches!(
                                    op.kind,
                                    OpKind::Drop {
                                        glue: DropGlue::None,
                                        ..
                                    }
                                )
                            })
                            && switch_mismatches_to(
                                t.block,
                                self.func.blocks[t.block].params[0],
                                false_bb,
                            ) =>
                    {
                        true
                    }
                    _ => follow_empty_goto(none_bb) != false_bb,
                }
            }
        };
        if !none_ok {
            return false;
        }

        // Helper: peel pure `Copy`/`Move`/`Subtype` aliases on a value.
        let peel_simple = |mut x: ValueId| -> ValueId {
            for _ in 0..6 {
                let Some(def) = self.def_of(x) else {
                    break;
                };
                match def.kind {
                    OpKind::Copy(inner)
                    | OpKind::Move(inner)
                    | OpKind::Cast {
                        kind: mires_object::jir::semantic::CastKind::Subtype,
                        v: inner,
                        ..
                    } => x = inner,
                    _ => break,
                }
            }
            x
        };
        // Helper: trace a value to the unwrapped `some_variant`/`some_field` payload of `src`.
        let matches_unwrapped = |mut v: ValueId, src: TypeofUnionDiscrSrc| -> bool {
            let src_peeled = match src {
                TypeofUnionDiscrSrc::Value(t) => TypeofUnionDiscrSrc::Value(peel_simple(t)),
                TypeofUnionDiscrSrc::RefDeref(p) => TypeofUnionDiscrSrc::RefDeref(peel_simple(p)),
            };
            let mut saw_unwrap = false;
            for _ in 0..8 {
                if saw_unwrap {
                    if let TypeofUnionDiscrSrc::Value(target) = src_peeled {
                        if v == target || peel_simple(v) == target {
                            return true;
                        }
                    }
                }
                let Some(def) = self.def_of(v) else {
                    return false;
                };
                match &def.kind {
                    OpKind::Copy(inner)
                    | OpKind::Move(inner)
                    | OpKind::Cast {
                        kind: mires_object::jir::semantic::CastKind::Subtype,
                        v: inner,
                        ..
                    } => v = *inner,
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } if !saw_unwrap && *variant == Some(some_variant) && *field == some_field => {
                        saw_unwrap = true;
                        v = *base;
                    }
                    OpKind::Deref(ptr) => {
                        if let TypeofUnionDiscrSrc::RefDeref(target_ptr) = src_peeled {
                            if saw_unwrap && (*ptr == target_ptr || peel_simple(*ptr) == target_ptr)
                            {
                                return true;
                            }
                        }
                        if let Some(pdef) = self.def_of(*ptr) {
                            if let OpKind::BorrowView {
                                root: Root::Value(base),
                                path,
                                mutable: false,
                            } = &pdef.kind
                            {
                                if path.is_empty() {
                                    v = *base;
                                    continue;
                                }
                                if !saw_unwrap
                                    && matches!(
                                        path.as_slice(),
                                        [
                                            mires_jir_ssa::repr::Proj::Downcast { variant: dv },
                                            mires_jir_ssa::repr::Proj::Field { field: pf, .. }
                                        ] if *dv == some_variant && *pf == some_field
                                    )
                                {
                                    saw_unwrap = true;
                                    v = *base;
                                    continue;
                                }
                                if !saw_unwrap
                                    && matches!(
                                        path.as_slice(),
                                        [
                                            mires_jir_ssa::repr::Proj::Deref,
                                            mires_jir_ssa::repr::Proj::Downcast { variant: dv },
                                            mires_jir_ssa::repr::Proj::Field { field: pf, .. }
                                        ] if *dv == some_variant && *pf == some_field
                                    )
                                {
                                    if let TypeofUnionDiscrSrc::RefDeref(target_ptr) = src_peeled {
                                        if *base == target_ptr || peel_simple(*base) == target_ptr {
                                            return true;
                                        }
                                    }
                                }
                            }
                        }
                        return false;
                    }
                    _ => return false,
                }
            }
            false
        };

        let sb = &self.func.blocks[some_bb];
        if !sb.plain_ops.iter().all(|op| {
            matches!(
                op.kind,
                OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast {
                        kind: mires_object::jir::semantic::CastKind::Subtype,
                        ..
                    }
                    | OpKind::Field { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::Deref(_)
                    | OpKind::BorrowView { mutable: false, .. }
                    | OpKind::Binary {
                        op: BinaryOp::Eq | BinaryOp::Ne,
                        ..
                    }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
            ) || matches!(
                &op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(
                        StandardOperation::StrEq | StandardOperation::BstrEq
                    ),
                    ..
                }
            ) || matches!(
                &op.kind,
                OpKind::Intrinsic { name, .. }
                    if self.interns.str(*name) == Some("discriminant_value")
            )
        }) {
            return false;
        }

        // Case 1: `some_bb` directly yields `unwrapped_a == unwrapped_b` (primitive or collapsed).
        let direct_yielded = match (&sb.term, mismatch_exit) {
            (RTerm::Return(Some(v)), ExitKind::Return) => Some(*v),
            (RTerm::Goto(t), ExitKind::GotoJoin(join)) if t.block == join && t.args.len() == 1 => {
                Some(t.args[0])
            }
            (RTerm::Switch { scrut, .. }, ExitKind::DirectBranch(false_bb))
                if switch_mismatches_to(some_bb, *scrut, false_bb) =>
            {
                Some(*scrut)
            }
            (RTerm::Goto(t), ExitKind::DirectBranch(false_bb))
                if t.args.len() == 1
                    && self.func.blocks[t.block].params.len() == 1
                    && self.func.blocks[t.block].plain_ops.iter().all(|op| {
                        matches!(
                            op.kind,
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            }
                        )
                    })
                    && switch_mismatches_to(
                        t.block,
                        self.func.blocks[t.block].params[0],
                        false_bb,
                    ) =>
            {
                Some(t.args[0])
            }
            _ => None,
        };
        if let Some(y) = direct_yielded {
            let Some(ydef) = self.def_of(y) else {
                return false;
            };
            let direct_ok = match &ydef.kind {
                OpKind::Binary {
                    op: b,
                    l: al,
                    r: ar,
                    ..
                } if *b == expected_bin => {
                    (matches_unwrapped(*al, src_a) && matches_unwrapped(*ar, src_b))
                        || (matches_unwrapped(*al, src_b) && matches_unwrapped(*ar, src_a))
                }
                OpKind::Call {
                    args,
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } if args.len() == 2
                    && matches!(std_op, StandardOperation::StrEq | StandardOperation::BstrEq)
                    && expected_bin == BinaryOp::Eq =>
                {
                    (matches_unwrapped(args[0], src_a) && matches_unwrapped(args[1], src_b))
                        || (matches_unwrapped(args[0], src_b) && matches_unwrapped(args[1], src_a))
                }
                _ => false,
            };
            if direct_ok {
                return true;
            }
        }

        // Case 2: `some_bb` switches on an inner `TypeofUnion` `Discriminant(ua) == Discriminant(ub)`
        // that itself guards a pure `PartialEq` diamond over `ua` and `ub` (e.g. `Option<Key>`).
        let RTerm::Switch { scrut, .. } = sb.term else {
            return false;
        };
        let Some(sdef) = self.def_of(scrut) else {
            return false;
        };
        let OpKind::Binary {
            op: inner_bin,
            l: il,
            r: ir,
            ..
        } = sdef.kind
        else {
            return false;
        };
        if inner_bin != expected_bin {
            return false;
        }
        let Some((in_a, in_ty_a)) = self.typeof_union_discr_source(il) else {
            return false;
        };
        let Some((in_b, in_ty_b)) = self.typeof_union_discr_source(ir) else {
            return false;
        };
        let inner_ty = self.table.peeled(in_ty_a);
        if inner_ty != self.table.peeled(in_ty_b) {
            return false;
        }
        let Some(inner_tu) = self
            .table
            .enum_repr(inner_ty)
            .and_then(|repr| repr.typeof_union())
        else {
            return false;
        };
        let matches_inner_src = |in_src: TypeofUnionDiscrSrc, opt_src: TypeofUnionDiscrSrc| {
            in_src == opt_src || matches_unwrapped(in_src.val(), opt_src)
        };
        let unwrapped_match = (matches_inner_src(in_a, src_a) && matches_inner_src(in_b, src_b))
            || (matches_inner_src(in_a, src_b) && matches_inner_src(in_b, src_a));
        unwrapped_match
            && self.typeof_union_discr_cmp_guards_pure_eq(
                scrut, inner_bin, in_a, in_b, inner_ty, inner_tu,
            )
    }

    fn typeof_union_variant_for_discr(&self, enum_ty: TypeId, raw_case: u128) -> Option<u32> {
        let variants = self.table.variants(enum_ty);
        for (idx, v) in variants.iter().enumerate() {
            if v.logical_discr as u128 == raw_case {
                return Some(idx as u32);
            }
        }
        None
    }

    /// Direct unboxed lowering for `StandardOperation::NativeRcDeref` and
    /// `OpKind::NativeRc(NativeRcAction::Deref { .. })` on sized indirect `NativeRc` payloads
    /// (`{ $rc, $wc, $v }`, intrusive `{ $rc, $wc, ...fields }`, or `CountFree`) when the `&Rc<T>`
    /// receiver is either:
    /// 1. An immutable `BorrowView(Value(val), path)` with an identity path (`[]`, transparent
    ///    field, or `NullNiche`/`SentinelNiche` `[Downcast(Some), Field(0)]`), emitting `val.$v`
    ///    (or `val` for intrusive/`CountFree`) with zero `[val]` cell box or `{ $b, $o }` slot
    ///    allocation; or
    /// 2. An inline single-use World-1 `Slot` `Offset(base_ptr, idx)` (optionally wrapped in
    ///    `[Proj::Deref, ...identity]`), emitting `base_ptr.$b[base_ptr.$o + idx].$v` without
    ///    allocating `{ $b, $o }`.
    fn try_emit_direct_native_rc_deref(&mut self, op: &Op, out: &mut Vec<Stmt>) -> Res<bool> {
        use mires_jir_ssa::repr::{NativeRcAction, NativeRcTier, Proj};
        use mires_object::jir::semantic::{CallSemantic, CastKind, StandardOperation};
        use mires_object::jir::types::PointerForm;

        let (recv, committed_tier_and_pointee): (ValueId, Option<(NativeRcTier, TypeId)>) =
            match &op.kind {
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                    args,
                    ..
                } => {
                    let [recv] = args.as_slice() else {
                        return Ok(false);
                    };
                    (*recv, None)
                }
                OpKind::NativeRc(rc) => {
                    let NativeRcAction::Deref { recv } = rc.action else {
                        return Ok(false);
                    };
                    (recv, Some((rc.meta.tier, rc.meta.pointee_ty)))
                }
                _ => return Ok(false),
            };
        let Some(result) = op.result else {
            return Ok(false);
        };
        if self.state.special_value(result).is_some()
            || self.plan.physical_slices.contains(&result)
            || self.plan.physical_slots.contains(&result)
            || self.is_i64_pair_value(result)
            || self.is_i128_limbs_value(result)
            || self.byte_view(result).is_some()
        {
            return Ok(false);
        }
        let recv_ty = self.ty_of(recv)?;
        let Some(rc_ty) = value::pointee_of(self.table, recv_ty) else {
            return Ok(false);
        };
        if self.table.is_indirect(rc_ty) {
            return Ok(false);
        }
        let pointee_ty = if let Some((_, pt)) = committed_tier_and_pointee {
            pt
        } else {
            if !self.heap().is_native_rc_ty(self.table, rc_ty)
                || self.plans.repr.rc_cell_ops.is_some_and(|ops| {
                    if let OpKind::Call {
                        callee: mires_jir_ssa::repr::RCallee::Direct { link_name, .. },
                        ..
                    } = &op.kind
                    {
                        self.interns
                            .str(*link_name)
                            .and_then(|s| ops.get(s))
                            .is_some()
                    } else {
                        false
                    }
                })
            {
                return Ok(false);
            }
            let Some(pt) = self.heap().native_rc_or_weak_pointee(self.table, rc_ty) else {
                return Ok(false);
            };
            pt
        };
        let peeled_pt = self.table.peeled(pointee_ty);
        let Some(pt_desc) = self.table.get(peeled_pt) else {
            return Ok(false);
        };
        if !pt_desc.layout.is_sized()
            || pt_desc.layout.is_zst()
            || !pt_desc.js.is_indirect
            || self.table.unsized_tail(peeled_pt).is_some()
            || matches!(pt_desc.kind, TypeKind::Str | TypeKind::Slice(_))
        {
            return Ok(false);
        }

        // Peel `Copy`/`Move`/`Subtype`/`BorrowView(Value, [Deref], false)` on `recv`.
        let mut cur = recv;
        let mut all_inline = self.is_inline(recv);
        for _ in 0..6 {
            let Some(def) = self.def_of(cur) else {
                break;
            };
            match &def.kind {
                OpKind::Copy(inner)
                | OpKind::Move(inner)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: inner,
                    ..
                } => {
                    all_inline &= self.is_inline(*inner);
                    cur = *inner;
                }
                OpKind::BorrowView {
                    root: Root::Value(inner),
                    path,
                    mutable: false,
                } if matches!(path.as_slice(), [Proj::Deref]) => {
                    all_inline &= self.is_inline(*inner);
                    cur = *inner;
                }
                _ => break,
            }
        }

        let mut prelude: Vec<Stmt> = Vec::new();
        let carrier_expr: Option<Expr> = if let Some(cdef) = self.def_of(cur) {
            match &cdef.kind {
                // Case 1: immutable `BorrowView(Value(val), identity_path)` (e.g. from
                // `forward_dominated_slot_rc_derefs` on `u = Deref(slot_ptr)`).
                OpKind::BorrowView {
                    root: Root::Value(val),
                    path,
                    mutable: false,
                } if self
                    .peel_identity_borrow_path(self.func.values[*val].ty, path)
                    .is_some_and(|reached| {
                        self.table.peeled(reached) == self.table.peeled(rc_ty)
                    }) =>
                {
                    let safe = self.is_inline(cur)
                        || (!self.is_inline(*val) && self.val_name_is_exclusive(*val));
                    if safe {
                        Some(self.expr_of(*val)?)
                    } else {
                        None
                    }
                }
                // Case 2: inline World-1 `Slot` `BorrowView(Value(off_ptr), [Deref, ...identity])`
                // or direct inline `Slot` `Offset(base_ptr, idx)`.
                OpKind::BorrowView {
                    root: Root::Value(src_ptr),
                    path,
                    mutable: false,
                } if self.is_inline(recv)
                    && all_inline
                    && matches!(path.first(), Some(Proj::Deref)) =>
                {
                    let src_pt = value::pointee_of(self.table, self.ty_of(*src_ptr)?);
                    if src_pt.is_some_and(|pt| {
                        self.peel_identity_borrow_path(pt, &path[1..])
                            .is_some_and(|r| self.table.peeled(r) == self.table.peeled(rc_ty))
                    }) {
                        self.try_inline_slot_offset_elem(*src_ptr, &mut prelude)?
                    } else {
                        None
                    }
                }
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    ..
                }
                | OpKind::Cast {
                    kind: CastKind::Transmute | CastKind::PtrToPtr,
                    ..
                } if self.is_inline(recv)
                    && all_inline
                    && self.table.pointer_form(self.table.peeled(recv_ty))
                        == Some(PointerForm::Slot) =>
                {
                    self.try_inline_slot_offset_elem(cur, &mut prelude)?
                }
                _ => None,
            }
        } else {
            None
        };

        let Some(carrier) = carrier_expr else {
            return Ok(false);
        };
        let elide_v_wrapper = match committed_tier_and_pointee {
            Some((tier, _)) => tier.is_intrusive() || tier.is_count_free(),
            None => {
                self.heap().is_intrusive_native_rc(self.table, rc_ty)
                    && super::super::call::native_rc::is_intrusive_native_rc_pointee_in_plans(
                        self.table, self.plans, pointee_ty,
                    )
                    && crate::analysis::heap::native_rc::extract_intrusive_struct_field_keys(
                        self.table,
                        self.interns,
                        pointee_ty,
                    )
                    .is_some()
            }
        };
        let val = if elide_v_wrapper {
            carrier
        } else {
            jsast::member(carrier, "$v")
        };
        out.extend(prelude);
        if self.is_inline(result) {
            let (bind, name) = self.temp(val);
            out.push(bind);
            self.cache_expr(result, name);
            return Ok(true);
        }
        if let Some(name) = self.name_of(result) {
            let name = name.to_owned();
            out.push(jsast::assign_stmt(jsast::AssignTarget::ident(name), val));
        } else if !jsast::is_droppable(&val) {
            out.push(jsast::expr_stmt(val));
        }
        Ok(true)
    }

    fn try_inline_slot_offset_elem(
        &mut self,
        mut ptr_v: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Expr>> {
        use mires_object::jir::semantic::CastKind;
        use mires_object::jir::types::PointerForm;

        for _ in 0..6 {
            if !self.is_inline(ptr_v) {
                return Ok(None);
            }
            let sum = self.ptr_summary_of_val(Some(ptr_v));
            if sum.world.is_world2_linear()
                || sum.world.needs_w2_guard()
                || sum.byte_view.raw_byte_derefs()
            {
                return Ok(None);
            }
            let Some(def) = self.def_of(ptr_v) else {
                return Ok(None);
            };
            match &def.kind {
                OpKind::Copy(inner)
                | OpKind::Move(inner)
                | OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::Transmute,
                    v: inner,
                    ..
                } => ptr_v = *inner,
                OpKind::BorrowView {
                    root: Root::Value(inner),
                    path,
                    mutable: false,
                } if matches!(path.as_slice(), [mires_jir_ssa::repr::Proj::Deref]) => {
                    ptr_v = *inner;
                }
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l,
                    r,
                    ty,
                } => {
                    if self.table.pointer_form(self.table.peeled(*ty)) != Some(PointerForm::Slot) {
                        return Ok(None);
                    }
                    let base = self.expr_of(*l)?;
                    let base_id = self.bind_temp_if_needed(base, prelude);
                    let idx = self.expr_of(*r)?;
                    let off = jsast::binary(
                        BinOp::Add,
                        jsast::member(base_id.clone(), mires_jsast::ptr::OFF),
                        idx,
                    );
                    return Ok(Some(jsast::index(
                        jsast::member(base_id, mires_jsast::ptr::BUF),
                        off,
                    )));
                }
                _ => return Ok(None),
            }
        }
        Ok(None)
    }

    /// Direct zero-helper unsizing for `Box<[E; N]> -> Box<[E]>` (`CastKind::PointerCoercion`)
    /// when typed SSA proves `v` originates from an unregistered `StandardOperation::BoxNew(arr)`
    /// (`{ $b: [arr], $o: 0 }` with zero `_blk` or `_boxes` tracking), eliding
    /// `__rt.unwindow_slice(X, N)` (and eliminating the dead wrapper `X` when `arr` itself is a
    /// safe non-mutated local/param).
    ///
    /// Strictly fails closed when `!opts.is_optimized()`, `!is_unregistered_typed_heap()`,
    /// `raw_byte_derefs`, `World2Linear`, `needs_box_tracking`, `PodFlat`/`FlatI64Array`/`SoA`,
    /// `len == 0`, ZST element, unboxed `Box`, or non-`BoxNew` source.
    fn try_emit_box_array_unsize(
        &mut self,
        result: ValueId,
        v: ValueId,
        from: TypeId,
        to: TypeId,
    ) -> Res<Option<Expr>> {
        use mires_object::jir::semantic::{CallSemantic, CastKind, StandardOperation};

        let table = self.table;
        if !self.opts.is_optimized()
            || !self.heap().is_unregistered_typed_heap()
            || self.plans.byte_views.raw_byte_derefs()
            || self.heap().is_unboxed_box_ty(table, from)
            || !matches!(value::kind(table, from), Some(TypeKind::Adt { .. }))
            || !matches!(value::kind(table, to), Some(TypeKind::Adt { .. }))
        {
            return Ok(None);
        }
        let sum = self.ptr_summary_of_val(Some(v));
        if sum.world.is_world2_linear()
            || sum.world.needs_w2_guard()
            || sum.byte_view.raw_byte_derefs()
        {
            return Ok(None);
        }

        // Peel transparent wrappers (`Box -> Unique -> NonNull -> *const/*mut [E; N]` and `*const/*mut [E]`).
        let mut cur_from = from;
        let mut cur_to = to;
        for _ in 0..8 {
            if let (Some(ff), Some(tf)) = (
                table.transparent_field(cur_from),
                table.transparent_field(cur_to),
            ) {
                cur_from = ff.ty;
                cur_to = tf.ty;
            } else {
                break;
            }
        }
        let (
            Some(TypeKind::RawPointer {
                pointee: src_pt, ..
            }),
            Some(TypeKind::RawPointer {
                pointee: dst_pt, ..
            }),
        ) = (value::kind(table, cur_from), value::kind(table, cur_to))
        else {
            return Ok(None);
        };
        let (Some(TypeKind::Array { element, length }), Some(TypeKind::Slice(slice_elem))) = (
            value::kind(table, table.peeled(*src_pt)),
            value::kind(table, table.peeled(*dst_pt)),
        ) else {
            return Ok(None);
        };
        let len = *length;
        let arr_ty = *src_pt;
        if len == 0
            || table.peeled(*element) != table.peeled(*slice_elem)
            || table.is_zst(*element)
            || self.pod_flat_layout(table.peeled(arr_ty)).is_some()
            || self.flat_i64_array_info(table.peeled(arr_ty)).is_some()
            || self.soa_layout(*element).is_some()
            || self.heap().needs_box_tracking(table, arr_ty)
        {
            return Ok(None);
        }

        // Trace `v` back through pure single-field transparent `Aggregate`/`Move`/`Copy`/
        // `Cast(Transmute|PtrToPtr|Subtype)` hops to a `StandardOperation::BoxNew(arr_arg)`.
        let mut cur = v;
        let mut chain = vec![v];
        let mut box_new_hit: Option<(ValueId, ValueId)> = None;
        for _ in 0..8 {
            let Some(def) = self.def_of(cur) else {
                break;
            };
            match &def.kind {
                OpKind::Copy(inner)
                | OpKind::Move(inner)
                | OpKind::Cast {
                    kind: CastKind::Transmute | CastKind::PtrToPtr | CastKind::Subtype,
                    v: inner,
                    ..
                } => {
                    cur = *inner;
                    chain.push(cur);
                }
                OpKind::Aggregate {
                    active_field: None,
                    fields,
                    ..
                } => {
                    let cur_ty = self.func.values[cur].ty;
                    let Some(tf) = table.transparent_field(cur_ty) else {
                        break;
                    };
                    let Some(&inner) = fields.get(tf.field.as_usize()) else {
                        break;
                    };
                    cur = inner;
                    chain.push(cur);
                }
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                    args,
                    ..
                } if args.len() == 1 => {
                    let arr_arg = args[0];
                    if table.peeled(self.func.values[arr_arg].ty) == table.peeled(arr_ty)
                        && self.elided_box_new_unboxed_box_target(cur).is_none()
                        && self.elided_box_new_dyn_unsize_target(cur).is_none()
                    {
                        box_new_hit = Some((cur, arr_arg));
                    }
                    break;
                }
                _ => break,
            }
        }
        let Some((box_val, arr_arg)) = box_new_hit else {
            return Ok(None);
        };

        // If `box_val` and `result` sit in the same block with no intervening uses of `chain`,
        // and `arr_arg` is a non-inline, never-reassigned local/param, emit `{ $b: arr_arg, $o: 0,
        // $l: N }` directly so `X = { $b: [arr_arg], $o: 0 }` is dead and swept by `fn_opt`.
        let arr_direct_safe = !self.is_inline(arr_arg)
            && (self.func.params().contains(&arr_arg) || self.val_name_is_exclusive(arr_arg))
            && self.func.blocks.iter().all(|blk| {
                let mut box_idx = None;
                let mut res_idx = None;
                for (oi, op) in blk.plain_ops.iter().enumerate() {
                    if op.result == Some(box_val) {
                        box_idx = Some(oi);
                    }
                    if op.result == Some(result) {
                        res_idx = Some(oi);
                    }
                    if matches!(
                        &op.kind,
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            mutable: true,
                            ..
                        } | OpKind::RawView {
                            root: Root::Value(r),
                            mutable: true,
                            ..
                        } if *r == arr_arg
                    ) || matches!(
                        &op.kind,
                        OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. }
                            if *base == arr_arg
                    ) {
                        return false;
                    }
                }
                if let (Some(bi), Some(ri)) = (box_idx, res_idx) {
                    if bi >= ri {
                        return false;
                    }
                    for op in &blk.plain_ops[bi + 1..ri] {
                        let is_chain_op = op.result.is_some_and(|r| chain.contains(&r));
                        if is_chain_op {
                            continue;
                        }
                        let mut touches_chain = false;
                        op.kind.for_each_use(|u| {
                            if chain.contains(&u) {
                                touches_chain = true;
                            }
                        });
                        if touches_chain {
                            return false;
                        }
                    }
                } else if box_idx.is_some() || res_idx.is_some() {
                    return false;
                }
                true
            });

        let buf_expr = if arr_direct_safe {
            self.expr_of(arr_arg)?
        } else {
            let operand = self.expr_of(v)?;
            jsast::index(mires_jsast::ptr::slot_buf(operand), jsast::num(0))
        };
        Ok(Some(mires_jsast::ptr::fat_slice(
            buf_expr,
            jsast::num(0),
            jsast::num(len as f64),
        )))
    }

    /// Fast path for inlined IEEE-754 `f64::total_cmp` (`bits = transmute(x: f64 -> u64/i64);
    /// key = bits ^ (((bits >> 63) as u64) >> 1) as i64; Cmp(key_a, key_b)`):
    /// skips eager `$__mires_i64_f64_to_bits` + 64-bit XOR on the hot path and evaluates
    /// `a < b ? Less : a > b ? Greater : a === b ? ((a !== 0 || 1/a === 1/b) ? Equal : (1/a < 1/b
    /// ? Less : Greater)) : <exact f64_to_bits + sign-magnitude XOR slow path for NaN>`.
    ///
    /// Preserves 100% of IEEE-754 `total_cmp` semantics including `-0.0 < +0.0`, `±Infinity`,
    /// and NaN sign/payload ordering via the exact bit-level fallback when either operand is NaN.
    #[expect(
        clippy::too_many_lines,
        reason = "fail-closed matcher and exact fast/slow emitter for IEEE-754 f64::total_cmp"
    )]
    fn try_emit_f64_total_cmp_fast_path(&mut self, op: &Op, out: &mut Vec<Stmt>) -> Res<bool> {
        use mires_jir_ssa::repr::Carrier;
        use mires_object::jir::semantic::{CastKind, ConstTree};
        use mires_object::jir::types::FloatWidth;

        let Some((bb, cur_oi_u32)) = self.state.cur_op_loc else {
            return Ok(false);
        };
        let cur_oi = cur_oi_u32 as usize;
        // Fast O(1) pre-filter: only scan blocks that actually contain a signed 64-bit `Cmp`.
        let dominated_by_i64_cmp = matches!(
            &op.kind,
            OpKind::Binary {
                op: BinaryOp::Cmp | BinaryOp::Shr | BinaryOp::ShrUnchecked | BinaryOp::BitXor,
                ..
            } | OpKind::Cast {
                kind: CastKind::Transmute | CastKind::IntToInt,
                ..
            } | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Intrinsic { .. }
        );
        if !dominated_by_i64_cmp {
            return Ok(false);
        }
        let plain_ops = &self.func.blocks[bb].plain_ops;
        let cmp_candidates: Vec<(usize, ValueId, ValueId, ValueId)> = plain_ops
            .iter()
            .enumerate()
            .filter_map(|(oi, o)| {
                let res = o.result?;
                if let OpKind::Binary {
                    op: BinaryOp::Cmp,
                    l,
                    r,
                    ty,
                } = o.kind
                {
                    if self.table.int_info(ty) == Some((true, 64))
                        && self.func.values[res].carrier == Carrier::Baseline
                        && self.state.special_value(res).is_none()
                        && !self.plan.physical_slots.contains(&res)
                        && !self.plan.physical_slices.contains(&res)
                        && !self.is_i64_pair_value(res)
                        && !self.is_i128_limbs_value(res)
                    {
                        return Some((oi, res, l, r));
                    }
                }
                None
            })
            .collect();
        if cmp_candidates.is_empty() {
            return Ok(false);
        }

        // Helper: resolve a value defined in `bb` to its `(op_index, &Op)`.
        let def_in_bb = |v: ValueId| -> Option<(usize, &Op)> {
            plain_ops
                .iter()
                .enumerate()
                .find(|(_, o)| o.result == Some(v))
        };
        let is_const_u64 = |v: ValueId, want: u128| -> bool {
            let mut cur = v;
            for _ in 0..4 {
                let Some(def) = self.def_of(cur) else {
                    return false;
                };
                match def.kind {
                    OpKind::Const(ConstTree::Scalar { bits, .. }) => return bits == want,
                    OpKind::Copy(inner) | OpKind::Move(inner) => cur = inner,
                    _ => return false,
                }
            }
            false
        };

        // Match `key = bits_i ^ (((bits_i >> 63) as u64) >> 1) as i64` where `bits_i` is
        // `transmute(f: f64 -> u64/i64)` (possibly via `IntToInt`/`Copy`/`Move`).
        // Returns `(f64_val, bits_def_oi, collected_op_indices)`.
        let match_total_cmp_side = |key_v: ValueId| -> Option<(ValueId, usize, Vec<usize>)> {
            let mut ops_set: Vec<usize> = Vec::new();
            let mut cur = key_v;
            // Peel optional Copy/Move on `key_v`.
            for _ in 0..4 {
                let (oi, o) = def_in_bb(cur)?;
                match o.kind {
                    OpKind::Copy(inner) | OpKind::Move(inner) => {
                        ops_set.push(oi);
                        cur = inner;
                    }
                    _ => break,
                }
            }
            let (xor_oi, xor_op) = def_in_bb(cur)?;
            let OpKind::Binary {
                op: BinaryOp::BitXor,
                l: xl,
                r: xr,
                ty: xor_ty,
            } = xor_op.kind
            else {
                return None;
            };
            if self.table.int_info(xor_ty) != Some((true, 64)) {
                return None;
            }
            ops_set.push(xor_oi);

            // Try `(bits_cand, mask_cand)` in both orders (BitXor is commutative).
            for (bits_cand, mask_cand) in [(xl, xr), (xr, xl)] {
                let mut side_ops = ops_set.clone();
                // Unwrap `mask_cand`: optional `Cast(IntToInt, u64 -> i64)` / `Copy` / `Move`,
                // then `Shr(_, 1)` on `u64`, then optional `Cast(IntToInt, i64 -> u64)` / `Copy` /
                // `Move`, then `Shr(bits_src, 63)` on `i64`.
                let mut m = mask_cand;
                for _ in 0..4 {
                    let (oi, o) = def_in_bb(m)?;
                    match o.kind {
                        OpKind::Copy(inner) | OpKind::Move(inner) => {
                            side_ops.push(oi);
                            m = inner;
                        }
                        OpKind::Cast {
                            kind: CastKind::IntToInt,
                            v: inner,
                            from,
                            to,
                        } if self.table.int_info(from) == Some((false, 64))
                            && self.table.int_info(to) == Some((true, 64)) =>
                        {
                            side_ops.push(oi);
                            m = inner;
                        }
                        _ => break,
                    }
                }
                let Some((ushr_oi, ushr_op)) = def_in_bb(m) else {
                    continue;
                };
                let OpKind::Binary {
                    op: BinaryOp::Shr | BinaryOp::ShrUnchecked,
                    l: ushr_l,
                    r: ushr_r,
                    ty: ushr_ty,
                } = ushr_op.kind
                else {
                    continue;
                };
                if self.table.int_info(ushr_ty) != Some((false, 64)) || !is_const_u64(ushr_r, 1) {
                    continue;
                }
                side_ops.push(ushr_oi);

                let mut s = ushr_l;
                for _ in 0..4 {
                    let (oi, o) = def_in_bb(s)?;
                    match o.kind {
                        OpKind::Copy(inner) | OpKind::Move(inner) => {
                            side_ops.push(oi);
                            s = inner;
                        }
                        OpKind::Cast {
                            kind: CastKind::IntToInt,
                            v: inner,
                            from,
                            to,
                        } if self.table.int_info(from) == Some((true, 64))
                            && self.table.int_info(to) == Some((false, 64)) =>
                        {
                            side_ops.push(oi);
                            s = inner;
                        }
                        _ => break,
                    }
                }
                let Some((ashr_oi, ashr_op)) = def_in_bb(s) else {
                    continue;
                };
                let OpKind::Binary {
                    op: BinaryOp::Shr | BinaryOp::ShrUnchecked,
                    l: ashr_l,
                    r: ashr_r,
                    ty: ashr_ty,
                } = ashr_op.kind
                else {
                    continue;
                };
                if self.table.int_info(ashr_ty) != Some((true, 64)) || !is_const_u64(ashr_r, 63) {
                    continue;
                }
                side_ops.push(ashr_oi);

                // Peel `bits_cand` and `ashr_l` to verify they share the exact same `f64 -> u64/i64`
                // transmute root!
                let peel_to_f64_transmute = |start: ValueId,
                                             acc: &mut Vec<usize>|
                 -> Option<(ValueId, usize)> {
                    let mut x = start;
                    for _ in 0..6 {
                        let (oi, o) = def_in_bb(x)?;
                        match &o.kind {
                            OpKind::Copy(inner) | OpKind::Move(inner) => {
                                acc.push(oi);
                                x = *inner;
                            }
                            OpKind::Cast {
                                kind: CastKind::IntToInt,
                                v: inner,
                                from,
                                to,
                            } if self.table.int_info(*from).is_some_and(|(_, b)| b == 64)
                                && self.table.int_info(*to).is_some_and(|(_, b)| b == 64) =>
                            {
                                acc.push(oi);
                                x = *inner;
                            }
                            OpKind::Cast {
                                kind: CastKind::Transmute,
                                v: inner,
                                from,
                                to,
                            } if matches!(
                                self.table.get(self.table.peeled(*from)).map(|d| &d.kind),
                                Some(TypeKind::Float(FloatWidth::F64))
                            ) && self.table.int_info(*to).is_some_and(|(_, b)| b == 64) =>
                            {
                                acc.push(oi);
                                return Some((*inner, oi));
                            }
                            OpKind::Intrinsic { name, args, .. }
                                if args.len() == 1
                                    && matches!(
                                        self.interns.str(*name),
                                        Some("transmute" | "transmute_unchecked")
                                    )
                                    && matches!(
                                        self.table
                                            .get(self.table.peeled(self.func.values[args[0]].ty))
                                            .map(|d| &d.kind),
                                        Some(TypeKind::Float(FloatWidth::F64))
                                    )
                                    && self
                                        .table
                                        .int_info(self.func.values[x].ty)
                                        .is_some_and(|(_, b)| b == 64) =>
                            {
                                acc.push(oi);
                                return Some((args[0], oi));
                            }
                            _ => return None,
                        }
                    }
                    None
                };

                let Some((f_a, oi_a)) = peel_to_f64_transmute(bits_cand, &mut side_ops) else {
                    continue;
                };
                let Some((f_b, oi_b)) = peel_to_f64_transmute(ashr_l, &mut side_ops) else {
                    continue;
                };
                if f_a == f_b && oi_a == oi_b {
                    side_ops.sort_unstable();
                    side_ops.dedup();
                    return Some((f_a, oi_a, side_ops));
                }
            }
            None
        };

        for (cmp_oi, cmp_res, l_key, r_key) in cmp_candidates {
            if cur_oi > cmp_oi {
                continue;
            }
            let Some((lhs_f, lhs_bits_oi, mut skipped_ois)) = match_total_cmp_side(l_key) else {
                continue;
            };
            let Some((rhs_f, rhs_bits_oi, rhs_ops)) = match_total_cmp_side(r_key) else {
                continue;
            };
            skipped_ois.extend(rhs_ops);
            skipped_ois.sort_unstable();
            skipped_ois.dedup();
            if cur_oi != cmp_oi && !skipped_ois.contains(&cur_oi) {
                continue;
            }
            if skipped_ois.iter().any(|&oi| oi >= cmp_oi) {
                continue;
            }

            // Collect every ValueId produced by `skipped_ois` and verify ZERO uses exist anywhere
            // outside `skipped_ois ∪ {cmp_oi}` in the entire function!
            let skipped_vals: Vec<ValueId> = skipped_ois
                .iter()
                .filter_map(|&oi| plain_ops[oi].result)
                .collect();
            let mut leaked = false;
            for (b_id, blk) in self.func.blocks.iter_enumerated() {
                for (oi, o) in blk.plain_ops.iter().enumerate() {
                    if b_id == bb && (oi == cmp_oi || skipped_ois.contains(&oi)) {
                        continue;
                    }
                    o.kind.for_each_use(|u| {
                        if skipped_vals.contains(&u) {
                            leaked = true;
                        }
                    });
                }
                if let Some(inv) = blk.invoke_op() {
                    inv.kind.for_each_use(|u| {
                        if skipped_vals.contains(&u) {
                            leaked = true;
                        }
                    });
                }
                blk.term.for_each_use(|u| {
                    if skipped_vals.contains(&u) {
                        leaked = true;
                    }
                });
                if leaked {
                    break;
                }
            }
            if leaked {
                continue;
            }

            // Verify moving evaluation of `lhs_f` / `rhs_f` to `cmp_oi` cannot cross any effect
            // (if inline) or register-coalescing clobber of `name_of(lhs_f)` / `name_of(rhs_f)`.
            let operand_safe = |f_val: ValueId, bits_oi: usize| -> bool {
                if self.is_inline(f_val) {
                    return (bits_oi + 1..cmp_oi).all(|mid| {
                        skipped_ois.contains(&mid)
                            || matches!(
                                plain_ops[mid].kind,
                                OpKind::Const(_)
                                    | OpKind::Copy(_)
                                    | OpKind::Move(_)
                                    | OpKind::Cast { .. }
                                    | OpKind::Unary { .. }
                                    | OpKind::Binary { .. }
                                    | OpKind::Field { .. }
                                    | OpKind::Discriminant(_)
                            )
                    });
                }
                let Some(fname) = self.name_of(f_val) else {
                    return false;
                };
                (bits_oi + 1..cmp_oi).all(|mid| {
                    skipped_ois.contains(&mid)
                        || plain_ops[mid]
                            .result
                            .is_none_or(|r| self.name_of(r) != Some(fname))
                })
            };
            if !operand_safe(lhs_f, lhs_bits_oi) || !operand_safe(rhs_f, rhs_bits_oi) {
                continue;
            }

            // Pattern verified! Skip intermediate ops; emit fast/slow branch at `cmp_oi`.
            if cur_oi != cmp_oi {
                return Ok(true);
            }

            let result_ty = self.ty_of(cmp_res)?;
            let ordering =
                super::super::value::OrderingExprs::from_type(self.table, self.interns, result_ty)
                    .ok_or_else(|| {
                        decline(
                            OpClass::Rvalue,
                            "Cmp returned a type that is not `Ordering`",
                        )
                    })?;
            let a_expr = self.expr_of(lhs_f)?;
            let ta = self.bind_temp_if_needed(a_expr, out);
            let b_expr = self.expr_of(rhs_f)?;
            let tb = self.bind_temp_if_needed(b_expr, out);

            let res_var = if self.is_inline(cmp_res) {
                self.alloc_temp()
            } else if let Some(name) = self.name_of(cmp_res) {
                name.to_owned()
            } else {
                // Unused `total_cmp` result: operands are already evaluated above.
                return Ok(true);
            };
            let assign_res =
                |expr: Expr| jsast::assign_stmt(jsast::AssignTarget::ident(res_var.clone()), expr);

            // Slow path (only executed when at least one of `ta`, `tb` is NaN): exact IEEE-754
            // `f64_to_bits` + sign-magnitude-to-two's-complement XOR + signed 64-bit `Ordering`.
            let mut slow: Vec<Stmt> = Vec::new();
            let a_bits = super::super::i64_pair::f64_to_bits_pair(self, &mut slow, ta.clone())
                .settle(self, &mut slow);
            let b_bits = super::super::i64_pair::f64_to_bits_pair(self, &mut slow, tb.clone())
                .settle(self, &mut slow);
            let sign_mag_key = |cx: &mut Self,
                                stmts: &mut Vec<Stmt>,
                                pair: super::super::i64_pair::I64PairExpr|
             -> super::super::i64_pair::I64PairExpr {
                let (lo, hi) = pair.into_pair();
                let (s_stmt, s_id) = cx.temp(jsast::binary(BinOp::Shr, hi.clone(), jsast::num(31)));
                stmts.push(s_stmt);
                let (klo_stmt, klo_name) =
                    cx.temp_var(jsast::binary(BinOp::BitXor, lo, s_id.clone()));
                stmts.push(klo_stmt);
                let (khi_stmt, khi_name) = cx.temp_var(jsast::binary(
                    BinOp::BitXor,
                    hi,
                    jsast::binary(BinOp::UShr, s_id, jsast::num(1)),
                ));
                stmts.push(khi_stmt);
                super::super::i64_pair::I64PairExpr::from_names(klo_name, khi_name)
            };
            let key_a = sign_mag_key(self, &mut slow, a_bits);
            let key_b = sign_mag_key(self, &mut slow, b_bits);
            let slow_ord = super::super::i64_pair::three_way_ordering(
                self,
                &mut slow,
                true,
                key_a,
                key_b,
                ordering.clone(),
            );
            slow.push(assign_res(slow_ord));

            // Fast path:
            //   if (ta < tb) res = less;
            //   else if (ta > tb) res = greater;
            //   else if (ta === tb)
            //     res = (ta !== 0 || 1 / ta === 1 / tb) ? equal : (1 / ta < 1 / tb ? less : greater);
            //   else { <slow NaN path> }
            let inv_a = jsast::binary(BinOp::Div, jsast::num(1), ta.clone());
            let inv_b = jsast::binary(BinOp::Div, jsast::num(1), tb.clone());
            let eq_expr = jsast::cond(
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(BinOp::StrictNe, ta.clone(), jsast::num(0)),
                    jsast::binary(BinOp::StrictEq, inv_a.clone(), inv_b.clone()),
                ),
                ordering.equal.clone(),
                jsast::cond(
                    jsast::binary(BinOp::Lt, inv_a, inv_b),
                    ordering.less.clone(),
                    ordering.greater.clone(),
                ),
            );
            let eq_branch = jsast::if_else(
                jsast::binary(BinOp::StrictEq, ta.clone(), tb.clone()),
                vec![assign_res(eq_expr)],
                slow,
            );
            let gt_branch = jsast::if_else(
                jsast::binary(BinOp::Gt, ta.clone(), tb.clone()),
                vec![assign_res(ordering.greater)],
                vec![eq_branch],
            );
            out.push(jsast::if_else(
                jsast::binary(BinOp::Lt, ta, tb),
                vec![assign_res(ordering.less)],
                vec![gt_branch],
            ));

            if self.is_inline(cmp_res) {
                self.cache_expr(cmp_res, jsast::id(res_var));
            }
            return Ok(true);
        }

        Ok(false)
    }

    fn plain_indirect_struct_ref_to_raw(&self, mut v: ValueId) -> Option<(ValueId, TypeId)> {
        use mires_object::jir::semantic::CastKind;
        for _ in 0..8 {
            let def = self.def_of(v)?;
            match &def.kind {
                OpKind::Copy(inner)
                | OpKind::Move(inner)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: inner,
                    ..
                } => v = *inner,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                    v: inner,
                    from,
                    to,
                } => {
                    // Only bypass the `Cast` when `v` is inline (not already materialized) or
                    // `inner` is non-inline (already bound to a local ident), avoiding duplicating
                    // any side-effectful inline producer.
                    if !self.is_inline(v) && self.is_inline(*inner) {
                        return None;
                    }
                    if self.table.pointer_form(*from)
                        != Some(mires_object::jir::types::PointerForm::Thin)
                    {
                        return None;
                    }
                    let Some(TypeKind::Reference {
                        pointee: from_pt, ..
                    }) = value::kind(self.table, self.table.peeled(*from))
                    else {
                        return None;
                    };
                    let Some(TypeKind::RawPointer { pointee: to_pt, .. }) =
                        value::kind(self.table, self.table.peeled(*to))
                    else {
                        return None;
                    };
                    let peeled_pt = self.table.peeled(*from_pt);
                    if peeled_pt != self.table.peeled(*to_pt) {
                        return None;
                    }
                    if !self.table.is_indirect(peeled_pt)
                        || self.table.unsized_tail(peeled_pt).is_some()
                        || self.soa_layout(peeled_pt).is_some()
                        || self.pod_flat_layout(peeled_pt).is_some()
                    {
                        return None;
                    }
                    let matches_struct = matches!(
                        value::kind(self.table, peeled_pt),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Struct { .. },
                            ..
                        })
                    );
                    return matches_struct.then_some((*inner, peeled_pt));
                }
                OpKind::RawView {
                    root: Root::Value(inner),
                    path,
                    ..
                } if matches!(path.as_slice(), [crate::jir::repr::Proj::Deref]) => {
                    if !self.is_inline(v) && self.is_inline(*inner) {
                        return None;
                    }
                    let from_ty = self.ty_of(*inner).ok()?;
                    let to_ty = self.ty_of(v).ok()?;
                    if self.table.pointer_form(from_ty)
                        != Some(mires_object::jir::types::PointerForm::Thin)
                    {
                        return None;
                    }
                    let Some(TypeKind::Reference {
                        pointee: from_pt, ..
                    }) = value::kind(self.table, self.table.peeled(from_ty))
                    else {
                        return None;
                    };
                    let Some(TypeKind::RawPointer { pointee: to_pt, .. }) =
                        value::kind(self.table, self.table.peeled(to_ty))
                    else {
                        return None;
                    };
                    let peeled_pt = self.table.peeled(*from_pt);
                    if peeled_pt != self.table.peeled(*to_pt)
                        || !self.table.is_indirect(peeled_pt)
                        || self.table.unsized_tail(peeled_pt).is_some()
                        || self.soa_layout(peeled_pt).is_some()
                        || self.pod_flat_layout(peeled_pt).is_some()
                    {
                        return None;
                    }
                    let matches_struct = matches!(
                        value::kind(self.table, peeled_pt),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Struct { .. },
                            ..
                        })
                    );
                    return matches_struct.then_some((*inner, peeled_pt));
                }
                _ => return None,
            }
        }
        None
    }

    fn is_authenticated_raw_waker_struct(&self, ty: TypeId) -> bool {
        use mires_object::jir::types::FieldKey;

        let peeled = self.table.peeled(ty);
        let Some(desc) = self.table.get(peeled) else {
            return false;
        };
        let TypeKind::Adt {
            def,
            kind:
                AdtKind::Struct {
                    name: struct_name,
                    fields,
                    ..
                },
            ..
        } = &desc.kind
        else {
            return false;
        };
        if self.interns.str(*struct_name) != Some("RawWaker") || fields.len() != 2 {
            return false;
        }
        let field_name = |key: FieldKey| match key {
            FieldKey::Name(k) => self.interns.str(k),
            FieldKey::Index(_) | FieldKey::Transparent => None,
        };
        let f0 = mires_object::jir::types::FieldIdx(0);
        let f1 = mires_object::jir::types::FieldIdx(1);
        if field_name(fields[f0].key) != Some("data")
            || field_name(fields[f1].key) != Some("vtable")
        {
            return false;
        }
        let data_is_zst_raw_ptr = matches!(
            value::kind(self.table, self.table.peeled(fields[f0].ty)),
            Some(TypeKind::RawPointer { pointee, .. }) if self.table.is_zst(*pointee)
        );
        if !data_is_zst_raw_ptr {
            return false;
        }
        let vtable_pointee = match value::kind(self.table, self.table.peeled(fields[f1].ty)) {
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
                *pointee
            }
            _ => return false,
        };
        let vtable_ok = match self.table.get(self.table.peeled(vtable_pointee)) {
            Some(vdesc) => match &vdesc.kind {
                TypeKind::Adt {
                    def: vdef,
                    kind: AdtKind::Struct { name: vname, .. },
                    ..
                } => {
                    vdef.crate_id == def.crate_id
                        && self.interns.str(*vname) == Some("RawWakerVTable")
                }
                _ => false,
            },
            None => false,
        };
        if !vtable_ok {
            return false;
        }
        // `TypeDescriptor::name` is only recorded when `core::any::type_name::<T>()` is called,
        // so check it when present and rely on `core` crate authentication + exact struct shape
        // otherwise.
        if let Some(name) = desc.name.and_then(|s| self.interns.str(s)) {
            if name != "core::task::wake::RawWaker" && !name.ends_with("::RawWaker") {
                return false;
            }
        }
        self.plans.items.is_empty()
            || self
                .plans
                .items
                .iter()
                .any(|(id, entry)| entry.is_core && id.definition.crate_id == def.crate_id)
    }

    fn is_raw_waker_data_field(&self, mut v: ValueId) -> bool {
        use mires_jir_ssa::repr::Proj;
        use mires_object::jir::semantic::CastKind;

        for _ in 0..8 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(inner)
                | OpKind::Move(inner)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: inner,
                    ..
                } => v = *inner,
                OpKind::Field {
                    base,
                    variant: None,
                    field: 0,
                } => {
                    return self
                        .ty_of(*base)
                        .ok()
                        .is_some_and(|ty| self.is_authenticated_raw_waker_struct(ty));
                }
                OpKind::Deref(ptr) => {
                    let mut p = *ptr;
                    for _ in 0..8 {
                        let Some(pdef) = self.def_of(p) else {
                            return false;
                        };
                        match &pdef.kind {
                            OpKind::Copy(inner)
                            | OpKind::Move(inner)
                            | OpKind::Cast {
                                kind: CastKind::Subtype,
                                v: inner,
                                ..
                            } => p = *inner,
                            OpKind::BorrowView { root, path, .. } if !path.is_empty() => {
                                let mut cur_ty = match *root {
                                    Root::Cell(c) => match self.cell_ty(c) {
                                        Ok(t) => t,
                                        Err(_) => return false,
                                    },
                                    Root::Value(rv) => match self.ty_of(rv) {
                                        Ok(t) => t,
                                        Err(_) => return false,
                                    },
                                };
                                for (idx, step) in path.iter().enumerate() {
                                    let is_last = idx + 1 == path.len();
                                    match *step {
                                        Proj::Deref => {
                                            let Some(pt) = value::pointee_of(self.table, cur_ty)
                                            else {
                                                return false;
                                            };
                                            cur_ty = pt;
                                        }
                                        Proj::Field { field, ty } => {
                                            if is_last {
                                                return field == 0
                                                    && self
                                                        .is_authenticated_raw_waker_struct(cur_ty);
                                            }
                                            cur_ty = ty;
                                        }
                                        Proj::Downcast { .. } => {}
                                        Proj::Index(_)
                                        | Proj::ConstantIndex { .. }
                                        | Proj::Subslice { .. } => return false,
                                    }
                                }
                                return false;
                            }
                            _ => return false,
                        }
                    }
                    return false;
                }
                _ => return false,
            }
        }
        false
    }

    /// A `CellAlloc` that creates its cell's container
    /// ([`crate::lower::plan::Plan::fresh_allocs`]): the cell
    /// holds an aggregate that MIR assembles field by field, so its storage is a new empty array or
    /// object (`lower/assembly.rs`). Under optimization, plain structs and uniform `IntTag` enums
    /// pre-populate canonical keys with `undefined` for monomorphic V8 Hidden Classes.
    pub(super) fn fresh_container(&self, cell: CellId) -> Res<Vec<Stmt>> {
        if self.is_soa_boxed_cell(cell) {
            if let Some(layout) = self.soa_layout(self.cell_ty(cell)?) {
                let entries = layout
                    .fields
                    .iter()
                    .map(|f| (f.col_name.clone(), jsast::array(vec![jsast::num(0.0)])))
                    .collect();
                return Ok(vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident(self.cell_name(cell)?),
                    jsast::object(entries),
                )]);
            }
            return Ok(Vec::new());
        }
        if let Some(info) = self
            .pair_arrays()
            .get(super::super::i64_pair::PairArrayRoot::Cell(cell))
        {
            return Ok(match &info.storage {
                super::super::i64_pair::PairArrayStorage::ScalarSlots { .. } => Vec::new(),
                super::super::i64_pair::PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                    let alloc =
                        || jsast::new(jsast::id("Int32Array"), vec![jsast::num(info.len as f64)]);
                    vec![
                        jsast::assign_stmt(jsast::AssignTarget::ident(lo_arr), alloc()),
                        jsast::assign_stmt(jsast::AssignTarget::ident(hi_arr), alloc()),
                    ]
                }
                super::super::i64_pair::PairArrayStorage::InterleavedTypedArray { arr } => {
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(arr),
                        jsast::new(
                            jsast::id("Int32Array"),
                            vec![jsast::num((info.len * 2) as f64)],
                        ),
                    )]
                }
            });
        }
        let Some(container) =
            self.fresh_container_value(self.cell_ty(cell)?, self.opts.is_optimized())
        else {
            return Ok(Vec::new());
        };
        Ok(vec![jsast::assign_stmt(self.cell_target(cell)?, container)])
    }

    /// Appends the statements of an op with no result directly into `out`.
    fn effect_stmts_into(&mut self, op: &Op, out: &mut Vec<Stmt>) -> Res<()> {
        match &op.kind {
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => out.extend(self.emit_set_field_stmts(*base, *variant, *field, *v)?),
            OpKind::SetDiscriminant { base, variant } => {
                let base_ty = self.ty_of(*base)?;
                let target = self.expr_of(*base)?;
                out.extend(self.set_discriminant(JsPlace::from_expr(target), base_ty, *variant)?);
            }
            // The prelude declares the cell (`let x = []` when boxed); bringing it into existence
            // emits nothing at the alloc site. The allocs that make an aggregate's container are
            // handled in `payload` (`fresh_container`).
            OpKind::CellAlloc(_) => {}
            OpKind::CellStore { cell, v } => {
                if self.is_dead_encode_utf8_scratch_cell(*cell) {
                    return Ok(());
                }
                let value = self.expr_of(*v)?;
                if self.is_soa_boxed_cell(*cell) {
                    let cell_ty = self.cell_ty(*cell)?;
                    if let Some(layout) = self.soa_layout(cell_ty) {
                        let cell_name = self.cell_name(*cell)?.to_owned();
                        if self.plan.param_cells.get(cell).is_some_and(|p| p == v)
                            && self.is_formal_param_name(&cell_name)
                        {
                            let boxed = self.soa_box_one_expr(layout, value, out);
                            out.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(cell_name),
                                boxed,
                            ));
                        } else {
                            let maybe_uninit = self.table.crosses_transparent_union(cell_ty)
                                || self.table.crosses_transparent_union(self.ty_of(*v)?);
                            let stmts = self.soa_write_elem_maybe_uninit(
                                layout,
                                jsast::id(cell_name),
                                jsast::num(0),
                                value,
                                maybe_uninit,
                            )?;
                            out.extend(stmts);
                        }
                        return Ok(());
                    }
                }
                // A boxed parameter cell is initialized in the prelude (`x = [x];`), so the
                // parameter's own binding becomes the box — only when the parameter's canonical
                // name is actually a formal parameter in the JS signature (not expanded into lanes).
                if self.plan.param_cells.get(cell).is_some_and(|p| p == v) {
                    let cell_name = self.cell_name(*cell)?.to_owned();
                    if self.is_formal_param_name(&cell_name) {
                        if !self.cell_boxed(*cell) {
                            return Ok(());
                        }
                        if value::float_bits(self.table, self.cell_ty(*cell)?).is_some() {
                            let (bind, tmp) = self.temp(value);
                            out.push(bind);
                            out.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(cell_name.clone()),
                                jsast::array(vec![jsast::undefined()]),
                            ));
                            out.push(jsast::assign_stmt(
                                jsast::AssignTarget::index(jsast::id(cell_name), jsast::num(0)),
                                tmp,
                            ));
                        } else {
                            out.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(cell_name),
                                jsast::array(vec![value]),
                            ));
                        }
                        return Ok(());
                    }
                }
                let cell_target = self.cell_target(*cell)?;
                let cell_ty = self.cell_ty(*cell)?;
                if self.byte_layout_union_size(cell_ty).is_some()
                    && self.cell_preserves_identity(*cell, cell_ty)
                {
                    let cell_expr = cell_target.to_expr();
                    let val_atom = self.bind_atom(out, value);
                    let is_view = jsast::call(
                        jsast::member(jsast::id("ArrayBuffer"), "isView"),
                        vec![cell_expr.clone()],
                    );
                    out.push(jsast::if_else(
                        is_view,
                        vec![jsast::expr_stmt(jsast::method_call(
                            cell_expr,
                            "set",
                            vec![val_atom.to_expr()],
                        ))],
                        vec![jsast::assign_stmt(cell_target, val_atom.into_expr())],
                    ));
                    return Ok(());
                }
                if !self.cell_boxed(*cell) && self.cell_preserves_identity(*cell, cell_ty) {
                    let cell_expr = cell_target.to_expr();
                    let overwrite =
                        self.overwrite_indirect(cell_ty, cell_expr.clone(), value.clone())?;
                    out.push(jsast::if_else(
                        jsast::binary(BinOp::StrictNe, cell_expr, jsast::undefined()),
                        overwrite,
                        vec![jsast::assign_stmt(cell_target, value)],
                    ));
                    return Ok(());
                }
                out.push(jsast::assign_stmt(cell_target, value));
            }
            OpKind::StoreThrough { ptr: pointer, v } => {
                out.extend(self.emit_store_through_stmts(*pointer, *v)?);
            }
            OpKind::Assert {
                cond,
                expected,
                msg,
                track_caller,
            } => {
                let condition = self.expr_of(*cond)?;
                let failed = if *expected {
                    jsast::not(condition)
                } else {
                    condition
                };
                out.push(jsast::if_(failed, self.assert_failure(msg, *track_caller)?));
            }
            OpKind::SpillWrite { index, v } => out.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(spill_name_of(self.spills(), index.get())),
                self.expr_of(*v)?,
            )),
            // A call, an intrinsic, a host operation and a drop never reach here: `op_stmts`
            // routes them through `call.rs` before it looks at the result.
            _ => return Err(decline(OpClass::Statement, "a value op carries no result")),
        }
        Ok(())
    }

    /// The expression of a call-shaped op at a use site the plan inlined it into.
    ///
    /// An inlined value has no statement position, so a lowering that needs one is folded into a
    /// comma expression where every statement is an assignment, and declined otherwise.
    fn call_expr(&mut self, op: &Op) -> Res<Expr> {
        let lowered = self.lower_call_like(op)?;
        lowered.into_expr().ok_or_else(|| {
            decline(
                OpClass::Call,
                "an inlined call whose lowering needs a statement position",
            )
        })
    }

    /// Appends the statements of a call-shaped op directly into `out`.
    fn call_stmts_into(&mut self, op: &Op, out: &mut Vec<Stmt>) -> Res<()> {
        let (prelude, value) = match self.lower_call_like(op)? {
            Lowered::Done(stmts) => {
                out.extend(stmts);
                return Ok(());
            }
            Lowered::Value(prelude, value) => (prelude, value),
            Lowered::Pair(prelude, pair) => {
                let Some(result) = op.result else {
                    out.extend(prelude);
                    if !pair.lo.is_trivial() {
                        out.push(jsast::expr_stmt(pair.lo.into_expr()));
                    }
                    if !pair.hi.is_trivial() {
                        out.push(jsast::expr_stmt(pair.hi.into_expr()));
                    }
                    return Ok(());
                };
                if self.is_bigint_native(result) {
                    let signed =
                        super::super::i64_pair::i64_signedness(self.table, self.ty_of(result)?)
                            .unwrap_or(false);
                    let packed = pair.into_bigint(signed).into_expr();
                    (prelude, packed)
                } else {
                    out.extend(self.bind_i64_pair_result(result, prelude, pair)?);
                    return Ok(());
                }
            }
            Lowered::Virtual(prelude, value) => {
                let Some(result) = op.result else {
                    return Err(decline(
                        OpClass::Call,
                        "a virtual tagged call result has no JIR value",
                    ));
                };
                self.bind_tagged_expr(result, value);
                out.extend(prelude);
                return Ok(());
            }
        };
        if let Some(result) = op.result {
            if self.is_i64_pair_value(result) {
                let mut pair_prelude = prelude;
                let pair = super::super::i64_pair::BigIntExpr::from_bigint(value)
                    .materialize_and_unpack(self, &mut pair_prelude);
                out.extend(self.bind_i64_pair_result(result, pair_prelude, pair)?);
                return Ok(());
            }
            if self.is_i128_limbs_value(result) {
                let mut limbs_prelude = prelude;
                let limbs = super::super::i128_limbs::I128LimbsExpr::unpack_bigint_stmts(
                    self,
                    &mut limbs_prelude,
                    super::super::i64_pair::BigIntExpr::from_bigint(value),
                );
                out.extend(self.bind_i128_limbs_result(result, limbs_prelude, limbs)?);
                return Ok(());
            }
        }
        out.extend(prelude);
        // A `Callee::Nop` call is nothing at all, and a zero-sized result is `undefined`
        // everywhere (`expr_of`), so neither is worth a statement of its own.
        if matches!(value, Expr::Undefined) {
            return Ok(());
        }
        let mut named = None;
        if let Some(result) = op.result {
            let _ = self.ty_of(result)?;
            if !self.is_zst_value(result) {
                named = self.name_of(result);
            }
        }
        match named {
            Some(name) => {
                let value = if let Some(result) = op.result.filter(|r| self.is_soa_boxed_value(*r))
                {
                    if let Some(layout) = self.soa_layout(self.ty_of(result)?) {
                        self.soa_box_one_expr(layout, value, out)
                    } else {
                        value
                    }
                } else {
                    value
                };
                out.push(jsast::assign_stmt(jsast::AssignTarget::ident(name), value));
            }
            // Evaluated only for its effects: host operations/calls may trigger JS getters even
            // when lowered to a member/index expression, whereas pure inline-lowered call/intrinsic
            // results (`jsast::is_droppable(&value)`, such as `NativeVecAsSlice` -> `{$b, $o, $l}`)
            // have no observable JS effect once any `prelude` has already been emitted above.
            None => {
                if self.op_may_have_droppable_host_effect(op) || !jsast::is_droppable(&value) {
                    out.push(jsast::expr_stmt(value));
                }
            }
        }
        Ok(())
    }

    fn op_may_have_droppable_host_effect(&self, op: &Op) -> bool {
        match &op.kind {
            OpKind::Host { .. } => true,
            OpKind::Call {
                callee, semantic, ..
            } => {
                semantic.is_host()
                    || matches!(
                        callee,
                        mires_jir_ssa::repr::RCallee::Direct { link_name, .. }
                            if self
                                .interns
                                .str(*link_name)
                                .is_some_and(super::super::host::is_marker_name)
                    )
            }
            _ => false,
        }
    }

    /// The body of the `if` guarded by an `Assert`.
    fn assert_failure(
        &mut self,
        msg: &RAssertMessage,
        track_caller: CallerLocation,
    ) -> Res<Vec<Stmt>> {
        let (lang_fn, args): (&str, Vec<ValueId>) = match msg {
            RAssertMessage::BoundsCheck { length, index } => {
                ("panic_bounds_check", vec![*index, *length])
            }
            RAssertMessage::MisalignedPointer { required, found } => (
                "panic_misaligned_pointer_dereference",
                vec![*required, *found],
            ),
            RAssertMessage::InvalidEnum(source) => {
                ("panic_invalid_enum_construction", vec![*source])
            }
            other => (panic_function(other), Vec::new()),
        };
        // The panic lang item is resolved from the item's encoded `deps` by its path's last
        // segment.
        let candidates: Vec<&JsName> = self
            .summary
            .deps
            .iter()
            .filter(|dep| names_lang_fn(dep.as_str(), lang_fn))
            .collect();
        match candidates.as_slice() {
            [name] => {
                let mut arguments = args
                    .iter()
                    .map(|arg| self.expr_of(*arg))
                    .collect::<Res<Vec<_>>>()?;
                // Only pass a trailing caller `Location` when the resolved panic lang item
                // actually takes one (under `--panic-fmt minimal`, `panic_bounds_check` and
                // `panic_const_*` omit `#[track_caller]`, and dead `$loc` stripping clears
                // `entry.caller_location` on unused panic callees).
                let takes_location = self
                    .plans
                    .items
                    .values()
                    .find(|entry| entry.name == name.as_str())
                    .is_none_or(|entry| entry.caller_location);
                if takes_location {
                    // The panic lang items are `#[track_caller]`: prefer the MIR-resolved
                    // `track_caller` fact (which handles MIR-inlined `#[track_caller]` frames as
                    // well as non-`#[track_caller]` helpers inlined into a `#[track_caller]` body),
                    // then `$loc` inside a `#[track_caller]` body, and finally the assert's origin.
                    match track_caller {
                        CallerLocation::Site(fact_id) => {
                            let Some(fact) = self.interns.source_fact(fact_id) else {
                                return Err(decline(
                                    OpClass::Terminator,
                                    "an assert whose track_caller source fact is missing",
                                ));
                            };
                            arguments.push(self.caller_location_value(fact)?);
                        }
                        CallerLocation::Forward => {
                            if !self.func.sig.abi.caller_location {
                                return Err(decline(
                                    OpClass::Terminator,
                                    "an assert forwarding caller location outside a `#[track_caller]` body",
                                ));
                            }
                            arguments.push(jsast::id(CALLER_LOCATION_PARAM));
                        }
                        CallerLocation::None | CallerLocation::NotTracked => {
                            if self.func.sig.abi.caller_location {
                                arguments.push(jsast::id(CALLER_LOCATION_PARAM));
                            } else {
                                let Some(fact) = self.current_fact() else {
                                    return Err(decline(
                                        OpClass::Terminator,
                                        "an assert whose panic takes a caller location has no source fact",
                                    ));
                                };
                                arguments.push(self.caller_location_value(fact)?);
                            }
                        }
                    }
                }
                let call = jsast::call(jsast::id(name.as_str()), arguments);
                let stmt = if self.opts.is_optimized() {
                    jsast::throw(call)
                } else {
                    jsast::expr_stmt(call)
                };
                Ok(vec![stmt])
            }
            [] => {
                let call = shim_call(
                    ShimHelper::JsAbort,
                    vec![jsast::string(assert_message(msg))],
                );
                let stmt = if self.opts.is_optimized() {
                    jsast::throw(call)
                } else {
                    jsast::expr_stmt(call)
                };
                Ok(vec![stmt])
            }
            _ => Err(decline(
                OpClass::Terminator,
                format!("the `{lang_fn}` panic function is ambiguous among the item's references"),
            )),
        }
    }
}

/// Whether an emitted item name is `<path>$<lang_fn>$h<hash>`.
pub(crate) fn names_lang_fn(name: &str, lang_fn: &str) -> bool {
    let Some((stem, hash)) = name.rsplit_once("$h") else {
        return false;
    };
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    stem == lang_fn
        || stem
            .strip_suffix(lang_fn)
            .is_some_and(|prefix| prefix.ends_with('$'))
}

/// The lang item function name of an `AssertKind` (`AssertKind::panic_function`).
pub(crate) fn panic_function(msg: &RAssertMessage) -> &'static str {
    match msg {
        RAssertMessage::Overflow { op, .. } => match op {
            BinaryOp::Add => "panic_const_add_overflow",
            BinaryOp::Sub => "panic_const_sub_overflow",
            BinaryOp::Mul => "panic_const_mul_overflow",
            BinaryOp::Div => "panic_const_div_overflow",
            BinaryOp::Rem => "panic_const_rem_overflow",
            BinaryOp::Shr => "panic_const_shr_overflow",
            BinaryOp::Shl => "panic_const_shl_overflow",
            _ => "panic_const_generic_overflow",
        },
        RAssertMessage::OverflowNeg(_) => "panic_const_neg_overflow",
        RAssertMessage::DivisionByZero(_) => "panic_const_div_by_zero",
        RAssertMessage::RemainderByZero(_) => "panic_const_rem_by_zero",
        RAssertMessage::ResumedAfterReturn(kind) => match kind {
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Async,
                ..
            } => "panic_const_async_fn_resumed",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::AsyncGen,
                ..
            } => "panic_const_async_gen_fn_resumed",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Gen,
                ..
            } => "panic_const_gen_fn_none",
            CoroutineKind::Coroutine { .. } => "panic_const_coroutine_resumed",
        },
        RAssertMessage::ResumedAfterPanic(kind) => match kind {
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Async,
                ..
            } => "panic_const_async_fn_resumed_panic",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::AsyncGen,
                ..
            } => "panic_const_async_gen_fn_resumed_panic",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Gen,
                ..
            } => "panic_const_gen_fn_none_panic",
            CoroutineKind::Coroutine { .. } => "panic_const_coroutine_resumed_panic",
        },
        RAssertMessage::ResumedAfterDrop(kind) => match kind {
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Async,
                ..
            } => "panic_const_async_fn_resumed_drop",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::AsyncGen,
                ..
            } => "panic_const_async_gen_fn_resumed_drop",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Gen,
                ..
            } => "panic_const_gen_fn_none_drop",
            CoroutineKind::Coroutine { .. } => "panic_const_coroutine_resumed_drop",
        },
        RAssertMessage::NullPointer => "panic_null_pointer_dereference",
        RAssertMessage::NullReference => "panic_null_reference_construction",
        RAssertMessage::BoundsCheck { .. } => "panic_bounds_check",
        RAssertMessage::MisalignedPointer { .. } => "panic_misaligned_pointer_dereference",
        RAssertMessage::InvalidEnum(_) => "panic_invalid_enum_construction",
    }
}

/// Fallback assertion message used when the program defines no panic lang item.
fn assert_message(msg: &RAssertMessage) -> &'static str {
    match msg {
        RAssertMessage::BoundsCheck { .. } => "index out of bounds",
        RAssertMessage::DivisionByZero(..) => "attempt to divide by zero",
        RAssertMessage::RemainderByZero(..) => {
            "attempt to calculate the remainder with a divisor of zero"
        }
        RAssertMessage::OverflowNeg(..) => "attempt to negate with overflow",
        RAssertMessage::Overflow { .. } => "attempt to compute with overflow",
        _ => "assertion failed",
    }
}

#[cfg(test)]
mod tests {
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, RAssertMessage, RTerm};
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{
        CallerLocation, Origin, OriginId, OriginKind, OriginTable, SourceFact,
    };
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, Body, BodySemantic, CastKind, DefinitionId, FnBody, ItemId,
        Signature,
    };
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
        TypeDescriptor, TypeId, TypeKind,
    };

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::LowerInput;
    use crate::opts::{OptimizerConfig, Opts, Profile};

    fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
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
                is_indirect,
                needs_clone: false,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                byte_element: false,
                shape: match int {
                    Some(i) => mires_object::jir::types::JsShape::Int(i),
                    None => mires_object::jir::types::JsShape::Plain,
                },
                is_freeze: false,
            },
        }
    }

    #[test]
    fn assert_failure_respects_callee_caller_location_for_minimal_vs_full() {
        let mut interns = Interns::new();
        let file_id = interns.intern_str("/Users/secret-host/project/src/lib.rs");
        let fact_id = interns.intern_source_fact(SourceFact {
            file: file_id,
            line: 42,
            col: 7,
        });
        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let str_ty = TypeId(4);
        let ref_str_ty = TypeId(5);
        let loc_ty = TypeId(6);
        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(2, TypeKind::Bool, 1, false));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(4, TypeKind::Str, 0, true));
        let mut ref_str_desc = mk_desc(
            5,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
            false,
        );
        ref_str_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Str);
        interns.types.insert(ref_str_desc);
        let loc_name = interns.intern_str("core::panic::location::Location");
        let loc_short = interns.intern_str("Location");
        let k_file = FieldKey::Name(interns.intern_str("filename"));
        let k_line = FieldKey::Name(interns.intern_str("line"));
        let k_col = FieldKey::Name(interns.intern_str("col"));
        let mut loc_desc = mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 50,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: loc_short,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: k_file,
                            ty: ref_str_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: k_line,
                            ty: usize_ty,
                            offset: 8,
                        },
                        FieldDescriptor {
                            key: k_col,
                            ty: usize_ty,
                            offset: 12,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            16,
            true,
        );
        loc_desc.name = Some(loc_name);
        interns.types.insert(loc_desc);
        let _ = loc_ty;

        let origin = OriginId(0);
        let item_path = interns.intern_str("check_bounds");
        let origins = OriginTable {
            root: Some(fact_id),
            item_path,
            origins: IndexVec::from(vec![Origin {
                kind: OriginKind::Statement,
                source: Some(fact_id),
                local_name: None,
                inline_stack: Vec::new(),
            }]),
            statements: Vec::new(),
            terminators: IndexVec::new(),
            locals: IndexVec::new(),
        };

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
                arguments: vec![bool_ty, usize_ty, usize_ty],
                result: unit,
            },
        );
        let e = FuncBuilder::ENTRY;
        let cond = b.param(bool_ty, origin);
        let idx = b.param(usize_ty, origin);
        let len = b.param(usize_ty, origin);
        b.effect(
            e,
            OpKind::Assert {
                cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len,
                    index: idx,
                },
                track_caller: CallerLocation::Site(fact_id),
            },
            origin,
        );
        b.terminate(e, RTerm::Return(None));
        let func = b.finish();

        let panic_name = "core$panicking$panic_bounds_check$h118399fbe1a8de66";
        let mut summary = ItemSummary::synthetic_available(JsName::from("check_bounds"), None);
        summary.deps.push(JsName::new(panic_name.to_owned()));
        let dummy_body = Body::Function(FnBody {
            item: func.item,
            signature: func.sig.clone(),
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSize));
        let vtables = unsize::VtableIndex::new();
        let heap = HeapPlan::default();
        let js_name = JsName::new("check_bounds".to_owned());

        let lower_with_callee_loc = |callee_takes_loc: bool| {
            let mut items = host::ItemIndex::new();
            items.insert(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 99,
                    },
                    instantiation: 0,
                },
                host::ItemEntry {
                    name: panic_name.to_owned(),
                    params: Some(if callee_takes_loc { 3 } else { 2 }),
                    result: None,
                    arguments: vec![usize_ty, usize_ty],
                    caller_location: callee_takes_loc,
                    caller_location_def: None,
                    is_core: true,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            let _plans_1 = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&origins),
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &_plans_1,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies")
                .into_abi_rewritten_unchanged();
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        // `--panic-fmt minimal`: callee does NOT take location -> zero host path / Location object.
        let minimal_js = lower_with_callee_loc(false);
        assert!(
            !minimal_js.contains("secret-host") && !minimal_js.contains("filename"),
            "minimal assert lowering must omit Location and host paths:\n{minimal_js}"
        );
        assert!(
            minimal_js.contains("panic_bounds_check"),
            "minimal assert lowering must still call panic_bounds_check:\n{minimal_js}"
        );

        // `--panic-fmt full`: callee takes location -> preserves file/line/col.
        let full_js = lower_with_callee_loc(true);
        assert!(
            full_js.contains("secret-host") && full_js.contains("42"),
            "full assert lowering must preserve Location file and line:\n{full_js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test builds RawWakerVTable/RawWaker JIR fixtures and checks positive + fallback lowering"
    )]
    fn fast_thin_ptr_eq_elides_ptr_eq_for_indirect_refs_and_raw_waker_data() {
        let mut interns = Interns::new();
        let bool_ty = TypeId(1);
        let unit = TypeId(2);
        let ptr_const_unit = TypeId(3);
        let vtable_ty = TypeId(4);
        let ref_vtable = TypeId(5);
        let ptr_vtable = TypeId(6);
        let raw_waker_ty = TypeId(7);
        let usize_ty = TypeId(8);

        interns.types.insert(mk_desc(1, TypeKind::Bool, 1, false));
        interns
            .types
            .insert(mk_desc(2, TypeKind::Tuple(Vec::new()), 0, false));
        let mut ptr_u = mk_desc(
            3,
            TypeKind::RawPointer {
                pointee: unit,
                mutable: false,
            },
            4,
            false,
        );
        ptr_u.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(ptr_u);
        interns.types.insert(mk_desc(
            8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));

        let k_clone = FieldKey::Name(interns.intern_str("clone"));
        let vt_short = interns.intern_str("RawWakerVTable");
        let vt_desc = mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: vt_short,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: k_clone,
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            4,
            true,
        );
        interns.types.insert(vt_desc);

        let mut ref_vt = mk_desc(
            5,
            TypeKind::Reference {
                pointee: vtable_ty,
                mutable: false,
            },
            4,
            false,
        );
        ref_vt.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(ref_vt);

        let mut ptr_vt = mk_desc(
            6,
            TypeKind::RawPointer {
                pointee: vtable_ty,
                mutable: false,
            },
            4,
            false,
        );
        ptr_vt.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(ptr_vt);

        let k_data = FieldKey::Name(interns.intern_str("data"));
        let k_vtable = FieldKey::Name(interns.intern_str("vtable"));
        let rw_short = interns.intern_str("RawWaker");
        let rw_desc = mk_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: rw_short,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: k_data,
                            ty: ptr_const_unit,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: k_vtable,
                            ty: ref_vtable,
                            offset: 4,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
            true,
        );
        interns.types.insert(rw_desc);

        let origin = OriginId(0);
        let item_path = interns.intern_str("cmp_vt");
        let origins = OriginTable {
            root: None,
            item_path,
            origins: IndexVec::from(vec![Origin {
                kind: OriginKind::Statement,
                source: None,
                local_name: None,
                inline_stack: Vec::new(),
            }]),
            statements: Vec::new(),
            terminators: IndexVec::new(),
            locals: IndexVec::new(),
        };
        let vtables = unsize::VtableIndex::new();
        let heap = HeapPlan::default();
        let mut items = host::ItemIndex::new();
        items.insert(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            host::ItemEntry {
                name: "core$marker".to_owned(),
                params: Some(0),
                result: Some(unit),
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSize));

        let lower_fn = |name: &str,
                        func: &mires_jir_ssa::repr::Func,
                        byte_views: ByteViewPlan,
                        has_int_to_ptr: bool| {
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let dummy_body = Body::Function(FnBody {
                item: func.item,
                signature: func.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views,
                heap: &heap,
                has_int_to_ptr,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&origins),
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                plans: &plans,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        // 1. Comparing `&RawWakerVTable as *const _ == &RawWakerVTable as *const _` -> `===`.
        let mut b_vt = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 20,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![ref_vtable, ref_vtable],
                result: bool_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let a = b_vt.param(ref_vtable, origin);
        let b = b_vt.param(ref_vtable, origin);
        let pa = b_vt.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: a,
                from: ref_vtable,
                to: ptr_vtable,
            },
            ptr_vtable,
            origin,
        );
        let pb = b_vt.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: b,
                from: ref_vtable,
                to: ptr_vtable,
            },
            ptr_vtable,
            origin,
        );
        let eq = b_vt.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: pa,
                r: pb,
                ty: ptr_vtable,
            },
            bool_ty,
            origin,
        );
        b_vt.terminate(e, RTerm::Return(Some(eq)));
        let f_vt = b_vt.finish();

        let vt_js = lower_fn("cmp_vt", &f_vt, ByteViewPlan::ProxyFreeElideScalar, false);
        assert!(
            !vt_js.contains("__rt.ptr_eq") && !vt_js.contains("__rt.box"),
            "indirect struct ref->raw pointer eq must lower directly to `===` without ptr_eq/box:\n{vt_js}"
        );
        assert!(
            vt_js.contains("==="),
            "indirect struct ref->raw pointer eq must emit `===`:\n{vt_js}"
        );

        // 2. Comparing `RawWaker.data == RawWaker.data` -> inline slot/identity eq without ptr_eq.
        let mut b_rw = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 21,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![raw_waker_ty, raw_waker_ty],
                result: bool_ty,
            },
        );
        let er = FuncBuilder::ENTRY;
        let rw_a = b_rw.param(raw_waker_ty, origin);
        let rw_b = b_rw.param(raw_waker_ty, origin);
        let da = b_rw.op(
            er,
            OpKind::Field {
                base: rw_a,
                variant: None,
                field: 0,
            },
            ptr_const_unit,
            origin,
        );
        let db = b_rw.op(
            er,
            OpKind::Field {
                base: rw_b,
                variant: None,
                field: 0,
            },
            ptr_const_unit,
            origin,
        );
        let deq = b_rw.op(
            er,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: da,
                r: db,
                ty: ptr_const_unit,
            },
            bool_ty,
            origin,
        );
        b_rw.terminate(er, RTerm::Return(Some(deq)));
        let f_rw = b_rw.finish();

        let rw_js = lower_fn(
            "cmp_rw_data",
            &f_rw,
            ByteViewPlan::ProxyFreeElideScalar,
            false,
        );
        assert!(
            !rw_js.contains("__rt.ptr_eq"),
            "RawWaker::data equality must not pull __rt.ptr_eq under ProxyFree:\n{rw_js}"
        );
        assert!(
            rw_js.contains(".$b") && rw_js.contains(".$o"),
            "RawWaker::data equality must compare slot identity fields inline:\n{rw_js}"
        );

        // 3. Negative: `has_int_to_ptr = true` or `ByteViewPlan::RawByteDerefs` must fall back to `__rt.ptr_eq`.
        let rw_fallback_js = lower_fn("cmp_rw_data_full", &f_rw, ByteViewPlan::RawByteDerefs, true);
        assert!(
            rw_fallback_js.contains("__rt.ptr_eq"),
            "RawWaker::data equality must fall back to __rt.ptr_eq under Full/int_to_ptr:\n{rw_fallback_js}"
        );
    }

    #[test]
    fn dead_pure_inline_call_omits_expr_stmt_while_side_effect_call_and_host_keep_it() {
        use mires_object::jir::semantic::{CallSemantic, HostPayload, StandardOperation};

        let mut interns = Interns::new();
        let unit = TypeId(1);
        let usize_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let slice_u32 = TypeId(4);
        let ref_slice_u32 = TypeId(5);
        let vec_u32 = TypeId(6);
        let ref_vec_u32 = TypeId(7);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns
            .types
            .insert(mk_desc(4, TypeKind::Slice(u32_ty), 0, true));
        let mut ref_slice_desc = mk_desc(
            5,
            TypeKind::Reference {
                pointee: slice_u32,
                mutable: false,
            },
            8,
            false,
        );
        ref_slice_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.types.insert(ref_slice_desc);
        let vec_name = interns.intern_str("Vec");
        let k_buf = FieldKey::Name(interns.intern_str("buf"));
        let k_len = FieldKey::Name(interns.intern_str("len"));
        let mut vec_desc = mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 60,
                },
                args: vec![u32_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: vec_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: k_buf,
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: k_len,
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Vec(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            8,
            true,
        );
        vec_desc.js.is_indirect = true;
        interns.types.insert(vec_desc);
        let mut ref_vec_desc = mk_desc(
            7,
            TypeKind::Reference {
                pointee: vec_u32,
                mutable: false,
            },
            4,
            false,
        );
        ref_vec_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(ref_vec_desc);

        let origin = OriginId(0);
        let s_as_slice = interns.intern_str("native_vec_as_slice");
        let s_effect = interns.intern_str("side_effect_fn");
        let s_host_getter = interns.intern_str("host_getter_fn");
        let extern_bytes = interns.intern_bytes(b"3.gg.-.0,12.offsetHeight");

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 61,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![ref_vec_u32],
                result: unit,
            },
        );
        let e = FuncBuilder::ENTRY;
        let v_param = b.param(ref_vec_u32, origin);
        // 1. Dead pure inline `NativeVecAsSlice`: lowers to droppable `{$b, $o, $l}` -> MUST NOT emit!
        let _dead_slice = b.op(
            e,
            OpKind::Call {
                callee: mires_jir_ssa::repr::RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 62,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_slice,
                },
                args: vec![v_param],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            ref_slice_u32,
            origin,
        );
        // 2. Dead ordinary call -> NOT droppable -> MUST emit `side_effect_fn()`!
        let _dead_call = b.op(
            e,
            OpKind::Call {
                callee: mires_jir_ssa::repr::RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 63,
                        },
                        instantiation: 0,
                    },
                    link_name: s_effect,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            u32_ty,
            origin,
        );
        // 3. Dead `#[js_extern]` getter call -> lowers to droppable `globalThis.offsetHeight`
        //    Member expr, which may invoke a JS getter -> MUST STILL emit!
        let _dead_host = b.op(
            e,
            OpKind::Call {
                callee: mires_jir_ssa::repr::RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 64,
                        },
                        instantiation: 0,
                    },
                    link_name: s_host_getter,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(extern_bytes)),
            },
            u32_ty,
            origin,
        );
        b.terminate(e, RTerm::Return(None));
        let func = b.finish();

        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let heap = HeapPlan::default().with_native_vec(true);
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::default())
            .with_profile(Some(Profile::ReleaseSpeed));
        let plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            heap: &heap,
            ..crate::lower::WholeProgramPlans::default()
        };
        let fn_name = JsName::new("dead_pure_and_effect_calls".to_owned());
        let summary = ItemSummary::synthetic_available(fn_name.clone(), Some(func.item))
            .with_abi(Some(func.sig.abi));
        let body = Body::Function(FnBody {
            item: func.item,
            signature: func.sig.clone(),
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let input = LowerInput {
            name: &fn_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &plans,
            str_repr: crate::lower::StrWireRepr::Bytes,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            ascii: None,
        };
        let verified = func
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
            .expect("func verifies");
        let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
        let js = jsast::stmt_to_string(&lowered.decl);
        assert!(
            !js.contains("$b:") && !js.contains("$o:") && !js.contains("$l:"),
            "dead pure NativeVecAsSlice must not emit dead object literal statement:\n{js}"
        );
        assert!(
            js.contains("side_effect_fn()"),
            "SOUNDNESS: dead ordinary call must still be emitted:\n{js}"
        );
        assert!(
            js.contains("offsetHeight"),
            "SOUNDNESS: dead Host getter read must still be emitted:\n{js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs JIR fixtures covering read_via_copy, pod_init_slot, and TypeofUnion equality fast paths and fail-closed controls"
    )]
    fn wave2a_batch4_copy_read_via_copy_typeof_union_eq_and_pod_init_slot_elision() {
        use crate::analysis::heap::HeapPlan;
        use crate::opts::{Opts, Profile};
        use mires_jir_ssa::repr::{
            BlockTarget, CellId, FuncBuilder, OpKind, RTerm, Root, SwitchCase,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{ItemSummary, JsName};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BinaryOp, Body, BodySemantic, CastKind, ConstTree, DefinitionId, FnBody,
            ItemId, Signature, TypeId,
        };
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, FloatWidth, IntFacts,
            IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
            SpecializedEnumRepr, StructMeta, TransparentField, TypeDescriptor, TypeKind, TypeofTag,
            TypeofUnionRepr, TypeofVariant, VariantDescriptor, VariantIdx, WireEnumRepr,
        };
        use std::num::NonZeroU64;

        let origin = OriginId(0);
        let opts = Opts::for_profile(Profile::ReleaseSpeed);
        let lower_func = |name: &str,
                          interns: &Interns,
                          func: mires_jir_ssa::repr::Func,
                          heap: &HeapPlan|
         -> String {
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap,
                ..crate::lower::WholeProgramPlans::default()
            };
            let fn_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(fn_name.clone(), Some(func.item))
                .with_abi(Some(func.sig.abi));
            let body = Body::Function(FnBody {
                item: func.item,
                signature: func.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let input = LowerInput {
                name: &fn_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns,
                table: &interns.types,
                opts: &opts,
                plans: &plans,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                ascii: None,
            };
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        // 1. Task 3 + Task 8b: `read_via_copy` + `write_via_move` clone elision (and fail-closed on
        //    thin indirect overwrite), PLUS dead `pod_init_slot` elision before `copy_nonoverlapping`.
        {
            let mut interns = Interns::new();
            let s_circle = interns.intern_str("Circle");
            let s_mu = interns.intern_str("MaybeUninit");
            let s_x = interns.intern_str("x");
            let s_r = interns.intern_str("r");
            let s_read = interns.intern_str("read_via_copy");
            let s_write = interns.intern_str("write_via_move");
            let s_copy = interns.intern_str("copy_nonoverlapping");
            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let s_opt = interns.intern_str("Option");

            let t_unit = TypeId(1);
            let t_usize = TypeId(2);
            let t_f64 = TypeId(3);
            let t_circle = TypeId(4);
            let t_opt_circle = TypeId(5);
            let t_ptr_opt = TypeId(6);
            let t_ptr_circle = TypeId(7);
            let t_mu_circle = TypeId(8);
            let t_ptr_mu = TypeId(9);
            let t_cptr_circle = TypeId(10);

            interns.types.insert(TypeDescriptor {
                id: t_unit,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: JsFacts::plain(t_unit),
            });
            interns.types.insert(TypeDescriptor {
                id: t_usize,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: false,
                        width: IntWidth::W32,
                    }),
                    ..JsFacts::plain(t_usize)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_f64,
                name: None,
                kind: TypeKind::Float(FloatWidth::F64),
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: JsFacts::plain(t_f64),
            });
            interns.types.insert(TypeDescriptor {
                id: t_circle,
                name: Some(s_circle),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 1,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_circle,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_x),
                                ty: t_f64,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_r),
                                ty: t_f64,
                                offset: 8,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(t_circle)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_opt_circle,
                name: Some(s_opt),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 2,
                    },
                    args: vec![t_circle],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_none,
                                logical_discr: 0,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: s_some,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: t_circle,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: true,
                    shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                    ..JsFacts::plain(t_opt_circle)
                },
            });
            interns.types.set_specialized_enum_repr(
                t_opt_circle,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
            interns.types.insert(TypeDescriptor {
                id: t_ptr_opt,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_opt_circle,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(t_ptr_opt)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_ptr_circle,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_circle,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(t_ptr_circle)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_cptr_circle,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_circle,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(t_cptr_circle)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_mu_circle,
                name: Some(s_mu),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 3,
                    },
                    args: vec![t_circle],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Union {
                        name: s_mu,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: t_circle,
                            offset: 0,
                        }]),
                        opaque: false,
                    },
                },
                layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: true,
                    transparent: Some(TransparentField {
                        field: mires_object::jir::types::FieldIdx(0),
                        ty: t_circle,
                    }),
                    peeled: t_circle,
                    crosses_transparent_union: true,
                    ..JsFacts::plain(t_mu_circle)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_ptr_mu,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_mu_circle,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(t_ptr_mu)
                },
            });

            let clean = HeapPlan::default().with_no_boxes();

            // 1a. `read_via_copy(p: *mut Option<Circle>)` followed immediately by
            //     `write_via_move(p, None)` elides the Circle clone!
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 20,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ptr_opt],
                    result: t_opt_circle,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(t_ptr_opt, origin);
            let old = b.op(
                e,
                OpKind::Intrinsic {
                    name: s_read,
                    types: vec![t_opt_circle],
                    fallback: None,
                    args: vec![p],
                    track_caller: CallerLocation::None,
                },
                t_opt_circle,
                origin,
            );
            let none_val = b.op(
                e,
                OpKind::Aggregate {
                    ty: t_opt_circle,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                t_opt_circle,
                origin,
            );
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: s_write,
                    types: vec![t_opt_circle],
                    fallback: None,
                    args: vec![p, none_val],
                    track_caller: CallerLocation::None,
                },
                origin,
            );
            b.terminate(e, RTerm::Return(Some(old)));
            let js_take = lower_func("opt_take_circle", &interns, b.finish(), &clean);
            assert!(
                !js_take.contains("{ x:") && !js_take.contains("r:"),
                "overwritten read_via_copy on NullNiche Option<Circle> must transfer without cloning:\n{js_take}"
            );

            // 1b. Dead `pod_init_slot` cast elision: `Cell<MaybeUninit<Circle>>` -> cast to
            //     `*mut Circle` -> `copy_nonoverlapping(src, dst, 1)` -> second cast to
            //     `*const Circle` -> `copy_nonoverlapping(tmp, dst2, 1)` elides ALL `pod_init_slot`!
            let mut b2 = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 21,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_cptr_circle, t_ptr_circle],
                    result: t_unit,
                },
            );
            let e2 = FuncBuilder::ENTRY;
            let src_p = b2.param(t_cptr_circle, origin);
            let dst_p = b2.param(t_ptr_circle, origin);
            let tmp_cell: CellId = b2.cell(t_mu_circle, true, origin);
            b2.effect(e2, OpKind::CellAlloc(tmp_cell), origin);
            let raw_mu = b2.op(
                e2,
                OpKind::RawView {
                    root: Root::Cell(tmp_cell),
                    path: Vec::new(),
                    mutable: true,
                },
                t_ptr_mu,
                origin,
            );
            let cast1 = b2.op(
                e2,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_mu,
                    from: t_ptr_mu,
                    to: t_ptr_circle,
                },
                t_ptr_circle,
                origin,
            );
            let one = b2.op(
                e2,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_usize,
                origin,
            );
            b2.effect(
                e2,
                OpKind::Intrinsic {
                    name: s_copy,
                    types: vec![t_circle],
                    fallback: None,
                    args: vec![src_p, cast1, one],
                    track_caller: CallerLocation::None,
                },
                origin,
            );
            let raw_mu2 = b2.op(
                e2,
                OpKind::RawView {
                    root: Root::Cell(tmp_cell),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ptr_mu,
                origin,
            );
            let cast2 = b2.op(
                e2,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_mu2,
                    from: t_ptr_mu,
                    to: t_cptr_circle,
                },
                t_cptr_circle,
                origin,
            );
            b2.effect(
                e2,
                OpKind::Intrinsic {
                    name: s_copy,
                    types: vec![t_circle],
                    fallback: None,
                    args: vec![cast2, dst_p, one],
                    track_caller: CallerLocation::None,
                },
                origin,
            );
            b2.terminate(e2, RTerm::Return(None));
            let js_no_pod = lower_func("mu_copy_no_pod_init", &interns, b2.finish(), &clean);
            assert!(
                !js_no_pod.contains("pod_init_slot"),
                "overwritten MaybeUninit<Circle> cast + post-init cast must elide __rt.pod_init_slot:\n{js_no_pod}"
            );

            // 1c. Negative: `MaybeUninit<Circle>` cast passed to unknown read (`Deref`) MUST KEEP
            //     `__rt.pod_init_slot`.
            let mut b3 = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 22,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 0,
                        ..AbiSignature::default()
                    },
                    arguments: Vec::new(),
                    result: t_f64,
                },
            );
            let e3 = FuncBuilder::ENTRY;
            let tmp_cell3 = b3.cell(t_mu_circle, true, origin);
            b3.effect(e3, OpKind::CellAlloc(tmp_cell3), origin);
            let raw_mu3 = b3.op(
                e3,
                OpKind::RawView {
                    root: Root::Cell(tmp_cell3),
                    path: Vec::new(),
                    mutable: true,
                },
                t_ptr_mu,
                origin,
            );
            let cast3 = b3.op(
                e3,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_mu3,
                    from: t_ptr_mu,
                    to: t_ptr_circle,
                },
                t_ptr_circle,
                origin,
            );
            let read_c = b3.op(e3, OpKind::Deref(cast3), t_circle, origin);
            let x_val = b3.op(
                e3,
                OpKind::Field {
                    base: read_c,
                    variant: None,
                    field: 0,
                },
                t_f64,
                origin,
            );
            b3.terminate(e3, RTerm::Return(Some(x_val)));
            let js_keep_pod = lower_func("mu_read_keeps_pod_init", &interns, b3.finish(), &clean);
            assert!(
                js_keep_pod.contains("pod_init_slot"),
                "SOUNDNESS: uninitialized MaybeUninit<Circle> cast read before overwrite must keep pod_init_slot:\n{js_keep_pod}"
            );
        }

        // 2. Task 5: `TypeofUnion(u32, bool)` PartialEq diamond emits `a === b` directly,
        //    standalone discriminant eq emits `typeof a === typeof b`, and `f64` fails closed!
        {
            let mut interns = Interns::new();
            let s_num = interns.intern_str("Num");
            let s_flag = interns.intern_str("Flag");
            let s_key = interns.intern_str("Key");

            let t_bool = TypeId(1);
            let t_u32 = TypeId(2);
            let t_f64 = TypeId(3);
            let t_key = TypeId(4);
            let t_key_f64 = TypeId(5);
            let t_discr = TypeId(6);

            interns.types.insert(TypeDescriptor {
                id: t_bool,
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts::sized(1, NonZeroU64::MIN),
                js: JsFacts::plain(t_bool),
            });
            interns.types.insert(TypeDescriptor {
                id: t_u32,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: false,
                        width: IntWidth::W32,
                    }),
                    ..JsFacts::plain(t_u32)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_discr,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                layout: LayoutFacts::sized(1, NonZeroU64::MIN),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: false,
                        width: IntWidth::W8,
                    }),
                    ..JsFacts::plain(t_discr)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_f64,
                name: None,
                kind: TypeKind::Float(FloatWidth::F64),
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: JsFacts::plain(t_f64),
            });
            let mk_tu = |id: TypeId, hash: u64, num_ty: TypeId| TypeDescriptor {
                id,
                name: Some(s_key),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_num,
                                logical_discr: 0,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: num_ty,
                                    offset: 0,
                                }]),
                            },
                            VariantDescriptor {
                                name: s_flag,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: t_bool,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: false,
                    shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                    ..JsFacts::plain(id)
                },
            };
            interns.types.insert(mk_tu(t_key, 30, t_u32));
            interns.types.insert(mk_tu(t_key_f64, 31, t_f64));
            let tu_repr = TypeofUnionRepr::try_new(&[
                TypeofVariant::payload(TypeofTag::Number, mires_object::jir::types::FieldIdx(0))
                    .expect("number variant"),
                TypeofVariant::payload(TypeofTag::Boolean, mires_object::jir::types::FieldIdx(0))
                    .expect("bool variant"),
            ])
            .expect("valid typeof union");
            interns
                .types
                .set_specialized_enum_repr(t_key, SpecializedEnumRepr::TypeofUnion(tu_repr));
            interns
                .types
                .set_specialized_enum_repr(t_key_f64, SpecializedEnumRepr::TypeofUnion(tu_repr));

            assert!(
                crate::lower::js::rvalue::typeof_union_is_disjoint_non_float_primitives(
                    &interns.types,
                    t_key,
                    tu_repr,
                    false,
                )
            );
            assert!(
                !crate::lower::js::rvalue::typeof_union_is_disjoint_non_float_primitives(
                    &interns.types,
                    t_key_f64,
                    tu_repr,
                    false,
                )
            );

            // Standalone discriminant equality on `TypeofUnion(u32, bool)` emits `typeof a === typeof b`
            // instead of `(typeof a === "number" ? 0 : 1) === (typeof b === "number" ? 0 : 1)`!
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 32,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_key, t_key],
                    result: t_bool,
                },
            );
            let e = FuncBuilder::ENTRY;
            let a = b.param(t_key, origin);
            let bv = b.param(t_key, origin);
            let da = b.op(e, OpKind::Discriminant(a), t_discr, origin);
            let db = b.op(e, OpKind::Discriminant(bv), t_discr, origin);
            let eq = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: da,
                    r: db,
                    ty: t_discr,
                },
                t_bool,
                origin,
            );
            b.terminate(e, RTerm::Return(Some(eq)));
            let clean = HeapPlan::default().with_no_boxes();
            let js_discr = lower_func("tu_discr_eq", &interns, b.finish(), &clean);
            assert!(
                js_discr.contains("typeof") && !js_discr.contains("? 0 : 1"),
                "TypeofUnion discriminant eq must fold to `typeof a === typeof b`:\n{js_discr}"
            );

            // Full PartialEq diamond on `TypeofUnion(u32, bool)` emits direct `a === b`!
            let mut bp = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 33,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_key, t_key],
                    result: t_bool,
                },
            );
            let ep = FuncBuilder::ENTRY;
            let bb_match = bp.block();
            let bb_num = bp.block();
            let bb_flag = bp.block();
            let bb_false = bp.block();
            let bb_join = bp.block();
            let pa = bp.param(t_key, origin);
            let pb = bp.param(t_key, origin);
            let pda = bp.op(ep, OpKind::Discriminant(pa), t_discr, origin);
            let pdb = bp.op(ep, OpKind::Discriminant(pb), t_discr, origin);
            let peq = bp.op(
                ep,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: pda,
                    r: pdb,
                    ty: t_discr,
                },
                t_bool,
                origin,
            );
            bp.terminate(
                ep,
                RTerm::Switch {
                    scrut: peq,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(0, bb_false)],
                    default: BlockTarget::bare(bb_match),
                },
            );
            bp.terminate(
                bb_match,
                RTerm::Switch {
                    scrut: pda,
                    scrut_ty: t_discr,
                    cases: vec![SwitchCase::bare(0, bb_num)],
                    default: BlockTarget::bare(bb_flag),
                },
            );
            let na = bp.op(
                bb_num,
                OpKind::Field {
                    base: pa,
                    variant: Some(0),
                    field: 0,
                },
                t_u32,
                origin,
            );
            let nb = bp.op(
                bb_num,
                OpKind::Field {
                    base: pb,
                    variant: Some(0),
                    field: 0,
                },
                t_u32,
                origin,
            );
            let neq = bp.op(
                bb_num,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: na,
                    r: nb,
                    ty: t_u32,
                },
                t_bool,
                origin,
            );
            bp.terminate(bb_num, RTerm::Goto(BlockTarget::new(bb_join, vec![neq])));
            let fa = bp.op(
                bb_flag,
                OpKind::Field {
                    base: pa,
                    variant: Some(1),
                    field: 0,
                },
                t_bool,
                origin,
            );
            let fb = bp.op(
                bb_flag,
                OpKind::Field {
                    base: pb,
                    variant: Some(1),
                    field: 0,
                },
                t_bool,
                origin,
            );
            let feq = bp.op(
                bb_flag,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: fa,
                    r: fb,
                    ty: t_bool,
                },
                t_bool,
                origin,
            );
            bp.terminate(bb_flag, RTerm::Goto(BlockTarget::new(bb_join, vec![feq])));
            let c_false = bp.op(
                bb_false,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                t_bool,
                origin,
            );
            bp.terminate(
                bb_false,
                RTerm::Goto(BlockTarget::new(bb_join, vec![c_false])),
            );
            let joined = bp.block_param(bb_join, t_bool, origin);
            bp.terminate(bb_join, RTerm::Return(Some(joined)));
            let js_peq = lower_func("tu_partial_eq", &interns, bp.finish(), &clean);
            assert!(
                js_peq.contains("$v0 === $v1")
                    && !js_peq.contains("if (")
                    && !js_peq.contains("switch ("),
                "disjoint non-float TypeofUnion PartialEq must collapse directly to `$v0 === $v1`:\n{js_peq}"
            );

            // LICM-hoisted `Discriminant(a)` in a loop with direct-branch `break f` mismatch
            // (exact `preact` `find_matching_index` shape) fuses to `a === b` with zero `typeof`!
            let mut bl = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 34,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_key, t_key, t_u32],
                    result: t_bool,
                },
            );
            let le = FuncBuilder::ENTRY;
            let l_hdr = bl.block();
            let l_match = bl.block();
            let l_join = bl.block();
            let l_hit = bl.block();
            let l_miss = bl.block();
            let la = bl.param(t_key, origin);
            let lb = bl.param(t_key, origin);
            let ln = bl.param(t_u32, origin);
            // Hoisted out of the loop!
            let lda_hoisted = bl.op(le, OpKind::Discriminant(la), t_discr, origin);
            let lc0 = bl.op(
                le,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                origin,
            );
            let lc1 = bl.op(
                le,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                origin,
            );
            let li = bl.block_param(l_hdr, t_u32, origin);
            bl.terminate(le, RTerm::Goto(BlockTarget::new(l_hdr, vec![lc0])));

            let ldb = bl.op(l_hdr, OpKind::Discriminant(lb), t_discr, origin);
            let lcmp = bl.op(
                l_hdr,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: lda_hoisted,
                    r: ldb,
                    ty: t_discr,
                },
                t_bool,
                origin,
            );
            bl.terminate(
                l_hdr,
                RTerm::Switch {
                    scrut: lcmp,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(0, l_miss)],
                    default: BlockTarget::bare(l_match),
                },
            );
            let l_num = bl.block();
            let l_flag = bl.block();
            bl.terminate(
                l_match,
                RTerm::Switch {
                    scrut: lda_hoisted,
                    scrut_ty: t_discr,
                    cases: vec![SwitchCase::bare(0, l_num)],
                    default: BlockTarget::bare(l_flag),
                },
            );
            let lna = bl.op(
                l_num,
                OpKind::Field {
                    base: la,
                    variant: Some(0),
                    field: 0,
                },
                t_u32,
                origin,
            );
            let lnb = bl.op(
                l_num,
                OpKind::Field {
                    base: lb,
                    variant: Some(0),
                    field: 0,
                },
                t_u32,
                origin,
            );
            let lneq = bl.op(
                l_num,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: lna,
                    r: lnb,
                    ty: t_u32,
                },
                t_bool,
                origin,
            );
            bl.terminate(l_num, RTerm::Goto(BlockTarget::new(l_join, vec![lneq])));
            let lfa = bl.op(
                l_flag,
                OpKind::Field {
                    base: la,
                    variant: Some(1),
                    field: 0,
                },
                t_bool,
                origin,
            );
            let lfb = bl.op(
                l_flag,
                OpKind::Field {
                    base: lb,
                    variant: Some(1),
                    field: 0,
                },
                t_bool,
                origin,
            );
            let lfeq = bl.op(
                l_flag,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: lfa,
                    r: lfb,
                    ty: t_bool,
                },
                t_bool,
                origin,
            );
            bl.terminate(l_flag, RTerm::Goto(BlockTarget::new(l_join, vec![lfeq])));

            let l_joined = bl.block_param(l_join, t_bool, origin);
            bl.terminate(
                l_join,
                RTerm::Switch {
                    scrut: l_joined,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(1, l_hit)],
                    default: BlockTarget::bare(l_miss),
                },
            );
            let l_true = bl.op(
                l_hit,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                t_bool,
                origin,
            );
            bl.terminate(l_hit, RTerm::Return(Some(l_true)));

            let l_next = bl.op(
                l_miss,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: li,
                    r: lc1,
                    ty: t_u32,
                },
                t_u32,
                origin,
            );
            let l_more = bl.op(
                l_miss,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: l_next,
                    r: ln,
                    ty: t_u32,
                },
                t_bool,
                origin,
            );
            let l_done = bl.block();
            bl.terminate(
                l_miss,
                RTerm::Switch {
                    scrut: l_more,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::new(1, BlockTarget::new(l_hdr, vec![l_next]))],
                    default: BlockTarget::bare(l_done),
                },
            );
            let l_false = bl.op(
                l_done,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                t_bool,
                origin,
            );
            bl.terminate(l_done, RTerm::Return(Some(l_false)));

            let js_licm = lower_func("tu_licm_loop_eq", &interns, bl.finish(), &clean);
            let loop_body = js_licm
                .split("for (;;)")
                .nth(1)
                .expect("tu_licm_loop_eq must emit a loop");
            assert!(
                loop_body.contains("$v0 === $v1")
                    && !loop_body.contains("typeof")
                    && !loop_body.contains("? 0 : 1")
                    && !loop_body.contains("switch"),
                "LICM-hoisted Discriminant in loop with direct-branch mismatch must fuse loop body to `$v0 === $v1` without `typeof`/`? 0 : 1`/`switch`:\n{js_licm}"
            );

            // `NullNiche(TypeofUnion(u32, bool))` PartialEq fuses to `$v0 === $v1`, while
            // `NullNiche(TypeofUnion(f64, bool))` and standalone discriminant eq MUST fail closed!
            let s_opt = interns.intern_str("Option");
            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let t_opt_key = TypeId(40);
            let t_opt_f64_key = TypeId(41);
            let mk_opt = |id: TypeId, hash: u64, inner: TypeId| TypeDescriptor {
                id,
                name: Some(s_opt),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_none,
                                logical_discr: 0,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: s_some,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: inner,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: false,
                    shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                    ..JsFacts::plain(id)
                },
            };
            interns.types.insert(mk_opt(t_opt_key, 40, t_key));
            interns.types.insert(mk_opt(t_opt_f64_key, 41, t_key_f64));
            for opt_ty in [t_opt_key, t_opt_f64_key] {
                interns.types.set_specialized_enum_repr(
                    opt_ty,
                    SpecializedEnumRepr::NullNiche {
                        none_variant: VariantIdx(0),
                        some_variant: VariantIdx(1),
                    },
                );
            }
            assert!(
                crate::lower::js::rvalue::null_niche_of_disjoint_non_float_primitives(
                    &interns.types,
                    t_opt_key,
                    false,
                )
                .is_some()
            );
            assert!(
                crate::lower::js::rvalue::null_niche_of_disjoint_non_float_primitives(
                    &interns.types,
                    t_opt_f64_key,
                    false,
                )
                .is_none(),
                "NullNiche(TypeofUnion(f64, bool)) must fail closed (NaN/-0)"
            );

            // Positive: full `Option<Key>` PartialEq diamond emits `$v0 === $v1` directly!
            let mut bo = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 42,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_opt_key, t_opt_key],
                    result: t_bool,
                },
            );
            let oe = FuncBuilder::ENTRY;
            let o_match = bo.block();
            let o_none = bo.block();
            let o_some = bo.block();
            let o_false = bo.block();
            let o_join = bo.block();
            let o_inner_match = bo.block();
            let o_inner_num = bo.block();
            let o_inner_flag = bo.block();
            let o_inner_false = bo.block();
            let oa = bo.param(t_opt_key, origin);
            let ob = bo.param(t_opt_key, origin);
            let oda = bo.op(oe, OpKind::Discriminant(oa), t_discr, origin);
            let odb = bo.op(oe, OpKind::Discriminant(ob), t_discr, origin);
            let oeq = bo.op(
                oe,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: oda,
                    r: odb,
                    ty: t_discr,
                },
                t_bool,
                origin,
            );
            bo.terminate(
                oe,
                RTerm::Switch {
                    scrut: oeq,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(0, o_false)],
                    default: BlockTarget::bare(o_match),
                },
            );
            bo.terminate(
                o_match,
                RTerm::Switch {
                    scrut: oda,
                    scrut_ty: t_discr,
                    cases: vec![SwitchCase::bare(0, o_none)],
                    default: BlockTarget::bare(o_some),
                },
            );
            let o_true = bo.op(
                o_none,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                t_bool,
                origin,
            );
            bo.terminate(o_none, RTerm::Goto(BlockTarget::new(o_join, vec![o_true])));
            let o_cf = bo.op(
                o_false,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                t_bool,
                origin,
            );
            bo.terminate(o_false, RTerm::Goto(BlockTarget::new(o_join, vec![o_cf])));

            let ua = bo.op(
                o_some,
                OpKind::Field {
                    base: oa,
                    variant: Some(1),
                    field: 0,
                },
                t_key,
                origin,
            );
            let ub = bo.op(
                o_some,
                OpKind::Field {
                    base: ob,
                    variant: Some(1),
                    field: 0,
                },
                t_key,
                origin,
            );
            let uda = bo.op(o_some, OpKind::Discriminant(ua), t_discr, origin);
            let udb = bo.op(o_some, OpKind::Discriminant(ub), t_discr, origin);
            let ueq = bo.op(
                o_some,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: uda,
                    r: udb,
                    ty: t_discr,
                },
                t_bool,
                origin,
            );
            bo.terminate(
                o_some,
                RTerm::Switch {
                    scrut: ueq,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(0, o_inner_false)],
                    default: BlockTarget::bare(o_inner_match),
                },
            );
            let o_icf = bo.op(
                o_inner_false,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                t_bool,
                origin,
            );
            bo.terminate(
                o_inner_false,
                RTerm::Goto(BlockTarget::new(o_join, vec![o_icf])),
            );
            bo.terminate(
                o_inner_match,
                RTerm::Switch {
                    scrut: uda,
                    scrut_ty: t_discr,
                    cases: vec![SwitchCase::bare(0, o_inner_num)],
                    default: BlockTarget::bare(o_inner_flag),
                },
            );
            let una = bo.op(
                o_inner_num,
                OpKind::Field {
                    base: ua,
                    variant: Some(0),
                    field: 0,
                },
                t_u32,
                origin,
            );
            let unb = bo.op(
                o_inner_num,
                OpKind::Field {
                    base: ub,
                    variant: Some(0),
                    field: 0,
                },
                t_u32,
                origin,
            );
            let uneq = bo.op(
                o_inner_num,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: una,
                    r: unb,
                    ty: t_u32,
                },
                t_bool,
                origin,
            );
            bo.terminate(
                o_inner_num,
                RTerm::Goto(BlockTarget::new(o_join, vec![uneq])),
            );
            let ufa = bo.op(
                o_inner_flag,
                OpKind::Field {
                    base: ua,
                    variant: Some(1),
                    field: 0,
                },
                t_bool,
                origin,
            );
            let ufb = bo.op(
                o_inner_flag,
                OpKind::Field {
                    base: ub,
                    variant: Some(1),
                    field: 0,
                },
                t_bool,
                origin,
            );
            let ufeq = bo.op(
                o_inner_flag,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: ufa,
                    r: ufb,
                    ty: t_bool,
                },
                t_bool,
                origin,
            );
            bo.terminate(
                o_inner_flag,
                RTerm::Goto(BlockTarget::new(o_join, vec![ufeq])),
            );
            let o_res = bo.block_param(o_join, t_bool, origin);
            bo.terminate(o_join, RTerm::Return(Some(o_res)));

            let js_opt_peq = lower_func("null_niche_tu_partial_eq", &interns, bo.finish(), &clean);
            assert!(
                js_opt_peq.contains("$v0 === $v1") && !js_opt_peq.contains("typeof"),
                "NullNiche(TypeofUnion(u32, bool)) PartialEq must fuse to `$v0 === $v1`:\n{js_opt_peq}"
            );

            // Negative: standalone `Discriminant(opt_a) == Discriminant(opt_b)` MUST NOT fuse
            // to `$v0 === $v1` (`Some(1)` and `Some(2)` share the same discriminant!).
            let mut bs = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 43,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_opt_key, t_opt_key],
                    result: t_bool,
                },
            );
            let se = FuncBuilder::ENTRY;
            let sa = bs.param(t_opt_key, origin);
            let sbv = bs.param(t_opt_key, origin);
            let sda = bs.op(se, OpKind::Discriminant(sa), t_discr, origin);
            let sdb = bs.op(se, OpKind::Discriminant(sbv), t_discr, origin);
            let seq = bs.op(
                se,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: sda,
                    r: sdb,
                    ty: t_discr,
                },
                t_bool,
                origin,
            );
            bs.terminate(se, RTerm::Return(Some(seq)));
            let js_opt_discr = lower_func("null_niche_discr_only", &interns, bs.finish(), &clean);
            assert!(
                !js_opt_discr.contains("$v0 === $v1") && js_opt_discr.contains("null"),
                "standalone NullNiche discriminant eq must compare nullness, not `$v0 === $v1`:\n{js_opt_discr}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises param_cell switch arms, loop clean-rebind, fresh Aggregate, and fail-closed aliasing controls"
    )]
    fn dead_source_copy_elides_param_cell_switch_and_loop_rebind_and_fails_closed_on_aliases() {
        use crate::analysis::heap::HeapPlan;
        use crate::opts::{Opts, Profile};
        use mires_jir_ssa::repr::{
            BlockTarget, FuncBuilder, OpKind, Proj, RCallee, RTerm, Root, SwitchCase,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{ItemSummary, JsName};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, FnBody, ItemId,
            Signature, TypeId,
        };
        use mires_object::jir::types::{
            AdtKind, DropKind, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth,
            JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
            StructCandidate, StructMeta, TypeDescriptor, TypeKind,
        };
        use std::num::NonZeroU64;

        let origin = OriginId(0);
        let mut interns = Interns::new();
        let s_value = interns.intern_str("value");
        let s_issues = interns.intern_str("issues");
        let s_mutate = interns.intern_str("mutate_payload");
        let s_next_issue = interns.intern_str("next_issue");
        let s_push_issue = interns.intern_str("push_issue");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_jsval = TypeId(3);
        let t_vec = TypeId(4);
        let t_payload = TypeId(5);
        let t_mut_payload = TypeId(6);
        let t_mut_vec = TypeId(7);
        let t_copy_pair = TypeId(8);

        let sized = |b: u64| LayoutFacts::sized(b, NonZeroU64::new(4).unwrap());
        let def = |h: u64| DefinitionId {
            crate_id: 1,
            local_hash: h,
        };

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_jsval,
            name: None,
            kind: TypeKind::Adt {
                def: def(900),
                args: Vec::new(),
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_value,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(4),
            js: JsFacts::plain(t_jsval),
        });
        let mut vec_layout = sized(12);
        vec_layout.drop = DropKind::Own;
        interns.types.insert(TypeDescriptor {
            id: t_vec,
            name: None,
            kind: TypeKind::Adt {
                def: def(901),
                args: vec![t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_issues,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: vec_layout,
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_vec)
            },
        });
        let mut payload_layout = sized(16);
        payload_layout.drop = DropKind::Structural;
        interns.types.insert(TypeDescriptor {
            id: t_payload,
            name: None,
            kind: TypeKind::Adt {
                def: def(902),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_value,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_value),
                            ty: t_jsval,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_issues),
                            ty: t_vec,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: payload_layout,
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_payload)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_payload,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_payload,
                mutable: true,
            },
            layout: sized(4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_mut_payload)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_vec,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_vec,
                mutable: true,
            },
            layout: sized(4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_mut_vec)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_copy_pair,
            name: None,
            kind: TypeKind::Adt {
                def: def(903),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_value,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_value),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_issues),
                            ty: t_u32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_copy_pair)
            },
        });

        let lower_js = |name: &str, func: mires_jir_ssa::repr::Func| -> String {
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let heap = HeapPlan::default().with_native_vec(true);
            let opts = Opts::default()
                .with_optimizer(OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                heap: &heap,
                ..crate::lower::WholeProgramPlans::default()
            };
            let fn_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(fn_name.clone(), Some(func.item))
                .with_abi(Some(func.sig.abi));
            let body = Body::Function(FnBody {
                item: func.item,
                signature: func.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let input = LowerInput {
                name: &fn_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                plans: &plans,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                ascii: None,
            };
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        // 1. Positive (`zod::parse::parse` shape): `param_cell` Payload stored in entry, scalar
        //    field observed in entry, mutated via `&mut payload` in arm 1, `CellLoad -> Copy` in
        //    both arm 0 and arm 1 -> ZERO structural `{ value: ..., issues: ... }` clones!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(910),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_u32, t_payload],
                    result: t_payload,
                },
            );
            let e = FuncBuilder::ENTRY;
            let tag = b.param(t_u32, origin);
            let param_p = b.param(t_payload, origin);
            let cell = b.cell(t_payload, false, origin);
            b.effect(e, OpKind::CellAlloc(cell), origin);
            b.effect(e, OpKind::CellStore { cell, v: param_p }, origin);
            let p0 = b.op(e, OpKind::CellLoad(cell), t_payload, origin);
            let _val = b.op(
                e,
                OpKind::Field {
                    base: p0,
                    variant: None,
                    field: 0,
                },
                t_jsval,
                origin,
            );
            let arm0 = b.block();
            let arm1 = b.block();
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: tag,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::bare(0, arm0)],
                    default: BlockTarget::bare(arm1),
                },
            );
            // Arm 0: straight return of `Copy(CellLoad(cell))`.
            let l0 = b.op(arm0, OpKind::CellLoad(cell), t_payload, origin);
            let c0 = b.op(arm0, OpKind::Copy(l0), t_payload, origin);
            b.terminate(arm0, RTerm::Return(Some(c0)));
            // Arm 1: mutates via `&mut payload` (`BorrowView` dies in call), then returns copy.
            let r_mut = b.op(
                arm1,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_payload,
                origin,
            );
            let _call = b.op(
                arm1,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(911),
                            instantiation: 0,
                        },
                        link_name: s_mutate,
                    },
                    args: vec![r_mut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            let l1 = b.op(arm1, OpKind::CellLoad(cell), t_payload, origin);
            let c1 = b.op(arm1, OpKind::Copy(l1), t_payload, origin);
            b.terminate(arm1, RTerm::Return(Some(c1)));
            let js = lower_js("parse_param_cell", b.finish());
            assert!(
                !js.contains("issues:"),
                "param_cell Payload Copy in switch arms must elide structural clone:\n{js}"
            );
        }

        // 2. Positive (`zod::issue::adopt` loop shape): loop body stores fresh Call result into
        //    `cell`, borrows `&mut cell.issues` to mutate, then `CellLoad -> Copy` -> `push`,
        //    looping back to header -> clean rebind (`!cell_preserves_identity`) elides clone!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(912),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_u32],
                    result: t_unit,
                },
            );
            let e = FuncBuilder::ENTRY;
            let n = b.param(t_u32, origin);
            let cell = b.cell(t_payload, false, origin);
            b.effect(e, OpKind::CellAlloc(cell), origin);
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            b.terminate(e, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: n,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let fresh = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(913),
                            instantiation: 0,
                        },
                        link_name: s_next_issue,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_payload,
                origin,
            );
            b.effect(body, OpKind::CellStore { cell, v: fresh }, origin);
            let r_issues = b.op(
                body,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: vec![Proj::Field {
                        field: 1,
                        ty: t_vec,
                    }],
                    mutable: true,
                },
                t_mut_vec,
                origin,
            );
            let _call_mut = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(914),
                            instantiation: 0,
                        },
                        link_name: s_mutate,
                    },
                    args: vec![r_issues],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            let g = b.op(body, OpKind::CellLoad(cell), t_payload, origin);
            let w = b.op(body, OpKind::Copy(g), t_payload, origin);
            let _call_push = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(915),
                            instantiation: 0,
                        },
                        link_name: s_push_issue,
                    },
                    args: vec![w],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(exit, RTerm::Return(None));
            let js = lower_js("adopt_loop_clean_rebind", b.finish());
            assert!(
                !js.contains("issues:"),
                "loop cell with clean rebind and dead pre-copy borrow must elide structural clone:\n{js}"
            );
        }

        // 3. Negative: earlier `CellLoad` used AFTER `Copy(CellLoad)` MUST fail closed (clone)!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(916),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_payload],
                    result: t_payload,
                },
            );
            let e = FuncBuilder::ENTRY;
            let param_p = b.param(t_payload, origin);
            let cell = b.cell(t_payload, false, origin);
            b.effect(e, OpKind::CellAlloc(cell), origin);
            b.effect(e, OpKind::CellStore { cell, v: param_p }, origin);
            let alias = b.op(e, OpKind::CellLoad(cell), t_payload, origin);
            let loaded = b.op(e, OpKind::CellLoad(cell), t_payload, origin);
            let copied = b.op(e, OpKind::Copy(loaded), t_payload, origin);
            // Using `alias` AFTER `Copy(loaded)` proves an alias survived -> MUST clone!
            let _call_alias = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(917),
                            instantiation: 0,
                        },
                        link_name: s_push_issue,
                    },
                    args: vec![alias],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            b.terminate(e, RTerm::Return(Some(copied)));
            let js = lower_js("fail_closed_surviving_cell_alias", b.finish());
            assert!(
                js.contains("issues:"),
                "SOUNDNESS: surviving earlier CellLoad alias after Copy MUST keep structural clone:\n{js}"
            );
        }

        // 4. Negative: `!needs_drop` (`Copy`) entry param stored in `param_cell` MUST fail closed!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(918),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_copy_pair],
                    result: t_copy_pair,
                },
            );
            let e = FuncBuilder::ENTRY;
            let param_p = b.param(t_copy_pair, origin);
            let cell = b.cell(t_copy_pair, false, origin);
            b.effect(e, OpKind::CellAlloc(cell), origin);
            b.effect(e, OpKind::CellStore { cell, v: param_p }, origin);
            let loaded = b.op(e, OpKind::CellLoad(cell), t_copy_pair, origin);
            let copied = b.op(e, OpKind::Copy(loaded), t_copy_pair, origin);
            b.terminate(e, RTerm::Return(Some(copied)));
            let js = lower_js("fail_closed_copy_param_cell", b.finish());
            assert!(
                js.contains("issues:"),
                "SOUNDNESS: !needs_drop Copy entry param in CellStore MUST keep structural clone:\n{js}"
            );
        }

        // 5. Negative: loop cell with `cell_preserves_identity` (`stores > 1 && bare_borrowed`,
        //    unboxed) overwrites JS object in place on next iteration -> MUST fail closed!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(919),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_u32],
                    result: t_unit,
                },
            );
            let e = FuncBuilder::ENTRY;
            let n = b.param(t_u32, origin);
            let cell = b.cell_preserving_identity(t_payload, false, origin);
            b.effect(e, OpKind::CellAlloc(cell), origin);
            let init_val = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(920),
                            instantiation: 0,
                        },
                        link_name: s_next_issue,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_payload,
                origin,
            );
            // Store #1 before loop (`stores == 2`) + bare borrow makes `cell_preserves_identity = true`.
            b.effect(e, OpKind::CellStore { cell, v: init_val }, origin);
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            b.terminate(e, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: n,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let fresh = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(921),
                            instantiation: 0,
                        },
                        link_name: s_next_issue,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_payload,
                origin,
            );
            b.effect(body, OpKind::CellStore { cell, v: fresh }, origin);
            let r_bare = b.op(
                body,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_payload,
                origin,
            );
            let _call_mut = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(922),
                            instantiation: 0,
                        },
                        link_name: s_mutate,
                    },
                    args: vec![r_bare],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            let g = b.op(body, OpKind::CellLoad(cell), t_payload, origin);
            let w = b.op(body, OpKind::Copy(g), t_payload, origin);
            let _call_push = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(923),
                            instantiation: 0,
                        },
                        link_name: s_push_issue,
                    },
                    args: vec![w],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(exit, RTerm::Return(None));
            let js = lower_js("fail_closed_identity_preserving_loop_cell", b.finish());
            assert!(
                js.contains("issues:"),
                "SOUNDNESS: identity-preserving unboxed loop cell MUST keep structural clone:\n{js}"
            );
        }

        // 6. Positive (`acorn` `NodeKind` shape): `OpKind::Aggregate` holding a fresh `needs_clone`
        //    owned container (`Vec`) copied before return -> structural clone elided!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(924),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_jsval],
                    result: t_payload,
                },
            );
            let e = FuncBuilder::ENTRY;
            let js_v = b.param(t_jsval, origin);
            let fresh_vec = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(925),
                            instantiation: 0,
                        },
                        link_name: s_next_issue,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_vec,
                origin,
            );
            let agg = b.op(
                e,
                OpKind::Aggregate {
                    ty: t_payload,
                    variant: 0,
                    active_field: None,
                    fields: vec![js_v, fresh_vec],
                },
                t_payload,
                origin,
            );
            let copied = b.op(e, OpKind::Copy(agg), t_payload, origin);
            b.terminate(e, RTerm::Return(Some(copied)));
            let js = lower_js("fresh_aggregate_with_vec_field", b.finish());
            // The Aggregate itself emits one `{ value: ..., issues: ... }` literal, and eliding
            // `Copy(agg)` must emit ZERO secondary `issues:` field clones (only 1 occurrence total).
            assert_eq!(
                js.matches("issues:").count(),
                1,
                "Aggregate with fresh Vec field must elide trailing Copy clone:\n{js}"
            );
        }

        // 7. Negative: earlier by-value `CellLoad` passed to a `Call` BEFORE `Copy(CellLoad)`
        //    escapes the JS object reference -> MUST fail closed (keep structural clone)!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(926),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_payload],
                    result: t_payload,
                },
            );
            let e = FuncBuilder::ENTRY;
            let param_p = b.param(t_payload, origin);
            let cell = b.cell(t_payload, false, origin);
            b.effect(e, OpKind::CellAlloc(cell), origin);
            b.effect(e, OpKind::CellStore { cell, v: param_p }, origin);
            let escaped = b.op(e, OpKind::CellLoad(cell), t_payload, origin);
            let _call_escape = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(927),
                            instantiation: 0,
                        },
                        link_name: s_push_issue,
                    },
                    args: vec![escaped],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            let loaded = b.op(e, OpKind::CellLoad(cell), t_payload, origin);
            let copied = b.op(e, OpKind::Copy(loaded), t_payload, origin);
            b.terminate(e, RTerm::Return(Some(copied)));
            let js = lower_js("fail_closed_escaped_cell_load_value", b.finish());
            assert!(
                js.contains("issues:"),
                "SOUNDNESS: earlier CellLoad passed by value to Call before Copy MUST keep structural clone:\n{js}"
            );
        }

        // 8. Negative: `r2 = Copy(BorrowView(cell))` surviving AFTER `Copy(CellLoad)` MUST fail
        //    closed (copied reference must be tracked transitively as an alias)!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(928),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_payload],
                    result: t_payload,
                },
            );
            let e = FuncBuilder::ENTRY;
            let param_p = b.param(t_payload, origin);
            let cell = b.cell(t_payload, false, origin);
            b.effect(e, OpKind::CellAlloc(cell), origin);
            b.effect(e, OpKind::CellStore { cell, v: param_p }, origin);
            let r1 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_payload,
                origin,
            );
            let r2 = b.op(e, OpKind::Copy(r1), t_mut_payload, origin);
            let loaded = b.op(e, OpKind::CellLoad(cell), t_payload, origin);
            let copied = b.op(e, OpKind::Copy(loaded), t_payload, origin);
            let _call_late = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(929),
                            instantiation: 0,
                        },
                        link_name: s_mutate,
                    },
                    args: vec![r2],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            b.terminate(e, RTerm::Return(Some(copied)));
            let js = lower_js("fail_closed_copied_borrow_alias", b.finish());
            assert!(
                js.contains("issues:"),
                "SOUNDNESS: Copy of BorrowView surviving after Copy(CellLoad) MUST keep structural clone:\n{js}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests Wave 6 NullNiche(TypeofUnion) LICM BorrowView fusion, direct NativeRcDeref/SlotOffset, and f64::total_cmp fast path"
    )]
    fn wave6_null_niche_licm_borrow_view_native_rc_deref_and_f64_total_cmp_fast_path() {
        use std::num::NonZeroU64;

        use mires_jir_ssa::repr::{
            BlockTarget, FuncBuilder, OpKind, Proj, RCallee, RTerm, Root, SwitchCase,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{ItemSummary, JsName};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree,
            DefinitionId, FnBody, ItemId, Signature, StandardOperation, TypeId,
        };
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey, FloatWidth,
            HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, PointerForm, SpecializedEnumRepr, StructCandidate, StructMeta,
            TypeDescriptor, TypeKind, TypeofTag, TypeofUnionRepr, TypeofVariant, VariantDescriptor,
            VariantIdx, WireEnumRepr,
        };

        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::opts::{Opts, Profile};

        let origin = OriginId(0);
        let opts = Opts::for_profile(Profile::ReleaseSpeed);
        let clean = HeapPlan::default().with_native_rc(true);
        let def = |h| DefinitionId {
            crate_id: 5,
            local_hash: h,
        };
        let item = |h| ItemId {
            definition: def(h),
            instantiation: 0,
        };

        let lower_func =
            |name: &str, interns: &Interns, func: mires_jir_ssa::repr::Func| -> String {
                let items = host::ItemIndex::new();
                let vtables = unsize::VtableIndex::new();
                let plans = crate::lower::WholeProgramPlans {
                    items: &items,
                    drop_glue: host::EMPTY_DROP_GLUE,
                    vtables: &vtables,
                    byte_views: ByteViewPlan::ProxyFreeElideScalar,
                    heap: &clean,
                    ..crate::lower::WholeProgramPlans::default()
                };
                let fn_name = JsName::new(name.to_owned());
                let summary = ItemSummary::synthetic_available(fn_name.clone(), Some(func.item))
                    .with_abi(Some(func.sig.abi));
                let body = Body::Function(FnBody {
                    item: func.item,
                    signature: func.sig.clone(),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
                let input = LowerInput {
                    name: &fn_name,
                    summary: &summary,
                    body: crate::item::BodyRef::Decoded(&body),
                    origins: None,
                    origin_object: None,
                    interns,
                    table: &interns.types,
                    opts: &opts,
                    plans: &plans,
                    str_repr: crate::lower::StrWireRepr::Bytes,
                    call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                    ascii: None,
                };
                let verified = func
                    .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                    .expect("func verifies");
                let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
                jsast::stmt_to_string(&lowered.decl)
            };

        // 1. Task 4 (`preact` `find_matching_index` shape):
        //    LICM-hoisted non-inline `discriminant_value(BorrowView(Value(opt_a), [Downcast(Some), Field(0)]))`
        //    on `Option<Key>` (`NullNiche(TypeofUnion(u32, bool))`) with `DirectBranch` mismatch
        //    fuses to `===` with ZERO `typeof` and ZERO `switch` inside the loop; AND end-to-end
        //    nested `Switch(Discr(a)) -> Switch(Discr(b))` normalizes + lowers to single `===`!
        //    `Option<KeyF64>` (`NullNiche(TypeofUnion(f64, bool))`) MUST fail closed!
        {
            let mut interns = Interns::new();
            let s_num = interns.intern_str("Num");
            let s_flag = interns.intern_str("Flag");
            let s_key = interns.intern_str("Key");
            let s_opt = interns.intern_str("Option");
            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let s_discr_val = interns.intern_str("discriminant_value");

            let t_bool = TypeId(1);
            let t_u8 = TypeId(2);
            let t_u32 = TypeId(3);
            let t_f64 = TypeId(4);
            let t_key = TypeId(5);
            let t_key_f64 = TypeId(6);
            let t_opt_key = TypeId(7);
            let t_opt_f64 = TypeId(8);
            let t_ref_key = TypeId(9);
            let t_ref_f64 = TypeId(10);

            let a4 = NonZeroU64::new(4).unwrap();
            let a8 = NonZeroU64::new(8).unwrap();

            interns.types.insert(TypeDescriptor {
                id: t_bool,
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts::sized(1, NonZeroU64::MIN),
                js: JsFacts::plain(t_bool),
            });
            interns.types.insert(TypeDescriptor {
                id: t_u8,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                layout: LayoutFacts::sized(1, NonZeroU64::MIN),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: false,
                        width: IntWidth::W8,
                    }),
                    ..JsFacts::plain(t_u8)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_u32,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, a4),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: false,
                        width: IntWidth::W32,
                    }),
                    ..JsFacts::plain(t_u32)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_f64,
                name: None,
                kind: TypeKind::Float(FloatWidth::F64),
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts::plain(t_f64),
            });
            let mk_tu = |id: TypeId, h: u64, num_ty: TypeId| TypeDescriptor {
                id,
                name: Some(s_key),
                kind: TypeKind::Adt {
                    def: def(h),
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_num,
                                logical_discr: 0,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: num_ty,
                                    offset: 0,
                                }]),
                            },
                            VariantDescriptor {
                                name: s_flag,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: t_bool,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, a4),
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: false,
                    shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                    ..JsFacts::plain(id)
                },
            };
            interns.types.insert(mk_tu(t_key, 10, t_u32));
            interns.types.insert(mk_tu(t_key_f64, 11, t_f64));
            let tu_repr = TypeofUnionRepr::try_new(&[
                TypeofVariant::payload(TypeofTag::Number, FieldIdx(0)).expect("num"),
                TypeofVariant::payload(TypeofTag::Boolean, FieldIdx(0)).expect("bool"),
            ])
            .expect("tu repr");
            interns
                .types
                .set_specialized_enum_repr(t_key, SpecializedEnumRepr::TypeofUnion(tu_repr));
            interns
                .types
                .set_specialized_enum_repr(t_key_f64, SpecializedEnumRepr::TypeofUnion(tu_repr));

            let mk_opt = |id: TypeId, h: u64, inner: TypeId| TypeDescriptor {
                id,
                name: Some(s_opt),
                kind: TypeKind::Adt {
                    def: def(h),
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_none,
                                logical_discr: 0,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: s_some,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: inner,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, a4),
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: false,
                    shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                    ..JsFacts::plain(id)
                },
            };
            interns.types.insert(mk_opt(t_opt_key, 12, t_key));
            interns.types.insert(mk_opt(t_opt_f64, 13, t_key_f64));
            for opt_ty in [t_opt_key, t_opt_f64] {
                interns.types.set_specialized_enum_repr(
                    opt_ty,
                    SpecializedEnumRepr::NullNiche {
                        none_variant: VariantIdx(0),
                        some_variant: VariantIdx(1),
                    },
                );
            }
            for (rid, pty) in [(t_ref_key, t_key), (t_ref_f64, t_key_f64)] {
                interns.types.insert(TypeDescriptor {
                    id: rid,
                    name: None,
                    kind: TypeKind::Reference {
                        pointee: pty,
                        mutable: false,
                    },
                    layout: LayoutFacts::sized(8, a8),
                    js: JsFacts {
                        shape: JsShape::Pointer(PointerForm::Slot),
                        ..JsFacts::plain(rid)
                    },
                });
            }

            let build_licm_loop =
                |hash: u64, opt_ty: TypeId, key_ty: TypeId, ref_key_ty: TypeId, num_ty: TypeId| {
                    let mut b = FuncBuilder::new(
                        item(hash),
                        Signature {
                            abi: AbiSignature {
                                parameters: 3,
                                ..AbiSignature::default()
                            },
                            arguments: vec![opt_ty, opt_ty, t_u32],
                            result: t_bool,
                        },
                    );
                    let e = FuncBuilder::ENTRY;
                    let hdr = b.block();
                    let outer_match = b.block();
                    let outer_none = b.block();
                    let outer_some = b.block();
                    let inner_match = b.block();
                    let inner_num = b.block();
                    let inner_flag = b.block();
                    let join_eq = b.block();
                    let hit = b.block();
                    let miss = b.block();
                    let done = b.block();

                    let oa = b.param(opt_ty, origin);
                    let ob = b.param(opt_ty, origin);
                    let n = b.param(t_u32, origin);
                    let c0 = b.op(
                        e,
                        OpKind::Const(ConstTree::Scalar {
                            bits: 0,
                            width: IntWidth::W32,
                        }),
                        t_u32,
                        origin,
                    );
                    let c1 = b.op(
                        e,
                        OpKind::Const(ConstTree::Scalar {
                            bits: 1,
                            width: IntWidth::W32,
                        }),
                        t_u32,
                        origin,
                    );
                    // LICM-hoisted outer `Discriminant(oa)` AND LICM-hoisted non-inline inner
                    // `Discriminant(Field(oa, Some, 0))` (exact `find_matching_index` `K` shape)!
                    let oda = b.op(e, OpKind::Discriminant(oa), t_u8, origin);
                    let wa = b.op(
                        e,
                        OpKind::Field {
                            base: oa,
                            variant: Some(1),
                            field: 0,
                        },
                        key_ty,
                        origin,
                    );
                    let ida = b.op(e, OpKind::Discriminant(wa), t_u8, origin);
                    b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![c0])));

                    let i = b.block_param(hdr, t_u32, origin);
                    let odb = b.op(hdr, OpKind::Discriminant(ob), t_u8, origin);
                    let oeq = b.op(
                        hdr,
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: oda,
                            r: odb,
                            ty: t_u8,
                        },
                        t_bool,
                        origin,
                    );
                    b.terminate(
                        hdr,
                        RTerm::Switch {
                            scrut: oeq,
                            scrut_ty: t_bool,
                            cases: vec![SwitchCase::bare(0, miss)],
                            default: BlockTarget::bare(outer_match),
                        },
                    );
                    b.terminate(
                        outer_match,
                        RTerm::Switch {
                            scrut: oda,
                            scrut_ty: t_u8,
                            cases: vec![SwitchCase::bare(0, outer_none)],
                            default: BlockTarget::bare(outer_some),
                        },
                    );
                    b.terminate(outer_none, RTerm::Goto(BlockTarget::bare(hit)));

                    let wb = b.op(
                        outer_some,
                        OpKind::Field {
                            base: ob,
                            variant: Some(1),
                            field: 0,
                        },
                        key_ty,
                        origin,
                    );
                    let idb = b.op(outer_some, OpKind::Discriminant(wb), t_u8, origin);
                    let _ = (ref_key_ty, s_discr_val);
                    let ieq = b.op(
                        outer_some,
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ida,
                            r: idb,
                            ty: t_u8,
                        },
                        t_bool,
                        origin,
                    );
                    b.terminate(
                        outer_some,
                        RTerm::Switch {
                            scrut: ieq,
                            scrut_ty: t_bool,
                            cases: vec![SwitchCase::bare(0, miss)],
                            default: BlockTarget::bare(inner_match),
                        },
                    );
                    b.terminate(
                        inner_match,
                        RTerm::Switch {
                            scrut: ida,
                            scrut_ty: t_u8,
                            cases: vec![SwitchCase::bare(0, inner_num)],
                            default: BlockTarget::bare(inner_flag),
                        },
                    );
                    let ua = b.op(
                        inner_num,
                        OpKind::Field {
                            base: oa,
                            variant: Some(1),
                            field: 0,
                        },
                        key_ty,
                        origin,
                    );
                    let ub = b.op(
                        inner_num,
                        OpKind::Field {
                            base: ob,
                            variant: Some(1),
                            field: 0,
                        },
                        key_ty,
                        origin,
                    );
                    let na = b.op(
                        inner_num,
                        OpKind::Field {
                            base: ua,
                            variant: Some(0),
                            field: 0,
                        },
                        num_ty,
                        origin,
                    );
                    let nb = b.op(
                        inner_num,
                        OpKind::Field {
                            base: ub,
                            variant: Some(0),
                            field: 0,
                        },
                        num_ty,
                        origin,
                    );
                    let neq = b.op(
                        inner_num,
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: na,
                            r: nb,
                            ty: num_ty,
                        },
                        t_bool,
                        origin,
                    );
                    b.terminate(inner_num, RTerm::Goto(BlockTarget::new(join_eq, vec![neq])));
                    let ua2 = b.op(
                        inner_flag,
                        OpKind::Field {
                            base: oa,
                            variant: Some(1),
                            field: 0,
                        },
                        key_ty,
                        origin,
                    );
                    let ub2 = b.op(
                        inner_flag,
                        OpKind::Field {
                            base: ob,
                            variant: Some(1),
                            field: 0,
                        },
                        key_ty,
                        origin,
                    );
                    let fa = b.op(
                        inner_flag,
                        OpKind::Field {
                            base: ua2,
                            variant: Some(1),
                            field: 0,
                        },
                        t_bool,
                        origin,
                    );
                    let fb = b.op(
                        inner_flag,
                        OpKind::Field {
                            base: ub2,
                            variant: Some(1),
                            field: 0,
                        },
                        t_bool,
                        origin,
                    );
                    let feq = b.op(
                        inner_flag,
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: fa,
                            r: fb,
                            ty: t_bool,
                        },
                        t_bool,
                        origin,
                    );
                    b.terminate(
                        inner_flag,
                        RTerm::Goto(BlockTarget::new(join_eq, vec![feq])),
                    );

                    let eq_res = b.block_param(join_eq, t_bool, origin);
                    b.terminate(
                        join_eq,
                        RTerm::Switch {
                            scrut: eq_res,
                            scrut_ty: t_bool,
                            cases: vec![SwitchCase::bare(1, hit)],
                            default: BlockTarget::bare(miss),
                        },
                    );
                    let c_true = b.op(
                        hit,
                        OpKind::Const(ConstTree::Scalar {
                            bits: 1,
                            width: IntWidth::W8,
                        }),
                        t_bool,
                        origin,
                    );
                    b.terminate(hit, RTerm::Return(Some(c_true)));
                    let next_i = b.op(
                        miss,
                        OpKind::Binary {
                            op: BinaryOp::Add,
                            l: i,
                            r: c1,
                            ty: t_u32,
                        },
                        t_u32,
                        origin,
                    );
                    let more = b.op(
                        miss,
                        OpKind::Binary {
                            op: BinaryOp::Lt,
                            l: next_i,
                            r: n,
                            ty: t_u32,
                        },
                        t_bool,
                        origin,
                    );
                    b.terminate(
                        miss,
                        RTerm::Switch {
                            scrut: more,
                            scrut_ty: t_bool,
                            cases: vec![SwitchCase::new(1, BlockTarget::new(hdr, vec![next_i]))],
                            default: BlockTarget::bare(done),
                        },
                    );
                    let c_false = b.op(
                        done,
                        OpKind::Const(ConstTree::Scalar {
                            bits: 0,
                            width: IntWidth::W8,
                        }),
                        t_bool,
                        origin,
                    );
                    b.terminate(done, RTerm::Return(Some(c_false)));
                    b.finish()
                };

            let js_ok = lower_func(
                "wave6_opt_key_licm_bv",
                &interns,
                build_licm_loop(20, t_opt_key, t_key, t_ref_key, t_u32),
            );
            let loop_body = js_ok
                .split("for (;;)")
                .nth(1)
                .expect("LICM loop must emit for (;;)");
            assert!(
                loop_body.contains("$v0 === $v1")
                    && !loop_body.contains("typeof")
                    && !loop_body.contains("switch"),
                "NullNiche(TypeofUnion(u32, bool)) LICM BorrowView([Downcast(Some), Field(0)]) must fuse loop body to `$v0 === $v1`:\n{js_ok}"
            );

            // Fail-closed negative: `Option<KeyF64>` MUST NOT fuse to `$v0 === $v1`!
            let js_f64 = lower_func(
                "wave6_opt_key_f64_fail_closed",
                &interns,
                build_licm_loop(21, t_opt_f64, t_key_f64, t_ref_f64, t_f64),
            );
            let f64_loop = js_f64
                .split("for (;;)")
                .nth(1)
                .expect("f64 loop must emit for (;;)");
            assert!(
                f64_loop.contains("typeof $v0 === typeof $v1") && f64_loop.contains("$v1 === null"),
                "SOUNDNESS: Option<KeyF64> MUST fail closed and preserve null + typeof guards (NaN/-0 semantics):\n{js_f64}"
            );

            // End-to-end nested `Switch(Discr(a)) -> Switch(Discr(b))` on `Option<Key>` ->
            // `switch_collapse` + `emit/ops.rs` lowers to a SINGLE `$v0 === $v1`!
            let mut bn = FuncBuilder::new(
                item(22),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_opt_key, t_opt_key],
                    result: t_bool,
                },
            );
            let ne = FuncBuilder::ENTRY;
            let n_none = bn.block();
            let n_some = bn.block();
            let n_both = bn.block();
            let n_inner_match = bn.block();
            let n_num = bn.block();
            let n_flag = bn.block();
            let n_true = bn.block();
            let n_false = bn.block();
            let n_join = bn.block();
            let na = bn.param(t_opt_key, origin);
            let nb = bn.param(t_opt_key, origin);
            let nda = bn.op(ne, OpKind::Discriminant(na), t_u8, origin);
            bn.terminate(
                ne,
                RTerm::Switch {
                    scrut: nda,
                    scrut_ty: t_u8,
                    cases: vec![SwitchCase::bare(0, n_none)],
                    default: BlockTarget::bare(n_some),
                },
            );
            let ndb0 = bn.op(n_none, OpKind::Discriminant(nb), t_u8, origin);
            bn.terminate(
                n_none,
                RTerm::Switch {
                    scrut: ndb0,
                    scrut_ty: t_u8,
                    cases: vec![SwitchCase::bare(0, n_true)],
                    default: BlockTarget::bare(n_false),
                },
            );
            let ndb1 = bn.op(n_some, OpKind::Discriminant(nb), t_u8, origin);
            bn.terminate(
                n_some,
                RTerm::Switch {
                    scrut: ndb1,
                    scrut_ty: t_u8,
                    cases: vec![SwitchCase::bare(0, n_false)],
                    default: BlockTarget::bare(n_both),
                },
            );
            let ua = bn.op(
                n_both,
                OpKind::Field {
                    base: na,
                    variant: Some(1),
                    field: 0,
                },
                t_key,
                origin,
            );
            let ub = bn.op(
                n_both,
                OpKind::Field {
                    base: nb,
                    variant: Some(1),
                    field: 0,
                },
                t_key,
                origin,
            );
            let uda = bn.op(n_both, OpKind::Discriminant(ua), t_u8, origin);
            let udb = bn.op(n_both, OpKind::Discriminant(ub), t_u8, origin);
            let ueq = bn.op(
                n_both,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: uda,
                    r: udb,
                    ty: t_u8,
                },
                t_bool,
                origin,
            );
            bn.terminate(
                n_both,
                RTerm::Switch {
                    scrut: ueq,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(0, n_false)],
                    default: BlockTarget::bare(n_inner_match),
                },
            );
            bn.terminate(
                n_inner_match,
                RTerm::Switch {
                    scrut: uda,
                    scrut_ty: t_u8,
                    cases: vec![SwitchCase::bare(0, n_num)],
                    default: BlockTarget::bare(n_flag),
                },
            );
            let una = bn.op(
                n_num,
                OpKind::Field {
                    base: ua,
                    variant: Some(0),
                    field: 0,
                },
                t_u32,
                origin,
            );
            let unb = bn.op(
                n_num,
                OpKind::Field {
                    base: ub,
                    variant: Some(0),
                    field: 0,
                },
                t_u32,
                origin,
            );
            let uneq = bn.op(
                n_num,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: una,
                    r: unb,
                    ty: t_u32,
                },
                t_bool,
                origin,
            );
            bn.terminate(n_num, RTerm::Goto(BlockTarget::new(n_join, vec![uneq])));
            let ufa = bn.op(
                n_flag,
                OpKind::Field {
                    base: ua,
                    variant: Some(1),
                    field: 0,
                },
                t_bool,
                origin,
            );
            let ufb = bn.op(
                n_flag,
                OpKind::Field {
                    base: ub,
                    variant: Some(1),
                    field: 0,
                },
                t_bool,
                origin,
            );
            let ufeq = bn.op(
                n_flag,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: ufa,
                    r: ufb,
                    ty: t_bool,
                },
                t_bool,
                origin,
            );
            bn.terminate(n_flag, RTerm::Goto(BlockTarget::new(n_join, vec![ufeq])));
            let ct = bn.op(
                n_true,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                t_bool,
                origin,
            );
            bn.terminate(n_true, RTerm::Goto(BlockTarget::new(n_join, vec![ct])));
            let cf = bn.op(
                n_false,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                t_bool,
                origin,
            );
            bn.terminate(n_false, RTerm::Goto(BlockTarget::new(n_join, vec![cf])));
            let nres = bn.block_param(n_join, t_bool, origin);
            bn.terminate(n_join, RTerm::Return(Some(nres)));
            let mut fn_nested = bn.finish();
            let mut w = Vec::new();
            let normalized = crate::opt::dce::run_with(
                &mut fn_nested,
                &interns.types,
                &crate::opt::dce::Options::default(),
                &mut w,
            );
            assert!(normalized, "nested Option<Key> eq switch must normalize");
            let js_nested = lower_func("wave6_opt_key_nested_e2e", &interns, fn_nested);
            let outer_hit = js_nested
                .find("if ($v0 === $v1)")
                .expect("end-to-end nested Option<Key> eq must emit outer `if ($v0 === $v1)`");
            assert!(
                !js_nested[..outer_hit].contains("typeof") && !js_nested.contains("switch"),
                "end-to-end nested Option<Key> eq must check `$v0 === $v1` directly with zero `typeof` before match and zero `switch`:\n{js_nested}"
            );
        }

        // 2. Task 5a (`fuse::try_fold` shape): `off = Intrinsic(offset, [ptr, idx])` -> `u = Deref(off)`
        //    -> `bv = BorrowView(Value(u), [Downcast(Some), Field(0)])` -> `NativeRcDeref(bv)`
        //    emits direct `ptr.$b[ptr.$o + idx]` and `u.$v` with ZERO `{ $b, $o }` object literal!
        {
            let mut interns = Interns::new();
            let s_data = interns.intern_str("Data");
            let s_x = interns.intern_str("x");
            let s_rc = interns.intern_str("Rc");
            let s_opt = interns.intern_str("Option");
            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let s_offset = interns.intern_str("offset");
            let s_native_rc_deref = interns.intern_str("native_rc_deref");

            let t_u32 = TypeId(1);
            let t_usize = TypeId(2);
            let t_data = TypeId(3);
            let t_ref_data = TypeId(4);
            let t_rc = TypeId(5);
            let t_ref_rc = TypeId(6);
            let t_opt_rc = TypeId(7);
            let t_raw_opt = TypeId(8);
            let a4 = NonZeroU64::new(4).unwrap();
            let a8 = NonZeroU64::new(8).unwrap();

            for id in [t_u32, t_usize] {
                interns.types.insert(TypeDescriptor {
                    id,
                    name: None,
                    kind: TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W32,
                    },
                    layout: LayoutFacts::sized(4, a4),
                    js: JsFacts {
                        shape: JsShape::Int(IntFacts {
                            signed: false,
                            width: IntWidth::W32,
                        }),
                        ..JsFacts::plain(id)
                    },
                });
            }
            interns.types.insert(TypeDescriptor {
                id: t_data,
                name: Some(s_data),
                kind: TypeKind::Adt {
                    def: def(30),
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_data,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_x),
                            ty: t_u32,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, a4),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(t_data)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_ref_data,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_data,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Thin),
                    ..JsFacts::plain(t_ref_data)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_rc,
                name: Some(s_rc),
                kind: TypeKind::Adt {
                    def: def(31),
                    args: vec![t_data],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: t_ref_data,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: false,
                    ..JsFacts::plain(t_rc)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_ref_rc,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_rc,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(t_ref_rc)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_opt_rc,
                name: Some(s_opt),
                kind: TypeKind::Adt {
                    def: def(32),
                    args: vec![t_rc],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_none,
                                logical_discr: 0,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: s_some,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: t_rc,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: false,
                    shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                    ..JsFacts::plain(t_opt_rc)
                },
            });
            interns.types.set_specialized_enum_repr(
                t_opt_rc,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
            interns.types.insert(TypeDescriptor {
                id: t_raw_opt,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_opt_rc,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(t_raw_opt)
                },
            });

            let mut b = FuncBuilder::new(
                item(35),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_raw_opt, t_usize],
                    result: t_u32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let ptr = b.param(t_raw_opt, origin);
            let idx = b.param(t_usize, origin);
            let off = b.op(
                e,
                OpKind::Intrinsic {
                    name: s_offset,
                    types: vec![t_raw_opt],
                    args: vec![ptr, idx],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                t_raw_opt,
                origin,
            );
            let u = b.op(e, OpKind::Deref(off), t_opt_rc, origin);
            let bv = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(u),
                    path: vec![
                        Proj::Downcast { variant: 1 },
                        Proj::Field { field: 0, ty: t_rc },
                    ],
                    mutable: false,
                },
                t_ref_rc,
                origin,
            );
            let r = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(36),
                        link_name: s_native_rc_deref,
                    },
                    args: vec![bv],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                },
                t_ref_data,
                origin,
            );
            let d = b.op(e, OpKind::Deref(r), t_data, origin);
            let x = b.op(
                e,
                OpKind::Field {
                    base: d,
                    variant: None,
                    field: 0,
                },
                t_u32,
                origin,
            );
            b.terminate(e, RTerm::Return(Some(x)));
            let js = lower_func(
                "wave6_direct_slot_offset_native_rc_deref",
                &interns,
                b.finish(),
            );
            assert!(
                !js.contains("$b:") && !js.contains("$o:"),
                "direct Offset->Deref + NativeRcDeref(BorrowView(Value(u), [Downcast(Some), Field(0)])) must allocate ZERO `{{$b, $o}}` objects:\n{js}"
            );
            assert!(
                js.contains(".$b[") && js.contains(".$v"),
                "must index `ptr.$b[ptr.$o + idx]` directly and deref `.$v`:\n{js}"
            );
        }

        // 3. Task 6 (`cmdk` `f64::total_cmp` fast path + fail-closed controls):
        {
            let mut interns = Interns::new();
            let s_ord = interns.intern_str("Ordering");
            let s_less = interns.intern_str("Less");
            let s_eq = interns.intern_str("Equal");
            let s_greater = interns.intern_str("Greater");

            let t_f64 = TypeId(1);
            let t_u64 = TypeId(2);
            let t_i64 = TypeId(3);
            let t_u32 = TypeId(4);
            let t_ord = TypeId(5);
            let a4 = NonZeroU64::new(4).unwrap();
            let a8 = NonZeroU64::new(8).unwrap();

            interns.types.insert(TypeDescriptor {
                id: t_f64,
                name: None,
                kind: TypeKind::Float(FloatWidth::F64),
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts::plain(t_f64),
            });
            for (id, signed, width, size, align) in [
                (t_u64, false, IntWidth::W64, 8, a8),
                (t_i64, true, IntWidth::W64, 8, a8),
                (t_u32, false, IntWidth::W32, 4, a4),
            ] {
                interns.types.insert(TypeDescriptor {
                    id,
                    name: None,
                    kind: TypeKind::Integer { signed, width },
                    layout: LayoutFacts::sized(size, align),
                    js: JsFacts {
                        shape: JsShape::Int(IntFacts { signed, width }),
                        ..JsFacts::plain(id)
                    },
                });
            }
            interns.types.insert(TypeDescriptor {
                id: t_ord,
                name: Some(s_ord),
                kind: TypeKind::Adt {
                    def: def(50),
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_less,
                                logical_discr: -1,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: s_eq,
                                logical_discr: 0,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: s_greater,
                                logical_discr: 1,
                                fields: IndexVec::new(),
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(1, NonZeroU64::MIN),
                js: JsFacts {
                    shape: JsShape::Enum(WireEnumRepr::Number {
                        width: IntWidth::W8,
                        signed: true,
                    }),
                    ..JsFacts::plain(t_ord)
                },
            });

            let build_total_cmp = |hash: u64, shift_bits: u128, extra_bits_use: bool| {
                let mut b = FuncBuilder::new(
                    item(hash),
                    Signature {
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                        arguments: vec![t_f64, t_f64],
                        result: if extra_bits_use { t_i64 } else { t_ord },
                    },
                );
                let e = FuncBuilder::ENTRY;
                let fa = b.param(t_f64, origin);
                let fb = b.param(t_f64, origin);
                let c_sh = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: shift_bits,
                        width: IntWidth::W32,
                    }),
                    t_u32,
                    origin,
                );
                let c1 = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    t_u32,
                    origin,
                );
                let mut mk_key = |f: mires_jir_ssa::repr::ValueId| {
                    let u = b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: f,
                            from: t_f64,
                            to: t_u64,
                        },
                        t_u64,
                        origin,
                    );
                    let i = b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::IntToInt,
                            v: u,
                            from: t_u64,
                            to: t_i64,
                        },
                        t_i64,
                        origin,
                    );
                    let s1 = b.op(
                        e,
                        OpKind::Binary {
                            op: BinaryOp::Shr,
                            l: i,
                            r: c_sh,
                            ty: t_i64,
                        },
                        t_i64,
                        origin,
                    );
                    let su = b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::IntToInt,
                            v: s1,
                            from: t_i64,
                            to: t_u64,
                        },
                        t_u64,
                        origin,
                    );
                    let s2 = b.op(
                        e,
                        OpKind::Binary {
                            op: BinaryOp::Shr,
                            l: su,
                            r: c1,
                            ty: t_u64,
                        },
                        t_u64,
                        origin,
                    );
                    let mask_i = b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::IntToInt,
                            v: s2,
                            from: t_u64,
                            to: t_i64,
                        },
                        t_i64,
                        origin,
                    );
                    let key = b.op(
                        e,
                        OpKind::Binary {
                            op: BinaryOp::BitXor,
                            l: i,
                            r: mask_i,
                            ty: t_i64,
                        },
                        t_i64,
                        origin,
                    );
                    (i, key)
                };
                let (ia, ka) = mk_key(fa);
                let (_ib, kb) = mk_key(fb);
                let cmp = b.op(
                    e,
                    OpKind::Binary {
                        op: BinaryOp::Cmp,
                        l: ka,
                        r: kb,
                        ty: t_i64,
                    },
                    t_ord,
                    origin,
                );
                if extra_bits_use {
                    let _ = cmp;
                    b.terminate(e, RTerm::Return(Some(ia)));
                } else {
                    b.terminate(e, RTerm::Return(Some(cmp)));
                }
                b.finish()
            };

            // Positive: emits fast `<` / `>` / `===` (`1 /`) branch + slow `f64_to_bits` inside `else`!
            let js_fast = lower_func(
                "wave6_f64_total_cmp_fast",
                &interns,
                build_total_cmp(60, 63, false),
            );
            let else_idx = js_fast
                .find("else {")
                .expect("fast total_cmp must have NaN slow else branch");
            let bits_idx = js_fast
                .find("f64_to_bits")
                .expect("NaN slow branch must preserve exact f64_to_bits fallback");
            assert!(
                js_fast[..else_idx].contains("<")
                    && js_fast[..else_idx].contains(">")
                    && js_fast[..else_idx].contains("===")
                    && js_fast[..else_idx].contains("1 /")
                    && bits_idx > else_idx,
                "f64::total_cmp fast path must compare floats inline before NaN slow branch:\n{js_fast}"
            );

            // Negatives: wrong shift (62) or extra use of `bits` MUST fail closed!
            let js_bad_shift = lower_func(
                "wave6_f64_total_cmp_bad_shift",
                &interns,
                build_total_cmp(61, 62, false),
            );
            assert!(
                !js_bad_shift.contains("1 /"),
                "SOUNDNESS: non-63 shift MUST NOT trigger f64::total_cmp fast path:\n{js_bad_shift}"
            );
            let js_extra_use = lower_func(
                "wave6_f64_total_cmp_extra_use",
                &interns,
                build_total_cmp(62, 63, true),
            );
            assert!(
                !js_extra_use.contains("1 /"),
                "SOUNDNESS: extra use of intermediate bits MUST fail closed:\n{js_extra_use}"
            );
        }

        // 4. Wave 7 Task 1b (`NativeRcDeref` over `BorrowView(Value(BorrowView(Transmute(Offset), [Deref])), [Deref, Downcast(1), Field(0)])`)
        //    and Task 4b (`Box<[Dep; 2]> -> Box<[Dep]>` direct unsizing from `BoxNew` + fail-closed):
        {
            let a4 = NonZeroU64::new(4).unwrap();
            let a8 = NonZeroU64::new(8).unwrap();
            let mut interns = Interns::new();
            let s_data = interns.intern_str("Data");
            let s_x = interns.intern_str("x");
            let s_rc = interns.intern_str("Rc");
            let s_opt = interns.intern_str("Option");
            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let s_box = interns.intern_str("Box");
            let s_box_new = interns.intern_str("mires_box_new");
            let s_native_rc_deref = interns.intern_str("alloc$rc$Rc$deref");

            let t_u32 = TypeId(1);
            let t_usize = TypeId(2);
            let t_data = TypeId(3);
            let t_ref_data = TypeId(4);
            let t_rc = TypeId(5);
            let t_ref_rc = TypeId(6);
            let t_opt_rc = TypeId(7);
            let t_raw_opt = TypeId(8);
            let t_ref_opt = TypeId(9);
            let t_arr2 = TypeId(10);
            let t_slice = TypeId(11);
            let t_raw_arr2 = TypeId(12);
            let t_raw_slice = TypeId(13);
            let t_box_arr2 = TypeId(14);
            let t_box_slice = TypeId(15);

            interns.types.insert(TypeDescriptor {
                id: t_u32,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, a4),
                js: JsFacts::plain(t_u32),
            });
            interns.types.insert(TypeDescriptor {
                id: t_usize,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, a4),
                js: JsFacts::plain(t_usize),
            });
            interns.types.insert(TypeDescriptor {
                id: t_data,
                name: Some(s_data),
                kind: TypeKind::Adt {
                    def: def(71),
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_data,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_x),
                            ty: t_u32,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, a4),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(t_data)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_ref_data,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_data,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Thin),
                    ..JsFacts::plain(t_ref_data)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_rc,
                name: Some(s_rc),
                kind: TypeKind::Adt {
                    def: def(72),
                    args: vec![t_data],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: t_ref_data,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: false,
                    ..JsFacts::plain(t_rc)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_ref_rc,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_rc,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(t_ref_rc)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_opt_rc,
                name: Some(s_opt),
                kind: TypeKind::Adt {
                    def: def(73),
                    args: vec![t_rc],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_none,
                                logical_discr: 0,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: s_some,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: t_rc,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: false,
                    shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                    ..JsFacts::plain(t_opt_rc)
                },
            });
            interns.types.set_specialized_enum_repr(
                t_opt_rc,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
            interns.types.insert(TypeDescriptor {
                id: t_raw_opt,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_opt_rc,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(t_raw_opt)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_ref_opt,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_opt_rc,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(t_ref_opt)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_arr2,
                name: None,
                kind: TypeKind::Array {
                    element: t_data,
                    length: 2,
                },
                layout: LayoutFacts::sized(8, a4),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(t_arr2)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_slice,
                name: None,
                kind: TypeKind::Slice(t_data),
                layout: LayoutFacts::unsized_layout(0, a4),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(t_slice)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_raw_arr2,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_arr2,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, a4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(t_raw_arr2)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_raw_slice,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_slice,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, a4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::FatSlice),
                    ..JsFacts::plain(t_raw_slice)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_box_arr2,
                name: Some(s_box),
                kind: TypeKind::Adt {
                    def: def(74),
                    args: vec![t_arr2],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_box,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: t_raw_arr2,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, a4),
                js: JsFacts {
                    peeled: t_raw_arr2,
                    transparent: Some(mires_object::jir::types::TransparentField {
                        field: FieldIdx(0),
                        ty: t_raw_arr2,
                    }),
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(t_box_arr2)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_box_slice,
                name: Some(s_box),
                kind: TypeKind::Adt {
                    def: def(74),
                    args: vec![t_slice],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_box,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: t_raw_slice,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, a4),
                js: JsFacts {
                    peeled: t_raw_slice,
                    transparent: Some(mires_object::jir::types::TransparentField {
                        field: FieldIdx(0),
                        ty: t_raw_slice,
                    }),
                    shape: JsShape::Pointer(PointerForm::FatSlice),
                    ..JsFacts::plain(t_box_slice)
                },
            });

            // Task 1b: nested `[Deref]` BorrowView over `Offset` -> `NativeRcDeref` elides `{$b,$o}`!
            let mut b1 = FuncBuilder::new(
                item(75),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_raw_opt, t_usize],
                    result: t_u32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let ptr = b1.param(t_raw_opt, origin);
            let idx = b1.param(t_usize, origin);
            let off = b1.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: ptr,
                    r: idx,
                    ty: t_raw_opt,
                },
                t_raw_opt,
                origin,
            );
            let bv1 = b1.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(off),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_ref_opt,
                origin,
            );
            let bv2 = b1.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(bv1),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field { field: 0, ty: t_rc },
                    ],
                    mutable: false,
                },
                t_ref_rc,
                origin,
            );
            let r = b1.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(76),
                        link_name: s_native_rc_deref,
                    },
                    args: vec![bv2],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                },
                t_ref_data,
                origin,
            );
            let d = b1.op(e, OpKind::Deref(r), t_data, origin);
            let x = b1.op(
                e,
                OpKind::Field {
                    base: d,
                    variant: None,
                    field: 0,
                },
                t_u32,
                origin,
            );
            b1.terminate(e, RTerm::Return(Some(x)));
            let js_rc = lower_func("wave7_nested_borrow_native_rc_deref", &interns, b1.finish());
            assert!(
                !js_rc.contains("$b:") && !js_rc.contains("$o:") && js_rc.contains(".$v"),
                "nested [Deref] BorrowView over Offset into NativeRcDeref must emit direct .$b[.$o + idx].$v:\n{js_rc}"
            );

            // Task 4b positive: `Box::new(arr) as Box<[Data]>` under unregistered typed heap emits
            // `{ $b: arr, $o: 0, $l: 2 }` without `__rt.unwindow_slice`!
            let lower_func_with_heap = |name: &str,
                                        interns: &Interns,
                                        func: mires_jir_ssa::repr::Func,
                                        heap_plan: &HeapPlan|
             -> String {
                let items = host::ItemIndex::new();
                let vtables = unsize::VtableIndex::new();
                let plans = crate::lower::WholeProgramPlans {
                    items: &items,
                    drop_glue: host::EMPTY_DROP_GLUE,
                    vtables: &vtables,
                    byte_views: ByteViewPlan::ProxyFreeElideScalar,
                    heap: heap_plan,
                    ..crate::lower::WholeProgramPlans::default()
                };
                let fn_name = JsName::new(name.to_owned());
                let summary = ItemSummary::synthetic_available(fn_name.clone(), Some(func.item))
                    .with_abi(Some(func.sig.abi));
                let body = Body::Function(FnBody {
                    item: func.item,
                    signature: func.sig.clone(),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
                let input = LowerInput {
                    name: &fn_name,
                    summary: &summary,
                    body: crate::item::BodyRef::Decoded(&body),
                    origins: None,
                    origin_object: None,
                    interns,
                    table: &interns.types,
                    opts: &opts,
                    plans: &plans,
                    str_repr: crate::lower::StrWireRepr::Bytes,
                    call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                    ascii: None,
                };
                let verified = func
                    .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                    .expect("func verifies");
                let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
                jsast::stmt_to_string(&lowered.decl)
            };
            let unreg_heap = HeapPlan::default()
                .with_native_rc(true)
                .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered);
            let mut b2 = FuncBuilder::new(
                item(77),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_arr2],
                    result: t_box_slice,
                },
            );
            let e = FuncBuilder::ENTRY;
            let arr_p = b2.param(t_arr2, origin);
            let boxed_raw = b2.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(78),
                        link_name: s_box_new,
                    },
                    args: vec![arr_p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                t_raw_arr2,
                origin,
            );
            let boxed = b2.op(
                e,
                OpKind::Aggregate {
                    ty: t_box_arr2,
                    variant: 0,
                    active_field: None,
                    fields: vec![boxed_raw],
                },
                t_box_arr2,
                origin,
            );
            let unsized_box = b2.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: boxed,
                    from: t_box_arr2,
                    to: t_box_slice,
                },
                t_box_slice,
                origin,
            );
            b2.terminate(e, RTerm::Return(Some(unsized_box)));
            let f_box_direct = b2.finish();
            let js_box = lower_func_with_heap(
                "wave7_box_array_unsize_direct",
                &interns,
                f_box_direct.clone(),
                &unreg_heap,
            );
            assert!(
                !js_box.contains("unwindow_slice") && js_box.contains("$l: 2"),
                "unregistered BoxNew<[Data; 2]> -> Box<[Data]> must elide __rt.unwindow_slice:\n{js_box}"
            );
            // Task 4b negative 1 (fail-closed): when TypedHeapMode::Off, MUST retain unwindow_slice!
            let js_box_off = lower_func(
                "wave7_box_array_unsize_typed_heap_off",
                &interns,
                f_box_direct,
            );
            assert!(
                js_box_off.contains("unwindow_slice"),
                "TypedHeapMode::Off BoxNew<[Data; 2]> -> Box<[Data]> must fail closed to __rt.unwindow_slice:\n{js_box_off}"
            );

            // Task 4b negative 2 (fail-closed): external parameter `Box<[Data; 2]> -> Box<[Data]>`
            // under unregistered typed heap MUST retain `__rt.unwindow_slice`!
            let mut b3 = FuncBuilder::new(
                item(79),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_box_arr2],
                    result: t_box_slice,
                },
            );
            let e = FuncBuilder::ENTRY;
            let ext_box = b3.param(t_box_arr2, origin);
            let ext_unsized = b3.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: ext_box,
                    from: t_box_arr2,
                    to: t_box_slice,
                },
                t_box_slice,
                origin,
            );
            b3.terminate(e, RTerm::Return(Some(ext_unsized)));
            let js_ext = lower_func_with_heap(
                "wave7_box_array_unsize_param_fail_closed",
                &interns,
                b3.finish(),
                &unreg_heap,
            );
            assert!(
                js_ext.contains("unwindow_slice"),
                "SOUNDNESS: non-BoxNew parameter Box<[Data; 2]> -> Box<[Data]> MUST fail closed to __rt.unwindow_slice:\n{js_ext}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies try_emit_direct_native_rc_deref elides .$v for intrusive NativeRc and retains .$v for standard NativeRc in Node"
    )]
    fn try_emit_direct_native_rc_deref_elides_dot_v_for_intrusive_rc() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::lower::js::host::{DropGlueIndex, ItemIndex};
        use crate::lower::js::unsize::VtableIndex;
        use crate::lower::{LowerInput, WholeProgramPlans};
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, Proj, RCallee, RTerm, Root};
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{ItemSummary, JsName};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, DefinitionId, FnBody, ItemId,
            Signature, StandardOperation,
        };
        use mires_object::jir::types::{
            AdtKind, DropKind, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth,
            JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
            StructCandidate, StructMeta, TypeDescriptor, TypeId, TypeKind,
        };
        use std::collections::BTreeSet;
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let nz4 = NonZeroU64::new(4).unwrap();
        let o = OriginId(0);
        let u32_ty = TypeId(1);
        let vnode_ty = TypeId(2);
        let global_ty = TypeId(3);
        let inner_ty = TypeId(4);
        let ptr_inner_ty = TypeId(5);
        let rc_ty = TypeId(6);
        let ref_rc_ty = TypeId(7);
        let ref_vnode_ty = TypeId(8);
        let ptr_rc_ty = TypeId(9);

        let s_vnode = interns.intern_str("VNode");
        let s_dom = interns.intern_str("dom");
        let s_global = interns.intern_str("Global");
        let s_inner = interns.intern_str("RcInner");
        let s_rc = interns.intern_str("Rc");
        let s_strong = interns.intern_str("strong");
        let s_weak = interns.intern_str("weak");
        let s_val = interns.intern_str("value");
        let s_ptr = interns.intern_str("ptr");
        let s_alloc = interns.intern_str("alloc");
        let s_deref = interns.intern_str("mires_rc_deref");

        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: vnode_ty,
            name: Some(s_vnode),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vnode,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_dom),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(vnode_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: global_ty,
            name: Some(s_global),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_global,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(global_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: inner_ty,
            name: Some(s_inner),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: vec![vnode_ty],
                abi: NominalAbi::C,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_weak),
                            ty: u32_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: vnode_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: JsFacts::plain(inner_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: ptr_inner_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: inner_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(ptr_inner_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: rc_ty,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                args: vec![vnode_ty, global_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_inner_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: global_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
            js: JsFacts::plain(rc_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: ref_rc_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: rc_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(ref_rc_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ref_vnode_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: vnode_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(ref_vnode_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ptr_rc_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: rc_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(ptr_rc_ty)
            },
        });

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: h,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            mk_item(91),
            Signature {
                arguments: vec![ptr_rc_ty, u32_ty],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_base = b.param(ptr_rc_ty, o);
        let p_idx = b.param(u32_ty, o);
        let p_off = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: p_base,
                r: p_idx,
                ty: ptr_rc_ty,
            },
            ptr_rc_ty,
            o,
        );
        let r_rc = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_off),
                path: vec![Proj::Deref],
                mutable: false,
            },
            ref_rc_ty,
            o,
        );
        let vref = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(92),
                    link_name: s_deref,
                },
                args: vec![r_rc],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
            },
            ref_vnode_ty,
            o,
        );
        let v = b.op(e, OpKind::Deref(vref), vnode_ty, o);
        let dom = b.op(
            e,
            OpKind::Field {
                base: v,
                variant: None,
                field: 0,
            },
            u32_ty,
            o,
        );
        b.terminate(e, RTerm::Return(Some(dom)));
        let func = b.finish();

        let lower_with = |name: &str, heap: &HeapPlan| -> String {
            let items = ItemIndex::new();
            let drop_glue = DropGlueIndex::new();
            let vtables = VtableIndex::new();
            let plans = WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap,
                ..WholeProgramPlans::default()
            };
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let input = LowerInput {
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
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("verifies");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        let heap_intrusive = HeapPlan::test_unregistered()
            .with_intrusive_native_rc(BTreeSet::from([rc_ty]), BTreeSet::from([vnode_ty]));
        let heap_standard = HeapPlan::test_unregistered();

        let js_intrusive = lower_with("direct_deref_intrusive", &heap_intrusive);
        let js_standard = lower_with("direct_deref_standard", &heap_standard);

        assert!(
            !js_intrusive.contains(".$v") && !js_intrusive.contains("$b:"),
            "intrusive direct NativeRcDeref must emit ZERO .$v and ZERO slot object allocation:\n{js_intrusive}"
        );
        assert!(
            js_standard.contains(".$v") && !js_standard.contains("$b:"),
            "standard direct NativeRcDeref must retain .$v without slot object allocation:\n{js_standard}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             {js_intrusive}\n{js_standard}\n\
             const intrSlot = {{ $b: [{{ $rc: 1, $wc: 1, dom: 11 }}, {{ $rc: 1, $wc: 1, dom: 42 }}], $o: 0 }};\n\
             const stdSlot = {{ $b: [{{ $rc: 1, $wc: 1, $v: {{ dom: 11 }} }}, {{ $rc: 1, $wc: 1, $v: {{ dom: 99 }} }}], $o: 0 }};\n\
             assert.strictEqual(direct_deref_intrusive(intrSlot, 1), 42);\n\
             assert.strictEqual(direct_deref_standard(stdSlot, 1), 99);\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node");
        assert!(
            out.status.success(),
            "direct NativeRcDeref Node test failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies HostUtf16 vs Bytes lowering and Node.js execution for fused, unfused, and fail-closed Chars aggregates"
    )]
    fn wave8_fresh_mir_inlined_chars_aggregate_lowers_to_host_utf16_and_executes_in_node() {
        use std::num::NonZeroU64;

        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, OpKind, RCallee, RTerm, Root};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId,
            FnBody, ItemId, Signature, StandardOperation, UnaryOp,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, IntWidth,
            JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructMeta,
            TypeDescriptor, TypeId, TypeKind, VariantDescriptor, WireEnumRepr,
        };

        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::item::JsName;
        use crate::lower::js::host::{DropGlueIndex, ItemIndex};
        use crate::lower::js::unsize::VtableIndex;
        use crate::lower::{LowerInput, StrWireRepr, WholeProgramPlans};

        let mut interns = Interns::new();
        let nz1 = NonZeroU64::new(1).expect("non-zero");
        let nz4 = NonZeroU64::new(4).expect("non-zero");
        let o = OriginId(0);

        let t_u8 = TypeId(1);
        let t_u32 = TypeId(2);
        let t_char = TypeId(3);
        let t_str = TypeId(10);
        let t_ref_str = TypeId(11);
        let t_slice_u8 = TypeId(12);
        let t_ref_u8 = TypeId(13);
        let t_chars = TypeId(20);
        let t_mut_chars = TypeId(21);
        let t_opt_char = TypeId(22);

        let s_chars = interns.intern_str("Chars");
        let s_s = interns.intern_str("s");
        let s_start = interns.intern_str("start");
        let s_end = interns.intern_str("end");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_0 = interns.intern_str("_0");
        let s_next_back = interns.intern_str("core$str$iter$impl_2_next_back$h0123456789abcdef");

        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts {
                byte_element: true,
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                ..JsFacts::plain(t_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_char,
            name: None,
            kind: TypeKind::Char,
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_char)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, nz1),
            js: JsFacts::plain(t_str),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Str),
                ..JsFacts::plain(t_ref_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_u8,
            name: None,
            kind: TypeKind::Slice(t_u8),
            layout: LayoutFacts::unsized_layout(0, nz1),
            js: JsFacts::plain(t_slice_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_u8,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice_u8,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_ref_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_chars,
            name: Some(s_chars),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_chars,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_s),
                            ty: t_ref_str,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_start),
                            ty: t_u32,
                            offset: 8,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_end),
                            ty: t_u32,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_chars)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_chars,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_chars,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_mut_chars)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_opt_char,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 22,
                },
                args: vec![t_char],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    tag_key: None,
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: t_char,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(t_opt_char)
            },
        });

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: h,
            },
            instantiation: 0,
        };
        let build_chars_fn = |start_bits: u128, split_blocks: bool| {
            let mut b = FuncBuilder::new(
                mk_item(300),
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_opt_char,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let s = b.param(t_ref_str, o);
            let bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: t_ref_str,
                    to: t_ref_u8,
                },
                t_ref_u8,
                o,
            );
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: bytes,
                    ty: t_ref_u8,
                },
                t_u32,
                o,
            );
            let zero = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: start_bits,
                    width: IntWidth::W32,
                }),
                t_u32,
                o,
            );
            let agg_bb = if split_blocks {
                let bb1 = b.block();
                b.terminate(e, RTerm::Goto(BlockTarget::bare(bb1)));
                bb1
            } else {
                e
            };
            let chars = b.op(
                agg_bb,
                OpKind::Aggregate {
                    ty: t_chars,
                    variant: 0,
                    active_field: None,
                    fields: vec![s, zero, len],
                },
                t_chars,
                o,
            );
            let cell = b.cell(t_chars, false, o);
            b.effect(agg_bb, OpKind::CellAlloc(cell), o);
            b.effect(agg_bb, OpKind::CellStore { cell, v: chars }, o);
            let r_chars = b.op(
                agg_bb,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_chars,
                o,
            );
            let res = b.op(
                agg_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(301),
                        link_name: s_next_back,
                    },
                    args: vec![r_chars],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::CharsNextBack),
                },
                t_opt_char,
                o,
            );
            b.terminate(agg_bb, RTerm::Return(Some(res)));
            b.finish()
        };

        let lower_fn = |name: &str, func: &mires_jir_ssa::repr::Func, str_repr: StrWireRepr| {
            let items = ItemIndex::new();
            let drop_glue = DropGlueIndex::new();
            let vtables = VtableIndex::new();
            let heap = HeapPlan::test_unregistered();
            let plans = WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                ..WholeProgramPlans::default()
            };
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("verifies");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        let f_fused = build_chars_fn(0, false);
        let f_split = build_chars_fn(0, true);
        let f_nonzero = build_chars_fn(1, false);

        let js_host_fused = lower_fn("last_char_fused", &f_fused, StrWireRepr::HostUtf16);
        let js_host_split = lower_fn("last_char_split", &f_split, StrWireRepr::HostUtf16);
        let js_bytes = lower_fn("last_char_bytes", &f_fused, StrWireRepr::Bytes);
        let js_nonzero = lower_fn("last_char_nonzero", &f_nonzero, StrWireRepr::HostUtf16);

        for (label, js) in [("fused", &js_host_fused), ("split", &js_host_split)] {
            assert!(
                js.contains("hstr_chars_next_back")
                    && js.contains("i: 0")
                    && !js.contains("bstr_utf8_bytes")
                    && !js.contains("utf8_byte_len"),
                "{label} HostUtf16 fresh Chars aggregate must emit {{ s, i: 0, e: s.length }} with zero UTF-8 scan:\n{js}"
            );
        }
        assert!(
            js_bytes.contains("start: 0") && !js_bytes.contains("hstr_chars_next_back"),
            "Bytes mode must retain {{ s, start, end }} struct aggregate:\n{js_bytes}"
        );
        assert!(
            js_nonzero.contains("start: 1") && !js_nonzero.contains("i: 0"),
            "non-zero start Chars aggregate MUST fail closed and not rewrite to i: 0:\n{js_nonzero}"
        );

        let shim_code = mires_runtime::runtime_shim::SHIM;
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             {shim_code}\n\
             {js_host_fused}\n\
             {js_host_split}\n\
             for (const fn of [last_char_fused, last_char_split]) {{\n\
               assert.strictEqual(fn('').TAG, 'None');\n\
               assert.strictEqual(fn('abc')._0, 0x63);\n\
               assert.strictEqual(fn('caf\\u00e9')._0, 0xe9);\n\
               assert.strictEqual(fn('a\\u{{1F680}}')._0, 0x1F680);\n\
             }}\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node");
        assert!(
            out.status.success(),
            "HostUtf16 fresh Chars aggregate Node test failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies same-iteration loop merge phi, mutable BorrowView, Vec::into_iter() moved element Deref, and 4 fail-closed aliasing/loop-carried negatives"
    )]
    fn dead_source_copy_elides_loop_merge_and_vec_into_iter_and_fails_closed() {
        use crate::analysis::heap::HeapPlan;
        use crate::opts::{Opts, Profile};
        use mires_jir_ssa::repr::{
            BlockTarget, FuncBuilder, OpKind, Proj, RCallee, RTerm, Root, SwitchCase,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{ItemSummary, JsName};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId,
            DropGlue, FnBody, ItemId, Signature, TypeId,
        };
        use mires_object::jir::types::{
            AdtKind, DropKind, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth,
            JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
            StructCandidate, StructMeta, TypeDescriptor, TypeKind,
        };
        use std::num::NonZeroU64;

        let origin = OriginId(0);
        let mut interns = Interns::new();
        let s_value = interns.intern_str("value");
        let s_issues = interns.intern_str("issues");
        let s_into_iter = interns.intern_str("IntoIter");
        let s_slice_iter = interns.intern_str("Iter");
        let s_buf = interns.intern_str("buf");
        let s_cap = interns.intern_str("cap");
        let s_pos = interns.intern_str("pos");
        let s_end = interns.intern_str("end");
        let s_next_issue = interns.intern_str("next_issue");
        let s_mutate = interns.intern_str("mutate_vec");
        let s_push_issue = interns.intern_str("push_issue");
        let s_make_copy = interns.intern_str("make_copy");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_bool = TypeId(3);
        let t_vec = TypeId(4);
        let t_issue = TypeId(5);
        let t_mut_vec = TypeId(6);
        let t_ptr_issue = TypeId(7);
        let t_into_iter = TypeId(8);
        let t_slice_iter = TypeId(9);
        let t_copy_pair = TypeId(10);
        let t_mut_u32 = TypeId(11);
        let t_mut_into_iter = TypeId(12);

        let sized = |b: u64| LayoutFacts::sized(b, NonZeroU64::new(4).unwrap());
        let def = |h: u64| DefinitionId {
            crate_id: 3,
            local_hash: h,
        };

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_bool),
        });
        let mut vec_layout = sized(12);
        vec_layout.drop = DropKind::Own;
        interns.types.insert(TypeDescriptor {
            id: t_vec,
            name: None,
            kind: TypeKind::Adt {
                def: def(1),
                args: vec![t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_issues,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: vec_layout,
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_vec)
            },
        });
        let mut issue_layout = sized(16);
        issue_layout.drop = DropKind::Structural;
        interns.types.insert(TypeDescriptor {
            id: t_issue,
            name: None,
            kind: TypeKind::Adt {
                def: def(2),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_value,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_value),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_issues),
                            ty: t_vec,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: issue_layout,
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_issue)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_vec,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_vec,
                mutable: true,
            },
            layout: sized(4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_mut_vec)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ptr_issue,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_issue,
                mutable: true,
            },
            layout: sized(4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_ptr_issue)
            },
        });
        let mut into_iter_layout = sized(16);
        into_iter_layout.drop = DropKind::Own;
        interns.types.insert(TypeDescriptor {
            id: t_into_iter,
            name: Some(s_into_iter),
            kind: TypeKind::Adt {
                def: def(3),
                args: vec![t_issue],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_into_iter,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: t_ptr_issue,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_cap),
                            ty: t_u32,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_pos),
                            ty: t_u32,
                            offset: 8,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_end),
                            ty: t_u32,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: into_iter_layout,
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_into_iter)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_iter,
            name: Some(s_slice_iter),
            kind: TypeKind::Adt {
                def: def(4),
                args: vec![t_issue],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_slice_iter,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: t_ptr_issue,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_cap),
                            ty: t_u32,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_pos),
                            ty: t_u32,
                            offset: 8,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_end),
                            ty: t_u32,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(16),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_slice_iter)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_copy_pair,
            name: None,
            kind: TypeKind::Adt {
                def: def(5),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_value,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_value),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_issues),
                            ty: t_u32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_copy_pair)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_u32,
                mutable: true,
            },
            layout: sized(4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_mut_u32)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_into_iter,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_into_iter,
                mutable: true,
            },
            layout: sized(4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_mut_into_iter)
            },
        });

        let lower_js = |name: &str, func: mires_jir_ssa::repr::Func| -> String {
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let heap = HeapPlan::default().with_native_vec(true);
            let opts = Opts::default()
                .with_optimizer(OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                heap: &heap,
                ..crate::lower::WholeProgramPlans::default()
            };
            let fn_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(fn_name.clone(), Some(func.item))
                .with_abi(Some(func.sig.abi));
            let body = Body::Function(FnBody {
                item: func.item,
                signature: func.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let input = LowerInput {
                name: &fn_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                plans: &plans,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                ascii: None,
            };
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        // 1. Positive: loop-body merge `BlockParam` + mutable `BorrowView(&mut issue.issues)` +
        //    `Copy(issue)` -> `out.push` must elide deep clone completely!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(10),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_u32, t_bool],
                    result: t_unit,
                },
            );
            let e = FuncBuilder::ENTRY;
            let n = b.param(t_u32, origin);
            let flag = b.param(t_bool, origin);
            let hdr = b.block();
            let arm_a = b.block();
            let arm_b = b.block();
            let merge = b.block();
            let exit = b.block();
            let p_issue = b.block_param(merge, t_issue, origin);
            b.terminate(e, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: n,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(arm_a),
                },
            );
            let a_issue = b.op(
                arm_a,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(11),
                            instantiation: 0,
                        },
                        link_name: s_next_issue,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_issue,
                origin,
            );
            b.terminate(
                arm_a,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(0, arm_b)],
                    default: BlockTarget::new(merge, vec![a_issue]),
                },
            );
            let b_issue = b.op(
                arm_b,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(12),
                            instantiation: 0,
                        },
                        link_name: s_next_issue,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_issue,
                origin,
            );
            b.terminate(arm_b, RTerm::Goto(BlockTarget::new(merge, vec![b_issue])));
            let r_mut = b.op(
                merge,
                OpKind::BorrowView {
                    root: Root::Value(p_issue),
                    path: vec![Proj::Field {
                        field: 1,
                        ty: t_vec,
                    }],
                    mutable: true,
                },
                t_mut_vec,
                origin,
            );
            let _mut = b.op(
                merge,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(13),
                            instantiation: 0,
                        },
                        link_name: s_mutate,
                    },
                    args: vec![r_mut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            let copied = b.op(merge, OpKind::Copy(p_issue), t_issue, origin);
            let _push = b.op(
                merge,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(14),
                            instantiation: 0,
                        },
                        link_name: s_push_issue,
                    },
                    args: vec![copied],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            b.terminate(merge, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(exit, RTerm::Return(None));

            let js = lower_js("loop_merge_mut_borrow_elide", b.finish());
            assert!(
                !js.contains("issues:"),
                "same-iteration loop merge phi + dead mut BorrowView must elide deep clone:\n{js}"
            );
        }

        // 2. Positive: owned `Vec::into_iter()` moved element via `OpKind::Deref(offset(buf, pos))`
        //    (Form A: SSA loop-header IV `pos` starting at 0, incremented by +1, guarded by `pos < end`)
        //    AND Form B (`IntoIter` cell with monotonic `iter.pos = pos + 1`).
        for use_cell_pos in [false, true] {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(20 + u64::from(use_cell_pos)),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_into_iter],
                    result: t_unit,
                },
            );
            let e = FuncBuilder::ENTRY;
            let iter_param = b.param(t_into_iter, origin);
            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                origin,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                origin,
            );
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();

            if !use_cell_pos {
                let buf = b.op(
                    e,
                    OpKind::Field {
                        base: iter_param,
                        variant: None,
                        field: 0,
                    },
                    t_ptr_issue,
                    origin,
                );
                let end = b.op(
                    e,
                    OpKind::Field {
                        base: iter_param,
                        variant: None,
                        field: 3,
                    },
                    t_u32,
                    origin,
                );
                let pos = b.block_param(hdr, t_u32, origin);
                b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![c0])));
                let cond = b.op(
                    hdr,
                    OpKind::Binary {
                        op: BinaryOp::Lt,
                        l: pos,
                        r: end,
                        ty: t_u32,
                    },
                    t_bool,
                    origin,
                );
                b.terminate(
                    hdr,
                    RTerm::Switch {
                        scrut: cond,
                        scrut_ty: t_bool,
                        cases: vec![SwitchCase::bare(0, exit)],
                        default: BlockTarget::bare(body),
                    },
                );
                let elem_ptr = b.op(
                    body,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: buf,
                        r: pos,
                        ty: t_ptr_issue,
                    },
                    t_ptr_issue,
                    origin,
                );
                let elem = b.op(body, OpKind::Deref(elem_ptr), t_issue, origin);
                let copied = b.op(body, OpKind::Copy(elem), t_issue, origin);
                let _push = b.op(
                    body,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: def(22),
                                instantiation: 0,
                            },
                            link_name: s_push_issue,
                        },
                        args: vec![copied],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    t_unit,
                    origin,
                );
                let next_pos = b.op(
                    body,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: pos,
                        r: c1,
                        ty: t_u32,
                    },
                    t_u32,
                    origin,
                );
                b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next_pos])));
                b.effect(
                    exit,
                    OpKind::Drop {
                        root: Root::Value(iter_param),
                        path: Vec::new(),
                        glue: DropGlue::None,
                    },
                    origin,
                );
                b.terminate(exit, RTerm::Return(None));
            } else {
                let iter_cell = b.cell(t_into_iter, false, origin);
                b.effect(e, OpKind::CellAlloc(iter_cell), origin);
                b.effect(
                    e,
                    OpKind::CellStore {
                        cell: iter_cell,
                        v: iter_param,
                    },
                    origin,
                );
                b.terminate(e, RTerm::Goto(BlockTarget::bare(hdr)));
                let p_ref = b.op(
                    hdr,
                    OpKind::BorrowView {
                        root: Root::Cell(iter_cell),
                        path: vec![Proj::Field {
                            field: 2,
                            ty: t_u32,
                        }],
                        mutable: false,
                    },
                    t_mut_u32,
                    origin,
                );
                let pos = b.op(hdr, OpKind::Deref(p_ref), t_u32, origin);
                let e_ref = b.op(
                    hdr,
                    OpKind::BorrowView {
                        root: Root::Cell(iter_cell),
                        path: vec![Proj::Field {
                            field: 3,
                            ty: t_u32,
                        }],
                        mutable: false,
                    },
                    t_mut_u32,
                    origin,
                );
                let end = b.op(hdr, OpKind::Deref(e_ref), t_u32, origin);
                let cond = b.op(
                    hdr,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: pos,
                        r: end,
                        ty: t_u32,
                    },
                    t_bool,
                    origin,
                );
                b.terminate(
                    hdr,
                    RTerm::Switch {
                        scrut: cond,
                        scrut_ty: t_bool,
                        cases: vec![SwitchCase::bare(1, exit)],
                        default: BlockTarget::bare(body),
                    },
                );
                let next_pos = b.op(
                    body,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: pos,
                        r: c1,
                        ty: t_u32,
                    },
                    t_u32,
                    origin,
                );
                let p_mut = b.op(
                    body,
                    OpKind::BorrowView {
                        root: Root::Cell(iter_cell),
                        path: vec![Proj::Field {
                            field: 2,
                            ty: t_u32,
                        }],
                        mutable: true,
                    },
                    t_mut_u32,
                    origin,
                );
                b.effect(
                    body,
                    OpKind::StoreThrough {
                        ptr: p_mut,
                        v: next_pos,
                    },
                    origin,
                );
                let iter_ld = b.op(body, OpKind::CellLoad(iter_cell), t_into_iter, origin);
                let buf = b.op(
                    body,
                    OpKind::Field {
                        base: iter_ld,
                        variant: None,
                        field: 0,
                    },
                    t_ptr_issue,
                    origin,
                );
                let elem_ptr = b.op(
                    body,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: buf,
                        r: pos,
                        ty: t_ptr_issue,
                    },
                    t_ptr_issue,
                    origin,
                );
                let elem = b.op(body, OpKind::Deref(elem_ptr), t_issue, origin);
                let copied = b.op(body, OpKind::Copy(elem), t_issue, origin);
                let _push = b.op(
                    body,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: def(23),
                                instantiation: 0,
                            },
                            link_name: s_push_issue,
                        },
                        args: vec![copied],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    t_unit,
                    origin,
                );
                b.terminate(body, RTerm::Goto(BlockTarget::bare(hdr)));
                b.effect(
                    exit,
                    OpKind::Drop {
                        root: Root::Cell(iter_cell),
                        path: Vec::new(),
                        glue: DropGlue::None,
                    },
                    origin,
                );
                b.terminate(exit, RTerm::Return(None));
            }

            let js = lower_js(
                if use_cell_pos {
                    "into_iter_cell_elide"
                } else {
                    "into_iter_iv_elide"
                },
                b.finish(),
            );
            assert!(
                !js.contains("issues:"),
                "owned IntoIter moved element (use_cell_pos={use_cell_pos}) must elide clone:\n{js}"
            );
        }

        // 3. Negative (fail-closed): `Copy` pair created in `ENTRY` outside loop and passed into
        //    loop-body merge `BlockParam` -> reused across iterations -> MUST keep structural clone!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(30),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_u32],
                    result: t_unit,
                },
            );
            let e = FuncBuilder::ENTRY;
            let n = b.param(t_u32, origin);
            let outer_pair = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(31),
                            instantiation: 0,
                        },
                        link_name: s_make_copy,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_copy_pair,
                origin,
            );
            let hdr = b.block();
            let arm = b.block();
            let merge = b.block();
            let exit = b.block();
            let p_pair = b.block_param(merge, t_copy_pair, origin);
            b.terminate(e, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: n,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(arm),
                },
            );
            b.terminate(arm, RTerm::Goto(BlockTarget::new(merge, vec![outer_pair])));
            let copied = b.op(merge, OpKind::Copy(p_pair), t_copy_pair, origin);
            let _push = b.op(
                merge,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(32),
                            instantiation: 0,
                        },
                        link_name: s_push_issue,
                    },
                    args: vec![copied],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            b.terminate(merge, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(exit, RTerm::Return(None));

            let js = lower_js("fail_closed_outer_entry_loop_merge", b.finish());
            assert!(
                js.contains("issues:"),
                "SOUNDNESS: ENTRY-defined Copy value merged inside loop MUST keep clone:\n{js}"
            );
        }

        // 4. Negative (fail-closed): `Copy` pair created in `ENTRY` and stored into loop `CellStore`
        //    -> reused across iterations -> MUST keep structural clone!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(33),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_u32],
                    result: t_unit,
                },
            );
            let e = FuncBuilder::ENTRY;
            let n = b.param(t_u32, origin);
            let cell = b.cell(t_copy_pair, false, origin);
            b.effect(e, OpKind::CellAlloc(cell), origin);
            let outer_pair = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(34),
                            instantiation: 0,
                        },
                        link_name: s_make_copy,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_copy_pair,
                origin,
            );
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            b.terminate(e, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: n,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            b.effect(
                body,
                OpKind::CellStore {
                    cell,
                    v: outer_pair,
                },
                origin,
            );
            let loaded = b.op(body, OpKind::CellLoad(cell), t_copy_pair, origin);
            let copied = b.op(body, OpKind::Copy(loaded), t_copy_pair, origin);
            let _push = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(35),
                            instantiation: 0,
                        },
                        link_name: s_push_issue,
                    },
                    args: vec![copied],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(exit, RTerm::Return(None));

            let js = lower_js("fail_closed_outer_entry_cell_store", b.finish());
            assert!(
                js.contains("issues:"),
                "SOUNDNESS: ENTRY-defined Copy value stored in loop CellStore MUST keep clone:\n{js}"
            );
        }

        // 5. Negative (fail-closed): mutable `BorrowView(&mut issue.issues)` used AFTER `Copy(issue)`
        //    MUST keep structural clone!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(36),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_u32],
                    result: t_unit,
                },
            );
            let e = FuncBuilder::ENTRY;
            let n = b.param(t_u32, origin);
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            b.terminate(e, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: n,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let fresh = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(37),
                            instantiation: 0,
                        },
                        link_name: s_next_issue,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_issue,
                origin,
            );
            let r_mut = b.op(
                body,
                OpKind::BorrowView {
                    root: Root::Value(fresh),
                    path: vec![Proj::Field {
                        field: 1,
                        ty: t_vec,
                    }],
                    mutable: true,
                },
                t_mut_vec,
                origin,
            );
            let copied = b.op(body, OpKind::Copy(fresh), t_issue, origin);
            let _push = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(38),
                            instantiation: 0,
                        },
                        link_name: s_push_issue,
                    },
                    args: vec![copied],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            let _after_mut = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(39),
                            instantiation: 0,
                        },
                        link_name: s_mutate,
                    },
                    args: vec![r_mut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(exit, RTerm::Return(None));

            let js = lower_js("fail_closed_surviving_mut_borrow", b.finish());
            assert!(
                js.contains("issues:"),
                "SOUNDNESS: mutable BorrowView used after Copy MUST keep structural clone:\n{js}"
            );
        }

        // 6. Negative (fail-closed): non-owned `slice::Iter` (`!needs_drop`) OR non-monotonic `pos`
        //    (re-reading same slot `pos`) MUST keep structural clone!
        for non_monotonic in [false, true] {
            let iter_ty = if non_monotonic {
                t_into_iter
            } else {
                t_slice_iter
            };
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(40 + u64::from(non_monotonic)),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![iter_ty],
                    result: t_unit,
                },
            );
            let e = FuncBuilder::ENTRY;
            let iter_param = b.param(iter_ty, origin);
            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                origin,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                origin,
            );
            let buf = b.op(
                e,
                OpKind::Field {
                    base: iter_param,
                    variant: None,
                    field: 0,
                },
                t_ptr_issue,
                origin,
            );
            let end = b.op(
                e,
                OpKind::Field {
                    base: iter_param,
                    variant: None,
                    field: 3,
                },
                t_u32,
                origin,
            );
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            let pos = b.block_param(hdr, t_u32, origin);
            b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![c0])));
            let cond = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: pos,
                    r: end,
                    ty: t_u32,
                },
                t_bool,
                origin,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let elem_ptr = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: buf,
                    r: pos,
                    ty: t_ptr_issue,
                },
                t_ptr_issue,
                origin,
            );
            let elem = b.op(body, OpKind::Deref(elem_ptr), t_issue, origin);
            let copied = b.op(body, OpKind::Copy(elem), t_issue, origin);
            let _push = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def(42),
                            instantiation: 0,
                        },
                        link_name: s_push_issue,
                    },
                    args: vec![copied],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_unit,
                origin,
            );
            let next_pos = if non_monotonic {
                pos
            } else {
                b.op(
                    body,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: pos,
                        r: c1,
                        ty: t_u32,
                    },
                    t_u32,
                    origin,
                )
            };
            b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next_pos])));
            b.terminate(exit, RTerm::Return(None));

            let js = lower_js(
                if non_monotonic {
                    "fail_closed_non_monotonic_into_iter"
                } else {
                    "fail_closed_borrowed_slice_iter"
                },
                b.finish(),
            );
            assert!(
                js.contains("issues:"),
                "SOUNDNESS: non_monotonic={non_monotonic} / borrowed slice::Iter MUST keep clone:\n{js}"
            );
        }
        let _ = t_mut_into_iter;
    }
}
