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
        // A call, an intrinsic, a host operation and a drop are lowered as statements plus a
        // value (`call.rs`): whatever the lowering has to run before the result is bound.
        if matches!(
            op.kind,
            OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::NativeMap(_)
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
                if let Some(super::super::ptr::PtrToIntRootPlan::AlignMask {
                    source, mask, ..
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
            mires_jir_ssa::repr::Carrier::FmtKernel | mires_jir_ssa::repr::Carrier::NativeMap => {
                Ok(value)
            }
            _ => Ok(if self.table.needs_clone(ty) {
                let policy =
                    if self.opts.profile() == Some(mires_object::opts::Profile::ReleaseSize) {
                        value::ClonePolicy::Size
                    } else {
                        value::ClonePolicy::Speed
                    };
                self.clone_value_with_policy(ty, value, policy)
            } else {
                value
            }),
        }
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
        if self.opts.is_optimized()
            && matches!(bin, BinaryOp::Eq | BinaryOp::Ne)
            && value::is_pointer(self.table, ty)
        {
            if let Some(expr) = self.try_emit_fast_thin_ptr_eq(bin, l, r, ty)? {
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
}
