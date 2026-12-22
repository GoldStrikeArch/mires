//! Place, field, SoA projection, union punning, deref, slice-view, pointer-to-int,
//! physical lane, `SetField`, and `StoreThrough` lowering helpers.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::decline::OpClass;
use crate::opt::dynamic_witness;
use mires_jir_ssa::repr::{Carrier, CellId, Func, Op, OpKind, Proj, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{BinaryOp, DropGlue, TypeId};
use mires_object::jir::types::{AdtKind, EnumRepr, FieldKey, PointerForm, TypeKind, TypeTable};
use mires_runtime::rt_helper::ShimHelper;

use super::super::call::Lowered;
use super::super::place::JsPlace;
use super::super::value;
use super::super::{decline, shim_call, JsCx, Res};

/// Whether every JIR projection in `path` keeps the reference on the root cell itself (matching
/// `ssa/mod.rs::names_the_local`): only `Downcast` and transparent/ZST `Field` steps qualify.
fn path_stays_on_root(
    table: &mires_object::jir::types::TypeTable,
    start_ty: TypeId,
    path: &[Proj],
) -> bool {
    let mut ty = start_ty;
    let mut variant: Option<u32> = None;
    for step in path {
        match *step {
            Proj::Downcast { variant: v } => variant = Some(v),
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let transparent = table
                    .field(
                        ty,
                        variant.map(mires_object::jir::types::VariantIdx),
                        mires_object::jir::types::FieldIdx(field),
                    )
                    .is_some_and(|f| f.key == FieldKey::Transparent);
                if !transparent && table.transparent_field(ty).is_none() && !table.is_zst(ty) {
                    return false;
                }
                ty = field_ty;
                variant = None;
            }
            _ => return false,
        }
    }
    true
}

fn op_reads_pointer_twice(kind: &OpKind, v: ValueId) -> bool {
    match kind {
        OpKind::Deref(pointer) | OpKind::StoreThrough { ptr: pointer, .. } => *pointer == v,
        OpKind::BorrowView {
            root: Root::Value(root),
            ..
        }
        | OpKind::RawView {
            root: Root::Value(root),
            ..
        }
        | OpKind::Drop {
            root: Root::Value(root),
            ..
        } => *root == v,
        OpKind::SliceView { ptr: pointer, .. } => *pointer == v,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l,
            ..
        } => *l == v,
        _ => false,
    }
}

fn cell_type_eligible_for_identity(
    table: &mires_object::jir::types::TypeTable,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    cell_ty: TypeId,
) -> bool {
    table.is_indirect(cell_ty)
        && !table.is_zst(cell_ty)
        && !table.crosses_transparent_union(cell_ty)
        && (pod_flat.is_some_and(|pf| pf.contains(table, cell_ty))
            || matches!(
                table.get(table.peeled(cell_ty)).map(|d| &d.kind),
                Some(
                    TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    } | TypeKind::Tuple(_)
                        | TypeKind::Array { .. }
                )
            ))
}

impl<'a> JsCx<'a> {
    pub(super) fn try_ptr_to_int_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        if !self.has_ptr_to_int_ops() {
            return Ok(None);
        }
        let Some(result) = op.result else {
            return Ok(None);
        };
        if self.ptr_to_int().skipped_aliases.contains(&result) {
            return Ok(Some(Vec::new()));
        }
        if let Some(&root_plan) = self.ptr_to_int().roots.get(&result) {
            return match root_plan {
                super::super::ptr::PtrToIntRootPlan::Deferred(_) => Ok(Some(Vec::new())),
                super::super::ptr::PtrToIntRootPlan::AlignMask {
                    source,
                    mask,
                    eager_temp,
                } => {
                    if self.is_inline(result) {
                        if !matches!(op.kind, OpKind::Intrinsic { .. }) {
                            return Ok(Some(Vec::new()));
                        }
                        let expr = self.emit_ptr_align_mask_expr(source, mask)?;
                        if eager_temp {
                            let (bind, tmp) = self.temp(expr);
                            self.cache_expr(result, tmp);
                            return Ok(Some(vec![bind]));
                        }
                        self.cache_expr(result, expr);
                        return Ok(Some(Vec::new()));
                    }
                    let expr = self.emit_ptr_align_mask_expr(source, mask)?;
                    self.bind_scalar_result(result, Vec::new(), expr, false)
                        .map(Some)
                }
                super::super::ptr::PtrToIntRootPlan::OddTagOnly {
                    source,
                    signed,
                    eager_temp,
                } => {
                    if self.is_inline(result) {
                        if !matches!(op.kind, OpKind::Intrinsic { .. }) {
                            return Ok(Some(Vec::new()));
                        }
                        let expr = self.emit_ptr_odd_tag_only_expr(source, signed)?;
                        if eager_temp {
                            let (bind, tmp) = self.temp(expr);
                            self.cache_expr(result, tmp);
                            return Ok(Some(vec![bind]));
                        }
                        self.cache_expr(result, expr);
                        return Ok(Some(Vec::new()));
                    }
                    let expr = self.emit_ptr_odd_tag_only_expr(source, signed)?;
                    self.bind_scalar_result(result, Vec::new(), expr, false)
                        .map(Some)
                }
            };
        }
        if let Some(&info) = self.ptr_to_int().addr_diffs.get(&result) {
            if self.is_inline(result) {
                if info.eager_temp {
                    let expr = self.emit_addr_diff_expr(info)?;
                    let (bind, tmp) = self.temp(expr);
                    self.cache_expr(result, tmp);
                    return Ok(Some(vec![bind]));
                }
                if matches!(op.kind, OpKind::Intrinsic { .. }) {
                    let expr = self.emit_addr_diff_expr(info)?;
                    self.cache_expr(result, expr);
                    return Ok(Some(Vec::new()));
                }
                return Ok(Some(Vec::new()));
            }
            let expr = self.emit_addr_diff_expr(info)?;
            return self
                .bind_scalar_result(result, Vec::new(), expr, false)
                .map(Some);
        }
        if let Some(&info) = self.ptr_to_int().addr_zero_eqs.get(&result) {
            if self.is_inline(result) {
                if info.eager_temp {
                    let expr = self.emit_addr_zero_eq_expr(info)?;
                    let (bind, tmp) = self.temp(expr);
                    self.cache_expr(result, tmp);
                    return Ok(Some(vec![bind]));
                }
                return Ok(Some(Vec::new()));
            }
            let expr = self.emit_addr_zero_eq_expr(info)?;
            return self
                .bind_scalar_result(result, Vec::new(), expr, false)
                .map(Some);
        }
        Ok(None)
    }

    pub(super) fn emit_ptr_align_mask_expr(
        &mut self,
        source: super::super::ptr::PtrToIntSource,
        mask: u32,
    ) -> Res<Expr> {
        let ptr_expr = self.expr_of(source.ptr)?;
        Ok(shim_call(
            ShimHelper::PtrAlignMask,
            vec![
                ptr_expr,
                jsast::num(source.stride as f64),
                jsast::num(f64::from(mask)),
            ],
        ))
    }

    pub(super) fn emit_ptr_odd_tag_only_expr(
        &mut self,
        source: super::super::ptr::PtrToIntSource,
        signed: bool,
    ) -> Res<Expr> {
        let ptr_expr = self.expr_of(source.ptr)?;
        let (setup, dup_ptr) = if super::super::ptr::is_duplicable_ptr(&ptr_expr) {
            (None, ptr_expr)
        } else {
            self.reread(ptr_expr, &[])
        };
        let is_num = jsast::binary(
            BinOp::StrictEq,
            jsast::unary(jsast::UnOp::TypeOf, dup_ptr.clone()),
            jsast::string("number"),
        );
        let wrapped = if signed {
            jsast::i32_wrap(dup_ptr)
        } else {
            jsast::u32_wrap(dup_ptr)
        };
        Ok(super::super::ptr::sequenced(
            setup,
            jsast::cond(is_num, wrapped, jsast::num(0.0)),
        ))
    }

    pub(super) fn emit_addr_diff_expr(
        &mut self,
        info: super::super::ptr::AddrDiffLowering,
    ) -> Res<Expr> {
        let lhs_ptr = self.expr_of(info.lhs_ptr)?;
        let rhs_ptr = self.expr_of(info.rhs_ptr)?;
        let mut args = vec![lhs_ptr, rhs_ptr];
        if info.stride > 1 {
            args.push(jsast::num(info.stride as f64));
        }
        let call = shim_call(ShimHelper::AddrDiff, args);
        Ok(if info.signed {
            value::simplify_i32_wrap(call)
        } else {
            call
        })
    }

    pub(super) fn emit_addr_zero_eq_expr(
        &mut self,
        info: super::super::ptr::AddrZeroEqLowering,
    ) -> Res<Expr> {
        let ptr_expr = self.expr_of(info.ptr)?;
        let (setup, dup_ptr) =
            if info.const_u32 == 0 || super::super::ptr::is_duplicable_ptr(&ptr_expr) {
                (None, ptr_expr)
            } else {
                self.reread(ptr_expr, &[])
            };
        let addr_call = shim_call(
            ShimHelper::Addr,
            vec![dup_ptr, jsast::num(info.stride as f64)],
        );
        let wrapped = if info.cmp_signed {
            jsast::i32_wrap(addr_call)
        } else {
            jsast::u32_wrap(addr_call)
        };
        let const_expr = if info.cmp_signed {
            jsast::num(f64::from(info.const_u32 as i32))
        } else {
            jsast::num(f64::from(info.const_u32))
        };
        let check = super::super::ptr::simplify_addr_zero_eq(&wrapped, &const_expr)
            .unwrap_or_else(|| jsast::binary(BinOp::StrictEq, wrapped, const_expr));
        let result = if info.negated {
            jsast::not(check)
        } else {
            check
        };
        Ok(super::super::ptr::sequenced(setup, result))
    }

    pub(super) fn try_physical_lane_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        if self.plan.physical_slices.is_empty() && self.plan.physical_slots.is_empty() {
            return Ok(None);
        }
        let Some(result) = op.result else {
            return Ok(None);
        };
        let is_slice =
            !self.plan.physical_slices.is_empty() && self.plan.physical_slices.contains(&result);
        let is_slot = !is_slice
            && !self.plan.physical_slots.is_empty()
            && self.plan.physical_slots.contains(&result);
        if !is_slice && !is_slot {
            return Ok(None);
        }
        let is_call_like = matches!(
            op.kind,
            OpKind::Call { .. } | OpKind::Intrinsic { .. } | OpKind::Host { .. }
        ) && !self.is_byte_view_intrinsic(op);
        if is_slice {
            if is_call_like {
                let (mut prelude, value) = match self.lower_call_like(op)? {
                    Lowered::Value(prelude, value) | Lowered::Virtual(prelude, value) => {
                        (prelude, value)
                    }
                    Lowered::Done(stmts) => return Ok(Some(stmts)),
                    Lowered::Pair(..) => {
                        return Err(decline(
                            OpClass::Call,
                            "physical slice call unexpectedly returned i64 pair",
                        ));
                    }
                };
                self.record_allocation_origin(result, &value);
                prelude.extend(self.assign_physical_slice(result, value)?);
                return Ok(Some(prelude));
            }
            let value = match &op.kind {
                // A fat slice is a Copy value. Cloning its temporary JavaScript record would
                // reintroduce precisely the allocation the lanes remove.
                OpKind::Copy(source) | OpKind::Move(source) => self.expr_of(*source)?,
                _ => self.op_expr(op, result)?,
            };
            self.record_allocation_origin(result, &value);
            return self.assign_physical_slice(result, value).map(Some);
        }
        if let Some(bv) = self.byte_view(result) {
            let off = match &op.kind {
                OpKind::Copy(source) | OpKind::Move(source) => self.byte_view_off_expr(*source)?,
                _ => self.op_expr(op, result)?,
            };
            let value = mires_jsast::ptr::slot(self.byte_view_base_expr(bv, result)?, off);
            self.record_allocation_origin(result, &value);
            return self.assign_physical_slot(result, value).map(Some);
        }
        if is_call_like {
            let (mut prelude, value) = match self.lower_call_like(op)? {
                Lowered::Value(prelude, value) | Lowered::Virtual(prelude, value) => {
                    (prelude, value)
                }
                Lowered::Done(stmts) => return Ok(Some(stmts)),
                Lowered::Pair(..) => {
                    return Err(decline(
                        OpClass::Call,
                        "physical slot call unexpectedly returned i64 pair",
                    ));
                }
            };
            self.record_allocation_origin(result, &value);
            prelude.extend(self.assign_physical_slot(result, value)?);
            return Ok(Some(prelude));
        }
        let value = match &op.kind {
            OpKind::Copy(source) | OpKind::Move(source) => self.expr_of(*source)?,
            _ => self.op_expr(op, result)?,
        };
        self.record_allocation_origin(result, &value);
        self.assign_physical_slot(result, value).map(Some)
    }

    /// Assigns the `buf`/`off`/`len` locals that physically carry one logical fat slice.
    pub(super) fn assign_physical_slice(&mut self, result: ValueId, value: Expr) -> Res<Vec<Stmt>> {
        let Some(name) = self.name_of(result) else {
            return Err(decline(
                OpClass::Rvalue,
                format!("physical slice {} has no name", result.0),
            ));
        };
        let (setup, value) = self.reread(value, &[ptr::BUF, ptr::OFF, ptr::LEN]);
        let mut out = Vec::with_capacity(4);
        if let Some(setup) = setup {
            out.push(jsast::expr_stmt(setup));
        }
        for (suffix, lane) in [
            ("$buf", ptr::slot_buf(value.clone())),
            ("$off", ptr::slot_off(value.clone())),
            ("$len", ptr::slot_len(value)),
        ] {
            let mut lane_name = String::with_capacity(name.len() + suffix.len());
            lane_name.push_str(name);
            lane_name.push_str(suffix);
            out.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(lane_name),
                lane,
            ));
        }
        Ok(out)
    }

    /// Assigns the `buf`/`off` locals that physically carry one logical thin pointer.
    pub(super) fn assign_physical_slot(&mut self, result: ValueId, value: Expr) -> Res<Vec<Stmt>> {
        let Some(name) = self.name_of(result) else {
            return Err(decline(
                OpClass::Rvalue,
                format!("physical slot {} has no name", result.0),
            ));
        };
        let (setup, value) = self.reread(value, &[ptr::BUF, ptr::OFF]);
        let mut out = Vec::with_capacity(3);
        if let Some(setup) = setup {
            out.push(jsast::expr_stmt(setup));
        }
        for (suffix, lane) in [
            ("$buf", ptr::slot_buf(value.clone())),
            ("$off", ptr::slot_off(value)),
        ] {
            let mut lane_name = String::with_capacity(name.len() + suffix.len());
            lane_name.push_str(name);
            lane_name.push_str(suffix);
            out.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(lane_name),
                lane,
            ));
        }
        Ok(out)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches Field projection across virtual sentinel/niche/opt-ref carriers, typed arrays, PodFlat, and canonical JS objects"
    )]
    pub(super) fn emit_field_op(
        &mut self,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
        result: ValueId,
        result_ty: TypeId,
    ) -> Res<Expr> {
        let table = self.table;
        if !self.carried_pairs.is_empty() {
            if let Some(&pair) = self.carried_pairs.get(&base) {
                return self.carried_pair_field(pair, base, field);
            }
        }
        self.ensure_virtual_carriers();
        if self.state.has_special_values() {
            match self.state.special_value(base) {
                Some(super::super::SpecialValueRepr::VirtualSentinel(vs)) => {
                    if table.is_zst(result_ty) {
                        return Ok(jsast::undefined());
                    }
                    let shape = vs.shape.clone();
                    let resolved = self.resolve_virtual_sentinel(base);
                    let super::super::VirtualSentinelRep::Slot {
                        lane_vars, err_var, ..
                    } = self.virtual_sentinel(resolved).expect("checked").rep
                    else {
                        return Err(decline(
                            OpClass::Place,
                            "virtual sentinel field read has no backing slot",
                        ));
                    };
                    let vi = variant.unwrap_or(0);
                    if vi == shape.ok_variant {
                        match &shape.ok_payload {
                            crate::plan::abi_flat::SentinelOkPayload::Single {
                                field: f, ..
                            } if *f == field => {
                                return Ok(jsast::id(lane_vars[0].clone()));
                            }
                            crate::plan::abi_flat::SentinelOkPayload::Multi {
                                field: f,
                                payload,
                            } if *f == field => {
                                let lanes = lane_vars.into_iter().map(jsast::id).collect();
                                let Some(expr) = value::niche_payload_canonical_value(
                                    self.table,
                                    self.interns,
                                    payload,
                                    lanes,
                                    self.opts.is_optimized(),
                                ) else {
                                    return Err(decline(
                                        OpClass::Place,
                                        "virtual sentinel multi-lane ok payload reconstruction failed",
                                    ));
                                };
                                return Ok(expr);
                            }
                            _ => {}
                        }
                    }
                    if vi == shape.err_variant && shape.err_field.is_some_and(|(f, _)| f == field) {
                        let Some(ev) = err_var else {
                            return Err(decline(
                                OpClass::Place,
                                "virtual sentinel err payload slot missing",
                            ));
                        };
                        return Ok(jsast::id(ev));
                    }
                    return Err(decline(
                        OpClass::Place,
                        format!("field {field} on variant {vi} of virtual sentinel result"),
                    ));
                }
                Some(super::super::SpecialValueRepr::VirtualNicheProduct(vnp)) => {
                    if table.is_zst(result_ty) {
                        return Ok(jsast::undefined());
                    }
                    let shape = vnp.shape.clone();
                    let resolved = self.resolve_virtual_niche_product(base);
                    let super::super::VirtualNicheProductRep::Slot { lane_vars } =
                        self.virtual_niche_product(resolved).expect("checked").rep
                    else {
                        return Err(decline(
                            OpClass::Place,
                            "virtual niche product field read has no backing slot",
                        ));
                    };
                    let vi = variant.unwrap_or(0);
                    if vi == shape.some_variant && field == shape.some_field {
                        let lanes = lane_vars.into_iter().map(jsast::id).collect();
                        let Some(expr) = value::niche_payload_canonical_value(
                            self.table,
                            self.interns,
                            &shape.payload,
                            lanes,
                            self.opts.is_optimized(),
                        ) else {
                            return Err(decline(
                                OpClass::Place,
                                "virtual niche product payload reconstruction failed",
                            ));
                        };
                        return Ok(expr);
                    }
                    return Err(decline(
                        OpClass::Place,
                        format!("field {field} on variant {vi} of virtual niche product result"),
                    ));
                }
                Some(super::super::SpecialValueRepr::VirtualByValueOptRef(vb)) => {
                    if table.is_zst(result_ty) {
                        return Ok(jsast::undefined());
                    }
                    let shape = vb.shape;
                    let resolved = self.resolve_virtual_by_value_opt_ref(base);
                    let super::super::VirtualByValueOptRefRep::Slot { val_var } = self
                        .virtual_by_value_opt_ref(resolved)
                        .expect("checked")
                        .rep
                    else {
                        return Err(decline(
                            OpClass::Place,
                            "virtual by-value opt ref field read has no backing slot",
                        ));
                    };
                    let vi = variant.unwrap_or(0);
                    if vi == shape.some_variant && field == shape.some_field {
                        return Ok(jsast::id(val_var));
                    }
                    return Err(decline(
                        OpClass::Place,
                        format!("field {field} on variant {vi} of virtual by-value opt ref result"),
                    ));
                }
                _ => {}
            }
        }
        if let Some(info) = self.null_niche_i64_info(base) {
            if table.is_zst(result_ty) {
                return Ok(jsast::undefined());
            }
            if variant == Some(info.some_variant) && field == info.some_field {
                let pair = self.null_niche_pair_of(base)?;
                return Ok(pair.into_bigint(info.signed).into_expr());
            }
        }
        let base_ty = self.ty_of(base)?;
        if table.is_zst(result_ty)
            && matches!(
                table.enum_repr(table.peeled(base_ty)),
                Some(EnumRepr::Specialized(
                    mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: true }
                        | mires_object::jir::types::SpecializedEnumRepr::NullNiche { .. }
                        | mires_object::jir::types::SpecializedEnumRepr::SentinelNiche { .. }
                        | mires_object::jir::types::SpecializedEnumRepr::ErrBox { .. }
                ))
            )
        {
            return Ok(jsast::undefined());
        }
        let Some(descriptor) = table.field(
            base_ty,
            variant.map(mires_object::jir::types::VariantIdx),
            mires_object::jir::types::FieldIdx(field),
        ) else {
            return Err(decline(
                OpClass::Place,
                format!("field {field} of a type with no such field"),
            ));
        };
        if variant.is_none() && !table.is_zst(result_ty) {
            if self.is_soa_boxed_value(base) {
                if let Some(layout) = self.soa_layout(base_ty) {
                    let name = self
                        .name_of(base)
                        .ok_or_else(|| decline(OpClass::Place, "SoA-boxed base missing name"))?;
                    if matches!(descriptor.key, FieldKey::Transparent) {
                        return Ok(self.soa_read_elem(layout, jsast::id(name), jsast::num(0)));
                    }
                    if let Some(child) = layout.root.child(field) {
                        match &child.kind {
                            &crate::plan::soa_vec::SoaChildKind::Leaf { col_idx } => {
                                let col = &layout.fields[col_idx];
                                let raw = jsast::index(
                                    jsast::member(jsast::id(name), col.col_name.clone()),
                                    jsast::num(0),
                                );
                                return Ok(if col.scalar.is_bool() {
                                    super::super::soa::decode_bool(raw)
                                } else {
                                    raw
                                });
                            }
                            crate::plan::soa_vec::SoaChildKind::Nested(sub) => {
                                return Ok(self.soa_read_agg(
                                    layout,
                                    sub,
                                    jsast::id(name),
                                    jsast::num(0),
                                ));
                            }
                        }
                    }
                }
            }
            if let Some(soa_expr) = self.try_emit_soa_field_proj(base, field, result, result_ty)? {
                return Ok(soa_expr);
            }
            if let Some(punned) =
                self.try_emit_union_field_pun(base, base_ty, field, descriptor.key, result_ty)?
            {
                return Ok(punned);
            }
        }
        if variant.is_none() && !matches!(descriptor.key, FieldKey::Transparent) {
            if let Some(layout) = self.pod_flat_layout(base_ty) {
                let Some(field_kind) = layout.fields.get(field as usize).cloned() else {
                    return Err(decline(
                        OpClass::Place,
                        format!("PodFlat field {field} out of bounds"),
                    ));
                };
                let (root_base, base_offset, root_len) =
                    self.peel_inline_pod_flat_field(base, layout.len);
                return Ok(match field_kind {
                    crate::plan::pod_flat::PodFlatFieldKind::Zst => jsast::undefined(),
                    crate::plan::pod_flat::PodFlatFieldKind::ByteLeaf { offset } => {
                        let base_expr = self.expr_of(root_base)?;
                        let idx = jsast::num((base_offset + offset) as f64);
                        if dynamic_witness::enabled() {
                            let super::super::ptr::SlotParts {
                                buf: checked_base,
                                off: checked_idx,
                            } = self.pod_flat_guard_buf_expr(
                                base_expr,
                                Some(root_len),
                                idx,
                                1,
                                "PodFlat Field ByteLeaf length/bounds violated",
                            );
                            jsast::index(checked_base, checked_idx)
                        } else {
                            jsast::index(base_expr, idx)
                        }
                    }
                    crate::plan::pod_flat::PodFlatFieldKind::SubBytes { offset, len, ty } => {
                        let total_off = base_offset + offset;
                        let base_expr = self.expr_of(root_base)?;
                        let super::super::ptr::SlotParts {
                            buf: base_expr,
                            off: off_expr,
                        } = if dynamic_witness::enabled() {
                            self.pod_flat_guard_buf_expr(
                                base_expr,
                                Some(root_len),
                                jsast::num(total_off as f64),
                                len,
                                "PodFlat Field SubBytes length/bounds violated",
                            )
                        } else {
                            super::super::ptr::SlotParts::new(
                                base_expr,
                                jsast::num(total_off as f64),
                            )
                        };
                        if self.is_pod_flat_alias_field(result) {
                            if total_off == 0 && len == root_len {
                                base_expr
                            } else {
                                jsast::method_call(
                                    base_expr,
                                    "subarray",
                                    vec![off_expr, jsast::num((total_off + len) as f64)],
                                )
                            }
                        } else {
                            self.read_flat_sub(base_expr, off_expr, len, ty)
                        }
                    }
                });
            }
        }
        if variant.is_none() {
            if let Some((key_lo, key_hi, signed)) = self.split_i64_field_keys_for(base_ty, field) {
                let base_expr = self.expr_of(base)?;
                return Ok(self.read_split_i64_field(base_expr, &key_lo, &key_hi, signed));
            }
        }
        let base_expr = self.expr_of(base)?;
        let expr = value::field_expr(self.interns, base_expr, descriptor.key);
        if variant.is_none() && self.is_smi_u32_field(base_ty, field) && !self.uses_i32_wrap(result)
        {
            Ok(jsast::u32_wrap(expr))
        } else {
            Ok(expr)
        }
    }

    /// Directly reads a single SoA column or flattened sub-aggregate when `OpKind::Field`
    /// projects through an inlined `OpKind::Deref` (and optional inlined `Field`/`Copy`/`Move`
    /// chain) of an SoA pointer, avoiding full element materialization (`({ kind, span }).kind`).
    fn try_emit_soa_field_proj(
        &mut self,
        base: ValueId,
        field: u32,
        result: ValueId,
        result_ty: TypeId,
    ) -> Res<Option<Expr>> {
        if self.plans.soa.is_none() || self.table.is_zst(result_ty) {
            return Ok(None);
        }
        let mut fields_rev = vec![field];
        let mut cur = base;
        let mut deref_ptr = None;
        for _ in 0..8 {
            if !self.is_inline(cur) {
                return Ok(None);
            }
            let Some(def) = self.def_of(cur) else {
                return Ok(None);
            };
            match &def.kind {
                OpKind::Move(prev) | OpKind::Copy(prev) => cur = *prev,
                OpKind::Field {
                    base: prev,
                    variant: None,
                    field: prev_field,
                } => {
                    fields_rev.push(*prev_field);
                    cur = *prev;
                }
                OpKind::Deref(ptr) => {
                    deref_ptr = Some(*ptr);
                    break;
                }
                _ => return Ok(None),
            }
        }
        let Some(ptr) = deref_ptr else {
            return Ok(None);
        };
        if self.unboxed_map_key_cell(ptr).is_some() {
            return Ok(None);
        }
        let (elem_ty, base_sub_path, mut cur_ty) = if let Some(sub) = self.state.soa_sub_ref(ptr) {
            let Ok(ptr_ty) = self.ty_of(ptr) else {
                return Ok(None);
            };
            let Some(pt) = value::pointee_of(self.table, ptr_ty) else {
                return Ok(None);
            };
            (sub.elem_ty, sub.sub_path.clone(), pt)
        } else if let Ok(ptr_ty) = self.ty_of(ptr) {
            let Some(pt) = value::pointee_of(self.table, ptr_ty) else {
                return Ok(None);
            };
            if self.soa_layout(pt).is_none() {
                return Ok(None);
            }
            (pt, Vec::new(), pt)
        } else {
            return Ok(None);
        };
        let Some(layout) = self.soa_layout(elem_ty) else {
            return Ok(None);
        };
        let Some(mut cur_agg) = layout.aggregate_at(&base_sub_path) else {
            return Ok(None);
        };

        // Pre-validate the entire projection chain before lowering `pointee_place(ptr)`.
        enum Target {
            Leaf(crate::plan::soa_vec::SoaColIdx),
            Nested(Vec<u32>),
        }
        let mut full_sub_path = base_sub_path.clone();
        let mut landed_leaf: Option<crate::plan::soa_vec::SoaColIdx> = None;
        for &fi in fields_rev.iter().rev() {
            let Some(fdesc) =
                self.table
                    .field(cur_ty, None, mires_object::jir::types::FieldIdx(fi))
            else {
                return Ok(None);
            };
            if self.table.is_zst(fdesc.ty) {
                return Ok(None);
            }
            if matches!(fdesc.key, FieldKey::Transparent) {
                cur_ty = fdesc.ty;
                continue;
            }
            if landed_leaf.is_some() {
                return Ok(None);
            }
            let Some(child) = cur_agg.child(fi) else {
                return Ok(None);
            };
            match &child.kind {
                crate::plan::soa_vec::SoaChildKind::Leaf { col_idx } => {
                    landed_leaf = Some(*col_idx);
                }
                crate::plan::soa_vec::SoaChildKind::Nested(sub) => {
                    full_sub_path.push(fi);
                    cur_agg = sub;
                }
            }
            cur_ty = fdesc.ty;
        }
        let target = match landed_leaf {
            Some(col_idx) => Target::Leaf(col_idx),
            None => Target::Nested(full_sub_path),
        };

        let walk = self.pointee_place(ptr)?;
        let super::super::place::JsPlace::SoaElem {
            buf,
            off,
            elem_ty: walk_elem,
            sub_path: walk_sub,
        } = walk.place
        else {
            return Ok(None);
        };
        if self.table.peeled(walk_elem) != self.table.peeled(elem_ty) || walk_sub != base_sub_path {
            return Ok(None);
        }

        match target {
            Target::Leaf(col_idx) => {
                let col = &layout.fields[col_idx];
                let raw = jsast::index(jsast::member(buf, col.col_name.clone()), off);
                if col.scalar.is_bool() {
                    Ok(Some(super::super::soa::decode_bool(raw)))
                } else if col.scalar == crate::plan::soa_vec::SoaScalar::SmiU32
                    && !self.uses_i32_wrap(result)
                {
                    Ok(Some(jsast::u32_wrap(raw)))
                } else {
                    Ok(Some(raw))
                }
            }
            Target::Nested(sub_path) => {
                let Some(sub_agg) = layout.aggregate_at(&sub_path) else {
                    return Ok(None);
                };
                Ok(Some(self.soa_read_agg(layout, sub_agg, buf, off)))
            }
        }
    }

    /// Reinterprets a read of an inactive field of a multi-field `union` (e.g.
    /// `zerocopy::util::transmute_unchecked`'s `Transmute { src: ManuallyDrop::new(x) }.dst`)
    /// by transmuting from the active field via [`Self::try_transmute`].
    fn try_emit_union_field_pun(
        &mut self,
        base: ValueId,
        base_ty: TypeId,
        dst_field: u32,
        dst_key: FieldKey,
        result_ty: TypeId,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let peeled_base = table.peeled(base_ty);
        let Some(TypeKind::Adt {
            kind: AdtKind::Union {
                fields: ufields, ..
            },
            ..
        }) = table.get(peeled_base).map(|d| &d.kind)
        else {
            return Ok(None);
        };
        if ufields.len() <= 1 || matches!(dst_key, FieldKey::Transparent) {
            return Ok(None);
        }

        // 1. Static fast path: trace `base` through `Copy`/`Move` to an `Aggregate` with a known
        //    `active_field`. If the active field differs from `dst_field`, transmute directly
        //    without allocating or reading an undefined property.
        let mut cur = base;
        let mut hops = 0usize;
        let mut static_active: Option<(u32, Option<ValueId>, bool)> = None;
        while hops < 8 {
            let Some(def) = self.def_of(cur) else {
                break;
            };
            match &def.kind {
                OpKind::Copy(v) | OpKind::Move(v) => {
                    cur = *v;
                    hops += 1;
                }
                OpKind::Aggregate {
                    active_field: Some(active),
                    fields,
                    ..
                } => {
                    let can_bypass_union = hops == 0 && self.is_inline(base);
                    static_active = Some((*active, fields.first().copied(), can_bypass_union));
                    break;
                }
                _ => break,
            }
        }
        if let Some((active, active_val, can_bypass_union)) = static_active {
            if active == dst_field {
                return Ok(None);
            }
            let Some(src_desc) = ufields.get(mires_object::jir::types::FieldIdx(active)) else {
                return Ok(None);
            };
            if table.is_zst(src_desc.ty) {
                return Ok(None);
            }
            if can_bypass_union {
                let Some(val) = active_val else {
                    return Ok(None);
                };
                let src_expr = self.expr_of(val)?;
                if let Some(converted) =
                    self.try_transmute(src_desc.ty, result_ty, src_expr.clone(), 0)?
                {
                    return Ok(Some(converted));
                }
                let union_obj = self.aggregate(base_ty, 0, Some(active), vec![src_expr], None)?;
                return Ok(Some(value::field_expr(self.interns, union_obj, dst_key)));
            }
            let base_expr = self.expr_of(base)?;
            let src_expr = value::field_expr(self.interns, base_expr.clone(), src_desc.key);
            if let Some(converted) = self.try_transmute(src_desc.ty, result_ty, src_expr, 0)? {
                return Ok(Some(converted));
            }
            return Ok(Some(value::field_expr(self.interns, base_expr, dst_key)));
        }

        // 2. Dynamic fallback: `base` came from a cell, parameter, or deref so its active field is
        //    only known at runtime. If `u.<dst>` is `undefined`, check any other non-ZST union
        //    field that can be losslessly transmuted to `result_ty`.
        let other_fields: Vec<(FieldKey, TypeId)> = ufields
            .iter()
            .enumerate()
            .filter(|&(idx, f)| {
                idx != dst_field as usize
                    && !table.is_zst(f.ty)
                    && !matches!(f.key, FieldKey::Transparent)
            })
            .map(|(_, f)| (f.key, f.ty))
            .collect();
        if other_fields.is_empty() {
            return Ok(None);
        }
        let base_expr = self.expr_of(base)?;
        let (setup, u_ref) = self.reread(base_expr, &[]);
        let dst_read = value::field_expr(self.interns, u_ref.clone(), dst_key);
        let mut alternatives: Vec<(Expr, Expr)> = Vec::new();
        for (other_key, other_ty) in other_fields {
            let other_read = value::field_expr(self.interns, u_ref.clone(), other_key);
            if let Some(converted) =
                self.try_transmute(other_ty, result_ty, other_read.clone(), 0)?
            {
                alternatives.push((other_read, converted));
            }
        }
        if alternatives.is_empty() {
            return Ok(Some(super::super::ptr::sequenced(setup, dst_read)));
        }
        let mut fallback = dst_read.clone();
        for (other_read, converted) in alternatives.into_iter().rev() {
            fallback = jsast::cond(
                jsast::binary(BinOp::StrictNe, other_read, jsast::undefined()),
                converted,
                fallback,
            );
        }
        let expr = jsast::cond(
            jsast::binary(BinOp::StrictNe, dst_read.clone(), jsast::undefined()),
            dst_read,
            fallback,
        );
        Ok(Some(super::super::ptr::sequenced(setup, expr)))
    }

    pub(super) fn emit_slice_view_op(
        &mut self,
        pointer: ValueId,
        len: ValueId,
        result: ValueId,
        result_ty: TypeId,
    ) -> Res<Expr> {
        if let Some(chain) = self.utf16_chains.subslice_chains.get(&result).copied() {
            let root_expr = self.expr_of(chain.root)?;
            let len_expr = self.expr_of(chain.len)?;
            return Ok(match chain.start {
                None => jsast::method_call(root_expr, "slice", vec![jsast::num(0), len_expr]),
                Some(start_v) => {
                    let start_expr = self.expr_of(start_v)?;
                    let (root_setup, root_id) = if matches!(root_expr, Expr::Ident(_)) {
                        (None, root_expr)
                    } else {
                        self.reread(root_expr, &[])
                    };
                    let (start_setup, start_id) = self.reread(start_expr, &[]);
                    let end = jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(BinOp::Add, start_id.clone(), len_expr),
                        jsast::num(0),
                    );
                    let slice = jsast::method_call(root_id, "slice", vec![start_id, end]);
                    let mut seq = Vec::new();
                    if let Some(s) = root_setup {
                        seq.push(s);
                    }
                    if let Some(s) = start_setup {
                        seq.push(s);
                    }
                    super::super::ptr::sequenced_vec(seq, slice)
                }
            });
        }
        let table = self.table;
        let pointer_ty = self.ty_of(pointer)?;
        let data = self.expr_of(pointer)?;
        let len = self.expr_of(len)?;
        let Some(pointee) = value::pointee_of(table, result_ty) else {
            return Err(decline(OpClass::Rvalue, "SliceView at a non-pointer type"));
        };
        if self.utf16_str_enabled()
            && crate::analysis::utf16_str::is_u16_slice_ty(table, pointee)
            && !crate::analysis::utf16_str::is_u16_mut_slice_ref(table, result_ty)
        {
            let (p_setup, p) = self.reread(data, &[ptr::BUF, ptr::OFF]);
            let (l_setup, l) = self.reread(len, &[]);
            let (b_setup, b) = self.reread(ptr::slot_buf(p.clone()), &[]);
            let (o_setup, o) = self.reread(ptr::slot_off(p), &[]);
            let end = jsast::binary(
                BinOp::BitOr,
                jsast::binary(BinOp::Add, o.clone(), l.clone()),
                jsast::num(0),
            );
            let is_str = jsast::binary(
                BinOp::StrictEq,
                jsast::unary(jsast::UnOp::TypeOf, b.clone()),
                jsast::string("string"),
            );
            let non_empty_body = jsast::cond(
                is_str,
                jsast::method_call(b.clone(), "slice", vec![o.clone(), end]),
                shim_call(ShimHelper::U16Key, vec![b, o, l.clone()]),
            );
            let mut inner_seq = Vec::new();
            if let Some(s) = b_setup {
                inner_seq.push(s);
            }
            if let Some(s) = o_setup {
                inner_seq.push(s);
            }
            let non_empty = super::super::ptr::sequenced_vec(inner_seq, non_empty_body);
            let res = jsast::cond(
                jsast::binary(BinOp::StrictEq, l, jsast::num(0)),
                jsast::string(""),
                non_empty,
            );
            let mut outer_seq = Vec::new();
            if let Some(s) = p_setup {
                outer_seq.push(s);
            }
            if let Some(s) = l_setup {
                outer_seq.push(s);
            }
            return Ok(super::super::ptr::sequenced_vec(outer_seq, res));
        }
        // A reference to an array: the array object is the buffer when the slice's element type
        // matches the array's element type. The test is on the pointee as well as the form,
        // because a thin form says only that the pointer is its pointee's reference form.
        // `from_raw_parts` takes its data half as any thin pointer (`*const ()`,
        // `*mut MaybeUninit<[T; N]>`, etc.); `build_fat` converts it from `pointer_ty` to the
        // slice element pointer.
        let array_reference = table.pointer_form(pointer_ty) == Some(PointerForm::Thin)
            && matches!(
                (
                    value::pointee_of(table, pointer_ty)
                        .and_then(|pointee| self.flat_array_shape(pointee)),
                    value::kind(table, pointee),
                ),
                (
                    Some((arr_element, _)),
                    Some(TypeKind::Slice(slice_element)),
                ) if table.peeled(arr_element) == table.peeled(*slice_element)
            );
        if array_reference {
            Ok(ptr::fat_slice(data, jsast::num(0), len))
        } else if matches!(value::kind(table, pointee), Some(TypeKind::Dynamic { .. })) {
            Ok(shim_call(ShimHelper::DynFromRaw, vec![data, len]))
        } else {
            let mutable = self.is_fat_str_ptr(result_ty);
            self.build_fat_for_value(
                Self::fat_ptr_spec(pointee, mutable, data, len)
                    .with_data_ty(Some(pointer_ty))
                    .with_result_val(Some(result))
                    .with_data_val(Some(pointer)),
            )
        }
    }

    /// Resolves an immutable constant `&&str` (`ConstTree::Reference(ConstTree::Reference(ConstTree::Str(id)))`)
    /// directly to its string text so `Deref` of `&"literal"` (from `<&str as PartialEq>::eq`) emits
    /// the string literal directly instead of hoisting `const $ms$h... = ["literal"];` + `$ms$h...[0]`.
    fn const_deref_str_text(&self, mut pointer: ValueId, result_ty: TypeId) -> Option<&str> {
        if self.is_fat_str() || !crate::lower::bstr::is_str_pointer(self.table, result_ty) {
            return None;
        }
        for _ in 0..8 {
            let ty = self.ty_of(pointer).ok()?;
            if !matches!(
                value::kind(self.table, self.table.peeled(ty)),
                Some(TypeKind::Reference { mutable: false, .. })
            ) {
                return None;
            }
            let def = self.def_of(pointer)?;
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: mires_object::jir::semantic::CastKind::Subtype,
                    v: src,
                    ..
                } => pointer = *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    mutable: false,
                } if path.is_empty() => pointer = *src,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Reference(inner)) => {
                    if let mires_object::jir::semantic::ConstTree::Reference(inner2) =
                        inner.as_ref()
                    {
                        if let mires_object::jir::semantic::ConstTree::Str(id) = inner2.as_ref() {
                            return self.interns.str(*id);
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    pub(super) fn emit_deref_op(&mut self, pointer: ValueId, result: ValueId) -> Res<Expr> {
        if self.unboxed_map_key_cell(pointer).is_some() || self.is_by_value_opt_ref_unwrap(pointer)
        {
            return self.expr_of(pointer);
        }
        if let Ok(result_ty) = self.ty_of(result) {
            if let Some(text) = self.const_deref_str_text(pointer, result_ty) {
                let text = text.to_owned();
                return Ok(self.string_literal(&text));
            }
        }
        let walk = self.pointee_place(pointer)?;
        let expr = self.read_place(&walk.place);
        if (walk.is_smi_u32()
            || self.is_smi_u32_ptr(pointer)
            || self.is_local_i32_u32_elem_ptr(pointer))
            && !self.uses_i32_wrap(result)
        {
            Ok(jsast::u32_wrap(expr))
        } else {
            Ok(expr)
        }
    }

    pub(super) fn emit_set_field_stmts(
        &mut self,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
        v: ValueId,
    ) -> Res<Vec<Stmt>> {
        let table = self.table;
        let base_ty = self.ty_of(base)?;
        let Some(descriptor) = table.field(
            base_ty,
            variant.map(mires_object::jir::types::VariantIdx),
            mires_object::jir::types::FieldIdx(field),
        ) else {
            return Err(decline(
                OpClass::Place,
                format!("field {field} of a type with no such field"),
            ));
        };
        if table.is_zst(descriptor.ty)
            && matches!(
                table.enum_repr(table.peeled(base_ty)),
                Some(EnumRepr::Specialized(
                    mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: true }
                        | mires_object::jir::types::SpecializedEnumRepr::NullNiche { .. }
                        | mires_object::jir::types::SpecializedEnumRepr::SentinelNiche { .. }
                        | mires_object::jir::types::SpecializedEnumRepr::ErrBox { .. }
                ))
            )
        {
            let val = self.expr_of(v)?;
            return Ok(if jsast::is_droppable(&val) {
                Vec::new()
            } else {
                vec![jsast::expr_stmt(val)]
            });
        }
        if table.is_zst(descriptor.ty) {
            // Nothing to store; the value is a JS value with no effect to keep.
            let _ = self.expr_of(v)?;
            return Ok(Vec::new());
        }
        if matches!(descriptor.key, FieldKey::Transparent)
            && self.is_i64_pair_value(base)
            && self.is_i64_ty(descriptor.ty)
        {
            let Some(name) = self.name_of(base) else {
                return Err(decline(
                    OpClass::Place,
                    "a write to a place whose expression is not assignable (an inlined value used as storage)",
                ));
            };
            let (dst_lo, dst_hi) = super::super::i64_pair::pair_names(name);
            let src_pair = self.pair_of(v)?;
            let mut stmts = Vec::new();
            super::super::i64_pair::emit_assign_pair(self, &mut stmts, &dst_lo, &dst_hi, src_pair);
            return Ok(stmts);
        }
        if variant.is_none() && self.is_soa_boxed_value(base) {
            if let Some(layout) = self.soa_layout(base_ty) {
                let name = self.name_of(base).ok_or_else(|| {
                    decline(OpClass::Place, "SoA-boxed SetField base missing name")
                })?;
                if matches!(descriptor.key, FieldKey::Transparent) {
                    if !table.is_zst(descriptor.ty) {
                        let val = self.expr_of(v)?;
                        return self.soa_write_agg(
                            layout,
                            &layout.root,
                            jsast::id(name),
                            jsast::num(0),
                            val,
                        );
                    }
                    let val = self.expr_of(v)?;
                    return Ok(if jsast::is_droppable(&val) {
                        Vec::new()
                    } else {
                        vec![jsast::expr_stmt(val)]
                    });
                }
                if let Some(child) = layout.root.child(field) {
                    let val = self.expr_of(v)?;
                    match &child.kind {
                        &crate::plan::soa_vec::SoaChildKind::Leaf { col_idx } => {
                            let col = &layout.fields[col_idx];
                            let rhs = if col.scalar.is_bool() {
                                super::super::soa::encode_bool(val)
                            } else {
                                val
                            };
                            return Ok(vec![jsast::assign_stmt(
                                jsast::AssignTarget::index(
                                    jsast::member(jsast::id(name), col.col_name.clone()),
                                    jsast::num(0),
                                ),
                                rhs,
                            )]);
                        }
                        crate::plan::soa_vec::SoaChildKind::Nested(sub) => {
                            return self.soa_write_agg(
                                layout,
                                sub,
                                jsast::id(name),
                                jsast::num(0),
                                val,
                            );
                        }
                    }
                }
            }
        }
        if variant.is_none() && !matches!(descriptor.key, FieldKey::Transparent) {
            if let Some(layout) = self.pod_flat_layout(base_ty) {
                let Some(field_kind) = layout.fields.get(field as usize).cloned() else {
                    return Err(decline(
                        OpClass::Place,
                        format!("PodFlat field {field} out of bounds"),
                    ));
                };
                return match field_kind {
                    crate::plan::pod_flat::PodFlatFieldKind::Zst => {
                        let val = self.expr_of(v)?;
                        Ok(if jsast::is_droppable(&val) {
                            Vec::new()
                        } else {
                            vec![jsast::expr_stmt(val)]
                        })
                    }
                    crate::plan::pod_flat::PodFlatFieldKind::ByteLeaf { offset } => {
                        let val = self.expr_of(v)?;
                        let base_expr = self.expr_of(base)?;
                        if dynamic_witness::enabled() {
                            let super::super::ptr::SlotParts {
                                buf: checked_base,
                                off: checked_off,
                            } = self.pod_flat_guard_buf_expr(
                                base_expr,
                                Some(layout.len),
                                jsast::num(offset as f64),
                                1,
                                "PodFlat SetField ByteLeaf length/bounds violated",
                            );
                            self.write_place(
                                JsPlace::elem(checked_base, checked_off),
                                descriptor.ty,
                                val,
                            )
                        } else {
                            self.write_place(
                                JsPlace::elem(base_expr, jsast::num(offset as f64)),
                                descriptor.ty,
                                val,
                            )
                        }
                    }
                    crate::plan::pod_flat::PodFlatFieldKind::SubBytes { offset, len, .. } => {
                        let val = self.expr_of(v)?;
                        let base_expr = self.expr_of(base)?;
                        if dynamic_witness::enabled() {
                            let super::super::ptr::SlotParts {
                                buf: checked_base,
                                off: checked_off,
                            } = self.pod_flat_guard_buf_expr(
                                base_expr,
                                Some(layout.len),
                                jsast::num(offset as f64),
                                len,
                                "PodFlat SetField SubBytes target length/bounds violated",
                            );
                            let checked_val = self
                                .pod_flat_guard_buf_expr(
                                    val,
                                    Some(len),
                                    jsast::num(0.0),
                                    len,
                                    "PodFlat SetField SubBytes value length violated",
                                )
                                .buf;
                            Ok(self.write_flat_sub_stmts(
                                checked_base,
                                checked_off,
                                len,
                                checked_val,
                            ))
                        } else {
                            Ok(self.write_flat_sub_stmts(
                                base_expr,
                                jsast::num(offset as f64),
                                len,
                                val,
                            ))
                        }
                    }
                };
            }
        }
        if variant.is_none() {
            if let Some((key_lo, key_hi, _)) = self.split_i64_field_keys_for(base_ty, field) {
                let mut stmts = Vec::new();
                let pair = self.split_i64_operand_pair_stmts(&mut stmts, v)?;
                let base_expr = self.expr_of(base)?;
                self.emit_assign_split_i64_field_pair(&mut stmts, base_expr, key_lo, key_hi, pair);
                return Ok(stmts);
            }
        }
        let value = if variant.is_none() && self.is_smi_u32_field(base_ty, field) {
            self.word32_of(v)?.into_expr()
        } else {
            self.expr_of(v)?
        };
        let target = JsPlace::from_expr(value::field_expr(
            self.interns,
            self.expr_of(base)?,
            descriptor.key,
        ));
        let mut stmts = if self.originates_from_raw_deref(base)? {
            raw_slot_field_init_guards(&target)
        } else {
            Vec::new()
        };
        stmts.extend(self.write_place(target, descriptor.ty, value)?);
        Ok(stmts)
    }

    fn originates_from_raw_deref(&self, mut v: ValueId) -> Res<bool> {
        for _ in 0..32 {
            match self.def_of(v).map(|op| &op.kind) {
                Some(OpKind::Deref(ptr)) => {
                    return Ok(value::is_raw(self.table, self.ty_of(*ptr)?));
                }
                Some(OpKind::Field { base, .. } | OpKind::Copy(base) | OpKind::Move(base)) => {
                    v = *base;
                }
                _ => return Ok(false),
            }
        }
        Ok(false)
    }

    pub(super) fn emit_store_through_stmts(
        &mut self,
        pointer: ValueId,
        v: ValueId,
    ) -> Res<Vec<Stmt>> {
        // The store-back idiom an in-place mutation leaves behind
        // (`ssa.rs::set_discriminant`: `Deref` the view, mutate, store it back). Storing
        // a value back where it was just read from is a no-op — for an object pointee
        // the mutation already happened where the object lives, and for a scalar one the
        // value is unchanged — and `__rt.overwrite` implements a whole-aggregate write by
        // clearing the target first, so spelling it would *erase* the object.
        if self.stores_back(pointer, v)
            && (!self.is_soa_ptr(pointer) || !self.value_has_set_field(v))
        {
            return Ok(Vec::new());
        }
        let inline_whole_indirect_borrow = self.is_inline(pointer)
            && matches!(
                self.def_of(pointer),
                Some(Op {
                    kind: OpKind::BorrowView {
                        root: Root::Value(_),
                        path,
                        ..
                    },
                    ..
                }) if path.is_empty()
            );
        let walk = self.pointee_place(pointer)?;
        if let super::super::place::JsPlace::SplitI64Field {
            base,
            key_lo,
            key_hi,
            ..
        } = walk.place
        {
            let mut stmts = Vec::new();
            let pair = self.split_i64_operand_pair_stmts(&mut stmts, v)?;
            self.emit_assign_split_i64_field_pair(&mut stmts, base, key_lo, key_hi, pair);
            return Ok(stmts);
        }
        let value = if walk.is_smi_u32() || self.is_smi_u32_ptr(pointer) {
            self.word32_of(v)?.into_expr()
        } else if let Some(bits) = self.modular_ta_write_bits(pointer) {
            self.expr_for_modular_ta_store(v, bits)?
        } else {
            self.expr_of(v)?
        };
        if inline_whole_indirect_borrow
            && self.table.is_indirect(walk.ty)
            && matches!(
                walk.place,
                JsPlace::Local(_)
                    | JsPlace::Field { .. }
                    | JsPlace::Elem { .. }
                    | JsPlace::Value(_)
            )
        {
            let target = self.read_place(&walk.place);
            return self.overwrite_indirect(walk.ty, target, value);
        }
        let mut stmts = if self.store_through_derefs_raw_pointer(pointer)? {
            raw_slot_field_init_guards(&walk.place)
        } else {
            Vec::new()
        };
        stmts.extend(self.write_place(walk.place, walk.ty, value)?);
        Ok(stmts)
    }

    fn store_through_derefs_raw_pointer(&self, pointer: ValueId) -> Res<bool> {
        if value::is_raw(self.table, self.ty_of(pointer)?) {
            return Ok(true);
        }
        if let Some(Op {
            kind: OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. },
            ..
        }) = self.def_of(pointer)
        {
            if path.iter().any(|step| matches!(step, Proj::Deref)) {
                let mut cur_ty = match root {
                    Root::Value(v) => Some(self.ty_of(*v)?),
                    Root::Cell(c) => Some(self.cell_ty(*c)?),
                };
                for step in path {
                    let Some(ty) = cur_ty else {
                        break;
                    };
                    match step {
                        Proj::Deref => {
                            if value::is_raw(self.table, ty) {
                                return Ok(true);
                            }
                            cur_ty = value::pointee_of(self.table, ty);
                        }
                        Proj::Field { ty, .. } => {
                            cur_ty = Some(*ty);
                        }
                        Proj::Index(_) | Proj::ConstantIndex { .. } => {
                            cur_ty = match value::kind(self.table, ty) {
                                Some(
                                    TypeKind::Array { element, .. } | TypeKind::Slice(element),
                                ) => Some(*element),
                                _ => None,
                            };
                        }
                        Proj::Subslice { .. } | Proj::Downcast { .. } => {}
                    }
                }
            }
        }
        Ok(false)
    }

    /// Whether the one use of an inlined pointer value reads the pointer record more than once.
    ///
    /// A `{ buf, off }` slot is dereferenced as `p.buf[p.off]` and a `{ ptr, meta }` fat pointer
    /// as `p.ptr`/`p.meta`, so a *call* spelled there would run once per field. Such a value is
    /// bound to a temporary at its definition instead. Everything else — an argument, a field read,
    /// an operand of an operator — spells its operand once and keeps the call inline.
    pub(super) fn reads_pointer_twice(&mut self, v: ValueId) -> Res<bool> {
        let v_ty = self.ty_of(v)?;
        let repeatable = matches!(
            self.table.pointer_form(v_ty),
            Some(
                PointerForm::Slot
                    | PointerForm::FatSlice
                    | PointerForm::FatDyn
                    | PointerForm::FatTail
            )
        ) || self.is_fat_str_ptr(v_ty)
            || self.is_soa_ptr(v);
        if !repeatable {
            return Ok(false);
        }
        let env = &self.env;
        let table = self.state.first_use_reads_ptr_twice.get_or_insert_with(|| {
            let n = env.func.values.len();
            let mut seen = IndexVec::from_elem(false, n);
            let mut reads_twice = IndexVec::from_elem(false, n);
            for block in &env.func.blocks {
                for op in block.all_ops() {
                    op.kind.for_each_use(|u| {
                        if let Some(s) = seen.get_mut(u) {
                            if !*s {
                                *s = true;
                                reads_twice[u] = op_reads_pointer_twice(&op.kind, u);
                            }
                        }
                    });
                }
            }
            reads_twice
        });
        Ok(table.get(v).copied().unwrap_or(false))
    }

    /// Whether `v` is the value `Deref` of `pointer` produced, carried by renames and by copies
    /// that alias rather than clone.
    ///
    /// A `Move`, and a `Copy` of a type that does not `needs_clone`, are the same JavaScript
    /// value; a `Copy` that clones is a different object and a store of it is a real write.
    fn stores_back(&self, pointer: ValueId, v: ValueId) -> bool {
        let mut value = v;
        for _ in 0..8 {
            let Some(def) = self.def_of(value) else {
                return false;
            };
            match def.kind {
                OpKind::Deref(source) => return source == pointer,
                OpKind::Move(inner) => value = inner,
                OpKind::Copy(inner) => {
                    let Ok(ty) = self.ty_of(inner) else {
                        return false;
                    };
                    if self.table.needs_clone(ty) {
                        return false;
                    }
                    value = inner;
                }
                _ => return false,
            }
        }
        false
    }

    /// Whether an unboxed indirect cell holds a struct/tuple/array that is both bare-borrowed and
    /// overwritten multiple times, so subsequent stores must overwrite the existing JS object in
    /// place to keep synthetic addresses stable. Must match `ssa/mod.rs::identity_preserved_locals`
    /// (which only clones moves of bare-borrowed locals, never field-only-borrowed locals).
    pub(super) fn cell_preserves_identity(&mut self, cell: CellId, cell_ty: TypeId) -> bool {
        if !cell_type_eligible_for_identity(self.env.table, self.env.plans.pod_flat, cell_ty) {
            return false;
        }
        debug_assert_eq!(self.env.func.cells.get(cell).map(|c| c.ty), Some(cell_ty));
        let env = &self.env;
        let preserved = self.state.cell_preserves_identity.get_or_insert_with(|| {
            let n = env.func.cells.len();
            let eligible: IndexVec<CellId, bool> = env
                .func
                .cells
                .iter()
                .map(|c| cell_type_eligible_for_identity(env.table, env.plans.pod_flat, c.ty))
                .collect();
            let mut stores = IndexVec::from_elem(0u32, n);
            let mut bare_borrowed = IndexVec::from_elem(false, n);
            for block in &env.func.blocks {
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::CellStore { cell: c, .. }
                            if eligible.get(*c).copied().unwrap_or(false) =>
                        {
                            stores[*c] = stores[*c].saturating_add(1);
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
                        } if eligible.get(*c).copied().unwrap_or(false)
                            && !bare_borrowed[*c]
                            && path_stays_on_root(env.table, env.func.cells[*c].ty, path) =>
                        {
                            bare_borrowed[*c] = true;
                        }
                        _ => {}
                    }
                }
            }
            (0..n)
                .map(|i| {
                    let c = CellId(i as u32);
                    stores[c] > 1 && bare_borrowed[c]
                })
                .collect()
        });
        preserved.get(cell).copied().unwrap_or(false)
    }

    fn value_has_set_field(&self, v: ValueId) -> bool {
        let mut target = v;
        for _ in 0..8 {
            if self.func.blocks.iter().any(|b| {
                b.all_ops()
                    .any(|op| matches!(op.kind, OpKind::SetField { base, .. } if base == target))
            }) {
                return true;
            }
            match self.def_of(target).map(|op| &op.kind) {
                Some(OpKind::Move(inner) | OpKind::Copy(inner)) => target = *inner,
                _ => break,
            }
        }
        false
    }

    /// Scalarizes a non-inline `BorrowView`/`RawView` targeting a `HeapPlan::split_i64_fields`
    /// struct field by pinning its parent object expression once in `EmitState::split_i64_views`.
    pub(super) fn try_scalarize_split_i64_view(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        let Some(result) = op.result else {
            return Ok(None);
        };
        if self.is_inline(result) {
            return Ok(None);
        }
        let (OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }) = &op.kind
        else {
            return Ok(None);
        };
        if !crate::analysis::heap::view_final_struct_field(self.func, self.table, root, path)
            .is_some_and(|pair| self.heap().split_i64_fields().contains(&pair))
        {
            return Ok(None);
        }
        let walk = self.walk_place(root, path)?;
        let super::super::place::JsPlace::SplitI64Field {
            base,
            key_lo,
            key_hi,
            signed,
        } = walk.place
        else {
            return Ok(None);
        };
        let mut stmts = Vec::new();
        let base_ref = match base {
            Expr::Ident(ref name) if self.is_formal_param_name(name) => base,
            other => {
                let (bind, tmp) = self.temp(other);
                stmts.push(bind);
                tmp
            }
        };
        self.state.bind_split_i64_view(
            result,
            super::super::SplitI64ViewBinding {
                base: base_ref,
                key_lo,
                key_hi,
                signed,
            },
        );
        Ok(Some(stmts))
    }

    /// The place a pointer value points at: the walked place itself for an inline synthetic view
    /// (`plan.rs`, "Synthetic views": a `BorrowView` consumed by exactly one `Deref`/`StoreThrough`
    /// is spelled as a direct read/write of the place, never as a pointer record), and the `Deref`
    /// of the pointer expression otherwise.
    pub(crate) fn pointee_place(&mut self, pointer: ValueId) -> Res<super::super::place::Walk> {
        if let Some(binding) = self.state.split_i64_view(pointer).cloned() {
            let ty = value::pointee_of(self.table, self.ty_of(pointer)?)
                .ok_or_else(|| decline(OpClass::Place, "split i64 view without pointee"))?;
            return Ok(super::super::place::Walk {
                place: super::super::place::JsPlace::SplitI64Field {
                    base: binding.base,
                    key_lo: binding.key_lo,
                    key_hi: binding.key_hi,
                    signed: binding.signed,
                },
                ty,
                meta: super::super::place::PlaceMeta::Plain,
            });
        }
        if let Some(binding) = self.state.soa_binding(pointer).cloned() {
            let ty = value::pointee_of(self.table, self.ty_of(pointer)?)
                .ok_or_else(|| decline(OpClass::Place, "SoA view without pointee"))?;
            let place = match binding {
                super::super::SoaBinding::BoolElem(r) => super::super::place::JsPlace::SoaBool {
                    buf: r.buf,
                    col: r.col,
                    off: r.off,
                },
                super::super::SoaBinding::SubField(r) => super::super::place::JsPlace::SoaElem {
                    buf: r.buf,
                    off: r.off,
                    elem_ty: r.elem_ty,
                    sub_path: r.sub_path,
                },
                super::super::SoaBinding::Elem(r) => super::super::place::JsPlace::SoaElem {
                    buf: r.buf,
                    off: r.off,
                    elem_ty: ty,
                    sub_path: Vec::new(),
                },
            };
            return Ok(super::super::place::Walk {
                place,
                ty,
                meta: super::super::place::PlaceMeta::Plain,
            });
        }
        if self.is_inline(pointer) {
            let skips_fat_ptr_unwrap = self
                .ty_of(pointer)
                .ok()
                .and_then(|ty| value::pointee_of(self.table, ty))
                .map(|pt| self.table.peeled(pt))
                .is_some_and(|shape| {
                    matches!(
                        value::kind(self.table, shape),
                        Some(TypeKind::Dynamic { .. })
                    ) || self.table.unsized_tail(shape).is_some()
                });
            if !skips_fat_ptr_unwrap {
                if let Some(Op {
                    kind: OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. },
                    ..
                }) = self.def_of(pointer)
                {
                    return self.walk_place(root, path);
                }
            }
        }
        if self.is_direct_ref_copy_cast(pointer) && !self.is_soa_ptr(pointer) {
            let ty = self.ty_of(pointer)?;
            if let Some(pointee) = value::pointee_of(self.table, ty) {
                let expr = self.expr_of(pointer)?;
                return Ok(super::super::place::Walk {
                    place: super::super::place::JsPlace::Deref(expr),
                    ty: pointee,
                    meta: if super::super::place::is_object(self.table, pointee) {
                        super::super::place::PlaceMeta::ObjectValue
                    } else {
                        super::super::place::PlaceMeta::Plain
                    },
                });
            }
        }
        self.walk_place(&Root::Value(pointer), &[mires_jir_ssa::repr::Proj::Deref])
    }

    /// True when `value` is a `PodFlat` `SubBytes` `OpKind::Field` result whose uses are all
    /// read-only (or immediately cloned via `OpKind::Copy`) within a same-block write-free window,
    /// so aliasing its parent buffer directly (or via `.subarray`) cannot observe or cause mutation.
    pub(in super::super) fn is_pod_flat_alias_field(&mut self, value: ValueId) -> bool {
        if self.env.plans.byte_views.raw_byte_derefs()
            || self
                .env
                .plans
                .pod_flat
                .is_none_or(crate::plan::pod_flat::PodFlatPlan::is_empty)
        {
            return false;
        }
        let env = &self.env;
        self.state
            .pod_flat_alias_fields
            .get_or_insert_with(|| {
                compute_pod_flat_alias_fields(
                    env.func,
                    env.table,
                    env.plans.pod_flat.expect("checked non-empty"),
                )
            })
            .contains(&value)
    }

    /// Peels an inline chain of `OpKind::Field` steps across nested `PodFlat` `SubBytes` fields,
    /// returning `(root_base, accumulated_byte_offset, root_layout_len)`.
    pub(super) fn peel_inline_pod_flat_field(
        &self,
        base: ValueId,
        base_len: u64,
    ) -> (ValueId, u64, u64) {
        if self.env.plans.byte_views.raw_byte_derefs() {
            return (base, 0, base_len);
        }
        let mut cur = base;
        let mut total_off = 0u64;
        let mut root_len = base_len;
        for _ in 0..16 {
            if !self.is_inline(cur) {
                break;
            }
            let Some(Op {
                kind:
                    OpKind::Field {
                        base: prev,
                        variant: None,
                        field: prev_field,
                    },
                ..
            }) = self.def_of(cur)
            else {
                break;
            };
            let Ok(prev_ty) = self.ty_of(*prev) else {
                break;
            };
            let Some(desc) = self.table.field(
                prev_ty,
                None,
                mires_object::jir::types::FieldIdx(*prev_field),
            ) else {
                break;
            };
            if matches!(desc.key, FieldKey::Transparent) {
                break;
            }
            let Some(prev_layout) = self.pod_flat_layout(prev_ty) else {
                break;
            };
            let Some(crate::plan::pod_flat::PodFlatFieldKind::SubBytes { offset, .. }) =
                prev_layout.fields.get(*prev_field as usize)
            else {
                break;
            };
            total_off += *offset;
            root_len = prev_layout.len;
            cur = *prev;
        }
        (cur, total_off, root_len)
    }

    /// Resolves an inline `PodFlat` `SubBytes` `OpKind::Field` value `v` to
    /// `(root_base, byte_offset, width, sub_ty)` so `walk_place` can start directly at
    /// `JsPlace::FlatSub` without allocating an intermediate `.subarray`/`.slice`.
    pub(in super::super) fn peel_inline_pod_flat_sub_value(
        &self,
        v: ValueId,
    ) -> Option<(ValueId, u64, u64, TypeId)> {
        if self.env.plans.byte_views.raw_byte_derefs() || !self.is_inline(v) {
            return None;
        }
        let Op {
            kind:
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                },
            ..
        } = self.def_of(v)?
        else {
            return None;
        };
        let base_ty = self.ty_of(*base).ok()?;
        let desc = self
            .table
            .field(base_ty, None, mires_object::jir::types::FieldIdx(*field))?;
        if matches!(desc.key, FieldKey::Transparent) {
            return None;
        }
        let layout = self.pod_flat_layout(base_ty)?;
        let crate::plan::pod_flat::PodFlatFieldKind::SubBytes { offset, len, ty } =
            *layout.fields.get(*field as usize)?
        else {
            return None;
        };
        let (root_base, base_off, _) = self.peel_inline_pod_flat_field(*base, layout.len);
        Some((root_base, base_off + offset, len, ty))
    }
}

fn op_cannot_write_memory(kind: &OpKind) -> bool {
    match kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::CellLoad(_)
        | OpKind::BorrowView { mutable: false, .. }
        | OpKind::RawView { mutable: false, .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::VtableEq { .. }
        | OpKind::Cast { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_) => true,
        OpKind::Drop { glue, .. } => matches!(glue, DropGlue::None),
        OpKind::SetField { .. }
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { mutable: true, .. }
        | OpKind::RawView { mutable: true, .. }
        | OpKind::StoreThrough { .. }
        | OpKind::Call { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_) => false,
    }
}

fn proj_path_uses_value(path: &[Proj], target: ValueId) -> bool {
    path.iter()
        .any(|step| matches!(step, Proj::Index(v) if *v == target))
}

fn compute_pod_flat_alias_fields(
    func: &Func,
    table: &TypeTable,
    pod_flat: &crate::plan::pod_flat::PodFlatPlan,
) -> BTreeSet<ValueId> {
    struct Cand {
        block: u32,
        def_idx: usize,
        parent: Option<ValueId>,
        max_use_idx: usize,
        valid: bool,
    }

    let mut cands: BTreeMap<ValueId, Cand> = BTreeMap::new();
    let mut block_write_prefix: Vec<Vec<u32>> = Vec::with_capacity(func.blocks.len());

    // Pass 1: collect PodFlat SubBytes `OpKind::Field` candidates and per-block write prefix sums.
    for (bb_id, block) in func.blocks.iter_enumerated() {
        let mut prefix = Vec::with_capacity(block.plain_ops.len() + 1);
        prefix.push(0);
        let mut writes = 0u32;
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if !op_cannot_write_memory(&op.kind) {
                writes += 1;
            }
            prefix.push(writes);
            let (
                Some(res),
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                },
            ) = (op.result, &op.kind)
            else {
                continue;
            };
            let (Some(base_ty), Some(res_ty)) = (func.ty(*base), func.ty(res)) else {
                continue;
            };
            if table.is_zst(res_ty) {
                continue;
            }
            let Some(desc) = table.field(base_ty, None, mires_object::jir::types::FieldIdx(*field))
            else {
                continue;
            };
            if matches!(desc.key, FieldKey::Transparent) {
                continue;
            }
            let Some(layout) = pod_flat.get(table, base_ty) else {
                continue;
            };
            if matches!(
                layout.fields.get(*field as usize),
                Some(crate::plan::pod_flat::PodFlatFieldKind::SubBytes { .. })
            ) {
                let parent = cands
                    .get(base)
                    .filter(|p| p.block == bb_id.0)
                    .map(|_| *base);
                cands.insert(
                    res,
                    Cand {
                        block: bb_id.0,
                        def_idx: op_idx,
                        parent,
                        max_use_idx: op_idx,
                        valid: true,
                    },
                );
            }
        }
        block_write_prefix.push(prefix);
    }

    if cands.is_empty() {
        return BTreeSet::new();
    }

    // Pass 2a: register same-block immutable `BorrowView`s rooted directly at a candidate.
    let mut bv_owner: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for (bb_id, block) in func.blocks.iter_enumerated() {
        for op in &block.plain_ops {
            let (
                Some(bv),
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    mutable: false,
                },
            ) = (op.result, &op.kind)
            else {
                continue;
            };
            if cands.get(r).is_some_and(|c| c.block == bb_id.0) && !proj_path_uses_value(path, *r) {
                bv_owner.insert(bv, *r);
            }
        }
    }

    // Pass 2b: validate every use of every candidate and registered `BorrowView` across the CFG.
    for (bb_id, block) in func.blocks.iter_enumerated() {
        block.term.for_each_use(|u| {
            if let Some(c) = cands.get_mut(&u) {
                c.valid = false;
            }
            if let Some(&owner) = bv_owner.get(&u) {
                if let Some(c) = cands.get_mut(&owner) {
                    c.valid = false;
                }
            }
        });
        if let Some(inv) = block.invoke_op() {
            inv.kind.for_each_use(|u| {
                if let Some(c) = cands.get_mut(&u) {
                    c.valid = false;
                }
                if let Some(&owner) = bv_owner.get(&u) {
                    if let Some(c) = cands.get_mut(&owner) {
                        c.valid = false;
                    }
                }
            });
        }
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            let res_is_cand = op.result.is_some_and(|r| cands.contains_key(&r));
            op.kind.for_each_use(|u| {
                if let Some(c) = cands.get_mut(&u) {
                    if c.block != bb_id.0 || op_idx <= c.def_idx {
                        c.valid = false;
                    } else {
                        let allowed = match &op.kind {
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            } => true,
                            OpKind::Copy(src) if *src == u => op.result.is_some_and(|r| {
                                func.values[r].carrier == Carrier::Baseline
                                    && func.ty(u).is_some_and(|t| table.needs_clone(t))
                            }),
                            OpKind::Field {
                                base,
                                variant: None,
                                ..
                            } if *base == u => {
                                res_is_cand
                                    || op.result.is_some_and(|r| {
                                        func.ty(r).is_some_and(|t| {
                                            table.is_zst(t) || !table.is_indirect(t)
                                        })
                                    })
                            }
                            OpKind::BorrowView {
                                root: Root::Value(r),
                                mutable: false,
                                ..
                            } if *r == u => {
                                op.result.is_some_and(|bv| bv_owner.get(&bv) == Some(&u))
                            }
                            _ => false,
                        };
                        if !allowed {
                            c.valid = false;
                        } else if op_idx > c.max_use_idx {
                            c.max_use_idx = op_idx;
                        }
                    }
                }
                if let Some(&owner) = bv_owner.get(&u) {
                    if let Some(c) = cands.get_mut(&owner) {
                        if c.block != bb_id.0 || op_idx <= c.def_idx {
                            c.valid = false;
                        } else {
                            let allowed = match &op.kind {
                                OpKind::Deref(p) if *p == u => op.result.is_some_and(|r| {
                                    func.ty(r)
                                        .is_some_and(|t| table.is_zst(t) || !table.is_indirect(t))
                                }),
                                OpKind::Drop {
                                    glue: DropGlue::None,
                                    ..
                                } => true,
                                _ => false,
                            };
                            if !allowed {
                                c.valid = false;
                            } else if op_idx > c.max_use_idx {
                                c.max_use_idx = op_idx;
                            }
                        }
                    }
                }
            });
        }
    }

    // Pass 3: check write-free windows and propagate child status / span upward to parent chains.
    let mut order: Vec<(u32, usize, ValueId)> = cands
        .iter()
        .map(|(&v, c)| (c.block, c.def_idx, v))
        .collect();
    order.sort_unstable_by_key(|a| std::cmp::Reverse((a.0, a.1)));

    for (_, _, v) in order {
        let (block, def_idx, max_use_idx, parent, mut valid) = {
            let c = &cands[&v];
            (c.block, c.def_idx, c.max_use_idx, c.parent, c.valid)
        };
        if valid {
            let prefix = &block_write_prefix[block as usize];
            if prefix[max_use_idx + 1] != prefix[def_idx + 1] {
                valid = false;
            }
        }
        if let Some(c) = cands.get_mut(&v) {
            c.valid = valid;
        }
        if let Some(p) = parent {
            if let Some(pc) = cands.get_mut(&p) {
                if !valid {
                    pc.valid = false;
                } else if max_use_idx > pc.max_use_idx {
                    pc.max_use_idx = max_use_idx;
                }
            }
        }
    }

    cands
        .into_iter()
        .filter_map(|(v, c)| c.valid.then_some(v))
        .collect()
}

/// Guards field-by-field initialization through a raw pointer into an uninitialized heap/stack slot
/// (e.g. `Arc::new_uninit_in(CustomAlloc)` where an oversized allocation leaves `p.$b[p.$o]`
/// `undefined` until the first `(&raw mut (*p).field).write(...)`).
pub(in crate::lower::js) fn raw_slot_parent_init_guards(parent: &Expr) -> Vec<Stmt> {
    let mut cur: &Expr = parent;
    let mut nested_keys: Vec<String> = Vec::new();
    while let Expr::Member(inner, key) = cur {
        nested_keys.push(key.clone());
        cur = inner.as_ref();
    }
    let Expr::Index(buf, off) = cur else {
        return Vec::new();
    };
    let (Expr::Member(p1, b_key), Expr::Member(p2, o_key)) = (buf.as_ref(), off.as_ref()) else {
        return Vec::new();
    };
    if b_key != ptr::BUF || o_key != ptr::OFF || !matches!(p1.as_ref(), Expr::Ident(_)) || p1 != p2
    {
        return Vec::new();
    }

    let mut stmts = Vec::with_capacity(1 + nested_keys.len());
    let slot_expr = cur.clone();
    stmts.push(jsast::if_(
        jsast::binary(BinOp::StrictEq, slot_expr.clone(), jsast::undefined()),
        vec![jsast::expr_stmt(shim_call(
            ShimHelper::Put,
            vec![
                buf.as_ref().clone(),
                off.as_ref().clone(),
                jsast::object(Vec::new()),
            ],
        ))],
    ));

    let mut parent = slot_expr;
    for key in nested_keys.into_iter().rev() {
        parent = jsast::member(parent, key);
        if let Ok(target) = jsast::AssignTarget::try_from_expr(parent.clone()) {
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, parent.clone(), jsast::undefined()),
                vec![jsast::assign_stmt(target, jsast::object(Vec::new()))],
            ));
        }
    }
    stmts
}

pub(in crate::lower::js) fn raw_slot_field_init_guards_expr(expr: &Expr) -> Vec<Stmt> {
    match expr {
        Expr::Member(parent, _) => raw_slot_parent_init_guards(parent.as_ref()),
        _ => Vec::new(),
    }
}

fn raw_slot_field_init_guards(place: &JsPlace) -> Vec<Stmt> {
    let parent: &Expr = match place {
        JsPlace::Field { base, .. } => base,
        JsPlace::Deref(Expr::Member(parent, _)) => parent.as_ref(),
        JsPlace::Slot { pointer, .. } => {
            let tail = match pointer {
                Expr::Seq(items) => items.last().unwrap_or(pointer),
                other => other,
            };
            let Expr::Object(entries) = tail else {
                return Vec::new();
            };
            let mut buf = None;
            let mut is_named_field = false;
            for (k, v) in entries {
                if k == ptr::BUF {
                    buf = Some(v);
                } else if k == ptr::OFF && matches!(v, Expr::Str(_)) {
                    is_named_field = true;
                }
            }
            match (buf, is_named_field) {
                (Some(b), true) => b,
                _ => return Vec::new(),
            }
        }
        _ => return Vec::new(),
    };
    raw_slot_parent_init_guards(parent)
}
