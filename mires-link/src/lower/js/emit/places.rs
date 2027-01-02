//! Place, field, SoA projection, union punning, deref, slice-view, pointer-to-int,
//! physical lane, `SetField`, and `StoreThrough` lowering helpers.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::decline::OpClass;
use crate::opt::dynamic_witness;
use mires_jir_ssa::repr::{
    Carrier, CellId, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId,
};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{BinaryOp, CastKind, DropGlue, TypeId};
use mires_object::jir::types::{
    AdtKind, EnumRepr, FieldIdx, FieldKey, IntRepr, PointerForm, TypeKind, TypeTable, VariantIdx,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::call::Lowered;
use super::super::place::JsPlace;
use super::super::value;
use super::super::{decline, shim_call, JsCx, Res};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SoaZeroNicheAccess {
    /// Path ends at a `SoaScalar::ZeroNicheU32` (`Option<NonZeroU32>`) column itself.
    WholeOption,
    /// Path descends past `Downcast(some_variant)` + transparent payload field(s) to the
    /// unwrapped `NonZeroU32`/`u32` payload stored in the `Int32Array` column.
    UnwrappedPayload,
}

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

/// Exact single-field projection `(downcast, field)`, mirroring `ssa/mod.rs::single_field`.
fn single_field_proj(path: &[Proj]) -> Option<(Option<u32>, u32)> {
    match path {
        [Proj::Field { field, .. }] => Some((None, *field)),
        [Proj::Downcast { variant }, Proj::Field { field, .. }] => Some((Some(*variant), *field)),
        _ => None,
    }
}

/// Leading non-`Deref` field projection `(downcast, field)`, mirroring `ssa/mod.rs::leading_field`.
fn leading_field_proj(path: &[Proj]) -> Option<(Option<u32>, u32)> {
    match path {
        [Proj::Field { field, .. }, ..] => Some((None, *field)),
        [Proj::Downcast { variant }, Proj::Field { field, .. }, ..] => {
            Some((Some(*variant), *field))
        }
        _ => None,
    }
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

/// Extracts `(buf, off)` from a plain two-property `{ $b, $o }` or slice three-property
/// `{ $b, $o, $l }` object literal (with a side-effect-free `$l`), preserving exact `$b`-then-`$o`
/// evaluation order and failing closed on any metadata-bearing slot (`$w`, `$s`, `$pr`, `$f`,
/// `$bo`, `$ps`, `$es`).
fn extract_plain_slot_literal_lanes(expr: &Expr) -> Option<(Expr, Expr)> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    match entries.as_slice() {
        [(k0, b), (k1, o)] if k0 == ptr::BUF && k1 == ptr::OFF => Some((b.clone(), o.clone())),
        [(k0, b), (k1, o), (k2, l)]
            if k0 == ptr::BUF && k1 == ptr::OFF && k2 == ptr::LEN && jsast::is_droppable(l) =>
        {
            Some((b.clone(), o.clone()))
        }
        _ => None,
    }
}

fn cell_type_eligible_for_identity(
    table: &mires_object::jir::types::TypeTable,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    cell_ty: TypeId,
) -> bool {
    if super::super::byte_layout_union::byte_layout_union_size_table(table, cell_ty).is_some() {
        return true;
    }
    table.is_indirect(cell_ty)
        && table.needs_clone(cell_ty)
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
        if let Some(val) = info.folded_const() {
            return Ok(jsast::boolean(val));
        }
        let negated = info.is_negated();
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
        let result = if negated { jsast::not(check) } else { check };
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
            OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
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
                prelude.extend(self.assign_physical_slice(result, value, false)?);
                return Ok(Some(prelude));
            }
            let (value, may_be_undef) = match &op.kind {
                // A fat slice is a Copy value. Cloning its temporary JavaScript record would
                // reintroduce precisely the allocation the lanes remove.
                OpKind::Copy(source) | OpKind::Move(source) => (
                    self.expr_of(*source)?,
                    self.ssa_value_may_be_undef_dummy(*source),
                ),
                _ => (self.op_expr(op, result)?, self.op_may_be_undef_dummy(op)),
            };
            self.record_allocation_origin(result, &value);
            return self
                .assign_physical_slice(result, value, may_be_undef)
                .map(Some);
        }
        if let Some(bv) = self.byte_view(result) {
            let off = match &op.kind {
                OpKind::Copy(source) | OpKind::Move(source) => self.byte_view_off_expr(*source)?,
                _ => self.op_expr(op, result)?,
            };
            let value = mires_jsast::ptr::slot(self.byte_view_base_expr(bv, result)?, off);
            self.record_allocation_origin(result, &value);
            return self.assign_physical_slot(result, value, false).map(Some);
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
            prelude.extend(self.assign_physical_slot(result, value, false)?);
            return Ok(Some(prelude));
        }
        if let OpKind::Binary {
            op: BinaryOp::Offset,
            l,
            r,
            ty,
        } = &op.kind
        {
            if let Some(stmts) = self.try_emit_physical_slot_offset(result, *l, *r, *ty)? {
                return Ok(Some(stmts));
            }
        }
        let (value, may_be_undef) = match &op.kind {
            OpKind::Copy(source) | OpKind::Move(source)
                if self.is_plain_physical_slot_local(*source) =>
            {
                (self.expr_of(*source)?, false)
            }
            OpKind::Copy(source) | OpKind::Move(source) => (
                self.expr_of(*source)?,
                self.ssa_value_may_be_undef_dummy(*source),
            ),
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PtrToPtr,
                v: source,
                ..
            } if self.is_plain_physical_slot_local(*source) => (self.op_expr(op, result)?, false),
            _ => (self.op_expr(op, result)?, self.op_may_be_undef_dummy(op)),
        };
        self.record_allocation_origin(result, &value);
        self.assign_physical_slot(result, value, may_be_undef)
            .map(Some)
    }

    /// Emits `OpKind::Binary { op: BinaryOp::Offset, l, r, ty }` directly onto a physical slot's
    /// `($buf, $off)` scalar lanes without constructing an intermediate `{ $b, $o }` object or
    /// `r === 0 ? base : { ... }` guard. Fails closed (`Ok(None)`) for World-2, window, scaled,
    /// zero-sized, BigInt-offset, byte-view, or potentially-`undefined` base pointers.
    fn try_emit_physical_slot_offset(
        &mut self,
        result: ValueId,
        l: ValueId,
        r: ValueId,
        ty: TypeId,
    ) -> Res<Option<Vec<Stmt>>> {
        let Some(name) = self.name_of(result).map(str::to_owned) else {
            return Ok(None);
        };
        if self.byte_view(l).is_some() {
            return Ok(None);
        }
        let pointee = value::pointee_of(self.table, ty).unwrap_or(ty);
        let size = value::size_of(self.table, pointee);
        if size == Some(0) {
            return Ok(None);
        }
        let ptr_summary = self.ptr_summary_of_val(Some(l));
        if ptr_summary.world.is_world2_linear() || ptr_summary.world.needs_w2_guard() {
            return Ok(None);
        }
        if self.flat_array_shape(pointee).is_some()
            || self.byte_layout_union_size(pointee).is_some()
        {
            return Ok(None);
        }
        if size == Some(1) && !self.plans.byte_views.elide_scale_scalar() {
            return Ok(None);
        }
        if self.table.int_repr(self.ty_of(r)?) != IntRepr::Number {
            return Ok(None);
        }
        if !self.plan.physical_slots.contains(&l) && self.ssa_value_may_be_undef_dummy(l) {
            return Ok(None);
        }

        let l_expr = self.expr_of(l)?;
        let r_expr = self.expr_of(r)?;
        let mut out = Vec::with_capacity(4);
        let (prefix, tail) = super::super::ptr::peel_seq(l_expr);
        for step in prefix {
            out.push(jsast::expr_stmt(step));
        }
        let (buf_expr, base_off) = if let Some((b, o)) = extract_plain_slot_literal_lanes(&tail) {
            (b, o)
        } else {
            let (setup, dup) = self.reread(tail, &[ptr::BUF, ptr::OFF]);
            if let Some(setup) = setup {
                out.push(jsast::expr_stmt(setup));
            }
            (ptr::slot_buf(dup.clone()), ptr::slot_off(dup))
        };
        let off_expr = if matches!(r_expr, Expr::Num(n) if n == 0.0) {
            base_off
        } else if matches!(base_off, Expr::Num(n) if n == 0.0) {
            r_expr
        } else {
            jsast::binary(BinOp::Add, base_off, r_expr)
        };
        out.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(format!("{name}$buf")),
            buf_expr,
        ));
        out.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(format!("{name}$off")),
            off_expr,
        ));
        Ok(Some(out))
    }

    /// Whether an SSA value may hold an inactive PEA `ConstTree::Unit` (`undefined`) dummy
    /// reference at runtime (for example, a canonical `Option<&[T]>` payload `BlockParam` or a
    /// field projected out of an inactive `ConstTree::Aggregate`).
    pub(super) fn ssa_value_may_be_undef_dummy(&self, mut value: ValueId) -> bool {
        for _ in 0..6 {
            if self.plan.physical_slices.contains(&value)
                || self.plan.physical_slots.contains(&value)
            {
                return false;
            }
            let Some(op) = self.def_of(value) else {
                // Entry parameters are valid Rust references; non-entry `BlockParam`s may carry
                // inactive `ConstTree::Unit` dummy values on dead-payload edges.
                return !self.func.blocks[RBlockId(0)].params.contains(&value);
            };
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) | OpKind::Cast { v: src, .. } => {
                    value = *src;
                }
                _ => return self.op_may_be_undef_dummy(op),
            }
        }
        true
    }

    fn op_may_be_undef_dummy(&self, op: &Op) -> bool {
        match &op.kind {
            OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Call { .. }
            | OpKind::Host { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_) => false,
            OpKind::Intrinsic { name, .. }
                if self.interns.str(*name) == Some("slice_get_unchecked") =>
            {
                false
            }
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast { v: src, .. }
            | OpKind::Binary {
                op: BinaryOp::Offset,
                l: src,
                ..
            } => self.ssa_value_may_be_undef_dummy(*src),
            _ => true,
        }
    }

    /// Assigns the `buf`/`off`/`len` locals that physically carry one logical fat slice.
    pub(super) fn assign_physical_slice(
        &mut self,
        result: ValueId,
        value: Expr,
        may_be_undef: bool,
    ) -> Res<Vec<Stmt>> {
        let Some(name) = self.name_of(result) else {
            return Err(decline(
                OpClass::Rvalue,
                format!("physical slice {} has no name", result.0),
            ));
        };
        let undef_stmts = || {
            let mut out = Vec::with_capacity(3);
            for suffix in ["$buf", "$off", "$len"] {
                let mut lane_name = String::with_capacity(name.len() + suffix.len());
                lane_name.push_str(name);
                lane_name.push_str(suffix);
                out.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(lane_name),
                    jsast::undefined(),
                ));
            }
            out
        };
        if matches!(value, Expr::Undefined) {
            return Ok(undef_stmts());
        }
        let mut out = Vec::with_capacity(4);
        let value = if may_be_undef {
            self.bind_ident_or_temp(value, &mut out)
        } else {
            let (setup, value) = self.reread(value, &[ptr::BUF, ptr::OFF, ptr::LEN]);
            if let Some(setup) = setup {
                out.push(jsast::expr_stmt(setup));
            }
            value
        };
        let mut assign_lanes = Vec::with_capacity(3);
        for (suffix, lane) in [
            ("$buf", ptr::slot_buf(value.clone())),
            ("$off", ptr::slot_off(value.clone())),
            ("$len", ptr::slot_len(value.clone())),
        ] {
            let mut lane_name = String::with_capacity(name.len() + suffix.len());
            lane_name.push_str(name);
            lane_name.push_str(suffix);
            assign_lanes.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(lane_name),
                lane,
            ));
        }
        if may_be_undef {
            let is_nullish = jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictEq, value.clone(), jsast::undefined()),
                jsast::binary(BinOp::StrictEq, value, jsast::null()),
            );
            out.push(jsast::if_else(is_nullish, undef_stmts(), assign_lanes));
        } else {
            out.extend(assign_lanes);
        }
        Ok(out)
    }

    /// Assigns the `buf`/`off` locals that physically carry one logical thin pointer.
    pub(super) fn assign_physical_slot(
        &mut self,
        result: ValueId,
        mut value: Expr,
        may_be_undef: bool,
    ) -> Res<Vec<Stmt>> {
        let Some(name) = self.name_of(result).map(str::to_owned) else {
            return Err(decline(
                OpClass::Rvalue,
                format!("physical slot {} has no name", result.0),
            ));
        };
        let undef_stmts = || {
            let mut out = Vec::with_capacity(2);
            for suffix in ["$buf", "$off"] {
                let mut lane_name = String::with_capacity(name.len() + suffix.len());
                lane_name.push_str(&name);
                lane_name.push_str(suffix);
                out.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(lane_name),
                    jsast::undefined(),
                ));
            }
            out
        };
        if matches!(value, Expr::Undefined) {
            return Ok(undef_stmts());
        }
        // Destructure plain `{ $b, $o }` / `{ $b, $o, $l }` object literals directly onto the two
        // scalar lanes so non-droppable sub-expressions like `v.buf` never spill into a temporary
        // `{ $b, $o }` object just to be unpacked again. An object literal is never `undefined` or
        // `null`, so this destructuring is sound even when `may_be_undef` is conservatively `true`.
        {
            let (prefix, tail) = super::super::ptr::peel_seq(value);
            if let Some((buf_expr, off_expr)) = extract_plain_slot_literal_lanes(&tail) {
                let mut out = Vec::with_capacity(prefix.len() + 3);
                for step in prefix {
                    out.push(jsast::expr_stmt(step));
                }
                let buf_name = format!("{name}$buf");
                let off_name = format!("{name}$off");
                if super::super::ast_util::expr_mentions_ident(&off_expr, &buf_name)
                    && !matches!(&buf_expr, Expr::Ident(id) if id == &buf_name)
                {
                    let (bind, tmp) = self.temp(buf_expr);
                    out.push(bind);
                    out.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(off_name),
                        off_expr,
                    ));
                    out.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(buf_name),
                        tmp,
                    ));
                } else {
                    out.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(buf_name),
                        buf_expr,
                    ));
                    out.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(off_name),
                        off_expr,
                    ));
                }
                return Ok(out);
            }
            value = super::super::ptr::sequenced_vec(prefix, tail);
        }
        let mut out = Vec::with_capacity(3);
        let value = if may_be_undef {
            self.bind_ident_or_temp(value, &mut out)
        } else {
            let (setup, value) = self.reread(value, &[ptr::BUF, ptr::OFF]);
            if let Some(setup) = setup {
                out.push(jsast::expr_stmt(setup));
            }
            value
        };
        let mut assign_lanes = Vec::with_capacity(2);
        for (suffix, lane) in [
            ("$buf", ptr::slot_buf(value.clone())),
            ("$off", ptr::slot_off(value.clone())),
        ] {
            let mut lane_name = String::with_capacity(name.len() + suffix.len());
            lane_name.push_str(&name);
            lane_name.push_str(suffix);
            assign_lanes.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(lane_name),
                lane,
            ));
        }
        if may_be_undef {
            let is_nullish = jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictEq, value.clone(), jsast::undefined()),
                jsast::binary(BinOp::StrictEq, value, jsast::null()),
            );
            out.push(jsast::if_else(is_nullish, undef_stmts(), assign_lanes));
        } else {
            out.extend(assign_lanes);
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
        if variant.is_none() && self.state.has_special_values() {
            if let Some((pair, ovf)) = self.state.i64_overflow(base) {
                return match field {
                    0 => {
                        let signed = super::super::i64_pair::i64_signedness(table, result_ty)
                            .unwrap_or(false);
                        Ok(pair.clone().into_bigint(signed).into_expr())
                    }
                    1 => Ok(ovf.clone()),
                    _ => Err(decline(
                        OpClass::Place,
                        format!("field {field} of an i64 overflow pair"),
                    )),
                };
            }
            if let Some((limbs, ovf)) = self.state.i128_overflow(base) {
                return match field {
                    0 => {
                        let signed = super::super::i128_limbs::i128_signedness(table, result_ty)
                            .unwrap_or(false);
                        Ok(limbs.clone().into_bigint(signed).into_expr())
                    }
                    1 => Ok(ovf.clone()),
                    _ => Err(decline(
                        OpClass::Place,
                        format!("field {field} of an i128 overflow pair"),
                    )),
                };
            }
        }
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
                Some(super::super::SpecialValueRepr::VirtualTagged(vt)) => {
                    if table.is_zst(result_ty) {
                        return Ok(jsast::undefined());
                    }
                    let shape = vt.shape.clone();
                    let resolved = self.resolve_virtual_tagged(base);
                    let super::super::VirtualTaggedRep::Slot { lane_vars } =
                        self.virtual_tagged(resolved).expect("checked").rep
                    else {
                        return Err(decline(
                            OpClass::Place,
                            "virtual tagged field read has no backing slot",
                        ));
                    };
                    let vi = variant.unwrap_or(0);
                    let payload_slots: Vec<Expr> =
                        lane_vars[1..].iter().cloned().map(jsast::id).collect();
                    let Some(expr) = value::tagged_field_from_slots(
                        self.table,
                        self.interns,
                        &shape,
                        vi,
                        field,
                        &payload_slots,
                    ) else {
                        return Err(decline(
                            OpClass::Place,
                            format!("field {field} on variant {vi} of virtual tagged result"),
                        ));
                    };
                    return Ok(expr);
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
                        | mires_object::jir::types::SpecializedEnumRepr::ZeroNicheU32 { .. }
                        | mires_object::jir::types::SpecializedEnumRepr::ErrBox { .. }
                        | mires_object::jir::types::SpecializedEnumRepr::TypeofUnion(_)
                        | mires_object::jir::types::SpecializedEnumRepr::TaggedInt(_)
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
                                } else if col.scalar.is_zero_niche_u32() {
                                    super::super::soa::decode_zero_niche_u32(raw)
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
            if !matches!(descriptor.key, FieldKey::Transparent)
                && self.byte_layout_union_size(base_ty).is_some()
            {
                if self.is_inline(base) {
                    if let Some(Op {
                        kind:
                            OpKind::Aggregate {
                                active_field: Some(active),
                                fields,
                                ..
                            },
                        ..
                    }) = self.def_of(base)
                    {
                        if *active == field && self.is_union_chain_strictly_readonly(&[base]) {
                            if let Some(&val) = fields.first() {
                                return self.expr_of(val);
                            }
                        }
                    }
                }
                let base_expr = self.expr_of(base)?;
                return Ok(self.read_byte_layout_sub(
                    base_expr,
                    jsast::num(descriptor.offset as f64),
                    result_ty,
                ));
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
        if variant.is_none() && !matches!(descriptor.key, FieldKey::Transparent) {
            if let Some(flat_expr) = self.try_emit_flat_fields_field_op(base, field, result_ty)? {
                return Ok(flat_expr);
            }
        }
        if variant.is_none() {
            if let Some((key_lo, key_hi, signed)) = self.split_i64_field_keys_for(base_ty, field) {
                let base_expr = self.expr_of(base)?;
                return Ok(self.read_split_i64_field(base_expr, &key_lo, &key_hi, signed));
            }
        }
        if let Some(v) = variant {
            if let Some(EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::TaggedInt(ti),
            )) = table.enum_repr(table.peeled(base_ty))
            {
                let vi = mires_object::jir::types::VariantIdx(v);
                if ti.variant(vi).and_then(|tv| tv.field_idx())
                    == Some(mires_object::jir::types::FieldIdx(field))
                {
                    let base_expr = self.expr_of(base)?;
                    return Ok(value::tagged_int_decode_payload(ti, vi, base_expr));
                }
            }
        }
        let base_expr = self.expr_of(base)?;
        let is_bare_vec_len = variant.is_none()
            && self.is_bare_arr_vec(base_ty)
            && matches!(
                descriptor.key,
                mires_object::jir::types::FieldKey::Name(id)
                    if self.interns.str(id) == Some("len")
            );
        let expr = if is_bare_vec_len {
            jsast::member(base_expr, "length")
        } else {
            value::field_expr(self.interns, base_expr, descriptor.key)
        };
        if variant.is_none() && self.is_smi_u32_field(base_ty, field) && !self.uses_i32_wrap(result)
        {
            Ok(jsast::u32_wrap(expr))
        } else {
            Ok(expr)
        }
    }

    /// Reads a field from a committed `FlatFieldsPlan` `FlattenedStruct` (or peels an inline chain
    /// of `OpKind::Field` / `OpKind::Move` / `FlatFieldsSub` `OpKind::Deref` directly to the leaf
    /// JS property so chained reads like `node.bbox.min_x` allocate zero temporary sub-objects).
    fn try_emit_flat_fields_field_op(
        &mut self,
        base: ValueId,
        field: u32,
        result_ty: TypeId,
    ) -> Res<Option<Expr>> {
        let Some(ff) = self.flat_fields_plan() else {
            return Ok(None);
        };
        if ff.is_empty() {
            return Ok(None);
        }
        let table = self.table;
        let result_is_indirect = table.is_indirect(result_ty);
        let mut fields_rev = vec![field];
        let mut cur = base;
        let mut deref_sub_ptr: Option<ValueId> = None;
        let mut outermost_flat: Option<(ValueId, usize)> = None;

        for _ in 0..8 {
            let cur_ty = self.ty_of(cur)?;
            let next_field = *fields_rev.last().expect("non-empty fields_rev");
            if let Some(layout) = ff.struct_layout(table, cur_ty) {
                if let Some(
                    crate::plan::flat_fields::FlatStructField::FlatArray { .. }
                    | crate::plan::flat_fields::FlatStructField::FlatStruct { .. }
                    | crate::plan::flat_fields::FlatStructField::UnboxedString { .. }
                    | crate::plan::flat_fields::FlatStructField::Zst,
                ) = layout.field(next_field)
                {
                    if !table
                        .field(cur_ty, None, FieldIdx(next_field))
                        .is_some_and(|f| f.key == FieldKey::Transparent)
                    {
                        outermost_flat = Some((cur, fields_rev.len()));
                    }
                }
            }
            if !self.is_inline(cur) {
                break;
            }
            let Some(def) = self.def_of(cur) else {
                break;
            };
            match &def.kind {
                OpKind::Move(prev) => cur = *prev,
                OpKind::Copy(prev) if !result_is_indirect => cur = *prev,
                OpKind::Field {
                    base: prev,
                    variant: None,
                    field: prev_field,
                } => {
                    fields_rev.push(*prev_field);
                    cur = *prev;
                }
                OpKind::Deref(ptr) => {
                    if self.resolve_flat_fields_sub_ref(*ptr).is_some() {
                        deref_sub_ptr = Some(*ptr);
                    }
                    break;
                }
                _ => break,
            }
        }

        if let Some(ptr) = deref_sub_ptr {
            let Some((mut prefix, mut cur_ty)) = self.resolve_flat_fields_sub_ref(ptr) else {
                return Ok(None);
            };
            let steps: Vec<u32> = fields_rev.into_iter().rev().collect();
            let mut leaf_key: Option<(String, usize)> = None;
            let mut hit_zst = false;
            for (idx, f) in steps.iter().copied().enumerate() {
                let Some(desc) = table.field(cur_ty, None, FieldIdx(f)) else {
                    return Ok(None);
                };
                if matches!(desc.key, FieldKey::Transparent) && !table.is_zst(desc.ty) {
                    cur_ty = desc.ty;
                    continue;
                }
                match crate::plan::flat_fields::resolve_flat_sub_field_key(
                    table,
                    self.interns,
                    Some(ff),
                    cur_ty,
                    f,
                ) {
                    Some(crate::plan::flat_fields::FlatSubFieldStep::Zst) => {
                        hit_zst = true;
                        break;
                    }
                    Some(crate::plan::flat_fields::FlatSubFieldStep::NestedSub(sub)) => {
                        prefix =
                            crate::plan::flat_fields::FlatFieldsPlan::sub_field_key(&prefix, &sub);
                        cur_ty = desc.ty;
                    }
                    Some(crate::plan::flat_fields::FlatSubFieldStep::Leaf(key)) => {
                        let full =
                            crate::plan::flat_fields::FlatFieldsPlan::sub_field_key(&prefix, &key);
                        cur_ty = desc.ty;
                        leaf_key = Some((full, idx + 1));
                        break;
                    }
                    None => return Ok(None),
                }
            }
            let walk = self.pointee_place(ptr)?;
            let JsPlace::FlatFieldsSub {
                base: root_expr, ..
            } = walk.place
            else {
                return Ok(None);
            };
            if hit_zst {
                return Ok(Some(if jsast::is_droppable(&root_expr) {
                    jsast::undefined()
                } else {
                    super::super::ptr::sequenced(Some(root_expr), jsast::undefined())
                }));
            }
            return self
                .finish_flat_fields_field_expr(root_expr, prefix, cur_ty, leaf_key, &steps, ff);
        }

        let Some((root_val, depth)) = outermost_flat else {
            return Ok(None);
        };
        let steps: Vec<u32> = fields_rev[..depth].iter().copied().rev().collect();
        let root_ty = self.ty_of(root_val)?;
        let first_f = steps[0];
        let Some(first_desc) = table.field(root_ty, None, FieldIdx(first_f)) else {
            return Ok(None);
        };
        let mut prefix = match ff
            .struct_layout(table, root_ty)
            .and_then(|l| l.field(first_f))
        {
            Some(crate::plan::flat_fields::FlatStructField::Zst) => {
                let root_expr = self.expr_of(root_val)?;
                return Ok(Some(if jsast::is_droppable(&root_expr) {
                    jsast::undefined()
                } else {
                    super::super::ptr::sequenced(Some(root_expr), jsast::undefined())
                }));
            }
            Some(crate::plan::flat_fields::FlatStructField::UnboxedString { key, .. }) => {
                let key = key.clone();
                let root_expr = self.expr_of(root_val)?;
                let mut expr = jsast::object_of(vec![("s", jsast::member(root_expr, key))]);
                let mut cur_ty = first_desc.ty;
                for &f in &steps[1..] {
                    let Some(desc) = self.table.field(cur_ty, None, FieldIdx(f)) else {
                        return Ok(None);
                    };
                    if self.table.is_zst(desc.ty) {
                        return Ok(Some(if jsast::is_droppable(&expr) {
                            jsast::undefined()
                        } else {
                            super::super::ptr::sequenced(Some(expr), jsast::undefined())
                        }));
                    }
                    expr = value::field_expr(self.interns, expr, desc.key);
                    cur_ty = desc.ty;
                }
                return Ok(Some(expr));
            }
            Some(
                crate::plan::flat_fields::FlatStructField::FlatArray { prefix, .. }
                | crate::plan::flat_fields::FlatStructField::FlatStruct { prefix, .. },
            ) => prefix.clone(),
            _ => return Ok(None),
        };
        let mut cur_ty = first_desc.ty;
        let mut leaf_key: Option<(String, usize)> = None;
        let mut hit_zst = false;
        for (idx, f) in steps.iter().copied().enumerate().skip(1) {
            let Some(desc) = table.field(cur_ty, None, FieldIdx(f)) else {
                return Ok(None);
            };
            if matches!(desc.key, FieldKey::Transparent) && !table.is_zst(desc.ty) {
                cur_ty = desc.ty;
                continue;
            }
            match crate::plan::flat_fields::resolve_flat_sub_field_key(
                table,
                self.interns,
                Some(ff),
                cur_ty,
                f,
            ) {
                Some(crate::plan::flat_fields::FlatSubFieldStep::Zst) => {
                    hit_zst = true;
                    break;
                }
                Some(crate::plan::flat_fields::FlatSubFieldStep::NestedSub(sub)) => {
                    prefix = crate::plan::flat_fields::FlatFieldsPlan::sub_field_key(&prefix, &sub);
                    cur_ty = desc.ty;
                }
                Some(crate::plan::flat_fields::FlatSubFieldStep::Leaf(key)) => {
                    let full =
                        crate::plan::flat_fields::FlatFieldsPlan::sub_field_key(&prefix, &key);
                    cur_ty = desc.ty;
                    leaf_key = Some((full, idx + 1));
                    break;
                }
                None => return Ok(None),
            }
        }
        let root_expr = self.expr_of(root_val)?;
        if hit_zst {
            return Ok(Some(if jsast::is_droppable(&root_expr) {
                jsast::undefined()
            } else {
                super::super::ptr::sequenced(Some(root_expr), jsast::undefined())
            }));
        }
        self.finish_flat_fields_field_expr(root_expr, prefix, cur_ty, leaf_key, &steps, ff)
    }

    fn finish_flat_fields_field_expr(
        &mut self,
        root_expr: Expr,
        prefix: String,
        mut cur_ty: TypeId,
        leaf_key: Option<(String, usize)>,
        steps: &[u32],
        ff: &crate::plan::flat_fields::FlatFieldsPlan,
    ) -> Res<Option<Expr>> {
        let Some((full_key, mut idx)) = leaf_key else {
            return Ok(Some(self.read_flat_fields_sub(
                root_expr,
                &prefix,
                cur_ty,
                Some(ff),
            )));
        };
        let mut expr = jsast::member(root_expr, full_key);
        while idx < steps.len() {
            let f = steps[idx];
            let Some(desc) = self.table.field(cur_ty, None, FieldIdx(f)) else {
                return Ok(None);
            };
            if self.table.is_zst(desc.ty) {
                return Ok(Some(if jsast::is_droppable(&expr) {
                    jsast::undefined()
                } else {
                    super::super::ptr::sequenced(Some(expr), jsast::undefined())
                }));
            }
            if !matches!(desc.key, FieldKey::Transparent) {
                if let Some(flat_field) = ff
                    .struct_layout(self.table, cur_ty)
                    .and_then(|l| l.field(f))
                {
                    match flat_field {
                        crate::plan::flat_fields::FlatStructField::Zst => {
                            return Ok(Some(if jsast::is_droppable(&expr) {
                                jsast::undefined()
                            } else {
                                super::super::ptr::sequenced(Some(expr), jsast::undefined())
                            }));
                        }
                        crate::plan::flat_fields::FlatStructField::UnboxedString {
                            key, ..
                        } => {
                            expr = jsast::object_of(vec![("s", jsast::member(expr, key.clone()))]);
                            cur_ty = desc.ty;
                            idx += 1;
                            continue;
                        }
                        crate::plan::flat_fields::FlatStructField::Direct { key, .. } => {
                            expr = jsast::member(expr, key.clone());
                            cur_ty = desc.ty;
                            idx += 1;
                            continue;
                        }
                        crate::plan::flat_fields::FlatStructField::FlatArray {
                            prefix: sub_prefix,
                            ..
                        }
                        | crate::plan::flat_fields::FlatStructField::FlatStruct {
                            prefix: sub_prefix,
                            ..
                        } => {
                            let mut sub_pref = sub_prefix.clone();
                            cur_ty = desc.ty;
                            idx += 1;
                            let mut sub_leaf: Option<String> = None;
                            while idx < steps.len() {
                                let sf = steps[idx];
                                let Some(sdesc) = self.table.field(cur_ty, None, FieldIdx(sf))
                                else {
                                    return Ok(None);
                                };
                                if matches!(sdesc.key, FieldKey::Transparent)
                                    && !self.table.is_zst(sdesc.ty)
                                {
                                    cur_ty = sdesc.ty;
                                    idx += 1;
                                    continue;
                                }
                                match crate::plan::flat_fields::resolve_flat_sub_field_key(
                                    self.table,
                                    self.interns,
                                    Some(ff),
                                    cur_ty,
                                    sf,
                                ) {
                                    Some(crate::plan::flat_fields::FlatSubFieldStep::Zst) => {
                                        return Ok(Some(if jsast::is_droppable(&expr) {
                                            jsast::undefined()
                                        } else {
                                            super::super::ptr::sequenced(
                                                Some(expr),
                                                jsast::undefined(),
                                            )
                                        }));
                                    }
                                    Some(
                                        crate::plan::flat_fields::FlatSubFieldStep::NestedSub(sub),
                                    ) => {
                                        sub_pref =
                                            crate::plan::flat_fields::FlatFieldsPlan::sub_field_key(
                                                &sub_pref, &sub,
                                            );
                                        cur_ty = sdesc.ty;
                                        idx += 1;
                                    }
                                    Some(crate::plan::flat_fields::FlatSubFieldStep::Leaf(key)) => {
                                        sub_leaf = Some(
                                            crate::plan::flat_fields::FlatFieldsPlan::sub_field_key(
                                                &sub_pref, &key,
                                            ),
                                        );
                                        cur_ty = sdesc.ty;
                                        idx += 1;
                                        break;
                                    }
                                    None => return Ok(None),
                                }
                            }
                            if let Some(full) = sub_leaf {
                                expr = jsast::member(expr, full);
                                continue;
                            }
                            return Ok(Some(self.read_flat_fields_sub(
                                expr,
                                &sub_pref,
                                cur_ty,
                                Some(ff),
                            )));
                        }
                    }
                }
            }
            expr = value::field_expr(self.interns, expr, desc.key);
            cur_ty = desc.ty;
            idx += 1;
        }
        Ok(Some(expr))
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
                } else if col.scalar.is_zero_niche_u32() {
                    Ok(Some(super::super::soa::decode_zero_niche_u32(raw)))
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

    /// Returns `true` iff every value in the traced union `Copy`/`Move` chain has strictly
    /// read-only non-escaping uses across `self.func` (only `OpKind::Field` reads and `Copy`/`Move`
    /// steps staying inside `chain`), guaranteeing the initial `Aggregate { active_field }` cannot
    /// be overwritten in place before the read.
    fn is_union_chain_strictly_readonly(&self, chain: &[ValueId]) -> bool {
        let in_chain = |v: ValueId| chain.contains(&v);
        for block in &self.func.blocks {
            for op in &block.plain_ops {
                let mut uses_chain = false;
                op.kind.for_each_use(|u| {
                    if in_chain(u) {
                        uses_chain = true;
                    }
                });
                if !uses_chain {
                    continue;
                }
                let allowed = match &op.kind {
                    OpKind::Field { base, .. } => in_chain(*base),
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        in_chain(*src) && op.result.is_some_and(in_chain)
                    }
                    _ => false,
                };
                if !allowed {
                    return false;
                }
            }
            let mut term_uses_chain = false;
            block.term.for_each_use(|u| {
                if in_chain(u) {
                    term_uses_chain = true;
                }
            });
            if term_uses_chain {
                return false;
            }
        }
        true
    }

    /// Emits dynamic union-field punning for a multi-field `AdtKind::Union`: reads `u.<dst>`,
    /// and if `undefined` checks each non-ZST sibling field that can be losslessly transmuted to
    /// `result_ty`. Returns `Ok(None)` if no sibling field can transmute to `result_ty`.
    pub(in super::super) fn emit_dynamic_union_field_pun(
        &mut self,
        base_expr: Expr,
        union_ty: TypeId,
        dst_field: u32,
        dst_key: FieldKey,
        result_ty: TypeId,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let peeled_union = table.peeled(union_ty);
        let Some(TypeKind::Adt {
            kind: AdtKind::Union {
                fields: ufields, ..
            },
            ..
        }) = table.get(peeled_union).map(|d| &d.kind)
        else {
            return Ok(None);
        };
        if ufields.len() <= 1 || matches!(dst_key, FieldKey::Transparent) {
            return Ok(None);
        }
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
            return Ok(None);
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

    /// Clears every non-ZST sibling field of a multi-field `AdtKind::Union` to `undefined` before
    /// writing `written_field`, preserving the single-active-property invariant required by dynamic
    /// union punning and `clone_struct_inline`.
    pub(in super::super) fn emit_clear_union_sibling_fields(
        &mut self,
        stmts: &mut Vec<Stmt>,
        base: &super::super::Atom,
        union_ty: TypeId,
        written_field: u32,
    ) -> Res<()> {
        let table = self.table;
        let Some(TypeKind::Adt {
            kind: AdtKind::Union { fields, .. },
            ..
        }) = table.get(table.peeled(union_ty)).map(|d| &d.kind)
        else {
            return Ok(());
        };
        if fields.len() <= 1 {
            return Ok(());
        }
        for (idx, desc) in fields.iter().enumerate() {
            if idx == written_field as usize
                || table.is_zst(desc.ty)
                || matches!(desc.key, FieldKey::Transparent)
            {
                continue;
            }
            let sibling_place =
                JsPlace::from_expr(value::field_expr(self.interns, base.to_expr(), desc.key));
            stmts.extend(self.write_place(sibling_place, desc.ty, jsast::undefined())?);
        }
        Ok(())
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
        //    `active_field`. Sound ONLY when `base` is an inline single-use `Aggregate` or every
        //    value in the traced chain is strictly read-only across `self.func` (no `SetField`,
        //    `BorrowView`, `RawView`, `StoreThrough`, `Call`, etc. that could overwrite another
        //    union field in place before this read).
        let mut cur = base;
        let mut hops = 0usize;
        let mut chain = vec![base];
        let mut static_active: Option<(u32, Option<ValueId>, bool)> = None;
        while hops < 8 {
            let Some(def) = self.def_of(cur) else {
                break;
            };
            match &def.kind {
                OpKind::Copy(v) | OpKind::Move(v) => {
                    cur = *v;
                    chain.push(cur);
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
            if self.is_union_chain_strictly_readonly(&chain) {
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
                    let union_obj =
                        self.aggregate(base_ty, 0, Some(active), vec![src_expr], None)?;
                    return Ok(Some(value::field_expr(self.interns, union_obj, dst_key)));
                }
                let base_expr = self.expr_of(base)?;
                let src_expr = value::field_expr(self.interns, base_expr.clone(), src_desc.key);
                if let Some(converted) = self.try_transmute(src_desc.ty, result_ty, src_expr, 0)? {
                    return Ok(Some(converted));
                }
                return Ok(Some(value::field_expr(self.interns, base_expr, dst_key)));
            }
        }

        // 2. Dynamic fallback: `base` came from a cell, parameter, deref, or was mutated in place
        //    so its active field is only known at runtime.
        let base_expr = self.expr_of(base)?;
        self.emit_dynamic_union_field_pun(base_expr, peeled_base, dst_field, dst_key, result_ty)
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
                    Some((arr_element, arr_len)),
                    Some(TypeKind::Slice(slice_element)),
                ) if arr_len > 0
                    && !table.is_zst(arr_element)
                    && table.peeled(arr_element) == table.peeled(*slice_element)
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

    /// Determines whether `pointer` is a `BorrowView` / `RawView` targeting a committed
    /// `SoaScalar::ZeroNicheU32` (`Option<NonZeroU32>` `Int32Array`) column or its unwrapped
    /// `Some` payload, strictly from typed SSA / `TypeTable` facts.
    fn soa_zero_niche_access(&self, pointer: ValueId) -> Option<SoaZeroNicheAccess> {
        if self
            .plans
            .soa
            .is_none_or(crate::plan::soa_vec::SoaPlan::is_empty)
        {
            return None;
        }
        let Some(Op {
            kind: OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. },
            ..
        }) = self.def_of(pointer)
        else {
            return None;
        };
        let mut eff_root = *root;
        let mut eff_path_owned: Option<Vec<Proj>> = None;
        for _ in 0..8 {
            let cur_path = eff_path_owned.as_deref().unwrap_or(path);
            let (Root::Value(v), Some(Proj::Deref)) = (eff_root, cur_path.first()) else {
                break;
            };
            if self.state.soa_sub_ref(v).is_some() {
                break;
            }
            let Ok(v_ty) = self.ty_of(v) else {
                break;
            };
            let Some(pt) = value::pointee_of(self.table, v_ty) else {
                break;
            };
            if self.soa_layout(pt).is_some() {
                break;
            }
            let Some(Op {
                kind:
                    OpKind::BorrowView {
                        root: inner_root,
                        path: inner_path,
                        ..
                    }
                    | OpKind::RawView {
                        root: inner_root,
                        path: inner_path,
                        ..
                    },
                ..
            }) = self.def_of(v)
            else {
                break;
            };
            let mut combined = inner_path.clone();
            combined.extend_from_slice(&cur_path[1..]);
            eff_root = *inner_root;
            eff_path_owned = Some(combined);
        }
        let eff_path = eff_path_owned.as_deref().unwrap_or(path);
        let mut cur_ty = self.func.root_ty(eff_root)?;
        let mut from_soa_elem: Option<(&crate::plan::soa_vec::SoaLayout, Vec<u32>)> = match eff_root
        {
            Root::Value(v) if self.is_soa_boxed_value(v) => {
                self.soa_layout(cur_ty).map(|l| (l, Vec::new()))
            }
            Root::Cell(c) if self.is_soa_boxed_cell(c) => {
                self.soa_layout(cur_ty).map(|l| (l, Vec::new()))
            }
            Root::Value(_) | Root::Cell(_) => None,
        };
        let mut step_iter = eff_path.iter();
        if let Root::Value(r) = eff_root {
            if let Some(sub) = self.state.soa_sub_ref(r) {
                if matches!(eff_path.first(), Some(Proj::Deref)) {
                    cur_ty = value::pointee_of(self.table, cur_ty)?;
                    from_soa_elem = self
                        .soa_layout(sub.elem_ty)
                        .map(|l| (l, sub.sub_path.clone()));
                    let _ = step_iter.next();
                }
            }
        }
        let mut landed: Option<SoaZeroNicheAccess> = None;
        let mut pending_variant: Option<u32> = None;
        for step in step_iter {
            if let Some(access) = landed {
                match step {
                    Proj::Downcast { variant } => {
                        let valid_some = access == SoaZeroNicheAccess::WholeOption
                            && pending_variant.is_none()
                            && matches!(
                                self.table.enum_repr(self.table.peeled(cur_ty)),
                                Some(EnumRepr::Specialized(
                                    mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                                        some_variant,
                                        ..
                                    }
                                )) if some_variant.as_u32() == *variant
                            );
                        if !valid_some {
                            return None;
                        }
                        pending_variant = Some(*variant);
                    }
                    Proj::Field { field, ty } => {
                        if self.table.is_zst(*ty) {
                            return None;
                        }
                        let is_transparent = self
                            .table
                            .field(cur_ty, pending_variant.map(VariantIdx), FieldIdx(*field))
                            .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent));
                        if !is_transparent {
                            return None;
                        }
                        if pending_variant.is_some() {
                            landed = Some(SoaZeroNicheAccess::UnwrappedPayload);
                            pending_variant = None;
                        }
                        cur_ty = *ty;
                    }
                    Proj::Deref
                    | Proj::Index(_)
                    | Proj::ConstantIndex { .. }
                    | Proj::Subslice { .. } => return None,
                }
                continue;
            }
            match step {
                Proj::Deref => {
                    let pointee = value::pointee_of(self.table, cur_ty)?;
                    from_soa_elem = self.soa_layout(pointee).map(|l| (l, Vec::new()));
                    cur_ty = pointee;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let raw_elem = match value::kind(self.table, self.table.peeled(cur_ty)) {
                        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                            Some(*element)
                        }
                        _ => None,
                    };
                    if let Some(layout) = self
                        .soa_slice_layout(cur_ty)
                        .or_else(|| self.soa_array_layout(cur_ty).map(|(l, _)| l))
                    {
                        from_soa_elem = Some((layout, Vec::new()));
                        cur_ty = raw_elem.unwrap_or(layout.elem_ty);
                    } else {
                        from_soa_elem = None;
                        cur_ty = raw_elem?;
                    }
                }
                Proj::Subslice { .. } | Proj::Downcast { .. } => {}
                Proj::Field { field, ty } => {
                    if let Some((layout, mut sub_path)) = from_soa_elem.take() {
                        if !self.table.is_zst(*ty) {
                            if self
                                .table
                                .field(cur_ty, None, FieldIdx(*field))
                                .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent))
                            {
                                from_soa_elem = Some((layout, sub_path));
                            } else if let Some(child) =
                                layout.aggregate_at(&sub_path).and_then(|a| a.child(*field))
                            {
                                match child.kind {
                                    crate::plan::soa_vec::SoaChildKind::Leaf { col_idx } => {
                                        if layout.fields[col_idx].scalar.is_zero_niche_u32() {
                                            landed = Some(SoaZeroNicheAccess::WholeOption);
                                        }
                                    }
                                    crate::plan::soa_vec::SoaChildKind::Nested(_) => {
                                        sub_path.push(*field);
                                        from_soa_elem = Some((layout, sub_path));
                                    }
                                }
                            }
                        }
                    }
                    cur_ty = *ty;
                }
            }
        }
        landed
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
            if self.ptr_world_of_val(Some(pointer)).is_world2_linear()
                && crate::analysis::ptr_world::w2_byte_array_shape(self.table, result_ty).is_some()
            {
                let ptr_expr = self.expr_of(pointer)?;
                return Ok(self.emit_world2_byte_array_read(ptr_expr, result_ty));
            }
        }
        let walk = self.pointee_place_for_read(pointer)?;
        let expr = self.read_place(&walk.place);
        if walk.is_unboxed_string() || self.is_unboxed_string_borrow(pointer) {
            return Ok(jsast::object_of(vec![("s", expr)]));
        }
        match self.soa_zero_niche_access(pointer) {
            Some(SoaZeroNicheAccess::WholeOption) => {
                Ok(super::super::soa::decode_zero_niche_u32(expr))
            }
            Some(SoaZeroNicheAccess::UnwrappedPayload) => {
                if self.uses_i32_wrap(result) {
                    Ok(expr)
                } else {
                    Ok(jsast::u32_wrap(expr))
                }
            }
            None => {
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
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches SetField across SoA, flat-fields, flat-i64, POD, enum reprs, and ordinary structs"
    )]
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
                        | mires_object::jir::types::SpecializedEnumRepr::ZeroNicheU32 { .. }
                        | mires_object::jir::types::SpecializedEnumRepr::ErrBox { .. }
                        | mires_object::jir::types::SpecializedEnumRepr::TypeofUnion(_)
                        | mires_object::jir::types::SpecializedEnumRepr::TaggedInt(_)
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
        if matches!(
            table.enum_repr(table.peeled(base_ty)),
            Some(EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::TaggedInt(_)
            ))
        ) {
            return Err(decline(
                OpClass::Place,
                "direct SetField on packed TaggedInt enum payload",
            ));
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
                            } else if col.scalar.is_zero_niche_u32() {
                                super::super::soa::encode_zero_niche_u32(val)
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
            if self.byte_layout_union_size(base_ty).is_some() {
                let base_expr = self.expr_of(base)?;
                let val_expr = self.expr_of(v)?;
                return self.write_byte_layout_sub_stmts(
                    base_expr,
                    jsast::num(descriptor.offset as f64),
                    descriptor.ty,
                    val_expr,
                );
            }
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
        if variant.is_none() && !matches!(descriptor.key, FieldKey::Transparent) {
            if let Some(flat_field) = self
                .flat_fields_plan()
                .and_then(|p| p.struct_layout(table, base_ty))
                .and_then(|l| l.field(field))
                .cloned()
            {
                match flat_field {
                    crate::plan::flat_fields::FlatStructField::FlatArray { prefix, .. }
                    | crate::plan::flat_fields::FlatStructField::FlatStruct { prefix, .. } => {
                        let base_expr = self.expr_of(base)?;
                        let val_expr = self.expr_of(v)?;
                        let mut stmts = if self.originates_from_raw_deref(base)? {
                            self.raw_slot_parent_init_guards(&base_expr)
                        } else {
                            Vec::new()
                        };
                        stmts.extend(self.write_flat_fields_sub_stmts(
                            base_expr,
                            &prefix,
                            descriptor.ty,
                            val_expr,
                            self.flat_fields_plan(),
                        )?);
                        return Ok(stmts);
                    }
                    crate::plan::flat_fields::FlatStructField::UnboxedString { key, .. } => {
                        let base_expr = self.expr_of(base)?;
                        let val_expr = Self::unwrap_native_string_expr(self.expr_of(v)?);
                        let target = JsPlace::Field {
                            base: base_expr,
                            name: key,
                        };
                        let mut stmts = if self.originates_from_raw_deref(base)? {
                            self.raw_slot_field_init_guards(&target)
                        } else {
                            Vec::new()
                        };
                        stmts.extend(self.write_place(target, descriptor.ty, val_expr)?);
                        return Ok(stmts);
                    }
                    crate::plan::flat_fields::FlatStructField::Zst
                    | crate::plan::flat_fields::FlatStructField::Direct { .. } => {}
                }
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
        if variant.is_none()
            && !matches!(descriptor.key, FieldKey::Transparent)
            && matches!(
                table.get(table.peeled(base_ty)).map(|d| &d.kind),
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { fields, .. },
                    ..
                }) if fields.len() > 1
            )
        {
            let base_expr = self.expr_of(base)?;
            let mut stmts = if self.originates_from_raw_deref(base)? {
                self.raw_slot_parent_init_guards(&base_expr)
            } else {
                Vec::new()
            };
            let val_atom = self.bind_atom(&mut stmts, value);
            let base_atom = self.bind_atom(&mut stmts, base_expr);
            self.emit_clear_union_sibling_fields(&mut stmts, &base_atom, base_ty, field)?;
            let target = JsPlace::from_expr(value::field_expr(
                self.interns,
                base_atom.into_expr(),
                descriptor.key,
            ));
            stmts.extend(self.write_place(target, descriptor.ty, val_atom.into_expr())?);
            return Ok(stmts);
        }
        if dynamic_witness::enabled()
            && variant.is_none()
            && crate::analysis::heap::is_vec_len_field(table, self.interns, base_ty, field)
            && self.vec_tier(base_ty).is_native_or_soa()
        {
            let base_expr = self.expr_of(base)?;
            let mut stmts = if self.originates_from_raw_deref(base)? {
                self.raw_slot_parent_init_guards(&base_expr)
            } else {
                Vec::new()
            };
            let val_atom = self.bind_atom(&mut stmts, value);
            let base_bound = self.bind_temp_if_needed(base_expr, &mut stmts);
            let target = JsPlace::from_expr(value::field_expr(
                self.interns,
                base_bound.clone(),
                descriptor.key,
            ));
            stmts.extend(self.write_place(target, descriptor.ty, val_atom.into_expr())?);
            match self.vec_tier(base_ty) {
                crate::plan::vec_repr::VecTier::Soa { layout, .. } => {
                    if let Some(check) = super::super::soa::emit_soa_vec_invariant_check(
                        layout,
                        &base_bound,
                        false,
                        "SoA Vec set_len invariant violated",
                    ) {
                        stmts.push(check);
                    }
                }
                crate::plan::vec_repr::VecTier::Native { .. } => {
                    if let Some(check) =
                        self.emit_native_vec_set_len_check(base, base_ty, &base_bound)
                    {
                        stmts.push(check);
                    }
                }
                crate::plan::vec_repr::VecTier::Baseline => {}
            }
            return Ok(stmts);
        }
        let target = JsPlace::from_expr(value::field_expr(
            self.interns,
            self.expr_of(base)?,
            descriptor.key,
        ));
        let mut stmts = if self.originates_from_raw_deref(base)? {
            self.raw_slot_field_init_guards(&target)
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
        if self.ptr_world_of_val(Some(pointer)).is_world2_linear() {
            if let Ok(val_ty) = self.ty_of(v) {
                if crate::analysis::ptr_world::w2_byte_array_shape(self.table, val_ty).is_some() {
                    let ptr_expr = self.expr_of(pointer)?;
                    let val_expr = self.expr_of(v)?;
                    return Ok(self.emit_world2_byte_array_write(ptr_expr, val_ty, val_expr));
                }
            }
        }
        let unfolded_inline_borrow = self
            .unfold_inline_view(pointer)
            .filter(|(any_raw, _, _)| !*any_raw);
        let inline_whole_indirect_borrow = unfolded_inline_borrow
            .as_ref()
            .is_some_and(|(_, root, path)| matches!(root, Root::Value(_)) && path.is_empty());
        let root_is_ref = |root: Root| -> bool {
            let root_ty = match root {
                Root::Value(v) => self.ty_of(v).ok(),
                Root::Cell(c) => self.cell_ty(c).ok(),
            };
            root_ty.is_some_and(|ty| {
                matches!(
                    value::kind(self.table, self.table.peeled(ty)),
                    Some(TypeKind::Reference { .. })
                )
            })
        };
        let inline_indirect_field_borrow =
            unfolded_inline_borrow
                .as_ref()
                .is_some_and(|(_, root, path)| match root {
                    Root::Value(_) => {
                        (matches!(path.first(), Some(Proj::Deref)) && root_is_ref(*root))
                            || single_field_proj(path).is_some()
                    }
                    Root::Cell(cell) => match path.first() {
                        Some(Proj::Deref) => root_is_ref(*root),
                        Some(_) => single_field_proj(path).is_some_and(|(downcast, field)| {
                            self.cell_field_has_external_borrow(*cell, pointer, downcast, field)
                        }),
                        None => false,
                    },
                });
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
        let value = match self.soa_zero_niche_access(pointer) {
            Some(SoaZeroNicheAccess::WholeOption) => {
                let raw = self.expr_of(v)?;
                super::super::soa::encode_zero_niche_u32(raw)
            }
            Some(SoaZeroNicheAccess::UnwrappedPayload) => self.word32_of(v)?.into_expr(),
            None => {
                if walk.is_smi_u32() || self.is_smi_u32_ptr(pointer) {
                    self.word32_of(v)?.into_expr()
                } else if let Some(bits) = self.modular_ta_write_bits(pointer) {
                    self.expr_for_modular_ta_store(v, bits)?
                } else {
                    self.expr_of(v)?
                }
            }
        };
        if inline_whole_indirect_borrow
            && (self.table.is_indirect(walk.ty) || self.byte_layout_union_size(walk.ty).is_some())
            && matches!(
                walk.place,
                JsPlace::Local(_)
                    | JsPlace::Field { .. }
                    | JsPlace::Elem { .. }
                    | JsPlace::Value(_)
            )
        {
            let target = self.read_place(&walk.place);
            if self.byte_layout_union_size(walk.ty).is_some() {
                return Ok(self.overwrite_byte_layout_union_stmts(target, value));
            }
            return self.overwrite_indirect(walk.ty, target, value);
        }
        let walk_peeled = self.table.peeled(walk.ty);
        let walk_is_native_map_or_iter = self
            .plans
            .repr
            .committed_collections
            .is_some_and(|m| m.contains_key(&walk_peeled))
            || self
                .plans
                .repr
                .native_map_iters
                .is_some_and(|iters| iters.contains(&walk_peeled));
        if let Some(union_access) = walk.meta.union_field() {
            if matches!(walk.place, JsPlace::Field { .. } | JsPlace::Elem { .. }) {
                return self.emit_union_store_through_stmts(
                    pointer,
                    walk.place,
                    walk.ty,
                    value,
                    union_access,
                    inline_indirect_field_borrow && !walk_is_native_map_or_iter,
                );
            }
        }
        if self.byte_layout_union_size(walk.ty).is_some()
            && matches!(walk.place, JsPlace::Field { .. } | JsPlace::Elem { .. })
        {
            let raw_deref = self.store_through_derefs_raw_pointer(pointer)?;
            if inline_indirect_field_borrow || raw_deref {
                let mut stmts = if raw_deref {
                    self.raw_slot_field_init_guards(&walk.place)
                } else {
                    Vec::new()
                };
                let (cur_expr, fallback_place) = match walk.place {
                    JsPlace::Field { base, name } => {
                        let base_id = self.bind_ident_or_temp(base, &mut stmts);
                        let cur = jsast::member(base_id.clone(), name.clone());
                        (
                            cur,
                            JsPlace::Field {
                                base: base_id,
                                name,
                            },
                        )
                    }
                    JsPlace::Elem { base, index } => {
                        let base_id = self.bind_ident_or_temp(base, &mut stmts);
                        let idx_id = self.bind_ident_or_temp(index, &mut stmts);
                        let cur = jsast::index(base_id.clone(), idx_id.clone());
                        (
                            cur,
                            JsPlace::Elem {
                                base: base_id,
                                index: idx_id,
                            },
                        )
                    }
                    _ => unreachable!("matched Field | Elem above"),
                };
                let val_id = self.bind_ident_or_temp(value, &mut stmts);
                let cur_id = self.bind_ident_or_temp(cur_expr, &mut stmts);
                let is_view = jsast::call(
                    jsast::member(jsast::id("ArrayBuffer"), "isView"),
                    vec![cur_id.clone()],
                );
                let then_body = vec![jsast::expr_stmt(jsast::method_call(
                    cur_id,
                    "set",
                    vec![val_id.clone()],
                ))];
                let else_body = self.write_place(fallback_place, walk.ty, val_id)?;
                stmts.push(jsast::if_else(is_view, then_body, else_body));
                return Ok(stmts);
            }
        }
        if inline_indirect_field_borrow
            && self.table.is_indirect(walk.ty)
            && !walk_is_native_map_or_iter
            && matches!(walk.place, JsPlace::Field { .. } | JsPlace::Elem { .. })
        {
            // Preserve the existing JS object identity of borrowed indirect aggregate fields
            // (`&o.b` followed by `o.b = new_val`) while handling partially-initialized / niche /
            // unboxed-string fields via the fallback assignment. Flattened `JsPlace::FlatFieldsSub`
            // intentionally skips this branch and writes the flattened parent fields directly.
            let mut stmts = Vec::new();
            let (cur_expr, fallback_place) = match walk.place {
                JsPlace::Field { base, name } => {
                    let base_id = self.bind_ident_or_temp(base, &mut stmts);
                    let cur = jsast::member(base_id.clone(), name.clone());
                    (
                        cur,
                        JsPlace::Field {
                            base: base_id,
                            name,
                        },
                    )
                }
                JsPlace::Elem { base, index } => {
                    let base_id = self.bind_ident_or_temp(base, &mut stmts);
                    let idx_id = self.bind_ident_or_temp(index, &mut stmts);
                    let cur = jsast::index(base_id.clone(), idx_id.clone());
                    (
                        cur,
                        JsPlace::Elem {
                            base: base_id,
                            index: idx_id,
                        },
                    )
                }
                _ => unreachable!("matched Field | Elem above"),
            };
            let val_id = self.bind_ident_or_temp(value, &mut stmts);
            let cur_id = self.bind_ident_or_temp(cur_expr, &mut stmts);
            let is_obj = jsast::binary(
                jsast::BinOp::And,
                jsast::binary(jsast::BinOp::StrictNe, cur_id.clone(), jsast::null()),
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, cur_id.clone()),
                    jsast::string("object"),
                ),
            );
            let then_body = self.overwrite_indirect(walk.ty, cur_id, val_id.clone())?;
            let else_body = self.write_place(fallback_place, walk.ty, val_id)?;
            stmts.push(jsast::if_else(is_obj, then_body, else_body));
            return Ok(stmts);
        }
        let raw_deref = self.store_through_derefs_raw_pointer(pointer)?;
        let mut stmts = if raw_deref {
            self.raw_slot_field_init_guards(&walk.place)
        } else {
            Vec::new()
        };
        if raw_deref && self.table.is_indirect(walk.ty) {
            match walk.place {
                super::super::place::JsPlace::Elem { base, index } => {
                    stmts.extend(self.write_indirect(
                        walk.ty,
                        super::super::ptr::IndirectDest::Slot {
                            base,
                            key: super::super::ptr::SlotKey::Index(index),
                        },
                        value,
                    )?);
                    return Ok(stmts);
                }
                other => {
                    stmts.extend(self.write_place(other, walk.ty, value)?);
                    return Ok(stmts);
                }
            }
        }
        stmts.extend(self.write_place(walk.place, walk.ty, value)?);
        Ok(stmts)
    }

    fn emit_union_store_through_stmts(
        &mut self,
        pointer: ValueId,
        place: JsPlace,
        walk_ty: TypeId,
        value: Expr,
        union_access: super::super::place::UnionFieldAccess,
        preserve_borrowed_obj: bool,
    ) -> Res<Vec<Stmt>> {
        let raw_deref = self.store_through_derefs_raw_pointer(pointer)?;
        let mut stmts = if raw_deref {
            self.raw_slot_field_init_guards(&place)
        } else {
            Vec::new()
        };
        // Evaluate RHS before clearing sibling union fields so expressions reading the
        // previously active union field (`u.wide = u.pair[0] as u64`) observe its value.
        let val_atom = self.bind_atom(&mut stmts, value);
        let (base_atom, rebuilt_place, elem_idx_atom, is_proto_key) = match place {
            JsPlace::Field { base, name } => {
                let is_proto = name == jsast::PROTO_KEY;
                let base_atom = self.bind_atom(&mut stmts, base);
                let rebuilt = JsPlace::Field {
                    base: base_atom.to_expr(),
                    name,
                };
                (base_atom, rebuilt, None, is_proto)
            }
            JsPlace::Elem { base, index } => {
                let is_proto = matches!(&index, Expr::Str(k) if k == jsast::PROTO_KEY);
                let base_atom = self.bind_atom(&mut stmts, base);
                let idx_atom = self.bind_atom(&mut stmts, index);
                let rebuilt = JsPlace::Elem {
                    base: base_atom.to_expr(),
                    index: idx_atom.to_expr(),
                };
                (base_atom, rebuilt, Some(idx_atom), is_proto)
            }
            _ => unreachable!("emit_union_store_through_stmts expects Field | Elem"),
        };
        self.emit_clear_union_sibling_fields(
            &mut stmts,
            &base_atom,
            union_access.union_ty,
            union_access.field_idx,
        )?;
        if !raw_deref && !is_proto_key && preserve_borrowed_obj && self.table.is_indirect(walk_ty) {
            let cur_expr = self.read_place(&rebuilt_place);
            let cur_id = self.bind_ident_or_temp(cur_expr, &mut stmts);
            let is_obj = jsast::binary(
                jsast::BinOp::And,
                jsast::binary(jsast::BinOp::StrictNe, cur_id.clone(), jsast::null()),
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, cur_id.clone()),
                    jsast::string("object"),
                ),
            );
            let then_body = self.overwrite_indirect(walk_ty, cur_id, val_atom.to_expr())?;
            let else_body = self.write_place(rebuilt_place, walk_ty, val_atom.into_expr())?;
            stmts.push(jsast::if_else(is_obj, then_body, else_body));
            return Ok(stmts);
        }
        if raw_deref && self.table.is_indirect(walk_ty) {
            if let Some(idx_atom) = elem_idx_atom {
                stmts.extend(self.write_indirect(
                    walk_ty,
                    super::super::ptr::IndirectDest::Slot {
                        base: base_atom.into_expr(),
                        key: super::super::ptr::SlotKey::Index(idx_atom.into_expr()),
                    },
                    val_atom.into_expr(),
                )?);
                return Ok(stmts);
            }
        }
        stmts.extend(self.write_place(rebuilt_place, walk_ty, val_atom.into_expr())?);
        Ok(stmts)
    }

    /// Loads a fixed-size byte array (`[u8; N]`, `[i8; N]`, or transparent `MaybeUninit` wrapper)
    /// from a `World2Linear` numeric address as a fresh unaliased copy.
    pub(in super::super) fn emit_world2_byte_array_read(
        &mut self,
        pointer: Expr,
        pointee_ty: TypeId,
    ) -> Expr {
        let Some((signed, len)) =
            crate::analysis::ptr_world::w2_byte_array_shape(self.table, pointee_ty)
        else {
            unreachable!("emit_world2_byte_array_read called for non-byte-array type");
        };
        let view_helper = if signed {
            ShimHelper::W2I8
        } else {
            ShimHelper::W2U8
        };
        let (setup, off) = self.reread(
            jsast::binary(BinOp::BitAnd, pointer, jsast::num(0x7fff_ffff_u32)),
            &[],
        );
        let peeled = self.table.peeled(pointee_ty);
        if let Some(layout) = self
            .flat_fields_plan()
            .and_then(|p| p.standalone_array(self.table, peeled))
        {
            let fields = layout
                .keys
                .iter()
                .enumerate()
                .map(|(i, key)| {
                    let idx = if i == 0 {
                        off.clone()
                    } else {
                        jsast::binary(BinOp::Add, off.clone(), jsast::num(i as f64))
                    };
                    (
                        key.clone(),
                        jsast::index(jsast::member(jsast::id("__rt"), view_helper.name()), idx),
                    )
                })
                .collect();
            return super::super::ptr::sequenced(setup, jsast::object(fields));
        }
        let slice = jsast::method_call(
            jsast::member(jsast::id("__rt"), view_helper.name()),
            "slice",
            vec![
                off.clone(),
                jsast::binary(BinOp::Add, off, jsast::num(len as f64)),
            ],
        );
        super::super::ptr::sequenced(setup, slice)
    }

    /// Stores a fixed-size byte array (`[u8; N]`, `[i8; N]`, or transparent `MaybeUninit` wrapper)
    /// into a `World2Linear` numeric address, treating `undefined` (`MaybeUninit::uninit()`) as a
    /// no-op just like `__rt.write_array`.
    pub(in super::super) fn emit_world2_byte_array_write(
        &mut self,
        pointer: Expr,
        pointee_ty: TypeId,
        value: Expr,
    ) -> Vec<Stmt> {
        let Some((signed, _len)) =
            crate::analysis::ptr_world::w2_byte_array_shape(self.table, pointee_ty)
        else {
            unreachable!("emit_world2_byte_array_write called for non-byte-array type");
        };
        let view_helper = if signed {
            ShimHelper::W2I8
        } else {
            ShimHelper::W2U8
        };
        let mut stmts = Vec::new();
        let off = self.bind_temp_if_needed(
            jsast::binary(BinOp::BitAnd, pointer, jsast::num(0x7fff_ffff_u32)),
            &mut stmts,
        );
        let val = self.bind_temp_if_needed(value, &mut stmts);
        let peeled = self.table.peeled(pointee_ty);
        let body = if let Some(layout) = self
            .flat_fields_plan()
            .and_then(|p| p.standalone_array(self.table, peeled))
        {
            layout
                .keys
                .iter()
                .enumerate()
                .map(|(i, key)| {
                    let idx = if i == 0 {
                        off.clone()
                    } else {
                        jsast::binary(BinOp::Add, off.clone(), jsast::num(i as f64))
                    };
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(
                            jsast::member(jsast::id("__rt"), view_helper.name()),
                            idx,
                        ),
                        jsast::member(val.clone(), key),
                    )
                })
                .collect()
        } else {
            vec![jsast::expr_stmt(jsast::method_call(
                jsast::member(jsast::id("__rt"), view_helper.name()),
                "set",
                vec![val.clone(), off],
            ))]
        };
        stmts.push(jsast::if_(
            jsast::binary(BinOp::StrictNe, val, jsast::undefined()),
            body,
        ));
        stmts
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

    /// Whether an unboxed indirect cell holds a struct/tuple/array whose MIR local was marked
    /// `preserve_identity` (so every `Move` out of it was cloned in `ssa/mod.rs`) and is still
    /// bare-borrowed, so subsequent stores must overwrite the existing JS object in place to keep
    /// synthetic addresses stable.
    pub(super) fn cell_preserves_identity(&mut self, cell: CellId, cell_ty: TypeId) -> bool {
        if !cell_type_eligible_for_identity(self.env.table, self.env.plans.pod_flat, cell_ty) {
            return false;
        }
        debug_assert_eq!(self.env.func.cells.get(cell).map(|c| c.ty), Some(cell_ty));
        if !self
            .env
            .func
            .cells
            .get(cell)
            .is_some_and(|c| c.preserve_identity)
        {
            return false;
        }
        let env = &self.env;
        let preserved = self.state.cell_preserves_identity.get_or_insert_with(|| {
            let n = env.func.cells.len();
            let eligible: IndexVec<CellId, bool> = env
                .func
                .cells
                .iter()
                .map(|c| {
                    c.preserve_identity
                        && cell_type_eligible_for_identity(env.table, env.plans.pod_flat, c.ty)
                })
                .collect();
            let mut bare_borrowed = IndexVec::from_elem(false, n);
            for block in &env.func.blocks {
                for op in block.all_ops() {
                    match &op.kind {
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
                            && (path_stays_on_root(env.table, env.func.cells[*c].ty, path)
                                || super::super::byte_layout_union::byte_layout_union_size_table(
                                    env.table,
                                    env.func.cells[*c].ty,
                                )
                                .is_some()) =>
                        {
                            bare_borrowed[*c] = true;
                        }
                        _ => {}
                    }
                }
            }
            bare_borrowed
        });
        preserved.get(cell).copied().unwrap_or(false)
    }

    /// Whether `cell` has any borrow/raw view other than `store_ptr` (and other synthetic
    /// `StoreThrough`-ptr-only field writes) overlapping `(target_downcast, target_field)`.
    /// Mirrors `ssa/mod.rs::identity_preserved_fields` so unborrowed fields of an assembled or
    /// drop-flag `Cell` cleanly rebind without overwriting moved-out values in place.
    fn cell_field_has_external_borrow(
        &self,
        cell: CellId,
        store_ptr: ValueId,
        target_downcast: Option<u32>,
        target_field: u32,
    ) -> bool {
        let Some(cell_def) = self.env.func.cells.get(cell) else {
            return false;
        };
        let cell_ty = cell_def.ty;
        for block in &self.env.func.blocks {
            for op in block.all_ops() {
                if op.result == Some(store_ptr) {
                    continue;
                }
                let (is_raw, root, path) = match &op.kind {
                    OpKind::RawView { root, path, .. } => (true, *root, path.as_slice()),
                    OpKind::BorrowView { root, path, .. } => (false, *root, path.as_slice()),
                    _ => continue,
                };
                if root != Root::Cell(cell) {
                    continue;
                }
                let on_root = path_stays_on_root(self.env.table, cell_ty, path);
                let on_field = leading_field_proj(path) == Some((target_downcast, target_field));
                if !on_root && !on_field {
                    continue;
                }
                if is_raw || on_root {
                    return true;
                }
                let Some(res) = op.result else {
                    continue;
                };
                if !self.value_only_used_as_store_through_ptr(res) {
                    return true;
                }
            }
        }
        false
    }

    /// Unfolds chains of inline `BorrowView`/`RawView` + leading `Proj::Deref`, returning
    /// `(any_raw, eff_root, eff_path)` so `emit_store_through_stmts` and `pointee_place_inner`
    /// agree on the exact target root and projection path.
    pub(in super::super) fn unfold_inline_view(
        &self,
        pointer: ValueId,
    ) -> Option<(bool, Root, Vec<Proj>)> {
        if !self.is_inline(pointer) {
            return None;
        }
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
        if skips_fat_ptr_unwrap {
            return None;
        }
        let (mut any_raw, mut eff_root, mut eff_path) = match self.def_of(pointer) {
            Some(Op {
                kind: OpKind::BorrowView { root, path, .. },
                ..
            }) => (false, *root, path.clone()),
            Some(Op {
                kind: OpKind::RawView { root, path, .. },
                ..
            }) => (true, *root, path.clone()),
            _ => return None,
        };
        for _ in 0..8 {
            let (Root::Value(v), Some(Proj::Deref)) = (eff_root, eff_path.first()) else {
                break;
            };
            if !self.is_inline(v) || self.state.has_soa_elem_or_sub(v) || self.is_inline_soa_view(v)
            {
                break;
            }
            let Ok(v_ty) = self.ty_of(v) else {
                break;
            };
            let Some(pt) = value::pointee_of(self.table, v_ty) else {
                break;
            };
            let pt_peeled = self.table.peeled(pt);
            let can_unfold = self.table.get(pt_peeled).is_some_and(|d| {
                d.layout.is_sized()
                    && !matches!(
                        d.kind,
                        TypeKind::Dynamic { .. } | TypeKind::Slice(_) | TypeKind::Str
                    )
            }) && self.table.unsized_tail(pt_peeled).is_none()
                && self.soa_layout(pt).is_none();
            if !can_unfold {
                break;
            }
            let (inner_raw, inner_root, inner_path) = match self.def_of(v) {
                Some(Op {
                    kind: OpKind::BorrowView { root, path, .. },
                    ..
                }) => (false, *root, path),
                Some(Op {
                    kind: OpKind::RawView { root, path, .. },
                    ..
                }) => (true, *root, path),
                _ => break,
            };
            any_raw |= inner_raw;
            let mut combined = inner_path.clone();
            combined.extend_from_slice(&eff_path[1..]);
            eff_root = inner_root;
            eff_path = combined;
        }
        Some((any_raw, eff_root, eff_path))
    }

    fn value_only_used_as_store_through_ptr(&self, target: ValueId) -> bool {
        let mut saw_store_ptr = false;
        for block in &self.env.func.blocks {
            for op in &block.plain_ops {
                match &op.kind {
                    OpKind::StoreThrough { ptr, v } => {
                        if *v == target {
                            return false;
                        }
                        if *ptr == target {
                            saw_store_ptr = true;
                        }
                    }
                    _ => {
                        let mut used = false;
                        op.kind.for_each_use(|v| {
                            if v == target {
                                used = true;
                            }
                        });
                        if used {
                            return false;
                        }
                    }
                }
            }
            let mut used_in_term = false;
            block.term.for_each_use(|v| {
                if v == target {
                    used_in_term = true;
                }
            });
            if used_in_term {
                return false;
            }
        }
        saw_store_ptr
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
        self.pointee_place_inner(pointer, false)
    }

    /// Walks the pointee place for a pure value read (`OpKind::Deref`), enabling dynamic
    /// union-field punning without mutating union objects.
    pub(crate) fn pointee_place_for_read(
        &mut self,
        pointer: ValueId,
    ) -> Res<super::super::place::Walk> {
        self.pointee_place_inner(pointer, true)
    }

    fn pointee_place_inner(
        &mut self,
        pointer: ValueId,
        for_read: bool,
    ) -> Res<super::super::place::Walk> {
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
                unboxed_string: false,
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
                unboxed_string: false,
            });
        }
        if let Some((_, eff_root, eff_path)) = self.unfold_inline_view(pointer) {
            return if for_read {
                self.walk_place_for_read(&eff_root, &eff_path)
            } else {
                self.walk_place(&eff_root, &eff_path)
            };
        }
        if let Some((prefix, sub_ty)) = self.resolve_flat_fields_sub_ref(pointer) {
            let base = self.expr_of(pointer)?;
            return Ok(super::super::place::Walk {
                place: JsPlace::FlatFieldsSub {
                    base,
                    prefix,
                    ty: sub_ty,
                },
                ty: sub_ty,
                meta: super::super::place::PlaceMeta::Plain,
                unboxed_string: false,
            });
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
                    unboxed_string: false,
                });
            }
        }
        if for_read {
            self.walk_place_for_read(&Root::Value(pointer), &[mires_jir_ssa::repr::Proj::Deref])
        } else {
            self.walk_place(&Root::Value(pointer), &[mires_jir_ssa::repr::Proj::Deref])
        }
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
        OpKind::NativeRc(rc) => {
            !matches!(
                rc.action,
                mires_jir_ssa::repr::NativeRcAction::GetMutUnchecked { .. }
            ) && !rc.effects().writes_mem()
                && !rc.effects().is_effect_barrier()
        }
        OpKind::NativeVec(nv) => {
            !matches!(
                nv.action,
                mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                    | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
            ) && !nv.effects().writes_mem()
                && !nv.effects().is_effect_barrier()
        }
        OpKind::SoaVec(soa) => {
            !matches!(
                soa.action,
                mires_jir_ssa::repr::SoaVecAction::AsMutPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. }
            ) && !soa.effects().writes_mem()
                && !soa.effects().is_effect_barrier()
        }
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

fn is_uninit_or_union_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    table.crosses_transparent_union(ty)
        || table.crosses_transparent_union(peeled)
        || matches!(
            value::kind(table, peeled),
            Some(TypeKind::Adt {
                kind: AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            })
        )
}

fn is_enum_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        })
    )
}

fn is_atomic_load_or_rmw_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "read_via_copy" | "volatile_load" | "unaligned_volatile_load"
    ) || [
        "atomic_load",
        "atomic_xadd",
        "atomic_xsub",
        "atomic_xchg",
        "atomic_and",
        "atomic_nand",
        "atomic_or",
        "atomic_xor",
        "atomic_max",
        "atomic_min",
        "atomic_umax",
        "atomic_umin",
        "atomic_cxchg",
        "atomic_cxchgweak",
    ]
    .iter()
    .any(|prefix| {
        name == *prefix
            || name
                .strip_prefix(prefix)
                .is_some_and(|s| s.starts_with('_'))
    })
}

fn is_raw_store_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "write_via_move" | "volatile_store" | "unaligned_volatile_store" | "nontemporal_store"
    ) || name == "atomic_store"
        || name.starts_with("atomic_store_")
}

fn match_slot_prefix_depth(keys: &[String], include_leaf: bool, nested_keys: &[String]) -> usize {
    if keys.is_empty() {
        return 0;
    }
    let mut depth = 1usize;
    let limit = if include_leaf {
        keys.len()
    } else {
        keys.len() - 1
    };
    for i in 0..limit.min(nested_keys.len()) {
        if keys[i] == nested_keys[i] {
            depth += 1;
        } else {
            break;
        }
    }
    depth
}

impl<'a> JsCx<'a> {
    fn single_pred_of(&mut self, bb: RBlockId) -> Option<RBlockId> {
        let blocks = &self.env.func.blocks;
        let preds = self.state.single_preds.get_or_insert_with(|| {
            let n = blocks.len();
            let mut pred: IndexVec<RBlockId, Option<RBlockId>> = IndexVec::from_elem(None, n);
            let mut multi = IndexVec::from_elem(false, n);
            if n > 0 {
                // Entry block has an implicit function-entry predecessor.
                multi[RBlockId(0)] = true;
            }
            for (bi, blk) in blocks.iter_enumerated() {
                blk.term.for_each_succ(|succ| {
                    if let Some(m) = multi.get_mut(succ) {
                        if *m {
                            return;
                        }
                        if let Some(prev) = pred[succ] {
                            if prev != bi {
                                *m = true;
                                pred[succ] = None;
                            }
                        } else {
                            pred[succ] = Some(bi);
                        }
                    }
                });
            }
            pred
        });
        preds.get(bb).copied().flatten()
    }

    fn canon_raw_slot_ptr(&self, mut v: ValueId) -> ValueId {
        for _ in 0..16 {
            let Some(def) = self.def_of(v) else {
                break;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                    v: src,
                    from,
                    to,
                } if value::pointee_of(self.table, self.table.peeled(*from))
                    .zip(value::pointee_of(self.table, self.table.peeled(*to)))
                    .is_some_and(|(fp, tp)| self.table.peeled(fp) == self.table.peeled(tp)) =>
                {
                    v = *src;
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } if self.ty_of(*base).ok().is_some_and(|bty| {
                    self.table
                        .field(bty, variant.map(VariantIdx), FieldIdx(*field))
                        .is_some_and(|f| f.key == FieldKey::Transparent)
                }) =>
                {
                    v = *base;
                }
                OpKind::Aggregate {
                    ty,
                    active_field: None,
                    fields,
                    ..
                } => {
                    if let Some(fv) = self
                        .table
                        .transparent_field(*ty)
                        .and_then(|tf| fields.get(tf.field.0 as usize))
                    {
                        v = *fv;
                    } else {
                        break;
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
                    v = *src;
                }
                _ => break,
            }
        }
        v
    }

    /// If `v` originates from a safe Rust reference (`TypeKind::Reference`) to a non-union pointee,
    /// returns how many prefix levels (`1` for `p.$b[p.$o]`, plus each traversed non-union struct
    /// field in `nested_keys`) are guaranteed initialized by Rust's reference validity invariant.
    fn safe_ref_initialized_depth(&self, mut v: ValueId, nested_keys: &[String]) -> usize {
        for _ in 0..16 {
            let Ok(ty) = self.ty_of(v) else {
                return 0;
            };
            if let Some(TypeKind::Reference { pointee, .. }) =
                value::kind(self.table, self.table.peeled(ty))
            {
                let mut cur_ty = *pointee;
                if is_uninit_or_union_ty(self.table, cur_ty) {
                    return 0;
                }
                let mut depth = 1usize;
                for key in nested_keys {
                    let Some(TypeKind::Adt {
                        kind: AdtKind::Struct { fields, .. },
                        ..
                    }) = value::kind(self.table, self.table.peeled(cur_ty))
                    else {
                        break;
                    };
                    let Some(field) = fields.iter().find(|f| {
                        value::key_name(self.interns, f.key).as_deref() == Some(key.as_str())
                    }) else {
                        break;
                    };
                    if is_uninit_or_union_ty(self.table, field.ty) {
                        break;
                    }
                    depth += 1;
                    cur_ty = field.ty;
                }
                return depth;
            }
            let Some(def) = self.def_of(v) else {
                return 0;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                    v: src,
                    from,
                    to,
                } if value::pointee_of(self.table, *from)
                    .zip(value::pointee_of(self.table, *to))
                    .is_some_and(|(fp, tp)| {
                        !is_uninit_or_union_ty(self.table, fp)
                            && self.table.peeled(fp) == self.table.peeled(tp)
                    }) =>
                {
                    v = *src;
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
                    v = *src;
                }
                _ => return 0,
            }
        }
        0
    }

    /// Traces a field-view pointer (`BorrowView`/`RawView` with `[Deref, Field+, ...]`) back to
    /// `(canonical_root_ptr, field_keys_outer_to_inner, leaf_pointee_ty)`.
    fn extract_view_field_chain(&self, mut ptr: ValueId) -> Option<(ValueId, Vec<String>, TypeId)> {
        let leaf_ty = value::pointee_of(self.table, self.ty_of(ptr).ok()?)?;
        let mut rev_keys: Vec<String> = Vec::new();
        for _ in 0..16 {
            let Some(def) = self.def_of(ptr) else {
                break;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => ptr = *src,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                    v: src,
                    from,
                    to,
                } if value::pointee_of(self.table, *from)
                    .zip(value::pointee_of(self.table, *to))
                    .is_some_and(|(fp, tp)| self.table.peeled(fp) == self.table.peeled(tp)) =>
                {
                    ptr = *src;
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
                } => {
                    if path.is_empty() {
                        ptr = *src;
                        continue;
                    }
                    if path.first() != Some(&Proj::Deref) {
                        return None;
                    }
                    let mut cur_ty = value::pointee_of(self.table, self.ty_of(*src).ok()?)?;
                    let mut variant: Option<u32> = None;
                    let mut local_keys: Vec<String> = Vec::new();
                    for step in &path[1..] {
                        match *step {
                            Proj::Downcast { variant: v } => variant = Some(v),
                            Proj::Field { field, ty } => {
                                let desc = self.table.field(
                                    cur_ty,
                                    variant.map(VariantIdx),
                                    FieldIdx(field),
                                )?;
                                if desc.key != FieldKey::Transparent {
                                    local_keys.push(value::key_name(self.interns, desc.key)?);
                                }
                                cur_ty = ty;
                                variant = None;
                            }
                            Proj::Deref
                            | Proj::Index(_)
                            | Proj::ConstantIndex { .. }
                            | Proj::Subslice { .. } => return None,
                        }
                    }
                    for k in local_keys.into_iter().rev() {
                        rev_keys.push(k);
                    }
                    ptr = *src;
                }
                _ => break,
            }
        }
        if rev_keys.is_empty() {
            return None;
        }
        rev_keys.reverse();
        Some((self.canon_raw_slot_ptr(ptr), rev_keys, leaf_ty))
    }

    /// Traces `OpKind::Field` / `OpKind::SetField` chained onto `OpKind::Deref(ptr)` back to
    /// `(canonical_root_ptr, field_keys_outer_to_inner, leaf_field_ty)`.
    fn extract_field_op_chain(
        &self,
        mut base: ValueId,
        leaf_variant: Option<u32>,
        leaf_field: u32,
    ) -> Option<(ValueId, Vec<String>, TypeId)> {
        let base_ty = self.ty_of(base).ok()?;
        let leaf_desc =
            self.table
                .field(base_ty, leaf_variant.map(VariantIdx), FieldIdx(leaf_field))?;
        let leaf_ty = leaf_desc.ty;
        let mut rev_keys: Vec<String> = Vec::new();
        if leaf_desc.key != FieldKey::Transparent {
            rev_keys.push(value::key_name(self.interns, leaf_desc.key)?);
        }
        for _ in 0..16 {
            let def = self.def_of(base)?;
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => base = *src,
                OpKind::Field {
                    base: inner,
                    variant,
                    field,
                } => {
                    let inner_ty = self.ty_of(*inner).ok()?;
                    let desc =
                        self.table
                            .field(inner_ty, variant.map(VariantIdx), FieldIdx(*field))?;
                    if desc.key != FieldKey::Transparent {
                        rev_keys.push(value::key_name(self.interns, desc.key)?);
                    }
                    base = *inner;
                }
                OpKind::Deref(ptr) => {
                    let root =
                        if let Some((v_root, v_keys, _)) = self.extract_view_field_chain(*ptr) {
                            for k in v_keys.into_iter().rev() {
                                rev_keys.push(k);
                            }
                            v_root
                        } else {
                            self.canon_raw_slot_ptr(*ptr)
                        };
                    if rev_keys.is_empty() {
                        return None;
                    }
                    rev_keys.reverse();
                    return Some((root, rev_keys, leaf_ty));
                }
                _ => return None,
            }
        }
        None
    }

    fn op_proves_slot_prefix_depth(
        &self,
        op: &Op,
        target_root: ValueId,
        nested_keys: &[String],
    ) -> usize {
        match &op.kind {
            OpKind::Field {
                base,
                variant,
                field,
            } => self
                .extract_field_op_chain(*base, *variant, *field)
                .filter(|(root, _, leaf_ty)| {
                    *root == target_root
                        && !self.table.is_zst(*leaf_ty)
                        && !is_uninit_or_union_ty(self.table, *leaf_ty)
                })
                .map_or(0, |(_, keys, _)| {
                    match_slot_prefix_depth(&keys, false, nested_keys)
                }),
            OpKind::SetField {
                base,
                variant,
                field,
                ..
            } => self
                .extract_field_op_chain(*base, *variant, *field)
                .filter(|(root, _, leaf_ty)| *root == target_root && !self.table.is_zst(*leaf_ty))
                .map_or(0, |(_, keys, leaf_ty)| {
                    match_slot_prefix_depth(
                        &keys,
                        !is_uninit_or_union_ty(self.table, leaf_ty)
                            && !is_enum_ty(self.table, leaf_ty),
                        nested_keys,
                    )
                }),
            OpKind::Deref(ptr) => self
                .extract_view_field_chain(*ptr)
                .filter(|(root, _, leaf_ty)| {
                    *root == target_root
                        && !self.table.is_zst(*leaf_ty)
                        && !is_uninit_or_union_ty(self.table, *leaf_ty)
                })
                .map_or(0, |(_, keys, _)| {
                    match_slot_prefix_depth(&keys, false, nested_keys)
                }),
            OpKind::StoreThrough { ptr, .. } => self
                .extract_view_field_chain(*ptr)
                .filter(|(root, _, leaf_ty)| *root == target_root && !self.table.is_zst(*leaf_ty))
                .map_or(0, |(_, keys, leaf_ty)| {
                    match_slot_prefix_depth(
                        &keys,
                        !is_uninit_or_union_ty(self.table, leaf_ty)
                            && !is_enum_ty(self.table, leaf_ty),
                        nested_keys,
                    )
                }),
            OpKind::Intrinsic { name, args, .. } => {
                let Some(&arg0) = args.first() else {
                    return 0;
                };
                let Some(n) = self.interns.str(*name) else {
                    return 0;
                };
                if is_atomic_load_or_rmw_intrinsic(n) {
                    self.extract_view_field_chain(arg0)
                        .filter(|(root, _, leaf_ty)| {
                            *root == target_root
                                && !self.table.is_zst(*leaf_ty)
                                && !is_uninit_or_union_ty(self.table, *leaf_ty)
                        })
                        .map_or(0, |(_, keys, _)| {
                            match_slot_prefix_depth(&keys, false, nested_keys)
                        })
                } else if is_raw_store_intrinsic(n) {
                    self.extract_view_field_chain(arg0)
                        .filter(|(root, _, leaf_ty)| {
                            *root == target_root && !self.table.is_zst(*leaf_ty)
                        })
                        .map_or(0, |(_, keys, leaf_ty)| {
                            match_slot_prefix_depth(
                                &keys,
                                !is_uninit_or_union_ty(self.table, leaf_ty)
                                    && !is_enum_ty(self.table, leaf_ty),
                                nested_keys,
                            )
                        })
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    fn op_may_clobber_raw_slot_init(&self, op: &Op, target_root: ValueId) -> bool {
        match &op.kind {
            OpKind::Call { .. }
            | OpKind::Host { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_) => true,
            OpKind::Drop { glue, .. } => !matches!(glue, DropGlue::None),
            OpKind::StoreThrough { ptr, .. } => {
                !self
                    .extract_view_field_chain(*ptr)
                    .is_some_and(|(root, _, leaf_ty)| {
                        root == target_root
                            && !is_uninit_or_union_ty(self.table, leaf_ty)
                            && !is_enum_ty(self.table, leaf_ty)
                    })
            }
            OpKind::SetField {
                base,
                variant,
                field,
                ..
            } => self
                .ty_of(*base)
                .ok()
                .and_then(|bty| {
                    self.table
                        .field(bty, variant.map(VariantIdx), FieldIdx(*field))
                })
                .is_none_or(|f| {
                    is_uninit_or_union_ty(self.table, f.ty) || is_enum_ty(self.table, f.ty)
                }),
            OpKind::CellStore { cell, .. } => self.cell_ty(*cell).map_or(true, |ty| {
                is_uninit_or_union_ty(self.table, ty) || is_enum_ty(self.table, ty)
            }),
            OpKind::Intrinsic { name, args, .. } => {
                let Some(n) = self.interns.str(*name) else {
                    return true;
                };
                if matches!(
                    n,
                    "likely"
                        | "unlikely"
                        | "black_box"
                        | "assume"
                        | "forget"
                        | "needs_drop"
                        | "size_of_val"
                        | "align_of_val"
                        | "discriminant_value"
                        | "read_via_copy"
                        | "volatile_load"
                        | "unaligned_volatile_load"
                        | "ctlz"
                        | "cttz"
                        | "ctpop"
                        | "bswap"
                        | "bitreverse"
                        | "add_with_overflow"
                        | "sub_with_overflow"
                        | "mul_with_overflow"
                ) || n == "atomic_load"
                    || n.starts_with("atomic_load_")
                {
                    false
                } else if is_raw_store_intrinsic(n) {
                    !args
                        .first()
                        .and_then(|&a| self.extract_view_field_chain(a))
                        .is_some_and(|(root, _, leaf_ty)| {
                            root == target_root
                                && !is_uninit_or_union_ty(self.table, leaf_ty)
                                && !is_enum_ty(self.table, leaf_ty)
                        })
                } else {
                    true
                }
            }
            _ => false,
        }
    }

    /// Computes how many prefix levels of `p.$b[p.$o](.k1)(.k2)...` are already guaranteed
    /// initialized (non-`undefined`) at the current op location:
    /// 1. Safe Rust non-union references (`&T` / `&mut T`) are always initialized by Rust validity.
    /// 2. Raw pointers whose field was already read (or guarded/written) earlier in the same basic
    ///    block or along a clobber-free single-predecessor dominator chain cannot be `undefined`.
    fn proven_initialized_slot_prefix_depth(
        &mut self,
        p_name: &str,
        nested_keys: &[String],
    ) -> usize {
        let Some(p_val) = self.unique_ssa_ident_value(p_name) else {
            return 0;
        };
        let full_depth = 1 + nested_keys.len();
        let mut best = self.safe_ref_initialized_depth(p_val, nested_keys);
        if best >= full_depth {
            return full_depth;
        }
        let Some((mut scan_bb, cur_oi)) = self.state.cur_op_loc else {
            return best;
        };
        let target_root = self.canon_raw_slot_ptr(p_val);
        let mut limit = (cur_oi as usize).min(self.func.blocks[scan_bb].plain_ops.len());
        for _ in 0..8 {
            let blk = &self.func.blocks[scan_bb];
            let mut clobbered = false;
            for prev in blk.plain_ops[..limit].iter().rev() {
                let d = self.op_proves_slot_prefix_depth(prev, target_root, nested_keys);
                if d > best {
                    best = d;
                    if best >= full_depth {
                        return full_depth;
                    }
                }
                if self.op_may_clobber_raw_slot_init(prev, target_root) {
                    clobbered = true;
                    break;
                }
            }
            if clobbered || blk.params.contains(&target_root) || blk.params.contains(&p_val) {
                break;
            }
            let Some(pred_bb) = self.single_pred_of(scan_bb) else {
                break;
            };
            if pred_bb == scan_bb
                || !matches!(
                    self.func.blocks[pred_bb].term,
                    RTerm::Goto(_) | RTerm::Switch { .. }
                )
            {
                break;
            }
            scan_bb = pred_bb;
            limit = self.func.blocks[scan_bb].plain_ops.len();
        }
        best
    }

    /// Guards field-by-field initialization through a raw pointer into an uninitialized heap/stack
    /// slot (e.g. `Arc::new_uninit_in(CustomAlloc)` where an oversized allocation leaves
    /// `p.$b[p.$o]` `undefined` until the first `(&raw mut (*p).field).write(...)`), while eliding
    /// dead `_put` guards on safe non-union references and already-dereferenced raw pointers.
    pub(in crate::lower::js) fn raw_slot_parent_init_guards(&mut self, parent: &Expr) -> Vec<Stmt> {
        let mut cur: &Expr = parent;
        let mut nested_keys: Vec<String> = Vec::new();
        while let Expr::Member(inner, key) = cur {
            nested_keys.push(key.clone());
            cur = inner.as_ref();
        }
        let Expr::Index(buf, off) = cur else {
            return Vec::new();
        };
        let (Expr::Member(p1, b_key), Expr::Member(p2, o_key)) = (buf.as_ref(), off.as_ref())
        else {
            return Vec::new();
        };
        let Expr::Ident(p_name) = p1.as_ref() else {
            return Vec::new();
        };
        if b_key != ptr::BUF || o_key != ptr::OFF || p1 != p2 {
            return Vec::new();
        }

        nested_keys.reverse();
        let skip_depth = self.proven_initialized_slot_prefix_depth(p_name, &nested_keys);
        if skip_depth > nested_keys.len() {
            return Vec::new();
        }

        let mut stmts = Vec::with_capacity(1 + nested_keys.len());
        let slot_expr = cur.clone();
        if skip_depth == 0 {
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
        }

        let mut parent = slot_expr;
        for (idx, key) in nested_keys.into_iter().enumerate() {
            parent = jsast::member(parent, key);
            if skip_depth <= idx + 1 {
                if let Ok(target) = jsast::AssignTarget::try_from_expr(parent.clone()) {
                    stmts.push(jsast::if_(
                        jsast::binary(BinOp::StrictEq, parent.clone(), jsast::undefined()),
                        vec![jsast::assign_stmt(target, jsast::object(Vec::new()))],
                    ));
                }
            }
        }
        stmts
    }

    pub(in crate::lower::js) fn raw_slot_field_init_guards_expr(
        &mut self,
        expr: &Expr,
    ) -> Vec<Stmt> {
        match expr {
            Expr::Member(parent, _) => self.raw_slot_parent_init_guards(parent.as_ref()),
            _ => Vec::new(),
        }
    }

    fn raw_slot_field_init_guards(&mut self, place: &JsPlace) -> Vec<Stmt> {
        let parent: &Expr = match place {
            JsPlace::Field { base, .. }
            | JsPlace::FlatFieldsSub { base, .. }
            | JsPlace::FlatArrayDynElem { base, .. } => base,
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
        self.raw_slot_parent_init_guards(parent)
    }
}

#[cfg(test)]
mod raw_slot_init_guard_tests {
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{
        BlockTarget, FuncBuilder, OpKind, Proj, RCallee, RTerm, Root, SwitchCase,
    };
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, FnBody,
        ItemId, Signature,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldIdx, FieldKey, IntFacts, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructMeta, TransparentField,
        TypeDescriptor, TypeId, TypeKind,
    };
    use mires_object::opts::Opts;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies dead _put guard elision for safe refs and already-dereferenced raw pointers while preserving uninit guards"
    )]
    fn raw_slot_init_guards_elide_safe_refs_and_prior_derefs_but_keep_uninit_writes() {
        const O: OriginId = OriginId(0);
        let u32_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let unit_ty = TypeId(3);
        let cell_ty = TypeId(4);
        let rc_inner_ty = TypeId(5);
        let raw_rc_ty = TypeId(6);
        let ref_mut_rc_ty = TypeId(7);
        let raw_u32_ty = TypeId(8);
        let ref_u32_ty = TypeId(9);
        let ref_mut_u32_ty = TypeId(10);
        let mu_rc_ty = TypeId(11);
        let ref_mut_mu_rc_ty = TypeId(12);
        let raw_mu_rc_ty = TypeId(13);

        let mut interns = Interns::new();
        let s_cell = interns.intern_str("CellU32");
        let s_rc_inner = interns.intern_str("RcInner");
        let s_mu = interns.intern_str("MaybeUninitRcInner");
        let f_value = interns.intern_str("value");
        let f_strong = interns.intern_str("strong");
        let f_weak = interns.intern_str("weak");
        let k_clobber = interns.intern_str("external_clobber");

        let mk_js = |id: TypeId, is_indirect: bool, shape: JsShape| JsFacts {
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
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(
                u32_ty,
                false,
                JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: mk_js(bool_ty, false, JsShape::Plain),
        });
        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, NonZeroU64::MIN),
            js: mk_js(unit_ty, false, JsShape::Plain),
        });
        interns.intern_type(TypeDescriptor {
            id: cell_ty,
            name: Some(s_cell),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_cell,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f_value),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(cell_ty, true, JsShape::Plain),
        });
        interns.intern_type(TypeDescriptor {
            id: rc_inner_ty,
            name: Some(s_rc_inner),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_strong),
                            ty: cell_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_weak),
                            ty: cell_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: mk_js(rc_inner_ty, true, JsShape::Plain),
        });
        let mut mu_js = mk_js(rc_inner_ty, true, JsShape::Plain);
        mu_js.crosses_transparent_union = true;
        mu_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: rc_inner_ty,
        });
        interns.intern_type(TypeDescriptor {
            id: mu_rc_ty,
            name: Some(s_mu),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: s_mu,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: rc_inner_ty,
                        offset: 0,
                    }]),
                    opaque: false,
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: mu_js,
        });
        for (id, pointee, is_raw, mutable) in [
            (raw_rc_ty, rc_inner_ty, true, true),
            (ref_mut_rc_ty, rc_inner_ty, false, true),
            (raw_u32_ty, u32_ty, true, true),
            (ref_u32_ty, u32_ty, false, false),
            (ref_mut_u32_ty, u32_ty, false, true),
            (ref_mut_mu_rc_ty, mu_rc_ty, false, true),
            (raw_mu_rc_ty, mu_rc_ty, true, true),
        ] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: if is_raw {
                    TypeKind::RawPointer { pointee, mutable }
                } else {
                    TypeKind::Reference { pointee, mutable }
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: mk_js(id, false, JsShape::Pointer(PointerForm::Slot)),
            });
        }

        let lower = |name: &str, func: &mires_jir_ssa::repr::Func| -> String {
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let dummy_body = Body::Function(FnBody {
                item: func.item,
                signature: func.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let plans = crate::lower::WholeProgramPlans {
                items: crate::lower::js::host::EMPTY_ITEMS,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &crate::lower::js::unsize::EMPTY_VTABLES,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies")
                .into_abi_rewritten_unchanged();
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .unwrap()
                    .decl,
            )
        };

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: 0,
        };

        // 1. Raw pointer read-then-write in same block (`Rc::clone` / `Rc::drop` shape):
        //    ZERO `_put` guards and ZERO nested `=== undefined` guards!
        let f_rc_same_bb = {
            let mut b = FuncBuilder::new(
                mk_item(1),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![raw_rc_ty],
                    result: unit_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let k = b.param(raw_rc_ty, O);
            let r_view = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(k),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: cell_ty,
                        },
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_u32_ty,
                O,
            );
            let cur = b.op(e, OpKind::Deref(r_view), u32_ty, O);
            let one = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            let next = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: cur,
                    r: one,
                    ty: u32_ty,
                },
                u32_ty,
                O,
            );
            let w_view = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(k),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: cell_ty,
                        },
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: true,
                },
                ref_mut_u32_ty,
                O,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: w_view,
                    v: next,
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };
        let js_rc = lower("rc_inc_same_bb", &f_rc_same_bb);
        assert!(
            !js_rc.contains("__rt._put") && !js_rc.contains("=== undefined"),
            "already-dereferenced raw pointer write must emit zero _put / undefined guards:\n{js_rc}"
        );

        // 2. Raw pointer read in bb0 -> branch -> write in single-predecessor bb1:
        //    ZERO `_put` guards!
        let f_rc_dom_bb = {
            let mut b = FuncBuilder::new(
                mk_item(2),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![raw_rc_ty, bool_ty],
                    result: unit_ty,
                },
            );
            let bb0 = FuncBuilder::ENTRY;
            let bb1 = b.block();
            let bb2 = b.block();
            let k = b.param(raw_rc_ty, O);
            let cond = b.param(bool_ty, O);
            let r_view = b.op(
                bb0,
                OpKind::BorrowView {
                    root: Root::Value(k),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: cell_ty,
                        },
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_u32_ty,
                O,
            );
            let cur = b.op(bb0, OpKind::Deref(r_view), u32_ty, O);
            b.terminate(
                bb0,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(1, bb1)],
                    default: BlockTarget {
                        block: bb2,
                        args: Vec::new(),
                    },
                },
            );
            let w_view = b.op(
                bb1,
                OpKind::BorrowView {
                    root: Root::Value(k),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: cell_ty,
                        },
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: true,
                },
                ref_mut_u32_ty,
                O,
            );
            b.effect(
                bb1,
                OpKind::StoreThrough {
                    ptr: w_view,
                    v: cur,
                },
                O,
            );
            b.terminate(bb1, RTerm::Return(None));
            b.terminate(bb2, RTerm::Return(None));
            b.finish()
        };
        let js_rc_dom = lower("rc_inc_dom_bb", &f_rc_dom_bb);
        assert!(
            !js_rc_dom.contains("__rt._put") && !js_rc_dom.contains("=== undefined"),
            "single-pred dominated raw pointer write must emit zero _put / undefined guards:\n{js_rc_dom}"
        );

        // 3. Uninitialized raw pointer write-then-write (`Arc::new_uninit_in` shape):
        //    1st write MUST keep `__rt._put` + `.strong === undefined`, 2nd write skips duplicate
        //    `__rt._put` while keeping `.weak === undefined`!
        let f_uninit = {
            let mut b = FuncBuilder::new(
                mk_item(3),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![raw_rc_ty],
                    result: unit_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(raw_rc_ty, O);
            let one = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            let p_strong = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(p),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: cell_ty,
                        },
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: true,
                },
                raw_u32_ty,
                O,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: p_strong,
                    v: one,
                },
                O,
            );
            let p_weak = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(p),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: cell_ty,
                        },
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: true,
                },
                raw_u32_ty,
                O,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: p_weak,
                    v: one,
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };
        let js_uninit = lower("arc_uninit_writes", &f_uninit);
        assert_eq!(
            js_uninit.matches("__rt._put(").count(),
            1,
            "first uninit field write must keep __rt._put and second must elide duplicate __rt._put:\n{js_uninit}"
        );
        assert!(
            js_uninit.contains(".strong === undefined")
                && js_uninit.contains(".weak === undefined"),
            "both uninit nested struct fields must retain === undefined guards:\n{js_uninit}"
        );

        // 4. Safe `&mut RcInner` coerced to `*mut RcInner` slot (`$v1.$b[$v1.$o]`):
        //    `safe_ref_initialized_depth` proves all non-union prefixes initialized -> ZERO `_put`
        //    or `=== undefined` guards!
        let f_safe_ref = {
            let mut b = FuncBuilder::new(
                mk_item(4),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_mut_rc_ty],
                    result: raw_rc_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let r = b.param(ref_mut_rc_ty, O);
            let p = b.op(
                e,
                OpKind::Cast {
                    kind: mires_object::jir::semantic::CastKind::PtrToPtr,
                    v: r,
                    from: ref_mut_rc_ty,
                    to: raw_rc_ty,
                },
                raw_rc_ty,
                O,
            );
            let one = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            let p_strong = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(p),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: cell_ty,
                        },
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: true,
                },
                raw_u32_ty,
                O,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: p_strong,
                    v: one,
                },
                O,
            );
            b.terminate(e, RTerm::Return(Some(p)));
            b.finish()
        };
        let js_safe = lower("safe_ref_write", &f_safe_ref);
        assert!(
            js_safe.contains(".$b[")
                && !js_safe.contains("__rt._put")
                && !js_safe.contains("=== undefined"),
            "safe non-union &mut coerced to raw slot must emit slot store with zero _put / undefined guards:\n{js_safe}"
        );

        // 5. Intervening Call clobbers prior read -> MUST fail closed and keep `_put` guard!
        let f_clobbered = {
            let mut b = FuncBuilder::new(
                mk_item(5),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![raw_rc_ty],
                    result: unit_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let k = b.param(raw_rc_ty, O);
            let r_view = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(k),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: cell_ty,
                        },
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_u32_ty,
                O,
            );
            let cur = b.op(e, OpKind::Deref(r_view), u32_ty, O);
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(99),
                        link_name: k_clobber,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: Vec::new(),
                    track_caller: CallerLocation::NotTracked,
                },
                O,
            );
            let w_view = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(k),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: cell_ty,
                        },
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: true,
                },
                ref_mut_u32_ty,
                O,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: w_view,
                    v: cur,
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };
        let js_clobber = lower("clobbered_raw_write", &f_clobbered);
        assert!(
            js_clobber.contains("__rt._put("),
            "intervening call must invalidate prior deref and keep __rt._put guard:\n{js_clobber}"
        );

        // 6. `&mut MaybeUninit<RcInner>` coerced to `*mut MaybeUninit<RcInner>` crosses a
        //    transparent union -> MUST fail closed and keep `_put` guard!
        let f_mu_ref = {
            let mut b = FuncBuilder::new(
                mk_item(6),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_mut_mu_rc_ty],
                    result: raw_mu_rc_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let r = b.param(ref_mut_mu_rc_ty, O);
            let p = b.op(
                e,
                OpKind::Cast {
                    kind: mires_object::jir::semantic::CastKind::PtrToPtr,
                    v: r,
                    from: ref_mut_mu_rc_ty,
                    to: raw_mu_rc_ty,
                },
                raw_mu_rc_ty,
                O,
            );
            let one = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            let p_strong = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(p),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: rc_inner_ty,
                        },
                        Proj::Field {
                            field: 0,
                            ty: cell_ty,
                        },
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: true,
                },
                raw_u32_ty,
                O,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: p_strong,
                    v: one,
                },
                O,
            );
            b.terminate(e, RTerm::Return(Some(p)));
            b.finish()
        };
        let js_mu = lower("mu_ref_write", &f_mu_ref);
        assert!(
            js_mu.contains("__rt._put("),
            "&mut MaybeUninit<Struct> coerced to raw slot must fail closed and retain __rt._put guard:\n{js_mu}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies zero-allocation 2-lane physical_slots offset loop emission and unproven entry raw-pointer fail-closed lowering"
    )]
    fn physical_slot_offset_loop_emits_zero_slot_literals_and_unproven_entry_ptr_fails_closed() {
        use mires_object::jir::semantic::CastKind;

        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let slice_u32_ty = TypeId(3);
        let ref_mut_slice_u32 = TypeId(4);
        let ptr_mut_u32 = TypeId(5);
        let mk_js = |peeled: TypeId, shape: JsShape| {
            let mut f = JsFacts::plain(peeled);
            f.shape = shape;
            f
        };
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(
                u32_ty,
                JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
            ),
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
            id: ref_mut_slice_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_u32_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: mk_js(ref_mut_slice_u32, JsShape::Pointer(PointerForm::FatSlice)),
        });
        interns.intern_type(TypeDescriptor {
            id: ptr_mut_u32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(ptr_mut_u32, JsShape::Pointer(PointerForm::Slot)),
        });

        let lower = |name: &str,
                     func: &mires_jir_ssa::repr::Func,
                     profile: mires_object::opts::Profile|
         -> String {
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let dummy_body = Body::Function(FnBody {
                item: func.item,
                signature: func.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let opts = Opts::for_profile(profile);
            let plans = crate::lower::WholeProgramPlans {
                items: crate::lower::js::host::EMPTY_ITEMS,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &crate::lower::js::unsize::EMPTY_VTABLES,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies")
                .into_abi_rewritten_unchanged();
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .unwrap()
                    .decl,
            )
        };

        const O: OriginId = OriginId(0);
        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: h,
            },
            instantiation: 0,
        };

        // 1. Positive: safe `&mut [u32]` -> `PtrToPtr` -> loop-carried `BlockParam` + `Offset(p, 1)`
        //    + `Deref` + `StoreThrough`: zero `{ $b, $o }` object literals and zero `=== 0 ?` guards!
        let f_loop = {
            let mut b = FuncBuilder::new(
                mk_item(1),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_mut_slice_u32, u32_ty],
                    result: u32_ty,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let slice = b.param(ref_mut_slice_u32, O);
            let n = b.param(u32_ty, O);
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            let c1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            let base = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: slice,
                    from: ref_mut_slice_u32,
                    to: ptr_mut_u32,
                },
                ptr_mut_u32,
                O,
            );
            let hdr = b.block();
            let p = b.block_param(hdr, ptr_mut_u32, O);
            let i = b.block_param(hdr, u32_ty, O);
            let body = b.block();
            let exit = b.block();
            b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![base, c0])));
            let cond = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: n,
                    ty: u32_ty,
                },
                bool_ty,
                O,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(1, body)],
                    default: BlockTarget::bare(exit),
                },
            );
            let cur = b.op(body, OpKind::Deref(p), u32_ty, O);
            let next_val = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: cur,
                    r: c1,
                    ty: u32_ty,
                },
                u32_ty,
                O,
            );
            b.effect(
                body,
                OpKind::StoreThrough {
                    ptr: p,
                    v: next_val,
                },
                O,
            );
            let p_next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: p,
                    r: c1,
                    ty: ptr_mut_u32,
                },
                ptr_mut_u32,
                O,
            );
            let i_next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: c1,
                    ty: u32_ty,
                },
                u32_ty,
                O,
            );
            b.terminate(
                body,
                RTerm::Goto(BlockTarget::new(hdr, vec![p_next, i_next])),
            );
            b.terminate(exit, RTerm::Return(Some(i)));
            b.finish()
        };
        for (label, profile) in [
            ("dev", mires_object::opts::Profile::Dev),
            ("release", mires_object::opts::Profile::ReleaseSpeed),
        ] {
            let js_loop = lower("slot_offset_loop", &f_loop, profile);
            assert!(
                !js_loop.contains("$b:"),
                "physical_slots loop ({label}) must emit zero {{ $b, $o }} slot literals:\n{js_loop}"
            );
            assert!(
                !js_loop.contains("=== 0 ?"),
                "physical_slots loop ({label}) must emit zero `=== 0 ?` offset guards:\n{js_loop}"
            );
        }

        // 2. Negative: unproven raw `*mut u32` entry param -> non-escaping `Offset(p, k)` with
        //    `Deref` + `StoreThrough` must stay out of `physical_slots` and retain the zero-offset
        //    guard before `post_opt` (could be null/field/$pr).
        let f_unproven = {
            let mut b = FuncBuilder::new(
                mk_item(2),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ptr_mut_u32, u32_ty],
                    result: u32_ty,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let raw_in = b.param(ptr_mut_u32, O);
            let k = b.param(u32_ty, O);
            let off = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: raw_in,
                    r: k,
                    ty: ptr_mut_u32,
                },
                ptr_mut_u32,
                O,
            );
            let v = b.op(entry, OpKind::Deref(off), u32_ty, O);
            b.effect(entry, OpKind::StoreThrough { ptr: off, v }, O);
            b.terminate(entry, RTerm::Return(Some(v)));
            b.finish()
        };
        let js_unproven = lower(
            "slot_offset_unproven",
            &f_unproven,
            mires_object::opts::Profile::Dev,
        );
        assert!(
            js_unproven.contains("=== 0 ?") || js_unproven.contains("!== 0 ?"),
            "unproven raw entry pointer offset must fail closed and retain zero-offset guard:\n{js_unproven}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies zero-allocation JS emission for ConstTree::Unit Option<&mut u32> phi, slice_get_unchecked, and plain field/cell physical slots"
    )]
    fn physical_slot_const_unit_option_ref_slice_get_unchecked_and_field_views() {
        let mut interns = Interns::new();
        let s_sgu = interns.intern_str("slice_get_unchecked");
        let s_pair = interns.intern_str("Pair");
        let s_x = interns.intern_str("x");
        let s_y = interns.intern_str("y");

        let u32_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let slice_u32_ty = TypeId(3);
        let ref_mut_slice_u32 = TypeId(4);
        let ref_mut_u32 = TypeId(5);
        let ptr_mut_u32 = TypeId(6);
        let pair_ty = TypeId(7);
        let ref_mut_pair = TypeId(8);

        let mk_js = |peeled: TypeId, shape: JsShape, is_indirect: bool| JsFacts {
            is_indirect,
            shape,
            ..JsFacts::plain(peeled)
        };
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(
                u32_ty,
                JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                false,
            ),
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
            id: ref_mut_slice_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_u32_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: mk_js(
                ref_mut_slice_u32,
                JsShape::Pointer(PointerForm::FatSlice),
                false,
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_mut_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: u32_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(ref_mut_u32, JsShape::Pointer(PointerForm::Slot), false),
        });
        interns.intern_type(TypeDescriptor {
            id: ptr_mut_u32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(ptr_mut_u32, JsShape::Pointer(PointerForm::Slot), false),
        });
        interns.intern_type(TypeDescriptor {
            id: pair_ty,
            name: Some(s_pair),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_pair,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_x),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_y),
                            ty: u32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: mk_js(pair_ty, JsShape::Plain, true),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_mut_pair,
            name: None,
            kind: TypeKind::Reference {
                pointee: pair_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(ref_mut_pair, JsShape::Pointer(PointerForm::Thin), false),
        });

        let lower = |name: &str,
                     func: &mires_jir_ssa::repr::Func,
                     profile: mires_object::opts::Profile|
         -> String {
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let dummy_body = Body::Function(FnBody {
                item: func.item,
                signature: func.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let opts = Opts::for_profile(profile);
            let plans = crate::lower::WholeProgramPlans {
                items: crate::lower::js::host::EMPTY_ITEMS,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &crate::lower::js::unsize::EMPTY_VTABLES,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies")
                .into_abi_rewritten_unchanged();
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .unwrap()
                    .decl,
            )
        };

        const O: OriginId = OriginId(0);
        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };

        // 1. PEA-scalarized `Option<&mut u32>`: `None` edge passes `ConstTree::Unit` and emits
        //    `$buf = undefined` / `$off = undefined` with zero `{ $b, $o }` object literals.
        let f_opt_ref = {
            let mut b = FuncBuilder::new(
                mk_item(10),
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![bool_ty, ref_mut_slice_u32, u32_ty],
                    result: u32_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let cond = b.param(bool_ty, O);
            let slice = b.param(ref_mut_slice_u32, O);
            let idx = b.param(u32_ty, O);
            let b_some = b.block();
            let b_none = b.block();
            let join = b.block();
            let p_phi = b.block_param(join, ref_mut_u32, O);
            let tag_phi = b.block_param(join, bool_ty, O);
            let b_use = b.block();
            let b_done = b.block();
            let res_phi = b.block_param(b_done, u32_ty, O);
            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(1, b_some)],
                    default: BlockTarget::bare(b_none),
                },
            );
            let elem = b.op(
                b_some,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: true,
                },
                ref_mut_u32,
                O,
            );
            let t_true = b.op(
                b_some,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                bool_ty,
                O,
            );
            b.terminate(
                b_some,
                RTerm::Goto(BlockTarget::new(join, vec![elem, t_true])),
            );
            let undef = b.op(b_none, OpKind::Const(ConstTree::Unit), ref_mut_u32, O);
            let t_false = b.op(
                b_none,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                bool_ty,
                O,
            );
            b.terminate(
                b_none,
                RTerm::Goto(BlockTarget::new(join, vec![undef, t_false])),
            );
            b.terminate(
                join,
                RTerm::Switch {
                    scrut: tag_phi,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(1, b_use)],
                    default: BlockTarget::new(b_done, vec![c0]),
                },
            );
            let cur = b.op(b_use, OpKind::Deref(p_phi), u32_ty, O);
            let bumped = b.op(
                b_use,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: cur,
                    r: c1,
                    ty: u32_ty,
                },
                u32_ty,
                O,
            );
            b.effect(
                b_use,
                OpKind::StoreThrough {
                    ptr: p_phi,
                    v: bumped,
                },
                O,
            );
            b.terminate(b_use, RTerm::Goto(BlockTarget::new(b_done, vec![bumped])));
            b.terminate(b_done, RTerm::Return(Some(res_phi)));
            b.finish()
        };
        let js_opt_dev = lower("opt_ref_dev", &f_opt_ref, mires_object::opts::Profile::Dev);
        assert!(
            js_opt_dev.contains("$buf = undefined") && js_opt_dev.contains("$off = undefined"),
            "Option<&mut u32> None edge must assign undefined directly to $buf/$off lanes:\n{js_opt_dev}"
        );
        for (label, profile) in [
            ("dev", mires_object::opts::Profile::Dev),
            ("release", mires_object::opts::Profile::ReleaseSpeed),
        ] {
            let js = lower("opt_ref", &f_opt_ref, profile);
            assert!(
                !js.contains("$b:"),
                "Option<&mut u32> ({label}) must emit zero {{ $b, $o }} slot literals:\n{js}"
            );
            assert!(
                !js.contains("=== null"),
                "Option<&mut u32> ({label}) must emit zero nullish-slot wrapper guards:\n{js}"
            );
        }

        // 2. `Intrinsic("slice_get_unchecked")` emits zero `{ $b, $o }` slot literals.
        let f_sgu = {
            let mut b = FuncBuilder::new(
                mk_item(11),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_mut_slice_u32, u32_ty],
                    result: u32_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let slice = b.param(ref_mut_slice_u32, O);
            let idx = b.param(u32_ty, O);
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            let sgu = b.op(
                e,
                OpKind::Intrinsic {
                    name: s_sgu,
                    types: vec![u32_ty],
                    fallback: None,
                    args: vec![slice, idx],
                    track_caller: CallerLocation::None,
                },
                ptr_mut_u32,
                O,
            );
            let cur = b.op(e, OpKind::Deref(sgu), u32_ty, O);
            let next = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: cur,
                    r: c1,
                    ty: u32_ty,
                },
                u32_ty,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: sgu, v: next }, O);
            b.terminate(e, RTerm::Return(Some(next)));
            b.finish()
        };
        let js_sgu = lower("sgu_slot", &f_sgu, mires_object::opts::Profile::Dev);
        assert!(
            !js_sgu.contains("$b:"),
            "slice_get_unchecked physical slot must emit zero {{ $b, $o }} literals:\n{js_sgu}"
        );

        // 3. Plain `Proj::Field` BorrowView and boxed `Root::Cell` BorrowView emit zero
        //    `{ $b, $o }` slot literals.
        let f_field_cell = {
            let mut b = FuncBuilder::new(
                mk_item(12),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_mut_pair, u32_ty],
                    result: u32_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let pair = b.param(ref_mut_pair, O);
            let init = b.param(u32_ty, O);
            let cell = b.cell(u32_ty, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            b.effect(e, OpKind::CellStore { cell, v: init }, O);
            let fv = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(pair),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: true,
                },
                ref_mut_u32,
                O,
            );
            let cv = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                ref_mut_u32,
                O,
            );
            let a = b.op(e, OpKind::Deref(fv), u32_ty, O);
            let c = b.op(e, OpKind::Deref(cv), u32_ty, O);
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: a,
                    r: c,
                    ty: u32_ty,
                },
                u32_ty,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: fv, v: sum }, O);
            b.effect(e, OpKind::StoreThrough { ptr: cv, v: sum }, O);
            b.terminate(e, RTerm::Return(Some(sum)));
            b.finish()
        };
        let js_fc = lower(
            "field_cell_slot",
            &f_field_cell,
            mires_object::opts::Profile::Dev,
        );
        assert!(
            !js_fc.contains("$b:"),
            "plain field/cell physical slots must emit zero {{ $b, $o }} literals:\n{js_fc}"
        );
    }
}
