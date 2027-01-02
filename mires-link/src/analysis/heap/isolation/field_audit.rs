//! Whole-program write/alias/cast integrity auditor for isolated raw-allocated ADT fields
//! (`IsolatedRawFieldAuditor`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::semantic::{BinaryOp, CastKind, DropGlue};
use mires_object::jir::types::{AdtKind, TypeId, TypeKind};

use crate::analysis::intrinsic::IntrinsicId;
use crate::analysis::reach::InterceptedOpPolicy;
use crate::analysis::std_index::StdCrateIndex;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;

use super::dealloc_flow::{
    cast_result_only_non_mutating_dealloc, cast_result_only_non_mutating_dealloc_or_expose,
    is_structural_same_element_cast, DeallocFlowCx,
};
use super::prov::{
    adt_target_and_single_field, check_prov_at_sink, is_mut_ptr_or_ref, is_same_field_reborrow,
    make_adt_field_base, may_union_field_pun, place_crosses_any_adt_field, refine_prov_tuple_elem,
    resolve_tuple_elem_prov, trace_union_active_field, tuple_elem_reborrow_index,
    ty_contains_adt_by_value, ty_mentions_adt, FnProvInfo,
};
use super::{AdtField, AdtFieldBase, AdtTarget, PtrProv};
use crate::analysis::heap::{is_raw_alloc_shim_name, peel_ptr_pointee};

/// Abstract tracking state for an intra-function mutable/raw view of an isolated ADT field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IsolatedFieldView {
    None,
    /// Directly addresses the isolated ADT field (or exact isolated tuple element).
    Exact(AdtField),
    /// Addresses a whole tuple ADT field whose element(s) include one or more required
    /// `AdtField { base, tuple_elem: Some(k) }` targets (e.g. `&mut self.data.heap`).
    WholeTuple(AdtFieldBase),
    Multi,
}

impl IsolatedFieldView {
    pub(super) fn join(&mut self, other: Self) -> bool {
        match (*self, other) {
            (Self::None | Self::Exact(_) | Self::WholeTuple(_) | Self::Multi, Self::None)
            | (Self::Multi, Self::Exact(_) | Self::WholeTuple(_) | Self::Multi) => false,
            (Self::None, x @ (Self::Exact(_) | Self::WholeTuple(_) | Self::Multi)) => {
                *self = x;
                true
            }
            (Self::Exact(a), Self::Exact(b)) => {
                if a == b {
                    false
                } else {
                    *self = Self::Multi;
                    true
                }
            }
            (Self::WholeTuple(a), Self::WholeTuple(b)) => {
                if a == b {
                    false
                } else {
                    *self = Self::Multi;
                    true
                }
            }
            (Self::Exact(_), Self::WholeTuple(_) | Self::Multi)
            | (Self::WholeTuple(_), Self::Exact(_) | Self::Multi) => {
                *self = Self::Multi;
                true
            }
        }
    }

    pub(super) const fn is_some(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Whole-program immutable analysis tables shared by [`IsolatedRawFieldAuditor`].
pub(super) struct FieldAuditEnv<'a, F, E> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub(super) policy: InterceptedOpPolicy,
    pub(super) prov_info_map: &'a BTreeMap<JsName, FnProvInfo>,
    pub(super) val_prov_map: &'a BTreeMap<JsName, Vec<PtrProv>>,
    pub(super) cell_prov_map: &'a BTreeMap<JsName, Vec<PtrProv>>,
    pub(super) is_external: &'a E,
}

/// Per-function view of immutable provenance/IR context during one fixpoint iteration of
/// [`IsolatedRawFieldAuditor`].
#[derive(Clone, Copy)]
struct FuncAuditCtx<'a> {
    name: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    prov_info: &'a FnProvInfo,
    val_prov: &'a [PtrProv],
    cell_prov: &'a [PtrProv],
    caller_ext: bool,
    required_defs: &'a BTreeSet<AdtTarget>,
    prev_pw: &'a BTreeMap<JsName, u64>,
}

/// Audits whether every write and integrity constraint on `initial_fields` holds across ALL
/// reachable non-hook JIR functions. Returns `Ok(())` only when every runtime value ever stored
/// into every `(adt_def, field_idx)` in `required` (transitively closed over field-to-field
/// copies) originates exclusively from raw `__rust_alloc*` or compile-time `Const`/static/dangling
/// pointers, with zero escaping mutable/raw views, transmutes, or type-punning casts.
pub(super) fn audit_isolated_raw_fields<F, E>(
    initial_fields: &BTreeSet<AdtField>,
    env: FieldAuditEnv<'_, F, E>,
) -> Result<(), String>
where
    F: std::borrow::Borrow<Func>,
    E: Fn(&JsName) -> bool,
{
    IsolatedRawFieldAuditor::new(initial_fields, env).audit()
}

struct IsolatedRawFieldAuditor<'a, F, E> {
    env: FieldAuditEnv<'a, F, E>,
    required: BTreeSet<AdtField>,
    param_writes: BTreeMap<JsName, u64>,
    std_crate_ids: BTreeSet<u64>,
}

impl<'a, F, E> IsolatedRawFieldAuditor<'a, F, E>
where
    F: std::borrow::Borrow<Func>,
    E: Fn(&JsName) -> bool,
{
    fn new(initial_fields: &BTreeSet<AdtField>, env: FieldAuditEnv<'a, F, E>) -> Self {
        let std_crate_ids = StdCrateIndex::discover(env.table).core_and_alloc;
        Self {
            env,
            required: initial_fields.clone(),
            param_writes: BTreeMap::new(),
            std_crate_ids,
        }
    }

    fn dealloc_cx(&self) -> DeallocFlowCx<'a, F> {
        DeallocFlowCx {
            link_table: self.env.table,
            funcs: self.env.funcs,
            prov_info_map: self.env.prov_info_map,
            policy: self.env.policy,
        }
    }

    fn audit(&mut self) -> Result<(), String> {
        loop {
            let prev_req_len = self.required.len();
            let prev_pw = self.param_writes.clone();
            let required_defs: BTreeSet<AdtTarget> =
                self.required.iter().map(|af| af.target()).collect();

            self.check_exported_params(&required_defs)?;

            for (name, prov_info) in self.env.prov_info_map {
                let (Some(Ok(func)), Some(interns)) = (
                    self.env.funcs.get(name),
                    self.env.table.get(name).and_then(|i| i.jir.interns()),
                ) else {
                    continue;
                };
                let fctx = FuncAuditCtx {
                    name,
                    func: func.borrow(),
                    interns,
                    prov_info,
                    val_prov: &self.env.val_prov_map[name],
                    cell_prov: &self.env.cell_prov_map[name],
                    caller_ext: (self.env.is_external)(name),
                    required_defs: &required_defs,
                    prev_pw: &prev_pw,
                };
                self.audit_func(fctx)?;
            }

            if self.required.len() == prev_req_len && self.param_writes == prev_pw {
                return Ok(());
            }
        }
    }

    /// No external/root/exported function may accept a parameter mentioning an isolated ADT.
    fn check_exported_params(&self, required_defs: &BTreeSet<AdtTarget>) -> Result<(), String> {
        for name in self.env.prov_info_map.keys() {
            let Some(item) = self.env.table.get(name) else {
                continue;
            };
            if !(item.linkage.is_root() || item.linkage.is_exported()) {
                continue;
            }
            let (Some(Ok(func)), Some(interns)) = (self.env.funcs.get(name), item.jir.interns())
            else {
                continue;
            };
            let func: &Func = func.borrow();
            for &p in func.params() {
                if let Some(ty) = func.ty(p) {
                    for &def in required_defs {
                        if ty_mentions_adt(&interns.types, ty, def) {
                            return Err(format!("exported `{name}` takes isolated ADT param"));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn audit_func(&mut self, fctx: FuncAuditCtx<'_>) -> Result<(), String> {
        // Track mutable/raw views crossing any required field so we can verify every use.
        let mut field_views = vec![IsolatedFieldView::None; fctx.func.values.len()];
        let mut any_field_views = false;

        for &b_id in &fctx.prov_info.rpo_blocks {
            let Some(block) = fctx.func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                self.audit_op(fctx, op, &mut field_views, &mut any_field_views)?;
            }
        }

        if any_field_views {
            self.close_field_views(fctx, &mut field_views);
            self.audit_field_view_uses(fctx, &field_views)?;
        }
        Ok(())
    }

    fn required_tuple_elems(&self, base: AdtFieldBase) -> Vec<u32> {
        self.required
            .iter()
            .filter_map(|af| (af.base == base).then_some(af.tuple_elem).flatten())
            .collect()
    }

    fn check_field_write_sink(
        &mut self,
        fctx: FuncAuditCtx<'_>,
        af_base: AdtFieldBase,
        val: ValueId,
        label: &str,
    ) -> Result<(), String> {
        if self.required.contains(&AdtField::plain(af_base)) {
            let mask = self.param_writes.entry(fctx.name.clone()).or_insert(0);
            check_prov_at_sink(
                &fctx.val_prov[val.0 as usize],
                false,
                fctx.caller_ext,
                &mut self.required,
                mask,
                &format!("{}: {label}", fctx.name),
            )?;
        }
        for elem in self.required_tuple_elems(af_base) {
            let elem_prov = resolve_tuple_elem_prov(
                fctx.func,
                &fctx.interns.types,
                fctx.prov_info,
                fctx.val_prov,
                val,
                elem,
                0,
            );
            let mask = self.param_writes.entry(fctx.name.clone()).or_insert(0);
            check_prov_at_sink(
                &elem_prov,
                false,
                fctx.caller_ext,
                &mut self.required,
                mask,
                &format!("{}: {label}.{elem}", fctx.name),
            )?;
        }
        Ok(())
    }

    fn audit_op(
        &mut self,
        fctx: FuncAuditCtx<'_>,
        op: &Op,
        field_views: &mut [IsolatedFieldView],
        any_field_views: &mut bool,
    ) -> Result<(), String> {
        match &op.kind {
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => self.audit_aggregate_writes(fctx, *ty, *variant, *active_field, fields),
            OpKind::SetField {
                base,
                variant,
                field,
                v,
                ..
            } => self.audit_set_field_write(fctx, *base, *variant, *field, *v),
            OpKind::Field {
                base,
                variant,
                field,
            } => self.audit_field_union_read(fctx, *base, *variant, *field),
            OpKind::BorrowView {
                root,
                path,
                mutable,
            } => {
                if *mutable {
                    let fv = place_crosses_any_adt_field(
                        fctx.func,
                        &fctx.interns.types,
                        root,
                        path,
                        &self.required,
                    );
                    if fv.is_some() {
                        if let Some(res) = op.result {
                            field_views[res.0 as usize] = fv;
                            *any_field_views = true;
                        }
                    }
                }
                Ok(())
            }
            OpKind::RawView { root, path, .. } => {
                let fv = place_crosses_any_adt_field(
                    fctx.func,
                    &fctx.interns.types,
                    root,
                    path,
                    &self.required,
                );
                if fv.is_some() {
                    if let Some(res) = op.result {
                        field_views[res.0 as usize] = fv;
                        *any_field_views = true;
                    }
                }
                Ok(())
            }
            OpKind::Cast { kind, v, from, to } => self.audit_cast(fctx, op, kind, *v, *from, *to),
            OpKind::Intrinsic {
                name: iname,
                types: itypes,
                args,
                ..
            } => self.audit_intrinsic(fctx, op, *iname, itypes, args),
            OpKind::Call { callee, args, .. } => self.audit_call(fctx, op, callee, args),
            // Other ops do not directly construct, overwrite, or pun an isolated ADT
            // (field-view `StoreThrough`s are audited below when `any_field_views`).
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Repeat { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => Ok(()),
        }
    }

    fn audit_aggregate_writes(
        &mut self,
        fctx: FuncAuditCtx<'_>,
        ty: TypeId,
        variant: u32,
        active_field: Option<u32>,
        fields: &[ValueId],
    ) -> Result<(), String> {
        let types = &fctx.interns.types;
        let eff_variant = matches!(
            value::kind(types, types.peeled(ty)),
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            })
        )
        .then_some(variant);
        let Some((target, _)) = adt_target_and_single_field(types, ty, eff_variant) else {
            return Ok(());
        };
        if !fctx.required_defs.contains(&target) {
            return Ok(());
        }
        let field_writes: Vec<(u32, ValueId)> = match active_field {
            Some(active) => {
                if fields.len() > 1 {
                    return Err(format!(
                        "{}: malformed multi-operand active_field Aggregate",
                        fctx.name
                    ));
                }
                fields.first().map(|&v| (active, v)).into_iter().collect()
            }
            None => fields
                .iter()
                .enumerate()
                .map(|(i, &v)| (i as u32, v))
                .collect(),
        };
        for (f_idx, f_val) in field_writes {
            if let Some(af_base) = make_adt_field_base(target, eff_variant, f_idx) {
                self.check_field_write_sink(
                    fctx,
                    af_base,
                    f_val,
                    &format!("Aggregate field {f_idx}"),
                )?;
            }
        }
        Ok(())
    }

    fn audit_set_field_write(
        &mut self,
        fctx: FuncAuditCtx<'_>,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
        v: ValueId,
    ) -> Result<(), String> {
        let Some(base_ty) = fctx.func.ty(base) else {
            return Ok(());
        };
        let Some((target, _)) = adt_target_and_single_field(&fctx.interns.types, base_ty, variant)
        else {
            return Ok(());
        };
        let Some(af_base) = make_adt_field_base(target, variant, field) else {
            return Ok(());
        };
        self.check_field_write_sink(fctx, af_base, v, &format!("SetField {field}"))
    }

    /// Guard against union field punning (`try_emit_union_field_pun`): reading an isolated field of
    /// a multi-field union via `OpKind::Field` is sound only if the union value statically
    /// activates `field` or no other non-ZST union field can transmute into `field`.
    fn audit_field_union_read(
        &self,
        fctx: FuncAuditCtx<'_>,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
    ) -> Result<(), String> {
        if variant.is_some() {
            return Ok(());
        }
        let types = &fctx.interns.types;
        let Some(base_ty) = fctx.func.ty(base).filter(|&t| types.peeled(t) == t) else {
            return Ok(());
        };
        let Some(TypeKind::Adt {
            kind: AdtKind::Union {
                fields: ufields, ..
            },
            ..
        }) = value::kind(types, base_ty)
        else {
            return Ok(());
        };
        let af_base = AdtFieldBase::Union(base_ty, field);
        if !self.required.iter().any(|af| af.base == af_base) {
            return Ok(());
        }
        let non_zst_count = ufields.iter().filter(|f| !types.is_zst(f.ty)).count();
        if non_zst_count <= 1 {
            return Ok(());
        }
        match trace_union_active_field(fctx.func, fctx.prov_info, base) {
            Some(active) if active == field => Ok(()),
            Some(_) => Err(format!(
                "{}: inactive union field {field} read on isolated union",
                fctx.name
            )),
            None => {
                let Some(dst_ty) = ufields
                    .get(mires_object::jir::types::FieldIdx(field))
                    .map(|f| f.ty)
                else {
                    return Err(format!("{}: out-of-bounds union field {field}", fctx.name));
                };
                for (other_idx, other) in ufields.iter().enumerate() {
                    if other_idx != field as usize
                        && !types.is_zst(other.ty)
                        && may_union_field_pun(types, other.ty, dst_ty)
                    {
                        return Err(format!(
                            "{}: dynamic union field {field} read may pun field {other_idx}",
                            fctx.name
                        ));
                    }
                }
                Ok(())
            }
        }
    }

    fn op_result_only_dealloc_or_expose(&self, fctx: FuncAuditCtx<'_>, op: &Op) -> bool {
        op.result.is_some_and(|res| {
            let dealloc_cx = self.dealloc_cx();
            cast_result_only_non_mutating_dealloc_or_expose(
                &dealloc_cx,
                fctx.func,
                &fctx.prov_info.rpo_blocks,
                fctx.interns,
                res,
            )
        })
    }

    fn op_result_only_dealloc(&self, fctx: FuncAuditCtx<'_>, op: &Op) -> bool {
        op.result.is_some_and(|res| {
            let dealloc_cx = self.dealloc_cx();
            cast_result_only_non_mutating_dealloc(
                &dealloc_cx,
                fctx.func,
                &fctx.prov_info.rpo_blocks,
                fctx.interns,
                res,
            )
        })
    }

    fn audit_cast(
        &self,
        fctx: FuncAuditCtx<'_>,
        op: &Op,
        kind: &CastKind,
        v: ValueId,
        from: TypeId,
        to: TypeId,
    ) -> Result<(), String> {
        let types = &fctx.interns.types;
        match kind {
            CastKind::Transmute => {
                if types.peeled(from) != types.peeled(to) {
                    self.audit_transmute_pair(
                        fctx,
                        op,
                        from,
                        to,
                        fctx.val_prov[v.0 as usize].is_pure_const(),
                        "transmute into isolated ADT",
                    )?;
                }
                Ok(())
            }
            CastKind::PointerWithExposedProvenance => {
                if !fctx.val_prov[v.0 as usize].is_pure_const() {
                    if let Some(pt_to) = peel_ptr_pointee(types, to) {
                        for &def in fctx.required_defs {
                            if ty_contains_adt_by_value(types, pt_to, def)
                                && !self.op_result_only_dealloc_or_expose(fctx, op)
                            {
                                return Err(format!("{}: int-to-ptr into isolated ADT", fctx.name));
                            }
                        }
                    }
                }
                Ok(())
            }
            CastKind::PtrToPtr | CastKind::PointerCoercion => {
                self.audit_ptr_cast(fctx, op, from, to)
            }
            // Numeric, fn-ptr, lifetime-subtype, address-exposure, and dyn supertrait upcasts
            // never forge or alias an isolated ADT pointer.
            CastKind::PointerExposeProvenance
            | CastKind::IntToInt
            | CastKind::FloatToInt
            | CastKind::FloatToFloat
            | CastKind::IntToFloat
            | CastKind::FnPtrToPtr
            | CastKind::Subtype
            | CastKind::DynUpcast { .. } => Ok(()),
        }
    }

    fn audit_transmute_pair(
        &self,
        fctx: FuncAuditCtx<'_>,
        op: &Op,
        from: TypeId,
        to: TypeId,
        src_is_const: bool,
        err_msg: &str,
    ) -> Result<(), String> {
        let types = &fctx.interns.types;
        let pt_from = peel_ptr_pointee(types, from);
        let pt_to = peel_ptr_pointee(types, to);
        for &def in fctx.required_defs {
            let by_value = ty_contains_adt_by_value(types, to, def);
            let ptr_pun = pt_to.is_some_and(|pt_t| {
                ty_contains_adt_by_value(types, pt_t, def)
                    && match pt_from {
                        Some(pt_f) => !is_structural_same_element_cast(types, pt_f, pt_t, to, def),
                        None => !src_is_const,
                    }
            });
            if by_value || ptr_pun {
                if !by_value && self.op_result_only_dealloc_or_expose(fctx, op) {
                    continue;
                }
                return Err(format!("{}: {err_msg}", fctx.name));
            }
        }
        Ok(())
    }

    fn is_core_same_type_swap(&self, fctx: FuncAuditCtx<'_>, to_pt: TypeId) -> bool {
        let types = &fctx.interns.types;
        let is_byte_scalar = value::size_of(types, types.peeled(to_pt)) == Some(1)
            && !types.is_indirect(types.peeled(to_pt));
        if !is_byte_scalar {
            return false;
        }
        self.env.table.get(fctx.name).is_some_and(|item| {
            let is_std_def = item.crate_name == "core"
                || item
                    .jir
                    .body_item_id()
                    .is_some_and(|id| self.std_crate_ids.contains(&id.definition.crate_id));
            let is_swap_path = item
                .debug_path
                .starts_with("core::ptr::swap_nonoverlapping")
                || fctx
                    .name
                    .as_str()
                    .starts_with("core$ptr$swap_nonoverlapping")
                || item
                    .debug_path
                    .starts_with("core::intrinsics::typed_swap_nonoverlapping")
                || fctx
                    .name
                    .as_str()
                    .starts_with("core$intrinsics$typed_swap_nonoverlapping");
            let same_mut_ptr_params = fctx.func.params().len() >= 2
                && fctx
                    .func
                    .ty(fctx.func.params()[0])
                    .zip(fctx.func.ty(fctx.func.params()[1]))
                    .is_some_and(|(p0, p1)| {
                        is_mut_ptr_or_ref(types, p0)
                            && is_mut_ptr_or_ref(types, p1)
                            && peel_ptr_pointee(types, p0)
                                .is_some_and(|t0| Some(t0) == peel_ptr_pointee(types, p1))
                    });
            is_std_def && is_swap_path && same_mut_ptr_params
        })
    }

    fn audit_ptr_cast(
        &self,
        fctx: FuncAuditCtx<'_>,
        op: &Op,
        from: TypeId,
        to: TypeId,
    ) -> Result<(), String> {
        let types = &fctx.interns.types;
        let (Some(from_pt), Some(to_pt)) =
            (value::pointee_of(types, from), value::pointee_of(types, to))
        else {
            return Ok(());
        };
        if types.peeled(from_pt) == types.peeled(to_pt) {
            return Ok(());
        }
        let is_core_swap = self.is_core_same_type_swap(fctx, to_pt);
        for &def in fctx.required_defs {
            if is_structural_same_element_cast(types, from_pt, to_pt, to, def) {
                continue;
            }
            let to_hits = ty_contains_adt_by_value(types, to_pt, def)
                && !self.op_result_only_dealloc_or_expose(fctx, op);
            let from_mut_hits = !to_hits
                && !is_core_swap
                && ty_contains_adt_by_value(types, from_pt, def)
                && is_mut_ptr_or_ref(types, from)
                && !self.op_result_only_dealloc(fctx, op);
            if to_hits || from_mut_hits {
                let fnm = types
                    .get(types.peeled(from_pt))
                    .and_then(|d| d.name)
                    .and_then(|id| fctx.interns.str(id))
                    .unwrap_or("?");
                let tnm = types
                    .get(types.peeled(to_pt))
                    .and_then(|d| d.name)
                    .and_then(|id| fctx.interns.str(id))
                    .unwrap_or("?");
                return Err(format!(
                    "{}: ptr cast aliasing isolated ADT ({fnm} -> {tnm})",
                    fctx.name
                ));
            }
        }
        Ok(())
    }

    fn audit_intrinsic(
        &self,
        fctx: FuncAuditCtx<'_>,
        op: &Op,
        iname: StrId,
        itypes: &[TypeId],
        args: &[ValueId],
    ) -> Result<(), String> {
        let types = &fctx.interns.types;
        match IntrinsicId::from_interns(fctx.interns, iname) {
            IntrinsicId::Transmute | IntrinsicId::TransmuteUnchecked => {
                if let [from, to] = itypes {
                    if types.peeled(*from) != types.peeled(*to) {
                        let arg_is_const = args
                            .first()
                            .is_some_and(|a| fctx.val_prov[a.0 as usize].is_pure_const());
                        self.audit_transmute_pair(
                            fctx,
                            op,
                            *from,
                            *to,
                            arg_is_const,
                            "intrinsic transmute into isolated ADT",
                        )?;
                    }
                } else {
                    for &t in itypes {
                        for &def in fctx.required_defs {
                            if ty_contains_adt_by_value(types, t, def) {
                                return Err(format!(
                                    "{}: opaque transmute on isolated ADT",
                                    fctx.name
                                ));
                            }
                        }
                    }
                }
                Ok(())
            }
            IntrinsicId::WriteBytes
            | IntrinsicId::VolatileStore
            | IntrinsicId::NontemporalStore => {
                if let Some(dst_pt) = args
                    .first()
                    .and_then(|a| fctx.func.ty(*a))
                    .and_then(|t| value::pointee_of(types, t))
                {
                    for &def in fctx.required_defs {
                        if ty_contains_adt_by_value(types, dst_pt, def) {
                            return Err(format!(
                                "{}: write_bytes/volatile_store on isolated ADT",
                                fctx.name
                            ));
                        }
                    }
                }
                Ok(())
            }
            IntrinsicId::VolatileMemOp => {
                // `volatile_set_memory(dst, ..)` writes `args[0]`, while
                // `volatile_copy*memory(src, dst, count)` writes `args[1]`.
                for &arg in args.iter().take(2) {
                    if let Some(dst_pt) =
                        fctx.func.ty(arg).and_then(|t| value::pointee_of(types, t))
                    {
                        for &def in fctx.required_defs {
                            if ty_contains_adt_by_value(types, dst_pt, def) {
                                return Err(format!(
                                    "{}: volatile memory op on isolated ADT",
                                    fctx.name
                                ));
                            }
                        }
                    }
                }
                Ok(())
            }
            // Whole-value copies/moves/swaps preserve ADT invariants; field-view writes/swaps are
            // checked in `audit_field_view_uses`; remaining intrinsics do not overwrite ADTs.
            IntrinsicId::PtrOffsetFrom
            | IntrinsicId::PtrOffsetFromUnsigned
            | IntrinsicId::SubPtr
            | IntrinsicId::PtrGuaranteedCmp
            | IntrinsicId::PtrMetadata
            | IntrinsicId::PtrMask
            | IntrinsicId::AggregateRawPtr
            | IntrinsicId::SliceGetUnchecked
            | IntrinsicId::ReadViaCopy
            | IntrinsicId::Copy
            | IntrinsicId::CopyNonOverlapping
            | IntrinsicId::WriteViaMove
            | IntrinsicId::TypedSwapNonOverlapping
            | IntrinsicId::VolatileLoad
            | IntrinsicId::AtomicLoad
            | IntrinsicId::AtomicStore
            | IntrinsicId::AtomicRmw(_)
            | IntrinsicId::AtomicCmpXchg { .. }
            | IntrinsicId::AtomicFence
            | IntrinsicId::AtomicSingleThreadFence
            | IntrinsicId::AtomicOther
            | IntrinsicId::CallerLocation
            | IntrinsicId::ColdPath
            | IntrinsicId::Prefetch
            | IntrinsicId::RustcPeek
            | IntrinsicId::Breakpoint
            | IntrinsicId::AssertInhabited
            | IntrinsicId::AssertZeroValid
            | IntrinsicId::AssertMemUninitializedValid
            | IntrinsicId::Assume
            | IntrinsicId::Likely
            | IntrinsicId::Unlikely
            | IntrinsicId::BlackBox
            | IntrinsicId::Forget
            | IntrinsicId::SelectUnpredictable
            | IntrinsicId::IsValStaticallyKnown
            | IntrinsicId::UbChecks
            | IntrinsicId::ContractChecks
            | IntrinsicId::OverflowChecks
            | IntrinsicId::CatchUnwind
            | IntrinsicId::ConstEvalSelect
            | IntrinsicId::Abort
            | IntrinsicId::Unreachable
            | IntrinsicId::SizeOf
            | IntrinsicId::AlignOf
            | IntrinsicId::PrefAlignOf
            | IntrinsicId::SizeOfVal
            | IntrinsicId::AlignOfVal
            | IntrinsicId::MinAlignOfVal
            | IntrinsicId::VtableSize
            | IntrinsicId::VtableAlign
            | IntrinsicId::NeedsDrop
            | IntrinsicId::TypeId
            | IntrinsicId::TypeIdEq
            | IntrinsicId::TypeName
            | IntrinsicId::ArithOffset
            | IntrinsicId::Offset
            | IntrinsicId::ExactDiv
            | IntrinsicId::ThreeWayCompare
            | IntrinsicId::CarryingMulAdd
            | IntrinsicId::UncheckedArith(_)
            | IntrinsicId::WrappingArith(_)
            | IntrinsicId::SaturatingArith(_)
            | IntrinsicId::OverflowingArith(_)
            | IntrinsicId::BitOp(_)
            | IntrinsicId::FloatOp(_)
            | IntrinsicId::CompareBytes
            | IntrinsicId::RawEq
            | IntrinsicId::DiscriminantValue
            | IntrinsicId::VariantCount
            | IntrinsicId::Unknown => Ok(()),
        }
    }

    fn audit_call(
        &mut self,
        fctx: FuncAuditCtx<'_>,
        op: &Op,
        callee: &RCallee,
        args: &[ValueId],
    ) -> Result<(), String> {
        let types = &fctx.interns.types;
        // Propagate caller args for helpers whose parameter writes an isolated field.
        if let RCallee::Direct { link_name, .. } = callee {
            if let Some(cname) = fctx.interns.str(*link_name) {
                if let Some(&pmask) = fctx.prev_pw.get(cname) {
                    let mut m = pmask;
                    while m != 0 {
                        let idx = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let Some(&arg) = args.get(idx) else {
                            return Err(format!("{}: missing arg {idx} for `{cname}`", fctx.name));
                        };
                        let mask = self.param_writes.entry(fctx.name.clone()).or_insert(0);
                        check_prov_at_sink(
                            &fctx.val_prov[arg.0 as usize],
                            false,
                            fctx.caller_ext,
                            &mut self.required,
                            mask,
                            &format!("{}: arg {idx} -> `{cname}`", fctx.name),
                        )?;
                    }
                }
            }
        }
        // Foreign / runtime calls (other than raw alloc shims) must not touch isolated ADTs.
        let is_opaque_extern = match callee {
            RCallee::Foreign { symbol, .. } => !fctx
                .interns
                .str(*symbol)
                .is_some_and(is_raw_alloc_shim_name),
            RCallee::Runtime { .. } => true,
            RCallee::Direct { .. }
            | RCallee::Indirect { .. }
            | RCallee::Virtual { .. }
            | RCallee::Nop => false,
        };
        if is_opaque_extern {
            for &a in args {
                if let Some(ty) = fctx.func.ty(a) {
                    for &def in fctx.required_defs {
                        if ty_mentions_adt(types, ty, def) {
                            return Err(format!(
                                "{}: extern/runtime arg mentions isolated ADT",
                                fctx.name
                            ));
                        }
                    }
                }
            }
            if let Some(res_ty) = op.result.and_then(|r| fctx.func.ty(r)) {
                for &def in fctx.required_defs {
                    if ty_mentions_adt(types, res_ty, def) {
                        return Err(format!(
                            "{}: extern/runtime result mentions isolated ADT",
                            fctx.name
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Closes intra-function `field_views` through `Copy`/`Move`, same-pointee pointer casts,
    /// `[Proj::Deref]` / single-field-wrapper reborrows, and SSA block edges.
    fn close_field_views(&self, fctx: FuncAuditCtx<'_>, field_views: &mut [IsolatedFieldView]) {
        let reached = &fctx.prov_info.rpo_blocks;
        let types = &fctx.interns.types;
        let reached_set: BTreeSet<RBlockId> = reached.iter().copied().collect();
        loop {
            let mut fv_changed = false;
            for &b_id in reached {
                let Some(block) = fctx.func.blocks.get(b_id) else {
                    continue;
                };
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    let src_opt = if let OpKind::Copy(x) | OpKind::Move(x) = &op.kind {
                        Some(*x)
                    } else if let OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                        v: x,
                        from,
                        to,
                    } = &op.kind
                    {
                        peel_ptr_pointee(types, *from)
                            .is_some_and(|fp| Some(fp) == peel_ptr_pointee(types, *to))
                            .then_some(*x)
                    } else if let OpKind::BorrowView {
                        root: Root::Value(rv),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(rv),
                        path,
                        ..
                    } = &op.kind
                    {
                        is_same_field_reborrow(fctx.func, types, *rv, path).then_some(*rv)
                    } else {
                        None
                    };
                    if let Some(src) = src_opt {
                        let fv = field_views[src.0 as usize];
                        fv_changed |= field_views[res.0 as usize].join(fv);
                    } else if let OpKind::BorrowView {
                        root: Root::Value(rv),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(rv),
                        path,
                        ..
                    } = &op.kind
                    {
                        if let IsolatedFieldView::WholeTuple(base) = field_views[rv.0 as usize] {
                            if let Some(elem) =
                                tuple_elem_reborrow_index(fctx.func, types, *rv, path)
                            {
                                let sub = AdtField::with_tuple_elem(base, elem);
                                if self.required.contains(&sub) {
                                    fv_changed |= field_views[res.0 as usize]
                                        .join(IsolatedFieldView::Exact(sub));
                                }
                            }
                        }
                    }
                }
                for (target, edge_args) in block.term.edges() {
                    if !reached_set.contains(&target) {
                        continue;
                    }
                    let Some(tblock) = fctx.func.blocks.get(target) else {
                        continue;
                    };
                    for (param, arg) in tblock.params.iter().zip(edge_args) {
                        let fv = field_views[arg.0 as usize];
                        fv_changed |= field_views[param.0 as usize].join(fv);
                    }
                }
            }
            if !fv_changed {
                break;
            }
        }
    }

    fn audit_field_view_uses(
        &mut self,
        fctx: FuncAuditCtx<'_>,
        field_views: &[IsolatedFieldView],
    ) -> Result<(), String> {
        for &b_id in &fctx.prov_info.rpo_blocks {
            let Some(block) = fctx.func.blocks.get(b_id) else {
                continue;
            };
            match &block.term {
                RTerm::Return(Some(u)) | RTerm::Throw(Some(u)) => {
                    if field_views[u.0 as usize].is_some() {
                        return Err(format!(
                            "{}: mutable/raw view of isolated field escapes term",
                            fctx.name
                        ));
                    }
                }
                RTerm::Switch { scrut, .. } => {
                    if field_views[scrut.0 as usize].is_some() {
                        return Err(format!(
                            "{}: mutable/raw view of isolated field escapes term",
                            fctx.name
                        ));
                    }
                }
                RTerm::Goto(_)
                | RTerm::Return(None)
                | RTerm::Throw(None)
                | RTerm::Unreachable
                | RTerm::Invoke { .. } => {}
            }
            for op in block.all_ops() {
                for u in op.kind.uses() {
                    if !field_views[u.0 as usize].is_some() {
                        continue;
                    }
                    self.audit_field_view_op(fctx, field_views, op, u)?;
                }
            }
        }
        Ok(())
    }

    fn check_field_view_store_value(
        &mut self,
        fctx: FuncAuditCtx<'_>,
        fv: IsolatedFieldView,
        stored_val: ValueId,
        op_label: &str,
    ) -> Result<(), String> {
        if let IsolatedFieldView::WholeTuple(base) = fv {
            for elem in self.required_tuple_elems(base) {
                let elem_prov = resolve_tuple_elem_prov(
                    fctx.func,
                    &fctx.interns.types,
                    fctx.prov_info,
                    fctx.val_prov,
                    stored_val,
                    elem,
                    0,
                );
                let mask = self.param_writes.entry(fctx.name.clone()).or_insert(0);
                check_prov_at_sink(
                    &elem_prov,
                    false,
                    fctx.caller_ext,
                    &mut self.required,
                    mask,
                    &format!("{}: {op_label} isolated tuple field.{elem}", fctx.name),
                )?;
            }
        } else {
            let mask = self.param_writes.entry(fctx.name.clone()).or_insert(0);
            check_prov_at_sink(
                &fctx.val_prov[stored_val.0 as usize],
                false,
                fctx.caller_ext,
                &mut self.required,
                mask,
                &format!("{}: {op_label} isolated field", fctx.name),
            )?;
        }
        Ok(())
    }

    fn audit_field_view_typed_swap(
        &mut self,
        fctx: FuncAuditCtx<'_>,
        field_views: &[IsolatedFieldView],
        args: &[ValueId],
        u: ValueId,
    ) -> Result<(), String> {
        let types = &fctx.interns.types;
        let same_pointee = fctx
            .func
            .ty(args[0])
            .zip(fctx.func.ty(args[1]))
            .is_some_and(|(t0, t1)| {
                peel_ptr_pointee(types, t0)
                    .is_some_and(|p0| Some(p0) == peel_ptr_pointee(types, t1))
            });
        if !same_pointee {
            return Err(format!(
                "{}: typed_swap_nonoverlapping pointee mismatch on isolated field",
                fctx.name
            ));
        }
        if args[0] == args[1] {
            return Ok(());
        }
        let other = if args[0] == u { args[1] } else { args[0] };
        let other_prov = match field_views[other.0 as usize] {
            IsolatedFieldView::Exact(af) => PtrProv::field(af),
            IsolatedFieldView::WholeTuple(other_base) => {
                PtrProv::field(AdtField::plain(other_base))
            }
            IsolatedFieldView::Multi => PtrProv::Top,
            IsolatedFieldView::None => {
                if let Some(af) = fctx.prov_info.view_field[other.0 as usize] {
                    PtrProv::field(af)
                } else if let Some(c) = fctx.prov_info.cell_alias[other.0 as usize] {
                    fctx.cell_prov[c.0 as usize].clone()
                } else if let Some(v) = fctx.prov_info.val_alias[other.0 as usize] {
                    fctx.val_prov[v.0 as usize].clone()
                } else {
                    PtrProv::Top
                }
            }
        };
        if let IsolatedFieldView::WholeTuple(base) = field_views[u.0 as usize] {
            for elem in self.required_tuple_elems(base) {
                let ep = if let Some(v) = fctx.prov_info.val_alias[other.0 as usize] {
                    resolve_tuple_elem_prov(
                        fctx.func,
                        types,
                        fctx.prov_info,
                        fctx.val_prov,
                        v,
                        elem,
                        0,
                    )
                } else {
                    refine_prov_tuple_elem(&other_prov, elem)
                };
                let mask = self.param_writes.entry(fctx.name.clone()).or_insert(0);
                check_prov_at_sink(
                    &ep,
                    false,
                    fctx.caller_ext,
                    &mut self.required,
                    mask,
                    &format!(
                        "{}: typed_swap_nonoverlapping isolated tuple field.{elem}",
                        fctx.name
                    ),
                )?;
            }
        } else {
            let mask = self.param_writes.entry(fctx.name.clone()).or_insert(0);
            check_prov_at_sink(
                &other_prov,
                false,
                fctx.caller_ext,
                &mut self.required,
                mask,
                &format!("{}: typed_swap_nonoverlapping isolated field", fctx.name),
            )?;
        }
        Ok(())
    }

    fn audit_field_view_op(
        &mut self,
        fctx: FuncAuditCtx<'_>,
        field_views: &[IsolatedFieldView],
        op: &Op,
        u: ValueId,
    ) -> Result<(), String> {
        let escape_err = || {
            Err(format!(
                "{}: mutable/raw view of isolated field escapes",
                fctx.name
            ))
        };
        let types = &fctx.interns.types;
        match &op.kind {
            OpKind::Copy(x) | OpKind::Move(x) => {
                if *x != u || op.result.is_none() {
                    return escape_err();
                }
                Ok(())
            }
            OpKind::Cast {
                kind,
                v: x,
                from,
                to,
            } => {
                if !matches!(
                    kind,
                    CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype
                ) || *x != u
                    || op.result.is_none()
                    || !peel_ptr_pointee(types, *from)
                        .is_some_and(|fp| Some(fp) == peel_ptr_pointee(types, *to))
                {
                    return escape_err();
                }
                Ok(())
            }
            OpKind::BorrowView { root, path, .. } => {
                let Root::Value(rv) = root else {
                    return escape_err();
                };
                let allowed = *rv == u
                    && op.result.is_some()
                    && (is_same_field_reborrow(fctx.func, types, *rv, path)
                        || (matches!(field_views[u.0 as usize], IsolatedFieldView::WholeTuple(_))
                            && tuple_elem_reborrow_index(fctx.func, types, *rv, path).is_some()));
                if !allowed {
                    return escape_err();
                }
                Ok(())
            }
            OpKind::RawView { root, path, .. } => {
                let Root::Value(rv) = root else {
                    return escape_err();
                };
                let allowed = *rv == u
                    && op.result.is_some()
                    && (is_same_field_reborrow(fctx.func, types, *rv, path)
                        || matches!(
                            field_views[u.0 as usize],
                            IsolatedFieldView::WholeTuple(base)
                                if tuple_elem_reborrow_index(fctx.func, types, *rv, path)
                                    .is_some_and(|elem| {
                                        self.required.contains(&AdtField::with_tuple_elem(base, elem))
                                    })
                        ));
                if !allowed {
                    return escape_err();
                }
                Ok(())
            }
            OpKind::Deref(ptr) => {
                if *ptr != u {
                    return escape_err();
                }
                Ok(())
            }
            OpKind::Drop { root, path, glue } => match glue {
                DropGlue::None => Ok(()),
                DropGlue::Direct(target) => {
                    let ok = matches!(root, Root::Value(rv) if *rv == u)
                        && path.as_slice() == [Proj::Deref]
                        && fctx.interns.str(target.link_name).is_some_and(|cname| {
                            ptr_param_is_read_only(
                                self.env.table,
                                self.env.funcs,
                                self.env.prov_info_map,
                                cname,
                                0,
                                0,
                                &mut BTreeSet::new(),
                            )
                        });
                    if !ok {
                        return escape_err();
                    }
                    Ok(())
                }
                DropGlue::Dynamic => escape_err(),
            },
            OpKind::StoreThrough { ptr, v } => {
                if *ptr != u || *v == u {
                    return escape_err();
                }
                self.check_field_view_store_value(
                    fctx,
                    field_views[u.0 as usize],
                    *v,
                    "StoreThrough",
                )
            }
            OpKind::Intrinsic {
                name: iname, args, ..
            } => {
                let iname_str = fctx.interns.str(*iname);
                if matches!(iname_str, Some("read_via_copy" | "volatile_load"))
                    && args.first() == Some(&u)
                    && !args[1..].contains(&u)
                {
                    Ok(())
                } else if iname_str == Some("write_via_move")
                    && args.len() >= 2
                    && args[0] == u
                    && args[1] != u
                {
                    self.check_field_view_store_value(
                        fctx,
                        field_views[u.0 as usize],
                        args[1],
                        "write_via_move",
                    )
                } else if iname_str == Some("typed_swap_nonoverlapping")
                    && args.len() >= 2
                    && (args[0] == u || args[1] == u)
                    && !args[2..].contains(&u)
                {
                    self.audit_field_view_typed_swap(fctx, field_views, args, u)
                } else {
                    escape_err()
                }
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                let RCallee::Direct { link_name, .. } = callee else {
                    return escape_err();
                };
                let ok = !semantic.is_host()
                    && args.contains(&u)
                    && fctx.interns.str(*link_name).is_some_and(|cname| {
                        args.iter().enumerate().all(|(aidx, &arg)| {
                            arg != u
                                || ptr_param_is_read_only(
                                    self.env.table,
                                    self.env.funcs,
                                    self.env.prov_info_map,
                                    cname,
                                    aidx,
                                    0,
                                    &mut BTreeSet::new(),
                                )
                        })
                    });
                if !ok {
                    return escape_err();
                }
                Ok(())
            }
            // Fail closed: any other use of a mutable/raw isolated field view escapes the field.
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::SliceView { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Host { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => escape_err(),
        }
    }
}

/// Fail-closed inter-procedural check that `callee_name`'s pointer/reference parameter `param_idx`
/// never mutates its pointee storage slot (`*param`, or any sub-field of `*param`) and never
/// escapes (returned, thrown, stored, address-exposed, or passed to an unverified callee).
///
/// This allows `core::ptr::drop_in_place` and similar wrappers to pass `&mut (*self).field` of an
/// isolated raw-allocated field (such as `Weak<dyn T>`, `Arc<dyn T>`, or `RawTable`) to read-only
/// `Drop::drop` helpers that load the stored pointer without overwriting the field itself.
fn ptr_param_is_read_only<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    prov_info_map: &BTreeMap<JsName, FnProvInfo>,
    callee_name: &str,
    param_idx: usize,
    depth: u8,
    visiting: &mut BTreeSet<(String, usize)>,
) -> bool {
    if depth >= 8 {
        return false;
    }
    let Some(item) = table.get(callee_name) else {
        return false;
    };
    if !matches!(
        item.jir.semantic(),
        Some(
            mires_object::jir::semantic::BodySemantic::Ordinary
                | mires_object::jir::semantic::BodySemantic::DropGlue { .. }
        )
    ) {
        return false;
    }
    let (Some(Ok(callee_f)), Some(callee_interns), Some(callee_info)) = (
        funcs.get(callee_name),
        item.jir.interns(),
        prov_info_map.get(callee_name),
    ) else {
        return false;
    };
    let key = (callee_name.to_owned(), param_idx);
    if !visiting.insert(key.clone()) {
        return false;
    }
    let ok = (|| {
        let callee_func: &Func = callee_f.borrow();
        let callee_types = &callee_interns.types;
        let Some(&param) = callee_func.params().get(param_idx) else {
            return false;
        };
        let reached = &callee_info.rpo_blocks;
        let reached_set: BTreeSet<RBlockId> = reached.iter().copied().collect();
        let mut tracked: BTreeSet<ValueId> = BTreeSet::new();
        let mut queue: VecDeque<ValueId> = VecDeque::new();
        tracked.insert(param);
        queue.push_back(param);

        while let Some(cur) = queue.pop_front() {
            for &b_id in reached {
                let Some(block) = callee_func.blocks.get(b_id) else {
                    continue;
                };
                match &block.term {
                    RTerm::Return(Some(v))
                    | RTerm::Throw(Some(v))
                    | RTerm::Switch { scrut: v, .. } => {
                        if *v == cur {
                            return false;
                        }
                    }
                    RTerm::Goto(_)
                    | RTerm::Return(None)
                    | RTerm::Throw(None)
                    | RTerm::Unreachable
                    | RTerm::Invoke { .. } => {}
                }
                for (target, edge_args) in block.term.edges() {
                    if !edge_args.contains(&cur) {
                        continue;
                    }
                    if !reached_set.contains(&target) {
                        return false;
                    }
                    let Some(tblock) = callee_func.blocks.get(target) else {
                        return false;
                    };
                    for (bp, &ea) in tblock.params.iter().zip(edge_args) {
                        if ea == cur && tracked.insert(*bp) {
                            queue.push_back(*bp);
                        }
                    }
                }
                for op in block.all_ops() {
                    if !op.kind.uses().contains(&cur) {
                        continue;
                    }
                    let op_ok = match &op.kind {
                        OpKind::Copy(x) | OpKind::Move(x) => {
                            if *x != cur {
                                false
                            } else {
                                if let Some(res) = op.result {
                                    if tracked.insert(res) {
                                        queue.push_back(res);
                                    }
                                }
                                true
                            }
                        }
                        OpKind::Cast { kind, v: x, to, .. } => {
                            if matches!(
                                kind,
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype
                            ) && *x == cur
                                && value::pointee_of(callee_types, *to).is_some()
                            {
                                if let Some(res) = op.result {
                                    if tracked.insert(res) {
                                        queue.push_back(res);
                                    }
                                }
                                true
                            } else {
                                false
                            }
                        }
                        OpKind::BorrowView { root, path, .. }
                        | OpKind::RawView { root, path, .. } => {
                            if matches!(root, Root::Value(rv) if *rv == cur)
                                && !path
                                    .iter()
                                    .any(|p| matches!(p, Proj::Index(idx) if *idx == cur))
                                && path.first() == Some(&Proj::Deref)
                            {
                                let has_second_deref =
                                    path[1..].iter().any(|p| matches!(p, Proj::Deref));
                                if !has_second_deref {
                                    if let Some(res) = op.result {
                                        if tracked.insert(res) {
                                            queue.push_back(res);
                                        }
                                    }
                                }
                                true
                            } else {
                                false
                            }
                        }
                        OpKind::Deref(ptr) => *ptr == cur,
                        OpKind::Drop { root, path, glue } => match glue {
                            DropGlue::None => true,
                            DropGlue::Direct(target) => {
                                if matches!(root, Root::Value(rv) if *rv == cur)
                                    && !path
                                        .iter()
                                        .any(|p| matches!(p, Proj::Index(idx) if *idx == cur))
                                {
                                    if path.as_slice() == [Proj::Deref] {
                                        callee_interns.str(target.link_name).is_some_and(|dname| {
                                            ptr_param_is_read_only(
                                                table,
                                                funcs,
                                                prov_info_map,
                                                dname,
                                                0,
                                                depth + 1,
                                                visiting,
                                            )
                                        })
                                    } else {
                                        path.first() == Some(&Proj::Deref)
                                            && path[1..].iter().any(|p| matches!(p, Proj::Deref))
                                    }
                                } else {
                                    false
                                }
                            }
                            DropGlue::Dynamic => false,
                        },
                        OpKind::Binary { op: bop, .. } => matches!(
                            bop,
                            BinaryOp::Eq
                                | BinaryOp::Ne
                                | BinaryOp::Lt
                                | BinaryOp::Le
                                | BinaryOp::Gt
                                | BinaryOp::Ge
                                | BinaryOp::Cmp
                        ),
                        OpKind::Intrinsic {
                            name: iname, args, ..
                        } => {
                            let iname_str = callee_interns.str(*iname);
                            (matches!(iname_str, Some("read_via_copy" | "volatile_load"))
                                && args.first() == Some(&cur)
                                && !args[1..].contains(&cur))
                                || iname_str == Some("ptr_guaranteed_cmp")
                        }
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            if let RCallee::Direct { link_name, .. } = callee {
                                !semantic.is_host()
                                    && callee_interns.str(*link_name).is_some_and(|next_name| {
                                        args.iter().enumerate().all(|(aidx, &arg)| {
                                            arg != cur
                                                || ptr_param_is_read_only(
                                                    table,
                                                    funcs,
                                                    prov_info_map,
                                                    next_name,
                                                    aidx,
                                                    depth + 1,
                                                    visiting,
                                                )
                                        })
                                    })
                            } else {
                                false
                            }
                        }
                        // Fail closed: any other op using `cur` may write or escape the pointee.
                        OpKind::Const(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::CellStore { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::StoreThrough { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Host { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => false,
                    };
                    if !op_ok {
                        return false;
                    }
                }
            }
        }
        true
    })();
    visiting.remove(&key);
    ok
}
