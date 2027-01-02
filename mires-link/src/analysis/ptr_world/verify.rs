//! Independent fail-closed static monotonicity verifier for [`PtrWorldPlan`].
//!
//! Under `MIRES_WITNESS_CHECK=1`, independently walks every reachable function and checks that
//! every SSA def-use edge, block-parameter phi edge, cell store/load, ADT field store/load,
//! dereference, raw allocation, cast, and call edge obeys the pointer-world monotonicity lattice.
//! Returns an unforgeable [`PtrWorldWitness`] proof token on success.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use mires_jir_ssa::repr::{
    CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_object::index_vec::Idx;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::semantic::{
    BinaryOp, Body, CallSemantic, CastKind, ConstTree, GlobalReference, ItemId,
};
use mires_object::jir::types::{AdtKind, FieldIdx, TypeId, TypeKind, TypeTable, VariantIdx};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::reachable_blocks;
use crate::analysis::heap::HeapPlan;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::lower::js::value;

use super::graph::{
    classify_raw_alloc_call, const_slot_static_hash, const_tree_is_pure_scalar,
    deref_view_is_numeric_raw_u8_safe, encode_w2_static_bytes, field_node_for_type,
    is_byte_scalar_ty, is_direct_ptr_or_ref, is_w2_direct_scalar_ref,
    is_w2_metadata_or_addr_only_byte_slice_ref, single_ptr_field_enum, single_ptr_field_tuple,
    static_name_hash, static_path_w2_byte_offset, ty_is_linear_storable_pointee,
    ty_is_numeric_raw_u8_pointee, ty_is_thin_raw_ptr, ty_is_w2_byte_slice_raw_ptr,
    ty_may_carry_ptr, PtrItemLookup, PtrSkipContext, RawAllocOpKind,
};
use super::{ComponentSummary, FnPtrWorld, PtrNode, PtrWorldKind, PtrWorldPlan};

/// Unforgeable proof token witnessing that [`PtrWorldPlan`] passed independent whole-program
/// monotonicity and soundness verification (House Pattern #2).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PtrWorldWitness(());

/// Concrete witness verification failure describing the exact function, site, and violation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PtrWorldVerifyError {
    pub item: Option<ItemId>,
    pub function: Option<String>,
    pub detail: String,
}

impl fmt::Display for PtrWorldVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.function {
            Some(name) => write!(f, "ptr_world witness failed in `{name}`: {}", self.detail),
            None => write!(f, "ptr_world witness failed: {}", self.detail),
        }
    }
}

impl std::error::Error for PtrWorldVerifyError {}

/// Independently verifies [`PtrWorldPlan`] across all reachable functions.
///
/// Fails closed with [`PtrWorldVerifyError`] on any monotonicity or representation-soundness
/// violation (e.g. a `RawByteDerefs` producer flowing into a `ProxyFreeElideScalar` consumer,
/// a `may_be_raw_alloc` node classified `World1Managed`, or a non-linear pointee / World-1 source
/// classified `World2Linear`).
pub fn verify_ptr_world_plan<F: Borrow<Func>>(
    plan: &PtrWorldPlan,
    items: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    heap: &HeapPlan,
) -> Result<PtrWorldWitness, PtrWorldVerifyError> {
    verify_component_invariants(plan)?;

    let skip = PtrSkipContext::from_heap(heap);
    for name in reachable {
        let Some(item) = items.get(name) else {
            continue;
        };
        if heap.skips_hook(Some(item)) {
            continue;
        }
        if item.kind == ItemKind::Static {
            let snode = PtrNode::Static {
                name_hash: static_name_hash(name.as_str()),
            };
            if plan
                .node_summary(&snode)
                .is_some_and(|s| s.world.is_world2_linear())
            {
                let valid = match (item.jir.body(), item.jir.interns()) {
                    (Some(Body::Static(sb)), Some(interns)) => {
                        !sb.mutable
                            && interns.types.is_indirect(sb.ty)
                            && encode_w2_static_bytes(&interns.types, &sb.init, sb.ty).is_some()
                    }
                    _ => false,
                };
                if !valid {
                    return Err(PtrWorldVerifyError {
                        item: item.jir.body_item_id(),
                        function: Some(name.as_str().to_owned()),
                        detail: "ineligible Static item classified as World2Linear".to_owned(),
                    });
                }
            }
            continue;
        }
        let func_opt = funcs
            .get(name)
            .and_then(|r| r.as_ref().ok())
            .map(Borrow::borrow);
        let (Some(func), Some(interns)) = (func_opt, item.jir.interns()) else {
            continue;
        };
        let mut verifier = PtrWorldVerifier::new(plan, name, func, interns, items, heap, &skip);
        verifier.verify()?;
    }

    verify_any_world2_linear_flag(plan)?;
    Ok(PtrWorldWitness(()))
}

fn verify_component_invariants(plan: &PtrWorldPlan) -> Result<(), PtrWorldVerifyError> {
    for (cid, &cs) in plan.components.iter_enumerated() {
        if cs.world.is_world2_linear() && !cs.may_be_raw_alloc {
            return Err(PtrWorldVerifyError {
                item: None,
                function: None,
                detail: format!(
                    "component {} is World2Linear without may_be_raw_alloc",
                    cid.0
                ),
            });
        }
        if cs.world.is_world1_managed() && cs.may_be_raw_alloc {
            return Err(PtrWorldVerifyError {
                item: None,
                function: None,
                detail: format!(
                    "component {} is World1Managed but may_be_raw_alloc is true",
                    cid.0
                ),
            });
        }
        if cs.scalar_only_raw_alloc && (!cs.may_be_raw_alloc || cs.world.is_world2_linear()) {
            return Err(PtrWorldVerifyError {
                item: None,
                function: None,
                detail: format!(
                    "component {} has invalid scalar_only_raw_alloc={:?}",
                    cid.0, cs
                ),
            });
        }
    }
    Ok(())
}

fn verify_any_world2_linear_flag(plan: &PtrWorldPlan) -> Result<(), PtrWorldVerifyError> {
    let actual_any_w2 = plan
        .components
        .iter()
        .any(|c| matches!(c.world, PtrWorldKind::World2Linear));
    if actual_any_w2 != plan.any_world2_linear {
        return Err(PtrWorldVerifyError {
            item: None,
            function: None,
            detail: format!(
                "any_world2_linear flag mismatch: plan={}, actual={}",
                plan.any_world2_linear, actual_any_w2
            ),
        });
    }
    Ok(())
}

/// Stateful per-function monotonicity and representation-soundness verifier.
struct PtrWorldVerifier<'a, I> {
    plan: &'a PtrWorldPlan,
    name: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    items: &'a I,
    skip: &'a PtrSkipContext<'a>,
    fn_world: FnPtrWorld,
    reached: BTreeSet<RBlockId>,
    memo: BTreeMap<TypeId, bool>,
    cell_store_join: BTreeMap<CellId, ComponentSummary>,
}

impl<'a, I: PtrItemLookup> PtrWorldVerifier<'a, I> {
    fn new(
        plan: &'a PtrWorldPlan,
        name: &'a JsName,
        func: &'a Func,
        interns: &'a Interns,
        items: &'a I,
        heap: &'a HeapPlan,
        skip: &'a PtrSkipContext<'a>,
    ) -> Self {
        let fn_world = plan.resolve_func(func.item, func, interns, items, heap);
        let reached = reachable_blocks(func, &interns.types);
        Self {
            plan,
            name,
            func,
            interns,
            items,
            skip,
            fn_world,
            reached,
            memo: BTreeMap::new(),
            cell_store_join: BTreeMap::new(),
        }
    }

    #[inline]
    fn table(&self) -> &'a TypeTable {
        &self.interns.types
    }

    fn err(&self, detail: impl Into<String>) -> PtrWorldVerifyError {
        PtrWorldVerifyError {
            item: Some(self.func.item),
            function: Some(self.name.as_str().to_owned()),
            detail: detail.into(),
        }
    }

    fn check_edge(
        &self,
        src: ComponentSummary,
        dst: ComponentSummary,
        why: &str,
    ) -> Result<(), PtrWorldVerifyError> {
        if !src.flows_into(dst) {
            return Err(self.err(format!(
                "monotonicity violation on {why}: {src:?} cannot flow into {dst:?}"
            )));
        }
        Ok(())
    }

    fn value_carries_ptr(&mut self, v: ValueId) -> bool {
        let table = self.table();
        self.func
            .ty(v)
            .is_some_and(|t| ty_may_carry_ptr(table, t, &mut self.memo))
    }

    fn check_scalar_only_pointee(
        &self,
        summary: ComponentSummary,
        ptr_ty: TypeId,
        label: &str,
    ) -> Result<(), PtrWorldVerifyError> {
        if summary.scalar_only_raw_alloc {
            if let Some(pt) = value::pointee_of(self.table(), ptr_ty) {
                if !ty_is_numeric_raw_u8_pointee(self.table(), pt) {
                    return Err(self.err(format!(
                        "scalar_only_raw_alloc {label} with non-numeric pointee {pt:?}"
                    )));
                }
            }
        }
        Ok(())
    }

    fn verify(&mut self) -> Result<(), PtrWorldVerifyError> {
        self.verify_params()?;
        self.collect_cell_store_joins();

        let func = self.func;
        for (bid, block) in func.blocks.iter_enumerated() {
            if !self.reached.contains(&bid) {
                continue;
            }
            for (op_idx, op) in block.all_ops().enumerate() {
                self.verify_op(bid, op_idx, op)?;
            }
            self.verify_term(&block.term)?;
        }
        Ok(())
    }

    fn verify_params(&mut self) -> Result<(), PtrWorldVerifyError> {
        let func = self.func;
        for (pi, &param) in func.params().iter().enumerate() {
            if !self.value_carries_ptr(param) {
                continue;
            }
            if let Ok(idx) = u16::try_from(pi) {
                let pnode = PtrNode::FnParam {
                    item: func.item,
                    param_idx: idx,
                };
                if let Some(plan_s) = self.plan.node_summary(&pnode) {
                    let resolved = self.fn_world.summary_of(param);
                    self.check_edge(plan_s, resolved, "fn param entry")?;
                    self.check_edge(resolved, plan_s, "fn param plan dominance")?;
                }
            }
        }
        Ok(())
    }

    fn collect_cell_store_joins(&mut self) {
        let func = self.func;
        for (bid, block) in func.blocks.iter_enumerated() {
            if !self.reached.contains(&bid) {
                continue;
            }
            for op in block.all_ops() {
                if let OpKind::CellStore { cell, v } = &op.kind {
                    if self.value_carries_ptr(*v) {
                        let vs = self.fn_world.summary_of(*v);
                        self.cell_store_join
                            .entry(*cell)
                            .and_modify(|s| {
                                let raw_u8 = s.scalar_only_raw_alloc || vs.scalar_only_raw_alloc;
                                *s = s.join(vs);
                                s.scalar_only_raw_alloc = raw_u8;
                            })
                            .or_insert(vs);
                    }
                }
            }
        }
    }

    fn verify_op(
        &mut self,
        bid: RBlockId,
        op_idx: usize,
        op: &Op,
    ) -> Result<(), PtrWorldVerifyError> {
        match &op.kind {
            OpKind::Const(tree) => self.verify_const(tree, op.result),
            OpKind::Copy(src) | OpKind::Move(src) => {
                if let Some(res) = op.result {
                    if self.value_carries_ptr(*src) {
                        self.check_edge(
                            self.fn_world.summary_of(*src),
                            self.fn_world.summary_of(res),
                            "Copy/Move",
                        )?;
                    }
                }
                Ok(())
            }
            OpKind::CellLoad(cell) => {
                if let (Some(res), Some(&cs)) = (op.result, self.cell_store_join.get(cell)) {
                    if self.value_carries_ptr(res) {
                        self.check_edge(cs, self.fn_world.summary_of(res), "CellStore->CellLoad")?;
                    }
                }
                Ok(())
            }
            OpKind::Aggregate {
                ty,
                variant,
                fields,
                ..
            } => self.verify_aggregate(*ty, *variant, fields, op.result),
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => self.verify_field_access(*base, *variant, *field, *v, true),
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                if let Some(res) = op.result {
                    self.verify_field_access(*base, *variant, *field, res, false)?;
                }
                Ok(())
            }
            OpKind::BorrowView { root, path, .. } => self.verify_view(true, root, path, op.result),
            OpKind::RawView { root, path, .. } => self.verify_view(false, root, path, op.result),
            OpKind::SliceView { ptr, .. } => self.verify_slice_view(*ptr, op.result),
            OpKind::Deref(ptr) => {
                if let Some(res) = op.result {
                    self.verify_pointee_access(*ptr, res, "deref", "deref loaded")?;
                }
                Ok(())
            }
            OpKind::StoreThrough { ptr, v } => {
                self.verify_pointee_access(*ptr, *v, "store", "store of")
            }
            OpKind::Binary { op: bop, l, .. } => {
                if *bop == BinaryOp::Offset {
                    if let Some(res) = op.result {
                        self.check_edge(
                            self.fn_world.summary_of(*l),
                            self.fn_world.summary_of(res),
                            "BinaryOp::Offset",
                        )?;
                    }
                }
                Ok(())
            }
            OpKind::Cast { kind, v, from, to } => self.verify_cast(kind, *v, *from, *to, op.result),
            OpKind::Call { .. } => self.verify_call(bid, op_idx, op),
            OpKind::Intrinsic { name, args, .. } => self.verify_intrinsic(*name, args, op.result),
            OpKind::Repeat { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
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

    fn verify_const(
        &mut self,
        tree: &ConstTree,
        result: Option<ValueId>,
    ) -> Result<(), PtrWorldVerifyError> {
        let Some(res) = result else { return Ok(()) };
        if !self.value_carries_ptr(res) || const_tree_is_pure_scalar(tree) {
            return Ok(());
        }
        let Some(root_ty) = self.func.ty(res) else {
            if self.fn_world.summary_of(res).world.is_world2_linear() {
                return Err(
                    self.err("non-scalar pointer Const without type classified World2Linear")
                );
            }
            return Ok(());
        };
        let table = self.table();
        let root_sum = self.fn_world.summary_of(res);
        let mut stack: Vec<(&ConstTree, TypeId, ComponentSummary, u8)> =
            vec![(tree, root_ty, root_sum, 0)];
        while let Some((cur_tree, cur_ty, sum, depth)) = stack.pop() {
            if !ty_may_carry_ptr(table, cur_ty, &mut self.memo)
                || const_tree_is_pure_scalar(cur_tree)
            {
                continue;
            }
            if depth > 24 {
                if sum.world.is_world2_linear() {
                    return Err(self.err("deep Const classified as World2Linear"));
                }
                continue;
            }
            let peeled = table.peeled(cur_ty);
            match cur_tree {
                ConstTree::ConstSlot { index, elements } => {
                    if sum.world.is_world2_linear() {
                        let ok = ty_is_thin_raw_ptr(table, cur_ty)
                            && value::pointee_of(table, cur_ty)
                                .and_then(|pt| {
                                    let (h, _, _) = const_slot_static_hash(table, pt, elements)?;
                                    if usize::try_from(*index).ok()? > elements.len() {
                                        return None;
                                    }
                                    let snode = PtrNode::Static { name_hash: h };
                                    self.plan
                                        .node_summary(&snode)
                                        .filter(|s| s.world.is_world2_linear())
                                })
                                .is_some();
                        if !ok {
                            return Err(self.err("ineligible ConstSlot classified as World2Linear"));
                        }
                    }
                }
                ConstTree::Global {
                    target: GlobalReference::Static(sref),
                    offset,
                } => {
                    if sum.world.is_world2_linear() {
                        let ok = *offset == 0
                            && ty_is_thin_raw_ptr(table, cur_ty)
                            && self.interns.str(sref.link_name).is_some_and(|sname| {
                                let snode = PtrNode::Static {
                                    name_hash: static_name_hash(sname),
                                };
                                self.plan
                                    .node_summary(&snode)
                                    .is_some_and(|s| s.world.is_world2_linear())
                            });
                        if !ok {
                            return Err(
                                self.err("ineligible Static Const classified as World2Linear")
                            );
                        }
                    }
                }
                ConstTree::StaticField { target: sref, path } => {
                    if sum.world.is_world2_linear() {
                        let ok = static_path_w2_byte_offset(table, cur_ty, path).is_some()
                            && self.interns.str(sref.link_name).is_some_and(|sname| {
                                let snode = PtrNode::Static {
                                    name_hash: static_name_hash(sname),
                                };
                                self.plan
                                    .node_summary(&snode)
                                    .is_some_and(|s| s.world.is_world2_linear())
                            });
                        if !ok {
                            return Err(
                                self.err("ineligible StaticField Const classified as World2Linear")
                            );
                        }
                    }
                }
                ConstTree::Aggregate(fields) => {
                    if let Some(desc) = table.get(cur_ty) {
                        if let Some(inner) = desc.js.transparent {
                            if let TypeKind::Adt {
                                kind:
                                    AdtKind::Struct {
                                        fields: sfields, ..
                                    },
                                ..
                            } = &desc.kind
                            {
                                if fields.len() == sfields.len() {
                                    if let Some(sub) = fields.get(inner.field.as_usize()) {
                                        stack.push((sub, inner.ty, sum, depth + 1));
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(pf) = single_ptr_field_tuple(table, peeled, &mut self.memo) {
                        if let Some(TypeKind::Tuple(elems)) = table.get(peeled).map(|d| &d.kind) {
                            if let (Some(ftree), Some(&fty)) =
                                (fields.get(pf as usize), elems.get(pf as usize))
                            {
                                stack.push((ftree, fty, sum, depth + 1));
                                continue;
                            }
                        }
                    }
                    match table.get(peeled).map(|d| &d.kind) {
                        Some(TypeKind::Adt {
                            kind:
                                AdtKind::Struct {
                                    fields: sfields, ..
                                },
                            ..
                        }) if fields.len() == sfields.len() => {
                            for (fi, (ftree, sf)) in fields.iter().zip(sfields).enumerate() {
                                if !ty_may_carry_ptr(table, sf.ty, &mut self.memo) {
                                    continue;
                                }
                                let fsum = field_node_for_type(table, peeled, None, fi as u32)
                                    .and_then(|n| self.plan.node_summary(&n))
                                    .unwrap_or(sum);
                                stack.push((ftree, sf.ty, fsum, depth + 1));
                            }
                        }
                        Some(TypeKind::Tuple(elems)) if fields.len() == elems.len() => {
                            for (fi, (ftree, &fty)) in fields.iter().zip(elems).enumerate() {
                                if !ty_may_carry_ptr(table, fty, &mut self.memo) {
                                    continue;
                                }
                                let fsum = field_node_for_type(table, peeled, None, fi as u32)
                                    .and_then(|n| self.plan.node_summary(&n))
                                    .unwrap_or(sum);
                                stack.push((ftree, fty, fsum, depth + 1));
                            }
                        }
                        Some(TypeKind::Array { element, .. }) => {
                            if ty_may_carry_ptr(table, *element, &mut self.memo) {
                                let fsum = field_node_for_type(table, peeled, None, 0)
                                    .and_then(|n| self.plan.node_summary(&n))
                                    .unwrap_or(sum);
                                for ftree in fields {
                                    stack.push((ftree, *element, fsum, depth + 1));
                                }
                            }
                        }
                        _ => {
                            if sum.world.is_world2_linear() {
                                return Err(
                                    self.err("non-scalar pointer Const classified as World2Linear")
                                );
                            }
                        }
                    }
                }
                ConstTree::Variant { variant, fields } => {
                    let var_idx = variant.as_u32();
                    if let Some(TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    }) = table.get(peeled).map(|d| &d.kind)
                    {
                        if let Some(vdesc) = variants.get(VariantIdx(var_idx)) {
                            if fields.len() == vdesc.fields.len() {
                                if let Some((pv, pf)) =
                                    single_ptr_field_enum(table, peeled, &mut self.memo)
                                {
                                    if pv == var_idx {
                                        if let (Some(ftree), Some(sf)) = (
                                            fields.get(pf as usize),
                                            vdesc.fields.get(FieldIdx(pf)),
                                        ) {
                                            stack.push((ftree, sf.ty, sum, depth + 1));
                                        }
                                    }
                                    continue;
                                }
                                for (fi, (ftree, sf)) in
                                    fields.iter().zip(&vdesc.fields).enumerate()
                                {
                                    if !ty_may_carry_ptr(table, sf.ty, &mut self.memo) {
                                        continue;
                                    }
                                    let fsum = field_node_for_type(
                                        table,
                                        peeled,
                                        Some(var_idx),
                                        fi as u32,
                                    )
                                    .and_then(|n| self.plan.node_summary(&n))
                                    .unwrap_or(sum);
                                    stack.push((ftree, sf.ty, fsum, depth + 1));
                                }
                                continue;
                            }
                        }
                    }
                    if sum.world.is_world2_linear() {
                        return Err(self.err("non-scalar pointer Const classified as World2Linear"));
                    }
                }
                ConstTree::Unit
                | ConstTree::Scalar { .. }
                | ConstTree::Address(_)
                | ConstTree::Str(_)
                | ConstTree::Reference(_)
                | ConstTree::Slice(_)
                | ConstTree::SliceAddress { .. }
                | ConstTree::Dyn { .. }
                | ConstTree::StaticSlice { .. }
                | ConstTree::Global {
                    target: GlobalReference::Function(_) | GlobalReference::Type(_),
                    ..
                } => {
                    if sum.world.is_world2_linear() {
                        return Err(self.err("non-scalar pointer Const classified as World2Linear"));
                    }
                }
            }
        }
        Ok(())
    }

    fn verify_aggregate(
        &mut self,
        ty: TypeId,
        variant: u32,
        fields: &[ValueId],
        result: Option<ValueId>,
    ) -> Result<(), PtrWorldVerifyError> {
        let table = self.table();
        let peeled = table.peeled(ty);
        let is_ptr_or_ref_agg = matches!(
            table.get(peeled).map(|d| &d.kind),
            Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
        );
        if is_ptr_or_ref_agg {
            if let Some(res) = result {
                let rs = self.fn_world.summary_of(res);
                let mut checked = false;
                for &fv in fields {
                    if self.value_carries_ptr(fv) {
                        self.check_edge(self.fn_world.summary_of(fv), rs, "RawPointer Aggregate")?;
                        checked = true;
                    }
                }
                if !checked {
                    if let Some(&first) = fields.first() {
                        self.check_edge(
                            self.fn_world.summary_of(first),
                            rs,
                            "RawPointer Aggregate",
                        )?;
                    }
                }
                if matches!(
                    table.get(peeled).map(|d| &d.kind),
                    Some(TypeKind::RawPointer { .. })
                ) {
                    if let Some(rty) = self.func.ty(res) {
                        if rs.world.is_world2_linear()
                            && !ty_is_thin_raw_ptr(table, rty)
                            && !ty_is_w2_byte_slice_raw_ptr(table, rty)
                        {
                            return Err(self.err("World2Linear fat RawPointer Aggregate"));
                        }
                        self.check_scalar_only_pointee(rs, rty, "RawPointer Aggregate")?;
                    }
                }
            }
            return Ok(());
        }

        if let Some(ptr_field) = single_ptr_field_tuple(table, peeled, &mut self.memo) {
            if let (Some(&fv), Some(res)) = (fields.get(ptr_field as usize), result) {
                self.check_edge(
                    self.fn_world.summary_of(fv),
                    self.fn_world.summary_of(res),
                    "single-ptr Tuple Aggregate",
                )?;
            }
            return Ok(());
        }

        if let Some((ptr_var, ptr_field)) = single_ptr_field_enum(table, peeled, &mut self.memo) {
            if variant == ptr_var {
                if let (Some(&fv), Some(res)) = (fields.get(ptr_field as usize), result) {
                    self.check_edge(
                        self.fn_world.summary_of(fv),
                        self.fn_world.summary_of(res),
                        "single-ptr Enum Aggregate",
                    )?;
                }
            }
            return Ok(());
        }

        let var_opt = match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            }) => Some(variant),
            _ => None,
        };
        for (fi, &fv) in fields.iter().enumerate() {
            if !self.value_carries_ptr(fv) {
                continue;
            }
            if let Some(fnode) = field_node_for_type(table, peeled, var_opt, fi as u32) {
                if let Some(fs) = self.plan.node_summary(&fnode) {
                    self.check_edge(self.fn_world.summary_of(fv), fs, "Aggregate field store")?;
                }
            }
        }
        Ok(())
    }

    fn verify_field_access(
        &mut self,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
        val: ValueId,
        is_store: bool,
    ) -> Result<(), PtrWorldVerifyError> {
        if !self.value_carries_ptr(val) {
            return Ok(());
        }
        let Some(bty) = self.func.ty(base) else {
            return Ok(());
        };
        let table = self.table();
        let peeled_bty = table.peeled(bty);
        if matches!(
            table.get(peeled_bty).map(|d| &d.kind),
            Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
        ) {
            if is_store {
                self.check_edge(
                    self.fn_world.summary_of(val),
                    self.fn_world.summary_of(base),
                    "transparent pointer SetField",
                )?;
            } else {
                self.check_edge(
                    self.fn_world.summary_of(base),
                    self.fn_world.summary_of(val),
                    "transparent pointer Field",
                )?;
            }
        } else if single_ptr_field_tuple(table, bty, &mut self.memo) == Some(field) {
            if is_store {
                self.check_edge(
                    self.fn_world.summary_of(val),
                    self.fn_world.summary_of(base),
                    "single-ptr Tuple SetField",
                )?;
            } else {
                self.check_edge(
                    self.fn_world.summary_of(base),
                    self.fn_world.summary_of(val),
                    "single-ptr Tuple Field",
                )?;
            }
        } else if let Some((pv, pf)) = single_ptr_field_enum(table, bty, &mut self.memo) {
            if variant == Some(pv) && field == pf {
                if is_store {
                    self.check_edge(
                        self.fn_world.summary_of(val),
                        self.fn_world.summary_of(base),
                        "single-ptr Enum SetField",
                    )?;
                } else {
                    self.check_edge(
                        self.fn_world.summary_of(base),
                        self.fn_world.summary_of(val),
                        "single-ptr Enum Field",
                    )?;
                }
            }
        } else if let Some(fnode) = field_node_for_type(table, bty, variant, field) {
            if let Some(fs) = self.plan.node_summary(&fnode) {
                if is_store {
                    self.check_edge(self.fn_world.summary_of(val), fs, "SetField store")?;
                } else {
                    self.check_edge(fs, self.fn_world.summary_of(val), "Field load")?;
                }
            }
        }
        Ok(())
    }

    fn verify_view(
        &self,
        is_borrow: bool,
        root: &Root,
        path: &[Proj],
        result: Option<ValueId>,
    ) -> Result<(), PtrWorldVerifyError> {
        let Some(res) = result else { return Ok(()) };
        let rs = self.fn_world.summary_of(res);
        let has_deref = path.iter().any(|p| matches!(p, Proj::Deref));
        if has_deref {
            if let Root::Value(v) = root {
                self.check_edge(self.fn_world.summary_of(*v), rs, "Borrow/RawView deref")?;
            }
            let root_ty = match root {
                Root::Value(v) => self.func.ty(*v),
                Root::Cell(c) => self.func.cells.get(*c).map(|cd| cd.ty),
            };
            let w2_scalar_borrow = is_borrow
                && path == [Proj::Deref]
                && (self
                    .func
                    .ty(res)
                    .is_some_and(|rty| is_w2_direct_scalar_ref(self.table(), rty))
                    || is_w2_metadata_or_addr_only_byte_slice_ref(
                        self.func,
                        self.interns,
                        self.table(),
                        res,
                    ));
            let w2_field_view = root_ty.is_some_and(|rt| {
                verify_w2_deref_field_view_safe(
                    self.table(),
                    rt,
                    path,
                    is_borrow,
                    self.func.ty(res),
                )
            });
            if ((is_borrow && !w2_scalar_borrow) || path.len() > 1)
                && !w2_field_view
                && rs.world.is_world2_linear()
            {
                return Err(self.err("BorrowView on deref classified as World2Linear"));
            }
            if path.len() > 1
                && rs.scalar_only_raw_alloc
                && !root_ty.is_some_and(|rt| {
                    deref_view_is_numeric_raw_u8_safe(self.table(), rt, path, self.func.ty(res))
                })
            {
                return Err(self.err(
                    "scalar_only_raw_alloc Borrow/RawView with nested field/index projection",
                ));
            }
        } else if rs.world.is_world2_linear() {
            return Err(self.err("stack Borrow/RawView source classified as World2Linear"));
        }
        Ok(())
    }

    fn verify_slice_view(
        &self,
        ptr: ValueId,
        result: Option<ValueId>,
    ) -> Result<(), PtrWorldVerifyError> {
        let Some(res) = result else { return Ok(()) };
        let ps = self.fn_world.summary_of(ptr);
        let rs = self.fn_world.summary_of(res);
        self.check_edge(ps, rs, "SliceView")?;
        if rs.world.is_world2_linear()
            && !self
                .func
                .ty(res)
                .is_some_and(|rty| ty_is_w2_byte_slice_raw_ptr(self.table(), rty))
        {
            return Err(self.err("non-byte-raw SliceView classified as World2Linear"));
        }
        if let Some(rty) = self.func.ty(res) {
            self.check_scalar_only_pointee(rs, rty, "SliceView")?;
        }
        Ok(())
    }

    fn verify_pointee_access(
        &self,
        ptr: ValueId,
        val: ValueId,
        op_label: &str,
        thin_ptr_label: &str,
    ) -> Result<(), PtrWorldVerifyError> {
        let ps = self.fn_world.summary_of(ptr);
        let Some(vty) = self.func.ty(val) else {
            return Ok(());
        };
        let table = self.table();
        if ps.world.is_world2_linear() {
            if !ty_is_linear_storable_pointee(table, vty) {
                return Err(self.err(format!(
                    "World2Linear {op_label} of non-linear pointee {vty:?}"
                )));
            }
            if ty_is_thin_raw_ptr(table, vty)
                && !self.fn_world.summary_of(val).world.is_world2_linear()
            {
                return Err(self.err(format!(
                    "World2Linear {thin_ptr_label} non-World2Linear thin pointer {vty:?}"
                )));
            }
        }
        if ps.scalar_only_raw_alloc && !ty_is_numeric_raw_u8_pointee(table, vty) {
            return Err(self.err(format!(
                "scalar_only_raw_alloc {op_label} of non-numeric pointee {vty:?}"
            )));
        }
        Ok(())
    }

    fn verify_cast(
        &self,
        kind: &CastKind,
        v: ValueId,
        from: TypeId,
        to: TypeId,
        result: Option<ValueId>,
    ) -> Result<(), PtrWorldVerifyError> {
        let Some(res) = result else { return Ok(()) };
        let table = self.table();
        let rs = self.fn_world.summary_of(res);
        match kind {
            CastKind::PointerWithExposedProvenance => {
                if !rs.has_int_to_ptr {
                    return Err(self.err("PointerWithExposedProvenance missing has_int_to_ptr"));
                }
                if (self.plan.any_world2_linear || self.plan.config.world2_mode.is_all_raw())
                    && !rs.world.is_world2_linear()
                    && !rs.world.needs_w2_guard()
                {
                    return Err(self.err(
                        "PointerWithExposedProvenance missing needs_w2_guard while World-2 is active",
                    ));
                }
                if !rs.world.is_world2_linear()
                    && (rs.byte_view as u8) < (self.plan.config.global_byte_view as u8)
                {
                    return Err(self.err(
                        "PointerWithExposedProvenance byte_view narrower than global_byte_view",
                    ));
                }
            }
            CastKind::PtrToPtr
            | CastKind::PointerCoercion
            | CastKind::Subtype
            | CastKind::DynUpcast { .. }
            | CastKind::Transmute => {
                if is_direct_ptr_or_ref(table, from) && is_direct_ptr_or_ref(table, to) {
                    self.check_edge(self.fn_world.summary_of(v), rs, "ptr Cast")?;
                    if rs.scalar_only_raw_alloc {
                        if let (Some(fpt), Some(tpt)) =
                            (value::pointee_of(table, from), value::pointee_of(table, to))
                        {
                            if !ty_is_numeric_raw_u8_pointee(table, fpt)
                                || !ty_is_numeric_raw_u8_pointee(table, tpt)
                            {
                                return Err(self.err(format!(
                                    "scalar_only_raw_alloc ptr cast between non-numeric pointees {fpt:?} -> {tpt:?}"
                                )));
                            }
                        }
                    }
                }
            }
            CastKind::PointerExposeProvenance
            | CastKind::IntToInt
            | CastKind::FloatToInt
            | CastKind::FloatToFloat
            | CastKind::IntToFloat
            | CastKind::FnPtrToPtr => {}
        }
        Ok(())
    }

    fn verify_call(
        &mut self,
        bid: RBlockId,
        op_idx: usize,
        op: &Op,
    ) -> Result<(), PtrWorldVerifyError> {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return Ok(());
        };
        if self
            .skip
            .call_is_intercepted(op, self.func, self.interns, self.items)
        {
            return Ok(());
        }
        if let Some(alloc_kind) = classify_raw_alloc_call(callee, self.interns, args.len()) {
            return self.verify_raw_alloc_call((bid, op_idx), alloc_kind, args, op.result);
        }
        if matches!(semantic, CallSemantic::RawParts) {
            if let (Some(&a0), Some(res)) = (args.first(), op.result) {
                let rs = self.fn_world.summary_of(res);
                self.check_edge(self.fn_world.summary_of(a0), rs, "RawParts")?;
                if let Some(rty) = self.func.ty(res) {
                    self.check_scalar_only_pointee(rs, rty, "RawParts")?;
                }
            }
            return Ok(());
        }
        if matches!(semantic, CallSemantic::Host(_)) {
            return self.verify_host_call(args, op.result);
        }
        if let RCallee::Direct {
            item: callee_id, ..
        } = callee
        {
            self.verify_direct_call(*callee_id, args, op.result)?;
        }
        Ok(())
    }

    fn verify_raw_alloc_call(
        &self,
        site: (RBlockId, usize),
        alloc_kind: RawAllocOpKind,
        args: &[ValueId],
        result: Option<ValueId>,
    ) -> Result<(), PtrWorldVerifyError> {
        let (bid, op_idx) = site;
        match alloc_kind {
            RawAllocOpKind::Alloc | RawAllocOpKind::AllocZeroed => {
                if let Some(res) = result {
                    let rs = self.fn_world.summary_of(res);
                    if !rs.may_be_raw_alloc {
                        return Err(self.err(format!(
                            "raw alloc at {:?}#{} missing may_be_raw_alloc",
                            bid, op_idx
                        )));
                    }
                    let site_node = PtrNode::AllocSite {
                        item: self.func.item,
                        block: bid.index() as u32,
                        op_idx: op_idx as u32,
                    };
                    if let Some(plan_s) = self.plan.node_summary(&site_node) {
                        if !plan_s.may_be_raw_alloc {
                            return Err(self.err(format!(
                                "AllocSite node {:?}#{} missing may_be_raw_alloc in plan",
                                bid, op_idx
                            )));
                        }
                        self.check_edge(plan_s, rs, "AllocSite->result")?;
                        self.check_edge(rs, plan_s, "AllocSite plan dominance")?;
                    }
                }
            }
            RawAllocOpKind::Realloc => {
                if let (Some(&p_arg), Some(res)) = (args.first(), result) {
                    self.check_edge(
                        self.fn_world.summary_of(p_arg),
                        self.fn_world.summary_of(res),
                        "realloc ptr->result",
                    )?;
                }
            }
            RawAllocOpKind::Dealloc => {}
        }
        Ok(())
    }

    fn verify_host_call(
        &mut self,
        args: &[ValueId],
        result: Option<ValueId>,
    ) -> Result<(), PtrWorldVerifyError> {
        for &arg in args {
            if self.value_carries_ptr(arg) && self.fn_world.summary_of(arg).world.is_world2_linear()
            {
                return Err(self.err("Host call arg classified as World2Linear"));
            }
        }
        if let Some(res) = result {
            if self.value_carries_ptr(res) && self.fn_world.summary_of(res).world.is_world2_linear()
            {
                return Err(self.err("Host call result classified as World2Linear"));
            }
        }
        Ok(())
    }

    fn verify_direct_call(
        &mut self,
        callee_id: ItemId,
        args: &[ValueId],
        result: Option<ValueId>,
    ) -> Result<(), PtrWorldVerifyError> {
        for (ai, &arg) in args.iter().enumerate() {
            if !self.value_carries_ptr(arg) {
                continue;
            }
            if let Ok(idx) = u16::try_from(ai) {
                let pnode = PtrNode::FnParam {
                    item: callee_id,
                    param_idx: idx,
                };
                if let Some(callee_s) = self.plan.node_summary(&pnode) {
                    self.check_edge(
                        self.fn_world.summary_of(arg),
                        callee_s,
                        "direct call arg->FnParam",
                    )?;
                }
            }
        }
        if let Some(res) = result {
            if self.value_carries_ptr(res) {
                let rnode = PtrNode::FnRet { item: callee_id };
                if let Some(ret_s) = self.plan.node_summary(&rnode) {
                    self.check_edge(
                        ret_s,
                        self.fn_world.summary_of(res),
                        "direct call FnRet->result",
                    )?;
                }
            }
        }
        Ok(())
    }

    fn verify_intrinsic(
        &mut self,
        name: StrId,
        args: &[ValueId],
        result: Option<ValueId>,
    ) -> Result<(), PtrWorldVerifyError> {
        let iname = self.interns.str(name).unwrap_or("");
        match iname {
            "offset" | "arith_offset" | "ptr_mask" => {
                if let (Some(&p), Some(res)) = (args.first(), result) {
                    self.check_edge(
                        self.fn_world.summary_of(p),
                        self.fn_world.summary_of(res),
                        iname,
                    )?;
                }
            }
            "read_via_copy" => {
                if let (Some(&ptr), Some(res)) = (args.first(), result) {
                    self.verify_pointee_access(ptr, res, "read_via_copy", "read_via_copy loaded")?;
                }
            }
            "write_via_move" => {
                if let (Some(&ptr), Some(&val)) = (args.first(), args.get(1)) {
                    self.verify_pointee_access(
                        ptr,
                        val,
                        "write_via_move",
                        "write_via_move stored",
                    )?;
                }
            }
            "copy" | "copy_nonoverlapping" => {
                if let (Some(&src), Some(&dst)) = (args.first(), args.get(1)) {
                    let ss = self.fn_world.summary_of(src);
                    let ds = self.fn_world.summary_of(dst);
                    let table = self.table();
                    let sty = self.func.ty(src).and_then(|t| value::pointee_of(table, t));
                    let linear_ptr_free = sty.is_some_and(|pt| {
                        ty_is_linear_storable_pointee(table, pt)
                            && !ty_may_carry_ptr(table, pt, &mut self.memo)
                    });
                    if !linear_ptr_free {
                        self.check_edge(ss, ds, iname)?;
                        self.check_edge(ds, ss, iname)?;
                    }
                    if ss.world.is_world2_linear() || ds.world.is_world2_linear() {
                        if let Some(pt) = sty {
                            if !ty_is_linear_storable_pointee(table, pt) {
                                return Err(self.err(format!(
                                    "World2Linear {iname} of non-linear pointee {pt:?}"
                                )));
                            }
                        }
                    }
                }
            }
            "typed_swap_nonoverlapping" => {
                if let (Some(&src), Some(&dst)) = (args.first(), args.get(1)) {
                    let ss = self.fn_world.summary_of(src);
                    let ds = self.fn_world.summary_of(dst);
                    self.check_edge(ss, ds, "typed_swap_nonoverlapping")?;
                    self.check_edge(ds, ss, "typed_swap_nonoverlapping")?;
                    if ss.world.is_world2_linear() || ds.world.is_world2_linear() {
                        match self
                            .func
                            .ty(src)
                            .and_then(|t| value::pointee_of(self.table(), t))
                        {
                            Some(pt) if ty_is_linear_storable_pointee(self.table(), pt) => {}
                            other => {
                                return Err(self.err(format!(
                                    "World2Linear typed_swap_nonoverlapping of non-linear pointee {other:?}"
                                )));
                            }
                        }
                    }
                    if ss.scalar_only_raw_alloc || ds.scalar_only_raw_alloc {
                        if let Some(pt) = self
                            .func
                            .ty(src)
                            .and_then(|t| value::pointee_of(self.table(), t))
                        {
                            if !ty_is_numeric_raw_u8_pointee(self.table(), pt) {
                                return Err(self.err(format!(
                                    "scalar_only_raw_alloc typed_swap_nonoverlapping of non-numeric pointee {pt:?}"
                                )));
                            }
                        }
                    }
                }
            }
            "ptr_metadata" | "size_of_val" | "align_of_val" | "min_align_of_val" => {
                if let Some(&p) = args.first() {
                    let ps = self.fn_world.summary_of(p);
                    if ps.world.is_world2_linear() {
                        let w2_ok = self.func.ty(p).is_some_and(|pty| {
                            let tp = self.table().peeled(pty);
                            ty_is_thin_raw_ptr(self.table(), tp)
                                || ty_is_w2_byte_slice_raw_ptr(self.table(), tp)
                                || matches!(
                                    self.table().get(tp).map(|d| &d.kind),
                                    Some(TypeKind::Reference { pointee, .. })
                                        if matches!(
                                            self.table().get(self.table().peeled(*pointee)).map(|d| &d.kind),
                                            Some(TypeKind::Slice(elem)) if is_byte_scalar_ty(self.table(), *elem)
                                        )
                                )
                        });
                        if !w2_ok {
                            return Err(
                                self.err("World2Linear ptr_metadata on unsupported pointer type")
                            );
                        }
                    }
                }
            }
            "aggregate_raw_ptr" => {
                if let (Some(&data), Some(res)) = (args.first(), result) {
                    let rs = self.fn_world.summary_of(res);
                    self.check_edge(self.fn_world.summary_of(data), rs, "aggregate_raw_ptr")?;
                    if let Some(rty) = self.func.ty(res) {
                        if rs.world.is_world2_linear()
                            && !ty_is_thin_raw_ptr(self.table(), rty)
                            && !ty_is_w2_byte_slice_raw_ptr(self.table(), rty)
                        {
                            return Err(self.err("World2Linear fat non-byte aggregate_raw_ptr"));
                        }
                        self.check_scalar_only_pointee(rs, rty, "aggregate_raw_ptr")?;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn verify_term(&mut self, term: &RTerm) -> Result<(), PtrWorldVerifyError> {
        if let RTerm::Return(Some(v)) = term {
            if self.value_carries_ptr(*v) {
                let rnode = PtrNode::FnRet {
                    item: self.func.item,
                };
                if let Some(ret_s) = self.plan.node_summary(&rnode) {
                    self.check_edge(self.fn_world.summary_of(*v), ret_s, "Return->FnRet")?;
                }
            }
        }

        let mut phi_err: Option<PtrWorldVerifyError> = None;
        let func = self.func;
        term.for_each_target(|target| {
            if phi_err.is_some() {
                return;
            }
            let Some(dst_block) = func.blocks.get(target.block) else {
                return;
            };
            for (&arg, &param) in target.args.iter().zip(dst_block.params.iter()) {
                if self.value_carries_ptr(param) {
                    let a_s = self.fn_world.summary_of(arg);
                    let p_s = self.fn_world.summary_of(param);
                    if !a_s.flows_into(p_s) {
                        phi_err = Some(self.err(format!(
                            "phi edge monotonicity violation: {a_s:?} cannot flow into {p_s:?}"
                        )));
                        return;
                    }
                }
            }
        });
        if let Some(e) = phi_err {
            return Err(e);
        }
        Ok(())
    }
}

fn verify_w2_deref_field_view_safe(
    table: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    is_borrow: bool,
    res_ty: Option<TypeId>,
) -> bool {
    if path.len() <= 1 || !matches!(path.first(), Some(Proj::Deref)) {
        return false;
    }
    let Some(mut cur_ty) = value::pointee_of(table, root_ty) else {
        return false;
    };
    if !ty_is_linear_storable_pointee(table, cur_ty) {
        return false;
    }
    for proj in &path[1..] {
        match proj {
            Proj::Field { field, ty } => {
                if table.field(cur_ty, None, FieldIdx(*field)).is_none() {
                    return false;
                }
                if !ty_is_linear_storable_pointee(table, *ty) {
                    return false;
                }
                cur_ty = *ty;
            }
            Proj::Deref
            | Proj::Index(_)
            | Proj::ConstantIndex { .. }
            | Proj::Subslice { .. }
            | Proj::Downcast { .. } => return false,
        }
    }
    let Some(rty) = res_ty else {
        return false;
    };
    if is_borrow {
        is_w2_direct_scalar_ref(table, rty)
    } else {
        ty_is_thin_raw_ptr(table, rty)
    }
}
