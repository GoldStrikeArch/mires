//! Read-only slice and iterator closure collector over whole-program `FlatI64ArrayPlan`
//! interleaved `Int32Array(2 * N)` buffers.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{
    BlockTarget, CellId, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId,
};
use mires_object::jir::semantic::{BinaryOp, CastKind, DropGlue, UnaryOp};
use mires_object::jir::types::{AdtKind, IntRepr, TypeId, TypeKind, TypeTable};

use crate::plan::flat_i64_array::FlatI64ArrayInfo;

use super::super::super::value;
use super::{
    classify_array_elem_path, const_offset_i128, const_usize_index, ElemPtrOrigin,
    PairArrayAnalyzeCx, RawArrayStep,
};

const MAX_FLAT_SLICE_WRAPPER_DEPTH: usize = 4;

#[derive(Clone, Debug, Eq, PartialEq)]
enum FlatReadOnlySliceRole {
    Slice,
    BaseElemPtr,
    OffsetElemPtr,
    Wrapper(BTreeMap<u32, FlatReadOnlySliceRole>),
    WrapperRef(BTreeMap<u32, FlatReadOnlySliceRole>),
    ElemPtrFieldRef,
    SliceFieldRef,
}

impl FlatReadOnlySliceRole {
    fn is_elem_ptr(&self) -> bool {
        matches!(self, Self::BaseElemPtr | Self::OffsetElemPtr)
    }

    fn wrapper_depth(&self) -> usize {
        match self {
            Self::Wrapper(fields) | Self::WrapperRef(fields) => {
                1 + fields.values().map(Self::wrapper_depth).max().unwrap_or(0)
            }
            _ => 0,
        }
    }

    fn promote_for_wrapper_or_phi(&self) -> Self {
        match self {
            Self::BaseElemPtr => Self::OffsetElemPtr,
            Self::Wrapper(fields) => Self::Wrapper(
                fields
                    .iter()
                    .map(|(&k, r)| (k, r.promote_for_wrapper_or_phi()))
                    .collect(),
            ),
            Self::WrapperRef(fields) => Self::WrapperRef(
                fields
                    .iter()
                    .map(|(&k, r)| (k, r.promote_for_wrapper_or_phi()))
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    fn merge(&self, incoming: &Self) -> Option<(Self, bool)> {
        if self == incoming {
            return Some((self.clone(), false));
        }
        match (self, incoming) {
            (Self::BaseElemPtr, Self::OffsetElemPtr) => Some((Self::OffsetElemPtr, true)),
            (Self::OffsetElemPtr, Self::BaseElemPtr) => Some((Self::OffsetElemPtr, false)),
            (Self::Wrapper(a), Self::Wrapper(b)) => {
                let (merged, changed) = merge_flat_role_maps(a, b)?;
                Some((Self::Wrapper(merged), changed))
            }
            (Self::WrapperRef(a), Self::WrapperRef(b)) => {
                let (merged, changed) = merge_flat_role_maps(a, b)?;
                Some((Self::WrapperRef(merged), changed))
            }
            _ => None,
        }
    }

    fn compatible_exact(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Slice, Self::Slice)
            | (Self::BaseElemPtr | Self::OffsetElemPtr, Self::BaseElemPtr | Self::OffsetElemPtr)
            | (Self::ElemPtrFieldRef, Self::ElemPtrFieldRef)
            | (Self::SliceFieldRef, Self::SliceFieldRef) => true,
            (Self::Wrapper(a), Self::Wrapper(b)) | (Self::WrapperRef(a), Self::WrapperRef(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .all(|(k, ra)| b.get(k).is_some_and(|rb| ra.compatible_exact(rb)))
            }
            _ => false,
        }
    }
}

fn merge_flat_role_maps(
    existing: &BTreeMap<u32, FlatReadOnlySliceRole>,
    incoming: &BTreeMap<u32, FlatReadOnlySliceRole>,
) -> Option<(BTreeMap<u32, FlatReadOnlySliceRole>, bool)> {
    let mut out = existing.clone();
    let mut changed = false;
    for (&k, inc) in incoming {
        match out.get(&k) {
            Some(cur) => {
                let (merged, c) = cur.merge(inc)?;
                if c {
                    out.insert(k, merged);
                    changed = true;
                }
            }
            None => {
                out.insert(k, inc.promote_for_wrapper_or_phi());
                changed = true;
            }
        }
    }
    Some((out, changed))
}

pub(super) struct FlatReadOnlySliceClosure {
    pub(super) slice_vals: BTreeSet<ValueId>,
    pub(super) dead_field_refs: BTreeSet<ValueId>,
    pub(super) elem_ptrs: BTreeMap<ValueId, ElemPtrOrigin>,
    pub(super) must_materialize: BTreeSet<ValueId>,
    pub(super) ptr_diffs: Vec<(ValueId, ValueId, ValueId, bool)>,
    pub(super) ptr_cmps: Vec<(ValueId, BinaryOp, ValueId, ValueId)>,
    pub(super) access_count: usize,
}

pub(super) fn flat_is_mut_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { mutable: true, .. })
    )
}

fn flat_is_bool_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Bool)
    )
}

pub(super) fn flat_is_multi_field_wrapper_ty(table: &TypeTable, ty: TypeId) -> bool {
    if table.crosses_transparent_union(ty) || table.transparent_field(ty).is_some() {
        return false;
    }
    let Some(desc) = table.get(table.peeled(ty)) else {
        return false;
    };
    desc.js.is_indirect
        && !desc.layout.is_zst()
        && matches!(
            desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            } | TypeKind::Tuple(_)
        )
}

fn flat_is_scalar_slot_field_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(table.peeled(ty)) else {
        return false;
    };
    let TypeKind::Reference { pointee, .. } = desc.kind else {
        return false;
    };
    if table.crosses_transparent_union(pointee) {
        return false;
    }
    let Some(pt_desc) = table.get(table.peeled(pointee)) else {
        return false;
    };
    !pt_desc.js.is_indirect && !pt_desc.js.needs_clone && !pt_desc.layout.is_zst()
}

pub(super) fn flat_ptr_pointee_peeled(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let pointee = value::pointee_of(table, table.peeled(ty))?;
    if table.crosses_transparent_union(pointee) {
        return None;
    }
    Some(table.peeled(pointee))
}

fn flat_is_transparent_wrap(
    func: &Func,
    table: &TypeTable,
    ty: TypeId,
    fields: &[ValueId],
    v: ValueId,
) -> bool {
    if table.crosses_transparent_union(ty) {
        return false;
    }
    let Some(tf) = table.transparent_field(ty) else {
        return false;
    };
    let tf_idx = tf.field.as_usize();
    fields.get(tf_idx) == Some(&v)
        && fields
            .iter()
            .enumerate()
            .all(|(i, &f)| i == tf_idx || (f != v && table.is_zst(func.values[f].ty)))
}

fn flat_is_transparent_extract(
    func: &Func,
    table: &TypeTable,
    base: ValueId,
    variant: Option<u32>,
    field: u32,
) -> bool {
    if variant.is_some() {
        return false;
    }
    let base_ty = func.values[base].ty;
    !table.crosses_transparent_union(base_ty)
        && table
            .transparent_field(base_ty)
            .is_some_and(|tf| tf.field.as_u32() == field)
}

fn flat_is_transparent_field_on_ty(table: &TypeTable, ty: TypeId, field: u32) -> bool {
    !table.crosses_transparent_union(ty)
        && table
            .transparent_field(ty)
            .is_some_and(|tf| tf.field.as_u32() == field)
}

struct SliceCfgInfo {
    term_blocks: Vec<Vec<RBlockId>>,
    incoming_edges: Vec<Vec<RBlockId>>,
}

impl SliceCfgInfo {
    fn build(func: &Func) -> Self {
        let mut term_blocks: Vec<Vec<RBlockId>> = vec![Vec::new(); func.values.len()];
        let mut incoming_edges: Vec<Vec<RBlockId>> = vec![Vec::new(); func.blocks.len()];
        for (bi, block) in func.blocks.iter_enumerated() {
            block.term.for_each_use(|u| {
                if let Some(list) = term_blocks.get_mut(u.0 as usize) {
                    if list.last().copied() != Some(bi) {
                        list.push(bi);
                    }
                }
            });
            block.term.for_each_succ(|succ| {
                if let Some(preds) = incoming_edges.get_mut(succ.0 as usize) {
                    if !preds.contains(&bi) {
                        preds.push(bi);
                    }
                }
            });
        }
        Self {
            term_blocks,
            incoming_edges,
        }
    }
}

enum FlatSliceStep {
    Accepted,
    Unhandled,
    Rejected,
}

struct BorrowRoleOrigin<'a> {
    root_v: Option<ValueId>,
    start_ty: TypeId,
    start_role: &'a FlatReadOnlySliceRole,
    is_ref: bool,
}

struct FlatReadOnlySliceCollector<'a> {
    cx: &'a PairArrayAnalyzeCx<'a>,
    flat_info: FlatI64ArrayInfo,
    peeled_elem: TypeId,
    cfg: Option<SliceCfgInfo>,
    roles: BTreeMap<ValueId, FlatReadOnlySliceRole>,
    cell_roles: BTreeMap<CellId, FlatReadOnlySliceRole>,
    slice_vals: BTreeSet<ValueId>,
    dead_field_refs: BTreeSet<ValueId>,
    elem_ptrs: BTreeMap<ValueId, ElemPtrOrigin>,
    must_materialize: BTreeSet<ValueId>,
    queue: Vec<ValueId>,
    cell_queue: Vec<CellId>,
    pending_ptr_diffs: Vec<(ValueId, ValueId, ValueId, bool)>,
    pending_ptr_cmps: Vec<(ValueId, BinaryOp, ValueId, ValueId)>,
    pending_field_writes: Vec<(ValueId, u32, ValueId)>,
    pending_store_through_writes: Vec<(ValueId, ValueId)>,
    pending_cell_stores: Vec<(CellId, ValueId)>,
    pending_phis: Vec<(RBlockId, usize, ValueId)>,
    pub(super) access_count: usize,
}

impl<'a> FlatReadOnlySliceCollector<'a> {
    fn record_role(
        &mut self,
        res: ValueId,
        next_role: FlatReadOnlySliceRole,
        elem_origin: Option<ElemPtrOrigin>,
    ) -> Option<()> {
        match self.roles.get(&res) {
            Some(existing) => {
                let (merged, changed) = existing.merge(&next_role)?;
                if changed {
                    self.roles.insert(res, merged);
                    self.queue.push(res);
                }
                Some(())
            }
            None => {
                if matches!(next_role, FlatReadOnlySliceRole::Slice) {
                    self.slice_vals.insert(res);
                } else if matches!(next_role, FlatReadOnlySliceRole::SliceFieldRef) {
                    self.dead_field_refs.insert(res);
                } else if next_role.is_elem_ptr() {
                    self.elem_ptrs.insert(res, elem_origin?);
                }
                self.roles.insert(res, next_role);
                self.queue.push(res);
                Some(())
            }
        }
    }

    fn record_cell(&mut self, cell: CellId, next_role: FlatReadOnlySliceRole) -> Option<()> {
        let promoted = next_role.promote_for_wrapper_or_phi();
        match self.cell_roles.get(&cell) {
            Some(existing) => {
                let (merged, changed) = existing.merge(&promoted)?;
                if changed {
                    self.cell_roles.insert(cell, merged);
                    self.cell_queue.push(cell);
                }
                Some(())
            }
            None => {
                self.cell_roles.insert(cell, promoted);
                self.cell_queue.push(cell);
                Some(())
            }
        }
    }

    fn step_common(
        &mut self,
        v: ValueId,
        role: &FlatReadOnlySliceRole,
        next_elem_origin: Option<ElemPtrOrigin>,
        op: &Op,
    ) -> FlatSliceStep {
        match &op.kind {
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } if *r == v && path.is_empty() => FlatSliceStep::Accepted,
            OpKind::Copy(src) | OpKind::Move(src) if *src == v => match op.result {
                Some(res)
                    if self
                        .record_role(res, role.clone(), next_elem_origin)
                        .is_some() =>
                {
                    FlatSliceStep::Accepted
                }
                _ => FlatSliceStep::Rejected,
            },
            OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields,
            } if fields.contains(&v) => {
                if flat_is_transparent_wrap(self.cx.func, self.cx.table, *ty, fields, v)
                    && !flat_is_mut_ref_ty(self.cx.table, *ty)
                {
                    return match op.result {
                        Some(res)
                            if self
                                .record_role(res, role.clone(), next_elem_origin)
                                .is_some() =>
                        {
                            FlatSliceStep::Accepted
                        }
                        _ => FlatSliceStep::Rejected,
                    };
                }
                if !matches!(
                    role,
                    FlatReadOnlySliceRole::ElemPtrFieldRef | FlatReadOnlySliceRole::SliceFieldRef
                ) && role.wrapper_depth() < MAX_FLAT_SLICE_WRAPPER_DEPTH
                    && flat_is_multi_field_wrapper_ty(self.cx.table, *ty)
                {
                    let Some(res) = op.result else {
                        return FlatSliceStep::Rejected;
                    };
                    if role.is_elem_ptr() {
                        self.must_materialize.insert(v);
                    }
                    let elem_role = role.promote_for_wrapper_or_phi();
                    let mut map = BTreeMap::new();
                    for (idx, &fv) in fields.iter().enumerate() {
                        if fv == v {
                            map.insert(idx as u32, elem_role.clone());
                        }
                    }
                    return if self
                        .record_role(res, FlatReadOnlySliceRole::Wrapper(map), None)
                        .is_some()
                    {
                        FlatSliceStep::Accepted
                    } else {
                        FlatSliceStep::Rejected
                    };
                }
                FlatSliceStep::Rejected
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if *base == v
                && flat_is_transparent_extract(
                    self.cx.func,
                    self.cx.table,
                    *base,
                    *variant,
                    *field,
                ) =>
            {
                match op.result {
                    Some(res)
                        if (!matches!(
                            role,
                            FlatReadOnlySliceRole::Slice
                                | FlatReadOnlySliceRole::BaseElemPtr
                                | FlatReadOnlySliceRole::OffsetElemPtr
                        ) || !flat_is_mut_ref_ty(
                            self.cx.table,
                            self.cx.func.values[res].ty,
                        )) && self
                            .record_role(res, role.clone(), next_elem_origin)
                            .is_some() =>
                    {
                        FlatSliceStep::Accepted
                    }
                    _ => FlatSliceStep::Rejected,
                }
            }
            OpKind::CellStore { cell, v: src }
                if *src == v
                    && !matches!(
                        role,
                        FlatReadOnlySliceRole::ElemPtrFieldRef
                            | FlatReadOnlySliceRole::SliceFieldRef
                    ) =>
            {
                if role.is_elem_ptr() {
                    self.must_materialize.insert(v);
                }
                if self.record_cell(*cell, role.clone()).is_some() {
                    self.pending_cell_stores.push((*cell, v));
                    FlatSliceStep::Accepted
                } else {
                    FlatSliceStep::Rejected
                }
            }
            OpKind::SetField {
                base,
                variant: None,
                field,
                v: rhs,
            } if *rhs == v && *base != v => {
                if role.is_elem_ptr() {
                    self.must_materialize.insert(v);
                }
                self.pending_field_writes.push((*base, *field, v));
                FlatSliceStep::Accepted
            }
            OpKind::StoreThrough { ptr, v: rhs } if *rhs == v && *ptr != v => {
                if role.is_elem_ptr() {
                    self.must_materialize.insert(v);
                }
                self.pending_store_through_writes.push((*ptr, v));
                FlatSliceStep::Accepted
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[1] == v
                    && args[0] != v
                    && self.cx.interns.str(*name) == Some("write_via_move")
                    && op
                        .result
                        .is_none_or(|r| self.cx.table.is_zst(self.cx.func.values[r].ty)) =>
            {
                if role.is_elem_ptr() {
                    self.must_materialize.insert(v);
                }
                self.pending_store_through_writes.push((args[0], v));
                FlatSliceStep::Accepted
            }
            _ => FlatSliceStep::Unhandled,
        }
    }

    fn step_slice_cast_target(&mut self, to: TypeId, res: Option<ValueId>) -> Option<()> {
        let res = res?;
        if flat_is_mut_ref_ty(self.cx.table, to) {
            return None;
        }
        let to_pt = flat_ptr_pointee_peeled(self.cx.table, to)?;
        if matches!(
            self.cx.table.get(to_pt).map(|d| &d.kind),
            Some(TypeKind::Slice(el)) if self.cx.table.peeled(*el) == self.peeled_elem
        ) {
            self.record_role(res, FlatReadOnlySliceRole::Slice, None)
        } else if to_pt == self.peeled_elem {
            self.record_role(
                res,
                FlatReadOnlySliceRole::BaseElemPtr,
                Some(ElemPtrOrigin::Const(0)),
            )
        } else {
            None
        }
    }

    fn step_slice_borrow_path(
        &mut self,
        root_v: Option<ValueId>,
        path: &[Proj],
        op: &Op,
    ) -> Option<()> {
        let res = op.result?;
        let res_ty = self.cx.func.values[res].ty;
        if flat_is_mut_ref_ty(self.cx.table, res_ty) {
            return None;
        }
        let res_pt = flat_ptr_pointee_peeled(self.cx.table, res_ty)?;
        match path {
            [Proj::Deref] => {
                let is_slice = matches!(
                    self.cx.table.get(res_pt).map(|d| &d.kind),
                    Some(TypeKind::Slice(el)) if self.cx.table.peeled(*el) == self.peeled_elem
                );
                is_slice.then_some(())?;
                self.record_role(res, FlatReadOnlySliceRole::Slice, None)
            }
            [Proj::Deref, step] => {
                if res_pt != self.peeled_elem {
                    return None;
                }
                if let Proj::Index(idx_v) = *step {
                    if Some(idx_v) == root_v
                        || self.cx.table.int_repr(self.cx.func.values[idx_v].ty) != IntRepr::Number
                    {
                        return None;
                    }
                }
                let origin = match classify_array_elem_path(
                    self.cx.func,
                    self.cx.table,
                    self.cx.defs,
                    self.flat_info.elem_ty,
                    self.flat_info.len,
                    std::slice::from_ref(step),
                )? {
                    RawArrayStep::Const(k) => ElemPtrOrigin::Const(k),
                    RawArrayStep::Dynamic(idx_v) => ElemPtrOrigin::DynamicDirect(idx_v),
                };
                self.record_role(res, FlatReadOnlySliceRole::OffsetElemPtr, Some(origin))
            }
            _ => None,
        }
    }

    fn step_slice_use(&mut self, v: ValueId, op: &Op) -> Option<()> {
        match &op.kind {
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: uv,
                ..
            } if *uv == v => Some(()),
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v] && self.cx.interns.str(*name) == Some("ptr_metadata") =>
            {
                Some(())
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if *r == v => self.step_slice_borrow_path(Some(v), path, op),
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[0] == v
                    && args[1] != v
                    && self.cx.interns.str(*name) == Some("slice_get_unchecked") =>
            {
                let res = op.result?;
                let res_ty = self.cx.func.values[res].ty;
                if self.cx.table.int_repr(self.cx.func.values[args[1]].ty) != IntRepr::Number
                    || flat_is_mut_ref_ty(self.cx.table, res_ty)
                    || flat_ptr_pointee_peeled(self.cx.table, res_ty) != Some(self.peeled_elem)
                {
                    return None;
                }
                let origin = if let Some(k) =
                    const_usize_index(self.cx.func, self.cx.defs, args[1], self.flat_info.len)
                {
                    ElemPtrOrigin::Const(k)
                } else {
                    ElemPtrOrigin::DynamicDirect(args[1])
                };
                self.record_role(res, FlatReadOnlySliceRole::OffsetElemPtr, Some(origin))
            }
            OpKind::Cast {
                kind:
                    CastKind::Subtype
                    | CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Transmute,
                v: src,
                to,
                ..
            } if *src == v => self.step_slice_cast_target(*to, op.result),
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v]
                    && matches!(
                        self.cx.interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                let res = op.result?;
                self.step_slice_cast_target(self.cx.func.values[res].ty, Some(res))
            }
            _ => None,
        }
    }

    fn step_elem_offset(&mut self, base: ValueId, delta: ValueId, op: &Op) -> Option<()> {
        let res = op.result?;
        let res_ty = self.cx.func.values[res].ty;
        if self.cx.table.int_repr(self.cx.func.values[delta].ty) != IntRepr::Number
            || flat_is_mut_ref_ty(self.cx.table, res_ty)
            || flat_ptr_pointee_peeled(self.cx.table, res_ty) != Some(self.peeled_elem)
        {
            return None;
        }
        let origin = match self.elem_ptrs.get(&base).copied()? {
            ElemPtrOrigin::Const(c) => {
                if let Some(d) = const_offset_i128(self.cx.func, self.cx.table, self.cx.defs, delta)
                {
                    if let Ok(sum) = usize::try_from(c as i128 + d) {
                        if sum <= self.flat_info.len {
                            ElemPtrOrigin::Const(sum)
                        } else {
                            ElemPtrOrigin::Offset { base, delta }
                        }
                    } else {
                        ElemPtrOrigin::Offset { base, delta }
                    }
                } else if c == 0 {
                    ElemPtrOrigin::DynamicDirect(delta)
                } else {
                    ElemPtrOrigin::Offset { base, delta }
                }
            }
            _ => ElemPtrOrigin::Offset { base, delta },
        };
        self.record_role(res, FlatReadOnlySliceRole::OffsetElemPtr, Some(origin))
    }

    fn step_elem_use(
        &mut self,
        v: ValueId,
        role: &FlatReadOnlySliceRole,
        next_elem_origin: Option<ElemPtrOrigin>,
        op: &Op,
    ) -> Option<()> {
        match &op.kind {
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if *r == v && path.as_slice() == [Proj::Deref] => {
                let res = op.result?;
                let res_ty = self.cx.func.values[res].ty;
                if flat_is_mut_ref_ty(self.cx.table, res_ty)
                    || flat_ptr_pointee_peeled(self.cx.table, res_ty) != Some(self.peeled_elem)
                {
                    return None;
                }
                self.record_role(res, role.clone(), next_elem_origin)
            }
            OpKind::Cast {
                kind:
                    CastKind::Subtype
                    | CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Transmute,
                v: src,
                to,
                ..
            } if *src == v => {
                let res = op.result?;
                if flat_is_mut_ref_ty(self.cx.table, *to)
                    || flat_ptr_pointee_peeled(self.cx.table, *to) != Some(self.peeled_elem)
                {
                    return None;
                }
                self.record_role(res, role.clone(), next_elem_origin)
            }
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v]
                    && matches!(
                        self.cx.interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                let res = op.result?;
                let res_ty = self.cx.func.values[res].ty;
                if flat_is_mut_ref_ty(self.cx.table, res_ty)
                    || flat_ptr_pointee_peeled(self.cx.table, res_ty) != Some(self.peeled_elem)
                {
                    return None;
                }
                self.record_role(res, role.clone(), next_elem_origin)
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } if *l == v && *r != v => self.step_elem_offset(v, *r, op),
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[0] == v
                    && args[1] != v
                    && matches!(self.cx.interns.str(*name), Some("offset" | "arith_offset")) =>
            {
                self.step_elem_offset(v, args[1], op)
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && (args[0] == v || args[1] == v)
                    && matches!(
                        self.cx.interns.str(*name),
                        Some("ptr_offset_from" | "ptr_offset_from_unsigned")
                    ) =>
            {
                let res = op.result?;
                if self.cx.table.int_repr(self.cx.func.values[res].ty) != IntRepr::Number {
                    return None;
                }
                let is_unsigned = self.cx.interns.str(*name) == Some("ptr_offset_from_unsigned");
                self.pending_ptr_diffs
                    .push((res, args[0], args[1], is_unsigned));
                Some(())
            }
            OpKind::Binary {
                op:
                    bin @ (BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge),
                l,
                r,
                ..
            } if *l == v || *r == v => {
                let res = op.result?;
                if !flat_is_bool_ty(self.cx.table, self.cx.func.values[res].ty) {
                    return None;
                }
                self.pending_ptr_cmps.push((res, *bin, *l, *r));
                Some(())
            }
            OpKind::Deref(ptr) if *ptr == v => {
                if self.cx.table.peeled(self.cx.func.values[op.result?].ty) != self.peeled_elem {
                    return None;
                }
                if matches!(
                    self.elem_ptrs.get(&v),
                    Some(ElemPtrOrigin::Const(k)) if *k >= self.flat_info.len
                ) {
                    return None;
                }
                self.access_count += 1;
                Some(())
            }
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v]
                    && self.cx.interns.str(*name) == Some("read_via_copy") =>
            {
                if self.cx.table.peeled(self.cx.func.values[op.result?].ty) != self.peeled_elem {
                    return None;
                }
                if matches!(
                    self.elem_ptrs.get(&v),
                    Some(ElemPtrOrigin::Const(k)) if *k >= self.flat_info.len
                ) {
                    return None;
                }
                self.access_count += 1;
                Some(())
            }
            _ => None,
        }
    }

    fn step_borrow_from_role(
        &mut self,
        origin: BorrowRoleOrigin<'_>,
        path: &[Proj],
        mutable: bool,
        op: &Op,
    ) -> Option<()> {
        let res = op.result?;
        let res_ty = self.cx.func.values[res].ty;
        let (mut cur_ty, mut rest) = if origin.is_ref {
            let (Proj::Deref, tail) = path.split_first()? else {
                return None;
            };
            let pt = flat_ptr_pointee_peeled(self.cx.table, origin.start_ty)?;
            (pt, tail)
        } else {
            (origin.start_ty, path)
        };
        let mut cur_role = origin.start_role.clone();
        while let Some((step, tail)) = rest.split_first() {
            match &cur_role {
                FlatReadOnlySliceRole::Wrapper(fields) => {
                    let Proj::Field { field, ty } = *step else {
                        return None;
                    };
                    if let Some(next_role) = fields.get(&field) {
                        cur_role = next_role.clone();
                        cur_ty = ty;
                        rest = tail;
                    } else {
                        if path
                            .iter()
                            .any(|p| matches!(p, Proj::Index(iv) if Some(*iv) == origin.root_v))
                        {
                            return None;
                        }
                        return Some(());
                    }
                }
                FlatReadOnlySliceRole::BaseElemPtr | FlatReadOnlySliceRole::OffsetElemPtr => {
                    if let Proj::Field { field, ty } = *step {
                        if flat_is_transparent_field_on_ty(self.cx.table, cur_ty, field) {
                            cur_ty = ty;
                            rest = tail;
                            continue;
                        }
                    }
                    return None;
                }
                FlatReadOnlySliceRole::Slice => {
                    if let Proj::Field { field, ty } = *step {
                        if flat_is_transparent_field_on_ty(self.cx.table, cur_ty, field) {
                            cur_ty = ty;
                            rest = tail;
                            continue;
                        }
                    }
                    if mutable {
                        return None;
                    }
                    return self.step_slice_borrow_path(origin.root_v, rest, op);
                }
                _ => return None,
            }
        }
        match cur_role {
            FlatReadOnlySliceRole::Wrapper(fields) => {
                flat_is_multi_field_wrapper_ty(self.cx.table, cur_ty).then_some(())?;
                self.record_role(res, FlatReadOnlySliceRole::WrapperRef(fields), None)
            }
            FlatReadOnlySliceRole::BaseElemPtr | FlatReadOnlySliceRole::OffsetElemPtr => {
                flat_is_scalar_slot_field_ref_ty(self.cx.table, res_ty).then_some(())?;
                self.record_role(res, FlatReadOnlySliceRole::ElemPtrFieldRef, None)
            }
            FlatReadOnlySliceRole::Slice => {
                self.record_role(res, FlatReadOnlySliceRole::SliceFieldRef, None)
            }
            _ => None,
        }
    }

    fn step_wrapper_use(
        &mut self,
        v: ValueId,
        fields: &BTreeMap<u32, FlatReadOnlySliceRole>,
        op: &Op,
    ) -> Option<()> {
        match &op.kind {
            OpKind::Drop {
                root: Root::Value(r),
                glue: DropGlue::None,
                ..
            } if *r == v => Some(()),
            OpKind::Field {
                base,
                variant: None,
                field,
            } if *base == v => match fields.get(field) {
                Some(f_role) => {
                    let elem_origin = f_role.is_elem_ptr().then_some(ElemPtrOrigin::NormalOp);
                    self.record_role(op.result?, f_role.clone(), elem_origin)
                }
                None => Some(()),
            },
            OpKind::SetField {
                base,
                variant: None,
                field,
                v: rhs,
            } if *base == v && *rhs != v => {
                if fields.contains_key(field) {
                    self.pending_field_writes.push((v, *field, *rhs));
                }
                Some(())
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable,
            } if *r == v => self.step_borrow_from_role(
                BorrowRoleOrigin {
                    root_v: Some(v),
                    start_ty: self.cx.func.values[v].ty,
                    start_role: &FlatReadOnlySliceRole::Wrapper(fields.clone()),
                    is_ref: false,
                },
                path,
                *mutable,
                op,
            ),
            _ => None,
        }
    }

    fn step_wrapper_ref_use(
        &mut self,
        v: ValueId,
        fields: &BTreeMap<u32, FlatReadOnlySliceRole>,
        op: &Op,
    ) -> Option<()> {
        match &op.kind {
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PointerCoercion,
                v: src,
                to,
                ..
            } if *src == v => {
                let from_pt = flat_ptr_pointee_peeled(self.cx.table, self.cx.func.values[v].ty)?;
                if flat_ptr_pointee_peeled(self.cx.table, *to) != Some(from_pt) {
                    return None;
                }
                self.record_role(
                    op.result?,
                    FlatReadOnlySliceRole::WrapperRef(fields.clone()),
                    None,
                )
            }
            OpKind::Deref(ptr) if *ptr == v => self.record_role(
                op.result?,
                FlatReadOnlySliceRole::Wrapper(fields.clone()),
                None,
            ),
            OpKind::StoreThrough { ptr, v: rhs } if *ptr == v && *rhs != v => {
                self.pending_store_through_writes.push((v, *rhs));
                Some(())
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable,
            } if *r == v => self.step_borrow_from_role(
                BorrowRoleOrigin {
                    root_v: Some(v),
                    start_ty: self.cx.func.values[v].ty,
                    start_role: &FlatReadOnlySliceRole::Wrapper(fields.clone()),
                    is_ref: true,
                },
                path,
                *mutable,
                op,
            ),
            _ => None,
        }
    }

    fn step_field_ref_use(&mut self, v: ValueId, is_slice_ref: bool, op: &Op) -> Option<()> {
        let same_ref_role = if is_slice_ref {
            FlatReadOnlySliceRole::SliceFieldRef
        } else {
            FlatReadOnlySliceRole::ElemPtrFieldRef
        };
        let load_role = if is_slice_ref {
            FlatReadOnlySliceRole::Slice
        } else {
            FlatReadOnlySliceRole::OffsetElemPtr
        };
        let load_origin = (!is_slice_ref).then_some(ElemPtrOrigin::NormalOp);
        match &op.kind {
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                ..
            } if *r == v && path.as_slice() == [Proj::Deref] => {
                self.record_role(op.result?, same_ref_role, None)
            }
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PointerCoercion,
                v: src,
                to,
                ..
            } if *src == v => {
                let from_pt = flat_ptr_pointee_peeled(self.cx.table, self.cx.func.values[v].ty)?;
                if flat_ptr_pointee_peeled(self.cx.table, *to) != Some(from_pt) {
                    return None;
                }
                self.record_role(op.result?, same_ref_role, None)
            }
            OpKind::Deref(ptr) if *ptr == v => self.record_role(op.result?, load_role, load_origin),
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v]
                    && self.cx.interns.str(*name) == Some("read_via_copy") =>
            {
                self.record_role(op.result?, load_role, load_origin)
            }
            OpKind::StoreThrough { ptr, v: rhs } if *ptr == v && *rhs != v => {
                self.pending_store_through_writes.push((v, *rhs));
                Some(())
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[0] == v
                    && args[1] != v
                    && self.cx.interns.str(*name) == Some("write_via_move")
                    && op
                        .result
                        .is_none_or(|r| self.cx.table.is_zst(self.cx.func.values[r].ty)) =>
            {
                self.pending_store_through_writes.push((v, args[1]));
                Some(())
            }
            _ => None,
        }
    }

    fn step_cell(&mut self, cell: CellId) -> Option<()> {
        let role = self.cell_roles.get(&cell)?.clone();
        let cell_ty = self.cx.func.cells[cell].ty;
        for &(bi, oi) in &self.cx.uses.cell_ops[cell.0 as usize] {
            let op = self.cx.func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::CellAlloc(c) if *c == cell => {}
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue: DropGlue::None,
                    ..
                } if *c == cell => {}
                OpKind::CellStore { cell: c, v } if *c == cell => {
                    self.pending_cell_stores.push((cell, *v));
                }
                OpKind::CellLoad(c) if *c == cell => {
                    let elem_origin = role.is_elem_ptr().then_some(ElemPtrOrigin::NormalOp);
                    self.record_role(op.result?, role.clone(), elem_origin)?;
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    mutable,
                } if *c == cell => {
                    self.step_borrow_from_role(
                        BorrowRoleOrigin {
                            root_v: None,
                            start_ty: cell_ty,
                            start_role: &role,
                            is_ref: false,
                        },
                        path,
                        *mutable,
                        op,
                    )?;
                }
                _ => return None,
            }
        }
        Some(())
    }

    fn step_term_uses(&mut self, v: ValueId, role: &FlatReadOnlySliceRole) -> Option<()> {
        if !self.cx.uses.term_used[v.0 as usize] {
            return Some(());
        }
        if matches!(
            role,
            FlatReadOnlySliceRole::Slice
                | FlatReadOnlySliceRole::SliceFieldRef
                | FlatReadOnlySliceRole::ElemPtrFieldRef
        ) {
            return None;
        }
        let func = self.cx.func;
        let cfg = self.cfg.get_or_insert_with(|| SliceCfgInfo::build(func));
        let blocks = cfg.term_blocks.get(v.0 as usize)?.clone();
        let promoted = role.promote_for_wrapper_or_phi();
        let param_origin = promoted.is_elem_ptr().then_some(ElemPtrOrigin::NormalOp);
        for bi in blocks {
            let block = func.blocks.get(bi)?;
            let mut visit_target = |target: &BlockTarget| -> Option<()> {
                let tblock = func.blocks.get(target.block)?;
                for (pos, &arg) in target.args.iter().enumerate() {
                    if arg == v {
                        let &param = tblock.params.get(pos)?;
                        if role.is_elem_ptr() {
                            self.must_materialize.insert(v);
                        }
                        self.record_role(param, promoted.clone(), param_origin)?;
                        self.pending_phis.push((target.block, pos, param));
                    }
                }
                Some(())
            };
            match &block.term {
                RTerm::Goto(target) => visit_target(target)?,
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    if *scrut == v {
                        return None;
                    }
                    for case in cases {
                        visit_target(&case.target)?;
                    }
                    visit_target(default)?;
                }
                _ => return None,
            }
        }
        Some(())
    }

    fn verify_pending(&mut self) -> Option<()> {
        for &(_, a, b, _) in &self.pending_ptr_diffs {
            if !self
                .roles
                .get(&a)
                .is_some_and(FlatReadOnlySliceRole::is_elem_ptr)
                || !self
                    .roles
                    .get(&b)
                    .is_some_and(FlatReadOnlySliceRole::is_elem_ptr)
            {
                return None;
            }
        }
        for &(_, _, l, r) in &self.pending_ptr_cmps {
            if !self
                .roles
                .get(&l)
                .is_some_and(FlatReadOnlySliceRole::is_elem_ptr)
                || !self
                    .roles
                    .get(&r)
                    .is_some_and(FlatReadOnlySliceRole::is_elem_ptr)
            {
                return None;
            }
        }
        for &(base, field, rhs) in &self.pending_field_writes {
            let Some(FlatReadOnlySliceRole::Wrapper(fields)) = self.roles.get(&base) else {
                return None;
            };
            let expected = fields.get(&field)?;
            let actual = self.roles.get(&rhs)?;
            if !expected.compatible_exact(actual) {
                return None;
            }
            if actual.is_elem_ptr() {
                self.must_materialize.insert(rhs);
            }
        }
        for &(ptr, rhs) in &self.pending_store_through_writes {
            let (ptr_role, rhs_role) = (self.roles.get(&ptr)?, self.roles.get(&rhs)?);
            let ok = match ptr_role {
                FlatReadOnlySliceRole::ElemPtrFieldRef => rhs_role.is_elem_ptr(),
                FlatReadOnlySliceRole::SliceFieldRef => {
                    matches!(rhs_role, FlatReadOnlySliceRole::Slice)
                }
                FlatReadOnlySliceRole::WrapperRef(fields) => {
                    FlatReadOnlySliceRole::Wrapper(fields.clone()).compatible_exact(rhs_role)
                }
                _ => false,
            };
            if !ok {
                return None;
            }
            if rhs_role.is_elem_ptr() {
                self.must_materialize.insert(rhs);
            }
        }
        for &(cell, rhs) in &self.pending_cell_stores {
            let (c_role, rhs_role) = (self.cell_roles.get(&cell)?, self.roles.get(&rhs)?);
            if !c_role.compatible_exact(rhs_role) {
                return None;
            }
            if rhs_role.is_elem_ptr() {
                self.must_materialize.insert(rhs);
            }
        }
        if !self.pending_phis.is_empty() {
            let func = self.cx.func;
            let cfg = self.cfg.get_or_insert_with(|| SliceCfgInfo::build(func));
            let incoming_edges = cfg.incoming_edges.clone();
            for &(target_block, pos, param) in &self.pending_phis {
                let param_role = self.roles.get(&param)?.clone();
                let preds = incoming_edges.get(target_block.0 as usize)?;
                if preds.is_empty() {
                    return None;
                }
                for &pred_bi in preds {
                    let pred_block = func.blocks.get(pred_bi)?;
                    let mut check_edge = |target: &BlockTarget| -> Option<()> {
                        if target.block != target_block {
                            return Some(());
                        }
                        let &arg = target.args.get(pos)?;
                        let arg_role = self.roles.get(&arg)?;
                        if !param_role.compatible_exact(arg_role) {
                            return None;
                        }
                        if arg_role.is_elem_ptr() {
                            self.must_materialize.insert(arg);
                        }
                        Some(())
                    };
                    match &pred_block.term {
                        RTerm::Goto(target) => check_edge(target)?,
                        RTerm::Switch { cases, default, .. } => {
                            for case in cases {
                                check_edge(&case.target)?;
                            }
                            check_edge(default)?;
                        }
                        _ => return None,
                    }
                }
            }
        }
        Some(())
    }

    fn run(mut self) -> Option<FlatReadOnlySliceClosure> {
        while !self.queue.is_empty() || !self.cell_queue.is_empty() {
            while let Some(v) = self.queue.pop() {
                let role = self.roles[&v].clone();
                self.step_term_uses(v, &role)?;
                if role.is_elem_ptr()
                    && !self.cx.uses.val_uses[v.0 as usize].is_empty()
                    && !self.cx.plan.inline.contains(&v)
                    && !self.cx.plan.names.contains_key(&v)
                {
                    return None;
                }
                let next_elem_origin = self.elem_ptrs.get(&v).copied().map(|origin| match origin {
                    ElemPtrOrigin::Const(k) => ElemPtrOrigin::Const(k),
                    ElemPtrOrigin::DynamicDirect(_)
                    | ElemPtrOrigin::DynamicAlias(_)
                    | ElemPtrOrigin::Offset { .. }
                    | ElemPtrOrigin::NormalOp => ElemPtrOrigin::DynamicAlias(v),
                });

                for &(bi, oi) in &self.cx.uses.val_uses[v.0 as usize] {
                    let op = self.cx.func.blocks[bi].op(oi)?;
                    match self.step_common(v, &role, next_elem_origin, op) {
                        FlatSliceStep::Accepted => continue,
                        FlatSliceStep::Rejected => return None,
                        FlatSliceStep::Unhandled => {}
                    }
                    match &role {
                        FlatReadOnlySliceRole::Slice => self.step_slice_use(v, op)?,
                        FlatReadOnlySliceRole::BaseElemPtr
                        | FlatReadOnlySliceRole::OffsetElemPtr => {
                            self.step_elem_use(v, &role, next_elem_origin, op)?;
                        }
                        FlatReadOnlySliceRole::Wrapper(fields) => {
                            self.step_wrapper_use(v, fields, op)?;
                        }
                        FlatReadOnlySliceRole::WrapperRef(fields) => {
                            self.step_wrapper_ref_use(v, fields, op)?;
                        }
                        FlatReadOnlySliceRole::ElemPtrFieldRef => {
                            self.step_field_ref_use(v, false, op)?;
                        }
                        FlatReadOnlySliceRole::SliceFieldRef => {
                            self.step_field_ref_use(v, true, op)?;
                        }
                    }
                }
            }
            while let Some(cell) = self.cell_queue.pop() {
                self.step_cell(cell)?;
            }
        }
        self.verify_pending()?;
        Some(FlatReadOnlySliceClosure {
            slice_vals: self.slice_vals,
            dead_field_refs: self.dead_field_refs,
            elem_ptrs: self.elem_ptrs,
            must_materialize: self.must_materialize,
            ptr_diffs: self.pending_ptr_diffs,
            ptr_cmps: self.pending_ptr_cmps,
            access_count: self.access_count,
        })
    }
}

/// Mirrors `plan::flat_i64_array::value_used_only_by_local_readonly_slice_ops` 1:1 so every
/// accepted immutable `&[u64; N] -> &[u64]` slice/iterator chain lowers directly to `Int32Array(2 * N)`.
pub(super) fn collect_flat_readonly_slice_closure(
    cx: &PairArrayAnalyzeCx<'_>,
    root: ValueId,
    flat_info: FlatI64ArrayInfo,
) -> Option<FlatReadOnlySliceClosure> {
    let mut roles = BTreeMap::new();
    let mut slice_vals = BTreeSet::new();
    roles.insert(root, FlatReadOnlySliceRole::Slice);
    slice_vals.insert(root);
    FlatReadOnlySliceCollector {
        cx,
        flat_info,
        peeled_elem: cx.table.peeled(flat_info.elem_ty),
        cfg: None,
        roles,
        cell_roles: BTreeMap::new(),
        slice_vals,
        dead_field_refs: BTreeSet::new(),
        elem_ptrs: BTreeMap::new(),
        must_materialize: BTreeSet::new(),
        queue: vec![root],
        cell_queue: Vec::new(),
        pending_ptr_diffs: Vec::new(),
        pending_ptr_cmps: Vec::new(),
        pending_field_writes: Vec::new(),
        pending_store_through_writes: Vec::new(),
        pending_cell_stores: Vec::new(),
        pending_phis: Vec::new(),
        access_count: 0,
    }
    .run()
}
