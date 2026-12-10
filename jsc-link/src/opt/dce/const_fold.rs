//! Constant propagation and folding over JIR-R: promoted constant references, static and
//! known-variant discriminants, constant comparisons, settled asserts, and constant switches.

use std::collections::{BTreeMap, BTreeSet};

use rcgjs_object::index_vec::IndexVec;

use crate::jir::interns::Interns;
use crate::jir::repr::{Carrier, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueDef, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, TypeId, UnaryOp};
use crate::jir::types::{AdtKind, EnumRepr, FloatWidth, TypeKind};
use crate::jir::TypeTable;

use super::super::cfg::{mask, mask_bits};
use super::super::witness::{CmpOp, ConstArithOp, IntBytes, ScalarBits, Witness};
use super::{signed_value, CfgMutation, RoundCache};

/// Whether `tree` is a self-contained value tree that can materialize directly as `OpKind::Const`
/// for a direct, non-cloned type.
fn is_direct_const_tree(tree: &ConstTree) -> bool {
    match tree {
        ConstTree::Unit | ConstTree::Scalar { .. } => true,
        ConstTree::Variant { fields, .. } | ConstTree::Aggregate(fields) => {
            fields.iter().all(is_direct_const_tree)
        }
        _ => false,
    }
}

/// Projects a constant array or slice `ConstTree` at index `idx` (or `len - idx` when `from_end`).
fn index_const_tree<'a>(
    table: &TypeTable,
    tree: &'a ConstTree,
    ty: TypeId,
    offset: u64,
    from_end: bool,
) -> Option<(&'a ConstTree, TypeId)> {
    match (table.get(ty).map(|d| &d.kind), tree) {
        (Some(TypeKind::Array { element, length }), ConstTree::Aggregate(elems)) => {
            if elems.len() as u64 != *length {
                return None;
            }
            let idx = if from_end {
                length.checked_sub(offset)?
            } else {
                offset
            };
            if idx >= *length {
                return None;
            }
            let elem_tree = elems.get(usize::try_from(idx).ok()?)?;
            Some((elem_tree, *element))
        }
        (Some(TypeKind::Slice(element)), ConstTree::Slice(elems)) => {
            let len = elems.len() as u64;
            let idx = if from_end {
                len.checked_sub(offset)?
            } else {
                offset
            };
            if idx >= len {
                return None;
            }
            let elem_tree = elems.get(usize::try_from(idx).ok()?)?;
            Some((elem_tree, *element))
        }
        _ => None,
    }
}

/// Steps a `(ConstTree, TypeId)` through `[Downcast?, Field | ConstantIndex | Index(const)]*`
/// projections of a `BorrowView`.
fn project_const_tree<'a>(
    table: &TypeTable,
    values: &IndexVec<ValueId, ValueDef>,
    scalar_consts: &IndexVec<ValueId, Option<(u128, u8)>>,
    mut tree: &'a ConstTree,
    mut ty: TypeId,
    proj: &[Proj],
) -> Option<(&'a ConstTree, TypeId)> {
    let mut pending_variant: Option<u32> = None;
    for step in proj {
        match *step {
            Proj::Downcast { variant } => {
                if pending_variant.is_some() {
                    return None;
                }
                pending_variant = Some(variant);
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let desc = table.field(ty, pending_variant, field)?;
                if desc.ty != field_ty {
                    return None;
                }
                // Transparent wrappers (`struct S(Result<i32, ()>)`, `ManuallyDrop<T>`, etc.)
                // encode their `ConstTree` directly at the inner field's type rather than wrapping
                // it in `ConstTree::Aggregate([inner])`. Projecting the transparent field keeps
                // `tree` intact and advances `ty`; any sibling ZST field declines safely.
                if pending_variant.is_none() {
                    if let Some(inner) = table.transparent_field(ty) {
                        if field == inner.field && inner.ty == field_ty {
                            ty = field_ty;
                            continue;
                        }
                        return None;
                    }
                }
                let next_tree = match tree {
                    ConstTree::Variant { variant, fields } => {
                        if !matches!(
                            table.get(ty).map(|d| &d.kind),
                            Some(TypeKind::Adt {
                                kind: AdtKind::Enum { .. },
                                ..
                            })
                        ) {
                            return None;
                        }
                        if let Some(expected) = pending_variant {
                            if *variant != expected {
                                return None;
                            }
                        }
                        fields.get(field as usize)?
                    }
                    ConstTree::Aggregate(fields) if pending_variant.is_none() => {
                        fields.get(field as usize)?
                    }
                    _ => return None,
                };
                pending_variant = None;
                tree = next_tree;
                ty = field_ty;
            }
            Proj::ConstantIndex {
                offset, from_end, ..
            } if pending_variant.is_none() => {
                let (next_tree, next_ty) = index_const_tree(table, tree, ty, offset, from_end)?;
                tree = next_tree;
                ty = next_ty;
            }
            Proj::Index(idx_val) if pending_variant.is_none() => {
                let (false, bits) = table.int_info(values[idx_val].ty)? else {
                    return None;
                };
                let (raw, raw_bytes) = scalar_consts.get(idx_val).copied().flatten()?;
                let idx = u64::try_from(mask_bits(mask(raw, raw_bytes), bits)).ok()?;
                let (next_tree, next_ty) = index_const_tree(table, tree, ty, idx, false)?;
                tree = next_tree;
                ty = next_ty;
            }
            _ => return None,
        }
    }
    if pending_variant.is_some() {
        return None;
    }
    Some((tree, ty))
}

type ConstValTaintsAndScalars = (
    IndexVec<ValueId, Option<(u128, u8)>>,
    IndexVec<ValueId, bool>,
);

fn collect_const_val_taints_and_scalars(func: &Func) -> ConstValTaintsAndScalars {
    let n_values = func.values.len();
    let mut scalar_consts: IndexVec<ValueId, Option<(u128, u8)>> =
        IndexVec::from_elem(None, n_values);
    let mut has_scalars = false;
    let mut tainted: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
    let mut derived_from: Vec<(ValueId, ValueId)> = Vec::new();
    let mut copy_moves: Vec<(ValueId, ValueId)> = Vec::new();
    let mark_tainted = |v: ValueId, tainted: &mut IndexVec<ValueId, bool>| {
        if let Some(slot) = tainted.get_mut(v) {
            *slot = true;
        }
    };
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::SetField { base, v, .. } => {
                    mark_tainted(*base, &mut tainted);
                    mark_tainted(*v, &mut tainted);
                }
                OpKind::SetDiscriminant { base, .. } => {
                    mark_tainted(*base, &mut tainted);
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    ..
                } => {
                    mark_tainted(*v, &mut tainted);
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    glue,
                    ..
                } if !matches!(glue, crate::jir::semantic::DropGlue::None) => {
                    mark_tainted(*v, &mut tainted);
                }
                OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                    if let Some(res) = op.result {
                        scalar_consts[res] = Some((*bits, *bytes));
                        has_scalars = true;
                    }
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    if let Some(res) = op.result {
                        derived_from.push((res, *src));
                        copy_moves.push((res, *src));
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(src),
                    mutable: false,
                    ..
                } => {
                    if let Some(res) = op.result {
                        derived_from.push((res, *src));
                    }
                }
                OpKind::Const(_)
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::Deref(_)
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Assert { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::SpillRead(_)
                | OpKind::Zombie(_)
                | OpKind::Drop { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. } => {}
                other => {
                    other.for_each_use(|u| {
                        mark_tainted(u, &mut tainted);
                    });
                }
            }
        }
        match &block.term {
            crate::jir::repr::RTerm::Return(Some(v)) => {
                mark_tainted(*v, &mut tainted);
            }
            crate::jir::repr::RTerm::Goto(target) => {
                for &v in &target.args {
                    mark_tainted(v, &mut tainted);
                }
            }
            crate::jir::repr::RTerm::Switch { cases, default, .. } => {
                for case in cases {
                    for &v in &case.target.args {
                        mark_tainted(v, &mut tainted);
                    }
                }
                for &v in &default.args {
                    mark_tainted(v, &mut tainted);
                }
            }
            crate::jir::repr::RTerm::Invoke { normal, unwind, .. } => {
                for &v in &normal.args {
                    mark_tainted(v, &mut tainted);
                }
                for &v in &unwind.args {
                    mark_tainted(v, &mut tainted);
                }
            }
            _ => {}
        }
    }
    loop {
        let mut changed = false;
        for &(dst, src) in &derived_from {
            if tainted[dst] && !tainted[src] {
                tainted[src] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if has_scalars {
        for _ in 0..4 {
            let mut changed = false;
            for &(res, src) in &copy_moves {
                if scalar_consts[res].is_none() {
                    if let Some(c) = scalar_consts[src] {
                        scalar_consts[res] = Some(c);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
    (scalar_consts, tainted)
}

/// Whether `ty` (or any transitively inline-contained field/element) may carry interior mutability
/// (`UnsafeCell` / `SyncUnsafeCell` / opaque transparent wrapper).
fn contains_interior_mutability(
    table: &TypeTable,
    interns: Option<&Interns>,
    root: TypeId,
) -> bool {
    let Some(root_desc) = table.get(root) else {
        return false;
    };
    if root_desc.js.transparent.is_none()
        && !matches!(
            root_desc.kind,
            TypeKind::Array { .. }
                | TypeKind::Slice(_)
                | TypeKind::Pattern(_)
                | TypeKind::Tuple(_)
                | TypeKind::Adt { .. }
        )
    {
        return false;
    }
    let mut stack = vec![root];
    let mut seen = BTreeSet::new();
    while let Some(ty) = stack.pop() {
        if !seen.insert(ty) {
            continue;
        }
        let Some(desc) = table.get(ty) else {
            continue;
        };
        let is_cell = match interns {
            Some(interns) => crate::analysis::heap::is_unsafe_cell_descriptor(desc, interns),
            None => match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => fields.is_empty() && desc.js.transparent.is_some(),
                TypeKind::Adt {
                    kind: AdtKind::Opaque,
                    ..
                } => desc.js.transparent.is_some(),
                _ => false,
            },
        };
        if is_cell {
            return true;
        }
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
        }
        match &desc.kind {
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => stack.push(*element),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    stack.extend(fields.iter().map(|f| f.ty));
                }
                AdtKind::Enum { variants, .. } => {
                    for variant in variants {
                        stack.extend(variant.fields.iter().map(|f| f.ty));
                    }
                }
                AdtKind::Opaque => {}
            },
            _ => {}
        }
    }
    false
}

fn scalar_matches_pointee_size(table: &TypeTable, pointee: TypeId, bytes: u8) -> bool {
    if let Some(sz) = table.get(pointee).and_then(|d| d.layout.size()) {
        return sz == u64::from(bytes);
    }
    if let Some((_, bits)) = table.int_info(pointee) {
        return bits / 8 == u32::from(bytes);
    }
    match table.get(table.peeled(pointee)).map(|d| &d.kind) {
        Some(TypeKind::Bool) => bytes == 1,
        Some(TypeKind::Char) => bytes == 4,
        Some(TypeKind::Float(w)) => {
            let expected = match w {
                FloatWidth::F16 => 2,
                FloatWidth::F32 => 4,
                FloatWidth::F64 => 8,
                FloatWidth::F128 => 16,
            };
            bytes == expected
        }
        _ => false,
    }
}

#[derive(Clone, Copy)]
enum ConstRefTarget {
    /// Immutable pointer to a single promoted constant tree stored in `single_pool`.
    Single(u32),
    /// Immutable pointer to a promoted constant array/slice stored in `seq_pool`.
    Seq { seq_idx: u32, pointee: TypeId },
    /// Immutable pointer to element `index` of `seq_pool[seq_idx]`.
    Elem { seq_idx: u32, index: usize },
}

fn const_ref_pointee(
    target: ConstRefTarget,
    single_pool: &[(ConstTree, TypeId)],
    seq_pool: &[(Vec<ConstTree>, TypeId)],
) -> TypeId {
    match target {
        ConstRefTarget::Single(idx) => single_pool[idx as usize].1,
        ConstRefTarget::Seq { pointee, .. } => pointee,
        ConstRefTarget::Elem { seq_idx, .. } => seq_pool[seq_idx as usize].1,
    }
}

fn const_unsigned_index(
    table: &TypeTable,
    values: &IndexVec<ValueId, ValueDef>,
    scalar_consts: &IndexVec<ValueId, Option<(u128, u8)>>,
    idx_val: ValueId,
    len: usize,
) -> Option<usize> {
    let (false, bits) = table.int_info(values[idx_val].ty)? else {
        return None;
    };
    let (raw, raw_bytes) = scalar_consts.get(idx_val).copied().flatten()?;
    let idx = usize::try_from(mask_bits(mask(raw, raw_bytes), bits)).ok()?;
    (idx < len).then_some(idx)
}

fn apply_const_ptr_offset(
    table: &TypeTable,
    values: &IndexVec<ValueId, ValueDef>,
    scalar_consts: &IndexVec<ValueId, Option<(u128, u8)>>,
    index: usize,
    seq_len: usize,
    offset_val: ValueId,
) -> Option<usize> {
    let (signed, bits) = table.int_info(values[offset_val].ty)?;
    let (raw, raw_bytes) = scalar_consts.get(offset_val).copied().flatten()?;
    let masked = mask_bits(mask(raw, raw_bytes), bits);
    let new_idx = if signed {
        let delta = signed_value(masked, bits);
        let sum = i128::try_from(index).ok()?.checked_add(delta)?;
        usize::try_from(sum).ok()?
    } else {
        let sum = u128::try_from(index).ok()?.checked_add(masked)?;
        usize::try_from(sum).ok()?
    };
    (new_idx <= seq_len).then_some(new_idx)
}

struct ConstRefEnv<'a> {
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    scalar_consts: IndexVec<ValueId, Option<(u128, u8)>>,
    tainted: IndexVec<ValueId, bool>,
    const_refs: IndexVec<ValueId, Option<ConstRefTarget>>,
    single_pool: Vec<(ConstTree, TypeId)>,
    seq_pool: Vec<(Vec<ConstTree>, TypeId)>,
    const_vals: IndexVec<ValueId, Option<u32>>,
    val_pool: Vec<(ConstTree, TypeId)>,
    resolved: usize,
}

impl<'a> ConstRefEnv<'a> {
    fn new(func: &Func, table: &'a TypeTable, interns: Option<&'a Interns>) -> Self {
        let (scalar_consts, tainted) = collect_const_val_taints_and_scalars(func);
        let n_values = func.values.len();
        Self {
            table,
            interns,
            scalar_consts,
            tainted,
            const_refs: IndexVec::from_elem(None, n_values),
            single_pool: Vec::new(),
            seq_pool: Vec::new(),
            const_vals: IndexVec::from_elem(None, n_values),
            val_pool: Vec::new(),
            resolved: 0,
        }
    }

    fn record_ref(&mut self, result: ValueId, target: ConstRefTarget) {
        self.const_refs[result] = Some(target);
        self.resolved += 1;
    }

    fn push_single(&mut self, result: ValueId, tree: ConstTree, ty: TypeId) {
        let idx = self.single_pool.len() as u32;
        self.single_pool.push((tree, ty));
        self.record_ref(result, ConstRefTarget::Single(idx));
    }

    fn step_view(
        &mut self,
        values: &IndexVec<ValueId, ValueDef>,
        result: ValueId,
        res_ty: TypeId,
        src: ValueId,
        path: &[Proj],
        is_raw_view: bool,
    ) {
        if let [Proj::Deref, rest @ ..] = path {
            let Some(src_target) = self.const_refs[src] else {
                return;
            };
            let Some((to_pt, false, to_is_raw)) = self.table.ptr_info(res_ty) else {
                return;
            };
            if to_is_raw != is_raw_view
                || contains_interior_mutability(self.table, self.interns, to_pt)
            {
                return;
            }
            if rest.is_empty() {
                if const_ref_pointee(src_target, &self.single_pool, &self.seq_pool) == to_pt {
                    self.record_ref(result, src_target);
                }
                return;
            }
            match src_target {
                ConstRefTarget::Seq { seq_idx, .. } => {
                    let (elems, elem_ty) = &self.seq_pool[seq_idx as usize];
                    let (first, tail) = (&rest[0], &rest[1..]);
                    let idx_opt = match *first {
                        Proj::ConstantIndex {
                            offset, from_end, ..
                        } => {
                            let len = elems.len() as u64;
                            let raw_idx = if from_end {
                                len.checked_sub(offset)
                            } else {
                                Some(offset)
                            };
                            raw_idx
                                .and_then(|i| (i < len).then(|| usize::try_from(i).ok()).flatten())
                        }
                        Proj::Index(idx_val) => const_unsigned_index(
                            self.table,
                            values,
                            &self.scalar_consts,
                            idx_val,
                            elems.len(),
                        ),
                        _ => None,
                    };
                    if let Some(elem_idx) = idx_opt {
                        if tail.is_empty() {
                            if *elem_ty == to_pt {
                                self.record_ref(
                                    result,
                                    ConstRefTarget::Elem {
                                        seq_idx,
                                        index: elem_idx,
                                    },
                                );
                            }
                        } else if let Some((sub_tree, sub_ty)) = project_const_tree(
                            self.table,
                            values,
                            &self.scalar_consts,
                            &elems[elem_idx],
                            *elem_ty,
                            tail,
                        ) {
                            if sub_ty == to_pt {
                                let cloned = sub_tree.clone();
                                self.push_single(result, cloned, sub_ty);
                            }
                        }
                    }
                }
                ConstRefTarget::Single(s_idx) => {
                    let (base_tree, base_ty) = &self.single_pool[s_idx as usize];
                    if let Some((sub_tree, sub_ty)) = project_const_tree(
                        self.table,
                        values,
                        &self.scalar_consts,
                        base_tree,
                        *base_ty,
                        rest,
                    ) {
                        if sub_ty == to_pt {
                            let cloned = sub_tree.clone();
                            self.push_single(result, cloned, sub_ty);
                        }
                    }
                }
                ConstRefTarget::Elem { seq_idx, index } => {
                    let (elems, elem_ty) = &self.seq_pool[seq_idx as usize];
                    if let Some(base_tree) = elems.get(index) {
                        if let Some((sub_tree, sub_ty)) = project_const_tree(
                            self.table,
                            values,
                            &self.scalar_consts,
                            base_tree,
                            *elem_ty,
                            rest,
                        ) {
                            if sub_ty == to_pt {
                                let cloned = sub_tree.clone();
                                self.push_single(result, cloned, sub_ty);
                            }
                        }
                    }
                }
            }
        } else if !is_raw_view {
            let Some(src_idx) = self.const_vals[src] else {
                return;
            };
            let Some((to_pt, false, false)) = self.table.ptr_info(res_ty) else {
                return;
            };
            if contains_interior_mutability(self.table, self.interns, to_pt) {
                return;
            }
            {
                let (base_tree, base_ty) = &self.val_pool[src_idx as usize];
                if let Some((sub_tree, sub_ty)) = project_const_tree(
                    self.table,
                    values,
                    &self.scalar_consts,
                    base_tree,
                    *base_ty,
                    path,
                ) {
                    if sub_ty == to_pt {
                        let cloned = sub_tree.clone();
                        self.push_single(result, cloned, sub_ty);
                    }
                }
            }
        }
    }

    fn step_cast(
        &mut self,
        result: ValueId,
        res_ty: TypeId,
        kind: CastKind,
        src: ValueId,
        to: TypeId,
    ) {
        if res_ty != to {
            return;
        }
        let Some(src_target) = self.const_refs[src] else {
            return;
        };
        let Some((to_pt, false, _)) = self.table.ptr_info(to) else {
            return;
        };
        if contains_interior_mutability(self.table, self.interns, to_pt) {
            return;
        }
        let from_pt = const_ref_pointee(src_target, &self.single_pool, &self.seq_pool);
        if from_pt == to_pt {
            self.record_ref(result, src_target);
        } else if let ConstRefTarget::Seq { seq_idx, .. } = src_target {
            let elem_ty = self.seq_pool[seq_idx as usize].1;
            if matches!(
                self.table.get(from_pt).map(|d| &d.kind),
                Some(TypeKind::Array { element, .. }) if *element == elem_ty
            ) && matches!(
                self.table.get(to_pt).map(|d| &d.kind),
                Some(TypeKind::Slice(to_el)) if *to_el == elem_ty
            ) {
                self.record_ref(
                    result,
                    ConstRefTarget::Seq {
                        seq_idx,
                        pointee: to_pt,
                    },
                );
            } else if matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion)
                && to_pt == elem_ty
            {
                self.record_ref(result, ConstRefTarget::Elem { seq_idx, index: 0 });
            }
        }
    }

    fn step_ptr_offset(
        &mut self,
        values: &IndexVec<ValueId, ValueDef>,
        result: ValueId,
        res_ty: TypeId,
        base: ValueId,
        delta: ValueId,
    ) {
        let Some(ConstRefTarget::Elem { seq_idx, index }) = self.const_refs[base] else {
            return;
        };
        let (elems, elem_ty) = &self.seq_pool[seq_idx as usize];
        if !self
            .table
            .ptr_info(res_ty)
            .is_some_and(|(pt, is_mut, _)| !is_mut && pt == *elem_ty)
        {
            return;
        }
        if let Some(new_idx) = apply_const_ptr_offset(
            self.table,
            values,
            &self.scalar_consts,
            index,
            elems.len(),
            delta,
        ) {
            self.record_ref(
                result,
                ConstRefTarget::Elem {
                    seq_idx,
                    index: new_idx,
                },
            );
        }
    }

    fn step_slice_get_unchecked(
        &mut self,
        values: &IndexVec<ValueId, ValueDef>,
        result: ValueId,
        res_ty: TypeId,
        base: ValueId,
        idx_val: ValueId,
    ) {
        let Some(ConstRefTarget::Seq { seq_idx, .. }) = self.const_refs[base] else {
            return;
        };
        let (elems, elem_ty) = &self.seq_pool[seq_idx as usize];
        if !self
            .table
            .ptr_info(res_ty)
            .is_some_and(|(pt, is_mut, _)| !is_mut && pt == *elem_ty)
        {
            return;
        }
        if let Some(elem_idx) = const_unsigned_index(
            self.table,
            values,
            &self.scalar_consts,
            idx_val,
            elems.len(),
        ) {
            self.record_ref(
                result,
                ConstRefTarget::Elem {
                    seq_idx,
                    index: elem_idx,
                },
            );
        }
    }

    fn step_op(&mut self, values: &IndexVec<ValueId, ValueDef>, op: &Op) {
        let Some(result) = op.result else {
            return;
        };
        if self.const_refs[result].is_some() || self.const_vals[result].is_some() {
            return;
        }
        let res_def = values[result];
        if res_def.carrier != Carrier::Baseline {
            return;
        }
        match &op.kind {
            OpKind::Const(ConstTree::Reference(inner)) => {
                if let Some((pointee, false, _)) = self.table.ptr_info(res_def.ty) {
                    if !contains_interior_mutability(self.table, self.interns, pointee) {
                        match (self.table.get(pointee).map(|d| &d.kind), inner.as_ref()) {
                            (
                                Some(TypeKind::Array { element, length }),
                                ConstTree::Aggregate(elems),
                            ) if elems.len() as u64 == *length => {
                                let seq_idx = self.seq_pool.len() as u32;
                                self.seq_pool.push((elems.clone(), *element));
                                self.record_ref(result, ConstRefTarget::Seq { seq_idx, pointee });
                            }
                            _ => self.push_single(result, (**inner).clone(), pointee),
                        }
                    }
                }
            }
            OpKind::Const(ConstTree::ConstSlot { index, elements }) => {
                if let Some((pointee, false, _)) = self.table.ptr_info(res_def.ty) {
                    let idx = *index as usize;
                    if idx <= elements.len()
                        && !contains_interior_mutability(self.table, self.interns, pointee)
                    {
                        let seq_idx = self.seq_pool.len() as u32;
                        self.seq_pool.push((elements.clone(), pointee));
                        self.record_ref(
                            result,
                            ConstRefTarget::Elem {
                                seq_idx,
                                index: idx,
                            },
                        );
                    }
                }
            }
            OpKind::Const(ConstTree::Slice(elems)) => {
                if let Some((pointee, false, _)) = self.table.ptr_info(res_def.ty) {
                    if let Some(TypeKind::Slice(element)) = self.table.get(pointee).map(|d| &d.kind)
                    {
                        if !contains_interior_mutability(self.table, self.interns, *element) {
                            let seq_idx = self.seq_pool.len() as u32;
                            self.seq_pool.push((elems.clone(), *element));
                            self.record_ref(result, ConstRefTarget::Seq { seq_idx, pointee });
                        }
                    }
                }
            }
            OpKind::Const(tree @ (ConstTree::Aggregate(_) | ConstTree::Variant { .. }))
                if !self.tainted[result] =>
            {
                let idx = self.val_pool.len() as u32;
                self.val_pool.push((tree.clone(), res_def.ty));
                self.const_vals[result] = Some(idx);
                self.resolved += 1;
            }
            OpKind::Copy(src) | OpKind::Move(src) => {
                if let Some(target) = self.const_refs[*src] {
                    let pointee = const_ref_pointee(target, &self.single_pool, &self.seq_pool);
                    if self
                        .table
                        .ptr_info(res_def.ty)
                        .is_some_and(|(pt, is_mut, _)| !is_mut && pt == pointee)
                    {
                        self.record_ref(result, target);
                    }
                } else if !self.tainted[result] {
                    if let Some(src_idx) = self.const_vals[*src] {
                        let ty = self.val_pool[src_idx as usize].1;
                        if res_def.ty == ty {
                            self.const_vals[result] = Some(src_idx);
                            self.resolved += 1;
                        }
                    }
                }
            }
            OpKind::BorrowView {
                root: Root::Value(src),
                path,
                mutable: false,
            } => self.step_view(values, result, res_def.ty, *src, path, false),
            OpKind::RawView {
                root: Root::Value(src),
                path,
                mutable: false,
            } => self.step_view(values, result, res_def.ty, *src, path, true),
            OpKind::Cast {
                kind: kind @ (CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Subtype),
                v: src,
                to,
                ..
            } => self.step_cast(result, res_def.ty, *kind, *src, *to),
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } => self.step_ptr_offset(values, result, res_def.ty, *l, *r),
            OpKind::Intrinsic { name, args, .. } if args.len() == 2 => {
                match self.interns.and_then(|i| i.str(*name)) {
                    Some("offset" | "arith_offset") => {
                        self.step_ptr_offset(values, result, res_def.ty, args[0], args[1]);
                    }
                    Some("slice_get_unchecked") => {
                        self.step_slice_get_unchecked(values, result, res_def.ty, args[0], args[1]);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn resolve_all(&mut self, func: &Func) {
        for _ in 0..8 {
            let before = self.resolved;
            for block in &func.blocks {
                for op in block.all_ops() {
                    self.step_op(&func.values, op);
                }
            }
            if self.resolved == before {
                break;
            }
        }
    }

    fn fold_reads(&self, func: &mut Func) -> bool {
        if self.single_pool.is_empty() && self.seq_pool.is_empty() {
            return false;
        }
        let mut changed = false;
        for block in &mut func.blocks {
            for op in &mut block.plain_ops {
                let (ptr, scalar_only) = match &op.kind {
                    OpKind::Deref(ptr) => (*ptr, false),
                    OpKind::Intrinsic { name, args, .. }
                        if args.len() == 1
                            && self.interns.is_some_and(|i| {
                                matches!(
                                    i.str(*name),
                                    Some(
                                        "read_via_copy"
                                            | "volatile_load"
                                            | "unaligned_volatile_load"
                                    )
                                )
                            }) =>
                    {
                        (args[0], true)
                    }
                    _ => continue,
                };
                let Some(res) = op.result else {
                    continue;
                };
                let Some(target) = self.const_refs.get(ptr).copied().flatten() else {
                    continue;
                };
                let (tree, pointee) = match target {
                    ConstRefTarget::Single(idx) => {
                        let (t, pt) = &self.single_pool[idx as usize];
                        (t, *pt)
                    }
                    ConstRefTarget::Elem { seq_idx, index } => {
                        let (elems, elem_ty) = &self.seq_pool[seq_idx as usize];
                        let Some(t) = elems.get(index) else {
                            continue;
                        };
                        (t, *elem_ty)
                    }
                    ConstRefTarget::Seq { .. } => continue,
                };
                let res_def = func.values[res];
                if res_def.carrier != Carrier::Baseline
                    || res_def.ty != pointee
                    || self.table.is_indirect(pointee)
                    || self.table.needs_clone(pointee)
                    || self.table.crosses_transparent_union(pointee)
                    || contains_interior_mutability(self.table, self.interns, pointee)
                {
                    continue;
                }
                let tree_ok = if scalar_only {
                    match tree {
                        ConstTree::Scalar { bytes, .. } => {
                            scalar_matches_pointee_size(self.table, pointee, *bytes)
                        }
                        ConstTree::Unit => self.table.is_zst(pointee),
                        _ => false,
                    }
                } else {
                    is_direct_const_tree(tree)
                };
                if !tree_ok {
                    continue;
                }
                op.kind = OpKind::Const(tree.clone());
                changed = true;
            }
        }
        changed
    }
}

/// Folds `Deref` and promoted immutable raw-pointer scalar reads (`read_via_copy`,
/// `volatile_load`, `unaligned_volatile_load`) of promoted constant references
/// (`Const(ConstTree::Reference(inner))`, `Const(ConstTree::Slice(elems))`,
/// `Const(ConstTree::ConstSlot { .. })`) through immutable `BorrowView`/`RawView`, pointer casts,
/// and constant `Offset`/`offset`/`arith_offset`/`slice_get_unchecked` directly into
/// `OpKind::Const(sub_tree)` for direct, non-cloned pointees.
pub(super) fn fold_const_ref_derefs(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
) -> bool {
    let mut env = ConstRefEnv::new(func, table, interns);
    env.resolve_all(func);
    env.fold_reads(func)
}

/// Folds `OpKind::Discriminant(base)` to `OpKind::Const(ConstTree::Scalar { .. })` when `base`'s
/// variant is statically known via `built_unpinned` (or the type has at most one inhabited
/// variant) and the discriminant's result type is an integer.
pub(super) fn fold_constant_discriminants(
    func: &mut Func,
    table: &TypeTable,
    cache: &mut RoundCache,
) -> bool {
    let built = cache.built(func, table);
    let mut changed = false;
    for block in &mut func.blocks {
        for op in &mut block.plain_ops {
            let OpKind::Discriminant(base) = op.kind else {
                continue;
            };
            let Some(res) = op.result else {
                continue;
            };
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline {
                continue;
            }
            let Some((_, bits)) = table.int_info(res_def.ty) else {
                continue;
            };
            let base_ty = func.values[base].ty;
            let discr = if table.transparent_field(base_ty).is_some() {
                Some(0)
            } else {
                built
                    .get(base)
                    .and_then(|(ty, variant)| table.logical_discriminant(table.peeled(ty), variant))
                    .or_else(|| {
                        let peeled = table.peeled(base_ty);
                        let Some(repr) = table.enum_repr(peeled) else {
                            return Some(0);
                        };
                        if matches!(repr, EnumRepr::State) {
                            return (table.variant_count(peeled) <= 1).then_some(0);
                        }
                        let variants = table.variants(peeled);
                        let mut inhabited = variants.iter().filter(|variant| {
                            !variant
                                .fields
                                .iter()
                                .any(|field| uninhabited(table, field.ty))
                        });
                        let first = inhabited.next();
                        if inhabited.next().is_some() {
                            return None;
                        }
                        Some(first.map_or(0, |variant| variant.logical_discr))
                    })
            };
            let Some(discr) = discr else {
                continue;
            };
            let bytes = (bits / 8).max(1) as u8;
            op.kind = OpKind::Const(ConstTree::Scalar {
                bits: mask(discr as u128, bytes),
                bytes,
            });
            changed = true;
        }
    }
    changed
}

/// Result of evaluating a constant `OpKind::Binary` op.
enum FoldedBinary {
    Comparison {
        value: bool,
        witness_op: CmpOp,
        l: ScalarBits,
        r: ScalarBits,
    },
    Arith {
        witness_op: ConstArithOp,
        result: ScalarBits,
        l: ScalarBits,
        r: ScalarBits,
    },
}

/// Evaluates pure wrapping integer binary arithmetic on masked scalar constants, guarding division
/// by zero and signed `MIN / -1` (`MIN % -1`).
fn eval_int_arith(
    op: ConstArithOp,
    signed: bool,
    bits: u32,
    l: (u128, IntBytes),
    r: (u128, IntBytes),
) -> Option<ScalarBits> {
    let bytes = IntBytes::from_bits(bits)?;
    let ml = mask_bits(l.0, bits);
    let mr = mask_bits(r.0, bits);
    let out_bits = match op {
        ConstArithOp::Add => mask_bits(ml.wrapping_add(mr), bits),
        ConstArithOp::Sub => mask_bits(ml.wrapping_sub(mr), bits),
        ConstArithOp::Mul => mask_bits(ml.wrapping_mul(mr), bits),
        ConstArithOp::BitAnd => mask_bits(ml & mr, bits),
        ConstArithOp::BitOr => mask_bits(ml | mr, bits),
        ConstArithOp::BitXor => mask_bits(ml ^ mr, bits),
        ConstArithOp::Shl => {
            let shift = (mask(r.0, r.1.as_u8()) as u32) & (bits - 1);
            mask_bits(ml.wrapping_shl(shift), bits)
        }
        ConstArithOp::Shr => {
            let shift = (mask(r.0, r.1.as_u8()) as u32) & (bits - 1);
            if signed {
                mask_bits((signed_value(ml, bits) >> shift) as u128, bits)
            } else {
                mask_bits(ml >> shift, bits)
            }
        }
        ConstArithOp::Div => {
            if signed {
                let sl = signed_value(ml, bits);
                let sr = signed_value(mr, bits);
                let min = if bits == 128 {
                    i128::MIN
                } else {
                    -(1i128 << (bits - 1))
                };
                if sr == 0 || (sl == min && sr == -1) {
                    return None;
                }
                mask_bits((sl / sr) as u128, bits)
            } else {
                if mr == 0 {
                    return None;
                }
                mask_bits(ml / mr, bits)
            }
        }
        ConstArithOp::Rem => {
            if signed {
                let sl = signed_value(ml, bits);
                let sr = signed_value(mr, bits);
                let min = if bits == 128 {
                    i128::MIN
                } else {
                    -(1i128 << (bits - 1))
                };
                if sr == 0 || (sl == min && sr == -1) {
                    return None;
                }
                mask_bits((sl % sr) as u128, bits)
            } else {
                if mr == 0 {
                    return None;
                }
                mask_bits(ml % mr, bits)
            }
        }
    };
    Some(ScalarBits {
        bits: out_bits,
        bytes,
    })
}

struct BinaryEvalCx<'a> {
    values: &'a IndexVec<ValueId, ValueDef>,
    table: &'a TypeTable,
    constants: &'a IndexVec<ValueId, Option<(u128, u8)>>,
}

impl BinaryEvalCx<'_> {
    fn eval(
        &self,
        result: ValueId,
        binary: BinaryOp,
        l: ValueId,
        r: ValueId,
        ty: TypeId,
    ) -> Option<FoldedBinary> {
        let res_def = self.values[result];
        if res_def.carrier != Carrier::Baseline {
            return None;
        }
        let l_val = self.constants.get(l).copied().flatten()?;
        let r_val = self.constants.get(r).copied().flatten()?;

        if let Some((signed, bits)) = self.table.int_info(ty) {
            let l_bytes = IntBytes::from_bytes(l_val.1)?;
            let r_bytes = IntBytes::from_bytes(r_val.1)?;
            let ord = if signed {
                signed_value(mask_bits(l_val.0, bits), bits)
                    .cmp(&signed_value(mask_bits(r_val.0, bits), bits))
            } else {
                mask_bits(l_val.0, bits).cmp(&mask_bits(r_val.0, bits))
            };
            if let Some(witness_op) = CmpOp::from_binary(binary) {
                let value = match witness_op {
                    CmpOp::Eq => ord.is_eq(),
                    CmpOp::Ne => ord.is_ne(),
                    CmpOp::Lt => ord.is_lt(),
                    CmpOp::Le => ord.is_le(),
                    CmpOp::Gt => ord.is_gt(),
                    CmpOp::Ge => ord.is_ge(),
                };
                return Some(FoldedBinary::Comparison {
                    value,
                    witness_op,
                    l: ScalarBits {
                        bits: l_val.0,
                        bytes: l_bytes,
                    },
                    r: ScalarBits {
                        bits: r_val.0,
                        bytes: r_bytes,
                    },
                });
            }
            if self.table.peeled(res_def.ty) != self.table.peeled(ty) {
                return None;
            }
            let witness_op = ConstArithOp::from_binary(binary)?;
            let r_ty = self.values[r].ty;
            let rhs_ok = match witness_op {
                ConstArithOp::Shl | ConstArithOp::Shr => self.table.int_info(r_ty).is_some(),
                _ => self.table.int_info(r_ty) == Some((signed, bits)),
            };
            if !rhs_ok {
                return None;
            }
            let folded = eval_int_arith(
                witness_op,
                signed,
                bits,
                (l_val.0, l_bytes),
                (r_val.0, r_bytes),
            )?;
            return Some(FoldedBinary::Arith {
                witness_op,
                result: folded,
                l: ScalarBits {
                    bits: l_val.0,
                    bytes: l_bytes,
                },
                r: ScalarBits {
                    bits: r_val.0,
                    bytes: r_bytes,
                },
            });
        }

        if matches!(
            self.table.get(self.table.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Bool)
        ) {
            let lb = mask(l_val.0, l_val.1) != 0;
            let rb = mask(r_val.0, r_val.1) != 0;
            let ord = lb.cmp(&rb);
            let (value, witness_op) = match binary {
                BinaryOp::Eq => (ord.is_eq(), CmpOp::Eq),
                BinaryOp::Ne => (ord.is_ne(), CmpOp::Ne),
                BinaryOp::Lt => (ord.is_lt(), CmpOp::Lt),
                BinaryOp::Le => (ord.is_le(), CmpOp::Le),
                BinaryOp::Gt => (ord.is_gt(), CmpOp::Gt),
                BinaryOp::Ge => (ord.is_ge(), CmpOp::Ge),
                // For `TypeKind::Bool`, `l ^ r` is `l != r`.
                BinaryOp::BitXor => (ord.is_ne(), CmpOp::Ne),
                _ => return None,
            };
            return Some(FoldedBinary::Comparison {
                value,
                witness_op,
                l: ScalarBits {
                    bits: u128::from(lb),
                    bytes: IntBytes::B1,
                },
                r: ScalarBits {
                    bits: u128::from(rb),
                    bytes: IntBytes::B1,
                },
            });
        }
        None
    }
}

fn pointer_pointee(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    table.pointee(ty)
}

fn is_slice_or_str_pointer(table: &TypeTable, ty: TypeId) -> bool {
    pointer_pointee(table, ty).is_some_and(|pt| {
        matches!(
            table.get(table.peeled(pt)).map(|d| &d.kind),
            Some(TypeKind::Slice(_) | TypeKind::Str)
        )
    })
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum UnsizeArrayLen {
    Known(u64),
    Backedge,
    Unknown,
}

fn resolve_array_unsize_len(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    param_incoming: &BTreeMap<ValueId, Vec<ValueId>>,
    start: ValueId,
    in_stack: &mut Vec<ValueId>,
    budget: &mut usize,
) -> UnsizeArrayLen {
    if *budget == 0 {
        return UnsizeArrayLen::Unknown;
    }
    *budget -= 1;

    let mut cur = start;
    let stack_mark = in_stack.len();
    let result = 'walk: loop {
        if in_stack.contains(&cur) {
            break 'walk UnsizeArrayLen::Backedge;
        }
        in_stack.push(cur);

        if let Some((bi, oi)) = defs.get(cur).copied().flatten() {
            let Some(op) = func.blocks[bi].op(oi) else {
                break 'walk UnsizeArrayLen::Unknown;
            };
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) => {
                    cur = *src;
                    continue;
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
                } if path.as_slice() == [Proj::Deref]
                    && is_slice_or_str_pointer(table, func.values[*src].ty) =>
                {
                    cur = *src;
                    continue;
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: src,
                    from,
                    to,
                } => {
                    if let (Some(from_pt), Some(to_pt)) =
                        (pointer_pointee(table, *from), pointer_pointee(table, *to))
                    {
                        if let (Some(TypeKind::Array { length, .. }), Some(TypeKind::Slice(_))) = (
                            table.get(table.peeled(from_pt)).map(|d| &d.kind),
                            table.get(table.peeled(to_pt)).map(|d| &d.kind),
                        ) {
                            break 'walk UnsizeArrayLen::Known(*length);
                        }
                    }
                    if is_slice_or_str_pointer(table, *from) && is_slice_or_str_pointer(table, *to)
                    {
                        cur = *src;
                        continue;
                    }
                    break 'walk UnsizeArrayLen::Unknown;
                }
                OpKind::Cast {
                    kind: CastKind::Subtype | CastKind::PtrToPtr,
                    v: src,
                    from,
                    to,
                } if is_slice_or_str_pointer(table, *from)
                    && is_slice_or_str_pointer(table, *to) =>
                {
                    cur = *src;
                    continue;
                }
                _ => break 'walk UnsizeArrayLen::Unknown,
            }
        }

        let Some(incoming) = param_incoming.get(&cur) else {
            break 'walk UnsizeArrayLen::Unknown;
        };
        if incoming.is_empty() {
            break 'walk UnsizeArrayLen::Unknown;
        }
        let mut combined = UnsizeArrayLen::Backedge;
        for &arg in incoming {
            match resolve_array_unsize_len(func, table, defs, param_incoming, arg, in_stack, budget)
            {
                UnsizeArrayLen::Backedge => {}
                UnsizeArrayLen::Unknown => {
                    combined = UnsizeArrayLen::Unknown;
                    break;
                }
                UnsizeArrayLen::Known(len) => match combined {
                    UnsizeArrayLen::Backedge => combined = UnsizeArrayLen::Known(len),
                    UnsizeArrayLen::Known(prev) if prev == len => {}
                    _ => {
                        combined = UnsizeArrayLen::Unknown;
                        break;
                    }
                },
            }
        }
        break 'walk combined;
    };
    in_stack.truncate(stack_mark);
    result
}

/// Folds `UnaryOp::PtrMetadata(v)` to `Const(Scalar { bits: N, bytes })` when `v` peels through
/// copies, reborrows (`[Deref]`), slice-preserving casts, and loop-invariant block parameters to
/// an array-to-slice unsizing coercion `Cast(PointerCoercion, &[T; N] -> &[T])`.
pub(super) fn fold_array_unsize_ptr_metadata(func: &mut Func, table: &TypeTable) -> bool {
    let mut has_ptr_meta = false;
    let mut has_ptr_coercion = false;
    'scan: for b in &func.blocks {
        for op in &b.plain_ops {
            match op.kind {
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    ..
                } if op.result.is_some() => {
                    has_ptr_meta = true;
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    ..
                } if op.result.is_some() => {
                    has_ptr_coercion = true;
                }
                _ => {}
            }
            if has_ptr_meta && has_ptr_coercion {
                break 'scan;
            }
        }
    }
    if !has_ptr_meta || !has_ptr_coercion {
        return false;
    }

    let mut defs: IndexVec<ValueId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, func.values.len());
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                defs[res] = Some((bi, oi));
            }
        }
    }

    let mut param_incoming: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    for block in &func.blocks {
        for (target, args) in block.term.edges() {
            if target == RBlockId(0) {
                continue;
            }
            let target_params = &func.blocks[target].params;
            for (pos, &arg) in args.iter().enumerate() {
                if let Some(&param) = target_params.get(pos) {
                    param_incoming.entry(param).or_default().push(arg);
                }
            }
        }
    }

    let mut replacements: Vec<(RBlockId, usize, u128, u8)> = Vec::new();
    let mut in_stack: Vec<ValueId> = Vec::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            let Some(res) = op.result else { continue };
            let OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } = &op.kind
            else {
                continue;
            };
            let Some((false, bits)) = table.int_info(func.values[res].ty) else {
                continue;
            };
            let bytes = (bits / 8).max(1) as u8;
            if !is_slice_or_str_pointer(table, func.values[*v].ty) {
                continue;
            }
            in_stack.clear();
            let mut budget = 64usize;
            if let UnsizeArrayLen::Known(len) = resolve_array_unsize_len(
                func,
                table,
                &defs,
                &param_incoming,
                *v,
                &mut in_stack,
                &mut budget,
            ) {
                let len_u128 = u128::from(len);
                if len_u128 <= mask(u128::MAX, bytes) {
                    replacements.push((bi, oi, len_u128, bytes));
                }
            }
        }
    }

    if replacements.is_empty() {
        return false;
    }
    for (bi, oi, bits, bytes) in replacements {
        func.blocks[bi].plain_ops[oi].kind = OpKind::Const(ConstTree::Scalar { bits, bytes });
    }
    true
}

/// Folds constant integer/bool comparisons and pure wrapping integer binary arithmetic ops to
/// scalar constants, propagating derived constants to a short fixpoint so multi-step expressions
/// (such as `(1 << 4) - 1` or `size_of::<T>() * 4 < 32`) fold completely with independent witnesses.
pub(super) fn fold_constant_comparisons(
    func: &mut Func,
    table: &TypeTable,
    witnesses: &mut Vec<Witness>,
    try_unsize_ptr_meta: bool,
) -> bool {
    let mut changed = if try_unsize_ptr_meta {
        fold_array_unsize_ptr_metadata(func, table)
    } else {
        false
    };
    let n_values = func.values.len();
    let mut constants: IndexVec<ValueId, Option<(u128, u8)>> = IndexVec::from_elem(None, n_values);
    let mut const_count = 0usize;
    let mut const_type_ids: Option<IndexVec<ValueId, Option<u128>>> = None;
    let mut const_type_id_count = 0usize;
    for _ in 0..8 {
        let before = const_count + const_type_id_count;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(result) = op.result else {
                    continue;
                };
                if constants[result].is_some() {
                    continue;
                }
                match &op.kind {
                    OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                        constants[result] = Some((*bits, *bytes));
                        const_count += 1;
                    }
                    OpKind::Const(tree) => {
                        if let Some((_, bits)) =
                            crate::opt::type_id_fold::extract_const_type_id(tree)
                        {
                            let tids = const_type_ids
                                .get_or_insert_with(|| IndexVec::from_elem(None, n_values));
                            if tids[result].is_none() {
                                tids[result] = Some(bits);
                                const_type_id_count += 1;
                            }
                        }
                    }
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        if let Some(c) = constants[*src] {
                            constants[result] = Some(c);
                            const_count += 1;
                        }
                        if let Some(tids) = const_type_ids.as_mut() {
                            if tids[result].is_none() {
                                if let Some(bits) = tids[*src] {
                                    tids[result] = Some(bits);
                                    const_type_id_count += 1;
                                }
                            }
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v,
                        to,
                        ..
                    } => {
                        if let Some(bits) = const_type_ids
                            .as_ref()
                            .and_then(|tids| tids.get(*v).copied().flatten())
                        {
                            if table.int_info(*to).is_some_and(|(_, b)| b == 128) {
                                constants[result] = Some((bits, 16));
                                const_count += 1;
                            }
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v,
                        from,
                        to,
                    } => {
                        if let (
                            Some((raw, raw_bytes)),
                            Some((from_signed, from_bits)),
                            Some((_, to_bits)),
                        ) = (constants[*v], table.int_info(*from), table.int_info(*to))
                        {
                            let masked = mask(raw, raw_bytes);
                            let extended = if from_signed {
                                signed_value(masked, from_bits) as u128
                            } else {
                                mask_bits(masked, from_bits)
                            };
                            let out_bits = mask_bits(extended, to_bits);
                            let out_bytes = (to_bits / 8).max(1) as u8;
                            constants[result] = Some((out_bits, out_bytes));
                            const_count += 1;
                        }
                    }
                    OpKind::Binary {
                        op: binary,
                        l,
                        r,
                        ty,
                    } => {
                        let cx = BinaryEvalCx {
                            values: &func.values,
                            table,
                            constants: &constants,
                        };
                        if let Some(folded) = cx.eval(result, *binary, *l, *r, *ty) {
                            match folded {
                                FoldedBinary::Comparison { value, .. } => {
                                    constants[result] = Some((u128::from(value), 1));
                                    const_count += 1;
                                }
                                FoldedBinary::Arith { result: sb, .. } => {
                                    constants[result] = Some((sb.bits, sb.bytes.as_u8()));
                                    const_count += 1;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if const_count + const_type_id_count == before {
            break;
        }
    }
    if const_count == 0 {
        return changed;
    }
    let cx = BinaryEvalCx {
        values: &func.values,
        table,
        constants: &constants,
    };
    for block in &mut func.blocks {
        for op in &mut block.plain_ops {
            let Some(result) = op.result else {
                continue;
            };
            let OpKind::Binary {
                op: binary,
                l,
                r,
                ty,
            } = &op.kind
            else {
                continue;
            };
            let Some(folded) = cx.eval(result, *binary, *l, *r, *ty) else {
                continue;
            };
            match folded {
                FoldedBinary::Comparison {
                    value,
                    witness_op,
                    l,
                    r,
                } => {
                    witnesses.push(Witness::ConstFold {
                        op: witness_op,
                        ty: *ty,
                        l,
                        r,
                        result: value,
                    });
                    op.kind = OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(value),
                        bytes: 1,
                    });
                }
                FoldedBinary::Arith {
                    witness_op,
                    result: sb,
                    l,
                    r,
                } => {
                    witnesses.push(Witness::ConstArithFold {
                        op: witness_op,
                        ty: *ty,
                        l,
                        r,
                        result: sb,
                    });
                    op.kind = OpKind::Const(ConstTree::Scalar {
                        bits: sb.bits,
                        bytes: sb.bytes.as_u8(),
                    });
                }
            }
            changed = true;
        }
    }
    changed
}

struct BitAndFacts {
    constants: IndexVec<ValueId, Option<(u128, u8)>>,
    aligned_ptrs: IndexVec<ValueId, Option<u64>>,
    has_consts: bool,
}

fn collect_bitand_facts(
    func: &Func,
    table: &TypeTable,
    pinned: &IndexVec<ValueId, bool>,
) -> BitAndFacts {
    let n_values = func.values.len();
    let mut constants: IndexVec<ValueId, Option<(u128, u8)>> = IndexVec::from_elem(None, n_values);
    let mut aligned_ptrs: IndexVec<ValueId, Option<u64>> = IndexVec::from_elem(None, n_values);
    let mut const_count = 0usize;
    let mut aligned_count = 0usize;
    let mut agg_fields: BTreeMap<(ValueId, u32, u32), ValueId> = BTreeMap::new();

    for _ in 0..4 {
        let before = const_count + aligned_count + agg_fields.len();
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(result) = op.result else {
                    continue;
                };
                match &op.kind {
                    OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                        if constants[result].is_none() {
                            constants[result] = Some((*bits, *bytes));
                            const_count += 1;
                        }
                    }
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        if constants[result].is_none() {
                            if let Some(c) = constants[*src] {
                                constants[result] = Some(c);
                                const_count += 1;
                            }
                        }
                        if aligned_ptrs[result].is_none() {
                            if let Some(align) = aligned_ptrs[*src] {
                                aligned_ptrs[result] = Some(align);
                                aligned_count += 1;
                            }
                        }
                    }
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }
                        if path.is_empty() && aligned_ptrs[result].is_none() =>
                    {
                        let pointee_ty = match *root {
                            Root::Cell(cell) => func.cells[cell].ty,
                            Root::Value(v) => func.values[v].ty,
                        };
                        if let Some(align) = table
                            .get(pointee_ty)
                            .and_then(|d| d.layout.align())
                            .map(|a| a.min(4096))
                            .filter(|&a| a >= 2 && a.is_power_of_two())
                        {
                            aligned_ptrs[result] = Some(align);
                            aligned_count += 1;
                        }
                    }
                    OpKind::Aggregate {
                        variant, fields, ..
                    } if !pinned[result] => {
                        for (idx, &fv) in fields.iter().enumerate() {
                            agg_fields
                                .entry((result, *variant, idx as u32))
                                .or_insert(fv);
                        }
                    }
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } => {
                        if let Some(&fv) = agg_fields.get(&(*base, variant.unwrap_or(0), *field)) {
                            if constants[result].is_none() {
                                if let Some(c) = constants[fv] {
                                    constants[result] = Some(c);
                                    const_count += 1;
                                }
                            }
                            if aligned_ptrs[result].is_none() {
                                if let Some(align) = aligned_ptrs[fv] {
                                    aligned_ptrs[result] = Some(align);
                                    aligned_count += 1;
                                }
                            }
                        }
                    }
                    OpKind::Cast {
                        kind:
                            CastKind::Transmute
                            | CastKind::PtrToPtr
                            | CastKind::PointerCoercion
                            | CastKind::PointerExposeProvenance
                            | CastKind::IntToInt,
                        v,
                        from,
                        to,
                    } if (constants[result].is_none() && constants[*v].is_some())
                        || (aligned_ptrs[result].is_none() && aligned_ptrs[*v].is_some()) =>
                    {
                        let same_size = table
                            .get(*from)
                            .and_then(|d| d.layout.size())
                            .zip(table.get(*to).and_then(|d| d.layout.size()))
                            .is_some_and(|(a, b)| a == b);
                        if same_size {
                            if constants[result].is_none() {
                                if let Some(c) = constants[*v] {
                                    constants[result] = Some(c);
                                    const_count += 1;
                                }
                            }
                            if aligned_ptrs[result].is_none() {
                                if let Some(align) = aligned_ptrs[*v] {
                                    aligned_ptrs[result] = Some(align);
                                    aligned_count += 1;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if const_count + aligned_count + agg_fields.len() == before {
            break;
        }
    }
    BitAndFacts {
        constants,
        aligned_ptrs,
        has_consts: const_count > 0,
    }
}

/// Folds `BitAnd` when either:
/// - both operands are scalar constants (`c1 & c2`), or
/// - one operand is an aligned storage pointer (cast via `Transmute` / `PointerExposeProvenance`
///   from a zero-offset `BorrowView` / `RawView` whose pointee has power-of-two alignment `A >= 2`)
///   and the other is a constant mask whose bits all lie below `A` (e.g. `bits & 1` on
///   `&[core::fmt::rt::Argument; N]` inside `Arguments::as_str()`), which is statically `0`.
pub(super) fn fold_bitand_and_aligned_ptrs(
    func: &mut Func,
    table: &TypeTable,
    cache: &mut RoundCache,
) -> bool {
    let BitAndFacts {
        constants,
        aligned_ptrs,
        has_consts,
    } = collect_bitand_facts(func, table, cache.pinned(func));
    if !has_consts {
        return false;
    }

    let mut changed = false;
    for block in &mut func.blocks {
        for op in &mut block.plain_ops {
            let OpKind::Binary {
                op: BinaryOp::BitAnd,
                l,
                r,
                ty,
            } = &op.kind
            else {
                continue;
            };
            let Some((_, bits_width)) = table.int_info(*ty) else {
                continue;
            };
            let width_bytes = (bits_width / 8) as u8;
            let lc = constants.get(*l).copied().flatten();
            let rc = constants.get(*r).copied().flatten();
            if let (Some((lb, lbytes)), Some((rb, rbytes))) = (lc, rc) {
                let folded = mask(lb, lbytes) & mask(rb, rbytes);
                op.kind = OpKind::Const(ConstTree::Scalar {
                    bits: mask(folded, width_bytes),
                    bytes: width_bytes,
                });
                changed = true;
                continue;
            }
            let la = aligned_ptrs.get(*l).copied().flatten();
            let ra = aligned_ptrs.get(*r).copied().flatten();
            let aligned_zero = match (la, rc) {
                (Some(align), Some((cb, cbytes))) => {
                    (mask(cb, cbytes) & !(u128::from(align) - 1)) == 0
                }
                _ => match (lc, ra) {
                    (Some((cb, cbytes)), Some(align)) => {
                        (mask(cb, cbytes) & !(u128::from(align) - 1)) == 0
                    }
                    _ => false,
                },
            };
            if aligned_zero {
                op.kind = OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    bytes: width_bytes,
                });
                changed = true;
            }
        }
    }
    changed
}

/// An `Assert` whose condition is a constant that equals `expected` can never fire: deleted.
///
/// This is the JIR spelling of the two `if (false) __rt.js_abort(..)` residues row 25 of
/// phase-3.md counted in `as_chunks`: the divisor is a literal, the comparison folded (above or
/// in MIR), and the assert is settled at compile time. An assert whose constant condition
/// *disagrees* with `expected` always fires and is kept — deleting a throw would change what the
/// function does.
pub(super) fn remove_settled_asserts(func: &mut Func) -> bool {
    let mut constants: IndexVec<ValueId, Option<(u128, u8)>> =
        IndexVec::from_elem(None, func.values.len());
    let mut has_consts = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            if let (Some(result), OpKind::Const(ConstTree::Scalar { bits, bytes })) =
                (op.result, &op.kind)
            {
                constants[result] = Some((*bits, *bytes));
                has_consts = true;
            }
        }
    }
    if !has_consts {
        return false;
    }
    let mut changed = false;
    for block in &mut func.blocks {
        let before = block.plain_ops.len();
        block.plain_ops.retain(|op| match &op.kind {
            OpKind::Assert { cond, expected, .. } => {
                match constants.get(*cond).copied().flatten() {
                    Some((bits, bytes)) => (mask(bits, bytes) != 0) != *expected,
                    None => true,
                }
            }
            _ => true,
        });
        changed |= block.plain_ops.len() != before;
    }
    changed
}

/// A `Switch` whose scrutinee is a constant integer takes its one live edge.
///
/// The scrutinee is constant three ways: a `Const` op, a `Discriminant` of a value whose layout
/// fixes its discriminant — the `ControlFlow<Infallible, T>` every `?` produces is that case, and
/// it is why this rule cannot wait for the printer, which folds it in the emitted text long after
/// an item's references have been taken — and a `Discriminant` of an unpinned value built as one
/// known variant, which is what a threaded merge leaves behind once its parameter is propagated
/// into the single remaining predecessor's `None`.
pub(super) fn fold_constant_switches(
    func: &mut Func,
    table: &TypeTable,
    witnesses: &mut Vec<Witness>,
    cache: &mut RoundCache,
) -> CfgMutation {
    let n_values = func.values.len();
    let has_discr = cache.presence(func).has_discr();
    let mut constants: IndexVec<ValueId, Option<(u128, u8)>> = IndexVec::from_elem(None, n_values);
    let mut has_any_const = false;
    let mut discriminants: Option<IndexVec<ValueId, Option<i128>>> = if has_discr {
        Some(IndexVec::from_elem(None, n_values))
    } else {
        None
    };
    let mut has_any_discr = false;
    if has_discr {
        let built = cache.built(func, table);
        let discrs = discriminants.as_mut().expect("allocated when has_discr");
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(result) = op.result else {
                    continue;
                };
                match &op.kind {
                    OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                        constants[result] = Some((*bits, *bytes));
                        has_any_const = true;
                    }
                    OpKind::Discriminant(base) => {
                        let ty = func.values[*base].ty;
                        if let Some(discr) = static_discriminant(table, ty) {
                            discrs[result] = Some(discr);
                            has_any_discr = true;
                        } else if let Some((ty, variant)) = built.get(*base) {
                            if let Some(discr) =
                                table.logical_discriminant(table.peeled(ty), variant)
                            {
                                discrs[result] = Some(discr);
                                has_any_discr = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    } else {
        for block in &func.blocks {
            for op in block.all_ops() {
                if let (Some(result), OpKind::Const(ConstTree::Scalar { bits, bytes })) =
                    (op.result, &op.kind)
                {
                    constants[result] = Some((*bits, *bytes));
                    has_any_const = true;
                }
            }
        }
    }
    if !has_any_const && !has_any_discr {
        return CfgMutation::Unchanged;
    }
    let mut changed = false;
    for block in &mut func.blocks {
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &block.term
        else {
            continue;
        };
        let width = table
            .int_info(*scrut_ty)
            .and_then(|(_, bits)| IntBytes::from_bits(bits))
            .unwrap_or(IntBytes::B16);
        let Some((bits, bytes)) = constants
            .get(*scrut)
            .copied()
            .flatten()
            .and_then(|(b, w)| Some((b, IntBytes::from_bytes(w)?)))
            .or_else(|| {
                let discr = discriminants
                    .as_ref()
                    .and_then(|d| d.get(*scrut).copied().flatten())?;
                Some((discr as u128, width))
            })
        else {
            continue;
        };
        // Both sides are the raw bits MIR carries, so both are truncated to the constant's own
        // width before they meet: that is what makes `-1i32` and `0xffff_ffff` the same case.
        let value = mask(bits, bytes.as_u8());
        let taken = cases
            .iter()
            .find(|case| mask(case.value, bytes.as_u8()) == value)
            .map(|case| case.target.clone())
            .unwrap_or_else(|| default.clone());
        witnesses.push(Witness::BranchFold {
            scrut: bits,
            bytes,
            cases: cases
                .iter()
                .map(|case| (case.value, case.target.block))
                .collect(),
            default: default.block,
            taken: taken.block,
        });
        block.term = RTerm::Goto(taken);
        changed = true;
    }
    CfgMutation::cfg_if(changed)
}

/// The discriminant of a value of type `ty`, when the layout fixes it at compile time.
///
/// The same rule `lower/js/rvalue.rs::discriminant` prints by: a non-enum has one variant whose
/// discriminant is zero, and an enum with at most one *inhabited* variant, or one whose layout
/// stores no tag at all, has its discriminant known here. `ControlFlow<Infallible, T>` is the case
/// that matters — `Infallible` is uninhabited, so every `?` switches on a constant.
fn static_discriminant(table: &TypeTable, ty: TypeId) -> Option<i128> {
    if table.transparent_field(ty).is_some() {
        return Some(0);
    }
    let peeled = table.peeled(ty);
    let Some(repr) = table.enum_repr(peeled) else {
        return Some(0);
    };
    if matches!(repr, EnumRepr::State) {
        return (table.variant_count(peeled) <= 1).then_some(0);
    }
    let variants = table.variants(peeled);
    let inhabited: Vec<usize> = variants
        .iter()
        .enumerate()
        .filter(|(_, variant)| {
            !variant
                .fields
                .iter()
                .any(|field| uninhabited(table, field.ty))
        })
        .map(|(index, _)| index)
        .collect();
    let untagged = match table.get(peeled).map(|descriptor| &descriptor.kind) {
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { tag_layout, .. },
            ..
        }) => tag_layout.is_untagged() && !matches!(repr, EnumRepr::Number { .. }),
        _ => false,
    };
    if inhabited.len() > 1 && !untagged {
        return None;
    }
    let index = inhabited.first().copied().unwrap_or(0);
    Some(
        variants
            .get(index)
            .map_or(0, |variant| variant.logical_discr),
    )
}

/// Whether a type is uninhabited (`!`, a 0-variant enum, or an aggregate containing one).
fn uninhabited(table: &TypeTable, ty: TypeId) -> bool {
    crate::lower::js::value::is_uninhabited(table, ty)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use crate::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor};
    use crate::jir::OriginId;

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const I8: TypeId = TypeId(2);
    const BOOL: TypeId = TypeId(3);

    fn test_table() -> TypeTable {
        let mut table = TypeTable::new();
        let mk_int = |id: TypeId, signed: bool, bits: u32| {
            let width = rcgjs_object::jir::types::IntWidth::from_bits(bits).unwrap();
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer { signed, width },
                layout: LayoutFacts::sized(u64::from(width.bytes()), std::num::NonZeroU64::MIN),
                js: JsFacts {
                    int: Some(IntFacts { signed, width }),
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            }
        };
        table.insert(mk_int(U32, false, 32));
        table.insert(mk_int(I8, true, 8));
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: BOOL,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        table
    }

    fn builder(result: TypeId) -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result,
            },
        )
    }

    #[test]
    fn folds_multi_step_integer_arithmetic_chain_with_valid_witnesses() {
        let table = test_table();
        let mut b = builder(BOOL);
        let e = FuncBuilder::ENTRY;
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            U32,
            O,
        );
        let four = b.op(
            e,
            OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
            U32,
            O,
        );
        let shl = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Shl,
                l: one,
                r: four,
                ty: U32,
            },
            U32,
            O,
        );
        let sub = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: shl,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let fifteen = b.op(
            e,
            OpKind::Const(ConstTree::Scalar { bits: 15, bytes: 4 }),
            U32,
            O,
        );
        let eq = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: sub,
                r: fifteen,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(eq)));
        let mut func = b.finish();

        let mut witnesses = Vec::new();
        assert!(fold_constant_comparisons(
            &mut func,
            &table,
            &mut witnesses,
            false
        ));
        func.verify(&table).expect("folded func verifies");
        crate::opt::witness::check_all(&witnesses, &func, &table)
            .expect("all ConstArithFold and ConstFold witnesses check");

        assert!(matches!(
            func.blocks[e].plain_ops[2].kind,
            OpKind::Const(ConstTree::Scalar { bits: 16, bytes: 4 })
        ));
        assert!(matches!(
            func.blocks[e].plain_ops[3].kind,
            OpKind::Const(ConstTree::Scalar { bits: 15, bytes: 4 })
        ));
        assert!(matches!(
            func.blocks[e].plain_ops[5].kind,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 })
        ));
    }

    #[test]
    fn skips_trapping_div_and_rem_while_folding_safe_signed_arith() {
        let table = test_table();
        let mut b = builder(I8);
        let e = FuncBuilder::ENTRY;
        let min_i8 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0x80,
                bytes: 1,
            }),
            I8,
            O,
        );
        let neg_one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0xff,
                bytes: 1,
            }),
            I8,
            O,
        );
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
            I8,
            O,
        );
        let one_u32 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            U32,
            O,
        );
        let _div_ovf = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Div,
                l: min_i8,
                r: neg_one,
                ty: I8,
            },
            I8,
            O,
        );
        let _rem_zero = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Rem,
                l: min_i8,
                r: zero,
                ty: I8,
            },
            I8,
            O,
        );
        let shr = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Shr,
                l: min_i8,
                r: one_u32,
                ty: I8,
            },
            I8,
            O,
        );
        b.terminate(e, RTerm::Return(Some(shr)));
        let mut func = b.finish();

        let mut witnesses = Vec::new();
        assert!(fold_constant_comparisons(
            &mut func,
            &table,
            &mut witnesses,
            false
        ));
        func.verify(&table).expect("folded func verifies");
        crate::opt::witness::check_all(&witnesses, &func, &table).expect("witness checks");

        assert!(matches!(
            func.blocks[e].plain_ops[4].kind,
            OpKind::Binary {
                op: BinaryOp::Div,
                ..
            }
        ));
        assert!(matches!(
            func.blocks[e].plain_ops[5].kind,
            OpKind::Binary {
                op: BinaryOp::Rem,
                ..
            }
        ));
        assert!(matches!(
            func.blocks[e].plain_ops[6].kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 0xc0,
                bytes: 1
            })
        ));
    }
}
