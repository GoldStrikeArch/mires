//! Constant propagation and folding over JIR-R: promoted constant references, static and
//! known-variant discriminants, constant comparisons, settled asserts, and constant switches.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::bitset::BitSet;
use mires_marker_abi::host::{HostIntrinsic, HOST_PREFIX};
use mires_object::index_vec::IndexVec;

use crate::descriptor::{BindingRoot, Descriptor, JsOp, ReturnKind};
use crate::jir::interns::Interns;
use crate::jir::repr::{
    Carrier, CellId, Func, FuncMut, NativeMapAction, NativeMapKey, Op, OpKind, Proj, RBlockId,
    RCallee, RTerm, Root, ValueDef, ValueId,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, HostPayload, StandardOperation, TypeId,
    UnaryOp,
};
use crate::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldIdx, FloatWidth, IntWidth, SpecializedEnumRepr, TypeKind,
    VariantIdx, WireEnumRepr,
};
use crate::jir::TypeTable;
use crate::lower::fuse::{op_purity, Purity};

use super::super::cfg::{mask, mask_bits};
use super::super::witness::{ClosedWitness, CmpOp, ConstArithOp, IntBytes, ScalarBits};
use super::cleanup::DefLoc;
use super::{
    is_direct_non_cloned, peeled_desc, ptr_info_fast, reset_index_vec, signed_value, CfgCache,
    CfgMutation, DceScratch, OpPresence, RoundCache,
};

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
    scalar_consts: Option<&IndexVec<ValueId, Option<(u128, u8)>>>,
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
                let desc = table.field(ty, pending_variant.map(VariantIdx), FieldIdx(field))?;
                if desc.ty != field_ty {
                    return None;
                }
                // Transparent wrappers (`struct S(Result<i32, ()>)`, `ManuallyDrop<T>`, etc.)
                // encode their `ConstTree` directly at the inner field's type rather than wrapping
                // it in `ConstTree::Aggregate([inner])`. Projecting the transparent field keeps
                // `tree` intact and advances `ty`; any sibling ZST field declines safely.
                if pending_variant.is_none() {
                    if let Some(inner) = table.transparent_field(ty) {
                        if field == inner.field.as_u32() && inner.ty == field_ty {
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
                            if *variant != VariantIdx(expected) {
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
                let (raw, raw_bytes) = scalar_consts?.get(idx_val).copied().flatten()?;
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

fn collect_const_val_taints(func: &Func) -> IndexVec<ValueId, bool> {
    let n_values = func.values.len();
    let mut tainted: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
    let mut derived_from: Vec<(ValueId, ValueId)> = Vec::new();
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
                OpKind::Copy(src) | OpKind::Move(src) => {
                    if let Some(res) = op.result {
                        derived_from.push((res, *src));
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
                | OpKind::VtableEq { .. }
                | OpKind::Assert { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::SpillRead(_)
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
    if !derived_from.is_empty() {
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
    }
    tainted
}

fn collect_scalar_consts(func: &Func) -> IndexVec<ValueId, Option<(u128, u8)>> {
    let mut scalar_consts: IndexVec<ValueId, Option<(u128, u8)>> =
        IndexVec::from_elem(None, func.values.len());
    let mut has_scalars = false;
    let mut copy_moves: Vec<(ValueId, ValueId)> = Vec::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else {
                continue;
            };
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, width }) => {
                    scalar_consts[res] = Some((*bits, width.bytes()));
                    has_scalars = true;
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    copy_moves.push((res, *src));
                }
                _ => {}
            }
        }
    }
    if has_scalars && !copy_moves.is_empty() {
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
    scalar_consts
}

/// Whether `ty` (or any transitively inline-contained field/element) may carry interior mutability
/// (`UnsafeCell` / `SyncUnsafeCell` / opaque transparent wrapper).
pub(in crate::opt) fn contains_interior_mutability(
    table: &TypeTable,
    interns: Option<&Interns>,
    root: TypeId,
) -> bool {
    let mut cur = root;
    for _ in 0..8 {
        let Some(desc) = table.get(cur) else {
            return false;
        };
        if desc.js.transparent.is_some() {
            break;
        }
        match desc.kind {
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => {
                cur = element;
            }
            TypeKind::Tuple(_) | TypeKind::Adt { .. } => break,
            _ => return false,
        }
    }
    let mut stack = vec![cur];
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
    match peeled_desc(table, pointee).map(|d| &d.kind) {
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
    single_pool: &[(&ConstTree, TypeId)],
    seq_pool: &[(&[ConstTree], TypeId)],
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
    scalar_consts: Option<&IndexVec<ValueId, Option<(u128, u8)>>>,
    idx_val: ValueId,
    len: usize,
) -> Option<usize> {
    let (false, bits) = table.int_info(values[idx_val].ty)? else {
        return None;
    };
    let (raw, raw_bytes) = scalar_consts?.get(idx_val).copied().flatten()?;
    let idx = usize::try_from(mask_bits(mask(raw, raw_bytes), bits)).ok()?;
    (idx < len).then_some(idx)
}

fn apply_const_ptr_offset(
    table: &TypeTable,
    values: &IndexVec<ValueId, ValueDef>,
    scalar_consts: Option<&IndexVec<ValueId, Option<(u128, u8)>>>,
    index: usize,
    seq_len: usize,
    offset_val: ValueId,
) -> Option<usize> {
    let (signed, bits) = table.int_info(values[offset_val].ty)?;
    let (raw, raw_bytes) = scalar_consts?.get(offset_val).copied().flatten()?;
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
    func: &'a Func,
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    scalar_consts: Option<IndexVec<ValueId, Option<(u128, u8)>>>,
    tainted: Option<IndexVec<ValueId, bool>>,
    const_refs: IndexVec<ValueId, Option<ConstRefTarget>>,
    single_pool: Vec<(&'a ConstTree, TypeId)>,
    seq_pool: Vec<(&'a [ConstTree], TypeId)>,
    const_vals: Option<IndexVec<ValueId, Option<u32>>>,
    val_pool: Vec<(&'a ConstTree, TypeId)>,
    resolved: usize,
}

impl<'a> ConstRefEnv<'a> {
    fn new(
        func: &'a Func,
        table: &'a TypeTable,
        interns: Option<&'a Interns>,
        has_const_val: bool,
    ) -> Self {
        let tainted = has_const_val.then(|| collect_const_val_taints(func));
        let n_values = func.values.len();
        Self {
            func,
            table,
            interns,
            scalar_consts: None,
            tainted,
            const_refs: IndexVec::from_elem(None, n_values),
            single_pool: Vec::new(),
            seq_pool: Vec::new(),
            const_vals: has_const_val.then(|| IndexVec::from_elem(None, n_values)),
            val_pool: Vec::new(),
            resolved: 0,
        }
    }

    fn ensure_scalar_consts(&mut self) -> &IndexVec<ValueId, Option<(u128, u8)>> {
        let func = self.func;
        self.scalar_consts
            .get_or_insert_with(|| collect_scalar_consts(func))
    }

    fn scalars_for_path(
        &mut self,
        path: &[Proj],
    ) -> Option<&IndexVec<ValueId, Option<(u128, u8)>>> {
        if path.iter().any(|p| matches!(p, Proj::Index(_))) {
            Some(self.ensure_scalar_consts())
        } else {
            self.scalar_consts.as_ref()
        }
    }

    fn record_ref(&mut self, result: ValueId, target: ConstRefTarget) {
        self.const_refs[result] = Some(target);
        self.resolved += 1;
    }

    fn push_single(&mut self, result: ValueId, tree: &'a ConstTree, ty: TypeId) {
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
        let table = self.table;
        if let [Proj::Deref, rest @ ..] = path {
            let Some(src_target) = self.const_refs[src] else {
                return;
            };
            let Some((to_pt, false, to_is_raw)) = ptr_info_fast(table, res_ty) else {
                return;
            };
            if to_is_raw != is_raw_view || contains_interior_mutability(table, self.interns, to_pt)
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
                    let (elems, elem_ty) = self.seq_pool[seq_idx as usize];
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
                        Proj::Index(idx_val) => {
                            let scalars = Some(self.ensure_scalar_consts());
                            const_unsigned_index(table, values, scalars, idx_val, elems.len())
                        }
                        _ => None,
                    };
                    if let Some(elem_idx) = idx_opt {
                        if tail.is_empty() {
                            if elem_ty == to_pt {
                                self.record_ref(
                                    result,
                                    ConstRefTarget::Elem {
                                        seq_idx,
                                        index: elem_idx,
                                    },
                                );
                            }
                        } else {
                            let scalars = self.scalars_for_path(tail);
                            if let Some((sub_tree, sub_ty)) = project_const_tree(
                                table,
                                values,
                                scalars,
                                &elems[elem_idx],
                                elem_ty,
                                tail,
                            ) {
                                if sub_ty == to_pt {
                                    self.push_single(result, sub_tree, sub_ty);
                                }
                            }
                        }
                    }
                }
                ConstRefTarget::Single(s_idx) => {
                    let (base_tree, base_ty) = self.single_pool[s_idx as usize];
                    let scalars = self.scalars_for_path(rest);
                    if let Some((sub_tree, sub_ty)) =
                        project_const_tree(table, values, scalars, base_tree, base_ty, rest)
                    {
                        if sub_ty == to_pt {
                            self.push_single(result, sub_tree, sub_ty);
                        }
                    }
                }
                ConstRefTarget::Elem { seq_idx, index } => {
                    let (elems, elem_ty) = self.seq_pool[seq_idx as usize];
                    if let Some(base_tree) = elems.get(index) {
                        let scalars = self.scalars_for_path(rest);
                        if let Some((sub_tree, sub_ty)) =
                            project_const_tree(table, values, scalars, base_tree, elem_ty, rest)
                        {
                            if sub_ty == to_pt {
                                self.push_single(result, sub_tree, sub_ty);
                            }
                        }
                    }
                }
            }
        } else if !is_raw_view {
            let Some(src_idx) = self.const_vals.as_ref().and_then(|vals| vals[src]) else {
                return;
            };
            let Some((to_pt, false, false)) = ptr_info_fast(table, res_ty) else {
                return;
            };
            if contains_interior_mutability(table, self.interns, to_pt) {
                return;
            }
            let (base_tree, base_ty) = self.val_pool[src_idx as usize];
            let scalars = self.scalars_for_path(path);
            if let Some((sub_tree, sub_ty)) =
                project_const_tree(table, values, scalars, base_tree, base_ty, path)
            {
                if sub_ty == to_pt {
                    self.push_single(result, sub_tree, sub_ty);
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
        let Some((to_pt, false, _)) = ptr_info_fast(self.table, to) else {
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
        let (elems, elem_ty) = self.seq_pool[seq_idx as usize];
        if !ptr_info_fast(self.table, res_ty)
            .is_some_and(|(pt, is_mut, _)| !is_mut && pt == elem_ty)
        {
            return;
        }
        let table = self.table;
        let scalars = Some(self.ensure_scalar_consts());
        if let Some(new_idx) =
            apply_const_ptr_offset(table, values, scalars, index, elems.len(), delta)
        {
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
        let (elems, elem_ty) = self.seq_pool[seq_idx as usize];
        let table = self.table;
        if !ptr_info_fast(table, res_ty).is_some_and(|(pt, is_mut, _)| !is_mut && pt == elem_ty) {
            return;
        }
        let scalars = Some(self.ensure_scalar_consts());
        if let Some(elem_idx) = const_unsigned_index(table, values, scalars, idx_val, elems.len()) {
            self.record_ref(
                result,
                ConstRefTarget::Elem {
                    seq_idx,
                    index: elem_idx,
                },
            );
        }
    }

    fn seed_and_collect_prop_ops(&mut self, func: &'a Func) -> Vec<(RBlockId, usize)> {
        let mut prop_ops: Vec<(RBlockId, usize)> = Vec::new();
        let has_const_vals = self.const_vals.is_some();
        for (block_id, block) in func.blocks.iter_enumerated() {
            for (op_idx, op) in block.all_ops().enumerate() {
                let Some(result) = op.result else {
                    continue;
                };
                let res_def = func.values[result];
                if res_def.carrier != Carrier::Baseline {
                    continue;
                }
                match &op.kind {
                    OpKind::Const(ConstTree::Reference(inner)) => {
                        if let Some((pointee, false, _)) = ptr_info_fast(self.table, res_def.ty) {
                            if !contains_interior_mutability(self.table, self.interns, pointee) {
                                match (self.table.get(pointee).map(|d| &d.kind), inner.as_ref()) {
                                    (
                                        Some(TypeKind::Array { element, length }),
                                        ConstTree::Aggregate(elems),
                                    ) if elems.len() as u64 == *length => {
                                        let seq_idx = self.seq_pool.len() as u32;
                                        self.seq_pool.push((elems.as_slice(), *element));
                                        self.record_ref(
                                            result,
                                            ConstRefTarget::Seq { seq_idx, pointee },
                                        );
                                    }
                                    _ => self.push_single(result, inner.as_ref(), pointee),
                                }
                            }
                        }
                    }
                    OpKind::Const(ConstTree::ConstSlot { index, elements }) => {
                        if let Some((pointee, false, _)) = ptr_info_fast(self.table, res_def.ty) {
                            let idx = *index as usize;
                            if idx <= elements.len()
                                && !contains_interior_mutability(self.table, self.interns, pointee)
                            {
                                let seq_idx = self.seq_pool.len() as u32;
                                self.seq_pool.push((elements.as_slice(), pointee));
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
                        if let Some((pointee, false, _)) = ptr_info_fast(self.table, res_def.ty) {
                            if let Some(TypeKind::Slice(element)) =
                                self.table.get(pointee).map(|d| &d.kind)
                            {
                                if !contains_interior_mutability(self.table, self.interns, *element)
                                {
                                    let seq_idx = self.seq_pool.len() as u32;
                                    self.seq_pool.push((elems.as_slice(), *element));
                                    self.record_ref(
                                        result,
                                        ConstRefTarget::Seq { seq_idx, pointee },
                                    );
                                }
                            }
                        }
                    }
                    OpKind::Const(tree @ (ConstTree::Aggregate(_) | ConstTree::Variant { .. }))
                        if self.tainted.as_ref().is_some_and(|t| !t[result]) =>
                    {
                        if let Some(vals) = self.const_vals.as_mut() {
                            let idx = self.val_pool.len() as u32;
                            self.val_pool.push((tree, res_def.ty));
                            vals[result] = Some(idx);
                            self.resolved += 1;
                        }
                    }
                    OpKind::Copy(_) | OpKind::Move(_)
                        if has_const_vals
                            || ptr_info_fast(self.table, res_def.ty)
                                .is_some_and(|(_, is_mut, _)| !is_mut) =>
                    {
                        prop_ops.push((block_id, op_idx));
                    }
                    OpKind::BorrowView {
                        root: Root::Value(_),
                        mutable: false,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(_),
                        mutable: false,
                        ..
                    }
                    | OpKind::Cast {
                        kind: CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Subtype,
                        ..
                    }
                    | OpKind::Binary {
                        op: BinaryOp::Offset,
                        ..
                    } if ptr_info_fast(self.table, res_def.ty)
                        .is_some_and(|(_, is_mut, _)| !is_mut) =>
                    {
                        prop_ops.push((block_id, op_idx));
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.len() == 2
                            && ptr_info_fast(self.table, res_def.ty)
                                .is_some_and(|(_, is_mut, _)| !is_mut)
                            && self.interns.is_some_and(|i| {
                                matches!(
                                    i.str(*name),
                                    Some("offset" | "arith_offset" | "slice_get_unchecked")
                                )
                            }) =>
                    {
                        prop_ops.push((block_id, op_idx));
                    }
                    _ => {}
                }
            }
        }
        prop_ops
    }

    fn step_prop_op(&mut self, values: &IndexVec<ValueId, ValueDef>, op: &Op) {
        let Some(result) = op.result else {
            return;
        };
        if self.const_refs[result].is_some()
            || self
                .const_vals
                .as_ref()
                .is_some_and(|vals| vals[result].is_some())
        {
            return;
        }
        let res_def = values[result];
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => {
                if let Some(target) = self.const_refs[*src] {
                    let pointee = const_ref_pointee(target, &self.single_pool, &self.seq_pool);
                    if ptr_info_fast(self.table, res_def.ty)
                        .is_some_and(|(pt, is_mut, _)| !is_mut && pt == pointee)
                    {
                        self.record_ref(result, target);
                    }
                } else if self.tainted.as_ref().is_some_and(|t| !t[result]) {
                    if let Some(vals) = self.const_vals.as_mut() {
                        if let Some(src_idx) = vals[*src] {
                            let ty = self.val_pool[src_idx as usize].1;
                            if res_def.ty == ty {
                                vals[result] = Some(src_idx);
                                self.resolved += 1;
                            }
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

    fn resolve_prop_ops(&mut self, func: &Func, prop_ops: &[(RBlockId, usize)]) {
        if self.resolved == 0 || prop_ops.is_empty() {
            return;
        }
        for _ in 0..8 {
            let before = self.resolved;
            for &(block_id, op_idx) in prop_ops {
                if let Some(op) = func.blocks[block_id].op(op_idx) {
                    self.step_prop_op(&func.values, op);
                }
            }
            if self.resolved == before {
                break;
            }
        }
    }

    fn collect_read_rewrites(
        &self,
        func: &Func,
        read_ops: &[(RBlockId, usize, bool)],
    ) -> Vec<(RBlockId, usize, ConstTree)> {
        if self.single_pool.is_empty() && self.seq_pool.is_empty() {
            return Vec::new();
        }
        let mut rewrites: Vec<(RBlockId, usize, ConstTree)> = Vec::new();
        for &(block_id, op_idx, scalar_only) in read_ops {
            let op = &func.blocks[block_id].plain_ops[op_idx];
            let ptr = match &op.kind {
                OpKind::Deref(ptr) => *ptr,
                OpKind::Intrinsic { args, .. } if args.len() == 1 => args[0],
                _ => continue,
            };
            let Some(res) = op.result else {
                continue;
            };
            let Some(target) = self.const_refs.get(ptr).copied().flatten() else {
                continue;
            };
            let (tree, pointee) = match target {
                ConstRefTarget::Single(idx) => self.single_pool[idx as usize],
                ConstRefTarget::Elem { seq_idx, index } => {
                    let (elems, elem_ty) = self.seq_pool[seq_idx as usize];
                    let Some(t) = elems.get(index) else {
                        continue;
                    };
                    (t, elem_ty)
                }
                ConstRefTarget::Seq { .. } => continue,
            };
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline
                || res_def.ty != pointee
                || !is_direct_non_cloned(self.table, pointee)
                || self.table.crosses_transparent_union(pointee)
                || contains_interior_mutability(self.table, self.interns, pointee)
            {
                continue;
            }
            let tree_ok = if scalar_only {
                match tree {
                    ConstTree::Scalar { width, .. } => {
                        scalar_matches_pointee_size(self.table, pointee, width.bytes())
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
            rewrites.push((block_id, op_idx, tree.clone()));
        }
        rewrites
    }
}

/// Folds `Deref` and promoted immutable raw-pointer scalar reads (`read_via_copy`,
/// `volatile_load`, `unaligned_volatile_load`) of promoted constant references
/// (`Const(ConstTree::Reference(inner))`, `Const(ConstTree::Slice(elems))`,
/// `Const(ConstTree::ConstSlot { .. })`) through immutable `BorrowView`/`RawView`, pointer casts,
/// and constant `Offset`/`offset`/`arith_offset`/`slice_get_unchecked` directly into
/// `OpKind::Const(sub_tree)` for direct, non-cloned pointees.
pub(super) fn fold_const_ref_derefs(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
) -> bool {
    let mut read_ops: Vec<(RBlockId, usize, bool)> = Vec::new();
    let mut has_const_ref = false;
    let mut has_const_val = false;
    let mut has_non_deref_imm_val_borrow = false;
    for (block_id, block) in func.blocks.iter_enumerated() {
        let plain_len = block.plain_ops.len();
        for (op_idx, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::Deref(_) if op_idx < plain_len => {
                    if let Some(res) = op.result {
                        let res_def = func.values[res];
                        if res_def.carrier == Carrier::Baseline
                            && is_direct_non_cloned(table, res_def.ty)
                        {
                            read_ops.push((block_id, op_idx, false));
                        }
                    }
                }
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 1
                        && op_idx < plain_len
                        && interns.is_some_and(|i| {
                            matches!(
                                i.str(*name),
                                Some("read_via_copy" | "volatile_load" | "unaligned_volatile_load")
                            )
                        }) =>
                {
                    if let Some(res) = op.result {
                        let res_def = func.values[res];
                        if res_def.carrier == Carrier::Baseline
                            && is_direct_non_cloned(table, res_def.ty)
                        {
                            read_ops.push((block_id, op_idx, true));
                        }
                    }
                }
                OpKind::Const(
                    ConstTree::Reference(_) | ConstTree::ConstSlot { .. } | ConstTree::Slice(_),
                ) => {
                    if op
                        .result
                        .is_some_and(|r| func.values[r].carrier == Carrier::Baseline)
                    {
                        has_const_ref = true;
                    }
                }
                OpKind::Const(ConstTree::Aggregate(_) | ConstTree::Variant { .. }) => {
                    if op
                        .result
                        .is_some_and(|r| func.values[r].carrier == Carrier::Baseline)
                    {
                        has_const_val = true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(_),
                    path,
                    mutable: false,
                } if !matches!(path.first(), Some(Proj::Deref)) => {
                    has_non_deref_imm_val_borrow = true;
                }
                _ => {}
            }
        }
    }
    let has_const_val = has_const_val && has_non_deref_imm_val_borrow;
    if read_ops.is_empty() || (!has_const_ref && !has_const_val) {
        return false;
    }

    let rewrites = {
        let f = func.as_func();
        let mut env = ConstRefEnv::new(f, table, interns, has_const_val);
        let prop_ops = env.seed_and_collect_prop_ops(f);
        env.resolve_prop_ops(f, &prop_ops);
        env.collect_read_rewrites(f, &read_ops)
    };
    if rewrites.is_empty() {
        return false;
    }
    for (block_id, op_idx, new_tree) in rewrites {
        func.plain_ops_mut(block_id)[op_idx].kind = OpKind::Const(new_tree);
    }
    true
}

/// Folds `OpKind::Discriminant(base)` to `OpKind::Const(ConstTree::Scalar { .. })` when `base`'s
/// variant is statically known via `built_unpinned` (or the type has at most one inhabited
/// variant) and the discriminant's result type is an integer.
pub(super) fn fold_constant_discriminants(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cache: &mut RoundCache,
    scratch: &mut DceScratch,
) -> bool {
    let mut rewrites: Vec<(RBlockId, usize, u128, IntWidth)> = Vec::new();
    let mut pending: Vec<(RBlockId, usize, ValueId, IntWidth)> = Vec::new();
    let has_enum_ctor = cache
        .presence(func.as_func(), table)
        .has(OpPresence::ENUM_CTOR);
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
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
            let Some(width) = IntWidth::from_bits(bits) else {
                continue;
            };
            let bytes = width.bytes();
            let base_ty = func.values[base].ty;
            let base_desc = table.get(base_ty);
            if base_desc.is_some_and(|d| d.js.transparent.is_some()) {
                rewrites.push((block_id, op_idx, 0, width));
                continue;
            }
            let peeled = base_desc.map_or(base_ty, |d| d.js.peeled);
            let static_discr = match table.enum_repr(peeled) {
                None => Some(0),
                Some(EnumRepr::Wire(WireEnumRepr::State)) => {
                    (table.variant_count(peeled) <= 1).then_some(0)
                }
                Some(_) => {
                    let variants = table.variants(peeled);
                    let mut inhabited = variants.iter().filter(|variant| {
                        !variant
                            .fields
                            .iter()
                            .any(|field| uninhabited(table, field.ty))
                    });
                    let first = inhabited.next();
                    if inhabited.next().is_some() {
                        None
                    } else {
                        Some(first.map_or(0, |variant| variant.logical_discr))
                    }
                }
            };
            if let Some(discr) = static_discr {
                rewrites.push((block_id, op_idx, mask(discr as u128, bytes), width));
            } else if has_enum_ctor && func.values[base].carrier == Carrier::Baseline {
                pending.push((block_id, op_idx, base, width));
            }
        }
    }
    if !pending.is_empty() {
        // Skip computing `built_unpinned` if every remaining `Discriminant` reads a block parameter
        // (which `built_unpinned` never populates), in O(B + D) using `scratch.val_flags`.
        let should_check_built = if cache.is_built_valid() {
            true
        } else {
            reset_index_vec(&mut scratch.val_flags, func.values.len(), 0);
            for block in &func.blocks {
                for &p in &block.params {
                    scratch.val_flags[p] = 1;
                }
            }
            pending
                .iter()
                .any(|&(_, _, base, _)| scratch.val_flags[base] == 0)
        };
        if should_check_built {
            let built = cache.built(func.as_func(), table);
            if !built.is_empty() {
                for (block_id, op_idx, base, width) in pending {
                    let Some((ty, variant)) = built.get(base) else {
                        continue;
                    };
                    let Some(discr) =
                        table.logical_discriminant(table.peeled(ty), VariantIdx(variant))
                    else {
                        continue;
                    };
                    rewrites.push((block_id, op_idx, mask(discr as u128, width.bytes()), width));
                }
            }
        }
    }
    if rewrites.is_empty() {
        return false;
    }
    for (block_id, op_idx, bits, width) in rewrites {
        func.plain_ops_mut(block_id)[op_idx].kind =
            OpKind::Const(ConstTree::Scalar { bits, width });
    }
    true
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

const SLOT_UNVISITED: u32 = u32::MAX;
const SLOT_NON_CONST: u32 = u32::MAX - 1;
const SLOT_PENDING: u32 = u32::MAX - 2;
const SLOT_TYPE_ID: u32 = u32::MAX - 3;

struct BinaryEvalCx<'a> {
    values: &'a IndexVec<ValueId, ValueDef>,
    table: &'a TypeTable,
    slots: &'a IndexVec<ValueId, u32>,
    const_pool: &'a [(u128, u8)],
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
        let l_slot = *self.slots.get(l)?;
        if l_slot >= SLOT_TYPE_ID {
            return None;
        }
        let r_slot = *self.slots.get(r)?;
        if r_slot >= SLOT_TYPE_ID {
            return None;
        }
        let l_val = self.const_pool[l_slot as usize];
        let r_val = self.const_pool[r_slot as usize];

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
            if res_def.ty != ty && self.table.peeled(res_def.ty) != self.table.peeled(ty) {
                return None;
            }
            let witness_op = ConstArithOp::from_binary(binary)?;
            let r_ty = self.values[r].ty;
            let rhs_ok = match witness_op {
                ConstArithOp::Shl | ConstArithOp::Shr => {
                    r_ty == ty || self.table.int_info(r_ty).is_some()
                }
                _ => r_ty == ty || self.table.int_info(r_ty) == Some((signed, bits)),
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
            peeled_desc(self.table, ty).map(|d| &d.kind),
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
            peeled_desc(table, pt).map(|d| &d.kind),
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

fn build_param_incoming(func: &Func) -> BTreeMap<ValueId, Vec<ValueId>> {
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
    param_incoming
}

fn resolve_array_unsize_len(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    param_incoming: &mut Option<BTreeMap<ValueId, Vec<ValueId>>>,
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
                            peeled_desc(table, from_pt).map(|d| &d.kind),
                            peeled_desc(table, to_pt).map(|d| &d.kind),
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

        if func.blocks[RBlockId(0)].params.contains(&cur) {
            break 'walk UnsizeArrayLen::Unknown;
        }
        let incoming_args: Vec<ValueId> = {
            let map = param_incoming.get_or_insert_with(|| build_param_incoming(func));
            let Some(incoming) = map.get(&cur) else {
                break 'walk UnsizeArrayLen::Unknown;
            };
            if incoming.is_empty() {
                break 'walk UnsizeArrayLen::Unknown;
            }
            incoming.clone()
        };
        let mut combined = UnsizeArrayLen::Backedge;
        for arg in incoming_args {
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
pub(super) fn fold_array_unsize_ptr_metadata(func: &mut FuncMut<'_>, table: &TypeTable) -> bool {
    let mut has_ptr_meta = false;
    let mut has_array_to_slice_coercion = false;
    'scan: for b in &func.blocks {
        for op in &b.plain_ops {
            match op.kind {
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } if !has_ptr_meta => {
                    if let Some(res) = op.result {
                        if matches!(table.int_info(func.values[res].ty), Some((false, bits)) if IntWidth::from_bits(bits).is_some())
                            && is_slice_or_str_pointer(table, func.values[v].ty)
                        {
                            has_ptr_meta = true;
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    from,
                    to,
                    ..
                } if !has_array_to_slice_coercion && op.result.is_some() => {
                    if let (Some(from_pt), Some(to_pt)) =
                        (pointer_pointee(table, from), pointer_pointee(table, to))
                    {
                        if matches!(
                            (
                                peeled_desc(table, from_pt).map(|d| &d.kind),
                                peeled_desc(table, to_pt).map(|d| &d.kind),
                            ),
                            (Some(TypeKind::Array { .. }), Some(TypeKind::Slice(_)))
                        ) {
                            has_array_to_slice_coercion = true;
                        }
                    }
                }
                _ => {}
            }
            if has_ptr_meta && has_array_to_slice_coercion {
                break 'scan;
            }
        }
    }
    if !has_ptr_meta || !has_array_to_slice_coercion {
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

    let mut param_incoming: Option<BTreeMap<ValueId, Vec<ValueId>>> = None;
    let mut replacements: Vec<(RBlockId, usize, u128, IntWidth)> = Vec::new();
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
            let Some(width) = IntWidth::from_bits(bits) else {
                continue;
            };
            let bytes = width.bytes();
            if !is_slice_or_str_pointer(table, func.values[*v].ty) {
                continue;
            }
            in_stack.clear();
            let mut budget = 64usize;
            if let UnsizeArrayLen::Known(len) = resolve_array_unsize_len(
                func.as_func(),
                table,
                &defs,
                &mut param_incoming,
                *v,
                &mut in_stack,
                &mut budget,
            ) {
                let len_u128 = u128::from(len);
                if len_u128 <= mask(u128::MAX, bytes) {
                    replacements.push((bi, oi, len_u128, width));
                }
            }
        }
    }

    if replacements.is_empty() {
        return false;
    }
    for (bi, oi, bits, width) in replacements {
        func.plain_ops_mut(bi)[oi].kind = OpKind::Const(ConstTree::Scalar { bits, width });
    }
    true
}

pub(super) fn is_imm_byte_slice_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        peeled_desc(table, ty).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if matches!(
            peeled_desc(table, *pointee).map(|d| &d.kind),
            Some(TypeKind::Slice(elem))
                if matches!(
                    peeled_desc(table, *elem).map(|d| &d.kind),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W8,
                    })
                )
        )
    )
}

fn is_imm_str_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        peeled_desc(table, ty).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if matches!(
            peeled_desc(table, *pointee).map(|d| &d.kind),
            Some(TypeKind::Str)
        )
    )
}

#[inline]
pub(super) fn is_imm_byte_slice_to_str_cast(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    is_imm_str_ref(table, to) && is_imm_byte_slice_ref(table, from)
}

/// Simplifies immutable `&[u8] -> &str` round-trips in JIR-R SSA:
/// 1. `PtrMetadata(Cast(&[u8] -> &str, src))` -> `PtrMetadata(src)` (identical byte-length metadata).
/// 2. `Cast(&str -> &[u8], Cast(&[u8] -> &str, src))` -> `Copy(src)` when types and carriers match
///    (safe because `u8: Freeze` and both references are shared `&`).
///
/// Rewriting in SSA preserves dominance, liveness, byte-view planning, and lets DCE eliminate the
/// intermediate `&str` cast when no other uses remain.
pub(super) fn fold_imm_byte_slice_str_roundtrips(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
) -> bool {
    let mut str_src: BTreeMap<ValueId, (ValueId, TypeId)> = BTreeMap::new();
    for block in &func.blocks {
        for op in &block.plain_ops {
            let Some(res) = op.result else { continue };
            let OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Transmute,
                v: src,
                from,
                to,
            } = op.kind
            else {
                continue;
            };
            if is_imm_byte_slice_to_str_cast(table, from, to)
                && func.values[res].carrier == Carrier::Baseline
                && func.values[src].carrier == Carrier::Baseline
                && func.values[src].ty == from
            {
                str_src.insert(res, (src, from));
            }
        }
    }
    if str_src.is_empty() {
        return false;
    }

    enum RoundtripRewrite {
        PtrMeta { src: ValueId, from: TypeId },
        Copy(ValueId),
    }

    let mut rewrites: Vec<(RBlockId, usize, RoundtripRewrite)> = Vec::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            match op.kind {
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } => {
                    if let Some(&(src, from)) = str_src.get(&v) {
                        rewrites.push((bi, oi, RoundtripRewrite::PtrMeta { src, from }));
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Transmute,
                    v,
                    from,
                    to,
                } => {
                    let Some(res) = op.result else { continue };
                    if is_imm_str_ref(table, from) && is_imm_byte_slice_ref(table, to) {
                        if let Some(&(src, _)) = str_src.get(&v) {
                            let res_def = func.values[res];
                            let src_def = func.values[src];
                            if res_def.ty == src_def.ty && res_def.carrier == src_def.carrier {
                                rewrites.push((bi, oi, RoundtripRewrite::Copy(src)));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if rewrites.is_empty() {
        return false;
    }
    for (bi, oi, rewrite) in rewrites {
        let op = &mut func.plain_ops_mut(bi)[oi];
        match rewrite {
            RoundtripRewrite::PtrMeta { src, from } => {
                if let OpKind::Unary { v, ty, .. } = &mut op.kind {
                    *v = src;
                    *ty = from;
                }
            }
            RoundtripRewrite::Copy(src) => {
                op.kind = OpKind::Copy(src);
            }
        }
    }
    true
}

fn eval_int_to_int_const(
    raw: u128,
    raw_bytes: u8,
    from: TypeId,
    to: TypeId,
    table: &TypeTable,
) -> Option<(u128, u8)> {
    let (from_signed, from_bits) = table.int_info(from)?;
    let (_, to_bits) = table.int_info(to)?;
    let masked = mask(raw, raw_bytes);
    let extended = if from_signed {
        signed_value(masked, from_bits) as u128
    } else {
        mask_bits(masked, from_bits)
    };
    Some((mask_bits(extended, to_bits), (to_bits / 8).max(1) as u8))
}

impl BinaryEvalCx<'_> {
    #[inline]
    fn eval_const(
        &self,
        result: ValueId,
        binary: BinaryOp,
        l: ValueId,
        r: ValueId,
        ty: TypeId,
    ) -> Option<(u128, u8)> {
        match self.eval(result, binary, l, r, ty)? {
            FoldedBinary::Comparison { value, .. } => Some((u128::from(value), 1)),
            FoldedBinary::Arith { result: sb, .. } => Some((sb.bits, sb.bytes.as_u8())),
        }
    }
}

#[inline]
fn rewrite_folded_binary(
    kind: &mut OpKind,
    ty: TypeId,
    folded: FoldedBinary,
    witnesses: &mut Vec<ClosedWitness>,
) -> (u128, u8) {
    match folded {
        FoldedBinary::Comparison {
            value,
            witness_op,
            l,
            r,
        } => {
            witnesses.push(ClosedWitness::ConstFold {
                op: witness_op,
                ty,
                l,
                r,
                result: value,
            });
            let bits = u128::from(value);
            *kind = OpKind::Const(ConstTree::Scalar {
                bits,
                width: IntWidth::W8,
            });
            (bits, 1)
        }
        FoldedBinary::Arith {
            witness_op,
            result: sb,
            l,
            r,
        } => {
            witnesses.push(ClosedWitness::ConstArithFold {
                op: witness_op,
                ty,
                l,
                r,
                result: sb,
            });
            let bytes = sb.bytes.as_u8();
            let width = IntWidth::from_bytes(bytes).expect("IntBytes always maps to IntWidth");
            *kind = OpKind::Const(ConstTree::Scalar {
                bits: sb.bits,
                width,
            });
            (sb.bits, bytes)
        }
    }
}

fn apply_folded_binaries(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    slots: &IndexVec<ValueId, u32>,
    const_pool: &[(u128, u8)],
    binary_ops: &[(RBlockId, usize)],
    witnesses: &mut Vec<ClosedWitness>,
) -> bool {
    let mut changed = false;
    for &(block_id, op_idx) in binary_ops {
        let Some((ty, folded)) = ({
            let op = &func.blocks[block_id].plain_ops[op_idx];
            let Some(result) = op.result else {
                continue;
            };
            let OpKind::Binary {
                op: binary,
                l,
                r,
                ty,
            } = op.kind
            else {
                continue;
            };
            let cx = BinaryEvalCx {
                values: &func.values,
                table,
                slots,
                const_pool,
            };
            cx.eval(result, binary, l, r, ty).map(|folded| (ty, folded))
        }) else {
            continue;
        };
        let _ = rewrite_folded_binary(
            &mut func.plain_ops_mut(block_id)[op_idx].kind,
            ty,
            folded,
            witnesses,
        );
        changed = true;
    }
    changed
}

#[cfg(test)]
pub(super) fn fold_constant_comparisons(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    witnesses: &mut Vec<ClosedWitness>,
    try_unsize_ptr_meta: bool,
) -> bool {
    let mut changed = if try_unsize_ptr_meta {
        fold_array_unsize_ptr_metadata(func, table)
    } else {
        false
    };
    let mut scratch = DceScratch::default();
    changed |= fold_constant_comparisons_with(func, table, witnesses, true, &mut scratch);
    changed
}

struct ConstCompareSeed {
    const_type_ids: Option<IndexVec<ValueId, Option<u128>>>,
    const_type_id_count: usize,
    any_deferred_folded: bool,
    immediate_rewrites: Vec<(RBlockId, usize, TypeId, FoldedBinary)>,
}

fn seed_constant_comparisons(
    func: &Func,
    table: &TypeTable,
    has_type_id_const: bool,
    scratch: &mut DceScratch,
) -> ConstCompareSeed {
    let n_values = func.values.len();
    reset_index_vec(&mut scratch.val_slots, n_values, SLOT_UNVISITED);
    scratch.const_pool.clear();
    scratch.prop_ops.clear();
    scratch.deferred_bin.clear();

    let slots = &mut scratch.val_slots;
    let const_pool = &mut scratch.const_pool;
    let prop_ops = &mut scratch.prop_ops;
    let deferred_bin = &mut scratch.deferred_bin;

    let mut const_type_ids: Option<IndexVec<ValueId, Option<u128>>> = None;
    let mut const_type_id_count = 0usize;
    let mut any_deferred_folded = false;

    for block in &func.blocks {
        for &p in &block.params {
            if let Some(slot) = slots.get_mut(p) {
                *slot = SLOT_NON_CONST;
            }
        }
        if let Some(res) = block.invoke_op().and_then(|op| op.result) {
            if let Some(slot) = slots.get_mut(res) {
                *slot = SLOT_NON_CONST;
            }
        }
    }

    let mut immediate_rewrites: Vec<(RBlockId, usize, TypeId, FoldedBinary)> = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            let Some(result) = op.result else {
                continue;
            };
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, width }) => {
                    let idx = const_pool.len() as u32;
                    if idx < SLOT_TYPE_ID {
                        const_pool.push((*bits, width.bytes()));
                        slots[result] = idx;
                    } else {
                        slots[result] = SLOT_NON_CONST;
                    }
                }
                OpKind::Const(tree) if has_type_id_const => {
                    if let Some((_, bits)) = crate::opt::type_id_fold::extract_const_type_id(tree) {
                        let tids = const_type_ids
                            .get_or_insert_with(|| IndexVec::from_elem(None, n_values));
                        if tids[result].is_none() {
                            tids[result] = Some(bits);
                            const_type_id_count += 1;
                        }
                        slots[result] = SLOT_TYPE_ID;
                    } else {
                        slots[result] = SLOT_NON_CONST;
                    }
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    let s = slots[*src];
                    if s < SLOT_TYPE_ID {
                        slots[result] = s;
                    } else if s == SLOT_TYPE_ID {
                        if let Some(tids) = const_type_ids.as_mut() {
                            if let Some(bits) = tids[*src] {
                                if tids[result].is_none() {
                                    tids[result] = Some(bits);
                                    const_type_id_count += 1;
                                }
                            }
                        }
                        slots[result] = SLOT_TYPE_ID;
                    } else if s == SLOT_NON_CONST {
                        slots[result] = SLOT_NON_CONST;
                    } else {
                        slots[result] = SLOT_PENDING;
                        prop_ops.push((block_id, op_idx));
                    }
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v,
                    to,
                    ..
                } if has_type_id_const => {
                    let s = slots[*v];
                    if s == SLOT_TYPE_ID && table.int_info(*to).is_some_and(|(_, b)| b == 128) {
                        if let Some(bits) = const_type_ids
                            .as_ref()
                            .and_then(|tids| tids.get(*v).copied().flatten())
                        {
                            let idx = const_pool.len() as u32;
                            if idx < SLOT_TYPE_ID {
                                const_pool.push((bits, 16));
                                slots[result] = idx;
                            } else {
                                slots[result] = SLOT_NON_CONST;
                            }
                        } else {
                            slots[result] = SLOT_NON_CONST;
                        }
                    } else if (s == SLOT_UNVISITED || s == SLOT_PENDING)
                        && table.int_info(*to).is_some_and(|(_, b)| b == 128)
                    {
                        slots[result] = SLOT_PENDING;
                        prop_ops.push((block_id, op_idx));
                    } else {
                        slots[result] = SLOT_NON_CONST;
                    }
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v,
                    from,
                    to,
                } => {
                    let s = slots[*v];
                    if s < SLOT_TYPE_ID {
                        let (raw, rb) = const_pool[s as usize];
                        if let Some(out) = eval_int_to_int_const(raw, rb, *from, *to, table) {
                            let idx = const_pool.len() as u32;
                            if idx < SLOT_TYPE_ID {
                                const_pool.push(out);
                                slots[result] = idx;
                            } else {
                                slots[result] = SLOT_NON_CONST;
                            }
                        } else {
                            slots[result] = SLOT_NON_CONST;
                        }
                    } else if s == SLOT_UNVISITED || s == SLOT_PENDING {
                        slots[result] = SLOT_PENDING;
                        prop_ops.push((block_id, op_idx));
                    } else {
                        slots[result] = SLOT_NON_CONST;
                    }
                }
                OpKind::Binary {
                    op: binary,
                    l,
                    r,
                    ty,
                } => {
                    let binary = *binary;
                    let l = *l;
                    let r = *r;
                    let ty = *ty;
                    let ls = slots[l];
                    let rs = slots[r];
                    if ls < SLOT_TYPE_ID && rs < SLOT_TYPE_ID {
                        let cx = BinaryEvalCx {
                            values: &func.values,
                            table,
                            slots,
                            const_pool,
                        };
                        if let Some(folded) = cx.eval(result, binary, l, r, ty) {
                            let out = match &folded {
                                FoldedBinary::Comparison { value, .. } => (u128::from(*value), 1),
                                FoldedBinary::Arith { result: sb, .. } => {
                                    (sb.bits, sb.bytes.as_u8())
                                }
                            };
                            if deferred_bin.is_empty() {
                                immediate_rewrites.push((block_id, op_idx, ty, folded));
                            } else {
                                deferred_bin.push((block_id, op_idx));
                                any_deferred_folded = true;
                            }
                            let idx = const_pool.len() as u32;
                            if idx < SLOT_TYPE_ID {
                                const_pool.push(out);
                                slots[result] = idx;
                            } else {
                                slots[result] = SLOT_NON_CONST;
                            }
                        } else {
                            slots[result] = SLOT_NON_CONST;
                        }
                    } else if (ls < SLOT_TYPE_ID || ls == SLOT_UNVISITED || ls == SLOT_PENDING)
                        && (rs < SLOT_TYPE_ID || rs == SLOT_UNVISITED || rs == SLOT_PENDING)
                    {
                        slots[result] = SLOT_PENDING;
                        prop_ops.push((block_id, op_idx));
                        deferred_bin.push((block_id, op_idx));
                    } else {
                        slots[result] = SLOT_NON_CONST;
                    }
                }
                _ => {
                    slots[result] = SLOT_NON_CONST;
                }
            }
        }
    }

    ConstCompareSeed {
        const_type_ids,
        const_type_id_count,
        any_deferred_folded,
        immediate_rewrites,
    }
}

fn propagate_deferred_comparisons(
    func: &Func,
    table: &TypeTable,
    const_type_ids: &mut Option<IndexVec<ValueId, Option<u128>>>,
    const_type_id_count: usize,
    any_deferred_folded: &mut bool,
    scratch: &mut DceScratch,
) -> bool {
    let slots = &mut scratch.val_slots;
    let const_pool = &mut scratch.const_pool;
    let prop_ops = &scratch.prop_ops;

    let mut resolved = const_pool.len() + const_type_id_count;
    for _ in 1..8 {
        let before = resolved;
        for &(block_id, op_idx) in prop_ops.iter() {
            let op = &func.blocks[block_id].plain_ops[op_idx];
            let Some(result) = op.result else {
                continue;
            };
            if slots[result] < SLOT_TYPE_ID {
                continue;
            }
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) => {
                    let s = slots[*src];
                    if s < SLOT_TYPE_ID {
                        slots[result] = s;
                        resolved += 1;
                    } else if s == SLOT_TYPE_ID && slots[result] != SLOT_TYPE_ID {
                        if let Some(tids) = const_type_ids.as_mut() {
                            if let Some(bits) = tids[*src] {
                                tids[result] = Some(bits);
                                slots[result] = SLOT_TYPE_ID;
                                resolved += 1;
                            }
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v,
                    ..
                } => {
                    if slots[*v] == SLOT_TYPE_ID {
                        if let Some(bits) = const_type_ids
                            .as_ref()
                            .and_then(|tids| tids.get(*v).copied().flatten())
                        {
                            let idx = const_pool.len() as u32;
                            if idx < SLOT_TYPE_ID {
                                const_pool.push((bits, 16));
                                slots[result] = idx;
                                resolved += 1;
                            }
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v,
                    from,
                    to,
                } => {
                    let s = slots[*v];
                    if s < SLOT_TYPE_ID {
                        let (raw, rb) = const_pool[s as usize];
                        if let Some(out) = eval_int_to_int_const(raw, rb, *from, *to, table) {
                            let idx = const_pool.len() as u32;
                            if idx < SLOT_TYPE_ID {
                                const_pool.push(out);
                                slots[result] = idx;
                                resolved += 1;
                            }
                        }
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
                        slots,
                        const_pool,
                    };
                    if let Some(out) = cx.eval_const(result, *binary, *l, *r, *ty) {
                        let idx = const_pool.len() as u32;
                        if idx < SLOT_TYPE_ID {
                            const_pool.push(out);
                            slots[result] = idx;
                            resolved += 1;
                            *any_deferred_folded = true;
                        }
                    }
                }
                _ => {}
            }
        }
        if resolved == before {
            return true;
        }
    }
    false
}

/// Folds constant integer/bool comparisons and pure wrapping integer binary arithmetic ops to
/// scalar constants, propagating derived constants to a short fixpoint so multi-step expressions
/// (such as `(1 << 4) - 1` or `size_of::<T>() * 4 < 32`) fold completely with independent witnesses.
pub(super) fn fold_constant_comparisons_with(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    witnesses: &mut Vec<ClosedWitness>,
    has_type_id_const: bool,
    scratch: &mut DceScratch,
) -> bool {
    let mut seed = seed_constant_comparisons(func, table, has_type_id_const, scratch);
    let mut changed = false;
    for (block_id, op_idx, ty, folded) in seed.immediate_rewrites {
        let _ = rewrite_folded_binary(
            &mut func.plain_ops_mut(block_id)[op_idx].kind,
            ty,
            folded,
            witnesses,
        );
        changed = true;
    }
    if scratch.deferred_bin.is_empty()
        || (scratch.const_pool.is_empty() && seed.const_type_id_count == 0)
    {
        return changed;
    }

    let converged = propagate_deferred_comparisons(
        func,
        table,
        &mut seed.const_type_ids,
        seed.const_type_id_count,
        &mut seed.any_deferred_folded,
        scratch,
    );
    if scratch.const_pool.is_empty() || (!seed.any_deferred_folded && converged) {
        return changed;
    }
    changed
        | apply_folded_binaries(
            func,
            table,
            &scratch.val_slots,
            &scratch.const_pool,
            &scratch.deferred_bin,
            witnesses,
        )
}

fn propagate_bitand_consts_and_align(
    func: &Func,
    table: &TypeTable,
    agg_def: Option<&IndexVec<ValueId, Option<(RBlockId, usize)>>>,
    aligned_ptrs: &mut Option<IndexVec<ValueId, u64>>,
    const_count: &mut usize,
    aligned_count: &mut usize,
    scratch: &mut DceScratch,
) {
    let slots = &mut scratch.val_slots;
    let prop_ops = &scratch.prop_ops;
    for _ in 0..4 {
        let before = *const_count + *aligned_count;
        for &(block_id, op_idx) in prop_ops.iter() {
            let op = &func.blocks[block_id].plain_ops[op_idx];
            let Some(result) = op.result else {
                continue;
            };
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) => {
                    if slots[result] == u32::MAX && slots[*src] != u32::MAX {
                        slots[result] = slots[*src];
                        *const_count += 1;
                    }
                    if let Some(aligned) = aligned_ptrs.as_mut() {
                        if aligned[result] == 0 && aligned[*src] != 0 {
                            aligned[result] = aligned[*src];
                            *aligned_count += 1;
                        }
                    }
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    if let Some((ab, aoi)) = agg_def.and_then(|d| d[*base]) {
                        if let OpKind::Aggregate {
                            variant: agg_var,
                            fields,
                            ..
                        } = &func.blocks[ab].plain_ops[aoi].kind
                        {
                            if *agg_var == variant.unwrap_or(0) {
                                if let Some(&fv) = fields.get(*field as usize) {
                                    if slots[result] == u32::MAX && slots[fv] != u32::MAX {
                                        slots[result] = slots[fv];
                                        *const_count += 1;
                                    }
                                    if let Some(aligned) = aligned_ptrs.as_mut() {
                                        if aligned[result] == 0 && aligned[fv] != 0 {
                                            aligned[result] = aligned[fv];
                                            *aligned_count += 1;
                                        }
                                    }
                                }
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
                } => {
                    let need_c = slots[result] == u32::MAX && slots[*v] != u32::MAX;
                    let need_a = aligned_ptrs
                        .as_ref()
                        .is_some_and(|a| a[result] == 0 && a[*v] != 0);
                    if need_c || need_a {
                        let same_size = *from == *to
                            || table
                                .get(*from)
                                .and_then(|d| d.layout.size())
                                .zip(table.get(*to).and_then(|d| d.layout.size()))
                                .is_some_and(|(a, b)| a == b);
                        if same_size {
                            if need_c {
                                slots[result] = slots[*v];
                                *const_count += 1;
                            }
                            if need_a {
                                if let Some(aligned) = aligned_ptrs.as_mut() {
                                    aligned[result] = aligned[*v];
                                    *aligned_count += 1;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if *const_count + *aligned_count == before {
            break;
        }
    }
}

fn rewrite_folded_bitands(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    aligned_ptrs: Option<&IndexVec<ValueId, u64>>,
    scratch: &DceScratch,
) -> bool {
    let slots = &scratch.val_slots;
    let const_pool = &scratch.const_pool;
    let mut changed = false;
    for &(block_id, op_idx) in scratch.deferred_bin.iter() {
        let replacement = {
            let op = &func.blocks[block_id].plain_ops[op_idx];
            let OpKind::Binary {
                op: BinaryOp::BitAnd,
                l,
                r,
                ty,
            } = op.kind
            else {
                continue;
            };
            let lc = slots
                .get(l)
                .copied()
                .filter(|&i| i != u32::MAX)
                .map(|i| const_pool[i as usize]);
            let rc = slots
                .get(r)
                .copied()
                .filter(|&i| i != u32::MAX)
                .map(|i| const_pool[i as usize]);
            if lc.is_none() && rc.is_none() {
                continue;
            }
            let la = aligned_ptrs
                .and_then(|a| a.get(l).copied())
                .filter(|&a| a != 0);
            let ra = aligned_ptrs
                .and_then(|a| a.get(r).copied())
                .filter(|&a| a != 0);
            if let (Some((lb, lbytes)), Some((rb, rbytes))) = (lc, rc) {
                let Some((_, bits_width)) = table.int_info(ty) else {
                    continue;
                };
                let Some(width) = IntWidth::from_bits(bits_width) else {
                    continue;
                };
                let folded = mask(lb, lbytes) & mask(rb, rbytes);
                Some((mask(folded, width.bytes()), width))
            } else {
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
                    let Some((_, bits_width)) = table.int_info(ty) else {
                        continue;
                    };
                    let Some(width) = IntWidth::from_bits(bits_width) else {
                        continue;
                    };
                    Some((0, width))
                } else {
                    None
                }
            }
        };
        if let Some((bits, width)) = replacement {
            func.plain_ops_mut(block_id)[op_idx].kind =
                OpKind::Const(ConstTree::Scalar { bits, width });
            changed = true;
        }
    }
    changed
}

/// Folds `BitAnd` when either:
/// - both operands are scalar constants (`c1 & c2`), or
/// - one operand is an aligned storage pointer (cast via `Transmute` / `PointerExposeProvenance`
///   from a zero-offset `BorrowView` / `RawView` whose pointee has power-of-two alignment `A >= 2`)
///   and the other is a constant mask whose bits all lie below `A` (e.g. `bits & 1` on
///   `&[core::fmt::rt::Argument; N]` inside `Arguments::as_str()`), which is statically `0`.
pub(super) fn fold_bitand_and_aligned_ptrs(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cache: &mut RoundCache,
    has_empty_path_view: bool,
    scratch: &mut DceScratch,
) -> bool {
    let n_values = func.values.len();
    reset_index_vec(&mut scratch.val_slots, n_values, u32::MAX);
    reset_index_vec(&mut scratch.val_flags, n_values, 0);
    scratch.const_pool.clear();
    scratch.prop_ops.clear();
    scratch.deferred_bin.clear();

    let slots = &mut scratch.val_slots;
    let may_prop = &mut scratch.val_flags;
    let const_pool = &mut scratch.const_pool;
    let prop_ops = &mut scratch.prop_ops;
    let bitand_ops = &mut scratch.deferred_bin;

    let mut aligned_ptrs: Option<IndexVec<ValueId, u64>> = None;
    let mut agg_ops: Vec<(ValueId, RBlockId, usize)> = Vec::new();
    let mut has_field_prop = false;
    let mut const_count = 0usize;
    let mut aligned_count = 0usize;

    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if matches!(
                op.kind,
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    ..
                }
            ) {
                bitand_ops.push((block_id, op_idx));
            }
            let Some(result) = op.result else {
                continue;
            };
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, width }) => {
                    let idx = const_pool.len() as u32;
                    if idx != u32::MAX {
                        const_pool.push((*bits, width.bytes()));
                        slots[result] = idx;
                        may_prop[result] = 1;
                        const_count += 1;
                    }
                }
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }
                    if has_empty_path_view && path.is_empty() =>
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
                        let aligned =
                            aligned_ptrs.get_or_insert_with(|| IndexVec::from_elem(0, n_values));
                        aligned[result] = align;
                        may_prop[result] = 1;
                        aligned_count += 1;
                    }
                }
                OpKind::Aggregate { .. } => {
                    agg_ops.push((result, block_id, op_idx));
                }
                OpKind::Field { .. } => {
                    has_field_prop = true;
                    may_prop[result] = 1;
                    prop_ops.push((block_id, op_idx));
                }
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Cast {
                    kind:
                        CastKind::Transmute
                        | CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::PointerExposeProvenance
                        | CastKind::IntToInt,
                    ..
                } => {
                    may_prop[result] = 1;
                    prop_ops.push((block_id, op_idx));
                }
                _ => {}
            }
        }
    }

    if const_count == 0 || bitand_ops.is_empty() {
        return false;
    }

    // Both operands of any foldable `BitAnd` (either `c1 & c2` or `aligned & mask`) must come from
    // a scalar constant, aligned empty-path view, or propagatable `Copy`/`Move`/`Field`/`Cast`.
    let mut all_already_const = true;
    bitand_ops.retain(|&(block_id, op_idx)| {
        let OpKind::Binary {
            op: BinaryOp::BitAnd,
            l,
            r,
            ..
        } = func.blocks[block_id].plain_ops[op_idx].kind
        else {
            return false;
        };
        if may_prop[l] == 0 || may_prop[r] == 0 {
            return false;
        }
        if slots[l] == u32::MAX || slots[r] == u32::MAX {
            all_already_const = false;
        }
        true
    });
    if bitand_ops.is_empty() {
        return false;
    }

    if !all_already_const && !scratch.prop_ops.is_empty() {
        let agg_def: Option<IndexVec<ValueId, Option<(RBlockId, usize)>>> =
            if has_field_prop && !agg_ops.is_empty() {
                let pinned = cache.pinned(func.as_func());
                let mut defs: IndexVec<ValueId, Option<(RBlockId, usize)>> =
                    IndexVec::from_elem(None, n_values);
                let mut any = false;
                for (res, b_id, oi) in agg_ops {
                    if !pinned[res] {
                        defs[res] = Some((b_id, oi));
                        any = true;
                    }
                }
                any.then_some(defs)
            } else {
                None
            };

        propagate_bitand_consts_and_align(
            func,
            table,
            agg_def.as_ref(),
            &mut aligned_ptrs,
            &mut const_count,
            &mut aligned_count,
            scratch,
        );
    }

    rewrite_folded_bitands(func, table, aligned_ptrs.as_ref(), scratch)
}

/// An `Assert` whose condition is a constant that equals `expected` can never fire: deleted.
///
/// This is the JIR spelling of the two `if (false) __rt.js_abort(..)` residues row 25 of
/// phase-3.md counted in `as_chunks`: the divisor is a literal, the comparison folded (above or
/// in MIR), and the assert is settled at compile time. An assert whose constant condition
/// *disagrees* with `expected` always fires and is kept — deleting a throw would change what the
/// function does.
pub(super) fn remove_settled_asserts(func: &mut FuncMut<'_>, scratch: &mut DceScratch) -> bool {
    const UNKNOWN: u8 = 0;
    const FALSE: u8 = 1;
    const TRUE: u8 = 2;

    reset_index_vec(&mut scratch.val_flags, func.values.len(), UNKNOWN);
    let const_bool = &mut scratch.val_flags;
    let mut has_consts = false;
    let mut settled_blocks: Vec<RBlockId> = Vec::new();
    let mut deferred_asserts: Vec<(RBlockId, ValueId, bool)> = Vec::new();

    for (block_id, block) in func.blocks.iter_enumerated() {
        let mut block_settled = false;
        for op in &block.plain_ops {
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, width }) => {
                    if let Some(result) = op.result {
                        const_bool[result] = if mask(*bits, width.bytes()) != 0 {
                            TRUE
                        } else {
                            FALSE
                        };
                        has_consts = true;
                    }
                }
                OpKind::Assert { cond, expected, .. } => match const_bool.get(*cond).copied() {
                    Some(TRUE) if *expected => block_settled = true,
                    Some(FALSE) if !*expected => block_settled = true,
                    Some(UNKNOWN) => deferred_asserts.push((block_id, *cond, *expected)),
                    _ => {}
                },
                _ => {}
            }
        }
        if block_settled {
            settled_blocks.push(block_id);
        }
    }
    if !has_consts {
        return false;
    }
    for (block_id, cond, expected) in deferred_asserts {
        let settled = match const_bool.get(cond).copied() {
            Some(TRUE) => expected,
            Some(FALSE) => !expected,
            _ => false,
        };
        if settled && !settled_blocks.contains(&block_id) {
            settled_blocks.push(block_id);
        }
    }
    if settled_blocks.is_empty() {
        return false;
    }
    let mut changed = false;
    for block_id in settled_blocks {
        let plain_ops = func.plain_ops_mut(block_id);
        let before = plain_ops.len();
        plain_ops.retain(|op| match &op.kind {
            OpKind::Assert { cond, expected, .. } => match const_bool.get(*cond).copied() {
                Some(TRUE) => !*expected,
                Some(FALSE) => *expected,
                _ => true,
            },
            _ => true,
        });
        changed |= plain_ops.len() != before;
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
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    witnesses: &mut Vec<ClosedWitness>,
    cache: &mut RoundCache,
    scratch: &mut DceScratch,
) -> CfgMutation {
    let n_values = func.values.len();
    reset_index_vec(&mut scratch.val_flags, n_values, 0);
    scratch.switch_blocks.clear();

    let is_switch_scrut = &mut scratch.val_flags;
    let switch_blocks = &mut scratch.switch_blocks;
    let mut remaining_scruts = 0usize;
    for (block_id, block) in func.blocks.iter_enumerated() {
        if let RTerm::Switch { scrut, .. } = &block.term {
            if let Some(slot) = is_switch_scrut.get_mut(*scrut) {
                if *slot == 0 {
                    *slot = 1;
                    remaining_scruts += 1;
                }
            }
            switch_blocks.push(block_id);
        }
    }
    if switch_blocks.is_empty() {
        return CfgMutation::Unchanged;
    }

    // Block parameters and Invoke results can never be `Const` or `Discriminant`.
    for block in &func.blocks {
        for &p in &block.params {
            if let Some(slot) = is_switch_scrut.get_mut(p) {
                if *slot == 1 {
                    *slot = 0;
                    remaining_scruts -= 1;
                }
            }
        }
        if let Some(res) = block.invoke_op().and_then(|op| op.result) {
            if let Some(slot) = is_switch_scrut.get_mut(res) {
                if *slot == 1 {
                    *slot = 0;
                    remaining_scruts -= 1;
                }
            }
        }
    }
    if remaining_scruts == 0 {
        return CfgMutation::Unchanged;
    }

    enum ScrutVal {
        Const(u128, u8),
        Discr(i128),
    }

    let mut scrut_vals: Vec<(ValueId, ScrutVal)> = Vec::new();
    let mut pending_discrs: Vec<(ValueId, ValueId)> = Vec::new();
    'scan: for block in &func.blocks {
        for op in &block.plain_ops {
            let Some(result) = op.result else {
                continue;
            };
            if is_switch_scrut[result] == 0 {
                continue;
            }
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, width }) => {
                    scrut_vals.push((result, ScrutVal::Const(*bits, width.bytes())));
                }
                OpKind::Discriminant(base) => {
                    let ty = func.values[*base].ty;
                    if let Some(discr) = static_discriminant(table, ty) {
                        scrut_vals.push((result, ScrutVal::Discr(discr)));
                    } else {
                        pending_discrs.push((result, *base));
                    }
                }
                _ => {}
            }
            remaining_scruts -= 1;
            if remaining_scruts == 0 {
                break 'scan;
            }
        }
    }
    if !pending_discrs.is_empty() {
        let should_check_built = if cache.is_built_valid() {
            true
        } else if !cache
            .presence(func.as_func(), table)
            .has(OpPresence::ENUM_CTOR)
        {
            false
        } else {
            reset_index_vec(&mut scratch.val_flags, n_values, 0);
            for block in &func.blocks {
                for &p in &block.params {
                    scratch.val_flags[p] = 1;
                }
            }
            pending_discrs
                .iter()
                .any(|&(_, base)| scratch.val_flags[base] == 0)
        };
        if should_check_built {
            let built = cache.built(func.as_func(), table);
            if !built.is_empty() {
                for (result, base) in pending_discrs {
                    if let Some((ty, variant)) = built.get(base) {
                        if let Some(discr) =
                            table.logical_discriminant(table.peeled(ty), VariantIdx(variant))
                        {
                            scrut_vals.push((result, ScrutVal::Discr(discr)));
                        }
                    }
                }
            }
        }
    }
    if scrut_vals.is_empty() {
        return CfgMutation::Unchanged;
    }
    reset_index_vec(&mut scratch.val_slots, n_values, u32::MAX);
    let resolved_idx = &mut scratch.val_slots;
    for (idx, &(val, _)) in scrut_vals.iter().enumerate() {
        resolved_idx[val] = idx as u32;
    }

    let mut changed = false;
    for &block_id in switch_blocks.iter() {
        let taken = {
            let block = &func.blocks[block_id];
            let RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } = &block.term
            else {
                continue;
            };
            let Some(&idx) = resolved_idx.get(*scrut) else {
                continue;
            };
            if idx == u32::MAX {
                continue;
            }
            let width = table
                .int_info(*scrut_ty)
                .and_then(|(_, bits)| IntBytes::from_bits(bits))
                .unwrap_or(IntBytes::B16);
            let Some((bits, bytes)) = (match scrut_vals[idx as usize].1 {
                ScrutVal::Const(b, w) => IntBytes::from_bytes(w).map(|ib| (b, ib)),
                ScrutVal::Discr(discr) => Some((discr as u128, width)),
            }) else {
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
            witnesses.push(ClosedWitness::BranchFold {
                scrut: bits,
                bytes,
                cases: cases
                    .iter()
                    .map(|case| (case.value, case.target.block))
                    .collect(),
                default: default.block,
                taken: taken.block,
            });
            taken
        };
        *func.term_mut(block_id) = RTerm::Goto(taken);
        changed = true;
    }
    CfgMutation::cfg_if(changed)
}

/// Collapses an exhaustive `Switch` over an enum `OpKind::Discriminant` whose `default` arm is a
/// pure-empty `RTerm::Unreachable` block: promotes one arm (preferring an empty/cold arm) to
/// `default` and removes it from `cases`, turning 2-variant `IntTag`/enum switches into a single
/// comparison `if`/`else` without a dead unreachable branch.
pub(super) fn collapse_exhaustive_enum_switches(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    scratch: &mut DceScratch,
) -> CfgMutation {
    scratch.switch_blocks.clear();
    for (bid, block) in func.blocks.iter_enumerated() {
        if let RTerm::Switch { cases, default, .. } = &block.term {
            if cases.len() >= 2
                && default.block != bid
                && func.blocks[default.block].plain_ops.is_empty()
                && matches!(func.blocks[default.block].term, RTerm::Unreachable)
            {
                scratch.switch_blocks.push(bid);
            }
        }
    }
    if scratch.switch_blocks.is_empty() {
        return CfgMutation::Unchanged;
    }

    let n_values = func.values.len();
    reset_index_vec(&mut scratch.val_slots, n_values, u32::MAX);
    reset_index_vec(&mut scratch.val_remap, n_values, None);
    for block in &func.blocks {
        for op in &block.plain_ops {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::Discriminant(base) => scratch.val_slots[res] = base.0,
                OpKind::Copy(src) | OpKind::Move(src) => scratch.val_remap[res] = Some(*src),
                _ => {}
            }
        }
    }

    let discr_base = &scratch.val_slots;
    let copy_src = &scratch.val_remap;
    let resolve_discr_base = |mut v: ValueId| -> Option<ValueId> {
        for _ in 0..8 {
            let base = discr_base[v];
            if base != u32::MAX {
                return Some(ValueId(base));
            }
            if let Some(src) = copy_src[v] {
                v = src;
            } else {
                break;
            }
        }
        None
    };

    let mut rewrites: Vec<(RBlockId, usize)> = Vec::new();
    for &bid in &scratch.switch_blocks {
        let block = &func.blocks[bid];
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            ..
        } = &block.term
        else {
            continue;
        };
        let Some(base) = resolve_discr_base(*scrut) else {
            continue;
        };
        let base_ty = func.values[base].ty;
        if table.transparent_field(base_ty).is_some() {
            continue;
        }
        let peeled = table.peeled(base_ty);
        let Some(repr) = table.enum_repr(peeled) else {
            continue;
        };
        if matches!(repr, EnumRepr::Wire(WireEnumRepr::State)) {
            continue;
        }
        let Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        }) = table.get(peeled).map(|d| &d.kind)
        else {
            continue;
        };
        let width = table
            .int_info(*scrut_ty)
            .and_then(|(_, bits)| IntBytes::from_bits(bits))
            .unwrap_or(IntBytes::B16);
        let mut inhabited_discrs: BTreeSet<u128> = BTreeSet::new();
        for variant in variants {
            if !variant.fields.iter().any(|f| uninhabited(table, f.ty)) {
                inhabited_discrs.insert(mask(variant.logical_discr as u128, width.as_u8()));
            }
        }
        if inhabited_discrs.len() < 2 || cases.len() != inhabited_discrs.len() {
            continue;
        }
        let mut case_discrs: BTreeSet<u128> = BTreeSet::new();
        for c in cases {
            case_discrs.insert(mask(c.value, width.as_u8()));
        }
        if case_discrs != inhabited_discrs {
            continue;
        }
        // Choose which arm to promote to `default`: if any target appears >= 2 times across
        // `cases`, promote the highest-frequency target so all duplicate arms collapse into
        // `default`; otherwise prefer cold/empty arms so the hot arm stays as the explicit `case`
        // (giving crisp `if (hot) { ... } else { cold }` for N == 2).
        let arm_cold_rank = |target_blk: RBlockId| -> u8 {
            let b = &func.blocks[target_blk];
            if b.plain_ops.is_empty() && matches!(b.term, RTerm::Unreachable | RTerm::Throw(_)) {
                4
            } else if b.plain_ops.is_empty() && matches!(b.term, RTerm::Return(_) | RTerm::Goto(_))
            {
                3
            } else if b
                .all_ops()
                .any(|op| matches!(op.kind, OpKind::Assert { .. }))
                || matches!(b.term, RTerm::Throw(_))
            {
                2
            } else if b.plain_ops.is_empty() {
                1
            } else {
                0
            }
        };
        let mut freq_map: BTreeMap<(RBlockId, &[ValueId]), usize> = BTreeMap::new();
        for c in cases {
            *freq_map
                .entry((c.target.block, c.target.args.as_slice()))
                .or_insert(0) += 1;
        }
        let max_freq = freq_map.values().copied().max().unwrap_or(1);
        let target_freq = |idx: usize| -> usize {
            freq_map[&(cases[idx].target.block, cases[idx].target.args.as_slice())]
        };
        let mut best_idx = cases.len() - 1;
        let mut best_key = (
            if max_freq >= 2 {
                target_freq(best_idx)
            } else {
                1
            },
            arm_cold_rank(cases[best_idx].target.block),
            best_idx,
        );
        for (i, case) in cases.iter().enumerate() {
            let key = (
                if max_freq >= 2 { target_freq(i) } else { 1 },
                arm_cold_rank(case.target.block),
                i,
            );
            if key > best_key {
                best_key = key;
                best_idx = i;
            }
        }
        rewrites.push((bid, best_idx));
    }

    if rewrites.is_empty() {
        return CfgMutation::Unchanged;
    }
    for (bid, promote_idx) in rewrites {
        let term = func.term_mut(bid);
        let goto_target = if let RTerm::Switch { cases, default, .. } = term {
            let promoted = cases.remove(promote_idx);
            *default = promoted.target;
            cases.retain(|c| c.target != *default);
            cases.is_empty().then(|| default.clone())
        } else {
            None
        };
        if let Some(target) = goto_target {
            *term = RTerm::Goto(target);
        }
    }
    CfgMutation::CfgChanged
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum DiscrRoot {
    DerefParam(ValueId),
    Cell(CellId),
    Value(ValueId),
}

struct DiscrPlace {
    root: DiscrRoot,
    root_ty: TypeId,
    fields: Vec<u32>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum DiscrAlias {
    Unrelated,
    SafeSubBorrow,
    RefAt(u16),
    ValAt(u16),
    MayAliasOther,
}

impl DiscrAlias {
    fn join(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        match (self, other) {
            (Self::Unrelated, x) | (x, Self::Unrelated) => x,
            (Self::SafeSubBorrow, x) | (x, Self::SafeSubBorrow) => x,
            _ => Self::MayAliasOther,
        }
    }

    fn is_ref_or_other(self) -> bool {
        matches!(self, Self::RefAt(_) | Self::MayAliasOther)
    }

    fn is_sensitive(self) -> bool {
        matches!(self, Self::RefAt(_) | Self::ValAt(_) | Self::MayAliasOther)
    }
}

fn is_struct_or_tuple(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        peeled_desc(table, ty).map(|d| &d.kind),
        Some(
            TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            } | TypeKind::Tuple(_)
        )
    )
}

const DISCR_PARAM_ENTRY: u8 = 1;
const DISCR_PARAM_NON_ENTRY: u8 = 2;

fn resolve_discr_place(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    def_op: &IndexVec<ValueId, DefLoc>,
    param_flags: &IndexVec<ValueId, u8>,
    base: ValueId,
) -> Option<DiscrPlace> {
    let mut fields_rev: Vec<u32> = Vec::new();
    let mut cur = base;
    let mut in_ptr_mode = false;

    for _ in 0..32 {
        if in_ptr_mode {
            if param_flags[cur] == DISCR_PARAM_ENTRY {
                let (pointee, mutable, is_raw) = ptr_info_fast(table, func.values[cur].ty)?;
                if is_raw {
                    return None;
                }
                if contains_interior_mutability(table, interns, pointee) {
                    return None;
                }
                if !mutable {
                    // Already checked `!contains_interior_mutability`; freeze `&T` cannot alias mutations.
                }
                fields_rev.reverse();
                return Some(DiscrPlace {
                    root: DiscrRoot::DerefParam(cur),
                    root_ty: pointee,
                    fields: fields_rev,
                });
            }
            let (bid, oi) = def_op[cur].get()?;
            match &func.blocks[bid].plain_ops.get(oi)?.kind {
                OpKind::Copy(src) | OpKind::Move(src) => {
                    cur = *src;
                }
                OpKind::BorrowView { root, path, .. } => match *root {
                    Root::Cell(cell) => {
                        let cell_ty = func.cells.get(cell)?.ty;
                        if contains_interior_mutability(table, interns, cell_ty) {
                            return None;
                        }
                        let mut cur_ty = cell_ty;
                        let mut step_fields: Vec<u32> = Vec::with_capacity(path.len());
                        for proj in path {
                            let Proj::Field { field, ty } = *proj else {
                                return None;
                            };
                            if !is_struct_or_tuple(table, cur_ty) {
                                return None;
                            }
                            step_fields.push(field);
                            cur_ty = ty;
                        }
                        for f in step_fields.into_iter().rev() {
                            fields_rev.push(f);
                        }
                        fields_rev.reverse();
                        return Some(DiscrPlace {
                            root: DiscrRoot::Cell(cell),
                            root_ty: cell_ty,
                            fields: fields_rev,
                        });
                    }
                    Root::Value(src) => {
                        if matches!(path.first(), Some(Proj::Deref)) {
                            let (mut cur_ty, _, is_raw) =
                                ptr_info_fast(table, func.values[src].ty)?;
                            if is_raw {
                                return None;
                            }
                            let mut step_fields: Vec<u32> =
                                Vec::with_capacity(path.len().saturating_sub(1));
                            for proj in &path[1..] {
                                let Proj::Field { field, ty } = *proj else {
                                    return None;
                                };
                                if !is_struct_or_tuple(table, cur_ty) {
                                    return None;
                                }
                                step_fields.push(field);
                                cur_ty = ty;
                            }
                            for f in step_fields.into_iter().rev() {
                                fields_rev.push(f);
                            }
                            cur = src;
                        } else {
                            let mut cur_ty = func.values[src].ty;
                            let mut step_fields: Vec<u32> = Vec::with_capacity(path.len());
                            for proj in path {
                                let Proj::Field { field, ty } = *proj else {
                                    return None;
                                };
                                if !is_struct_or_tuple(table, cur_ty) {
                                    return None;
                                }
                                step_fields.push(field);
                                cur_ty = ty;
                            }
                            for f in step_fields.into_iter().rev() {
                                fields_rev.push(f);
                            }
                            cur = src;
                            in_ptr_mode = false;
                        }
                    }
                },
                _ => return None,
            }
        } else {
            let Some((bid, oi)) = def_op[cur].get() else {
                let val_ty = func.values[cur].ty;
                if contains_interior_mutability(table, interns, val_ty) {
                    return None;
                }
                fields_rev.reverse();
                return Some(DiscrPlace {
                    root: DiscrRoot::Value(cur),
                    root_ty: val_ty,
                    fields: fields_rev,
                });
            };
            match &func.blocks[bid].plain_ops.get(oi)?.kind {
                OpKind::Copy(src) | OpKind::Move(src) => {
                    cur = *src;
                }
                OpKind::Field {
                    base: src,
                    variant: None,
                    field,
                } => {
                    if !is_struct_or_tuple(table, func.values[*src].ty) {
                        return None;
                    }
                    fields_rev.push(*field);
                    cur = *src;
                }
                OpKind::CellLoad(cell) => {
                    let cell_ty = func.cells.get(*cell)?.ty;
                    if contains_interior_mutability(table, interns, cell_ty) {
                        return None;
                    }
                    fields_rev.reverse();
                    return Some(DiscrPlace {
                        root: DiscrRoot::Cell(*cell),
                        root_ty: cell_ty,
                        fields: fields_rev,
                    });
                }
                OpKind::Deref(ptr) => {
                    cur = *ptr;
                    in_ptr_mode = true;
                }
                _ => {
                    let val_ty = func.values[cur].ty;
                    if contains_interior_mutability(table, interns, val_ty) {
                        return None;
                    }
                    fields_rev.reverse();
                    return Some(DiscrPlace {
                        root: DiscrRoot::Value(cur),
                        root_ty: val_ty,
                        fields: fields_rev,
                    });
                }
            }
        }
    }
    None
}

fn classify_proj_path(
    table: &TypeTable,
    mut cur_ty: TypeId,
    mut depth: usize,
    sub_path: &[Proj],
    fields: &[u32],
    tag_enum_repr: bool,
) -> DiscrAlias {
    for (idx, proj) in sub_path.iter().enumerate() {
        if depth < fields.len() {
            let Proj::Field { field, ty } = *proj else {
                return DiscrAlias::MayAliasOther;
            };
            if !is_struct_or_tuple(table, cur_ty) {
                return DiscrAlias::MayAliasOther;
            }
            if field == fields[depth] {
                depth += 1;
                cur_ty = ty;
            } else {
                return DiscrAlias::SafeSubBorrow;
            }
        } else {
            if let Proj::Downcast { .. } = *proj {
                if tag_enum_repr && matches!(sub_path.get(idx + 1), Some(Proj::Field { .. })) {
                    return DiscrAlias::SafeSubBorrow;
                }
            }
            return DiscrAlias::MayAliasOther;
        }
    }
    u16::try_from(depth).map_or(DiscrAlias::MayAliasOther, DiscrAlias::RefAt)
}

fn field_ty_at_depth(
    table: &TypeTable,
    root_ty: TypeId,
    fields: &[u32],
    depth: usize,
) -> Option<TypeId> {
    let mut ty = root_ty;
    for &f in &fields[..depth] {
        ty = table.field(ty, None, FieldIdx(f))?.ty;
    }
    Some(ty)
}

fn step_discr_alias_op(
    op: &Op,
    func: &Func,
    table: &TypeTable,
    place: &DiscrPlace,
    tag_enum_repr: bool,
    alias: &mut IndexVec<ValueId, DiscrAlias>,
) -> bool {
    let Some(res) = op.result else {
        return false;
    };
    let next = match &op.kind {
        OpKind::CellLoad(cell) if place.root == DiscrRoot::Cell(*cell) => DiscrAlias::ValAt(0),
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path,
            ..
        } if place.root == DiscrRoot::Cell(*cell) => {
            classify_proj_path(table, place.root_ty, 0, path, &place.fields, tag_enum_repr)
        }
        OpKind::BorrowView {
            root: Root::Value(src),
            path,
            ..
        } => match alias[*src] {
            DiscrAlias::Unrelated => DiscrAlias::Unrelated,
            DiscrAlias::SafeSubBorrow => DiscrAlias::SafeSubBorrow,
            DiscrAlias::RefAt(d) => {
                if matches!(path.first(), Some(Proj::Deref)) {
                    if let Some(cur_ty) =
                        field_ty_at_depth(table, place.root_ty, &place.fields, d as usize)
                    {
                        classify_proj_path(
                            table,
                            cur_ty,
                            d as usize,
                            &path[1..],
                            &place.fields,
                            tag_enum_repr,
                        )
                    } else {
                        DiscrAlias::MayAliasOther
                    }
                } else {
                    DiscrAlias::MayAliasOther
                }
            }
            DiscrAlias::ValAt(d) => {
                if let Some(cur_ty) =
                    field_ty_at_depth(table, place.root_ty, &place.fields, d as usize)
                {
                    classify_proj_path(
                        table,
                        cur_ty,
                        d as usize,
                        path,
                        &place.fields,
                        tag_enum_repr,
                    )
                } else {
                    DiscrAlias::MayAliasOther
                }
            }
            DiscrAlias::MayAliasOther => DiscrAlias::MayAliasOther,
        },
        OpKind::Deref(src) => match alias[*src] {
            DiscrAlias::Unrelated => DiscrAlias::Unrelated,
            DiscrAlias::SafeSubBorrow => DiscrAlias::SafeSubBorrow,
            DiscrAlias::RefAt(d) => DiscrAlias::ValAt(d),
            DiscrAlias::ValAt(_) | DiscrAlias::MayAliasOther => DiscrAlias::MayAliasOther,
        },
        OpKind::Field {
            base,
            variant,
            field,
        } => match alias[*base] {
            DiscrAlias::Unrelated => DiscrAlias::Unrelated,
            DiscrAlias::SafeSubBorrow => DiscrAlias::SafeSubBorrow,
            DiscrAlias::ValAt(d) => {
                let depth = d as usize;
                if variant.is_none() && depth < place.fields.len() {
                    if is_struct_or_tuple(table, func.values[*base].ty) {
                        if *field == place.fields[depth] {
                            u16::try_from(depth + 1)
                                .map_or(DiscrAlias::MayAliasOther, DiscrAlias::ValAt)
                        } else {
                            DiscrAlias::Unrelated
                        }
                    } else {
                        DiscrAlias::MayAliasOther
                    }
                } else if depth == place.fields.len() && tag_enum_repr && variant.is_some() {
                    DiscrAlias::SafeSubBorrow
                } else {
                    DiscrAlias::MayAliasOther
                }
            }
            DiscrAlias::RefAt(_) | DiscrAlias::MayAliasOther => DiscrAlias::MayAliasOther,
        },
        OpKind::Copy(src) | OpKind::Move(src) => alias[*src],
        _ => DiscrAlias::Unrelated,
    };
    let joined = alias[res].join(next);
    if joined != alias[res] {
        alias[res] = joined;
        true
    } else {
        false
    }
}

fn step_discr_alias_term(
    func: &Func,
    term: &RTerm,
    alias: &mut IndexVec<ValueId, DiscrAlias>,
) -> (bool, bool) {
    let mut changed = false;
    let mut has_args = false;
    let mut mark_target = |target: &crate::jir::repr::BlockTarget| {
        if target.args.is_empty() {
            return;
        }
        has_args = true;
        let params = &func.blocks[target.block].params;
        for (&arg, &param) in target.args.iter().zip(params.iter()) {
            let next = alias[arg];
            if next != DiscrAlias::Unrelated {
                let joined = alias[param].join(next);
                if joined != alias[param] {
                    alias[param] = joined;
                    changed = true;
                }
            }
        }
    };
    match term {
        RTerm::Goto(t) => mark_target(t),
        RTerm::Switch { cases, default, .. } => {
            for c in cases {
                mark_target(&c.target);
            }
            mark_target(default);
        }
        RTerm::Invoke { normal, unwind, .. } => {
            mark_target(normal);
            mark_target(unwind);
        }
        _ => {}
    }
    (changed, has_args)
}

fn compute_discr_aliases(
    func: &Func,
    table: &TypeTable,
    place: &DiscrPlace,
    tag_enum_repr: bool,
) -> Option<IndexVec<ValueId, DiscrAlias>> {
    let mut alias: IndexVec<ValueId, DiscrAlias> =
        IndexVec::from_elem(DiscrAlias::Unrelated, func.values.len());
    match place.root {
        DiscrRoot::DerefParam(p) => alias[p] = DiscrAlias::RefAt(0),
        DiscrRoot::Value(v) => alias[v] = DiscrAlias::ValAt(0),
        DiscrRoot::Cell(_) => {}
    }

    // Iteration 0 walks all blocks once, recording only alias-propagating `plain_ops` and blocks
    // with edge arguments so iterations 1..8 skip unrelated instructions.
    let mut prop_ops: Vec<(RBlockId, usize)> = Vec::new();
    let mut arg_blocks: Vec<RBlockId> = Vec::new();
    let mut changed = false;
    for (bid, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if op.result.is_none() {
                continue;
            }
            let is_prop = match &op.kind {
                OpKind::CellLoad(cell) => place.root == DiscrRoot::Cell(*cell),
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                } => place.root == DiscrRoot::Cell(*cell),
                OpKind::BorrowView {
                    root: Root::Value(_),
                    ..
                }
                | OpKind::Deref(_)
                | OpKind::Field { .. }
                | OpKind::Copy(_)
                | OpKind::Move(_) => true,
                _ => false,
            };
            if is_prop {
                prop_ops.push((bid, oi));
                changed |= step_discr_alias_op(op, func, table, place, tag_enum_repr, &mut alias);
            }
        }
        let (term_changed, has_args) = step_discr_alias_term(func, &block.term, &mut alias);
        changed |= term_changed;
        if has_args {
            arg_blocks.push(bid);
        }
    }

    if changed {
        for _ in 1..8 {
            let mut iter_changed = false;
            for &(bid, oi) in &prop_ops {
                iter_changed |= step_discr_alias_op(
                    &func.blocks[bid].plain_ops[oi],
                    func,
                    table,
                    place,
                    tag_enum_repr,
                    &mut alias,
                );
            }
            for &bid in &arg_blocks {
                iter_changed |= step_discr_alias_term(func, &func.blocks[bid].term, &mut alias).0;
            }
            if !iter_changed {
                break;
            }
        }
    }

    // Reject if `root` ever escapes through raw pointers, pointer casts, or storing a reference
    // alias into memory/cells/aggregates anywhere in `func`.
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } if place.root == DiscrRoot::Cell(*c) => return None,
                OpKind::RawView {
                    root: Root::Value(v),
                    ..
                } if alias[*v].is_sensitive() => return None,
                OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::Transmute
                        | CastKind::PointerCoercion
                        | CastKind::PointerExposeProvenance,
                    v,
                    ..
                } if alias[*v].is_sensitive() => return None,
                OpKind::StoreThrough { v, .. }
                | OpKind::CellStore { v, .. }
                | OpKind::SpillWrite { v, .. }
                | OpKind::Repeat { v, .. }
                    if alias[*v].is_ref_or_other() =>
                {
                    return None;
                }
                OpKind::SetField { v, .. } if alias[*v].is_ref_or_other() => return None,
                OpKind::Aggregate { fields, .. }
                    if fields.iter().any(|&f| alias[f].is_ref_or_other()) =>
                {
                    return None;
                }
                _ => {}
            }
        }
    }

    Some(alias)
}

fn op_may_clobber_discr(
    op: &Op,
    func: &Func,
    table: &TypeTable,
    place: &DiscrPlace,
    alias: &IndexVec<ValueId, DiscrAlias>,
    tag_enum_repr: bool,
) -> bool {
    match &op.kind {
        OpKind::CellAlloc(cell) | OpKind::CellStore { cell, .. } => {
            place.root == DiscrRoot::Cell(*cell)
        }
        OpKind::StoreThrough { ptr, .. } => alias[*ptr].is_ref_or_other(),
        OpKind::SetDiscriminant { base, .. } => alias[*base].is_sensitive(),
        OpKind::SetField {
            base,
            variant,
            field,
            ..
        } => match alias[*base] {
            DiscrAlias::Unrelated | DiscrAlias::SafeSubBorrow => false,
            DiscrAlias::ValAt(d) => {
                let depth = d as usize;
                let disjoint_sibling = variant.is_none()
                    && depth < place.fields.len()
                    && is_struct_or_tuple(table, func.values[*base].ty)
                    && *field != place.fields[depth];
                let inside_variant =
                    depth == place.fields.len() && tag_enum_repr && variant.is_some();
                !(disjoint_sibling || inside_variant)
            }
            DiscrAlias::RefAt(_) | DiscrAlias::MayAliasOther => true,
        },
        OpKind::Drop { root, glue, .. } => {
            if matches!(glue, DropGlue::None) {
                return false;
            }
            match *root {
                Root::Cell(c) => place.root == DiscrRoot::Cell(c),
                Root::Value(v) => alias[v].is_sensitive(),
            }
        }
        OpKind::RawView { root, .. } => match *root {
            Root::Cell(c) => place.root == DiscrRoot::Cell(c),
            Root::Value(v) => alias[v].is_sensitive(),
        },
        OpKind::Call { args, .. } | OpKind::Intrinsic { args, .. } | OpKind::Host { args, .. } => {
            args.iter().any(|&a| match alias[a] {
                DiscrAlias::RefAt(_) | DiscrAlias::MayAliasOther => true,
                DiscrAlias::ValAt(_) => table.is_indirect(func.values[a].ty),
                DiscrAlias::Unrelated | DiscrAlias::SafeSubBorrow => false,
            })
        }
        _ => false,
    }
}

fn find_discr_load_loc(
    func: &Func,
    def_op: &IndexVec<ValueId, DefLoc>,
    base: ValueId,
) -> Option<(RBlockId, usize)> {
    let mut cur = base;
    for _ in 0..32 {
        let (bid, oi) = def_op[cur].get()?;
        match &func.blocks[bid].plain_ops.get(oi)?.kind {
            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
            OpKind::Field {
                base: src,
                variant: None,
                ..
            } => cur = *src,
            OpKind::Deref(_) | OpKind::CellLoad(_) => return Some((bid, oi)),
            _ => return None,
        }
    }
    None
}

struct DomDiscrArmCtx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    cfg: &'a crate::opt::cfg::Cfg,
    def_op: &'a IndexVec<ValueId, DefLoc>,
    copy_src: &'a IndexVec<ValueId, Option<ValueId>>,
    place: &'a DiscrPlace,
    place_depth: u16,
    alias: &'a IndexVec<ValueId, DiscrAlias>,
    value_root_clobbered_anywhere: bool,
    peeled_enum: TypeId,
    peeled_scrut_ty: TypeId,
    tag_enum_repr: bool,
    sw_bb: RBlockId,
    outer_base: ValueId,
    outer_load_oi: usize,
    discr_val: ValueId,
    scrut_bytes: u8,
}

struct DomDiscrArmWork<'a> {
    visited_gen: &'a mut IndexVec<RBlockId, u32>,
    matched_val_gen: &'a mut IndexVec<ValueId, u32>,
    visit_gen: u32,
    worklist: &'a mut Vec<RBlockId>,
    matched_discrs: &'a mut Vec<(RBlockId, usize, ValueId, u8)>,
}

fn try_fold_switch_arm_discriminants(
    ctx: &DomDiscrArmCtx<'_>,
    work: &mut DomDiscrArmWork<'_>,
    target_bb: RBlockId,
    target_discr: u128,
    rewrites: &mut BTreeMap<(RBlockId, usize), (u128, u8)>,
) {
    let doms = &ctx.cfg.doms;
    let alias = ctx.alias;

    let peel_copy = |mut v: ValueId| -> ValueId {
        for _ in 0..8 {
            if let Some(src) = ctx.copy_src[v] {
                v = src;
            } else {
                break;
            }
        }
        v
    };

    let visit_gen = work.visit_gen;
    work.worklist.clear();
    work.worklist.push(target_bb);
    work.matched_discrs.clear();
    work.matched_val_gen[ctx.discr_val] = visit_gen;

    while let Some(bb) = work.worklist.pop() {
        if work.visited_gen[bb] == visit_gen {
            continue;
        }
        work.visited_gen[bb] = visit_gen;
        let block = &ctx.func.blocks[bb];
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if op_may_clobber_discr(op, ctx.func, ctx.table, ctx.place, alias, ctx.tag_enum_repr) {
                return;
            }
            if let (Some(res), OpKind::Discriminant(inner_base)) = (op.result, &op.kind) {
                let inner_fresh = match ctx.place.root {
                    DiscrRoot::DerefParam(_) | DiscrRoot::Cell(_) => {
                        *inner_base == ctx.outer_base
                            || find_discr_load_loc(ctx.func, ctx.def_op, *inner_base).is_some_and(
                                |(load_bb, load_oi)| {
                                    (load_bb == ctx.sw_bb && load_oi >= ctx.outer_load_oi)
                                        || doms.dominates(target_bb, load_bb)
                                },
                            )
                    }
                    DiscrRoot::Value(_) => {
                        !ctx.value_root_clobbered_anywhere || *inner_base == ctx.outer_base
                    }
                };
                if inner_fresh
                    && alias[*inner_base] == DiscrAlias::ValAt(ctx.place_depth)
                    && ctx.table.peeled(ctx.func.values[*inner_base].ty) == ctx.peeled_enum
                {
                    let rdef = ctx.func.values[res];
                    if rdef.carrier == Carrier::Baseline
                        && ctx.table.peeled(rdef.ty) == ctx.peeled_scrut_ty
                    {
                        work.matched_discrs.push((bb, oi, res, ctx.scrut_bytes));
                        work.matched_val_gen[res] = visit_gen;
                    }
                }
            }
        }
        if let Some(inv) = block.invoke_op() {
            if op_may_clobber_discr(
                inv,
                ctx.func,
                ctx.table,
                ctx.place,
                alias,
                ctx.tag_enum_repr,
            ) {
                return;
            }
        }

        match &block.term {
            RTerm::Switch {
                scrut: inner_scrut,
                scrut_ty: inner_ty,
                cases: inner_cases,
                default: inner_default,
            } => {
                let inner_val = peel_copy(*inner_scrut);
                if work.matched_val_gen[inner_val] == visit_gen
                    && ctx.table.peeled(*inner_ty) == ctx.peeled_scrut_ty
                {
                    let next_bb = inner_cases
                        .iter()
                        .find(|c| mask(c.value, ctx.scrut_bytes) == target_discr)
                        .map_or(inner_default.block, |c| c.target.block);
                    if doms.dominates(target_bb, next_bb) && work.visited_gen[next_bb] != visit_gen
                    {
                        work.worklist.push(next_bb);
                    }
                } else {
                    for c in inner_cases {
                        let nb = c.target.block;
                        if doms.dominates(target_bb, nb) && work.visited_gen[nb] != visit_gen {
                            work.worklist.push(nb);
                        }
                    }
                    let db = inner_default.block;
                    if doms.dominates(target_bb, db) && work.visited_gen[db] != visit_gen {
                        work.worklist.push(db);
                    }
                }
            }
            other => {
                for (nb, _) in other.edges() {
                    if doms.dominates(target_bb, nb) && work.visited_gen[nb] != visit_gen {
                        work.worklist.push(nb);
                    }
                }
            }
        }
    }

    for &(bb, oi, _, bytes) in work.matched_discrs.iter() {
        rewrites.entry((bb, oi)).or_insert((target_discr, bytes));
    }
}

struct DomDiscrSwitchCand {
    sw_bb: RBlockId,
    discr_val: ValueId,
    outer_base: ValueId,
    outer_load_oi: usize,
    place: DiscrPlace,
    place_depth: u16,
    scrut_ty: TypeId,
    scrut_bytes: u8,
}

#[inline]
fn peel_copy_8(copy_src: &IndexVec<ValueId, Option<ValueId>>, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        if let Some(src) = copy_src[v] {
            v = src;
        } else {
            break;
        }
    }
    v
}

fn collect_dom_discr_candidates(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    def_op: &IndexVec<ValueId, DefLoc>,
    copy_src: &IndexVec<ValueId, Option<ValueId>>,
    entry_params: &IndexVec<ValueId, u8>,
) -> Vec<DomDiscrSwitchCand> {
    let mut cand_switches: Vec<DomDiscrSwitchCand> = Vec::new();
    for (sw_bb, sw_block) in func.blocks.iter_enumerated() {
        let RTerm::Switch {
            scrut, scrut_ty, ..
        } = &sw_block.term
        else {
            continue;
        };
        let Some((_, scrut_bits)) = table.int_info(*scrut_ty) else {
            continue;
        };
        let Some(scrut_bytes) = IntBytes::from_bits(scrut_bits).map(IntBytes::as_u8) else {
            continue;
        };
        let discr_val = peel_copy_8(copy_src, *scrut);
        let Some((discr_bb, discr_oi)) = def_op[discr_val].get() else {
            continue;
        };
        if discr_bb != sw_bb {
            continue;
        }
        let OpKind::Discriminant(outer_base) = sw_block.plain_ops[discr_oi].kind else {
            continue;
        };
        let Some(place) =
            resolve_discr_place(func, table, interns, def_op, entry_params, outer_base)
        else {
            continue;
        };
        let Some(place_depth) = u16::try_from(place.fields.len()).ok() else {
            continue;
        };
        let outer_load_oi = match place.root {
            DiscrRoot::DerefParam(_) | DiscrRoot::Cell(_) => {
                let Some((load_bb, load_oi)) = find_discr_load_loc(func, def_op, outer_base) else {
                    continue;
                };
                if load_bb != sw_bb || load_oi >= discr_oi {
                    continue;
                }
                load_oi
            }
            DiscrRoot::Value(_) => discr_oi,
        };
        cand_switches.push(DomDiscrSwitchCand {
            sw_bb,
            discr_val,
            outer_base,
            outer_load_oi,
            place,
            place_depth,
            scrut_ty: *scrut_ty,
            scrut_bytes,
        });
    }
    cand_switches
}

fn collect_dom_discr_eligible_arms(
    func: &Func,
    table: &TypeTable,
    cfg_ref: &crate::opt::cfg::Cfg,
    cand: &DomDiscrSwitchCand,
    arm_count_gen: &mut IndexVec<RBlockId, u32>,
    arm_gen_base: u32,
) -> Vec<(RBlockId, u128)> {
    let sw_bb = cand.sw_bb;
    let RTerm::Switch { cases, default, .. } = &func.blocks[sw_bb].term else {
        return Vec::new();
    };
    let outer_base_ty = func.values[cand.outer_base].ty;
    let peeled_enum = table.peeled(outer_base_ty);
    let enum_repr = table.enum_repr(peeled_enum);
    let enum_variants = match table.get(peeled_enum).map(|d| &d.kind) {
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        }) if table.transparent_field(outer_base_ty).is_none() => Some(variants.as_slice()),
        _ => None,
    };
    let default_block = default.block;
    let scrut_bytes = cand.scrut_bytes;
    let doms = &cfg_ref.doms;
    for c in cases {
        let slot = &mut arm_count_gen[c.target.block];
        *slot = if *slot < arm_gen_base {
            arm_gen_base
        } else {
            arm_gen_base + 1
        };
    }
    {
        let slot = &mut arm_count_gen[default_block];
        *slot = if *slot < arm_gen_base {
            arm_gen_base
        } else {
            arm_gen_base + 1
        };
    }

    let mut eligible_arms: Vec<(RBlockId, u128)> = Vec::new();
    let arm_eligible = |target_bb: RBlockId| -> bool {
        target_bb != sw_bb
            && target_bb != RBlockId(0)
            && arm_count_gen[target_bb] == arm_gen_base
            && doms.is_reachable(target_bb)
            && cfg_ref
                .reachable_preds(target_bb)
                .all(|p| p == sw_bb || doms.dominates(target_bb, p))
    };
    for c in cases {
        if arm_eligible(c.target.block) {
            eligible_arms.push((c.target.block, mask(c.value, scrut_bytes)));
        }
    }
    if arm_eligible(default_block) {
        if let Some(variants) = enum_variants {
            if !matches!(enum_repr, Some(EnumRepr::Wire(WireEnumRepr::State))) {
                let case_discrs: BTreeSet<u128> =
                    cases.iter().map(|c| mask(c.value, scrut_bytes)).collect();
                let mut remaining_count = 0usize;
                let mut only_remaining = 0u128;
                for (i, v) in variants.iter().enumerate() {
                    if v.fields.iter().any(|f| uninhabited(table, f.ty)) {
                        continue;
                    }
                    let d = mask(v.logical_discr as u128, scrut_bytes);
                    if !case_discrs.contains(&d) && u32::try_from(i).is_ok() {
                        only_remaining = d;
                        remaining_count += 1;
                        if remaining_count > 1 {
                            break;
                        }
                    }
                }
                if remaining_count == 1 {
                    eligible_arms.push((default_block, only_remaining));
                }
            }
        }
    }
    eligible_arms
}

/// Fast O(switches) pre-check before resetting scratch vectors or building `Cfg`: requires at least
/// one `RTerm::Switch` whose scrutinee peels (via <= 8 same-block `Copy`/`Move` ops) to a
/// same-block `OpKind::Discriminant` with a valid integer scrutinee type, AND at least one other
/// block containing a `Baseline` `OpKind::Discriminant` of the same `(peeled_enum,
/// peeled_scrut_ty)`. Returns total `Discriminant` op count when the pre-check passes.
fn precheck_dom_discr_candidates(func: &Func, table: &TypeTable) -> Option<usize> {
    let mut sw_discr_shapes: Vec<(RBlockId, TypeId, TypeId)> = Vec::new();
    for (bid, block) in func.blocks.iter_enumerated() {
        let RTerm::Switch {
            scrut, scrut_ty, ..
        } = &block.term
        else {
            continue;
        };
        let Some((_, scrut_bits)) = table.int_info(*scrut_ty) else {
            continue;
        };
        if IntBytes::from_bits(scrut_bits).is_none() {
            continue;
        }
        let mut cur = *scrut;
        let mut steps = 0u8;
        let mut outer_base = None;
        for op in block.plain_ops.iter().rev() {
            if op.result == Some(cur) {
                match op.kind {
                    OpKind::Discriminant(base) => {
                        outer_base = Some(base);
                        break;
                    }
                    OpKind::Copy(src) | OpKind::Move(src) if steps < 8 => {
                        cur = src;
                        steps += 1;
                    }
                    _ => break,
                }
            }
        }
        if let Some(base) = outer_base {
            sw_discr_shapes.push((
                bid,
                table.peeled(func.values[base].ty),
                table.peeled(*scrut_ty),
            ));
        }
    }
    if sw_discr_shapes.is_empty() {
        return None;
    }

    let mut discr_count = 0usize;
    let mut any_matching_other_discr = false;
    for (bid, block) in func.blocks.iter_enumerated() {
        for op in &block.plain_ops {
            if let (Some(res), OpKind::Discriminant(base)) = (op.result, &op.kind) {
                discr_count += 1;
                if !any_matching_other_discr {
                    let rdef = func.values[res];
                    if rdef.carrier == Carrier::Baseline {
                        let base_peeled = table.peeled(func.values[*base].ty);
                        let res_peeled = table.peeled(rdef.ty);
                        if sw_discr_shapes.iter().any(|&(sw_bb, pe, ps)| {
                            sw_bb != bid && pe == base_peeled && ps == res_peeled
                        }) {
                            any_matching_other_discr = true;
                        }
                    }
                }
            }
        }
    }
    (discr_count >= 2 && any_matching_other_discr).then_some(discr_count)
}

enum InnerDiscrPlace {
    Exact(DiscrPlace),
    Wildcard,
}

struct InnerDiscr {
    bb: RBlockId,
    res: ValueId,
    inner_base: ValueId,
    peeled_enum: TypeId,
    peeled_scrut_ty: TypeId,
    place: InnerDiscrPlace,
}

#[inline]
fn inner_place_matches(outer: &DiscrPlace, inner: &InnerDiscrPlace) -> bool {
    match inner {
        InnerDiscrPlace::Wildcard => true,
        InnerDiscrPlace::Exact(p) => p.root == outer.root && p.fields == outer.fields,
    }
}

/// Resolves inner `OpKind::Discriminant` places matching any candidate outer switch's
/// `(peeled_enum, peeled_scrut_ty)` and retains only outer switches with a place-compatible
/// inner discriminant in another block.
fn filter_cand_switches_by_inner_places(
    f: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    def_op: &IndexVec<ValueId, DefLoc>,
    param_flags: &IndexVec<ValueId, u8>,
    all_discrs: &[(RBlockId, ValueId, ValueId)],
    cand_switches: &mut Vec<DomDiscrSwitchCand>,
) -> Vec<InnerDiscr> {
    let cand_shapes: Vec<(RBlockId, TypeId, TypeId)> = cand_switches
        .iter()
        .map(|c| {
            (
                c.sw_bb,
                table.peeled(f.values[c.outer_base].ty),
                table.peeled(c.scrut_ty),
            )
        })
        .collect();
    let mut inner_discrs: Vec<InnerDiscr> = Vec::new();
    for &(db, res, inner_base) in all_discrs {
        let rdef = f.values[res];
        if rdef.carrier != Carrier::Baseline {
            continue;
        }
        let pe = table.peeled(f.values[inner_base].ty);
        let ps = table.peeled(rdef.ty);
        if !cand_shapes
            .iter()
            .any(|&(sw_bb, cpe, cps)| sw_bb != db && cpe == pe && cps == ps)
        {
            continue;
        }
        let place = match resolve_discr_place(f, table, interns, def_op, param_flags, inner_base) {
            Some(p)
                if !matches!(
                    p.root,
                    DiscrRoot::Value(v) if param_flags[v] == DISCR_PARAM_NON_ENTRY
                ) =>
            {
                InnerDiscrPlace::Exact(p)
            }
            _ => InnerDiscrPlace::Wildcard,
        };
        inner_discrs.push(InnerDiscr {
            bb: db,
            res,
            inner_base,
            peeled_enum: pe,
            peeled_scrut_ty: ps,
            place,
        });
    }
    cand_switches.retain(|cand| {
        let pe = table.peeled(f.values[cand.outer_base].ty);
        let ps = table.peeled(cand.scrut_ty);
        inner_discrs.iter().any(|inner| {
            inner.bb != cand.sw_bb
                && inner.peeled_enum == pe
                && inner.peeled_scrut_ty == ps
                && inner_place_matches(&cand.place, &inner.place)
        })
    });
    inner_discrs
}

/// Folds dominated `OpKind::Discriminant` reloads inside a switch arm whose outer `RTerm::Switch`
/// already fixed the discriminant of the same non-escaping place (entry `&mut T`/`&T` parameter or
/// local `Cell`, optionally projected through struct/tuple fields).
///
/// Uses an optimistic region walk restricted to `dom(target_bb)` so loop-invariant enum state
/// machines (such as `StrSearcher::next_match` re-switching on `self.searcher` inside its
/// `Empty` arm loop while mutating only fields inside variant `Empty`) fold the inner switch to
/// a constant and prune unreachable variant arms.
pub(super) fn fold_dominating_discriminants(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &mut CfgCache,
    scratch: &mut DceScratch,
) -> bool {
    if func.blocks.len() < 2 {
        return false;
    }

    let Some(discr_count) = precheck_dom_discr_candidates(func.as_func(), table) else {
        return false;
    };

    let n_values = func.values.len();
    let n_blocks = func.blocks.len();
    reset_index_vec(&mut scratch.deletable_def, n_values, DefLoc::NONE);
    reset_index_vec(&mut scratch.val_remap, n_values, None);
    reset_index_vec(&mut scratch.val_flags, n_values, 0);
    for &p in &func.blocks[RBlockId(0)].params {
        scratch.val_flags[p] = DISCR_PARAM_ENTRY;
    }
    for block in func.blocks.iter().skip(1) {
        for &p in &block.params {
            scratch.val_flags[p] = DISCR_PARAM_NON_ENTRY;
        }
    }

    let mut all_discrs: Vec<(RBlockId, ValueId, ValueId)> = Vec::with_capacity(discr_count);
    for (bid, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                if let Some(loc) = DefLoc::from_pair(bid, oi) {
                    scratch.deletable_def[res] = loc;
                }
                match &op.kind {
                    OpKind::Discriminant(base) => all_discrs.push((bid, res, *base)),
                    OpKind::Copy(src) | OpKind::Move(src) => scratch.val_remap[res] = Some(*src),
                    _ => {}
                }
            }
        }
    }

    let def_op = &scratch.deletable_def;
    let copy_src = &scratch.val_remap;
    let param_flags = &scratch.val_flags;
    let mut cand_switches = collect_dom_discr_candidates(
        func.as_func(),
        table,
        interns,
        def_op,
        copy_src,
        param_flags,
    );
    if cand_switches.is_empty() {
        return false;
    }

    // Resolve inner discriminant places BEFORE constructing `Cfg` or running `compute_discr_aliases`.
    let inner_discrs = filter_cand_switches_by_inner_places(
        func.as_func(),
        table,
        interns,
        def_op,
        param_flags,
        &all_discrs,
        &mut cand_switches,
    );
    if cand_switches.is_empty() {
        return false;
    }

    let cfg_ref = cfg.get(func.as_func());
    let doms = &cfg_ref.doms;
    let f = func.as_func();

    reset_index_vec(&mut scratch.block_slots, n_blocks, 0);
    reset_index_vec(&mut scratch.val_uses, n_values, 0);
    scratch.switch_blocks.clear();
    let visited_gen = &mut scratch.block_slots;
    let matched_val_gen = &mut scratch.val_uses;
    let worklist = &mut scratch.switch_blocks;
    let mut matched_discrs: Vec<(RBlockId, usize, ValueId, u8)> = Vec::new();
    let mut arm_count_gen: IndexVec<RBlockId, u32> = IndexVec::from_elem(0, n_blocks);
    let mut arm_gen_base = 0u32;
    let mut visit_gen = 0u32;
    let mut rewrites: BTreeMap<(RBlockId, usize), (u128, u8)> = BTreeMap::new();

    for cand in cand_switches {
        let sw_bb = cand.sw_bb;
        if !doms.is_reachable(sw_bb) {
            continue;
        }
        let sw_block = &f.blocks[sw_bb];
        let outer_base_ty = f.values[cand.outer_base].ty;
        let peeled_enum = table.peeled(outer_base_ty);
        let peeled_scrut_ty = table.peeled(cand.scrut_ty);
        let tag_enum_repr = matches!(
            table.enum_repr(peeled_enum),
            Some(
                EnumRepr::Wire(WireEnumRepr::Tag { .. })
                    | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { .. })
            )
        );

        arm_gen_base += 2;
        let eligible_arms = collect_dom_discr_eligible_arms(
            f,
            table,
            cfg_ref,
            &cand,
            &mut arm_count_gen,
            arm_gen_base,
        );
        if eligible_arms.is_empty() {
            continue;
        }

        // Skip `compute_discr_aliases` and clobber scans when no place-compatible `Discriminant`
        // op in another reachable block is dominated by any eligible arm of this outer switch.
        let has_dominated_match = inner_discrs.iter().any(|inner| {
            inner.bb != sw_bb
                && doms.is_reachable(inner.bb)
                && inner.peeled_enum == peeled_enum
                && inner.peeled_scrut_ty == peeled_scrut_ty
                && inner_place_matches(&cand.place, &inner.place)
                && eligible_arms
                    .iter()
                    .any(|&(target_bb, _)| doms.dominates(target_bb, inner.bb))
        });
        if !has_dominated_match {
            continue;
        }

        // Hoist alias analysis, post-load clobber check, matching-discriminant filter, and
        // value-root clobber scan ONCE per outer switch instead of once per arm.
        let Some(alias) = compute_discr_aliases(f, table, &cand.place, tag_enum_repr) else {
            continue;
        };
        if sw_block.plain_ops[cand.outer_load_oi + 1..]
            .iter()
            .any(|op| op_may_clobber_discr(op, f, table, &cand.place, &alias, tag_enum_repr))
        {
            continue;
        }
        let mut matching_discr_blocks: Vec<RBlockId> = Vec::new();
        for inner in &inner_discrs {
            if inner.bb == sw_bb || !doms.is_reachable(inner.bb) {
                continue;
            }
            if alias[inner.inner_base] == DiscrAlias::ValAt(cand.place_depth)
                && inner.peeled_enum == peeled_enum
                && inner.peeled_scrut_ty == peeled_scrut_ty
                && f.values[inner.res].carrier == Carrier::Baseline
                && matching_discr_blocks.last() != Some(&inner.bb)
            {
                matching_discr_blocks.push(inner.bb);
            }
        }
        if matching_discr_blocks.is_empty() {
            continue;
        }

        let value_root_clobbered_anywhere = matches!(cand.place.root, DiscrRoot::Value(_))
            && f.blocks.iter().any(|b| {
                b.all_ops().any(|op| {
                    op_may_clobber_discr(op, f, table, &cand.place, &alias, tag_enum_repr)
                })
            });

        let arm_ctx = DomDiscrArmCtx {
            func: f,
            table,
            cfg: cfg_ref,
            def_op,
            copy_src,
            place: &cand.place,
            place_depth: cand.place_depth,
            alias: &alias,
            value_root_clobbered_anywhere,
            peeled_enum,
            peeled_scrut_ty,
            tag_enum_repr,
            sw_bb,
            outer_base: cand.outer_base,
            outer_load_oi: cand.outer_load_oi,
            discr_val: cand.discr_val,
            scrut_bytes: cand.scrut_bytes,
        };

        for (target_bb, target_discr) in eligible_arms {
            if !matching_discr_blocks
                .iter()
                .any(|&db| doms.dominates(target_bb, db))
            {
                continue;
            }
            visit_gen = visit_gen.checked_add(1).unwrap_or_else(|| {
                reset_index_vec(visited_gen, n_blocks, 0);
                reset_index_vec(matched_val_gen, n_values, 0);
                1
            });
            let mut work = DomDiscrArmWork {
                visited_gen,
                matched_val_gen,
                visit_gen,
                worklist,
                matched_discrs: &mut matched_discrs,
            };
            try_fold_switch_arm_discriminants(
                &arm_ctx,
                &mut work,
                target_bb,
                target_discr,
                &mut rewrites,
            );
        }
    }

    if rewrites.is_empty() {
        return false;
    }
    for ((bb, oi), (bits, bytes)) in rewrites {
        if let Some(width) = IntWidth::from_bytes(bytes) {
            if let Some(op) = func.plain_ops_mut(bb).get_mut(oi) {
                op.kind = OpKind::Const(ConstTree::Scalar { bits, width });
            }
        }
    }
    true
}

#[inline]
fn switch_scrut_bytes(table: &TypeTable, ty: TypeId) -> Option<u8> {
    match table.int_info(ty) {
        Some((_, bits)) => IntBytes::from_bits(bits).map(IntBytes::as_u8),
        None if matches!(
            peeled_desc(table, ty).map(|d| &d.kind),
            Some(TypeKind::Bool)
        ) =>
        {
            Some(1)
        }
        None => None,
    }
}

fn collect_dup_switch_param_domains(
    func: &Func,
    table: &TypeTable,
    doms: &crate::jir::repr::Dominators,
    scratch: &mut DceScratch,
) -> BTreeMap<ValueId, (BTreeSet<u128>, u8)> {
    let n_values = func.values.len();
    reset_index_vec(&mut scratch.val_slots, n_values, u32::MAX);
    scratch.const_pool.clear();
    for block in &func.blocks {
        for op in &block.plain_ops {
            if let (Some(res), OpKind::Const(ConstTree::Scalar { bits, width })) =
                (op.result, &op.kind)
            {
                let idx = scratch.const_pool.len() as u32;
                if idx != u32::MAX {
                    scratch.const_pool.push((*bits, width.bytes()));
                    scratch.val_slots[res] = idx;
                }
            }
        }
    }

    let copy_src = &scratch.val_remap;
    let dup_flags = &scratch.val_flags;
    let mut incoming: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    for (bid, block) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bid) {
            continue;
        }
        let mut record_target = |t: &crate::jir::repr::BlockTarget| {
            let params = &func.blocks[t.block].params;
            for (&arg, &param) in t.args.iter().zip(params.iter()) {
                if dup_flags[param] == 2 {
                    incoming
                        .entry(param)
                        .or_default()
                        .push(peel_copy_8(copy_src, arg));
                }
            }
        };
        match &block.term {
            RTerm::Goto(t) => record_target(t),
            RTerm::Switch { cases, default, .. } => {
                for c in cases {
                    record_target(&c.target);
                }
                record_target(default);
            }
            RTerm::Invoke { normal, unwind, .. } => {
                record_target(normal);
                record_target(unwind);
            }
            _ => {}
        }
    }

    let mut param_domains: BTreeMap<ValueId, (BTreeSet<u128>, u8)> = BTreeMap::new();
    for (bid, block) in func.blocks.iter_enumerated() {
        if bid == RBlockId(0) || !doms.is_reachable(bid) {
            continue;
        }
        for &p in &block.params {
            if dup_flags[p] != 2 {
                continue;
            }
            let Some(bytes) = switch_scrut_bytes(table, func.values[p].ty) else {
                continue;
            };
            let Some(args) = incoming.get(&p) else {
                continue;
            };
            if args.is_empty() {
                continue;
            }
            let mut vals: BTreeSet<u128> = BTreeSet::new();
            let mut all_const = true;
            for &arg in args {
                if arg == p {
                    continue;
                }
                let slot = scratch.val_slots[arg];
                if slot != u32::MAX {
                    let (bits, cbytes) = scratch.const_pool[slot as usize];
                    if cbytes == bytes {
                        vals.insert(mask(bits, bytes));
                    } else {
                        all_const = false;
                        break;
                    }
                } else {
                    all_const = false;
                    break;
                }
            }
            if all_const && !vals.is_empty() && vals.len() <= 32 {
                param_domains.insert(p, (vals, bytes));
            }
        }
    }
    param_domains
}

/// Folds inner `RTerm::Switch` terminators dominated by an outer `RTerm::Switch` on the same
/// immutable SSA scalar value (`p`), including the `default` arm whenever `p` is a block parameter
/// whose every reachable incoming edge feeds a compile-time constant scalar (`domain(p)`) and
/// `domain(p) \ cases` leaves a single remaining value.
///
/// This catches scalarized enum tags (e.g. PEA-scalarized `StrSearcherImpl` where `r ∈ {0, 1, 2}`
/// switches on `1 | 2` before a `default` loop re-switching on `r`), pruning unreachable arms
/// without relying on any specific type or crate name.
pub(super) fn fold_dominating_switch_values(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &mut CfgCache,
    scratch: &mut DceScratch,
) -> bool {
    if func.blocks.len() < 2 {
        return false;
    }

    // Fast allocation-free pass: folding requires at least two switches in `func`.
    scratch.switch_blocks.clear();
    for (bid, block) in func.blocks.iter_enumerated() {
        if matches!(block.term, RTerm::Switch { .. }) {
            scratch.switch_blocks.push(bid);
        }
    }
    if scratch.switch_blocks.len() < 2 {
        return false;
    }

    let n_values = func.values.len();
    reset_index_vec(&mut scratch.val_remap, n_values, None);
    for block in &func.blocks {
        for op in &block.plain_ops {
            if let Some(res) = op.result {
                if let OpKind::Copy(src) | OpKind::Move(src) = op.kind {
                    scratch.val_remap[res] = Some(src);
                }
            }
        }
    }

    // Group switches by `(peeled_scrut, peeled_ty)` BEFORE constructing `Cfg`, `const_scalar`, or
    // `param_domains`: if no `(root_v, peeled_ty)` appears in >= 2 switches, no rewrite is possible.
    let mut sw_entries: Vec<(ValueId, TypeId, RBlockId)> =
        Vec::with_capacity(scratch.switch_blocks.len());
    for &sw_bb in &scratch.switch_blocks {
        if let RTerm::Switch {
            scrut, scrut_ty, ..
        } = &func.blocks[sw_bb].term
        {
            sw_entries.push((
                peel_copy_8(&scratch.val_remap, *scrut),
                table.peeled(*scrut_ty),
                sw_bb,
            ));
        }
    }
    sw_entries.sort_unstable();
    if !sw_entries
        .windows(2)
        .any(|w| w[0].0 == w[1].0 && w[0].1 == w[1].1)
    {
        return false;
    }

    reset_index_vec(&mut scratch.val_flags, n_values, 0);
    let mut group_blocks: Vec<RBlockId> = Vec::new();
    let mut group_ranges: Vec<(usize, usize)> = Vec::new();
    let mut outer_switches: Vec<(RBlockId, ValueId, usize)> = Vec::new();
    let mut i = 0usize;
    while i < sw_entries.len() {
        let (root_v, peeled_ty, _) = sw_entries[i];
        let mut j = i + 1;
        while j < sw_entries.len() && sw_entries[j].0 == root_v && sw_entries[j].1 == peeled_ty {
            j += 1;
        }
        if j - i >= 2 {
            let group_idx = group_ranges.len();
            let start = group_blocks.len();
            scratch.val_flags[root_v] = 1;
            for &(_, _, sw_bb) in &sw_entries[i..j] {
                group_blocks.push(sw_bb);
                outer_switches.push((sw_bb, root_v, group_idx));
            }
            group_ranges.push((start, group_blocks.len()));
        }
        i = j;
    }
    // Preserve exact ascending `RBlockId` order for outer switches so nested dominating switches
    // record rewrites in identical deterministic order.
    outer_switches.sort_unstable_by_key(|&(sw_bb, _, _)| sw_bb);

    let mut has_dup_param = false;
    for block in func.blocks.iter().skip(1) {
        for &p in &block.params {
            if scratch.val_flags[p] == 1 {
                scratch.val_flags[p] = 2;
                has_dup_param = true;
            }
        }
    }

    let cfg_ref = cfg.get(func.as_func());
    let doms = &cfg_ref.doms;
    let f = func.as_func();
    let need_param_domains = has_dup_param
        && outer_switches.iter().any(|&(sw_bb, root_v, group_idx)| {
            if scratch.val_flags[root_v] != 2 || !doms.is_reachable(sw_bb) {
                return false;
            }
            let RTerm::Switch { default, .. } = &f.blocks[sw_bb].term else {
                return false;
            };
            let def_bb = default.block;
            if def_bb == sw_bb || def_bb == RBlockId(0) || !doms.is_reachable(def_bb) {
                return false;
            }
            let (g_start, g_end) = group_ranges[group_idx];
            group_blocks[g_start..g_end].iter().any(|&peer| {
                peer != sw_bb && doms.is_reachable(peer) && doms.dominates(def_bb, peer)
            })
        });
    let param_domains = if need_param_domains {
        collect_dup_switch_param_domains(f, table, doms, scratch)
    } else {
        BTreeMap::new()
    };

    reset_index_vec(&mut scratch.block_slots, f.blocks.len(), 0);
    let mut gen_base = 0u32;
    let mut switch_rewrites: BTreeMap<RBlockId, crate::jir::repr::BlockTarget> = BTreeMap::new();

    for (sw_bb, root_v, group_idx) in outer_switches {
        if !doms.is_reachable(sw_bb) {
            continue;
        }
        let RTerm::Switch {
            scrut_ty,
            cases,
            default,
            ..
        } = &f.blocks[sw_bb].term
        else {
            continue;
        };
        let Some(scrut_bytes) = switch_scrut_bytes(table, *scrut_ty) else {
            continue;
        };

        gen_base += 2;
        for c in cases {
            let slot = &mut scratch.block_slots[c.target.block];
            *slot = if *slot < gen_base {
                gen_base
            } else {
                gen_base + 1
            };
        }
        {
            let slot = &mut scratch.block_slots[default.block];
            *slot = if *slot < gen_base {
                gen_base
            } else {
                gen_base + 1
            };
        }

        let mut candidate_arms: Vec<(RBlockId, u128)> = cases
            .iter()
            .map(|c| (c.target.block, mask(c.value, scrut_bytes)))
            .collect();

        if let Some((dom_vals, dom_bytes)) = param_domains.get(&root_v) {
            if *dom_bytes == scrut_bytes {
                let case_vals: BTreeSet<u128> =
                    cases.iter().map(|c| mask(c.value, scrut_bytes)).collect();
                let mut remaining = dom_vals.iter().copied().filter(|v| !case_vals.contains(v));
                if let (Some(only), None) = (remaining.next(), remaining.next()) {
                    candidate_arms.push((default.block, only));
                }
            }
        }

        let (g_start, g_end) = group_ranges[group_idx];
        let peers = &group_blocks[g_start..g_end];
        for (target_bb, known_bits) in candidate_arms {
            if target_bb == sw_bb
                || target_bb == RBlockId(0)
                || scratch.block_slots[target_bb] != gen_base
                || !doms.is_reachable(target_bb)
                || !cfg_ref
                    .reachable_preds(target_bb)
                    .all(|p| p == sw_bb || doms.dominates(target_bb, p))
            {
                continue;
            }
            for &bb in peers {
                if !doms.is_reachable(bb)
                    || !doms.dominates(target_bb, bb)
                    || switch_rewrites.contains_key(&bb)
                {
                    continue;
                }
                let RTerm::Switch {
                    cases: inner_cases,
                    default: inner_default,
                    ..
                } = &f.blocks[bb].term
                else {
                    continue;
                };
                let chosen = inner_cases
                    .iter()
                    .find(|c| mask(c.value, scrut_bytes) == known_bits)
                    .map_or_else(|| inner_default.clone(), |c| c.target.clone());
                switch_rewrites.insert(bb, chosen);
            }
        }
    }

    if switch_rewrites.is_empty() {
        return false;
    }
    for (bb, target) in switch_rewrites {
        *func.term_mut(bb) = RTerm::Goto(target);
    }
    cfg.record(CfgMutation::CfgChanged)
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
    if matches!(repr, EnumRepr::Wire(WireEnumRepr::State)) {
        return (table.variant_count(peeled) <= 1).then_some(0);
    }
    let variants = table.variants(peeled);
    let mut first_inhabited: Option<usize> = None;
    let mut multi_inhabited = false;
    for (index, variant) in variants.iter().enumerate() {
        if !variant
            .fields
            .iter()
            .any(|field| uninhabited(table, field.ty))
        {
            if first_inhabited.is_none() {
                first_inhabited = Some(index);
            } else {
                multi_inhabited = true;
                break;
            }
        }
    }
    let untagged = match table.get(peeled).map(|descriptor| &descriptor.kind) {
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { tag_layout, .. },
            ..
        }) => {
            tag_layout.is_untagged() && !matches!(repr, EnumRepr::Wire(WireEnumRepr::Number { .. }))
        }
        _ => false,
    };
    if multi_inhabited && !untagged {
        return None;
    }
    let index = first_inhabited.unwrap_or(0);
    Some(
        variants
            .get(index)
            .map_or(0, |variant| variant.logical_discr),
    )
}

/// Uninhabited check helper.
pub(super) fn uninhabited(table: &TypeTable, ty: TypeId) -> bool {
    crate::lower::js::value::is_uninhabited(table, ty)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum KnownJsType {
    Undefined,
    Null,
    Boolean,
    Integer,
    Number,
    BigInt,
    String,
    Function,
    Object,
}

impl KnownJsType {
    fn from_unpeeled_rust_ty(table: &TypeTable, ty: TypeId) -> Option<Self> {
        // Inspect the UNPEELED descriptor so `#[repr(transparent)]` host wrappers
        // (`JsValue`, `HostHandle`, `JsString`, ...) over `u32` are never misclassified as `Integer`.
        let desc = table.get(ty)?;
        match desc.kind {
            TypeKind::Bool => Some(Self::Boolean),
            TypeKind::Char => Some(Self::Integer),
            TypeKind::Integer { width, .. } => match width {
                IntWidth::W8 | IntWidth::W16 | IntWidth::W32 => Some(Self::Integer),
                IntWidth::W64 | IntWidth::W128 => Some(Self::BigInt),
            },
            TypeKind::Float(_) => Some(Self::Number),
            TypeKind::Reference {
                pointee,
                mutable: false,
            } => matches!(table.get(pointee).map(|d| &d.kind), Some(TypeKind::Str))
                .then_some(Self::String),
            _ => None,
        }
    }

    fn disjoint_from(self, other: Self) -> bool {
        if self == other {
            return false;
        }
        !matches!(
            (self, other),
            (Self::Integer, Self::Number) | (Self::Number, Self::Integer)
        )
    }
}

fn call_host_intrinsic(op: &Op, interns: &Interns) -> Option<HostIntrinsic> {
    let OpKind::Call {
        callee, semantic, ..
    } = &op.kind
    else {
        return None;
    };
    match semantic.host_payload() {
        Some(HostPayload::Marker { section, .. }) => {
            interns.str(*section).and_then(HostIntrinsic::from_section)
        }
        None => {
            let RCallee::Direct { link_name, .. } = callee else {
                return None;
            };
            interns
                .str(*link_name)?
                .strip_prefix(HOST_PREFIX)
                .and_then(HostIntrinsic::from_host_marker)
        }
        _ => None,
    }
}

fn known_js_from_call(
    op: &Op,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    known: &IndexVec<ValueId, Option<KnownJsType>>,
) -> Option<KnownJsType> {
    let OpKind::Call { args, semantic, .. } = &op.kind else {
        return None;
    };
    if let Some(intrinsic) = call_host_intrinsic(op, interns) {
        return match intrinsic {
            HostIntrinsic::Undefined => Some(KnownJsType::Undefined),
            HostIntrinsic::Null => Some(KnownJsType::Null),
            HostIntrinsic::ObjLit | HostIntrinsic::ArrLit | HostIntrinsic::BoxNew => {
                Some(KnownJsType::Object)
            }
            HostIntrinsic::Callback0
            | HostIntrinsic::Callback1
            | HostIntrinsic::Callback2
            | HostIntrinsic::Callback3
            | HostIntrinsic::Callback4
            | HostIntrinsic::CallbackMut
            | HostIntrinsic::CallbackOnce
            | HostIntrinsic::CallbackDisposable => Some(KnownJsType::Function),
            HostIntrinsic::Erase => {
                let &[arg] = args.as_slice() else {
                    return None;
                };
                known[arg]
                    .or_else(|| KnownJsType::from_unpeeled_rust_ty(table, func.values[arg].ty))
            }
            HostIntrinsic::Read => {
                let &[arg] = args.as_slice() else {
                    return None;
                };
                let k = known[arg]?;
                let res = op.result?;
                if k == KnownJsType::Integer
                    && matches!(
                        table.get(func.values[res].ty).map(|d| &d.kind),
                        Some(TypeKind::Float(_))
                    )
                {
                    Some(KnownJsType::Number)
                } else {
                    Some(k)
                }
            }
            _ => None,
        };
    }
    if let Some(HostPayload::Extern(bytes_id)) = semantic.host_payload() {
        let text = std::str::from_utf8(interns.bytes(*bytes_id)?).ok()?;
        let desc = Descriptor::decode(text).ok()?;
        return match desc.op {
            JsOp::Call {
                root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
                return_kind: ReturnKind::Plain,
                ..
            } if desc.name == "String" || desc.name == "String.fromCodePoint" => {
                Some(KnownJsType::String)
            }
            JsOp::New {
                root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
                return_kind: ReturnKind::Plain,
                ..
            } if desc.name == "Array" => Some(KnownJsType::Object),
            _ => None,
        };
    }
    None
}

fn eval_host_predicate(
    intrinsic: HostIntrinsic,
    args: &[ValueId],
    known: &IndexVec<ValueId, Option<KnownJsType>>,
) -> Option<bool> {
    match intrinsic {
        HostIntrinsic::IsUndefined => {
            let &[v] = args else { return None };
            Some(known[v]? == KnownJsType::Undefined)
        }
        HostIntrinsic::IsNull => {
            let &[v] = args else { return None };
            Some(known[v]? == KnownJsType::Null)
        }
        HostIntrinsic::IsBoolean => {
            let &[v] = args else { return None };
            Some(known[v]? == KnownJsType::Boolean)
        }
        HostIntrinsic::IsNumber => {
            let &[v] = args else { return None };
            Some(matches!(
                known[v]?,
                KnownJsType::Integer | KnownJsType::Number
            ))
        }
        HostIntrinsic::IsInteger => {
            let &[v] = args else { return None };
            match known[v]? {
                KnownJsType::Integer => Some(true),
                KnownJsType::Number => None,
                _ => Some(false),
            }
        }
        HostIntrinsic::IsBigInt => {
            let &[v] = args else { return None };
            Some(known[v]? == KnownJsType::BigInt)
        }
        HostIntrinsic::IsString => {
            let &[v] = args else { return None };
            Some(known[v]? == KnownJsType::String)
        }
        HostIntrinsic::IsFunction => {
            let &[v] = args else { return None };
            Some(known[v]? == KnownJsType::Function)
        }
        HostIntrinsic::IsObject => {
            let &[v] = args else { return None };
            Some(known[v]? == KnownJsType::Object)
        }
        HostIntrinsic::Truthy => {
            let &[v] = args else { return None };
            match known[v]? {
                KnownJsType::Undefined | KnownJsType::Null => Some(false),
                KnownJsType::Function | KnownJsType::Object => Some(true),
                _ => None,
            }
        }
        HostIntrinsic::StrictEq => {
            let &[a, b] = args else { return None };
            let (ka, kb) = (known[a]?, known[b]?);
            if ka.disjoint_from(kb) {
                Some(false)
            } else if (ka == KnownJsType::Undefined && kb == KnownJsType::Undefined)
                || (ka == KnownJsType::Null && kb == KnownJsType::Null)
            {
                Some(true)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Folds host type predicates (`IsString`, `IsObject`, `IsNumber`, `IsBoolean`, `IsInteger`,
/// `IsBigInt`, `IsFunction`, `IsUndefined`, `IsNull`, `Truthy`, `StrictEq`) whose operands have a
/// statically proven JavaScript runtime type from a local producer (`Erase`, `ObjLit`, `ArrLit`,
/// `BoxNew`, `Undefined`, `Null`, `Callback*`, or `String(...)` / `new Array()`).
///
/// Strictly fail-closed: unknown `JsValue` parameters or host calls without a guaranteed JS type
/// remain `None` and are never folded.
pub(super) fn fold_tautological_host_predicates(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: &Interns,
) -> bool {
    let mut predicates: Vec<(RBlockId, usize, HostIntrinsic)> = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if op.result.is_none() {
                continue;
            }
            if let Some(intrinsic) = call_host_intrinsic(op, interns) {
                if matches!(
                    intrinsic,
                    HostIntrinsic::IsUndefined
                        | HostIntrinsic::IsNull
                        | HostIntrinsic::IsBoolean
                        | HostIntrinsic::IsNumber
                        | HostIntrinsic::IsInteger
                        | HostIntrinsic::IsBigInt
                        | HostIntrinsic::IsString
                        | HostIntrinsic::IsFunction
                        | HostIntrinsic::IsObject
                        | HostIntrinsic::Truthy
                        | HostIntrinsic::StrictEq
                ) {
                    predicates.push((block_id, op_idx, intrinsic));
                }
            }
        }
    }
    if predicates.is_empty() {
        return false;
    }

    let n_values = func.values.len();
    let mut known: IndexVec<ValueId, Option<KnownJsType>> = IndexVec::from_elem(None, n_values);
    let mut any_known = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                if let Some(k) = known_js_from_call(op, func.as_func(), table, interns, &known) {
                    known[res] = Some(k);
                    any_known = true;
                }
            }
        }
    }

    // Propagate known JS types through copies, moves, transparent newtypes, and multi-block
    // `Erase`/`Read` chains up to a short fixpoint.
    for _ in 0..4 {
        let mut progress = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if known[res].is_some() {
                    continue;
                }
                let next = match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => known[*src],
                    OpKind::Aggregate { fields, .. } => table
                        .transparent_field(func.values[res].ty)
                        .and_then(|tf| fields.get(tf.field.as_usize()).copied())
                        .and_then(|v| known[v]),
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } => table
                        .transparent_field(func.values[*base].ty)
                        .filter(|tf| tf.field.0 == *field)
                        .and_then(|_| known[*base]),
                    OpKind::Call { .. } => {
                        known_js_from_call(op, func.as_func(), table, interns, &known)
                    }
                    _ => None,
                };
                if let Some(k) = next {
                    known[res] = Some(k);
                    any_known = true;
                    progress = true;
                }
            }
        }
        if !progress {
            break;
        }
    }

    if !any_known {
        return false;
    }

    let mut changed = false;
    for (block_id, op_idx, intrinsic) in predicates {
        let folded = {
            let op = &func.blocks[block_id].plain_ops[op_idx];
            let Some(res) = op.result else { continue };
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline
                || !matches!(
                    peeled_desc(table, res_def.ty).map(|d| &d.kind),
                    Some(TypeKind::Bool)
                )
            {
                continue;
            }
            let OpKind::Call { args, .. } = &op.kind else {
                continue;
            };
            eval_host_predicate(intrinsic, args, &known)
        };
        if let Some(value) = folded {
            func.plain_ops_mut(block_id)[op_idx].kind = OpKind::Const(ConstTree::Scalar {
                bits: u128::from(value),
                width: IntWidth::W8,
            });
            changed = true;
        }
    }
    changed
}

/// Canonical identity of a `NativeMap` receiver for dominating-absent `Insert` folding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MapRecvIdentity {
    Value(ValueId),
    DerefOf(ValueId),
    CellDeref(CellId),
}

/// Canonical identity of a `NativeMap` key for dominating-absent `Insert` folding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MapKeyIdentity {
    Direct {
        is_bool: bool,
        val: ValueId,
    },
    PackedPair {
        a_bits: u8,
        b_bits: u8,
        a_bool: bool,
        b_bool: bool,
        a: ValueId,
        b: ValueId,
    },
    StrRef(ValueId),
}

fn bare_option_none_variant(table: &TypeTable, ty: TypeId) -> Option<u32> {
    // Never peel transparent wrappers (e.g. `struct ResetOnDrop(Option<T>)` with a custom `Drop`).
    if table.peeled(ty) != ty {
        return None;
    }
    let desc = table.get(ty)?;
    if desc.boundary_kind() != BoundaryKind::Option {
        return None;
    }
    let variants = table.variants(ty);
    if variants.len() != 2 {
        return None;
    }
    let mut none_var = None;
    let mut some_var = None;
    for (idx, v) in variants.iter().enumerate() {
        match v.fields.as_slice() {
            [] => none_var = Some(idx as u32),
            [_] => some_var = Some(idx as u32),
            _ => return None,
        }
    }
    some_var?;
    none_var
}

fn peel_copy_move_val(
    func: &Func,
    def_loc: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..16 {
        let Some((bb, idx)) = def_loc.get(v).copied().flatten() else {
            break;
        };
        match &func.blocks[bb].plain_ops[idx].kind {
            OpKind::Copy(src) | OpKind::Move(src) if *src != v => v = *src,
            _ => break,
        }
    }
    v
}

fn peel_scalar_key_val(
    func: &Func,
    def_loc: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..16 {
        v = peel_copy_move_val(func, def_loc, v);
        let Some((bb, idx)) = def_loc.get(v).copied().flatten() else {
            break;
        };
        if let OpKind::Deref(ptr) = &func.blocks[bb].plain_ops[idx].kind {
            let p = peel_copy_move_val(func, def_loc, *ptr);
            if let Some((pbb, pidx)) = def_loc.get(p).copied().flatten() {
                if let OpKind::BorrowView {
                    root: Root::Value(inner),
                    path,
                    ..
                } = &func.blocks[pbb].plain_ops[pidx].kind
                {
                    if path.is_empty() && *inner != v {
                        v = *inner;
                        continue;
                    }
                }
            }
        }
        break;
    }
    v
}

fn resolve_map_recv(
    func: &Func,
    def_loc: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    map: ValueId,
) -> MapRecvIdentity {
    let m = peel_copy_move_val(func, def_loc, map);
    if let Some((bb, idx)) = def_loc.get(m).copied().flatten() {
        if let OpKind::Deref(ptr) = &func.blocks[bb].plain_ops[idx].kind {
            let p = peel_copy_move_val(func, def_loc, *ptr);
            if let Some((pbb, pidx)) = def_loc.get(p).copied().flatten() {
                if let OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    ..
                } = &func.blocks[pbb].plain_ops[pidx].kind
                {
                    if path.is_empty() {
                        return MapRecvIdentity::CellDeref(*cell);
                    }
                }
            }
            return MapRecvIdentity::DerefOf(p);
        }
    }
    MapRecvIdentity::Value(m)
}

fn resolve_map_key(
    func: &Func,
    def_loc: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    key: &NativeMapKey,
) -> Option<MapKeyIdentity> {
    match *key {
        NativeMapKey::Direct { val, is_bool } => Some(MapKeyIdentity::Direct {
            is_bool,
            val: peel_scalar_key_val(func, def_loc, val),
        }),
        NativeMapKey::PackedPair {
            first,
            second,
            a_bits,
            b_bits,
            a_bool,
            b_bool,
        } => Some(MapKeyIdentity::PackedPair {
            a_bits,
            b_bits,
            a_bool,
            b_bool,
            a: peel_scalar_key_val(func, def_loc, first),
            b: peel_scalar_key_val(func, def_loc, second),
        }),
        NativeMapKey::StrRef { val } => Some(MapKeyIdentity::StrRef(peel_copy_move_val(
            func, def_loc, val,
        ))),
        NativeMapKey::OwnedString { .. }
        | NativeMapKey::U16SliceRef { .. }
        | NativeMapKey::OwnedU16Vec { .. }
        | NativeMapKey::U8SliceRef { .. }
        | NativeMapKey::OwnedU8Vec { .. } => None,
    }
}

fn is_fresh_non_map_alloc_ptr(
    func: &Func,
    table: &TypeTable,
    def_loc: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut ptr: ValueId,
    map_ty: TypeId,
) -> bool {
    for _ in 0..16 {
        ptr = peel_copy_move_val(func, def_loc, ptr);
        let Some((bb, idx)) = def_loc.get(ptr).copied().flatten() else {
            return false;
        };
        match &func.blocks[bb].plain_ops[idx].kind {
            OpKind::BorrowView {
                root: Root::Cell(cell),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(cell),
                ..
            } => {
                let cty = func.cells[*cell].ty;
                return table.peeled(cty) != table.peeled(map_ty);
            }
            OpKind::BorrowView {
                root: Root::Value(base),
                ..
            }
            | OpKind::RawView {
                root: Root::Value(base),
                ..
            }
            | OpKind::Cast { v: base, .. }
            | OpKind::Field { base, .. } => {
                ptr = *base;
            }
            OpKind::Call {
                semantic:
                    CallSemantic::Standard(StandardOperation::TypedAlloc | StandardOperation::BoxNew),
                ..
            } => {
                return table.pointee(func.values[ptr].ty) != Some(map_ty);
            }
            _ => return false,
        }
    }
    false
}

struct AbsentMapBarrierCtx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    def_loc: &'a IndexVec<ValueId, Option<(RBlockId, usize)>>,
    pure_call: Option<&'a dyn Fn(&RCallee) -> bool>,
    map_ty: TypeId,
    recv_id: MapRecvIdentity,
    str_ref_key: bool,
}

fn op_is_absent_map_barrier(op: &Op, ctx: &AbsentMapBarrierCtx<'_>) -> bool {
    let AbsentMapBarrierCtx {
        func,
        table,
        def_loc,
        pure_call,
        map_ty,
        recv_id,
        str_ref_key,
    } = *ctx;
    match &op.kind {
        OpKind::NativeMap(m) => !matches!(
            m.action,
            NativeMapAction::New
                | NativeMapAction::WithCapacity { .. }
                | NativeMapAction::Len { .. }
                | NativeMapAction::IsEmpty { .. }
                | NativeMapAction::Has { .. }
                | NativeMapAction::Probe { .. }
                | NativeMapAction::SlotIsHit { .. }
                | NativeMapAction::SlotReadVal { .. }
                | NativeMapAction::SlotReadRef { mutable: false, .. }
                | NativeMapAction::Tier1Field { .. }
        ),
        OpKind::Assert { .. }
        | OpKind::CellAlloc(_)
        | OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => false,
        OpKind::CellStore { cell, .. } => {
            if matches!(recv_id, MapRecvIdentity::CellDeref(c) if c == *cell) {
                return true;
            }
            let cty = func.cells[*cell].ty;
            table.peeled(cty) == table.peeled(map_ty) || table.pointee(cty) == Some(map_ty)
        }
        OpKind::StoreThrough { ptr, .. } => {
            str_ref_key || !is_fresh_non_map_alloc_ptr(func, table, def_loc, *ptr, map_ty)
        }
        OpKind::Call {
            callee, semantic, ..
        } => {
            if pure_call.is_some_and(|f| f(callee)) {
                return false;
            }
            !matches!(
                semantic,
                CallSemantic::Standard(
                    StandardOperation::NativeVecNew
                        | StandardOperation::NativeVecWithCapacity
                        | StandardOperation::NativeVecFromArray
                        | StandardOperation::NativeVecFromElemZeroed
                        | StandardOperation::BoxNew
                        | StandardOperation::TypedAlloc
                        | StandardOperation::NativeStrNew
                        | StandardOperation::NativeStrWithCapacity
                        | StandardOperation::NativeStrFromStr
                        | StandardOperation::RcClone
                        | StandardOperation::VecNew
                        | StandardOperation::VecWithCapacity
                        | StandardOperation::VecFromBoxArray
                        | StandardOperation::StringNew
                        | StandardOperation::StringWithCapacity
                )
            )
        }
        kind => op_purity(kind) == Purity::Effect,
    }
}

struct AbsentGuard {
    probe_bb: RBlockId,
    probe_idx: usize,
    miss_bb: RBlockId,
    map_ty: TypeId,
    key_ty: TypeId,
    kind: crate::jir::repr::NativeMapKind,
    recv_id: MapRecvIdentity,
    key_id: MapKeyIdentity,
}

fn collect_absent_map_guards(
    func: &Func,
    def_loc: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    preds: &IndexVec<RBlockId, Vec<RBlockId>>,
) -> Vec<AbsentGuard> {
    let mut guards: Vec<AbsentGuard> = Vec::new();
    for (probe_bb, block) in func.blocks.iter_enumerated() {
        let RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } = &block.term
        else {
            continue;
        };
        let mut cur = peel_copy_move_val(func, def_loc, *scrut);
        let mut negated = false;
        while let Some((db, di)) = def_loc.get(cur).copied().flatten() {
            if let OpKind::Unary {
                op: UnaryOp::Not,
                v,
                ..
            } = &func.blocks[db].plain_ops[di].kind
            {
                negated = !negated;
                cur = peel_copy_move_val(func, def_loc, *v);
            } else {
                break;
            }
        }
        let Some((hit_bb, hit_idx)) = def_loc.get(cur).copied().flatten() else {
            continue;
        };
        let OpKind::NativeMap(hit_nm) = &func.blocks[hit_bb].plain_ops[hit_idx].kind else {
            continue;
        };
        let NativeMapAction::SlotIsHit { slot } = hit_nm.action else {
            continue;
        };
        let slot_val = peel_copy_move_val(func, def_loc, slot);
        let Some((p_bb, p_idx)) = def_loc.get(slot_val).copied().flatten() else {
            continue;
        };
        if p_bb != probe_bb {
            continue;
        }
        let OpKind::NativeMap(probe_nm) = &func.blocks[p_bb].plain_ops[p_idx].kind else {
            continue;
        };
        let NativeMapAction::Probe { map, key } = &probe_nm.action else {
            continue;
        };
        let Some(key_id) = resolve_map_key(func, def_loc, key) else {
            continue;
        };
        let recv_id = resolve_map_recv(func, def_loc, *map);

        let miss_bb = if !negated {
            let has_zero_case = cases.iter().any(|c| c.value == 0);
            if !has_zero_case
                && cases
                    .iter()
                    .all(|c| c.value == 1 && c.target.block != default.block)
            {
                Some(default.block)
            } else if cases.len() == 1
                && cases[0].value == 0
                && cases[0].target.block != default.block
            {
                Some(cases[0].target.block)
            } else {
                None
            }
        } else if cases.len() == 1 && cases[0].value == 1 && cases[0].target.block != default.block
        {
            Some(cases[0].target.block)
        } else {
            None
        };
        let Some(miss_bb) = miss_bb else {
            continue;
        };
        if preds[miss_bb].as_slice() != [probe_bb] {
            continue;
        }
        guards.push(AbsentGuard {
            probe_bb,
            probe_idx: p_idx,
            miss_bb,
            map_ty: probe_nm.meta.map_ty,
            key_ty: probe_nm.meta.key_ty,
            kind: probe_nm.meta.kind(),
            recv_id,
            key_id,
        });
    }
    guards
}

fn guard_protects_insert(
    g: &AbsentGuard,
    ins_bb: RBlockId,
    ins_idx: usize,
    doms: &crate::jir::repr::Dominators,
    preds: &IndexVec<RBlockId, Vec<RBlockId>>,
    barrier_ctx: &AbsentMapBarrierCtx<'_>,
) -> bool {
    let func = barrier_ctx.func;
    let p_block = &func.blocks[g.probe_bb];
    for post_op in &p_block.plain_ops[g.probe_idx + 1..] {
        if op_is_absent_map_barrier(post_op, barrier_ctx) {
            return false;
        }
    }
    if let Some(inv) = p_block.invoke_op() {
        if op_is_absent_map_barrier(inv, barrier_ctx) {
            return false;
        }
    }
    for pre_op in &func.blocks[ins_bb].plain_ops[..ins_idx] {
        if op_is_absent_map_barrier(pre_op, barrier_ctx) {
            return false;
        }
    }
    let mut visited: BitSet<RBlockId> = BitSet::with_capacity(func.blocks.len());
    let mut stack: Vec<RBlockId> = Vec::new();
    for &pred in &preds[ins_bb] {
        if pred != g.probe_bb && visited.insert(pred) {
            stack.push(pred);
        }
    }
    while let Some(b) = stack.pop() {
        if b == ins_bb || !doms.dominates(g.miss_bb, b) {
            return false;
        }
        for mid_op in func.blocks[b].all_ops() {
            if op_is_absent_map_barrier(mid_op, barrier_ctx) {
                return false;
            }
        }
        for &pred in &preds[b] {
            if pred != g.probe_bb && visited.insert(pred) {
                stack.push(pred);
            }
        }
    }
    true
}

/// Folds `res = NativeMap::Insert { map, key, val }` into void `NativeMap::Insert` plus
/// `res = Option::None` when strictly dominated by a `Probe { map, key }` -> `SlotIsHit == 0`
/// miss branch with no intervening mutation of `map` and no inner cycle re-executing the insert.
///
/// This eliminates the redundant pre-insert `map.get(k)` lookup and `Option<V>` drop glue on
/// `match map.get_mut(&k) { Some(v) => ..., None => { map.insert(k, v); } }` and
/// `if !map.contains_key(&k) { map.insert(k, v); }` even when `V` has a non-trivial `Drop`.
pub(super) fn fold_dominating_absent_map_inserts(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    pure_call: Option<&dyn Fn(&RCallee) -> bool>,
    cfg: &mut CfgCache,
) -> bool {
    if func.blocks.len() <= 1 {
        return false;
    }

    let mut has_probe = false;
    let mut inserts: Vec<(RBlockId, usize)> = Vec::new();
    for (bb, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let OpKind::NativeMap(m) = &op.kind {
                match &m.action {
                    NativeMapAction::Probe { .. } => has_probe = true,
                    NativeMapAction::Insert { .. } if op.result.is_some() => {
                        inserts.push((bb, oi));
                    }
                    _ => {}
                }
            }
        }
    }
    if !has_probe || inserts.is_empty() {
        return false;
    }

    let mut def_loc: IndexVec<ValueId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, func.values.len());
    for (bb, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                def_loc[res] = Some((bb, oi));
            }
        }
    }

    let mut preds: IndexVec<RBlockId, Vec<RBlockId>> =
        IndexVec::from_elem(Vec::new(), func.blocks.len());
    for (bb, block) in func.blocks.iter_enumerated() {
        for (target, _) in block.term.edges() {
            preds[target].push(bb);
        }
    }

    let guards = collect_absent_map_guards(func.as_func(), &def_loc, &preds);
    if guards.is_empty() {
        return false;
    }

    let doms = cfg.doms(func.as_func());
    let mut rewrites: Vec<(RBlockId, usize, ValueId, TypeId, u32)> = Vec::new();

    for (ins_bb, ins_idx) in inserts {
        if !doms.is_reachable(ins_bb) {
            continue;
        }
        let op = &func.blocks[ins_bb].plain_ops[ins_idx];
        let Some(res) = op.result else { continue };
        let res_def = func.values[res];
        if res_def.carrier != Carrier::Baseline {
            continue;
        }
        let Some(none_var) = bare_option_none_variant(table, res_def.ty) else {
            continue;
        };
        let OpKind::NativeMap(ins_nm) = &op.kind else {
            continue;
        };
        let NativeMapAction::Insert { map, key, .. } = &ins_nm.action else {
            continue;
        };
        let Some(ins_key_id) = resolve_map_key(func.as_func(), &def_loc, key) else {
            continue;
        };
        let ins_recv_id = resolve_map_recv(func.as_func(), &def_loc, *map);
        let str_ref_key = matches!(ins_key_id, MapKeyIdentity::StrRef(_));

        let matched = guards.iter().any(|g| {
            if g.map_ty != ins_nm.meta.map_ty
                || g.key_ty != ins_nm.meta.key_ty
                || g.kind != ins_nm.meta.kind()
                || g.recv_id != ins_recv_id
                || g.key_id != ins_key_id
                || !doms.dominates(g.miss_bb, ins_bb)
            {
                return false;
            }
            let barrier_ctx = AbsentMapBarrierCtx {
                func: func.as_func(),
                table,
                def_loc: &def_loc,
                pure_call,
                map_ty: g.map_ty,
                recv_id: g.recv_id,
                str_ref_key,
            };
            guard_protects_insert(g, ins_bb, ins_idx, doms, &preds, &barrier_ctx)
        });

        if matched {
            rewrites.push((ins_bb, ins_idx, res, res_def.ty, none_var));
        }
    }

    if rewrites.is_empty() {
        return false;
    }

    rewrites.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    for (bb, ins_idx, res, res_ty, none_var) in rewrites {
        let plain_ops = func.plain_ops_mut(bb);
        let origin = plain_ops[ins_idx].origin;
        plain_ops[ins_idx].result = None;
        plain_ops.insert(
            ins_idx + 1,
            Op {
                result: Some(res),
                kind: OpKind::Aggregate {
                    ty: res_ty,
                    variant: none_var,
                    active_field: None,
                    fields: Vec::new(),
                },
                origin,
            },
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use crate::jir::types::{
        EnumMeta, FieldIdx, IntFacts, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
        StructMeta, TypeDescriptor,
    };
    use crate::jir::OriginId;

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const I8: TypeId = TypeId(2);
    const BOOL: TypeId = TypeId(3);

    fn test_table() -> TypeTable {
        let mut table = TypeTable::new();
        let mk_int = |id: TypeId, signed: bool, bits: u32| {
            let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer { signed, width },
                layout: LayoutFacts::sized(u64::from(width.bytes()), std::num::NonZeroU64::MIN),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts { signed, width }),
                    ..JsFacts::plain(id)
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
            js: JsFacts::plain(BOOL),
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
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let four = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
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
            OpKind::Const(ConstTree::Scalar {
                bits: 15,
                width: IntWidth::W32,
            }),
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
        assert!(
            FuncMut::track(&mut func, |fm| {
                fold_constant_comparisons(fm, &table, &mut witnesses, false)
            })
            .0
        );
        func.verify(&table).expect("folded func verifies");
        crate::opt::witness::check_closed(&witnesses, &table)
            .expect("all ConstArithFold and ConstFold witnesses check");

        assert!(matches!(
            func.blocks[e].plain_ops[2].kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 16,
                width: IntWidth::W32
            })
        ));
        assert!(matches!(
            func.blocks[e].plain_ops[3].kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 15,
                width: IntWidth::W32
            })
        ));
        assert!(matches!(
            func.blocks[e].plain_ops[5].kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8
            })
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
                width: IntWidth::W8,
            }),
            I8,
            O,
        );
        let neg_one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0xff,
                width: IntWidth::W8,
            }),
            I8,
            O,
        );
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            I8,
            O,
        );
        let one_u32 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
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
        assert!(
            FuncMut::track(&mut func, |fm| {
                fold_constant_comparisons(fm, &table, &mut witnesses, false)
            })
            .0
        );
        func.verify(&table).expect("folded func verifies");
        crate::opt::witness::check_closed(&witnesses, &table).expect("witness checks");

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
                width: IntWidth::W8
            })
        ));
    }

    #[test]
    fn folds_tautological_host_predicates_and_fails_closed_on_unknown_js_value() {
        use crate::jir::origin::CallerLocation;
        use crate::jir::semantic::{CallSemantic, HostPayload};
        use crate::jir::types::{AdtKind, FieldDescriptor, FieldKey, FloatWidth, TransparentField};
        use mires_object::jir::StrId;

        const STR_TY: TypeId = TypeId(10);
        const REF_STR: TypeId = TypeId(11);
        const F64: TypeId = TypeId(12);
        const JS_VAL: TypeId = TypeId(13);

        let mut interns = Interns::new();
        for desc in test_table().iter().cloned() {
            interns.intern_type(desc);
        }
        interns.intern_type(TypeDescriptor {
            id: STR_TY,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(STR_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_STR,
            name: None,
            kind: TypeKind::Reference {
                pointee: STR_TY,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(REF_STR),
        });
        interns.intern_type(TypeDescriptor {
            id: F64,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(F64),
        });
        // `JsValue` transparently wraps `u32` (just like `HostHandle(u32)` in `mires`):
        // erasing an unknown `JsValue` parameter MUST NOT be mistaken for an integer!
        interns.intern_type(TypeDescriptor {
            id: JS_VAL,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 99,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: U32,
                }),
                peeled: U32,
                ..JsFacts::plain(U32)
            },
        });

        let mut mk_host = |sec: &str, args: Vec<ValueId>| {
            let s = interns.intern_str(sec);
            let dummy = interns.intern_str("host_marker");
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 100,
                        },
                        instantiation: 0,
                    },
                    link_name: dummy,
                },
                args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 100,
                    },
                    helpers: Vec::new(),
                }),
            }
        };

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 4,
                    ..AbiSignature::default()
                },
                arguments: vec![REF_STR, U32, F64, JS_VAL],
                result: BOOL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_str = b.param(REF_STR, O);
        let p_u32 = b.param(U32, O);
        let p_f64 = b.param(F64, O);
        let p_unknown = b.param(JS_VAL, O);

        let erased_str = b.op(e, mk_host("mires.host.erase", vec![p_str]), JS_VAL, O);
        let is_str = b.op(e, mk_host("mires.host.isstring", vec![erased_str]), BOOL, O);
        let erased_u32 = b.op(e, mk_host("mires.host.erase", vec![p_u32]), JS_VAL, O);
        let is_int_u32 = b.op(
            e,
            mk_host("mires.host.isinteger", vec![erased_u32]),
            BOOL,
            O,
        );
        let erased_f64 = b.op(e, mk_host("mires.host.erase", vec![p_f64]), JS_VAL, O);
        let is_num_f64 = b.op(e, mk_host("mires.host.isnumber", vec![erased_f64]), BOOL, O);
        let is_int_f64 = b.op(
            e,
            mk_host("mires.host.isinteger", vec![erased_f64]),
            BOOL,
            O,
        );
        let obj = b.op(e, mk_host("mires.host.objlit", vec![]), JS_VAL, O);
        let is_obj = b.op(e, mk_host("mires.host.isobject", vec![obj]), BOOL, O);
        let undef = b.op(e, mk_host("mires.host.undefined", vec![]), JS_VAL, O);
        let is_undef = b.op(e, mk_host("mires.host.isundefined", vec![undef]), BOOL, O);
        let eq_disjoint = b.op(e, mk_host("mires.host.stricteq", vec![undef, obj]), BOOL, O);
        let erased_unk = b.op(e, mk_host("mires.host.erase", vec![p_unknown]), JS_VAL, O);
        let is_num_unk = b.op(e, mk_host("mires.host.isnumber", vec![erased_unk]), BOOL, O);
        let is_str_unk = b.op(e, mk_host("mires.host.isstring", vec![p_unknown]), BOOL, O);
        let _ = (
            is_str,
            is_int_u32,
            is_num_f64,
            is_int_f64,
            is_obj,
            is_undef,
            eq_disjoint,
            is_num_unk,
        );
        b.terminate(e, RTerm::Return(Some(is_str_unk)));
        let mut func = b.finish();

        assert!(
            FuncMut::track(&mut func, |fm| {
                fold_tautological_host_predicates(fm, &interns.types, &interns)
            })
            .0
        );
        func.verify(&interns.types).expect("folded func verifies");

        let ops = &func.blocks[e].plain_ops;
        assert!(matches!(
            ops[1].kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8
            })
        ));
        assert!(matches!(
            ops[3].kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8
            })
        ));
        assert!(matches!(
            ops[5].kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8
            })
        ));
        // `f64` may be fractional/NaN/Infinity: `IsInteger` MUST NOT fold!
        assert!(matches!(ops[6].kind, OpKind::Call { .. }));
        assert!(matches!(
            ops[8].kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8
            })
        ));
        assert!(matches!(
            ops[10].kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8
            })
        ));
        assert!(matches!(
            ops[11].kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8
            })
        ));
        // Unknown `JsValue` parameter MUST fail closed even after `Erase`!
        assert!(matches!(ops[13].kind, OpKind::Call { .. }));
        assert!(matches!(ops[14].kind, OpKind::Call { .. }));
    }

    #[test]
    fn collapses_exhaustive_2_variant_int_tag_switch_and_preserves_state_and_non_unreachable() {
        use crate::jir::origin::OriginId;
        use crate::jir::repr::{BlockTarget, FuncBuilder, SwitchCase};
        use crate::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId, Signature};
        use crate::jir::types::{
            EnumTagLayout, IntFacts, JsFacts, LayoutFacts, TypeDescriptor, VariantDescriptor,
            WireEnumRepr,
        };

        const O: OriginId = OriginId(0);
        const U8: TypeId = TypeId(1);
        const ENUM_INT_TAG: TypeId = TypeId(2);
        const ENUM_STATE: TypeId = TypeId(3);

        let mut interns = Interns::new();
        let v0_name = interns.intern_str("A");
        let v1_name = interns.intern_str("B");
        let sized = LayoutFacts::unknown(true);
        let mk_js = JsFacts::plain;
        let mut table = TypeTable::new();
        let mut u8_js = mk_js(U8);
        u8_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W8,
        });
        table.insert(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: sized,
            js: u8_js,
        });
        let variants = IndexVec::from(vec![
            VariantDescriptor {
                name: v0_name,
                fields: IndexVec::new(),
                logical_discr: 0,
            },
            VariantDescriptor {
                name: v1_name,
                fields: IndexVec::new(),
                logical_discr: 1,
            },
        ]);
        let mut it_js = mk_js(ENUM_INT_TAG);
        it_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: true });
        table.insert(TypeDescriptor {
            id: ENUM_INT_TAG,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 200,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: variants.clone(),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: sized,
            js: it_js,
        });
        let mut st_js = mk_js(ENUM_STATE);
        st_js.shape = JsShape::Enum(WireEnumRepr::State);
        table.insert(TypeDescriptor {
            id: ENUM_STATE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 201,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants,
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: sized,
            js: st_js,
        });

        let build = |enum_ty: TypeId, include_second_case: bool, default_unreachable: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 99,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![enum_ty],
                    result: U8,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let e = b.param(enum_ty, O);
            let d = b.op(entry, OpKind::Discriminant(e), U8, O);
            let b_hot = b.block();
            let b_cold = b.block();
            let b_def = b.block();
            let c1 = b.op(
                b_hot,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                U8,
                O,
            );
            let c2 = b.op(
                b_hot,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: c1,
                    r: c1,
                    ty: U8,
                },
                U8,
                O,
            );
            b.terminate(b_hot, RTerm::Return(Some(c2)));
            b.terminate(b_cold, RTerm::Return(Some(d)));
            if default_unreachable {
                b.terminate(b_def, RTerm::Unreachable);
            } else {
                b.terminate(b_def, RTerm::Return(Some(d)));
            }
            let mut cases = vec![SwitchCase::bare(0, b_hot)];
            if include_second_case {
                cases.push(SwitchCase::bare(1, b_cold));
            }
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: d,
                    scrut_ty: U8,
                    cases,
                    default: BlockTarget::bare(b_def),
                },
            );
            (b.finish(), b_hot, b_cold)
        };

        // Positive: exhaustive 2-variant IntTag enum with empty Unreachable default collapses,
        // promoting the empty cold arm (`b_cold`) to `default`.
        let mut scratch = DceScratch::default();
        let (mut f_ok, b_hot, b_cold) = build(ENUM_INT_TAG, true, true);
        let (res_ok, dirty_ok) = FuncMut::track(&mut f_ok, |fm| {
            collapse_exhaustive_enum_switches(fm, &table, &mut scratch)
        });
        assert_eq!(res_ok, CfgMutation::CfgChanged);
        assert!(dirty_ok);
        f_ok.verify(&table).expect("collapsed switch verifies");
        match &f_ok.blocks[FuncBuilder::ENTRY].term {
            RTerm::Switch { cases, default, .. } => {
                assert_eq!(cases.len(), 1);
                assert_eq!(cases[0].value, 0);
                assert_eq!(cases[0].target.block, b_hot);
                assert_eq!(default.block, b_cold);
            }
            other => panic!("expected 1-case Switch, got {other:?}"),
        }

        // Negative 1: `EnumRepr::State` must never be collapsed.
        let (mut f_state, _, _) = build(ENUM_STATE, true, true);
        let (res_state, dirty_state) = FuncMut::track(&mut f_state, |fm| {
            collapse_exhaustive_enum_switches(fm, &table, &mut scratch)
        });
        assert_eq!(res_state, CfgMutation::Unchanged);
        assert!(!dirty_state);

        // Negative 2: non-`Unreachable` default must never be collapsed.
        let (mut f_ret, _, _) = build(ENUM_INT_TAG, true, false);
        let (res_ret, dirty_ret) = FuncMut::track(&mut f_ret, |fm| {
            collapse_exhaustive_enum_switches(fm, &table, &mut scratch)
        });
        assert_eq!(res_ret, CfgMutation::Unchanged);
        assert!(!dirty_ret);

        // Negative 3: non-exhaustive cases must never be collapsed.
        let (mut f_partial, _, _) = build(ENUM_INT_TAG, false, true);
        let (res_partial, dirty_partial) = FuncMut::track(&mut f_partial, |fm| {
            collapse_exhaustive_enum_switches(fm, &table, &mut scratch)
        });
        assert_eq!(res_partial, CfgMutation::Unchanged);
        assert!(!dirty_partial);
    }

    #[test]
    fn fold_dominating_discriminants_skips_cfg_on_distinct_roots_and_folds_same_root() {
        use crate::jir::repr::{BlockTarget, SwitchCase};
        use crate::jir::types::{EnumTagLayout, VariantDescriptor, WireEnumRepr};

        const U8: TypeId = TypeId(20);
        const OPT_ENUM: TypeId = TypeId(21);

        let mut table = test_table();
        table.insert(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                ..JsFacts::plain(U8)
            },
        });
        let mut variants = IndexVec::new();
        variants.push(VariantDescriptor {
            name: mires_object::jir::StrId(0),
            fields: IndexVec::new(),
            logical_discr: 0,
        });
        variants.push(VariantDescriptor {
            name: mires_object::jir::StrId(1),
            fields: IndexVec::new(),
            logical_discr: 1,
        });
        let mut opt_js = JsFacts::plain(OPT_ENUM);
        opt_js.shape = JsShape::Enum(WireEnumRepr::Number {
            width: IntWidth::W8,
            signed: false,
        });
        table.insert(TypeDescriptor {
            id: OPT_ENUM,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 202,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants,
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: opt_js,
        });

        let build = |same_root: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 42,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![OPT_ENUM, OPT_ENUM],
                    result: U8,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p0 = b.param(OPT_ENUM, O);
            let p1 = b.param(OPT_ENUM, O);
            let d0 = b.op(e, OpKind::Discriminant(p0), U8, O);
            let arm_a = b.block();
            let arm_b = b.block();
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: d0,
                    scrut_ty: U8,
                    cases: vec![SwitchCase::bare(0, arm_a)],
                    default: BlockTarget::bare(arm_b),
                },
            );
            let d1 = b.op(
                arm_a,
                OpKind::Discriminant(if same_root { p0 } else { p1 }),
                U8,
                O,
            );
            b.terminate(arm_a, RTerm::Return(Some(d1)));
            b.terminate(arm_b, RTerm::Return(Some(d0)));
            (b.finish(), arm_a)
        };

        // Distinct value roots (`p0` vs `p1`): must bail BEFORE building `Cfg`.
        let (mut f_distinct, _) = build(false);
        let mut cfg_distinct = CfgCache::new();
        let mut scratch = DceScratch::default();
        let (changed_distinct, _) = FuncMut::track(&mut f_distinct, |fm| {
            fold_dominating_discriminants(fm, &table, None, &mut cfg_distinct, &mut scratch)
        });
        assert!(!changed_distinct);
        assert!(
            cfg_distinct.get_cached().is_none(),
            "distinct DiscrRoot::Value roots must not construct Cfg"
        );

        // Same value root (`p0` dominated by outer switch on `p0`): must fold inner discriminant.
        let (mut f_same, arm_a) = build(true);
        let mut cfg_same = CfgCache::new();
        let (changed_same, _) = FuncMut::track(&mut f_same, |fm| {
            fold_dominating_discriminants(fm, &table, None, &mut cfg_same, &mut scratch)
        });
        assert!(changed_same);
        f_same.verify(&table).expect("folded func verifies");
        assert!(matches!(
            f_same.blocks[arm_a].plain_ops[0].kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8
            })
        ));
    }
}
