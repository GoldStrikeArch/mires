//! Global value numbering and exact `Vec`/slice length unification for [`Analysis`].

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::arena::{find_counted_push_loop_len, ReturnVecLen};
use crate::analysis::effects::{
    classify_pure_js_string_op, PureJsStringOp, Purity as EffectsPurity,
};
use crate::analysis::heap::{
    global_vec_elem_ty, is_direct_global_vec_ty, is_global_vec_ty, is_vec_len_field,
};
use crate::jir::interns::Interns;
use crate::jir::repr::{CellId, Dominators, Func, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue, StandardOperation, TypeId,
    UnaryOp,
};
use crate::jir::types::{AdtKind, FieldIdx, TypeKind};
use crate::jir::TypeTable;

use super::super::dce::const_fold::contains_interior_mutability;
use super::facts::{simple_binop_tag, simple_cast_tag, simple_unop_tag, SimpleGvnKey};
use super::metadata::{array_pointer_length, same_slice_or_str_pointer};
use super::{
    is_slice_pointer, is_vec_len_preserving_call, is_vec_len_preserving_native_vec,
    is_vec_len_preserving_soa_vec, peeled_desc, Analysis, PlaceBase, PlaceInfo, PlaceStep,
    RangeInputs, VecRootKey,
};
use crate::fast_hash::LookupMap;

/// Exact length provenance for a `Vec`, slice, or length SSA value / cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum LenOrigin {
    /// Exact dynamic length SSA value.
    Dynamic(ValueId),
    /// Exact compile-time constant length (e.g. `VecNew`, `NativeVecFromArray`, `ReturnVecLen::Const`).
    Const(u128),
    /// Exact `1 << shift` length at bit width `bits` (e.g. `ReturnVecLen::OneShlParam`).
    OneShl { shift: ValueId, bits: u32 },
}

#[derive(Clone, Copy)]
struct MutatedScanCtx<'a> {
    ctx: RangeInputs<'a>,
    val_place: &'a BTreeMap<ValueId, PlaceInfo>,
    val_vec_root: &'a BTreeMap<ValueId, VecRootKey>,
    vec_root_ty: &'a BTreeMap<VecRootKey, TypeId>,
    vec_internal_mutated: &'a BTreeSet<VecRootKey>,
    all_vec_roots: &'a [VecRootKey],
}

/// Bundles exact dynamic, constant, and `1 << k` length tracking across `Vec` values, cells, and
/// storage roots during [`Analysis::number_values`].
struct VecLenTracker {
    vec_len: BTreeMap<ValueId, LenOrigin>,
    cell_len: BTreeMap<CellId, LenOrigin>,
    cell_borrows: BTreeMap<ValueId, CellId>,
    cell_len_mutated: BTreeSet<CellId>,
    val_place: BTreeMap<ValueId, PlaceInfo>,
    val_vec_root: BTreeMap<ValueId, VecRootKey>,
    vec_root_ty: BTreeMap<VecRootKey, TypeId>,
    vec_internal_mutated: BTreeSet<VecRootKey>,
    root_len_mutated: BTreeSet<VecRootKey>,
    unmutated_root_len: BTreeMap<VecRootKey, ValueId>,
    block_root_len: BTreeMap<VecRootKey, ValueId>,
    block_nonempty_roots: BTreeSet<VecRootKey>,
    dom_push_blocks: BTreeMap<VecRootKey, Vec<RBlockId>>,
    nonempty_slices: BTreeSet<ValueId>,
    param_eq_slice_len: BTreeMap<ValueId, ValueId>,
}

pub(super) fn is_vec_push_call(semantic: &CallSemantic) -> bool {
    matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::VecPush
                | StandardOperation::VecPushMut
                | StandardOperation::NativeVecPush
                | StandardOperation::NativeVecPushMut
        )
    )
}

pub(super) fn is_native_vec_push(action: &mires_jir_ssa::repr::NativeVecAction) -> bool {
    matches!(
        action,
        mires_jir_ssa::repr::NativeVecAction::Push { .. }
            | mires_jir_ssa::repr::NativeVecAction::PushMut { .. }
    )
}

pub(super) fn is_native_vec_non_dropping_len_mut(
    action: &mires_jir_ssa::repr::NativeVecAction,
) -> bool {
    use mires_jir_ssa::repr::NativeVecAction as A;
    matches!(
        action,
        A::Pop { .. }
            | A::Remove { .. }
            | A::SwapRemove { .. }
            | A::Insert { .. }
            | A::SplitOff { .. }
    )
}

pub(super) fn is_soa_vec_push(action: &mires_jir_ssa::repr::SoaVecAction) -> bool {
    matches!(
        action,
        mires_jir_ssa::repr::SoaVecAction::Push { .. }
            | mires_jir_ssa::repr::SoaVecAction::PushMut { .. }
    )
}

/// SoA `Vec` length-mutating operations that modify ONLY `vec`'s length without running user
/// `Drop`/`Clone` code (every committed SoA element type is drop-free/copyable).
pub(super) fn is_soa_vec_non_dropping_len_mut(action: &mires_jir_ssa::repr::SoaVecAction) -> bool {
    use mires_jir_ssa::repr::SoaVecAction as A;
    matches!(
        action,
        A::Pop { .. }
            | A::Clear { .. }
            | A::Truncate { .. }
            | A::SwapRemove { .. }
            | A::Resize { .. }
    )
}

/// Standard `Vec` length-mutating operations that modify ONLY `args[0]`'s length without running
/// user `Drop`/`Clone` code (safe with respect to provably disjoint `VecRootKey`s).
pub(super) fn is_vec_non_dropping_len_mut_call(semantic: &CallSemantic) -> bool {
    matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::VecPop
                | StandardOperation::NativeVecPop
                | StandardOperation::VecRemove
                | StandardOperation::VecSwapRemove
                | StandardOperation::VecInsert
                | StandardOperation::VecSplitOff
        )
    )
}

/// Iterative worklist check returning `true` if a value of type `ty` may directly contain a
/// `Vec<T, Global>` (or, when `include_refs` is `true`, a reference/raw pointer whose overwrite
/// could retarget an inner `PlaceStep::Deref` along a tracked path). Fails closed on `Union`,
/// `Opaque`, `Dynamic`, `Foreign`, `Coroutine`, and deep type graphs.
pub(super) fn type_may_contain_vec(table: &TypeTable, ty: TypeId, include_refs: bool) -> bool {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut work: Vec<TypeId> = vec![ty];
    while let Some(cur) = work.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if visited.len() > 64 {
            return true;
        }
        if is_global_vec_ty(table, cur) {
            return true;
        }
        let Some(desc) = table.get(cur) else {
            return true;
        };
        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. } => {}
            TypeKind::Reference { .. } | TypeKind::RawPointer { .. } => {
                if include_refs {
                    return true;
                }
            }
            TypeKind::Str
            | TypeKind::Slice(_)
            | TypeKind::Opaque
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Coroutine(_) => return true,
            TypeKind::Pattern(inner) | TypeKind::Array { element: inner, .. } => {
                work.push(*inner);
            }
            TypeKind::Tuple(elems) => {
                work.extend(elems.iter().copied());
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                work.extend(upvars.iter().copied());
            }
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } => {
                    work.extend(fields.iter().map(|f| f.ty));
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        work.extend(v.fields.iter().map(|f| f.ty));
                    }
                }
                AdtKind::Union { .. } | AdtKind::Opaque => return true,
            },
        }
    }
    false
}

fn is_immut_freeze_ref_ty(table: &TypeTable, interns: Option<&Interns>, ty: TypeId) -> bool {
    match peeled_desc(table, ty).map(|d| &d.kind) {
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) => !contains_interior_mutability(table, interns, *pointee),
        _ => false,
    }
}

fn is_immut_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        peeled_desc(table, ty).map(|d| &d.kind),
        Some(TypeKind::Reference { mutable: false, .. })
    )
}

fn is_safe_ref_ty(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    if table.crosses_transparent_union(ty) {
        return None;
    }
    match peeled_desc(table, ty).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. }) if !table.crosses_transparent_union(*pointee) => {
            Some(*pointee)
        }
        _ => None,
    }
}

fn vec_or_slice_elem_adt_def(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let base = is_safe_ref_ty(table, ty).unwrap_or(ty);
    let elem_ty = global_vec_elem_ty(table, base).or_else(|| {
        match peeled_desc(table, base).map(|d| &d.kind) {
            Some(TypeKind::Slice(e)) => Some(*e),
            _ => None,
        }
    })?;
    match peeled_desc(table, elem_ty).map(|d| &d.kind) {
        Some(TypeKind::Adt { def, .. }) => Some(*def),
        _ => None,
    }
}

fn vec_ty_from_len_borrow(
    func: &Func,
    table: &TypeTable,
    root: Root,
    path: &[Proj],
) -> Option<TypeId> {
    let (_, prefix) = path.split_last()?;
    let mut ty = match root {
        Root::Cell(c) => func.cells.get(c)?.ty,
        Root::Value(v) => func.values.get(v)?.ty,
    };
    for step in prefix {
        match step {
            Proj::Deref => ty = is_safe_ref_ty(table, ty)?,
            Proj::Field { ty: fty, .. } => ty = *fty,
            _ => return None,
        }
    }
    is_global_vec_ty(table, ty).then(|| table.peeled(ty))
}

fn vec_elem_def_from_len_borrow(
    func: &Func,
    table: &TypeTable,
    root: Root,
    path: &[Proj],
) -> Option<DefinitionId> {
    let mut cur = match root {
        Root::Cell(c) => func.cells[c].ty,
        Root::Value(v) => func.values[v].ty,
    };
    let last_idx = path.len().checked_sub(1)?;
    for (idx, step) in path.iter().enumerate() {
        if idx == last_idx {
            if matches!(step, Proj::Field { .. }) {
                return vec_or_slice_elem_adt_def(table, cur);
            }
            return None;
        }
        match step {
            Proj::Deref => cur = is_safe_ref_ty(table, cur)?,
            Proj::Field { ty, .. } => cur = *ty,
            _ => return None,
        }
    }
    None
}

/// Pointee type of a safe reference (`&T` / `&mut T`) or a safe non-raw JIR-R `BorrowView`
/// place value whose `TypeId` directly carries the target slot's value type `T`.
fn safe_place_pointee(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    if let Some(pt) = is_safe_ref_ty(table, ty) {
        return Some(pt);
    }
    if table.crosses_transparent_union(ty)
        || matches!(
            peeled_desc(table, ty).map(|d| &d.kind),
            Some(TypeKind::RawPointer { .. })
        )
    {
        return None;
    }
    Some(ty)
}

/// Pointee type for `OpKind::StoreThrough { ptr, v }`: accepts safe references (`&mut T`), or a
/// direct-typed JIR-R `BorrowView` place (`has_safe_place == true`) whose type matches `val_ty`.
pub(super) fn safe_store_pointee(
    table: &TypeTable,
    ptr_ty: TypeId,
    val_ty: TypeId,
    has_safe_place: bool,
) -> Option<TypeId> {
    if let Some(pt) = is_safe_ref_ty(table, ptr_ty) {
        return Some(pt);
    }
    if has_safe_place && table.peeled(ptr_ty) == table.peeled(val_ty) {
        return safe_place_pointee(table, ptr_ty);
    }
    None
}

fn is_vec_or_safe_vec_ref(table: &TypeTable, ty: TypeId) -> bool {
    is_global_vec_ty(table, ty)
        || is_safe_ref_ty(table, ty).is_some_and(|pt| is_global_vec_ty(table, pt))
}

fn is_non_union_struct_or_tuple(table: &TypeTable, ty: TypeId) -> bool {
    if table.crosses_transparent_union(ty) {
        return false;
    }
    matches!(
        table.get(ty).map(|d| &d.kind),
        Some(
            TypeKind::Tuple(_)
                | TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                }
        )
    )
}

#[derive(Clone, Copy)]
struct PlaceMaps<'a> {
    val_place: &'a BTreeMap<ValueId, PlaceInfo>,
    slice_vec_root: &'a BTreeMap<ValueId, VecRootKey>,
}

#[derive(Clone, Copy)]
struct BorrowSpec<'a> {
    root: Root,
    path: &'a [Proj],
    mutable: bool,
}

/// Resolves a `BorrowView` `(root, path)` into a [`PlaceInfo`], recording any mutable internal
/// field borrow of a tracked `Vec` into `vec_internal_mutated`.
fn resolve_borrow_place_info(
    func: &Func,
    table: &TypeTable,
    maps: PlaceMaps<'_>,
    borrow: BorrowSpec<'_>,
    mut vec_internal_mutated: Option<&mut BTreeSet<VecRootKey>>,
) -> Option<PlaceInfo> {
    let PlaceMaps {
        val_place,
        slice_vec_root,
    } = maps;
    let BorrowSpec {
        root,
        path,
        mutable,
    } = borrow;
    let (mut cur_key, mut cur_ty, start_idx) = match root {
        Root::Cell(c) => (VecRootKey::cell(c), func.cells[c].ty, 0usize),
        Root::Value(v) => {
            let v_ty = func.values[v].ty;
            match val_place.get(&v).copied() {
                Some(PlaceInfo::Place { key, by_ref: true }) => {
                    if !matches!(path.first(), Some(Proj::Deref)) {
                        return None;
                    }
                    let pt = safe_place_pointee(table, v_ty)?;
                    (key, pt, 1usize)
                }
                Some(PlaceInfo::Place { key, by_ref: false }) => (key, v_ty, 0usize),
                Some(PlaceInfo::ElemPtr { vec_key }) => {
                    if !matches!(path.first(), Some(Proj::Deref)) {
                        return None;
                    }
                    let mut ty = safe_place_pointee(table, v_ty)?;
                    for step in &path[1..] {
                        if table.crosses_transparent_union(ty) {
                            return None;
                        }
                        match step {
                            Proj::Deref | Proj::Subslice { .. } => return None,
                            Proj::Field { ty: fty, .. } => ty = *fty,
                            Proj::Downcast { .. } => {}
                            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                                ty = match peeled_desc(table, ty).map(|d| &d.kind) {
                                    Some(
                                        TypeKind::Slice(e) | TypeKind::Array { element: e, .. },
                                    ) => *e,
                                    _ => return None,
                                };
                            }
                        }
                    }
                    return Some(PlaceInfo::ElemPtr { vec_key });
                }
                None => {
                    // Indexing a safe slice/array reference (`&[mut] [T]` / `&[mut] [T; N]`).
                    if !matches!(path.first(), Some(Proj::Deref)) {
                        return None;
                    }
                    let mut ty = is_safe_ref_ty(table, v_ty)?;
                    if !matches!(
                        path.get(1),
                        Some(Proj::Index(_) | Proj::ConstantIndex { .. })
                    ) {
                        return None;
                    }
                    let slice_ok = is_slice_pointer(table, v_ty)
                        || array_pointer_length(table, v_ty).is_some();
                    if !slice_ok {
                        return None;
                    }
                    ty = match peeled_desc(table, ty).map(|d| &d.kind) {
                        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                        _ => return None,
                    };
                    for step in &path[2..] {
                        if table.crosses_transparent_union(ty) {
                            return None;
                        }
                        match step {
                            Proj::Deref | Proj::Subslice { .. } => return None,
                            Proj::Field { ty: fty, .. } => ty = *fty,
                            Proj::Downcast { .. } => {}
                            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                                ty = match peeled_desc(table, ty).map(|d| &d.kind) {
                                    Some(
                                        TypeKind::Slice(e) | TypeKind::Array { element: e, .. },
                                    ) => *e,
                                    _ => return None,
                                };
                            }
                        }
                    }
                    return Some(PlaceInfo::ElemPtr {
                        vec_key: slice_vec_root.get(&v).copied(),
                    });
                }
            }
        }
    };

    for (offset, step) in path[start_idx..].iter().enumerate() {
        if table.crosses_transparent_union(cur_ty) {
            return None;
        }
        match step {
            Proj::Deref => {
                let pt = is_safe_ref_ty(table, cur_ty)?;
                cur_key = cur_key.push_step(PlaceStep::Deref)?;
                cur_ty = pt;
            }
            Proj::Field { field, ty } => {
                if !is_non_union_struct_or_tuple(table, cur_ty) {
                    return None;
                }
                if mutable && is_global_vec_ty(table, cur_ty) {
                    if let Some(ref mut set) = vec_internal_mutated {
                        set.insert(cur_key);
                    }
                }
                cur_key = cur_key.push_step(PlaceStep::Field(*field))?;
                cur_ty = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let elem_ty = match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                    Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                    _ => return None,
                };
                let mut ty = elem_ty;
                for rem in &path[start_idx + offset + 1..] {
                    if table.crosses_transparent_union(ty) {
                        return None;
                    }
                    match rem {
                        Proj::Deref | Proj::Subslice { .. } => return None,
                        Proj::Field { ty: fty, .. } => ty = *fty,
                        Proj::Downcast { .. } => {}
                        Proj::Index(_) | Proj::ConstantIndex { .. } => {
                            ty = match peeled_desc(table, ty).map(|d| &d.kind) {
                                Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                                _ => return None,
                            };
                        }
                    }
                }
                return Some(PlaceInfo::ElemPtr {
                    vec_key: Some(cur_key),
                });
            }
            Proj::Downcast { .. } | Proj::Subslice { .. } => return None,
        }
    }
    Some(PlaceInfo::Place {
        key: cur_key,
        by_ref: true,
    })
}

/// Extracts the parent `Vec`'s [`VecRootKey`] when `BorrowView(root, path)` targets the `len` field
/// of a direct `Vec<T, Global>` at arbitrary safe struct field depth (e.g. `&a.graph.nodes.slots.len`).
fn resolve_vec_len_borrow_root(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    maps: PlaceMaps<'_>,
    root: Root,
    path: &[Proj],
) -> Option<VecRootKey> {
    let Some((
        Proj::Field {
            field: len_field, ..
        },
        prefix,
    )) = path.split_last()
    else {
        return None;
    };
    let parent_ty = match root {
        Root::Cell(c) => {
            let mut ty = func.cells[c].ty;
            for step in prefix {
                match step {
                    Proj::Deref => ty = is_safe_ref_ty(table, ty)?,
                    Proj::Field { ty: fty, .. } => ty = *fty,
                    _ => return None,
                }
            }
            ty
        }
        Root::Value(v) => {
            let mut ty = func.values[v].ty;
            for step in prefix {
                match step {
                    Proj::Deref => ty = is_safe_ref_ty(table, ty)?,
                    Proj::Field { ty: fty, .. } => ty = *fty,
                    _ => return None,
                }
            }
            ty
        }
    };
    if !is_direct_global_vec_ty(table, parent_ty)
        || !is_vec_len_field(table, interns, parent_ty, *len_field)
    {
        return None;
    }
    match resolve_borrow_place_info(
        func,
        table,
        maps,
        BorrowSpec {
            root,
            path: prefix,
            mutable: false,
        },
        None,
    )? {
        PlaceInfo::Place { key, .. } => Some(key),
        PlaceInfo::ElemPtr { .. } => None,
    }
}

impl VecLenTracker {
    /// Pre-scans local `Vec` cells, multi-level `VecRootKey` / `PlaceInfo` provenance, mutation
    /// sets, and `ParamSliceEqLen` equivalences before the RPO numbering pass.
    fn scan_vec_roots(doms: &Dominators, ctx: RangeInputs<'_>) -> Self {
        let func = ctx.func;
        let table = ctx.table;
        let (cell_borrows, cell_len_mutated) = Self::scan_vec_cells(doms, ctx);
        let (val_place, val_vec_root, vec_internal_mutated) =
            Self::scan_vec_places_and_roots(doms, func, table, &cell_borrows);
        let mut root_tys_opt: BTreeMap<VecRootKey, Option<TypeId>> = BTreeMap::new();
        for (&v, &rk) in &val_vec_root {
            let vty = func.values[v].ty;
            let cand = table.pointee(vty).unwrap_or(vty);
            if is_global_vec_ty(table, cand) {
                let peeled = table.peeled(cand);
                root_tys_opt
                    .entry(rk)
                    .and_modify(|prev| {
                        if *prev != Some(peeled) {
                            *prev = None;
                        }
                    })
                    .or_insert(Some(peeled));
            }
        }
        let vec_root_ty: BTreeMap<VecRootKey, TypeId> = root_tys_opt
            .into_iter()
            .filter_map(|(rk, opt)| opt.map(|t| (rk, t)))
            .collect();
        let root_len_mutated = Self::collect_mutated_vec_roots(
            ctx,
            &cell_len_mutated,
            &val_place,
            &val_vec_root,
            &vec_root_ty,
            &vec_internal_mutated,
        );
        let dom_push_blocks = Self::collect_monotone_push_blocks(
            doms,
            ctx,
            &val_place,
            &val_vec_root,
            &vec_internal_mutated,
        );

        // Map `ParamSliceEqLen` equivalence: canon slice param `pb` -> canon slice param `pa`.
        let mut param_eq_slice_len: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        if let Some(af) = ctx.arena_facts {
            if let Some(eqs) = af.param_slice_eq_len.get(&func.item) {
                for eq in eqs {
                    if let (Some(&va), Some(&vb)) =
                        (func.params().get(eq.param_a), func.params().get(eq.param_b))
                    {
                        param_eq_slice_len.insert(vb, va);
                    }
                }
            }
        }

        Self {
            vec_len: BTreeMap::new(),
            cell_len: BTreeMap::new(),
            cell_borrows,
            cell_len_mutated,
            val_place,
            val_vec_root,
            vec_root_ty,
            vec_internal_mutated,
            root_len_mutated,
            unmutated_root_len: BTreeMap::new(),
            block_root_len: BTreeMap::new(),
            block_nonempty_roots: BTreeSet::new(),
            dom_push_blocks,
            nonempty_slices: BTreeSet::new(),
            param_eq_slice_len,
        }
    }

    /// Pre-scans local `Vec` cells to identify whole-cell borrows and length-mutated cells.
    fn scan_vec_cells(
        doms: &Dominators,
        ctx: RangeInputs<'_>,
    ) -> (BTreeMap<ValueId, CellId>, BTreeSet<CellId>) {
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;

        let mut cell_borrows: BTreeMap<ValueId, CellId> = BTreeMap::new();
        let mut cell_store_val: BTreeMap<CellId, Option<ValueId>> = BTreeMap::new();
        let mut cell_len_mutated: BTreeSet<CellId> = BTreeSet::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        ..
                    } if is_global_vec_ty(table, func.cells[*c].ty) => {
                        if path.is_empty() {
                            if let Some(res) = op.result {
                                cell_borrows.insert(res, *c);
                            }
                        } else if !interns.is_some_and(|i| {
                            matches!(path.as_slice(), [Proj::Field { field, .. }] if is_vec_len_field(table, i, func.cells[*c].ty, *field))
                        }) {
                            cell_len_mutated.insert(*c);
                        }
                    }
                    OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } if is_global_vec_ty(table, func.cells[*c].ty) => {
                        cell_len_mutated.insert(*c);
                    }
                    OpKind::CellStore { cell, v }
                        if is_global_vec_ty(table, func.cells[*cell].ty) =>
                    {
                        cell_store_val
                            .entry(*cell)
                            .and_modify(|slot| {
                                *slot = None;
                                cell_len_mutated.insert(*cell);
                            })
                            .or_insert(Some(*v));
                    }
                    _ => {}
                }
            }
        }
        if cell_borrows.is_empty() {
            return (cell_borrows, cell_len_mutated);
        }
        // Propagate `cell_borrows` through `Copy`/`Move`/whole-ref reborrows so copying `&v` or
        // `&mut v` doesn't falsely taint `v` as length-mutated.
        for &b in &doms.rpo {
            for op in func.blocks[b].all_ops() {
                let Some(res) = op.result else { continue };
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => {
                        if let Some(&cid) = cell_borrows.get(s) {
                            cell_borrows.insert(res, cid);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(s),
                        path,
                        ..
                    } if matches!(path.as_slice(), [] | [Proj::Deref]) => {
                        if let Some(&cid) = cell_borrows.get(s) {
                            cell_borrows.insert(res, cid);
                        }
                    }
                    _ => {}
                }
            }
        }
        // Any call/op on a borrow of a `Vec` cell other than length-preserving ops or immutable
        // `&Vec<T>` calls marks it length-mutated.
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Call { semantic, args, .. } => {
                        for &a in args {
                            if let Some(&cid) = cell_borrows.get(&a) {
                                if !is_vec_len_preserving_call(semantic)
                                    && !is_immut_ref_ty(table, func.values[a].ty)
                                {
                                    cell_len_mutated.insert(cid);
                                }
                            }
                        }
                    }
                    OpKind::NativeVec(nv) => {
                        if !is_vec_len_preserving_native_vec(&nv.action) {
                            nv.action.for_each_use(|a| {
                                if let Some(&cid) = cell_borrows.get(&a) {
                                    if !is_immut_ref_ty(table, func.values[a].ty) {
                                        cell_len_mutated.insert(cid);
                                    }
                                }
                            });
                        }
                    }
                    OpKind::SoaVec(soa) => {
                        if !is_vec_len_preserving_soa_vec(&soa.action) {
                            soa.action.for_each_use(|a| {
                                if let Some(&cid) = cell_borrows.get(&a) {
                                    if !is_immut_ref_ty(table, func.values[a].ty) {
                                        cell_len_mutated.insert(cid);
                                    }
                                }
                            });
                        }
                    }
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Drop {
                        root: Root::Value(v),
                        path,
                        ..
                    } if path.is_empty() && is_direct_global_vec_ty(table, func.values[*v].ty) => {}
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        mutable,
                    } if matches!(path.as_slice(), [] | [Proj::Deref])
                        || (!mutable
                            && interns.is_some_and(|i| {
                                let bty = table
                                    .pointee(func.values[*v].ty)
                                    .unwrap_or(func.values[*v].ty);
                                matches!(
                                    path.as_slice(),
                                    [Proj::Field { field, .. }]
                                        | [Proj::Deref, Proj::Field { field, .. }]
                                        if is_vec_len_field(table, i, bty, *field)
                                )
                            })) => {}
                    _ => {
                        op.kind.for_each_use(|u| {
                            if let Some(&cid) = cell_borrows.get(&u) {
                                cell_len_mutated.insert(cid);
                            }
                        });
                    }
                }
            }
        }
        (cell_borrows, cell_len_mutated)
    }

    /// Maps each tracked SSA value to its abstract [`PlaceInfo`] and maps every `Vec` / `&[mut] Vec`
    /// value to its canonical multi-level [`VecRootKey`] (up to depth 4 across struct/tuple fields,
    /// handling both flat and chained `BorrowView` paths).
    fn scan_vec_places_and_roots(
        doms: &Dominators,
        func: &Func,
        table: &TypeTable,
        cell_borrows: &BTreeMap<ValueId, CellId>,
    ) -> (
        BTreeMap<ValueId, PlaceInfo>,
        BTreeMap<ValueId, VecRootKey>,
        BTreeSet<VecRootKey>,
    ) {
        let mut val_place: BTreeMap<ValueId, PlaceInfo> = BTreeMap::new();
        let mut val_vec_root: BTreeMap<ValueId, VecRootKey> = BTreeMap::new();
        let mut slice_vec_root: BTreeMap<ValueId, VecRootKey> = BTreeMap::new();
        let mut vec_internal_mutated: BTreeSet<VecRootKey> = BTreeSet::new();

        for (pi, &pv) in func.params().iter().enumerate() {
            let pty = func.values[pv].ty;
            if let Some(pt) = is_safe_ref_ty(table, pty) {
                if let Some(key) = VecRootKey::param(pi).push_step(PlaceStep::Deref) {
                    val_place.insert(pv, PlaceInfo::Place { key, by_ref: true });
                    if is_global_vec_ty(table, pt) {
                        val_vec_root.insert(pv, key);
                    }
                }
            } else if !table.crosses_transparent_union(pty) {
                let key = VecRootKey::param(pi);
                val_place.insert(pv, PlaceInfo::Place { key, by_ref: false });
                if is_global_vec_ty(table, pty) {
                    val_vec_root.insert(pv, key);
                }
            }
        }
        for (&bv, &cid) in cell_borrows {
            let key = VecRootKey::cell(cid);
            val_place.insert(bv, PlaceInfo::Place { key, by_ref: true });
            val_vec_root.insert(bv, key);
        }

        let has_non_entry_params =
            func.blocks.len() > 1 && func.blocks.iter().skip(1).any(|b| !b.params.is_empty());
        let incoming: Option<IndexVec<RBlockId, Vec<&[ValueId]>>> =
            has_non_entry_params.then(|| {
                let mut inc: IndexVec<RBlockId, Vec<&[ValueId]>> =
                    IndexVec::from_elem(Vec::new(), func.blocks.len());
                for block in &func.blocks {
                    for (target, args) in block.term.edges() {
                        if !func.blocks[target].params.is_empty() {
                            inc[target].push(args);
                        }
                    }
                }
                inc
            });

        let passes = if has_non_entry_params { 3 } else { 1 };
        for pass in 0..passes {
            let mut changed = false;
            for &b in &doms.rpo {
                if b.0 != 0 {
                    if let Some(ref inc) = incoming {
                        changed |= Self::propagate_block_param_places(
                            func,
                            table,
                            b,
                            &inc[b],
                            pass + 1 == passes,
                            &mut val_place,
                            &mut val_vec_root,
                            &mut slice_vec_root,
                        );
                    }
                }
                for op in func.blocks[b].all_ops() {
                    changed |= Self::transfer_place_op(
                        func,
                        table,
                        op,
                        &mut val_place,
                        &mut val_vec_root,
                        &mut slice_vec_root,
                        &mut vec_internal_mutated,
                    );
                }
            }
            if !changed {
                break;
            }
        }
        (val_place, val_vec_root, vec_internal_mutated)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper bundling place-scan accumulator maps"
    )]
    fn propagate_block_param_places(
        func: &Func,
        table: &TypeTable,
        block: RBlockId,
        edges: &[&[ValueId]],
        final_pass: bool,
        val_place: &mut BTreeMap<ValueId, PlaceInfo>,
        val_vec_root: &mut BTreeMap<ValueId, VecRootKey>,
        slice_vec_root: &mut BTreeMap<ValueId, VecRootKey>,
    ) -> bool {
        let mut changed = false;
        for (pos, &param) in func.blocks[block].params.iter().enumerate() {
            if !edges.is_empty() {
                let mut common_place: Option<PlaceInfo> = None;
                let mut place_ok = true;
                for args in edges {
                    let Some(&arg) = args.get(pos) else {
                        place_ok = false;
                        break;
                    };
                    if arg == param {
                        continue;
                    }
                    let Some(&pi) = val_place.get(&arg) else {
                        place_ok = false;
                        break;
                    };
                    match common_place {
                        None => common_place = Some(pi),
                        Some(prev) if prev == pi => {}
                        Some(_) => {
                            place_ok = false;
                            break;
                        }
                    }
                }
                if place_ok {
                    if let Some(pi) = common_place {
                        if val_place.insert(param, pi) != Some(pi) {
                            changed = true;
                        }
                        if let PlaceInfo::Place { key, .. } = pi {
                            if is_vec_or_safe_vec_ref(table, func.values[param].ty)
                                && val_vec_root.insert(param, key) != Some(key)
                            {
                                changed = true;
                            }
                        }
                    }
                }
                let mut common_slice: Option<VecRootKey> = None;
                let mut slice_ok = true;
                for args in edges {
                    let Some(&arg) = args.get(pos) else {
                        slice_ok = false;
                        break;
                    };
                    if arg == param {
                        continue;
                    }
                    let Some(&srk) = slice_vec_root.get(&arg) else {
                        slice_ok = false;
                        break;
                    };
                    match common_slice {
                        None => common_slice = Some(srk),
                        Some(prev) if prev == srk => {}
                        Some(_) => {
                            slice_ok = false;
                            break;
                        }
                    }
                }
                if slice_ok {
                    if let Some(srk) = common_slice {
                        if slice_vec_root.insert(param, srk) != Some(srk) {
                            changed = true;
                        }
                    }
                }
            }
            if final_pass
                && !val_vec_root.contains_key(&param)
                && is_vec_or_safe_vec_ref(table, func.values[param].ty)
            {
                let key = VecRootKey::value(param);
                let by_ref = is_safe_ref_ty(table, func.values[param].ty).is_some();
                val_place
                    .entry(param)
                    .or_insert(PlaceInfo::Place { key, by_ref });
                val_vec_root.insert(param, key);
            }
        }
        changed
    }

    fn seed_vec_or_ref_place(
        table: &TypeTable,
        res: ValueId,
        res_ty: TypeId,
        val_place: &mut BTreeMap<ValueId, PlaceInfo>,
        val_vec_root: &mut BTreeMap<ValueId, VecRootKey>,
    ) -> bool {
        if !is_vec_or_safe_vec_ref(table, res_ty) {
            return false;
        }
        let by_ref = is_safe_ref_ty(table, res_ty).is_some();
        let key = if by_ref {
            VecRootKey::value(res)
                .push_step(PlaceStep::Deref)
                .unwrap_or_else(|| VecRootKey::value(res))
        } else {
            VecRootKey::value(res)
        };
        let pi = PlaceInfo::Place { key, by_ref };
        let mut changed = val_place.insert(res, pi) != Some(pi);
        if val_vec_root.insert(res, key) != Some(key) {
            changed = true;
        }
        changed
    }

    fn seed_fallback_vec_root(
        table: &TypeTable,
        res: ValueId,
        res_ty: TypeId,
        val_place: &mut BTreeMap<ValueId, PlaceInfo>,
        val_vec_root: &mut BTreeMap<ValueId, VecRootKey>,
    ) -> bool {
        if !is_vec_or_safe_vec_ref(table, res_ty) || val_vec_root.contains_key(&res) {
            return false;
        }
        let by_ref = is_safe_ref_ty(table, res_ty).is_some();
        let key = if by_ref {
            VecRootKey::value(res)
                .push_step(PlaceStep::Deref)
                .unwrap_or_else(|| VecRootKey::value(res))
        } else {
            VecRootKey::value(res)
        };
        val_place.insert(res, PlaceInfo::Place { key, by_ref });
        val_vec_root.insert(res, key);
        true
    }

    fn transfer_place_op(
        func: &Func,
        table: &TypeTable,
        op: &mires_jir_ssa::repr::Op,
        val_place: &mut BTreeMap<ValueId, PlaceInfo>,
        val_vec_root: &mut BTreeMap<ValueId, VecRootKey>,
        slice_vec_root: &mut BTreeMap<ValueId, VecRootKey>,
        vec_internal_mutated: &mut BTreeSet<VecRootKey>,
    ) -> bool {
        let Some(res) = op.result else {
            return false;
        };
        let mut changed = false;
        let res_ty = func.values[res].ty;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => {
                if let Some(&pi) = val_place.get(s) {
                    if val_place.insert(res, pi) != Some(pi) {
                        changed = true;
                    }
                }
                if let Some(&rk) = val_vec_root.get(s) {
                    if val_vec_root.insert(res, rk) != Some(rk) {
                        changed = true;
                    }
                }
                if let Some(&srk) = slice_vec_root.get(s) {
                    if slice_vec_root.insert(res, srk) != Some(srk) {
                        changed = true;
                    }
                }
            }
            OpKind::CellLoad(c) => {
                let cty = func.cells[*c].ty;
                if is_global_vec_ty(table, cty) {
                    let key = VecRootKey::cell(*c);
                    val_place.insert(res, PlaceInfo::Place { key, by_ref: false });
                    val_vec_root.insert(res, key);
                } else if is_safe_ref_ty(table, cty).is_some() {
                    if let Some(key) = VecRootKey::cell(*c).push_step(PlaceStep::Deref) {
                        let pi = PlaceInfo::Place { key, by_ref: true };
                        if val_place.insert(res, pi) != Some(pi) {
                            changed = true;
                        }
                        if is_vec_or_safe_vec_ref(table, res_ty) {
                            val_vec_root.insert(res, key);
                        }
                    }
                }
            }
            OpKind::NativeVec(nv) => match nv.action {
                mires_jir_ssa::repr::NativeVecAction::AsSlice { vec }
                | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { vec } => {
                    if let Some(&rk) = val_vec_root.get(&vec) {
                        if slice_vec_root.insert(res, rk) != Some(rk) {
                            changed = true;
                        }
                    }
                }
                _ => {
                    if Self::seed_vec_or_ref_place(table, res, res_ty, val_place, val_vec_root) {
                        changed = true;
                    }
                }
            },
            OpKind::SoaVec(soa) => match soa.action {
                mires_jir_ssa::repr::SoaVecAction::AsSlice { vec }
                | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { vec } => {
                    if let Some(&rk) = val_vec_root.get(&vec) {
                        if slice_vec_root.insert(res, rk) != Some(rk) {
                            changed = true;
                        }
                    }
                }
                mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { slice, .. }
                    if is_safe_ref_ty(table, func.values[slice].ty).is_some() =>
                {
                    let ep = PlaceInfo::ElemPtr {
                        vec_key: slice_vec_root.get(&slice).copied(),
                    };
                    if val_place.insert(res, ep) != Some(ep) {
                        changed = true;
                    }
                }
                _ => {
                    if Self::seed_vec_or_ref_place(table, res, res_ty, val_place, val_vec_root) {
                        changed = true;
                    }
                }
            },
            OpKind::Call { semantic, args, .. } => match semantic {
                CallSemantic::Standard(
                    StandardOperation::VecAsSlice
                    | StandardOperation::NativeVecAsSlice
                    | StandardOperation::VecAsMutSlice
                    | StandardOperation::NativeVecAsMutSlice,
                ) if !args.is_empty() => {
                    if let Some(&rk) = val_vec_root.get(&args[0]) {
                        if slice_vec_root.insert(res, rk) != Some(rk) {
                            changed = true;
                        }
                    }
                }
                CallSemantic::Standard(
                    StandardOperation::VecIndex | StandardOperation::VecIndexMut,
                ) if !args.is_empty() => {
                    let ep = PlaceInfo::ElemPtr {
                        vec_key: val_vec_root.get(&args[0]).copied(),
                    };
                    if val_place.insert(res, ep) != Some(ep) {
                        changed = true;
                    }
                }
                _ => {
                    if Self::seed_vec_or_ref_place(table, res, res_ty, val_place, val_vec_root) {
                        changed = true;
                    }
                }
            },
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                if let Some(PlaceInfo::Place { key, by_ref: false }) = val_place.get(base).copied()
                {
                    if is_non_union_struct_or_tuple(table, func.values[*base].ty) {
                        if let Some(fk) = key.push_step(PlaceStep::Field(*field)) {
                            let pi = if is_safe_ref_ty(table, res_ty).is_some() {
                                fk.push_step(PlaceStep::Deref).map(|dk| PlaceInfo::Place {
                                    key: dk,
                                    by_ref: true,
                                })
                            } else {
                                Some(PlaceInfo::Place {
                                    key: fk,
                                    by_ref: false,
                                })
                            };
                            if let Some(pi) = pi {
                                if val_place.insert(res, pi) != Some(pi) {
                                    changed = true;
                                }
                                if let PlaceInfo::Place { key: rk, .. } = pi {
                                    if is_vec_or_safe_vec_ref(table, res_ty) {
                                        val_vec_root.insert(res, rk);
                                    }
                                }
                            }
                        }
                    }
                } else if Self::seed_fallback_vec_root(table, res, res_ty, val_place, val_vec_root)
                {
                    changed = true;
                }
            }
            OpKind::Field {
                variant: Some(_), ..
            } => {
                if Self::seed_fallback_vec_root(table, res, res_ty, val_place, val_vec_root) {
                    changed = true;
                }
            }
            OpKind::Deref(ptr) => {
                if let Some(PlaceInfo::Place { key, by_ref: true }) = val_place.get(ptr).copied() {
                    if is_safe_ref_ty(table, res_ty).is_some() {
                        if let Some(dk) = key.push_step(PlaceStep::Deref) {
                            let pi = PlaceInfo::Place {
                                key: dk,
                                by_ref: true,
                            };
                            if val_place.insert(res, pi) != Some(pi) {
                                changed = true;
                            }
                            if is_vec_or_safe_vec_ref(table, res_ty) {
                                val_vec_root.insert(res, dk);
                            }
                        }
                    } else if is_global_vec_ty(table, res_ty) {
                        let pi = PlaceInfo::Place { key, by_ref: false };
                        if val_place.insert(res, pi) != Some(pi) {
                            changed = true;
                        }
                        val_vec_root.insert(res, key);
                    }
                } else if Self::seed_fallback_vec_root(table, res, res_ty, val_place, val_vec_root)
                {
                    changed = true;
                }
            }
            OpKind::Cast {
                kind:
                    CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Subtype
                    | CastKind::Transmute,
                v,
                from,
                to,
            } if same_slice_or_str_pointer(table, *to, *from) => {
                if let Some(&srk) = slice_vec_root.get(v) {
                    if slice_vec_root.insert(res, srk) != Some(srk) {
                        changed = true;
                    }
                }
            }
            OpKind::BorrowView {
                root,
                path,
                mutable,
            } => {
                if let (Root::Value(v), [Proj::Deref]) = (root, path.as_slice()) {
                    if is_slice_pointer(table, res_ty) {
                        if let Some(&srk) = slice_vec_root.get(v) {
                            if slice_vec_root.insert(res, srk) != Some(srk) {
                                changed = true;
                            }
                        }
                    }
                }
                if let Some(pi) = resolve_borrow_place_info(
                    func,
                    table,
                    PlaceMaps {
                        val_place,
                        slice_vec_root,
                    },
                    BorrowSpec {
                        root: *root,
                        path,
                        mutable: *mutable,
                    },
                    Some(vec_internal_mutated),
                ) {
                    if val_place.insert(res, pi) != Some(pi) {
                        changed = true;
                    }
                    if let PlaceInfo::Place { key, .. } = pi {
                        if is_vec_or_safe_vec_ref(table, res_ty)
                            && val_vec_root.insert(res, key) != Some(key)
                        {
                            changed = true;
                        }
                    }
                } else if Self::seed_fallback_vec_root(table, res, res_ty, val_place, val_vec_root)
                {
                    changed = true;
                }
            }
            _ => {}
        }
        changed
    }

    /// Collects every `VecRootKey` whose length may be mutated anywhere in `func`.
    fn collect_mutated_vec_roots(
        ctx: RangeInputs<'_>,
        cell_len_mutated: &BTreeSet<CellId>,
        val_place: &BTreeMap<ValueId, PlaceInfo>,
        val_vec_root: &BTreeMap<ValueId, VecRootKey>,
        vec_root_ty: &BTreeMap<VecRootKey, TypeId>,
        vec_internal_mutated: &BTreeSet<VecRootKey>,
    ) -> BTreeSet<VecRootKey> {
        let func = ctx.func;
        let table = ctx.table;
        let mut root_len_mutated: BTreeSet<VecRootKey> = cell_len_mutated
            .iter()
            .copied()
            .map(VecRootKey::cell)
            .collect();
        root_len_mutated.extend(vec_internal_mutated.iter().copied());
        if val_vec_root.is_empty() {
            return root_len_mutated;
        }
        let all_vec_roots: Vec<VecRootKey> = {
            let set: BTreeSet<VecRootKey> = val_vec_root.values().copied().collect();
            set.into_iter().collect()
        };
        let mut edge_transfers: Vec<(VecRootKey, VecRootKey)> = Vec::new();
        let mut cell_transfers: Vec<(VecRootKey, CellId)> = Vec::new();
        let scan_ctx = MutatedScanCtx {
            ctx,
            val_place,
            val_vec_root,
            vec_root_ty,
            vec_internal_mutated,
            all_vec_roots: &all_vec_roots,
        };
        for block in &func.blocks {
            for op in block.all_ops() {
                Self::taint_mutated_op(scan_ctx, op, &mut root_len_mutated, &mut cell_transfers);
            }
            for (target, args) in block.term.edges() {
                for (&arg, &param) in args.iter().zip(&func.blocks[target].params) {
                    if let Some(&arg_rk) = val_vec_root.get(&arg) {
                        if !is_immut_ref_ty(table, func.values[arg].ty) {
                            if let Some(&param_rk) = val_vec_root.get(&param) {
                                edge_transfers.push((arg_rk, param_rk));
                            } else {
                                root_len_mutated.insert(arg_rk);
                            }
                        }
                    }
                }
            }
        }
        Self::propagate_root_taints(&mut root_len_mutated, &edge_transfers, &cell_transfers);
        root_len_mutated
    }

    fn propagate_root_taints(
        tainted: &mut BTreeSet<VecRootKey>,
        edge_transfers: &[(VecRootKey, VecRootKey)],
        cell_transfers: &[(VecRootKey, CellId)],
    ) {
        loop {
            let mut changed = false;
            for &(from_rk, to_rk) in edge_transfers {
                if tainted.contains(&to_rk) && tainted.insert(from_rk) {
                    changed = true;
                }
                if tainted.contains(&from_rk) && tainted.insert(to_rk) {
                    changed = true;
                }
            }
            for &(val_rk, cell) in cell_transfers {
                let cell_rk = VecRootKey::cell(cell);
                if tainted.contains(&cell_rk) && tainted.insert(val_rk) {
                    changed = true;
                }
                if tainted.contains(&val_rk) && tainted.insert(cell_rk) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn taint_mutated_call(
        scan: MutatedScanCtx<'_>,
        op: &mires_jir_ssa::repr::Op,
        callee: &RCallee,
        semantic: &CallSemantic,
        args: &[ValueId],
        root_len_mutated: &mut BTreeSet<VecRootKey>,
    ) {
        let MutatedScanCtx {
            ctx,
            val_place,
            val_vec_root,
            vec_root_ty,
            all_vec_roots,
            ..
        } = scan;
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let effects = ctx.effects;
        let is_read_only_callee = |link_name| {
            interns
                .zip(effects)
                .and_then(|(i, e)| e.callee(i, link_name))
                .is_some_and(|summary| summary.purity <= EffectsPurity::Read)
        };
        let read_only = is_vec_len_preserving_call(semantic)
            || interns.is_some_and(|i| {
                classify_pure_js_string_op(func, table, i, semantic, args, op.result).is_some()
            })
            || (matches!(semantic, CallSemantic::Ordinary)
                && match callee {
                    RCallee::Nop => true,
                    RCallee::Direct { link_name, .. } => is_read_only_callee(*link_name),
                    _ => false,
                });
        if read_only {
            return;
        }
        let fe_eff = ctx
            .field_effects
            .map(|fe| fe.op_effect_summary(func, table, interns, op));
        let fe_exempts = |rk: VecRootKey| -> bool {
            let Some(ref eff) = fe_eff else {
                return false;
            };
            if eff.may_call_external {
                return false;
            }
            let root_stable = !rk.has_inner_deref()
                || (matches!(rk.base, PlaceBase::Value(_)) && rk.steps() == [PlaceStep::Deref]);
            root_stable
                && vec_root_ty
                    .get(&rk)
                    .is_some_and(|&vty| eff.vec_resize.is_disjoint_from(vty))
        };
        let taint_overlapping = |mutated: &mut BTreeSet<VecRootKey>, write_key: VecRootKey| {
            for &rk in all_vec_roots {
                if write_key.could_overlap(&rk) && !fe_exempts(rk) {
                    mutated.insert(rk);
                }
            }
        };
        let taint_all = |mutated: &mut BTreeSet<VecRootKey>| {
            for &rk in all_vec_roots {
                if !fe_exempts(rk) {
                    mutated.insert(rk);
                }
            }
        };
        if is_vec_push_call(semantic) || is_vec_non_dropping_len_mut_call(semantic) {
            if let Some(&rk) = args.first().and_then(|a| val_vec_root.get(a)) {
                taint_overlapping(root_len_mutated, rk);
            } else {
                taint_all(root_len_mutated);
            }
            return;
        }
        for &a in args {
            let aty = func.values[a].ty;
            if is_immut_freeze_ref_ty(table, interns, aty) {
                continue;
            }
            if let Some(&rk) = val_vec_root.get(&a) {
                taint_overlapping(root_len_mutated, rk);
                continue;
            }
            match val_place.get(&a).copied() {
                Some(PlaceInfo::Place { key, .. }) => {
                    if matches!(
                        peeled_desc(table, aty).map(|d| &d.kind),
                        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                    ) || type_may_contain_vec(table, aty, true)
                    {
                        taint_overlapping(root_len_mutated, key);
                    }
                }
                Some(PlaceInfo::ElemPtr { .. }) => {
                    if table.pointee(aty).is_none_or(|pt| {
                        contains_interior_mutability(table, interns, pt)
                            || type_may_contain_vec(table, pt, true)
                    }) {
                        taint_all(root_len_mutated);
                    }
                }
                None => {
                    if matches!(
                        peeled_desc(table, aty).map(|d| &d.kind),
                        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                    ) || type_may_contain_vec(table, aty, true)
                    {
                        taint_all(root_len_mutated);
                    }
                }
            }
        }
    }

    fn taint_mutated_direct_drop(
        scan: MutatedScanCtx<'_>,
        op: &mires_jir_ssa::repr::Op,
        root: Root,
        root_len_mutated: &mut BTreeSet<VecRootKey>,
    ) {
        let MutatedScanCtx {
            ctx,
            val_place,
            vec_root_ty,
            all_vec_roots,
            ..
        } = scan;
        let fe_eff = ctx
            .field_effects
            .map(|fe| fe.op_effect_summary(ctx.func, ctx.table, ctx.interns, op));
        let fe_exempts = |rk: VecRootKey| -> bool {
            if matches!(root, Root::Cell(c) if VecRootKey::cell(c).is_prefix_of(&rk)) {
                return false;
            }
            let Some(ref eff) = fe_eff else {
                return false;
            };
            if eff.may_call_external {
                return false;
            }
            let root_stable = !rk.has_inner_deref()
                || (matches!(rk.base, PlaceBase::Value(_)) && rk.steps() == [PlaceStep::Deref]);
            root_stable
                && vec_root_ty
                    .get(&rk)
                    .is_some_and(|&vty| eff.vec_resize.is_disjoint_from(vty))
        };
        let overlap_key = match root {
            Root::Cell(c) => Some(VecRootKey::cell(c)),
            Root::Value(v) => match val_place.get(&v).copied() {
                Some(PlaceInfo::Place { key, .. }) => Some(key),
                _ => None,
            },
        };
        for &rk in all_vec_roots {
            if overlap_key.is_none_or(|wk| wk.could_overlap(&rk)) && !fe_exempts(rk) {
                root_len_mutated.insert(rk);
            }
        }
    }

    fn taint_mutated_soa_vec(
        scan: MutatedScanCtx<'_>,
        op: &mires_jir_ssa::repr::Op,
        soa: &mires_jir_ssa::repr::SoaVecOp,
        root_len_mutated: &mut BTreeSet<VecRootKey>,
    ) {
        if is_vec_len_preserving_soa_vec(&soa.action) || !soa.effects().may_mutate_memory() {
            return;
        }
        if is_soa_vec_push(&soa.action) || is_soa_vec_non_dropping_len_mut(&soa.action) {
            if let Some(&rk) = soa
                .action
                .vec_recv()
                .and_then(|a| scan.val_vec_root.get(&a))
            {
                for &cand in scan.all_vec_roots {
                    if rk.could_overlap(&cand) {
                        root_len_mutated.insert(cand);
                    }
                }
            } else {
                for &cand in scan.all_vec_roots {
                    root_len_mutated.insert(cand);
                }
            }
        } else if let Some(std_op) = soa.action.std_op() {
            let mut buf = [ValueId(0); 3];
            let args = soa.action.args_buf(&mut buf);
            let semantic = CallSemantic::Standard(std_op);
            Self::taint_mutated_call(scan, op, &RCallee::Nop, &semantic, args, root_len_mutated);
        } else {
            for &cand in scan.all_vec_roots {
                root_len_mutated.insert(cand);
            }
        }
    }

    fn taint_mutated_op(
        scan: MutatedScanCtx<'_>,
        op: &mires_jir_ssa::repr::Op,
        root_len_mutated: &mut BTreeSet<VecRootKey>,
        cell_transfers: &mut Vec<(VecRootKey, CellId)>,
    ) {
        let MutatedScanCtx {
            ctx,
            val_place,
            val_vec_root,
            vec_root_ty: _,
            vec_internal_mutated,
            all_vec_roots,
        } = scan;
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let effects = ctx.effects;
        let taint_overlapping = |mutated: &mut BTreeSet<VecRootKey>, write_key: VecRootKey| {
            for &rk in all_vec_roots {
                if write_key.could_overlap(&rk) {
                    mutated.insert(rk);
                }
            }
        };
        let taint_all = |mutated: &mut BTreeSet<VecRootKey>| {
            for &rk in all_vec_roots {
                mutated.insert(rk);
            }
        };
        let is_read_only_callee = |link_name| {
            interns
                .zip(effects)
                .and_then(|(i, e)| e.callee(i, link_name))
                .is_some_and(|summary| summary.purity <= EffectsPurity::Read)
        };
        match &op.kind {
            OpKind::Call {
                callee,
                semantic,
                args,
                ..
            } => Self::taint_mutated_call(scan, op, callee, semantic, args, root_len_mutated),
            OpKind::NativeVec(nv) => {
                if !is_vec_len_preserving_native_vec(&nv.action) && nv.effects().may_mutate_memory()
                {
                    let mut buf = [ValueId(0); 3];
                    let args = nv.action.args_buf(&mut buf);
                    let semantic = CallSemantic::Standard(nv.action.std_op());
                    Self::taint_mutated_call(
                        scan,
                        op,
                        &RCallee::Nop,
                        &semantic,
                        args,
                        root_len_mutated,
                    );
                }
            }
            OpKind::SoaVec(soa) => {
                Self::taint_mutated_soa_vec(scan, op, soa, root_len_mutated);
            }
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            OpKind::Drop {
                root: Root::Value(v),
                path,
                ..
            } if path.is_empty() && is_direct_global_vec_ty(table, func.values[*v].ty) => {}
            OpKind::Drop {
                glue: DropGlue::Direct(target),
                ..
            } if is_read_only_callee(target.link_name) => {}
            OpKind::Drop {
                root,
                glue: DropGlue::Direct(_),
                ..
            } => Self::taint_mutated_direct_drop(scan, op, *root, root_len_mutated),
            OpKind::Drop { root, .. } => match root {
                Root::Cell(c) => taint_overlapping(root_len_mutated, VecRootKey::cell(*c)),
                Root::Value(v) => match val_place.get(v).copied() {
                    Some(PlaceInfo::Place { key, .. }) => taint_overlapping(root_len_mutated, key),
                    _ => taint_all(root_len_mutated),
                },
            },
            OpKind::CellStore { cell, v } => {
                let ck = VecRootKey::cell(*cell);
                // Direct single-init `Vec` cells are tracked accurately by `cell_len_mutated`;
                // only conservatively taint deeper struct-field roots rooted at `cell`.
                for &rk in all_vec_roots {
                    if rk.as_cell().is_none() && ck.is_prefix_of(&rk) {
                        root_len_mutated.insert(rk);
                    }
                }
                if let Some(&rk) = val_vec_root.get(v) {
                    cell_transfers.push((rk, *cell));
                }
            }
            OpKind::Field { base, field, .. }
                if interns
                    .is_some_and(|i| is_vec_len_field(table, i, func.values[*base].ty, *field)) => {
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                mutable,
            } => {
                let tracked = op.result.is_some_and(|r| val_place.contains_key(&r));
                if !tracked {
                    let safe_len = !mutable
                        && interns.is_some_and(|i| {
                            let bty = table
                                .pointee(func.values[*v].ty)
                                .unwrap_or(func.values[*v].ty);
                            matches!(
                                path.as_slice(),
                                [Proj::Field { field, .. }]
                                    | [Proj::Deref, Proj::Field { field, .. }]
                                    if is_vec_len_field(table, i, bty, *field)
                            )
                        });
                    if !safe_len {
                        if let Some(&rk) = val_vec_root.get(v) {
                            taint_overlapping(root_len_mutated, rk);
                        } else if *mutable {
                            if let Some(PlaceInfo::Place { key, .. }) = val_place.get(v).copied() {
                                taint_overlapping(root_len_mutated, key);
                            }
                        }
                    }
                }
            }
            OpKind::BorrowView {
                root: Root::Cell(c),
                mutable: true,
                ..
            } => {
                if !op.result.is_some_and(|r| val_place.contains_key(&r)) {
                    taint_overlapping(root_len_mutated, VecRootKey::cell(*c));
                }
            }
            OpKind::SetField { base, field, .. } => {
                let base_ty = func.values[*base].ty;
                if is_global_vec_ty(table, base_ty) {
                    if let Some(&rk) = val_vec_root.get(base) {
                        taint_overlapping(root_len_mutated, rk);
                    } else {
                        taint_all(root_len_mutated);
                    }
                } else {
                    let fty = table.field(base_ty, None, FieldIdx(*field)).map(|f| f.ty);
                    if fty.is_none_or(|t| type_may_contain_vec(table, t, true)) {
                        match val_place.get(base).copied() {
                            Some(PlaceInfo::Place { key, .. }) => {
                                let wk = key.push_step(PlaceStep::Field(*field)).unwrap_or(key);
                                taint_overlapping(root_len_mutated, wk);
                            }
                            Some(PlaceInfo::ElemPtr { vec_key }) => {
                                for &rk in all_vec_roots {
                                    if !vec_key
                                        .is_some_and(|wk| wk == rk || wk.provably_disjoint(&rk))
                                    {
                                        root_len_mutated.insert(rk);
                                    }
                                }
                            }
                            None => taint_all(root_len_mutated),
                        }
                    }
                }
            }
            OpKind::StoreThrough { ptr, v } => {
                let place = val_place.get(ptr).copied();
                let pt = safe_store_pointee(
                    table,
                    func.values[*ptr].ty,
                    func.values[*v].ty,
                    place.is_some(),
                );
                match (pt, place) {
                    (Some(pointee_ty), Some(PlaceInfo::ElemPtr { vec_key })) => {
                        for &rk in all_vec_roots {
                            if vec_key.is_some_and(|wk| wk == rk || wk.provably_disjoint(&rk)) {
                                continue;
                            }
                            if type_may_contain_vec(table, pointee_ty, rk.has_inner_deref()) {
                                root_len_mutated.insert(rk);
                            }
                        }
                    }
                    (Some(pointee_ty), Some(PlaceInfo::Place { key: wk, .. })) => {
                        for &rk in all_vec_roots {
                            if wk.provably_disjoint(&rk) {
                                continue;
                            }
                            if wk.is_prefix_of(&rk)
                                || rk.is_prefix_of(&wk)
                                || type_may_contain_vec(table, pointee_ty, rk.has_inner_deref())
                                || vec_internal_mutated.contains(&rk)
                            {
                                root_len_mutated.insert(rk);
                            }
                        }
                    }
                    (Some(pointee_ty), None) => {
                        for &rk in all_vec_roots {
                            if type_may_contain_vec(table, pointee_ty, rk.has_inner_deref())
                                || vec_internal_mutated.contains(&rk)
                            {
                                root_len_mutated.insert(rk);
                            }
                        }
                    }
                    (None, _) => taint_all(root_len_mutated),
                }
            }
            OpKind::RawView { root, .. } => match root {
                Root::Cell(c) => taint_overlapping(root_len_mutated, VecRootKey::cell(*c)),
                Root::Value(v) => {
                    if let Some(PlaceInfo::Place { key, .. }) = val_place.get(v).copied() {
                        taint_overlapping(root_len_mutated, key);
                    } else if let Some(&rk) = val_vec_root.get(v) {
                        taint_overlapping(root_len_mutated, rk);
                    }
                }
            },
            _ => {
                op.kind.for_each_use(|u| {
                    if let Some(&rk) = val_vec_root.get(&u) {
                        if !is_immut_ref_ty(table, func.values[u].ty) {
                            root_len_mutated.insert(rk);
                        }
                    }
                });
            }
        }
    }

    /// Collects blocks that push to a monotone-push-only `Vec` root (one that never shrinks or is
    /// overwritten after its push), so any block strictly dominated by a push block knows `len >= 1`.
    #[expect(
        clippy::too_many_lines,
        reason = "scans plain and invoke ops including NativeVec to prove monotone-push Vec blocks"
    )]
    fn collect_monotone_push_blocks(
        doms: &Dominators,
        ctx: RangeInputs<'_>,
        val_place: &BTreeMap<ValueId, PlaceInfo>,
        val_vec_root: &BTreeMap<ValueId, VecRootKey>,
        vec_internal_mutated: &BTreeSet<VecRootKey>,
    ) -> BTreeMap<VecRootKey, Vec<RBlockId>> {
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        if val_vec_root.is_empty() {
            return BTreeMap::new();
        }
        let all_vec_roots: Vec<VecRootKey> = {
            let set: BTreeSet<VecRootKey> = val_vec_root.values().copied().collect();
            set.into_iter().collect()
        };
        let mut cell_stores: BTreeMap<CellId, Vec<(RBlockId, usize)>> = BTreeMap::new();
        let mut may_shrink: BTreeSet<VecRootKey> = vec_internal_mutated.clone();
        let mut raw_pushes: BTreeMap<VecRootKey, Vec<(RBlockId, usize)>> = BTreeMap::new();
        let mut edge_transfers: Vec<(VecRootKey, VecRootKey)> = Vec::new();
        let mut cell_transfers: Vec<(VecRootKey, CellId)> = Vec::new();

        for (bid, block) in func.blocks.iter_enumerated() {
            for (idx, op) in block.all_ops().enumerate() {
                match &op.kind {
                    OpKind::NativeVec(nv) => {
                        let mut buf = [ValueId(0); 3];
                        let args = nv.action.args_buf(&mut buf);
                        if is_native_vec_push(&nv.action) {
                            if let Some(&rk) = args.first().and_then(|a| val_vec_root.get(a)) {
                                raw_pushes.entry(rk).or_default().push((bid, idx));
                            }
                            for &a in args.iter().skip(1) {
                                if let Some(&rk) = val_vec_root.get(&a) {
                                    if !is_immut_ref_ty(table, func.values[a].ty) {
                                        may_shrink.insert(rk);
                                    }
                                }
                            }
                        } else if !is_vec_len_preserving_native_vec(&nv.action)
                            && nv.effects().may_mutate_memory()
                        {
                            for &a in args {
                                if let Some(&rk) = val_vec_root.get(&a) {
                                    if !is_immut_ref_ty(table, func.values[a].ty) {
                                        may_shrink.insert(rk);
                                    }
                                } else if !is_immut_freeze_ref_ty(table, interns, func.values[a].ty)
                                {
                                    if let Some(PlaceInfo::Place { key, .. }) =
                                        val_place.get(&a).copied()
                                    {
                                        for &rk in &all_vec_roots {
                                            if key.could_overlap(&rk) {
                                                may_shrink.insert(rk);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    OpKind::SoaVec(soa) => {
                        let mut buf = [ValueId(0); 3];
                        let args = soa.action.args_buf(&mut buf);
                        if is_soa_vec_push(&soa.action) {
                            if let Some(&rk) = args.first().and_then(|a| val_vec_root.get(a)) {
                                raw_pushes.entry(rk).or_default().push((bid, idx));
                            }
                            for &a in args.iter().skip(1) {
                                if let Some(&rk) = val_vec_root.get(&a) {
                                    if !is_immut_ref_ty(table, func.values[a].ty) {
                                        may_shrink.insert(rk);
                                    }
                                }
                            }
                        } else if !is_vec_len_preserving_soa_vec(&soa.action)
                            && soa.effects().may_mutate_memory()
                        {
                            for &a in args {
                                if let Some(&rk) = val_vec_root.get(&a) {
                                    if !is_immut_ref_ty(table, func.values[a].ty) {
                                        may_shrink.insert(rk);
                                    }
                                } else if !is_immut_freeze_ref_ty(table, interns, func.values[a].ty)
                                {
                                    if let Some(PlaceInfo::Place { key, .. }) =
                                        val_place.get(&a).copied()
                                    {
                                        for &rk in &all_vec_roots {
                                            if key.could_overlap(&rk) {
                                                may_shrink.insert(rk);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Call { semantic, args, .. } => {
                        if is_vec_push_call(semantic) {
                            if let Some(&rk) = args.first().and_then(|a| val_vec_root.get(a)) {
                                raw_pushes.entry(rk).or_default().push((bid, idx));
                            }
                            for &a in args.iter().skip(1) {
                                if let Some(&rk) = val_vec_root.get(&a) {
                                    if !is_immut_ref_ty(table, func.values[a].ty) {
                                        may_shrink.insert(rk);
                                    }
                                }
                            }
                        } else if !is_vec_len_preserving_call(semantic) {
                            for &a in args {
                                if let Some(&rk) = val_vec_root.get(&a) {
                                    if !is_immut_ref_ty(table, func.values[a].ty) {
                                        may_shrink.insert(rk);
                                    }
                                } else if !is_immut_freeze_ref_ty(table, interns, func.values[a].ty)
                                {
                                    if let Some(PlaceInfo::Place { key, .. }) =
                                        val_place.get(&a).copied()
                                    {
                                        for &rk in &all_vec_roots {
                                            if key.could_overlap(&rk) {
                                                may_shrink.insert(rk);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    OpKind::CellStore { cell, v } => {
                        if is_global_vec_ty(table, func.cells[*cell].ty) {
                            cell_stores.entry(*cell).or_default().push((bid, idx));
                        }
                        let ck = VecRootKey::cell(*cell);
                        for &rk in &all_vec_roots {
                            if ck.is_prefix_of(&rk) && rk.as_cell().is_none() {
                                may_shrink.insert(rk);
                            }
                        }
                        if let Some(&rk) = val_vec_root.get(v) {
                            cell_transfers.push((rk, *cell));
                        }
                    }
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Drop {
                        root: Root::Value(v),
                        path,
                        ..
                    } if path.is_empty() && is_direct_global_vec_ty(table, func.values[*v].ty) => {}
                    OpKind::Field { base, field, .. }
                        if interns.is_some_and(|i| {
                            is_vec_len_field(table, i, func.values[*base].ty, *field)
                        }) => {}
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        ..
                    } if is_global_vec_ty(table, func.cells[*c].ty) => {
                        let safe = path.is_empty()
                            || interns.is_some_and(|i| {
                                matches!(
                                    path.as_slice(),
                                    [Proj::Field { field, .. }]
                                        if is_vec_len_field(table, i, func.cells[*c].ty, *field)
                                )
                            });
                        if !safe {
                            may_shrink.insert(VecRootKey::cell(*c));
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        mutable,
                    } => {
                        let tracked = op.result.is_some_and(|r| val_place.contains_key(&r));
                        if !tracked {
                            let safe = matches!(path.as_slice(), [] | [Proj::Deref])
                                || (!mutable
                                    && interns.is_some_and(|i| {
                                        let bty = table
                                            .pointee(func.values[*v].ty)
                                            .unwrap_or(func.values[*v].ty);
                                        matches!(
                                            path.as_slice(),
                                            [Proj::Field { field, .. }]
                                                | [Proj::Deref, Proj::Field { field, .. }]
                                                if is_vec_len_field(table, i, bty, *field)
                                        )
                                    }));
                            if !safe {
                                if let Some(&rk) = val_vec_root.get(v) {
                                    may_shrink.insert(rk);
                                }
                            }
                        }
                    }
                    OpKind::SetField { base, .. } => {
                        if let Some(&rk) = val_vec_root.get(base) {
                            may_shrink.insert(rk);
                        }
                    }
                    OpKind::StoreThrough { ptr, .. } => {
                        if let Some(&rk) = val_vec_root.get(ptr) {
                            may_shrink.insert(rk);
                        } else if let Some(PlaceInfo::Place { key, .. }) =
                            val_place.get(ptr).copied()
                        {
                            for &rk in &all_vec_roots {
                                if key.is_prefix_of(&rk) || rk.is_prefix_of(&key) {
                                    may_shrink.insert(rk);
                                }
                            }
                        }
                    }
                    OpKind::RawView { root, .. } => match root {
                        Root::Cell(c) => {
                            let ck = VecRootKey::cell(*c);
                            for &rk in &all_vec_roots {
                                if ck.could_overlap(&rk) {
                                    may_shrink.insert(rk);
                                }
                            }
                        }
                        Root::Value(v) => {
                            if let Some(PlaceInfo::Place { key, .. }) = val_place.get(v).copied() {
                                for &rk in &all_vec_roots {
                                    if key.could_overlap(&rk) {
                                        may_shrink.insert(rk);
                                    }
                                }
                            } else if let Some(&rk) = val_vec_root.get(v) {
                                may_shrink.insert(rk);
                            }
                        }
                    },
                    _ => {
                        op.kind.for_each_use(|u| {
                            if let Some(&rk) = val_vec_root.get(&u) {
                                if !is_immut_ref_ty(table, func.values[u].ty) {
                                    may_shrink.insert(rk);
                                }
                            }
                        });
                    }
                }
            }
            for (target, args) in block.term.edges() {
                for (&arg, &param) in args.iter().zip(&func.blocks[target].params) {
                    if let Some(&arg_rk) = val_vec_root.get(&arg) {
                        if !is_immut_ref_ty(table, func.values[arg].ty) {
                            if let Some(&param_rk) = val_vec_root.get(&param) {
                                edge_transfers.push((arg_rk, param_rk));
                            } else {
                                may_shrink.insert(arg_rk);
                            }
                        }
                    }
                }
            }
        }
        if raw_pushes.is_empty() {
            return BTreeMap::new();
        }
        Self::propagate_root_taints(&mut may_shrink, &edge_transfers, &cell_transfers);

        let mut out: BTreeMap<VecRootKey, Vec<RBlockId>> = BTreeMap::new();
        for (rk, sites) in raw_pushes {
            if may_shrink.contains(&rk) {
                continue;
            }
            let valid_blocks: Vec<RBlockId> = if let Some(c) = rk.as_cell() {
                let stores = cell_stores.get(&c).map(Vec::as_slice).unwrap_or(&[]);
                if stores.len() > 1 {
                    continue;
                }
                sites
                    .into_iter()
                    .filter(|&(pb, pidx)| {
                        stores.first().is_none_or(|&(sb, sidx)| {
                            (sb != pb && doms.dominates(sb, pb)) || (sb == pb && sidx < pidx)
                        })
                    })
                    .map(|(pb, _)| pb)
                    .collect()
            } else {
                sites.into_iter().map(|(pb, _)| pb).collect()
            };
            if !valid_blocks.is_empty() {
                out.insert(rk, valid_blocks);
            }
        }
        out
    }

    fn is_root_nonempty_at(&self, doms: &Dominators, rk: VecRootKey, block: RBlockId) -> bool {
        self.block_nonempty_roots.contains(&rk)
            || self.dom_push_blocks.get(&rk).is_some_and(|pbs| {
                pbs.iter()
                    .any(|&pb| pb != block && doms.dominates(pb, block))
            })
    }

    fn is_mutated_vec_root(&self, v: ValueId, cv: ValueId) -> bool {
        self.val_vec_root
            .get(&v)
            .or_else(|| self.val_vec_root.get(&cv))
            .is_some_and(|rk| self.root_len_mutated.contains(rk))
    }

    fn len_origin(&self, v: ValueId, cv: ValueId) -> Option<LenOrigin> {
        self.vec_len
            .get(&v)
            .or_else(|| self.vec_len.get(&cv))
            .copied()
    }

    fn dyn_len(&self, v: ValueId, cv: ValueId) -> Option<ValueId> {
        match self.len_origin(v, cv) {
            Some(LenOrigin::Dynamic(dl)) => Some(dl),
            _ => None,
        }
    }

    fn propagate_val(&mut self, from: ValueId, canon_from: ValueId, to: ValueId) {
        if let Some(origin) = self.len_origin(from, canon_from) {
            self.vec_len.insert(to, origin);
        }
    }

    fn store_to_cell(&mut self, cell: CellId, v: ValueId, cv: ValueId) {
        if !self.cell_len_mutated.contains(&cell) {
            if let Some(origin) = self.len_origin(v, cv) {
                self.cell_len.insert(cell, origin);
            } else {
                self.cell_len.remove(&cell);
            }
        } else {
            self.block_root_len.remove(&VecRootKey::cell(cell));
        }
    }

    fn load_from_cell(&mut self, cell: CellId, to: ValueId) {
        if let Some(&origin) = self.cell_len.get(&cell) {
            self.vec_len.insert(to, origin);
        }
    }

    fn resolve_vec_len_val(
        &mut self,
        analysis: &Analysis,
        ctx: RangeInputs<'_>,
        vec_val: ValueId,
        result: ValueId,
    ) -> Option<ValueId> {
        let cv = analysis.canon[vec_val];
        if !self.is_mutated_vec_root(vec_val, cv) {
            match self.len_origin(vec_val, cv) {
                Some(LenOrigin::Dynamic(dl)) => return Some(analysis.canon[dl]),
                Some(origin @ (LenOrigin::Const(_) | LenOrigin::OneShl { .. })) => {
                    self.vec_len.insert(result, origin);
                }
                None => {}
            }
        }
        if let Some(&rk) = self
            .val_vec_root
            .get(&vec_val)
            .or_else(|| self.val_vec_root.get(&cv))
        {
            return self.unify_root_len(analysis, ctx, rk, result);
        }
        None
    }

    fn unify_root_len(
        &mut self,
        analysis: &Analysis,
        ctx: RangeInputs<'_>,
        rk: VecRootKey,
        result: ValueId,
    ) -> Option<ValueId> {
        if !self.root_len_mutated.contains(&rk) {
            if let Some(c) = rk.as_cell() {
                match self.cell_len.get(&c).copied() {
                    Some(LenOrigin::Dynamic(dl)) => return Some(analysis.canon[dl]),
                    Some(origin @ (LenOrigin::Const(_) | LenOrigin::OneShl { .. })) => {
                        self.vec_len.insert(result, origin);
                    }
                    None => {}
                }
            }
            if let Some(&existing) = self.unmutated_root_len.get(&rk) {
                if rk.field_count() < 2
                    || analysis.witness_same_vec_container_root(ctx, existing, result)
                {
                    return Some(analysis.canon[existing]);
                }
                return None;
            }
            self.unmutated_root_len.insert(rk, result);
            return Some(analysis.canon[result]);
        }
        if let Some(&existing) = self.block_root_len.get(&rk) {
            if rk.field_count() < 2
                || analysis.witness_same_vec_container_root(ctx, existing, result)
            {
                return Some(analysis.canon[existing]);
            }
            return None;
        }
        self.block_root_len.insert(rk, result);
        Some(analysis.canon[result])
    }

    fn apply_return_vec_len(
        &mut self,
        analysis: &Analysis,
        func: &Func,
        result: ValueId,
        args: &[ValueId],
        summary: &ReturnVecLen,
    ) {
        match summary {
            ReturnVecLen::Const(c) => {
                self.vec_len.insert(result, LenOrigin::Const(*c));
            }
            ReturnVecLen::Param(k) => {
                if let Some(&ak) = args.get(*k) {
                    self.vec_len
                        .insert(result, LenOrigin::Dynamic(analysis.canon(ak)));
                }
            }
            ReturnVecLen::ParamSliceLen(k) => {
                if let Some(&ak) = args.get(*k) {
                    if let Some(LenOrigin::Dynamic(dl)) = self.vec_len.get(&ak).copied() {
                        self.vec_len.insert(result, LenOrigin::Dynamic(dl));
                    }
                }
            }
            ReturnVecLen::OneShlParam { shift_param, bits } => {
                if let Some(&ak) = args.get(*shift_param) {
                    self.vec_len.insert(
                        result,
                        LenOrigin::OneShl {
                            shift: analysis.canon(ak),
                            bits: *bits,
                        },
                    );
                }
            }
            ReturnVecLen::CondBoolParam {
                cond_param,
                when_true,
                when_false,
            } => {
                if let Some(&cv) = args.get(*cond_param) {
                    match analysis.def_kind(func, analysis.canon(cv)) {
                        Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. })) => {
                            self.apply_return_vec_len(analysis, func, result, args, when_true);
                        }
                        Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. })) => {
                            self.apply_return_vec_len(analysis, func, result, args, when_false);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}

impl Analysis {
    /// Value numbering: congruent pure ops share one class representative, so equality of terms
    /// is equality of representatives. Assigned in reverse postorder, which is a dominance
    /// order, so an op's operands are numbered before it.
    pub(super) fn number_values(&mut self, ctx: RangeInputs<'_>) {
        let has_non_entry_params = ctx.func.blocks.len() > 1
            && ctx.func.blocks.iter().skip(1).any(|b| !b.params.is_empty());
        let incoming: Option<IndexVec<RBlockId, Vec<&[ValueId]>>> =
            has_non_entry_params.then(|| {
                let mut inc: IndexVec<RBlockId, Vec<&[ValueId]>> =
                    IndexVec::from_elem(Vec::new(), ctx.func.blocks.len());
                for block in &ctx.func.blocks {
                    for (target, args) in block.term.edges() {
                        if !ctx.func.blocks[target].params.is_empty() {
                            inc[target].push(args);
                        }
                    }
                }
                inc
            });

        let mut tracker = VecLenTracker::scan_vec_roots(&self.doms, ctx);
        self.number_rpo(ctx, incoming.as_ref(), &mut tracker);
        if let Some(ref incoming) = incoming {
            if !tracker.vec_len.is_empty() {
                self.unify_lockstep_slice_params(ctx.func, ctx.table, incoming, &mut tracker);
            }
        }
        if tracker.vec_len.is_empty() {
            self.len_origins = None;
        } else {
            let mut dense: IndexVec<ValueId, Option<LenOrigin>> =
                IndexVec::from_elem(None, ctx.func.values.len());
            for (v, orig) in tracker.vec_len {
                dense[v] = Some(orig);
            }
            self.len_origins = Some(dense);
        }
        let mut elem_defs: BTreeMap<VecRootKey, Option<DefinitionId>> = BTreeMap::new();
        for (&v, &rk) in &tracker.val_vec_root {
            let vty = ctx.func.values[v].ty;
            if let Some(def) = vec_or_slice_elem_adt_def(ctx.table, vty) {
                elem_defs
                    .entry(rk)
                    .and_modify(|prev| {
                        if *prev != Some(def) {
                            *prev = None;
                        }
                    })
                    .or_insert(Some(def));
            }
        }
        for (rk, opt_def) in elem_defs {
            if let Some(def) = opt_def {
                self.vec_root_elem_def.entry(rk).or_insert(def);
            } else {
                self.vec_root_elem_def.remove(&rk);
            }
        }
        for (rk, vty) in tracker.vec_root_ty {
            self.vec_root_ty.entry(rk).or_insert(vty);
        }
        self.val_place = tracker.val_place;
        self.vec_internal_mutated = tracker.vec_internal_mutated;
    }

    fn number_rpo(
        &mut self,
        ctx: RangeInputs<'_>,
        incoming: Option<&IndexVec<RBlockId, Vec<&[ValueId]>>>,
        tracker: &mut VecLenTracker,
    ) {
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let mut classes: LookupMap<SimpleGvnKey, ValueId> = LookupMap::new();
        // Lazily precompute `defs` as `(RBlockId, usize)` pairs only if any Vec cell is mutated.
        let rdefs: Option<Vec<Option<(RBlockId, usize)>>> = (!tracker.cell_len_mutated.is_empty())
            .then(|| {
                self.defs
                    .iter()
                    .map(|d| d.map(|site| (site.block, site.index)))
                    .collect()
            });

        for rpo_idx in 0..self.doms.rpo.len() {
            let block = self.doms.rpo[rpo_idx];
            tracker.block_root_len.clear();
            tracker.block_nonempty_roots.clear();
            // A block parameter whose every incoming edge carries the same numbered value is
            // that value for analysis purposes. DCE may deliberately keep the parameter named
            // to prevent expression duplication in the printer; range proofs still need to see
            // through it (notably a `SliceView` handed to a bounds-check block).
            if block.0 != 0 {
                if let Some(incoming) = incoming {
                    for (position, param) in func.blocks[block].params.iter().enumerate() {
                        let mut representative: Option<ValueId> = None;
                        let mut equal = true;
                        for args in &incoming[block] {
                            let Some(arg) = args.get(position).copied() else {
                                equal = false;
                                break;
                            };
                            if arg == *param {
                                continue;
                            }
                            let arg = self.canon(arg);
                            match representative {
                                None => representative = Some(arg),
                                Some(known) if known == arg => {}
                                Some(_) => {
                                    equal = false;
                                    break;
                                }
                            }
                        }
                        if equal {
                            if let Some(representative) = representative {
                                self.canon[*param] = representative;
                            }
                        }
                    }
                }
            }

            for op in func.blocks[block].all_ops() {
                self.update_vec_tracker_for_op(ctx, tracker, op);

                let Some(result) = op.result else {
                    continue;
                };
                let ty = func.values[result].ty;
                let key = match &op.kind {
                    OpKind::Copy(v) | OpKind::Move(v) => {
                        let cv = self.canon(*v);
                        self.canon[result] = cv;
                        tracker.propagate_val(*v, cv, result);
                        if let Some(&rk) = tracker.val_vec_root.get(v) {
                            tracker.val_vec_root.insert(result, rk);
                        }
                        if let Some(&rk) = self.vec_len_root.get(v) {
                            self.vec_len_root.insert(result, rk);
                        }
                        if tracker.nonempty_slices.contains(v) {
                            tracker.nonempty_slices.insert(result);
                        }
                        continue;
                    }
                    // Same-width unsigned `IntToInt` casts (e.g. `u32 as usize` / `usize as u32`
                    // on 32-bit targets) are value-preserving identities!
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v,
                        from,
                        to,
                    } if matches!(
                        (table.int_info(*from), table.int_info(*to)),
                        (Some((false, fb)), Some((false, tb))) if fb == tb
                    ) =>
                    {
                        self.canon[result] = self.canon(*v);
                        if let Some(&rk) = self.vec_len_root.get(v) {
                            self.vec_len_root.insert(result, rk);
                        }
                        continue;
                    }
                    // A whole-slice reborrow (`&*s`) is the slice it reborrows; a borrow of an
                    // unmutated SSA `Vec` value (`&v` / `&mut v`) propagates its exact length!
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        ..
                    } => {
                        let cv = self.canon(*v);
                        if matches!(path.as_slice(), [Proj::Deref]) && is_slice_pointer(table, ty) {
                            self.canon[result] = cv;
                            tracker.propagate_val(*v, cv, result);
                            if let Some(&rk) = tracker.val_vec_root.get(v) {
                                tracker.val_vec_root.insert(result, rk);
                            }
                            if tracker.nonempty_slices.contains(v) {
                                tracker.nonempty_slices.insert(result);
                            }
                            continue;
                        }
                        if matches!(path.as_slice(), [] | [Proj::Deref])
                            && tracker
                                .val_vec_root
                                .get(v)
                                .is_some_and(|rk| !tracker.root_len_mutated.contains(rk))
                        {
                            tracker.propagate_val(*v, cv, result);
                        }
                        continue;
                    }
                    OpKind::CellLoad(c)
                        if is_global_vec_ty(table, func.cells[*c].ty)
                            && !tracker.cell_len_mutated.contains(c) =>
                    {
                        tracker.load_from_cell(*c, result);
                        continue;
                    }
                    OpKind::Field { base, field, .. }
                        if interns.is_some_and(|i| {
                            let bty = func.values[*base].ty;
                            is_direct_global_vec_ty(table, bty)
                                && is_vec_len_field(table, i, bty, *field)
                        }) =>
                    {
                        if let Some(&rk) = tracker.val_vec_root.get(base) {
                            self.vec_len_root.insert(result, rk);
                            if tracker.is_root_nonempty_at(&self.doms, rk, block) {
                                self.nonempty_vec_lens.insert(result);
                            }
                        }
                        if let Some(len_v) = tracker.resolve_vec_len_val(self, ctx, *base, result) {
                            self.canon[result] = len_v;
                        }
                        continue;
                    }
                    OpKind::Deref(ptr) => {
                        self.number_deref_vec_len(ctx, tracker, block, result, *ptr);
                        continue;
                    }
                    OpKind::NativeVec(nv) => {
                        self.number_native_vec(ctx, tracker, block, result, nv);
                        continue;
                    }
                    OpKind::SoaVec(soa) => {
                        self.number_soa_vec(ctx, tracker, block, result, soa);
                        continue;
                    }
                    OpKind::Call { .. } => {
                        if let Some(key) =
                            self.number_pure_js_string_call(ctx, result, ty, &op.kind)
                        {
                            key
                        } else {
                            self.number_vec_call(ctx, tracker, block, result, &op.kind);
                            continue;
                        }
                    }
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v,
                        ty: operand_ty,
                    } => {
                        if tracker.nonempty_slices.contains(v) {
                            self.nonempty_vec_lens.insert(result);
                        }
                        let Some(base) =
                            self.number_ptr_metadata(ctx, tracker, rdefs.as_deref(), result, *v)
                        else {
                            continue;
                        };
                        SimpleGvnKey::Unary(
                            simple_unop_tag(UnaryOp::PtrMetadata),
                            base.0,
                            *operand_ty,
                        )
                    }
                    OpKind::Const(ConstTree::Scalar { bits, width }) => {
                        SimpleGvnKey::Scalar(*bits, width.bytes(), ty)
                    }
                    OpKind::Binary {
                        op: binary,
                        l,
                        r,
                        ty: operand_ty,
                    } if *binary != BinaryOp::Offset => SimpleGvnKey::Binary(
                        simple_binop_tag(*binary),
                        self.canon(*l).0,
                        self.canon(*r).0,
                        *operand_ty,
                    ),
                    OpKind::Unary {
                        op: unary,
                        v,
                        ty: operand_ty,
                    } => {
                        SimpleGvnKey::Unary(simple_unop_tag(*unary), self.canon(*v).0, *operand_ty)
                    }
                    OpKind::Cast {
                        kind:
                            kind @ (CastKind::IntToInt
                            | CastKind::FloatToFloat
                            | CastKind::IntToFloat
                            | CastKind::Subtype),
                        v,
                        from,
                        to,
                    } => SimpleGvnKey::Cast(simple_cast_tag(*kind), self.canon(*v).0, *from, *to),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v,
                        from,
                        to,
                    } if table.int_info(*from).is_some()
                        && table.int_info(*to).is_some()
                        && !table.crosses_transparent_union(*from)
                        && !table.crosses_transparent_union(*to) =>
                    {
                        SimpleGvnKey::Cast(
                            simple_cast_tag(CastKind::Transmute),
                            self.canon(*v).0,
                            *from,
                            *to,
                        )
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } => {
                        let Some(k) =
                            self.number_pure_field(func, table, result, ty, *base, *field)
                        else {
                            continue;
                        };
                        k
                    }
                    _ => continue,
                };
                let entry = classes.entry(key).or_insert(result);
                self.canon[result] = *entry;
            }
        }
    }

    fn number_deref_vec_len(
        &mut self,
        ctx: RangeInputs<'_>,
        tracker: &mut VecLenTracker,
        block: RBlockId,
        result: ValueId,
        ptr: ValueId,
    ) {
        let Some(i) = ctx.interns else {
            return;
        };
        let Some(OpKind::BorrowView { root, path, .. }) = self.def_kind(ctx.func, self.canon(ptr))
        else {
            return;
        };
        let empty_slices = BTreeMap::new();
        let Some(rk) = resolve_vec_len_borrow_root(
            ctx.func,
            ctx.table,
            i,
            PlaceMaps {
                val_place: &tracker.val_place,
                slice_vec_root: &empty_slices,
            },
            *root,
            path,
        ) else {
            return;
        };
        self.vec_len_root.insert(result, rk);
        if let Some(def) = vec_elem_def_from_len_borrow(ctx.func, ctx.table, *root, path) {
            self.vec_root_elem_def.entry(rk).or_insert(def);
        }
        if let Some(vty) = vec_ty_from_len_borrow(ctx.func, ctx.table, *root, path) {
            self.vec_root_ty.entry(rk).or_insert(vty);
        }
        if tracker.is_root_nonempty_at(&self.doms, rk, block) {
            self.nonempty_vec_lens.insert(result);
        }
        if let Some(len_v) = tracker.unify_root_len(self, ctx, rk, result) {
            self.canon[result] = len_v;
        }
    }

    fn number_pure_field(
        &self,
        func: &Func,
        table: &TypeTable,
        result: ValueId,
        ty: TypeId,
        base: ValueId,
        field: u32,
    ) -> Option<SimpleGvnKey> {
        let base_c = self.canon(base);
        let is_overflow_val = field == 0
            && matches!(
                self.def_kind(func, base_c),
                Some(OpKind::Binary {
                    op: BinaryOp::AddWithOverflow
                        | BinaryOp::SubWithOverflow
                        | BinaryOp::MulWithOverflow,
                    ty: op_ty,
                    ..
                }) if matches!(table.int_info(*op_ty), Some((false, _)))
            );
        let is_transparent_int = !is_overflow_val
            && self.widths[result].is_some()
            && table
                .transparent_field(func.values[base].ty)
                .is_some_and(|tf| tf.field.0 == field);
        (is_overflow_val || is_transparent_int).then_some(SimpleGvnKey::Field(base_c.0, field, ty))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "tracks Vec length mutations across Call, SetField, StoreThrough, and NativeVec ops"
    )]
    fn update_vec_tracker_for_op(
        &self,
        ctx: RangeInputs<'_>,
        tracker: &mut VecLenTracker,
        op: &mires_jir_ssa::repr::Op,
    ) {
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let effects = ctx.effects;
        let is_read_only_callee = |link_name| {
            interns
                .zip(effects)
                .and_then(|(i, e)| e.callee(i, link_name))
                .is_some_and(|summary| summary.purity <= EffectsPurity::Read)
        };
        match &op.kind {
            OpKind::CellStore { cell, v } => {
                let cty = func.cells[*cell].ty;
                let ck = VecRootKey::cell(*cell);
                if is_global_vec_ty(table, cty) {
                    let cv = self.canon(*v);
                    tracker.store_to_cell(*cell, *v, cv);
                }
                tracker.block_root_len.retain(|rk, _| {
                    !ck.is_prefix_of(rk)
                        && !(matches!(rk.base, PlaceBase::Value(_))
                            && type_may_contain_vec(table, cty, rk.has_inner_deref()))
                });
                tracker.block_nonempty_roots.retain(|rk| {
                    !ck.is_prefix_of(rk)
                        && !(matches!(rk.base, PlaceBase::Value(_))
                            && type_may_contain_vec(table, cty, rk.has_inner_deref()))
                });
            }
            OpKind::NativeVec(nv) => {
                if is_native_vec_push(&nv.action) {
                    if let Some(&rk) = nv
                        .action
                        .vec_recv()
                        .and_then(|a| tracker.val_vec_root.get(&a))
                    {
                        tracker.block_root_len.retain(|k, _| !rk.could_overlap(k));
                        tracker.block_nonempty_roots.insert(rk);
                    } else {
                        tracker.block_root_len.clear();
                    }
                } else if is_native_vec_non_dropping_len_mut(&nv.action) {
                    if let Some(&rk) = nv
                        .action
                        .vec_recv()
                        .and_then(|a| tracker.val_vec_root.get(&a))
                    {
                        tracker.block_root_len.retain(|k, _| !rk.could_overlap(k));
                        tracker
                            .block_nonempty_roots
                            .retain(|k| !rk.could_overlap(k));
                    } else {
                        tracker.block_root_len.clear();
                        tracker.block_nonempty_roots.clear();
                    }
                } else if !is_vec_len_preserving_native_vec(&nv.action)
                    && nv.effects().may_mutate_memory()
                {
                    if let Some(fe) = ctx.field_effects {
                        let eff = fe.op_effect_summary(func, table, interns, op);
                        if !eff.may_call_external {
                            let keep = |rk: &VecRootKey| {
                                let root_stable = !rk.has_inner_deref()
                                    || (matches!(rk.base, PlaceBase::Value(_))
                                        && rk.steps() == [PlaceStep::Deref]);
                                root_stable
                                    && tracker
                                        .vec_root_ty
                                        .get(rk)
                                        .or_else(|| self.vec_root_ty.get(rk))
                                        .is_some_and(|&vty| eff.vec_resize.is_disjoint_from(vty))
                            };
                            tracker.block_root_len.retain(|rk, _| keep(rk));
                            tracker.block_nonempty_roots.retain(keep);
                        } else {
                            tracker.block_root_len.clear();
                            tracker.block_nonempty_roots.clear();
                        }
                    } else {
                        tracker.block_root_len.clear();
                        tracker.block_nonempty_roots.clear();
                    }
                }
            }
            OpKind::SoaVec(soa) => {
                if is_soa_vec_push(&soa.action) {
                    if let Some(&rk) = soa
                        .action
                        .vec_recv()
                        .and_then(|a| tracker.val_vec_root.get(&a))
                    {
                        tracker.block_root_len.retain(|k, _| !rk.could_overlap(k));
                        tracker.block_nonempty_roots.insert(rk);
                    } else {
                        tracker.block_root_len.clear();
                    }
                } else if is_soa_vec_non_dropping_len_mut(&soa.action) {
                    if let Some(&rk) = soa
                        .action
                        .vec_recv()
                        .and_then(|a| tracker.val_vec_root.get(&a))
                    {
                        tracker.block_root_len.retain(|k, _| !rk.could_overlap(k));
                        tracker
                            .block_nonempty_roots
                            .retain(|k| !rk.could_overlap(k));
                    } else {
                        tracker.block_root_len.clear();
                        tracker.block_nonempty_roots.clear();
                    }
                } else if !is_vec_len_preserving_soa_vec(&soa.action)
                    && soa.effects().may_mutate_memory()
                {
                    if let Some(fe) = ctx.field_effects {
                        let eff = fe.op_effect_summary(func, table, interns, op);
                        if !eff.may_call_external {
                            let keep = |rk: &VecRootKey| {
                                let root_stable = !rk.has_inner_deref()
                                    || (matches!(rk.base, PlaceBase::Value(_))
                                        && rk.steps() == [PlaceStep::Deref]);
                                root_stable
                                    && tracker
                                        .vec_root_ty
                                        .get(rk)
                                        .or_else(|| self.vec_root_ty.get(rk))
                                        .is_some_and(|&vty| eff.vec_resize.is_disjoint_from(vty))
                            };
                            tracker.block_root_len.retain(|rk, _| keep(rk));
                            tracker.block_nonempty_roots.retain(keep);
                        } else {
                            tracker.block_root_len.clear();
                            tracker.block_nonempty_roots.clear();
                        }
                    } else {
                        tracker.block_root_len.clear();
                        tracker.block_nonempty_roots.clear();
                    }
                }
            }
            OpKind::Call { semantic, args, .. } if is_vec_push_call(semantic) => {
                if let Some(&rk) = args.first().and_then(|a| tracker.val_vec_root.get(a)) {
                    tracker.block_root_len.retain(|k, _| !rk.could_overlap(k));
                    tracker.block_nonempty_roots.insert(rk);
                } else {
                    tracker.block_root_len.clear();
                }
            }
            OpKind::Call { semantic, args, .. } if is_vec_non_dropping_len_mut_call(semantic) => {
                if let Some(&rk) = args.first().and_then(|a| tracker.val_vec_root.get(a)) {
                    tracker.block_root_len.retain(|k, _| !rk.could_overlap(k));
                    tracker
                        .block_nonempty_roots
                        .retain(|k| !rk.could_overlap(k));
                } else {
                    tracker.block_root_len.clear();
                    tracker.block_nonempty_roots.clear();
                }
            }
            OpKind::Call {
                callee,
                semantic,
                args,
                ..
            } => {
                let read_only = is_vec_len_preserving_call(semantic)
                    || interns.is_some_and(|i| {
                        classify_pure_js_string_op(func, table, i, semantic, args, op.result)
                            .is_some()
                    })
                    || (matches!(semantic, CallSemantic::Ordinary)
                        && match callee {
                            RCallee::Nop => true,
                            RCallee::Direct { link_name, .. } => is_read_only_callee(*link_name),
                            _ => false,
                        });
                if !read_only {
                    if let Some(fe) = ctx.field_effects {
                        let eff = fe.op_effect_summary(func, table, interns, op);
                        if !eff.may_call_external {
                            let keep = |rk: &VecRootKey| {
                                let root_stable = !rk.has_inner_deref()
                                    || (matches!(rk.base, PlaceBase::Value(_))
                                        && rk.steps() == [PlaceStep::Deref]);
                                root_stable
                                    && tracker
                                        .vec_root_ty
                                        .get(rk)
                                        .or_else(|| self.vec_root_ty.get(rk))
                                        .is_some_and(|&vty| eff.vec_resize.is_disjoint_from(vty))
                            };
                            tracker.block_root_len.retain(|rk, _| keep(rk));
                            tracker.block_nonempty_roots.retain(keep);
                        } else {
                            tracker.block_root_len.clear();
                            tracker.block_nonempty_roots.clear();
                        }
                    } else {
                        tracker.block_root_len.clear();
                        tracker.block_nonempty_roots.clear();
                    }
                }
            }
            OpKind::Drop {
                glue: DropGlue::Direct(target),
                ..
            } if !is_read_only_callee(target.link_name) => {
                if let Some(fe) = ctx.field_effects {
                    let eff = fe.op_effect_summary(func, table, interns, op);
                    if !eff.may_call_external {
                        let keep = |rk: &VecRootKey| {
                            let root_stable = !rk.has_inner_deref()
                                || (matches!(rk.base, PlaceBase::Value(_))
                                    && rk.steps() == [PlaceStep::Deref]);
                            root_stable
                                && tracker
                                    .vec_root_ty
                                    .get(rk)
                                    .or_else(|| self.vec_root_ty.get(rk))
                                    .is_some_and(|&vty| eff.vec_resize.is_disjoint_from(vty))
                        };
                        tracker.block_root_len.retain(|rk, _| keep(rk));
                        tracker.block_nonempty_roots.retain(keep);
                    } else {
                        tracker.block_root_len.clear();
                        tracker.block_nonempty_roots.clear();
                    }
                } else {
                    tracker.block_root_len.clear();
                    tracker.block_nonempty_roots.clear();
                }
            }
            OpKind::Drop {
                glue: DropGlue::Dynamic,
                ..
            } => {
                tracker.block_root_len.clear();
                tracker.block_nonempty_roots.clear();
            }
            OpKind::Intrinsic { name, .. } => {
                if !interns
                    .and_then(|i| i.str(*name))
                    .is_some_and(super::bounds::is_len_preserving_intrinsic)
                {
                    tracker.block_root_len.clear();
                    tracker.block_nonempty_roots.clear();
                }
            }
            OpKind::SetField { base, field, .. } => {
                let base_ty = func.values[*base].ty;
                let affects = |rk: &VecRootKey| -> bool {
                    if is_global_vec_ty(table, base_ty) {
                        return tracker
                            .val_vec_root
                            .get(base)
                            .is_none_or(|wk| wk.could_overlap(rk));
                    }
                    let fty = table.field(base_ty, None, FieldIdx(*field)).map(|f| f.ty);
                    if !fty.is_none_or(|t| type_may_contain_vec(table, t, rk.has_inner_deref())) {
                        return false;
                    }
                    match tracker.val_place.get(base).copied() {
                        Some(PlaceInfo::Place { key, .. }) => {
                            let wk = key.push_step(PlaceStep::Field(*field)).unwrap_or(key);
                            wk.could_overlap(rk)
                        }
                        Some(PlaceInfo::ElemPtr { vec_key }) => {
                            !vec_key.is_some_and(|wk| wk == *rk || wk.provably_disjoint(rk))
                        }
                        None => true,
                    }
                };
                tracker.block_root_len.retain(|rk, _| !affects(rk));
                tracker.block_nonempty_roots.retain(|rk| !affects(rk));
            }
            OpKind::StoreThrough { ptr, v } => {
                let place = tracker.val_place.get(ptr).copied();
                let pt = safe_store_pointee(
                    table,
                    func.values[*ptr].ty,
                    func.values[*v].ty,
                    place.is_some(),
                );
                let affects = |rk: &VecRootKey| -> bool {
                    let Some(pointee_ty) = pt else {
                        return true;
                    };
                    match place {
                        Some(PlaceInfo::ElemPtr { vec_key }) => {
                            if vec_key.is_some_and(|wk| wk == *rk || wk.provably_disjoint(rk)) {
                                return false;
                            }
                            type_may_contain_vec(table, pointee_ty, rk.has_inner_deref())
                        }
                        Some(PlaceInfo::Place { key: wk, .. }) => {
                            if wk.provably_disjoint(rk) {
                                return false;
                            }
                            wk.is_prefix_of(rk)
                                || rk.is_prefix_of(&wk)
                                || type_may_contain_vec(table, pointee_ty, rk.has_inner_deref())
                                || tracker.vec_internal_mutated.contains(rk)
                        }
                        None => {
                            type_may_contain_vec(table, pointee_ty, rk.has_inner_deref())
                                || tracker.vec_internal_mutated.contains(rk)
                        }
                    }
                };
                tracker.block_root_len.retain(|rk, _| !affects(rk));
                tracker.block_nonempty_roots.retain(|rk| !affects(rk));
            }
            _ => {}
        }
    }

    fn number_pure_js_string_call(
        &self,
        ctx: RangeInputs<'_>,
        result: ValueId,
        ty: TypeId,
        kind: &OpKind,
    ) -> Option<SimpleGvnKey> {
        let OpKind::Call { semantic, args, .. } = kind else {
            return None;
        };
        let interns = ctx.interns?;
        let pure_op =
            classify_pure_js_string_op(ctx.func, ctx.table, interns, semantic, args, Some(result))?;
        Some(match pure_op {
            PureJsStringOp::Len => SimpleGvnKey::JsStringLen(self.canon(args[0]).0, ty),
            PureJsStringOp::CharCodeAt => {
                SimpleGvnKey::JsStringCharCodeAt(self.canon(args[0]).0, self.canon(args[1]).0, ty)
            }
        })
    }

    fn number_native_vec(
        &mut self,
        ctx: RangeInputs<'_>,
        tracker: &mut VecLenTracker,
        block: RBlockId,
        result: ValueId,
        nv: &mires_jir_ssa::repr::NativeVecOp,
    ) {
        use mires_jir_ssa::repr::NativeVecAction as A;
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let result_mutated = tracker.is_mutated_vec_root(result, result);
        match nv.action {
            A::FromElemZeroed { len } | A::FromElem { len, .. } if !result_mutated => {
                tracker
                    .vec_len
                    .insert(result, LenOrigin::Dynamic(self.canon(len)));
            }
            A::New | A::WithCapacity { .. } if !result_mutated => {
                tracker.vec_len.insert(result, LenOrigin::Const(0));
            }
            A::FromArray { array } if !result_mutated => {
                if let Some(TypeKind::Array { length, .. }) =
                    peeled_desc(table, func.values[array].ty).map(|d| &d.kind)
                {
                    tracker
                        .vec_len
                        .insert(result, LenOrigin::Const(u128::from(*length)));
                }
            }
            A::Clone { vec } if !result_mutated => {
                let ca0 = self.canon(vec);
                if !tracker.is_mutated_vec_root(vec, ca0) {
                    if let Some(origin) = tracker.len_origin(vec, ca0) {
                        tracker.vec_len.insert(result, origin);
                    } else if let Some(c) =
                        tracker.val_vec_root.get(&vec).and_then(VecRootKey::as_cell)
                    {
                        if !tracker.cell_len_mutated.contains(&c) {
                            tracker.load_from_cell(c, result);
                        }
                    }
                } else if let Some(&rk) = tracker.val_vec_root.get(&vec) {
                    if let Some(&rl) = tracker.block_root_len.get(&rk) {
                        tracker.vec_len.insert(result, LenOrigin::Dynamic(rl));
                    }
                }
            }
            A::SliceToVec { slice } if !result_mutated => {
                if let Ok(sl) = self.peel_slice_source(func, table, interns, slice, None) {
                    tracker.vec_len.insert(result, LenOrigin::Dynamic(sl));
                }
            }
            A::Len { vec } => {
                if let Some(&rk) = tracker.val_vec_root.get(&vec) {
                    self.vec_len_root.insert(result, rk);
                    if tracker.is_root_nonempty_at(&self.doms, rk, block) {
                        self.nonempty_vec_lens.insert(result);
                    }
                }
                if let Some(len_v) = tracker.resolve_vec_len_val(self, ctx, vec, result) {
                    self.canon[result] = len_v;
                }
            }
            A::AsSlice { vec } | A::AsMutSlice { vec } => {
                let ca0 = self.canon(vec);
                if !tracker.is_mutated_vec_root(vec, ca0) {
                    tracker.propagate_val(vec, ca0, result);
                }
                if let Some(&rk) = tracker.val_vec_root.get(&vec) {
                    tracker.val_vec_root.insert(result, rk);
                    if tracker.is_root_nonempty_at(&self.doms, rk, block) {
                        tracker.nonempty_slices.insert(result);
                    }
                    if let Some(c) = rk.as_cell() {
                        if !tracker.cell_len_mutated.contains(&c) {
                            tracker.load_from_cell(c, result);
                        }
                    }
                    if let std::collections::btree_map::Entry::Vacant(e) =
                        tracker.vec_len.entry(result)
                    {
                        if let Some(&bl) = tracker.block_root_len.get(&rk) {
                            e.insert(LenOrigin::Dynamic(self.canon(bl)));
                        } else if !tracker.root_len_mutated.contains(&rk) {
                            if let Some(&ul) = tracker.unmutated_root_len.get(&rk) {
                                e.insert(LenOrigin::Dynamic(self.canon(ul)));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn number_soa_vec(
        &mut self,
        ctx: RangeInputs<'_>,
        tracker: &mut VecLenTracker,
        block: RBlockId,
        result: ValueId,
        soa: &mires_jir_ssa::repr::SoaVecOp,
    ) {
        use mires_jir_ssa::repr::SoaVecAction as A;
        let func = ctx.func;
        let table = ctx.table;
        let result_mutated = tracker.is_mutated_vec_root(result, result);
        match soa.action {
            A::FromElemZeroed { len } if !result_mutated => {
                tracker
                    .vec_len
                    .insert(result, LenOrigin::Dynamic(self.canon(len)));
            }
            A::New | A::WithCapacity { .. } if !result_mutated => {
                tracker.vec_len.insert(result, LenOrigin::Const(0));
            }
            A::FromArray { array } if !result_mutated => {
                if let Some(TypeKind::Array { length, .. }) =
                    peeled_desc(table, func.values[array].ty).map(|d| &d.kind)
                {
                    tracker
                        .vec_len
                        .insert(result, LenOrigin::Const(u128::from(*length)));
                }
            }
            A::AsSlice { vec } | A::AsMutSlice { vec } => {
                let ca0 = self.canon(vec);
                if !tracker.is_mutated_vec_root(vec, ca0) {
                    tracker.propagate_val(vec, ca0, result);
                }
                if let Some(&rk) = tracker.val_vec_root.get(&vec) {
                    tracker.val_vec_root.insert(result, rk);
                    if tracker.is_root_nonempty_at(&self.doms, rk, block) {
                        tracker.nonempty_slices.insert(result);
                    }
                    if let Some(c) = rk.as_cell() {
                        if !tracker.cell_len_mutated.contains(&c) {
                            tracker.load_from_cell(c, result);
                        }
                    }
                    if let std::collections::btree_map::Entry::Vacant(e) =
                        tracker.vec_len.entry(result)
                    {
                        if let Some(&bl) = tracker.block_root_len.get(&rk) {
                            e.insert(LenOrigin::Dynamic(self.canon(bl)));
                        } else if !tracker.root_len_mutated.contains(&rk) {
                            if let Some(&ul) = tracker.unmutated_root_len.get(&rk) {
                                e.insert(LenOrigin::Dynamic(self.canon(ul)));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn number_vec_call(
        &mut self,
        ctx: RangeInputs<'_>,
        tracker: &mut VecLenTracker,
        block: RBlockId,
        result: ValueId,
        kind: &OpKind,
    ) {
        let OpKind::Call {
            callee,
            semantic,
            args,
            ..
        } = kind
        else {
            return;
        };
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let result_mutated = tracker.is_mutated_vec_root(result, result);
        match semantic {
            CallSemantic::Standard(StandardOperation::NativeVecFromElemZeroed)
                if !args.is_empty() && !result_mutated =>
            {
                tracker
                    .vec_len
                    .insert(result, LenOrigin::Dynamic(self.canon(args[0])));
            }
            CallSemantic::Standard(StandardOperation::VecFromElem)
                if args.len() >= 2 && !result_mutated =>
            {
                tracker
                    .vec_len
                    .insert(result, LenOrigin::Dynamic(self.canon(args[1])));
            }
            CallSemantic::Standard(
                StandardOperation::VecNew
                | StandardOperation::NativeVecNew
                | StandardOperation::VecWithCapacity
                | StandardOperation::NativeVecWithCapacity,
            ) if !result_mutated => {
                tracker.vec_len.insert(result, LenOrigin::Const(0));
            }
            CallSemantic::Standard(StandardOperation::NativeVecFromArray)
                if !args.is_empty() && !result_mutated =>
            {
                if let Some(TypeKind::Array { length, .. }) =
                    peeled_desc(table, func.values[args[0]].ty).map(|d| &d.kind)
                {
                    tracker
                        .vec_len
                        .insert(result, LenOrigin::Const(u128::from(*length)));
                }
            }
            CallSemantic::Standard(StandardOperation::VecClone)
                if !args.is_empty() && !result_mutated =>
            {
                let a0 = args[0];
                let ca0 = self.canon(a0);
                if !tracker.is_mutated_vec_root(a0, ca0) {
                    if let Some(origin) = tracker.len_origin(a0, ca0) {
                        tracker.vec_len.insert(result, origin);
                    } else if let Some(c) =
                        tracker.val_vec_root.get(&a0).and_then(VecRootKey::as_cell)
                    {
                        if !tracker.cell_len_mutated.contains(&c) {
                            tracker.load_from_cell(c, result);
                        }
                    }
                } else if let Some(&rk) = tracker.val_vec_root.get(&a0) {
                    if let Some(&rl) = tracker.block_root_len.get(&rk) {
                        tracker.vec_len.insert(result, LenOrigin::Dynamic(rl));
                    }
                }
            }
            CallSemantic::Standard(StandardOperation::SliceToVec)
                if !args.is_empty() && !result_mutated =>
            {
                if let Ok(sl) = self.peel_slice_source(func, table, interns, args[0], None) {
                    tracker.vec_len.insert(result, LenOrigin::Dynamic(sl));
                }
            }
            CallSemantic::Standard(StandardOperation::VecLen) if !args.is_empty() => {
                if let Some(&rk) = tracker.val_vec_root.get(&args[0]) {
                    self.vec_len_root.insert(result, rk);
                    if tracker.is_root_nonempty_at(&self.doms, rk, block) {
                        self.nonempty_vec_lens.insert(result);
                    }
                }
                if let Some(len_v) = tracker.resolve_vec_len_val(self, ctx, args[0], result) {
                    self.canon[result] = len_v;
                }
            }
            CallSemantic::Standard(
                StandardOperation::VecAsSlice
                | StandardOperation::NativeVecAsSlice
                | StandardOperation::VecAsMutSlice
                | StandardOperation::NativeVecAsMutSlice,
            ) if !args.is_empty() => {
                let a0 = args[0];
                let ca0 = self.canon(a0);
                if !tracker.is_mutated_vec_root(a0, ca0) {
                    tracker.propagate_val(a0, ca0, result);
                }
                if let Some(&rk) = tracker.val_vec_root.get(&a0) {
                    tracker.val_vec_root.insert(result, rk);
                    if tracker.is_root_nonempty_at(&self.doms, rk, block) {
                        tracker.nonempty_slices.insert(result);
                    }
                    if let Some(c) = rk.as_cell() {
                        if !tracker.cell_len_mutated.contains(&c) {
                            tracker.load_from_cell(c, result);
                        }
                    }
                    // Snapshot the slice's immutable fat-pointer length from the same-block (no
                    // intervening resize) `Vec.len` read if present!
                    if let std::collections::btree_map::Entry::Vacant(e) =
                        tracker.vec_len.entry(result)
                    {
                        if let Some(&bl) = tracker.block_root_len.get(&rk) {
                            e.insert(LenOrigin::Dynamic(self.canon(bl)));
                        } else if !tracker.root_len_mutated.contains(&rk) {
                            if let Some(&ul) = tracker.unmutated_root_len.get(&rk) {
                                e.insert(LenOrigin::Dynamic(self.canon(ul)));
                            }
                        }
                    }
                }
            }
            CallSemantic::Ordinary if !result_mutated => {
                if let RCallee::Direct { item, .. } = callee {
                    if let Some(ret_len) =
                        ctx.arena_facts.and_then(|af| af.return_vec_len.get(item))
                    {
                        tracker.apply_return_vec_len(self, func, result, args, ret_len);
                    }
                }
            }
            _ => {}
        }
    }

    /// Numbers a `PtrMetadata` op. Returns `None` when resolved directly to an existing canonical
    /// length value, or `Some(base)` when the caller should value-number `PtrMetadata(base)`.
    fn number_ptr_metadata(
        &mut self,
        ctx: RangeInputs<'_>,
        tracker: &mut VecLenTracker,
        rdefs: Option<&[Option<(RBlockId, usize)>]>,
        result: ValueId,
        v: ValueId,
    ) -> Option<ValueId> {
        let meta_bits = self.widths[result];
        let cv = self.canon(v);
        let root_rk = tracker
            .val_vec_root
            .get(&v)
            .or_else(|| tracker.val_vec_root.get(&cv))
            .copied();
        if let Some(rk) = root_rk {
            self.vec_len_root.insert(result, rk);
        }
        match tracker.len_origin(v, cv) {
            Some(LenOrigin::Dynamic(dl)) => {
                if meta_bits.is_none_or(|b| self.widths[dl] == Some(b)) {
                    self.canon[result] = self.canon(dl);
                    return None;
                }
            }
            Some(origin @ (LenOrigin::Const(_) | LenOrigin::OneShl { .. })) => {
                tracker.vec_len.insert(result, origin);
            }
            None => {}
        }
        // Check counted `0..N` unconditional push loop length on a Vec cell!
        if let Some(rk) = root_rk {
            if let Some(c) = rk.as_cell() {
                if let Some(rdefs) = rdefs.filter(|_| tracker.cell_len_mutated.contains(&c)) {
                    if let Some(loop_n) = find_counted_push_loop_len(
                        ctx.func,
                        ctx.table,
                        &self.doms,
                        rdefs,
                        self.canon.as_slice(),
                        c,
                        &tracker.cell_borrows,
                    ) {
                        let ln = self.canon(loop_n);
                        if meta_bits.is_none_or(|b| self.widths[ln] == Some(b)) {
                            self.canon[result] = ln;
                            return None;
                        }
                    }
                }
            }
            if let Some(len_v) = tracker.unify_root_len(self, ctx, rk, result) {
                if meta_bits.is_none_or(|b| self.widths[len_v] == Some(b)) {
                    self.canon[result] = len_v;
                    return None;
                }
            }
        }
        // Peel `SliceView`, sysroot `slice_from_parts` (`RawParts`), sysroot `byte_slice_ref`,
        // whole-slice reborrows, and lossless slice pointer casts so `PtrMetadata` recovers the
        // exact underlying length or root.
        let mut base = match self.peel_slice_source(ctx.func, ctx.table, ctx.interns, v, meta_bits)
        {
            Ok(len) => {
                self.canon[result] = len;
                return None;
            }
            Err(root) => root,
        };
        if let Some(&eq_base) = tracker.param_eq_slice_len.get(&base) {
            base = self.canon(eq_base);
        }
        Some(base)
    }

    /// Lockstep `(len_param, slice_param)` block-parameter unification (e.g. `fflate::inflt`
    /// carrying `(buf_len, out_sl)` across loop iterations where every incoming edge either
    /// preserves the pair unchanged or assigns `buf_len = buf.len(); out_sl = &mut buf;`):
    /// if every incoming edge to block `b` passes a slice whose known length equals the paired
    /// integer argument (or passes `(p_len, p_slice)` itself), then `PtrMetadata(p_slice)` unifies
    /// with `canon(p_len)`.
    fn unify_lockstep_slice_params(
        &mut self,
        func: &Func,
        table: &TypeTable,
        incoming: &IndexVec<RBlockId, Vec<&[ValueId]>>,
        tracker: &mut VecLenTracker,
    ) {
        let mut changed_lockstep = true;
        for _ in 0..3 {
            if !changed_lockstep {
                break;
            }
            changed_lockstep = false;
            for &block in &self.doms.rpo {
                if block.0 == 0 {
                    continue;
                }
                let params = &func.blocks[block].params;
                let edges = &incoming[block];
                if params.len() < 2 || edges.is_empty() {
                    continue;
                }
                for (sj, &p_slice) in params.iter().enumerate() {
                    if !is_slice_pointer(table, func.values[p_slice].ty)
                        || matches!(tracker.vec_len.get(&p_slice), Some(LenOrigin::Dynamic(_)))
                    {
                        continue;
                    }
                    let ps_c = self.canon(p_slice);
                    for (li, &p_len) in params.iter().enumerate() {
                        if li == sj || self.widths[p_len].is_none() {
                            continue;
                        }
                        let pl_c = self.canon(p_len);
                        let mut any_seed = false;
                        let mut all_ok = true;
                        for args in edges {
                            let (Some(&s_arg), Some(&l_arg)) = (args.get(sj), args.get(li)) else {
                                all_ok = false;
                                break;
                            };
                            let sa_c = self.canon(s_arg);
                            let la_c = self.canon(l_arg);
                            if sa_c == ps_c && la_c == pl_c {
                                continue;
                            }
                            let known_s_len = tracker.dyn_len(s_arg, sa_c).map(|v| self.canon(v));
                            if known_s_len == Some(la_c) {
                                any_seed = true;
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if all_ok && any_seed {
                            tracker.vec_len.insert(p_slice, LenOrigin::Dynamic(pl_c));
                            tracker.vec_len.insert(ps_c, LenOrigin::Dynamic(pl_c));
                            changed_lockstep = true;
                            break;
                        }
                    }
                }
            }
            if changed_lockstep {
                // Propagate newly discovered lockstep slice lengths to copies, reborrows, and
                // `PtrMetadata` ops in RPO.
                for rpo_idx in 0..self.doms.rpo.len() {
                    let block = self.doms.rpo[rpo_idx];
                    for op in func.blocks[block].all_ops() {
                        let Some(res) = op.result else { continue };
                        match &op.kind {
                            OpKind::Copy(v) | OpKind::Move(v) => {
                                let cv = self.canon(*v);
                                if let Some(dl) = tracker.dyn_len(*v, cv) {
                                    tracker.vec_len.insert(res, LenOrigin::Dynamic(dl));
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Value(v),
                                path,
                                ..
                            } if matches!(path.as_slice(), [Proj::Deref])
                                && is_slice_pointer(table, func.values[res].ty) =>
                            {
                                let cv = self.canon(*v);
                                if let Some(dl) = tracker.dyn_len(*v, cv) {
                                    tracker.vec_len.insert(res, LenOrigin::Dynamic(dl));
                                }
                            }
                            OpKind::Unary {
                                op: UnaryOp::PtrMetadata,
                                v,
                                ..
                            } => {
                                let cv = self.canon(*v);
                                if let Some(dl) = tracker.dyn_len(*v, cv) {
                                    let meta_bits = self.widths[res];
                                    if meta_bits.is_none_or(|b| self.widths[dl] == Some(b)) {
                                        self.canon[res] = self.canon(dl);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
}
