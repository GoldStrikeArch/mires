//! Memory-place resolution, disjointness proofs, mutation classification, pure-load CSE,
//! store-to-load forwarding, and intra-block dead-store elimination for GVN.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::effects::{classify_pure_js_string_op, Purity, Summaries as EffectsSummaries};
use crate::analysis::field_effects::{FnEffectSummary, VecResizeEffect};
use crate::analysis::heap::{is_global_vec_ty, is_unsafe_cell_descriptor};
use crate::jir::interns::Interns;
use crate::jir::repr::{
    Carrier, CellId, Func, FuncMut, Op, OpKind, Proj, RBlockId, RCallee, Root, ValueDef, ValueId,
};
use crate::jir::semantic::{BinaryOp, CallSemantic, CastKind, DropGlue, StandardOperation, TypeId};
use crate::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldIdx, JsShape, PointerForm, RepresentationCandidate,
    SpecializedEnumRepr, TypeDescriptor, TypeKind, VariantIdx, WireEnumRepr,
};
use crate::jir::TypeTable;
use crate::lower::semantic_ops;

use crate::opt::dynamic_witness::{ActualSource, EmitReadSpec, GvnShadowSite, WitnessPass};

use super::key::{
    indirect_deref_needs_clone, is_cse_result_ty, is_pure_non_ptr_scalar_ty,
    is_pure_str_to_bytes_cast, peeled_desc, LoadKey, NativeMapKeyKey, OperandKey, PlaceRoot,
    ProjKey, PureBinOp, PureCastKind, RecvKey, StdReadOp,
};
use super::rewrite::GvnState;

pub(in crate::opt) const FLAG_EXCLUDED: u8 = 1 << 0;
pub(in crate::opt) const FLAG_MUTATED: u8 = 1 << 1;
pub(in crate::opt) const FLAG_WRITTEN: u8 = 1 << 2;
pub(in crate::opt) const FLAG_MOVED: u8 = 1 << 3;
/// Value has at least one use other than `OpKind::Discriminant` / `OpKind::Field` (e.g. `Copy`,
/// `Move`, `Call`, `BorrowView`, terminator). Values without this bit (and without excluded/mutated/
/// written/moved bits) are strictly read-only projection bases.
pub(in crate::opt) const FLAG_NON_PROJ_USE: u8 = 1 << 4;

pub(in crate::opt) type DefsTable = IndexVec<ValueId, Option<(RBlockId, u32)>>;

pub(super) type PendingStores = BTreeMap<(PlaceRoot, Vec<ProjKey>), (usize, TypeId)>;

/// Maximum number of transitive interior sub-object / immutable-borrow values audited for a
/// single indirect `OpKind::Deref(ptr)` before failing closed.
const MAX_INDIRECT_AUDIT_VALUES: usize = 64;

/// Location of a value use recorded in [`IndirectUseIndex`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum IndirectUseLoc {
    PlainOp { bb: RBlockId, idx: u32 },
    TermOrInvoke,
}

/// Compact per-value use index built lazily only when a function has at least two eligible
/// indirect `OpKind::Deref` ops.
pub(super) struct IndirectUseIndex {
    uses: IndexVec<ValueId, Vec<IndirectUseLoc>>,
}

impl IndirectUseIndex {
    /// Returns `None` with zero allocations when `func` has fewer than two eligible indirect
    /// `OpKind::Deref` ops; otherwise collects every value's use sites in one linear pass.
    pub(super) fn build_if_needed(func: &Func, table: &TypeTable) -> Option<Self> {
        let mut indirect_derefs = 0u32;
        'scan: for block in &func.blocks {
            for op in &block.plain_ops {
                if matches!(op.kind, OpKind::Deref(_)) {
                    if let Some(res) = op.result {
                        if indirect_deref_needs_clone(table, func.values[res]).is_some() {
                            indirect_derefs += 1;
                            if indirect_derefs >= 2 {
                                break 'scan;
                            }
                        }
                    }
                }
            }
        }
        if indirect_derefs < 2 {
            return None;
        }
        let mut uses: IndexVec<ValueId, Vec<IndirectUseLoc>> =
            IndexVec::from_elem(Vec::new(), func.values.len());
        for (bb, block) in func.blocks.iter_enumerated() {
            for (idx, op) in block.plain_ops.iter().enumerate() {
                let loc = IndirectUseLoc::PlainOp {
                    bb,
                    idx: idx as u32,
                };
                op.kind.for_each_use(|u| {
                    let list = &mut uses[u];
                    if list.last().copied() != Some(loc) {
                        list.push(loc);
                    }
                });
            }
            let term_loc = IndirectUseLoc::TermOrInvoke;
            if let Some(invoke_op) = block.invoke_op() {
                invoke_op.kind.for_each_use(|u| {
                    let list = &mut uses[u];
                    if list.last().copied() != Some(term_loc) {
                        list.push(term_loc);
                    }
                });
            }
            block.term.for_each_use(|u| {
                let list = &mut uses[u];
                if list.last().copied() != Some(term_loc) {
                    list.push(term_loc);
                }
            });
        }
        Some(Self { uses })
    }
}

/// Audited read-only and deadness summary for one indirect `OpKind::Deref(ptr)` value.
pub(super) enum IndirectDerefAudit {
    /// Value has no live (non-no-op-`Drop`) uses; leave untouched for DCE.
    Unused,
    /// Value (or a transitive interior sub-object / immutable borrow) mutates, moves, or escapes.
    Escaping,
    /// Value and every transitive interior sub-object / immutable borrow is strictly read-only.
    ReadOnly {
        all_uses_in_def_block: bool,
        max_use_idx_in_def_block: u32,
        interior_objs: Vec<ValueId>,
    },
}

/// Stored metadata for a strictly read-only indirect `OpKind::Deref(ptr)` recorded in `loads`.
pub(super) struct IndirectDerefRecord {
    pub(super) def_bb: RBlockId,
    pub(super) merge_epoch: u32,
    pub(super) all_uses_in_def_block: bool,
    pub(super) max_use_idx_in_def_block: u32,
    pub(super) interior_objs: Vec<ValueId>,
}

/// Function-wide reuse state for a recorded read-only indirect `OpKind::Deref(ptr)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum IndirectReuseState {
    /// Already reused by at least one Case 1 read-only `Deref` consumer. May still serve further
    /// Case 1 read-only consumers, but cannot be handed off via Case 2 because it now has
    /// additional uses beyond its original pre-scan range.
    SharedReadOnly,
    /// Already handed off to one Case 2 escaping/mutating `Deref` consumer. Consumed: cannot be
    /// reused by any subsequent Case 1 or Case 2 `Deref`.
    HandedOff,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TrackKind {
    InteriorObj,
    InteriorRef,
}

enum UseAuditStep {
    Leaf,
    Push(ValueId, TrackKind),
    Reject,
}

fn path_uses_val(path: &[Proj], v: ValueId) -> bool {
    path.iter()
        .any(|step| matches!(step, Proj::Index(idx) if *idx == v))
}

fn to_indirect_deref_load_key(key: LoadKey) -> Option<LoadKey> {
    match key {
        LoadKey::Place { root, path, ty } => Some(LoadKey::IndirectDerefPlace { root, path, ty }),
        LoadKey::RawPlace {
            root,
            path,
            ptr_ty,
            ty,
        } => Some(LoadKey::IndirectDerefRawPlace {
            root,
            path,
            ptr_ty,
            ty,
        }),
        _ => None,
    }
}

/// Pre-scans `func` in a single pass to index op definitions and pack moved/mutated/written
/// flags per value (avoiding `DefUse::of`'s full use-count walk and 3 separate bool tables).
pub(in crate::opt) fn scan_defs_and_flags(func: &Func) -> (DefsTable, IndexVec<ValueId, u8>) {
    let n = func.values.len();
    let mut defs: IndexVec<ValueId, Option<(RBlockId, u32)>> = IndexVec::from_elem(None, n);
    let mut flags: IndexVec<ValueId, u8> = IndexVec::from_elem(0, n);
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                if let Some(slot) = defs.get_mut(res) {
                    *slot = Some((block_id, oi as u32));
                }
            }
            if let Some(m) = op.kind.moved() {
                flags[m] |= FLAG_MOVED;
            }
            if !matches!(op.kind, OpKind::Discriminant(_) | OpKind::Field { .. }) {
                op.kind.for_each_use(|u| {
                    flags[u] |= FLAG_NON_PROJ_USE;
                });
            }
            match &op.kind {
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    flags[*base] |= FLAG_EXCLUDED | FLAG_MUTATED | FLAG_WRITTEN;
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable,
                } if !matches!(path.first(), Some(Proj::Deref)) => {
                    flags[*v] |= FLAG_EXCLUDED | FLAG_MUTATED;
                    if *mutable {
                        flags[*v] |= FLAG_WRITTEN;
                    }
                }
                OpKind::RawView {
                    root: Root::Value(v),
                    path,
                    ..
                } if !matches!(path.first(), Some(Proj::Deref)) => {
                    flags[*v] |= FLAG_EXCLUDED | FLAG_MUTATED | FLAG_WRITTEN;
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    flags[*v] |= FLAG_EXCLUDED | FLAG_MUTATED | FLAG_WRITTEN;
                }
                _ => {}
            }
        }
        block.term.for_each_use(|u| {
            flags[u] |= FLAG_NON_PROJ_USE;
        });
    }
    (defs, flags)
}

/// Marks every local [`CellId`] whose address is ever taken by `BorrowView`, `RawView`, or a
/// non-trivial `Drop`. Writes (`CellStore` / `CellAlloc`) to any cell with `addr_taken[c] ==
/// false` cannot alias any pointer or heap object and only invalidate loads rooted at `Cell(c)`.
pub(super) fn scan_addr_taken_cells(func: &Func) -> IndexVec<CellId, bool> {
    let mut addr_taken = IndexVec::from_elem(false, func.cells.len());
    if func.cells.is_empty() {
        return addr_taken;
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } => {
                    addr_taken[*c] = true;
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    addr_taken[*c] = true;
                }
                _ => {}
            }
        }
    }
    addr_taken
}

fn place_root_ty(func: &Func, root: PlaceRoot) -> TypeId {
    match root {
        PlaceRoot::Value(v) => func.values[v].ty,
        PlaceRoot::Cell(c) => func.cells[c].ty,
    }
}

/// Steps `(cur_ty, pending_variant)` across one projection step, rejecting raw-pointer derefs,
/// unions (including transparent wrappers over unions), subslices, and ill-typed steps.
fn step_safe_place_ty(
    table: &TypeTable,
    cur_ty: TypeId,
    pending_variant: Option<u32>,
    step: ProjKey,
) -> Option<(TypeId, Option<u32>)> {
    if table.crosses_transparent_union(cur_ty) {
        return None;
    }
    match step {
        ProjKey::Deref => {
            if pending_variant.is_some() {
                return None;
            }
            match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                Some(TypeKind::Reference { pointee, .. }) => Some((*pointee, None)),
                _ => None,
            }
        }
        ProjKey::Downcast { variant } => {
            if pending_variant.is_some() {
                return None;
            }
            match table.get(cur_ty).map(|d| &d.kind) {
                Some(TypeKind::Adt {
                    kind: AdtKind::Enum { .. },
                    ..
                }) => Some((cur_ty, Some(variant))),
                _ => None,
            }
        }
        ProjKey::Field { field, ty } => {
            let valid_container = match table.get(cur_ty).map(|d| &d.kind) {
                Some(TypeKind::Tuple(_))
                | Some(TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                }) => pending_variant.is_none(),
                Some(TypeKind::Adt {
                    kind: AdtKind::Enum { .. },
                    ..
                }) => pending_variant.is_some(),
                _ => false,
            };
            if !valid_container {
                return None;
            }
            let desc = table.field(cur_ty, pending_variant.map(VariantIdx), FieldIdx(field))?;
            if desc.ty != ty {
                return None;
            }
            Some((ty, None))
        }
        ProjKey::Index(_) | ProjKey::ConstIndex { .. } => {
            if pending_variant.is_some() {
                return None;
            }
            match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                    Some((*element, None))
                }
                _ => None,
            }
        }
        ProjKey::Subslice { .. } => None,
    }
}

/// Normalizes `ProjKey::ConstIndex { offset, from_end: true }` steps on fixed-size arrays
/// `[T; N]` into `from_end: false` (`N - offset`) so front- and back-indexed array places share
/// one canonical key and alias accurately.
pub(in crate::opt) fn normalize_place_path(
    func: &Func,
    table: &TypeTable,
    root: PlaceRoot,
    path: &mut [ProjKey],
) {
    let mut cur_ty = place_root_ty(func, root);
    let mut pending_variant: Option<u32> = None;
    for step in path.iter_mut() {
        if let ProjKey::ConstIndex {
            offset,
            from_end: true,
        } = *step
        {
            if pending_variant.is_none() && !table.crosses_transparent_union(cur_ty) {
                if let Some(TypeKind::Array { length, .. }) =
                    peeled_desc(table, cur_ty).map(|d| &d.kind)
                {
                    if offset >= 1 && offset <= *length {
                        *step = ProjKey::ConstIndex {
                            offset: *length - offset,
                            from_end: false,
                        };
                    }
                }
            }
        }
        let Some((next_ty, next_var)) = step_safe_place_ty(table, cur_ty, pending_variant, *step)
        else {
            break;
        };
        cur_ty = next_ty;
        pending_variant = next_var;
    }
}

/// Resolves the target [`TypeId`] of `(root, path)` iff every step traverses only safe references
/// and non-union aggregates with no dangling downcast.
fn safe_place_target_ty(
    func: &Func,
    table: &TypeTable,
    root: PlaceRoot,
    path: &[ProjKey],
) -> Option<TypeId> {
    let mut cur_ty = place_root_ty(func, root);
    let mut pending_variant: Option<u32> = None;
    for &step in path {
        let (next_ty, next_var) = step_safe_place_ty(table, cur_ty, pending_variant, step)?;
        cur_ty = next_ty;
        pending_variant = next_var;
    }
    if pending_variant.is_some() || table.crosses_transparent_union(cur_ty) {
        return None;
    }
    Some(cur_ty)
}

/// Returns `true` iff every step of `(root, path)` traverses only safe references and non-union
/// aggregates AND every `ProjKey::Deref` traverses a mutable (`&mut`) reference (never `&` or raw
/// pointer), ensuring a `&mut` borrow of `(root, path)` is sound and well-typed.
pub(super) fn path_all_derefs_mutable(
    func: &Func,
    table: &TypeTable,
    root: PlaceRoot,
    path: &[ProjKey],
) -> bool {
    let mut cur_ty = place_root_ty(func, root);
    let mut pending_variant: Option<u32> = None;
    for &step in path {
        if table.crosses_transparent_union(cur_ty) {
            return false;
        }
        if step == ProjKey::Deref {
            if pending_variant.is_some() {
                return false;
            }
            match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                Some(TypeKind::Reference {
                    mutable: true,
                    pointee,
                }) => {
                    cur_ty = *pointee;
                    continue;
                }
                _ => return false,
            }
        }
        let Some((next_ty, next_var)) = step_safe_place_ty(table, cur_ty, pending_variant, step)
        else {
            return false;
        };
        cur_ty = next_ty;
        pending_variant = next_var;
    }
    pending_variant.is_none() && !table.crosses_transparent_union(cur_ty)
}

/// If `ty` is a slice reference (`&[T]` or `&mut [T]`), returns its peeled element type `T`.
pub(super) fn slice_elem_ty(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let TypeKind::Reference { pointee, .. } = &peeled_desc(table, ty)?.kind else {
        return None;
    };
    let TypeKind::Slice(elem) = &peeled_desc(table, *pointee)?.kind else {
        return None;
    };
    Some(table.peeled(*elem))
}

/// Returns `true` iff every step of `(root, path)` traverses only safe references and non-union
/// aggregates.
pub(in crate::opt) fn is_safe_ref_place(
    func: &Func,
    table: &TypeTable,
    root: PlaceRoot,
    path: &[ProjKey],
) -> bool {
    safe_place_target_ty(func, table, root, path).is_some()
}

fn def_kind_in<'f>(func: &'f Func, defs: &DefsTable, v: ValueId) -> Option<&'f OpKind> {
    let (block, idx) = defs.get(v).copied().flatten()?;
    func.blocks.get(block)?.op(idx as usize).map(|op| &op.kind)
}

fn proj_to_key(proj: Proj) -> ProjKey {
    match proj {
        Proj::Deref => ProjKey::Deref,
        Proj::Field { field, ty } => ProjKey::Field { field, ty },
        Proj::Index(idx) => ProjKey::Index(OperandKey::Val(idx)),
        Proj::ConstantIndex {
            offset, from_end, ..
        } => ProjKey::ConstIndex { offset, from_end },
        Proj::Subslice { from, to, from_end } => ProjKey::Subslice { from, to, from_end },
        Proj::Downcast { variant } => ProjKey::Downcast { variant },
    }
}

fn is_freeze_and_non_union_leaf(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    desc.js.is_freeze
        && !table.crosses_transparent_union(ty)
        && !matches!(
            desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            } | TypeKind::Opaque
                | TypeKind::Foreign(_)
        )
}

/// Fail-closed check for whether a `!Freeze` struct `desc` may itself be an `UnsafeCell` or
/// interior-mutability wrapper (as opposed to an ordinary multi-field struct containing a sibling
/// `!Freeze` field such as `RefCell`).
fn is_unsafe_cell_like_struct(
    table: &TypeTable,
    interns: Option<&Interns>,
    desc: &TypeDescriptor,
    field_ty: TypeId,
    field_count: usize,
) -> bool {
    if desc.js.is_freeze {
        return false;
    }
    if desc.js.transparent.is_some()
        || desc.boundary_kind() == BoundaryKind::Opaque
        || matches!(
            desc.candidate(),
            RepresentationCandidate::RefCell
                | RepresentationCandidate::Mutex
                | RepresentationCandidate::RwLock
        )
        || interns.is_some_and(|i| is_unsafe_cell_descriptor(desc, i))
    {
        return true;
    }
    // A 1-field `!Freeze` struct whose sole field is `Freeze` can only be `UnsafeCell` (or a
    // synthetic descriptor missing `is_freeze`); without `interns`, fail closed on any 1-field
    // `!Freeze` struct so synthetic `UnsafeCell<NonFreeze>` descriptors without `transparent`
    // are also rejected.
    field_count <= 1 && (interns.is_none() || table.is_freeze(field_ty))
}

fn shared_ref_pointee_unpeeled(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    if table.crosses_transparent_union(ty) {
        return None;
    }
    let desc = table.get(ty)?;
    let ref_desc = if desc.js.transparent.is_some() {
        if !desc.js.is_freeze {
            return None;
        }
        peeled_desc(table, ty)?
    } else {
        desc
    };
    match ref_desc.kind {
        TypeKind::Reference {
            mutable: false,
            pointee,
        } => Some(pointee),
        _ => None,
    }
}

fn is_shared_array_to_slice_coercion(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let (Some(from_pt), Some(to_pt)) = (
        shared_ref_pointee_unpeeled(table, from),
        shared_ref_pointee_unpeeled(table, to),
    ) else {
        return false;
    };
    if table.crosses_transparent_union(from_pt) || table.crosses_transparent_union(to_pt) {
        return false;
    }
    match (
        table.get(from_pt).map(|d| &d.kind),
        table.get(to_pt).map(|d| &d.kind),
    ) {
        (Some(TypeKind::Array { element: a, .. }), Some(TypeKind::Slice(b))) => a == b,
        _ => false,
    }
}

#[derive(Clone, Copy)]
struct FreezeReadCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    defs: &'a DefsTable,
    val_flags: &'a IndexVec<ValueId, u8>,
}

/// Resolves `Copy`/`Move`, uncollapsed immutable `BorrowView`, safe shared-ref casts, and indirect
/// aggregate `Deref`/`Field` bases back to the underlying shared-reference SSA value and
/// canonical path starting with `ProjKey::Deref`.
///
/// Soundness: under Rust NLL, an arbitrary `&T` returned by a call (such as `Vec::deref(&*v)` on
/// `&mut Vec<T>` or `RefCell::borrow()`), loaded from mutable storage, or merged at a non-entry
/// block parameter can end its borrow before a later mutation to the same bytes. Therefore this
/// resolver ONLY accepts roots whose shared-borrow provenance traces strictly to a function entry
/// parameter (`bb0`), a `'static` `Const`, or a verified shared-ref projection/deref (`Field`,
/// `Deref`, `RcDeref`/`NativeRcDeref`, `VecAsSlice`/`NativeVecAsSlice`, `StringAsStr`/
/// `NativeStrAsStr`, immutable `NativeMap::SlotReadRef`) rooted at one.
fn resolve_freeze_shared_root(
    cx: FreezeReadCx<'_>,
    root: PlaceRoot,
    path: &[ProjKey],
    depth: u8,
) -> Option<(ValueId, Option<Vec<ProjKey>>)> {
    if depth > 4 {
        return None;
    }
    let PlaceRoot::Value(mut cur_v) = root else {
        return None;
    };
    let mut owned_path: Option<Vec<ProjKey>> = None;

    for _ in 0..16 {
        if (cx.val_flags[cur_v] & FLAG_MUTATED) != 0 {
            return None;
        }
        let cur_path = owned_path.as_deref().unwrap_or(path);
        let starts_with_deref = cur_path.first() == Some(&ProjKey::Deref);
        match def_kind_in(cx.func, cx.defs, cur_v) {
            Some(OpKind::Copy(src) | OpKind::Move(src))
                if cx.func.values[*src].ty == cx.func.values[cur_v].ty =>
            {
                cur_v = *src;
            }
            Some(OpKind::RawView { .. }) => return None,
            Some(OpKind::BorrowView {
                root: br,
                path: bp,
                mutable: false,
            }) => {
                if !starts_with_deref {
                    return None;
                }
                let Root::Value(inner) = *br else {
                    return None;
                };
                let mut merged = Vec::with_capacity(bp.len() + cur_path.len() - 1);
                merged.extend(bp.iter().copied().map(proj_to_key));
                merged.extend_from_slice(&cur_path[1..]);
                cur_v = inner;
                owned_path = Some(merged);
            }
            Some(OpKind::BorrowView { mutable: true, .. }) => return None,
            Some(OpKind::Cast {
                kind,
                v: src,
                from,
                to,
            }) if starts_with_deref => {
                if (*kind == CastKind::Subtype
                    && shared_ref_pointee_unpeeled(cx.table, *from).is_some())
                    || (*kind == CastKind::PointerCoercion
                        && is_shared_array_to_slice_coercion(cx.table, *from, *to))
                {
                    cur_v = *src;
                } else if is_pure_str_to_bytes_cast(cx.table, *kind, *from, *to)
                    && shared_ref_pointee_unpeeled(cx.table, *to).is_some()
                    && is_caller_rooted_shared_ref(cx, *src, depth + 1)
                {
                    return Some((cur_v, owned_path));
                } else {
                    return None;
                }
            }
            Some(OpKind::Deref(ptr)) if !starts_with_deref => {
                let mut merged = Vec::with_capacity(cur_path.len() + 1);
                merged.push(ProjKey::Deref);
                merged.extend_from_slice(cur_path);
                cur_v = *ptr;
                owned_path = Some(merged);
            }
            Some(OpKind::Field {
                base,
                variant,
                field,
            }) if !starts_with_deref => {
                let extra = if variant.is_some() { 2 } else { 1 };
                let mut merged = Vec::with_capacity(cur_path.len() + extra);
                if let Some(v) = variant {
                    merged.push(ProjKey::Downcast { variant: *v });
                }
                merged.push(ProjKey::Field {
                    field: *field,
                    ty: cx.func.values[cur_v].ty,
                });
                merged.extend_from_slice(cur_path);
                cur_v = *base;
                owned_path = Some(merged);
            }
            _ => break,
        }
    }
    if !is_caller_rooted_shared_ref(cx, cur_v, depth) {
        return None;
    }
    Some((cur_v, owned_path))
}

/// Returns `true` iff `cur_v` is a shared reference (`&T`) whose borrow lifetime is guaranteed to
/// outlive the entire function body (either a `bb0` entry parameter, a `'static` `Const`, or a
/// verified shared-ref derivation from one without crossing `&mut`, raw pointers, `UnsafeCell`,
/// unions, local cells, arbitrary calls, or non-entry phis).
fn is_caller_rooted_shared_ref(cx: FreezeReadCx<'_>, cur_v: ValueId, depth: u8) -> bool {
    if depth > 4 || (cx.val_flags[cur_v] & FLAG_MUTATED) != 0 {
        return false;
    }
    if shared_ref_pointee_unpeeled(cx.table, cx.func.values[cur_v].ty).is_none() {
        return false;
    }
    match def_kind_in(cx.func, cx.defs, cur_v) {
        None => cx.func.blocks[RBlockId(0)].params.contains(&cur_v),
        Some(OpKind::Const(_)) => true,
        Some(OpKind::Copy(src) | OpKind::Move(src))
            if cx.func.values[*src].ty == cx.func.values[cur_v].ty =>
        {
            is_caller_rooted_shared_ref(cx, *src, depth + 1)
        }
        Some(OpKind::Cast {
            kind,
            v: src,
            from,
            to,
        }) => {
            ((*kind == CastKind::Subtype && shared_ref_pointee_unpeeled(cx.table, *from).is_some())
                || (*kind == CastKind::PointerCoercion
                    && is_shared_array_to_slice_coercion(cx.table, *from, *to))
                || (is_pure_str_to_bytes_cast(cx.table, *kind, *from, *to)
                    && shared_ref_pointee_unpeeled(cx.table, *to).is_some()))
                && is_caller_rooted_shared_ref(cx, *src, depth + 1)
        }
        Some(OpKind::BorrowView {
            root: Root::Value(inner),
            path,
            mutable: false,
        }) => {
            let Some(pointee) = shared_ref_pointee_unpeeled(cx.table, cx.func.values[cur_v].ty)
            else {
                return false;
            };
            let proj_keys: Vec<ProjKey> = path.iter().copied().map(proj_to_key).collect();
            is_shared_read_place_path_at(
                cx,
                PlaceRoot::Value(*inner),
                &proj_keys,
                pointee,
                depth + 1,
            )
        }
        Some(OpKind::Deref(ptr)) => is_shared_read_place_path_at(
            cx,
            PlaceRoot::Value(*ptr),
            &[ProjKey::Deref],
            cx.func.values[cur_v].ty,
            depth + 1,
        ),
        Some(OpKind::Field {
            base,
            variant,
            field,
        }) => {
            field_step_is_freeze_safe(cx, *base, *variant, *field, cx.func.values[cur_v].ty)
                && is_caller_rooted_container_val(cx, *base, depth + 1)
        }
        Some(OpKind::Call {
            semantic:
                CallSemantic::Standard(StandardOperation::RcDeref | StandardOperation::NativeRcDeref),
            args,
            ..
        }) if args.len() == 1 => {
            let rc_ref = args[0];
            shared_ref_pointee_unpeeled(cx.table, cx.func.values[rc_ref].ty).is_some_and(|rc_ty| {
                is_shared_rc_slot_place_at(
                    cx,
                    PlaceRoot::Value(rc_ref),
                    &[ProjKey::Deref],
                    rc_ty,
                    depth + 1,
                )
            })
        }
        Some(OpKind::Call {
            semantic:
                CallSemantic::Standard(
                    StandardOperation::VecAsSlice
                    | StandardOperation::NativeVecAsSlice
                    | StandardOperation::StringAsStr
                    | StandardOperation::NativeStrAsStr,
                ),
            args,
            ..
        }) if args.len() == 1 => {
            let recv_ref = args[0];
            shared_ref_pointee_unpeeled(cx.table, cx.func.values[recv_ref].ty).is_some_and(
                |container_ty| {
                    is_shared_read_place_path_at(
                        cx,
                        PlaceRoot::Value(recv_ref),
                        &[ProjKey::Deref],
                        container_ty,
                        depth + 1,
                    )
                },
            )
        }
        Some(OpKind::NativeVec(nv))
            if matches!(nv.action, crate::jir::repr::NativeVecAction::AsSlice { .. }) =>
        {
            if let crate::jir::repr::NativeVecAction::AsSlice { vec: recv_ref } = nv.action {
                shared_ref_pointee_unpeeled(cx.table, cx.func.values[recv_ref].ty).is_some_and(
                    |container_ty| {
                        is_shared_read_place_path_at(
                            cx,
                            PlaceRoot::Value(recv_ref),
                            &[ProjKey::Deref],
                            container_ty,
                            depth + 1,
                        )
                    },
                )
            } else {
                false
            }
        }
        Some(OpKind::SoaVec(soa))
            if matches!(soa.action, crate::jir::repr::SoaVecAction::AsSlice { .. }) =>
        {
            if let crate::jir::repr::SoaVecAction::AsSlice { vec: recv_ref } = soa.action {
                shared_ref_pointee_unpeeled(cx.table, cx.func.values[recv_ref].ty).is_some_and(
                    |container_ty| {
                        is_shared_read_place_path_at(
                            cx,
                            PlaceRoot::Value(recv_ref),
                            &[ProjKey::Deref],
                            container_ty,
                            depth + 1,
                        )
                    },
                )
            } else {
                false
            }
        }
        Some(OpKind::NativeMap(nm)) => match &nm.action {
            crate::jir::repr::NativeMapAction::SlotReadRef {
                map,
                mutable: false,
                ..
            } => shared_ref_pointee_unpeeled(cx.table, cx.func.values[*map].ty).is_some_and(
                |map_ty| {
                    is_shared_read_place_path_at(
                        cx,
                        PlaceRoot::Value(*map),
                        &[ProjKey::Deref],
                        map_ty,
                        depth + 1,
                    )
                },
            ),
            _ => false,
        },
        Some(OpKind::NativeRc(rc)) => match rc.action {
            mires_jir_ssa::repr::NativeRcAction::Deref { recv } => {
                shared_ref_pointee_unpeeled(cx.table, cx.func.values[recv].ty).is_some_and(
                    |rc_ty| {
                        is_shared_rc_slot_place_at(
                            cx,
                            PlaceRoot::Value(recv),
                            &[ProjKey::Deref],
                            rc_ty,
                            depth + 1,
                        )
                    },
                )
            }
            _ => false,
        },
        _ => false,
    }
}

/// Checks whether a single `Field` step out of `base` does not cross an `UnsafeCell` or union.
fn field_step_is_freeze_safe(
    cx: FreezeReadCx<'_>,
    base: ValueId,
    variant: Option<u32>,
    field: u32,
    field_ty: TypeId,
) -> bool {
    let base_ty = cx.func.values[base].ty;
    if cx.table.crosses_transparent_union(base_ty) {
        return false;
    }
    let Some(desc) = cx.table.get(base_ty) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Tuple(_) => {
            if variant.is_some() {
                return false;
            }
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            if variant.is_some()
                || is_unsafe_cell_like_struct(cx.table, cx.interns, desc, field_ty, fields.len())
            {
                return false;
            }
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } => {
            if variant.is_none() || desc.js.transparent.is_some() {
                return false;
            }
        }
        _ => return false,
    }
    cx.table
        .field(base_ty, variant.map(VariantIdx), FieldIdx(field))
        .is_some_and(|fdesc| fdesc.ty == field_ty)
}

/// Returns `true` iff `val` is an unmutated by-value aggregate originating strictly from a caller
/// `bb0` parameter, a `'static` `Const`, or a caller-rooted shared deref — so any `&'a T` field
/// extracted from `val` carries a caller-outliving lifetime `'a`.
fn is_caller_rooted_container_val(cx: FreezeReadCx<'_>, val: ValueId, depth: u8) -> bool {
    if depth > 4 || (cx.val_flags[val] & FLAG_MUTATED) != 0 {
        return false;
    }
    match def_kind_in(cx.func, cx.defs, val) {
        None => cx.func.blocks[RBlockId(0)].params.contains(&val),
        Some(OpKind::Const(_)) => true,
        Some(OpKind::Copy(src) | OpKind::Move(src))
            if cx.func.values[*src].ty == cx.func.values[val].ty =>
        {
            is_caller_rooted_container_val(cx, *src, depth + 1)
        }
        Some(OpKind::Deref(ptr)) => is_shared_read_place_path_at(
            cx,
            PlaceRoot::Value(*ptr),
            &[ProjKey::Deref],
            cx.func.values[val].ty,
            depth + 1,
        ),
        Some(OpKind::Field {
            base,
            variant,
            field,
        }) => {
            field_step_is_freeze_safe(cx, *base, *variant, *field, cx.func.values[val].ty)
                && is_caller_rooted_container_val(cx, *base, depth + 1)
        }
        _ => false,
    }
}

/// Returns `true` iff reading `(root, path)` of type `loaded_ty` traverses ONLY safe shared Rust
/// references (`&T`, `mutable: false`, never `&mut`, never raw pointers, never local `Cell`
/// roots, never `Union`s, and never crossing an `UnsafeCell` / `!Freeze`-transparent wrapper)
/// rooted at a caller-outliving parameter or `'static` constant, and loads a `Freeze` type
/// (`table.is_freeze(loaded_ty) == true`).
///
/// Soundness: under Rust's aliasing and `core::marker::Freeze` rules, a caller-supplied shared
/// `&'a T` (or `'static` constant) remains live for the entire function call, so no byte reachable
/// from `&T` outside an `UnsafeCell` may be mutated by any call, store, or unrelated `&mut`
/// reference — including `Freeze` fields of `!Freeze` structs that carry sibling `RefCell`/`Cell`
/// fields.
#[expect(
    clippy::too_many_arguments,
    reason = "shared GVN/LICM Freeze + shared-reference soundness proof over a canonical place"
)]
pub(in crate::opt) fn is_freeze_shared_read_place(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    defs: &DefsTable,
    val_flags: &IndexVec<ValueId, u8>,
    root: PlaceRoot,
    path: &[ProjKey],
    loaded_ty: TypeId,
) -> bool {
    if !is_freeze_and_non_union_leaf(table, loaded_ty) {
        return false;
    }
    is_shared_read_place_path_at(
        FreezeReadCx {
            func,
            table,
            interns,
            defs,
            val_flags,
        },
        root,
        path,
        loaded_ty,
        0,
    )
}

/// Returns `true` iff `(root, path)` reaches a `RepresentationCandidate::Rc` slot strictly
/// through caller-rooted live shared references without crossing any `UnsafeCell` or union. While
/// the shared borrow is live, the `Rc` pointer slot itself cannot be overwritten (even if `Rc<T>`
/// is marked `!Freeze` due to its interior refcount cell), so `Rc::deref` returns a stable `&T`.
fn is_shared_rc_slot_place(
    cx: FreezeReadCx<'_>,
    root: PlaceRoot,
    path: &[ProjKey],
    rc_ty: TypeId,
) -> bool {
    is_shared_rc_slot_place_at(cx, root, path, rc_ty, 0)
}

fn is_shared_rc_slot_place_at(
    cx: FreezeReadCx<'_>,
    root: PlaceRoot,
    path: &[ProjKey],
    rc_ty: TypeId,
    depth: u8,
) -> bool {
    let Some(desc) = cx.table.get(cx.table.peeled(rc_ty)) else {
        return false;
    };
    desc.candidate() == RepresentationCandidate::Rc
        && !cx.table.crosses_transparent_union(rc_ty)
        && is_shared_read_place_path_at(cx, root, path, rc_ty, depth)
}

fn is_shared_read_place_path_at(
    cx: FreezeReadCx<'_>,
    root: PlaceRoot,
    path: &[ProjKey],
    loaded_ty: TypeId,
    depth: u8,
) -> bool {
    let table = cx.table;
    let interns = cx.interns;
    let func = cx.func;
    let Some((cur_v, owned_path)) = resolve_freeze_shared_root(cx, root, path, depth) else {
        return false;
    };
    let final_path = owned_path.as_deref().unwrap_or(path);
    if final_path.first() != Some(&ProjKey::Deref) {
        return false;
    }

    let mut cur_ty = func.values[cur_v].ty;
    let mut pending_variant: Option<u32> = None;
    let mut saw_shared_deref = false;
    for &step in final_path {
        let Some(desc) = table.get(cur_ty) else {
            return false;
        };
        if table.crosses_transparent_union(cur_ty) {
            return false;
        }
        match step {
            ProjKey::Deref => {
                if pending_variant.is_some() {
                    return false;
                }
                let Some(pointee) = shared_ref_pointee_unpeeled(table, cur_ty) else {
                    return false;
                };
                saw_shared_deref = true;
                cur_ty = pointee;
            }
            ProjKey::Downcast { variant } => {
                if pending_variant.is_some()
                    || desc.js.transparent.is_some()
                    || !matches!(
                        desc.kind,
                        TypeKind::Adt {
                            kind: AdtKind::Enum { .. },
                            ..
                        }
                    )
                {
                    return false;
                }
                pending_variant = Some(variant);
            }
            ProjKey::Field { field, ty } => {
                match &desc.kind {
                    TypeKind::Tuple(_) => {
                        if pending_variant.is_some() {
                            return false;
                        }
                    }
                    TypeKind::Adt {
                        kind: AdtKind::Struct { fields, .. },
                        ..
                    } => {
                        if pending_variant.is_some()
                            || is_unsafe_cell_like_struct(table, interns, desc, ty, fields.len())
                        {
                            return false;
                        }
                    }
                    TypeKind::Adt {
                        kind: AdtKind::Enum { .. },
                        ..
                    } => {
                        if pending_variant.is_none() {
                            return false;
                        }
                    }
                    _ => return false,
                }
                let Some(fdesc) =
                    table.field(cur_ty, pending_variant.map(VariantIdx), FieldIdx(field))
                else {
                    return false;
                };
                if fdesc.ty != ty {
                    return false;
                }
                cur_ty = ty;
                pending_variant = None;
            }
            ProjKey::Index(_) | ProjKey::ConstIndex { .. } => {
                if pending_variant.is_some() {
                    return false;
                }
                let seq_desc = if desc.js.transparent.is_some() {
                    if !desc.js.is_freeze {
                        return false;
                    }
                    let Some(peeled) = peeled_desc(table, cur_ty) else {
                        return false;
                    };
                    peeled
                } else {
                    desc
                };
                let (TypeKind::Array { element, .. } | TypeKind::Slice(element)) = seq_desc.kind
                else {
                    return false;
                };
                cur_ty = element;
            }
            ProjKey::Subslice { .. } => return false,
        }
    }
    saw_shared_deref && pending_variant.is_none() && cur_ty == loaded_ty
}

fn recv_is_freeze_shared_read(cx: FreezeReadCx<'_>, std_op: StdReadOp, recv: &RecvKey) -> bool {
    if !std_op.is_shared_ref_read() {
        return false;
    }
    match recv {
        RecvKey::Val(v) => {
            let Some(pointee) = shared_ref_pointee_unpeeled(cx.table, cx.func.values[*v].ty) else {
                return false;
            };
            is_freeze_shared_read_place(
                cx.func,
                cx.table,
                cx.interns,
                cx.defs,
                cx.val_flags,
                PlaceRoot::Value(*v),
                &[ProjKey::Deref],
                pointee,
            ) || (std_op == StdReadOp::RcDeref
                && is_shared_rc_slot_place(cx, PlaceRoot::Value(*v), &[ProjKey::Deref], pointee))
        }
        RecvKey::Place { root, path } => {
            let Some(target_ty) = safe_place_target_ty(cx.func, cx.table, *root, path) else {
                return false;
            };
            is_freeze_shared_read_place(
                cx.func,
                cx.table,
                cx.interns,
                cx.defs,
                cx.val_flags,
                *root,
                path,
                target_ty,
            ) || (std_op == StdReadOp::RcDeref
                && is_shared_rc_slot_place(cx, *root, path, target_ty))
        }
    }
}

fn native_map_recv_is_freeze_shared(cx: FreezeReadCx<'_>, recv: &RecvKey) -> bool {
    match recv {
        RecvKey::Val(v) => {
            let Some(pointee) = shared_ref_pointee_unpeeled(cx.table, cx.func.values[*v].ty) else {
                return false;
            };
            is_freeze_shared_read_place(
                cx.func,
                cx.table,
                cx.interns,
                cx.defs,
                cx.val_flags,
                PlaceRoot::Value(*v),
                &[ProjKey::Deref],
                pointee,
            )
        }
        RecvKey::Place { root, path } => {
            let Some(target_ty) = safe_place_target_ty(cx.func, cx.table, *root, path) else {
                return false;
            };
            is_freeze_shared_read_place(
                cx.func,
                cx.table,
                cx.interns,
                cx.defs,
                cx.val_flags,
                *root,
                path,
                target_ty,
            )
        }
    }
}

/// Returns `true` iff a `NativeMap` lookup key is either a pure scalar SSA value or a live shared
/// `Freeze` reference (`&str`, `&String`, `&[u8]`, `&[u16]`, `&Vec<u8>`, `&Vec<u16>`) whose
/// pointed-to bytes cannot be mutated while the reference is live.
fn native_map_key_is_freeze_or_scalar(cx: FreezeReadCx<'_>, key: NativeMapKeyKey) -> bool {
    match key {
        NativeMapKeyKey::Direct { .. } | NativeMapKeyKey::PackedPair { .. } => true,
        NativeMapKeyKey::StrRef { val }
        | NativeMapKeyKey::OwnedString { val }
        | NativeMapKeyKey::U16SliceRef { val }
        | NativeMapKeyKey::OwnedU16Vec { val }
        | NativeMapKeyKey::U8SliceRef { val }
        | NativeMapKeyKey::OwnedU8Vec { val } => match val {
            OperandKey::Const { .. } => true,
            OperandKey::Val(v) => {
                let Some(pointee) = shared_ref_pointee_unpeeled(cx.table, cx.func.values[v].ty)
                else {
                    return false;
                };
                is_freeze_shared_read_place(
                    cx.func,
                    cx.table,
                    cx.interns,
                    cx.defs,
                    cx.val_flags,
                    PlaceRoot::Value(v),
                    &[ProjKey::Deref],
                    pointee,
                )
            }
        },
    }
}

fn thin_borrow_is_freeze_shared(
    cx: FreezeReadCx<'_>,
    root: PlaceRoot,
    path: &[ProjKey],
    ref_ty: TypeId,
) -> bool {
    shared_ref_pointee_unpeeled(cx.table, ref_ty).is_some_and(|pointee| {
        is_freeze_shared_read_place(
            cx.func,
            cx.table,
            cx.interns,
            cx.defs,
            cx.val_flags,
            root,
            path,
            pointee,
        ) || is_shared_rc_slot_place(cx, root, path, pointee)
    })
}

fn is_dse_const_path(path: &[ProjKey]) -> bool {
    path.iter().all(|step| {
        matches!(
            step,
            ProjKey::Deref
                | ProjKey::Field { .. }
                | ProjKey::ConstIndex { .. }
                | ProjKey::Downcast { .. }
        )
    })
}

#[inline]
fn is_non_opaque_ty(table: &TypeTable, ty: TypeId) -> bool {
    table.get(ty).is_some_and(|d| {
        !matches!(
            d.kind,
            TypeKind::Opaque
                | TypeKind::Adt {
                    kind: AdtKind::Opaque,
                    ..
                }
        )
    })
}

/// Returns `true` ONLY when `place_a` and `place_b` are mathematically guaranteed to refer to
/// disjoint memory locations:
/// 1. Identical `PlaceRoot`.
/// 2. Identical safe non-union, non-raw-pointer prefix `0..k`.
/// 3. Distinct non-union struct/tuple/same-downcast-enum `Field` OR distinct `ConstIndex`
///    (same `from_end` polarity, different `offset`) on an `Array`/`Slice` at step `k`.
/// 4. No `ProjKey::Deref` in either remaining suffix `k + 1..` (preventing aliasing through
///    disjoint pointer fields that point to the same target memory).
pub(in crate::opt) fn places_provably_disjoint(
    func: &Func,
    table: &TypeTable,
    root_a: PlaceRoot,
    path_a: &[ProjKey],
    root_b: PlaceRoot,
    path_b: &[ProjKey],
) -> bool {
    if root_a != root_b {
        return matches!((root_a, root_b), (PlaceRoot::Cell(_), PlaceRoot::Cell(_)))
            && !path_a.contains(&ProjKey::Deref)
            && !path_b.contains(&ProjKey::Deref);
    }
    let mut cur_ty = place_root_ty(func, root_a);
    let mut pending_variant: Option<u32> = None;
    let common_len = path_a.len().min(path_b.len());
    for k in 0..common_len {
        let step_a = path_a[k];
        let step_b = path_b[k];
        if step_a == step_b {
            let Some((next_ty, next_var)) =
                step_safe_place_ty(table, cur_ty, pending_variant, step_a)
            else {
                return false;
            };
            cur_ty = next_ty;
            pending_variant = next_var;
            continue;
        }
        // Divergence at step `k`: reject any trailing pointer dereference in either suffix.
        if path_a[k + 1..].contains(&ProjKey::Deref) || path_b[k + 1..].contains(&ProjKey::Deref) {
            return false;
        }
        if table.crosses_transparent_union(cur_ty) {
            return false;
        }
        return match (step_a, step_b) {
            (ProjKey::Field { field: fa, .. }, ProjKey::Field { field: fb, .. }) if fa != fb => {
                match table.get(cur_ty).map(|d| &d.kind) {
                    Some(TypeKind::Tuple(_))
                    | Some(TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    }) => pending_variant.is_none(),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Enum { .. },
                        ..
                    }) => pending_variant.is_some(),
                    _ => false,
                }
            }
            (
                ProjKey::ConstIndex {
                    offset: oa,
                    from_end: fa,
                },
                ProjKey::ConstIndex {
                    offset: ob,
                    from_end: fb,
                },
            ) if fa == fb && oa != ob => {
                pending_variant.is_none()
                    && matches!(
                        peeled_desc(table, cur_ty).map(|d| &d.kind),
                        Some(TypeKind::Array { .. } | TypeKind::Slice(_))
                    )
            }
            _ => false,
        };
    }
    false
}

/// Soundness check: returns `true` if `op` may mutate memory or observe a barrier that
/// invalidates cached loads in Table 2.
pub(in crate::opt) fn may_mutate_memory(
    op: &Op,
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
) -> bool {
    let fx = op.kind.effects();
    if !fx.may_mutate_memory() {
        return false;
    }
    if !fx.needs_context_refinement() {
        return true;
    }
    let is_read_only_callee = |link_name| {
        interns
            .zip(effects)
            .and_then(|(i, e)| e.callee(i, link_name))
            .is_some_and(|summary| summary.purity <= Purity::Read)
    };
    match &op.kind {
        OpKind::Drop { glue, .. } => match glue {
            DropGlue::None => false,
            DropGlue::Direct(target) => !is_read_only_callee(target.link_name),
            DropGlue::Dynamic => true,
        },

        OpKind::Intrinsic { name, .. } => !interns
            .and_then(|i| i.str(*name))
            .is_some_and(is_readonly_intrinsic),

        OpKind::Call {
            callee,
            semantic,
            args,
            ..
        } => match semantic {
            CallSemantic::Host(_) => !interns.is_some_and(|i| {
                classify_pure_js_string_op(func, table, i, semantic, args, op.result).is_some()
            }),
            CallSemantic::GlobalAllocator => true,
            CallSemantic::Standard(std_op) => {
                if matches!(
                    std_op,
                    StandardOperation::StrLen
                        | StandardOperation::StrIsAscii
                        | StandardOperation::NativeVecCapacity
                        | StandardOperation::NativeVecAsPtr
                        | StandardOperation::NativeVecAsMutPtr
                        | StandardOperation::NativeVecAsSlice
                        | StandardOperation::NativeVecAsMutSlice
                        | StandardOperation::NativeStrLen
                        | StandardOperation::NativeStrCapacity
                        | StandardOperation::NativeStrAsStr
                        | StandardOperation::RcDeref
                        | StandardOperation::NativeRcDeref
                ) || std_op.is_type_id_cmp()
                {
                    return false;
                }
                !semantic_ops::call_effect_mask(*std_op, Some(table), func, op.result, args)
                    .is_some_and(|mask| !mask.writes_heap())
            }
            CallSemantic::Ordinary | CallSemantic::RawParts => match callee {
                RCallee::Nop => false,
                RCallee::Direct { link_name, .. } => !is_read_only_callee(*link_name),
                RCallee::Indirect { .. }
                | RCallee::Virtual { .. }
                | RCallee::Foreign { .. }
                | RCallee::Runtime { .. } => true,
            },
        },

        // `OpKind::Host` and any future context-refinable op fail closed.
        _ => true,
    }
}

/// Strictly non-mutating, non-volatile, non-atomic compiler intrinsics.
fn is_readonly_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "ctlz"
            | "ctlz_nonzero"
            | "cttz"
            | "cttz_nonzero"
            | "ctpop"
            | "bswap"
            | "bitreverse"
            | "rotate_left"
            | "rotate_right"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "saturating_add"
            | "saturating_sub"
            | "integer_min"
            | "integer_max"
            | "unchecked_add"
            | "unchecked_sub"
            | "unchecked_mul"
            | "unchecked_shl"
            | "unchecked_shr"
            | "disjoint_bitor"
            | "add_with_overflow"
            | "sub_with_overflow"
            | "mul_with_overflow"
            | "exact_div"
            | "offset"
            | "arith_offset"
            | "ptr_offset_from"
            | "ptr_offset_from_unsigned"
            | "ptr_metadata"
            | "ptr_mask"
            | "aggregate_raw_ptr"
            | "size_of"
            | "min_align_of"
            | "align_of"
            | "likely"
            | "unlikely"
            | "assume"
            | "transmute"
            | "transmute_unchecked"
            | "slice_get_unchecked"
            | "read_via_copy"
            | "fabsf32"
            | "fabsf64"
            | "sqrtf32"
            | "sqrtf64"
            | "sinf32"
            | "sinf64"
            | "cosf32"
            | "cosf64"
            | "expf32"
            | "expf64"
            | "exp2f32"
            | "exp2f64"
            | "logf32"
            | "logf64"
            | "log2f32"
            | "log2f64"
            | "log10f32"
            | "log10f64"
            | "powf32"
            | "powf64"
            | "powif32"
            | "powif64"
            | "floorf32"
            | "floorf64"
            | "ceilf32"
            | "ceilf64"
            | "truncf32"
            | "truncf64"
            | "roundf32"
            | "roundf64"
            | "round_ties_even_f32"
            | "round_ties_even_f64"
            | "copysignf32"
            | "copysignf64"
            | "minimumf32"
            | "maximumf32"
            | "minimumf64"
            | "maximumf64"
            | "fmaf32"
            | "fmaf64"
            | "fmuladdf32"
            | "fmuladdf64"
    )
}

/// Strictly total, pure, non-trapping, non-memory-accessing compiler intrinsics safe to preserve
/// intra-block pending dead stores across.
fn is_pure_total_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "ctlz"
            | "cttz"
            | "ctpop"
            | "bswap"
            | "bitreverse"
            | "rotate_left"
            | "rotate_right"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "saturating_add"
            | "saturating_sub"
            | "integer_min"
            | "integer_max"
            | "add_with_overflow"
            | "sub_with_overflow"
            | "mul_with_overflow"
            | "size_of"
            | "min_align_of"
            | "align_of"
            | "likely"
            | "unlikely"
            | "fabsf32"
            | "fabsf64"
            | "sqrtf32"
            | "sqrtf64"
            | "sinf32"
            | "sinf64"
            | "cosf32"
            | "cosf64"
            | "expf32"
            | "expf64"
            | "exp2f32"
            | "exp2f64"
            | "logf32"
            | "logf64"
            | "log2f32"
            | "log2f64"
            | "log10f32"
            | "log10f64"
            | "powf32"
            | "powf64"
            | "powif32"
            | "powif64"
            | "floorf32"
            | "floorf64"
            | "ceilf32"
            | "ceilf64"
            | "truncf32"
            | "truncf64"
            | "roundf32"
            | "roundf64"
            | "round_ties_even_f32"
            | "round_ties_even_f64"
            | "copysignf32"
            | "copysignf64"
            | "minimumf32"
            | "maximumf32"
            | "minimumf64"
            | "maximumf64"
            | "fmaf32"
            | "fmaf64"
            | "fmuladdf32"
            | "fmuladdf64"
    )
}

/// Pure 1- or 2-argument arithmetic/bit/float/pointer compiler intrinsics eligible for SSA
/// expression GVN. Returns `Some((arity, is_commutative))`.
pub(super) fn pure_cse_intrinsic_info(name: &str) -> Option<(u8, bool)> {
    Some(match name {
        "wrapping_add" | "wrapping_mul" | "saturating_add" | "unchecked_add" | "unchecked_mul"
        | "disjoint_bitor" | "integer_min" | "integer_max" | "minimumf32" | "maximumf32"
        | "minimumf64" | "maximumf64" => (2, true),
        "wrapping_sub"
        | "saturating_sub"
        | "unchecked_sub"
        | "unchecked_shl"
        | "unchecked_shr"
        | "rotate_left"
        | "rotate_right"
        | "copysignf32"
        | "copysignf64"
        | "powf32"
        | "powf64"
        | "powif32"
        | "powif64"
        | "offset"
        | "arith_offset"
        | "slice_get_unchecked" => (2, false),
        "ctlz"
        | "ctlz_nonzero"
        | "cttz"
        | "cttz_nonzero"
        | "ctpop"
        | "bswap"
        | "bitreverse"
        | "fabsf32"
        | "fabsf64"
        | "sqrtf32"
        | "sqrtf64"
        | "sinf32"
        | "sinf64"
        | "cosf32"
        | "cosf64"
        | "expf32"
        | "expf64"
        | "exp2f32"
        | "exp2f64"
        | "logf32"
        | "logf64"
        | "log2f32"
        | "log2f64"
        | "log10f32"
        | "log10f64"
        | "floorf32"
        | "floorf64"
        | "ceilf32"
        | "ceilf64"
        | "truncf32"
        | "truncf64"
        | "roundf32"
        | "roundf64"
        | "round_ties_even_f32"
        | "round_ties_even_f64" => (1, false),
        _ => return None,
    })
}

/// Returns `Some(mutable)` iff `res_ty` is a real (non-synthetic) thin reference to a non-ZST,
/// non-union indirect pointee — the exact class of `BorrowView`s whose JS value is a stable
/// object reference eligible for `ThinBorrow` CSE and prefix re-rooting.
pub(super) fn is_thin_indirect_borrow_ty(table: &TypeTable, res_ty: TypeId) -> Option<bool> {
    let desc = table.get(res_ty)?;
    if !matches!(desc.js.shape, JsShape::Pointer(PointerForm::Thin)) {
        return None;
    }
    let TypeKind::Reference { pointee, mutable } = desc.kind else {
        return None;
    };
    if table.is_indirect(pointee)
        && !table.is_zst(pointee)
        && !table.crosses_transparent_union(pointee)
    {
        Some(mutable)
    } else {
        None
    }
}

/// Returns `true` iff every step of `(root, path)` is a pure non-indexed struct/tuple/closure
/// projection whose field slots are closed-world slot-immutable in `fe`.
pub(super) fn path_is_slot_immutable(
    func: &Func,
    table: &TypeTable,
    val_flags: &IndexVec<ValueId, u8>,
    fe: &crate::analysis::field_effects::FieldEffects,
    root: PlaceRoot,
    path: &[ProjKey],
) -> bool {
    if !fe.closed_world || path.is_empty() {
        return false;
    }
    let PlaceRoot::Value(v) = root else {
        return false;
    };
    if (val_flags[v] & FLAG_MUTATED) != 0 {
        return false;
    }
    let mut cur_ty = func.values[v].ty;
    for &step in path {
        if table.crosses_transparent_union(cur_ty) {
            return false;
        }
        match step {
            ProjKey::Deref => match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                Some(TypeKind::Reference { pointee, .. }) => cur_ty = *pointee,
                _ => return false,
            },
            ProjKey::Field { field, ty } => {
                if !fe.is_slot_immutable(table, cur_ty, field) {
                    return false;
                }
                cur_ty = ty;
            }
            ProjKey::Index(_)
            | ProjKey::ConstIndex { .. }
            | ProjKey::Subslice { .. }
            | ProjKey::Downcast { .. } => return false,
        }
    }
    true
}

/// Returns `true` iff `(root, path)` traverses only slot-immutable fields AND ends in a
/// closed-world value-immutable field (so by-value `Deref`/`Field` loads survive calls/merges).
fn path_is_value_immutable(
    func: &Func,
    table: &TypeTable,
    val_flags: &IndexVec<ValueId, u8>,
    fe: &crate::analysis::field_effects::FieldEffects,
    root: PlaceRoot,
    path: &[ProjKey],
) -> bool {
    if !fe.closed_world || path.is_empty() {
        return false;
    }
    let PlaceRoot::Value(v) = root else {
        return false;
    };
    if (val_flags[v] & FLAG_MUTATED) != 0 {
        return false;
    }
    let mut cur_ty = func.values[v].ty;
    let last_idx = path.len() - 1;
    for (i, &step) in path.iter().enumerate() {
        if table.crosses_transparent_union(cur_ty) {
            return false;
        }
        match step {
            ProjKey::Deref => {
                if i == last_idx {
                    return false;
                }
                match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                    Some(TypeKind::Reference { pointee, .. }) => cur_ty = *pointee,
                    _ => return false,
                }
            }
            ProjKey::Field { field, ty } => {
                let ok = if i == last_idx {
                    fe.is_value_immutable(table, cur_ty, field)
                } else {
                    fe.is_slot_immutable(table, cur_ty, field)
                };
                if !ok {
                    return false;
                }
                cur_ty = ty;
            }
            ProjKey::Index(_)
            | ProjKey::ConstIndex { .. }
            | ProjKey::Subslice { .. }
            | ProjKey::Downcast { .. } => return false,
        }
    }
    true
}

/// Returns `true` iff `ty` is a non-union enum whose runtime discriminant lives in a dedicated
/// tag property (`$t` / `TAG`) physically disjoint from every variant payload field.
fn enum_has_separate_tag(table: &TypeTable, ty: TypeId) -> bool {
    if table.crosses_transparent_union(ty) {
        return false;
    }
    let peeled = table.peeled(ty);
    matches!(
        table.enum_repr(peeled),
        Some(
            EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false } | WireEnumRepr::State)
                | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false })
        )
    )
}

/// Read-only view over immutable [`GvnState`] tables (disjoint from `loads`) for resolving
/// `LoadKey::Discriminant { base, .. }` places directly inside `self.loads.retain(...)`.
struct GvnDiscrCtx<'a> {
    table: &'a TypeTable,
    defs: &'a DefsTable,
    val_flags: &'a IndexVec<ValueId, u8>,
    deref_alias: &'a super::scoped::ScopedMap<ValueId, (PlaceRoot, Vec<ProjKey>)>,
    subst: &'a super::scoped::ScopedDenseMap<ValueId>,
}

impl GvnDiscrCtx<'_> {
    fn def_kind<'f>(&self, func: &'f Func, v: ValueId) -> Option<&'f OpKind> {
        let (block, idx) = self.defs.get(v).copied().flatten()?;
        func.blocks.get(block)?.op(idx as usize).map(|op| &op.kind)
    }

    fn resolve_subst(&self, mut v: ValueId) -> ValueId {
        if self.subst.is_empty() {
            return v;
        }
        for _ in 0..16 {
            let Some(next) = self.subst.get(v) else {
                break;
            };
            if next == v {
                break;
            }
            v = next;
        }
        v
    }

    fn key_val(&self, func: &Func, v: ValueId) -> ValueId {
        let mut cur = self.resolve_subst(v);
        for _ in 0..16 {
            let Some(OpKind::Copy(src) | OpKind::Move(src)) = self.def_kind(func, cur) else {
                break;
            };
            let cur_def = func.values[cur];
            let src_def = func.values[*src];
            let carrier_ok = (cur_def.carrier == Carrier::Baseline
                && src_def.carrier == Carrier::Baseline
                && is_cse_result_ty(self.table, cur_def))
                || (cur_def.carrier == Carrier::NativeMap && src_def.carrier == Carrier::NativeMap)
                || (cur_def.carrier == Carrier::NativeRc && src_def.carrier == Carrier::NativeRc)
                || (cur_def.carrier == Carrier::NativeVec && src_def.carrier == Carrier::NativeVec)
                || (cur_def.carrier == Carrier::SoaVec && src_def.carrier == Carrier::SoaVec);
            if !carrier_ok
                || cur_def.ty != src_def.ty
                || (self.val_flags[cur] & FLAG_MUTATED) != 0
                || (self.val_flags[*src] & FLAG_MUTATED) != 0
            {
                break;
            }
            let next = self.resolve_subst(*src);
            if next == cur {
                break;
            }
            cur = next;
        }
        cur
    }

    fn root_key(&self, func: &Func, root: Root) -> PlaceRoot {
        match root {
            Root::Value(v) => PlaceRoot::Value(self.key_val(func, v)),
            Root::Cell(c) => PlaceRoot::Cell(c),
        }
    }

    fn proj_key(&self, func: &Func, proj: Proj) -> ProjKey {
        match proj {
            Proj::Deref => ProjKey::Deref,
            Proj::Field { field, ty } => ProjKey::Field { field, ty },
            Proj::Index(v) => {
                let kv = self.key_val(func, v);
                ProjKey::Index(super::key::OperandKey::Val(kv))
            }
            Proj::ConstantIndex {
                offset, from_end, ..
            } => ProjKey::ConstIndex { offset, from_end },
            Proj::Subslice { from, to, from_end } => ProjKey::Subslice { from, to, from_end },
            Proj::Downcast { variant } => ProjKey::Downcast { variant },
        }
    }

    fn resolve_borrow_place(&self, func: &Func, ptr: ValueId) -> Option<(PlaceRoot, Vec<ProjKey>)> {
        let p = self.key_val(func, ptr);
        let OpKind::BorrowView { root, path, .. } = self.def_kind(func, p)? else {
            return None;
        };
        let mut cur_root = self.root_key(func, *root);
        let mut cur_path: Vec<ProjKey> =
            path.iter().map(|&step| self.proj_key(func, step)).collect();
        for _ in 0..16 {
            let PlaceRoot::Value(inner) = cur_root else {
                break;
            };
            if cur_path.first() != Some(&ProjKey::Deref) {
                break;
            }
            let inner_k = self.key_val(func, inner);
            let Some(OpKind::BorrowView {
                root: ir, path: ip, ..
            }) = self.def_kind(func, inner_k)
            else {
                break;
            };
            let mut merged = Vec::with_capacity(ip.len() + cur_path.len() - 1);
            merged.extend(ip.iter().map(|&step| self.proj_key(func, step)));
            merged.extend_from_slice(&cur_path[1..]);
            cur_root = self.root_key(func, *ir);
            cur_path = merged;
        }
        normalize_place_path(func, self.table, cur_root, &mut cur_path);
        Some((cur_root, cur_path))
    }

    fn resolve_safe_deref_place(
        &self,
        func: &Func,
        ptr: ValueId,
    ) -> Option<(PlaceRoot, Vec<ProjKey>)> {
        if let Some((root, path)) = self.resolve_borrow_place(func, ptr) {
            return is_safe_ref_place(func, self.table, root, &path).then_some((root, path));
        }
        let p = self.key_val(func, ptr);
        if matches!(self.def_kind(func, p), Some(OpKind::RawView { .. })) {
            return None;
        }
        let ptr_ty = func.values[p].ty;
        if self.table.crosses_transparent_union(ptr_ty) {
            return None;
        }
        if matches!(
            peeled_desc(self.table, ptr_ty).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, .. })
                if !self.table.crosses_transparent_union(*pointee)
        ) {
            Some((PlaceRoot::Value(p), vec![ProjKey::Deref]))
        } else {
            None
        }
    }

    /// Resolves the memory place `(root, path)` backing an `OpKind::Discriminant(base)` operand.
    ///
    /// Uses live `deref_alias` entries first, then walks a bounded non-mutated `Copy`/`Move`/
    /// `Field` chain back to a single-level safe `Deref` or local `CellLoad`. Fails closed
    /// (`None`) on mutated values, raw pointers, unions, multi-level unaliased derefs, or
    /// opaque/unknown producers.
    fn resolve_discriminant_place(
        &self,
        func: &Func,
        base: ValueId,
    ) -> Option<(PlaceRoot, Vec<ProjKey>)> {
        let mut cur = self.key_val(func, base);
        if (self.val_flags[cur] & FLAG_MUTATED) != 0 {
            return None;
        }
        if let Some((root, path)) = self.deref_alias.get(&cur) {
            return is_safe_ref_place(func, self.table, *root, path).then(|| (*root, path.clone()));
        }
        let mut rev_suffix: Vec<ProjKey> = Vec::new();
        for _ in 0..8 {
            if (self.val_flags[cur] & FLAG_MUTATED) != 0 {
                return None;
            }
            if !rev_suffix.is_empty() {
                if let Some((root, prefix)) = self.deref_alias.get(&cur) {
                    let mut full_path = Vec::with_capacity(prefix.len() + rev_suffix.len());
                    full_path.extend_from_slice(prefix);
                    full_path.extend(rev_suffix.into_iter().rev());
                    normalize_place_path(func, self.table, *root, &mut full_path);
                    return is_safe_ref_place(func, self.table, *root, &full_path)
                        .then_some((*root, full_path));
                }
            }
            match self.def_kind(func, cur)? {
                OpKind::Copy(src) | OpKind::Move(src)
                    if func.values[*src].ty == func.values[cur].ty =>
                {
                    cur = self.key_val(func, *src);
                }
                OpKind::Field {
                    base: inner,
                    variant,
                    field,
                } => {
                    rev_suffix.push(ProjKey::Field {
                        field: *field,
                        ty: func.values[cur].ty,
                    });
                    if let Some(v) = variant {
                        rev_suffix.push(ProjKey::Downcast { variant: *v });
                    }
                    cur = self.key_val(func, *inner);
                }
                OpKind::Deref(ptr) => {
                    let (root, mut path) = self.resolve_safe_deref_place(func, *ptr)?;
                    let extra_deref = match root {
                        PlaceRoot::Cell(_) => path.contains(&ProjKey::Deref),
                        PlaceRoot::Value(_) => {
                            path.get(1..).is_some_and(|t| t.contains(&ProjKey::Deref))
                        }
                    };
                    if extra_deref {
                        return None;
                    }
                    path.extend(rev_suffix.into_iter().rev());
                    normalize_place_path(func, self.table, root, &mut path);
                    return is_safe_ref_place(func, self.table, root, &path)
                        .then_some((root, path));
                }
                OpKind::CellLoad(cell) => {
                    let root = PlaceRoot::Cell(*cell);
                    let mut path: Vec<ProjKey> = rev_suffix.into_iter().rev().collect();
                    normalize_place_path(func, self.table, root, &mut path);
                    return is_safe_ref_place(func, self.table, root, &path)
                        .then_some((root, path));
                }
                _ => return None,
            }
        }
        None
    }
}

impl GvnState<'_> {
    /// Resolves a `BorrowView` chain by collapsing `BorrowView` + leading `Proj::Deref` steps
    /// (`*(&place) == place`). Returns `None` if `ptr` is not a `BorrowView`.
    pub(super) fn resolve_borrow_place(
        &self,
        func: &Func,
        ptr: ValueId,
    ) -> Option<(PlaceRoot, Vec<ProjKey>)> {
        let p = self.key_val(func, ptr);
        let OpKind::BorrowView { root, path, .. } = self.def_kind(func, p)? else {
            return None;
        };
        let mut cur_root = self.root_key(func, *root);
        let mut cur_path: Vec<ProjKey> =
            path.iter().map(|&step| self.proj_key(func, step)).collect();
        for _ in 0..16 {
            let PlaceRoot::Value(inner) = cur_root else {
                break;
            };
            if cur_path.first() != Some(&ProjKey::Deref) {
                break;
            }
            let inner_k = self.key_val(func, inner);
            let Some(OpKind::BorrowView {
                root: ir, path: ip, ..
            }) = self.def_kind(func, inner_k)
            else {
                break;
            };
            let mut merged = Vec::with_capacity(ip.len() + cur_path.len() - 1);
            merged.extend(ip.iter().map(|&step| self.proj_key(func, step)));
            merged.extend_from_slice(&cur_path[1..]);
            cur_root = self.root_key(func, *ir);
            cur_path = merged;
        }
        normalize_place_path(func, self.table, cur_root, &mut cur_path);
        Some((cur_root, cur_path))
    }

    /// Resolves `ptr` to a safe non-raw-pointer place `(root, path)` suitable for whole-aggregate
    /// snapshot aliasing on `OpKind::Deref(ptr)`.
    pub(super) fn resolve_safe_deref_place(
        &self,
        func: &Func,
        ptr: ValueId,
    ) -> Option<(PlaceRoot, Vec<ProjKey>)> {
        if let Some((root, path)) = self.resolve_borrow_place(func, ptr) {
            return is_safe_ref_place(func, self.table, root, &path).then_some((root, path));
        }
        let p = self.key_val(func, ptr);
        if matches!(self.def_kind(func, p), Some(OpKind::RawView { .. })) {
            return None;
        }
        let ptr_ty = func.values[p].ty;
        if self.table.crosses_transparent_union(ptr_ty) {
            return None;
        }
        if matches!(
            peeled_desc(self.table, ptr_ty).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, .. })
                if !self.table.crosses_transparent_union(*pointee)
        ) {
            Some((PlaceRoot::Value(p), vec![ProjKey::Deref]))
        } else {
            None
        }
    }

    pub(super) fn deref_load_key(&self, func: &Func, ptr: ValueId, res_ty: TypeId) -> LoadKey {
        if let Some((root, path)) = self.resolve_borrow_place(func, ptr) {
            return LoadKey::Place {
                root,
                path,
                ty: res_ty,
            };
        }
        let p = self.key_val(func, ptr);
        if let Some(OpKind::RawView { root, path, .. }) = self.def_kind(func, p) {
            return LoadKey::RawPlace {
                root: self.root_key(func, *root),
                path: path.iter().map(|&step| self.proj_key(func, step)).collect(),
                ptr_ty: func.values[p].ty,
                ty: res_ty,
            };
        }
        LoadKey::Place {
            root: PlaceRoot::Value(p),
            path: vec![ProjKey::Deref],
            ty: res_ty,
        }
    }

    /// Expands a direct element/field load on an unmutated snapshot value (`arr = Deref(state)`)
    /// into its equivalent live place key under `state` while `state` has not been mutated.
    pub(super) fn alias_place_load_key(&self, func: &Func, key: &LoadKey) -> Option<LoadKey> {
        if self.deref_alias.is_empty() {
            return None;
        }
        let LoadKey::Place {
            root: PlaceRoot::Value(base),
            path,
            ty,
        } = key
        else {
            return None;
        };
        if path.is_empty() || path.contains(&ProjKey::Deref) {
            return None;
        }
        let (alias_root, alias_prefix) = self.deref_alias.get(base)?;
        let mut full_path = Vec::with_capacity(alias_prefix.len() + path.len());
        full_path.extend_from_slice(alias_prefix);
        full_path.extend_from_slice(path);
        normalize_place_path(func, self.table, *alias_root, &mut full_path);
        Some(LoadKey::Place {
            root: *alias_root,
            path: full_path,
            ty: *ty,
        })
    }

    pub(super) fn lookup_load_with_alias(
        &self,
        key: &LoadKey,
        alias_key: Option<&LoadKey>,
    ) -> Option<ValueId> {
        if let Some(&existing) = self.loads.get(key) {
            return Some(existing);
        }
        alias_key.and_then(|ak| self.loads.get(ak).copied())
    }

    pub(super) fn record_or_subst_load(
        &mut self,
        func: &Func,
        bb: RBlockId,
        idx: usize,
        key: LoadKey,
        res: ValueId,
    ) {
        if let Some(&existing) = self.loads.get(&key) {
            let target = self.resolve_subst(existing);
            self.record_subst(func, res, target);
            if self.can_emit_gvn_shadow(func, res, target) {
                self.changed = true;
                self.shadow_checks.push(GvnShadowSite {
                    pass: WitnessPass::Gvn,
                    block: bb,
                    anchor_val: res,
                    actual: ActualSource::Existing(res),
                    expected: target,
                    ty: func.values[res].ty,
                    origin: func.blocks[bb].plain_ops[idx].origin,
                });
            }
        } else {
            self.loads.insert(key, res);
        }
    }

    pub(super) fn record_or_subst_load_with_alias(
        &mut self,
        func: &Func,
        bb: RBlockId,
        idx: usize,
        key: LoadKey,
        alias_key: Option<LoadKey>,
        res: ValueId,
    ) {
        if let Some(existing) = self.lookup_load_with_alias(&key, alias_key.as_ref()) {
            let target = self.resolve_subst(existing);
            self.record_subst(func, res, target);
            if self.can_emit_gvn_shadow(func, res, target) {
                self.changed = true;
                self.shadow_checks.push(GvnShadowSite {
                    pass: WitnessPass::Gvn,
                    block: bb,
                    anchor_val: res,
                    actual: ActualSource::Existing(res),
                    expected: target,
                    ty: func.values[res].ty,
                    origin: func.blocks[bb].plain_ops[idx].origin,
                });
            }
            return;
        }
        self.loads.insert(key, res);
        if let Some(ak) = alias_key {
            self.loads.insert(ak, res);
        }
    }

    /// Invalidates ONLY cached loads, thin borrows, `Vec` slice views, and snapshot aliases rooted
    /// at a local non-address-taken cell matching `is_written_cell`, preserving all heap,
    /// parameter, and disjoint-cell entries.
    ///
    /// Soundness: callers must prove every cell where `is_written_cell(c)` holds has
    /// `!self.addr_taken_cells[c]` (no `BorrowView`, `RawView`, or non-trivial `Drop` takes `c`'s
    /// address anywhere in `func`), so storing or re-allocating `c` cannot alias any pointer or
    /// mutate any other memory location.
    fn invalidate_local_cells_by(&mut self, is_written_cell: impl Fn(CellId) -> bool) {
        let is_written_root = |root: PlaceRoot| match root {
            PlaceRoot::Cell(c) => is_written_cell(c),
            PlaceRoot::Value(_) => false,
        };
        let is_written_recv = |recv: &RecvKey| match recv {
            RecvKey::Place { root, .. } => is_written_root(*root),
            RecvKey::Val(_) => false,
        };
        self.loads.retain(|load_key, _| match load_key {
            LoadKey::Place { root, .. }
            | LoadKey::RawPlace { root, .. }
            | LoadKey::ThinBorrow { root, .. }
            | LoadKey::IndirectObjectField { root, .. }
            | LoadKey::IndirectDerefPlace { root, .. }
            | LoadKey::IndirectDerefRawPlace { root, .. } => !is_written_root(*root),
            LoadKey::StdRead { recv, .. }
            | LoadKey::NativeMapLen { recv, .. }
            | LoadKey::NativeMapIsEmpty { recv, .. }
            | LoadKey::NativeMapHas { recv, .. }
            | LoadKey::NativeMapProbe { recv, .. }
            | LoadKey::NativeMapSlotReadVal { recv, .. }
            | LoadKey::NativeMapSlotReadRef { recv, .. }
            | LoadKey::NativeMapTier1Field { recv, .. } => !is_written_recv(recv),
            LoadKey::NativeRcPtrEq { lhs, rhs, .. }
            | LoadKey::NativeRcWeakPtrEq { lhs, rhs, .. } => {
                !is_written_recv(lhs) && !is_written_recv(rhs)
            }
            LoadKey::Discriminant { .. } => true,
        });
        self.diamond_loads
            .retain(|_, (_, cells)| !cells.iter().any(|&c| is_written_cell(c)));
        self.thin_borrows
            .retain(|(root, _), _| !is_written_root(*root));
        self.vec_slices.retain(|recv, _| !is_written_recv(recv));
        self.deref_alias
            .retain(|_, (root, _)| !is_written_root(*root));
    }

    /// Invalidates cached loads rooted at any non-address-taken local cell in `cells`.
    pub(super) fn invalidate_local_cells(&mut self, cells: &BTreeSet<CellId>) {
        if !cells.is_empty() {
            self.invalidate_local_cells_by(|c| cells.contains(&c));
        }
    }

    /// Invalidates cached loads rooted at one non-address-taken local `cell`.
    pub(super) fn invalidate_local_cell(&mut self, cell: CellId) {
        self.invalidate_local_cells_by(|c| c == cell);
    }

    /// Selectively clears mutable loads at a multi-predecessor merge block (never used on
    /// `Invoke` unwind edges, which always wipe everything with [`Self::clear_loads`]).
    ///
    /// Preserves provably `Freeze` reads through live shared references (`&T` / `&Rc<T>`) even
    /// without closed-world [`FieldEffects`]. When `region_effects` is provided (computed over
    /// the CFG subgraph strictly between `idom` and the merge block), `Vec` reads survive
    /// whenever that region cannot resize the `Vec` even if some unrelated block elsewhere in
    /// `func` does.
    pub(super) fn clear_mutable_loads_at_merge(
        &mut self,
        func: &Func,
        region_effects: Option<&FnEffectSummary>,
    ) {
        let table = self.table;
        let interns = self.interns;
        let defs = &self.defs;
        let val_flags = &self.val_flags;
        let fe = self.field_effects;
        let active_effects = region_effects.or(self.func_effects.as_ref());
        let is_slot_immut = |root: PlaceRoot, path: &[ProjKey]| -> bool {
            fe.is_some_and(|fe| path_is_slot_immutable(func, table, val_flags, fe, root, path))
        };
        let is_val_immut = |root: PlaceRoot, path: &[ProjKey]| -> bool {
            fe.is_some_and(|fe| path_is_value_immutable(func, table, val_flags, fe, root, path))
        };
        let stable_vec_ty = |op: StdReadOp, recv: &RecvKey| -> Option<TypeId> {
            let fe = fe?;
            if !op.is_vec_read() {
                return None;
            }
            let target_ty = match recv {
                RecvKey::Val(v) => {
                    if (val_flags[*v] & FLAG_MUTATED) != 0 {
                        return None;
                    }
                    let ty = func.values[*v].ty;
                    table.pointee(ty).unwrap_or(ty)
                }
                RecvKey::Place { root, path } => {
                    if let PlaceRoot::Value(v) = *root {
                        if (val_flags[v] & FLAG_MUTATED) != 0 {
                            return None;
                        }
                    }
                    if !path.is_empty()
                        && !path_is_slot_immutable(func, table, val_flags, fe, *root, path)
                    {
                        return None;
                    }
                    if matches!(root, PlaceRoot::Cell(_)) {
                        return None;
                    }
                    let ty = safe_place_target_ty(func, table, *root, path)?;
                    table.pointee(ty).unwrap_or(ty)
                }
            };
            is_global_vec_ty(table, target_ty).then(|| table.peeled(target_ty))
        };
        let freeze_cx = FreezeReadCx {
            func,
            table,
            interns,
            defs,
            val_flags,
        };
        let discr_ctx = GvnDiscrCtx {
            table,
            defs,
            val_flags,
            deref_alias: &self.deref_alias,
            subst: &self.subst,
        };
        self.loads.retain(|load_key, _| match load_key {
            LoadKey::ThinBorrow { root, path, ty } => {
                is_slot_immut(*root, path)
                    || thin_borrow_is_freeze_shared(freeze_cx, *root, path, *ty)
            }
            LoadKey::IndirectObjectField { root, path, ty } => {
                is_slot_immut(*root, path)
                    || is_freeze_shared_read_place(
                        func, table, interns, defs, val_flags, *root, path, *ty,
                    )
            }
            LoadKey::Place { root, path, ty } => {
                is_val_immut(*root, path)
                    || is_freeze_shared_read_place(
                        func, table, interns, defs, val_flags, *root, path, *ty,
                    )
            }
            LoadKey::StdRead { op, recv, .. } => {
                stable_vec_ty(*op, recv).is_some_and(|vty| {
                    active_effects
                        .is_some_and(|f| !f.may_call_external && f.vec_resize.is_disjoint_from(vty))
                }) || recv_is_freeze_shared_read(freeze_cx, *op, recv)
            }
            LoadKey::Discriminant { base, .. } => discr_ctx
                .resolve_discriminant_place(func, *base)
                .is_some_and(|(dr, dp)| {
                    is_freeze_shared_read_place(
                        func,
                        table,
                        interns,
                        defs,
                        val_flags,
                        dr,
                        &dp,
                        func.values[*base].ty,
                    )
                }),
            LoadKey::NativeMapLen { recv, .. }
            | LoadKey::NativeMapIsEmpty { recv, .. }
            | LoadKey::NativeMapSlotReadVal { recv, .. }
            | LoadKey::NativeMapSlotReadRef { recv, .. }
            | LoadKey::NativeMapTier1Field { recv, .. } => {
                native_map_recv_is_freeze_shared(freeze_cx, recv)
            }
            LoadKey::NativeMapHas { recv, key, .. } | LoadKey::NativeMapProbe { recv, key, .. } => {
                native_map_recv_is_freeze_shared(freeze_cx, recv)
                    && native_map_key_is_freeze_or_scalar(freeze_cx, *key)
            }
            // RawPlace, IndirectDerefPlace, IndirectDerefRawPlace, and Rc pointer-eq fail closed.
            _ => false,
        });
        self.diamond_loads.clear();
        self.thin_borrows.retain(|(root, path), &(_, is_mut)| {
            is_slot_immut(*root, path)
                || (!is_mut
                    && safe_place_target_ty(func, table, *root, path).is_some_and(|target_ty| {
                        is_freeze_shared_read_place(
                            func, table, interns, defs, val_flags, *root, path, target_ty,
                        )
                    }))
        });
        if fe.is_some() {
            self.vec_slices.retain(|recv, _| {
                stable_vec_ty(StdReadOp::VecAsSlice, recv).is_some_and(|vty| {
                    active_effects
                        .is_some_and(|f| !f.may_call_external && f.vec_resize.is_disjoint_from(vty))
                })
            });
        } else {
            self.vec_slices.clear();
        }
        self.deref_alias.clear();
    }

    /// Selectively invalidates cached loads on a mutating op (call, invoke, drop, set-field,
    /// cell-store, intrinsic, etc.), preserving `Freeze` reads through live shared references
    /// (`&T` / `&Rc<T>`), closed-world immutable fields, and unaffected `Vec` headers.
    pub(super) fn invalidate_for_op(&mut self, func: &Func, op: &Op) {
        let table = self.table;
        let interns = self.interns;
        let defs = &self.defs;
        let val_flags = &self.val_flags;
        let fe = self.field_effects;
        let op_summary = fe.map(|fe| fe.op_effect_summary(func, table, interns, op));
        let written_cell = match &op.kind {
            OpKind::CellStore { cell, .. } => Some(*cell),
            _ => None,
        };
        let is_slot_immut = |root: PlaceRoot, path: &[ProjKey]| -> bool {
            fe.is_some_and(|fe| path_is_slot_immutable(func, table, val_flags, fe, root, path))
        };
        let is_val_immut = |root: PlaceRoot, path: &[ProjKey]| -> bool {
            fe.is_some_and(|fe| path_is_value_immutable(func, table, val_flags, fe, root, path))
        };
        let vec_preserved = |std_op: StdReadOp, recv: &RecvKey| -> bool {
            let (Some(fe), Some(op_summary)) = (fe, op_summary.as_ref()) else {
                return false;
            };
            if !std_op.is_vec_read() || op_summary.may_call_external {
                return false;
            }
            let target_ty = match recv {
                RecvKey::Val(v) => {
                    if (val_flags[*v] & FLAG_MUTATED) != 0 {
                        return false;
                    }
                    let ty = func.values[*v].ty;
                    table.pointee(ty).unwrap_or(ty)
                }
                RecvKey::Place { root, path } => {
                    if let PlaceRoot::Value(v) = *root {
                        if (val_flags[v] & FLAG_MUTATED) != 0 {
                            return false;
                        }
                    }
                    if let (Some(wc), PlaceRoot::Cell(rc)) = (written_cell, *root) {
                        if wc == rc {
                            return false;
                        }
                    }
                    if !path.is_empty()
                        && !path_is_slot_immutable(func, table, val_flags, fe, *root, path)
                    {
                        return false;
                    }
                    if matches!(root, PlaceRoot::Cell(_)) && written_cell.is_none() {
                        return false;
                    }
                    let Some(ty) = safe_place_target_ty(func, table, *root, path) else {
                        return false;
                    };
                    table.pointee(ty).unwrap_or(ty)
                }
            };
            is_global_vec_ty(table, target_ty)
                && op_summary
                    .vec_resize
                    .is_disjoint_from(table.peeled(target_ty))
        };

        let freeze_cx = FreezeReadCx {
            func,
            table,
            interns,
            defs,
            val_flags,
        };
        let discr_ctx = GvnDiscrCtx {
            table,
            defs,
            val_flags,
            deref_alias: &self.deref_alias,
            subst: &self.subst,
        };
        self.loads.retain(|load_key, _| match load_key {
            LoadKey::ThinBorrow { root, path, ty } => {
                is_slot_immut(*root, path)
                    || thin_borrow_is_freeze_shared(freeze_cx, *root, path, *ty)
            }
            LoadKey::IndirectObjectField { root, path, ty } => {
                is_slot_immut(*root, path)
                    || is_freeze_shared_read_place(
                        func, table, interns, defs, val_flags, *root, path, *ty,
                    )
            }
            LoadKey::Place { root, path, ty } => {
                is_val_immut(*root, path)
                    || is_freeze_shared_read_place(
                        func, table, interns, defs, val_flags, *root, path, *ty,
                    )
            }
            LoadKey::StdRead {
                op: std_op, recv, ..
            } => {
                vec_preserved(*std_op, recv) || recv_is_freeze_shared_read(freeze_cx, *std_op, recv)
            }
            LoadKey::Discriminant { base, .. } => discr_ctx
                .resolve_discriminant_place(func, *base)
                .is_some_and(|(dr, dp)| {
                    is_freeze_shared_read_place(
                        func,
                        table,
                        interns,
                        defs,
                        val_flags,
                        dr,
                        &dp,
                        func.values[*base].ty,
                    )
                }),
            LoadKey::NativeMapLen { recv, .. }
            | LoadKey::NativeMapIsEmpty { recv, .. }
            | LoadKey::NativeMapSlotReadVal { recv, .. }
            | LoadKey::NativeMapSlotReadRef { recv, .. }
            | LoadKey::NativeMapTier1Field { recv, .. } => {
                native_map_recv_is_freeze_shared(freeze_cx, recv)
            }
            LoadKey::NativeMapHas { recv, key, .. } | LoadKey::NativeMapProbe { recv, key, .. } => {
                native_map_recv_is_freeze_shared(freeze_cx, recv)
                    && native_map_key_is_freeze_or_scalar(freeze_cx, *key)
            }
            // RawPlace, IndirectDerefPlace, IndirectDerefRawPlace, and Rc pointer-eq fail closed.
            _ => false,
        });
        self.diamond_loads.clear();
        self.thin_borrows.retain(|(root, path), &(_, is_mut)| {
            is_slot_immut(*root, path)
                || (!is_mut
                    && safe_place_target_ty(func, table, *root, path).is_some_and(|target_ty| {
                        is_freeze_shared_read_place(
                            func, table, interns, defs, val_flags, *root, path, target_ty,
                        )
                    }))
        });
        if fe.is_some() {
            self.vec_slices
                .retain(|recv, _| vec_preserved(StdReadOp::VecAsSlice, recv));
        } else {
            self.vec_slices.clear();
        }
        self.deref_alias.clear();
    }

    /// Invalidates cached loads and snapshot aliases on `OpKind::StoreThrough { ptr, .. }`,
    /// preserving provably disjoint places, `Freeze` reads through live shared references,
    /// strictly deeper stores under a cached `ThinBorrow`, closed-world immutable fields, and
    /// `Vec` headers unaffected by the stored type.
    fn invalidate_store_through_resolved(
        &mut self,
        func: &Func,
        store_op: &Op,
        resolved: Option<(PlaceRoot, &[ProjKey])>,
    ) {
        let store_vec_effect: VecResizeEffect = if let Some(fe) = self.field_effects {
            fe.op_effect_summary(func, self.table, self.interns, store_op)
                .vec_resize
        } else {
            VecResizeEffect::Unknown
        };
        let safe_resolved = resolved.filter(|&(sr, sp)| {
            is_safe_ref_place(func, self.table, sr, sp)
                && sp
                    .iter()
                    .any(|step| matches!(step, ProjKey::Field { .. } | ProjKey::ConstIndex { .. }))
        });
        let table = self.table;
        let interns = self.interns;
        let defs = &self.defs;
        let fe = self.field_effects;
        let val_flags = &self.val_flags;
        let is_slot_immut = |root: PlaceRoot, path: &[ProjKey]| -> bool {
            fe.is_some_and(|fe| path_is_slot_immutable(func, table, val_flags, fe, root, path))
        };
        let is_val_immut = |root: PlaceRoot, path: &[ProjKey]| -> bool {
            fe.is_some_and(|fe| path_is_value_immutable(func, table, val_flags, fe, root, path))
        };
        let allow_deeper = |root: PlaceRoot, path: &[ProjKey]| -> bool {
            resolved.is_some_and(|(store_root, store_path)| {
                store_root == root
                    && store_path.len() > path.len()
                    && store_path.starts_with(path)
                    && is_safe_ref_place(func, table, store_root, store_path)
            })
        };
        let is_disjoint = |root: PlaceRoot, path: &[ProjKey]| -> bool {
            safe_resolved.is_some_and(|(store_root, store_path)| {
                places_provably_disjoint(func, table, store_root, store_path, root, path)
            })
        };
        let freeze_cx = FreezeReadCx {
            func,
            table,
            interns,
            defs,
            val_flags,
        };
        let keep_std_read = |std_op: StdReadOp, recv: &RecvKey| -> bool {
            if recv_is_freeze_shared_read(freeze_cx, std_op, recv) {
                return true;
            }
            if !std_op.is_vec_read() {
                return false;
            }
            let target_ty = match recv {
                RecvKey::Val(v) => {
                    if (val_flags[*v] & FLAG_MUTATED) != 0 {
                        return false;
                    }
                    let ty = func.values[*v].ty;
                    table.pointee(ty).unwrap_or(ty)
                }
                RecvKey::Place { root, path } => {
                    let place_preserved = match *root {
                        PlaceRoot::Value(v) if path.is_empty() => {
                            (val_flags[v] & FLAG_MUTATED) == 0
                        }
                        _ => is_disjoint(*root, path) || is_slot_immut(*root, path),
                    };
                    if !place_preserved {
                        return false;
                    }
                    let Some(ty) = safe_place_target_ty(func, table, *root, path) else {
                        return false;
                    };
                    table.pointee(ty).unwrap_or(ty)
                }
            };
            is_global_vec_ty(table, target_ty)
                && store_vec_effect.is_disjoint_from(table.peeled(target_ty))
        };

        let is_deeper_variant_payload = |dr: PlaceRoot, dp: &[ProjKey]| -> bool {
            let Some((store_root, store_path)) = safe_resolved else {
                return false;
            };
            if store_root != dr || store_path.len() <= dp.len() + 1 || !store_path.starts_with(dp) {
                return false;
            }
            let tail = &store_path[dp.len()..];
            if !matches!(tail[0], ProjKey::Downcast { .. })
                || !matches!(tail[1], ProjKey::Field { .. })
                || tail.contains(&ProjKey::Deref)
            {
                return false;
            }
            safe_place_target_ty(func, table, dr, dp)
                .is_some_and(|ty| enum_has_separate_tag(table, ty))
        };
        let discr_ctx = GvnDiscrCtx {
            table,
            defs,
            val_flags,
            deref_alias: &self.deref_alias,
            subst: &self.subst,
        };
        let keep_discriminant = |base: ValueId| -> bool {
            discr_ctx
                .resolve_discriminant_place(func, base)
                .is_some_and(|(dr, dp)| {
                    is_disjoint(dr, &dp)
                        || is_deeper_variant_payload(dr, &dp)
                        || is_val_immut(dr, &dp)
                        || is_freeze_shared_read_place(
                            func,
                            table,
                            interns,
                            defs,
                            val_flags,
                            dr,
                            &dp,
                            func.values[base].ty,
                        )
                })
        };

        self.loads.retain(|load_key, _| match load_key {
            LoadKey::Place { root, path, ty } => {
                is_disjoint(*root, path)
                    || is_val_immut(*root, path)
                    || is_freeze_shared_read_place(
                        func, table, interns, defs, val_flags, *root, path, *ty,
                    )
            }
            LoadKey::ThinBorrow { root, path, ty } => {
                is_disjoint(*root, path)
                    || allow_deeper(*root, path)
                    || is_slot_immut(*root, path)
                    || thin_borrow_is_freeze_shared(freeze_cx, *root, path, *ty)
            }
            LoadKey::IndirectObjectField { root, path, ty } => {
                is_disjoint(*root, path)
                    || allow_deeper(*root, path)
                    || is_slot_immut(*root, path)
                    || is_freeze_shared_read_place(
                        func, table, interns, defs, val_flags, *root, path, *ty,
                    )
            }
            LoadKey::StdRead {
                op: std_op, recv, ..
            } => keep_std_read(*std_op, recv),
            LoadKey::Discriminant { base, .. } => keep_discriminant(*base),
            LoadKey::NativeMapLen { recv, .. }
            | LoadKey::NativeMapIsEmpty { recv, .. }
            | LoadKey::NativeMapSlotReadVal { recv, .. }
            | LoadKey::NativeMapSlotReadRef { recv, .. }
            | LoadKey::NativeMapTier1Field { recv, .. } => {
                native_map_recv_is_freeze_shared(freeze_cx, recv)
                    || matches!(recv, RecvKey::Place { root, path } if is_disjoint(*root, path))
            }
            LoadKey::NativeMapHas { recv, key, .. } | LoadKey::NativeMapProbe { recv, key, .. } => {
                (native_map_recv_is_freeze_shared(freeze_cx, recv)
                    || matches!(recv, RecvKey::Place { root, path } if is_disjoint(*root, path)))
                    && native_map_key_is_freeze_or_scalar(freeze_cx, *key)
            }
            LoadKey::NativeRcPtrEq { lhs, rhs, .. }
            | LoadKey::NativeRcWeakPtrEq { lhs, rhs, .. } => {
                matches!(lhs, RecvKey::Place { root, path } if is_disjoint(*root, path))
                    && matches!(rhs, RecvKey::Place { root, path } if is_disjoint(*root, path))
            }
            LoadKey::IndirectDerefPlace { root, path, .. } => is_disjoint(*root, path),
            LoadKey::IndirectDerefRawPlace { .. } | LoadKey::RawPlace { .. } => false,
        });
        self.diamond_loads.clear();
        self.thin_borrows.retain(|(root, path), &(_, is_mut)| {
            is_disjoint(*root, path)
                || allow_deeper(*root, path)
                || is_slot_immut(*root, path)
                || (!is_mut
                    && safe_place_target_ty(func, table, *root, path).is_some_and(|target_ty| {
                        is_freeze_shared_read_place(
                            func, table, interns, defs, val_flags, *root, path, target_ty,
                        )
                    }))
        });
        if fe.is_some() || safe_resolved.is_some() {
            self.vec_slices
                .retain(|recv, _| keep_std_read(StdReadOp::VecAsSlice, recv));
        } else {
            self.vec_slices.clear();
        }
        if let Some((store_root, store_path)) = safe_resolved {
            self.deref_alias.retain(|_, (alias_root, alias_path)| {
                places_provably_disjoint(
                    func,
                    table,
                    store_root,
                    store_path,
                    *alias_root,
                    alias_path,
                )
            });
        } else {
            self.deref_alias.clear();
        }
    }

    pub(super) fn sweep_dead_stores(&mut self, func: &mut FuncMut<'_>) {
        if self.dead_stores.is_empty() {
            return;
        }
        for (bb, mut indices) in std::mem::take(&mut self.dead_stores) {
            indices.sort_unstable();
            indices.dedup();
            let mut drop_pos = 0usize;
            let mut idx = 0usize;
            func.plain_ops_mut(bb).retain(|_| {
                let keep = if drop_pos < indices.len() && indices[drop_pos] == idx {
                    drop_pos += 1;
                    false
                } else {
                    true
                };
                idx += 1;
                keep
            });
            self.changed = true;
        }
    }

    pub(super) fn analyze_store_through(
        &mut self,
        func: &Func,
        bb: RBlockId,
        idx: usize,
        ptr: ValueId,
        v: ValueId,
        pending_dead_stores: &mut PendingStores,
    ) {
        let resolved = self.resolve_borrow_place(func, ptr);
        if !self.loads.is_empty()
            || !self.diamond_loads.is_empty()
            || !self.deref_alias.is_empty()
            || !self.thin_borrows.is_empty()
            || !self.vec_slices.is_empty()
        {
            let store_op = &func.blocks[bb].plain_ops[idx];
            self.invalidate_store_through_resolved(
                func,
                store_op,
                resolved.as_ref().map(|(r, p)| (*r, p.as_slice())),
            );
        }

        let Some((store_root, store_path)) = resolved else {
            pending_dead_stores.clear();
            return;
        };
        let Some(place_ty) = safe_place_target_ty(func, self.table, store_root, &store_path) else {
            pending_dead_stores.clear();
            return;
        };
        let v_def = func.values[v];
        let ptr_pointee_matches = self
            .table
            .pointee(func.values[ptr].ty)
            .is_none_or(|pt| pt == place_ty);
        let exact_typed =
            v_def.ty == place_ty && ptr_pointee_matches && is_non_opaque_ty(self.table, place_ty);

        // Part 1B: conservative intra-block DSE on exact constant-path safe places.
        if exact_typed && !self.table.is_zst(place_ty) && is_dse_const_path(&store_path) {
            let store_key = (store_root, store_path.clone());
            if let Some(&(prev_idx, prev_ty)) = pending_dead_stores.get(&store_key) {
                if prev_ty == place_ty {
                    self.dead_stores.entry(bb).or_default().push(prev_idx);
                }
            }
            let table = self.table;
            pending_dead_stores.retain(|(other_root, other_path), _| {
                (*other_root == store_root && other_path.as_slice() == store_path.as_slice())
                    || places_provably_disjoint(
                        func,
                        table,
                        store_root,
                        &store_path,
                        *other_root,
                        other_path,
                    )
            });
            pending_dead_stores.insert(store_key, (idx, place_ty));
        } else {
            pending_dead_stores.clear();
        }

        // Part 1A: store-to-load forwarding for direct non-excluded scalar baseline values.
        if exact_typed
            && self.can_share_val(func, v)
            && is_cse_result_ty(self.table, v_def)
            && !matches!(
                self.def_kind(func, v),
                Some(OpKind::BorrowView { .. } | OpKind::RawView { .. })
            )
        {
            self.loads.insert(
                LoadKey::Place {
                    root: store_root,
                    path: store_path,
                    ty: v_def.ty,
                },
                v,
            );
        }
    }

    pub(super) fn flush_pending_dead_stores_on_deref(
        &self,
        func: &Func,
        ptr: ValueId,
        pending_dead_stores: &mut PendingStores,
    ) {
        if pending_dead_stores.is_empty() {
            return;
        }
        let Some((read_root, read_path)) = self.resolve_safe_deref_place(func, ptr) else {
            pending_dead_stores.clear();
            return;
        };
        let table = self.table;
        pending_dead_stores.retain(|(store_root, store_path), _| {
            places_provably_disjoint(func, table, *store_root, store_path, read_root, &read_path)
        });
    }

    /// Rewrites or shadow-checks a forwarded scalar load (`Deref` or `CellLoad`), returning `true`
    /// iff a live shadow read was retained (so callers flush `pending_dead_stores`).
    fn forward_scalar_load(
        &mut self,
        func: &mut FuncMut<'_>,
        bb: RBlockId,
        idx: usize,
        res: ValueId,
        target: ValueId,
    ) -> bool {
        let res_ty = func.values[res].ty;
        if self.can_emit_gvn_shadow(func, res, target) {
            let origin = func.blocks[bb].plain_ops[idx].origin;
            if !self.is_excluded(res) && self.can_share_val(func, res) {
                // Keep the original load live as `actual` while forwarding all downstream uses to
                // `target`. Flush `pending_dead_stores` so DSE never drops a store observed by the
                // kept shadow load.
                self.record_subst(func, res, target);
                self.changed = true;
                self.shadow_checks.push(GvnShadowSite {
                    pass: WitnessPass::Gvn,
                    block: bb,
                    anchor_val: res,
                    actual: ActualSource::Existing(res),
                    expected: target,
                    ty: res_ty,
                    origin,
                });
            } else {
                let orig_kind =
                    std::mem::replace(&mut func.plain_ops_mut(bb)[idx].kind, OpKind::Copy(target));
                self.changed = true;
                self.shadow_checks.push(GvnShadowSite {
                    pass: WitnessPass::Gvn,
                    block: bb,
                    anchor_val: res,
                    actual: ActualSource::EmitRead(Box::new(EmitReadSpec {
                        helper: None,
                        read_kind: orig_kind,
                    })),
                    expected: target,
                    ty: res_ty,
                    origin,
                });
            }
            true
        } else {
            // Rewrite in-place to `Copy(target)` so the eliminated load no longer reads memory
            // (preserving `pending_dead_stores` and avoiding uninit-cell reads if a preceding
            // overwritten store is DSE'd). Only substitute uses when `!is_excluded(res)` so an
            // `OpKind::Move(res)` never moves `target`.
            func.plain_ops_mut(bb)[idx].kind = OpKind::Copy(target);
            self.changed = true;
            if self.can_share_val(func, res) && self.can_share_val(func, target) {
                self.record_subst(func, res, target);
            }
            false
        }
    }

    fn classify_interior_obj_use(&self, func: &Func, op: &Op, u: ValueId) -> UseAuditStep {
        use mires_jir_ssa::repr::NativeMapAction;

        match &op.kind {
            OpKind::Discriminant(base) if *base == u => UseAuditStep::Leaf,
            OpKind::Drop {
                root: Root::Value(rv),
                path,
                glue: DropGlue::None,
            } if *rv == u && !path_uses_val(path, u) => UseAuditStep::Leaf,
            OpKind::Field { base, .. } if *base == u => {
                let Some(f_res) = op.result else {
                    return UseAuditStep::Leaf;
                };
                let f_def = func.values[f_res];
                if f_def.carrier != Carrier::Baseline
                    || self.table.crosses_transparent_union(f_def.ty)
                {
                    return UseAuditStep::Reject;
                }
                if self.table.is_indirect(f_def.ty) || self.table.needs_clone(f_def.ty) {
                    if indirect_deref_needs_clone(self.table, f_def).is_some() {
                        UseAuditStep::Push(f_res, TrackKind::InteriorObj)
                    } else {
                        UseAuditStep::Reject
                    }
                } else {
                    UseAuditStep::Leaf
                }
            }
            OpKind::BorrowView {
                root: Root::Value(rv),
                path,
                mutable: false,
            } if *rv == u && !path_uses_val(path, u) => {
                let Some(r_res) = op.result else {
                    return UseAuditStep::Leaf;
                };
                if func.values[r_res].carrier == Carrier::Baseline {
                    UseAuditStep::Push(r_res, TrackKind::InteriorRef)
                } else {
                    UseAuditStep::Reject
                }
            }
            OpKind::NativeMap(nm) => match &nm.action {
                NativeMapAction::Has { key, .. } if key.preserve_orig() != Some(u) => {
                    UseAuditStep::Leaf
                }
                NativeMapAction::Probe { map, key }
                    if *map != u && key.preserve_orig() != Some(u) =>
                {
                    UseAuditStep::Leaf
                }
                _ => UseAuditStep::Reject,
            },
            _ => UseAuditStep::Reject,
        }
    }

    fn classify_interior_ref_use(&self, func: &Func, op: &Op, u: ValueId) -> UseAuditStep {
        use mires_jir_ssa::repr::{NativeMapAction, NativeRcAction, NativeVecAction, SoaVecAction};

        match &op.kind {
            OpKind::Drop {
                root: Root::Value(rv),
                path,
                glue: DropGlue::None,
            } if *rv == u && !path_uses_val(path, u) => UseAuditStep::Leaf,
            OpKind::Copy(src) | OpKind::Move(src) if *src == u => {
                let Some(r_res) = op.result else {
                    return UseAuditStep::Leaf;
                };
                if func.values[r_res].carrier == Carrier::Baseline {
                    UseAuditStep::Push(r_res, TrackKind::InteriorRef)
                } else {
                    UseAuditStep::Reject
                }
            }
            OpKind::BorrowView {
                root: Root::Value(rv),
                path,
                mutable: false,
            } if *rv == u && !path_uses_val(path, u) => {
                let Some(r_res) = op.result else {
                    return UseAuditStep::Leaf;
                };
                if func.values[r_res].carrier == Carrier::Baseline {
                    UseAuditStep::Push(r_res, TrackKind::InteriorRef)
                } else {
                    UseAuditStep::Reject
                }
            }
            OpKind::Cast {
                kind,
                v: src,
                from,
                to,
            } if *src == u => {
                let safe_shared_cast = (*kind == CastKind::Subtype
                    && shared_ref_pointee_unpeeled(self.table, *from).is_some()
                    && shared_ref_pointee_unpeeled(self.table, *to).is_some())
                    || (*kind == CastKind::PointerCoercion
                        && is_shared_array_to_slice_coercion(self.table, *from, *to))
                    || (is_pure_str_to_bytes_cast(self.table, *kind, *from, *to)
                        && shared_ref_pointee_unpeeled(self.table, *to).is_some());
                if !safe_shared_cast {
                    return UseAuditStep::Reject;
                }
                let Some(r_res) = op.result else {
                    return UseAuditStep::Leaf;
                };
                if func.values[r_res].carrier == Carrier::Baseline {
                    UseAuditStep::Push(r_res, TrackKind::InteriorRef)
                } else {
                    UseAuditStep::Reject
                }
            }
            OpKind::Deref(ptr) if *ptr == u => {
                let Some(d_res) = op.result else {
                    return UseAuditStep::Leaf;
                };
                let d_def = func.values[d_res];
                if d_def.carrier != Carrier::Baseline
                    || self.table.crosses_transparent_union(d_def.ty)
                {
                    return UseAuditStep::Reject;
                }
                if self.table.is_indirect(d_def.ty) || self.table.needs_clone(d_def.ty) {
                    if indirect_deref_needs_clone(self.table, d_def).is_some() {
                        UseAuditStep::Push(d_res, TrackKind::InteriorObj)
                    } else {
                        UseAuditStep::Reject
                    }
                } else {
                    UseAuditStep::Leaf
                }
            }
            OpKind::Unary {
                op: crate::jir::semantic::UnaryOp::PtrMetadata,
                v: src,
                ..
            } if *src == u => {
                if op.result.is_none_or(|r| {
                    func.values[r].carrier == Carrier::Baseline
                        && is_pure_non_ptr_scalar_ty(self.table, func.values[r].ty)
                }) {
                    UseAuditStep::Leaf
                } else {
                    UseAuditStep::Reject
                }
            }
            OpKind::Binary {
                op:
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::Cmp,
                ..
            } => {
                if op.result.is_none_or(|r| {
                    func.values[r].carrier == Carrier::Baseline
                        && is_pure_non_ptr_scalar_ty(self.table, func.values[r].ty)
                }) {
                    UseAuditStep::Leaf
                } else {
                    UseAuditStep::Reject
                }
            }
            OpKind::NativeMap(nm) => match &nm.action {
                NativeMapAction::Has { key, .. } if key.preserve_orig() != Some(u) => {
                    UseAuditStep::Leaf
                }
                NativeMapAction::Len { .. } | NativeMapAction::IsEmpty { .. } => UseAuditStep::Leaf,
                NativeMapAction::Probe { map, key }
                    if *map != u && key.preserve_orig() != Some(u) =>
                {
                    UseAuditStep::Leaf
                }
                _ => UseAuditStep::Reject,
            },
            OpKind::NativeVec(nv) => match nv.action {
                NativeVecAction::Len { .. }
                | NativeVecAction::IsEmpty { .. }
                | NativeVecAction::Capacity { .. } => UseAuditStep::Leaf,
                NativeVecAction::AsSlice { vec } if vec == u => match op.result {
                    None => UseAuditStep::Leaf,
                    Some(r) if func.values[r].carrier == Carrier::Baseline => {
                        UseAuditStep::Push(r, TrackKind::InteriorRef)
                    }
                    Some(_) => UseAuditStep::Reject,
                },
                _ => UseAuditStep::Reject,
            },
            OpKind::SoaVec(soa) => match soa.action {
                SoaVecAction::Capacity { .. } => UseAuditStep::Leaf,
                SoaVecAction::AsSlice { vec } if vec == u => match op.result {
                    None => UseAuditStep::Leaf,
                    Some(r) if func.values[r].carrier == Carrier::Baseline => {
                        UseAuditStep::Push(r, TrackKind::InteriorRef)
                    }
                    Some(_) => UseAuditStep::Reject,
                },
                _ => UseAuditStep::Reject,
            },
            OpKind::NativeRc(rc) => match rc.action {
                NativeRcAction::PtrEq { .. } | NativeRcAction::WeakPtrEq { .. } => {
                    UseAuditStep::Leaf
                }
                NativeRcAction::Deref { recv } if recv == u => match op.result {
                    None => UseAuditStep::Leaf,
                    Some(r) if func.values[r].carrier == Carrier::Baseline => {
                        UseAuditStep::Push(r, TrackKind::InteriorRef)
                    }
                    Some(_) => UseAuditStep::Reject,
                },
                _ => UseAuditStep::Reject,
            },
            OpKind::Call {
                callee,
                semantic,
                args,
                ..
            } => {
                if may_mutate_memory(op, func, self.table, self.interns, self.effects) {
                    return UseAuditStep::Reject;
                }
                let Some(c_res) = op.result else {
                    return UseAuditStep::Leaf;
                };
                if func.values[c_res].carrier != Carrier::Baseline {
                    return UseAuditStep::Reject;
                }
                let is_shared_view_call = matches!(
                    callee,
                    RCallee::Direct { .. } | RCallee::Runtime { .. } | RCallee::Nop
                ) && matches!(
                    semantic,
                    CallSemantic::Standard(
                        StandardOperation::StringAsStr
                            | StandardOperation::NativeStrAsStr
                            | StandardOperation::VecAsSlice
                            | StandardOperation::NativeVecAsSlice
                            | StandardOperation::RcDeref
                            | StandardOperation::NativeRcDeref
                    )
                ) && args.len() == 1
                    && args[0] == u;
                if is_shared_view_call {
                    UseAuditStep::Push(c_res, TrackKind::InteriorRef)
                } else if is_pure_non_ptr_scalar_ty(self.table, func.values[c_res].ty) {
                    UseAuditStep::Leaf
                } else {
                    UseAuditStep::Reject
                }
            }
            OpKind::Intrinsic { .. } => {
                if !may_mutate_memory(op, func, self.table, self.interns, self.effects)
                    && op.result.is_none_or(|r| {
                        func.values[r].carrier == Carrier::Baseline
                            && is_pure_non_ptr_scalar_ty(self.table, func.values[r].ty)
                    })
                {
                    UseAuditStep::Leaf
                } else {
                    UseAuditStep::Reject
                }
            }
            _ => UseAuditStep::Reject,
        }
    }

    /// Audits an indirect `OpKind::Deref(ptr)` result `v` at its definition block `def_bb` by
    /// iteratively walking every use of `v` and every transitive interior sub-object or immutable
    /// borrow derived from `v`. Fails closed on any mutation, move, escape, terminator/invoke use,
    /// or worklist overflow.
    fn audit_indirect_deref(
        &self,
        func: &Func,
        v: ValueId,
        def_bb: RBlockId,
    ) -> IndirectDerefAudit {
        let Some(use_index) = self.indirect_uses.as_ref() else {
            return IndirectDerefAudit::Unused;
        };
        let root_uses = &use_index.uses[v];
        let has_real_use = root_uses.iter().any(|&loc| match loc {
            IndirectUseLoc::TermOrInvoke => true,
            IndirectUseLoc::PlainOp { bb, idx } => !matches!(
                func.blocks[bb].plain_ops[idx as usize].kind,
                OpKind::Drop {
                    root: Root::Value(rv),
                    glue: DropGlue::None,
                    ..
                } if rv == v
            ),
        });
        if !has_real_use {
            return IndirectDerefAudit::Unused;
        }
        if (self.val_flags[v] & (FLAG_WRITTEN | FLAG_MOVED)) != 0 {
            return IndirectDerefAudit::Escaping;
        }

        let mut visited: BTreeMap<ValueId, TrackKind> = BTreeMap::new();
        visited.insert(v, TrackKind::InteriorObj);
        let mut work: Vec<(ValueId, TrackKind)> = vec![(v, TrackKind::InteriorObj)];
        let mut all_uses_in_def_block = true;
        let mut max_use_idx_in_def_block = 0u32;
        let mut interior_objs: Vec<ValueId> = Vec::new();

        while let Some((u, kind)) = work.pop() {
            match kind {
                TrackKind::InteriorObj => {
                    if (self.val_flags[u] & (FLAG_WRITTEN | FLAG_MOVED)) != 0 {
                        return IndirectDerefAudit::Escaping;
                    }
                    interior_objs.push(u);
                }
                TrackKind::InteriorRef => {
                    if (self.val_flags[u] & FLAG_WRITTEN) != 0 {
                        return IndirectDerefAudit::Escaping;
                    }
                }
            }
            for &loc in &use_index.uses[u] {
                let IndirectUseLoc::PlainOp { bb, idx } = loc else {
                    return IndirectDerefAudit::Escaping;
                };
                if bb != def_bb {
                    all_uses_in_def_block = false;
                } else if idx > max_use_idx_in_def_block {
                    max_use_idx_in_def_block = idx;
                }
                let op = &func.blocks[bb].plain_ops[idx as usize];
                let step = match kind {
                    TrackKind::InteriorObj => self.classify_interior_obj_use(func, op, u),
                    TrackKind::InteriorRef => self.classify_interior_ref_use(func, op, u),
                };
                match step {
                    UseAuditStep::Leaf => {}
                    UseAuditStep::Push(next_val, next_kind) => {
                        if let Some(&prev_kind) = visited.get(&next_val) {
                            if prev_kind != next_kind {
                                return IndirectDerefAudit::Escaping;
                            }
                        } else {
                            if visited.len() >= MAX_INDIRECT_AUDIT_VALUES {
                                return IndirectDerefAudit::Escaping;
                            }
                            visited.insert(next_val, next_kind);
                            work.push((next_val, next_kind));
                        }
                    }
                    UseAuditStep::Reject => return IndirectDerefAudit::Escaping,
                }
            }
        }

        IndirectDerefAudit::ReadOnly {
            all_uses_in_def_block,
            max_use_idx_in_def_block,
            interior_objs,
        }
    }

    /// Attempts to forward an indirect `OpKind::Deref(ptr)` result `res` to a dominating strictly
    /// read-only `target` under Case 1 (both read-only) or Case 2 (dead read-only `target` hand-off
    /// to a single surviving `res`).
    fn try_forward_indirect_deref(
        &mut self,
        func: &Func,
        site: (RBlockId, usize),
        res: ValueId,
        target: ValueId,
        needs_clone: bool,
        res_is_readonly: bool,
    ) -> bool {
        let (bb, idx) = site;
        if self.shadow_vals.contains(&target)
            || func.values[target].ty != func.values[res].ty
            || func.values[target].carrier != Carrier::Baseline
        {
            return false;
        }
        let reuse_state = self.indirect_deref_reuse.get(&target).copied();
        if reuse_state == Some(IndirectReuseState::HandedOff) {
            return false;
        }
        let Some(rec) = self.indirect_deref_info.get(&target) else {
            return false;
        };
        if rec
            .interior_objs
            .iter()
            .any(|o| self.handed_off_indirect_objects.contains(o))
        {
            return false;
        }

        // Case 1: both `target` and `res` are strictly read-only and non-escaping. Safe even when
        // `needs_clone == true` and across dominated blocks/merges.
        if res_is_readonly {
            self.indirect_deref_reuse
                .insert(target, IndirectReuseState::SharedReadOnly);
            self.record_subst(func, res, target);
            return true;
        }

        // Case 2: dead read-only `target` handed off once to a single surviving `res`.
        // Requires:
        // - `target` has never been shared (Case 1) or handed off (Case 2), and no interior enum
        //   field of `target` was shared via `LoadKey::IndirectObjectField`.
        // - `rec.merge_epoch == self.merge_epoch` (single-predecessor chain from `def_bb` to `bb`,
        //   proving `bb` executes at most once per dynamic execution of `target`).
        // - `!needs_clone || rec.def_bb == bb` (never hoist a `needs_clone` deref hand-off across a
        //   conditional branch).
        // - Every use of `target` and all of its transitive interior sub-objects / immutable
        //   borrows resides strictly inside `rec.def_bb` (and strictly before `idx` if same block).
        let can_handoff = reuse_state.is_none()
            && !rec
                .interior_objs
                .iter()
                .any(|o| self.shared_indirect_objects.contains(o))
            && rec.merge_epoch == self.merge_epoch
            && (!needs_clone || rec.def_bb == bb)
            && rec.all_uses_in_def_block
            && (rec.def_bb != bb || (rec.max_use_idx_in_def_block as usize) < idx);
        if !can_handoff {
            return false;
        }

        self.indirect_deref_reuse
            .insert(target, IndirectReuseState::HandedOff);
        for &obj in &rec.interior_objs {
            self.handed_off_indirect_objects.insert(obj);
        }
        // `target` now inherits all mutations/writes/moves/escapes of `res`; keep `val_flags`
        // conservative and evict `target` from snapshot/borrow caches.
        self.val_flags[target] |= self.val_flags[res] | FLAG_EXCLUDED | FLAG_MUTATED;
        self.deref_alias.retain(|&k, _| k != target);
        self.thin_borrows
            .retain(|(root, _), _| *root != PlaceRoot::Value(target));
        self.record_subst(func, res, target);
        true
    }

    fn try_cse_indirect_deref_op(
        &mut self,
        func: &Func,
        bb: RBlockId,
        idx: usize,
        ptr: ValueId,
        res: ValueId,
        res_def: ValueDef,
    ) -> bool {
        let Some(needs_clone) = indirect_deref_needs_clone(self.table, res_def) else {
            return false;
        };
        if self.table.crosses_transparent_union(func.values[ptr].ty) {
            return false;
        }
        let base_key = self.deref_load_key(func, ptr, res_def.ty);
        let alias_key = self
            .alias_place_load_key(func, &base_key)
            .and_then(to_indirect_deref_load_key);
        let Some(key) = to_indirect_deref_load_key(base_key) else {
            return false;
        };

        let res_audit = self.audit_indirect_deref(func, res, bb);
        if matches!(res_audit, IndirectDerefAudit::Unused) {
            return false;
        }
        let res_is_readonly = matches!(res_audit, IndirectDerefAudit::ReadOnly { .. });

        if let Some(existing) = self.lookup_load_with_alias(&key, alias_key.as_ref()) {
            let target = self.resolve_subst(existing);
            if target != res
                && self.try_forward_indirect_deref(
                    func,
                    (bb, idx),
                    res,
                    target,
                    needs_clone,
                    res_is_readonly,
                )
            {
                return true;
            }
        }

        if let IndirectDerefAudit::ReadOnly {
            all_uses_in_def_block,
            max_use_idx_in_def_block,
            interior_objs,
        } = res_audit
        {
            self.indirect_deref_info.insert(
                res,
                IndirectDerefRecord {
                    def_bb: bb,
                    merge_epoch: self.merge_epoch,
                    all_uses_in_def_block,
                    max_use_idx_in_def_block,
                    interior_objs,
                },
            );
            self.loads.insert(key, res);
            if let Some(ak) = alias_key {
                self.loads.insert(ak, res);
            }
        }
        false
    }

    pub(super) fn analyze_deref_op(
        &mut self,
        func: &mut FuncMut<'_>,
        bb: RBlockId,
        idx: usize,
        ptr: ValueId,
        op_result: Option<ValueId>,
        pending_dead_stores: &mut PendingStores,
    ) {
        let mut forwarded = false;
        let mut elim_read_in_place = false;
        if let Some(res) = op_result {
            let res_def = func.values[res];
            if !self.is_mutated(res) && is_cse_result_ty(self.table, res_def) {
                let key = self.deref_load_key(func, ptr, res_def.ty);
                let alias_key = self.alias_place_load_key(func, &key);
                if let Some(existing) = self.lookup_load_with_alias(&key, alias_key.as_ref()) {
                    let target = self.resolve_subst(existing);
                    let kept_shadow_read = self.forward_scalar_load(func, bb, idx, res, target);
                    forwarded = true;
                    elim_read_in_place = !kept_shadow_read;
                } else if self.can_share_val(func, res) {
                    self.loads.insert(key, res);
                    if let Some(ak) = alias_key {
                        self.loads.insert(ak, res);
                    }
                }
            } else if self.indirect_uses.is_some() {
                forwarded = self.try_cse_indirect_deref_op(func, bb, idx, ptr, res, res_def);
            }
            if !forwarded && res_def.carrier == Carrier::Baseline && !self.is_written(res) {
                if let Some(place) = self.resolve_safe_deref_place(func, ptr) {
                    self.deref_alias.insert(res, place);
                }
            }
        }
        if !elim_read_in_place {
            self.flush_pending_dead_stores_on_deref(func, ptr, pending_dead_stores);
        }
    }

    pub(super) fn analyze_cell_load_op(
        &mut self,
        func: &mut FuncMut<'_>,
        bb: RBlockId,
        idx: usize,
        cell: CellId,
        op_result: Option<ValueId>,
        pending_dead_stores: &mut PendingStores,
    ) {
        let mut forwarded = false;
        let mut kept_shadow_read = false;
        if let Some(res) = op_result {
            let res_def = func.values[res];
            if !self.is_mutated(res) && is_cse_result_ty(self.table, res_def) {
                let key = LoadKey::Place {
                    root: PlaceRoot::Cell(cell),
                    path: Vec::new(),
                    ty: res_def.ty,
                };
                if let Some(&existing) = self.loads.get(&key) {
                    let target = self.resolve_subst(existing);
                    kept_shadow_read = self.forward_scalar_load(func, bb, idx, res, target);
                    forwarded = true;
                } else if self.can_share_val(func, res) {
                    self.loads.insert(key, res);
                }
            }
            if !forwarded && res_def.carrier == Carrier::Baseline && !self.is_written(res) {
                self.deref_alias
                    .insert(res, (PlaceRoot::Cell(cell), Vec::new()));
            }
        }
        if !forwarded || kept_shadow_read {
            pending_dead_stores.clear();
        }
    }

    pub(super) fn update_pending_dead_stores_for_other_op(
        &self,
        func: &Func,
        op: &Op,
        pending_dead_stores: &mut PendingStores,
    ) {
        if pending_dead_stores.is_empty() {
            return;
        }
        match &op.kind {
            OpKind::Const(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Unary { .. }
            | OpKind::VtableEq { .. } => {}
            // Indirect/cloned `Copy`/`Repeat` reads through a JS object/array reference that may
            // alias a previously loaded `Cell` or `&mut` place; preserve pending stores only for
            // direct scalar copies.
            OpKind::Copy(src) | OpKind::Repeat { v: src, .. }
                if !self.table.is_indirect(func.values[*src].ty)
                    && !self.table.needs_clone(func.values[*src].ty) => {}
            OpKind::Binary { op: bin, ty, .. }
                if (PureBinOp::from_binary_typed(self.table, *bin, *ty).is_some()
                    && *bin != BinaryOp::Offset)
                    || matches!(
                        bin,
                        BinaryOp::AddWithOverflow
                            | BinaryOp::SubWithOverflow
                            | BinaryOp::MulWithOverflow
                    ) => {}
            OpKind::Cast { kind, from, to, .. }
                if PureCastKind::from_cast_typed(self.table, *kind, *from, *to).is_some() => {}
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            OpKind::Intrinsic { name, .. }
                if self
                    .interns
                    .and_then(|i| i.str(*name))
                    .is_some_and(is_pure_total_intrinsic) => {}
            OpKind::Call {
                semantic: semantic @ CallSemantic::Host(_),
                args,
                ..
            } if self.interns.is_some_and(|i| {
                classify_pure_js_string_op(func, self.table, i, semantic, args, op.result).is_some()
            }) => {}
            OpKind::BorrowView { root, path, .. } => {
                // `Proj::Deref` after step 0 (or at step 0 of a `Cell`) loads an intermediate
                // pointer from memory; flush conservatively in that case.
                let loads_pointer = match root {
                    Root::Cell(_) => path.contains(&Proj::Deref),
                    Root::Value(_) => path
                        .get(1..)
                        .is_some_and(|tail| tail.contains(&Proj::Deref)),
                };
                if loads_pointer {
                    pending_dead_stores.clear();
                }
            }
            _ => pending_dead_stores.clear(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use mires_object::index_vec::IndexVec;

    use crate::jir::interns::StrId;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{FuncBuilder, OpKind, Proj, RTerm, Root};
    use crate::jir::semantic::{AbiSignature, ConstTree, DefinitionId, ItemId, Signature, TypeId};
    use crate::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts,
        JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructMeta, TypeDescriptor,
        TypeKind, VariantDescriptor, WireEnumRepr,
    };
    use crate::jir::TypeTable;
    use crate::opt::gvn;

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const U8: TypeId = TypeId(2);
    const KIND: TypeId = TypeId(3);
    const NODE: TypeId = TypeId(4);
    const MUT_REF_NODE: TypeId = TypeId(5);
    const MUT_REF_U32: TypeId = TypeId(6);
    const MUT_REF_KIND: TypeId = TypeId(7);
    const MUT_RAW_U32: TypeId = TypeId(8);

    fn make_enum_node_table() -> TypeTable {
        let mut table = TypeTable::new();
        let mut u32_js = JsFacts::plain(U32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: u32_js,
        });
        let mut u8_js = JsFacts::plain(U8);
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
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: u8_js,
        });

        // Tagged indirect enum `Kind { A(u32), B(u32) }`.
        let mut kind_js = JsFacts::plain(KIND);
        kind_js.is_indirect = true;
        kind_js.needs_clone = true;
        kind_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        let variants = IndexVec::from(vec![
            VariantDescriptor {
                name: StrId(10),
                logical_discr: 0,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 4,
                }]),
            },
            VariantDescriptor {
                name: StrId(11),
                logical_discr: 1,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 4,
                }]),
            },
        ]);
        table.insert(TypeDescriptor {
            id: KIND,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants,
                    result_ok_variant: None,
                    tag_key: None,
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: kind_js,
        });

        // `struct Node { kind: Kind, flags: u32 }`
        let mut node_js = JsFacts::plain(NODE);
        node_js.is_indirect = true;
        node_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: NODE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 101,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(13),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(14)),
                            ty: KIND,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(15)),
                            ty: U32,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: node_js,
        });

        for (id, pointee, form) in [
            (MUT_REF_NODE, NODE, PointerForm::Thin),
            (MUT_REF_U32, U32, PointerForm::Slot),
            (MUT_REF_KIND, KIND, PointerForm::Thin),
        ] {
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(form);
            table.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js,
            });
        }
        let mut raw_js = JsFacts::plain(MUT_RAW_U32);
        raw_js.shape = JsShape::Pointer(PointerForm::Slot);
        table.insert(TypeDescriptor {
            id: MUT_RAW_U32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: raw_js,
        });
        table
    }

    fn mk_builder(args: Vec<TypeId>, result: TypeId) -> FuncBuilder {
        let params = args.len() as u16;
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                arguments: args,
                result,
                abi: AbiSignature {
                    parameters: params,
                    ..AbiSignature::default()
                },
            },
        )
    }

    fn add_operands(
        func: &crate::jir::repr::Func,
        sum: crate::jir::repr::ValueId,
    ) -> (crate::jir::repr::ValueId, crate::jir::repr::ValueId) {
        let op = func.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .find(|op| op.result == Some(sum))
            .expect("sum op exists");
        match op.kind {
            OpKind::Binary { l, r, .. } => (l, r),
            ref other => panic!("expected Binary op for sum, got {other:?}"),
        }
    }

    #[test]
    fn discriminant_survives_disjoint_sibling_field_and_variant_payload_stores() {
        let table = make_enum_node_table();
        let entry = FuncBuilder::ENTRY;

        // 1. Disjoint sibling field store (`node.flags = 1`) preserves `Discriminant(node.kind)`.
        let mut b = mk_builder(vec![MUT_REF_NODE], U8);
        let node = b.param(MUT_REF_NODE, O);
        let node_val = b.op(entry, OpKind::Deref(node), NODE, O);
        let k1 = b.op(
            entry,
            OpKind::Field {
                base: node_val,
                variant: None,
                field: 0,
            },
            KIND,
            O,
        );
        let d1 = b.op(entry, OpKind::Discriminant(k1), U8, O);
        let p_flags = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(node),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_flags,
                v: one,
            },
            O,
        );
        let node_val2 = b.op(entry, OpKind::Deref(node), NODE, O);
        let k2 = b.op(
            entry,
            OpKind::Field {
                base: node_val2,
                variant: None,
                field: 0,
            },
            KIND,
            O,
        );
        let d2 = b.op(entry, OpKind::Discriminant(k2), U8, O);
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: crate::jir::semantic::BinaryOp::Add,
                l: d1,
                r: d2,
                ty: U8,
            },
            U8,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        func.verify(&table).expect("pre-GVN verifies");
        assert!(gvn::run(&mut func, &table, None));
        func.verify(&table).expect("post-GVN verifies");
        assert_eq!(
            add_operands(&func, sum),
            (d1, d1),
            "second Discriminant after disjoint Node.flags store must be CSE'd to d1"
        );

        // 2. Deeper variant payload field write (`node.kind.Downcast(0).Field(0) = 99`)
        //    preserves `Discriminant(node.kind)` on a separate-tag enum.
        let mut b = mk_builder(vec![MUT_REF_NODE], U8);
        let node = b.param(MUT_REF_NODE, O);
        let node_val = b.op(entry, OpKind::Deref(node), NODE, O);
        let k1 = b.op(
            entry,
            OpKind::Field {
                base: node_val,
                variant: None,
                field: 0,
            },
            KIND,
            O,
        );
        let d1 = b.op(entry, OpKind::Discriminant(k1), U8, O);
        let p_payload = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(node),
                path: vec![
                    Proj::Deref,
                    Proj::Field { field: 0, ty: KIND },
                    Proj::Downcast { variant: 0 },
                    Proj::Field { field: 0, ty: U32 },
                ],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        let val = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 99,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_payload,
                v: val,
            },
            O,
        );
        let d2 = b.op(entry, OpKind::Discriminant(k1), U8, O);
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: crate::jir::semantic::BinaryOp::Add,
                l: d1,
                r: d2,
                ty: U8,
            },
            U8,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        func.verify(&table).expect("pre-GVN verifies");
        assert!(gvn::run(&mut func, &table, None));
        func.verify(&table).expect("post-GVN verifies");
        assert_eq!(
            add_operands(&func, sum),
            (d1, d1),
            "Discriminant must survive strictly deeper tagged-enum variant payload store"
        );
    }

    #[test]
    fn discriminant_fails_closed_on_same_field_aliased_or_raw_store() {
        let table = make_enum_node_table();
        let entry = FuncBuilder::ENTRY;

        // 1. Overwriting `node.kind` itself (`Field(0)`) MUST invalidate `Discriminant(k1)`.
        let mut b = mk_builder(vec![MUT_REF_NODE, KIND], U8);
        let node = b.param(MUT_REF_NODE, O);
        let new_kind = b.param(KIND, O);
        let node_val = b.op(entry, OpKind::Deref(node), NODE, O);
        let k1 = b.op(
            entry,
            OpKind::Field {
                base: node_val,
                variant: None,
                field: 0,
            },
            KIND,
            O,
        );
        let d1 = b.op(entry, OpKind::Discriminant(k1), U8, O);
        let p_kind = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(node),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: KIND }],
                mutable: true,
            },
            MUT_REF_KIND,
            O,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_kind,
                v: new_kind,
            },
            O,
        );
        let d2 = b.op(entry, OpKind::Discriminant(k1), U8, O);
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: crate::jir::semantic::BinaryOp::Add,
                l: d1,
                r: d2,
                ty: U8,
            },
            U8,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        func.verify(&table).expect("pre-GVN verifies");
        assert!(!gvn::run(&mut func, &table, None));
        assert_eq!(
            add_operands(&func, sum),
            (d1, d2),
            "store to same enum field must invalidate cached Discriminant"
        );

        // 2. Store through a different root (`other.flags = 1`) MUST invalidate (potential alias).
        let mut b = mk_builder(vec![MUT_REF_NODE, MUT_REF_NODE], U8);
        let node = b.param(MUT_REF_NODE, O);
        let other = b.param(MUT_REF_NODE, O);
        let node_val = b.op(entry, OpKind::Deref(node), NODE, O);
        let k1 = b.op(
            entry,
            OpKind::Field {
                base: node_val,
                variant: None,
                field: 0,
            },
            KIND,
            O,
        );
        let d1 = b.op(entry, OpKind::Discriminant(k1), U8, O);
        let p_other_flags = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(other),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_other_flags,
                v: one,
            },
            O,
        );
        let d2 = b.op(entry, OpKind::Discriminant(k1), U8, O);
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: crate::jir::semantic::BinaryOp::Add,
                l: d1,
                r: d2,
                ty: U8,
            },
            U8,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        func.verify(&table).expect("pre-GVN verifies");
        assert!(!gvn::run(&mut func, &table, None));
        assert_eq!(
            add_operands(&func, sum),
            (d1, d2),
            "store to distinct pointer root must invalidate cached Discriminant"
        );

        // 3. Store through a raw pointer (`RawView`) MUST invalidate.
        let mut b = mk_builder(vec![MUT_REF_NODE], U8);
        let node = b.param(MUT_REF_NODE, O);
        let node_val = b.op(entry, OpKind::Deref(node), NODE, O);
        let k1 = b.op(
            entry,
            OpKind::Field {
                base: node_val,
                variant: None,
                field: 0,
            },
            KIND,
            O,
        );
        let d1 = b.op(entry, OpKind::Discriminant(k1), U8, O);
        let raw_flags = b.op(
            entry,
            OpKind::RawView {
                root: Root::Value(node),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: true,
            },
            MUT_RAW_U32,
            O,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: raw_flags,
                v: one,
            },
            O,
        );
        let d2 = b.op(entry, OpKind::Discriminant(k1), U8, O);
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: crate::jir::semantic::BinaryOp::Add,
                l: d1,
                r: d2,
                ty: U8,
            },
            U8,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        func.verify(&table).expect("pre-GVN verifies");
        assert!(!gvn::run(&mut func, &table, None));
        assert_eq!(
            add_operands(&func, sum),
            (d1, d2),
            "store through RawView must invalidate cached Discriminant"
        );
    }

    #[test]
    fn gvn_does_not_cse_shared_load_from_call_returned_ref_across_mutating_call() {
        // Review B #1: a `&T` returned by a call (such as `Vec::deref(&v) -> &[T]`) only lives
        // for the local borrow, NOT the whole function call. GVN must NOT classify it as a
        // caller-rooted freeze-shared read and CSE a load across a mutating call.
        const REF_U32: TypeId = TypeId(9);
        const UNIT: TypeId = TypeId(10);
        let mut table = make_enum_node_table();
        table.insert(TypeDescriptor {
            id: REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(REF_U32)
            },
        });
        table.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT),
        });

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 0xBEEF,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_REF_U32],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let p_mut = b.param(MUT_REF_U32, O);
        let r1 = b.op(
            entry,
            OpKind::Call {
                callee: crate::jir::repr::RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 1,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(1),
                },
                args: vec![p_mut],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: crate::jir::semantic::CallSemantic::Ordinary,
            },
            REF_U32,
            O,
        );
        let v1 = b.op(entry, OpKind::Deref(r1), U32, O);
        // Mutating call on `p_mut` invalidates the pointee.
        b.effect(
            entry,
            OpKind::Call {
                callee: crate::jir::repr::RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 2,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(2),
                },
                args: vec![p_mut],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: crate::jir::semantic::CallSemantic::Ordinary,
            },
            O,
        );
        let v2 = b.op(entry, OpKind::Deref(r1), U32, O);
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: crate::jir::semantic::BinaryOp::Add,
                l: v1,
                r: v2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        func.verify(&table).expect("pre-GVN verifies");
        assert!(
            !gvn::run(&mut func, &table, None),
            "GVN must NOT CSE Deref(call_returned_ref) across a mutating call"
        );
        assert_eq!(
            add_operands(&func, sum),
            (v1, v2),
            "second Deref must not be replaced with stale first read"
        );
    }
}
