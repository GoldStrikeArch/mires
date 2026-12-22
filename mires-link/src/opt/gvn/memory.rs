//! Memory-place resolution, disjointness proofs, mutation classification, pure-load CSE,
//! store-to-load forwarding, and intra-block dead-store elimination for GVN.

use std::collections::BTreeMap;

use mires_object::index_vec::IndexVec;

use crate::analysis::effects::{
    classify_pure_js_string_op, Purity as EffectsPurity, Summaries as EffectsSummaries,
};
use crate::jir::interns::Interns;
use crate::jir::repr::{
    Carrier, CellId, Func, FuncMut, Op, OpKind, Proj, RBlockId, RCallee, Root, ValueId,
};
use crate::jir::semantic::{BinaryOp, CallSemantic, DropGlue, StandardOperation, TypeId};
use crate::jir::types::{AdtKind, FieldIdx, TypeKind, VariantIdx};
use crate::jir::TypeTable;
use crate::lower::semantic_ops;

use crate::opt::dynamic_witness::{ActualSource, EmitReadSpec, GvnShadowSite, WitnessPass};

use super::key::{
    is_cse_result_ty, peeled_desc, LoadKey, PlaceRoot, ProjKey, PureBinOp, PureCastKind,
};
use super::rewrite::GvnState;

pub(in crate::opt) const FLAG_EXCLUDED: u8 = 1 << 0;
pub(in crate::opt) const FLAG_MUTATED: u8 = 1 << 1;
pub(in crate::opt) const FLAG_WRITTEN: u8 = 1 << 2;

pub(in crate::opt) type DefsTable = IndexVec<ValueId, Option<(RBlockId, u32)>>;

pub(super) type PendingStores = BTreeMap<(PlaceRoot, Vec<ProjKey>), (usize, TypeId)>;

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
                flags[m] |= FLAG_EXCLUDED;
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
    }
    (defs, flags)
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
/// aggregates.
pub(in crate::opt) fn is_safe_ref_place(
    func: &Func,
    table: &TypeTable,
    root: PlaceRoot,
    path: &[ProjKey],
) -> bool {
    safe_place_target_ty(func, table, root, path).is_some()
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

/// Exhaustive soundness check: returns `true` if `op` may mutate memory or observe a barrier that
/// invalidates cached loads in Table 2.
pub(in crate::opt) fn may_mutate_memory(
    op: &Op,
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
) -> bool {
    let is_read_only_callee = |link_name| {
        interns
            .zip(effects)
            .and_then(|(i, e)| e.callee(i, link_name))
            .is_some_and(|summary| summary.purity <= EffectsPurity::Read)
    };
    match &op.kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::CellLoad(_)
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::VtableEq { .. }
        | OpKind::Cast { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_) => false,

        OpKind::SetField { .. }
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellStore { .. }
        | OpKind::StoreThrough { .. }
        | OpKind::Host { .. }
        | OpKind::SpillWrite { .. } => true,
        OpKind::NativeMap(m) => m.action.is_mutating(),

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
                    StandardOperation::StrLen | StandardOperation::StrIsAscii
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
            self.subst.insert(res, target);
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
            self.subst.insert(res, target);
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

    /// Invalidates cached loads and snapshot aliases on `OpKind::StoreThrough { ptr, .. }`,
    /// preserving only cached `LoadKey::Place` entries provably disjoint from the written
    /// field or constant index on the exact same base place.
    fn invalidate_store_through_resolved(
        &mut self,
        func: &Func,
        resolved: Option<(PlaceRoot, &[ProjKey])>,
    ) {
        let Some((store_root, store_path)) = resolved else {
            self.clear_loads();
            return;
        };
        let has_disjoint_step = store_path
            .iter()
            .any(|step| matches!(step, ProjKey::Field { .. } | ProjKey::ConstIndex { .. }));
        if !has_disjoint_step || !is_safe_ref_place(func, self.table, store_root, store_path) {
            self.clear_loads();
            return;
        }
        let table = self.table;
        self.loads.retain(|load_key, _| match load_key {
            LoadKey::Place { root, path, .. } => {
                places_provably_disjoint(func, table, store_root, store_path, *root, path)
            }
            LoadKey::RawPlace { .. }
            | LoadKey::Discriminant { .. }
            | LoadKey::StdRead { .. }
            | LoadKey::NativeMapLen { .. }
            | LoadKey::NativeMapIsEmpty { .. }
            | LoadKey::NativeMapHas { .. }
            | LoadKey::NativeMapProbe { .. }
            | LoadKey::NativeMapSlotReadVal { .. }
            | LoadKey::NativeMapTier1Field { .. } => false,
        });
        self.deref_alias.retain(|_, (alias_root, alias_path)| {
            places_provably_disjoint(func, table, store_root, store_path, *alias_root, alias_path)
        });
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
        if !self.loads.is_empty() || !self.deref_alias.is_empty() {
            self.invalidate_store_through_resolved(
                func,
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
            && !self.is_excluded(v)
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
            if !self.is_excluded(res) {
                // Keep the original load live as `actual` while forwarding all downstream uses to
                // `target`. Flush `pending_dead_stores` so DSE never drops a store observed by the
                // kept shadow load.
                self.subst.insert(res, target);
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
            if !self.is_excluded(res) {
                self.subst.insert(res, target);
            }
            false
        }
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
        let mut kept_shadow_read = false;
        if let Some(res) = op_result {
            let res_def = func.values[res];
            if !self.is_mutated(res) && is_cse_result_ty(self.table, res_def) {
                let key = self.deref_load_key(func, ptr, res_def.ty);
                let alias_key = self.alias_place_load_key(func, &key);
                if let Some(existing) = self.lookup_load_with_alias(&key, alias_key.as_ref()) {
                    let target = self.resolve_subst(existing);
                    kept_shadow_read = self.forward_scalar_load(func, bb, idx, res, target);
                    forwarded = true;
                } else if !self.is_excluded(res) {
                    self.loads.insert(key, res);
                    if let Some(ak) = alias_key {
                        self.loads.insert(ak, res);
                    }
                }
            }
            if !forwarded && res_def.carrier == Carrier::Baseline && !self.is_written(res) {
                if let Some(place) = self.resolve_safe_deref_place(func, ptr) {
                    self.deref_alias.insert(res, place);
                }
            }
        }
        if !forwarded || kept_shadow_read {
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
                } else if !self.is_excluded(res) {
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
            OpKind::Binary { op: bin, .. }
                if (PureBinOp::from_binary(*bin).is_some() && *bin != BinaryOp::Offset)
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
