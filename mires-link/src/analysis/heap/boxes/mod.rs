//! Per-type `_boxes` WeakMap tracking, `raw_field_projected_defs`, `plain_box_only`,
//! direct ref-copy elision, and ZST/field-slot address-observation analysis.

#![deny(clippy::wildcard_enum_match_arm)]

mod direct_copy;
mod field_refs;
mod scanner;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use mires_object::jir::semantic::DefinitionId;
use mires_object::jir::types::{AdtKind, TypeId, TypeKind, TypeTable};

use crate::analysis::byte_views::ByteViewPlan;
use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;

use super::{
    debug_enabled, debug_verbose, non_adt_box_key, non_adt_elem_key, NonAdtBoxKey, NonAdtElemKey,
    RawAllocReach, TrackedSet, ZstKey,
};

pub use direct_copy::direct_ref_copy_one_casts_with_pod_flat;
pub(crate) use field_refs::path_uses_value;
pub(super) use field_refs::{
    apply_pending_field_slot_borrows, canonicalize_field_ref_deps, compute_safe_field_ref_params,
    extract_func_field_ref_param_summaries, solve_safe_field_ref_params_from_summaries,
    FieldRefCallDep, FieldRefParamSummary, FieldRefUse, FieldSlotKey, FnRefUses,
    PendingFieldSlotBorrow,
};
#[cfg(test)]
pub(super) use scanner::scan_func_for_boxes;
pub(super) use scanner::{
    scan_func_for_boxes_partition, scan_func_for_boxes_with_tails, BoxScanEnv,
};

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct BoxedSet {
    pub(super) boxed_defs: BTreeSet<DefinitionId>,
    pub(super) boxed_non_adt_keys: BTreeSet<NonAdtBoxKey>,
    pub(super) boxed_array_elems: BTreeSet<NonAdtElemKey>,
    pub(super) all_arrays_boxed: bool,
    pub(super) all_non_adt_boxed: bool,
    pub(super) all_adts_boxed: bool,
}

impl BoxedSet {
    pub(super) fn any_boxed(&self) -> bool {
        self.all_adts_boxed
            || self.all_non_adt_boxed
            || !self.boxed_defs.is_empty()
            || !self.boxed_non_adt_keys.is_empty()
    }

    pub(super) fn is_empty(&self) -> bool {
        !self.any_boxed() && !self.all_arrays_boxed && self.boxed_array_elems.is_empty()
    }

    pub(super) fn merge(&mut self, other: BoxedSet) {
        self.boxed_defs.extend(other.boxed_defs);
        self.boxed_non_adt_keys.extend(other.boxed_non_adt_keys);
        self.boxed_array_elems.extend(other.boxed_array_elems);
        self.all_arrays_boxed |= other.all_arrays_boxed;
        self.all_non_adt_boxed |= other.all_non_adt_boxed;
        self.all_adts_boxed |= other.all_adts_boxed;
    }

    pub(super) fn merge_ref(&mut self, other: &BoxedSet) {
        self.boxed_defs.extend(other.boxed_defs.iter().copied());
        self.boxed_non_adt_keys
            .extend(other.boxed_non_adt_keys.iter().cloned());
        self.boxed_array_elems
            .extend(other.boxed_array_elems.iter().copied());
        self.all_arrays_boxed |= other.all_arrays_boxed;
        self.all_non_adt_boxed |= other.all_non_adt_boxed;
        self.all_adts_boxed |= other.all_adts_boxed;
    }

    fn record(&mut self, table: &TypeTable, pod_flat: Option<&PodFlatPlan>, ty: TypeId) {
        let peeled = table.peeled(ty);
        if !table.is_indirect(peeled) || !value::is_slot_pointee(table, peeled) {
            return;
        }
        if let Some(TypeKind::Array { element, .. }) = table.get(peeled).map(|d| &d.kind) {
            self.boxed_array_elems
                .insert(non_adt_elem_key(table, *element));
            return;
        }
        if pod_flat.is_some_and(|pf| pf.contains(table, peeled)) {
            self.boxed_array_elems
                .insert(non_adt_elem_key(table, peeled));
            return;
        }
        let Some(desc) = table.get(peeled) else {
            self.all_adts_boxed = true;
            self.all_non_adt_boxed = true;
            self.all_arrays_boxed = true;
            return;
        };
        match &desc.kind {
            TypeKind::Adt { def, .. } => {
                self.boxed_defs.insert(*def);
            }
            TypeKind::Dynamic { .. } => {
                // Dynamic pointee itself doesn't name a concrete ADT; concrete sources are recorded
                // at the `CastKind::PointerCoercion` (unsize) site.
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => match non_adt_box_key(table, peeled) {
                Some(key) => {
                    self.boxed_non_adt_keys.insert(key);
                }
                None => {
                    self.all_non_adt_boxed = true;
                }
            },
        }
    }
    fn into_tracked(
        self,
    ) -> (
        TrackedSet<DefinitionId>,
        TrackedSet<NonAdtBoxKey>,
        TrackedSet<NonAdtElemKey>,
    ) {
        (
            TrackedSet::from_parts(self.all_adts_boxed, self.boxed_defs),
            TrackedSet::from_parts(self.all_non_adt_boxed, self.boxed_non_adt_keys),
            TrackedSet::from_parts(self.all_arrays_boxed, self.boxed_array_elems),
        )
    }
}

/// Peels pointer/wrapper layers (`&T`, `&mut T`, `*const T`, `*mut T`, `Box<T>`, `Unique<T>`,
/// `NonNull<T>`, `Pin<P>`) down to `(pointee, is_raw)` where `is_raw` is `false` only when the
/// underlying pointer layer is a safe Rust reference (`&T` / `&mut T`).
fn peel_unsize_pointee(table: &TypeTable, mut ty: TypeId) -> Option<(TypeId, bool)> {
    for _ in 0..8 {
        let peeled = table.peeled(ty);
        match table.get(peeled).map(|d| &d.kind)? {
            TypeKind::Reference { pointee, .. } => {
                return Some((table.peeled(*pointee), false));
            }
            TypeKind::RawPointer { pointee, .. } => {
                return Some((table.peeled(*pointee), true));
            }
            TypeKind::Adt { kind, .. } => {
                let fields = match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        fields.as_slice()
                    }
                    AdtKind::Enum { variants, .. } => {
                        if variants.len() == 1 {
                            variants[mires_object::jir::types::VariantIdx(0)]
                                .fields
                                .as_slice()
                        } else {
                            return Some((peeled, true));
                        }
                    }
                    AdtKind::Opaque => return Some((peeled, true)),
                };
                let mut non_zst = fields.iter().filter(|f| !table.is_zst(f.ty));
                let first = non_zst.next()?;
                if non_zst.next().is_some() {
                    return Some((peeled, true));
                }
                ty = first.ty;
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => return Some((peeled, true)),
        }
    }
    None
}

pub(crate) fn target_is_dynamic(table: &TypeTable, ty: TypeId) -> bool {
    dyn_principal_of_target(table, ty).is_some()
}

/// Extracts `Some(principal)` when `ty` targets a trait object (either directly as `&dyn Tr` /
/// `Box<dyn Tr>` / `Rc<dyn Tr>` / `*const dyn Tr` or via an unsized DST tail `Struct<dyn Tr>`),
/// where inner `Some(def)` is the principal trait's [`DefinitionId`] and inner `None` represents
/// a principal-less/auto-trait-only `dyn Send` (fail-closed opaque). Returns `None` when `ty`
/// does not target a trait object.
pub(super) fn dyn_principal_of_target(
    table: &TypeTable,
    ty: TypeId,
) -> Option<Option<DefinitionId>> {
    let (pointee, _) = peel_unsize_pointee(table, ty)?;
    dyn_principal_of_pointee(table, pointee)
}

/// Extracts `Some(principal)` when pointee `ty` is a `TypeKind::Dynamic` or has a `Dynamic`
/// unsized tail; `None` if `ty` is not dynamic.
pub(super) fn dyn_principal_of_pointee(
    table: &TypeTable,
    ty: TypeId,
) -> Option<Option<DefinitionId>> {
    let peeled = table.peeled(ty);
    if let Some(TypeKind::Dynamic { principal, .. }) = table.get(peeled).map(|d| &d.kind) {
        return Some(*principal);
    }
    table.unsized_tail(peeled).and_then(|tail| {
        if let Some(TypeKind::Dynamic { principal, .. }) =
            table.get(table.peeled(tail.ty)).map(|d| &d.kind)
        {
            Some(*principal)
        } else {
            None
        }
    })
}

/// Lifetime-independent key for a ZST pointer pointee (e.g. `core::fmt::rt::Opaque` vs `()`),
/// allowing type-erased reference casts (`&T as *const Opaque`) to remain isolated from unrelated
/// ZST pointer operations (`*const () as usize` in `Arc::drop`).
pub(super) fn zst_key_of(table: &TypeTable, ty: TypeId) -> ZstKey {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return ZstKey::Other;
    };
    match &desc.kind {
        TypeKind::Tuple(elems) => {
            if elems.is_empty() {
                ZstKey::Unit
            } else {
                ZstKey::Other
            }
        }
        TypeKind::Adt { def, .. } => ZstKey::Adt(*def),
        TypeKind::Array { length, .. } => {
            if *length == 0 {
                ZstKey::Array0
            } else {
                ZstKey::Other
            }
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Slice(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => ZstKey::Other,
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct BoxScanAcc {
    pub(super) boxed: BoxedSet,
    pub(super) copy_one_boxed: BoxedSet,
    pub(super) tail_adts: BoxedSet,
    /// Concrete types unsized to principal-less/opaque `dyn` (merged when `any_opaque_dyn_unref`).
    pub(super) dyn_unsized: BoxedSet,
    pub(super) dyn_unsized_zsts: TrackedSet<ZstKey>,
    /// Concrete types unsized to a specific principal trait `DefinitionId`, isolated per principal
    /// so `unref` on e.g. `dyn Any` does not box types unsized to `dyn Fn` / `dyn Display`.
    pub(super) dyn_unsized_by_principal: BTreeMap<DefinitionId, BoxedSet>,
    pub(super) dyn_unsized_zsts_by_principal: BTreeMap<DefinitionId, TrackedSet<ZstKey>>,
    /// Principal traits observed in a reachable `dyn` `unref` / raw-cast hazard.
    pub(super) dyn_unref_principals: BTreeSet<DefinitionId>,
    /// Trait-object supertrait upcast edges `(from_principal, to_principal)`: `unref` on `to`
    /// propagates backward to `from`.
    pub(super) dyn_upcast_edges: BTreeSet<(DefinitionId, DefinitionId)>,
    /// Fail-closed fallback when an opaque/principal-less `dyn` undergoes `unref` or upcast.
    pub(super) any_opaque_dyn_unref: bool,
    /// True whenever a pointer-identity-only immutable `from_ref` was elided from `boxed`: keeps
    /// `plain_box_only = false` so `__rt.box(x)` retains `_boxed` identity caching while avoiding
    /// `_track_field`/`_track_elem` over-emission.
    pub(super) has_identity_only_raw_ptrs: bool,
    /// Indirect ADTs whose immutable `from_ref(&T)` flows strictly to `HashMap`/`HashSet` keys
    /// (elided from `boxed` iff no other type in the program is boxed).
    pub(super) identity_map_key_ptrs: BoxedSet,
    pub(super) zst_erased_refs: BTreeMap<ZstKey, BoxedSet>,
    pub(super) zst_ptr_edges: BTreeSet<(ZstKey, ZstKey)>,
    pub(super) observed_zst_ptrs: BTreeSet<ZstKey>,
    pub(super) zst_field_containers: BTreeMap<ZstKey, BoxedSet>,
    pub(super) ref_to_raw_zst_ptrs: BTreeSet<ZstKey>,
    pub(super) field_slot_containers: BTreeMap<FieldSlotKey, BoxedSet>,
    pub(super) slot_ptr_edges: BTreeSet<(FieldSlotKey, FieldSlotKey)>,
    pub(super) slot_to_zst_edges: BTreeSet<(FieldSlotKey, ZstKey)>,
    pub(super) observed_slot_ptrs: BTreeSet<FieldSlotKey>,
    pub(super) ref_to_raw_slot_ptrs: BTreeSet<FieldSlotKey>,
    pub(super) needs_weakmap_box: BTreeSet<DefinitionId>,
    pub(super) raw_field_projected: BoxedSet,
}

pub(super) struct BoxFinalizeCtx {
    pub(super) typed_heap_enabled: bool,
    pub(super) raw_alloc_reach: RawAllocReach,
    pub(super) byte_views: ByteViewPlan,
    pub(super) has_fallback_fn: bool,
}

impl BoxScanAcc {
    #[inline]
    #[cfg(test)]
    pub(super) fn has_any_dyn_unref(&self) -> bool {
        self.any_opaque_dyn_unref || !self.dyn_unref_principals.is_empty()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.boxed.is_empty()
            && self.copy_one_boxed.is_empty()
            && self.tail_adts.is_empty()
            && self.dyn_unsized.is_empty()
            && self.dyn_unsized_zsts.is_empty()
            && self.dyn_unsized_by_principal.is_empty()
            && self.dyn_unsized_zsts_by_principal.is_empty()
            && self.dyn_unref_principals.is_empty()
            && self.dyn_upcast_edges.is_empty()
            && !self.any_opaque_dyn_unref
            && !self.has_identity_only_raw_ptrs
            && self.identity_map_key_ptrs.is_empty()
            && self.zst_erased_refs.is_empty()
            && self.zst_ptr_edges.is_empty()
            && self.observed_zst_ptrs.is_empty()
            && self.zst_field_containers.is_empty()
            && self.ref_to_raw_zst_ptrs.is_empty()
            && self.field_slot_containers.is_empty()
            && self.slot_ptr_edges.is_empty()
            && self.slot_to_zst_edges.is_empty()
            && self.observed_slot_ptrs.is_empty()
            && self.ref_to_raw_slot_ptrs.is_empty()
            && self.needs_weakmap_box.is_empty()
            && self.raw_field_projected.is_empty()
    }

    pub(super) fn mark_all_boxed(&mut self) {
        self.boxed.all_adts_boxed = true;
        self.boxed.all_non_adt_boxed = true;
        self.boxed.all_arrays_boxed = true;
    }

    pub(super) fn merge_ref(&mut self, other: &BoxScanAcc) {
        self.boxed.merge_ref(&other.boxed);
        self.copy_one_boxed.merge_ref(&other.copy_one_boxed);
        self.tail_adts.merge_ref(&other.tail_adts);
        self.dyn_unsized.merge_ref(&other.dyn_unsized);
        self.dyn_unsized_zsts.merge(other.dyn_unsized_zsts.clone());
        for (&principal, set) in &other.dyn_unsized_by_principal {
            self.dyn_unsized_by_principal
                .entry(principal)
                .or_default()
                .merge_ref(set);
        }
        for (&principal, zsts) in &other.dyn_unsized_zsts_by_principal {
            self.dyn_unsized_zsts_by_principal
                .entry(principal)
                .or_default()
                .merge(zsts.clone());
        }
        self.dyn_unref_principals
            .extend(other.dyn_unref_principals.iter().copied());
        self.dyn_upcast_edges
            .extend(other.dyn_upcast_edges.iter().copied());
        self.any_opaque_dyn_unref |= other.any_opaque_dyn_unref;
        self.has_identity_only_raw_ptrs |= other.has_identity_only_raw_ptrs;
        self.identity_map_key_ptrs
            .merge_ref(&other.identity_map_key_ptrs);
        for (key, set) in &other.zst_erased_refs {
            self.zst_erased_refs.entry(*key).or_default().merge_ref(set);
        }
        self.zst_ptr_edges
            .extend(other.zst_ptr_edges.iter().copied());
        self.observed_zst_ptrs
            .extend(other.observed_zst_ptrs.iter().copied());
        for (key, set) in &other.zst_field_containers {
            self.zst_field_containers
                .entry(*key)
                .or_default()
                .merge_ref(set);
        }
        self.ref_to_raw_zst_ptrs
            .extend(other.ref_to_raw_zst_ptrs.iter().copied());
        for (key, set) in &other.field_slot_containers {
            self.field_slot_containers
                .entry(*key)
                .or_default()
                .merge_ref(set);
        }
        self.slot_ptr_edges
            .extend(other.slot_ptr_edges.iter().copied());
        self.slot_to_zst_edges
            .extend(other.slot_to_zst_edges.iter().copied());
        self.observed_slot_ptrs
            .extend(other.observed_slot_ptrs.iter().copied());
        self.ref_to_raw_slot_ptrs
            .extend(other.ref_to_raw_slot_ptrs.iter().copied());
        self.needs_weakmap_box
            .extend(other.needs_weakmap_box.iter().copied());
        self.raw_field_projected
            .merge_ref(&other.raw_field_projected);
    }

    pub(super) fn merge(&mut self, other: BoxScanAcc) {
        self.boxed.merge(other.boxed);
        self.copy_one_boxed.merge(other.copy_one_boxed);
        self.tail_adts.merge(other.tail_adts);
        self.dyn_unsized.merge(other.dyn_unsized);
        self.dyn_unsized_zsts.merge(other.dyn_unsized_zsts);
        for (principal, set) in other.dyn_unsized_by_principal {
            self.dyn_unsized_by_principal
                .entry(principal)
                .or_default()
                .merge(set);
        }
        for (principal, zsts) in other.dyn_unsized_zsts_by_principal {
            self.dyn_unsized_zsts_by_principal
                .entry(principal)
                .or_default()
                .merge(zsts);
        }
        self.dyn_unref_principals.extend(other.dyn_unref_principals);
        self.dyn_upcast_edges.extend(other.dyn_upcast_edges);
        self.any_opaque_dyn_unref |= other.any_opaque_dyn_unref;
        self.has_identity_only_raw_ptrs |= other.has_identity_only_raw_ptrs;
        self.identity_map_key_ptrs
            .merge(other.identity_map_key_ptrs);
        for (key, set) in other.zst_erased_refs {
            self.zst_erased_refs.entry(key).or_default().merge(set);
        }
        self.zst_ptr_edges.extend(other.zst_ptr_edges);
        self.observed_zst_ptrs.extend(other.observed_zst_ptrs);
        for (key, set) in other.zst_field_containers {
            self.zst_field_containers.entry(key).or_default().merge(set);
        }
        self.ref_to_raw_zst_ptrs.extend(other.ref_to_raw_zst_ptrs);
        for (key, set) in other.field_slot_containers {
            self.field_slot_containers
                .entry(key)
                .or_default()
                .merge(set);
        }
        self.slot_ptr_edges.extend(other.slot_ptr_edges);
        self.slot_to_zst_edges.extend(other.slot_to_zst_edges);
        self.observed_slot_ptrs.extend(other.observed_slot_ptrs);
        self.ref_to_raw_slot_ptrs.extend(other.ref_to_raw_slot_ptrs);
        self.needs_weakmap_box.extend(other.needs_weakmap_box);
        self.raw_field_projected.merge(other.raw_field_projected);
    }

    /// Closes ZST / direct-field-slot observation edges backward, prunes WeakMap-unobserved
    /// identity-free ADTs under Tier A, and yields the finalized `_boxes` / ZST tracking sets.
    pub(super) fn finalize(mut self, ctx: BoxFinalizeCtx) -> FinalizedBoxes {
        let BoxFinalizeCtx {
            typed_heap_enabled,
            raw_alloc_reach,
            byte_views,
            has_fallback_fn,
        } = ctx;
        let eff_non_rc_raw_alloc = raw_alloc_reach.non_rc();
        let raw_alloc_reachable = raw_alloc_reach.any();
        // Lockstep with `lower/js/mod.rs::is_direct_ref_copy_cast`: whenever direct ref-copy
        // elision is inactive, merge `copy_one_boxed` back into `boxed` so `__rt.box(...)` stays
        // tracked for those types.
        if !typed_heap_enabled || eff_non_rc_raw_alloc || !byte_views.elide_scale_scalar() {
            self.needs_weakmap_box
                .extend(self.copy_one_boxed.boxed_defs.iter().copied());
            self.boxed.merge(self.copy_one_boxed);
        }
        if raw_alloc_reachable {
            self.boxed.merge(self.tail_adts);
        }
        // Close `dyn_unref_principals` backward along `DynUpcast` edges (`Sub -> Super`).
        loop {
            let mut changed = false;
            for &(from_p, to_p) in &self.dyn_upcast_edges {
                if self.dyn_unref_principals.contains(&to_p)
                    && self.dyn_unref_principals.insert(from_p)
                {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let any_dyn_unref = !self.dyn_unref_principals.is_empty() || self.any_opaque_dyn_unref;
        if self.any_opaque_dyn_unref {
            self.needs_weakmap_box
                .extend(self.dyn_unsized.boxed_defs.iter().copied());
            self.boxed.merge(self.dyn_unsized);
            for (_, set) in std::mem::take(&mut self.dyn_unsized_by_principal) {
                self.needs_weakmap_box
                    .extend(set.boxed_defs.iter().copied());
                self.boxed.merge(set);
            }
        } else {
            for principal in &self.dyn_unref_principals {
                if let Some(set) = self.dyn_unsized_by_principal.remove(principal) {
                    self.needs_weakmap_box
                        .extend(set.boxed_defs.iter().copied());
                    self.boxed.merge(set);
                }
            }
        }
        // Close observed ZST pointer types backward along `*const Z1 -> *const Z2` casts.
        loop {
            let mut changed = false;
            for &(from_z, to_z) in &self.zst_ptr_edges {
                if self.observed_zst_ptrs.contains(&to_z) && self.observed_zst_ptrs.insert(from_z) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if debug_verbose() {
            eprintln!(
                "[heap.zst.dump] erased_keys={:?} obs_keys={:?} edges={:?}",
                self.zst_erased_refs
                    .iter()
                    .map(|(k, v)| (*k, v.boxed_defs.len()))
                    .collect::<Vec<_>>(),
                self.observed_zst_ptrs,
                self.zst_ptr_edges,
            );
        }
        let mut any_observed_zst_erasure = false;
        for (zkey, set) in std::mem::take(&mut self.zst_erased_refs) {
            if self.observed_zst_ptrs.contains(&zkey) {
                any_observed_zst_erasure = true;
                self.needs_weakmap_box
                    .extend(set.boxed_defs.iter().copied());
                self.boxed.merge(set);
            }
        }
        let mut observed_zst_fields = if has_fallback_fn {
            TrackedSet::All
        } else {
            TrackedSet::Exact(
                self.observed_zst_ptrs
                    .intersection(&self.ref_to_raw_zst_ptrs)
                    .copied()
                    .collect(),
            )
        };
        if self.any_opaque_dyn_unref {
            observed_zst_fields.merge(self.dyn_unsized_zsts);
            for (_, zsts) in std::mem::take(&mut self.dyn_unsized_zsts_by_principal) {
                observed_zst_fields.merge(zsts);
            }
        } else {
            for principal in &self.dyn_unref_principals {
                if let Some(zsts) = self.dyn_unsized_zsts_by_principal.remove(principal) {
                    observed_zst_fields.merge(zsts);
                }
            }
        }
        for (zkey, set) in std::mem::take(&mut self.zst_field_containers) {
            if observed_zst_fields.contains(&zkey) {
                self.needs_weakmap_box
                    .extend(set.boxed_defs.iter().copied());
                self.boxed.merge(set);
            }
        }
        // Close observed direct-field-slot pointer keys backward along ZST erasures and
        // pointer-to-pointer casts, then mark indirect containers whose borrowed direct fields
        // (`{ $b: container, $o: "field" }`) may have their address/ordering resolved via `_boxes`.
        for &(fkey, zkey) in &self.slot_to_zst_edges {
            if self.observed_zst_ptrs.contains(&zkey) {
                self.observed_slot_ptrs.insert(fkey);
            }
        }
        loop {
            let mut changed = false;
            for &(from_k, to_k) in &self.slot_ptr_edges {
                if self.observed_slot_ptrs.contains(&to_k) && self.observed_slot_ptrs.insert(from_k)
                {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if debug_verbose() {
            eprintln!(
                "[heap.slot.dump] obs={:?} ref2raw={:?} raw_field_proj={} field_slot_keys={:?}",
                self.observed_slot_ptrs,
                self.ref_to_raw_slot_ptrs,
                self.raw_field_projected.boxed_defs.len(),
                self.field_slot_containers
                    .iter()
                    .map(|(k, v)| (*k, v.boxed_defs.len()))
                    .collect::<Vec<_>>(),
            );
        }
        for (fkey, set) in std::mem::take(&mut self.field_slot_containers) {
            if self.observed_slot_ptrs.contains(&fkey) && self.ref_to_raw_slot_ptrs.contains(&fkey)
            {
                self.needs_weakmap_box
                    .extend(set.boxed_defs.iter().copied());
                self.boxed.merge(set);
            }
        }
        self.needs_weakmap_box
            .extend(self.raw_field_projected.boxed_defs.iter().copied());

        // Map-key-only immutable `from_ref(&T)`: when `T` is the sole indirect ADT whose address
        // is observed via `from_ref` (and zero other types are boxed or have `dyn_unref` / ZST
        // erasure), no parent struct `Outer` can ever have its address compared against
        // `&Outer.t`, so `_track_field`/`_track_elem` is unnecessary for `T` (while keeping
        // `plain_box_only = false` so `__rt.box(x)` preserves object identity). Otherwise fail
        // closed and merge `identity_map_key_ptrs` into `boxed`.
        if !self.identity_map_key_ptrs.is_empty() {
            let sole_adt_only = self.boxed.is_empty()
                && !self.any_opaque_dyn_unref
                && self.dyn_unref_principals.is_empty()
                && !any_observed_zst_erasure
                && !has_fallback_fn
                && !self.identity_map_key_ptrs.all_adts_boxed
                && !self.identity_map_key_ptrs.all_non_adt_boxed
                && !self.identity_map_key_ptrs.all_arrays_boxed
                && self.identity_map_key_ptrs.boxed_non_adt_keys.is_empty()
                && self.identity_map_key_ptrs.boxed_array_elems.is_empty()
                && self.identity_map_key_ptrs.boxed_defs.len() <= 1;
            if sole_adt_only {
                self.has_identity_only_raw_ptrs = true;
            } else {
                self.needs_weakmap_box
                    .extend(self.identity_map_key_ptrs.boxed_defs.iter().copied());
                self.boxed.merge(self.identity_map_key_ptrs);
            }
        }

        // Per-ADT identity-free plain-struct pruning is sound under Tier A (`!eff_non_rc_raw_alloc`),
        // including `RawAllocReach::RcOnly`: unsized-tail `RcInner`/`ArcInner` ADTs and any
        // principal-scoped `dyn_unref` concrete ADTs are already in `needs_weakmap_box` and
        // retained in `boxed_defs`, while `plain_box_only` (which rewrites global `__rt.box` to
        // skip `_boxes` entirely) still requires `!raw_alloc_reachable && !has_identity_only_raw_ptrs`.
        let can_prune_identity_free_defs = typed_heap_enabled
            && !eff_non_rc_raw_alloc
            && byte_views.elide_scale_scalar()
            && !has_fallback_fn
            && !self.any_opaque_dyn_unref
            && !any_observed_zst_erasure
            && !self.boxed.all_adts_boxed
            && !self.boxed.all_non_adt_boxed
            && self.boxed.boxed_non_adt_keys.is_empty();
        let mut plain_box_only = false;
        if can_prune_identity_free_defs {
            self.boxed
                .boxed_defs
                .retain(|def| self.needs_weakmap_box.contains(def));
            if !raw_alloc_reachable
                && !self.has_identity_only_raw_ptrs
                && self.boxed.boxed_defs.is_empty()
            {
                plain_box_only = true;
            }
        }
        let any_boxed = self.boxed.any_boxed();
        if debug_enabled() {
            eprintln!(
                "[heap.box] any_boxed={} plain_box_only={} all_adts={} all_non_adt={} boxed_defs={} dyn_unref={} dyn_unref_principals={} zst_obs={} weakmap_defs={}",
                any_boxed,
                plain_box_only,
                self.boxed.all_adts_boxed,
                self.boxed.all_non_adt_boxed,
                self.boxed.boxed_defs.len(),
                any_dyn_unref,
                self.dyn_unref_principals.len(),
                any_observed_zst_erasure,
                self.needs_weakmap_box.len(),
            );
        }
        let (boxed_defs, boxed_non_adt_keys, boxed_array_elems) = self.boxed.into_tracked();
        let mut raw_field_projected_defs = self.raw_field_projected.boxed_defs;
        // Mirror boxed `NonAdtBoxKey::Tuple` keys into `raw_field_projected_defs` under the
        // reserved synthetic `TUPLE_BOX_DEF_CRATE_ID` namespace so `solve_unboxed_box_types`
        // stays fail-closed for `Box<Tuple, Global>` identically in Monolithic and ThinLTO.
        if boxed_non_adt_keys.is_all() {
            raw_field_projected_defs.insert(super::unboxed_box::ALL_NON_ADT_BOXED_SENTINEL_DEF);
        } else if let Some(keys) = boxed_non_adt_keys.exact() {
            for key in keys {
                if matches!(key, NonAdtBoxKey::Tuple(_)) {
                    raw_field_projected_defs.insert(super::unboxed_box::tuple_box_pointee_def(key));
                }
            }
        }
        FinalizedBoxes {
            boxed_defs,
            boxed_non_adt_keys,
            boxed_array_elems,
            raw_field_projected_defs,
            raw_field_projected_non_adt_keys: self.raw_field_projected.boxed_non_adt_keys,
            observed_zst_fields,
            plain_box_only,
        }
    }
}

pub(super) struct FinalizedBoxes {
    pub(super) boxed_defs: TrackedSet<DefinitionId>,
    pub(super) boxed_non_adt_keys: TrackedSet<NonAdtBoxKey>,
    pub(super) boxed_array_elems: TrackedSet<NonAdtElemKey>,
    pub(super) raw_field_projected_defs: BTreeSet<DefinitionId>,
    pub(super) raw_field_projected_non_adt_keys: BTreeSet<NonAdtBoxKey>,
    pub(super) observed_zst_fields: TrackedSet<ZstKey>,
    pub(super) plain_box_only: bool,
}
