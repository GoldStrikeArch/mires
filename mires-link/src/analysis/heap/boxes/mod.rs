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
use mires_object::jir::types::{
    AdtKind, BoundaryKind, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};

use crate::analysis::byte_views::ByteViewPlan;
use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;

use super::{
    debug_enabled, debug_verbose, non_adt_box_key, non_adt_elem_key, NonAdtBoxKey, NonAdtElemKey,
    RawAllocReach, TrackedSet, ZstKey,
};

pub use direct_copy::direct_ref_copy_one_casts_with_plans;
pub(crate) use field_refs::path_uses_value;
pub(super) use field_refs::{
    apply_pending_field_slot_borrows, canonicalize_field_ref_deps, compute_safe_field_ref_params,
    extract_func_field_ref_param_summaries, solve_safe_field_ref_params_from_summaries,
    FieldRefCallDep, FieldRefParamSummary, FieldRefUse, FieldSlotKey, FnRefUses,
    PendingFieldSlotBorrow, SlotArgKey,
};
#[cfg(test)]
pub(super) use scanner::scan_func_for_boxes;
pub(super) use scanner::{
    scan_func_for_boxes_partition, scan_func_for_boxes_with_tails, BoxScanEnv,
};

/// Transitive inline-embedded ADT relationships recorded per boxed/identity ADT at scan time so
/// [`BoxScanAcc::finalize`] can verify that unrelated boxed ADTs cannot inline-embed an
/// `identity_map_key_ptrs` ADT without requiring a `TypeTable` during ThinLTO solving.
///
/// Always fails closed: any container ADT missing from `known` or listed in `opaque` is assumed to
/// potentially embed every ADT.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct AdtInlineEmbeds {
    pub(super) known: BTreeMap<DefinitionId, BTreeSet<DefinitionId>>,
    pub(super) opaque: BTreeSet<DefinitionId>,
}

impl AdtInlineEmbeds {
    pub(super) fn is_empty(&self) -> bool {
        self.known.is_empty() && self.opaque.is_empty()
    }

    pub(super) fn merge_ref(&mut self, other: &Self) {
        for (&def, embedded) in &other.known {
            self.known
                .entry(def)
                .or_default()
                .extend(embedded.iter().copied());
        }
        self.opaque.extend(other.opaque.iter().copied());
    }

    pub(super) fn merge(&mut self, other: Self) {
        for (def, embedded) in other.known {
            self.known.entry(def).or_default().extend(embedded);
        }
        self.opaque.extend(other.opaque);
    }

    /// Walks inline by-value fields of `root_peeled` (which must be `TypeKind::Adt { def, .. }`)
    /// without crossing heap-indirected containers (`Box`, `Vec`, `String`, `Rc`, `Arc`, maps/sets)
    /// or pointer/reference indirections. Records all transitively embedded ADT `DefinitionId`s,
    /// or marks `def` in `opaque` if any inline field is opaque/unknown.
    pub(super) fn record(
        &mut self,
        table: &TypeTable,
        root_def: DefinitionId,
        root_peeled: TypeId,
    ) {
        let mut visited = BTreeSet::new();
        let mut stack = Vec::new();
        let mut embedded = BTreeSet::new();
        let mut is_opaque = false;

        let push_adt_fields = |desc: &mires_object::jir::types::TypeDescriptor,
                               stack: &mut Vec<TypeId>,
                               is_opaque: &mut bool| {
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Box
                    | RepresentationCandidate::Vec
                    | RepresentationCandidate::String
                    | RepresentationCandidate::Rc
                    | RepresentationCandidate::Arc
                    | RepresentationCandidate::BTreeMap
            ) || matches!(
                desc.boundary_kind(),
                BoundaryKind::StdHashMap
                    | BoundaryKind::StdHashSet
                    | BoundaryKind::HostHashMap
                    | BoundaryKind::HostHashSet
                    | BoundaryKind::BTreeMap
                    | BoundaryKind::BTreeSet
            ) {
                return;
            }
            if let TypeKind::Adt { kind, .. } = &desc.kind {
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        stack.extend(fields.iter().map(|f| f.ty));
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                    AdtKind::Opaque => {
                        *is_opaque = true;
                    }
                }
            }
        };

        visited.insert(root_peeled);
        let Some(root_desc) = table.get(root_peeled) else {
            self.opaque.insert(root_def);
            return;
        };
        push_adt_fields(root_desc, &mut stack, &mut is_opaque);

        while let Some(ty) = stack.pop() {
            if is_opaque {
                break;
            }
            if !visited.insert(ty) {
                continue;
            }
            let Some(desc) = table.get(ty) else {
                is_opaque = true;
                break;
            };
            if let Some(tf) = desc.js.transparent {
                if tf.ty != ty {
                    stack.push(tf.ty);
                }
            }
            match &desc.kind {
                TypeKind::Adt { def, .. } => {
                    embedded.insert(*def);
                    push_adt_fields(desc, &mut stack, &mut is_opaque);
                }
                TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
                TypeKind::Array { element, .. }
                | TypeKind::Slice(element)
                | TypeKind::Pattern(element) => stack.push(*element),
                TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                    stack.extend(upvars.iter().copied());
                }
                TypeKind::Coroutine(cd) => {
                    stack.extend(cd.upvars.iter().copied());
                    stack.extend(cd.saved_locals.iter().map(|l| l.ty));
                }
                TypeKind::Opaque => {
                    is_opaque = true;
                }
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::Reference { .. }
                | TypeKind::RawPointer { .. }
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Foreign(_) => {}
            }
        }

        if is_opaque {
            self.opaque.insert(root_def);
        } else {
            self.known.entry(root_def).or_default().extend(embedded);
        }
    }

    /// Returns `true` when `container` may inline-embed `target` (fail-closed when unknown/opaque).
    #[inline]
    pub(super) fn may_embed(&self, container: DefinitionId, target: DefinitionId) -> bool {
        if container == target || self.opaque.contains(&container) {
            return true;
        }
        match self.known.get(&container) {
            Some(embedded) => embedded.contains(&target),
            None => true,
        }
    }
}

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
            || self.all_arrays_boxed
            || !self.boxed_defs.is_empty()
            || !self.boxed_non_adt_keys.is_empty()
            || !self.boxed_array_elems.is_empty()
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

    pub(super) fn record(
        &mut self,
        table: &TypeTable,
        pod_flat: Option<&PodFlatPlan>,
        ty: TypeId,
        embeds: &mut AdtInlineEmbeds,
    ) {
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
                embeds.record(table, *def, peeled);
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
/// where inner `Some(dyn_ty)` is the peeled region-erased `TypeKind::Dynamic` [`TypeId`] (so
/// distinct trait instantiations like `dyn Fn(Event)` vs `dyn Fn()` remain isolated) and inner
/// `None` represents a principal-less/auto-trait-only `dyn Send` (fail-closed opaque). Returns
/// `None` when `ty` does not target a trait object.
pub(super) fn dyn_principal_of_target(table: &TypeTable, ty: TypeId) -> Option<Option<TypeId>> {
    let (pointee, _) = peel_unsize_pointee(table, ty)?;
    dyn_principal_of_pointee(table, pointee)
}

/// Extracts `Some(principal)` when pointee `ty` is a `TypeKind::Dynamic` or has a `Dynamic`
/// unsized tail; `None` if `ty` is not dynamic.
///
/// Inner `Some(dyn_ty)` is the peeled `TypeKind::Dynamic` [`TypeId`] whenever the trait object
/// carries a principal trait (`principal.is_some()`), and `None` for principal-less `dyn`
/// (fail-closed opaque).
pub(super) fn dyn_principal_of_pointee(table: &TypeTable, ty: TypeId) -> Option<Option<TypeId>> {
    let peeled = table.peeled(ty);
    if let Some(TypeKind::Dynamic { principal, .. }) = table.get(peeled).map(|d| &d.kind) {
        return Some(principal.map(|_| peeled));
    }
    table.unsized_tail(peeled).and_then(|tail| {
        let tail_peeled = table.peeled(tail.ty);
        if let Some(TypeKind::Dynamic { principal, .. }) = table.get(tail_peeled).map(|d| &d.kind) {
            Some(principal.map(|_| tail_peeled))
        } else {
            None
        }
    })
}

/// Lifetime-independent key for a ZST pointer pointee (e.g. `core::fmt::rt::Opaque` vs `()`),
/// allowing type-erased reference casts (`&T as *const Opaque`) to remain isolated from unrelated
/// ZST pointer operations (`*const () as usize` in `Arc::drop`).
pub(super) fn zst_key_of(table: &TypeTable, ty: TypeId) -> ZstKey {
    let mut cur = ty;
    for _ in 0..8 {
        let peeled = table.peeled(cur);
        let Some(desc) = table.get(peeled) else {
            return ZstKey::Other;
        };
        match &desc.kind {
            TypeKind::Tuple(elems) => {
                return if elems.is_empty() {
                    ZstKey::Unit
                } else {
                    ZstKey::Other
                };
            }
            TypeKind::Adt { def, .. } => return ZstKey::Adt(*def),
            TypeKind::Array { element, length } => {
                if *length == 0 {
                    return ZstKey::Array0;
                }
                cur = *element;
            }
            TypeKind::Slice(element) => {
                cur = *element;
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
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
            | TypeKind::Foreign(_) => return ZstKey::Other,
        }
    }
    ZstKey::Other
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct BoxScanAcc {
    pub(super) boxed: BoxedSet,
    pub(super) copy_one_boxed: BoxedSet,
    pub(super) tail_adts: BoxedSet,
    /// Concrete types unsized to principal-less/opaque `dyn` (merged when `any_opaque_dyn_unref`).
    pub(super) dyn_unsized: BoxedSet,
    pub(super) dyn_unsized_zsts: TrackedSet<ZstKey>,
    /// Concrete types unsized to a specific normalized `TypeKind::Dynamic` `TypeId`, isolated per
    /// trait instantiation so `unref` on e.g. `dyn Fn(Event)` or `dyn Any` does not box types
    /// unsized to `dyn Fn()` or `dyn Display`.
    pub(super) dyn_unsized_by_principal: BTreeMap<TypeId, BoxedSet>,
    pub(super) dyn_unsized_zsts_by_principal: BTreeMap<TypeId, TrackedSet<ZstKey>>,
    /// Normalized `TypeKind::Dynamic` `TypeId`s observed in a reachable `dyn` `unref` / raw-cast
    /// hazard.
    pub(super) dyn_unref_principals: BTreeSet<TypeId>,
    /// Trait-object coercion/upcast edges `(from_dyn_ty, to_dyn_ty)`: `unref` on `to` propagates
    /// backward to `from`.
    pub(super) dyn_upcast_edges: BTreeSet<(TypeId, TypeId)>,
    /// Fail-closed fallback when an opaque/principal-less `dyn` undergoes `unref` or upcast.
    pub(super) any_opaque_dyn_unref: bool,
    /// True whenever a pointer-identity-only immutable `from_ref` was elided from `boxed`: keeps
    /// `plain_box_only = false` so `__rt.box(x)` retains `_boxed` identity caching while avoiding
    /// `_track_field`/`_track_elem` over-emission.
    pub(super) has_identity_only_raw_ptrs: bool,
    /// Indirect ADTs whose immutable `from_ref(&T)` flows strictly to `HashMap`/`HashSet` keys,
    /// elided from `boxed` iff no conflict or in-place slot overwrite exists.
    pub(super) identity_map_key_ptrs: BoxedSet,
    /// Indirect ADTs whose immutable `from_ref(&T)` flows strictly to `BinaryOp::Eq`/`Ne`
    /// (`StrictEqOnly`), forced into `boxed` iff an inline slot of `T` can be overwritten in place.
    pub(super) identity_eq_ptrs: BTreeSet<DefinitionId>,
    /// Indirect ADTs whose inline slots may be overwritten in place (`StoreThrough`, `SetField`,
    /// multi-store `CellStore`, mutating intrinsics/calls), disqualifying object-identity elision
    /// (`identity_map_key_ptrs` / `identity_eq_ptrs`) so `_track_elem`/`_track_field` preserve
    /// true slot provenance.
    pub(super) slot_mutated: BoxedSet,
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
    /// True whenever any reachable prefix/reproject pointer cast (`$pr`), escaping non-transparent
    /// field `RawView`, or `NativeRc` raw-pointer extraction can produce a `$pr` prefix pointer or
    /// string-keyed field slot. Merged into `has_escaping_field_slot_ptrs`.
    pub(super) has_prefix_or_field_raw_ptrs: bool,
    pub(super) adt_inline_embeds: AdtInlineEmbeds,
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
            && self.identity_eq_ptrs.is_empty()
            && self.slot_mutated.is_empty()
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
            && !self.has_prefix_or_field_raw_ptrs
            && self.adt_inline_embeds.is_empty()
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
        self.identity_eq_ptrs
            .extend(other.identity_eq_ptrs.iter().copied());
        self.slot_mutated.merge_ref(&other.slot_mutated);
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
        self.has_prefix_or_field_raw_ptrs |= other.has_prefix_or_field_raw_ptrs;
        self.adt_inline_embeds.merge_ref(&other.adt_inline_embeds);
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
        self.identity_eq_ptrs.extend(other.identity_eq_ptrs);
        self.slot_mutated.merge(other.slot_mutated);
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
        self.has_prefix_or_field_raw_ptrs |= other.has_prefix_or_field_raw_ptrs;
        self.adt_inline_embeds.merge(other.adt_inline_embeds);
    }

    /// Closes ZST / direct-field-slot observation edges backward, prunes WeakMap-unobserved
    /// identity-free ADTs under Tier A, and yields the finalized `_boxes` / ZST tracking sets.
    #[expect(
        clippy::too_many_lines,
        reason = "finalizes box-tracking closures across dyn_unref, ZST erasures, FieldSlotKey Ptr* splits, identity-free pruning, and narrowed sole_adt_only"
    )]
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
            let ptr_opaque_obs = self.observed_slot_ptrs.contains(&FieldSlotKey::PtrOpaque);
            for &(from_k, to_k) in &self.slot_ptr_edges {
                let to_obs =
                    self.observed_slot_ptrs.contains(&to_k) || (to_k.is_ptr() && ptr_opaque_obs);
                if to_obs && self.observed_slot_ptrs.insert(from_k) {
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
        let ptr_opaque_obs = self.observed_slot_ptrs.contains(&FieldSlotKey::PtrOpaque);
        let ptr_opaque_r2r = self.ref_to_raw_slot_ptrs.contains(&FieldSlotKey::PtrOpaque);
        for (fkey, set) in std::mem::take(&mut self.field_slot_containers) {
            let is_obs =
                self.observed_slot_ptrs.contains(&fkey) || (fkey.is_ptr() && ptr_opaque_obs);
            let is_r2r =
                self.ref_to_raw_slot_ptrs.contains(&fkey) || (fkey.is_ptr() && ptr_opaque_r2r);
            if is_obs && is_r2r {
                self.needs_weakmap_box
                    .extend(set.boxed_defs.iter().copied());
                self.boxed.merge(set);
            }
        }
        let is_slot_mut = |slot_mutated: &BoxedSet, embeds: &AdtInlineEmbeds, def: DefinitionId| {
            slot_mutated.all_adts_boxed
                || slot_mutated.boxed_defs.contains(&def)
                || slot_mutated
                    .boxed_defs
                    .iter()
                    .any(|&u_def| embeds.may_embed(u_def, def))
        };
        // Capture any boxed or WeakMap-tracked ADT that is also mutated via a slot/reference write
        // (for example `Cell<Vec<T>>::set`, `Cell<String>::replace`, `Cell<Vec<T>>::take`, or
        // std's stdout `Cell<Vec<u8>>`) BEFORE identity-free pruning and before extending
        // `needs_weakmap_box` with `raw_field_projected` defs. Keeping these defs in dedicated
        // `slot_mutated_boxed_defs` ensures `HeapPlan::needs_in_place_overwrite` returns `true`
        // (so `can_direct_plain_store` returns `false` and `write_indirect` overwrites `obj` in
        // place instead of clobbering a temporary 1-element `__rt.box(obj)` array) without
        // retaining identity-free defs in `boxed_defs` or polluting `raw_field_projected_defs`
        // (both of which turn on `_track_field`/`_track_elem` in `ty_needs_field_box_tracking`).
        let mut slot_mutated_boxed_defs = BTreeSet::new();
        for &def in self
            .boxed
            .boxed_defs
            .iter()
            .chain(self.needs_weakmap_box.iter())
        {
            if is_slot_mut(&self.slot_mutated, &self.adt_inline_embeds, def) {
                slot_mutated_boxed_defs.insert(def);
            }
        }
        self.needs_weakmap_box
            .extend(self.raw_field_projected.boxed_defs.iter().copied());

        // Per-ADT identity-free plain-struct pruning is sound under Tier A (`!eff_non_rc_raw_alloc`),
        // including `RawAllocReach::RcOnly`: unsized-tail `RcInner`/`ArcInner` ADTs and any
        // principal-scoped `dyn_unref` concrete ADTs are already in `needs_weakmap_box` and
        // retained in `boxed_defs`, while `plain_box_only` (which rewrites global `__rt.box` to
        // skip `_boxes` entirely) still requires `!raw_alloc_reachable && !has_identity_only_raw_ptrs`.
        // Prune identity-free plain structs before evaluating `identity_map_key_ptrs` so pruned
        // structs never spuriously block map-key-only ADT elision.
        let can_prune_identity_free_defs = typed_heap_enabled
            && !eff_non_rc_raw_alloc
            && byte_views.elide_scale_scalar()
            && !has_fallback_fn
            && !self.any_opaque_dyn_unref
            && !any_observed_zst_erasure
            && !self.boxed.all_adts_boxed
            && !self.boxed.all_non_adt_boxed
            && self.boxed.boxed_non_adt_keys.is_empty();
        if can_prune_identity_free_defs {
            self.boxed
                .boxed_defs
                .retain(|def| self.needs_weakmap_box.contains(def));
        }

        // Map-key-only immutable `from_ref(&T)`: every concrete type unsized to a principal in
        // `self.dyn_unref_principals` is already merged into `self.boxed` above. When an indirect
        // ADT `T` in `identity_map_key_ptrs` is not in `self.boxed` / `self.needs_weakmap_box`,
        // cannot be inline-embedded inside any remaining boxed ADT, boxed array element, boxed
        // non-ADT key, `raw_field_projected` ADT, or peer `identity_map_key_ptrs` ADT, and no
        // opaque/wildcard box hazard exists, no parent container can ever have its address
        // compared against `&Parent.t` or overwrite `T` through a boxed parent slot, so
        // `_track_field`/`_track_elem` is unnecessary for `T` (while keeping
        // `plain_box_only = false` so `__rt.box(x)` preserves object identity). Otherwise fail
        // closed and merge the conflicting entries into `boxed`.
        if !self.identity_map_key_ptrs.is_empty() {
            let env_clean = !self.any_opaque_dyn_unref
                && !any_observed_zst_erasure
                && !has_fallback_fn
                && !self.boxed.all_adts_boxed
                && !self.boxed.all_non_adt_boxed
                && !self.boxed.all_arrays_boxed
                && !self.identity_map_key_ptrs.all_adts_boxed
                && !self.identity_map_key_ptrs.all_non_adt_boxed
                && !self.identity_map_key_ptrs.all_arrays_boxed
                && self.identity_map_key_ptrs.boxed_non_adt_keys.is_empty()
                && self.identity_map_key_ptrs.boxed_array_elems.is_empty();
            if env_clean {
                let id_defs = std::mem::take(&mut self.identity_map_key_ptrs.boxed_defs);
                let mut elided_any = false;
                for &t_def in &id_defs {
                    let conflicts_with_boxed =
                        self.boxed.boxed_defs.contains(&t_def)
                            || self.needs_weakmap_box.contains(&t_def)
                            || self
                                .boxed
                                .boxed_defs
                                .iter()
                                .any(|&u_def| self.adt_inline_embeds.may_embed(u_def, t_def))
                            || self
                                .raw_field_projected
                                .boxed_defs
                                .iter()
                                .any(|&u_def| self.adt_inline_embeds.may_embed(u_def, t_def))
                            || self.boxed.boxed_array_elems.iter().any(|elem| {
                                elem_key_may_embed(&self.adt_inline_embeds, elem, t_def)
                            })
                            || self.boxed.boxed_non_adt_keys.iter().any(|key| {
                                non_adt_key_may_embed(&self.adt_inline_embeds, key, t_def)
                            });
                    let conflicts_with_slot_mutation = self.slot_mutated.all_adts_boxed
                        || self.slot_mutated.boxed_defs.contains(&t_def)
                        || self
                            .slot_mutated
                            .boxed_defs
                            .iter()
                            .any(|&u_def| self.adt_inline_embeds.may_embed(u_def, t_def));
                    let conflicts_with_peer = id_defs.len() > 1
                        && id_defs.iter().any(|&other| {
                            other != t_def
                                && (self.adt_inline_embeds.may_embed(other, t_def)
                                    || self.adt_inline_embeds.may_embed(t_def, other))
                        });
                    if conflicts_with_boxed || conflicts_with_slot_mutation || conflicts_with_peer {
                        self.needs_weakmap_box.insert(t_def);
                        self.boxed.boxed_defs.insert(t_def);
                    } else {
                        elided_any = true;
                    }
                }
                if elided_any {
                    self.has_identity_only_raw_ptrs = true;
                }
            } else {
                self.needs_weakmap_box
                    .extend(self.identity_map_key_ptrs.boxed_defs.iter().copied());
                self.boxed.merge(self.identity_map_key_ptrs);
            }
        }

        if !self.identity_eq_ptrs.is_empty() {
            let eq_defs = std::mem::take(&mut self.identity_eq_ptrs);
            for t_def in eq_defs {
                let slot_mut = self.slot_mutated.all_adts_boxed
                    || self.slot_mutated.boxed_defs.contains(&t_def)
                    || self
                        .slot_mutated
                        .boxed_defs
                        .iter()
                        .any(|&u_def| self.adt_inline_embeds.may_embed(u_def, t_def));
                if slot_mut {
                    self.needs_weakmap_box.insert(t_def);
                    self.boxed.boxed_defs.insert(t_def);
                }
            }
        }

        for &def in &self.boxed.boxed_defs {
            if is_slot_mut(&self.slot_mutated, &self.adt_inline_embeds, def) {
                slot_mutated_boxed_defs.insert(def);
            }
        }

        let mut raw_field_projected_defs = self.raw_field_projected.boxed_defs;

        let plain_box_only = can_prune_identity_free_defs
            && !raw_alloc_reachable
            && !self.has_identity_only_raw_ptrs
            && self.boxed.boxed_defs.is_empty()
            && raw_field_projected_defs.is_empty()
            && slot_mutated_boxed_defs.is_empty()
            && !self.boxed.all_arrays_boxed
            && self.boxed.boxed_array_elems.is_empty();
        let any_boxed = self.boxed.any_boxed();
        if debug_enabled() {
            eprintln!(
                "[heap.box] any_boxed={} plain_box_only={} all_adts={} all_non_adt={} boxed_defs={} slot_mut_boxed={} dyn_unref={} dyn_unref_principals={} zst_obs={} weakmap_defs={}",
                any_boxed,
                plain_box_only,
                self.boxed.all_adts_boxed,
                self.boxed.all_non_adt_boxed,
                self.boxed.boxed_defs.len(),
                slot_mutated_boxed_defs.len(),
                any_dyn_unref,
                self.dyn_unref_principals.len(),
                any_observed_zst_erasure,
                self.needs_weakmap_box.len(),
            );
        }
        let (boxed_defs, boxed_non_adt_keys, boxed_array_elems) = self.boxed.into_tracked();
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
        let has_escaping_field_slot_ptrs = self.has_prefix_or_field_raw_ptrs
            || !self.ref_to_raw_slot_ptrs.is_empty()
            || !raw_field_projected_defs.is_empty()
            || !self.raw_field_projected.boxed_non_adt_keys.is_empty()
            || !self.raw_field_projected.boxed_array_elems.is_empty()
            || self.raw_field_projected.all_adts_boxed
            || self.raw_field_projected.all_non_adt_boxed
            || self.raw_field_projected.all_arrays_boxed;
        FinalizedBoxes {
            boxed_defs,
            boxed_non_adt_keys,
            boxed_array_elems,
            raw_field_projected_defs,
            raw_field_projected_non_adt_keys: self.raw_field_projected.boxed_non_adt_keys,
            slot_mutated_boxed_defs,
            observed_zst_fields,
            plain_box_only,
            has_escaping_field_slot_ptrs,
        }
    }
}

/// Fail-closed check whether a boxed array element key can inline-embed `target`.
fn elem_key_may_embed(
    embeds: &AdtInlineEmbeds,
    elem: &NonAdtElemKey,
    target: DefinitionId,
) -> bool {
    match elem {
        NonAdtElemKey::Bool
        | NonAdtElemKey::Char
        | NonAdtElemKey::Int(..)
        | NonAdtElemKey::Float(_)
        | NonAdtElemKey::Str
        | NonAdtElemKey::Ref
        | NonAdtElemKey::Raw => false,
        NonAdtElemKey::Adt(elem_def) => embeds.may_embed(*elem_def, target),
        NonAdtElemKey::Array(_)
        | NonAdtElemKey::Slice
        | NonAdtElemKey::Tuple(_)
        | NonAdtElemKey::Closure(_)
        | NonAdtElemKey::Coroutine(_)
        | NonAdtElemKey::CoroutineClosure(_)
        | NonAdtElemKey::Other => true,
    }
}

/// Fail-closed check whether a boxed non-ADT structural key can inline-embed `target`.
fn non_adt_key_may_embed(
    embeds: &AdtInlineEmbeds,
    key: &NonAdtBoxKey,
    target: DefinitionId,
) -> bool {
    match key {
        NonAdtBoxKey::Tuple(elems) => elems
            .iter()
            .any(|elem| elem_key_may_embed(embeds, elem, target)),
        NonAdtBoxKey::Closure(_)
        | NonAdtBoxKey::Coroutine(_)
        | NonAdtBoxKey::CoroutineClosure(_)
        | NonAdtBoxKey::Other => true,
    }
}

pub(super) struct FinalizedBoxes {
    pub(super) boxed_defs: TrackedSet<DefinitionId>,
    pub(super) boxed_non_adt_keys: TrackedSet<NonAdtBoxKey>,
    pub(super) boxed_array_elems: TrackedSet<NonAdtElemKey>,
    pub(super) raw_field_projected_defs: BTreeSet<DefinitionId>,
    pub(super) raw_field_projected_non_adt_keys: BTreeSet<NonAdtBoxKey>,
    pub(super) slot_mutated_boxed_defs: BTreeSet<DefinitionId>,
    pub(super) observed_zst_fields: TrackedSet<ZstKey>,
    pub(super) plain_box_only: bool,
    pub(super) has_escaping_field_slot_ptrs: bool,
}

#[cfg(test)]
mod wave9a_map_key_tests {
    use super::*;
    use mires_object::jir::types::IntWidth;

    #[test]
    fn identity_map_key_elides_despite_unrelated_non_adt_and_fails_closed_on_embedding() {
        let schema_def = DefinitionId {
            crate_id: 1,
            local_hash: 10,
        };
        let other_def = DefinitionId {
            crate_id: 1,
            local_hash: 20,
        };
        let wrap_def = DefinitionId {
            crate_id: 1,
            local_hash: 30,
        };
        let closure_def = DefinitionId {
            crate_id: 1,
            local_hash: 40,
        };

        let mk_ctx = || BoxFinalizeCtx {
            typed_heap_enabled: true,
            raw_alloc_reach: RawAllocReach::None,
            byte_views: ByteViewPlan::proxy_free_elide_scalar(),
            has_fallback_fn: false,
        };

        let mk_base = || {
            let mut acc = BoxScanAcc::default();
            acc.identity_map_key_ptrs.boxed_defs.insert(schema_def);
            acc.adt_inline_embeds
                .known
                .insert(schema_def, BTreeSet::new());
            acc.adt_inline_embeds
                .known
                .insert(other_def, BTreeSet::new());
            acc.adt_inline_embeds
                .known
                .insert(wrap_def, BTreeSet::from([schema_def]));
            acc
        };

        // 1. Positive: unrelated primitive boxed array (`[u8; N]`), unrelated ADT array
        //    (`[Other; N]`), and unrelated primitive tuple `(u32, &T)` MUST NOT box `Schema`.
        let mut acc_ok = mk_base();
        acc_ok
            .boxed
            .boxed_array_elems
            .insert(NonAdtElemKey::Int(false, IntWidth::W8));
        acc_ok
            .boxed
            .boxed_array_elems
            .insert(NonAdtElemKey::Adt(other_def));
        acc_ok
            .boxed
            .boxed_non_adt_keys
            .insert(NonAdtBoxKey::Tuple(vec![
                NonAdtElemKey::Int(false, IntWidth::W32),
                NonAdtElemKey::Ref,
                NonAdtElemKey::Adt(other_def),
            ]));
        let fin_ok = acc_ok.finalize(mk_ctx());
        assert!(
            !fin_ok.boxed_defs.contains(&schema_def),
            "unrelated primitive/non-embedding array & tuple keys must not force map-key Schema into boxed_defs"
        );
        assert!(
            !fin_ok.plain_box_only,
            "elided identity_map_key_ptrs must keep plain_box_only = false"
        );

        // 2. Fail-closed: boxed array of `Schema` or `Wrap(Schema)` MUST box `Schema`.
        for elem in [NonAdtElemKey::Adt(schema_def), NonAdtElemKey::Adt(wrap_def)] {
            let mut acc = mk_base();
            acc.boxed.boxed_array_elems.insert(elem);
            let fin = acc.finalize(mk_ctx());
            assert!(
                fin.boxed_defs.contains(&schema_def),
                "boxed array element {elem:?} embedding Schema MUST fail closed into boxed_defs"
            );
        }

        // 3. Fail-closed: boxed tuple containing `Wrap(Schema)` or boxed closure MUST box `Schema`.
        for key in [
            NonAdtBoxKey::Tuple(vec![
                NonAdtElemKey::Int(false, IntWidth::W32),
                NonAdtElemKey::Adt(wrap_def),
            ]),
            NonAdtBoxKey::Closure(closure_def),
        ] {
            let mut acc = mk_base();
            acc.boxed.boxed_non_adt_keys.insert(key.clone());
            let fin = acc.finalize(mk_ctx());
            assert!(
                fin.boxed_defs.contains(&schema_def),
                "boxed non-ADT key {key:?} MUST fail closed into boxed_defs"
            );
        }

        // 4. Fail-closed: `raw_field_projected` ADT embedding `Schema` MUST box `Schema`.
        let mut acc_rfp = mk_base();
        acc_rfp.raw_field_projected.boxed_defs.insert(wrap_def);
        let fin_rfp = acc_rfp.finalize(mk_ctx());
        assert!(
            fin_rfp.boxed_defs.contains(&schema_def),
            "raw_field_projected Wrap embedding Schema MUST fail closed into boxed_defs"
        );

        // 5. `slot_mutated`: unrelated `Other` slot overwrite keeps `Schema` unboxed, while
        //    overwriting `Schema` itself or an inline-embedding `Wrap` MUST box `Schema`.
        let mut acc_other_mut = mk_base();
        acc_other_mut.slot_mutated.boxed_defs.insert(other_def);
        let fin_other_mut = acc_other_mut.finalize(mk_ctx());
        assert!(
            !fin_other_mut.boxed_defs.contains(&schema_def),
            "unrelated Other slot overwrite must not force map-key Schema into boxed_defs"
        );
        for mutated in [schema_def, wrap_def] {
            let mut acc_mut = mk_base();
            acc_mut.slot_mutated.boxed_defs.insert(mutated);
            let fin_mut = acc_mut.finalize(mk_ctx());
            assert!(
                fin_mut.boxed_defs.contains(&schema_def),
                "slot_mutated {mutated:?} MUST fail closed and box Schema so _track_elem preserves slot address"
            );
        }
    }

    #[test]
    fn identity_free_slot_mutated_def_routes_to_slot_mutated_boxed_defs_only() {
        let vec_def = DefinitionId {
            crate_id: 2,
            local_hash: 101,
        };
        let raw_written_def = DefinitionId {
            crate_id: 2,
            local_hash: 102,
        };
        let mk_ctx = || BoxFinalizeCtx {
            typed_heap_enabled: true,
            raw_alloc_reach: RawAllocReach::None,
            byte_views: ByteViewPlan::proxy_free_elide_scalar(),
            has_fallback_fn: false,
        };

        // 1. Identity-free plain struct (`Vec`) in `boxed` ∩ `slot_mutated` (not in
        //    `needs_weakmap_box`): must be pruned from `boxed_defs` and kept out of
        //    `raw_field_projected_defs`, while recorded in `slot_mutated_boxed_defs` and
        //    disabling `plain_box_only`.
        let mut acc = BoxScanAcc::default();
        acc.boxed.boxed_defs.insert(vec_def);
        acc.slot_mutated.boxed_defs.insert(vec_def);
        acc.adt_inline_embeds.known.insert(vec_def, BTreeSet::new());
        let fin = acc.finalize(mk_ctx());
        assert!(
            !fin.boxed_defs.contains(&vec_def),
            "identity-free slot_mutated Vec must be pruned from boxed_defs"
        );
        assert!(
            !fin.raw_field_projected_defs.contains(&vec_def),
            "identity-free slot_mutated Vec must NOT leak into raw_field_projected_defs"
        );
        assert!(
            fin.slot_mutated_boxed_defs.contains(&vec_def),
            "identity-free slot_mutated Vec MUST enter slot_mutated_boxed_defs for in-place overwrite"
        );
        assert!(
            !fin.plain_box_only,
            "slot_mutated_boxed_defs must keep plain_box_only = false"
        );

        // 2. WeakMap-tracked def written through raw pointer (`needs_weakmap_box` ∩
        //    `slot_mutated`, without being in `boxed` or `raw_field_projected`): must enter
        //    `slot_mutated_boxed_defs` without polluting `raw_field_projected_defs`.
        let mut acc_wm = BoxScanAcc::default();
        acc_wm.needs_weakmap_box.insert(raw_written_def);
        acc_wm.slot_mutated.boxed_defs.insert(raw_written_def);
        acc_wm
            .adt_inline_embeds
            .known
            .insert(raw_written_def, BTreeSet::new());
        let fin_wm = acc_wm.finalize(mk_ctx());
        assert!(
            !fin_wm.raw_field_projected_defs.contains(&raw_written_def),
            "needs_weakmap_box ∩ slot_mutated must NOT leak into raw_field_projected_defs"
        );
        assert!(
            fin_wm.slot_mutated_boxed_defs.contains(&raw_written_def),
            "needs_weakmap_box ∩ slot_mutated MUST enter slot_mutated_boxed_defs"
        );
        assert!(
            !fin_wm.plain_box_only,
            "slot_mutated_boxed_defs from needs_weakmap_box must keep plain_box_only = false"
        );
    }
}
