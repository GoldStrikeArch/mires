//! Closed-world reachability, vtable/FnPtr, and per-function SSA auditing for whole-type
//! native collection lowering and `Box` drop elision.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{
    CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, SwitchCase, ValueId,
};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    GlobalReference, HostPayload, StandardOperation, StaticBody, StaticRef, StaticStep, UnaryOp,
    VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, PinnedBoundary,
    RepresentationCandidate, SpecializedEnumRepr, TypeDescriptor, TypeId, TypeKind, TypeTable,
    TypeWalk, WireEnumRepr,
};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::collect_unsize_vtables_with;
use crate::analysis::intrinsic::IntrinsicId;
use crate::analysis::reach::native_body_idents;
use crate::item::{JsName, LinkItem};
use crate::lower::semantic_ops;
use crate::lower::semantic_ops::map::{
    self, HashAuxOp, HashIterFamily, MapOp, MapProofs, NativeCollectionKind, NewtypeKeyLayout,
    ObjIdRawPtrMode, ValueClonePlan,
};
use crate::ptr_key::TypeTableKey;

use super::{
    btree_map_op_of, log_disqualify, repr_debug, resolve_retain_plan, resolve_value_clone_plan,
    resolve_value_clone_plan_with_deps, BTreeExtIterFamily, BTreeExtOp, CollectionItemOp,
    MapPlanEntry, NativeBody, ReprCx, SupportedMapItem,
};

#[derive(Clone, Debug, Default)]
pub(crate) struct TypeAudit {
    /// `Box<T>` TypeIds observed through raw pointers, unsafe `Box` provenance, or host boundaries.
    pub(super) disqualified_boxes: BTreeSet<TypeId>,
    /// Set fail-closed when a reachable `Fn` / `Static` / `Vtable` lacks an inspectable body or
    /// `Interns` (e.g. `SummaryOnly` / `Encoded` / unbuilt `EvictedFn`), disqualifying all `Box`
    /// drop-glue elisions across CGUs.
    pub(super) all_boxes_disqualified: bool,
    /// Collection TypeIds touched by any unsupported op, raw view, cast, const, unsafe store,
    /// host boundary, export signature, or unlowered/declined item (either directly or through
    /// any of a `BTreeMap`'s `Iter`/`Keys`/`Values`/`IntoIter` iterator types).
    pub(super) disqualified_maps: BTreeSet<TypeId>,
    /// Map TypeIds whose `entry`, `iter_mut`, `values_mut`, or non-local/escaping `get_mut`
    /// operation requires `[v]` boxed slots for direct `V` on Tier-2 JS `Map`.
    pub(super) maps_with_mut_handle: BTreeSet<TypeId>,
    /// Map TypeIds whose `get` result (`Option<&V>`) may have its reference identity observed
    /// (must keep `[v]` boxed slots for direct `V` on Tier-2 JS `Map`).
    pub(super) maps_with_get_identity: BTreeSet<TypeId>,
    /// `HostHashMap` TypeIds observed through inlined raw `mires.map.*` ops (`new`/`len`/`has`),
    /// which assume JS `Map` representation and therefore must stay on Tier-2 (never Tier-1).
    pub(super) maps_with_inlined_raw_map: BTreeSet<TypeId>,
    /// Active auxiliary iterator `TypeId`s appearing in an aliased `OpKind::Deref`, a same-path
    /// multi-use `OpKind::Copy`, or `NativeMapAction::SlotReadVal`, requiring snapshot `{ a, i }`
    /// cursors for that specific iterator family so shallow copies remain independent.
    pub(super) copied_iter_types: BTreeSet<TypeId>,
    /// `NativeMapMeta` already baked into reachable caller functions by an earlier pre-Phase-O
    /// `plan_and_commit` + Phase O inlining pass (`None` marks conflicting metas for the same map).
    pub(super) baked_native_map_meta: BTreeMap<TypeId, Option<mires_jir_ssa::repr::NativeMapMeta>>,
    /// `BTreeMap` TypeIds whose `Values::{next, next_back}` results may escape, be pointer-compared,
    /// or remain live across a subsequent call/effect, so every `.next()` must allocate a fresh
    /// `{ $b, $o }` slot object for direct values.
    pub(super) maps_with_values_next_reuse_unsafe: BTreeSet<TypeId>,
    /// Tier-2 `StdHashMap`/`HostHashMap` TypeIds whose `Values::next` cannot safely reuse a single
    /// per-iterator `$s` slot object (e.g. iterator escapes/aliases, `&V` survives across a
    /// subsequent `.next()` or store to the iterator cell, or `Values` is called indirectly/via vtable).
    pub(super) maps_with_tier2_values_reuse_unsafe: BTreeSet<TypeId>,
}

impl TypeAudit {
    fn is_empty(&self) -> bool {
        self.disqualified_boxes.is_empty()
            && !self.all_boxes_disqualified
            && self.disqualified_maps.is_empty()
            && self.maps_with_mut_handle.is_empty()
            && self.maps_with_get_identity.is_empty()
            && self.maps_with_inlined_raw_map.is_empty()
            && self.copied_iter_types.is_empty()
            && self.baked_native_map_meta.is_empty()
            && self.maps_with_values_next_reuse_unsafe.is_empty()
            && self.maps_with_tier2_values_reuse_unsafe.is_empty()
    }

    fn merge(&mut self, other: Self) {
        self.disqualified_boxes.extend(other.disqualified_boxes);
        self.all_boxes_disqualified |= other.all_boxes_disqualified;
        self.disqualified_maps.extend(other.disqualified_maps);
        self.maps_with_mut_handle.extend(other.maps_with_mut_handle);
        self.maps_with_get_identity
            .extend(other.maps_with_get_identity);
        self.maps_with_inlined_raw_map
            .extend(other.maps_with_inlined_raw_map);
        self.copied_iter_types.extend(other.copied_iter_types);
        self.maps_with_values_next_reuse_unsafe
            .extend(other.maps_with_values_next_reuse_unsafe);
        self.maps_with_tier2_values_reuse_unsafe
            .extend(other.maps_with_tier2_values_reuse_unsafe);
        for (map_ty, other_meta) in other.baked_native_map_meta {
            match self.baked_native_map_meta.entry(map_ty) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(other_meta);
                }
                std::collections::btree_map::Entry::Occupied(mut slot) => {
                    if *slot.get() != other_meta || other_meta.is_none() {
                        *slot.get_mut() = None;
                    }
                }
            }
        }
    }

    fn merge_ref(&mut self, other: &Self) {
        self.disqualified_boxes
            .extend(other.disqualified_boxes.iter().copied());
        self.all_boxes_disqualified |= other.all_boxes_disqualified;
        self.disqualified_maps
            .extend(other.disqualified_maps.iter().copied());
        self.maps_with_mut_handle
            .extend(other.maps_with_mut_handle.iter().copied());
        self.maps_with_get_identity
            .extend(other.maps_with_get_identity.iter().copied());
        self.maps_with_inlined_raw_map
            .extend(other.maps_with_inlined_raw_map.iter().copied());
        self.copied_iter_types
            .extend(other.copied_iter_types.iter().copied());
        self.maps_with_values_next_reuse_unsafe
            .extend(other.maps_with_values_next_reuse_unsafe.iter().copied());
        self.maps_with_tier2_values_reuse_unsafe
            .extend(other.maps_with_tier2_values_reuse_unsafe.iter().copied());
        for (&map_ty, other_meta) in &other.baked_native_map_meta {
            match self.baked_native_map_meta.entry(map_ty) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(*other_meta);
                }
                std::collections::btree_map::Entry::Occupied(mut slot) => {
                    if *slot.get() != *other_meta || other_meta.is_none() {
                        *slot.get_mut() = None;
                    }
                }
            }
        }
    }
}

fn candidate_of(table: &TypeTable, ty: TypeId) -> Option<(RepresentationCandidate, TypeId)> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.candidate() != RepresentationCandidate::None {
        Some((desc.candidate(), peeled))
    } else {
        None
    }
}

fn deref_candidate(table: &TypeTable, ty: TypeId) -> Option<(RepresentationCandidate, TypeId)> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if let TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } = desc.kind {
        candidate_of(table, pointee)
    } else {
        candidate_of(table, peeled)
    }
}

/// Monotone per-`TypeTable` visited caches for `audit_reachable_items`.
///
/// Each `disqualified_*` set only grows during an audit pass, so once a `TypeId` (and every type
/// transitively reachable from it under a given [`TypeWalk`]) has been visited for a given
/// disqualification predicate in a given `TypeTable`, re-visiting it cannot discover any new type.
/// `contains_iter_by_value` caches the pure boolean by-value iterator containment query for the
/// pass's immutable `active_iter_types`.
#[derive(Default)]
pub(super) struct AuditTypeMemo<'a> {
    all_maps: HashMap<TypeTableKey<'a>, HashSet<TypeId>>,
    raw_view_maps: HashMap<TypeTableKey<'a>, HashSet<TypeId>>,
    all_boxes: HashMap<TypeTableKey<'a>, HashSet<TypeId>>,
    iter_maps_by_value: HashMap<TypeTableKey<'a>, HashSet<TypeId>>,
    copied_iter_by_value: HashMap<TypeTableKey<'a>, HashSet<TypeId>>,
    iter_maps_with_adt_args: HashMap<TypeTableKey<'a>, HashSet<TypeId>>,
    contains_iter_by_value: HashMap<TypeTableKey<'a>, HashMap<TypeId, bool>>,
}

#[derive(Clone, Copy)]
enum ZstPolicy {
    /// Zero-sized marker types (`PhantomData<BTreeMap<K, V>>`, `serde`'s `MapVisitor`, etc.)
    /// carry no runtime value of their type arguments and must not disqualify `BTreeMap`/`Box`.
    SkipChildren,
    /// Match [`TypeTable::visit_types`] unconditionally.
    Traverse,
}

fn for_each_walk_child(desc: &TypeDescriptor, walk: TypeWalk, mut push: impl FnMut(TypeId)) {
    let follow_ptrs = matches!(walk, TypeWalk::ThroughPointers | TypeWalk::WithAdtArgs);
    let follow_adt_args = matches!(walk, TypeWalk::WithAdtArgs);
    match &desc.kind {
        TypeKind::Tuple(elements) => {
            for &elem in elements.iter().rev() {
                push(elem);
            }
        }
        TypeKind::Array { element, .. } | TypeKind::Slice(element) | TypeKind::Pattern(element) => {
            push(*element)
        }
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            if follow_ptrs {
                push(*pointee);
            }
        }
        TypeKind::Adt { args, kind, .. } => {
            match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    for field in fields.iter().rev() {
                        push(field.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for variant in variants.iter().rev() {
                        for field in variant.fields.iter().rev() {
                            push(field.ty);
                        }
                    }
                }
                AdtKind::Opaque => {}
            }
            if follow_adt_args {
                for &arg in args.iter().rev() {
                    push(arg);
                }
            }
        }
        TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
            for &upvar in upvars.iter().rev() {
                push(upvar);
            }
        }
        TypeKind::Coroutine(coro) => {
            for saved in coro.saved_locals.iter().rev() {
                push(saved.ty);
            }
            for &upvar in coro.upvars.iter().rev() {
                push(upvar);
            }
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_) => {}
    }
}

/// True when a non-ZST ADT's generic `args` may carry runtime values that are not already
/// reachable through its non-ZST fields (e.g., `AdtKind::Opaque`, fieldless synthetic ADTs,
/// known container candidates like `Vec`/`Box`/`Rc`/`HashMap`, `HostBox`, or type-erased backing
/// storage like `RawVec<T>` / `RawTable<T>` holding raw byte/ZST/opaque pointers or unions).
///
/// Ordinary non-ZST ADTs whose non-ZST fields contain no type-erased storage (such as
/// `Callback<Changeset<E>>(HostHandle, PhantomData<fn(Changeset<E>)>)`) only reference their
/// phantom type argument through zero-sized `PhantomData` fields, so `T` never exists at runtime
/// inside the ADT and must not falsely disqualify maps.
fn adt_needs_arg_walk(table: &TypeTable, current: TypeId, desc: &TypeDescriptor) -> bool {
    if desc.candidate() != RepresentationCandidate::None
        || desc.boundary_kind() == BoundaryKind::HostBox
        || map::collection_kind_of(table, current).is_some()
    {
        return true;
    }
    let TypeKind::Adt { kind, .. } = &desc.kind else {
        return false;
    };
    let mut has_non_zst_field = false;
    let mut roots: Vec<TypeId> = Vec::new();
    match kind {
        AdtKind::Opaque => return true,
        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
            if fields.is_empty() {
                return true;
            }
            for f in fields {
                if !table.is_zst(f.ty) {
                    has_non_zst_field = true;
                    roots.push(f.ty);
                }
            }
        }
        AdtKind::Enum { variants, .. } => {
            let mut has_any_field = false;
            for v in variants {
                for f in &v.fields {
                    has_any_field = true;
                    if !table.is_zst(f.ty) {
                        has_non_zst_field = true;
                        roots.push(f.ty);
                    }
                }
            }
            if !has_any_field {
                return true;
            }
        }
    }
    if !has_non_zst_field {
        // Non-ZST struct/union with only ZST fields has incomplete layout info -> fail closed;
        // an enum whose variants carry only ZST markers (e.g. `enum E<T> { A, B(PhantomData<T>) }`)
        // carries only a discriminant tag at runtime.
        return !matches!(kind, AdtKind::Enum { .. });
    }

    let mut seen: HashSet<TypeId> = roots.iter().copied().collect();
    while let Some(ty) = roots.pop() {
        let Some(d) = table.get(ty) else {
            return true;
        };
        if d.layout.is_zst() {
            continue;
        }
        // Closed stdlib container / host-box fields will be visited on their own by the outer
        // walk, where their own `args` are traversed; do not mistake e.g. a `String` or `Vec<u32>`
        // field's private `RawVecInner(*const u8)` for type erasure of the enclosing ADT's args.
        if d.candidate() != RepresentationCandidate::None
            || d.boundary_kind() == BoundaryKind::HostBox
            || map::collection_kind_of(table, ty).is_some()
        {
            continue;
        }
        match &d.kind {
            TypeKind::Opaque
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Adt {
                kind: AdtKind::Opaque | AdtKind::Union { .. },
                ..
            } => return true,
            TypeKind::RawPointer { pointee, .. } => {
                let p_peeled = table.peeled(*pointee);
                if table.byte_element(p_peeled)
                    || table.is_zst(*pointee)
                    || table.get(p_peeled).is_none_or(|pd| {
                        matches!(
                            pd.kind,
                            TypeKind::Opaque
                                | TypeKind::Adt {
                                    kind: AdtKind::Opaque,
                                    ..
                                }
                        )
                    })
                {
                    return true;
                }
            }
            TypeKind::Reference { .. }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. } => {}
            TypeKind::Tuple(elems) => {
                for &e in elems {
                    if seen.insert(e) {
                        roots.push(e);
                    }
                }
            }
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => {
                if seen.insert(*element) {
                    roots.push(*element);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if fields.is_empty() {
                    if d.boundary() == PinnedBoundary::Host {
                        continue;
                    }
                    return true;
                }
                for f in fields {
                    if seen.insert(f.ty) {
                        roots.push(f.ty);
                    }
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                for v in variants {
                    for f in &v.fields {
                        if seen.insert(f.ty) {
                            roots.push(f.ty);
                        }
                    }
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for &u in upvars {
                    if seen.insert(u) {
                        roots.push(u);
                    }
                }
            }
            TypeKind::Coroutine(coro) => {
                for &u in &coro.upvars {
                    if seen.insert(u) {
                        roots.push(u);
                    }
                }
                for saved in &coro.saved_locals {
                    if seen.insert(saved.ty) {
                        roots.push(saved.ty);
                    }
                }
            }
        }
    }
    false
}

/// Visits `ty` and every type transitively reachable under `walk` / `zst_policy`, skipping any
/// `TypeId` already recorded in `visited`. Because `visited` is updated only when a node and all
/// of its children are scheduled onto `stack`, skipping an already-visited node is exact whenever
/// `f` populates a monotone set.
fn visit_types_with_memo(
    table: &TypeTable,
    ty: TypeId,
    walk: TypeWalk,
    zst_policy: ZstPolicy,
    visited: &mut HashSet<TypeId>,
    f: &mut impl FnMut(TypeId),
) {
    if !visited.insert(ty) {
        return;
    }
    let mut stack = vec![ty];
    while let Some(current) = stack.pop() {
        f(current);
        let Some(descriptor) = table.get(current) else {
            continue;
        };
        if matches!(zst_policy, ZstPolicy::SkipChildren) && descriptor.layout.is_zst() {
            continue;
        }
        let step_walk = if matches!(zst_policy, ZstPolicy::SkipChildren)
            && walk == TypeWalk::WithAdtArgs
            && matches!(descriptor.kind, TypeKind::Adt { .. })
            && !adt_needs_arg_walk(table, current, descriptor)
        {
            TypeWalk::ThroughPointers
        } else {
            walk
        };
        for_each_walk_child(descriptor, step_walk, |child| {
            if visited.insert(child) {
                stack.push(child);
            }
        });
    }
}

impl<'a> AuditTypeMemo<'a> {
    fn collect_boxes(&mut self, table: &'a TypeTable, ty: TypeId, out: &mut BTreeSet<TypeId>) {
        let visited = self.all_boxes.entry(TypeTableKey::of(table)).or_default();
        visit_types_with_memo(
            table,
            ty,
            TypeWalk::WithAdtArgs,
            ZstPolicy::SkipChildren,
            visited,
            &mut |current| {
                let peeled = table.peeled(current);
                if table
                    .get(peeled)
                    .is_some_and(|desc| desc.candidate() == RepresentationCandidate::Box)
                {
                    out.insert(peeled);
                }
            },
        );
    }

    fn collect_collections(
        &mut self,
        table: &'a TypeTable,
        ty: TypeId,
        out: &mut BTreeSet<TypeId>,
    ) {
        let visited = self.all_maps.entry(TypeTableKey::of(table)).or_default();
        visit_types_with_memo(
            table,
            ty,
            TypeWalk::WithAdtArgs,
            ZstPolicy::SkipChildren,
            visited,
            &mut |current| {
                if let Some((_, id)) = map::collection_kind_of(table, current) {
                    out.insert(id);
                }
            },
        );
    }

    /// Walks inline by-value storage reachable through a raw pointer to `ty`, disqualifying any
    /// direct collection or active iterator stored inline while stopping at inner pointers,
    /// references, and independent heap-allocated containers (`Rc`/`Arc`/`Weak`/`Box`/`Vec`/
    /// `String`), whose inner allocations cannot be aliased by a raw pointer to an enclosing
    /// aggregate. Fails closed onto [`Self::collect_collections`] +
    /// [`Self::collect_iter_maps_with_adt_args`] for opaque or fieldless non-ZST ADTs.
    fn collect_raw_view_inline_maps(
        &mut self,
        table: &'a TypeTable,
        ty: TypeId,
        active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
        out: &mut BTreeSet<TypeId>,
    ) {
        let mut opaque_fallbacks: Vec<TypeId> = Vec::new();
        {
            let visited = self
                .raw_view_maps
                .entry(TypeTableKey::of(table))
                .or_default();
            if visited.insert(ty) {
                let mut stack = vec![ty];
                while let Some(current) = stack.pop() {
                    if let Some((_, id)) = map::collection_kind_of(table, current) {
                        out.insert(id);
                    }
                    if let Some((_, owners)) = lookup_active_iter(table, current, active_iter_types)
                    {
                        out.extend(owners.iter().copied());
                    }
                    let Some(desc) = table.get(current) else {
                        opaque_fallbacks.push(current);
                        continue;
                    };
                    if desc.layout.is_zst() {
                        continue;
                    }
                    if matches!(
                        desc.candidate(),
                        RepresentationCandidate::Rc
                            | RepresentationCandidate::Arc
                            | RepresentationCandidate::Box
                            | RepresentationCandidate::Vec
                            | RepresentationCandidate::String
                    ) || crate::analysis::heap::is_global_rc_or_arc_ty(table, current)
                        || crate::analysis::heap::is_global_weak_ty(table, current)
                    {
                        continue;
                    }
                    match &desc.kind {
                        TypeKind::Reference { .. } | TypeKind::RawPointer { .. } => continue,
                        TypeKind::Opaque => {
                            opaque_fallbacks.push(current);
                            continue;
                        }
                        TypeKind::Adt { kind, .. } => {
                            let incomplete_or_punned_union = match kind {
                                AdtKind::Opaque => true,
                                AdtKind::Struct { fields, .. } => {
                                    fields.is_empty() && desc.boundary() != PinnedBoundary::Host
                                }
                                AdtKind::Union { fields, .. } => {
                                    let non_zst_fields = fields
                                        .iter()
                                        .filter(|f| {
                                            table.get(f.ty).is_none_or(|fd| !fd.layout.is_zst())
                                        })
                                        .count();
                                    fields.is_empty() || non_zst_fields > 1
                                }
                                AdtKind::Enum { .. } => false,
                            };
                            if incomplete_or_punned_union
                                || desc.boundary_kind() == BoundaryKind::HostBox
                            {
                                opaque_fallbacks.push(current);
                                continue;
                            }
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
                        | TypeKind::FnDef { .. }
                        | TypeKind::FnPtr { .. }
                        | TypeKind::Dynamic { .. }
                        | TypeKind::Closure { .. }
                        | TypeKind::Coroutine(_)
                        | TypeKind::CoroutineClosure { .. }
                        | TypeKind::Foreign(_) => {}
                    }
                    for_each_walk_child(desc, TypeWalk::ByValue, |child| {
                        if visited.insert(child) {
                            stack.push(child);
                        }
                    });
                }
            }
        }
        for fallback_ty in opaque_fallbacks {
            self.collect_collections(table, fallback_ty, out);
            self.collect_iter_maps_with_adt_args(table, fallback_ty, active_iter_types, out);
        }
    }

    pub(super) fn collect_iter_maps_by_value(
        &mut self,
        table: &'a TypeTable,
        ty: TypeId,
        active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
        out: &mut BTreeSet<TypeId>,
    ) {
        if active_iter_types.is_empty() {
            return;
        }
        let visited = self
            .iter_maps_by_value
            .entry(TypeTableKey::of(table))
            .or_default();
        visit_types_with_memo(
            table,
            ty,
            TypeWalk::ByValue,
            ZstPolicy::Traverse,
            visited,
            &mut |current| {
                if let Some((_, owners)) = lookup_active_iter(table, current, active_iter_types) {
                    out.extend(owners.iter().copied());
                }
            },
        );
    }

    pub(super) fn collect_copied_iter_types(
        &mut self,
        table: &'a TypeTable,
        ty: TypeId,
        active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
        out: &mut BTreeSet<TypeId>,
    ) {
        if active_iter_types.is_empty() {
            return;
        }
        let visited = self
            .copied_iter_by_value
            .entry(TypeTableKey::of(table))
            .or_default();
        visit_types_with_memo(
            table,
            ty,
            TypeWalk::ByValue,
            ZstPolicy::Traverse,
            visited,
            &mut |current| {
                if let Some((iter_ty, _)) = lookup_active_iter(table, current, active_iter_types) {
                    out.insert(iter_ty);
                }
            },
        );
    }

    pub(super) fn collect_iter_maps_with_adt_args(
        &mut self,
        table: &'a TypeTable,
        ty: TypeId,
        active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
        out: &mut BTreeSet<TypeId>,
    ) {
        if active_iter_types.is_empty() {
            return;
        }
        let visited = self
            .iter_maps_with_adt_args
            .entry(TypeTableKey::of(table))
            .or_default();
        visit_types_with_memo(
            table,
            ty,
            TypeWalk::WithAdtArgs,
            ZstPolicy::Traverse,
            visited,
            &mut |current| {
                if let Some((_, owners)) = lookup_active_iter(table, current, active_iter_types) {
                    out.extend(owners.iter().copied());
                }
            },
        );
    }

    pub(super) fn contains_iter_map(
        &mut self,
        table: &'a TypeTable,
        ty: TypeId,
        active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    ) -> bool {
        if active_iter_types.is_empty() {
            return false;
        }
        let cache = self
            .contains_iter_by_value
            .entry(TypeTableKey::of(table))
            .or_default();
        if let Some(&cached) = cache.get(&ty) {
            return cached;
        }
        let mut seen = HashSet::new();
        seen.insert(ty);
        let mut stack = vec![ty];
        while let Some(current) = stack.pop() {
            if let Some(&cached) = cache.get(&current) {
                if cached {
                    cache.insert(ty, true);
                    return true;
                }
                continue;
            }
            if lookup_active_iter(table, current, active_iter_types).is_some() {
                cache.insert(ty, true);
                return true;
            }
            let Some(descriptor) = table.get(current) else {
                continue;
            };
            for_each_walk_child(descriptor, TypeWalk::ByValue, |child| {
                if seen.insert(child) {
                    stack.push(child);
                }
            });
        }
        for visited in seen {
            cache.insert(visited, false);
        }
        false
    }
}

fn is_alloc_or_std_origin(crate_name: &str, path: &str) -> bool {
    crate_name == "alloc"
        || crate_name == "std"
        || path.starts_with("alloc::")
        || path.starts_with("std::")
}

fn is_box_raw_provenance_item(item: &LinkItem, interns: &Interns) -> bool {
    let (crate_name, path) = semantic_ops::item_origin_info(item, interns);
    if !is_alloc_or_std_origin(crate_name, path) {
        return false;
    }
    path.contains("boxed::Box")
        && (path.contains("into_raw")
            || path.contains("from_raw")
            || path.contains("into_non_null")
            || path.contains("from_non_null")
            || path.contains("leak"))
}

pub(super) fn is_box_constructor_or_drop(item: &LinkItem, interns: &Interns) -> bool {
    if matches!(item.jir.semantic(), Some(BodySemantic::DropGlue { .. })) {
        return true;
    }
    let (crate_name, path) = semantic_ops::item_origin_info(item, interns);
    is_alloc_or_std_origin(crate_name, path)
        && (path.contains("boxed::Box::new")
            || path.contains("boxed::Box::try_new")
            || path.contains("boxed::Box::pin"))
}

pub(super) fn is_box_non_zeroed_constructor(item: &LinkItem, interns: &Interns) -> bool {
    let (crate_name, path) = semantic_ops::item_origin_info(item, interns);
    is_alloc_or_std_origin(crate_name, path)
        && !path.contains("zeroed")
        && (path.contains("boxed::Box::new")
            || path.contains("boxed::Box::try_new")
            || path.contains("boxed::Box::pin"))
}

fn is_alloc_backing_storage_item(item: &LinkItem, interns: &Interns) -> bool {
    if matches!(
        item.jir.semantic(),
        Some(BodySemantic::Standard(
            StandardOperation::BoxNew
                | StandardOperation::TypedAlloc
                | StandardOperation::TypedRealloc
                | StandardOperation::TypedDealloc
        ))
    ) {
        return true;
    }
    let (crate_name, path) = semantic_ops::item_origin_info(item, interns);
    if path.contains("zeroed") {
        return false;
    }
    if path.starts_with("alloc::raw_vec::")
        || path.starts_with("alloc::alloc::")
        || path.starts_with("std::raw_vec::")
        || path.starts_with("std::alloc::")
    {
        return true;
    }
    // Trait impls defined in `{alloc,std}::alloc` / `{alloc,std}::raw_vec` (e.g.
    // `<alloc::alloc::Global as alloc::alloc::ManagedAlloc<T>>::alloc_elems`,
    // `<A as alloc::alloc::ManagedAlloc<T>>::alloc_elems`). Because `ManagedAlloc` and
    // `RawVec` traits belong to `alloc`/`std`, downstream crates cannot forge these trait paths.
    if let Some((_, trait_rest)) = path.split_once(" as ") {
        if trait_rest.starts_with("alloc::alloc::")
            || trait_rest.starts_with("alloc::raw_vec::")
            || trait_rest.starts_with("std::alloc::")
            || trait_rest.starts_with("std::raw_vec::")
        {
            return true;
        }
    }
    if path.starts_with("alloc::boxed::Box::new_uninit")
        || path.starts_with("alloc::boxed::Box::try_new_uninit")
        || path.starts_with("std::boxed::Box::new_uninit")
        || path.starts_with("std::boxed::Box::try_new_uninit")
        || ((path.starts_with("<alloc::boxed::Box<") || path.starts_with("<std::boxed::Box<"))
            && (path.contains("> as core::ops::Drop>::drop")
                || path.contains("> as std::ops::Drop>::drop")))
    {
        return true;
    }
    is_alloc_or_std_origin(crate_name, path)
        && (path.contains("raw_vec")
            || path.starts_with("alloc::alloc::")
            || path.starts_with("std::alloc::")
            || path.contains("::alloc::"))
}

/// Under `TypedHeapMode::BlkRegistered`, `StandardOperation::BoxNew` (`mires_box_new`) is still
/// intercepted inline at every direct call site whose pointee has known size and `align <= 16`
/// (`lower/js/call/typed_heap.rs`), so its fallback body is dead for those types.
fn is_intercepted_blk_box_new_item(
    heap: &crate::analysis::heap::HeapPlan,
    item: &LinkItem,
) -> bool {
    if !heap.is_blk_registered_typed_heap() {
        return false;
    }
    if !matches!(
        item.jir.semantic(),
        Some(BodySemantic::Standard(StandardOperation::BoxNew))
    ) {
        return false;
    }
    let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) else {
        return false;
    };
    if sig.arguments.len() != 1 {
        return false;
    }
    let types = &interns.types;
    let Some(elem) = ptr_pointee_unpeeled(types, sig.result) else {
        return false;
    };
    let peeled = types.peeled(elem);
    let Some(p_desc) = types.get(peeled) else {
        return false;
    };
    let (Some(_size), Some(p_align)) = (p_desc.layout.size(), p_desc.layout.align()) else {
        return false;
    };
    p_align <= 16
        && types
            .get(elem)
            .and_then(|d| d.layout.align())
            .is_none_or(|a| a <= 16)
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct AuditItemRole {
    box_internal: bool,
    box_constructor: bool,
    alloc_backing_storage: bool,
}

fn single_non_zst_union_field(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let TypeKind::Adt {
        kind: AdtKind::Union { fields, .. },
        ..
    } = &types.get(ty)?.kind
    else {
        return None;
    };
    let mut non_zst = fields.iter().filter(|f| !types.is_zst(f.ty));
    let first = non_zst.next()?;
    non_zst.next().is_none().then_some(first.ty)
}

fn is_unpeeled_direct_map_or_iter(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    active_iter_types.contains_key(&ty)
        || (types.peeled(ty) == ty && map::collection_kind_of(types, ty).is_some())
}

#[expect(
    clippy::too_many_lines,
    reason = "handles unpeeled transparent wrappers, uninitialized unions, and all ConstTree variants"
)]
fn const_tree_is_map_free(
    tree: &ConstTree,
    types: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    table: &BTreeMap<JsName, LinkItem>,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    depth: u32,
) -> bool {
    if depth >= 16 {
        return false;
    }
    let unpeeled_kind = types.get(ty).map(|d| &d.kind);
    // An uninitialized union (`MaybeUninit<T>::uninit()`) is encoded as `ConstTree::Unit` (or
    // empty `Aggregate([])`) and carries zero runtime values of `T`, even when `peeled(ty)` is a
    // direct collection or iterator.
    if matches!(tree, ConstTree::Unit)
        && (types.is_zst(ty)
            || types.crosses_transparent_union(ty)
            || matches!(
                unpeeled_kind,
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            ))
    {
        return true;
    }
    if is_unpeeled_direct_map_or_iter(types, ty, active_iter_types) {
        return false;
    }
    // Match `Aggregate` and `Variant` against the UNPEELED type first because the backend encodes
    // `#[repr(transparent)]` wrappers such as `UnsafeCell<T>` / `ManuallyDrop<T>` as 1-field
    // `ConstTree::Aggregate`s for the unpeeled struct rather than its peeled inner enum/union.
    if let ConstTree::Aggregate(fields) = tree {
        if let Some(TypeKind::Adt {
            kind: AdtKind::Union { .. },
            ..
        }) = unpeeled_kind
        {
            if fields.is_empty() {
                return true;
            }
            if fields.len() == 1 {
                if let Some(inner_ty) = single_non_zst_union_field(types, ty) {
                    return const_tree_is_map_free(
                        &fields[0],
                        types,
                        interns,
                        inner_ty,
                        table,
                        active_iter_types,
                        depth + 1,
                    );
                }
            }
            return false;
        }
        if let Some(TypeKind::Adt {
            kind: AdtKind::Struct {
                fields: sfields, ..
            },
            ..
        }) = unpeeled_kind
        {
            if sfields.len() == fields.len() {
                return fields.iter().zip(sfields).all(|(f_tree, f_desc)| {
                    const_tree_is_map_free(
                        f_tree,
                        types,
                        interns,
                        f_desc.ty,
                        table,
                        active_iter_types,
                        depth + 1,
                    )
                });
            }
        }
    } else if let ConstTree::Variant { variant, fields } = tree {
        if let Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        }) = unpeeled_kind
        {
            if fields.is_empty() {
                return true;
            }
            let Some(vdesc) = variants.get(*variant) else {
                return false;
            };
            if vdesc.fields.len() != fields.len() {
                return false;
            }
            return fields.iter().zip(&vdesc.fields).all(|(f_tree, f_desc)| {
                const_tree_is_map_free(
                    f_tree,
                    types,
                    interns,
                    f_desc.ty,
                    table,
                    active_iter_types,
                    depth + 1,
                )
            });
        }
    }
    if is_direct_map_or_iter(types, ty, active_iter_types) {
        return false;
    }
    let peeled = types.peeled(ty);
    match tree {
        ConstTree::Unit | ConstTree::Scalar { .. } | ConstTree::Str(_) => true,
        ConstTree::SliceAddress { length: 0, .. } => true,
        ConstTree::Variant { variant, fields } => {
            if fields.is_empty() {
                return true;
            }
            let Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) = types.get(peeled).map(|d| &d.kind)
            else {
                return false;
            };
            let Some(vdesc) = variants.get(*variant) else {
                return false;
            };
            if vdesc.fields.len() != fields.len() {
                return false;
            }
            fields.iter().zip(&vdesc.fields).all(|(f_tree, f_desc)| {
                const_tree_is_map_free(
                    f_tree,
                    types,
                    interns,
                    f_desc.ty,
                    table,
                    active_iter_types,
                    depth + 1,
                )
            })
        }
        ConstTree::Aggregate(fields) => {
            if fields.is_empty() {
                return true;
            }
            match types.get(peeled).map(|d| &d.kind) {
                Some(TypeKind::Tuple(elems)) if elems.len() == fields.len() => {
                    fields.iter().zip(elems).all(|(f_tree, &elem_ty)| {
                        const_tree_is_map_free(
                            f_tree,
                            types,
                            interns,
                            elem_ty,
                            table,
                            active_iter_types,
                            depth + 1,
                        )
                    })
                }
                Some(TypeKind::Array { element, .. }) => fields.iter().all(|f_tree| {
                    const_tree_is_map_free(
                        f_tree,
                        types,
                        interns,
                        *element,
                        table,
                        active_iter_types,
                        depth + 1,
                    )
                }),
                Some(TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                }) => {
                    if sfields.len() != fields.len() {
                        return false;
                    }
                    fields.iter().zip(sfields).all(|(f_tree, f_desc)| {
                        const_tree_is_map_free(
                            f_tree,
                            types,
                            interns,
                            f_desc.ty,
                            table,
                            active_iter_types,
                            depth + 1,
                        )
                    })
                }
                _ => false,
            }
        }
        ConstTree::Slice(elems) => {
            if elems.is_empty() {
                return true;
            }
            let elem_ty = match types.get(peeled).map(|d| &d.kind) {
                Some(TypeKind::Slice(e)) => Some(*e),
                Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) => match types.get(types.peeled(*pointee)).map(|d| &d.kind) {
                    Some(TypeKind::Slice(e)) => Some(*e),
                    _ => None,
                },
                _ => None,
            };
            let Some(elem_ty) = elem_ty else {
                return false;
            };
            elems.iter().all(|e_tree| {
                const_tree_is_map_free(
                    e_tree,
                    types,
                    interns,
                    elem_ty,
                    table,
                    active_iter_types,
                    depth + 1,
                )
            })
        }
        ConstTree::Reference(inner) => {
            let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
                types.get(peeled).map(|d| &d.kind)
            else {
                return false;
            };
            const_tree_is_map_free(
                inner,
                types,
                interns,
                *pointee,
                table,
                active_iter_types,
                depth + 1,
            )
        }
        ConstTree::Global {
            target: GlobalReference::Function(_),
            offset: 0,
        } => true,
        ConstTree::Global {
            target: GlobalReference::Static(stat),
            offset: 0,
        } => {
            let Some(static_str) = interns.str(stat.link_name) else {
                return false;
            };
            let Some(static_item) = table.get(static_str) else {
                return false;
            };
            let (Some(static_body), Some(static_interns)) = (
                static_item.jir.body().and_then(Body::as_static),
                static_item.jir.interns(),
            ) else {
                return false;
            };
            if static_body.mutable {
                return false;
            }
            const_tree_is_map_free(
                &static_body.init,
                &static_interns.types,
                static_interns,
                static_body.ty,
                table,
                active_iter_types,
                depth + 1,
            )
        }
        ConstTree::Address(_) => match types.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Integer { .. }) => true,
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
                !is_direct_map_or_iter(types, *pointee, active_iter_types)
            }
            _ => false,
        },
        // Fail closed on non-empty slice addresses, non-zero/type globals, static projections,
        // const slots, and trait-object consts.
        ConstTree::SliceAddress { .. }
        | ConstTree::Global { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. }
        | ConstTree::ConstSlot { .. }
        | ConstTree::Dyn { .. } => false,
    }
}

/// Walks a `ConstTree` initializer structurally and disqualifies ONLY collection/iterator types
/// that are actually constructed as live runtime values inside `tree` (or inside subtrees that
/// cannot be proven map-free).
///
/// Crucially, empty containers (`Vec::new()` / `VecDeque::new()` with dangling
/// `ConstTree::Address`, `Option::None`, `MaybeUninit::uninit()`, `UnsafeCell`, `PhantomData`)
/// construct zero collection instances and do NOT poison unrelated collections mentioned only in
/// type parameters.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "structural ConstTree walker handles unpeeled transparent wrappers, unions, and all ConstTree variants fail-closed"
)]
fn collect_const_tree_disqualified_maps<'a>(
    tree: &ConstTree,
    types: &'a TypeTable,
    interns: &'a Interns,
    ty: TypeId,
    table: &'a BTreeMap<JsName, LinkItem>,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    memo: &mut AuditTypeMemo<'a>,
    out: &mut BTreeSet<TypeId>,
    depth: u32,
) {
    let mut disqualify_ty = |t: TypeId| {
        memo.collect_collections(types, t, out);
        memo.collect_iter_maps_with_adt_args(types, t, active_iter_types, out);
    };
    if depth >= 16 {
        disqualify_ty(ty);
        return;
    }
    let unpeeled_kind = types.get(ty).map(|d| &d.kind);
    if matches!(tree, ConstTree::Unit)
        && (types.is_zst(ty)
            || types.crosses_transparent_union(ty)
            || matches!(
                unpeeled_kind,
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            ))
    {
        return;
    }
    if is_unpeeled_direct_map_or_iter(types, ty, active_iter_types) {
        disqualify_ty(ty);
        return;
    }
    if let ConstTree::Aggregate(fields) = tree {
        if let Some(TypeKind::Adt {
            kind: AdtKind::Union { .. },
            ..
        }) = unpeeled_kind
        {
            if fields.is_empty() {
                return;
            }
            if fields.len() == 1 {
                if let Some(inner_ty) = single_non_zst_union_field(types, ty) {
                    collect_const_tree_disqualified_maps(
                        &fields[0],
                        types,
                        interns,
                        inner_ty,
                        table,
                        active_iter_types,
                        memo,
                        out,
                        depth + 1,
                    );
                    return;
                }
            }
            disqualify_ty(ty);
            return;
        }
        if let Some(TypeKind::Adt {
            kind: AdtKind::Struct {
                fields: sfields, ..
            },
            ..
        }) = unpeeled_kind
        {
            if sfields.len() == fields.len() {
                for (f_tree, f_desc) in fields.iter().zip(sfields) {
                    collect_const_tree_disqualified_maps(
                        f_tree,
                        types,
                        interns,
                        f_desc.ty,
                        table,
                        active_iter_types,
                        memo,
                        out,
                        depth + 1,
                    );
                }
                return;
            }
        }
    } else if let ConstTree::Variant { variant, fields } = tree {
        if let Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        }) = unpeeled_kind
        {
            if fields.is_empty() {
                return;
            }
            let Some(vdesc) = variants.get(*variant) else {
                disqualify_ty(ty);
                return;
            };
            if vdesc.fields.len() != fields.len() {
                disqualify_ty(ty);
                return;
            }
            for (f_tree, f_desc) in fields.iter().zip(&vdesc.fields) {
                collect_const_tree_disqualified_maps(
                    f_tree,
                    types,
                    interns,
                    f_desc.ty,
                    table,
                    active_iter_types,
                    memo,
                    out,
                    depth + 1,
                );
            }
            return;
        }
    }
    if is_direct_map_or_iter(types, ty, active_iter_types) {
        disqualify_ty(ty);
        return;
    }
    let peeled = types.peeled(ty);
    match tree {
        ConstTree::Unit | ConstTree::Scalar { .. } | ConstTree::Str(_) => {}
        ConstTree::SliceAddress { length: 0, .. } => {}
        ConstTree::Address(_) => match types.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Integer { .. }) => {}
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
                if is_direct_map_or_iter(types, *pointee, active_iter_types) {
                    disqualify_ty(*pointee);
                }
            }
            _ => disqualify_ty(ty),
        },
        ConstTree::Variant { variant, fields } => {
            if fields.is_empty() {
                return;
            }
            let Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) = types.get(peeled).map(|d| &d.kind)
            else {
                disqualify_ty(ty);
                return;
            };
            let Some(vdesc) = variants.get(*variant) else {
                disqualify_ty(ty);
                return;
            };
            if vdesc.fields.len() != fields.len() {
                disqualify_ty(ty);
                return;
            }
            for (f_tree, f_desc) in fields.iter().zip(&vdesc.fields) {
                collect_const_tree_disqualified_maps(
                    f_tree,
                    types,
                    interns,
                    f_desc.ty,
                    table,
                    active_iter_types,
                    memo,
                    out,
                    depth + 1,
                );
            }
        }
        ConstTree::Aggregate(fields) => {
            if fields.is_empty() {
                return;
            }
            match types.get(peeled).map(|d| &d.kind) {
                Some(TypeKind::Tuple(elems)) if elems.len() == fields.len() => {
                    for (f_tree, &elem_ty) in fields.iter().zip(elems) {
                        collect_const_tree_disqualified_maps(
                            f_tree,
                            types,
                            interns,
                            elem_ty,
                            table,
                            active_iter_types,
                            memo,
                            out,
                            depth + 1,
                        );
                    }
                }
                Some(TypeKind::Array { element, .. }) => {
                    for f_tree in fields {
                        collect_const_tree_disqualified_maps(
                            f_tree,
                            types,
                            interns,
                            *element,
                            table,
                            active_iter_types,
                            memo,
                            out,
                            depth + 1,
                        );
                    }
                }
                Some(TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                }) if sfields.len() == fields.len() => {
                    for (f_tree, f_desc) in fields.iter().zip(sfields) {
                        collect_const_tree_disqualified_maps(
                            f_tree,
                            types,
                            interns,
                            f_desc.ty,
                            table,
                            active_iter_types,
                            memo,
                            out,
                            depth + 1,
                        );
                    }
                }
                _ => disqualify_ty(ty),
            }
        }
        ConstTree::Slice(elems) => {
            if elems.is_empty() {
                return;
            }
            let elem_ty = match types.get(peeled).map(|d| &d.kind) {
                Some(TypeKind::Slice(e)) => Some(*e),
                Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) => match types.get(types.peeled(*pointee)).map(|d| &d.kind) {
                    Some(TypeKind::Slice(e)) => Some(*e),
                    _ => None,
                },
                _ => None,
            };
            let Some(elem_ty) = elem_ty else {
                disqualify_ty(ty);
                return;
            };
            for e_tree in elems {
                collect_const_tree_disqualified_maps(
                    e_tree,
                    types,
                    interns,
                    elem_ty,
                    table,
                    active_iter_types,
                    memo,
                    out,
                    depth + 1,
                );
            }
        }
        ConstTree::Reference(inner) => {
            let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
                types.get(peeled).map(|d| &d.kind)
            else {
                disqualify_ty(ty);
                return;
            };
            collect_const_tree_disqualified_maps(
                inner,
                types,
                interns,
                *pointee,
                table,
                active_iter_types,
                memo,
                out,
                depth + 1,
            );
        }
        ConstTree::ConstSlot { elements, .. } => {
            let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
                types.get(peeled).map(|d| &d.kind)
            else {
                disqualify_ty(ty);
                return;
            };
            for e_tree in elements {
                collect_const_tree_disqualified_maps(
                    e_tree,
                    types,
                    interns,
                    *pointee,
                    table,
                    active_iter_types,
                    memo,
                    out,
                    depth + 1,
                );
            }
        }
        ConstTree::Global {
            target: GlobalReference::Function(_),
            offset: 0,
        } => {}
        ConstTree::Global {
            target: GlobalReference::Static(stat),
            offset: 0,
        } => {
            let Some(static_str) = interns.str(stat.link_name) else {
                disqualify_ty(ty);
                return;
            };
            let Some(static_item) = table.get(static_str) else {
                disqualify_ty(ty);
                return;
            };
            let (Some(static_body), Some(static_interns)) = (
                static_item.jir.body().and_then(Body::as_static),
                static_item.jir.interns(),
            ) else {
                disqualify_ty(ty);
                return;
            };
            if static_body.mutable {
                disqualify_ty(ty);
                return;
            }
            collect_const_tree_disqualified_maps(
                &static_body.init,
                &static_interns.types,
                static_interns,
                static_body.ty,
                table,
                active_iter_types,
                memo,
                out,
                depth + 1,
            );
        }
        ConstTree::SliceAddress { .. }
        | ConstTree::Global { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. }
        | ConstTree::Dyn { .. } => disqualify_ty(ty),
    }
}

fn collect_const_tree_links<'a>(
    tree: &ConstTree,
    interns: &'a Interns,
    out: &mut BTreeSet<&'a str>,
) {
    match tree {
        ConstTree::Global { target, .. } => {
            if let Some(s) = target.link_name().and_then(|id| interns.str(id)) {
                out.insert(s);
            }
        }
        ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
            if let Some(s) = interns.str(target.link_name) {
                out.insert(s);
            }
        }
        ConstTree::Dyn { data, vtable, .. } => {
            if let Some(s) = interns.str(*vtable) {
                out.insert(s);
            }
            collect_const_tree_links(data, interns, out);
        }
        ConstTree::Reference(inner) => collect_const_tree_links(inner, interns, out),
        ConstTree::Aggregate(fields)
        | ConstTree::Variant { fields, .. }
        | ConstTree::Slice(fields)
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => {
            for f in fields {
                collect_const_tree_links(f, interns, out);
            }
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => {}
    }
}

/// Walks transparent single-field wrappers step-by-step until an unpeeled active auxiliary
/// iterator/entry `TypeId` matches, keeping transparent stdlib wrappers (`Keys`, `Values`,
/// `hash_set::Iter`) distinct from their shared inner `hash_map::Iter` while still matching
/// user transparent wrappers such as `Copied<Keys>` or `ManuallyDrop<Iter>`.
fn lookup_active_iter<'a>(
    table: &TypeTable,
    mut ty: TypeId,
    active_iter_types: &'a BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> Option<(TypeId, &'a BTreeSet<TypeId>)> {
    if active_iter_types.is_empty() {
        return None;
    }
    for _ in 0..16 {
        if let Some(owners) = active_iter_types.get(&ty) {
            return Some((ty, owners));
        }
        let next = table.get(ty)?.js.transparent?.ty;
        if next == ty {
            break;
        }
        ty = next;
    }
    None
}

fn deref_iter_maps<'a>(
    table: &TypeTable,
    ty: TypeId,
    active_iter_types: &'a BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> Option<&'a BTreeSet<TypeId>> {
    if let Some((_, owners)) = lookup_active_iter(table, ty, active_iter_types) {
        return Some(owners);
    }
    let peeled = table.peeled(ty);
    if let TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } =
        table.get(peeled)?.kind
    {
        lookup_active_iter(table, pointee, active_iter_types).map(|(_, owners)| owners)
    } else {
        None
    }
}

fn supported_item_active_in_maps(
    info: SupportedMapItem,
    maps: &BTreeMap<TypeId, MapPlanEntry>,
    iter_to_maps: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    match info.aux_ty {
        Some(aux_ty) => iter_to_maps.get(&aux_ty).is_some_and(|owners| {
            owners
                .iter()
                .any(|o| maps.get(o).is_some_and(MapPlanEntry::is_active))
        }),
        None => maps.get(&info.map_ty).is_some_and(MapPlanEntry::is_active),
    }
}

/// BFS from program roots within `live`, treating every `supported_map_items` entry whose
/// collection `TypeId` is still in `active_maps` as an opaque terminal (since replacing its body
/// with a JS `Map` / `Set` operation drops its internal Rust implementation callees), while still
/// Collects dead `typed_swap_nonoverlapping` intrinsic fallbacks (`core::ptr::swap_nonoverlapping`)
/// that `lower/js/intrinsics.rs` unconditionally lowers inline via `self.typed_swap()?` and never
/// calls, unless `func` also references the same symbol directly.
fn collect_dead_inline_intrinsic_fallbacks<'a>(
    func: &Func,
    interns: &'a Interns,
) -> BTreeSet<&'a str> {
    let mut dead: BTreeSet<&'a str> = BTreeSet::new();
    let mut live_in_func: BTreeSet<&'a str> = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Intrinsic {
                    name: iname,
                    fallback: Some(d),
                    ..
                } if IntrinsicId::from_interns(interns, *iname)
                    == IntrinsicId::TypedSwapNonOverlapping =>
                {
                    if let Some(s) = interns.str(d.link_name) {
                        dead.insert(s);
                    }
                }
                OpKind::Intrinsic {
                    fallback: Some(d), ..
                } => {
                    if let Some(s) = interns.str(d.link_name) {
                        live_in_func.insert(s);
                    }
                }
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => {
                    if let Some(s) = interns.str(*link_name) {
                        live_in_func.insert(s);
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    if let Some(s) = interns.str(target.link_name) {
                        live_in_func.insert(s);
                    }
                }
                OpKind::Const(tree) => {
                    collect_const_tree_links(tree, interns, &mut live_in_func);
                }
                OpKind::VtableEq { vtable, .. } => {
                    if let Some(s) = interns.str(*vtable) {
                        live_in_func.insert(s);
                    }
                }
                OpKind::Intrinsic { .. }
                | OpKind::Call { .. }
                | OpKind::Drop { .. }
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Host { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_) => {}
            }
            if let Some(res) = op.result {
                if let Some(ty) = func.values.get(res).map(|v| interns.types.peeled(v.ty)) {
                    if let Some(TypeKind::FnDef {
                        instance: Some(r), ..
                    }) = interns.types.get(ty).map(|d| &d.kind)
                    {
                        if let Some(s) = interns.str(r.link_name) {
                            live_in_func.insert(s);
                        }
                    }
                }
            }
        }
    }
    dead.retain(|s| !live_in_func.contains(s));
    dead
}

/// When a `NativeRcDrop` / `NativeRcDecStrong` hook item is skipped because universal `NativeRc`
/// lowers the drop inline, its emitted JS still invokes `DropGlue(pointee)` (and `DropGlue(elem)`
/// for slice pointees), so native-collection reachability MUST keep those drop glues live (just
/// like `plan::rc_cell::audit` and `analysis::heap::FilterReprPolicy`).
fn enqueue_skipped_native_rc_drop_glues(
    callee: &LinkItem,
    live: &BTreeSet<JsName>,
    drop_glue: &crate::lower::js::host::DropGlueIndex,
    seen: &mut BTreeSet<JsName>,
    queue: &mut VecDeque<JsName>,
) {
    let Some((pointee, slice_elem)) =
        crate::analysis::heap::native_rc::native_rc_drop_item_elem_tys(callee)
    else {
        return;
    };
    let interns = callee.jir.interns();
    for ty in std::iter::once(pointee).chain(slice_elem) {
        let peeled = interns.map_or(ty, |i| i.types.peeled(ty));
        if let Some(glue) = drop_glue.get(&ty).or_else(|| drop_glue.get(&peeled)) {
            if let Some(target) = live.get(glue.as_str()) {
                if seen.insert(target.clone()) {
                    queue.push_back(target.clone());
                }
            }
        }
    }
}

/// Extracts dead inline-intrinsic fallback symbols plus all direct symbol targets referenced in
/// `func` (direct calls, drop glues, `Const` symbol links, `VtableEq`, and `PointerCoercion`
/// vtables / fn-ptr shims) so `user_reachable_excluding_maps` can process BFS waves in parallel.
fn extract_direct_func_reach<'a>(
    func: &Func,
    interns: &'a Interns,
    vtable_map: &BTreeMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), &'a JsName>,
) -> (BTreeSet<&'a str>, Vec<&'a str>, Vec<TypeId>) {
    let dead_fallbacks = collect_dead_inline_intrinsic_fallbacks(func, interns);
    let mut targets: Vec<&'a str> = Vec::new();
    let mut extra_links: BTreeSet<&'a str> = BTreeSet::new();
    let mut native_rc_drop_tys: Vec<TypeId> = Vec::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => {
                    if let Some(target_str) = interns.str(*link_name) {
                        targets.push(target_str);
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    if let Some(target_str) = interns.str(target.link_name) {
                        targets.push(target_str);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    from,
                    to,
                    ..
                } => {
                    extra_links.clear();
                    collect_unsize_vtables_with(
                        &interns.types,
                        *from,
                        *to,
                        &mut |conc, princ| vtable_map.get(&(conc, princ)).map(|n| n.as_str()),
                        &mut extra_links,
                        0,
                    );
                    if let Some(outer) = classify_outer_dyn_coercion(&interns.types, *from, *to) {
                        for conc in [outer.from_pointee, interns.types.peeled(outer.from_pointee)] {
                            if let Some(vname) = vtable_map.get(&(conc, outer.to_principal)) {
                                extra_links.insert(vname.as_str());
                            }
                        }
                    }
                    // Also enqueue reified `FnDef` / non-capturing `Closure` targets spliced in
                    // by pre-B1 inlining whose symbols may no longer appear in `LinkItem::refs`.
                    if matches!(
                        interns
                            .types
                            .get(interns.types.peeled(*to))
                            .map(|d| &d.kind),
                        Some(TypeKind::FnPtr { .. })
                    ) {
                        if let Some(
                            TypeKind::FnDef {
                                instance: Some(r), ..
                            }
                            | TypeKind::Closure {
                                fn_pointer_shim: Some(r),
                                ..
                            },
                        ) = interns
                            .types
                            .get(interns.types.peeled(*from))
                            .map(|d| &d.kind)
                        {
                            if let Some(link) = interns.str(r.link_name) {
                                extra_links.insert(link);
                            }
                        }
                    }
                    targets.extend(extra_links.iter().copied());
                }
                OpKind::Const(tree) => {
                    extra_links.clear();
                    collect_const_tree_links(tree, interns, &mut extra_links);
                    targets.extend(extra_links.iter().copied());
                }
                OpKind::VtableEq { vtable, .. } => {
                    if let Some(target_str) = interns.str(*vtable) {
                        targets.push(target_str);
                    }
                }
                OpKind::NativeRc(rc) => {
                    if !rc.meta.drop_is_noop
                        && matches!(
                            rc.action,
                            mires_jir_ssa::repr::NativeRcAction::Drop { .. }
                                | mires_jir_ssa::repr::NativeRcAction::DecStrong { .. }
                        )
                    {
                        native_rc_drop_tys.push(rc.meta.pointee_ty);
                        if let Some(elem_ty) = rc.meta.pointee.elem_ty() {
                            native_rc_drop_tys.push(elem_ty);
                        }
                    }
                }
                OpKind::NativeVec(nv) => {
                    if !nv.meta.drop_is_noop
                        && matches!(
                            nv.action,
                            mires_jir_ssa::repr::NativeVecAction::Clear { .. }
                                | mires_jir_ssa::repr::NativeVecAction::Truncate { .. }
                                | mires_jir_ssa::repr::NativeVecAction::Insert { .. }
                                | mires_jir_ssa::repr::NativeVecAction::Resize { .. }
                        )
                    {
                        native_rc_drop_tys.push(nv.meta.elem_ty);
                    }
                }
                OpKind::Call { .. }
                | OpKind::Drop { .. }
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::SoaVec(_) => {}
            }
        }
    }
    (dead_fallbacks, targets, native_rc_drop_tys)
}

/// Computes items reachable from program roots without descending into active native-collection
/// method bodies (whose Rust internals are replaced by JS `Map`/`Set` lowering) or verified
/// `excluded_replaced_bodies` (e.g. `rc_cell`-replaced `Rc::drop`), while still traversing any
/// resolved element `DropGlue(V)` or native-body identifiers that replaced bodies call.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "reachability traversal takes immutable program tables, candidate maps, and excluded bodies"
)]
pub(super) fn user_reachable_excluding_maps<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    vtable_map: &BTreeMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), &JsName>,
    cx: &ReprCx<'_>,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    maps: &BTreeMap<TypeId, MapPlanEntry>,
    iter_to_maps: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    excluded_replaced_bodies: &BTreeMap<JsName, NativeBody>,
) -> BTreeSet<JsName> {
    let extra_roots = cx.opts.roots();
    let heap = cx.heap;
    let drop_glue = cx.drop_glue;
    let mut queue: VecDeque<JsName> = live
        .iter()
        .filter(|name| {
            table.get(*name).is_some_and(|item| {
                item.linkage.is_root() || extra_roots.iter().any(|root| root == name.as_str())
            })
        })
        .cloned()
        .collect();
    if queue.is_empty() {
        // Synthetic test tables without explicit root linkage: seed with non-replaced items.
        queue.extend(
            live.iter()
                .filter(|name| {
                    !excluded_replaced_bodies.contains_key(*name)
                        && !supported_map_items.get(*name).is_some_and(|info| {
                            supported_item_active_in_maps(*info, maps, iter_to_maps)
                        })
                })
                .cloned(),
        );
        if queue.is_empty() {
            queue.extend(live.iter().cloned());
        }
    }

    let mut seen: BTreeSet<JsName> = queue.iter().cloned().collect();
    let par_enabled = crate::par::num_threads() > 1;
    while !queue.is_empty() {
        let wave = std::mem::take(&mut queue);
        let mut func_wave: Vec<(&Func, &Interns)> = Vec::new();
        for name in &wave {
            if excluded_replaced_bodies.contains_key(name)
                || supported_map_items
                    .get(name)
                    .is_some_and(|&info| supported_item_active_in_maps(info, maps, iter_to_maps))
            {
                continue;
            }
            let Some(item) = table.get(name) else {
                continue;
            };
            if crate::analysis::heap::is_dead_native_hook_item(heap, item)
                || crate::analysis::heap::native_vec_drop_glue_elem(heap, item).is_some()
            {
                continue;
            }
            if let (Some(Ok(func)), Some(interns)) = (funcs.get(name), item.jir.interns()) {
                func_wave.push((func.borrow(), interns));
            }
        }
        let mut extracted_funcs = if par_enabled && func_wave.len() >= 16 {
            crate::par::map(&func_wave, |&(func, interns)| {
                extract_direct_func_reach(func, interns, vtable_map)
            })
        } else {
            func_wave
                .iter()
                .map(|&(func, interns)| extract_direct_func_reach(func, interns, vtable_map))
                .collect()
        }
        .into_iter();

        for name in wave {
            if let Some(body) = excluded_replaced_bodies.get(&name) {
                for ident in native_body_idents(body) {
                    if let Some(callee) = table.get(ident.as_str()) {
                        if crate::analysis::heap::is_dead_native_hook_item(heap, callee) {
                            enqueue_skipped_native_rc_drop_glues(
                                callee, live, drop_glue, &mut seen, &mut queue,
                            );
                            continue;
                        }
                    }
                    if let Some(target) = live.get(ident.as_str()) {
                        if seen.insert(target.clone()) {
                            queue.push_back(target.clone());
                        }
                    }
                }
                continue;
            }
            // Replaced collection bodies do not execute their Rust internals, but still invoke any
            // resolved custom element `DropGlue`, key `DropGlue`, `Retain` closure ops, or `Clone`
            // value helper.
            if let Some(&info) = supported_map_items.get(&name) {
                if supported_item_active_in_maps(info, maps, iter_to_maps) {
                    let mut enqueue_if_live = |target: &JsName| {
                        if live.contains(target) && seen.insert(target.clone()) {
                            queue.push_back(target.clone());
                        }
                    };
                    match info.aux_ty {
                        Some(aux_ty) => {
                            if let Some(owners) = iter_to_maps.get(&aux_ty) {
                                for owner in owners {
                                    if let Some(entry) = maps.get(owner) {
                                        if let Some(glue) = entry.active_drop_glue() {
                                            enqueue_if_live(glue);
                                        }
                                        if let Some(k_glue) = entry.active_key_drop_glue() {
                                            enqueue_if_live(k_glue);
                                        }
                                    }
                                }
                            }
                        }
                        None => {
                            if let Some(entry) = maps.get(&info.map_ty) {
                                if let Some(glue) = entry.active_drop_glue() {
                                    enqueue_if_live(glue);
                                }
                                if let Some(k_glue) = entry.active_key_drop_glue() {
                                    enqueue_if_live(k_glue);
                                }
                            }
                            if info.op == CollectionItemOp::Retain {
                                if let Some(item) = table.get(&name) {
                                    if let Some(plan) = resolve_retain_plan(
                                        item,
                                        table,
                                        info.kind,
                                        info.map_ty,
                                        cx,
                                        &BTreeSet::new(),
                                    ) {
                                        if let Some(call_mut) = plan.call_mut() {
                                            enqueue_if_live(call_mut);
                                        }
                                        if let Some(f_glue) = &plan.f_drop_glue {
                                            enqueue_if_live(f_glue);
                                        }
                                    }
                                }
                            } else if info.op == CollectionItemOp::Basic(MapOp::Clone) {
                                if let Some(item) = table.get(&name) {
                                    if let Some(ValueClonePlan::CallFn { fn_name, .. }) =
                                        resolve_value_clone_plan(
                                            item,
                                            table,
                                            live,
                                            info.kind,
                                            info.map_ty,
                                            cx,
                                        )
                                    {
                                        enqueue_if_live(&fn_name);
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
            }
            let Some(item) = table.get(&name) else {
                continue;
            };
            if crate::analysis::heap::is_dead_native_hook_item(heap, item) {
                enqueue_skipped_native_rc_drop_glues(item, live, drop_glue, &mut seen, &mut queue);
                continue;
            }
            // Under `heap.native_vec_enabled`, `DropGlue(Vec<T, Global>)` runs a native JS loop over
            // `vec.buf[0..vec.len]` calling only `DropGlue(T)` — its Rust `RawVec::deallocate` body is
            // dead and must not disqualify collections stored inside `T`.
            if let Some(elem_ty) = crate::analysis::heap::native_vec_drop_glue_elem(heap, item) {
                let peeled_elem_ty = item
                    .jir
                    .interns()
                    .map_or(elem_ty, |interns| interns.types.peeled(elem_ty));
                if let Some(elem_glue) = drop_glue
                    .get(&elem_ty)
                    .or_else(|| drop_glue.get(&peeled_elem_ty))
                {
                    if let Some(target) = live.get(elem_glue.as_str()) {
                        if seen.insert(target.clone()) {
                            queue.push_back(target.clone());
                        }
                    }
                }
                continue;
            }
            if let (Some(vtable), Some(interns)) = (
                item.jir.body().and_then(Body::as_vtable),
                item.jir.interns(),
            ) {
                let mut enqueue_link = |link: Option<&str>| {
                    if let Some(target_str) = link {
                        if let Some(callee) = table.get(target_str) {
                            if crate::analysis::heap::is_dead_native_hook_item(heap, callee) {
                                enqueue_skipped_native_rc_drop_glues(
                                    callee, live, drop_glue, &mut seen, &mut queue,
                                );
                                return;
                            }
                        }
                        if let Some(target) = live.get(target_str) {
                            if seen.insert(target.clone()) {
                                queue.push_back(target.clone());
                            }
                        }
                    }
                };
                if let Some(drop_glue_ref) = &vtable.drop_in_place {
                    enqueue_link(interns.str(drop_glue_ref.link_name));
                }
                for method in &vtable.methods {
                    let link = match method {
                        VtableMethod::Method(r) => interns.str(r.link_name),
                        VtableMethod::TraitVPtr(s) => interns.str(*s),
                        VtableMethod::Vacant => None,
                    };
                    enqueue_link(link);
                }
            } else if item.kind == ItemKind::Vtable {
                if let Some(mires_object::jir::summary::ThinSummaryKind::Vtable(tv)) =
                    item.jir.summary().and_then(|s| s.thin()).map(|t| &t.kind)
                {
                    for method_name in tv.methods.iter().flatten() {
                        if let Some(callee) = table.get(method_name) {
                            if crate::analysis::heap::is_dead_native_hook_item(heap, callee) {
                                enqueue_skipped_native_rc_drop_glues(
                                    callee, live, drop_glue, &mut seen, &mut queue,
                                );
                                continue;
                            }
                        }
                        if live.contains(method_name) && seen.insert(method_name.clone()) {
                            queue.push_back(method_name.clone());
                        }
                    }
                }
            }
            let func_reach =
                if funcs.get(&name).is_some_and(Result::is_ok) && item.jir.interns().is_some() {
                    Some(
                        extracted_funcs
                            .next()
                            .expect("invariant: wave func count must match extracted reach"),
                    )
                } else {
                    None
                };
            let dead_fallbacks = func_reach.as_ref().map(|(dead, _, _)| dead);
            for referenced in &item.refs {
                if dead_fallbacks.is_some_and(|dead| dead.contains(referenced.as_str())) {
                    continue;
                }
                if let Some(callee) = table.get(referenced) {
                    if crate::analysis::heap::is_dead_native_hook_item(heap, callee) {
                        enqueue_skipped_native_rc_drop_glues(
                            callee, live, drop_glue, &mut seen, &mut queue,
                        );
                        continue;
                    }
                }
                if live.contains(referenced) && seen.insert(referenced.clone()) {
                    queue.push_back(referenced.clone());
                }
            }
            if let (Some(st), Some(interns)) = (
                item.jir.body().and_then(Body::as_static),
                item.jir.interns(),
            ) {
                let mut static_links = BTreeSet::new();
                collect_const_tree_links(&st.init, interns, &mut static_links);
                for target_str in static_links {
                    if let Some(callee) = table.get(target_str) {
                        if crate::analysis::heap::is_dead_native_hook_item(heap, callee) {
                            enqueue_skipped_native_rc_drop_glues(
                                callee, live, drop_glue, &mut seen, &mut queue,
                            );
                            continue;
                        }
                    }
                    if let Some(target) = live.get(target_str) {
                        if seen.insert(target.clone()) {
                            queue.push_back(target.clone());
                        }
                    }
                }
            }
            if let Some((_, direct_targets, native_rc_drop_tys)) = func_reach {
                for target_str in direct_targets {
                    if let Some(callee) = table.get(target_str) {
                        if crate::analysis::heap::is_dead_native_hook_item(heap, callee) {
                            enqueue_skipped_native_rc_drop_glues(
                                callee, live, drop_glue, &mut seen, &mut queue,
                            );
                            continue;
                        }
                    }
                    if let Some(target) = live.get(target_str) {
                        if seen.insert(target.clone()) {
                            queue.push_back(target.clone());
                        }
                    }
                }
                if !native_rc_drop_tys.is_empty() {
                    let interns = item.jir.interns();
                    for ty in native_rc_drop_tys {
                        let peeled = interns.map_or(ty, |i| i.types.peeled(ty));
                        if let Some(glue) = drop_glue.get(&ty).or_else(|| drop_glue.get(&peeled)) {
                            if let Some(target) = live.get(glue.as_str()) {
                                if seen.insert(target.clone()) {
                                    queue.push_back(target.clone());
                                }
                            }
                        }
                    }
                }
            }
        }
        debug_assert!(extracted_funcs.next().is_none());
    }
    seen
}

/// Shared read-only tables and active candidate sets for one fixpoint iteration of
/// [`audit_reachable_items`].
struct AuditReachContext<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    ok_funcs: &'a BTreeMap<&'a str, &'a Func>,
    reachable: &'a BTreeSet<JsName>,
    heap: &'a crate::analysis::heap::HeapPlan,
    supported_map_items: &'a BTreeMap<JsName, SupportedMapItem>,
    active_maps: &'a BTreeSet<TypeId>,
    active_iter_types: &'a BTreeMap<TypeId, BTreeSet<TypeId>>,
    excluded_replaced_bodies: &'a BTreeMap<JsName, NativeBody>,
}

impl<'a> AuditReachContext<'a> {
    fn item_is_audited_callable(&self, target_str: &str) -> bool {
        if self.excluded_replaced_bodies.contains_key(target_str) {
            return true;
        }
        if self.table.get(target_str).is_some_and(|item| {
            crate::analysis::heap::is_dead_native_hook_item(self.heap, item)
                || is_intercepted_blk_box_new_item(self.heap, item)
                || crate::analysis::heap::native_vec_drop_glue_elem(self.heap, item).is_some()
        }) {
            return true;
        }
        let Some(target) = self.reachable.get(target_str) else {
            return false;
        };
        if self
            .supported_map_items
            .get(target)
            .is_some_and(|info| info.is_active_in(self.active_maps, self.active_iter_types))
        {
            return true;
        }
        self.ok_funcs.contains_key(target.as_str())
    }

    fn vtable_is_audited(&self, vtable_name: &JsName, visited: &mut BTreeSet<JsName>) -> bool {
        let Some(item) = self.table.get(vtable_name) else {
            return false;
        };
        let (Some(vtable), Some(interns)) = (
            item.jir.body().and_then(Body::as_vtable),
            item.jir.interns(),
        ) else {
            return false;
        };
        let types = &interns.types;
        if lookup_active_iter(types, vtable.concrete, self.active_iter_types).is_some() {
            return false;
        }
        if let Some(drop_glue) = &vtable.drop_in_place {
            let Some(target_str) = interns.str(drop_glue.link_name) else {
                return false;
            };
            if !self.item_is_audited_callable(target_str) {
                return false;
            }
        }
        for method in &vtable.methods {
            match method {
                VtableMethod::Vacant => {}
                VtableMethod::Method(r) => {
                    let Some(target_str) = interns.str(r.link_name) else {
                        return false;
                    };
                    if !self.item_is_audited_callable(target_str) {
                        return false;
                    }
                }
                VtableMethod::TraitVPtr(super_s) => {
                    let Some(super_str) = interns.str(*super_s) else {
                        return false;
                    };
                    let Some(super_name) = self.reachable.get(super_str) else {
                        return false;
                    };
                    if visited.insert(super_name.clone())
                        && !self.vtable_is_audited(super_name, visited)
                    {
                        return false;
                    }
                }
            }
        }
        true
    }
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum CanonicalSigAbi {
    Rust,
    RustCall { spread_arity: Option<u16> },
    C,
    Other(String),
}

/// Canonical identity of a `TypeKind::FnPtr` across higher-ranked vs erased-region `TypeId`s
/// (e.g. `for<'a> fn(&'a Stores) -> &'a Listeners` vs `fn(&Stores) -> &Listeners`).
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum FnPtrKey {
    Sig {
        abi: CanonicalSigAbi,
        inputs: Vec<TypeId>,
        output: TypeId,
    },
    /// Fallback when `Interns::sig` lacks a descriptor (e.g. synthetic unit-test fixtures).
    TypeId(TypeId),
}

fn fn_ptr_key_of(types: &TypeTable, interns: &Interns, ty: TypeId) -> Option<FnPtrKey> {
    let peeled = types.peeled(ty);
    let TypeKind::FnPtr { sig } = types.get(peeled)?.kind else {
        return None;
    };
    let Some(desc) = interns.sig(sig) else {
        return Some(FnPtrKey::TypeId(peeled));
    };
    let abi = match desc.abi {
        mires_object::jir::types::SigAbi::Rust => CanonicalSigAbi::Rust,
        mires_object::jir::types::SigAbi::RustCall { spread_arity } => {
            CanonicalSigAbi::RustCall { spread_arity }
        }
        mires_object::jir::types::SigAbi::C => CanonicalSigAbi::C,
        mires_object::jir::types::SigAbi::Other(s) => {
            let Some(name) = interns.str(s) else {
                return Some(FnPtrKey::TypeId(peeled));
            };
            CanonicalSigAbi::Other(name.to_owned())
        }
    };
    Some(FnPtrKey::Sig {
        abi,
        inputs: desc.inputs.clone(),
        output: desc.output,
    })
}

/// Closed-world `FnPtr` audit result built in Pass 0 of [`audit_reachable_items`].
///
/// Defaults to fail-closed (`all_unaudited: true`) so synthetic callers that do not run Pass 0
/// never treat arbitrary `FnPtr` signatures as audited.
pub(super) struct FnPtrAudit {
    all_unaudited: bool,
    unaudited: BTreeSet<FnPtrKey>,
}

impl Default for FnPtrAudit {
    fn default() -> Self {
        Self {
            all_unaudited: true,
            unaudited: BTreeSet::new(),
        }
    }
}

impl FnPtrAudit {
    /// Starts a closed-world Pass 0 scan where every signature is vacuously audited unless tainted
    /// by an unaudited coercion, export, transmute, host/foreign boundary, or missing body.
    fn new_closed_world() -> Self {
        Self {
            all_unaudited: false,
            unaudited: BTreeSet::new(),
        }
    }

    pub(super) fn is_sig_audited(
        &self,
        types: &TypeTable,
        interns: &Interns,
        signature: TypeId,
    ) -> bool {
        if self.all_unaudited {
            return false;
        }
        let Some(key) = fn_ptr_key_of(types, interns, signature) else {
            return false;
        };
        // In a closed world where every function-pointer source was audited without hitting an
        // unaudited barrier, a signature with 0 coercions (e.g. an always-`None` `Option<fn(...)>`)
        // is uninhabited and can never invoke an unaudited body.
        !self.unaudited.contains(&key)
    }

    fn propagate_subtypes(&mut self, subtype_edges: &BTreeMap<FnPtrKey, BTreeSet<FnPtrKey>>) {
        if subtype_edges.is_empty() || self.unaudited.is_empty() {
            return;
        }
        let mut work: VecDeque<FnPtrKey> = self.unaudited.iter().cloned().collect();
        while let Some(src) = work.pop_front() {
            if let Some(dsts) = subtype_edges.get(&src) {
                for dst in dsts {
                    if self.unaudited.insert(dst.clone()) {
                        work.push_back(dst.clone());
                    }
                }
            }
        }
    }
}

fn collect_fn_ptrs_in_ty(
    types: &TypeTable,
    interns: &Interns,
    root_ty: TypeId,
    out: &mut BTreeSet<FnPtrKey>,
) {
    let mut visited = HashSet::new();
    let mut pending_roots: VecDeque<TypeId> = VecDeque::from([root_ty]);
    while let Some(root) = pending_roots.pop_front() {
        visit_types_with_memo(
            types,
            root,
            TypeWalk::WithAdtArgs,
            ZstPolicy::Traverse,
            &mut visited,
            &mut |current| {
                if let Some(key) = fn_ptr_key_of(types, interns, current) {
                    out.insert(key);
                }
                let peeled = types.peeled(current);
                if let Some(TypeKind::FnPtr { sig }) = types.get(peeled).map(|d| &d.kind) {
                    if let Some(desc) = interns.sig(*sig) {
                        for &in_ty in &desc.inputs {
                            pending_roots.push_back(in_ty);
                        }
                        pending_roots.push_back(desc.output);
                    }
                }
            },
        );
    }
}

fn ty_contains_fn_ptr(types: &TypeTable, root_ty: TypeId) -> bool {
    let mut found = false;
    let mut visited = HashSet::new();
    visit_types_with_memo(
        types,
        root_ty,
        TypeWalk::WithAdtArgs,
        ZstPolicy::Traverse,
        &mut visited,
        &mut |current| {
            if !found
                && matches!(
                    types.get(types.peeled(current)).map(|d| &d.kind),
                    Some(TypeKind::FnPtr { .. })
                )
            {
                found = true;
            }
        },
    );
    found
}

/// Unwraps transparent wrappers and single-non-ZST-field unions (such as `MaybeUninit<T>`)
/// without consulting active collection/iterator sets.
fn unwrap_maybe_uninit_plain(types: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..8 {
        let Some(desc) = types.get(ty) else {
            break;
        };
        if let Some(tf) = desc.js.transparent {
            if tf.ty == ty {
                break;
            }
            ty = tf.ty;
            continue;
        }
        if let TypeKind::Adt {
            kind: AdtKind::Union { fields, .. },
            ..
        } = &desc.kind
        {
            let mut non_zst = fields.iter().filter(|f| !types.is_zst(f.ty));
            let Some(first) = non_zst.next() else {
                break;
            };
            if non_zst.next().is_some() || first.ty == ty {
                break;
            }
            ty = first.ty;
            continue;
        }
        let peeled = types.peeled(ty);
        if peeled == ty {
            break;
        }
        ty = peeled;
    }
    ty
}

fn unwrap_seq_and_maybe_uninit_plain(types: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..4 {
        let unwrapped = unwrap_maybe_uninit_plain(types, ty);
        match types.get(unwrapped).map(|d| &d.kind) {
            Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => {
                ty = *e;
            }
            _ => return unwrapped,
        }
    }
    unwrap_maybe_uninit_plain(types, ty)
}

fn is_same_pointee_fn_ptr_cast(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let uf = unwrap_maybe_uninit_plain(types, from);
    let ut = unwrap_maybe_uninit_plain(types, to);
    let (Some(a), Some(b)) = (
        ptr_pointee_unpeeled(types, uf),
        ptr_pointee_unpeeled(types, ut),
    ) else {
        return false;
    };
    let ea = unwrap_seq_and_maybe_uninit_plain(types, a);
    let eb = unwrap_seq_and_maybe_uninit_plain(types, b);
    types.peeled(ea) == types.peeled(eb)
}

fn is_alloc_u8_fn_ptr_cast(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let uf = unwrap_maybe_uninit_plain(types, from);
    let ut = unwrap_maybe_uninit_plain(types, to);
    let (Some(a), Some(b)) = (
        ptr_pointee_unpeeled(types, uf),
        ptr_pointee_unpeeled(types, ut),
    ) else {
        return false;
    };
    let ea = unwrap_seq_and_maybe_uninit_plain(types, a);
    let eb = unwrap_seq_and_maybe_uninit_plain(types, b);
    types.byte_element(types.peeled(ea)) || types.byte_element(types.peeled(eb))
}

fn is_identity_or_maybe_uninit_fn_ptr_transmute(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> bool {
    let uf = unwrap_maybe_uninit_plain(types, from);
    let ut = unwrap_maybe_uninit_plain(types, to);
    let elem_eq = |a: TypeId, b: TypeId| -> bool {
        if is_same_pointee_fn_ptr_cast(types, a, b) {
            return true;
        }
        let ua = unwrap_maybe_uninit_plain(types, a);
        let ub = unwrap_maybe_uninit_plain(types, b);
        ua == ub
            && !matches!(
                types.get(ua).map(|d| &d.kind),
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            )
    };
    if elem_eq(uf, ut) {
        return true;
    }
    match (
        types.get(uf).map(|d| &d.kind),
        types.get(ut).map(|d| &d.kind),
    ) {
        (
            Some(TypeKind::Array {
                element: fa,
                length: fl,
            }),
            Some(TypeKind::Array {
                element: ta,
                length: tl,
            }),
        ) if fl == tl => elem_eq(*fa, *ta),
        (
            Some(TypeKind::Array {
                element: fa,
                length: 1,
            }),
            _,
        ) => elem_eq(*fa, ut),
        (
            _,
            Some(TypeKind::Array {
                element: ta,
                length: 1,
            }),
        ) => elem_eq(uf, *ta),
        _ => false,
    }
}

/// Structurally matches `CastKind::Subtype` (`from -> to`), recording `FnPtr` subtype edges for
/// paired `FnPtr` positions and failing closed (tainting `to`) on any structural mismatch.
fn record_subtype_fn_ptr_edges(
    types: &TypeTable,
    interns: &Interns,
    from: TypeId,
    to: TypeId,
    subtype_edges: &mut BTreeMap<FnPtrKey, BTreeSet<FnPtrKey>>,
    unaudited: &mut BTreeSet<FnPtrKey>,
    depth: u8,
) {
    let fp = types.peeled(from);
    let tp = types.peeled(to);
    if fp == tp {
        return;
    }
    if depth >= 8 {
        collect_fn_ptrs_in_ty(types, interns, to, unaudited);
        return;
    }
    if let (Some(fk), Some(tk)) = (
        fn_ptr_key_of(types, interns, fp),
        fn_ptr_key_of(types, interns, tp),
    ) {
        if fk != tk {
            subtype_edges.entry(fk).or_default().insert(tk);
        }
        return;
    }
    match (
        types.get(fp).map(|d| &d.kind),
        types.get(tp).map(|d| &d.kind),
    ) {
        (
            Some(TypeKind::Reference {
                pointee: fa,
                mutable: fm,
            }),
            Some(TypeKind::Reference {
                pointee: ta,
                mutable: tm,
            }),
        ) if fm == tm => {
            record_subtype_fn_ptr_edges(
                types,
                interns,
                *fa,
                *ta,
                subtype_edges,
                unaudited,
                depth + 1,
            );
        }
        (
            Some(TypeKind::RawPointer {
                pointee: fa,
                mutable: fm,
            }),
            Some(TypeKind::RawPointer {
                pointee: ta,
                mutable: tm,
            }),
        ) if fm == tm => {
            record_subtype_fn_ptr_edges(
                types,
                interns,
                *fa,
                *ta,
                subtype_edges,
                unaudited,
                depth + 1,
            );
        }
        (Some(TypeKind::Slice(fa)), Some(TypeKind::Slice(ta))) => {
            record_subtype_fn_ptr_edges(
                types,
                interns,
                *fa,
                *ta,
                subtype_edges,
                unaudited,
                depth + 1,
            );
        }
        (
            Some(TypeKind::Array {
                element: fa,
                length: fl,
            }),
            Some(TypeKind::Array {
                element: ta,
                length: tl,
            }),
        ) if fl == tl => {
            record_subtype_fn_ptr_edges(
                types,
                interns,
                *fa,
                *ta,
                subtype_edges,
                unaudited,
                depth + 1,
            );
        }
        (Some(TypeKind::Tuple(fs)), Some(TypeKind::Tuple(ts))) if fs.len() == ts.len() => {
            for (&fa, &ta) in fs.iter().zip(ts.iter()) {
                record_subtype_fn_ptr_edges(
                    types,
                    interns,
                    fa,
                    ta,
                    subtype_edges,
                    unaudited,
                    depth + 1,
                );
            }
        }
        (
            Some(TypeKind::Adt {
                def: fd,
                args: fargs,
                kind: fk,
                ..
            }),
            Some(TypeKind::Adt {
                def: td,
                args: targs,
                kind: tk,
                ..
            }),
        ) if fd == td && fargs.len() == targs.len() => {
            for (&fa, &ta) in fargs.iter().zip(targs.iter()) {
                record_subtype_fn_ptr_edges(
                    types,
                    interns,
                    fa,
                    ta,
                    subtype_edges,
                    unaudited,
                    depth + 1,
                );
            }
            match (fk, tk) {
                (
                    AdtKind::Struct { fields: ff, .. } | AdtKind::Union { fields: ff, .. },
                    AdtKind::Struct { fields: tf, .. } | AdtKind::Union { fields: tf, .. },
                ) if ff.len() == tf.len() => {
                    for (fa, ta) in ff.iter().zip(tf.iter()) {
                        record_subtype_fn_ptr_edges(
                            types,
                            interns,
                            fa.ty,
                            ta.ty,
                            subtype_edges,
                            unaudited,
                            depth + 1,
                        );
                    }
                }
                (AdtKind::Enum { variants: fv, .. }, AdtKind::Enum { variants: tv, .. })
                    if fv.len() == tv.len() =>
                {
                    for (fa, ta) in fv.iter().zip(tv.iter()) {
                        if fa.fields.len() != ta.fields.len() {
                            collect_fn_ptrs_in_ty(types, interns, to, unaudited);
                            return;
                        }
                        for (ff, tf) in fa.fields.iter().zip(ta.fields.iter()) {
                            record_subtype_fn_ptr_edges(
                                types,
                                interns,
                                ff.ty,
                                tf.ty,
                                subtype_edges,
                                unaudited,
                                depth + 1,
                            );
                        }
                    }
                }
                _ => collect_fn_ptrs_in_ty(types, interns, to, unaudited),
            }
        }
        _ => collect_fn_ptrs_in_ty(types, interns, to, unaudited),
    }
}

fn walk_static_path<'a>(
    mut cur: TypeId,
    st_interns: &Interns,
    path: impl IntoIterator<Item = &'a StaticStep>,
    path_interns: &Interns,
) -> Option<TypeId> {
    let st_types = &st_interns.types;
    for step in path {
        let peeled = st_types.peeled(cur);
        match step {
            StaticStep::Field(field_name) => {
                let wanted = path_interns.str(*field_name)?;
                let lookup = |ty: TypeId| -> Option<TypeId> {
                    let desc = st_types.get(ty)?;
                    let fields = match &desc.kind {
                        TypeKind::Adt {
                            kind: AdtKind::Struct { fields, .. },
                            ..
                        } => fields.as_slice(),
                        TypeKind::Adt {
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        } if variants.len() == 1 => variants.iter().next()?.fields.as_slice(),
                        // Fail closed on multi-field unions to prevent union type-punning;
                        // only allow single-non-ZST-field unions (e.g. `MaybeUninit<T>`).
                        TypeKind::Adt {
                            kind: AdtKind::Union { fields, .. },
                            ..
                        } if single_non_zst_union_field(st_types, ty).is_some() => {
                            fields.as_slice()
                        }
                        TypeKind::Adt { .. }
                        | TypeKind::Bool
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
                        | TypeKind::Dynamic { .. }
                        | TypeKind::Closure { .. }
                        | TypeKind::Coroutine(_)
                        | TypeKind::CoroutineClosure { .. }
                        | TypeKind::Foreign(_) => return None,
                    };
                    fields.iter().find_map(|f| {
                        let fname = match f.key {
                            FieldKey::Name(id) => st_interns.str(id).map(str::to_owned),
                            FieldKey::Index(i) => Some(format!("_{i}")),
                            FieldKey::Transparent => None,
                        };
                        (fname.as_deref() == Some(wanted)).then_some(f.ty)
                    })
                };
                cur = lookup(cur).or_else(|| (peeled != cur).then(|| lookup(peeled)).flatten())?;
            }
            StaticStep::Index(idx) => {
                let desc = st_types.get(peeled)?;
                cur = match &desc.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => *element,
                    TypeKind::Tuple(elems) => *elems.get(*idx as usize)?,
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Str
                    | TypeKind::Never
                    | TypeKind::Reference { .. }
                    | TypeKind::RawPointer { .. }
                    | TypeKind::Adt { .. }
                    | TypeKind::Pattern(_)
                    | TypeKind::Opaque
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Closure { .. }
                    | TypeKind::Coroutine(_)
                    | TypeKind::CoroutineClosure { .. }
                    | TypeKind::Foreign(_) => return None,
                };
            }
        }
    }
    Some(cur)
}

struct FnPtrConstAuditor<'a> {
    ctx: &'a AuditReachContext<'a>,
    types: &'a TypeTable,
    interns: &'a Interns,
    out: &'a mut FnPtrAudit,
}

impl FnPtrConstAuditor<'_> {
    fn is_audited_fn_ptr_target(&self, target_str: &str) -> bool {
        is_audited_fn_ptr_target_for_ctx(self.ctx, target_str)
    }

    /// Resolves `stat` to its `(StaticBody, Interns)` iff `compute_fn_ptr_audit` is guaranteed to
    /// audit its initializer and no external/exported boundary can mutate it outside the closed
    /// world (all reachable writes to internal `static` / `static mut` values are audited at
    /// their `FnPtr`-introducing ops by `FnPtrFuncAuditor::audit_op`).
    fn audited_static_body(&self, stat: StaticRef) -> Option<(&StaticBody, &Interns)> {
        let stat_name = self.interns.str(stat.link_name)?;
        if !self.ctx.reachable.contains(stat_name)
            || self.ctx.excluded_replaced_bodies.contains_key(stat_name)
            || self.ctx.ok_funcs.contains_key(stat_name)
        {
            return None;
        }
        let item = self.ctx.table.get(stat_name)?;
        if item.kind == crate::item::ItemKind::Fn {
            return None;
        }
        if item.linkage.is_exported() || item.linkage.is_root() {
            return None;
        }
        let interns = item.jir.interns()?;
        let st = item.jir.body()?.as_static()?;
        Some((st, interns))
    }

    fn static_ptr_matches(
        &self,
        peeled_ptr_ty: TypeId,
        target_ty: TypeId,
        st_interns: &Interns,
    ) -> bool {
        let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
            self.types.get(peeled_ptr_ty).map(|d| &d.kind)
        else {
            return false;
        };
        let pt_unwrapped = unwrap_maybe_uninit_plain(self.types, *pointee);
        let st_unwrapped = unwrap_maybe_uninit_plain(&st_interns.types, target_ty);
        if pt_unwrapped == st_unwrapped {
            return true;
        }
        // Also allow a pointer to element 0 of a static `[T; N]` array at offset 0.
        matches!(
            st_interns.types.get(st_unwrapped).map(|d| &d.kind),
            Some(TypeKind::Array { element, .. })
                if pt_unwrapped == unwrap_maybe_uninit_plain(&st_interns.types, *element)
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive ConstTree audit covering unpeeled wrappers, audited statics, ZST/empty addresses, and aggregates"
    )]
    fn audit(&mut self, tree: &ConstTree, ty: TypeId, depth: u32) {
        if depth >= 16 {
            collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.unaudited);
            return;
        }
        let unpeeled_kind = self.types.get(ty).map(|d| &d.kind);
        if matches!(
            unpeeled_kind,
            Some(TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            })
        ) {
            if matches!(tree, ConstTree::Unit)
                || matches!(tree, ConstTree::Aggregate(fields) if fields.is_empty())
            {
                return;
            }
            if let ConstTree::Aggregate(fields) = tree {
                if fields.len() == 1 {
                    if let Some(inner_ty) = single_non_zst_union_field(self.types, ty) {
                        self.audit(&fields[0], inner_ty, depth + 1);
                        return;
                    }
                }
            }
            collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.unaudited);
            return;
        }
        // Match unpeeled `Struct` / `Enum` before peeling `#[repr(transparent)]` wrappers such as
        // `UnsafeCell<LazyState<T, fn() -> T>>` so 1-field `ConstTree::Aggregate`s descend into
        // their field rather than mismatching the peeled enum.
        match tree {
            ConstTree::Aggregate(fields) => {
                if let Some(TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                }) = unpeeled_kind
                {
                    if sfields.len() == fields.len() {
                        for (sub, fd) in fields.iter().zip(sfields) {
                            self.audit(sub, fd.ty, depth + 1);
                        }
                        return;
                    }
                }
            }
            ConstTree::Variant { variant, fields } => {
                if let Some(TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                }) = unpeeled_kind
                {
                    if let Some(vdesc) = variants.get(*variant) {
                        if vdesc.fields.len() == fields.len() {
                            for (sub, fd) in fields.iter().zip(&vdesc.fields) {
                                self.audit(sub, fd.ty, depth + 1);
                            }
                            return;
                        }
                    }
                }
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Reference(_)
            | ConstTree::Slice(_)
            | ConstTree::Global { .. }
            | ConstTree::Address(_)
            | ConstTree::Dyn { .. }
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::ConstSlot { .. } => {}
        }
        let peeled = self.types.peeled(ty);
        if let Some(TypeKind::Adt {
            kind: AdtKind::Union { .. },
            ..
        }) = self.types.get(peeled).map(|d| &d.kind)
        {
            if matches!(tree, ConstTree::Unit)
                || matches!(tree, ConstTree::Aggregate(fields) if fields.is_empty())
            {
                return;
            }
            if let ConstTree::Aggregate(fields) = tree {
                if fields.len() == 1 {
                    if let Some(inner_ty) = single_non_zst_union_field(self.types, peeled) {
                        self.audit(&fields[0], inner_ty, depth + 1);
                        return;
                    }
                }
            }
            collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.unaudited);
            return;
        }
        if let Some(key) = fn_ptr_key_of(self.types, self.interns, peeled) {
            let audited_fn = matches!(
                tree,
                ConstTree::Global {
                    target: GlobalReference::Function(r),
                    offset: 0,
                } if self
                    .interns
                    .str(r.link_name)
                    .is_some_and(|s| self.is_audited_fn_ptr_target(s))
            );
            if !audited_fn {
                self.out.unaudited.insert(key);
                collect_fn_ptrs_in_ty(self.types, self.interns, peeled, &mut self.out.unaudited);
            }
            return;
        }
        if matches!(tree, ConstTree::Unit) {
            return;
        }
        match tree {
            ConstTree::Address(_) => {
                // A dangling/aligned reference or raw pointer to a ZST (e.g. `&mut []` /
                // `&mut [T; 0]` / `NonNull<[T; 0]>`) has zero inhabitants and can never yield
                // any `FnPtr` value. Non-ZST raw addresses still fail closed.
                let zst_pointee = matches!(
                    self.types.get(peeled).map(|d| &d.kind),
                    Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. })
                        if self.types.is_zst(*pointee)
                );
                if !zst_pointee {
                    collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.unaudited);
                }
            }
            ConstTree::SliceAddress { length: 0, .. } => {
                // A zero-length wide slice pointer (`&[T]` / `&mut [T]` / `*const [T]` /
                // `NonNull<[T]>`) has zero elements and can never yield any `FnPtr` value.
                let slice_ptr = matches!(
                    self.types.get(peeled).map(|d| &d.kind),
                    Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. })
                        if matches!(
                            self.types.get(self.types.peeled(*pointee)).map(|d| &d.kind),
                            Some(TypeKind::Slice(_))
                        )
                );
                if !slice_ptr {
                    collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.unaudited);
                }
            }
            ConstTree::Global {
                target: GlobalReference::Static(stat),
                offset: 0,
            } => {
                let ok = self
                    .audited_static_body(*stat)
                    .is_some_and(|(st, st_interns)| {
                        self.static_ptr_matches(peeled, st.ty, st_interns)
                    });
                if !ok {
                    collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.unaudited);
                }
            }
            ConstTree::StaticField { target, path } => {
                let ok = self
                    .audited_static_body(*target)
                    .is_some_and(|(st, st_interns)| {
                        let Some(field_ty) =
                            walk_static_path(st.ty, st_interns, path.iter(), self.interns)
                        else {
                            return false;
                        };
                        self.static_ptr_matches(peeled, field_ty, st_interns)
                    });
                if !ok {
                    collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.unaudited);
                }
            }
            ConstTree::StaticSlice {
                target,
                path,
                length,
                ..
            } => {
                let slice_elem_ty = match self.types.get(peeled).map(|d| &d.kind) {
                    Some(
                        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                    ) => match self.types.get(self.types.peeled(*pointee)).map(|d| &d.kind) {
                        Some(TypeKind::Slice(elem)) => Some(*elem),
                        _ => None,
                    },
                    _ => None,
                };
                if *length == 0 && slice_elem_ty.is_some() {
                    return;
                }
                let ok = slice_elem_ty.is_some_and(|slice_elem| {
                    self.audited_static_body(*target)
                        .is_some_and(|(st, st_interns)| {
                            let Some(arr_ty) =
                                walk_static_path(st.ty, st_interns, path, self.interns)
                            else {
                                return false;
                            };
                            let st_arr = unwrap_maybe_uninit_plain(&st_interns.types, arr_ty);
                            let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                                st_interns.types.get(st_arr).map(|d| &d.kind)
                            else {
                                return false;
                            };
                            unwrap_maybe_uninit_plain(self.types, slice_elem)
                                == unwrap_maybe_uninit_plain(&st_interns.types, *element)
                        })
                });
                if !ok {
                    collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.unaudited);
                }
            }
            ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::Global { .. } => {
                collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.unaudited);
            }
            ConstTree::Aggregate(fields) => match self.types.get(peeled).map(|d| &d.kind) {
                Some(TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                }) if sfields.len() == fields.len() => {
                    for (sub, fd) in fields.iter().zip(sfields) {
                        self.audit(sub, fd.ty, depth + 1);
                    }
                }
                Some(TypeKind::Tuple(elems)) if elems.len() == fields.len() => {
                    for (sub, &et) in fields.iter().zip(elems) {
                        self.audit(sub, et, depth + 1);
                    }
                }
                Some(TypeKind::Array { element, .. }) => {
                    for sub in fields {
                        self.audit(sub, *element, depth + 1);
                    }
                }
                _ => collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.unaudited),
            },
            ConstTree::Variant { variant, fields } => {
                if let Some(TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                }) = self.types.get(peeled).map(|d| &d.kind)
                {
                    if let Some(vdesc) = variants.get(*variant) {
                        if vdesc.fields.len() == fields.len() {
                            for (sub, fd) in fields.iter().zip(&vdesc.fields) {
                                self.audit(sub, fd.ty, depth + 1);
                            }
                            return;
                        }
                    }
                }
                collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.unaudited);
            }
            ConstTree::Slice(elems) => match self.types.get(peeled).map(|d| &d.kind) {
                Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) => {
                    for sub in elems {
                        self.audit(sub, *elem, depth + 1);
                    }
                }
                Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) => {
                    let elem = match self.types.get(self.types.peeled(*pointee)).map(|d| &d.kind) {
                        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                        _ => *pointee,
                    };
                    for sub in elems {
                        self.audit(sub, elem, depth + 1);
                    }
                }
                _ => collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.unaudited),
            },
            ConstTree::ConstSlot { elements, .. } => {
                match self.types.get(peeled).map(|d| &d.kind) {
                    Some(
                        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                    ) => {
                        let elem =
                            match self.types.get(self.types.peeled(*pointee)).map(|d| &d.kind) {
                                Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                                _ => *pointee,
                            };
                        for sub in elements {
                            self.audit(sub, elem, depth + 1);
                        }
                    }
                    _ => {
                        collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.unaudited)
                    }
                }
            }
            ConstTree::Reference(inner) => match self.types.get(peeled).map(|d| &d.kind) {
                Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) => {
                    self.audit(inner, *pointee, depth + 1);
                }
                _ => collect_fn_ptrs_in_ty(self.types, self.interns, ty, &mut self.out.unaudited),
            },
            ConstTree::Dyn { data, concrete, .. } => {
                self.audit(data, *concrete, depth + 1);
            }
            ConstTree::Unit => {}
        }
    }
}

/// Canonical non-receiver signature key for matching `RCallee::Virtual { slot, receiver }`
/// calls against reachable `Body::Vtable` methods.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct VirtualMethodSigKey {
    arg_tys: Vec<TypeId>,
    ret_ty: Option<TypeId>,
}

fn unpack_vtable_method_sig_key(
    sig: &mires_object::jir::semantic::Signature,
    types: &TypeTable,
) -> Option<VirtualMethodSigKey> {
    if sig.arguments.is_empty() {
        return None;
    }
    let mut arg_tys = Vec::new();
    for (idx, &arg_ty) in sig.arguments.iter().enumerate().skip(1) {
        let is_spread = sig
            .abi
            .spread
            .is_some_and(|sp| sp.local.0 as usize == idx + 1);
        if is_spread {
            let sp = sig.abi.spread?;
            let peeled = types.peeled(arg_ty);
            let TypeKind::Tuple(elems) = &types.get(peeled)?.kind else {
                return None;
            };
            if elems.len() != usize::from(sp.arity) {
                return None;
            }
            for &elem in elems {
                arg_tys.push(types.peeled(elem));
            }
        } else {
            arg_tys.push(types.peeled(arg_ty));
        }
    }
    let ret_ty = (!types.is_zst(sig.result)).then(|| types.peeled(sig.result));
    Some(VirtualMethodSigKey { arg_tys, ret_ty })
}

/// Whole-program trait-object vtable audit result, supporting both fast trait-level acceptance
/// (when zero unaudited vtables exist for `trait_def`) and sound per-`(trait_def, slot, sig)`
/// discrimination when an unrelated vtable for the same generic trait (e.g. `dyn FnMut`) is
/// unaudited.
#[derive(Default)]
pub(super) struct VirtualTraitAudit {
    audited_traits: BTreeSet<DefinitionId>,
    unaudited_traits: BTreeSet<DefinitionId>,
    audited_slot_sigs: BTreeMap<(DefinitionId, u32), BTreeSet<VirtualMethodSigKey>>,
    unaudited_slot_sigs: BTreeMap<(DefinitionId, u32), BTreeSet<VirtualMethodSigKey>>,
    all_unaudited_slots: BTreeSet<(DefinitionId, u32)>,
    opaque_unaudited_traits: BTreeSet<DefinitionId>,
    has_opaque_vtable: bool,
}

impl VirtualTraitAudit {
    fn hash_into(&self, h: &mut mires_object::jir::hash::Hasher128) {
        let hash_def = |h: &mut mires_object::jir::hash::Hasher128, df: DefinitionId| {
            h.write(&df.crate_id.to_le_bytes());
            h.write(&df.local_hash.to_le_bytes());
        };
        let hash_slot_map =
            |h: &mut mires_object::jir::hash::Hasher128,
             map: &BTreeMap<(DefinitionId, u32), BTreeSet<VirtualMethodSigKey>>| {
                h.write(&(map.len() as u64).to_le_bytes());
                for (&(df, slot), sigs) in map {
                    hash_def(h, df);
                    h.write(&slot.to_le_bytes());
                    h.write(&(sigs.len() as u64).to_le_bytes());
                    for sig in sigs {
                        h.write(&(sig.arg_tys.len() as u64).to_le_bytes());
                        for &ty in &sig.arg_tys {
                            h.write(&ty.0.to_le_bytes());
                        }
                        match sig.ret_ty {
                            Some(ty) => {
                                h.write(&[1]);
                                h.write(&ty.0.to_le_bytes());
                            }
                            None => h.write(&[0]),
                        }
                    }
                }
            };
        h.write(&(self.audited_traits.len() as u64).to_le_bytes());
        for &df in &self.audited_traits {
            hash_def(h, df);
        }
        h.write(&(self.unaudited_traits.len() as u64).to_le_bytes());
        for &df in &self.unaudited_traits {
            hash_def(h, df);
        }
        hash_slot_map(h, &self.audited_slot_sigs);
        hash_slot_map(h, &self.unaudited_slot_sigs);
        h.write(&(self.all_unaudited_slots.len() as u64).to_le_bytes());
        for &(df, slot) in &self.all_unaudited_slots {
            hash_def(h, df);
            h.write(&slot.to_le_bytes());
        }
        h.write(&(self.opaque_unaudited_traits.len() as u64).to_le_bytes());
        for &df in &self.opaque_unaudited_traits {
            hash_def(h, df);
        }
        h.write(&[u8::from(self.has_opaque_vtable)]);
    }

    fn record_vtable(
        &mut self,
        trait_def: DefinitionId,
        vtable: &mires_object::jir::semantic::VtableBody,
        interns: &Interns,
        table: &BTreeMap<JsName, LinkItem>,
        is_audited: bool,
    ) {
        if is_audited {
            self.audited_traits.insert(trait_def);
        } else {
            self.unaudited_traits.insert(trait_def);
        }
        for (idx, method) in vtable.methods.iter().enumerate() {
            let slot = 3u32 + idx as u32;
            match method {
                VtableMethod::Method(r) => {
                    let sig_key = interns
                        .str(r.link_name)
                        .and_then(|s| table.get(s))
                        .and_then(|item| {
                            let fn_sig = item.jir.fn_signature()?;
                            let fn_interns = item.jir.interns()?;
                            unpack_vtable_method_sig_key(fn_sig, &fn_interns.types)
                        });
                    if is_audited {
                        if let Some(key) = sig_key {
                            self.audited_slot_sigs
                                .entry((trait_def, slot))
                                .or_default()
                                .insert(key);
                        }
                    } else if let Some(key) = sig_key {
                        self.unaudited_slot_sigs
                            .entry((trait_def, slot))
                            .or_default()
                            .insert(key);
                    } else {
                        self.all_unaudited_slots.insert((trait_def, slot));
                    }
                }
                VtableMethod::TraitVPtr(_) => {
                    if !is_audited {
                        self.all_unaudited_slots.insert((trait_def, slot));
                    }
                }
                VtableMethod::Vacant => {}
            }
        }
    }

    fn is_virtual_call_audited(
        &self,
        types: &TypeTable,
        receiver: TypeId,
        slot: u32,
        args: &[ValueId],
        res_ty: Option<TypeId>,
        val_ty: impl Fn(ValueId) -> Option<TypeId>,
    ) -> bool {
        let Some(trait_def) = virtual_receiver_principal(types, receiver) else {
            return false;
        };
        if self.has_opaque_vtable || self.opaque_unaudited_traits.contains(&trait_def) {
            return false;
        }
        if !self.audited_traits.contains(&trait_def) {
            return false;
        }
        if !self.unaudited_traits.contains(&trait_def) {
            return true;
        }
        if slot < 3 || self.all_unaudited_slots.contains(&(trait_def, slot)) {
            return false;
        }
        if args.is_empty() {
            return false;
        }
        let mut arg_tys = Vec::with_capacity(args.len().saturating_sub(1));
        for &arg in &args[1..] {
            let Some(ty) = val_ty(arg) else {
                return false;
            };
            arg_tys.push(types.peeled(ty));
        }
        let ret_ty = res_ty
            .filter(|&t| !types.is_zst(t))
            .map(|t| types.peeled(t));
        let key = VirtualMethodSigKey { arg_tys, ret_ty };
        let has_audited = self
            .audited_slot_sigs
            .get(&(trait_def, slot))
            .is_some_and(|set| set.contains(&key));
        let has_unaudited = self
            .unaudited_slot_sigs
            .get(&(trait_def, slot))
            .is_some_and(|set| set.contains(&key));
        has_audited && !has_unaudited
    }
}

fn fn_ptr_target_is_safe_map_op(info: &SupportedMapItem) -> bool {
    matches!(
        info.op,
        CollectionItemOp::Basic(
            MapOp::New
                | MapOp::WithCapacity
                | MapOp::WithHasher
                | MapOp::WithCapacityAndHasher
                | MapOp::FromIter
                | MapOp::Clone
                | MapOp::Len
                | MapOp::IsEmpty
                | MapOp::Clear
                | MapOp::ContainsKey
                | MapOp::Insert
                | MapOp::Remove
                | MapOp::RemoveEntry
                | MapOp::Iter
                | MapOp::Keys
                | MapOp::Values
                | MapOp::IntoIter
                | MapOp::IntoKeys
                | MapOp::IntoValues
                | MapOp::Reserve
                | MapOp::ShrinkToFit
                | MapOp::ShrinkTo
                | MapOp::Drop
        )
    )
}

fn is_audited_fn_ptr_target_for_ctx(ctx: &AuditReachContext<'_>, target_str: &str) -> bool {
    if !ctx.item_is_audited_callable(target_str) {
        return false;
    }
    // Admit non-ref-yielding native collection constructors/ops (e.g. `HashMap::new` /
    // `HashMap::default` passed to `LazyLock::new` or `Option::unwrap_or_else`) while still
    // rejecting value-ref or mut-handle ops (`Get`, `GetKeyValue`, `GetMut`, `Entry`, `IterMut`,
    // `ValuesMut`, `Retain`, etc.) so indirect calls cannot bypass escape/handle tracking.
    ctx.supported_map_items
        .get(target_str)
        .is_none_or(fn_ptr_target_is_safe_map_op)
}

struct FnPtrFuncAuditor<'a> {
    ctx: &'a AuditReachContext<'a>,
    virtual_audit: &'a VirtualTraitAudit,
    pure_ptr_helpers: &'a BTreeMap<JsName, PurePtrHelper>,
    safe_pure_cast_helpers: &'a BTreeSet<JsName>,
    out: &'a mut FnPtrAudit,
    subtype_edges: &'a mut BTreeMap<FnPtrKey, BTreeSet<FnPtrKey>>,
}

struct FnPtrFuncCx<'a> {
    item_name: &'a str,
    is_alloc_backing: bool,
    func: &'a Func,
    interns: &'a Interns,
    lazy_uses: Option<FuncUses<'a>>,
    lazy_def_map: Option<Vec<Option<&'a OpKind>>>,
}

impl<'a> FnPtrFuncCx<'a> {
    fn uses_and_defs(&mut self) -> (&FuncUses<'a>, &[Option<&'a OpKind>]) {
        if self.lazy_uses.is_none() {
            self.lazy_uses = Some(FuncUses::build(self.func));
        }
        if self.lazy_def_map.is_none() {
            let mut def_map = vec![None; self.func.values.len()];
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    if let Some(res) = op.result {
                        if let Some(slot) = def_map.get_mut(res.0 as usize) {
                            *slot = Some(&op.kind);
                        }
                    }
                }
            }
            self.lazy_def_map = Some(def_map);
        }
        (
            self.lazy_uses.as_ref().expect("initialized above"),
            self.lazy_def_map.as_deref().expect("initialized above"),
        )
    }
}

impl FnPtrFuncAuditor<'_> {
    fn is_audited_fn_ptr_target(&self, target_str: &str) -> bool {
        is_audited_fn_ptr_target_for_ctx(self.ctx, target_str)
    }

    fn audit_const_tree(&mut self, tree: &ConstTree, ty: TypeId, interns: &Interns) {
        FnPtrConstAuditor {
            ctx: self.ctx,
            types: &interns.types,
            interns,
            out: self.out,
        }
        .audit(tree, ty, 0);
    }

    fn is_non_forging_ptr_or_transmute_cast(
        &self,
        fcx: &mut FnPtrFuncCx<'_>,
        op: &Op,
        kind: &CastKind,
        from: TypeId,
        to: TypeId,
    ) -> bool {
        let types = &fcx.interns.types;
        if is_same_pointee_fn_ptr_cast(types, from, to) {
            return true;
        }
        if matches!(kind, CastKind::Transmute)
            && is_identity_or_maybe_uninit_fn_ptr_transmute(types, from, to)
        {
            return true;
        }
        if fcx.is_alloc_backing
            && matches!(kind, CastKind::PtrToPtr)
            && is_alloc_u8_fn_ptr_cast(types, from, to)
        {
            return true;
        }
        if self.safe_pure_cast_helpers.contains(fcx.item_name)
            && ptr_pointee_unpeeled(types, from).is_some()
        {
            return true;
        }
        if !ty_contains_fn_ptr(types, from) && !ty_contains_fn_ptr(types, to) {
            return true;
        }
        let Some(_) = op.result else {
            return false;
        };
        let empty_iters = BTreeMap::new();
        let func = fcx.func;
        let interns = fcx.interns;
        let (uses, def_map) = fcx.uses_and_defs();
        if matches!(kind, CastKind::Transmute)
            && ptr_pointee_unpeeled(types, from).is_some()
            && is_int_type(types, to)
            && is_null_check_ptr_cast(func, types, uses, def_map, op, &empty_iters)
        {
            return true;
        }
        if matches!(kind, CastKind::PtrToPtr)
            && ptr_pointee_unpeeled(types, to)
                .is_some_and(|pt| types.is_zst(pt) || types.byte_element(types.peeled(pt)))
            && is_zst_ptr_sentinel_cast(
                SentinelPtrCx {
                    func,
                    types,
                    interns,
                    uses,
                    def_map,
                    pure_ptr_helpers: self.pure_ptr_helpers,
                    active_iter_types: &empty_iters,
                },
                op,
            )
        {
            return true;
        }
        if ptr_pointee_unpeeled(types, to).is_some_and(|pt| types.byte_element(types.peeled(pt)))
            && is_typed_dealloc_raw_ptr_cast(
                DeallocPtrCx {
                    table: self.ctx.table,
                    func,
                    types,
                    interns,
                    uses,
                    pure_ptr_helpers: self.pure_ptr_helpers,
                },
                op,
                &empty_iters,
            )
        {
            return true;
        }
        false
    }

    fn audit_op(&mut self, fcx: &mut FnPtrFuncCx<'_>, op: &Op) {
        let func = fcx.func;
        let interns = fcx.interns;
        let types = &interns.types;
        let val_ty = |v: ValueId| func.values.get(v).map(|d| d.ty);
        let res_ty = op.result.and_then(val_ty);
        let taint_args_and_res = |args: &[ValueId], unaudited: &mut BTreeSet<FnPtrKey>| {
            for &a in args {
                if let Some(ty) = val_ty(a) {
                    collect_fn_ptrs_in_ty(types, interns, ty, unaudited);
                }
            }
            if let Some(ty) = res_ty {
                collect_fn_ptrs_in_ty(types, interns, ty, unaudited);
            }
        };
        match &op.kind {
            OpKind::Const(tree) => {
                if let Some(ty) = res_ty {
                    self.audit_const_tree(tree, ty, interns);
                }
            }
            OpKind::Cast { kind, from, to, .. } => match kind {
                CastKind::PointerCoercion => {
                    if let Some(to_key) = fn_ptr_key_of(types, interns, *to) {
                        if let Some(from_key) = fn_ptr_key_of(types, interns, *from) {
                            if from_key != to_key {
                                self.subtype_edges
                                    .entry(from_key)
                                    .or_default()
                                    .insert(to_key);
                            }
                        } else {
                            let target_ok = match types.get(types.peeled(*from)).map(|d| &d.kind) {
                                Some(
                                    TypeKind::FnDef {
                                        instance: Some(r), ..
                                    }
                                    | TypeKind::Closure {
                                        fn_pointer_shim: Some(r),
                                        ..
                                    },
                                ) => interns
                                    .str(r.link_name)
                                    .is_some_and(|s| self.is_audited_fn_ptr_target(s)),
                                _ => false,
                            };
                            if !target_ok {
                                self.out.unaudited.insert(to_key);
                                collect_fn_ptrs_in_ty(types, interns, *to, &mut self.out.unaudited);
                            }
                        }
                    }
                }
                CastKind::Subtype => {
                    record_subtype_fn_ptr_edges(
                        types,
                        interns,
                        *from,
                        *to,
                        self.subtype_edges,
                        &mut self.out.unaudited,
                        0,
                    );
                }
                CastKind::FnPtrToPtr => {
                    // Converting `fn(...)` to `*const ()` (e.g. `PartialEq`/`Hash`/`fn_addr_eq`)
                    // reads the pointer without forging any `FnPtr`; transmuting `*const ()` back
                    // into a `FnPtr` is caught by `CastKind::Transmute`.
                    collect_fn_ptrs_in_ty(types, interns, *to, &mut self.out.unaudited);
                }
                CastKind::Transmute | CastKind::PtrToPtr => {
                    if !self.is_non_forging_ptr_or_transmute_cast(fcx, op, kind, *from, *to) {
                        collect_fn_ptrs_in_ty(types, interns, *from, &mut self.out.unaudited);
                        collect_fn_ptrs_in_ty(types, interns, *to, &mut self.out.unaudited);
                    }
                }
                CastKind::PointerWithExposedProvenance => {
                    collect_fn_ptrs_in_ty(types, interns, *from, &mut self.out.unaudited);
                    collect_fn_ptrs_in_ty(types, interns, *to, &mut self.out.unaudited);
                }
                // Scalar casts, pointer-to-int provenance exposure, and dyn upcasts
                // cannot synthesize a `FnPtr`.
                CastKind::PointerExposeProvenance
                | CastKind::IntToInt
                | CastKind::FloatToInt
                | CastKind::FloatToFloat
                | CastKind::IntToFloat
                | CastKind::DynUpcast { .. } => {}
            },
            OpKind::Intrinsic {
                name: iname,
                types: targs,
                args,
                ..
            } => {
                if IntrinsicId::from_interns(interns, *iname).is_transmute() {
                    let is_safe_transmute = args.len() == 1
                        && (targs.is_empty() || targs.len() == 2)
                        && val_ty(args[0]).zip(res_ty).is_some_and(|(s, d)| {
                            (is_same_pointee_fn_ptr_cast(types, s, d)
                                || is_identity_or_maybe_uninit_fn_ptr_transmute(types, s, d))
                                && (targs.len() != 2
                                    || is_same_pointee_fn_ptr_cast(types, targs[0], targs[1])
                                    || is_identity_or_maybe_uninit_fn_ptr_transmute(
                                        types, targs[0], targs[1],
                                    ))
                        });
                    if !is_safe_transmute {
                        for &ty in targs {
                            collect_fn_ptrs_in_ty(types, interns, ty, &mut self.out.unaudited);
                        }
                        taint_args_and_res(args, &mut self.out.unaudited);
                    }
                }
            }
            OpKind::Host { payload, args, .. } => {
                if !is_opaque_closure_host_payload(interns, payload) {
                    taint_args_and_res(args, &mut self.out.unaudited);
                }
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                let taints_fn_ptrs = if semantic.is_host() {
                    !semantic
                        .host_payload()
                        .is_some_and(|p| is_opaque_closure_host_payload(interns, p))
                } else {
                    match callee {
                        RCallee::Foreign { .. } | RCallee::Runtime { .. } => true,
                        RCallee::Direct { link_name, .. } => !interns
                            .str(*link_name)
                            .is_some_and(|s| self.ctx.item_is_audited_callable(s)),
                        RCallee::Virtual { slot, receiver } => !self
                            .virtual_audit
                            .is_virtual_call_audited(types, *receiver, *slot, args, res_ty, val_ty),
                        RCallee::Indirect { .. } | RCallee::Nop => false,
                    }
                };
                if taints_fn_ptrs {
                    taint_args_and_res(args, &mut self.out.unaudited);
                }
            }
            // Fail closed if an ABI-flattened spill register carries a `FnPtr`.
            OpKind::SpillRead(_) => {
                if let Some(ty) = res_ty {
                    collect_fn_ptrs_in_ty(types, interns, ty, &mut self.out.unaudited);
                }
            }
            OpKind::SpillWrite { v, .. } => {
                if let Some(ty) = val_ty(*v) {
                    collect_fn_ptrs_in_ty(types, interns, ty, &mut self.out.unaudited);
                }
            }
            // Data-moving, structural, arithmetic, and map ops only propagate already
            // materialized `FnPtr` values without forging new targets.
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => {}
        }
    }
}

impl AuditReachContext<'_> {
    fn audit_fn_ptr_item(
        &self,
        name: &JsName,
        audited_vtable_names: &BTreeSet<JsName>,
        auditor: &mut FnPtrFuncAuditor<'_>,
    ) -> bool {
        let Some(item) = self.table.get(name) else {
            auditor.out.all_unaudited = true;
            return false;
        };
        // Weak `getrandom` fallback shims (`__getrandom_v03_custom` / `__getrandom_custom`)
        // only fill a byte buffer via `__rt.js_getrandom_bytes` and never create or touch any
        // `FnPtr`.
        if crate::link::compile::is_weak_getrandom_fallback(item) {
            return true;
        }
        let Some(interns) = item.jir.interns() else {
            if self.excluded_replaced_bodies.contains_key(name) {
                return true;
            }
            if matches!(
                item.kind,
                ItemKind::Fn | ItemKind::Static | ItemKind::Vtable
            ) {
                auditor.out.all_unaudited = true;
                return false;
            }
            return true;
        };
        let types = &interns.types;

        if item.linkage.is_exported() || item.linkage.is_root() {
            if let Some(body) = item.jir.body_ref() {
                if let Some(sig) = body.fn_signature() {
                    for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                        collect_fn_ptrs_in_ty(types, interns, ty, &mut auditor.out.unaudited);
                    }
                } else if let Some(st) = body.as_static() {
                    collect_fn_ptrs_in_ty(types, interns, st.ty, &mut auditor.out.unaudited);
                } else if let Some(vt) = body.as_vtable() {
                    collect_fn_ptrs_in_ty(types, interns, vt.concrete, &mut auditor.out.unaudited);
                }
            } else if let Some(&func) = self.ok_funcs.get(name.as_str()) {
                for &ty in func
                    .sig
                    .arguments
                    .iter()
                    .chain(std::iter::once(&func.sig.result))
                {
                    collect_fn_ptrs_in_ty(types, interns, ty, &mut auditor.out.unaudited);
                }
            }
        }

        if self.excluded_replaced_bodies.contains_key(name)
            || is_intercepted_blk_box_new_item(self.heap, item)
            || self
                .supported_map_items
                .get(name)
                .is_some_and(|info| info.is_active_in(self.active_maps, self.active_iter_types))
            || crate::analysis::heap::is_dead_native_hook_item(self.heap, item)
            || crate::analysis::heap::native_vec_drop_glue_elem(self.heap, item).is_some()
            || audited_vtable_names.contains(name)
        {
            return true;
        }

        let Some(&func) = self.ok_funcs.get(name.as_str()) else {
            match item.jir.body() {
                Some(Body::Static(st)) => auditor.audit_const_tree(&st.init, st.ty, interns),
                Some(Body::Vtable(vt)) => {
                    collect_fn_ptrs_in_ty(types, interns, vt.concrete, &mut auditor.out.unaudited);
                }
                Some(Body::Function(fn_body)) => {
                    for &ty in fn_body
                        .signature
                        .arguments
                        .iter()
                        .chain(std::iter::once(&fn_body.signature.result))
                        .chain(fn_body.locals.iter().map(|l| &l.ty))
                    {
                        collect_fn_ptrs_in_ty(types, interns, ty, &mut auditor.out.unaudited);
                    }
                }
                None => match item.kind {
                    ItemKind::Vtable => {
                        if let Some(mires_object::jir::summary::ThinSummaryKind::Vtable(tv)) =
                            item.jir.summary().and_then(|s| s.thin()).map(|t| &t.kind)
                        {
                            collect_fn_ptrs_in_ty(
                                types,
                                interns,
                                tv.concrete,
                                &mut auditor.out.unaudited,
                            );
                        } else {
                            auditor.out.all_unaudited = true;
                            return false;
                        }
                    }
                    ItemKind::Fn | ItemKind::Static => {
                        auditor.out.all_unaudited = true;
                        return false;
                    }
                    ItemKind::Alloc | ItemKind::Const | ItemKind::Import => {}
                },
            }
            return true;
        };

        let reached = crate::analysis::byte_views::reachable_blocks(func, types);
        let mut fcx = FnPtrFuncCx {
            item_name: name.as_str(),
            is_alloc_backing: is_alloc_backing_storage_item(item, interns),
            func,
            interns,
            lazy_uses: None,
            lazy_def_map: None,
        };
        for (bi, block) in func.blocks.iter().enumerate() {
            if !reached.contains(&RBlockId(bi as u32)) {
                continue;
            }
            for op in block.all_ops() {
                auditor.audit_op(&mut fcx, op);
            }
        }
        true
    }

    fn compute_fn_ptr_audit(
        &self,
        audited_vtable_names: &BTreeSet<JsName>,
        virtual_audit: &VirtualTraitAudit,
        pure_ptr_helpers: &BTreeMap<JsName, PurePtrHelper>,
        safe_pure_cast_helpers: &BTreeSet<JsName>,
    ) -> FnPtrAudit {
        let mut out = FnPtrAudit::new_closed_world();
        let mut subtype_edges: BTreeMap<FnPtrKey, BTreeSet<FnPtrKey>> = BTreeMap::new();
        let workers = crate::par::num_threads();
        if workers <= 1 || self.reachable.len() < 64 {
            let mut auditor = FnPtrFuncAuditor {
                ctx: self,
                virtual_audit,
                pure_ptr_helpers,
                safe_pure_cast_helpers,
                out: &mut out,
                subtype_edges: &mut subtype_edges,
            };
            for name in self.reachable {
                if !self.audit_fn_ptr_item(name, audited_vtable_names, &mut auditor) {
                    return out;
                }
            }
        } else {
            let mut work: Vec<(&JsName, usize)> = self
                .reachable
                .iter()
                .map(|name| {
                    let w = self
                        .ok_funcs
                        .get(name.as_str())
                        .map_or(1, |f| f.blocks.iter().map(|b| b.plain_ops.len() + 2).sum());
                    (name, w)
                })
                .collect();
            work.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
            let n_chunks = (workers * 4).clamp(1, work.len());
            let mut chunks: Vec<Vec<&JsName>> = (0..n_chunks).map(|_| Vec::new()).collect();
            for (i, (name, _)) in work.into_iter().enumerate() {
                chunks[i % n_chunks].push(name);
            }
            let partials: Vec<(FnPtrAudit, BTreeMap<FnPtrKey, BTreeSet<FnPtrKey>>)> =
                crate::par::map(&chunks, |chunk| {
                    let mut local_out = FnPtrAudit::new_closed_world();
                    let mut local_edges: BTreeMap<FnPtrKey, BTreeSet<FnPtrKey>> = BTreeMap::new();
                    let mut auditor = FnPtrFuncAuditor {
                        ctx: self,
                        virtual_audit,
                        pure_ptr_helpers,
                        safe_pure_cast_helpers,
                        out: &mut local_out,
                        subtype_edges: &mut local_edges,
                    };
                    for &name in chunk {
                        if !self.audit_fn_ptr_item(name, audited_vtable_names, &mut auditor) {
                            break;
                        }
                    }
                    (local_out, local_edges)
                });
            for (partial_out, partial_edges) in partials {
                if partial_out.all_unaudited {
                    out.all_unaudited = true;
                    return out;
                }
                out.unaudited.extend(partial_out.unaudited);
                for (k, vs) in partial_edges {
                    subtype_edges.entry(k).or_default().extend(vs);
                }
            }
        }

        out.propagate_subtypes(&subtype_edges);
        out
    }
}

/// Builds a map from block parameters of single-predecessor blocks to their sole incoming edge arg.
fn build_single_pred_params(func: &Func) -> BTreeMap<ValueId, ValueId> {
    let n = func.blocks.len();
    let mut pred_count: Vec<u32> = vec![0; n];
    let mut single_edge: Vec<Option<(usize, usize)>> = vec![None; n];
    for (bi, block) in func.blocks.iter().enumerate() {
        for (ei, (target, _)) in block.term.edges().into_iter().enumerate() {
            let ti = target.0 as usize;
            if let Some(cnt) = pred_count.get_mut(ti) {
                *cnt = cnt.saturating_add(1);
                if *cnt == 1 {
                    single_edge[ti] = Some((bi, ei));
                } else {
                    single_edge[ti] = None;
                }
            }
        }
    }
    let mut out = BTreeMap::new();
    for (ti, edge) in single_edge.into_iter().enumerate() {
        let Some((src_bi, ei)) = edge else {
            continue;
        };
        let params = &func.blocks[RBlockId(ti as u32)].params;
        if params.is_empty() {
            continue;
        }
        let edges = func.blocks[RBlockId(src_bi as u32)].term.edges();
        if let Some((_, args)) = edges.get(ei) {
            for (&param, &arg) in params.iter().zip(args.iter()) {
                out.insert(param, arg);
            }
        }
    }
    out
}

fn collect_const_tree_fn_links<'a>(
    tree: &ConstTree,
    interns: &'a Interns,
    out: &mut BTreeSet<&'a str>,
) {
    match tree {
        ConstTree::Global {
            target: GlobalReference::Function(r),
            ..
        } => {
            if let Some(s) = interns.str(r.link_name) {
                out.insert(s);
            }
        }
        ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
            collect_const_tree_fn_links(inner, interns, out);
        }
        ConstTree::Aggregate(fields)
        | ConstTree::Variant { fields, .. }
        | ConstTree::Slice(fields)
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => {
            for f in fields {
                collect_const_tree_fn_links(f, interns, out);
            }
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. }
        | ConstTree::Global { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. } => {}
    }
}

/// Returns the single stored `ValueId` for `cell` when `cell` has exactly one `CellStore` across
/// `func` and no `RawView` or mutable `BorrowView` that could overwrite it behind a pointer.
fn single_immutable_cell_store(func: &Func, cell: mires_jir_ssa::repr::CellId) -> Option<ValueId> {
    let mut stored: Option<ValueId> = None;
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::CellStore { cell: c, v } = &op.kind {
                if *c == cell {
                    if stored.is_some() {
                        return None;
                    }
                    stored = Some(*v);
                }
            } else if matches!(
                &op.kind,
                OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } | OpKind::BorrowView {
                    root: Root::Cell(c),
                    mutable: true,
                    ..
                } if *c == cell
            ) {
                return None;
            }
        }
    }
    stored
}

/// Tier-A local constant-target resolution for `RCallee::Indirect { function, .. }`: traces
/// `function` through `Copy`/`Move`/`Cast(PointerCoercion|Subtype)`, single-predecessor block
/// parameters, `Deref(BorrowView(Value, []))`, and single-store local cells to a known constant
/// function symbol.
fn resolve_indirect_fn_target<'a>(
    func: &Func,
    types: &TypeTable,
    interns: &'a Interns,
    def_map: &[Option<&OpKind>],
    single_pred_params: &BTreeMap<ValueId, ValueId>,
    function: ValueId,
) -> Option<&'a str> {
    let mut cur = function;
    let mut visited = BTreeSet::new();
    for _ in 0..16 {
        if !visited.insert(cur) {
            return None;
        }
        if let Some(ty) = func.values.get(cur).map(|d| types.peeled(d.ty)) {
            if let Some(TypeKind::FnDef {
                instance: Some(r), ..
            }) = types.get(ty).map(|d| &d.kind)
            {
                return interns.str(r.link_name);
            }
        }
        match def_map.get(cur.0 as usize).copied().flatten() {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => {
                cur = *src;
            }
            Some(OpKind::Deref(ptr)) => match def_map.get(ptr.0 as usize).copied().flatten() {
                Some(OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                }) if path.is_empty() => {
                    cur = *src;
                }
                Some(OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    ..
                }) if path.is_empty() => {
                    cur = single_immutable_cell_store(func, *cell)?;
                }
                _ => return None,
            },
            Some(OpKind::CellLoad(cell)) => {
                cur = single_immutable_cell_store(func, *cell)?;
            }
            Some(OpKind::Cast {
                kind: CastKind::PointerCoercion | CastKind::Subtype,
                v,
                from,
                ..
            }) => match types.get(types.peeled(*from)).map(|d| &d.kind) {
                Some(
                    TypeKind::FnDef {
                        instance: Some(r), ..
                    }
                    | TypeKind::Closure {
                        fn_pointer_shim: Some(r),
                        ..
                    },
                ) => return interns.str(r.link_name),
                _ => cur = *v,
            },
            Some(OpKind::Const(ConstTree::Global {
                target: GlobalReference::Function(r),
                offset: 0,
            })) => {
                return interns.str(r.link_name);
            }
            None => {
                let &incoming = single_pred_params.get(&cur)?;
                cur = incoming;
            }
            _ => return None,
        }
    }
    None
}

/// Traces an indirect callee `ValueId` back to an entry-block parameter `(param_idx, derefed)`
/// (stepping through `Copy`/`Move`/`Cast(PointerCoercion|Subtype)`, single-predecessor block
/// params, single-store cells, and at most one `Deref` for `&mut F` forwarding shims like
/// `core::ops::function::impls::impl_4::call_once`).
fn trace_indirect_fn_to_entry_param(
    func: &Func,
    def_map: &[Option<&OpKind>],
    single_pred_params: &BTreeMap<ValueId, ValueId>,
    function: ValueId,
) -> Option<(usize, bool)> {
    let entry_params = &func.blocks.first()?.params;
    let mut cur = function;
    let mut derefed = false;
    let mut visited = BTreeSet::new();
    for _ in 0..16 {
        if !visited.insert(cur) {
            return None;
        }
        if let Some(p_idx) = entry_params.iter().position(|&p| p == cur) {
            return Some((p_idx, derefed));
        }
        match def_map.get(cur.0 as usize).copied().flatten() {
            Some(
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::PointerCoercion | CastKind::Subtype,
                    v: src,
                    ..
                },
            ) => {
                cur = *src;
            }
            Some(OpKind::CellLoad(cell)) => {
                cur = single_immutable_cell_store(func, *cell)?;
            }
            Some(OpKind::Deref(ptr)) if !derefed => {
                derefed = true;
                cur = *ptr;
            }
            None => {
                let &incoming = single_pred_params.get(&cur)?;
                cur = incoming;
            }
            _ => return None,
        }
    }
    None
}

/// Whole-program direct-call index for sound interprocedural Tier-A indirect-call resolution on
/// non-exported, non-address-taken forwarding shims (e.g. `FnOnce::call_once`, `impl_4::call_once`,
/// `OnceLock::init_slow`).
#[derive(Default)]
pub(super) struct ForwardingShimIndex {
    /// True when any reachable non-weak bodyless `ItemKind::Fn` exists, disabling closed-world
    /// forwarding-shim resolution globally.
    all_open: bool,
    /// Items that may be invoked indirectly, externally, via vtables, or from declined/bodyless
    /// callers, so their callers are NOT closed-world enumerated.
    open_items: BTreeSet<JsName>,
    /// `(caller_name, args)` for every direct call to `callee_name` from a reachable lowered func.
    direct_callers: BTreeMap<JsName, Vec<(JsName, Vec<ValueId>)>>,
}

impl ForwardingShimIndex {
    fn build(ctx: &AuditReachContext<'_>) -> Self {
        let mut idx = Self::default();
        for name in ctx.reachable {
            let Some(item) = ctx.table.get(name) else {
                continue;
            };
            if item.linkage.is_exported() || item.linkage.is_root() {
                idx.open_items.insert(name.clone());
            }
            if crate::link::compile::is_weak_getrandom_fallback(item) {
                continue;
            }
            let Some(interns) = item.jir.interns() else {
                if ctx.excluded_replaced_bodies.contains_key(name) {
                    continue;
                }
                if item.kind == crate::item::ItemKind::Fn {
                    idx.all_open = true;
                    return idx;
                }
                for r in &item.refs {
                    idx.open_items.insert(r.clone());
                }
                continue;
            };
            if let Some(vtable) = item.jir.body().and_then(Body::as_vtable) {
                if let Some(drop_ref) = &vtable.drop_in_place {
                    if let Some(s) = interns.str(drop_ref.link_name) {
                        idx.open_items.insert(JsName::from(s));
                    }
                }
                for m in &vtable.methods {
                    if let VtableMethod::Method(r) = m {
                        if let Some(s) = interns.str(r.link_name) {
                            idx.open_items.insert(JsName::from(s));
                        }
                    }
                }
                continue;
            }
            if let Some(st) = item.jir.body().and_then(Body::as_static) {
                let mut fn_links = BTreeSet::new();
                collect_const_tree_fn_links(&st.init, interns, &mut fn_links);
                for s in fn_links {
                    idx.open_items.insert(JsName::from(s));
                }
                continue;
            }
            if ctx.excluded_replaced_bodies.contains_key(name)
                || crate::analysis::heap::is_dead_native_hook_item(ctx.heap, item)
                || is_intercepted_blk_box_new_item(ctx.heap, item)
                || crate::analysis::heap::native_vec_drop_glue_elem(ctx.heap, item).is_some()
            {
                continue;
            }
            if let Some(info) = ctx.supported_map_items.get(name) {
                if info.is_active_in(ctx.active_maps, ctx.active_iter_types)
                    && info.op != CollectionItemOp::Retain
                {
                    continue;
                }
            }
            let Some(&func) = ctx.ok_funcs.get(name.as_str()) else {
                if item.kind == ItemKind::Vtable {
                    if let Some(mires_object::jir::summary::ThinSummaryKind::Vtable(tv)) =
                        item.jir.summary().and_then(|s| s.thin()).map(|t| &t.kind)
                    {
                        for m in tv.methods.iter().flatten() {
                            idx.open_items.insert(m.clone());
                        }
                    }
                }
                for r in &item.refs {
                    idx.open_items.insert(r.clone());
                }
                continue;
            };
            let reached = crate::analysis::byte_views::reachable_blocks(func, &interns.types);
            for (bi, block) in func.blocks.iter().enumerate() {
                if !reached.contains(&RBlockId(bi as u32)) {
                    continue;
                }
                for op in block.all_ops() {
                    if let OpKind::Const(tree) = &op.kind {
                        let mut fn_links = BTreeSet::new();
                        collect_const_tree_fn_links(tree, interns, &mut fn_links);
                        for s in fn_links {
                            idx.open_items.insert(JsName::from(s));
                        }
                    } else if let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } = &op.kind
                    {
                        if let Some(callee_str) = interns.str(*link_name) {
                            idx.direct_callers
                                .entry(JsName::from(callee_str))
                                .or_default()
                                .push((name.clone(), args.clone()));
                        }
                    }
                }
            }
        }
        idx
    }

    /// Resolves every statically possible callee symbol passed to `(callee_name, param_idx,
    /// derefed)` across all reachable direct callers (up to `depth` forwarding hops). Returns
    /// `None` (fail closed) if `callee_name` is open (exported/address-taken/in-vtable/called by
    /// declined code), has zero callers, hits a cycle, or any caller passes an unresolved value.
    #[expect(
        clippy::too_many_arguments,
        reason = "recursive forwarding-shim target resolution threads shared audit context, callee/param, depth, and cycle/output sets"
    )]
    fn resolve_targets<'a>(
        &self,
        shared: &SharedFuncAudit<'a>,
        callee_name: &str,
        param_idx: usize,
        derefed: bool,
        depth: u32,
        visiting: &mut BTreeSet<String>,
        out: &mut BTreeSet<&'a str>,
    ) -> bool {
        if let Some(flag) = shared.used_forwarding_shims {
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if self.all_open
            || self.open_items.contains(callee_name)
            || !visiting.insert(callee_name.to_owned())
        {
            return false;
        }
        let Some(callers) = self.direct_callers.get(callee_name) else {
            visiting.remove(callee_name);
            return false;
        };
        if callers.is_empty() {
            visiting.remove(callee_name);
            return false;
        }
        let mut all_ok = true;
        for (caller_name, call_args) in callers {
            let Some(&arg_val) = call_args.get(param_idx) else {
                all_ok = false;
                break;
            };
            let (Some(caller_item), Some(caller_func)) = (
                shared.table.get(caller_name),
                (shared.lookup_func)(caller_name.as_str()),
            ) else {
                all_ok = false;
                break;
            };
            let Some(caller_interns) = caller_item.jir.interns() else {
                all_ok = false;
                break;
            };
            let caller_types = &caller_interns.types;
            let mut def_map: Vec<Option<&OpKind>> = vec![None; caller_func.values.len()];
            for block in &caller_func.blocks {
                for op in block.all_ops() {
                    if let Some(res) = op.result {
                        if let Some(slot) = def_map.get_mut(res.0 as usize) {
                            *slot = Some(&op.kind);
                        }
                    }
                }
            }
            let single_pred_params = build_single_pred_params(caller_func);

            // If `derefed`, peel `&f` / `&mut f` (`BorrowView([], Value|Cell)`) at the call site.
            let mut effective_arg = arg_val;
            let mut remaining_deref = derefed;
            if remaining_deref {
                let mut cur = arg_val;
                let mut seen = BTreeSet::new();
                for _ in 0..8 {
                    if !seen.insert(cur) {
                        break;
                    }
                    match def_map.get(cur.0 as usize).copied().flatten() {
                        Some(
                            OpKind::Copy(src)
                            | OpKind::Move(src)
                            | OpKind::Cast {
                                kind: CastKind::PointerCoercion | CastKind::Subtype,
                                v: src,
                                ..
                            },
                        ) => {
                            cur = *src;
                        }
                        Some(OpKind::BorrowView {
                            root: Root::Value(src),
                            path,
                            ..
                        }) if path.is_empty() => {
                            effective_arg = *src;
                            remaining_deref = false;
                            break;
                        }
                        Some(OpKind::BorrowView {
                            root: Root::Cell(cell),
                            path,
                            ..
                        }) if path.is_empty() => {
                            if let Some(stored) = single_immutable_cell_store(caller_func, *cell) {
                                effective_arg = stored;
                                remaining_deref = false;
                            }
                            break;
                        }
                        None => {
                            if let Some(&inc) = single_pred_params.get(&cur) {
                                cur = inc;
                            } else {
                                break;
                            }
                        }
                        _ => break,
                    }
                }
            }

            if !remaining_deref {
                if let Some(target_str) = resolve_indirect_fn_target(
                    caller_func,
                    caller_types,
                    caller_interns,
                    &def_map,
                    &single_pred_params,
                    effective_arg,
                ) {
                    out.insert(target_str);
                    continue;
                }
            }
            if depth > 0 {
                if let Some((next_p_idx, extra_deref)) = trace_indirect_fn_to_entry_param(
                    caller_func,
                    &def_map,
                    &single_pred_params,
                    effective_arg,
                ) {
                    if !(remaining_deref && extra_deref)
                        && self.resolve_targets(
                            shared,
                            caller_name.as_str(),
                            next_p_idx,
                            remaining_deref || extra_deref,
                            depth - 1,
                            visiting,
                            out,
                        )
                    {
                        continue;
                    }
                }
            }
            all_ok = false;
            break;
        }
        visiting.remove(callee_name);
        all_ok && !out.is_empty()
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "audit entry point orchestrates vtable, reachable-item, and identity-free ref passes over shared program tables"
)]
pub(super) fn audit_reachable_items<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    excluded_replaced_bodies: &BTreeMap<JsName, NativeBody>,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> TypeAudit {
    let ok_funcs: BTreeMap<&str, &Func> = funcs
        .iter()
        .filter_map(|(k, v)| v.as_ref().ok().map(|f| (k.as_str(), f.borrow())))
        .collect();
    let ctx = AuditReachContext {
        table,
        ok_funcs: &ok_funcs,
        reachable,
        heap,
        supported_map_items,
        active_maps,
        active_iter_types,
        excluded_replaced_bodies,
    };
    let mut audit = TypeAudit::default();
    let mut memo = AuditTypeMemo::default();
    let mut audited_vtables: BTreeSet<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>)> =
        BTreeSet::new();
    let mut audited_vtable_names: BTreeSet<JsName> = BTreeSet::new();
    let mut virtual_audit = VirtualTraitAudit::default();

    // Pass 0: audit every reachable vtable. A vtable passes only when its concrete type is
    // indirect (not an active iterator) and every method, drop glue, and supertrait vtable in its
    // entries is reachable and either an active native map op or an `Ok(Func)` audited below.
    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(body), Some(interns)) = (item.jir.body(), item.jir.interns()) else {
            // Fail closed on un-decoded (`SummaryOnly` / `Encoded`) reachable vtables: we cannot
            // verify their methods, drop glue, or supertraits, so virtual calls targeting that
            // trait (or any trait if the trait ref is unavailable) must not be treated as audited.
            if item.kind == ItemKind::Vtable {
                if let Some(mires_object::jir::summary::ThinSummaryKind::Vtable(tv)) =
                    item.jir.summary().and_then(|s| s.thin()).map(|t| &t.kind)
                {
                    if let Some(trait_def) = tv.trait_def() {
                        virtual_audit.unaudited_traits.insert(trait_def);
                        virtual_audit.opaque_unaudited_traits.insert(trait_def);
                    } else {
                        virtual_audit.has_opaque_vtable = true;
                    }
                } else {
                    virtual_audit.has_opaque_vtable = true;
                }
            }
            continue;
        };
        if let Some(vtable) = body.as_vtable() {
            let mut visited = BTreeSet::from([name.clone()]);
            if ctx.vtable_is_audited(name, &mut visited) {
                audited_vtable_names.insert(name.clone());
                audited_vtables.insert((vtable.concrete, vtable.trait_ref));
                audited_vtables.insert((interns.types.peeled(vtable.concrete), vtable.trait_ref));
                if let Some(trait_def) = vtable.trait_def() {
                    virtual_audit.record_vtable(trait_def, vtable, interns, table, true);
                }
                for method in &vtable.methods {
                    if let VtableMethod::Method(r) = method {
                        if let Some(info) = interns
                            .str(r.link_name)
                            .and_then(|s| supported_map_items.get(s))
                        {
                            if active_maps.contains(&info.map_ty) {
                                match info.op {
                                    CollectionItemOp::Basic(
                                        MapOp::GetMut
                                        | MapOp::Entry
                                        | MapOp::IterMut
                                        | MapOp::ValuesMut,
                                    )
                                    | CollectionItemOp::BTreeExt(
                                        BTreeExtOp::IterMut
                                        | BTreeExtOp::ValuesMut
                                        | BTreeExtOp::RangeMut
                                        | BTreeExtOp::FirstEntry
                                        | BTreeExtOp::LastEntry,
                                    )
                                    | CollectionItemOp::Retain => {
                                        if info.kind != NativeCollectionKind::StdHashSet {
                                            audit.maps_with_mut_handle.insert(info.map_ty);
                                        }
                                    }
                                    CollectionItemOp::HashAux(HashAuxOp::IterNext(
                                        HashIterFamily::MapValues,
                                    )) => {
                                        audit.maps_with_get_identity.insert(info.map_ty);
                                        audit
                                            .maps_with_tier2_values_reuse_unsafe
                                            .insert(info.map_ty);
                                    }
                                    CollectionItemOp::Basic(MapOp::Values)
                                    | CollectionItemOp::HashAux(
                                        HashAuxOp::IterSizeHint(HashIterFamily::MapValues)
                                        | HashAuxOp::IterLen(HashIterFamily::MapValues)
                                        | HashAuxOp::IterClone(HashIterFamily::MapValues)
                                        | HashAuxOp::IterDefault(HashIterFamily::MapValues)
                                        | HashAuxOp::IterDrop(HashIterFamily::MapValues),
                                    ) => {
                                        audit
                                            .maps_with_tier2_values_reuse_unsafe
                                            .insert(info.map_ty);
                                    }
                                    CollectionItemOp::Basic(MapOp::Get | MapOp::GetKeyValue)
                                    | CollectionItemOp::BTreeExt(
                                        BTreeExtOp::FirstKeyValue
                                        | BTreeExtOp::LastKeyValue
                                        | BTreeExtOp::IterNext(BTreeExtIterFamily::Range)
                                        | BTreeExtOp::IterNextBack(BTreeExtIterFamily::Range),
                                    )
                                    | CollectionItemOp::HashAux(HashAuxOp::IterNext(
                                        HashIterFamily::HostIter | HashIterFamily::MapIter,
                                    )) => {
                                        audit.maps_with_get_identity.insert(info.map_ty);
                                    }
                                    CollectionItemOp::Basic(
                                        MapOp::New
                                        | MapOp::WithCapacity
                                        | MapOp::WithHasher
                                        | MapOp::WithCapacityAndHasher
                                        | MapOp::FromIter
                                        | MapOp::Clone
                                        | MapOp::Len
                                        | MapOp::IsEmpty
                                        | MapOp::Clear
                                        | MapOp::ContainsKey
                                        | MapOp::Insert
                                        | MapOp::Remove
                                        | MapOp::RemoveEntry
                                        | MapOp::Iter
                                        | MapOp::Keys
                                        | MapOp::IntoIter
                                        | MapOp::IntoKeys
                                        | MapOp::IntoValues
                                        | MapOp::Reserve
                                        | MapOp::ShrinkToFit
                                        | MapOp::ShrinkTo
                                        | MapOp::Drop,
                                    )
                                    | CollectionItemOp::BTreeOrdered(_)
                                    | CollectionItemOp::BTreeExt(
                                        BTreeExtOp::PopFirst
                                        | BTreeExtOp::PopLast
                                        | BTreeExtOp::IntoKeys
                                        | BTreeExtOp::IntoValues
                                        | BTreeExtOp::Range
                                        | BTreeExtOp::IterNext(
                                            BTreeExtIterFamily::IterMut
                                            | BTreeExtIterFamily::ValuesMut
                                            | BTreeExtIterFamily::IntoKeys
                                            | BTreeExtIterFamily::IntoValues
                                            | BTreeExtIterFamily::RangeMut,
                                        )
                                        | BTreeExtOp::IterNextBack(
                                            BTreeExtIterFamily::IterMut
                                            | BTreeExtIterFamily::ValuesMut
                                            | BTreeExtIterFamily::IntoKeys
                                            | BTreeExtIterFamily::IntoValues
                                            | BTreeExtIterFamily::RangeMut,
                                        )
                                        | BTreeExtOp::IterSizeHint(_)
                                        | BTreeExtOp::IterLen(_)
                                        | BTreeExtOp::IterClone(_)
                                        | BTreeExtOp::IterDefault(_)
                                        | BTreeExtOp::IterDrop(_),
                                    )
                                    | CollectionItemOp::HashAux(
                                        HashAuxOp::OccupiedKey
                                        | HashAuxOp::OccupiedGet
                                        | HashAuxOp::OccupiedGetMut
                                        | HashAuxOp::OccupiedIntoMut
                                        | HashAuxOp::OccupiedInsert
                                        | HashAuxOp::OccupiedRemove
                                        | HashAuxOp::OccupiedRemoveEntry
                                        | HashAuxOp::VacantKey
                                        | HashAuxOp::VacantIntoKey
                                        | HashAuxOp::VacantInsert
                                        | HashAuxOp::VacantInsertEntry
                                        | HashAuxOp::VacantDrop
                                        | HashAuxOp::IterNext(
                                            HashIterFamily::HostIterMut
                                            | HashIterFamily::HostKeys
                                            | HashIterFamily::MapIterMut
                                            | HashIterFamily::MapKeys
                                            | HashIterFamily::MapValuesMut
                                            | HashIterFamily::MapIntoIter
                                            | HashIterFamily::MapIntoKeys
                                            | HashIterFamily::MapIntoValues
                                            | HashIterFamily::SetIter
                                            | HashIterFamily::SetIntoIter,
                                        )
                                        | HashAuxOp::IterSizeHint(_)
                                        | HashAuxOp::IterLen(_)
                                        | HashAuxOp::IterClone(_)
                                        | HashAuxOp::IterDefault(_)
                                        | HashAuxOp::IterDrop(_),
                                    ) => {}
                                }
                            }
                        }
                    }
                }
            } else if let Some(trait_def) = vtable.trait_def() {
                virtual_audit.record_vtable(trait_def, vtable, interns, table, false);
            }
        }
    }

    let (pure_ptr_helpers, safe_pure_cast_helpers, safe_raw_view_helpers) =
        ctx.compute_pure_ptr_helpers();
    let fn_ptr_audit = ctx.compute_fn_ptr_audit(
        &audited_vtable_names,
        &virtual_audit,
        &pure_ptr_helpers,
        &safe_pure_cast_helpers,
    );
    let forwarding_shims = ForwardingShimIndex::build(&ctx);

    let core_crate_id = table.values().find_map(|item| {
        let id = item.jir.body_item_id()?;
        let interns = item.jir.interns()?;
        let (crate_name, _) = semantic_ops::item_origin_info(item, interns);
        (crate_name == "core").then_some(id.definition.crate_id)
    });
    let is_audited_fn = |target_str: &str| {
        if excluded_replaced_bodies.contains_key(target_str) {
            return true;
        }
        if table.get(target_str).is_some_and(|item| {
            crate::analysis::heap::is_dead_native_hook_item(heap, item)
                || is_intercepted_blk_box_new_item(heap, item)
                || crate::analysis::heap::native_vec_drop_glue_elem(heap, item).is_some()
        }) {
            return true;
        }
        let Some(target) = reachable.get(target_str) else {
            return false;
        };
        if supported_map_items
            .get(target)
            .is_some_and(|info| info.is_active_in(active_maps, active_iter_types))
        {
            return true;
        }
        ok_funcs.contains_key(target.as_str())
    };
    let lookup_func = |target_str: &str| ok_funcs.get(target_str).copied();
    let shared_func_audit = SharedFuncAudit {
        table,
        core_crate_id,
        supported_map_items,
        excluded_replaced_bodies,
        active_maps,
        active_iter_types,
        audited_vtables: &audited_vtables,
        virtual_audit: &virtual_audit,
        fn_ptr_audit: &fn_ptr_audit,
        forwarding_shims: &forwarding_shims,
        used_forwarding_shims: None,
        pure_ptr_helpers: &pure_ptr_helpers,
        safe_pure_cast_helpers: &safe_pure_cast_helpers,
        safe_raw_view_helpers: &safe_raw_view_helpers,
        is_audited_fn: &is_audited_fn,
        lookup_func: &lookup_func,
    };

    let mut func_work: Vec<(&JsName, &LinkItem, &Interns, &Func)> = Vec::new();
    for name in reachable {
        let Some(item) = table.get(name) else {
            audit.disqualified_maps.extend(active_maps.iter().copied());
            audit.all_boxes_disqualified = true;
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            if !excluded_replaced_bodies.contains_key(name)
                && !crate::link::compile::is_weak_getrandom_fallback(item)
                && !matches!(
                    item.kind,
                    ItemKind::Alloc | ItemKind::Const | ItemKind::Import
                )
            {
                audit.disqualified_maps.extend(active_maps.iter().copied());
                audit.all_boxes_disqualified = true;
            }
            continue;
        };
        let types = &interns.types;

        // Exported / root functions cannot change their ABI for native collections / iterators or
        // escape `Box` to host.
        if item.linkage.is_exported() || item.linkage.is_root() {
            let mut record_ty = |ty: TypeId| {
                memo.collect_collections(types, ty, &mut audit.disqualified_maps);
                memo.collect_iter_maps_with_adt_args(
                    types,
                    ty,
                    active_iter_types,
                    &mut audit.disqualified_maps,
                );
            };
            if let Some(body) = item.jir.body_ref() {
                if let Some(sig) = body.fn_signature() {
                    for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                        record_ty(ty);
                    }
                } else if let Some(static_body) = body.as_static() {
                    record_ty(static_body.ty);
                } else if let Some(vtable) = body.as_vtable() {
                    record_ty(vtable.concrete);
                }
            } else if let Some(&func) = ok_funcs.get(name.as_str()) {
                for &ty in func
                    .sig
                    .arguments
                    .iter()
                    .chain(std::iter::once(&func.sig.result))
                {
                    record_ty(ty);
                }
            }
        }

        // `Box::into_raw` / `Box::from_raw` / `Box::leak` disqualifies that `Box<T>`.
        if is_box_raw_provenance_item(item, interns) {
            if let Some(sig) = item.jir.fn_signature() {
                for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                    memo.collect_boxes(types, ty, &mut audit.disqualified_boxes);
                }
            }
        }

        // Active collection / iterator / `DropGlue` bodies, verified `excluded_replaced_bodies`
        // (e.g. `rc_cell`-replaced `Rc::drop`), and intercepted `NativeVec` drop bodies will be
        // replaced wholesale.
        if excluded_replaced_bodies.contains_key(name) {
            continue;
        }
        if let Some(info) = supported_map_items.get(name) {
            if info.is_active_in(active_maps, active_iter_types) {
                if info.aux_ty.is_none()
                    && (matches!(
                        info.op,
                        CollectionItemOp::Basic(MapOp::IterMut | MapOp::ValuesMut)
                            | CollectionItemOp::BTreeExt(
                                BTreeExtOp::IterMut
                                    | BTreeExtOp::ValuesMut
                                    | BTreeExtOp::RangeMut
                                    | BTreeExtOp::FirstEntry
                                    | BTreeExtOp::LastEntry
                            )
                    ) || (info.op == CollectionItemOp::Retain
                        && info.kind != NativeCollectionKind::StdHashSet))
                {
                    audit.maps_with_mut_handle.insert(info.map_ty);
                }
                continue;
            }
        }
        // Fail closed on any reachable non-supported method observing a `StdHashMap`/`StdHashSet`
        // hasher (e.g. `HashMap::hasher(&self) -> &S`, even when `S` is a ZST whose MIR body was
        // constant-folded to a dangling pointer with zero `Field`/`BorrowView` ops).
        if let Some(sig) = item.jir.fn_signature() {
            if let Some(&arg0) = sig.arguments.first() {
                if let Some((
                    kind @ (NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet),
                    map_ty,
                )) = map::deref_collection_kind(types, arg0)
                {
                    if active_maps.contains(&map_ty) {
                        let hasher_ty = types.get(map_ty).and_then(|d| {
                            if let TypeKind::Adt { args, .. } = &d.kind {
                                let idx = usize::from(kind == NativeCollectionKind::StdHashMap) + 1;
                                args.get(idx).copied()
                            } else {
                                None
                            }
                        });
                        let (_, item_path) = semantic_ops::item_origin_info(item, interns);
                        let returns_hasher = hasher_ty.is_some_and(|h_ty| {
                            let h_peeled = types.peeled(h_ty);
                            let res_peeled = types.peeled(sig.result);
                            let res_pointee =
                                ptr_pointee_unpeeled(types, sig.result).map(|pt| types.peeled(pt));
                            res_peeled == h_peeled || res_pointee == Some(h_peeled)
                        });
                        if returns_hasher || item_path.ends_with("::hasher") {
                            audit.disqualified_maps.insert(map_ty);
                        }
                    }
                }
            }
        }
        if crate::analysis::heap::is_dead_native_hook_item(heap, item)
            || is_intercepted_blk_box_new_item(heap, item)
            || crate::analysis::heap::native_vec_drop_glue_elem(heap, item).is_some()
        {
            continue;
        }
        if audited_vtable_names.contains(name) {
            continue;
        }

        // Unlowered/declined functions, statics, and unaudited vtables disqualify any collection /
        // iterator they touch — EXCEPT immutable statics whose `ConstTree` initializer carries no
        // runtime map/iter values (e.g. a fieldless enum variant or `Option::<BTreeMap>::None`).
        let Some(&func) = ok_funcs.get(name.as_str()) else {
            ctx.audit_non_func_or_declined_item(name, item, interns, &mut memo, &mut audit);
            continue;
        };

        func_work.push((name, item, interns, func));
    }

    let workers = crate::par::num_threads();
    if let (Some(cache), Some(d)) = (ram_cache, digests) {
        if !repr_debug() {
            use crate::link::thin_lto::stage2::post_o_cache::{combine_hash, CachedDepFnScan};
            use mires_object::jir::hash::{Hash128, Hasher128};

            let env_hash = {
                let mut h = Hasher128::new();
                h.write(b"mires.native_types.fn_env.v2\0");
                h.write(&d.universes_digest(reachable).to_bytes());
                h.write(&heap.content_digest().to_bytes());
                match core_crate_id {
                    Some(cid) => {
                        h.write(&[1]);
                        h.write(&cid.to_le_bytes());
                    }
                    None => h.write(&[0]),
                }
                h.write(&(active_maps.len() as u64).to_le_bytes());
                for &m in active_maps {
                    h.write(&m.0.to_le_bytes());
                }
                h.write(&(active_iter_types.len() as u64).to_le_bytes());
                for (&aux, owners) in active_iter_types {
                    h.write(&aux.0.to_le_bytes());
                    h.write(&(owners.len() as u64).to_le_bytes());
                    for &o in owners {
                        h.write(&o.0.to_le_bytes());
                    }
                }
                h.write(&(audited_vtables.len() as u64).to_le_bytes());
                for &(ty, def) in &audited_vtables {
                    h.write(&ty.0.to_le_bytes());
                    match def {
                        Some(key) => {
                            h.write(&[1]);
                            h.write(&key.def.crate_id.to_le_bytes());
                            h.write(&key.def.local_hash.to_le_bytes());
                            h.write(&key.args_hash.to_le_bytes());
                        }
                        None => h.write(&[0]),
                    }
                }
                virtual_audit.hash_into(&mut h);
                h.write(&[u8::from(fn_ptr_audit.all_unaudited)]);
                let hash_fn_ptr_key = |h: &mut Hasher128, k: &FnPtrKey| match k {
                    FnPtrKey::TypeId(t) => {
                        h.write(&[0]);
                        h.write(&t.0.to_le_bytes());
                    }
                    FnPtrKey::Sig {
                        abi,
                        inputs,
                        output,
                    } => {
                        h.write(&[1]);
                        match abi {
                            CanonicalSigAbi::Rust => h.write(&[0]),
                            CanonicalSigAbi::RustCall { spread_arity } => {
                                h.write(&[1]);
                                match spread_arity {
                                    Some(a) => {
                                        h.write(&[1]);
                                        h.write(&a.to_le_bytes());
                                    }
                                    None => h.write(&[0]),
                                }
                            }
                            CanonicalSigAbi::C => h.write(&[2]),
                            CanonicalSigAbi::Other(s) => {
                                h.write(&[3]);
                                h.write(&(s.len() as u64).to_le_bytes());
                                h.write(s.as_bytes());
                            }
                        }
                        h.write(&(inputs.len() as u64).to_le_bytes());
                        for &t in inputs {
                            h.write(&t.0.to_le_bytes());
                        }
                        h.write(&output.0.to_le_bytes());
                    }
                };
                h.write(&(fn_ptr_audit.unaudited.len() as u64).to_le_bytes());
                for k in &fn_ptr_audit.unaudited {
                    hash_fn_ptr_key(&mut h, k);
                }
                h.write(&(pure_ptr_helpers.len() as u64).to_le_bytes());
                for (name, kind) in &pure_ptr_helpers {
                    h.write(&(name.as_str().len() as u64).to_le_bytes());
                    h.write(name.as_str().as_bytes());
                    let tag = match kind {
                        PurePtrHelper::SamePointee => 0u8,
                        PurePtrHelper::TransparentRawView => 1,
                        PurePtrHelper::ToBytePtr => 2,
                        PurePtrHelper::ToZstPtr => 3,
                        PurePtrHelper::PtrToIntAddr => 4,
                        PurePtrHelper::SentinelPred => 5,
                    };
                    h.write(&[tag]);
                }
                h.write(&(safe_pure_cast_helpers.len() as u64).to_le_bytes());
                for name in &safe_pure_cast_helpers {
                    h.write(&(name.as_str().len() as u64).to_le_bytes());
                    h.write(name.as_str().as_bytes());
                }
                h.write(&(safe_raw_view_helpers.len() as u64).to_le_bytes());
                for name in &safe_raw_view_helpers {
                    h.write(&(name.as_str().len() as u64).to_le_bytes());
                    h.write(name.as_str().as_bytes());
                }
                h.write(&(excluded_replaced_bodies.len() as u64).to_le_bytes());
                for name in excluded_replaced_bodies.keys() {
                    h.write(&(name.as_str().len() as u64).to_le_bytes());
                    h.write(name.as_str().as_bytes());
                }
                for (name, info) in supported_map_items {
                    if info.is_active_in(active_maps, active_iter_types) {
                        h.write(&[1]);
                        h.write(&(name.as_str().len() as u64).to_le_bytes());
                        h.write(name.as_str().as_bytes());
                        h.write(&info.map_ty.0.to_le_bytes());
                    }
                }
                h.write(&[0]);
                h.write(&(reachable.len() as u64).to_le_bytes());
                for name in reachable {
                    h.write(&(name.as_str().len() as u64).to_le_bytes());
                    h.write(name.as_str().as_bytes());
                    let is_ok = ok_funcs.contains_key(name.as_str());
                    h.write(&[u8::from(is_ok)]);
                    if let Some(item) = table.get(name) {
                        h.write(&(item.debug_path.len() as u64).to_le_bytes());
                        h.write(item.debug_path.as_bytes());
                        if let Some(sig) = item.jir.fn_signature() {
                            h.write(&[1]);
                            h.write(&(sig.arguments.len() as u64).to_le_bytes());
                            for &a in &sig.arguments {
                                h.write(&a.0.to_le_bytes());
                            }
                            h.write(&sig.result.0.to_le_bytes());
                        } else {
                            h.write(&[0]);
                        }
                    }
                }
                h.finish()
            };

            use crate::link::thin_lto::stage2::post_o_cache::CachedDelta;
            use std::sync::Arc;

            let keys: Vec<Option<Hash128>> = func_work
                .iter()
                .map(|&(name, _, _, _)| {
                    d.exact_of(name)
                        .map(|fh| combine_hash(b"mires.native_types.fn.v1\0", fh, env_hash))
                })
                .collect();
            let probe_keys: Vec<Hash128> = keys.iter().copied().flatten().collect();
            let cached_hits = cache.get_native_types_fn_batch(&probe_keys);
            let mut hit_iter = cached_hits.into_iter();
            let mut misses: Vec<(usize, Option<Hash128>)> = Vec::new();
            for (idx, key_opt) in keys.into_iter().enumerate() {
                let hit = key_opt.and_then(|_| hit_iter.next().flatten());
                match hit {
                    Some(CachedDelta::Empty) => {}
                    Some(CachedDelta::NonEmpty(entry)) if entry.deps_valid(&d.exact) => {
                        audit.merge_ref(&entry.value);
                    }
                    _ => {
                        misses.push((idx, key_opt));
                    }
                }
            }
            if !misses.is_empty() {
                let audit_chunk = |chunk: &[(usize, Option<Hash128>)]| {
                    let mut chunk_memo = AuditTypeMemo::default();
                    let mut chunk_audit = TypeAudit::default();
                    let mut chunk_cache: Vec<(Hash128, CachedDelta<CachedDepFnScan<TypeAudit>>)> =
                        Vec::with_capacity(chunk.len());
                    let recorded_deps = std::sync::Mutex::new(BTreeSet::<&str>::new());
                    let rec_lookup = |target_str: &str| {
                        if let Some((&k_str, &callee_func)) = ok_funcs.get_key_value(target_str) {
                            recorded_deps
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .insert(k_str);
                            Some(callee_func)
                        } else {
                            None
                        }
                    };
                    let used_forwarding = std::sync::atomic::AtomicBool::new(false);
                    let local_shared = SharedFuncAudit {
                        table,
                        core_crate_id,
                        supported_map_items,
                        excluded_replaced_bodies,
                        active_maps,
                        active_iter_types,
                        audited_vtables: &audited_vtables,
                        virtual_audit: &virtual_audit,
                        fn_ptr_audit: &fn_ptr_audit,
                        forwarding_shims: &forwarding_shims,
                        used_forwarding_shims: Some(&used_forwarding),
                        pure_ptr_helpers: &pure_ptr_helpers,
                        safe_pure_cast_helpers: &safe_pure_cast_helpers,
                        safe_raw_view_helpers: &safe_raw_view_helpers,
                        is_audited_fn: &is_audited_fn,
                        lookup_func: &rec_lookup,
                    };
                    for &(idx, key_opt) in chunk {
                        let (name, item, interns, func) = func_work[idx];
                        used_forwarding.store(false, std::sync::atomic::Ordering::Relaxed);
                        let mut local_audit = TypeAudit::default();
                        let item_role = AuditItemRole {
                            box_internal: is_box_constructor_or_drop(item, interns),
                            box_constructor: is_box_non_zeroed_constructor(item, interns),
                            alloc_backing_storage: is_alloc_backing_storage_item(item, interns),
                        };
                        NativeTypeAuditor::new(
                            name.as_str(),
                            &local_shared,
                            func,
                            interns,
                            item_role,
                            &mut chunk_memo,
                            &mut local_audit,
                        )
                        .audit();
                        let deps = std::mem::take(
                            &mut *recorded_deps
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner),
                        );
                        let touched_forwarding =
                            used_forwarding.load(std::sync::atomic::Ordering::Relaxed);
                        let is_empty = local_audit.is_empty();
                        if !is_empty {
                            chunk_audit.merge_ref(&local_audit);
                        }
                        if let Some(k) = key_opt {
                            if touched_forwarding {
                                continue;
                            }
                            if is_empty && deps.is_empty() {
                                chunk_cache.push((k, CachedDelta::Empty));
                            } else {
                                let dep_pairs: Option<Vec<(JsName, Hash128)>> = deps
                                    .into_iter()
                                    .map(|dn_str| {
                                        let (jn, &dh) = d.exact.get_key_value(dn_str)?;
                                        Some((jn.clone(), dh))
                                    })
                                    .collect();
                                if let Some(dep_callees) = dep_pairs {
                                    chunk_cache.push((
                                        k,
                                        CachedDelta::NonEmpty(Arc::new(CachedDepFnScan {
                                            value: local_audit,
                                            dep_callees,
                                        })),
                                    ));
                                }
                            }
                        }
                    }
                    (chunk_audit, chunk_cache)
                };

                type NativeTypesChunkPartial = (
                    TypeAudit,
                    Vec<(Hash128, CachedDelta<CachedDepFnScan<TypeAudit>>)>,
                );
                let partials: Vec<NativeTypesChunkPartial> = if workers > 1 && misses.len() > 16 {
                    misses.sort_by(|a, b| {
                        let weight = |idx: usize| -> usize {
                            func_work[idx]
                                .3
                                .blocks
                                .iter()
                                .map(|blk| blk.plain_ops.len() + 2)
                                .sum()
                        };
                        weight(b.0)
                            .cmp(&weight(a.0))
                            .then_with(|| func_work[a.0].0.cmp(func_work[b.0].0))
                    });
                    let n_chunks = (workers * 4).clamp(1, misses.len());
                    let mut chunks: Vec<Vec<(usize, Option<Hash128>)>> =
                        (0..n_chunks).map(|_| Vec::new()).collect();
                    for (i, entry) in misses.into_iter().enumerate() {
                        chunks[i % n_chunks].push(entry);
                    }
                    crate::par::map(&chunks, |chunk| audit_chunk(chunk))
                } else {
                    vec![audit_chunk(&misses)]
                };
                let mut to_insert: Vec<(Hash128, CachedDelta<CachedDepFnScan<TypeAudit>>)> =
                    Vec::new();
                for (part_audit, part_cache) in partials {
                    audit.merge(part_audit);
                    to_insert.extend(part_cache);
                }
                if !to_insert.is_empty() {
                    cache.insert_native_types_fn_batch(to_insert);
                }
            }
            return audit;
        }
    }
    if workers <= 1 || func_work.len() <= 1 {
        for (name, item, interns, func) in func_work {
            let item_role = AuditItemRole {
                box_internal: is_box_constructor_or_drop(item, interns),
                box_constructor: is_box_non_zeroed_constructor(item, interns),
                alloc_backing_storage: is_alloc_backing_storage_item(item, interns),
            };
            NativeTypeAuditor::new(
                name.as_str(),
                &shared_func_audit,
                func,
                interns,
                item_role,
                &mut memo,
                &mut audit,
            )
            .audit();
        }
    } else {
        // Pack functions into LPT-balanced chunks so each worker reuses one `AuditTypeMemo` and
        // merges one `TypeAudit` per chunk deterministically in chunk index order.
        func_work.sort_by(|a, b| {
            let weight =
                |f: &Func| -> usize { f.blocks.iter().map(|blk| blk.plain_ops.len() + 2).sum() };
            weight(b.3).cmp(&weight(a.3)).then_with(|| a.0.cmp(b.0))
        });
        let n_chunks = (workers * 4).clamp(1, func_work.len());
        let mut chunks: Vec<Vec<(&JsName, &LinkItem, &Interns, &Func)>> =
            (0..n_chunks).map(|_| Vec::new()).collect();
        for (i, entry) in func_work.into_iter().enumerate() {
            chunks[i % n_chunks].push(entry);
        }
        let partials = crate::par::map(&chunks, |chunk| {
            let mut local_memo = AuditTypeMemo::default();
            let mut local_audit = TypeAudit::default();
            for &(name, item, interns, func) in chunk {
                let item_role = AuditItemRole {
                    box_internal: is_box_constructor_or_drop(item, interns),
                    box_constructor: is_box_non_zeroed_constructor(item, interns),
                    alloc_backing_storage: is_alloc_backing_storage_item(item, interns),
                };
                NativeTypeAuditor::new(
                    name.as_str(),
                    &shared_func_audit,
                    func,
                    interns,
                    item_role,
                    &mut local_memo,
                    &mut local_audit,
                )
                .audit();
            }
            local_audit
        });
        for partial in partials {
            audit.merge(partial);
        }
    }

    refine_maps_with_get_identity_closed_world(
        table,
        funcs,
        reachable,
        heap,
        supported_map_items,
        active_maps,
        active_iter_types,
        excluded_replaced_bodies,
        &audited_vtable_names,
        &mut audit,
    );

    audit
}

/// True when `ty` transitively contains `&v_peeled`, `*const v_peeled`, or `*mut v_peeled`
/// (ignoring interior fields behind unrelated raw pointers).
fn ty_mentions_ref_or_ptr_to(types: &TypeTable, root_ty: TypeId, v_peeled: TypeId) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !seen.insert(ty) {
            continue;
        }
        let peeled = types.peeled(ty);
        let Some(desc) = types.get(peeled) else {
            return true;
        };
        match &desc.kind {
            TypeKind::Reference {
                pointee,
                mutable: false,
            }
            | TypeKind::RawPointer { pointee, .. } => {
                if types.peeled(*pointee) == v_peeled {
                    return true;
                }
                if seen.insert(*pointee) {
                    stack.push(*pointee);
                }
            }
            TypeKind::Opaque
            | TypeKind::Adt {
                kind: AdtKind::Opaque,
                ..
            } => return true,
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { mutable: true, .. }
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => {
                for_each_walk_child(desc, TypeWalk::WithAdtArgs, |child| {
                    if !seen.contains(&child) {
                        stack.push(child);
                    }
                });
            }
        }
    }
    false
}

/// True when `ty` transitively contains a Rust reference `&v_peeled` or `&mut v_peeled`
/// (including behind raw pointers such as `*const &v_peeled`, but NOT bare `*const v_peeled` /
/// `*mut v_peeled` buffer pointers inside `Vec<V>` / `RawVec<V>` / `slice::Iter<V>`).
fn ty_mentions_ref_to(types: &TypeTable, root_ty: TypeId, v_peeled: TypeId) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !seen.insert(ty) {
            continue;
        }
        let peeled = types.peeled(ty);
        let Some(desc) = types.get(peeled) else {
            return true;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } => {
                if types.peeled(*pointee) == v_peeled {
                    return true;
                }
                if !seen.contains(pointee) {
                    stack.push(*pointee);
                }
            }
            TypeKind::RawPointer { pointee, .. } => {
                if !seen.contains(pointee) {
                    stack.push(*pointee);
                }
            }
            TypeKind::Opaque
            | TypeKind::Adt {
                kind: AdtKind::Opaque,
                ..
            } => return true,
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => {
                for_each_walk_child(desc, TypeWalk::WithAdtArgs, |child| {
                    if !seen.contains(&child) {
                        stack.push(child);
                    }
                });
            }
        }
    }
    false
}

/// True when `ty` is directly `&v_peeled`, `&mut v_peeled`, or `&&v_peeled`.
fn is_direct_ref_to(types: &TypeTable, ty: TypeId, v_peeled: TypeId) -> bool {
    let peeled = types.peeled(ty);
    match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. }) => {
            let pt = types.peeled(*pointee);
            if pt == v_peeled {
                return true;
            }
            matches!(
                types.get(pt).map(|d| &d.kind),
                Some(
                    TypeKind::Reference { pointee: inner, .. }
                        | TypeKind::RawPointer { pointee: inner, .. }
                ) if types.peeled(*inner) == v_peeled
            )
        }
        _ => false,
    }
}

/// True when `item` is an internal non-exported stdlib `Vec`/`RawVec`/`slice::iter`/`alloc::slice`
/// buffer or iterator helper whose pointer operations only manage contiguous container buffers
/// and never observe the slot identity of an element `&V` stored inside `Vec<(&V, &V)>`.
///
/// Strictly excludes `from_ref`/`from_mut`/`as_ptr`/`as_mut_ptr`/`align_to`/`from_raw_parts`/
/// `core::ptr::eq` so any address observation or `&V -> *const V` conversion fails closed.
fn is_stdlib_buf_or_iter_internal(item: &LinkItem, interns: &Interns) -> bool {
    if item.linkage.is_exported() || item.kind == ItemKind::Import || item.dts.is_some() {
        return false;
    }
    let (_, path) = semantic_ops::item_origin_info(item, interns);
    let is_std = path.starts_with("core::")
        || path.starts_with("<core::")
        || path.starts_with("alloc::")
        || path.starts_with("<alloc::")
        || path.starts_with("std::")
        || path.starts_with("<std::");
    if !is_std {
        return false;
    }
    let is_buf_or_iter = path.contains("core::slice::iter::")
        || path.contains("alloc::raw_vec::")
        || path.contains("alloc::vec::")
        || path.contains("alloc::slice::");
    if !is_buf_or_iter {
        return false;
    }
    !(path.contains("::from_ref")
        || path.contains("::from_mut")
        || path.contains("::as_ptr")
        || path.contains("::as_mut_ptr")
        || path.contains("::align_to")
        || path.contains("::from_raw_parts")
        || path.contains("ptr::eq"))
}

fn is_direct_shared_ref_to(types: &TypeTable, ty: TypeId, v_peeled: TypeId) -> bool {
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if types.peeled(*pointee) == v_peeled
    )
}

/// True when `val` traces locally to a fresh immutable borrow `&local_owned` of a local cell or
/// owned value whose peeled type IS `vp` (never a deref/reborrow of an incoming `&vp` reference),
/// so casting `val: &vp -> *const vp` cannot alias or observe any map-entry slot identity.
fn is_local_owned_borrow_of_val(
    func: &Func,
    types: &TypeTable,
    def_map: &[Option<&OpKind>],
    mut val: ValueId,
    vp: TypeId,
) -> bool {
    for _ in 0..8 {
        let Some(Some(kind)) = def_map.get(val.0 as usize) else {
            return false;
        };
        match kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } => {
                val = *src;
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if path.as_slice() == [Proj::Deref] => {
                val = *r;
            }
            OpKind::BorrowView {
                root,
                path,
                mutable: false,
            } if path.is_empty() => {
                return func.root_ty(*root).is_some_and(|rt| types.peeled(rt) == vp);
            }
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
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return false,
        }
    }
    false
}

/// True when `item` (`name`) is a non-exported, non-address-taken `core::slice::from_ref::<vp>`
/// helper whose ONLY reachable uses in the closed world are direct calls passing a fresh borrow of
/// a local owned `vp` value (so its internal `&vp -> *const vp` cast can never observe a map slot).
#[expect(
    clippy::too_many_arguments,
    reason = "closed-world slice::from_ref verification requires full program tables and active map exclusions"
)]
fn is_local_only_slice_from_ref_helper<F: std::borrow::Borrow<Func>>(
    name: &JsName,
    item: &LinkItem,
    interns: &Interns,
    vp: TypeId,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    excluded_replaced_bodies: &BTreeMap<JsName, NativeBody>,
) -> bool {
    if item.linkage.is_exported()
        || item.linkage.is_root()
        || item.kind == ItemKind::Import
        || item.dts.is_some()
    {
        return false;
    }
    let (_, path) = semantic_ops::item_origin_info(item, interns);
    let is_slice_from_ref = (path.starts_with("core::slice::")
        || path.starts_with("std::slice::")
        || path.starts_with("alloc::slice::"))
        && path.ends_with("::from_ref");
    if !is_slice_from_ref {
        return false;
    }
    let sig_opt = item.jir.fn_signature().or_else(|| {
        funcs
            .get(name)
            .and_then(|r| r.as_ref().ok())
            .map(|f| &f.borrow().sig)
    });
    let Some(sig) = sig_opt else {
        return false;
    };
    if sig.arguments.len() != 1 || !is_direct_shared_ref_to(&interns.types, sig.arguments[0], vp) {
        return false;
    }
    let ret_is_slice_of_vp = matches!(
        interns
            .types
            .get(interns.types.peeled(sig.result))
            .map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if matches!(
            interns
                .types
                .get(interns.types.peeled(*pointee))
                .map(|d| &d.kind),
            Some(TypeKind::Slice(elem)) if interns.types.peeled(*elem) == vp
        )
    );
    if !ret_is_slice_of_vp {
        return false;
    }

    let mut const_links: BTreeSet<&str> = BTreeSet::new();
    for caller_name in reachable {
        if caller_name == name || excluded_replaced_bodies.contains_key(caller_name) {
            continue;
        }
        if supported_map_items
            .get(caller_name)
            .is_some_and(|info| info.is_active_in(active_maps, active_iter_types))
        {
            continue;
        }
        let Some(caller_item) = table.get(caller_name) else {
            return false;
        };
        if caller_item.kind == ItemKind::Import {
            continue;
        }
        let Some(caller_interns) = caller_item.jir.interns() else {
            return false;
        };
        if crate::analysis::heap::is_dead_native_hook_item(heap, caller_item)
            || is_intercepted_blk_box_new_item(heap, caller_item)
            || crate::analysis::heap::native_vec_drop_glue_elem(heap, caller_item).is_some()
            || is_stdlib_buf_or_iter_internal(caller_item, caller_interns)
            || caller_item.jir.semantic().is_some_and(|sem| {
                matches!(
                    sem,
                    BodySemantic::Standard(op) if is_ref_slot_identity_free_std_op(op)
                )
            })
        {
            continue;
        }
        if let Some(Ok(caller_f)) = funcs.get(caller_name) {
            let cf = caller_f.borrow();
            let mut caller_defs: Option<Vec<Option<&OpKind>>> = None;
            for block in &cf.blocks {
                for op in block.all_ops() {
                    if let OpKind::Const(tree) = &op.kind {
                        const_links.clear();
                        collect_const_tree_links(tree, caller_interns, &mut const_links);
                        if const_links.contains(name.as_str()) {
                            return false;
                        }
                    } else if let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } = &op.kind
                    {
                        if caller_interns.str(*link_name) == Some(name.as_str()) {
                            if args.len() != 1 {
                                return false;
                            }
                            let defs = caller_defs.get_or_insert_with(|| {
                                let mut m = vec![None; cf.values.len()];
                                for b in &cf.blocks {
                                    for o in b.all_ops() {
                                        if let Some(r) = o.result {
                                            if let Some(slot) = m.get_mut(r.0 as usize) {
                                                *slot = Some(&o.kind);
                                            }
                                        }
                                    }
                                }
                                m
                            });
                            if !is_local_owned_borrow_of_val(
                                cf,
                                &caller_interns.types,
                                defs,
                                args[0],
                                vp,
                            ) {
                                return false;
                            }
                        }
                    }
                }
            }
        } else {
            match caller_item.jir.body() {
                Some(Body::Vtable(vt)) => {
                    for method in &vt.methods {
                        if let VtableMethod::Method(r) = method {
                            if caller_interns.str(r.link_name) == Some(name.as_str()) {
                                return false;
                            }
                        }
                    }
                }
                Some(Body::Static(st)) => {
                    const_links.clear();
                    collect_const_tree_links(&st.init, caller_interns, &mut const_links);
                    if const_links.contains(name.as_str()) {
                        return false;
                    }
                }
                Some(Body::Function(_)) | None => return false,
            }
        }
    }
    true
}

fn is_ref_slot_identity_free_std_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::RcClone
            | StandardOperation::RcDeref
            | StandardOperation::RcPtrEq
            | StandardOperation::RcSameAlloc
            | StandardOperation::RcStrongCount
            | StandardOperation::NativeRcClone
            | StandardOperation::NativeRcDeref
            | StandardOperation::NativeRcStrongCount
            | StandardOperation::NativeRcWeakCount
            | StandardOperation::NativeRcDowngrade
            | StandardOperation::NativeRcIsUnique
            | StandardOperation::VecNew
            | StandardOperation::VecWithCapacity
            | StandardOperation::VecLen
            | StandardOperation::VecCapacity
            | StandardOperation::VecPush
            | StandardOperation::VecPushMut
            | StandardOperation::VecPop
            | StandardOperation::VecIsEmpty
            | StandardOperation::VecClear
            | StandardOperation::VecReserve
            | StandardOperation::VecReserveExact
            | StandardOperation::VecShrinkToFit
            | StandardOperation::VecTruncate
            | StandardOperation::VecAsSlice
            | StandardOperation::VecAsMutSlice
            | StandardOperation::VecIndex
            | StandardOperation::VecIndexMut
            | StandardOperation::VecRangeIndex
            | StandardOperation::VecRangeIndexMut
            | StandardOperation::VecDrop
            | StandardOperation::VecIter
            | StandardOperation::VecIterMut
            | StandardOperation::VecClone
            | StandardOperation::SliceToVec
            | StandardOperation::VecExtendFromSlice
            | StandardOperation::VecAppend
            | StandardOperation::VecSwapRemove
            | StandardOperation::VecRemove
            | StandardOperation::VecInsert
            | StandardOperation::VecSplitOff
            | StandardOperation::VecResize
            | StandardOperation::VecFromElem
    )
}

/// Closed-world whole-program proof that no reachable operation anywhere in the program can
/// observe the JS slot identity (pointer address) of a shared `&v_peeled` reference, allowing
/// Tier-2 `JsMap` with direct freeze/`Rc`/`Arc` values `V` to use [`JsMapValueMode::UnboxedDirect`]
/// even when `&V` returned by `map.get(&k)` flows through local/interprocedural containers such
/// as `Vec<(&V, &V)>`.
///
/// Fails closed if `V` is indirect or has direct interior mutability, if any exported/imported/
/// non-function/declined item mentions `&V`/`*const V`/`*mut V`, or if any reachable op casts,
/// takes a raw pointer to, pointer-compares, or passes `&V` to an un-audited/host/indirect/
/// virtual/foreign callee.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "closed-world whole-program &V slot-identity audit scans all reachable items and ops conservatively"
)]
fn refine_maps_with_get_identity_closed_world<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    excluded_replaced_bodies: &BTreeMap<JsName, NativeBody>,
    audited_vtable_names: &BTreeSet<JsName>,
    audit: &mut TypeAudit,
) {
    if audit.maps_with_get_identity.is_empty() {
        return;
    }

    // Collect candidate `(map_ty, v_peeled)` pairs for maps that only missed `UnboxedDirect`
    // because of `maps_with_get_identity` and whose `V` is a direct freeze / `Rc` / `Arc` type.
    let mut candidates: Vec<(TypeId, TypeId)> = Vec::new();
    for &map_ty in &audit.maps_with_get_identity {
        if audit.disqualified_maps.contains(&map_ty)
            || audit.maps_with_mut_handle.contains(&map_ty)
            || !active_maps.contains(&map_ty)
        {
            continue;
        }
        let sample = supported_map_items.iter().find_map(|(name, info)| {
            if info.map_ty != map_ty {
                return None;
            }
            let interns = table.get(name)?.jir.interns()?;
            let raw_v = map::collection_value_ty(&interns.types, info.kind, map_ty)?;
            let v_peeled = interns.types.peeled(raw_v);
            let v_desc = interns.types.get(v_peeled)?;
            let slot_immut_ok = !v_desc.js.is_indirect
                && !v_desc.layout.is_zst()
                && (v_desc.js.is_freeze
                    || matches!(
                        v_desc.candidate(),
                        RepresentationCandidate::Rc | RepresentationCandidate::Arc
                    ));
            slot_immut_ok.then_some(v_peeled)
        });
        if let Some(v_peeled) = sample {
            candidates.push((map_ty, v_peeled));
        }
    }
    if candidates.is_empty() {
        return;
    }

    // Check every distinct candidate `v_peeled` once across all reachable items.
    let mut unique_vs: BTreeSet<TypeId> = candidates.iter().map(|&(_, v)| v).collect();
    let mut observed: BTreeSet<TypeId> = BTreeSet::new();

    for name in reachable {
        if unique_vs.is_empty() {
            break;
        }
        if excluded_replaced_bodies.contains_key(name) {
            continue;
        }
        if let Some(info) = supported_map_items.get(name) {
            if info.is_active_in(active_maps, active_iter_types) {
                continue;
            }
        }
        let Some(item) = table.get(name) else {
            observed.extend(unique_vs.iter().copied());
            break;
        };
        let Some(interns) = item.jir.interns() else {
            observed.extend(unique_vs.iter().copied());
            break;
        };
        let types = &interns.types;

        if crate::analysis::heap::is_dead_native_hook_item(heap, item)
            || is_intercepted_blk_box_new_item(heap, item)
            || crate::analysis::heap::native_vec_drop_glue_elem(heap, item).is_some()
            || is_stdlib_buf_or_iter_internal(item, interns)
            || item.jir.semantic().is_some_and(|sem| {
                matches!(
                    sem,
                    BodySemantic::Standard(op) if is_ref_slot_identity_free_std_op(op)
                )
            })
        {
            continue;
        }
        if audited_vtable_names.contains(name) {
            let mut hit = Vec::new();
            if let Some(Body::Vtable(vt)) = item.jir.body() {
                for &vp in &unique_vs {
                    if ty_mentions_ref_to(types, vt.concrete, vp) {
                        hit.push(vp);
                    }
                }
            } else {
                hit.extend(unique_vs.iter().copied());
            }
            for vp in hit {
                unique_vs.remove(&vp);
                observed.insert(vp);
            }
            continue;
        }

        // Exported, imported, DTS-bearing, non-function, or declined items cannot be audited
        // for `&V` address observation: mark any `&V` mentioned in their signature/body as observed.
        let boundary_exposed =
            item.linkage.is_exported() || item.kind == ItemKind::Import || item.dts.is_some();
        let func_opt: Option<&Func> = funcs
            .get(name)
            .and_then(|r| r.as_ref().ok())
            .map(|f| f.borrow());
        if boundary_exposed || func_opt.is_none() {
            let mut hit = Vec::new();
            for &vp in &unique_vs {
                let mentions = if boundary_exposed && func_opt.is_some() {
                    // Body is audited via `func_opt` right below; inspect the boundary ABI
                    // signature across both `Decoded` and `EvictedFn`.
                    let sig_opt = item.jir.fn_signature().or_else(|| func_opt.map(|f| &f.sig));
                    sig_opt.is_none_or(|sig| {
                        sig.arguments
                            .iter()
                            .chain(std::iter::once(&sig.result))
                            .any(|&t| ty_mentions_ref_or_ptr_to(types, t, vp))
                    })
                } else {
                    match item.jir.body() {
                        Some(Body::Function(f)) => f
                            .signature
                            .arguments
                            .iter()
                            .chain(std::iter::once(&f.signature.result))
                            .chain(f.locals.iter().map(|l| &l.ty))
                            .any(|&t| {
                                if boundary_exposed {
                                    ty_mentions_ref_or_ptr_to(types, t, vp)
                                } else {
                                    ty_mentions_ref_to(types, t, vp)
                                }
                            }),
                        Some(Body::Static(s)) => {
                            if boundary_exposed || s.mutable {
                                ty_mentions_ref_or_ptr_to(types, s.ty, vp)
                            } else {
                                ty_mentions_ref_to(types, s.ty, vp)
                            }
                        }
                        Some(Body::Vtable(vt)) => {
                            if boundary_exposed {
                                ty_mentions_ref_or_ptr_to(types, vt.concrete, vp)
                            } else {
                                ty_mentions_ref_to(types, vt.concrete, vp)
                            }
                        }
                        None => true,
                    }
                };
                if mentions {
                    hit.push(vp);
                }
            }
            for vp in hit {
                unique_vs.remove(&vp);
                observed.insert(vp);
            }
            if func_opt.is_none() {
                continue;
            }
        }

        let func = func_opt.expect("checked is_some above");
        let reached = crate::analysis::byte_views::reachable_blocks(func, types);
        let mut func_defs: Option<Vec<Option<&OpKind>>> = None;
        let mut hit = Vec::new();
        for &vp in &unique_vs {
            // Skip scanning this function if none of its value/cell types exist in `types` or
            // mention `vp` at all.
            if types.get(vp).is_none() {
                continue;
            }
            if is_local_only_slice_from_ref_helper(
                name,
                item,
                interns,
                vp,
                table,
                funcs,
                reachable,
                heap,
                supported_map_items,
                active_maps,
                active_iter_types,
                excluded_replaced_bodies,
            ) {
                continue;
            }
            let mut fn_observes = false;
            'scan: for (bi, block) in func.blocks.iter().enumerate() {
                if !reached.contains(&RBlockId(bi as u32)) {
                    continue;
                }
                for op in block.all_ops() {
                    let res_ty = op.result.and_then(|v| func.values.get(v)).map(|d| d.ty);
                    match &op.kind {
                        OpKind::RawView { root, .. } => {
                            let root_ty = func.root_ty(*root);
                            // Only a `RawView` rooted at a type containing `&V` (e.g. `&raw const *r`
                            // or `&raw const r.f`) or producing a raw pointer to `&V` can expose a
                            // `Map::get` `&V` reference's slot identity; `RawView` on `&Vec<V>` or
                            // `&[V]` producing `*const V` / `*mut V` cannot inherit `&V` provenance
                            // unless `&V` entered raw-pointer space elsewhere (caught below).
                            let res_hits =
                                res_ty.is_some_and(|rt| ty_mentions_ref_to(types, rt, vp));
                            let root_hits =
                                root_ty.is_some_and(|rt| ty_mentions_ref_to(types, rt, vp));
                            if res_hits || root_hits {
                                fn_observes = true;
                                break 'scan;
                            }
                        }
                        OpKind::Cast { v, from, to, .. } => {
                            let local_owned_to_ptr = is_direct_shared_ref_to(types, *from, vp)
                                && !ty_mentions_ref_to(types, *to, vp)
                                && !res_ty.is_some_and(|rt| ty_mentions_ref_to(types, rt, vp))
                                && {
                                    let defs = func_defs.get_or_insert_with(|| {
                                        let mut m = vec![None; func.values.len()];
                                        for b in &func.blocks {
                                            for o in b.all_ops() {
                                                if let Some(r) = o.result {
                                                    if let Some(slot) = m.get_mut(r.0 as usize) {
                                                        *slot = Some(&o.kind);
                                                    }
                                                }
                                            }
                                        }
                                        m
                                    });
                                    is_local_owned_borrow_of_val(func, types, defs, *v, vp)
                                };
                            if !local_owned_to_ptr
                                && (ty_mentions_ref_to(types, *from, vp)
                                    || ty_mentions_ref_to(types, *to, vp)
                                    || res_ty.is_some_and(|rt| ty_mentions_ref_to(types, rt, vp)))
                            {
                                fn_observes = true;
                                break 'scan;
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
                            l,
                            r,
                            ..
                        } => {
                            let l_hit = func
                                .values
                                .get(*l)
                                .is_some_and(|d| is_direct_ref_to(types, d.ty, vp));
                            let r_hit = func
                                .values
                                .get(*r)
                                .is_some_and(|d| is_direct_ref_to(types, d.ty, vp));
                            if l_hit || r_hit {
                                fn_observes = true;
                                break 'scan;
                            }
                        }
                        OpKind::Host { args, .. } => {
                            let any_arg = args.iter().any(|&a| {
                                func.values
                                    .get(a)
                                    .is_some_and(|d| ty_mentions_ref_to(types, d.ty, vp))
                            });
                            let res_hit =
                                res_ty.is_some_and(|rt| ty_mentions_ref_to(types, rt, vp));
                            if any_arg || res_hit {
                                fn_observes = true;
                                break 'scan;
                            }
                        }
                        OpKind::Intrinsic { name, args, .. } => {
                            if !interns.str(*name).is_some_and(is_pure_scalar_intrinsic) {
                                let any_arg = args.iter().any(|&a| {
                                    func.values
                                        .get(a)
                                        .is_some_and(|d| ty_mentions_ref_to(types, d.ty, vp))
                                });
                                let res_hit =
                                    res_ty.is_some_and(|rt| ty_mentions_ref_to(types, rt, vp));
                                if any_arg || res_hit {
                                    fn_observes = true;
                                    break 'scan;
                                }
                            }
                        }
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            let safe_callee = if semantic.is_host() {
                                false
                            } else {
                                match callee {
                                    RCallee::Nop => true,
                                    RCallee::Direct { link_name, .. } => {
                                        if matches!(
                                            semantic,
                                            CallSemantic::Standard(std_op)
                                                if is_ref_slot_identity_free_std_op(*std_op)
                                        ) {
                                            true
                                        } else if let Some(s) = interns.str(*link_name) {
                                            reachable.contains(s)
                                                || supported_map_items.contains_key(s)
                                                || excluded_replaced_bodies.contains_key(s)
                                        } else {
                                            false
                                        }
                                    }
                                    RCallee::Foreign { .. }
                                    | RCallee::Runtime { .. }
                                    | RCallee::Indirect { .. }
                                    | RCallee::Virtual { .. } => false,
                                }
                            };
                            if !safe_callee {
                                let any_arg = args.iter().any(|&a| {
                                    func.values
                                        .get(a)
                                        .is_some_and(|d| ty_mentions_ref_to(types, d.ty, vp))
                                });
                                let res_hit =
                                    res_ty.is_some_and(|rt| ty_mentions_ref_to(types, rt, vp));
                                if any_arg || res_hit {
                                    fn_observes = true;
                                    break 'scan;
                                }
                            }
                        }
                        OpKind::Drop { root, glue, .. } => match glue {
                            DropGlue::None => {}
                            DropGlue::Dynamic => {
                                if func
                                    .root_ty(*root)
                                    .is_some_and(|rt| ty_mentions_ref_to(types, rt, vp))
                                {
                                    fn_observes = true;
                                    break 'scan;
                                }
                            }
                            DropGlue::Direct(target) => {
                                let safe_drop = interns.str(target.link_name).is_some_and(|s| {
                                    reachable.contains(s)
                                        || excluded_replaced_bodies.contains_key(s)
                                        || table.get(s).is_some_and(|it| {
                                            crate::analysis::heap::native_vec_drop_glue_elem(
                                                heap, it,
                                            )
                                            .is_some()
                                        })
                                });
                                if !safe_drop
                                    && func
                                        .root_ty(*root)
                                        .is_some_and(|rt| ty_mentions_ref_to(types, rt, vp))
                                {
                                    fn_observes = true;
                                    break 'scan;
                                }
                            }
                        },
                        OpKind::NativeRc(rc) => {
                            let mut hit =
                                res_ty.is_some_and(|rt| ty_mentions_ref_to(types, rt, vp));
                            rc.for_each_use(|a| {
                                if func
                                    .values
                                    .get(a)
                                    .is_some_and(|d| ty_mentions_ref_to(types, d.ty, vp))
                                {
                                    hit = true;
                                }
                            });
                            if hit {
                                fn_observes = true;
                                break 'scan;
                            }
                        }
                        OpKind::NativeVec(nv) => {
                            let mut hit =
                                res_ty.is_some_and(|rt| ty_mentions_ref_to(types, rt, vp));
                            nv.action.for_each_use(|a| {
                                if func
                                    .values
                                    .get(a)
                                    .is_some_and(|d| ty_mentions_ref_to(types, d.ty, vp))
                                {
                                    hit = true;
                                }
                            });
                            if hit {
                                fn_observes = true;
                                break 'scan;
                            }
                        }
                        OpKind::SoaVec(soa) => {
                            let mut hit =
                                res_ty.is_some_and(|rt| ty_mentions_ref_to(types, rt, vp));
                            soa.action.for_each_use(|a| {
                                if func
                                    .values
                                    .get(a)
                                    .is_some_and(|d| ty_mentions_ref_to(types, d.ty, vp))
                                {
                                    hit = true;
                                }
                            });
                            if hit {
                                fn_observes = true;
                                break 'scan;
                            }
                        }
                        OpKind::Const(_)
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::CellStore { .. }
                        | OpKind::BorrowView { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::VtableEq { .. } => {}
                    }
                }
            }
            if fn_observes {
                hit.push(vp);
            }
        }
        for vp in hit {
            unique_vs.remove(&vp);
            observed.insert(vp);
        }
    }

    for (map_ty, v_peeled) in candidates {
        if !observed.contains(&v_peeled) {
            audit.maps_with_get_identity.remove(&map_ty);
        }
    }
}

fn mires_map_marker<'a>(op: &Op, interns: &'a Interns) -> Option<&'a str> {
    let OpKind::Call {
        callee, semantic, ..
    } = &op.kind
    else {
        return None;
    };
    if let Some(payload) = semantic.host_payload() {
        if let HostPayload::Map { marker } = payload {
            interns.str(*marker)
        } else {
            None
        }
    } else if let RCallee::Direct { link_name, .. } = callee {
        interns.str(*link_name)?.strip_prefix("mires.map.")
    } else {
        None
    }
}

/// Per-value use index built lazily only when a function needs fine-grained escape auditing
/// (either a `MapOp::Get` call or an inlined `HostHashMap` field read).
pub(super) struct FuncUses<'a> {
    pub(super) op_uses: Vec<Vec<(RBlockId, usize, &'a Op)>>,
    pub(super) term_uses: Vec<Vec<RBlockId>>,
}

/// Outcome of classifying one op use during [`FuncUses::walk_value_uses`].
enum UseStep {
    /// Value is consumed harmlessly (continue checking remaining uses).
    Ignore,
    /// Value flows into `op.result` (push result onto the worklist).
    FollowResult,
    /// Value reached the audited target sink (record hit and continue).
    Matched,
    /// Value escapes in an unsupported way (abort walk with `false`).
    Escape,
}

impl<'a> FuncUses<'a> {
    pub(super) fn build(func: &'a Func) -> Self {
        let n = func.values.len();
        let mut op_uses: Vec<Vec<(RBlockId, usize, &'a Op)>> = vec![Vec::new(); n];
        let mut term_uses: Vec<Vec<RBlockId>> = vec![Vec::new(); n];
        for (bi, block) in func.blocks.iter().enumerate() {
            let b_id = RBlockId(bi as u32);
            for (oi, op) in block.all_ops().enumerate() {
                for u in op.kind.uses() {
                    if let Some(slot) = op_uses.get_mut(u.0 as usize) {
                        slot.push((b_id, oi, op));
                    }
                }
            }
            for u in block.term.uses() {
                if let Some(slot) = term_uses.get_mut(u.0 as usize) {
                    slot.push(b_id);
                }
            }
        }
        Self { op_uses, term_uses }
    }

    /// Walks all transitive SSA uses of `root_val`, forwarding through block edge arguments,
    /// `Copy`/`Move`, and no-op `Drop`, and delegating every other op use to `classify_op`.
    /// Returns `true` iff no use escapes (and, when `require_match` is set, at least one use
    /// returned [`UseStep::Matched`]).
    fn walk_value_uses(
        &self,
        func: &Func,
        root_val: ValueId,
        require_match: bool,
        classify_op: impl FnMut(ValueId, &Op) -> UseStep,
    ) -> bool {
        self.walk_value_uses_with_switch(func, root_val, require_match, classify_op, |_, _, _| {
            false
        })
    }

    fn walk_value_uses_with_switch(
        &self,
        func: &Func,
        root_val: ValueId,
        require_match: bool,
        mut classify_op: impl FnMut(ValueId, &Op) -> UseStep,
        mut allow_switch_scrut: impl FnMut(ValueId, TypeId, &[SwitchCase]) -> bool,
    ) -> bool {
        let mut visited = BTreeSet::new();
        let mut stack = vec![root_val];
        let mut matched = false;
        visited.insert(root_val);

        while let Some(v) = stack.pop() {
            for &b_id in self.term_uses.get(v.0 as usize).into_iter().flatten() {
                let term = &func.blocks[b_id].term;
                match term {
                    RTerm::Goto(_) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
                        if let RTerm::Switch {
                            scrut,
                            scrut_ty,
                            cases,
                            ..
                        } = term
                        {
                            if *scrut == v {
                                if allow_switch_scrut(v, *scrut_ty, cases) {
                                    matched = true;
                                } else {
                                    return false;
                                }
                            }
                        }
                        for (target, args) in term.edges() {
                            for (idx, &arg) in args.iter().enumerate() {
                                if arg == v {
                                    let Some(&param) = func.blocks[target].params.get(idx) else {
                                        return false;
                                    };
                                    if visited.insert(param) {
                                        stack.push(param);
                                    }
                                }
                            }
                        }
                    }
                    RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => return false,
                }
            }
            for &(_, _, op) in self.op_uses.get(v.0 as usize).into_iter().flatten() {
                let step = match &op.kind {
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    } if *r == v => UseStep::Ignore,
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => UseStep::FollowResult,
                    OpKind::Drop { .. }
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => classify_op(v, op),
                };
                match step {
                    UseStep::Ignore => {}
                    UseStep::Matched => matched = true,
                    UseStep::FollowResult => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if visited.insert(res) {
                            stack.push(res);
                        }
                    }
                    UseStep::Escape => return false,
                }
            }
        }
        !require_match || matched
    }
}

/// True when `raw_val` (the `RawMap` extracted from a `HostHashMap`) ONLY flows into
/// `mires.map.len` or `mires.map.has` (which are representation-identical on unboxed JS `Map`).
fn raw_map_field_only_feeds_len_or_has(
    func: &Func,
    interns: &Interns,
    uses: &FuncUses<'_>,
    root_val: ValueId,
) -> bool {
    uses.walk_value_uses(func, root_val, false, |v, op| {
        if let OpKind::Call { args, .. } = &op.kind {
            if matches!(mires_map_marker(op, interns), Some("len" | "has"))
                && args.first() == Some(&v)
                && !args.iter().skip(1).any(|&a| a == v)
            {
                return UseStep::Ignore;
            }
        }
        UseStep::Escape
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum GetRefAuditKind {
    /// `Option<&V>` returned by `map.get(&k)`.
    Option,
    /// `&Option<&V>` obtained by borrowing `Option<&V>` (e.g. for `Option::is_some`).
    OptionRef,
    /// `&&V` obtained by borrowing the payload field of `Option<&V>` or borrowing `&V`.
    Double,
    /// `&V` extracted from `Option<&V>`.
    Direct,
    /// Tuple or closure struct wrapper (e.g. `FnMut::call_mut` argument `(accum, &V)`) carrying
    /// `Direct` (`&V`) at `field`.
    WrapperTuple(u32),
    /// Shared reference `&Wrapper` to a `WrapperTuple(field)`.
    WrapperTupleRef(u32),
    /// Tuple or closure struct wrapper (e.g. non-`move` closure capturing `self: &V` by ref)
    /// carrying `Double` (`&&V`) at `field`.
    WrapperDouble(u32),
    /// Shared reference `&Closure` to a `WrapperDouble(field)`.
    WrapperDoubleRef(u32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CalleeIdentityOutcome {
    /// Callee consumes the reference without observing its address identity and never returns it.
    Consumed,
    /// Callee returns a tracked reference of the given kind without observing address identity.
    Returns(GetRefAuditKind),
    /// Callee may observe address identity, escape the reference, or cannot be audited.
    Unsafe,
}

fn is_slot_identity_free_rc_read_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::RcClone
            | StandardOperation::RcDeref
            | StandardOperation::RcStrongCount
            | StandardOperation::NativeRcClone
            | StandardOperation::NativeRcDeref
            | StandardOperation::NativeRcStrongCount
            | StandardOperation::NativeRcWeakCount
            | StandardOperation::NativeRcDowngrade
            | StandardOperation::NativeRcIsUnique
    )
}

fn callee_is_slot_identity_free_rc_op(
    shared: &SharedFuncAudit<'_>,
    callee_str: &str,
    args: &[ValueId],
    v: ValueId,
) -> bool {
    let Some(sem) = shared.table.get(callee_str).and_then(|i| i.jir.semantic()) else {
        return false;
    };
    let BodySemantic::Standard(op) = sem else {
        return false;
    };
    if is_slot_identity_free_rc_read_op(op) {
        args == [v]
    } else {
        matches!(
            op,
            StandardOperation::RcPtrEq | StandardOperation::RcSameAlloc
        ) && args.len() == 2
            && (args[0] == v || args[1] == v)
    }
}

fn drop_glue_is_slot_identity_free(
    shared: &SharedFuncAudit<'_>,
    interns: &Interns,
    glue: &DropGlue,
) -> bool {
    match glue {
        DropGlue::None => true,
        DropGlue::Dynamic => false,
        DropGlue::Direct(target) => {
            let Some(target_str) = interns.str(target.link_name) else {
                return false;
            };
            let Some(item) = shared.table.get(target_str) else {
                return false;
            };
            match item.jir.semantic() {
                Some(BodySemantic::Standard(
                    StandardOperation::RcDrop | StandardOperation::NativeRcDrop,
                )) => true,
                Some(BodySemantic::DropGlue { ty, .. }) => item.jir.interns().is_some_and(|di| {
                    let check = |t: TypeId| {
                        di.types.get(t).is_some_and(|d| {
                            matches!(
                                d.candidate(),
                                RepresentationCandidate::Rc | RepresentationCandidate::Arc
                            ) && d.allocator() == AllocatorIdentity::Global
                        })
                    };
                    check(ty) || check(di.types.peeled(ty))
                }),
                _ => false,
            }
        }
    }
}

fn ty_mentions_map_ty(types: &TypeTable, root_ty: TypeId, map_ty: TypeId) -> bool {
    let peeled_map = types.peeled(map_ty);
    let mut found = false;
    let mut visited = HashSet::new();
    visit_types_with_memo(
        types,
        root_ty,
        TypeWalk::WithAdtArgs,
        ZstPolicy::Traverse,
        &mut visited,
        &mut |current| {
            if !found && (current == map_ty || types.peeled(current) == peeled_map) {
                found = true;
            }
        },
    );
    found
}

/// True when `opt_ref` (an `Option<&V>` returned by `map.get(&k)`) is only ever inspected for
/// discriminant and dereferenced to read `V` by value — never escaping to a call, return, cast,
/// pointer comparison, raw pointer, or aggregate where `&V` address identity could be observed.
fn get_result_is_identity_free(
    shared: &SharedFuncAudit<'_>,
    interns: &Interns,
    func_name: &str,
    func: &Func,
    uses: &FuncUses<'_>,
    opt_ref: ValueId,
) -> bool {
    let mut visited_callees = BTreeSet::new();
    get_result_is_identity_free_from(
        shared,
        interns,
        func_name,
        func,
        uses,
        opt_ref,
        GetRefAuditKind::Option,
        false,
        8,
        &mut visited_callees,
    ) == CalleeIdentityOutcome::Consumed
}

/// Proves that the `Option<&V>` result `res` of a `BTreeMap::Values::{next, next_back}` call at
/// `(call_bb, call_op_idx)` is ONLY consumed by immediate value dereferences (`OpKind::Deref`)
/// before any call, invoke, host op, non-noop drop, or loop back-edge, and never escapes or has
/// its pointer identity observed.
///
/// When true for every reachable call site of a `BTreeMap`'s `Values::{next, next_back}`, reusing
/// one own-property `$s = { $b, $o }` slot object per `Values` iterator is observationally
/// indistinguishable from allocating a fresh `{ $b, $o }` on every `.next()` step.
fn btree_values_next_result_is_immediate_deref_only(
    func: &Func,
    call_bb: RBlockId,
    call_op_idx: usize,
    res: ValueId,
) -> bool {
    let mut tracked: BTreeMap<ValueId, bool> = BTreeMap::new();
    tracked.insert(res, false);
    let mut worklist = vec![(res, false)];

    // Step 1: Verify every use of `res` (and derived `Copy`/`Move`/`Subtype`/`Field`/`BorrowView`
    // values) is a pure local read ending at `OpKind::Deref`, with zero escapes or block-param merges.
    while let Some((v, is_direct)) = worklist.pop() {
        for block in &func.blocks {
            if block.term.uses().contains(&v) {
                return false;
            }
            for op in &block.plain_ops {
                if !op.kind.uses().contains(&v) {
                    continue;
                }
                match (is_direct, &op.kind) {
                    (
                        _,
                        OpKind::Drop {
                            root: Root::Value(r),
                            glue: DropGlue::None,
                            ..
                        },
                    ) if *r == v => {}
                    (
                        _,
                        OpKind::Copy(src)
                        | OpKind::Move(src)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: src,
                            ..
                        },
                    ) if *src == v => {
                        let Some(out) = op.result else {
                            return false;
                        };
                        if let Some(&prev) = tracked.get(&out) {
                            if prev != is_direct {
                                return false;
                            }
                        } else {
                            tracked.insert(out, is_direct);
                            worklist.push((out, is_direct));
                        }
                    }
                    (false, OpKind::Discriminant(src)) if *src == v => {}
                    (false, OpKind::Field { base, .. }) if *base == v => {
                        let Some(out) = op.result else {
                            return false;
                        };
                        if let Some(&prev) = tracked.get(&out) {
                            if !prev {
                                return false;
                            }
                        } else {
                            tracked.insert(out, true);
                            worklist.push((out, true));
                        }
                    }
                    (
                        false,
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            path,
                            mutable: false,
                        },
                    ) if *r == v
                        && matches!(
                            path.as_slice(),
                            [Proj::Field { .. }, Proj::Deref]
                                | [Proj::Downcast { .. }, Proj::Field { .. }, Proj::Deref]
                        ) =>
                    {
                        let Some(out) = op.result else {
                            return false;
                        };
                        if let Some(&prev) = tracked.get(&out) {
                            if !prev {
                                return false;
                            }
                        } else {
                            tracked.insert(out, true);
                            worklist.push((out, true));
                        }
                    }
                    (true, OpKind::Deref(src)) if *src == v => {}
                    (
                        true,
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            path,
                            mutable: false,
                        },
                    ) if *r == v && path.as_slice() == [Proj::Deref] => {
                        let Some(out) = op.result else {
                            return false;
                        };
                        if let Some(&prev) = tracked.get(&out) {
                            if !prev {
                                return false;
                            }
                        } else {
                            tracked.insert(out, true);
                            worklist.push((out, true));
                        }
                    }
                    _ => return false,
                }
            }
        }
    }

    // Step 2: Forward CFG reachability from `(call_bb, call_op_idx)` proving no call, invoke,
    // host op, or non-noop drop can execute before any op that reads a value in `tracked`.
    let is_clobbering_effect = |kind: &OpKind| {
        matches!(
            kind,
            OpKind::Call { .. }
                | OpKind::Host { .. }
                | OpKind::Drop {
                    glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                    ..
                }
        )
    };
    let mut visited: BTreeSet<(RBlockId, bool)> = BTreeSet::new();
    let mut queue: Vec<(RBlockId, usize, bool)> = Vec::new();
    let call_block_ops_len = func.blocks[call_bb].plain_ops.len();
    if call_op_idx < call_block_ops_len {
        queue.push((call_bb, call_op_idx + 1, false));
    } else if let RTerm::Invoke { normal, unwind, .. } = &func.blocks[call_bb].term {
        if visited.insert((normal.block, false)) {
            queue.push((normal.block, 0, false));
        }
        if visited.insert((unwind.block, true)) {
            queue.push((unwind.block, 0, true));
        }
    } else {
        return false;
    }

    while let Some((bb, start_idx, mut saw_effect)) = queue.pop() {
        let block = &func.blocks[bb];
        let mut hit_redef = false;
        for (idx, op) in block.plain_ops.iter().enumerate().skip(start_idx) {
            if bb == call_bb && idx == call_op_idx {
                hit_redef = true;
                break;
            }
            if saw_effect && op.kind.uses().iter().any(|u| tracked.contains_key(u)) {
                return false;
            }
            if is_clobbering_effect(&op.kind) {
                saw_effect = true;
            }
        }
        if hit_redef {
            continue;
        }
        if bb == call_bb && call_op_idx == block.plain_ops.len() {
            // Re-entered the `Invoke` that redefines `res`; stop this path.
            continue;
        }
        if matches!(block.term, RTerm::Invoke { .. }) {
            saw_effect = true;
        }
        for (target, _) in block.term.edges() {
            if visited.insert((target, saw_effect)) {
                queue.push((target, 0, saw_effect));
            }
        }
    }
    true
}

/// Proves that a Tier-2 `HashMap`/`HostHashMap` `Values::next` call at `(call_bb, call_op_idx)`
/// (whose `res: Option<&V>` has already passed `get_result_is_identity_free`) steps an unaliased
/// local iterator cell `iter_cell` and no SSA value or local cell derived from `res` can be read
/// after any subsequent `.next()` or store to `iter_cell` (including across loop back-edges).
///
/// When true for every reachable `Values::next` call site (and `Values` is never copied, exported,
/// or called indirectly/virtually), reusing one per-iterator `$s` slot object is observationally
/// indistinguishable from allocating a fresh `{ $b, $o }` (and `[v]`) on every `.next()` step.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "verifies unaliased local Values iterator cell, strict dominance of tracked values, and forward CFG non-overlap"
)]
fn tier2_values_next_reuse_safe(
    shared: &SharedFuncAudit<'_>,
    types: &TypeTable,
    interns: &Interns,
    func: &Func,
    uses: &FuncUses<'_>,
    map_ty: TypeId,
    call_bb: RBlockId,
    call_op_idx: usize,
    args: &[ValueId],
    res: ValueId,
) -> bool {
    let [iter_arg] = args else {
        return false;
    };
    let Some(res_desc) = func
        .values
        .get(res)
        .and_then(|d| types.get(types.peeled(d.ty)))
    else {
        return false;
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &res_desc.kind
    else {
        return false;
    };
    let mut found = None;
    for var in variants {
        if let [f] = var.fields.as_slice() {
            if let Some(TypeKind::Reference {
                pointee,
                mutable: false,
            }) = types.get(types.peeled(f.ty)).map(|d| &d.kind)
            {
                found = Some(types.peeled(*pointee));
            }
        }
    }
    let Some(v_peeled) = found else {
        return false;
    };

    let mut def_map: Vec<Option<&OpKind>> = vec![None; func.values.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(r) = op.result {
                if let Some(slot) = def_map.get_mut(r.0 as usize) {
                    *slot = Some(&op.kind);
                }
            }
        }
    }

    // 1. Trace `iter_arg` to a local owned `Cell(iter_cell)`.
    let mut cur = *iter_arg;
    let mut iter_cell: Option<CellId> = None;
    for _ in 0..8 {
        let Some(Some(kind)) = def_map.get(cur.0 as usize) else {
            return false;
        };
        match kind {
            OpKind::Copy(s)
            | OpKind::Move(s)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: s,
                ..
            } => cur = *s,
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: true,
            } if path.as_slice() == [Proj::Deref] => cur = *r,
            OpKind::BorrowView {
                root: Root::Cell(c),
                path,
                mutable: true,
            } if path.is_empty() => {
                iter_cell = Some(*c);
                break;
            }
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
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return false,
        }
    }
    let Some(iter_cell) = iter_cell else {
        return false;
    };

    // 2. Verify `iter_cell` never escapes and collect every op that mutates or steps `iter_cell`.
    let mut iter_mut_locs: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut seen_iter_borrows: BTreeSet<ValueId> = BTreeSet::new();
    let mut iter_borrow_work: Vec<ValueId> = Vec::new();
    for (bi, block) in func.blocks.iter().enumerate() {
        let b_id = RBlockId(bi as u32);
        for (oi, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::CellAlloc(c) if *c == iter_cell => {}
                OpKind::CellStore { cell, .. } if *cell == iter_cell => {
                    iter_mut_locs.insert((b_id, oi));
                }
                OpKind::CellLoad(c) if *c == iter_cell => return false,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if *c == iter_cell => {
                    if !path.is_empty() {
                        return false;
                    }
                    let Some(bv) = op.result else {
                        return false;
                    };
                    if seen_iter_borrows.insert(bv) {
                        iter_borrow_work.push(bv);
                    }
                }
                OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } if *c == iter_cell => return false,
                OpKind::Drop {
                    root: Root::Cell(c),
                    path,
                    glue,
                } if *c == iter_cell => {
                    if !path.is_empty() {
                        return false;
                    }
                    let drop_ok = match glue {
                        DropGlue::None => true,
                        DropGlue::Dynamic => false,
                        DropGlue::Direct(target) => interns
                            .str(target.link_name)
                            .and_then(|s| shared.supported_map_items.get(s))
                            .is_some_and(|info| {
                                info.map_ty == map_ty
                                    && info.op
                                        == CollectionItemOp::HashAux(HashAuxOp::IterDrop(
                                            HashIterFamily::MapValues,
                                        ))
                            }),
                    };
                    if !drop_ok {
                        return false;
                    }
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    while let Some(bv) = iter_borrow_work.pop() {
        if uses
            .term_uses
            .get(bv.0 as usize)
            .is_some_and(|v| !v.is_empty())
        {
            return false;
        }
        for &(use_bb, use_idx, use_op) in uses.op_uses.get(bv.0 as usize).into_iter().flatten() {
            match &use_op.kind {
                OpKind::Drop {
                    root: Root::Value(r),
                    glue: DropGlue::None,
                    ..
                } if *r == bv => {}
                OpKind::Copy(s)
                | OpKind::Move(s)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: s,
                    ..
                } if *s == bv => {
                    let Some(out) = use_op.result else {
                        return false;
                    };
                    if seen_iter_borrows.insert(out) {
                        iter_borrow_work.push(out);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } if *r == bv && path.as_slice() == [Proj::Deref] => {
                    let Some(out) = use_op.result else {
                        return false;
                    };
                    if seen_iter_borrows.insert(out) {
                        iter_borrow_work.push(out);
                    }
                }
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args: cargs,
                    ..
                } if cargs.as_slice() == [bv] => {
                    let Some(info) = interns
                        .str(*link_name)
                        .and_then(|s| shared.supported_map_items.get(s))
                    else {
                        return false;
                    };
                    if info.map_ty != map_ty {
                        return false;
                    }
                    if info.op
                        == CollectionItemOp::HashAux(HashAuxOp::IterNext(HashIterFamily::MapValues))
                    {
                        iter_mut_locs.insert((use_bb, use_idx));
                    } else if !matches!(
                        info.op,
                        CollectionItemOp::HashAux(
                            HashAuxOp::IterSizeHint(HashIterFamily::MapValues)
                                | HashAuxOp::IterLen(HashIterFamily::MapValues)
                        )
                    ) {
                        return false;
                    }
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => return false,
            }
        }
    }

    // 3. Compute strict dominance by `call_bb`: `target` is strictly dominated by `call_bb` iff
    //    `target != call_bb` and `target` is unreachable from entry `RBlockId(0)` in `G \ {call_bb}`.
    let mut reachable_without_call_bb: BTreeSet<RBlockId> = BTreeSet::new();
    if call_bb != RBlockId(0) {
        let mut dom_stack = vec![RBlockId(0)];
        reachable_without_call_bb.insert(RBlockId(0));
        while let Some(b) = dom_stack.pop() {
            for (succ, _) in func.blocks[b].term.edges() {
                if succ != call_bb && reachable_without_call_bb.insert(succ) {
                    dom_stack.push(succ);
                }
            }
        }
    }
    let sdom_by_call_bb =
        |target: RBlockId| target != call_bb && !reachable_without_call_bb.contains(&target);

    // 4. Collect all local SSA values and single-scope local cells that can carry `res`'s `$s` slot.
    let mut tracked_vals: BTreeSet<ValueId> = BTreeSet::from([res]);
    let mut tracked_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut val_work: Vec<ValueId> = vec![res];
    while let Some(v) = val_work.pop() {
        for &b_id in uses.term_uses.get(v.0 as usize).into_iter().flatten() {
            let term = &func.blocks[b_id].term;
            match term {
                RTerm::Goto(_) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
                    if let RTerm::Switch { scrut, .. } = *term {
                        if scrut == v {
                            return false;
                        }
                    }
                    for (target, edge_args) in term.edges() {
                        for (idx, &a) in edge_args.iter().enumerate() {
                            if a == v {
                                if !sdom_by_call_bb(target) {
                                    return false;
                                }
                                let Some(&param) = func.blocks[target].params.get(idx) else {
                                    return false;
                                };
                                if tracked_vals.insert(param) {
                                    val_work.push(param);
                                }
                            }
                        }
                    }
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => return false,
            }
        }
        for &(_, _, op) in uses.op_uses.get(v.0 as usize).into_iter().flatten() {
            match &op.kind {
                OpKind::Drop {
                    root: Root::Value(r),
                    glue: DropGlue::None,
                    ..
                } if *r == v => {}
                OpKind::Discriminant(s) if *s == v => {}
                OpKind::Deref(s) if *s == v => {
                    if let Some(out) = op.result {
                        if ty_mentions_ref_to(types, func.values[out].ty, v_peeled)
                            && tracked_vals.insert(out)
                        {
                            val_work.push(out);
                        }
                    }
                }
                OpKind::Copy(s)
                | OpKind::Move(s)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: s,
                    ..
                }
                | OpKind::Field { base: s, .. }
                | OpKind::BorrowView {
                    root: Root::Value(s),
                    ..
                } if *s == v => {
                    if let Some(out) = op.result {
                        if tracked_vals.insert(out) {
                            val_work.push(out);
                        }
                    }
                }
                OpKind::Aggregate { fields, .. } if fields.contains(&v) => {
                    let Some(out) = op.result else {
                        return false;
                    };
                    if tracked_vals.insert(out) {
                        val_work.push(out);
                    }
                }
                OpKind::Call { .. } => {
                    if let Some(out) = op.result {
                        if ty_mentions_ref_to(types, func.values[out].ty, v_peeled)
                            && tracked_vals.insert(out)
                        {
                            val_work.push(out);
                        }
                    }
                }
                OpKind::CellStore { cell, v: src } if *src == v => {
                    if tracked_cells.insert(*cell) {
                        for b in &func.blocks {
                            for co in b.all_ops() {
                                match &co.kind {
                                    OpKind::CellAlloc(c) | OpKind::CellStore { cell: c, .. }
                                        if c == cell => {}
                                    OpKind::Drop {
                                        root: Root::Cell(c),
                                        glue: DropGlue::None,
                                        ..
                                    } if c == cell => {}
                                    OpKind::CellLoad(c)
                                    | OpKind::BorrowView {
                                        root: Root::Cell(c),
                                        mutable: false,
                                        ..
                                    } if c == cell => {
                                        let Some(out) = co.result else {
                                            return false;
                                        };
                                        if tracked_vals.insert(out) {
                                            val_work.push(out);
                                        }
                                    }
                                    OpKind::BorrowView {
                                        root: Root::Cell(c),
                                        mutable: true,
                                        ..
                                    }
                                    | OpKind::RawView {
                                        root: Root::Cell(c),
                                        ..
                                    }
                                    | OpKind::Drop {
                                        root: Root::Cell(c),
                                        ..
                                    } if c == cell => return false,
                                    OpKind::Const(_)
                                    | OpKind::Copy(_)
                                    | OpKind::Move(_)
                                    | OpKind::Aggregate { .. }
                                    | OpKind::Repeat { .. }
                                    | OpKind::Field { .. }
                                    | OpKind::SetField { .. }
                                    | OpKind::Discriminant(_)
                                    | OpKind::SetDiscriminant { .. }
                                    | OpKind::CellAlloc(_)
                                    | OpKind::CellLoad(_)
                                    | OpKind::CellStore { .. }
                                    | OpKind::BorrowView { .. }
                                    | OpKind::RawView { .. }
                                    | OpKind::SliceView { .. }
                                    | OpKind::Deref(_)
                                    | OpKind::StoreThrough { .. }
                                    | OpKind::Binary { .. }
                                    | OpKind::Unary { .. }
                                    | OpKind::Cast { .. }
                                    | OpKind::Call { .. }
                                    | OpKind::Intrinsic { .. }
                                    | OpKind::Host { .. }
                                    | OpKind::Drop { .. }
                                    | OpKind::Assert { .. }
                                    | OpKind::SpillRead(_)
                                    | OpKind::SpillWrite { .. }
                                    | OpKind::NativeMap(_)
                                    | OpKind::NativeRc(_)
                                    | OpKind::NativeVec(_)
                                    | OpKind::SoaVec(_)
                                    | OpKind::VtableEq { .. } => {}
                                }
                            }
                        }
                    }
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => return false,
            }
        }
    }

    // 5. Verify no tracked cell can be read across a loop back-edge before being overwritten in the
    //    new iteration (prevents `let mut prev = None; for x in map.values() { use(prev); prev = Some(x); }`).
    let call_block_plain_len = func.blocks[call_bb].plain_ops.len();
    for &tc in &tracked_cells {
        let mut cell_vis: BTreeSet<RBlockId> = BTreeSet::new();
        let mut cell_q: Vec<(RBlockId, usize)> = Vec::new();
        if call_op_idx < call_block_plain_len {
            cell_q.push((call_bb, call_op_idx + 1));
        } else if let RTerm::Invoke { normal, unwind, .. } = &func.blocks[call_bb].term {
            if cell_vis.insert(normal.block) {
                cell_q.push((normal.block, 0));
            }
            if cell_vis.insert(unwind.block) {
                cell_q.push((unwind.block, 0));
            }
        } else {
            return false;
        }
        while let Some((bb, start_idx)) = cell_q.pop() {
            let block = &func.blocks[bb];
            let mut written = false;
            for (oi, op) in block.all_ops().enumerate().skip(start_idx) {
                if bb == call_bb && oi == call_op_idx {
                    written = true;
                    break;
                }
                if let OpKind::CellStore { cell, .. } = &op.kind {
                    if *cell == tc {
                        written = true;
                        break;
                    }
                } else if matches!(
                    &op.kind,
                    OpKind::CellLoad(c)
                        | OpKind::BorrowView {
                            root: Root::Cell(c),
                            ..
                        } if *c == tc
                ) {
                    return false;
                }
            }
            if !written {
                for (succ, _) in block.term.edges() {
                    if cell_vis.insert(succ) {
                        cell_q.push((succ, 0));
                    }
                }
            }
        }
    }

    // 6. Forward CFG walk from `(call_bb, call_op_idx)`: verify no op or terminator reads any
    //    tracked value/cell after crossing any other mutation/step of `iter_cell`.
    let mut visited: BTreeSet<(RBlockId, bool)> = BTreeSet::new();
    let mut queue: Vec<(RBlockId, usize, bool)> = Vec::new();
    if call_op_idx < call_block_plain_len {
        queue.push((call_bb, call_op_idx + 1, false));
    } else if let RTerm::Invoke { normal, unwind, .. } = &func.blocks[call_bb].term {
        if visited.insert((normal.block, false)) {
            queue.push((normal.block, 0, false));
        }
        if visited.insert((unwind.block, false)) {
            queue.push((unwind.block, 0, false));
        }
    } else {
        return false;
    }

    while let Some((bb, start_idx, mut saw_iter_mut)) = queue.pop() {
        let block = &func.blocks[bb];
        let mut hit_redef = false;
        for (oi, op) in block.all_ops().enumerate().skip(start_idx) {
            if bb == call_bb && oi == call_op_idx {
                hit_redef = true;
                break;
            }
            if saw_iter_mut
                && !matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                )
            {
                let uses_tracked_val = op.kind.uses().iter().any(|u| tracked_vals.contains(u));
                let uses_tracked_cell = matches!(
                    &op.kind,
                    OpKind::CellLoad(c)
                        | OpKind::BorrowView {
                            root: Root::Cell(c),
                            ..
                        } if tracked_cells.contains(c)
                );
                if uses_tracked_val || uses_tracked_cell {
                    return false;
                }
            }
            if iter_mut_locs.contains(&(bb, oi)) {
                saw_iter_mut = true;
            }
        }
        if hit_redef {
            continue;
        }
        if saw_iter_mut && block.term.uses().iter().any(|u| tracked_vals.contains(u)) {
            return false;
        }
        for (target, _) in block.term.edges() {
            if visited.insert((target, saw_iter_mut)) {
                queue.push((target, 0, saw_iter_mut));
            }
        }
    }
    true
}

fn audit_identity_free_callee(
    shared: &SharedFuncAudit<'_>,
    callee_str: &str,
    args: &[ValueId],
    v: ValueId,
    kind: GetRefAuditKind,
    depth: u8,
    visited_callees: &mut BTreeSet<JsName>,
) -> CalleeIdentityOutcome {
    if kind == GetRefAuditKind::Direct
        && callee_is_slot_identity_free_rc_op(shared, callee_str, args, v)
    {
        return CalleeIdentityOutcome::Consumed;
    }
    // Read-only key lookups on active native collections only read `*args[1]` by value (never
    // storing `&Q`, observing its pointer identity, or inspecting `String::capacity`).
    if kind == GetRefAuditKind::Direct && args.len() == 2 && args[1] == v && args[0] != v {
        if let Some(info) = shared.supported_map_items.get(callee_str) {
            if shared.active_maps.contains(&info.map_ty)
                && matches!(
                    info.op,
                    CollectionItemOp::Basic(
                        MapOp::Get
                            | MapOp::ContainsKey
                            | MapOp::GetKeyValue
                            | MapOp::GetMut
                            | MapOp::Remove
                            | MapOp::RemoveEntry
                    )
                )
            {
                return CalleeIdentityOutcome::Consumed;
            }
        }
    }
    if shared.supported_map_items.contains_key(callee_str)
        || shared.excluded_replaced_bodies.contains_key(callee_str)
        || !(shared.is_audited_fn)(callee_str)
    {
        return CalleeIdentityOutcome::Unsafe;
    }
    let Some(callee_item) = shared.table.get(callee_str) else {
        return CalleeIdentityOutcome::Unsafe;
    };
    if callee_item.jir.semantic() != Some(BodySemantic::Ordinary) {
        return CalleeIdentityOutcome::Unsafe;
    }
    let Some(callee_interns) = callee_item.jir.interns() else {
        return CalleeIdentityOutcome::Unsafe;
    };
    let Some(callee_func) = (shared.lookup_func)(callee_str) else {
        return CalleeIdentityOutcome::Unsafe;
    };
    let Some(entry_block) = callee_func.blocks.get(RBlockId(0)) else {
        return CalleeIdentityOutcome::Unsafe;
    };
    if entry_block.params.len() != args.len() {
        return CalleeIdentityOutcome::Unsafe;
    }
    let callee_key = JsName::new(callee_str.to_owned());
    if !visited_callees.insert(callee_key.clone()) {
        return CalleeIdentityOutcome::Unsafe;
    }
    let callee_uses = FuncUses::build(callee_func);
    let mut combined_ret: Option<GetRefAuditKind> = None;
    let mut ok = true;
    for (idx, &arg) in args.iter().enumerate() {
        if arg != v {
            continue;
        }
        let param = entry_block.params[idx];
        match get_result_is_identity_free_from(
            shared,
            callee_interns,
            callee_str,
            callee_func,
            &callee_uses,
            param,
            kind,
            true,
            depth - 1,
            visited_callees,
        ) {
            CalleeIdentityOutcome::Consumed => {}
            CalleeIdentityOutcome::Returns(rk) => {
                if let Some(prev) = combined_ret {
                    if prev != rk {
                        ok = false;
                        break;
                    }
                } else {
                    combined_ret = Some(rk);
                }
            }
            CalleeIdentityOutcome::Unsafe => {
                ok = false;
                break;
            }
        }
    }
    visited_callees.remove(&callee_key);
    if !ok {
        return CalleeIdentityOutcome::Unsafe;
    }
    match combined_ret {
        Some(rk) => CalleeIdentityOutcome::Returns(rk),
        None => CalleeIdentityOutcome::Consumed,
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "interprocedural reference-identity worklist tracks option/direct/tuple ref kinds across bounded calls and local cells"
)]
fn get_result_is_identity_free_from(
    shared: &SharedFuncAudit<'_>,
    interns: &Interns,
    func_name: &str,
    func: &Func,
    uses: &FuncUses<'_>,
    root_val: ValueId,
    initial_kind: GetRefAuditKind,
    allow_return: bool,
    depth: u8,
    visited_callees: &mut BTreeSet<JsName>,
) -> CalleeIdentityOutcome {
    let mut visited = BTreeSet::new();
    let mut stack = vec![(root_val, initial_kind)];
    visited.insert((root_val, initial_kind));
    let mut returned_kind: Option<GetRefAuditKind> = None;

    while let Some((v, kind)) = stack.pop() {
        for &b_id in uses.term_uses.get(v.0 as usize).into_iter().flatten() {
            let term = &func.blocks[b_id].term;
            match term {
                RTerm::Goto(_) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
                    if let RTerm::Switch { scrut, .. } = *term {
                        if scrut == v {
                            return CalleeIdentityOutcome::Unsafe;
                        }
                    }
                    for (target, args) in term.edges() {
                        for (idx, &arg) in args.iter().enumerate() {
                            if arg == v {
                                let Some(&param) = func.blocks[target].params.get(idx) else {
                                    return CalleeIdentityOutcome::Unsafe;
                                };
                                if visited.insert((param, kind)) {
                                    stack.push((param, kind));
                                }
                            }
                        }
                    }
                }
                RTerm::Return(Some(ret_v)) if allow_return && *ret_v == v => {
                    if let Some(prev) = returned_kind {
                        if prev != kind {
                            return CalleeIdentityOutcome::Unsafe;
                        }
                    } else {
                        returned_kind = Some(kind);
                    }
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {
                    return CalleeIdentityOutcome::Unsafe;
                }
            }
        }

        for &(_, _, op) in uses.op_uses.get(v.0 as usize).into_iter().flatten() {
            match (kind, &op.kind) {
                (
                    _,
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    },
                ) if *r == v => {}
                (
                    _,
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    },
                ) if *src == v => {
                    let Some(res) = op.result else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    if visited.insert((res, kind)) {
                        stack.push((res, kind));
                    }
                }
                (GetRefAuditKind::Option, OpKind::Discriminant(src)) if *src == v => {}
                (GetRefAuditKind::Option, OpKind::Field { base, .. }) if *base == v => {
                    let Some(res) = op.result else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    if visited.insert((res, GetRefAuditKind::Direct)) {
                        stack.push((res, GetRefAuditKind::Direct));
                    }
                }
                (
                    GetRefAuditKind::Option,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v => {
                    let next_kind = match path.as_slice() {
                        [] => GetRefAuditKind::OptionRef,
                        [Proj::Field { .. }] | [Proj::Downcast { .. }, Proj::Field { .. }] => {
                            GetRefAuditKind::Double
                        }
                        [Proj::Field { .. }, Proj::Deref]
                        | [Proj::Downcast { .. }, Proj::Field { .. }, Proj::Deref] => {
                            GetRefAuditKind::Direct
                        }
                        _ => return CalleeIdentityOutcome::Unsafe,
                    };
                    let Some(res) = op.result else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    if visited.insert((res, next_kind)) {
                        stack.push((res, next_kind));
                    }
                }
                (GetRefAuditKind::OptionRef, OpKind::Deref(src)) if *src == v => {
                    let Some(res) = op.result else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    if visited.insert((res, GetRefAuditKind::Option)) {
                        stack.push((res, GetRefAuditKind::Option));
                    }
                }
                (
                    GetRefAuditKind::OptionRef,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v => {
                    let next_kind = match path.as_slice() {
                        [Proj::Deref] => GetRefAuditKind::OptionRef,
                        [Proj::Deref, Proj::Field { .. }]
                        | [Proj::Deref, Proj::Downcast { .. }, Proj::Field { .. }] => {
                            GetRefAuditKind::Double
                        }
                        [Proj::Deref, Proj::Field { .. }, Proj::Deref]
                        | [Proj::Deref, Proj::Downcast { .. }, Proj::Field { .. }, Proj::Deref] => {
                            GetRefAuditKind::Direct
                        }
                        _ => return CalleeIdentityOutcome::Unsafe,
                    };
                    let Some(res) = op.result else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    if visited.insert((res, next_kind)) {
                        stack.push((res, next_kind));
                    }
                }
                (GetRefAuditKind::Double, OpKind::Deref(src)) if *src == v => {
                    let Some(res) = op.result else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    if visited.insert((res, GetRefAuditKind::Direct)) {
                        stack.push((res, GetRefAuditKind::Direct));
                    }
                }
                (
                    GetRefAuditKind::Double,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v => {
                    let next_kind = match path.as_slice() {
                        [Proj::Deref] => GetRefAuditKind::Double,
                        [Proj::Deref, Proj::Deref, rest @ ..]
                            if rest.iter().all(|p| {
                                matches!(p, Proj::Field { .. } | Proj::Downcast { .. })
                            }) =>
                        {
                            GetRefAuditKind::Direct
                        }
                        _ => return CalleeIdentityOutcome::Unsafe,
                    };
                    let Some(res) = op.result else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    if visited.insert((res, next_kind)) {
                        stack.push((res, next_kind));
                    }
                }
                (GetRefAuditKind::Direct, OpKind::Deref(src)) if *src == v => {
                    // Reads the scalar `V` value; reference identity is not observed.
                }
                (
                    GetRefAuditKind::Direct,
                    OpKind::Call {
                        args,
                        semantic: CallSemantic::Standard(std_op),
                        ..
                    },
                ) if is_slot_identity_free_rc_read_op(*std_op) && args.as_slice() == [v] => {
                    // `Rc::clone`/`NativeRcClone`, `Rc::deref`/`NativeRcDeref`, and strong/weak
                    // count queries only read the `Rc` handle value out of `&Rc<T>` without
                    // observing the outer `&Rc<T>` slot address.
                }
                (
                    GetRefAuditKind::Direct,
                    OpKind::Call {
                        args,
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::RcPtrEq | StandardOperation::RcSameAlloc,
                            ),
                        ..
                    },
                ) if args.len() == 2 && (args[0] == v || args[1] == v) => {
                    // `Rc::ptr_eq(&Rc<T>, &Rc<T>)` compares the pointee allocation identity inside
                    // each `Rc` handle without observing the outer `&Rc<T>` map slot address.
                }
                (
                    GetRefAuditKind::Direct,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        semantic: CallSemantic::Ordinary,
                        ..
                    },
                ) if interns
                    .str(*link_name)
                    .is_some_and(|s| callee_is_slot_identity_free_rc_op(shared, s, args, v)) =>
                {
                    // Leaf `Rc` read hooks do not consume recursion depth even when `CallSemantic`
                    // has not yet been tagged from `BodySemantic::Standard`.
                }
                (
                    _,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        semantic: CallSemantic::Ordinary,
                        ..
                    },
                ) if depth > 0 => {
                    // Bounded interprocedural audit for ordinary direct helpers (e.g. pre-O
                    // `Option::copied`, `Option::cloned`, `Option::is_some_and`, `Option::expect`,
                    // `PartialEq::eq`, `Clone::clone`, `Iterator::fold` closures) and standard
                    // `Rc` read hooks whose SSA body reads through `&V` without observing address.
                    let Some(callee_str) = interns.str(*link_name) else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    match audit_identity_free_callee(
                        shared,
                        callee_str,
                        args,
                        v,
                        kind,
                        depth,
                        visited_callees,
                    ) {
                        CalleeIdentityOutcome::Consumed => {}
                        CalleeIdentityOutcome::Returns(rk) => {
                            let Some(res) = op.result else {
                                return CalleeIdentityOutcome::Unsafe;
                            };
                            if visited.insert((res, rk)) {
                                stack.push((res, rk));
                            }
                        }
                        CalleeIdentityOutcome::Unsafe => return CalleeIdentityOutcome::Unsafe,
                    }
                }
                (
                    _,
                    OpKind::Call {
                        callee: RCallee::Indirect { function, .. },
                        args,
                        semantic: CallSemantic::Ordinary,
                        ..
                    },
                ) if depth > 0 => {
                    let mut def_map = vec![None; func.values.len()];
                    for b in &func.blocks {
                        for o in b.all_ops() {
                            if let Some(r) = o.result {
                                if let Some(slot) = def_map.get_mut(r.0 as usize) {
                                    *slot = Some(&o.kind);
                                }
                            }
                        }
                    }
                    let single_pred = build_single_pred_params(func);
                    let mut targets: BTreeSet<String> = BTreeSet::new();
                    if let Some(t) = resolve_indirect_fn_target(
                        func,
                        &interns.types,
                        interns,
                        &def_map,
                        &single_pred,
                        *function,
                    ) {
                        targets.insert(t.to_owned());
                    } else if func.sig.abi.spread.is_some() {
                        let Some((p_idx, derefed)) = trace_indirect_fn_to_entry_param(
                            func,
                            &def_map,
                            &single_pred,
                            *function,
                        ) else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        let mut visiting = BTreeSet::new();
                        let mut shim_targets = BTreeSet::new();
                        if !shared.forwarding_shims.resolve_targets(
                            shared,
                            func_name,
                            p_idx,
                            derefed,
                            6,
                            &mut visiting,
                            &mut shim_targets,
                        ) {
                            return CalleeIdentityOutcome::Unsafe;
                        }
                        targets.extend(shim_targets.into_iter().map(str::to_owned));
                    }
                    if targets.is_empty() {
                        return CalleeIdentityOutcome::Unsafe;
                    }
                    let mut combined_ret: Option<GetRefAuditKind> = None;
                    for target_str in &targets {
                        match audit_identity_free_callee(
                            shared,
                            target_str.as_str(),
                            args,
                            v,
                            kind,
                            depth,
                            visited_callees,
                        ) {
                            CalleeIdentityOutcome::Consumed => {}
                            CalleeIdentityOutcome::Returns(rk) => {
                                if let Some(prev) = combined_ret {
                                    if prev != rk {
                                        return CalleeIdentityOutcome::Unsafe;
                                    }
                                } else {
                                    combined_ret = Some(rk);
                                }
                            }
                            CalleeIdentityOutcome::Unsafe => return CalleeIdentityOutcome::Unsafe,
                        }
                    }
                    if let Some(rk) = combined_ret {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, rk)) {
                            stack.push((res, rk));
                        }
                    }
                }
                (GetRefAuditKind::Direct, OpKind::Aggregate { fields, .. }) => {
                    let Some(res) = op.result else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    let mut matches = fields.iter().enumerate().filter(|&(_, &f)| f == v);
                    let (Some((fi, _)), None) = (matches.next(), matches.next()) else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    let next_kind = if fields.len() == 1 {
                        GetRefAuditKind::Option
                    } else if let Ok(idx) = u32::try_from(fi) {
                        GetRefAuditKind::WrapperTuple(idx)
                    } else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    if visited.insert((res, next_kind)) {
                        stack.push((res, next_kind));
                    }
                }
                (GetRefAuditKind::Double, OpKind::Aggregate { fields, .. }) => {
                    let Some(res) = op.result else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    let mut matches = fields.iter().enumerate().filter(|&(_, &f)| f == v);
                    let (Some((fi, _)), None) = (matches.next(), matches.next()) else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    let Ok(idx) = u32::try_from(fi) else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    if visited.insert((res, GetRefAuditKind::WrapperDouble(idx))) {
                        stack.push((res, GetRefAuditKind::WrapperDouble(idx)));
                    }
                }
                (GetRefAuditKind::WrapperTuple(fi), OpKind::Field { base, field, .. })
                    if *base == v =>
                {
                    if *field == fi {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, GetRefAuditKind::Direct)) {
                            stack.push((res, GetRefAuditKind::Direct));
                        }
                    }
                }
                (GetRefAuditKind::WrapperDouble(fi), OpKind::Field { base, field, .. })
                    if *base == v =>
                {
                    if *field == fi {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, GetRefAuditKind::Double)) {
                            stack.push((res, GetRefAuditKind::Double));
                        }
                    }
                }
                (GetRefAuditKind::WrapperTupleRef(fi), OpKind::Deref(src)) if *src == v => {
                    let Some(res) = op.result else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    if visited.insert((res, GetRefAuditKind::WrapperTuple(fi))) {
                        stack.push((res, GetRefAuditKind::WrapperTuple(fi)));
                    }
                }
                (GetRefAuditKind::WrapperDoubleRef(fi), OpKind::Deref(src)) if *src == v => {
                    let Some(res) = op.result else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    if visited.insert((res, GetRefAuditKind::WrapperDouble(fi))) {
                        stack.push((res, GetRefAuditKind::WrapperDouble(fi)));
                    }
                }
                (
                    GetRefAuditKind::WrapperTuple(fi),
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v => match path.as_slice() {
                    [] => {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, GetRefAuditKind::WrapperTupleRef(fi))) {
                            stack.push((res, GetRefAuditKind::WrapperTupleRef(fi)));
                        }
                    }
                    [Proj::Field { field, .. }] if *field == fi => {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, GetRefAuditKind::Double)) {
                            stack.push((res, GetRefAuditKind::Double));
                        }
                    }
                    [Proj::Field { field, .. }, Proj::Deref, rest @ ..]
                        if *field == fi
                            && rest.iter().all(|p| {
                                matches!(p, Proj::Field { .. } | Proj::Downcast { .. })
                            }) =>
                    {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, GetRefAuditKind::Direct)) {
                            stack.push((res, GetRefAuditKind::Direct));
                        }
                    }
                    [Proj::Field { field, .. }, ..] if *field != fi => {}
                    _ => return CalleeIdentityOutcome::Unsafe,
                },
                (
                    GetRefAuditKind::WrapperTupleRef(fi),
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v => match path.as_slice() {
                    [Proj::Deref] => {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, GetRefAuditKind::WrapperTupleRef(fi))) {
                            stack.push((res, GetRefAuditKind::WrapperTupleRef(fi)));
                        }
                    }
                    [Proj::Deref, Proj::Field { field, .. }] if *field == fi => {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, GetRefAuditKind::Double)) {
                            stack.push((res, GetRefAuditKind::Double));
                        }
                    }
                    [Proj::Deref, Proj::Field { field, .. }, Proj::Deref, rest @ ..]
                        if *field == fi
                            && rest.iter().all(|p| {
                                matches!(p, Proj::Field { .. } | Proj::Downcast { .. })
                            }) =>
                    {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, GetRefAuditKind::Direct)) {
                            stack.push((res, GetRefAuditKind::Direct));
                        }
                    }
                    [Proj::Deref, Proj::Field { field, .. }, ..] if *field != fi => {}
                    _ => return CalleeIdentityOutcome::Unsafe,
                },
                (
                    GetRefAuditKind::WrapperDouble(fi),
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v => match path.as_slice() {
                    [] => {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, GetRefAuditKind::WrapperDoubleRef(fi))) {
                            stack.push((res, GetRefAuditKind::WrapperDoubleRef(fi)));
                        }
                    }
                    [Proj::Field { field, .. }, Proj::Deref] if *field == fi => {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, GetRefAuditKind::Double)) {
                            stack.push((res, GetRefAuditKind::Double));
                        }
                    }
                    [Proj::Field { field, .. }, Proj::Deref, Proj::Deref, rest @ ..]
                        if *field == fi
                            && rest.iter().all(|p| {
                                matches!(p, Proj::Field { .. } | Proj::Downcast { .. })
                            }) =>
                    {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, GetRefAuditKind::Direct)) {
                            stack.push((res, GetRefAuditKind::Direct));
                        }
                    }
                    [Proj::Field { field, .. }, ..] if *field != fi => {}
                    _ => return CalleeIdentityOutcome::Unsafe,
                },
                (
                    GetRefAuditKind::WrapperDoubleRef(fi),
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v => match path.as_slice() {
                    [Proj::Deref] => {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, GetRefAuditKind::WrapperDoubleRef(fi))) {
                            stack.push((res, GetRefAuditKind::WrapperDoubleRef(fi)));
                        }
                    }
                    [Proj::Deref, Proj::Field { field, .. }, Proj::Deref] if *field == fi => {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, GetRefAuditKind::Double)) {
                            stack.push((res, GetRefAuditKind::Double));
                        }
                    }
                    [Proj::Deref, Proj::Field { field, .. }, Proj::Deref, Proj::Deref, rest @ ..]
                        if *field == fi
                            && rest.iter().all(|p| {
                                matches!(p, Proj::Field { .. } | Proj::Downcast { .. })
                            }) =>
                    {
                        let Some(res) = op.result else {
                            return CalleeIdentityOutcome::Unsafe;
                        };
                        if visited.insert((res, GetRefAuditKind::Direct)) {
                            stack.push((res, GetRefAuditKind::Direct));
                        }
                    }
                    [Proj::Deref, Proj::Field { field, .. }, ..] if *field != fi => {}
                    _ => return CalleeIdentityOutcome::Unsafe,
                },
                (
                    GetRefAuditKind::Direct,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v => {
                    let next_kind = if path.is_empty() {
                        GetRefAuditKind::Double
                    } else if matches!(path.first(), Some(Proj::Deref))
                        && path[1..]
                            .iter()
                            .all(|p| matches!(p, Proj::Field { .. } | Proj::Downcast { .. }))
                    {
                        GetRefAuditKind::Direct
                    } else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    let Some(res) = op.result else {
                        return CalleeIdentityOutcome::Unsafe;
                    };
                    if visited.insert((res, next_kind)) {
                        stack.push((res, next_kind));
                    }
                }
                (_, OpKind::CellStore { cell, v: src }) if *src == v => {
                    // Track single-store, immutable-view-only local cells (e.g. pre-SROA
                    // `let opt = map.get(&k); if opt.is_some() { ... }`).
                    let mut store_count = 0usize;
                    let mut derived: Vec<(ValueId, GetRefAuditKind)> = Vec::new();
                    let mut cell_ok = true;
                    for b in &func.blocks {
                        for o in b.all_ops() {
                            match &o.kind {
                                OpKind::CellStore { cell: c, .. } if c == cell => {
                                    store_count += 1;
                                    if store_count > 1 {
                                        cell_ok = false;
                                        break;
                                    }
                                }
                                OpKind::CellLoad(c) if c == cell => {
                                    let Some(res) = o.result else {
                                        cell_ok = false;
                                        break;
                                    };
                                    derived.push((res, kind));
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path,
                                    mutable: false,
                                } if c == cell => {
                                    let Some(res) = o.result else {
                                        cell_ok = false;
                                        break;
                                    };
                                    let next_kind = match (kind, path.as_slice()) {
                                        (GetRefAuditKind::Option, []) => {
                                            Some(GetRefAuditKind::OptionRef)
                                        }
                                        (
                                            GetRefAuditKind::Option,
                                            [Proj::Field { .. }]
                                            | [Proj::Downcast { .. }, Proj::Field { .. }],
                                        ) => Some(GetRefAuditKind::Double),
                                        (
                                            GetRefAuditKind::Option,
                                            [Proj::Field { .. }, Proj::Deref]
                                            | [Proj::Downcast { .. }, Proj::Field { .. }, Proj::Deref],
                                        ) => Some(GetRefAuditKind::Direct),
                                        (GetRefAuditKind::Direct, []) => {
                                            Some(GetRefAuditKind::Double)
                                        }
                                        (GetRefAuditKind::Direct, p)
                                            if matches!(p.first(), Some(Proj::Deref))
                                                && p[1..].iter().all(|pr| {
                                                    matches!(
                                                        pr,
                                                        Proj::Field { .. } | Proj::Downcast { .. }
                                                    )
                                                }) =>
                                        {
                                            Some(GetRefAuditKind::Direct)
                                        }
                                        (GetRefAuditKind::Double, [Proj::Deref]) => {
                                            Some(GetRefAuditKind::Double)
                                        }
                                        (
                                            GetRefAuditKind::Double,
                                            [Proj::Deref, Proj::Deref, rest @ ..],
                                        ) if rest.iter().all(|pr| {
                                            matches!(pr, Proj::Field { .. } | Proj::Downcast { .. })
                                        }) =>
                                        {
                                            Some(GetRefAuditKind::Direct)
                                        }
                                        (GetRefAuditKind::WrapperTuple(fi), []) => {
                                            Some(GetRefAuditKind::WrapperTupleRef(fi))
                                        }
                                        (
                                            GetRefAuditKind::WrapperTuple(fi),
                                            [Proj::Field { field, .. }],
                                        ) if *field == fi => Some(GetRefAuditKind::Double),
                                        (
                                            GetRefAuditKind::WrapperTuple(fi),
                                            [Proj::Field { field, .. }, Proj::Deref, rest @ ..],
                                        ) if *field == fi
                                            && rest.iter().all(|pr| {
                                                matches!(
                                                    pr,
                                                    Proj::Field { .. } | Proj::Downcast { .. }
                                                )
                                            }) =>
                                        {
                                            Some(GetRefAuditKind::Direct)
                                        }
                                        (
                                            GetRefAuditKind::WrapperTuple(fi),
                                            [Proj::Field { field, .. }, ..],
                                        ) if *field != fi => None,
                                        (GetRefAuditKind::WrapperTupleRef(fi), [Proj::Deref]) => {
                                            Some(GetRefAuditKind::WrapperTupleRef(fi))
                                        }
                                        (
                                            GetRefAuditKind::WrapperTupleRef(fi),
                                            [Proj::Deref, Proj::Field { field, .. }],
                                        ) if *field == fi => Some(GetRefAuditKind::Double),
                                        (
                                            GetRefAuditKind::WrapperTupleRef(fi),
                                            [Proj::Deref, Proj::Field { field, .. }, Proj::Deref, rest @ ..],
                                        ) if *field == fi
                                            && rest.iter().all(|pr| {
                                                matches!(
                                                    pr,
                                                    Proj::Field { .. } | Proj::Downcast { .. }
                                                )
                                            }) =>
                                        {
                                            Some(GetRefAuditKind::Direct)
                                        }
                                        (
                                            GetRefAuditKind::WrapperTupleRef(fi),
                                            [Proj::Deref, Proj::Field { field, .. }, ..],
                                        ) if *field != fi => None,
                                        (GetRefAuditKind::WrapperDouble(fi), []) => {
                                            Some(GetRefAuditKind::WrapperDoubleRef(fi))
                                        }
                                        (
                                            GetRefAuditKind::WrapperDouble(fi),
                                            [Proj::Field { field, .. }, Proj::Deref],
                                        ) if *field == fi => Some(GetRefAuditKind::Double),
                                        (
                                            GetRefAuditKind::WrapperDouble(fi),
                                            [Proj::Field { field, .. }, Proj::Deref, Proj::Deref, rest @ ..],
                                        ) if *field == fi
                                            && rest.iter().all(|pr| {
                                                matches!(
                                                    pr,
                                                    Proj::Field { .. } | Proj::Downcast { .. }
                                                )
                                            }) =>
                                        {
                                            Some(GetRefAuditKind::Direct)
                                        }
                                        (
                                            GetRefAuditKind::WrapperDouble(fi),
                                            [Proj::Field { field, .. }, ..],
                                        ) if *field != fi => None,
                                        (GetRefAuditKind::WrapperDoubleRef(fi), [Proj::Deref]) => {
                                            Some(GetRefAuditKind::WrapperDoubleRef(fi))
                                        }
                                        (
                                            GetRefAuditKind::WrapperDoubleRef(fi),
                                            [Proj::Deref, Proj::Field { field, .. }, Proj::Deref],
                                        ) if *field == fi => Some(GetRefAuditKind::Double),
                                        (
                                            GetRefAuditKind::WrapperDoubleRef(fi),
                                            [Proj::Deref, Proj::Field { field, .. }, Proj::Deref, Proj::Deref, rest @ ..],
                                        ) if *field == fi
                                            && rest.iter().all(|pr| {
                                                matches!(
                                                    pr,
                                                    Proj::Field { .. } | Proj::Downcast { .. }
                                                )
                                            }) =>
                                        {
                                            Some(GetRefAuditKind::Direct)
                                        }
                                        (
                                            GetRefAuditKind::WrapperDoubleRef(fi),
                                            [Proj::Deref, Proj::Field { field, .. }, ..],
                                        ) if *field != fi => None,
                                        _ => {
                                            cell_ok = false;
                                            break;
                                        }
                                    };
                                    if let Some(nk) = next_kind {
                                        derived.push((res, nk));
                                    }
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    mutable: true,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    ..
                                } if c == cell => {
                                    cell_ok = false;
                                    break;
                                }
                                OpKind::Drop {
                                    root: Root::Cell(c),
                                    glue,
                                    ..
                                } if c == cell && *glue != DropGlue::None => {
                                    cell_ok = false;
                                    break;
                                }
                                OpKind::Const(_)
                                | OpKind::Copy(_)
                                | OpKind::Move(_)
                                | OpKind::Aggregate { .. }
                                | OpKind::Repeat { .. }
                                | OpKind::Field { .. }
                                | OpKind::SetField { .. }
                                | OpKind::Discriminant(_)
                                | OpKind::SetDiscriminant { .. }
                                | OpKind::CellAlloc(_)
                                | OpKind::CellLoad(_)
                                | OpKind::CellStore { .. }
                                | OpKind::BorrowView { .. }
                                | OpKind::RawView { .. }
                                | OpKind::SliceView { .. }
                                | OpKind::Deref(_)
                                | OpKind::StoreThrough { .. }
                                | OpKind::Binary { .. }
                                | OpKind::Unary { .. }
                                | OpKind::Cast { .. }
                                | OpKind::Call { .. }
                                | OpKind::Intrinsic { .. }
                                | OpKind::Host { .. }
                                | OpKind::Drop { .. }
                                | OpKind::Assert { .. }
                                | OpKind::SpillRead(_)
                                | OpKind::SpillWrite { .. }
                                | OpKind::NativeMap(_)
                                | OpKind::NativeRc(_)
                                | OpKind::NativeVec(_)
                                | OpKind::SoaVec(_)
                                | OpKind::VtableEq { .. } => {}
                            }
                        }
                        if !cell_ok {
                            break;
                        }
                    }
                    if !cell_ok || store_count != 1 {
                        return CalleeIdentityOutcome::Unsafe;
                    }
                    for item in derived {
                        if visited.insert(item) {
                            stack.push(item);
                        }
                    }
                }
                _ => return CalleeIdentityOutcome::Unsafe,
            }
        }
    }
    match returned_kind {
        Some(rk) => CalleeIdentityOutcome::Returns(rk),
        None => CalleeIdentityOutcome::Consumed,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum PairRefAuditKind {
    /// `Option<(&K, &V)>` or `ControlFlow<(&K, &V), _>` carrying a pair in a single-field variant.
    Option,
    /// `(&K, &V)` pair extracted from `Option` / `ControlFlow`.
    Pair,
    /// `&(&K, &V)` borrowed pair (e.g. `Iterator::find` predicate argument).
    DoublePair,
    /// Tuple wrapper (e.g. `FnMut::call_mut` argument `(accum, (&K, &V))`) carrying `Pair` at `field`.
    WrapperTuple(u32),
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum PairCalleeOutcome {
    Consumed,
    Returns(PairRefAuditKind),
    Unsafe,
}

/// True when `opt_pair` (an `Option<(&K, &V)>` returned by `GetKeyValue`, `HostIter::next`, or
/// `MapIter::next`) only unpacks the pair and consumes its `&V` (field 1) without observing `&V`'s
/// address identity (e.g. only dereferencing `V`, cloning/derefing `Rc<T>`, passing through
/// iterator combinators like `try_fold`/`any`/`find`, or discarding `&V`).
/// Field 0 (`&K`) is unconstrained because key lowering does not depend on value-slot unboxing.
fn get_pair_result_is_identity_free(
    shared: &SharedFuncAudit<'_>,
    interns: &Interns,
    func_name: &str,
    func: &Func,
    uses: &FuncUses<'_>,
    opt_pair: ValueId,
) -> bool {
    let mut visited_callees = BTreeSet::new();
    get_pair_result_is_identity_free_rec(
        shared,
        interns,
        func_name,
        func,
        uses,
        opt_pair,
        PairRefAuditKind::Option,
        false,
        6,
        &mut visited_callees,
    ) == PairCalleeOutcome::Consumed
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "interprocedural pair-reference worklist tracks Option/Pair/DoublePair/WrapperTuple across iterator combinators"
)]
fn get_pair_result_is_identity_free_rec(
    shared: &SharedFuncAudit<'_>,
    interns: &Interns,
    func_name: &str,
    func: &Func,
    uses: &FuncUses<'_>,
    root_val: ValueId,
    initial_kind: PairRefAuditKind,
    allow_return: bool,
    depth: u8,
    visited_callees: &mut BTreeSet<JsName>,
) -> PairCalleeOutcome {
    let mut visited = BTreeSet::new();
    let mut stack = vec![(root_val, initial_kind)];
    visited.insert((root_val, initial_kind));
    let mut returned_kind: Option<PairRefAuditKind> = None;
    let check_val_ref = |val: ValueId, kind: GetRefAuditKind| -> bool {
        let mut vc = BTreeSet::new();
        get_result_is_identity_free_from(
            shared, interns, func_name, func, uses, val, kind, false, 8, &mut vc,
        ) == CalleeIdentityOutcome::Consumed
    };

    while let Some((v, kind)) = stack.pop() {
        for &b_id in uses.term_uses.get(v.0 as usize).into_iter().flatten() {
            let term = &func.blocks[b_id].term;
            match term {
                RTerm::Goto(_) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
                    if let RTerm::Switch { scrut, .. } = *term {
                        if scrut == v {
                            return PairCalleeOutcome::Unsafe;
                        }
                    }
                    for (target, args) in term.edges() {
                        for (idx, &arg) in args.iter().enumerate() {
                            if arg == v {
                                let Some(&param) = func.blocks[target].params.get(idx) else {
                                    return PairCalleeOutcome::Unsafe;
                                };
                                if visited.insert((param, kind)) {
                                    stack.push((param, kind));
                                }
                            }
                        }
                    }
                }
                RTerm::Return(Some(ret_v)) if allow_return && *ret_v == v => {
                    if let Some(prev) = returned_kind {
                        if prev != kind {
                            return PairCalleeOutcome::Unsafe;
                        }
                    } else {
                        returned_kind = Some(kind);
                    }
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {
                    return PairCalleeOutcome::Unsafe;
                }
            }
        }

        for &(_, _, op) in uses.op_uses.get(v.0 as usize).into_iter().flatten() {
            match (kind, &op.kind) {
                (
                    _,
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    },
                ) if *r == v => {}
                (
                    _,
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    },
                ) if *src == v => {
                    let Some(res) = op.result else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    if visited.insert((res, kind)) {
                        stack.push((res, kind));
                    }
                }
                (PairRefAuditKind::Option, OpKind::Discriminant(src)) if *src == v => {}
                (PairRefAuditKind::Option, OpKind::Field { base, .. }) if *base == v => {
                    let Some(res) = op.result else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    if visited.insert((res, PairRefAuditKind::Pair)) {
                        stack.push((res, PairRefAuditKind::Pair));
                    }
                }
                (
                    PairRefAuditKind::Option,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v => {
                    let Some(res) = op.result else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    match path.as_slice() {
                        [Proj::Field { .. }] | [Proj::Downcast { .. }, Proj::Field { .. }] => {
                            if visited.insert((res, PairRefAuditKind::DoublePair)) {
                                stack.push((res, PairRefAuditKind::DoublePair));
                            }
                        }
                        [Proj::Field { .. }, Proj::Field { field: 0, .. }, ..]
                        | [Proj::Downcast { .. }, Proj::Field { .. }, Proj::Field { field: 0, .. }, ..] =>
                            {}
                        [Proj::Field { .. }, Proj::Field { field: 1, .. }]
                        | [Proj::Downcast { .. }, Proj::Field { .. }, Proj::Field { field: 1, .. }] => {
                            if !check_val_ref(res, GetRefAuditKind::Double) {
                                return PairCalleeOutcome::Unsafe;
                            }
                        }
                        [Proj::Field { .. }, Proj::Field { field: 1, .. }, Proj::Deref]
                        | [Proj::Downcast { .. }, Proj::Field { .. }, Proj::Field { field: 1, .. }, Proj::Deref] => {
                            if !check_val_ref(res, GetRefAuditKind::Direct) {
                                return PairCalleeOutcome::Unsafe;
                            }
                        }
                        _ => return PairCalleeOutcome::Unsafe,
                    }
                }
                (PairRefAuditKind::DoublePair, OpKind::Deref(src)) if *src == v => {
                    let Some(res) = op.result else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    if visited.insert((res, PairRefAuditKind::Pair)) {
                        stack.push((res, PairRefAuditKind::Pair));
                    }
                }
                (
                    PairRefAuditKind::DoublePair,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v => {
                    let Some(res) = op.result else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    match path.as_slice() {
                        [Proj::Deref] => {
                            if visited.insert((res, PairRefAuditKind::DoublePair)) {
                                stack.push((res, PairRefAuditKind::DoublePair));
                            }
                        }
                        [Proj::Deref, Proj::Field { field: 0, .. }, ..] => {}
                        [Proj::Deref, Proj::Field { field: 1, .. }] => {
                            if !check_val_ref(res, GetRefAuditKind::Double) {
                                return PairCalleeOutcome::Unsafe;
                            }
                        }
                        [Proj::Deref, Proj::Field { field: 1, .. }, Proj::Deref] => {
                            if !check_val_ref(res, GetRefAuditKind::Direct) {
                                return PairCalleeOutcome::Unsafe;
                            }
                        }
                        _ => return PairCalleeOutcome::Unsafe,
                    }
                }
                (PairRefAuditKind::Pair, OpKind::Field { base, field: 0, .. }) if *base == v => {}
                (PairRefAuditKind::Pair, OpKind::Field { base, field: 1, .. }) if *base == v => {
                    let Some(res) = op.result else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    if !check_val_ref(res, GetRefAuditKind::Direct) {
                        return PairCalleeOutcome::Unsafe;
                    }
                }
                (
                    PairRefAuditKind::Pair,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v => {
                    let Some(res) = op.result else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    match path.as_slice() {
                        [] => {
                            if visited.insert((res, PairRefAuditKind::DoublePair)) {
                                stack.push((res, PairRefAuditKind::DoublePair));
                            }
                        }
                        [Proj::Field { field: 0, .. }, ..] => {}
                        [Proj::Field { field: 1, .. }] => {
                            if !check_val_ref(res, GetRefAuditKind::Double) {
                                return PairCalleeOutcome::Unsafe;
                            }
                        }
                        [Proj::Field { field: 1, .. }, Proj::Deref] => {
                            if !check_val_ref(res, GetRefAuditKind::Direct) {
                                return PairCalleeOutcome::Unsafe;
                            }
                        }
                        _ => return PairCalleeOutcome::Unsafe,
                    }
                }
                (PairRefAuditKind::Pair, OpKind::Aggregate { fields, .. }) => {
                    let Some(res) = op.result else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    let mut matches = fields.iter().enumerate().filter(|&(_, &f)| f == v);
                    let (Some((fi, _)), None) = (matches.next(), matches.next()) else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    let next_kind = if fields.len() == 1 {
                        PairRefAuditKind::Option
                    } else if let Ok(idx) = u32::try_from(fi) {
                        PairRefAuditKind::WrapperTuple(idx)
                    } else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    if visited.insert((res, next_kind)) {
                        stack.push((res, next_kind));
                    }
                }
                (PairRefAuditKind::WrapperTuple(fi), OpKind::Field { base, field, .. })
                    if *base == v =>
                {
                    if *field == fi {
                        let Some(res) = op.result else {
                            return PairCalleeOutcome::Unsafe;
                        };
                        if visited.insert((res, PairRefAuditKind::Pair)) {
                            stack.push((res, PairRefAuditKind::Pair));
                        }
                    }
                }
                (
                    PairRefAuditKind::WrapperTuple(fi),
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v => match path.as_slice() {
                    [Proj::Field { field, .. }] if *field == fi => {
                        let Some(res) = op.result else {
                            return PairCalleeOutcome::Unsafe;
                        };
                        if visited.insert((res, PairRefAuditKind::DoublePair)) {
                            stack.push((res, PairRefAuditKind::DoublePair));
                        }
                    }
                    [Proj::Field { field, .. }, ..] if *field != fi => {}
                    _ => return PairCalleeOutcome::Unsafe,
                },
                (
                    _,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        semantic: CallSemantic::Ordinary,
                        ..
                    },
                ) if depth > 0 => {
                    let Some(callee_str) = interns.str(*link_name) else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    if shared.supported_map_items.contains_key(callee_str)
                        || shared.excluded_replaced_bodies.contains_key(callee_str)
                        || !(shared.is_audited_fn)(callee_str)
                    {
                        return PairCalleeOutcome::Unsafe;
                    }
                    let Some(callee_item) = shared.table.get(callee_str) else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    if callee_item.jir.semantic() != Some(BodySemantic::Ordinary) {
                        return PairCalleeOutcome::Unsafe;
                    }
                    let Some(callee_interns) = callee_item.jir.interns() else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    let Some(callee_func) = (shared.lookup_func)(callee_str) else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    let Some(entry_block) = callee_func.blocks.get(RBlockId(0)) else {
                        return PairCalleeOutcome::Unsafe;
                    };
                    if entry_block.params.len() != args.len() {
                        return PairCalleeOutcome::Unsafe;
                    }
                    let callee_key = JsName::new(callee_str.to_owned());
                    if !visited_callees.insert(callee_key.clone()) {
                        return PairCalleeOutcome::Unsafe;
                    }
                    let callee_uses = FuncUses::build(callee_func);
                    let mut combined_ret: Option<PairRefAuditKind> = None;
                    let mut ok = true;
                    for (idx, &arg) in args.iter().enumerate() {
                        if arg != v {
                            continue;
                        }
                        let param = entry_block.params[idx];
                        match get_pair_result_is_identity_free_rec(
                            shared,
                            callee_interns,
                            callee_str,
                            callee_func,
                            &callee_uses,
                            param,
                            kind,
                            true,
                            depth - 1,
                            visited_callees,
                        ) {
                            PairCalleeOutcome::Consumed => {}
                            PairCalleeOutcome::Returns(rk) => {
                                if let Some(prev) = combined_ret {
                                    if prev != rk {
                                        ok = false;
                                        break;
                                    }
                                } else {
                                    combined_ret = Some(rk);
                                }
                            }
                            PairCalleeOutcome::Unsafe => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    visited_callees.remove(&callee_key);
                    if !ok {
                        return PairCalleeOutcome::Unsafe;
                    }
                    if let Some(rk) = combined_ret {
                        let Some(res) = op.result else {
                            return PairCalleeOutcome::Unsafe;
                        };
                        if visited.insert((res, rk)) {
                            stack.push((res, rk));
                        }
                    }
                }
                _ => return PairCalleeOutcome::Unsafe,
            }
        }
    }
    match returned_kind {
        Some(rk) => PairCalleeOutcome::Returns(rk),
        None => PairCalleeOutcome::Consumed,
    }
}

fn is_pure_scalar_intrinsic(name: &str) -> bool {
    matches!(
        IntrinsicId::from_name(name),
        IntrinsicId::WrappingArith(_)
            | IntrinsicId::SaturatingArith(_)
            | IntrinsicId::OverflowingArith(_)
            | IntrinsicId::BitOp(_)
            | IntrinsicId::FloatOp(_)
            | IntrinsicId::ThreeWayCompare
            | IntrinsicId::CarryingMulAdd
            | IntrinsicId::SelectUnpredictable
            | IntrinsicId::Likely
            | IntrinsicId::Unlikely
            | IntrinsicId::Assume
            | IntrinsicId::BlackBox
            | IntrinsicId::ColdPath
            | IntrinsicId::AssertInhabited
            | IntrinsicId::SizeOf
            | IntrinsicId::AlignOf
            | IntrinsicId::PrefAlignOf
            | IntrinsicId::SizeOfVal
            | IntrinsicId::AlignOfVal
            | IntrinsicId::MinAlignOfVal
            | IntrinsicId::NeedsDrop
            | IntrinsicId::DiscriminantValue
            | IntrinsicId::VariantCount
            | IntrinsicId::UbChecks
            | IntrinsicId::ContractChecks
            | IntrinsicId::OverflowChecks
            | IntrinsicId::IsValStaticallyKnown
    )
}

/// True when `opt_ref` (an `Option<&mut V>` returned by `map.get_mut(&k)` at `(call_bb, call_idx)`)
/// never escapes as `&mut V` or observes slot address identity, and only unpacks, reads (`Deref`
/// or identity-free shared reborrows / `Rc` read hooks), drops via slot-identity-free glue, or
/// writes (`StoreThrough`) locally without crossing any barrier that could mutate `map_ty`.
///
/// Tier-2 JS `Map`/`AdaptiveStrMap` may then keep direct `V` unboxed: `native_map_fold` folds
/// barrier-free writes directly into `m.set(k, val)`, and remaining local writes lower via
/// `lower_unboxed_mut_slot_ref`'s null-prototype accessor proxy (`get`/`set`).
#[expect(
    clippy::too_many_arguments,
    reason = "local get_mut verifier threads shared audit tables, map type, function context, and call location"
)]
fn get_mut_result_is_local_only(
    shared: &SharedFuncAudit<'_>,
    map_ty: TypeId,
    func_name: &str,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    uses: &FuncUses<'_>,
    call_bb: RBlockId,
    call_idx: usize,
    opt_ref: ValueId,
) -> bool {
    get_mut_result_is_local_only_from(
        shared,
        map_ty,
        func_name,
        func,
        types,
        interns,
        uses,
        call_bb,
        call_idx,
        opt_ref,
        GetRefAuditKind::Option,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "local-only get_mut audit inspects shared tables, map type, function ops, types, interns, and use tables"
)]
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive OpKind/RTerm locality verifier for Option<&mut V> get_mut handles"
)]
fn get_mut_result_is_local_only_from(
    shared: &SharedFuncAudit<'_>,
    map_ty: TypeId,
    func_name: &str,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    uses: &FuncUses<'_>,
    call_bb: RBlockId,
    call_idx: usize,
    root_val: ValueId,
    initial_kind: GetRefAuditKind,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack = vec![(root_val, initial_kind)];
    visited.insert((root_val, initial_kind));
    let mut access_locs: Vec<(RBlockId, usize)> = Vec::new();
    let mut tracked_stores: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut tracked_drops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

    while let Some((v, kind)) = stack.pop() {
        for &b_id in uses.term_uses.get(v.0 as usize).into_iter().flatten() {
            let term = &func.blocks[b_id].term;
            match term {
                RTerm::Goto(_) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
                    if let RTerm::Switch { scrut, .. } = *term {
                        if scrut == v {
                            return false;
                        }
                    }
                    for (target, args) in term.edges() {
                        for (idx, &arg) in args.iter().enumerate() {
                            if arg == v {
                                let Some(&param) = func.blocks[target].params.get(idx) else {
                                    return false;
                                };
                                if visited.insert((param, kind)) {
                                    stack.push((param, kind));
                                }
                            }
                        }
                    }
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => return false,
            }
        }

        for &(use_bb, use_idx, op) in uses.op_uses.get(v.0 as usize).into_iter().flatten() {
            match (kind, &op.kind) {
                (
                    _,
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    },
                ) if *r == v && path.is_empty() => {}
                (
                    GetRefAuditKind::Direct,
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue,
                    },
                ) if *r == v
                    && path.as_slice() == [Proj::Deref]
                    && drop_glue_is_slot_identity_free(shared, interns, glue) =>
                {
                    access_locs.push((use_bb, use_idx));
                    tracked_drops.insert((use_bb, use_idx));
                }
                (
                    _,
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    },
                ) if *src == v => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, kind)) {
                        stack.push((res, kind));
                    }
                }
                (GetRefAuditKind::Option, OpKind::Discriminant(src)) if *src == v => {}
                (GetRefAuditKind::Option, OpKind::Field { base, .. }) if *base == v => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, GetRefAuditKind::Direct)) {
                        stack.push((res, GetRefAuditKind::Direct));
                    }
                }
                (
                    GetRefAuditKind::Option,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    },
                ) if *r == v => {
                    let next_kind = match path.as_slice() {
                        [Proj::Field { .. }] | [Proj::Downcast { .. }, Proj::Field { .. }] => {
                            GetRefAuditKind::Double
                        }
                        [Proj::Field { .. }, Proj::Deref]
                        | [Proj::Downcast { .. }, Proj::Field { .. }, Proj::Deref] => {
                            GetRefAuditKind::Direct
                        }
                        _ => return false,
                    };
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, next_kind)) {
                        stack.push((res, next_kind));
                    }
                }
                (GetRefAuditKind::Double, OpKind::Deref(src)) if *src == v => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, GetRefAuditKind::Direct)) {
                        stack.push((res, GetRefAuditKind::Direct));
                    }
                }
                (GetRefAuditKind::Direct, OpKind::Deref(src)) if *src == v => {
                    access_locs.push((use_bb, use_idx));
                }
                (GetRefAuditKind::Direct, OpKind::StoreThrough { ptr, v: val })
                    if *ptr == v && *val != v =>
                {
                    access_locs.push((use_bb, use_idx));
                    tracked_stores.insert((use_bb, use_idx));
                }
                (
                    GetRefAuditKind::Direct,
                    OpKind::Call {
                        args,
                        semantic: CallSemantic::Standard(std_op),
                        ..
                    },
                ) if (is_slot_identity_free_rc_read_op(*std_op) && args.as_slice() == [v])
                    || (matches!(
                        std_op,
                        StandardOperation::RcPtrEq | StandardOperation::RcSameAlloc
                    ) && args.len() == 2
                        && (args[0] == v || args[1] == v)) =>
                {
                    access_locs.push((use_bb, use_idx));
                }
                (
                    GetRefAuditKind::Direct,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        semantic: CallSemantic::Ordinary,
                        ..
                    },
                ) if interns
                    .str(*link_name)
                    .is_some_and(|s| callee_is_slot_identity_free_rc_op(shared, s, args, v)) =>
                {
                    access_locs.push((use_bb, use_idx));
                }
                (GetRefAuditKind::Direct, OpKind::Aggregate { fields, .. })
                    if fields.as_slice() == [v] =>
                {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, GetRefAuditKind::Option)) {
                        stack.push((res, GetRefAuditKind::Option));
                    }
                }
                (
                    GetRefAuditKind::Direct,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v
                    && matches!(path.first(), Some(Proj::Deref))
                    && path[1..]
                        .iter()
                        .all(|p| matches!(p, Proj::Field { .. } | Proj::Downcast { .. })) =>
                {
                    // Immutable shared reborrow (`&*r` / `&(*r).field`): sound whenever its uses
                    // are proven identity-free (e.g. passing `&Rc<T>` to a read-only helper before
                    // overwriting `*r = next`). Mutable `&mut V` reborrows still stay in the
                    // mutable worklist and fail closed if passed to any callee.
                    let Some(res) = op.result else {
                        return false;
                    };
                    let mut vc = BTreeSet::new();
                    if get_result_is_identity_free_from(
                        shared,
                        interns,
                        func_name,
                        func,
                        uses,
                        res,
                        GetRefAuditKind::Direct,
                        false,
                        8,
                        &mut vc,
                    ) != CalleeIdentityOutcome::Consumed
                    {
                        return false;
                    }
                    access_locs.push((use_bb, use_idx));
                }
                (
                    GetRefAuditKind::Direct,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: true,
                    },
                ) if *r == v && path.as_slice() == [Proj::Deref] => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, GetRefAuditKind::Direct)) {
                        stack.push((res, GetRefAuditKind::Direct));
                    }
                }
                _ => return false,
            }
        }
    }

    if access_locs.is_empty() {
        return true;
    }

    // Verify no path from `(call_bb, call_idx)` to any `Deref`, `StoreThrough`, `Drop`, or
    // shared reborrow crosses a host/foreign/indirect/virtual call, a spill, or any operation
    // that could mutate or rehash `map_ty`. Audited direct calls, unrelated field/cell stores,
    // and verified drops that do not touch `map_ty` cannot invalidate the map entry while `&mut V`
    // holds an exclusive borrow of the audited native map.
    let is_barrier = |bb: RBlockId, oi: usize, op: &Op| -> bool {
        match &op.kind {
            OpKind::Host { .. } | OpKind::SpillRead(_) | OpKind::SpillWrite { .. } => true,
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                if semantic.is_host() {
                    return true;
                }
                match callee {
                    RCallee::Nop => false,
                    RCallee::Direct { link_name, .. } => {
                        let Some(callee_str) = interns.str(*link_name) else {
                            return true;
                        };
                        if let Some(info) = shared.supported_map_items.get(callee_str) {
                            if info.map_ty == map_ty {
                                return true;
                            }
                        }
                        let callee_audited = (shared.is_audited_fn)(callee_str)
                            || matches!(semantic, CallSemantic::Standard(_));
                        if !callee_audited {
                            return true;
                        }
                        args.iter()
                            .any(|&a| ty_mentions_map_ty(types, func.values[a].ty, map_ty))
                    }
                    RCallee::Foreign { .. }
                    | RCallee::Runtime { .. }
                    | RCallee::Indirect { .. }
                    | RCallee::Virtual { .. } => true,
                }
            }
            OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                ty_mentions_map_ty(types, func.values[*base].ty, map_ty)
            }
            OpKind::CellStore { cell, .. } => {
                ty_mentions_map_ty(types, func.cells[*cell].ty, map_ty)
            }
            OpKind::Drop { glue, .. } => match glue {
                DropGlue::None => false,
                DropGlue::Dynamic => true,
                DropGlue::Direct(target) => {
                    if tracked_drops.contains(&(bb, oi)) {
                        return false;
                    }
                    let Some(target_str) = interns.str(target.link_name) else {
                        return true;
                    };
                    if shared
                        .supported_map_items
                        .get(target_str)
                        .is_some_and(|info| info.map_ty == map_ty)
                    {
                        return true;
                    }
                    let is_safe_glue = (shared.is_audited_fn)(target_str)
                        || shared.excluded_replaced_bodies.contains_key(target_str)
                        || drop_glue_is_slot_identity_free(shared, interns, glue);
                    !is_safe_glue
                }
            },
            OpKind::StoreThrough { ptr, .. } => {
                if tracked_stores.contains(&(bb, oi)) {
                    return false;
                }
                ty_mentions_map_ty(types, func.values[*ptr].ty, map_ty)
            }
            OpKind::Intrinsic { name, .. } => {
                !interns.str(*name).is_some_and(is_pure_scalar_intrinsic)
            }
            OpKind::NativeMap(nm) => {
                nm.meta.map_ty == map_ty
                    && !matches!(
                        nm.action,
                        mires_jir_ssa::repr::NativeMapAction::SlotIsHit { .. }
                            | mires_jir_ssa::repr::NativeMapAction::SlotReadVal { .. }
                            | mires_jir_ssa::repr::NativeMapAction::SlotReadRef { .. }
                    )
            }
            OpKind::NativeRc(rc) => !rc.is_read_only(),
            OpKind::NativeVec(nv) => nv.effects().may_mutate_memory(),
            OpKind::SoaVec(soa) => soa.effects().may_mutate_memory(),
            // Pure read/compute/view ops cannot mutate or rehash the map.
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Assert { .. }
            | OpKind::VtableEq { .. } => false,
        }
    };

    let n_blocks = func.blocks.len();
    let mut preds: Vec<Vec<RBlockId>> = vec![Vec::new(); n_blocks];
    for (bi, block) in func.blocks.iter().enumerate() {
        let src = RBlockId(bi as u32);
        for (target, _) in block.term.edges() {
            if let Some(p) = preds.get_mut(target.0 as usize) {
                p.push(src);
            }
        }
    }

    for &(use_bb, use_idx) in &access_locs {
        if use_bb == call_bb && use_idx > call_idx {
            for (oi, op) in func.blocks[use_bb]
                .all_ops()
                .enumerate()
                .skip(call_idx + 1)
                .take(use_idx.saturating_sub(call_idx + 1))
            {
                if is_barrier(use_bb, oi, op) {
                    return false;
                }
            }
            continue;
        }
        for (oi, op) in func.blocks[use_bb].all_ops().enumerate().take(use_idx) {
            if is_barrier(use_bb, oi, op) {
                return false;
            }
        }
        let mut work: Vec<RBlockId> = Vec::new();
        let mut seen_blocks: BTreeSet<RBlockId> = BTreeSet::new();
        let start_preds = &preds[use_bb.0 as usize];
        if start_preds.is_empty() {
            return false;
        }
        for &p in start_preds {
            if seen_blocks.insert(p) {
                work.push(p);
            }
        }
        while let Some(bb) = work.pop() {
            if bb == call_bb {
                for (oi, op) in func.blocks[bb].all_ops().enumerate().skip(call_idx + 1) {
                    if is_barrier(bb, oi, op) {
                        return false;
                    }
                }
                continue;
            }
            for (oi, op) in func.blocks[bb].all_ops().enumerate() {
                if is_barrier(bb, oi, op) {
                    return false;
                }
            }
            let bb_preds = &preds[bb.0 as usize];
            if bb_preds.is_empty() {
                return false;
            }
            for &p in bb_preds {
                if seen_blocks.insert(p) {
                    work.push(p);
                }
            }
        }
    }
    true
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum EntryAuditRole {
    Entry,
    EntryRef,
    Inner,
    InnerRef,
    CalleeMutRet,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EntryCalleeOutcome {
    Consumed,
    ReturnsMutValRef,
    ReturnsEntry,
    Escapes,
}

#[expect(
    clippy::too_many_arguments,
    reason = "local entry() verifier mirrors get_mut_result_is_local_only over shared audit context"
)]
fn entry_result_is_local_only(
    shared: &SharedFuncAudit<'_>,
    map_ty: TypeId,
    func_name: &str,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    uses: &FuncUses<'_>,
    entry_val: ValueId,
) -> bool {
    let mut visited_callees = BTreeSet::new();
    entry_uses_outcome(
        shared,
        map_ty,
        func_name,
        func,
        types,
        interns,
        uses,
        entry_val,
        EntryAuditRole::Entry,
        0,
        &mut visited_callees,
    ) == EntryCalleeOutcome::Consumed
}

/// Verifies that no forward CFG path from `start_locs` to any `RTerm::Return` crosses a barrier
/// that could mutate/rehash `map_ty` or observe unboxed `&mut V` identity before returning `&mut V`
/// to the caller of an `Entry` combinator (`or_insert`, `or_insert_with`, `or_default`).
fn callee_mut_ret_paths_are_barrier_free(
    shared: &SharedFuncAudit<'_>,
    map_ty: TypeId,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    start_locs: &[(RBlockId, usize)],
) -> bool {
    let is_barrier = |op: &Op| -> bool {
        match &op.kind {
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Const(_)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                ..
            } => false,
            OpKind::Drop { glue, .. } => !matches!(glue, DropGlue::None),
            OpKind::Call {
                callee: RCallee::Nop,
                ..
            } => false,
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                semantic,
                ..
            } if !semantic.is_host() => {
                let Some(callee_str) = interns.str(*link_name) else {
                    return true;
                };
                if shared
                    .supported_map_items
                    .get(callee_str)
                    .is_some_and(|info| info.map_ty == map_ty)
                {
                    return true;
                }
                let audited = (shared.is_audited_fn)(callee_str)
                    || matches!(semantic, CallSemantic::Standard(_));
                !audited
                    || args
                        .iter()
                        .any(|&a| ty_mentions_map_ty(types, func.values[a].ty, map_ty))
            }
            OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                ty_mentions_map_ty(types, func.values[*base].ty, map_ty)
            }
            OpKind::CellStore { cell, .. } => {
                ty_mentions_map_ty(types, func.cells[*cell].ty, map_ty)
            }
            OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => true,
        }
    };
    for &(start_bb, start_idx) in start_locs {
        for op in func.blocks[start_bb].all_ops().skip(start_idx + 1) {
            if is_barrier(op) {
                return false;
            }
        }
        let mut seen = BTreeSet::new();
        let mut work: Vec<RBlockId> = Vec::new();
        for (succ, _) in func.blocks[start_bb].term.edges() {
            if seen.insert(succ) {
                work.push(succ);
            }
        }
        while let Some(bb) = work.pop() {
            for op in func.blocks[bb].all_ops() {
                if is_barrier(op) {
                    return false;
                }
            }
            for (succ, _) in func.blocks[bb].term.edges() {
                if seen.insert(succ) {
                    work.push(succ);
                }
            }
        }
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "interprocedural Entry locality verifier threads shared tables, map type, function context, depth, and recursion guard"
)]
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive Entry / OccupiedEntry / VacantEntry SSA role and combinator audit"
)]
fn entry_uses_outcome(
    shared: &SharedFuncAudit<'_>,
    map_ty: TypeId,
    func_name: &str,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    uses: &FuncUses<'_>,
    root_val: ValueId,
    initial_role: EntryAuditRole,
    depth: u8,
    visited_callees: &mut BTreeSet<(String, EntryAuditRole)>,
) -> EntryCalleeOutcome {
    let mut visited = BTreeSet::new();
    let mut stack = vec![(root_val, initial_role)];
    visited.insert((root_val, initial_role));
    let mut returns_mut_ref = false;
    let mut returns_entry = false;
    let mut mut_ret_locs: Vec<(RBlockId, usize)> = Vec::new();

    while let Some((v, role)) = stack.pop() {
        for &b_id in uses.term_uses.get(v.0 as usize).into_iter().flatten() {
            let term = &func.blocks[b_id].term;
            match term {
                RTerm::Goto(_) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
                    // At `depth == 0`, Phase-C `ScalarEntryPlan` (`lower/js/map_entry.rs`)
                    // requires `Entry`/`OccupiedEntry`/`VacantEntry` handles never to cross a CFG
                    // terminator edge; fail closed so we never promote to `UnboxedDirect` and fall
                    // back to out-of-line `Object.defineProperty` accessors.
                    if depth == 0 {
                        return EntryCalleeOutcome::Escapes;
                    }
                    if let RTerm::Switch { scrut, .. } = *term {
                        if scrut == v {
                            return EntryCalleeOutcome::Escapes;
                        }
                    }
                    for (target, args) in term.edges() {
                        for (idx, &arg) in args.iter().enumerate() {
                            if arg == v {
                                let Some(&param) = func.blocks[target].params.get(idx) else {
                                    return EntryCalleeOutcome::Escapes;
                                };
                                if visited.insert((param, role)) {
                                    stack.push((param, role));
                                }
                            }
                        }
                    }
                }
                RTerm::Return(Some(ret_v)) if *ret_v == v && depth > 0 => match role {
                    EntryAuditRole::CalleeMutRet => returns_mut_ref = true,
                    EntryAuditRole::Entry => returns_entry = true,
                    EntryAuditRole::EntryRef | EntryAuditRole::Inner | EntryAuditRole::InnerRef => {
                        return EntryCalleeOutcome::Escapes
                    }
                },
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {
                    return EntryCalleeOutcome::Escapes;
                }
            }
        }

        for &(use_bb, use_idx, op) in uses.op_uses.get(v.0 as usize).into_iter().flatten() {
            match (role, &op.kind) {
                (
                    _,
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    },
                ) if *r == v && path.is_empty() => {}
                (
                    EntryAuditRole::Entry | EntryAuditRole::Inner,
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::Direct(target),
                    },
                ) if *r == v
                    && path.is_empty()
                    && interns.str(target.link_name).is_some_and(|s| {
                        shared.supported_map_items.get(s).is_some_and(|info| {
                            info.map_ty == map_ty
                                && info.op == CollectionItemOp::HashAux(HashAuxOp::VacantDrop)
                        })
                    }) => {}
                (
                    _,
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    },
                ) if *src == v => {
                    let Some(res) = op.result else {
                        return EntryCalleeOutcome::Escapes;
                    };
                    if visited.insert((res, role)) {
                        stack.push((res, role));
                    }
                }
                (EntryAuditRole::Entry, OpKind::Discriminant(src)) if *src == v => {}
                (EntryAuditRole::Entry, OpKind::Field { base, .. }) if *base == v => {
                    let Some(res) = op.result else {
                        return EntryCalleeOutcome::Escapes;
                    };
                    if visited.insert((res, EntryAuditRole::Inner)) {
                        stack.push((res, EntryAuditRole::Inner));
                    }
                }
                (EntryAuditRole::EntryRef, OpKind::Deref(src)) if *src == v => {
                    let Some(res) = op.result else {
                        return EntryCalleeOutcome::Escapes;
                    };
                    if visited.insert((res, EntryAuditRole::Entry)) {
                        stack.push((res, EntryAuditRole::Entry));
                    }
                }
                (EntryAuditRole::InnerRef, OpKind::Deref(src)) if *src == v => {
                    let Some(res) = op.result else {
                        return EntryCalleeOutcome::Escapes;
                    };
                    if visited.insert((res, EntryAuditRole::Inner)) {
                        stack.push((res, EntryAuditRole::Inner));
                    }
                }
                (
                    EntryAuditRole::Entry
                    | EntryAuditRole::EntryRef
                    | EntryAuditRole::Inner
                    | EntryAuditRole::InnerRef,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    },
                ) if *r == v => {
                    let next_role = match (role, path.as_slice()) {
                        (EntryAuditRole::Entry, []) | (EntryAuditRole::EntryRef, [Proj::Deref]) => {
                            EntryAuditRole::EntryRef
                        }
                        (EntryAuditRole::Entry, [Proj::Field { .. }])
                        | (EntryAuditRole::Entry, [Proj::Downcast { .. }, Proj::Field { .. }])
                        | (EntryAuditRole::EntryRef, [Proj::Deref, Proj::Field { .. }])
                        | (
                            EntryAuditRole::EntryRef,
                            [Proj::Deref, Proj::Downcast { .. }, Proj::Field { .. }],
                        )
                        | (EntryAuditRole::Inner, [])
                        | (EntryAuditRole::InnerRef, [Proj::Deref]) => EntryAuditRole::InnerRef,
                        _ => return EntryCalleeOutcome::Escapes,
                    };
                    let Some(res) = op.result else {
                        return EntryCalleeOutcome::Escapes;
                    };
                    if visited.insert((res, next_role)) {
                        stack.push((res, next_role));
                    }
                }
                (
                    EntryAuditRole::Entry
                    | EntryAuditRole::EntryRef
                    | EntryAuditRole::Inner
                    | EntryAuditRole::InnerRef,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        semantic,
                        ..
                    },
                ) if !semantic.is_host() && args.first() == Some(&v) && !args[1..].contains(&v) => {
                    let Some(callee_str) = interns.str(*link_name) else {
                        return EntryCalleeOutcome::Escapes;
                    };
                    if let Some(info) = shared.supported_map_items.get(callee_str) {
                        if info.map_ty != map_ty {
                            return EntryCalleeOutcome::Escapes;
                        }
                        match info.op {
                            // Only accept `Entry` auxiliary operations that Phase-C
                            // `ScalarEntryPlan` (`lower/js/map_entry.rs`) scalarizes without
                            // falling back to out-of-line `Object.defineProperty` wrappers.
                            // `OccupiedKey`, `OccupiedRemoveEntry`, and `VacantInsertEntry` stay
                            // fail-closed (`BoxedSlot`).
                            CollectionItemOp::HashAux(
                                HashAuxOp::VacantKey
                                | HashAuxOp::VacantIntoKey
                                | HashAuxOp::VacantDrop
                                | HashAuxOp::OccupiedInsert
                                | HashAuxOp::OccupiedRemove,
                            ) => {}
                            CollectionItemOp::HashAux(HashAuxOp::OccupiedGet) => {
                                if let Some(res) = op.result {
                                    let mut vc = BTreeSet::new();
                                    if get_result_is_identity_free_from(
                                        shared,
                                        interns,
                                        func_name,
                                        func,
                                        uses,
                                        res,
                                        GetRefAuditKind::Direct,
                                        false,
                                        6,
                                        &mut vc,
                                    ) != CalleeIdentityOutcome::Consumed
                                    {
                                        return EntryCalleeOutcome::Escapes;
                                    }
                                }
                            }
                            CollectionItemOp::HashAux(
                                HashAuxOp::OccupiedGetMut
                                | HashAuxOp::OccupiedIntoMut
                                | HashAuxOp::VacantInsert,
                            ) => {
                                if let Some(res) = op.result {
                                    if depth == 0 {
                                        if !get_mut_result_is_local_only_from(
                                            shared,
                                            map_ty,
                                            func_name,
                                            func,
                                            types,
                                            interns,
                                            uses,
                                            use_bb,
                                            use_idx,
                                            res,
                                            GetRefAuditKind::Direct,
                                        ) {
                                            return EntryCalleeOutcome::Escapes;
                                        }
                                    } else {
                                        mut_ret_locs.push((use_bb, use_idx));
                                        if visited.insert((res, EntryAuditRole::CalleeMutRet)) {
                                            stack.push((res, EntryAuditRole::CalleeMutRet));
                                        }
                                    }
                                }
                            }
                            CollectionItemOp::Basic(_)
                            | CollectionItemOp::BTreeOrdered(_)
                            | CollectionItemOp::BTreeExt(_)
                            | CollectionItemOp::HashAux(_)
                            | CollectionItemOp::Retain => return EntryCalleeOutcome::Escapes,
                        }
                    } else if depth < 2 && (shared.is_audited_fn)(callee_str) {
                        let key = (callee_str.to_owned(), role);
                        if !visited_callees.insert(key.clone()) {
                            return EntryCalleeOutcome::Escapes;
                        }
                        let outcome = (shared.lookup_func)(callee_str)
                            .zip(shared.table.get(callee_str).and_then(|it| it.jir.interns()))
                            .map_or(
                                EntryCalleeOutcome::Escapes,
                                |(callee_fn, callee_interns)| {
                                    // Only look through small inlinable Entry combinators (such as
                                    // `Entry::or_insert`, `or_insert_with`, `or_default`,
                                    // `and_modify`); huge non-inlinable callees would miss Phase-C
                                    // scalarization and hit out-of-line `Object.defineProperty`.
                                    let op_count: usize =
                                        callee_fn.blocks.iter().map(|b| b.all_ops().count()).sum();
                                    if op_count > 64 {
                                        return EntryCalleeOutcome::Escapes;
                                    }
                                    let Some(param0) = callee_fn.blocks[RBlockId(0)].params.first()
                                    else {
                                        return EntryCalleeOutcome::Escapes;
                                    };
                                    let callee_uses = FuncUses::build(callee_fn);
                                    entry_uses_outcome(
                                        shared,
                                        map_ty,
                                        callee_str,
                                        callee_fn,
                                        &callee_interns.types,
                                        callee_interns,
                                        &callee_uses,
                                        *param0,
                                        role,
                                        depth + 1,
                                        visited_callees,
                                    )
                                },
                            );
                        visited_callees.remove(&key);
                        match outcome {
                            EntryCalleeOutcome::Consumed => {}
                            EntryCalleeOutcome::ReturnsEntry => {
                                if let Some(res) = op.result {
                                    if visited.insert((res, EntryAuditRole::Entry)) {
                                        stack.push((res, EntryAuditRole::Entry));
                                    }
                                }
                            }
                            EntryCalleeOutcome::ReturnsMutValRef => {
                                if let Some(res) = op.result {
                                    if depth == 0 {
                                        if !get_mut_result_is_local_only_from(
                                            shared,
                                            map_ty,
                                            func_name,
                                            func,
                                            types,
                                            interns,
                                            uses,
                                            use_bb,
                                            use_idx,
                                            res,
                                            GetRefAuditKind::Direct,
                                        ) {
                                            return EntryCalleeOutcome::Escapes;
                                        }
                                    } else {
                                        mut_ret_locs.push((use_bb, use_idx));
                                        if visited.insert((res, EntryAuditRole::CalleeMutRet)) {
                                            stack.push((res, EntryAuditRole::CalleeMutRet));
                                        }
                                    }
                                }
                            }
                            EntryCalleeOutcome::Escapes => return EntryCalleeOutcome::Escapes,
                        }
                    } else {
                        return EntryCalleeOutcome::Escapes;
                    }
                }
                _ => return EntryCalleeOutcome::Escapes,
            }
        }
    }

    if returns_mut_ref && returns_entry {
        return EntryCalleeOutcome::Escapes;
    }
    if returns_mut_ref {
        if !callee_mut_ret_paths_are_barrier_free(
            shared,
            map_ty,
            func,
            types,
            interns,
            &mut_ret_locs,
        ) {
            return EntryCalleeOutcome::Escapes;
        }
        return EntryCalleeOutcome::ReturnsMutValRef;
    }
    if returns_entry {
        return EntryCalleeOutcome::ReturnsEntry;
    }
    EntryCalleeOutcome::Consumed
}

fn is_raw_ptr_or_non_null(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { .. })
    )
}

fn is_non_iter_ptr(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let peeled = types.peeled(ty);
    let pointee = match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => return false,
    };
    lookup_active_iter(types, pointee, active_iter_types).is_none()
}

/// Outer-pointer `T -> dyn Trait` unsizing coercion that leaves `T`'s concrete fields/upvars
/// untouched (never nested structural unsizing such as `Box<Wrapper<Concrete>> -> Box<Wrapper<dyn Tr>>`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct OuterDynCoercion {
    from_pointee: TypeId,
    to_principal: Option<mires_object::jir::semantic::TraitRefKey>,
}

fn classify_outer_dyn_coercion(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<OuterDynCoercion> {
    let fp = types.peeled(from);
    let tp = types.peeled(to);
    if let (
        Some(TypeKind::Reference {
            pointee: from_p, ..
        }),
        Some(TypeKind::Reference { pointee: to_p, .. }),
    ) = (
        types.get(fp).map(|d| &d.kind),
        types.get(tp).map(|d| &d.kind),
    ) {
        // Require unpeeled `to_p` ITSELF to be `TypeKind::Dynamic` so nested structural unsizing
        // fails closed.
        if let Some(TypeKind::Dynamic { principal, .. }) = types.get(*to_p).map(|d| &d.kind) {
            return Some(OuterDynCoercion {
                from_pointee: *from_p,
                to_principal: *principal,
            });
        }
    }
    let (Some(fd), Some(td)) = (types.get(from), types.get(to)) else {
        return None;
    };
    if fd.allocator() != AllocatorIdentity::Global
        || td.allocator() != AllocatorIdentity::Global
        || fd.candidate() != td.candidate()
        || !matches!(
            fd.candidate(),
            RepresentationCandidate::Box
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
        )
    {
        return None;
    }
    let (TypeKind::Adt { args: fa, .. }, TypeKind::Adt { args: ta, .. }) = (&fd.kind, &td.kind)
    else {
        return None;
    };
    let (&from_pointee, &to_pointee) = (fa.first()?, ta.first()?);
    // Require `to_pointee` ITSELF (unpeeled) to be `TypeKind::Dynamic` so nested structural
    // unsizing like `Box<Wrapper<Concrete>> -> Box<Wrapper<dyn Tr>>` fails closed.
    if let Some(TypeKind::Dynamic { principal, .. }) = types.get(to_pointee).map(|d| &d.kind) {
        Some(OuterDynCoercion {
            from_pointee,
            to_principal: *principal,
        })
    } else {
        None
    }
}

fn is_audited_dyn_coercion(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    audited_vtables: &BTreeSet<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>)>,
) -> bool {
    fn go(
        types: &TypeTable,
        from: TypeId,
        to: TypeId,
        audited_vtables: &BTreeSet<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>)>,
        depth: u8,
    ) -> bool {
        if depth >= 8 || from == to {
            return false;
        }
        let fp = types.peeled(from);
        let tp = types.peeled(to);
        if fp == tp {
            return false;
        }
        let step_ptr = |ty: TypeId| match types.get(ty).map(|d| &d.kind) {
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
                Some(*pointee)
            }
            Some(TypeKind::Adt { args, .. })
                if types
                    .get(ty)
                    .is_some_and(|d| d.candidate() == RepresentationCandidate::Box) =>
            {
                args.first().copied()
            }
            _ => None,
        };
        if let (Some(src_pt), Some(dst_pt)) = (step_ptr(fp), step_ptr(tp)) {
            let (mut s, mut d) = (src_pt, dst_pt);
            for _ in 0..8 {
                let dp = types.peeled(d);
                if let Some(TypeKind::Dynamic { principal, .. }) =
                    types.get(dp).map(|desc| &desc.kind)
                {
                    return audited_vtables.contains(&(s, *principal))
                        || audited_vtables.contains(&(types.peeled(s), *principal));
                }
                let sp = types.peeled(s);
                match (
                    types.get(sp).map(|desc| &desc.kind),
                    types.get(dp).map(|desc| &desc.kind),
                ) {
                    (
                        Some(TypeKind::Adt {
                            def: def_a,
                            kind: AdtKind::Struct { fields: fa, .. },
                            ..
                        }),
                        Some(TypeKind::Adt {
                            def: def_b,
                            kind: AdtKind::Struct { fields: fb, .. },
                            ..
                        }),
                    ) if def_a == def_b
                        && !fa.is_empty()
                        && fa.len() == fb.len()
                        && fa.as_slice()[..fa.len() - 1]
                            .iter()
                            .zip(&fb.as_slice()[..fb.len() - 1])
                            .all(|(a, b)| a.ty == b.ty) =>
                    {
                        s = fa.last().expect("non-empty").ty;
                        d = fb.last().expect("non-empty").ty;
                    }
                    (Some(TypeKind::Tuple(ta)), Some(TypeKind::Tuple(tb)))
                        if !ta.is_empty()
                            && ta.len() == tb.len()
                            && ta[..ta.len() - 1] == tb[..tb.len() - 1] =>
                    {
                        s = *ta.last().expect("non-empty");
                        d = *tb.last().expect("non-empty");
                    }
                    _ => return false,
                }
            }
            return false;
        }
        // `CoerceUnsized` wrapper struct (`Rc<T> -> Rc<dyn Trait>`, `Arc<T> -> Arc<dyn Trait>`,
        // `Pin<P> -> Pin<Q>`): same struct def, all other non-ZST fields identical, and a single
        // differing field recursively coerces to an audited `dyn Trait`.
        let (
            Some(TypeKind::Adt {
                def: def_a,
                kind: AdtKind::Struct { fields: fa, .. },
                ..
            }),
            Some(TypeKind::Adt {
                def: def_b,
                kind: AdtKind::Struct { fields: fb, .. },
                ..
            }),
        ) = (
            types.get(fp).map(|desc| &desc.kind),
            types.get(tp).map(|desc| &desc.kind),
        )
        else {
            return false;
        };
        if def_a != def_b || fa.len() != fb.len() {
            return false;
        }
        let mut coerced_field: Option<(TypeId, TypeId)> = None;
        for (a, b) in fa.iter().zip(fb.iter()) {
            if a.ty == b.ty || (types.is_zst(a.ty) && types.is_zst(b.ty)) {
                continue;
            }
            if coerced_field.is_some() {
                return false;
            }
            coerced_field = Some((a.ty, b.ty));
        }
        coerced_field.is_some_and(|(a, b)| go(types, a, b, audited_vtables, depth + 1))
    }
    if audited_vtables.is_empty() {
        return false;
    }
    go(types, from, to, audited_vtables, 0)
}

fn is_fmt_argument_type(
    types: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    core_crate_id: Option<u64>,
) -> bool {
    let Some(expected_core_crate) = core_crate_id else {
        return false;
    };
    let Some(desc) = types.get(types.peeled(ty)) else {
        return false;
    };
    let TypeKind::Adt {
        def,
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    if def.crate_id != expected_core_crate || variants.len() != 2 {
        return false;
    }
    let v0 = &variants[mires_object::jir::types::VariantIdx(0)];
    let v1 = &variants[mires_object::jir::types::VariantIdx(1)];
    if interns.str(v0.name) != Some("Placeholder") || interns.str(v1.name) != Some("Count") {
        return false;
    }
    if v0.fields.len() != 3 {
        return false;
    }
    let is_name = |key: FieldKey, expected: &str| matches!(key, FieldKey::Name(id) if interns.str(id) == Some(expected));
    let f0 = &v0.fields[mires_object::jir::types::FieldIdx(0)];
    let f1 = &v0.fields[mires_object::jir::types::FieldIdx(1)];
    is_name(f0.key, "value")
        && is_raw_ptr_or_non_null(types, f0.ty)
        && is_name(f1.key, "formatter")
        && matches!(
            types.get(types.peeled(f1.ty)).map(|d| &d.kind),
            Some(TypeKind::FnPtr { .. })
        )
}

fn ptr_or_non_null_pointee(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = types.peeled(ty);
    match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            Some(types.peeled(*pointee))
        }
        _ => None,
    }
}

/// Classification of small, pure single-argument pointer helper functions (such as un-inlined
/// `NonNull::as_ptr`, `NonNull::cast::<u8>`, `const_ptr::cast::<()>`, `const_ptr::addr`,
/// `const_ptr::is_null`, and `alloc::{rc,sync}::is_dangling`) discovered before Phase O inlining.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PurePtrHelper {
    /// Forwards/rewraps a pointer without changing its peeled pointee (`NonNull::as_ptr`,
    /// `NonNull::new_unchecked`, `cast_const`, `cast_mut`).
    SamePointee,
    /// Projects a transparent raw view from a reference/pointer without changing its peeled
    /// pointee (e.g. un-inlined `UnsafeCell::get` / `Cell::as_ptr`).
    TransparentRawView,
    /// Pure pointer cast to `*u8` / `NonNull<u8>` (`NonNull::<T>::cast::<u8>`).
    ToBytePtr,
    /// Pure pointer cast to ZST pointer `*()` / `NonNull<()>` (`const_ptr::<T>::cast::<()>`).
    ToZstPtr,
    /// Pure pointer-to-integer address read (`const_ptr::addr`, `expose_provenance`).
    PtrToIntAddr,
    /// Pure null/dangling sentinel predicate returning `bool` (`is_null`, `is_dangling`).
    SentinelPred,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PurePtrVal {
    Same,
    TransparentRawView,
    Byte,
    Zst,
    AddrInt,
    SentinelConst,
    SentinelBool,
    ConstOther,
}

/// True when `RawView { root, path, .. }` strictly dereferences `root_ty` and walks zero or more
/// non-union transparent wrapper fields (e.g. `&Cell<T>` -> `UnsafeCell<T>` -> `T`), producing a
/// pointer to the exact same peeled pointee without crossing any union.
fn is_transparent_raw_view_path(
    types: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    res_ty: TypeId,
) -> bool {
    let Some(Proj::Deref) = path.first() else {
        return false;
    };
    let Some(mut cur) = deref_step_pointee(types, root_ty) else {
        return false;
    };
    let is_union = |t: TypeId| {
        matches!(
            types.get(t).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            })
        )
    };
    for step in &path[1..] {
        let Proj::Field { ty: field_ty, .. } = step else {
            return false;
        };
        let p = types.peeled(cur);
        if is_union(cur)
            || is_union(p)
            || types.crosses_transparent_union(cur)
            || !is_transparent_unwrap_step(types, cur, *field_ty)
        {
            return false;
        }
        cur = *field_ty;
    }
    let Some(res_pt) = ptr_pointee_unpeeled(types, res_ty) else {
        return false;
    };
    !types.crosses_transparent_union(cur)
        && !types.crosses_transparent_union(res_pt)
        && types.peeled(cur) == types.peeled(res_pt)
}

#[inline]
fn is_sentinel_scalar_bits(bits: u128, width: mires_object::jir::types::IntWidth) -> bool {
    bits == 0
        || (width == mires_object::jir::types::IntWidth::W32 && bits == u128::from(u32::MAX))
        || (width == mires_object::jir::types::IntWidth::W64 && bits == u128::from(u64::MAX))
}

fn is_sentinel_switch_cases(types: &TypeTable, scrut_ty: TypeId, cases: &[SwitchCase]) -> bool {
    let Some(TypeKind::Integer { width, .. }) = types.get(types.peeled(scrut_ty)).map(|d| &d.kind)
    else {
        return false;
    };
    !cases.is_empty()
        && cases
            .iter()
            .all(|c| is_sentinel_scalar_bits(c.value, *width))
}

#[inline]
fn is_int_type(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Integer { .. })
    )
}

fn pure_ptr_assign(
    vals: &mut [Option<PurePtrVal>],
    v: ValueId,
    next: PurePtrVal,
) -> Result<bool, ()> {
    let slot = vals.get_mut(v.0 as usize).ok_or(())?;
    match *slot {
        None => {
            *slot = Some(next);
            Ok(true)
        }
        Some(prev) if prev == next => Ok(false),
        Some(_) => Err(()),
    }
}

fn is_pure_cleanup_unwind_block(func: &Func, b_id: RBlockId) -> bool {
    let Some(block) = func.blocks.get(b_id) else {
        return false;
    };
    block.plain_ops.iter().all(|op| {
        matches!(
            op.kind,
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
        )
    }) && matches!(block.term, RTerm::Throw(_) | RTerm::Unreachable)
}

fn eval_pure_ptr_raw_view(
    op: &Op,
    r: ValueId,
    path: &[Proj],
    vals: &[Option<PurePtrVal>],
    func: &Func,
    types: &TypeTable,
    p0_peeled: TypeId,
) -> Result<Option<PurePtrVal>, ()> {
    let Some(sv) = vals.get(r.0 as usize).copied().flatten() else {
        return Ok(None);
    };
    if !matches!(sv, PurePtrVal::Same | PurePtrVal::TransparentRawView) {
        return Err(());
    }
    let root_ty = func.values.get(r).ok_or(())?.ty;
    let res_ty = op.result.and_then(|res| func.ty(res)).ok_or(())?;
    if is_transparent_raw_view_path(types, root_ty, path, res_ty)
        && ptr_pointee_unpeeled(types, res_ty).is_some_and(|pt| types.peeled(pt) == p0_peeled)
    {
        Ok(Some(PurePtrVal::TransparentRawView))
    } else {
        Err(())
    }
}

fn eval_pure_ptr_op(
    op: &Op,
    vals: &[Option<PurePtrVal>],
    func: &Func,
    interns: &Interns,
    p0_peeled: TypeId,
    known: &BTreeMap<JsName, PurePtrHelper>,
) -> Result<Option<PurePtrVal>, ()> {
    let types = &interns.types;
    let lookup = |v: ValueId| vals.get(v.0 as usize).copied().flatten();
    match &op.kind {
        OpKind::Const(ConstTree::Scalar { bits, width }) => {
            let is_bool = op.result.and_then(|r| func.ty(r)).is_some_and(|t| {
                matches!(
                    types.get(types.peeled(t)).map(|d| &d.kind),
                    Some(TypeKind::Bool)
                )
            });
            Ok(Some(if is_bool && *bits <= 1 {
                PurePtrVal::SentinelBool
            } else if is_sentinel_scalar_bits(*bits, *width) {
                PurePtrVal::SentinelConst
            } else {
                PurePtrVal::ConstOther
            }))
        }
        OpKind::Const(ConstTree::Unit) => Ok(Some(PurePtrVal::ConstOther)),
        OpKind::Copy(src) | OpKind::Move(src) => Ok(lookup(*src)),
        OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => Ok(None),
        OpKind::Cast { kind, v, to, .. } => {
            let Some(sv) = lookup(*v) else {
                return Ok(None);
            };
            match kind {
                CastKind::PtrToPtr
                | CastKind::Transmute
                | CastKind::PointerCoercion
                | CastKind::Subtype => {
                    if let Some(to_pt) = ptr_pointee_unpeeled(types, *to) {
                        if types.peeled(to_pt) == p0_peeled
                            && matches!(sv, PurePtrVal::Same | PurePtrVal::TransparentRawView)
                        {
                            Ok(Some(sv))
                        } else if types.is_zst(to_pt)
                            && matches!(sv, PurePtrVal::Same | PurePtrVal::Byte | PurePtrVal::Zst)
                        {
                            Ok(Some(PurePtrVal::Zst))
                        } else if types.byte_element(types.peeled(to_pt))
                            && matches!(sv, PurePtrVal::Same | PurePtrVal::Byte)
                        {
                            Ok(Some(PurePtrVal::Byte))
                        } else {
                            Err(())
                        }
                    } else if matches!(kind, CastKind::Transmute)
                        && is_int_type(types, *to)
                        && matches!(sv, PurePtrVal::Same | PurePtrVal::Byte | PurePtrVal::Zst)
                    {
                        Ok(Some(PurePtrVal::AddrInt))
                    } else {
                        Err(())
                    }
                }
                CastKind::PointerExposeProvenance => {
                    if is_int_type(types, *to)
                        && matches!(sv, PurePtrVal::Same | PurePtrVal::Byte | PurePtrVal::Zst)
                    {
                        Ok(Some(PurePtrVal::AddrInt))
                    } else {
                        Err(())
                    }
                }
                CastKind::IntToInt
                | CastKind::IntToFloat
                | CastKind::FloatToInt
                | CastKind::FloatToFloat
                | CastKind::PointerWithExposedProvenance
                | CastKind::FnPtrToPtr
                | CastKind::DynUpcast { .. } => Err(()),
            }
        }
        OpKind::Aggregate { ty, fields, .. } => {
            if types.get(*ty).and_then(|d| d.js.transparent).is_none() {
                return Err(());
            }
            let to_pt = ptr_pointee_unpeeled(types, *ty).ok_or(())?;
            let mut non_zst: Option<ValueId> = None;
            for &f in fields {
                let f_ty = func.values.get(f).ok_or(())?.ty;
                if types.is_zst(f_ty) {
                    continue;
                }
                if non_zst.is_some() {
                    return Err(());
                }
                non_zst = Some(f);
            }
            let f = non_zst.ok_or(())?;
            let Some(sv) = lookup(f) else {
                return Ok(None);
            };
            if types.peeled(to_pt) == p0_peeled
                && matches!(sv, PurePtrVal::Same | PurePtrVal::TransparentRawView)
            {
                Ok(Some(sv))
            } else if types.is_zst(to_pt) && sv == PurePtrVal::Zst {
                Ok(Some(PurePtrVal::Zst))
            } else if types.byte_element(types.peeled(to_pt)) && sv == PurePtrVal::Byte {
                Ok(Some(PurePtrVal::Byte))
            } else {
                Err(())
            }
        }
        OpKind::Field { base, .. } => {
            let base_ty = func.values.get(*base).ok_or(())?.ty;
            if types.get(base_ty).and_then(|d| d.js.transparent).is_none() {
                return Err(());
            }
            let Some(sv) = lookup(*base) else {
                return Ok(None);
            };
            if matches!(
                sv,
                PurePtrVal::Same
                    | PurePtrVal::TransparentRawView
                    | PurePtrVal::Byte
                    | PurePtrVal::Zst
            ) {
                Ok(Some(sv))
            } else {
                Err(())
            }
        }
        OpKind::RawView {
            root: Root::Value(r),
            path,
            ..
        } => eval_pure_ptr_raw_view(op, *r, path, vals, func, types, p0_peeled),
        OpKind::Binary {
            op: BinaryOp::Eq | BinaryOp::Ne,
            l,
            r,
            ..
        } => {
            let (Some(lv), Some(rv)) = (lookup(*l), lookup(*r)) else {
                return Ok(None);
            };
            if matches!(
                (lv, rv),
                (PurePtrVal::AddrInt, PurePtrVal::SentinelConst)
                    | (PurePtrVal::SentinelConst, PurePtrVal::AddrInt)
            ) {
                Ok(Some(PurePtrVal::SentinelBool))
            } else {
                Err(())
            }
        }
        OpKind::Unary {
            op: UnaryOp::Not,
            v,
            ..
        } => {
            let Some(sv) = lookup(*v) else {
                return Ok(None);
            };
            if sv == PurePtrVal::SentinelBool {
                Ok(Some(PurePtrVal::SentinelBool))
            } else {
                Err(())
            }
        }
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            args,
            semantic: CallSemantic::Ordinary,
            ..
        } if args.len() == 1 => {
            let Some(sv) = lookup(args[0]) else {
                return Ok(None);
            };
            let helper = interns
                .str(*link_name)
                .and_then(|s| known.get(s))
                .copied()
                .ok_or(())?;
            match (helper, sv) {
                (
                    PurePtrHelper::SamePointee,
                    v @ (PurePtrVal::Same
                    | PurePtrVal::TransparentRawView
                    | PurePtrVal::Byte
                    | PurePtrVal::Zst),
                ) => Ok(Some(v)),
                (
                    PurePtrHelper::TransparentRawView,
                    PurePtrVal::Same | PurePtrVal::TransparentRawView,
                ) => Ok(Some(PurePtrVal::TransparentRawView)),
                (PurePtrHelper::ToBytePtr, PurePtrVal::Same | PurePtrVal::Byte) => {
                    Ok(Some(PurePtrVal::Byte))
                }
                (
                    PurePtrHelper::ToZstPtr,
                    PurePtrVal::Same | PurePtrVal::Byte | PurePtrVal::Zst,
                ) => Ok(Some(PurePtrVal::Zst)),
                (
                    PurePtrHelper::PtrToIntAddr,
                    PurePtrVal::Same | PurePtrVal::Byte | PurePtrVal::Zst,
                ) => Ok(Some(PurePtrVal::AddrInt)),
                (
                    PurePtrHelper::SentinelPred,
                    PurePtrVal::Same | PurePtrVal::Byte | PurePtrVal::Zst,
                ) => Ok(Some(PurePtrVal::SentinelBool)),
                (
                    PurePtrHelper::SamePointee
                    | PurePtrHelper::TransparentRawView
                    | PurePtrHelper::ToBytePtr
                    | PurePtrHelper::ToZstPtr
                    | PurePtrHelper::PtrToIntAddr
                    | PurePtrHelper::SentinelPred,
                    _,
                ) => Err(()),
            }
        }
        OpKind::Const(_)
        | OpKind::Repeat { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Call { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => Err(()),
    }
}

fn classify_pure_ptr_helper_func(
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    known: &BTreeMap<JsName, PurePtrHelper>,
) -> Option<PurePtrHelper> {
    if func.sig.arguments.len() != 1 || func.blocks.len() > 16 {
        return None;
    }
    let entry = func.blocks.get(RBlockId(0))?;
    if entry.params.len() != 1 {
        return None;
    }
    let p0 = entry.params[0];
    let p0_ty = func.values.get(p0)?.ty;
    let p0_pt = ptr_pointee_unpeeled(types, p0_ty)?;
    let p0_peeled = types.peeled(p0_pt);

    let res_ty = func.sig.result;
    let res_ok = ptr_pointee_unpeeled(types, res_ty).is_some_and(|rp| {
        types.peeled(rp) == p0_peeled || types.byte_element(types.peeled(rp)) || types.is_zst(rp)
    }) || is_int_type(types, res_ty)
        || matches!(
            types.get(types.peeled(res_ty)).map(|d| &d.kind),
            Some(TypeKind::Bool)
        );
    if !res_ok {
        return None;
    }

    let reached = crate::analysis::byte_views::reachable_blocks(func, types);
    let mut vals: Vec<Option<PurePtrVal>> = vec![None; func.values.len()];
    pure_ptr_assign(&mut vals, p0, PurePtrVal::Same).ok()?;

    let mut unwind_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    for &b_id in &reached {
        if let RTerm::Invoke { unwind, .. } = &func.blocks[b_id].term {
            if !is_pure_cleanup_unwind_block(func, unwind.block) {
                return None;
            }
            unwind_blocks.insert(unwind.block);
        }
    }

    let mut ret_class: Option<PurePtrVal> = None;
    for _ in 0..=reached.len() {
        let mut changed = false;
        for &b_id in &reached {
            if unwind_blocks.contains(&b_id) {
                continue;
            }
            let block = &func.blocks[b_id];
            for op in &block.plain_ops {
                if let Some(val) =
                    eval_pure_ptr_op(op, &vals, func, interns, p0_peeled, known).ok()?
                {
                    if let Some(res) = op.result {
                        changed |= pure_ptr_assign(&mut vals, res, val).ok()?;
                    }
                }
            }
            match &block.term {
                RTerm::Goto(target) => {
                    let dst_params = &func.blocks.get(target.block)?.params;
                    if dst_params.len() != target.args.len() {
                        return None;
                    }
                    for (&arg, &param) in target.args.iter().zip(dst_params.iter()) {
                        if let Some(av) = vals.get(arg.0 as usize).copied().flatten() {
                            changed |= pure_ptr_assign(&mut vals, param, av).ok()?;
                        }
                    }
                }
                RTerm::Invoke { op, normal, .. } => {
                    let invoke_op = op.as_op();
                    if let Some(val) =
                        eval_pure_ptr_op(invoke_op, &vals, func, interns, p0_peeled, known).ok()?
                    {
                        if let Some(res) = invoke_op.result {
                            changed |= pure_ptr_assign(&mut vals, res, val).ok()?;
                        }
                    }
                    let dst_params = &func.blocks.get(normal.block)?.params;
                    if dst_params.len() != normal.args.len() {
                        return None;
                    }
                    for (&arg, &param) in normal.args.iter().zip(dst_params.iter()) {
                        if let Some(av) = vals.get(arg.0 as usize).copied().flatten() {
                            changed |= pure_ptr_assign(&mut vals, param, av).ok()?;
                        }
                    }
                }
                RTerm::Switch {
                    scrut,
                    scrut_ty,
                    cases,
                    default,
                } => {
                    if let Some(sv) = vals.get(scrut.0 as usize).copied().flatten() {
                        let ok = sv == PurePtrVal::SentinelBool
                            || (sv == PurePtrVal::AddrInt
                                && is_sentinel_switch_cases(types, *scrut_ty, cases));
                        if !ok {
                            return None;
                        }
                    }
                    for target in cases
                        .iter()
                        .map(|c| &c.target)
                        .chain(std::iter::once(default))
                    {
                        let dst_params = &func.blocks.get(target.block)?.params;
                        if dst_params.len() != target.args.len() {
                            return None;
                        }
                        for (&arg, &param) in target.args.iter().zip(dst_params.iter()) {
                            if let Some(av) = vals.get(arg.0 as usize).copied().flatten() {
                                changed |= pure_ptr_assign(&mut vals, param, av).ok()?;
                            }
                        }
                    }
                }
                RTerm::Return(Some(rv)) => {
                    if let Some(v) = vals.get(rv.0 as usize).copied().flatten() {
                        if let Some(prev) = ret_class {
                            if prev != v {
                                return None;
                            }
                        } else {
                            ret_class = Some(v);
                        }
                    }
                }
                RTerm::Return(None) | RTerm::Throw(_) | RTerm::Unreachable => return None,
            }
        }
        if !changed {
            break;
        }
    }

    for &b_id in &reached {
        if unwind_blocks.contains(&b_id) {
            continue;
        }
        if let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            ..
        } = &func.blocks[b_id].term
        {
            let sv = vals.get(scrut.0 as usize).copied().flatten()?;
            let ok = sv == PurePtrVal::SentinelBool
                || (sv == PurePtrVal::AddrInt && is_sentinel_switch_cases(types, *scrut_ty, cases));
            if !ok {
                return None;
            }
        }
    }

    match ret_class? {
        PurePtrVal::Same
            if ptr_pointee_unpeeled(types, res_ty)
                .is_some_and(|rp| types.peeled(rp) == p0_peeled) =>
        {
            Some(PurePtrHelper::SamePointee)
        }
        PurePtrVal::TransparentRawView
            if ptr_pointee_unpeeled(types, res_ty)
                .is_some_and(|rp| types.peeled(rp) == p0_peeled) =>
        {
            Some(PurePtrHelper::TransparentRawView)
        }
        PurePtrVal::Byte
            if ptr_pointee_unpeeled(types, res_ty)
                .is_some_and(|rp| types.byte_element(types.peeled(rp))) =>
        {
            Some(PurePtrHelper::ToBytePtr)
        }
        PurePtrVal::Zst
            if ptr_pointee_unpeeled(types, res_ty).is_some_and(|rp| types.is_zst(rp)) =>
        {
            Some(PurePtrHelper::ToZstPtr)
        }
        PurePtrVal::AddrInt if is_int_type(types, res_ty) => Some(PurePtrHelper::PtrToIntAddr),
        PurePtrVal::SentinelBool
            if matches!(
                types.get(types.peeled(res_ty)).map(|d| &d.kind),
                Some(TypeKind::Bool)
            ) =>
        {
            Some(PurePtrHelper::SentinelPred)
        }
        PurePtrVal::Same
        | PurePtrVal::TransparentRawView
        | PurePtrVal::Byte
        | PurePtrVal::Zst
        | PurePtrVal::AddrInt
        | PurePtrVal::SentinelConst
        | PurePtrVal::SentinelBool
        | PurePtrVal::ConstOther => None,
    }
}

struct PurePtrHelperSites {
    unsafe_helpers: BTreeSet<JsName>,
    call_sites: BTreeMap<JsName, Vec<(JsName, ValueId)>>,
}

impl<'a> AuditReachContext<'a> {
    fn is_replaced_body_item(&self, name: &JsName, item: &LinkItem) -> bool {
        self.supported_map_items
            .get(name)
            .is_some_and(|info| info.is_active_in(self.active_maps, self.active_iter_types))
            || crate::analysis::heap::is_dead_native_hook_item(self.heap, item)
            || is_intercepted_blk_box_new_item(self.heap, item)
            || crate::analysis::heap::native_vec_drop_glue_elem(self.heap, item).is_some()
    }

    fn audit_non_func_or_declined_item(
        &self,
        name: &JsName,
        item: &'a LinkItem,
        interns: &'a Interns,
        memo: &mut AuditTypeMemo<'a>,
        audit: &mut TypeAudit,
    ) {
        let types = &interns.types;
        let before = if repr_debug() {
            audit.disqualified_maps.clone()
        } else {
            BTreeSet::new()
        };
        let Some(body) = item.jir.body() else {
            match item.kind {
                ItemKind::Alloc | ItemKind::Const | ItemKind::Import => return,
                ItemKind::Fn if crate::link::compile::is_weak_getrandom_fallback(item) => return,
                ItemKind::Vtable => {
                    if let Some(mires_object::jir::summary::ThinSummaryKind::Vtable(tv)) =
                        item.jir.summary().and_then(|s| s.thin()).map(|t| &t.kind)
                    {
                        memo.collect_collections(types, tv.concrete, &mut audit.disqualified_maps);
                        memo.collect_iter_maps_with_adt_args(
                            types,
                            tv.concrete,
                            self.active_iter_types,
                            &mut audit.disqualified_maps,
                        );
                    } else {
                        audit
                            .disqualified_maps
                            .extend(self.active_maps.iter().copied());
                        audit.all_boxes_disqualified = true;
                    }
                }
                ItemKind::Fn | ItemKind::Static => {
                    // Un-decoded (`SummaryOnly` / `Encoded`), unbuilt `EvictedFn`, or non-weak
                    // bodyless `Fn` / `Static`: fail closed across active collections and `Box`.
                    audit
                        .disqualified_maps
                        .extend(self.active_maps.iter().copied());
                    audit.all_boxes_disqualified = true;
                }
            }
            log_disqualify(
                "non-func-or-vtable",
                name.as_str(),
                &before,
                audit,
                self.active_maps,
            );
            return;
        };
        if let Body::Static(static_body) = body {
            if !static_body.mutable && !item.linkage.is_exported() && !item.linkage.is_root() {
                collect_const_tree_disqualified_maps(
                    &static_body.init,
                    types,
                    interns,
                    static_body.ty,
                    self.table,
                    self.active_iter_types,
                    memo,
                    &mut audit.disqualified_maps,
                    0,
                );
                log_disqualify(
                    "non-func-or-vtable",
                    name.as_str(),
                    &before,
                    audit,
                    self.active_maps,
                );
                return;
            }
        }
        let mut disqualify_ty = |ty: TypeId| {
            memo.collect_collections(types, ty, &mut audit.disqualified_maps);
            memo.collect_iter_maps_with_adt_args(
                types,
                ty,
                self.active_iter_types,
                &mut audit.disqualified_maps,
            );
        };
        match body {
            Body::Function(fn_body) => {
                for &ty in fn_body
                    .signature
                    .arguments
                    .iter()
                    .chain(std::iter::once(&fn_body.signature.result))
                    .chain(fn_body.locals.iter().map(|l| &l.ty))
                {
                    disqualify_ty(ty);
                }
            }
            Body::Static(static_body) => disqualify_ty(static_body.ty),
            Body::Vtable(vtable) => disqualify_ty(vtable.concrete),
        }
        log_disqualify(
            "non-func-or-vtable",
            name.as_str(),
            &before,
            audit,
            self.active_maps,
        );
    }

    fn discover_pure_ptr_helpers(&self) -> BTreeMap<JsName, PurePtrHelper> {
        let candidates: Vec<(&JsName, &Func, &Interns)> = self
            .reachable
            .iter()
            .filter_map(|name| {
                let item = self.table.get(name)?;
                if item.linkage.is_exported()
                    || item.linkage.is_root()
                    || self.is_replaced_body_item(name, item)
                {
                    return None;
                }
                let func = *self.ok_funcs.get(name.as_str())?;
                if func.sig.arguments.len() != 1 || func.blocks.len() > 16 {
                    return None;
                }
                let interns = item.jir.interns()?;
                Some((name, func, interns))
            })
            .collect();
        let mut helpers: BTreeMap<JsName, PurePtrHelper> = BTreeMap::new();
        // Bottom-up fixpoint (converges in <= 3 rounds: SamePointee -> ToZstPtr/ToBytePtr ->
        // PtrToIntAddr -> SentinelPred).
        for _ in 0..4 {
            let mut changed = false;
            for &(name, func, interns) in &candidates {
                if helpers.contains_key(name) {
                    continue;
                }
                if let Some(kind) =
                    classify_pure_ptr_helper_func(func, &interns.types, interns, &helpers)
                {
                    helpers.insert(name.clone(), kind);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        helpers
    }

    fn scan_pure_ptr_helper_caller(
        &self,
        caller_name: &JsName,
        relevant_helpers: &BTreeSet<JsName>,
        unsafe_helpers: &mut BTreeSet<JsName>,
        call_sites: &mut BTreeMap<JsName, Vec<(JsName, ValueId)>>,
    ) {
        let Some(item) = self.table.get(caller_name) else {
            return;
        };
        if self.is_replaced_body_item(caller_name, item) {
            return;
        }
        // Note: do NOT skip vtables (even audited ones) — a pure cast helper referenced in
        // any vtable or static can be invoked indirectly and must fail closed.
        let (Some(&func), Some(interns)) =
            (self.ok_funcs.get(caller_name.as_str()), item.jir.interns())
        else {
            for r in &item.refs {
                if relevant_helpers.contains(r) {
                    unsafe_helpers.insert(r.clone());
                }
            }
            return;
        };
        let reached = crate::analysis::byte_views::reachable_blocks(func, &interns.types);
        for b_id in reached {
            for op in func.blocks[b_id].all_ops() {
                match &op.kind {
                    OpKind::Const(tree) => {
                        let mut links = BTreeSet::new();
                        collect_const_tree_links(tree, interns, &mut links);
                        for link in links {
                            if let Some(target) = relevant_helpers.get(link) {
                                unsafe_helpers.insert(target.clone());
                            }
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        semantic,
                        ..
                    } => {
                        let Some(callee_str) = interns.str(*link_name) else {
                            continue;
                        };
                        let Some(target) = relevant_helpers.get(callee_str) else {
                            continue;
                        };
                        if !matches!(semantic, CallSemantic::Ordinary)
                            || args.len() != 1
                            || op.result.is_none()
                        {
                            unsafe_helpers.insert(target.clone());
                        } else if let Some(res) = op.result {
                            call_sites
                                .entry(target.clone())
                                .or_default()
                                .push((caller_name.clone(), res));
                        }
                    }
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => {}
                }
            }
        }
    }

    fn collect_pure_ptr_helper_sites(
        &self,
        relevant_helpers: &BTreeSet<JsName>,
    ) -> PurePtrHelperSites {
        let mut unsafe_helpers: BTreeSet<JsName> = BTreeSet::new();
        let mut call_sites: BTreeMap<JsName, Vec<(JsName, ValueId)>> = BTreeMap::new();
        let workers = crate::par::num_threads();
        if workers <= 1 || self.reachable.len() < 64 {
            for caller_name in self.reachable {
                self.scan_pure_ptr_helper_caller(
                    caller_name,
                    relevant_helpers,
                    &mut unsafe_helpers,
                    &mut call_sites,
                );
            }
        } else {
            let names: Vec<&JsName> = self.reachable.iter().collect();
            let n_chunks = (workers * 4).clamp(1, names.len());
            let chunk_size = names.len().div_ceil(n_chunks);
            let chunks: Vec<&[&JsName]> = names.chunks(chunk_size).collect();
            let partials: Vec<PurePtrHelperSites> = crate::par::map(&chunks, |chunk| {
                let mut local_unsafe = BTreeSet::new();
                let mut local_sites = BTreeMap::new();
                for &caller_name in *chunk {
                    self.scan_pure_ptr_helper_caller(
                        caller_name,
                        relevant_helpers,
                        &mut local_unsafe,
                        &mut local_sites,
                    );
                }
                PurePtrHelperSites {
                    unsafe_helpers: local_unsafe,
                    call_sites: local_sites,
                }
            });
            for partial in partials {
                unsafe_helpers.extend(partial.unsafe_helpers);
                for (target, sites) in partial.call_sites {
                    call_sites.entry(target).or_default().extend(sites);
                }
            }
        }
        PurePtrHelperSites {
            unsafe_helpers,
            call_sites,
        }
    }

    /// Discovers small pure single-arg pointer helpers and computes the acyclic subsets whose
    /// callers prove every use stays within audited sentinel/deallocation/backing-storage sinks
    /// (for cast helpers) or safe reborrow/typed whole-value sinks (for transparent raw-view
    /// helpers such as un-inlined `UnsafeCell::get`).
    fn compute_pure_ptr_helpers(
        &self,
    ) -> (
        BTreeMap<JsName, PurePtrHelper>,
        BTreeSet<JsName>,
        BTreeSet<JsName>,
    ) {
        let helpers = self.discover_pure_ptr_helpers();

        // Fast path: only scan callers if at least one non-SamePointee pure helper touches an
        // active collection type through its parameter. Use a fresh visited set (NEVER the
        // disqualification `AuditTypeMemo`, whose visited set assumes every seen type has already
        // been inserted into `audit.disqualified_maps`).
        let mut relevant_helpers: BTreeSet<JsName> = BTreeSet::new();
        for (name, &kind) in &helpers {
            if kind == PurePtrHelper::SamePointee {
                continue;
            }
            let Some(item) = self.table.get(name) else {
                continue;
            };
            let (Some(&func), Some(interns)) =
                (self.ok_funcs.get(name.as_str()), item.jir.interns())
            else {
                continue;
            };
            if let Some(&arg0_ty) = func.sig.arguments.first() {
                let mut visited = HashSet::new();
                let mut touches_active = false;
                visit_types_with_memo(
                    &interns.types,
                    arg0_ty,
                    TypeWalk::WithAdtArgs,
                    ZstPolicy::SkipChildren,
                    &mut visited,
                    &mut |current| {
                        if let Some((_, id)) = map::collection_kind_of(&interns.types, current) {
                            if self.active_maps.contains(&id) {
                                touches_active = true;
                            }
                        }
                    },
                );
                if touches_active {
                    relevant_helpers.insert(name.clone());
                }
            }
        }
        if relevant_helpers.is_empty() {
            return (helpers, BTreeSet::new(), BTreeSet::new());
        }

        let PurePtrHelperSites {
            unsafe_helpers,
            call_sites,
        } = self.collect_pure_ptr_helper_sites(&relevant_helpers);

        // Build per-caller use/def caches lazily for only the callers that actually invoke a
        // relevant pure pointer helper.
        let mut caller_cache: BTreeMap<JsName, (FuncUses<'a>, Vec<Option<&'a OpKind>>, bool)> =
            BTreeMap::new();
        for sites in call_sites.values() {
            for (caller_name, _) in sites {
                if caller_cache.contains_key(caller_name) {
                    continue;
                }
                let (Some(item), Some(&func)) = (
                    self.table.get(caller_name),
                    self.ok_funcs.get(caller_name.as_str()),
                ) else {
                    continue;
                };
                let Some(interns) = item.jir.interns() else {
                    continue;
                };
                let uses = FuncUses::build(func);
                let mut def_map: Vec<Option<&'a OpKind>> = vec![None; func.values.len()];
                for block in &func.blocks {
                    for op in block.all_ops() {
                        if let Some(res) = op.result {
                            if let Some(slot) = def_map.get_mut(res.0 as usize) {
                                *slot = Some(&op.kind);
                            }
                        }
                    }
                }
                let is_alloc_backing = is_alloc_backing_storage_item(item, interns);
                caller_cache.insert(caller_name.clone(), (uses, def_map, is_alloc_backing));
            }
        }

        // Verify cast-helper safety in strict acyclic topological order:
        // SentinelPred -> PtrToIntAddr -> ToZstPtr -> ToBytePtr.
        let mut safe: BTreeSet<JsName> = BTreeSet::new();
        for name in &relevant_helpers {
            if helpers.get(name) == Some(&PurePtrHelper::SentinelPred) {
                safe.insert(name.clone());
            }
        }
        for stage in [
            PurePtrHelper::PtrToIntAddr,
            PurePtrHelper::ToZstPtr,
            PurePtrHelper::ToBytePtr,
        ] {
            for name in &relevant_helpers {
                if helpers.get(name) != Some(&stage) || unsafe_helpers.contains(name) {
                    continue;
                }
                let Some(sites) = call_sites.get(name) else {
                    continue;
                };
                if sites.is_empty() {
                    continue;
                }
                let all_sites_safe = sites.iter().all(|(caller_name, res)| {
                    if safe.contains(caller_name) {
                        return true;
                    }
                    let (Some(item), Some(&func), Some((uses, def_map, is_alloc_backing))) = (
                        self.table.get(caller_name),
                        self.ok_funcs.get(caller_name.as_str()),
                        caller_cache.get(caller_name),
                    ) else {
                        return false;
                    };
                    let Some(interns) = item.jir.interns() else {
                        return false;
                    };
                    match stage {
                        PurePtrHelper::PtrToIntAddr => is_null_or_dangling_sentinel_int_uses(
                            func,
                            &interns.types,
                            uses,
                            def_map,
                            *res,
                        ),
                        PurePtrHelper::ToZstPtr => is_sentinel_ptr_uses(
                            SentinelPtrCx {
                                func,
                                types: &interns.types,
                                interns,
                                uses,
                                def_map,
                                pure_ptr_helpers: &helpers,
                                active_iter_types: self.active_iter_types,
                            },
                            *res,
                        ),
                        PurePtrHelper::ToBytePtr => {
                            *is_alloc_backing
                                || is_typed_dealloc_raw_ptr_uses(
                                    DeallocPtrCx {
                                        table: self.table,
                                        func,
                                        types: &interns.types,
                                        interns,
                                        uses,
                                        pure_ptr_helpers: &helpers,
                                    },
                                    *res,
                                )
                                || is_sentinel_ptr_uses(
                                    SentinelPtrCx {
                                        func,
                                        types: &interns.types,
                                        interns,
                                        uses,
                                        def_map,
                                        pure_ptr_helpers: &helpers,
                                        active_iter_types: self.active_iter_types,
                                    },
                                    *res,
                                )
                        }
                        PurePtrHelper::SamePointee
                        | PurePtrHelper::TransparentRawView
                        | PurePtrHelper::SentinelPred => false,
                    }
                });
                if all_sites_safe {
                    safe.insert(name.clone());
                }
            }
        }

        let safe_raw_views = self.verify_safe_raw_view_helpers(
            &helpers,
            &relevant_helpers,
            &unsafe_helpers,
            &call_sites,
            &caller_cache,
        );

        (helpers, safe, safe_raw_views)
    }

    fn verify_safe_raw_view_helpers(
        &self,
        helpers: &BTreeMap<JsName, PurePtrHelper>,
        relevant_helpers: &BTreeSet<JsName>,
        unsafe_helpers: &BTreeSet<JsName>,
        call_sites: &BTreeMap<JsName, Vec<(JsName, ValueId)>>,
        caller_cache: &BTreeMap<JsName, (FuncUses<'a>, Vec<Option<&'a OpKind>>, bool)>,
    ) -> BTreeSet<JsName> {
        // Verify transparent raw-view helpers (e.g. un-inlined `UnsafeCell::get` / `Cell::as_ptr`)
        // in bounded bottom-up rounds: every call site must either be an already-verified raw-view
        // wrapper or consume the returned pointer strictly via safe reborrows or whole-value typed
        // ops on a plain copy container.
        let is_audited_fn = |target_str: &str| self.item_is_audited_callable(target_str);
        let lookup_func = |target_str: &str| self.ok_funcs.get(target_str).copied();
        let typed_cx = TypedValuePtrCx {
            table: self.table,
            supported_map_items: self.supported_map_items,
            pure_ptr_helpers: helpers,
            active_iter_types: self.active_iter_types,
            is_audited_fn: &is_audited_fn,
            lookup_func: &lookup_func,
        };
        let mut safe_raw_views: BTreeSet<JsName> = BTreeSet::new();
        for _ in 0..4 {
            let mut changed = false;
            for name in relevant_helpers {
                if helpers.get(name) != Some(&PurePtrHelper::TransparentRawView)
                    || unsafe_helpers.contains(name)
                    || safe_raw_views.contains(name)
                {
                    continue;
                }
                let Some(sites) = call_sites.get(name) else {
                    continue;
                };
                if sites.is_empty() {
                    continue;
                }
                let all_sites_safe = sites.iter().all(|(caller_name, res)| {
                    if safe_raw_views.contains(caller_name) {
                        return true;
                    }
                    let (Some(item), Some(&func), Some((uses, _, _))) = (
                        self.table.get(caller_name),
                        self.ok_funcs.get(caller_name.as_str()),
                        caller_cache.get(caller_name),
                    ) else {
                        return false;
                    };
                    let Some(interns) = item.jir.interns() else {
                        return false;
                    };
                    let types = &interns.types;
                    let Some(res_pt) = func
                        .values
                        .get(*res)
                        .and_then(|d| ptr_pointee_unpeeled(types, d.ty))
                    else {
                        return false;
                    };
                    if lookup_active_iter(types, res_pt, self.active_iter_types).is_some()
                        || types.crosses_transparent_union(res_pt)
                    {
                        return false;
                    }
                    let mut visited = BTreeSet::new();
                    let mut id_visited = BTreeSet::new();
                    raw_ptr_only_feeds_safe_reborrow_or_drop(
                        func,
                        types,
                        interns,
                        uses,
                        helpers,
                        *res,
                        true,
                        self.active_iter_types,
                    ) || (!is_direct_map_or_iter(types, res_pt, self.active_iter_types)
                        && raw_ptr_only_feeds_ptr_identity_ops(
                            &typed_cx,
                            func,
                            types,
                            interns,
                            uses,
                            *res,
                            3,
                            &mut id_visited,
                        ))
                        || unwrap_typed_value_container_ty(types, res_pt, self.active_iter_types)
                            .is_some_and(|(unwrapped, allow_copy)| {
                                raw_ptr_only_feeds_safe_typed_value_ops(
                                    &typed_cx,
                                    func,
                                    types,
                                    interns,
                                    uses,
                                    *res,
                                    types.peeled(unwrapped),
                                    allow_copy,
                                    3,
                                    &mut visited,
                                )
                            })
                });
                if all_sites_safe {
                    safe_raw_views.insert(name.clone());
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        safe_raw_views
    }
}

/// True when `v` resolves through `Copy`/`Move` to an exact null (`0`) or `Weak::new()` dangling
/// sentinel (`usize::MAX`) scalar constant.
fn is_null_or_dangling_sentinel_const(def_map: &[Option<&OpKind>], mut v: ValueId) -> bool {
    for _ in 0..8 {
        match def_map.get(v.0 as usize).copied().flatten() {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
            Some(OpKind::Const(ConstTree::Scalar { bits, width })) => {
                return is_sentinel_scalar_bits(*bits, *width);
            }
            _ => return false,
        }
    }
    false
}

/// True when `root_val` (an integer obtained from pointer address conversion) is ONLY ever
/// compared against `0` or `usize::MAX` (`==`/`!=`), or switched directly on sentinel-only cases
/// (`0` / `u32::MAX` / `u64::MAX`, as produced by MIR `SimplifyComparisonIntegral`).
fn is_null_or_dangling_sentinel_int_uses(
    func: &Func,
    types: &TypeTable,
    uses: &FuncUses<'_>,
    def_map: &[Option<&OpKind>],
    root_val: ValueId,
) -> bool {
    uses.walk_value_uses_with_switch(
        func,
        root_val,
        true,
        |v, use_op| match &use_op.kind {
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: src,
                from,
                to,
            } if *src == v
                && types.get(types.peeled(*from)).map(|d| d.layout.size())
                    == types.get(types.peeled(*to)).map(|d| d.layout.size())
                && is_int_type(types, *from)
                && is_int_type(types, *to) =>
            {
                UseStep::FollowResult
            }
            OpKind::Binary {
                op: BinaryOp::Eq | BinaryOp::Ne,
                l,
                r,
                ..
            } => {
                let other = if *l == v && *r != v {
                    *r
                } else if *r == v && *l != v {
                    *l
                } else {
                    return UseStep::Escape;
                };
                if is_null_or_dangling_sentinel_const(def_map, other) {
                    UseStep::Matched
                } else {
                    UseStep::Escape
                }
            }
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => UseStep::Escape,
        },
        |_, scrut_ty, cases| is_sentinel_switch_cases(types, scrut_ty, cases),
    )
}

/// True when `cast_op` is a `Transmute` or `PointerExposeProvenance` from a non-iterator
/// pointer/ref to an integer whose result is ONLY ever compared against `0` or `usize::MAX`
/// (`==`/`!=`, e.g. `ptr.is_null()` or `Weak::upgrade`'s `is_dangling`), never escaping or
/// exposing pointer arithmetic/address identity.
fn is_null_check_ptr_cast(
    func: &Func,
    types: &TypeTable,
    uses: &FuncUses<'_>,
    def_map: &[Option<&OpKind>],
    cast_op: &Op,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let OpKind::Cast {
        kind: CastKind::Transmute | CastKind::PointerExposeProvenance,
        from,
        to,
        ..
    } = &cast_op.kind
    else {
        return false;
    };
    let Some(pt) = ptr_pointee_unpeeled(types, *from) else {
        return false;
    };
    let elem = unwrap_seq_and_maybe_uninit_keeping_iter(types, pt, active_iter_types);
    if lookup_active_iter(types, pt, active_iter_types).is_some()
        || lookup_active_iter(types, elem, active_iter_types).is_some()
    {
        return false;
    }
    if !is_int_type(types, *to) {
        return false;
    }
    let Some(res) = cast_op.result else {
        return false;
    };
    is_null_or_dangling_sentinel_int_uses(func, types, uses, def_map, res)
}

#[derive(Clone, Copy)]
struct SentinelPtrCx<'a, 'b> {
    func: &'b Func,
    types: &'a TypeTable,
    interns: &'a Interns,
    uses: &'b FuncUses<'b>,
    def_map: &'b [Option<&'b OpKind>],
    pure_ptr_helpers: &'b BTreeMap<JsName, PurePtrHelper>,
    active_iter_types: &'a BTreeMap<TypeId, BTreeSet<TypeId>>,
}

/// True when `root_val` (a ZST or `*u8` erased pointer) ONLY feeds null/dangling sentinel checks,
/// either directly via `is_null_check_ptr_cast` or through un-inlined `const_ptr::addr` /
/// `is_null` / `is_dangling` helpers.
fn is_sentinel_ptr_uses(cx: SentinelPtrCx<'_, '_>, root_val: ValueId) -> bool {
    cx.uses
        .walk_value_uses(cx.func, root_val, true, |v, use_op| match &use_op.kind {
            OpKind::Cast { v: src, .. }
                if *src == v
                    && is_null_check_ptr_cast(
                        cx.func,
                        cx.types,
                        cx.uses,
                        cx.def_map,
                        use_op,
                        cx.active_iter_types,
                    ) =>
            {
                UseStep::Matched
            }
            OpKind::Cast {
                kind:
                    CastKind::PtrToPtr
                    | CastKind::Transmute
                    | CastKind::PointerCoercion
                    | CastKind::Subtype,
                v: src,
                to,
                ..
            } if *src == v
                && ptr_pointee_unpeeled(cx.types, *to).is_some_and(|pt| {
                    cx.types.is_zst(pt) || cx.types.byte_element(cx.types.peeled(pt))
                }) =>
            {
                UseStep::FollowResult
            }
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                semantic: CallSemantic::Ordinary,
                ..
            } if args.len() == 1 && args[0] == v => {
                match cx
                    .interns
                    .str(*link_name)
                    .and_then(|s| cx.pure_ptr_helpers.get(s))
                    .copied()
                {
                    Some(
                        PurePtrHelper::SamePointee
                        | PurePtrHelper::TransparentRawView
                        | PurePtrHelper::ToZstPtr
                        | PurePtrHelper::ToBytePtr,
                    ) => UseStep::FollowResult,
                    Some(PurePtrHelper::SentinelPred) => UseStep::Matched,
                    Some(PurePtrHelper::PtrToIntAddr) => {
                        if use_op.result.is_some_and(|r| {
                            is_null_or_dangling_sentinel_int_uses(
                                cx.func, cx.types, cx.uses, cx.def_map, r,
                            )
                        }) {
                            UseStep::Matched
                        } else {
                            UseStep::Escape
                        }
                    }
                    None => UseStep::Escape,
                }
            }
            OpKind::Binary {
                op: BinaryOp::Eq | BinaryOp::Ne,
                l,
                r,
                ..
            } if (*l == v || *r == v)
                && cx
                    .func
                    .ty(v)
                    .and_then(|t| ptr_pointee_unpeeled(cx.types, t))
                    .is_some_and(|pt| cx.types.is_zst(pt))
                && {
                    let other = if *l == v { *r } else { *l };
                    cx.func
                        .ty(other)
                        .is_some_and(|t| ptr_pointee_unpeeled(cx.types, t).is_some())
                        || is_null_or_dangling_sentinel_const(cx.def_map, other)
                } =>
            {
                UseStep::Matched
            }
            OpKind::Aggregate { ty, fields, .. }
                if cx.types.get(*ty).and_then(|d| d.js.transparent).is_some()
                    && ptr_pointee_unpeeled(cx.types, *ty).is_some_and(|pt| {
                        cx.types.is_zst(pt) || cx.types.byte_element(cx.types.peeled(pt))
                    })
                    && fields.iter().filter(|&&f| f == v).count() == 1
                    && fields.iter().all(|&f| {
                        f == v || cx.func.values.get(f).is_some_and(|d| cx.types.is_zst(d.ty))
                    }) =>
            {
                UseStep::FollowResult
            }
            OpKind::Field { base, .. }
                if *base == v
                    && cx.func.values.get(*base).is_some_and(|d| {
                        cx.types
                            .get(d.ty)
                            .and_then(|td| td.js.transparent)
                            .is_some()
                            && ptr_pointee_unpeeled(cx.types, d.ty).is_some_and(|pt| {
                                cx.types.is_zst(pt) || cx.types.byte_element(cx.types.peeled(pt))
                            })
                    })
                    && use_op
                        .result
                        .and_then(|r| cx.func.values.get(r))
                        .and_then(|d| ptr_pointee_unpeeled(cx.types, d.ty))
                        .is_some_and(|pt| {
                            cx.types.is_zst(pt) || cx.types.byte_element(cx.types.peeled(pt))
                        }) =>
            {
                UseStep::FollowResult
            }
            OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => UseStep::Escape,
        })
}

/// True when `cast_op` is `PtrToPtr` erasing a non-iterator pointer to a ZST or byte pointer
/// (`*const ()` / `*const u8`) whose result ONLY feeds null/dangling sentinel checks (e.g.
/// `rc::Weak::upgrade`'s `is_dangling` or `const_ptr::is_null`).
fn is_zst_ptr_sentinel_cast(cx: SentinelPtrCx<'_, '_>, cast_op: &Op) -> bool {
    let OpKind::Cast {
        kind: CastKind::PtrToPtr,
        from,
        to,
        ..
    } = &cast_op.kind
    else {
        return false;
    };
    let (Some(from_pt), Some(to_pt)) = (
        ptr_pointee_unpeeled(cx.types, *from),
        ptr_pointee_unpeeled(cx.types, *to),
    ) else {
        return false;
    };
    if !cx.types.is_zst(to_pt) && !cx.types.byte_element(cx.types.peeled(to_pt)) {
        return false;
    }
    let elem = unwrap_seq_and_maybe_uninit_keeping_iter(cx.types, from_pt, cx.active_iter_types);
    if lookup_active_iter(cx.types, from_pt, cx.active_iter_types).is_some()
        || lookup_active_iter(cx.types, elem, cx.active_iter_types).is_some()
    {
        return false;
    }
    let Some(res) = cast_op.result else {
        return false;
    };
    is_sentinel_ptr_uses(cx, res)
}

fn is_same_pointee_allowed_ptr_cast(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    item_role: AuditItemRole,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    is_harmless_container_ptr_cast(types, from, to, active_iter_types)
        || ((item_role.box_constructor || item_role.alloc_backing_storage)
            && is_harmless_box_ctor_ptr_cast(types, from, to, active_iter_types))
}

/// True when an identity `[Proj::Deref]` `RawView` result (e.g. `Arc::new` turning
/// `&mut ArcInner<T>` / `Box<ArcInner<T>>` into `*mut ArcInner<T>`) ONLY feeds same-pointee
/// pointer casts (`Transmute`/`PtrToPtr`/`PointerCoercion`/`Subtype` into `NonNull<T>` /
/// `*const T`, transparent pointer wrapper construction, or pure null checks), never
/// mutating, dereferencing, aliasing, or byte-punning through the raw pointer directly.
fn raw_view_only_feeds_same_pointee_cast(
    func: &Func,
    types: &TypeTable,
    uses: &FuncUses<'_>,
    def_map: &[Option<&OpKind>],
    item_role: AuditItemRole,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    root_val: ValueId,
) -> bool {
    let val_ty = |v: ValueId| func.values.get(v).map(|d| d.ty);
    uses.walk_value_uses(func, root_val, true, |v, use_op| match &use_op.kind {
        OpKind::Cast {
            kind:
                CastKind::Transmute
                | CastKind::PtrToPtr
                | CastKind::PointerCoercion
                | CastKind::Subtype,
            v: src,
            from,
            to,
        } if *src == v
            && is_same_pointee_allowed_ptr_cast(
                types,
                *from,
                *to,
                item_role,
                active_iter_types,
            ) =>
        {
            UseStep::Matched
        }
        OpKind::Cast { v: src, .. }
            if *src == v
                && is_null_check_ptr_cast(
                    func,
                    types,
                    uses,
                    def_map,
                    use_op,
                    active_iter_types,
                ) =>
        {
            UseStep::Matched
        }
        OpKind::Aggregate { ty, fields, .. }
            if types.get(*ty).and_then(|d| d.js.transparent).is_some()
                && fields.iter().filter(|&&f| f == v).count() == 1
                && val_ty(v).is_some_and(|vt| {
                    is_same_pointee_allowed_ptr_cast(
                        types,
                        vt,
                        *ty,
                        item_role,
                        active_iter_types,
                    )
                }) =>
        {
            UseStep::Matched
        }
        OpKind::Cast { .. }
        | OpKind::Aggregate { .. }
        | OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Call { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => UseStep::Escape,
    })
}

/// True when `root_val` (a raw pointer to a non-map/non-iter container `T`) ONLY flows into
/// `typed_swap_nonoverlapping::<T>` (from `core::mem::swap` / `core::mem::replace`), where
/// `nested_clone.map` preserves any nested native collections safely.
fn raw_ptr_only_feeds_safe_typed_swap(
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    uses: &FuncUses<'_>,
    root_val: ValueId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let val_ty = |v: ValueId| func.values.get(v).map(|d| d.ty);
    uses.walk_value_uses(func, root_val, true, |v, op| match &op.kind {
        OpKind::Cast {
            kind:
                mires_object::jir::semantic::CastKind::PtrToPtr
                | mires_object::jir::semantic::CastKind::PointerCoercion
                | mires_object::jir::semantic::CastKind::Subtype,
            v: src,
            ..
        } if *src == v
            && val_ty(*src)
                .zip(op.result.and_then(val_ty))
                .is_some_and(|(s, d)| {
                    is_harmless_container_ptr_cast(types, s, d, active_iter_types)
                }) =>
        {
            UseStep::FollowResult
        }
        OpKind::Intrinsic {
            name, types: targs, ..
        } if IntrinsicId::from_interns(interns, *name) == IntrinsicId::TypedSwapNonOverlapping
            && targs
                .first()
                .is_some_and(|&t| !is_direct_map_or_iter(types, t, active_iter_types)) =>
        {
            UseStep::Matched
        }
        OpKind::Intrinsic {
            name,
            args,
            types: targs,
            ..
        } if matches!(
            IntrinsicId::from_interns(interns, *name),
            IntrinsicId::Copy | IntrinsicId::CopyNonOverlapping
        ) && args.len() == 3
            && (args[0] == v || args[1] == v)
            && args[2] != v
            && targs.first().is_some_and(|&elem_ty| {
                is_plain_copy_container_ty(types, elem_ty, active_iter_types, 0)
                    && args[..2].iter().all(|&a| {
                        val_ty(a)
                            .and_then(|pty| ptr_pointee_unpeeled(types, pty))
                            .is_some_and(|pt| {
                                types.peeled(pt) == types.peeled(elem_ty)
                                    && is_plain_copy_container_ty(types, pt, active_iter_types, 0)
                            })
                    })
            }) =>
        {
            UseStep::Matched
        }
        OpKind::Cast { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Call { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => UseStep::Escape,
    })
}

/// True when `callee` is a direct call to an `alloc` backing-storage deallocator
/// (`ManagedDealloc::deallocate_managed` or `Global`'s `Allocator::deallocate`).
pub(super) fn is_alloc_deallocate_callee(
    table: &BTreeMap<JsName, LinkItem>,
    interns: &Interns,
    link_name: mires_object::jir::StrId,
) -> bool {
    let Some(name) = interns.str(link_name) else {
        return false;
    };
    let Some(item) = table.get(name) else {
        return false;
    };
    let Some(callee_interns) = item.jir.interns() else {
        return false;
    };
    let (_, path) = semantic_ops::item_origin_info(item, callee_interns);
    matches!(
        path,
        "<alloc::alloc::Global as alloc::alloc::ManagedDealloc>::deallocate_managed"
            | "<&alloc::alloc::Global as alloc::alloc::ManagedDealloc>::deallocate_managed"
            | "<std::alloc::Global as alloc::alloc::ManagedDealloc>::deallocate_managed"
            | "<&std::alloc::Global as alloc::alloc::ManagedDealloc>::deallocate_managed"
            | "<alloc::alloc::Global as core::alloc::Allocator>::deallocate"
            | "<&alloc::alloc::Global as core::alloc::Allocator>::deallocate"
            | "<std::alloc::Global as core::alloc::Allocator>::deallocate"
            | "<&std::alloc::Global as core::alloc::Allocator>::deallocate"
            | "<alloc::alloc::Global as alloc::alloc::Allocator>::deallocate"
            | "<&alloc::alloc::Global as alloc::alloc::Allocator>::deallocate"
            | "<std::alloc::Global as alloc::alloc::Allocator>::deallocate"
            | "<&std::alloc::Global as alloc::alloc::Allocator>::deallocate"
    )
}

#[derive(Clone, Copy)]
struct DeallocPtrCx<'a, 'b> {
    table: &'a BTreeMap<JsName, LinkItem>,
    func: &'b Func,
    types: &'a TypeTable,
    interns: &'a Interns,
    uses: &'b FuncUses<'b>,
    pure_ptr_helpers: &'b BTreeMap<JsName, PurePtrHelper>,
}

/// True when `root_val` (`*u8` / `NonNull<u8>`) ONLY flows (through `Copy`/`Move`, same-pointee
/// `*u8`/`NonNull<u8>` casts/transparent wrappers, or `PurePtrHelper::SamePointee` calls) into the
/// pointer argument of `StandardOperation::TypedDeallocRaw` or an `alloc` backing-storage
/// deallocator (`ManagedDealloc::deallocate_managed` / `Allocator::deallocate`).
fn is_typed_dealloc_raw_ptr_uses(cx: DeallocPtrCx<'_, '_>, root_val: ValueId) -> bool {
    cx.uses
        .walk_value_uses(cx.func, root_val, true, |v, use_op| match &use_op.kind {
            OpKind::Cast {
                kind:
                    CastKind::Transmute
                    | CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Subtype,
                v: src,
                from: cf,
                to: ct,
            } if *src == v
                && ptr_pointee_unpeeled(cx.types, *cf)
                    .is_some_and(|p| cx.types.byte_element(cx.types.peeled(p)))
                && ptr_pointee_unpeeled(cx.types, *ct)
                    .is_some_and(|p| cx.types.byte_element(cx.types.peeled(p))) =>
            {
                UseStep::FollowResult
            }
            OpKind::Aggregate { ty, fields, .. }
                if cx.types.get(*ty).and_then(|d| d.js.transparent).is_some()
                    && ptr_pointee_unpeeled(cx.types, *ty)
                        .is_some_and(|p| cx.types.byte_element(cx.types.peeled(p)))
                    && fields.iter().filter(|&&f| f == v).count() == 1
                    && fields.iter().all(|&f| {
                        f == v || cx.func.values.get(f).is_some_and(|d| cx.types.is_zst(d.ty))
                    }) =>
            {
                UseStep::FollowResult
            }
            OpKind::Field { base, .. }
                if *base == v
                    && cx.func.values.get(*base).is_some_and(|d| {
                        cx.types
                            .get(d.ty)
                            .and_then(|td| td.js.transparent)
                            .is_some()
                            && ptr_pointee_unpeeled(cx.types, d.ty)
                                .is_some_and(|p| cx.types.byte_element(cx.types.peeled(p)))
                    })
                    && use_op
                        .result
                        .and_then(|r| cx.func.values.get(r))
                        .and_then(|d| ptr_pointee_unpeeled(cx.types, d.ty))
                        .is_some_and(|p| cx.types.byte_element(cx.types.peeled(p))) =>
            {
                UseStep::FollowResult
            }
            OpKind::Call {
                args,
                semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
                ..
            } if args.first() == Some(&v) && !args[1..].contains(&v) => UseStep::Matched,
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                ..
            } if args.first() == Some(&v)
                && !args[1..].contains(&v)
                && cx
                    .interns
                    .str(*link_name)
                    .and_then(|s| cx.table.get(s))
                    .and_then(|it| it.jir.semantic())
                    == Some(BodySemantic::Standard(StandardOperation::TypedDeallocRaw)) =>
            {
                UseStep::Matched
            }
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                ..
            } if args.len() == 3
                && args[1] == v
                && args[0] != v
                && args[2] != v
                && is_alloc_deallocate_callee(cx.table, cx.interns, *link_name) =>
            {
                UseStep::Matched
            }
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                semantic: CallSemantic::Ordinary,
                ..
            } if args.len() == 1
                && args[0] == v
                && cx
                    .interns
                    .str(*link_name)
                    .and_then(|s| cx.pure_ptr_helpers.get(s))
                    .copied()
                    == Some(PurePtrHelper::SamePointee) =>
            {
                UseStep::FollowResult
            }
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                semantic: CallSemantic::Ordinary,
                ..
            } if args.len() == 1
                && args[0] == v
                && cx
                    .interns
                    .str(*link_name)
                    .and_then(|s| cx.pure_ptr_helpers.get(s))
                    .copied()
                    == Some(PurePtrHelper::SentinelPred) =>
            {
                UseStep::Matched
            }
            OpKind::Aggregate { ty, fields, .. }
                if cx.types.get(*ty).and_then(|d| d.js.transparent).is_some()
                    && ptr_pointee_unpeeled(cx.types, *ty).is_some_and(|pt| {
                        cx.types.is_zst(pt) || cx.types.byte_element(cx.types.peeled(pt))
                    })
                    && fields.iter().filter(|&&f| f == v).count() == 1
                    && fields.iter().all(|&f| {
                        f == v || cx.func.values.get(f).is_some_and(|d| cx.types.is_zst(d.ty))
                    }) =>
            {
                UseStep::FollowResult
            }
            OpKind::Field { base, .. }
                if *base == v
                    && cx.func.values.get(*base).is_some_and(|d| {
                        cx.types
                            .get(d.ty)
                            .and_then(|td| td.js.transparent)
                            .is_some()
                            && ptr_pointee_unpeeled(cx.types, d.ty).is_some_and(|pt| {
                                cx.types.is_zst(pt) || cx.types.byte_element(cx.types.peeled(pt))
                            })
                    })
                    && use_op
                        .result
                        .and_then(|r| cx.func.values.get(r))
                        .and_then(|d| ptr_pointee_unpeeled(cx.types, d.ty))
                        .is_some_and(|pt| {
                            cx.types.is_zst(pt) || cx.types.byte_element(cx.types.peeled(pt))
                        }) =>
            {
                UseStep::FollowResult
            }
            OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => UseStep::Escape,
        })
}

/// True when `cast_op` casts a non-iterator pointer to `*mut u8` / `*const u8` whose result ONLY
/// flows (through `Copy`/`Move`, same-pointee `*u8`/`NonNull<u8>` casts/wrappers, or pure
/// same-pointee helpers) into the pointer argument of `StandardOperation::TypedDeallocRaw` or an
/// `alloc` backing-storage deallocator (`ManagedDealloc::deallocate_managed` /
/// `Allocator::deallocate`), e.g. `rc::Weak::drop` / `arc::Weak::drop` freeing an already-dropped
/// `RcInner`/`ArcInner` allocation.
fn is_typed_dealloc_raw_ptr_cast(
    cx: DeallocPtrCx<'_, '_>,
    cast_op: &Op,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let OpKind::Cast {
        kind: CastKind::PtrToPtr | CastKind::Transmute,
        from,
        to,
        ..
    } = &cast_op.kind
    else {
        return false;
    };
    let (Some(from_pt), Some(to_pt)) = (
        ptr_pointee_unpeeled(cx.types, *from),
        ptr_pointee_unpeeled(cx.types, *to),
    ) else {
        return false;
    };
    if !cx.types.byte_element(cx.types.peeled(to_pt)) {
        return false;
    }
    let elem = unwrap_seq_and_maybe_uninit_keeping_iter(cx.types, from_pt, active_iter_types);
    if lookup_active_iter(cx.types, from_pt, active_iter_types).is_some()
        || lookup_active_iter(cx.types, elem, active_iter_types).is_some()
    {
        return false;
    }
    let Some(res) = cast_op.result else {
        return false;
    };
    is_typed_dealloc_raw_ptr_uses(cx, res)
}

/// True when `from` -> `to` casts between two pointers/references whose peeled pointees match
/// without crossing a union or involving an active iterator (e.g. `*const UnsafeCell<T> -> *mut T`
/// even when `T` is a direct native map/set).
fn is_same_peeled_non_iter_ptr_cast(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let (Some(a), Some(b)) = (
        ptr_pointee_unpeeled(types, from),
        ptr_pointee_unpeeled(types, to),
    ) else {
        return false;
    };
    let is_union = |t: TypeId| {
        matches!(
            types.get(t).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            })
        )
    };
    if is_union(a)
        || is_union(b)
        || types.crosses_transparent_union(a)
        || types.crosses_transparent_union(b)
    {
        return false;
    }
    if lookup_active_iter(types, a, active_iter_types).is_some()
        || lookup_active_iter(types, b, active_iter_types).is_some()
    {
        return false;
    }
    types.peeled(a) == types.peeled(b)
}

/// True when `ty` is a non-union product container (`struct`, tuple, closure, or coroutine
/// closure) — or an `enum` immediately following `Proj::Downcast` — whose field projections
/// never alias across union variants or inspect collection internals.
fn is_safe_field_container(types: &TypeTable, ty: TypeId, after_downcast: bool) -> bool {
    matches!(
        types.get(ty).map(|d| &d.kind),
        Some(
            TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            } | TypeKind::Tuple(_)
                | TypeKind::Closure { .. }
                | TypeKind::CoroutineClosure { .. }
        )
    ) || (after_downcast
        && matches!(
            types.get(ty).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            })
        ))
}

/// Unwraps transparent wrappers and single-non-ZST-field transparent unions (`MaybeUninit<T>`)
/// when the unwrapped value is either a plain copy container (`allow_copy = true`) or a finalized
/// direct non-indirect niche-unboxed enum (`Option<HashMap>` / `Result<HashMap, E>` after
/// `enum_repr::apply`, where `StoreThrough` / `WriteViaMove` / `TypedSwapNonOverlapping` perform
/// direct slot stores without `__rt.overwrite`, while `Copy` / `CopyNonOverlapping` remain
/// forbidden: `allow_copy = false`).
fn unwrap_typed_value_container_ty(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> Option<(TypeId, bool)> {
    let unwrapped = unwrap_maybe_uninit_wrapper(types, ty, active_iter_types);
    if is_plain_copy_container_ty(types, unwrapped, active_iter_types, 0) {
        Some((unwrapped, true))
    } else if is_direct_slot_niche_enum_container_ty(types, unwrapped, active_iter_types) {
        Some((unwrapped, false))
    } else {
        None
    }
}

/// True when `ty` is a finalized direct non-indirect specialized niche enum (`NullNiche`,
/// `SentinelNiche`, `ErrBox` with `!desc.js.is_indirect`) containing no active iterators whose
/// single-non-ZST-field payloads are either plain copy containers or direct native collections
/// (e.g. `OnceCell<HashMap<K, V>>`'s `Option<HashMap<K, V>>` after `enum_repr::apply`).
///
/// Because `!desc.js.is_indirect`, pointers to `ty` are `PointerForm::Slot` (`{ $b, $o }`), so
/// `Deref`, `StoreThrough`, `BorrowView([Deref, ...])`, `Drop([Deref])`, `ReadViaCopy`,
/// `WriteViaMove`, and `TypedSwapNonOverlapping` read/write the slot directly without ever
/// invoking `write_indirect` or `__rt.overwrite` on a JS `Map`/`Set` (while `Copy` /
/// `CopyNonOverlapping` remain strictly excluded because `_copy_slow` may call `_put`).
fn is_direct_slot_niche_enum_container_ty(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    if is_direct_map_or_iter(types, ty, active_iter_types) || types.crosses_transparent_union(ty) {
        return false;
    }
    let peeled = types.peeled(ty);
    if is_direct_map_or_iter(types, peeled, active_iter_types)
        || ty_contains_active_iter(types, peeled, active_iter_types)
    {
        return false;
    }
    let Some(desc) = types.get(peeled) else {
        return false;
    };
    if desc.js.is_indirect {
        return false;
    }
    if !matches!(
        types.enum_repr(peeled),
        Some(EnumRepr::Specialized(
            SpecializedEnumRepr::NullNiche { .. }
                | SpecializedEnumRepr::SentinelNiche { .. }
                | SpecializedEnumRepr::ZeroNicheU32 { .. }
                | SpecializedEnumRepr::ErrBox { .. }
                | SpecializedEnumRepr::TypeofUnion(_)
                | SpecializedEnumRepr::TaggedInt(_)
        ))
    ) {
        return false;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    variants.iter().all(|v| {
        let mut non_zst = v.fields.iter().filter(|f| !types.is_zst(f.ty));
        match (non_zst.next(), non_zst.next()) {
            (Some(only), None) => {
                is_plain_copy_container_ty(types, only.ty, active_iter_types, 1)
                    || (map::collection_kind_of(types, only.ty).is_some()
                        && !types.crosses_transparent_union(only.ty)
                        && lookup_active_iter(types, only.ty, active_iter_types).is_none())
            }
            (None, None) => true,
            (Some(_), Some(_)) | (None, Some(_)) => false,
        }
    })
}

/// True when `path` (following a leading `Proj::Deref` on a non-iterator pointer) only projects
/// through non-union structs, tuples, closures, non-union enum downcasts, transparent wrappers,
/// or slices/arrays without stepping into a direct native collection or active iterator.
fn borrow_subpath_after_deref_is_safe(
    types: &TypeTable,
    mut cur: TypeId,
    subpath: &[Proj],
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let mut after_downcast = false;
    for step in subpath {
        if active_iter_types.contains_key(&cur)
            || lookup_active_iter(types, cur, active_iter_types).is_some()
            || map::collection_kind_of(types, cur).is_some()
        {
            return false;
        }
        match step {
            Proj::Deref => {
                after_downcast = false;
                let Some(pointee) = deref_step_pointee(types, cur) else {
                    return false;
                };
                cur = pointee;
            }
            Proj::Downcast { .. } => {
                let p = types.peeled(cur);
                if types.crosses_transparent_union(cur)
                    || !matches!(
                        types.get(p).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Enum { .. },
                            ..
                        })
                    )
                {
                    return false;
                }
                after_downcast = true;
            }
            Proj::Field { ty: field_ty, .. } => {
                let is_union = |t: TypeId| {
                    matches!(
                        types.get(t).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        })
                    )
                };
                let p = types.peeled(cur);
                if is_union(cur) || is_union(p) || types.crosses_transparent_union(cur) {
                    return false;
                }
                let was_downcast = after_downcast;
                after_downcast = false;
                if is_transparent_unwrap_step(types, cur, *field_ty) {
                    cur = *field_ty;
                    continue;
                }
                if !(is_safe_field_container(types, cur, was_downcast)
                    || is_safe_field_container(types, p, was_downcast))
                {
                    return false;
                }
                cur = *field_ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                after_downcast = false;
                if types.crosses_transparent_union(cur) {
                    return false;
                }
                let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
                    types.get(types.peeled(cur)).map(|d| &d.kind)
                else {
                    return false;
                };
                cur = *elem;
            }
            Proj::Subslice { .. } => return false,
        }
    }
    !after_downcast
        && lookup_active_iter(types, cur, active_iter_types).is_none()
        && !types.crosses_transparent_union(cur)
}

/// True when `root_val` ONLY flows (through `Copy`/`Move`, same-peeled non-union non-iter pointer
/// casts, transparent pointer wrappers/unwraps like `NonNull<T>`, or pure `SamePointee` helpers)
/// into safe `BorrowView([Proj::Deref, ...])` reborrows (`&T` / `&mut T`), `RefCell` guards,
/// audited direct `Drop([Proj::Deref])` calls (`ptr::drop_in_place`), or pointer-identity checks.
#[expect(
    clippy::too_many_arguments,
    reason = "pointer-use audit borrows immutable function, type table, and pure-helper maps"
)]
fn raw_ptr_only_feeds_safe_reborrow_or_drop(
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    uses: &FuncUses<'_>,
    pure_ptr_helpers: &BTreeMap<JsName, PurePtrHelper>,
    root_val: ValueId,
    require_match: bool,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    uses.walk_value_uses(func, root_val, require_match, |v, use_op| {
        match &use_op.kind {
            OpKind::Cast {
                kind:
                    CastKind::PtrToPtr
                    | CastKind::Transmute
                    | CastKind::PointerCoercion
                    | CastKind::Subtype,
                v: src,
                from,
                to,
            } if *src == v
                && is_same_peeled_non_iter_ptr_cast(types, *from, *to, active_iter_types) =>
            {
                UseStep::FollowResult
            }
            OpKind::Aggregate { ty, fields, .. }
                if types.get(*ty).and_then(|d| d.js.transparent).is_some()
                    && fields.iter().filter(|&&f| f == v).count() == 1
                    && fields.iter().all(|&f| {
                        f == v || func.values.get(f).is_some_and(|d| types.is_zst(d.ty))
                    })
                    && func.values.get(v).is_some_and(|d| {
                        is_same_peeled_non_iter_ptr_cast(types, d.ty, *ty, active_iter_types)
                    }) =>
            {
                UseStep::FollowResult
            }
            OpKind::Field { base, .. }
                if *base == v
                    && func.values.get(*base).is_some_and(|d| {
                        types.get(d.ty).and_then(|td| td.js.transparent).is_some()
                    })
                    && func
                        .values
                        .get(*base)
                        .zip(use_op.result.and_then(|r| func.values.get(r)))
                        .is_some_and(|(bd, rd)| {
                            is_same_peeled_non_iter_ptr_cast(types, bd.ty, rd.ty, active_iter_types)
                        }) =>
            {
                UseStep::FollowResult
            }
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                semantic: CallSemantic::Ordinary,
                ..
            } if args.len() == 1
                && args[0] == v
                && interns
                    .str(*link_name)
                    .and_then(|s| pure_ptr_helpers.get(s))
                    .copied()
                    == Some(PurePtrHelper::SamePointee) =>
            {
                UseStep::FollowResult
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path: bpath,
                ..
            } if *r == v
                && bpath.first() == Some(&Proj::Deref)
                && func
                    .values
                    .get(v)
                    .and_then(|d| deref_step_pointee(types, d.ty))
                    .is_some_and(|pt| {
                        borrow_subpath_after_deref_is_safe(
                            types,
                            pt,
                            &bpath[1..],
                            active_iter_types,
                        )
                    }) =>
            {
                UseStep::Matched
            }
            OpKind::Drop {
                root: Root::Value(r),
                path: dpath,
                glue: DropGlue::None | DropGlue::Direct(_),
            } if *r == v && dpath.as_slice() == [Proj::Deref] => UseStep::Matched,
            OpKind::Aggregate { ty, fields, .. }
                if fields.first() == Some(&v)
                    && !fields[1..].contains(&v)
                    && types.get(types.peeled(*ty)).is_some_and(|d| {
                        matches!(
                            d.candidate(),
                            RepresentationCandidate::RefCellRef
                                | RepresentationCandidate::RefCellRefMut
                        )
                    }) =>
            {
                UseStep::Matched
            }
            OpKind::Binary {
                op: BinaryOp::Eq | BinaryOp::Ne,
                l,
                r,
                ..
            } if (*l == v || *r == v)
                && func
                    .values
                    .get(v)
                    .is_some_and(|d| is_non_iter_ptr(types, d.ty, active_iter_types)) =>
            {
                UseStep::Matched
            }
            OpKind::Cast { .. }
            | OpKind::BorrowView { .. }
            | OpKind::Drop { .. }
            | OpKind::Aggregate { .. }
            | OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => UseStep::Escape,
        }
    })
}

/// Steps one `Proj::Deref` through `&T`, `&mut T`, `*const T`, `*mut T`, or `Box<T>`.
fn deref_step_pointee(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let p = types.peeled(ty);
    let desc = types.get(p)?;
    match &desc.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            Some(*pointee)
        }
        TypeKind::Adt { args, .. } if desc.candidate() == RepresentationCandidate::Box => {
            args.first().copied()
        }
        TypeKind::Adt { .. }
        | TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Tuple(_)
        | TypeKind::FnPtr { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Pattern { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Opaque => None,
    }
}

/// True when `RawView { root, path, .. }` projects cleanly (never crossing a union, enum
/// downcast, subslice, or stepping into a direct map or active iterator) to a non-iterator pointee
/// (e.g. `*const UnsafeCell<T>` in `MutexGuard::deref` / `RefCell::borrow` or `&raw mut slice[i]`
/// in `Vec::Drain::drop`) whose result ONLY flows through same-peeled non-union casts into safe
/// `BorrowView([Proj::Deref])` references (`&T` / `&mut T`) or audited direct `Drop([Proj::Deref])`
/// calls, never escaping or being observed as a raw pointer.
#[expect(
    clippy::too_many_arguments,
    reason = "raw-view audit borrows immutable function, type table, and pure-helper maps"
)]
fn raw_view_only_feeds_safe_reborrow(
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    root_ty: TypeId,
    path: &[Proj],
    uses: &FuncUses<'_>,
    pure_ptr_helpers: &BTreeMap<JsName, PurePtrHelper>,
    root_val: ValueId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let Some(res_ty) = func.values.get(root_val).map(|d| d.ty) else {
        return false;
    };
    let Some(res_pt) = ptr_pointee_unpeeled(types, res_ty) else {
        return false;
    };
    if lookup_active_iter(types, res_pt, active_iter_types).is_some()
        || types.crosses_transparent_union(res_pt)
    {
        return false;
    }
    let mut cur = root_ty;
    let mut saw_index = false;
    let mut after_downcast = false;
    for step in path {
        if active_iter_types.contains_key(&cur)
            || lookup_active_iter(types, cur, active_iter_types).is_some()
            || map::collection_kind_of(types, cur).is_some()
        {
            return false;
        }
        match step {
            Proj::Deref => {
                after_downcast = false;
                let Some(pointee) = deref_step_pointee(types, cur) else {
                    return false;
                };
                cur = pointee;
            }
            Proj::Downcast { .. } => {
                let p = types.peeled(cur);
                if types.crosses_transparent_union(cur)
                    || !matches!(
                        types.get(p).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Enum { .. },
                            ..
                        })
                    )
                {
                    return false;
                }
                after_downcast = true;
            }
            Proj::Field { ty: field_ty, .. } => {
                let is_union = |t: TypeId| {
                    matches!(
                        types.get(t).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        })
                    )
                };
                let p = types.peeled(cur);
                if is_union(cur) || is_union(p) || types.crosses_transparent_union(cur) {
                    return false;
                }
                let was_downcast = after_downcast;
                after_downcast = false;
                if is_transparent_unwrap_step(types, cur, *field_ty) {
                    cur = *field_ty;
                    continue;
                }
                if !(is_safe_field_container(types, cur, was_downcast)
                    || is_safe_field_container(types, p, was_downcast))
                {
                    return false;
                }
                cur = *field_ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                after_downcast = false;
                if types.crosses_transparent_union(cur) {
                    return false;
                }
                let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
                    types.get(types.peeled(cur)).map(|d| &d.kind)
                else {
                    return false;
                };
                saw_index = true;
                cur = *elem;
            }
            Proj::Subslice { .. } => return false,
        }
    }
    if after_downcast
        || lookup_active_iter(types, cur, active_iter_types).is_some()
        || types.crosses_transparent_union(cur)
    {
        return false;
    }
    // `Vec::IntoIter::drop` / `Drain::drop` over `!needs_drop` containers can leave a completely
    // dead `&raw mut slice[i]` after `DropGlue::None` elimination; require a concrete safe
    // consumer for all other `RawView` shapes (and whenever the pointee is a direct map/iter).
    let allow_dead_slice_elem = saw_index
        && !is_direct_map_or_iter(types, cur, active_iter_types)
        && !is_direct_map_or_iter(types, res_pt, active_iter_types);
    raw_ptr_only_feeds_safe_reborrow_or_drop(
        func,
        types,
        interns,
        uses,
        pure_ptr_helpers,
        root_val,
        !allow_dead_slice_elem,
        active_iter_types,
    )
}

/// Conservative check whether `ty` or any transitively reachable type (including ADT type
/// arguments and ZST children) is an active iterator/entry type.
fn ty_contains_active_iter(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    if active_iter_types.is_empty() {
        return false;
    }
    let mut seen = BTreeSet::new();
    seen.insert(ty);
    let mut stack = vec![ty];
    while let Some(current) = stack.pop() {
        if active_iter_types.contains_key(&current)
            || lookup_active_iter(types, current, active_iter_types).is_some()
        {
            return true;
        }
        let Some(desc) = types.get(current) else {
            return true;
        };
        if matches!(
            desc.kind,
            TypeKind::Opaque
                | TypeKind::Adt {
                    kind: AdtKind::Opaque,
                    ..
                }
        ) {
            return true;
        }
        for_each_walk_child(desc, TypeWalk::WithAdtArgs, |child| {
            if seen.insert(child) {
                stack.push(child);
            }
        });
    }
    false
}

/// Whole-program tables borrowed by [`raw_ptr_only_feeds_safe_typed_value_ops`] and
/// [`raw_view_only_feeds_safe_typed_value_ops`] so un-inlined typed pointer helpers (such as
/// `core::ptr::{replace,read,write,swap,swap_nonoverlapping}`) can be verified directly from their
/// SSA bodies.
pub(super) struct TypedValuePtrCx<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) supported_map_items: &'a BTreeMap<JsName, SupportedMapItem>,
    pub(super) pure_ptr_helpers: &'a BTreeMap<JsName, PurePtrHelper>,
    pub(super) active_iter_types: &'a BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) is_audited_fn: &'a dyn Fn(&str) -> bool,
    pub(super) lookup_func: &'a dyn Fn(&str) -> Option<&'a Func>,
}

/// True when `root_val` (a raw pointer to a plain non-map/non-iter container `Outer` whose JS
/// representation is never directly a native `Map`/`Set` or active iterator, even after link-time
/// niche unboxing) ONLY feeds whole-value typed moves/reads/writes/swaps/reborrows of `Outer`:
/// `Deref`, `StoreThrough`, `BorrowView([Deref, ...])`, `Drop([Deref])`, `Binary(Eq|Ne)`,
/// `ReadViaCopy`, `WriteViaMove`, `TypedSwapNonOverlapping`, `Copy`/`CopyNonOverlapping`, or
/// audited direct callees whose SSA bodies satisfy this same whole-value typed-op invariant.
///
/// Fails closed on any raw field projection, byte/other-type cast, pointer offset, escape to an
/// opaque/host/indirect/virtual callee, return, struct capture, or pointer-value store.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "interprocedural whole-value raw-pointer audit exhaustively checks all op kinds and copy-intrinsic gating in one worklist"
)]
fn raw_ptr_only_feeds_safe_typed_value_ops(
    cx: &TypedValuePtrCx<'_>,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    uses: &FuncUses<'_>,
    root_val: ValueId,
    outer_peeled: TypeId,
    allow_copy_intrinsics: bool,
    depth: u8,
    visited_callees: &mut BTreeSet<JsName>,
) -> bool {
    let active_iters = cx.active_iter_types;
    let outer_ok = if allow_copy_intrinsics {
        is_plain_copy_container_ty(types, outer_peeled, active_iters, 0)
    } else {
        is_plain_copy_container_ty(types, outer_peeled, active_iters, 0)
            || is_direct_slot_niche_enum_container_ty(types, outer_peeled, active_iters)
    };
    if !outer_ok || ty_contains_active_iter(types, outer_peeled, active_iters) {
        return false;
    }
    let val_ty = |v: ValueId| func.values.get(v).map(|d| d.ty);
    let ptr_matches_outer = |ty: TypeId| {
        ptr_pointee_unpeeled(types, ty)
            .and_then(|pt| unwrap_typed_value_container_ty(types, pt, active_iters))
            .is_some_and(|(unwrapped, pt_allow_copy)| {
                types.peeled(unwrapped) == outer_peeled && (!allow_copy_intrinsics || pt_allow_copy)
            })
    };
    let val_matches_outer = |ty: TypeId| {
        unwrap_typed_value_container_ty(types, ty, active_iters).is_some_and(
            |(unwrapped, v_allow_copy)| {
                types.peeled(unwrapped) == outer_peeled && (!allow_copy_intrinsics || v_allow_copy)
            },
        )
    };
    uses.walk_value_uses(func, root_val, true, |v, use_op| match &use_op.kind {
        OpKind::Cast {
            kind:
                CastKind::PtrToPtr
                | CastKind::Transmute
                | CastKind::PointerCoercion
                | CastKind::Subtype,
            v: src,
            from,
            to,
        } if *src == v && ptr_matches_outer(*from) && ptr_matches_outer(*to) => {
            UseStep::FollowResult
        }
        OpKind::Aggregate { ty, fields, .. }
            if types.get(*ty).and_then(|d| d.js.transparent).is_some()
                && fields.iter().filter(|&&f| f == v).count() == 1
                && fields
                    .iter()
                    .all(|&f| f == v || val_ty(f).is_some_and(|ft| types.is_zst(ft)))
                && ptr_matches_outer(*ty) =>
        {
            UseStep::FollowResult
        }
        OpKind::Field { base, .. }
            if *base == v
                && val_ty(*base).is_some_and(|bt| {
                    types.get(bt).and_then(|td| td.js.transparent).is_some()
                        && ptr_matches_outer(bt)
                })
                && use_op.result.and_then(val_ty).is_some_and(ptr_matches_outer) =>
        {
            UseStep::FollowResult
        }
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            args,
            semantic: CallSemantic::Ordinary,
            ..
        } if args.len() == 1
            && args[0] == v
            && interns
                .str(*link_name)
                .and_then(|s| cx.pure_ptr_helpers.get(s))
                .copied()
                == Some(PurePtrHelper::SamePointee)
            && use_op.result.and_then(val_ty).is_some_and(ptr_matches_outer) =>
        {
            UseStep::FollowResult
        }
        OpKind::Deref(src)
            if *src == v && use_op.result.and_then(val_ty).is_some_and(val_matches_outer) =>
        {
            UseStep::Matched
        }
        OpKind::StoreThrough { ptr, v: rhs }
            if *ptr == v && *rhs != v && val_ty(*rhs).is_some_and(val_matches_outer) =>
        {
            UseStep::Matched
        }
        OpKind::BorrowView {
            root: Root::Value(r),
            path: bpath,
            ..
        } if *r == v
            && bpath.first() == Some(&Proj::Deref)
            && val_ty(v)
                .and_then(|vt| deref_step_pointee(types, vt))
                .is_some_and(|pt| {
                    borrow_subpath_after_deref_is_safe(types, pt, &bpath[1..], active_iters)
                }) =>
        {
            UseStep::Matched
        }
        OpKind::Drop {
            root: Root::Value(r),
            path: dpath,
            glue: DropGlue::None | DropGlue::Direct(_),
        } if *r == v && dpath.as_slice() == [Proj::Deref] => UseStep::Matched,
        OpKind::Intrinsic {
            name,
            args,
            types: targs,
            ..
        } => {
            let id = IntrinsicId::from_interns(interns, *name);
            let ok = if id == IntrinsicId::ReadViaCopy {
                args.as_slice() == [v]
                    && targs.first().copied().is_some_and(val_matches_outer)
                    && use_op.result.and_then(val_ty).is_some_and(val_matches_outer)
            } else if id == IntrinsicId::WriteViaMove {
                args.len() == 2
                    && args[0] == v
                    && args[1] != v
                    && targs.first().copied().is_some_and(val_matches_outer)
                    && val_ty(args[1]).is_some_and(val_matches_outer)
            } else if id == IntrinsicId::TypedSwapNonOverlapping {
                args.len() >= 2
                    && (args[0] == v || args[1] == v)
                    && targs.first().copied().is_some_and(val_matches_outer)
                    && args[..2]
                        .iter()
                        .all(|&a| val_ty(a).is_some_and(ptr_matches_outer))
            } else if allow_copy_intrinsics
                && matches!(id, IntrinsicId::Copy | IntrinsicId::CopyNonOverlapping)
            {
                args.len() == 3
                    && (args[0] == v || args[1] == v)
                    && args[2] != v
                    && targs.first().copied().is_some_and(val_matches_outer)
                    && args[..2]
                        .iter()
                        .all(|&a| val_ty(a).is_some_and(ptr_matches_outer))
            } else {
                false
            };
            if ok {
                UseStep::Matched
            } else {
                UseStep::Escape
            }
        }
        OpKind::Binary {
            op: BinaryOp::Eq | BinaryOp::Ne,
            l,
            r,
            ..
        } if *l == v || *r == v => UseStep::Matched,
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            args,
            semantic: CallSemantic::Ordinary,
            ..
        } if depth > 0 => {
            let Some(callee_str) = interns.str(*link_name) else {
                return UseStep::Escape;
            };
            if !(cx.is_audited_fn)(callee_str) || cx.supported_map_items.contains_key(callee_str) {
                return UseStep::Escape;
            }
            let Some(callee_func) = (cx.lookup_func)(callee_str) else {
                return UseStep::Escape;
            };
            let Some(callee_interns) = cx.table.get(callee_str).and_then(|it| it.jir.interns())
            else {
                return UseStep::Escape;
            };
            let Some(entry_block) = callee_func.blocks.get(RBlockId(0)) else {
                return UseStep::Escape;
            };
            if entry_block.params.len() != args.len() {
                return UseStep::Escape;
            }
            let callee_key = JsName::new(callee_str.to_owned());
            if !visited_callees.insert(callee_key.clone()) {
                return UseStep::Escape;
            }
            let callee_types = &callee_interns.types;
            let callee_uses = FuncUses::build(callee_func);
            let mut all_matching_params_ok = false;
            for (idx, &arg) in args.iter().enumerate() {
                if arg != v {
                    continue;
                }
                let param = entry_block.params[idx];
                let param_matches = callee_func
                    .values
                    .get(param)
                    .and_then(|d| ptr_pointee_unpeeled(callee_types, d.ty))
                    .and_then(|pt| unwrap_typed_value_container_ty(callee_types, pt, active_iters))
                    .is_some_and(|(unwrapped, pt_allow_copy)| {
                        callee_types.peeled(unwrapped) == outer_peeled
                            && (!allow_copy_intrinsics || pt_allow_copy)
                    });
                if !param_matches
                    || !raw_ptr_only_feeds_safe_typed_value_ops(
                        cx,
                        callee_func,
                        callee_types,
                        callee_interns,
                        &callee_uses,
                        param,
                        outer_peeled,
                        allow_copy_intrinsics,
                        depth - 1,
                        visited_callees,
                    )
                {
                    visited_callees.remove(&callee_key);
                    return UseStep::Escape;
                }
                all_matching_params_ok = true;
            }
            visited_callees.remove(&callee_key);
            if all_matching_params_ok {
                UseStep::Matched
            } else {
                UseStep::Escape
            }
        }
        OpKind::Cast { .. }
        | OpKind::Aggregate { .. }
        | OpKind::Field { .. }
        | OpKind::Call { .. }
        | OpKind::BorrowView { .. }
        | OpKind::Drop { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::Binary { .. }
        | OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Repeat { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Unary { .. }
        | OpKind::Host { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => UseStep::Escape,
    })
}

/// True when `RawView { root, path, .. }` projects cleanly (never crossing a union, subslice, or
/// stepping into a direct map or active iterator) to a plain non-map/non-iter container `Outer`
/// (e.g. `UnsafeCell<Option<(Changeset, ...)>>` inside `Cell::take`/`Cell::replace`/`Cell::set`)
/// whose resulting raw pointer is consumed strictly by whole-value typed moves/reads/writes/swaps
/// of `Outer`.
#[expect(
    clippy::too_many_arguments,
    reason = "raw-view audit borrows immutable program context, function/type tables, and projection path"
)]
fn raw_view_only_feeds_safe_typed_value_ops(
    cx: &TypedValuePtrCx<'_>,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    root_ty: TypeId,
    path: &[Proj],
    uses: &FuncUses<'_>,
    root_val: ValueId,
) -> bool {
    let active_iters = cx.active_iter_types;
    let Some(res_ty) = func.values.get(root_val).map(|d| d.ty) else {
        return false;
    };
    let Some(res_pt) = ptr_pointee_unpeeled(types, res_ty) else {
        return false;
    };
    let Some((res_unwrapped, res_allow_copy)) =
        unwrap_typed_value_container_ty(types, res_pt, active_iters)
    else {
        return false;
    };
    if ty_contains_active_iter(types, res_pt, active_iters) {
        return false;
    }
    let is_union = |t: TypeId| {
        matches!(
            types.get(t).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            })
        )
    };
    let mut cur = root_ty;
    let mut after_downcast = false;
    for step in path {
        if active_iters.contains_key(&cur)
            || lookup_active_iter(types, cur, active_iters).is_some()
            || map::collection_kind_of(types, cur).is_some()
        {
            return false;
        }
        match step {
            Proj::Deref => {
                after_downcast = false;
                let Some(pointee) = deref_step_pointee(types, cur) else {
                    return false;
                };
                cur = pointee;
            }
            Proj::Downcast { .. } => {
                let p = types.peeled(cur);
                if types.crosses_transparent_union(cur)
                    || !matches!(
                        types.get(p).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Enum { .. },
                            ..
                        })
                    )
                {
                    return false;
                }
                after_downcast = true;
            }
            Proj::Field { ty: field_ty, .. } => {
                let p = types.peeled(cur);
                if is_union(cur) || is_union(p) || types.crosses_transparent_union(cur) {
                    return false;
                }
                let was_downcast = after_downcast;
                after_downcast = false;
                if is_transparent_unwrap_step(types, cur, *field_ty) {
                    cur = *field_ty;
                    continue;
                }
                if !(is_safe_field_container(types, cur, was_downcast)
                    || is_safe_field_container(types, p, was_downcast))
                {
                    return false;
                }
                cur = *field_ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                after_downcast = false;
                if types.crosses_transparent_union(cur) {
                    return false;
                }
                let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
                    types.get(types.peeled(cur)).map(|d| &d.kind)
                else {
                    return false;
                };
                cur = *elem;
            }
            Proj::Subslice { .. } => return false,
        }
    }
    if after_downcast {
        return false;
    }
    let Some((cur_unwrapped, cur_allow_copy)) =
        unwrap_typed_value_container_ty(types, cur, active_iters)
    else {
        return false;
    };
    if types.peeled(cur_unwrapped) != types.peeled(res_unwrapped)
        || ty_contains_active_iter(types, cur, active_iters)
    {
        return false;
    }
    let mut visited = BTreeSet::new();
    raw_ptr_only_feeds_safe_typed_value_ops(
        cx,
        func,
        types,
        interns,
        uses,
        root_val,
        types.peeled(res_unwrapped),
        res_allow_copy && cur_allow_copy,
        3,
        &mut visited,
    )
}

/// True when `ty` is a non-union value type whose JS representation is NEVER directly a native
/// collection (`Map`/`Set`) or active iterator — including after link-time niche unboxing
/// (`NullNiche`, `SentinelNiche`, `ErrBox`) — so typed element copy (`copy`/`copy_nonoverlapping`)
/// using `nested_clone.map` and top-level `overwrite` preserves any nested native collections
/// without observing baseline collection fields.
fn is_plain_copy_container_ty(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    depth: u8,
) -> bool {
    if depth >= 8 {
        return false;
    }
    if is_direct_map_or_iter(types, ty, active_iter_types) {
        return false;
    }
    if types.crosses_transparent_union(ty) {
        return false;
    }
    let peeled = types.peeled(ty);
    if is_direct_map_or_iter(types, peeled, active_iter_types) {
        return false;
    }
    let Some(desc) = types.get(peeled) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        }
        | TypeKind::Tuple(_) => true,
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            // A `>= 3`-variant indirect tagged enum (e.g. `OnceLock`/`LazyLock` `State<T, F>` =
            // `Uninit(F) | Poisoned | Init(T)`) can never be niche-unboxed (`NullNiche` /
            // `SentinelNiche` / `ErrBox` only apply to 2-variant enums; `TypeofUnion`/`TaggedInt`
            // are direct `!is_indirect`), so its JS representation is always a `{ TAG, ... }`
            // object and never directly a JS `Map`/`Set`.
            if variants.len() >= 3
                && desc.js.is_indirect
                && matches!(
                    types.enum_repr(peeled),
                    Some(
                        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                            | EnumRepr::Specialized(SpecializedEnumRepr::IntTag {
                                fieldless: false
                            })
                    )
                )
            {
                return true;
            }
            // An enum variant with a single non-ZST field may be unboxed directly by link-time
            // niche specialization (`NullNiche` / `SentinelNiche` / `ErrBox`), so require every
            // such payload to itself be a safe non-map/non-iter container (rejecting e.g.
            // `Option<HashMap<..>>` where `overwrite(old_map, new_map)` would fail on JS `Map`).
            variants.iter().all(|v| {
                let mut non_zst = v.fields.iter().filter(|f| !types.is_zst(f.ty));
                match (non_zst.next(), non_zst.next()) {
                    (Some(only), None) => {
                        is_plain_copy_container_ty(types, only.ty, active_iter_types, depth + 1)
                    }
                    (None, _) | (Some(_), Some(_)) => true,
                }
            })
        }
        TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. } => {
            is_plain_copy_container_ty(types, *elem, active_iter_types, depth + 1)
        }
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            lookup_active_iter(types, *pointee, active_iter_types).is_none()
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::FnPtr { .. }
        | TypeKind::FnDef { .. } => true,
        TypeKind::Adt {
            kind: AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Pattern { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Opaque => false,
    }
}

/// Conservative check whether `ty` or any transitively reachable type (including ADT type
/// arguments and ZST children) is a candidate native collection or an active iterator/entry.
fn ty_contains_map_or_iter(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let mut seen = BTreeSet::new();
    seen.insert(ty);
    let mut stack = vec![ty];
    while let Some(current) = stack.pop() {
        if map::collection_kind_of(types, current).is_some()
            || lookup_active_iter(types, current, active_iter_types).is_some()
        {
            return true;
        }
        let Some(desc) = types.get(current) else {
            return true;
        };
        if matches!(
            desc.kind,
            TypeKind::Opaque
                | TypeKind::Adt {
                    kind: AdtKind::Opaque,
                    ..
                }
        ) {
            return true;
        }
        for_each_walk_child(desc, TypeWalk::WithAdtArgs, |child| {
            if seen.insert(child) {
                stack.push(child);
            }
        });
    }
    false
}

/// True when `RawView { root, path, .. }` strictly projects through non-union structs/tuples
/// (e.g. `(*rc_inner).weak.value` in `Rc::downgrade` or `(*guard).flag.value` in drop glue)
/// without crossing any union, enum downcast, native collection, or active iterator, and both
/// the projected field type and resulting raw-pointer type are completely free of collections
/// and active iterators.
fn is_map_free_field_raw_view(
    types: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    res_ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let mut cur = root_ty;
    let mut saw_real_field = false;
    let mut after_downcast = false;
    for step in path {
        if active_iter_types.contains_key(&cur)
            || lookup_active_iter(types, cur, active_iter_types).is_some()
            || map::collection_kind_of(types, cur).is_some()
        {
            return false;
        }
        match step {
            Proj::Deref => {
                after_downcast = false;
                let Some(pointee) = deref_step_pointee(types, cur) else {
                    return false;
                };
                cur = pointee;
            }
            Proj::Downcast { .. } => {
                let p = types.peeled(cur);
                if types.crosses_transparent_union(cur)
                    || !matches!(
                        types.get(p).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Enum { .. },
                            ..
                        })
                    )
                {
                    return false;
                }
                after_downcast = true;
            }
            Proj::Field { ty: field_ty, .. } => {
                let is_union = |t: TypeId| {
                    matches!(
                        types.get(t).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        })
                    )
                };
                let p = types.peeled(cur);
                if is_union(cur) || is_union(p) || types.crosses_transparent_union(cur) {
                    return false;
                }
                let was_downcast = after_downcast;
                after_downcast = false;
                if is_transparent_unwrap_step(types, cur, *field_ty) {
                    cur = *field_ty;
                    continue;
                }
                if !(is_safe_field_container(types, cur, was_downcast)
                    || is_safe_field_container(types, p, was_downcast))
                {
                    return false;
                }
                saw_real_field = true;
                cur = *field_ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                after_downcast = false;
                if types.crosses_transparent_union(cur) {
                    return false;
                }
                let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
                    types.get(types.peeled(cur)).map(|d| &d.kind)
                else {
                    return false;
                };
                saw_real_field = true;
                cur = *elem;
            }
            Proj::Subslice { .. } => return false,
        }
    }
    saw_real_field
        && !after_downcast
        && !ty_contains_map_or_iter(types, cur, active_iter_types)
        && !ty_contains_map_or_iter(types, res_ty, active_iter_types)
}

/// True when `ty` is an immutable raw pointer `*const T` (or a tuple of primitives and `*const _`)
/// whose standard-library `Hash`/`Eq`/`PartialEq` implementations inspect strictly pointer
/// addresses and never dereference any pointee.
fn is_const_ptr_identity_key_ty(types: &TypeTable, ty: TypeId) -> bool {
    let peeled = types.peeled(ty);
    match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::RawPointer { mutable: false, .. }) => true,
        Some(TypeKind::Tuple(elems)) if !elems.is_empty() => {
            let mut has_const_ptr = false;
            for &elem in elems {
                let ep = types.peeled(elem);
                match types.get(ep).map(|d| &d.kind) {
                    Some(TypeKind::RawPointer { mutable: false, .. }) => has_const_ptr = true,
                    Some(
                        TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Str,
                    ) => {}
                    _ => return false,
                }
            }
            has_const_ptr
        }
        _ => false,
    }
}

/// True when `map_ty` is a stdlib `HashMap` / `HashSet` / `BTreeMap` whose key type satisfies
/// [`is_const_ptr_identity_key_ty`].
fn map_key_is_const_ptr_identity_ty(types: &TypeTable, map_ty: TypeId) -> bool {
    let Some((kind, id)) = map::collection_kind_of(types, map_ty) else {
        return false;
    };
    if !matches!(
        kind,
        NativeCollectionKind::StdHashMap
            | NativeCollectionKind::StdHashSet
            | NativeCollectionKind::BTreeMap
    ) {
        return false;
    }
    let Some(TypeKind::Adt { args, .. }) = types.get(id).map(|d| &d.kind) else {
        return false;
    };
    args.first()
        .is_some_and(|&key_ty| is_const_ptr_identity_key_ty(types, key_ty))
}

/// True when `op` is a `supported_map_items` lookup/insert/remove/entry call consuming strictly
/// the key operand at `args[1]` on a raw-pointer-keyed map.
fn is_const_ptr_map_key_call(
    cx: &TypedValuePtrCx<'_>,
    types: &TypeTable,
    interns: &Interns,
    link_name: mires_object::jir::interns::StrId,
    args: &[ValueId],
    v: ValueId,
    by_ref: bool,
) -> bool {
    if args.len() < 2 || args[1] != v || args[0] == v || args[2..].contains(&v) {
        return false;
    }
    let Some(info) = interns
        .str(link_name)
        .and_then(|s| cx.supported_map_items.get(s))
    else {
        return false;
    };
    if !map_key_is_const_ptr_identity_ty(types, info.map_ty) {
        return false;
    }
    if by_ref {
        matches!(
            info.op,
            CollectionItemOp::Basic(
                MapOp::ContainsKey
                    | MapOp::Get
                    | MapOp::GetMut
                    | MapOp::GetKeyValue
                    | MapOp::Remove
                    | MapOp::RemoveEntry
            )
        )
    } else {
        matches!(
            info.op,
            CollectionItemOp::Basic(MapOp::Insert | MapOp::Entry)
        )
    }
}

/// Verifies that a shared reference `&*const T` (or `&(*const T, ...)`) produced by borrowing a
/// tracked pointer-identity value ONLY feeds pointer-identity operations (`Deref` back into
/// `raw_ptr_only_feeds_ptr_identity_ops`, map lookup/remove key ref, `NativeMap` key, or audited
/// direct callees).
#[expect(
    clippy::too_many_arguments,
    reason = "use-def walk borrows read-only context, function, type table, and cycle-guard set"
)]
fn ref_to_ptr_only_feeds_ptr_identity_ops(
    cx: &TypedValuePtrCx<'_>,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    uses: &FuncUses<'_>,
    ref_val: ValueId,
    depth: u32,
    visited_fns: &mut BTreeSet<String>,
) -> bool {
    uses.walk_value_uses(func, ref_val, false, |v, use_op| match &use_op.kind {
        OpKind::Deref(ptr) if *ptr == v => use_op.result.map_or(UseStep::Matched, |res| {
            if raw_ptr_only_feeds_ptr_identity_ops(
                cx,
                func,
                types,
                interns,
                uses,
                res,
                depth,
                visited_fns,
            ) {
                UseStep::Matched
            } else {
                UseStep::Escape
            }
        }),
        OpKind::BorrowView {
            root: Root::Value(src),
            path,
            mutable: false,
        } if *src == v && path.as_slice() == [Proj::Deref] => UseStep::FollowResult,
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            args,
            semantic: CallSemantic::Ordinary | CallSemantic::Standard(_) | CallSemantic::RawParts,
            ..
        } => {
            if is_const_ptr_map_key_call(cx, types, interns, *link_name, args, v, true) {
                return UseStep::Matched;
            }
            if depth == 0 {
                return UseStep::Escape;
            }
            let Some(callee_str) = interns.str(*link_name) else {
                return UseStep::Escape;
            };
            if !(cx.is_audited_fn)(callee_str) || visited_fns.contains(callee_str) {
                return UseStep::Escape;
            }
            let (Some(callee_item), Some(callee_func)) =
                (cx.table.get(callee_str), (cx.lookup_func)(callee_str))
            else {
                return UseStep::Escape;
            };
            let Some(callee_interns) = callee_item.jir.interns() else {
                return UseStep::Escape;
            };
            let Some(entry) = callee_func.blocks.first() else {
                return UseStep::Escape;
            };
            let callee_uses = FuncUses::build(callee_func);
            visited_fns.insert(callee_str.to_owned());
            let mut all_ok = true;
            for (pi, &arg) in args.iter().enumerate() {
                if arg != v {
                    continue;
                }
                let Some(&param) = entry.params.get(pi) else {
                    all_ok = false;
                    break;
                };
                if !ref_to_ptr_only_feeds_ptr_identity_ops(
                    cx,
                    callee_func,
                    &callee_interns.types,
                    callee_interns,
                    &callee_uses,
                    param,
                    depth - 1,
                    visited_fns,
                ) {
                    all_ok = false;
                    break;
                }
            }
            visited_fns.remove(callee_str);
            if all_ok {
                UseStep::Matched
            } else {
                UseStep::Escape
            }
        }
        OpKind::NativeMap(nm) => {
            let key_only = matches!(
                &nm.action,
                mires_jir_ssa::repr::NativeMapAction::Probe { map, key }
                    | mires_jir_ssa::repr::NativeMapAction::Has { map, key }
                    | mires_jir_ssa::repr::NativeMapAction::Remove { map, key }
                    if *map != v && key.primary_val() == v
            );
            if key_only && map_key_is_const_ptr_identity_ty(types, nm.meta.map_ty) {
                UseStep::Matched
            } else {
                UseStep::Escape
            }
        }
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::Call { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => UseStep::Escape,
    })
}

/// Verifies that an immutable raw pointer (e.g. `std::ptr::from_ref(schema)`) is ONLY ever used
/// for pointer identity (comparisons, `addr()` / integer address exposure, `*const`-keyed
/// `HashMap`/`HashSet`/`BTreeMap` lookup/insert/remove, transparent pointer wrappers, or audited
/// helpers preserving the same invariant), and NEVER dereferenced, written through, offset,
/// passed to intrinsics/host/indirect calls, or escaped via return/store.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "use-def walk checks all pointer-identity operations across cells, casts, calls, and NativeMap ops"
)]
pub(super) fn raw_ptr_only_feeds_ptr_identity_ops(
    cx: &TypedValuePtrCx<'_>,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    uses: &FuncUses<'_>,
    root_val: ValueId,
    depth: u32,
    visited_fns: &mut BTreeSet<String>,
) -> bool {
    let mut checked_cells: BTreeSet<mires_jir_ssa::repr::CellId> = BTreeSet::new();
    uses.walk_value_uses(func, root_val, false, |v, use_op| match &use_op.kind {
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v: src,
            ..
        } if *src == v => UseStep::Matched,
        OpKind::Cast {
            kind:
                CastKind::PtrToPtr
                | CastKind::PointerCoercion
                | CastKind::Transmute
                | CastKind::Subtype,
            v: src,
            from,
            to,
        } if *src == v => {
            if is_int_type(types, *to) {
                return UseStep::Matched;
            }
            let to_is_const_ptr_or_transparent = match types.get(types.peeled(*to)).map(|d| &d.kind)
            {
                Some(TypeKind::RawPointer {
                    mutable: false,
                    pointee,
                }) => {
                    let from_pt = ptr_or_non_null_pointee(types, *from);
                    let to_pt = types.peeled(*pointee);
                    from_pt.is_some_and(|fp| types.peeled(fp) == to_pt)
                        || types.is_zst(*pointee)
                        || types.byte_element(to_pt)
                }
                _ => false,
            };
            if to_is_const_ptr_or_transparent {
                UseStep::FollowResult
            } else {
                UseStep::Escape
            }
        }
        OpKind::Aggregate { ty, fields, .. } => {
            let is_transparent_wrap = types.get(*ty).and_then(|d| d.js.transparent).is_some()
                && fields.iter().filter(|&&f| f == v).count() == 1
                && fields
                    .iter()
                    .all(|&f| f == v || func.values.get(f).is_some_and(|d| types.is_zst(d.ty)));
            let is_tuple_wrap = matches!(
                types.get(types.peeled(*ty)).map(|d| &d.kind),
                Some(TypeKind::Tuple(_))
            );
            if (is_transparent_wrap || is_tuple_wrap) && is_const_ptr_identity_key_ty(types, *ty) {
                UseStep::FollowResult
            } else {
                UseStep::Escape
            }
        }
        OpKind::Field { base, .. }
            if *base == v
                && func
                    .values
                    .get(*base)
                    .is_some_and(|d| is_const_ptr_identity_key_ty(types, d.ty)) =>
        {
            UseStep::FollowResult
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
            l,
            r,
            ..
        } if *l == v || *r == v => UseStep::Matched,
        OpKind::BorrowView {
            root: Root::Value(src),
            path,
            mutable: false,
        } if *src == v && path.is_empty() => use_op.result.map_or(UseStep::Matched, |res| {
            if ref_to_ptr_only_feeds_ptr_identity_ops(
                cx,
                func,
                types,
                interns,
                uses,
                res,
                depth,
                visited_fns,
            ) {
                UseStep::Matched
            } else {
                UseStep::Escape
            }
        }),
        OpKind::CellStore { cell, v: stored } if *stored == v => {
            if !checked_cells.insert(*cell) {
                return UseStep::Matched;
            }
            for block in &func.blocks {
                for op in block.all_ops() {
                    if matches!(&op.kind, OpKind::CellStore { cell: c, .. } if *c == *cell) {
                    } else if let OpKind::CellLoad(c) = &op.kind {
                        if *c == *cell {
                            if let Some(res) = op.result {
                                if !raw_ptr_only_feeds_ptr_identity_ops(
                                    cx,
                                    func,
                                    types,
                                    interns,
                                    uses,
                                    res,
                                    depth,
                                    visited_fns,
                                ) {
                                    return UseStep::Escape;
                                }
                            }
                        }
                    } else if let OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        mutable: false,
                    } = &op.kind
                    {
                        if *c == *cell && path.is_empty() {
                            if let Some(res) = op.result {
                                if !ref_to_ptr_only_feeds_ptr_identity_ops(
                                    cx,
                                    func,
                                    types,
                                    interns,
                                    uses,
                                    res,
                                    depth,
                                    visited_fns,
                                ) {
                                    return UseStep::Escape;
                                }
                            }
                        } else if *c == *cell {
                            return UseStep::Escape;
                        }
                    } else if matches!(
                        &op.kind,
                        OpKind::Drop {
                            root: Root::Cell(c),
                            path,
                            glue: DropGlue::None,
                        } if *c == *cell && path.is_empty()
                    ) {
                    } else if matches!(
                        &op.kind,
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            ..
                        } | OpKind::RawView {
                            root: Root::Cell(c),
                            ..
                        } | OpKind::Drop {
                            root: Root::Cell(c),
                            ..
                        } if *c == *cell
                    ) {
                        return UseStep::Escape;
                    }
                }
            }
            UseStep::Matched
        }
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            args,
            semantic:
                CallSemantic::Ordinary | CallSemantic::Standard(_) | CallSemantic::RawParts,
            ..
        } => {
            if let Some(helper) = interns
                .str(*link_name)
                .and_then(|s| cx.pure_ptr_helpers.get(s))
                .copied()
            {
                match helper {
                    PurePtrHelper::PtrToIntAddr | PurePtrHelper::SentinelPred => {
                        return UseStep::Matched;
                    }
                    PurePtrHelper::SamePointee
                    | PurePtrHelper::ToZstPtr
                    | PurePtrHelper::ToBytePtr
                        if args.len() == 1 && args[0] == v =>
                    {
                        let res_is_const_ptr = use_op
                            .result
                            .and_then(|r| func.values.get(r))
                            .is_some_and(|d| is_const_ptr_identity_key_ty(types, d.ty));
                        return if res_is_const_ptr {
                            UseStep::FollowResult
                        } else {
                            UseStep::Escape
                        };
                    }
                    PurePtrHelper::SamePointee
                    | PurePtrHelper::ToZstPtr
                    | PurePtrHelper::ToBytePtr
                    | PurePtrHelper::TransparentRawView => return UseStep::Escape,
                }
            }
            if is_const_ptr_map_key_call(cx, types, interns, *link_name, args, v, false) {
                return UseStep::Matched;
            }
            if depth == 0 {
                return UseStep::Escape;
            }
            let Some(callee_str) = interns.str(*link_name) else {
                return UseStep::Escape;
            };
            if !(cx.is_audited_fn)(callee_str) || visited_fns.contains(callee_str) {
                return UseStep::Escape;
            }
            let (Some(callee_item), Some(callee_func)) =
                (cx.table.get(callee_str), (cx.lookup_func)(callee_str))
            else {
                return UseStep::Escape;
            };
            let Some(callee_interns) = callee_item.jir.interns() else {
                return UseStep::Escape;
            };
            let Some(entry) = callee_func.blocks.first() else {
                return UseStep::Escape;
            };
            let callee_uses = FuncUses::build(callee_func);
            visited_fns.insert(callee_str.to_owned());
            let mut all_ok = true;
            for (pi, &arg) in args.iter().enumerate() {
                if arg != v {
                    continue;
                }
                let Some(&param) = entry.params.get(pi) else {
                    all_ok = false;
                    break;
                };
                if !raw_ptr_only_feeds_ptr_identity_ops(
                    cx,
                    callee_func,
                    &callee_interns.types,
                    callee_interns,
                    &callee_uses,
                    param,
                    depth - 1,
                    visited_fns,
                ) {
                    all_ok = false;
                    break;
                }
            }
            visited_fns.remove(callee_str);
            if all_ok {
                UseStep::Matched
            } else {
                UseStep::Escape
            }
        }
        OpKind::NativeMap(nm) => {
            let key_only = matches!(
                &nm.action,
                mires_jir_ssa::repr::NativeMapAction::Probe { map, key }
                    | mires_jir_ssa::repr::NativeMapAction::Has { map, key }
                    | mires_jir_ssa::repr::NativeMapAction::Remove { map, key }
                    | mires_jir_ssa::repr::NativeMapAction::SetInsert { map, key }
                    if *map != v && key.primary_val() == v
            ) || matches!(
                &nm.action,
                mires_jir_ssa::repr::NativeMapAction::Insert { map, key, val }
                    if *map != v && *val != v && key.primary_val() == v
            );
            if key_only && map_key_is_const_ptr_identity_ty(types, nm.meta.map_ty) {
                UseStep::Matched
            } else {
                UseStep::Escape
            }
        }
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::Call { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => UseStep::Escape,
    })
}

/// Returns `true` iff walking `path` from `root_ty` never steps through a direct collection or
/// active iterator's fields/variants and ends at a non-map/non-iter pointee.
fn raw_view_path_avoids_direct_map_or_iter(
    types: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let mut cur = root_ty;
    for step in path {
        if is_direct_map_or_iter(types, cur, active_iter_types) {
            return false;
        }
        match step {
            Proj::Deref => {
                let Some(pt) = deref_step_pointee(types, cur) else {
                    return false;
                };
                cur = pt;
            }
            Proj::Downcast { .. } => {}
            Proj::Field { ty, .. } => {
                cur = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
                    types.get(types.peeled(cur)).map(|d| &d.kind)
                else {
                    return false;
                };
                cur = *elem;
            }
            Proj::Subslice { .. } => return false,
        }
    }
    !is_direct_map_or_iter(types, cur, active_iter_types)
}

/// Immutable whole-program audit facts shared across every [`NativeTypeAuditor`] created during
/// one fixpoint iteration.
pub(super) struct SharedFuncAudit<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) core_crate_id: Option<u64>,
    pub(super) supported_map_items: &'a BTreeMap<JsName, SupportedMapItem>,
    pub(super) excluded_replaced_bodies: &'a BTreeMap<JsName, NativeBody>,
    pub(super) active_maps: &'a BTreeSet<TypeId>,
    pub(super) active_iter_types: &'a BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) audited_vtables:
        &'a BTreeSet<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>)>,
    pub(super) virtual_audit: &'a VirtualTraitAudit,
    pub(super) fn_ptr_audit: &'a FnPtrAudit,
    pub(super) forwarding_shims: &'a ForwardingShimIndex,
    pub(super) used_forwarding_shims: Option<&'a std::sync::atomic::AtomicBool>,
    pub(super) pure_ptr_helpers: &'a BTreeMap<JsName, PurePtrHelper>,
    pub(super) safe_pure_cast_helpers: &'a BTreeSet<JsName>,
    pub(super) safe_raw_view_helpers: &'a BTreeSet<JsName>,
    pub(super) is_audited_fn: &'a (dyn Fn(&str) -> bool + Sync),
    pub(super) lookup_func: &'a (dyn Fn(&str) -> Option<&'a Func> + Sync),
}

/// Borrowed `OpKind::Call` fields grouped for [`NativeTypeAuditor::audit_call`].
struct CallParts<'a> {
    callee: &'a RCallee,
    args: &'a [ValueId],
    semantic: &'a CallSemantic,
}

/// Stateful per-function SSA auditor verifying that every reachable op preserves native
/// collection, auxiliary iterator/entry, and `Box` representations.
pub(super) struct NativeTypeAuditor<'a, 'b> {
    item_name: &'b str,
    shared: &'b SharedFuncAudit<'a>,
    func: &'b Func,
    types: &'a TypeTable,
    interns: &'a Interns,
    item_role: AuditItemRole,
    reached: BTreeSet<RBlockId>,
    def_map: Vec<Option<&'b OpKind>>,
    cell_store_counts: Vec<(u32, Option<RBlockId>)>,
    lazy_uses: Option<FuncUses<'b>>,
    lazy_single_pred_params: Option<BTreeMap<ValueId, ValueId>>,
    memo: &'b mut AuditTypeMemo<'a>,
    audit: &'b mut TypeAudit,
}

impl<'a, 'b> NativeTypeAuditor<'a, 'b> {
    pub(super) fn new(
        item_name: &'b str,
        shared: &'b SharedFuncAudit<'a>,
        func: &'b Func,
        interns: &'a Interns,
        item_role: AuditItemRole,
        memo: &'b mut AuditTypeMemo<'a>,
        audit: &'b mut TypeAudit,
    ) -> Self {
        let types = &interns.types;
        let reached = crate::analysis::byte_views::reachable_blocks(func, types);
        let mut def_map: Vec<Option<&'b OpKind>> = vec![None; func.values.len()];
        let mut cell_store_counts: Vec<(u32, Option<RBlockId>)> = vec![(0, None); func.cells.len()];
        for (bi, block) in func.blocks.iter().enumerate() {
            let b_id = RBlockId(bi as u32);
            if !reached.contains(&b_id) {
                continue;
            }
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    if let Some(slot) = def_map.get_mut(res.0 as usize) {
                        *slot = Some(&op.kind);
                    }
                }
                if let OpKind::CellStore { cell, .. } = &op.kind {
                    if let Some((count, first_bb)) = cell_store_counts.get_mut(cell.0 as usize) {
                        *count += 1;
                        if first_bb.is_none() {
                            *first_bb = Some(b_id);
                        }
                    }
                }
            }
        }
        Self {
            item_name,
            shared,
            func,
            types,
            interns,
            item_role,
            reached,
            def_map,
            cell_store_counts,
            lazy_uses: None,
            lazy_single_pred_params: None,
            memo,
            audit,
        }
    }

    #[inline]
    fn val_ty(&self, v: ValueId) -> Option<TypeId> {
        self.func.values.get(v).map(|d| d.ty)
    }

    fn ensure_uses(&mut self) {
        if self.lazy_uses.is_none() {
            self.lazy_uses = Some(FuncUses::build(self.func));
        }
    }

    #[inline]
    fn uses(&self) -> &FuncUses<'b> {
        self.lazy_uses
            .as_ref()
            .expect("ensure_uses must be called first")
    }

    fn ensure_single_pred_params(&mut self) {
        if self.lazy_single_pred_params.is_none() {
            self.lazy_single_pred_params = Some(build_single_pred_params(self.func));
        }
    }

    #[inline]
    fn single_pred_params(&self) -> &BTreeMap<ValueId, ValueId> {
        self.lazy_single_pred_params
            .as_ref()
            .expect("ensure_single_pred_params must be called first")
    }

    fn disqualify_all_maps(&mut self, ty: TypeId) {
        self.memo
            .collect_collections(self.types, ty, &mut self.audit.disqualified_maps);
        self.memo.collect_iter_maps_with_adt_args(
            self.types,
            ty,
            self.shared.active_iter_types,
            &mut self.audit.disqualified_maps,
        );
    }

    /// Disqualifies only collections/iterators directly stepped through by `path` or stored
    /// inline by value inside the `RawView` target type, without traversing independent heap
    /// indirections (`Rc`/`Arc`/`Weak`/`Box`/`Vec`/references/raw pointers). Fails closed onto
    /// [`Self::disqualify_all_maps`] if `path` or the outer pointer cannot be resolved.
    fn disqualify_raw_view_maps(
        &mut self,
        root_ty: Option<TypeId>,
        path: &[Proj],
        res_ty: Option<TypeId>,
    ) {
        let active_iters = self.shared.active_iter_types;
        if let Some(r_ty) = root_ty {
            let mut cur = r_ty;
            let mut stepped_ok = true;
            for step in path {
                if let Some((_, id)) = map::collection_kind_of(self.types, cur) {
                    self.audit.disqualified_maps.insert(id);
                }
                if let Some((_, owners)) = lookup_active_iter(self.types, cur, active_iters) {
                    self.audit.disqualified_maps.extend(owners.iter().copied());
                }
                match step {
                    Proj::Deref => {
                        let Some(pt) = deref_step_pointee(self.types, cur) else {
                            self.disqualify_all_maps(cur);
                            stepped_ok = false;
                            break;
                        };
                        cur = pt;
                    }
                    Proj::Downcast { .. } => {}
                    Proj::Field { ty, .. } => {
                        let is_union_cur = matches!(
                            self.types.get(cur).map(|d| &d.kind),
                            Some(TypeKind::Adt {
                                kind: AdtKind::Union { .. },
                                ..
                            })
                        ) || matches!(
                            self.types.get(self.types.peeled(cur)).map(|d| &d.kind),
                            Some(TypeKind::Adt {
                                kind: AdtKind::Union { .. },
                                ..
                            })
                        );
                        if is_union_cur {
                            self.disqualify_all_maps(cur);
                            stepped_ok = false;
                            break;
                        }
                        cur = *ty;
                    }
                    Proj::Index(_) | Proj::ConstantIndex { .. } => {
                        let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
                            self.types.get(self.types.peeled(cur)).map(|d| &d.kind)
                        else {
                            self.disqualify_all_maps(cur);
                            stepped_ok = false;
                            break;
                        };
                        cur = *elem;
                    }
                    Proj::Subslice { .. } => {
                        self.memo.collect_raw_view_inline_maps(
                            self.types,
                            cur,
                            active_iters,
                            &mut self.audit.disqualified_maps,
                        );
                        stepped_ok = false;
                        break;
                    }
                }
            }
            if stepped_ok {
                self.memo.collect_raw_view_inline_maps(
                    self.types,
                    cur,
                    active_iters,
                    &mut self.audit.disqualified_maps,
                );
            }
        }
        if let Some(ty) = res_ty {
            if let Some(pt) = ptr_pointee_unpeeled(self.types, ty) {
                self.memo.collect_raw_view_inline_maps(
                    self.types,
                    pt,
                    active_iters,
                    &mut self.audit.disqualified_maps,
                );
            } else {
                self.disqualify_all_maps(ty);
            }
        }
    }

    fn disqualify_all_boxes(&mut self, ty: TypeId) {
        self.memo
            .collect_boxes(self.types, ty, &mut self.audit.disqualified_boxes);
    }

    fn disqualify_call_maps(&mut self, args: &[ValueId], res_ty: Option<TypeId>) {
        for &arg in args {
            if let Some(ty) = self.val_ty(arg) {
                self.disqualify_all_maps(ty);
            }
        }
        if let Some(ty) = res_ty {
            self.disqualify_all_maps(ty);
        }
    }

    fn disqualify_host_boundary(&mut self, args: &[ValueId], res_ty: Option<TypeId>) {
        for &arg in args {
            if let Some(ty) = self.val_ty(arg) {
                self.disqualify_all_maps(ty);
                self.disqualify_all_boxes(ty);
            }
        }
        if let Some(ty) = res_ty {
            self.disqualify_all_maps(ty);
            self.disqualify_all_boxes(ty);
        }
    }

    pub(super) fn audit(mut self) {
        self.audit_multi_store_cells();
        let func = self.func;
        for (bi, block) in func.blocks.iter().enumerate() {
            let b_id = RBlockId(bi as u32);
            if !self.reached.contains(&b_id) {
                continue;
            }
            for (op_idx, op) in block.all_ops().enumerate() {
                self.audit_op(b_id, block, op_idx, op);
            }
        }
    }

    /// Disqualifies any direct native collection or active iterator stored into a multi-store
    /// `Cell` (`emit.rs::cell_preserves_identity` triggers on `stores > 1`, where
    /// `overwrite_indirect` would copy baseline struct fields) — EXCEPT when every `CellStore`
    /// lies in mutually-exclusive initialization branches with zero prior reads/borrows/drops
    /// reaching any store, so at most one `CellStore` ever runs while the cell is `undefined`
    /// and `overwrite_indirect` is dynamically unreachable. Enclosing structs/enums containing
    /// a native collection are safely handled via `nested_clone.map` in `value::clone_expr_with`.
    fn audit_multi_store_cells(&mut self) {
        let func = self.func;
        for (ci, cell_def) in func.cells.iter().enumerate() {
            let before = if repr_debug() {
                self.audit.disqualified_maps.clone()
            } else {
                BTreeSet::new()
            };
            let (count, _) = self.cell_store_counts[ci];
            if cell_def.preserve_identity
                || (count > 1
                    && !cell_is_mutually_exclusive_init_only(
                        func,
                        &self.reached,
                        CellId(ci as u32),
                    ))
            {
                if let Some((_, map_ty)) = map::collection_kind_of(self.types, cell_def.ty) {
                    self.audit.disqualified_maps.insert(map_ty);
                }
                self.memo.collect_iter_maps_by_value(
                    self.types,
                    cell_def.ty,
                    self.shared.active_iter_types,
                    &mut self.audit.disqualified_maps,
                );
            }
            log_disqualify(
                "cell",
                self.item_name,
                &before,
                self.audit,
                self.shared.active_maps,
            );
        }
    }

    fn audit_op(
        &mut self,
        b_id: RBlockId,
        block: &'b mires_jir_ssa::repr::RBlock,
        op_idx: usize,
        op: &'b Op,
    ) {
        let before_op = if repr_debug() {
            self.audit.disqualified_maps.clone()
        } else {
            BTreeSet::new()
        };
        let res_ty = op.result.and_then(|v| self.val_ty(v));
        match &op.kind {
            OpKind::Const(tree) => self.audit_const(tree, res_ty),
            OpKind::Copy(src) | OpKind::Deref(src) => {
                self.audit_copy_or_deref(b_id, op_idx, op, *src, res_ty);
            }
            OpKind::Repeat { v, .. } => self.audit_repeat(*v, res_ty),
            OpKind::Aggregate { ty, fields, .. } => self.audit_aggregate(*ty, fields),
            OpKind::Field { base, .. } => self.audit_field(op, *base, res_ty),
            OpKind::SetField { base, .. } => self.audit_set_field(*base),
            OpKind::BorrowView { root, path, .. } | OpKind::Drop { root, path, .. } => {
                if let Some(r_ty) = self.func.root_ty(*root) {
                    check_path_field_into_map(
                        self.types,
                        r_ty,
                        path,
                        self.shared.active_iter_types,
                        &mut self.audit.disqualified_maps,
                    );
                }
            }
            OpKind::StoreThrough { ptr, v } => self.audit_store_through(block, op_idx, *ptr, *v),
            OpKind::RawView {
                root,
                path,
                mutable,
            } => self.audit_raw_view(op, *root, path, *mutable, res_ty),
            OpKind::Cast { v, kind, from, to } => {
                self.audit_cast(op, *v, kind, *from, *to, res_ty);
            }
            OpKind::Intrinsic {
                name,
                args,
                types: targs,
                ..
            } => self.audit_intrinsic(*name, args, targs, res_ty),
            OpKind::Host { payload, args, .. } => self.audit_host(payload, args, res_ty),
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                if self.audit_call(
                    (b_id, op_idx),
                    op,
                    CallParts {
                        callee,
                        args,
                        semantic,
                    },
                    res_ty,
                    &before_op,
                ) {
                    return;
                }
            }
            OpKind::Discriminant(base) | OpKind::SetDiscriminant { base, .. } => {
                self.audit_discriminant_op(*base);
            }
            OpKind::SliceView { ptr, .. } => self.audit_slice_view(*ptr, res_ty),
            OpKind::Binary { op: bin_op, l, .. } => self.audit_binary(*bin_op, *l, res_ty),
            OpKind::SpillRead(_) => {
                // Fail closed: ABI-flattened spill slots observe carrier layout.
                if let Some(ty) = res_ty {
                    self.disqualify_all_maps(ty);
                    self.disqualify_all_boxes(ty);
                }
            }
            OpKind::SpillWrite { v, .. } => {
                // Fail closed: ABI-flattened spill slots observe carrier layout.
                if let Some(ty) = self.val_ty(*v) {
                    self.disqualify_all_maps(ty);
                    self.disqualify_all_boxes(ty);
                }
            }
            OpKind::NativeMap(nm) => self.audit_native_map(b_id, op_idx, op, nm, res_ty),
            OpKind::NativeRc(rc) => {
                if matches!(
                    rc.action,
                    mires_jir_ssa::repr::NativeRcAction::FromSliceCopy { .. }
                        | mires_jir_ssa::repr::NativeRcAction::TryTake { .. }
                ) {
                    if let Some(ty) = res_ty {
                        self.memo.collect_copied_iter_types(
                            self.types,
                            ty,
                            self.shared.active_iter_types,
                            &mut self.audit.copied_iter_types,
                        );
                    }
                }
            }
            OpKind::NativeVec(nv) => {
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::Clone { .. }
                        | mires_jir_ssa::repr::NativeVecAction::FromElem { .. }
                        | mires_jir_ssa::repr::NativeVecAction::SliceToVec { .. }
                        | mires_jir_ssa::repr::NativeVecAction::ExtendFromSlice { .. }
                        | mires_jir_ssa::repr::NativeVecAction::Resize { .. }
                ) {
                    if let Some(ty) = res_ty {
                        self.memo.collect_copied_iter_types(
                            self.types,
                            ty,
                            self.shared.active_iter_types,
                            &mut self.audit.copied_iter_types,
                        );
                    }
                    self.memo.collect_copied_iter_types(
                        self.types,
                        nv.meta.elem_ty,
                        self.shared.active_iter_types,
                        &mut self.audit.copied_iter_types,
                    );
                }
            }
            OpKind::SoaVec(soa) => {
                if matches!(soa.action, mires_jir_ssa::repr::SoaVecAction::Resize { .. }) {
                    if let Some(ty) = res_ty {
                        self.memo.collect_copied_iter_types(
                            self.types,
                            ty,
                            self.shared.active_iter_types,
                            &mut self.audit.copied_iter_types,
                        );
                    }
                    self.memo.collect_copied_iter_types(
                        self.types,
                        soa.meta.elem_ty,
                        self.shared.active_iter_types,
                        &mut self.audit.copied_iter_types,
                    );
                }
            }
            // Pure moves, single-store cells (multi-store cells already checked above),
            // primitive/metadata unary ops, panic assertions, and vtable identity checks
            // never inspect or mutate baseline collection/iterator layouts.
            OpKind::Move(_)
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::Unary {
                op:
                    mires_object::jir::semantic::UnaryOp::Not
                    | mires_object::jir::semantic::UnaryOp::Neg
                    | mires_object::jir::semantic::UnaryOp::PtrMetadata,
                ..
            }
            | OpKind::Assert { .. }
            | OpKind::VtableEq { .. } => {}
        }
        self.log_op_disqualify(op, &before_op);
    }

    fn audit_const(&mut self, tree: &ConstTree, res_ty: Option<TypeId>) {
        // A fieldless enum variant (e.g. `Option::<BTreeMap<K, V>>::None`), zero-field aggregate,
        // or immutable static carrying no runtime collection or iterator values is map-free.
        if let Some(ty) = res_ty {
            if !const_tree_is_map_free(
                tree,
                self.types,
                self.interns,
                ty,
                self.shared.table,
                self.shared.active_iter_types,
                0,
            ) {
                self.disqualify_all_maps(ty);
            }
        }
    }

    /// Returns the defining block of `v` when `v` is defined inside `func` (plain/invoke op or
    /// non-entry block param), or `None` for entry function parameters (never redefined inside `func`).
    fn value_def_block(&self, v: ValueId) -> Option<RBlockId> {
        if self.func.params().contains(&v) {
            return None;
        }
        for (bi, block) in self.func.blocks.iter().enumerate() {
            let b_id = RBlockId(bi as u32);
            if !self.reached.contains(&b_id) {
                continue;
            }
            if bi > 0 && block.params.contains(&v) {
                return Some(b_id);
            }
            if block.all_ops().any(|op| op.result == Some(v)) {
                return Some(b_id);
            }
        }
        None
    }

    /// Returns `true` iff `ty` is a non-union struct or tuple whose distinct fields occupy
    /// disjoint storage slots.
    fn is_non_union_product_ty(&self, ty: TypeId) -> bool {
        if self.types.crosses_transparent_union(ty) {
            return false;
        }
        matches!(
            self.types.get(self.types.peeled(ty)).map(|d| &d.kind),
            Some(
                TypeKind::Tuple(_)
                    | TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    }
            )
        )
    }

    /// Returns `true` iff `ty` contains no references, raw pointers, trait objects, opaques,
    /// closures, or active iterators by value, so a call returning `ty` cannot retain a borrow
    /// of a local iterator across subsequent ops.
    fn return_ty_is_borrow_free(&self, ty: TypeId) -> bool {
        let mut seen = HashSet::new();
        let mut stack = vec![ty];
        seen.insert(ty);
        while let Some(cur) = stack.pop() {
            if lookup_active_iter(self.types, cur, self.shared.active_iter_types).is_some() {
                return false;
            }
            let Some(desc) = self.types.get(cur) else {
                return false;
            };
            match &desc.kind {
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Never => {}
                TypeKind::Tuple(_) | TypeKind::Array { .. } => {
                    for_each_walk_child(desc, TypeWalk::ByValue, |child| {
                        if seen.insert(child) {
                            stack.push(child);
                        }
                    });
                }
                TypeKind::Adt {
                    kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                    ..
                } if desc.boundary() == PinnedBoundary::None => {
                    for_each_walk_child(desc, TypeWalk::ByValue, |child| {
                        if seen.insert(child) {
                            stack.push(child);
                        }
                    });
                }
                TypeKind::Adt { .. }
                | TypeKind::Str
                | TypeKind::Slice(_)
                | TypeKind::Reference { .. }
                | TypeKind::RawPointer { .. }
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Closure { .. }
                | TypeKind::Coroutine(_)
                | TypeKind::CoroutineClosure { .. }
                | TypeKind::Foreign(_)
                | TypeKind::Pattern(_)
                | TypeKind::Opaque => return false,
            }
        }
        true
    }

    /// Returns `true` iff `callee` is a recognized non-cloning native iterator operation whose
    /// borrow of `&Iter`/`&mut Iter` cannot escape or duplicate the iterator cursor.
    fn is_non_cloning_iter_call(&self, callee: &RCallee) -> bool {
        let RCallee::Direct { link_name, .. } = callee else {
            return false;
        };
        let Some(name) = self.interns.str(*link_name) else {
            return false;
        };
        let Some(info) = self.shared.supported_map_items.get(name) else {
            return false;
        };
        matches!(
            info.op,
            CollectionItemOp::HashAux(
                HashAuxOp::IterNext(_) | HashAuxOp::IterSizeHint(_) | HashAuxOp::IterLen(_),
            ) | CollectionItemOp::BTreeOrdered(
                StandardOperation::BTreeMapIterNext
                    | StandardOperation::BTreeMapIterNextBack
                    | StandardOperation::BTreeMapIterSizeHint
                    | StandardOperation::BTreeMapIterLen
                    | StandardOperation::BTreeMapKeysNext
                    | StandardOperation::BTreeMapKeysNextBack
                    | StandardOperation::BTreeMapKeysSizeHint
                    | StandardOperation::BTreeMapKeysLen
                    | StandardOperation::BTreeMapValuesNext
                    | StandardOperation::BTreeMapValuesNextBack
                    | StandardOperation::BTreeMapValuesSizeHint
                    | StandardOperation::BTreeMapValuesLen
                    | StandardOperation::BTreeMapIntoIterNext
                    | StandardOperation::BTreeMapIntoIterNextBack
                    | StandardOperation::BTreeMapIntoIterSizeHint
                    | StandardOperation::BTreeMapIntoIterLen,
            ) | CollectionItemOp::BTreeExt(
                BTreeExtOp::IterNext(_)
                    | BTreeExtOp::IterNextBack(_)
                    | BTreeExtOp::IterSizeHint(_)
                    | BTreeExtOp::IterLen(_),
            )
        )
    }

    /// Returns `true` iff `block.term` uses `v` outside the `RTerm::Invoke { op, .. }` call
    /// payload (whose operand uses are already inspected with exact op-index precision via
    /// `u.op_uses`). Edge arguments in `normal.args` / `unwind.args` and all non-`Invoke`
    /// terminators still return `true` (fail closed).
    fn term_uses_outside_invoke_op(&self, b_id: RBlockId, v: ValueId) -> bool {
        match &self.func.blocks[b_id].term {
            RTerm::Invoke { normal, unwind, .. } => {
                normal.args.contains(&v) || unwind.args.contains(&v)
            }
            RTerm::Goto(_)
            | RTerm::Switch { .. }
            | RTerm::Return(_)
            | RTerm::Throw(_)
            | RTerm::Unreachable => self.func.blocks[b_id].term.uses().contains(&v),
        }
    }

    /// Checks whether a `BorrowView` result `bv_val` is strictly non-escaping and has zero
    /// transitive uses reachable at or after `(b_id, op_idx)` (stopping at `bv_def_bb`).
    fn prior_borrow_dead_before(
        &self,
        bv_val: ValueId,
        b_id: RBlockId,
        op_idx: usize,
        stop_bb: Option<RBlockId>,
    ) -> bool {
        let u = self.uses();
        let mut seen = BTreeSet::new();
        let mut work = VecDeque::new();
        seen.insert(bv_val);
        work.push_back(bv_val);
        let mut use_blocks = BTreeSet::new();

        while let Some(cur) = work.pop_front() {
            if u.term_uses.get(cur.0 as usize).is_some_and(|list| {
                list.iter().any(|&ub| {
                    self.reached.contains(&ub) && self.term_uses_outside_invoke_op(ub, cur)
                })
            }) {
                return false;
            }
            for &(ub, oi, use_op) in u.op_uses.get(cur.0 as usize).into_iter().flatten() {
                if !self.reached.contains(&ub) {
                    continue;
                }
                if matches!(
                    use_op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    continue;
                }
                if ub == b_id && oi >= op_idx {
                    return false;
                }
                if ub != b_id {
                    use_blocks.insert(ub);
                }
                match &use_op.kind {
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        ..
                    } => {
                        let Some(res) = use_op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push_back(res);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(rv),
                        path,
                        ..
                    } if *rv == cur && path.first() == Some(&Proj::Deref) => {
                        let Some(res) = use_op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push_back(res);
                        }
                    }
                    OpKind::Call {
                        callee, semantic, ..
                    } => {
                        if semantic.is_host() {
                            return false;
                        }
                        let ok = self.is_non_cloning_iter_call(callee)
                            || use_op.result.is_none_or(|r| {
                                self.val_ty(r)
                                    .is_some_and(|rt| self.return_ty_is_borrow_free(rt))
                            });
                        if !ok {
                            return false;
                        }
                    }
                    OpKind::Discriminant(_) => {}
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => return false,
                }
            }
        }

        if use_blocks.is_empty() {
            return true;
        }
        !self.cfg_reaches_stopping_at(b_id, &use_blocks, stop_bb)
    }

    /// Returns `true` iff any block in `targets` is reachable from `start` along a non-empty path
    /// of reachable blocks without expanding past `stop_bb` (redefinition barrier).
    fn cfg_reaches_stopping_at(
        &self,
        start: RBlockId,
        targets: &BTreeSet<RBlockId>,
        stop_bb: Option<RBlockId>,
    ) -> bool {
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        for succ in self.func.blocks[start].term.successors() {
            if self.reached.contains(&succ) && visited.insert(succ) {
                queue.push_back(succ);
            }
        }
        while let Some(cur) = queue.pop_front() {
            if stop_bb == Some(cur) {
                continue;
            }
            if targets.contains(&cur) {
                return true;
            }
            for succ in self.func.blocks[cur].term.successors() {
                if self.reached.contains(&succ) && visited.insert(succ) {
                    queue.push_back(succ);
                }
            }
        }
        false
    }

    /// Proves that `val` (or its projected field `proj_field` on a non-union struct/tuple) has no
    /// overlapping real use or live borrow reachable after `(b_id, op_idx)` before `val` is
    /// redefined, and that `(b_id, op_idx)` cannot re-execute for the same dynamic `val`.
    fn value_dead_after_transfer(
        &self,
        val: ValueId,
        b_id: RBlockId,
        op_idx: usize,
        ignore_op: Option<(RBlockId, usize)>,
        proj_field: Option<u32>,
    ) -> bool {
        let u = self.uses();
        let def_bb = self.value_def_block(val);
        let disjoint_ok = proj_field.is_some()
            && self
                .val_ty(val)
                .is_some_and(|ty| self.is_non_union_product_ty(ty));
        let mut hazard_blocks = BTreeSet::new();
        if def_bb != Some(b_id) {
            // If `val` was defined before `b_id` (or is a function parameter), looping back to
            // `b_id` without passing `def_bb` would copy/deref the same `val` twice.
            hazard_blocks.insert(b_id);
        }

        for &ub in u.term_uses.get(val.0 as usize).into_iter().flatten() {
            if !self.reached.contains(&ub) || !self.term_uses_outside_invoke_op(ub, val) {
                continue;
            }
            if ub == b_id {
                return false;
            }
            hazard_blocks.insert(ub);
        }
        for &(ub, oi, use_op) in u.op_uses.get(val.0 as usize).into_iter().flatten() {
            if !self.reached.contains(&ub) {
                continue;
            }
            if matches!(
                use_op.kind,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
            ) {
                continue;
            }
            if (ub == b_id && oi == op_idx) || ignore_op == Some((ub, oi)) {
                continue;
            }
            if let Some(f0) = proj_field.filter(|_| disjoint_ok) {
                let is_disjoint_field_use = matches!(
                    &use_op.kind,
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } if *base == val && *field != f0
                ) || matches!(
                    &use_op.kind,
                    OpKind::BorrowView {
                        root: Root::Value(rv),
                        path,
                        ..
                    } if *rv == val
                        && matches!(path.first(), Some(Proj::Field { field, .. }) if *field != f0)
                );
                if is_disjoint_field_use {
                    continue;
                }
            }
            if matches!(use_op.kind, OpKind::RawView { .. }) {
                return false;
            }
            if matches!(
                &use_op.kind,
                OpKind::BorrowView {
                    root: Root::Value(rv),
                    ..
                } if *rv == val
            ) {
                if ub == b_id && oi > op_idx {
                    return false;
                }
                let Some(bv_res) = use_op.result else {
                    return false;
                };
                if !self.prior_borrow_dead_before(bv_res, b_id, op_idx, def_bb) {
                    return false;
                }
                if ub != b_id {
                    hazard_blocks.insert(ub);
                }
            } else {
                if ub == b_id && oi > op_idx {
                    return false;
                }
                if ub != b_id {
                    hazard_blocks.insert(ub);
                }
            }
        }

        if hazard_blocks.is_empty() {
            return true;
        }
        !self.cfg_reaches_stopping_at(b_id, &hazard_blocks, def_bb)
    }

    /// Proves that `OpKind::Deref(bv_val)` out of `Cell(c)` (with optional pure `[Field|Downcast]`
    /// path) is a unique move: no `RawView` touches `c`, no prior `BorrowView(Cell(c))` escapes or
    /// remains live at/after `(b_id, op_idx)`, and no reachable path from after `(b_id, op_idx)`
    /// reads/borrows/drops `c` (or re-executes `(b_id, op_idx)`) before overwriting `c` via
    /// `CellStore(c, ..)` or `CellAlloc(c)`.
    fn cell_deref_is_unique_move(
        &self,
        c: CellId,
        bv_val: ValueId,
        b_id: RBlockId,
        op_idx: usize,
        proj_field: Option<u32>,
    ) -> bool {
        let cell_ty = self.func.cells.get(c).map(|cd| cd.ty);
        let disjoint_ok =
            proj_field.is_some() && cell_ty.is_some_and(|ty| self.is_non_union_product_ty(ty));
        let mut cell_hazards: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
        let mut cell_kills: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
        // Looping back to `(b_id, op_idx)` without overwriting `c` would re-deref the same cursor.
        cell_hazards.entry(b_id).or_default().push(op_idx);

        for (bi, block) in self.func.blocks.iter().enumerate() {
            let cur_b = RBlockId(bi as u32);
            if !self.reached.contains(&cur_b) {
                continue;
            }
            for (oi, bop) in block.all_ops().enumerate() {
                match &bop.kind {
                    OpKind::RawView {
                        root: Root::Cell(rc),
                        ..
                    } if *rc == c => return false,
                    OpKind::CellStore { cell, .. } | OpKind::CellAlloc(cell) if *cell == c => {
                        cell_kills.entry(cur_b).or_default().push(oi);
                    }
                    OpKind::CellLoad(lc) if *lc == c => {
                        cell_hazards.entry(cur_b).or_default().push(oi);
                    }
                    OpKind::Drop {
                        root: Root::Cell(dc),
                        glue,
                        ..
                    } if *dc == c && *glue != DropGlue::None => {
                        cell_hazards.entry(cur_b).or_default().push(oi);
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(bc),
                        path,
                        ..
                    } if *bc == c => {
                        if bop.result == Some(bv_val) {
                            continue;
                        }
                        if let Some(f0) = proj_field.filter(|_| disjoint_ok) {
                            if matches!(path.first(), Some(Proj::Field { field, .. }) if *field != f0)
                            {
                                continue;
                            }
                        }
                        let Some(other_bv) = bop.result else {
                            return false;
                        };
                        if !self.prior_borrow_dead_before(other_bv, b_id, op_idx, Some(cur_b)) {
                            return false;
                        }
                        cell_hazards.entry(cur_b).or_default().push(oi);
                    }
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => {}
                }
            }
        }

        // 1. Scan remainder of `b_id` after `op_idx`: if a kill arrives before any hazard, done.
        let mut killed_in_b_id = false;
        let first_hazard_after = cell_hazards
            .get(&b_id)
            .and_then(|list| list.iter().copied().filter(|&oi| oi > op_idx).min());
        let first_kill_after = cell_kills
            .get(&b_id)
            .and_then(|list| list.iter().copied().filter(|&oi| oi > op_idx).min());
        match (first_hazard_after, first_kill_after) {
            (Some(h), Some(k)) if h < k => return false,
            (Some(_), None) => return false,
            (_, Some(_)) => killed_in_b_id = true,
            (None, None) => {}
        }
        if killed_in_b_id {
            return true;
        }

        // 2. Kill-aware forward BFS over reachable successors of `b_id`.
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        for succ in self.func.blocks[b_id].term.successors() {
            if self.reached.contains(&succ) && visited.insert(succ) {
                queue.push_back(succ);
            }
        }
        while let Some(cur) = queue.pop_front() {
            let first_h = cell_hazards
                .get(&cur)
                .and_then(|list| list.iter().copied().min());
            let first_k = cell_kills
                .get(&cur)
                .and_then(|list| list.iter().copied().min());
            match (first_h, first_k) {
                (Some(h), Some(k)) if h < k => return false,
                (Some(_), None) => return false,
                (_, Some(_)) => {
                    // `c` is overwritten before any read/borrow in `cur`: path is safe.
                    continue;
                }
                (None, None) => {}
            }
            for succ in self.func.blocks[cur].term.successors() {
                if self.reached.contains(&succ) && visited.insert(succ) {
                    queue.push_back(succ);
                }
            }
        }
        true
    }

    fn audit_copy_or_deref(
        &mut self,
        b_id: RBlockId,
        op_idx: usize,
        op: &Op,
        src: ValueId,
        res_ty: Option<TypeId>,
    ) {
        if self.shared.active_iter_types.is_empty() {
            return;
        }
        let is_copy = matches!(op.kind, OpKind::Copy(_));
        let src_has_iter = is_copy
            && self.val_ty(src).is_some_and(|ty| {
                self.memo
                    .contains_iter_map(self.types, ty, self.shared.active_iter_types)
            });
        let res_has_iter = res_ty.is_some_and(|ty| {
            self.memo
                .contains_iter_map(self.types, ty, self.shared.active_iter_types)
        });
        if !src_has_iter && !res_has_iter {
            return;
        }

        // `value::clone_struct_inline` clones committed native iterators via `shallow_clone`
        // (`Object.assign({}, v)`). Move-equivalent `OpKind::Copy` (where `src` and any prior
        // non-escaping borrows are dead after `(b_id, op_idx)` before redefinition) and
        // unique-move `OpKind::Deref` out of a non-aliased cell/value are safe for live
        // `{ it, n }` iterators; genuine multi-use copies, loop-carried copies, or aliased
        // derefs force snapshot `{ a, i }` iterators for that specific iterator type.
        self.ensure_uses();
        let count_reachable_real_uses = |u: &FuncUses<'_>, v: ValueId| -> usize {
            let op_count = u.op_uses.get(v.0 as usize).map_or(0, |list| {
                list.iter()
                    .filter(|(ub, _, use_op)| {
                        self.reached.contains(ub)
                            && !matches!(
                                use_op.kind,
                                OpKind::Drop {
                                    glue: DropGlue::None,
                                    ..
                                }
                            )
                    })
                    .count()
            });
            let term_count = u.term_uses.get(v.0 as usize).map_or(0, |list| {
                list.iter().filter(|ub| self.reached.contains(ub)).count()
            });
            op_count + term_count
        };

        let needs_snapshot = if matches!(op.kind, OpKind::Deref(_)) {
            let u = self.uses();
            let mut root_src = src;
            for _ in 0..8 {
                if count_reachable_real_uses(u, root_src) > 1 {
                    break;
                }
                match self.def_map.get(root_src.0 as usize).copied().flatten() {
                    Some(
                        OpKind::Copy(inner)
                        | OpKind::Move(inner)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: inner,
                            ..
                        },
                    ) => root_src = *inner,
                    Some(OpKind::BorrowView {
                        root: Root::Value(inner),
                        path,
                        ..
                    }) if path.as_slice() == [Proj::Deref] => root_src = *inner,
                    _ => break,
                }
            }
            let unique_move_deref = if count_reachable_real_uses(u, root_src) > 1 {
                false
            } else {
                match self.def_map.get(root_src.0 as usize).copied().flatten() {
                    Some(OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        ..
                    }) if path
                        .iter()
                        .all(|p| matches!(p, Proj::Field { .. } | Proj::Downcast { .. })) =>
                    {
                        let bv_loc = self.func.blocks.iter().enumerate().find_map(|(bi, blk)| {
                            let bb = RBlockId(bi as u32);
                            blk.all_ops().enumerate().find_map(|(oi, o)| {
                                (o.result == Some(root_src)).then_some((bb, oi))
                            })
                        });
                        let proj_field = match path.first() {
                            Some(Proj::Field { field, .. }) => Some(*field),
                            _ => None,
                        };
                        self.value_dead_after_transfer(*v, b_id, op_idx, bv_loc, proj_field)
                    }
                    Some(OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        ..
                    }) if path
                        .iter()
                        .all(|p| matches!(p, Proj::Field { .. } | Proj::Downcast { .. })) =>
                    {
                        let proj_field = match path.first() {
                            Some(Proj::Field { field, .. }) => Some(*field),
                            _ => None,
                        };
                        self.cell_deref_is_unique_move(*c, root_src, b_id, op_idx, proj_field)
                    }
                    _ => false,
                }
            };
            !unique_move_deref
        } else {
            !self.value_dead_after_transfer(src, b_id, op_idx, None, None)
        };
        if needs_snapshot {
            if src_has_iter {
                if let Some(ty) = self.val_ty(src) {
                    self.memo.collect_copied_iter_types(
                        self.types,
                        ty,
                        self.shared.active_iter_types,
                        &mut self.audit.copied_iter_types,
                    );
                }
            }
            if res_has_iter {
                if let Some(ty) = res_ty {
                    self.memo.collect_copied_iter_types(
                        self.types,
                        ty,
                        self.shared.active_iter_types,
                        &mut self.audit.copied_iter_types,
                    );
                }
            }
        }
    }

    fn audit_repeat(&mut self, v: ValueId, res_ty: Option<TypeId>) {
        if let Some(ty) = self.val_ty(v) {
            self.memo.collect_iter_maps_by_value(
                self.types,
                ty,
                self.shared.active_iter_types,
                &mut self.audit.disqualified_maps,
            );
        }
        if let Some(ty) = res_ty {
            self.memo.collect_iter_maps_by_value(
                self.types,
                ty,
                self.shared.active_iter_types,
                &mut self.audit.disqualified_maps,
            );
        }
    }

    fn audit_aggregate(&mut self, ty: TypeId, fields: &[ValueId]) {
        // Directly constructing a collection or iterator struct literal (not enclosing it and not
        // wrapping an already-constructed value in a transparent newtype such as
        // `Copied { it: keys }` or `ManuallyDrop::new(map)`). Check exact unpeeled
        // `active_iter_types` BEFORE transparent-wrap skipping so constructing a transparent
        // iterator struct (e.g. `Keys { inner: iter }`) still disqualifies its owning maps.
        if let Some(owners) = self.shared.active_iter_types.get(&ty) {
            self.audit.disqualified_maps.extend(owners.iter().copied());
        }
        let peeled_agg = self.types.peeled(ty);
        let is_transparent_wrap = ty != peeled_agg
            && !(map::collection_kind_of(self.types, ty).is_some()
                && fields.iter().all(|&f| {
                    self.val_ty(f)
                        .is_none_or(|ft| map::collection_kind_of(self.types, ft).is_none())
                }))
            && fields.iter().any(|&f| {
                self.val_ty(f)
                    .is_some_and(|ft| self.types.peeled(ft) == peeled_agg)
            });
        if !is_transparent_wrap {
            if let Some((kind, map_ty)) = map::collection_kind_of(self.types, ty) {
                let safe_inlined_host_new = kind == NativeCollectionKind::HostHashMap
                    && fields.iter().all(|&f| {
                        let f_ty = self.val_ty(f);
                        if f_ty.is_some_and(|t| self.types.is_zst(t)) {
                            return true;
                        }
                        let Some(OpKind::Call {
                            callee, semantic, ..
                        }) = self.def_map.get(f.0 as usize).copied().flatten()
                        else {
                            return false;
                        };
                        if let Some(payload) = semantic.host_payload() {
                            matches!(
                                payload,
                                HostPayload::Map { marker }
                                    if self.interns.str(*marker) == Some("new")
                            )
                        } else {
                            matches!(
                                callee,
                                RCallee::Direct { link_name, .. }
                                    if self.interns.str(*link_name) == Some("mires.map.new")
                            )
                        }
                    });
                if safe_inlined_host_new {
                    self.audit.maps_with_inlined_raw_map.insert(map_ty);
                } else {
                    self.audit.disqualified_maps.insert(map_ty);
                }
            }
            if let Some((_, owners)) =
                lookup_active_iter(self.types, ty, self.shared.active_iter_types)
            {
                self.audit.disqualified_maps.extend(owners.iter().copied());
            }
        }
    }

    fn audit_field(&mut self, op: &Op, base: ValueId, res_ty: Option<TypeId>) {
        let Some(ty) = self.val_ty(base) else {
            return;
        };
        let unpeeled_base = unpeeled_pointee_or_self(self.types, ty);
        // Reading a field directly out of a transparent active iterator/entry (e.g. `keys.inner`)
        // must still disqualify even though the inner field is transparent.
        if let Some(owners) = self.shared.active_iter_types.get(&unpeeled_base) {
            self.audit.disqualified_maps.extend(owners.iter().copied());
        }
        let is_transparent_unwrap = res_ty.is_some_and(|r| {
            is_transparent_unwrap_step(self.types, unpeeled_base, r)
                || (self.types.is_zst(r)
                    && !matches!(
                        map::deref_collection_kind(self.types, ty),
                        Some((
                            NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet,
                            _
                        ))
                    ))
        });
        if !is_transparent_unwrap {
            if let Some((kind, map_ty)) = map::deref_collection_kind(self.types, ty) {
                let safe_host_raw_read = kind == NativeCollectionKind::HostHashMap
                    && op.result.is_some_and(|res| {
                        self.ensure_uses();
                        raw_map_field_only_feeds_len_or_has(
                            self.func,
                            self.interns,
                            self.uses(),
                            res,
                        )
                    });
                if safe_host_raw_read {
                    self.audit.maps_with_inlined_raw_map.insert(map_ty);
                } else {
                    self.audit.disqualified_maps.insert(map_ty);
                }
            }
            if let Some(owners) = deref_iter_maps(self.types, ty, self.shared.active_iter_types) {
                self.audit.disqualified_maps.extend(owners.iter().copied());
            }
        }
    }

    fn audit_set_field(&mut self, base: ValueId) {
        if let Some(ty) = self.val_ty(base) {
            if let Some((_, map_ty)) = map::deref_collection_kind(self.types, ty) {
                self.audit.disqualified_maps.insert(map_ty);
            }
            if let Some(owners) = deref_iter_maps(self.types, ty, self.shared.active_iter_types) {
                self.audit.disqualified_maps.extend(owners.iter().copied());
            }
        }
    }

    fn audit_store_through(
        &mut self,
        block: &mires_jir_ssa::repr::RBlock,
        op_idx: usize,
        ptr: ValueId,
        v: ValueId,
    ) {
        // `ptr::try_inline_overwrite` / `__rt.overwrite` cannot overwrite a JS `Map` or `Set`
        // directly, and writing through `&mut Iter` would overwrite baseline fields. Storing a
        // non-transparent ADT/enum/struct containing a `NativeIter` (e.g. `Option<NativeIter>` in
        // `core::iter::Chain::and_then_or_clear` writing `*opt = None`) replaces the outer wrapper
        // or niche slot without touching the inner iterator's fields, so only direct `Map`/`Set`,
        // bare/transparent `NativeIter`, and union (`MaybeUninit`) wrappers require an inlined
        // non-transparent member store.
        let Some(v_ty) = self.val_ty(v) else {
            return;
        };
        let is_direct_map = map::collection_kind_of(self.types, v_ty).is_some();
        let is_direct_iter =
            lookup_active_iter(self.types, v_ty, self.shared.active_iter_types).is_some();
        let is_union_carrying_map_or_iter =
            (self.types.get(v_ty).is_some_and(|d| {
                d.js.crosses_transparent_union
                    || matches!(
                        d.kind,
                        TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        }
                    )
            }) || self.types.get(self.types.peeled(v_ty)).is_some_and(|d| {
                matches!(
                    d.kind,
                    TypeKind::Adt {
                        kind: AdtKind::Union { .. },
                        ..
                    }
                )
            })) && (self
                .memo
                .contains_iter_map(self.types, v_ty, self.shared.active_iter_types)
                || {
                    let mut tmp = BTreeSet::new();
                    self.memo.collect_collections(self.types, v_ty, &mut tmp);
                    !tmp.is_empty()
                });
        let is_direct_map_or_iter_store =
            is_direct_map || is_direct_iter || is_union_carrying_map_or_iter;
        let is_member_store = if !is_direct_map_or_iter_store {
            true
        } else {
            self.ensure_uses();
            is_inlined_non_transparent_member_store(
                self.func,
                self.types,
                block,
                op_idx,
                ptr,
                self.uses(),
            )
        };
        if !is_member_store {
            if let Some((_, map_ty)) = map::collection_kind_of(self.types, v_ty) {
                self.audit.disqualified_maps.insert(map_ty);
            }
            if let Some((_, owners)) =
                lookup_active_iter(self.types, v_ty, self.shared.active_iter_types)
            {
                self.audit.disqualified_maps.extend(owners.iter().copied());
            }
            if is_union_carrying_map_or_iter {
                self.memo
                    .collect_collections(self.types, v_ty, &mut self.audit.disqualified_maps);
                self.memo.collect_iter_maps_by_value(
                    self.types,
                    v_ty,
                    self.shared.active_iter_types,
                    &mut self.audit.disqualified_maps,
                );
            }
        }
    }

    fn formatter_is_audited_fn(&self, expected_pointee: Option<TypeId>, mut cur: ValueId) -> bool {
        let (Some(expected_core_crate), Some(expected_pointee)) =
            (self.shared.core_crate_id, expected_pointee)
        else {
            return false;
        };
        for _ in 0..16 {
            if let Some(ty) = self.func.values.get(cur).map(|d| self.types.peeled(d.ty)) {
                if let Some(TypeKind::FnDef {
                    instance: Some(fn_ref),
                    ..
                }) = self.types.get(ty).map(|d| &d.kind)
                {
                    let Some(link_name) = self.interns.str(fn_ref.link_name) else {
                        return false;
                    };
                    if !(self.shared.is_audited_fn)(link_name) {
                        return false;
                    }
                    let Some(fmt_item) = self.shared.table.get(link_name) else {
                        return false;
                    };
                    let (Some(sig), Some(fmt_interns)) =
                        (fmt_item.jir.fn_signature(), fmt_item.jir.interns())
                    else {
                        return false;
                    };
                    if sig.arguments.len() != 2 {
                        return false;
                    }
                    let fmt_types = &fmt_interns.types;
                    let arg0_matches = matches!(
                        fmt_types.get(fmt_types.peeled(sig.arguments[0])).map(|d| &d.kind),
                        Some(TypeKind::Reference {
                            pointee,
                            mutable: false,
                        }) if fmt_types.peeled(*pointee) == expected_pointee
                    );
                    let arg1_is_core_formatter = matches!(
                        fmt_types.get(fmt_types.peeled(sig.arguments[1])).map(|d| &d.kind),
                        Some(TypeKind::Reference {
                            pointee,
                            mutable: true,
                        }) if matches!(
                            fmt_types.get(fmt_types.peeled(*pointee)).map(|d| &d.kind),
                            Some(TypeKind::Adt { def, .. }) if def.crate_id == expected_core_crate
                        )
                    );
                    return arg0_matches && arg1_is_core_formatter;
                }
            }
            match self.def_map.get(cur.0 as usize).copied().flatten() {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => cur = *src,
                Some(OpKind::Cast {
                    kind: CastKind::PointerCoercion | CastKind::Transmute | CastKind::Subtype,
                    v: src,
                    ..
                }) => cur = *src,
                _ => return false,
            }
        }
        false
    }

    /// True when `root_val` (a raw pointer derived from `&T` for indirect `T`) ONLY flows into
    /// `core::fmt::rt::ArgumentType::Placeholder { value, formatter }` paired with an audited
    /// concrete formatter `FnDef` (e.g. `format!("{val:?}")`), never escaping or being dereferenced.
    fn raw_ptr_only_feeds_fmt_placeholder(
        &mut self,
        expected_pointee: Option<TypeId>,
        root_val: ValueId,
    ) -> bool {
        self.ensure_uses();
        let types = self.types;
        self.uses()
            .walk_value_uses(self.func, root_val, true, |v, op| match &op.kind {
                OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Subtype
                        | CastKind::Transmute,
                    v: src,
                    ..
                } if *src == v
                    && op
                        .result
                        .and_then(|r| self.val_ty(r))
                        .is_some_and(|t| is_raw_ptr_or_non_null(types, t)) =>
                {
                    UseStep::FollowResult
                }
                OpKind::Field { base, .. }
                    if *base == v
                        && self
                            .val_ty(*base)
                            .is_some_and(|t| is_raw_ptr_or_non_null(types, t)) =>
                {
                    UseStep::FollowResult
                }
                OpKind::Aggregate { ty, .. } if is_raw_ptr_or_non_null(types, *ty) => {
                    UseStep::FollowResult
                }
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    fields,
                    ..
                } if is_fmt_argument_type(types, self.interns, *ty, self.shared.core_crate_id)
                    && fields.len() == 3
                    && fields[0] == v
                    && fields[1] != v
                    && fields[2] != v
                    && self.formatter_is_audited_fn(expected_pointee, fields[1]) =>
                {
                    UseStep::Matched
                }
                OpKind::Cast { .. }
                | OpKind::Field { .. }
                | OpKind::Aggregate { .. }
                | OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Repeat { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => UseStep::Escape,
            })
    }

    fn audit_raw_view(
        &mut self,
        op: &Op,
        root: Root,
        path: &[Proj],
        mutable: bool,
        res_ty: Option<TypeId>,
    ) {
        let active_iters = self.shared.active_iter_types;
        let root_ty = self.func.root_ty(root);
        let is_slice_ptr_raw_view = res_ty
            .is_some_and(|ty| is_slice_or_elem_non_map_ptr(self.types, ty, active_iters))
            && root_ty
                .is_some_and(|r_ty| is_slice_or_elem_non_map_ptr(self.types, r_ty, active_iters));
        let is_fmt_placeholder_raw_view = !mutable
            && res_ty.is_some_and(|ty| is_non_iter_ptr(self.types, ty, active_iters))
            && op.result.is_some_and(|res| {
                let pointee = res_ty.and_then(|t| ptr_or_non_null_pointee(self.types, t));
                self.raw_ptr_only_feeds_fmt_placeholder(pointee, res)
            });
        let is_typed_swap_raw_view = res_ty
            .is_some_and(|ty| is_non_map_elem_ptr(self.types, ty, active_iters))
            && op.result.is_some_and(|res| {
                self.ensure_uses();
                raw_ptr_only_feeds_safe_typed_swap(
                    self.func,
                    self.types,
                    self.interns,
                    self.uses(),
                    res,
                    active_iters,
                )
            });
        let is_identity_same_pointee_raw_view = path == [Proj::Deref]
            && root_ty.zip(res_ty).is_some_and(|(r_ty, d_ty)| {
                is_same_pointee_allowed_ptr_cast(
                    self.types,
                    r_ty,
                    d_ty,
                    self.item_role,
                    active_iters,
                )
            })
            && op.result.is_some_and(|res| {
                self.ensure_uses();
                raw_view_only_feeds_same_pointee_cast(
                    self.func,
                    self.types,
                    self.uses(),
                    &self.def_map,
                    self.item_role,
                    active_iters,
                    res,
                )
            });
        let is_map_free_sibling_field_raw_view = root_ty.zip(res_ty).is_some_and(|(r_ty, d_ty)| {
            is_map_free_field_raw_view(self.types, r_ty, path, d_ty, active_iters)
        });
        let is_safe_reborrow_raw_view = root_ty.zip(op.result).is_some_and(|(r_ty, res)| {
            self.ensure_uses();
            raw_view_only_feeds_safe_reborrow(
                self.func,
                self.types,
                self.interns,
                r_ty,
                path,
                self.uses(),
                self.shared.pure_ptr_helpers,
                res,
                active_iters,
            )
        });
        let is_safe_typed_value_raw_view = root_ty.zip(op.result).is_some_and(|(r_ty, res)| {
            self.ensure_uses();
            raw_view_only_feeds_safe_typed_value_ops(
                &TypedValuePtrCx {
                    table: self.shared.table,
                    supported_map_items: self.shared.supported_map_items,
                    pure_ptr_helpers: self.shared.pure_ptr_helpers,
                    active_iter_types: active_iters,
                    is_audited_fn: self.shared.is_audited_fn,
                    lookup_func: self.shared.lookup_func,
                },
                self.func,
                self.types,
                self.interns,
                r_ty,
                path,
                self.uses(),
                res,
            )
        });
        let is_safe_transparent_raw_view_helper =
            self.shared.safe_raw_view_helpers.contains(self.item_name)
                && root_ty.zip(res_ty).is_some_and(|(r_ty, d_ty)| {
                    is_transparent_raw_view_path(self.types, r_ty, path, d_ty)
                        && ptr_pointee_unpeeled(self.types, d_ty).is_some_and(|pt| {
                            lookup_active_iter(self.types, pt, active_iters).is_none()
                        })
                });
        let is_ptr_identity_only_raw_view = !mutable
            && root_ty.is_some_and(|r_ty| {
                raw_view_path_avoids_direct_map_or_iter(self.types, r_ty, path, active_iters)
            })
            && res_ty.is_some_and(|d_ty| {
                ptr_pointee_unpeeled(self.types, d_ty)
                    .is_some_and(|pt| !is_direct_map_or_iter(self.types, pt, active_iters))
            })
            && op.result.is_some_and(|res| {
                self.ensure_uses();
                let mut visited_fns = BTreeSet::new();
                raw_ptr_only_feeds_ptr_identity_ops(
                    &TypedValuePtrCx {
                        table: self.shared.table,
                        supported_map_items: self.shared.supported_map_items,
                        pure_ptr_helpers: self.shared.pure_ptr_helpers,
                        active_iter_types: active_iters,
                        is_audited_fn: self.shared.is_audited_fn,
                        lookup_func: self.shared.lookup_func,
                    },
                    self.func,
                    self.types,
                    self.interns,
                    self.uses(),
                    res,
                    3,
                    &mut visited_fns,
                )
            });
        if !is_slice_ptr_raw_view
            && !is_fmt_placeholder_raw_view
            && !is_typed_swap_raw_view
            && !is_identity_same_pointee_raw_view
            && !is_map_free_sibling_field_raw_view
            && !is_safe_reborrow_raw_view
            && !is_safe_typed_value_raw_view
            && !is_safe_transparent_raw_view_helper
            && !is_ptr_identity_only_raw_view
        {
            self.disqualify_raw_view_maps(root_ty, path, res_ty);
        }
        if !self.item_role.box_internal {
            if let Some(r_ty) = root_ty {
                self.disqualify_all_boxes(r_ty);
            }
            if let Some(ty) = res_ty {
                self.disqualify_all_boxes(ty);
            }
        }
    }

    fn audit_cast(
        &mut self,
        op: &Op,
        v: ValueId,
        kind: &CastKind,
        from: TypeId,
        to: TypeId,
        res_ty: Option<TypeId>,
    ) {
        let active_iters = self.shared.active_iter_types;
        let src_ty = self.val_ty(v);
        let is_same_elem_ptr_cast = matches!(
            kind,
            CastKind::PtrToPtr
                | CastKind::PointerCoercion
                | CastKind::Subtype
                | CastKind::Transmute
        ) && src_ty.zip(res_ty).is_some_and(|(s, d)| {
            is_same_pointee_allowed_ptr_cast(self.types, s, d, self.item_role, active_iters)
        });
        let is_dyn_coercion = matches!(kind, CastKind::PointerCoercion)
            && src_ty.zip(res_ty).is_some_and(|(s, d)| {
                is_audited_dyn_coercion(self.types, s, d, self.shared.audited_vtables)
            });
        let is_fmt_placeholder_cast = matches!(
            kind,
            CastKind::PtrToPtr
                | CastKind::PointerCoercion
                | CastKind::Subtype
                | CastKind::Transmute
        ) && src_ty
            .is_some_and(|s| is_non_iter_ptr(self.types, s, active_iters))
            && res_ty.is_some_and(|d| is_raw_ptr_or_non_null(self.types, d))
            && op.result.is_some_and(|res| {
                let pointee = src_ty.and_then(|s| ptr_or_non_null_pointee(self.types, s));
                self.raw_ptr_only_feeds_fmt_placeholder(pointee, res)
            });
        let is_alloc_raw_vec_cast = self.item_role.alloc_backing_storage
            && matches!(
                kind,
                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype
            )
            && src_ty.zip(res_ty).is_some_and(|(s, d)| {
                is_alloc_u8_container_ptr_cast(self.types, s, d, active_iters)
            });
        let is_null_check_cast = matches!(
            kind,
            CastKind::Transmute | CastKind::PointerExposeProvenance
        ) && ptr_pointee_unpeeled(self.types, from).is_some()
            && matches!(
                self.types.get(self.types.peeled(to)).map(|d| &d.kind),
                Some(TypeKind::Integer { .. })
            )
            && op.result.is_some()
            && {
                self.ensure_uses();
                is_null_check_ptr_cast(
                    self.func,
                    self.types,
                    self.uses(),
                    &self.def_map,
                    op,
                    active_iters,
                )
            };
        let is_zst_sentinel_cast = matches!(kind, CastKind::PtrToPtr)
            && op.result.is_some()
            && ptr_pointee_unpeeled(self.types, to).is_some_and(|pt| {
                self.types.is_zst(pt) || self.types.byte_element(self.types.peeled(pt))
            })
            && {
                self.ensure_uses();
                is_zst_ptr_sentinel_cast(
                    SentinelPtrCx {
                        func: self.func,
                        types: self.types,
                        interns: self.interns,
                        uses: self.uses(),
                        def_map: &self.def_map,
                        pure_ptr_helpers: self.shared.pure_ptr_helpers,
                        active_iter_types: active_iters,
                    },
                    op,
                )
            };
        let is_typed_dealloc_raw_cast = matches!(kind, CastKind::PtrToPtr | CastKind::Transmute)
            && op.result.is_some()
            && ptr_pointee_unpeeled(self.types, to)
                .is_some_and(|pt| self.types.byte_element(self.types.peeled(pt)))
            && {
                self.ensure_uses();
                is_typed_dealloc_raw_ptr_cast(
                    DeallocPtrCx {
                        table: self.shared.table,
                        func: self.func,
                        types: self.types,
                        interns: self.interns,
                        uses: self.uses(),
                        pure_ptr_helpers: self.shared.pure_ptr_helpers,
                    },
                    op,
                    active_iters,
                )
            };
        let is_safe_pure_cast_helper =
            matches!(
                kind,
                CastKind::PtrToPtr
                    | CastKind::Transmute
                    | CastKind::PointerCoercion
                    | CastKind::Subtype
                    | CastKind::PointerExposeProvenance
            ) && self.shared.safe_pure_cast_helpers.contains(self.item_name)
                && src_ty.is_some_and(|s| is_non_iter_ptr(self.types, s, active_iters));
        let is_safe_reborrow_ptr_cast = matches!(
            kind,
            CastKind::PtrToPtr
                | CastKind::Transmute
                | CastKind::PointerCoercion
                | CastKind::Subtype
        ) && src_ty
            .zip(res_ty)
            .is_some_and(|(s, d)| is_same_peeled_non_iter_ptr_cast(self.types, s, d, active_iters))
            && op.result.is_some_and(|res| {
                self.ensure_uses();
                raw_ptr_only_feeds_safe_reborrow_or_drop(
                    self.func,
                    self.types,
                    self.interns,
                    self.uses(),
                    self.shared.pure_ptr_helpers,
                    res,
                    true,
                    active_iters,
                )
            });
        let is_harmless_maybe_uninit_transmute_cast = matches!(kind, CastKind::Transmute)
            && src_ty.zip(res_ty).is_some_and(|(s, d)| {
                is_harmless_maybe_uninit_transmute(self.types, s, d, active_iters)
            });
        let is_const_ptr_addr_cast = matches!(kind, CastKind::PointerExposeProvenance)
            && matches!(
                self.types.get(self.types.peeled(from)).map(|d| &d.kind),
                Some(TypeKind::RawPointer {
                    pointee,
                    mutable: false,
                }) if !self.types.is_zst(*pointee)
                    && !is_direct_map_or_iter(self.types, *pointee, active_iters)
            )
            && matches!(
                self.types.get(self.types.peeled(to)).map(|d| &d.kind),
                Some(TypeKind::Integer { .. })
            );
        let skip_map_disqualify = is_same_elem_ptr_cast
            || is_harmless_maybe_uninit_transmute_cast
            || is_alloc_raw_vec_cast
            || is_dyn_coercion
            || is_fmt_placeholder_cast
            || is_null_check_cast
            || is_const_ptr_addr_cast
            || is_zst_sentinel_cast
            || is_typed_dealloc_raw_cast
            || is_safe_pure_cast_helper
            || is_safe_reborrow_ptr_cast;
        if !skip_map_disqualify {
            // Outer-only `T -> dyn Trait` unsizing (`&T -> &dyn Tr`, `Box<T, Global> ->
            // Box<dyn Tr, Global>`, `Rc<T, Global> -> Rc<dyn Tr, Global>`, `Arc<T, Global> ->
            // Arc<dyn Tr, Global>`) leaves `T`'s concrete fields/upvars untouched while all
            // reachable vtable methods are audited independently. Disqualify `T` itself if `T`
            // (or its peeled transparent target) IS a direct collection or active iterator, but
            // do NOT disqualify unrelated collections captured inside `T`'s fields/upvars.
            if matches!(kind, CastKind::PointerCoercion) {
                if let Some(outer) = src_ty
                    .zip(res_ty)
                    .and_then(|(s, d)| classify_outer_dyn_coercion(self.types, s, d))
                {
                    if let Some((_, map_ty)) =
                        map::collection_kind_of(self.types, outer.from_pointee)
                    {
                        self.audit.disqualified_maps.insert(map_ty);
                    }
                    if let Some((_, owners)) =
                        lookup_active_iter(self.types, outer.from_pointee, active_iters)
                    {
                        self.audit.disqualified_maps.extend(owners.iter().copied());
                    }
                } else {
                    if let Some(s_ty) = src_ty {
                        self.disqualify_all_maps(s_ty);
                    }
                    if let Some(d_ty) = res_ty {
                        self.disqualify_all_maps(d_ty);
                    }
                }
            } else {
                if let Some(s_ty) = src_ty {
                    self.disqualify_all_maps(s_ty);
                }
                if let Some(d_ty) = res_ty {
                    self.disqualify_all_maps(d_ty);
                }
            }
        }
        if let Some(s_ty) = src_ty {
            if !self.item_role.box_internal && !matches!(kind, CastKind::PointerCoercion) {
                if let Some((RepresentationCandidate::Box, box_ty)) =
                    deref_candidate(self.types, s_ty)
                {
                    self.audit.disqualified_boxes.insert(box_ty);
                }
            }
        }
    }

    fn audit_intrinsic(
        &mut self,
        name: mires_object::jir::interns::StrId,
        args: &[ValueId],
        targs: &[TypeId],
        res_ty: Option<TypeId>,
    ) {
        let active_iters = self.shared.active_iter_types;
        let intrinsic_id = IntrinsicId::from_interns(self.interns, name);
        // Pure compile-time metadata intrinsics (`size_of`, `min_align_of`, `needs_drop`, etc.)
        // take no runtime value arguments and lower to constants without observing any JS carrier
        // layout (e.g. `Layout::new::<Service>()` in `RawVec::deallocate`).
        let is_const_meta = (args.is_empty()
            && matches!(
                intrinsic_id,
                IntrinsicId::SizeOf
                    | IntrinsicId::AlignOf
                    | IntrinsicId::PrefAlignOf
                    | IntrinsicId::NeedsDrop
                    | IntrinsicId::TypeId
                    | IntrinsicId::TypeName
                    | IntrinsicId::AssertInhabited
                    | IntrinsicId::ColdPath
            ))
            || (matches!(
                intrinsic_id,
                IntrinsicId::SizeOfVal | IntrinsicId::AlignOfVal | IntrinsicId::MinAlignOfVal
            ) && args
                .first()
                .and_then(|&a| self.val_ty(a))
                .is_some_and(|ty| is_non_iter_ptr(self.types, ty, active_iters)));
        // Pointer arithmetic (`offset`/`arith_offset`) and element-distance queries
        // (`ptr_offset_from`/`ptr_offset_from_unsigned`) over elements of a container struct `T`
        // (e.g. `slice::IterMut<Service>`, `Vec::drain::Drain<Service>`) only touch `$o` and never
        // observe a nested collection field's JS carrier.
        let is_container_ptr_offset =
            (matches!(intrinsic_id, IntrinsicId::Offset | IntrinsicId::ArithOffset)
                && args
                    .first()
                    .and_then(|&a| self.val_ty(a))
                    .is_some_and(|ty| is_non_map_elem_ptr(self.types, ty, active_iters)))
                || (matches!(
                    intrinsic_id,
                    IntrinsicId::PtrOffsetFrom | IntrinsicId::PtrOffsetFromUnsigned
                ) && args.len() >= 2
                    && args[..2].iter().all(|&a| {
                        self.val_ty(a)
                            .is_some_and(|ty| is_non_map_elem_ptr(self.types, ty, active_iters))
                    })
                    && targs
                        .iter()
                        .all(|&ty| !is_direct_map_or_iter(self.types, ty, active_iters)));
        // `core::mem::swap` / `core::mem::replace` (`typed_swap_nonoverlapping::<T>`) over a
        // container enum/struct `T` that is NOT directly a native collection or active iterator
        // uses `nested_clone.map` and object property overwrite without touching the nested map's
        // baseline fields.
        let is_container_typed_swap = intrinsic_id == IntrinsicId::TypedSwapNonOverlapping
            && targs
                .first()
                .is_some_and(|&ty| !is_direct_map_or_iter(self.types, ty, active_iters));
        // Typed element copy (`copy` / `copy_nonoverlapping` e.g. `Vec::Drain` tail shift) over a
        // non-union container `T` whose JS value is never directly a native `Map`/`Set` or active
        // iterator uses `nested_clone.map` and top-level element overwrite without inspecting nested
        // collection fields.
        let is_container_typed_copy = matches!(
            intrinsic_id,
            IntrinsicId::Copy | IntrinsicId::CopyNonOverlapping
        ) && args.len() == 3
            && targs.first().is_some_and(|&elem_ty| {
                is_plain_copy_container_ty(self.types, elem_ty, active_iters, 0)
                    && args[..2].iter().all(|&a| {
                        self.val_ty(a)
                            .and_then(|pty| ptr_pointee_unpeeled(self.types, pty))
                            .is_some_and(|pt| {
                                self.types.peeled(pt) == self.types.peeled(elem_ty)
                                    && is_plain_copy_container_ty(self.types, pt, active_iters, 0)
                            })
                    })
            });
        // Whole-value typed raw reads (`read_via_copy`) and writes (`write_via_move`) over a
        // plain non-union, non-map, non-iter container `Outer` (e.g. `Cell::take`/`Cell::replace`
        // over `Option<(Changeset, ...)>`) use `nested_clone.map` / top-level overwrite without
        // observing nested collection fields.
        let is_safe_rw_container = |ty: TypeId| {
            is_plain_copy_container_ty(self.types, ty, active_iters, 0)
                || is_direct_slot_niche_enum_container_ty(self.types, ty, active_iters)
        };
        let is_container_typed_read_or_write = if intrinsic_id == IntrinsicId::ReadViaCopy {
            args.len() == 1
                && targs.first().is_some_and(|&elem_ty| {
                    is_safe_rw_container(elem_ty)
                        && !self
                            .memo
                            .contains_iter_map(self.types, elem_ty, active_iters)
                        && self
                            .val_ty(args[0])
                            .and_then(|pty| ptr_pointee_unpeeled(self.types, pty))
                            .is_some_and(|pt| {
                                self.types.peeled(pt) == self.types.peeled(elem_ty)
                                    && is_safe_rw_container(pt)
                            })
                        && res_ty.is_some_and(|rt| {
                            self.types.peeled(rt) == self.types.peeled(elem_ty)
                                && is_safe_rw_container(rt)
                        })
                })
        } else if intrinsic_id == IntrinsicId::WriteViaMove {
            args.len() == 2
                && targs.first().is_some_and(|&elem_ty| {
                    is_safe_rw_container(elem_ty)
                        && !self
                            .memo
                            .contains_iter_map(self.types, elem_ty, active_iters)
                        && self
                            .val_ty(args[0])
                            .and_then(|pty| ptr_pointee_unpeeled(self.types, pty))
                            .is_some_and(|pt| {
                                self.types.peeled(pt) == self.types.peeled(elem_ty)
                                    && is_safe_rw_container(pt)
                            })
                        && self.val_ty(args[1]).is_some_and(|vt| {
                            self.types.peeled(vt) == self.types.peeled(elem_ty)
                                && is_safe_rw_container(vt)
                        })
                })
        } else {
            false
        };
        // Lossless representation-preserving `transmute` / `transmute_unchecked` (e.g.
        // `core::array::IntoIter::new` transmuting `[&Peer; N] -> [MaybeUninit<&Peer>; N]` or
        // `&Peer -> MaybeUninit<&Peer>`) moves outer references/containers without inspecting
        // nested collection representations.
        let is_harmless_transmute_intrinsic = intrinsic_id.is_transmute()
            && args.len() == 1
            && (targs.is_empty() || targs.len() == 2)
            && self.val_ty(args[0]).zip(res_ty).is_some_and(|(s, d)| {
                let pair_ok = |a: TypeId, b: TypeId| {
                    is_same_pointee_allowed_ptr_cast(self.types, a, b, self.item_role, active_iters)
                        || is_harmless_maybe_uninit_transmute(self.types, a, b, active_iters)
                };
                pair_ok(s, d) && (targs.len() != 2 || pair_ok(targs[0], targs[1]))
            });
        if !is_const_meta
            && !is_container_ptr_offset
            && !is_container_typed_swap
            && !is_container_typed_copy
            && !is_container_typed_read_or_write
            && !is_harmless_transmute_intrinsic
        {
            for &ty in targs {
                self.disqualify_all_maps(ty);
            }
            self.disqualify_call_maps(args, res_ty);
        }
    }

    fn audit_host(&mut self, payload: &HostPayload, args: &[ValueId], res_ty: Option<TypeId>) {
        if !is_opaque_closure_host_payload(self.interns, payload) {
            self.disqualify_host_boundary(args, res_ty);
        }
    }

    /// Returns `true` when this host call already logged its debug line and the caller should skip
    /// duplicate generic op logging.
    fn audit_call(
        &mut self,
        loc: (RBlockId, usize),
        op: &Op,
        call: CallParts<'_>,
        res_ty: Option<TypeId>,
        before_op: &BTreeSet<TypeId>,
    ) -> bool {
        if call.semantic.is_host() {
            let is_opaque_closure_host = call
                .semantic
                .host_payload()
                .is_some_and(|p| is_opaque_closure_host_payload(self.interns, p));
            if !is_opaque_closure_host {
                self.disqualify_host_boundary(call.args, res_ty);
                if repr_debug() && self.audit.disqualified_maps.len() > before_op.len() {
                    log_disqualify(
                        "HostCall",
                        self.item_name,
                        before_op,
                        self.audit,
                        self.shared.active_maps,
                    );
                }
            }
            return true;
        }
        match call.callee {
            RCallee::Direct { link_name, .. } => {
                self.audit_direct_call(loc, op, *link_name, call.args, call.semantic, res_ty);
            }
            RCallee::Nop => {}
            RCallee::Virtual { slot, receiver } => {
                let trait_audited = self.shared.virtual_audit.is_virtual_call_audited(
                    self.types,
                    *receiver,
                    *slot,
                    call.args,
                    res_ty,
                    |v| self.val_ty(v),
                );
                if !trait_audited {
                    self.disqualify_call_maps(call.args, res_ty);
                }
            }
            RCallee::Indirect {
                function,
                signature,
            } => {
                self.audit_indirect_call(op, *function, *signature, call.args, res_ty);
            }
            RCallee::Runtime { .. } | RCallee::Foreign { .. } => {
                self.disqualify_call_maps(call.args, res_ty);
            }
        }
        false
    }

    fn audit_direct_call(
        &mut self,
        (b_id, op_idx): (RBlockId, usize),
        op: &Op,
        link_name: mires_object::jir::interns::StrId,
        args: &[ValueId],
        semantic: &CallSemantic,
        res_ty: Option<TypeId>,
    ) {
        let target_info = self
            .interns
            .str(link_name)
            .and_then(|s| self.shared.supported_map_items.get(s))
            .copied();
        let call_op = target_info.map(|i| (i.map_ty, i.op)).or_else(|| {
            let CallSemantic::Standard(std_op) = semantic else {
                return None;
            };
            if let Some(op) = btree_map_op_of(*std_op) {
                let raw = if op == MapOp::New {
                    res_ty?
                } else {
                    self.val_ty(*args.first()?)?
                };
                let (_, map_ty) = map::deref_collection_kind(self.types, raw)?;
                Some((map_ty, CollectionItemOp::Basic(op)))
            } else if std_op.is_btree_map_direct_op() {
                let raw = self.val_ty(*args.first()?)?;
                let (_, map_ty) = map::deref_collection_kind(self.types, raw)?;
                Some((map_ty, CollectionItemOp::BTreeOrdered(*std_op)))
            } else if std_op.is_btree_map_iter_method() {
                let iter_ty = if matches!(
                    std_op,
                    StandardOperation::BTreeMapIterDefault
                        | StandardOperation::BTreeMapKeysDefault
                        | StandardOperation::BTreeMapValuesDefault
                        | StandardOperation::BTreeMapIntoIterDefault
                ) {
                    res_ty?
                } else {
                    self.val_ty(*args.first()?)?
                };
                let owners = deref_iter_maps(self.types, iter_ty, self.shared.active_iter_types)?;
                let map_ty = *owners.iter().next()?;
                Some((map_ty, CollectionItemOp::BTreeOrdered(*std_op)))
            } else {
                None
            }
        });
        if let Some((map_ty, op_kind)) = call_op {
            if matches!(
                op_kind,
                CollectionItemOp::Basic(MapOp::IterMut | MapOp::ValuesMut)
                    | CollectionItemOp::BTreeExt(
                        BTreeExtOp::IterMut
                            | BTreeExtOp::ValuesMut
                            | BTreeExtOp::RangeMut
                            | BTreeExtOp::FirstEntry
                            | BTreeExtOp::LastEntry
                    )
                    | CollectionItemOp::Retain
            ) {
                self.audit.maps_with_mut_handle.insert(map_ty);
            } else if op_kind == CollectionItemOp::Basic(MapOp::Entry)
                && self.shared.active_maps.contains(&map_ty)
            {
                if let Some(res) = op.result {
                    self.ensure_uses();
                    if !entry_result_is_local_only(
                        self.shared,
                        map_ty,
                        self.item_name,
                        self.func,
                        self.types,
                        self.interns,
                        self.uses(),
                        res,
                    ) {
                        self.audit.maps_with_mut_handle.insert(map_ty);
                    }
                }
            } else if op_kind == CollectionItemOp::Basic(MapOp::GetMut)
                && self.shared.active_maps.contains(&map_ty)
            {
                if let Some(res) = op.result {
                    self.ensure_uses();
                    if !get_mut_result_is_local_only(
                        self.shared,
                        map_ty,
                        self.item_name,
                        self.func,
                        self.types,
                        self.interns,
                        self.uses(),
                        b_id,
                        op_idx,
                        res,
                    ) {
                        self.audit.maps_with_mut_handle.insert(map_ty);
                    }
                }
            } else if matches!(
                op_kind,
                CollectionItemOp::BTreeOrdered(
                    StandardOperation::BTreeMapValuesNext
                        | StandardOperation::BTreeMapValuesNextBack
                )
            ) && self.shared.active_maps.contains(&map_ty)
            {
                if let Some(res) = op.result {
                    if !btree_values_next_result_is_immediate_deref_only(
                        self.func, b_id, op_idx, res,
                    ) {
                        self.audit.maps_with_values_next_reuse_unsafe.insert(map_ty);
                    }
                }
            } else if op_kind
                == CollectionItemOp::HashAux(HashAuxOp::IterNext(HashIterFamily::MapValues))
                && self.shared.active_maps.contains(&map_ty)
            {
                if let Some(res) = op.result {
                    self.ensure_uses();
                    if !get_result_is_identity_free(
                        self.shared,
                        self.interns,
                        self.item_name,
                        self.func,
                        self.uses(),
                        res,
                    ) {
                        self.audit.maps_with_get_identity.insert(map_ty);
                        self.audit
                            .maps_with_tier2_values_reuse_unsafe
                            .insert(map_ty);
                    } else if !tier2_values_next_reuse_safe(
                        self.shared,
                        self.types,
                        self.interns,
                        self.func,
                        self.uses(),
                        map_ty,
                        b_id,
                        op_idx,
                        args,
                        res,
                    ) {
                        self.audit
                            .maps_with_tier2_values_reuse_unsafe
                            .insert(map_ty);
                    }
                }
            } else if matches!(
                op_kind,
                CollectionItemOp::Basic(MapOp::Get)
                    | CollectionItemOp::HashAux(HashAuxOp::IterNext(HashIterFamily::SetIter))
            ) && self.shared.active_maps.contains(&map_ty)
            {
                if let Some(res) = op.result {
                    self.ensure_uses();
                    if !get_result_is_identity_free(
                        self.shared,
                        self.interns,
                        self.item_name,
                        self.func,
                        self.uses(),
                        res,
                    ) {
                        self.audit.maps_with_get_identity.insert(map_ty);
                    }
                }
            } else if matches!(
                op_kind,
                CollectionItemOp::Basic(MapOp::GetKeyValue)
                    | CollectionItemOp::BTreeExt(
                        BTreeExtOp::FirstKeyValue
                            | BTreeExtOp::LastKeyValue
                            | BTreeExtOp::IterNext(BTreeExtIterFamily::Range)
                            | BTreeExtOp::IterNextBack(BTreeExtIterFamily::Range)
                    )
                    | CollectionItemOp::HashAux(HashAuxOp::IterNext(
                        HashIterFamily::HostIter | HashIterFamily::MapIter
                    ))
            ) && self.shared.active_maps.contains(&map_ty)
            {
                if let Some(res) = op.result {
                    self.ensure_uses();
                    if !get_pair_result_is_identity_free(
                        self.shared,
                        self.interns,
                        self.item_name,
                        self.func,
                        self.uses(),
                        res,
                    ) {
                        self.audit.maps_with_get_identity.insert(map_ty);
                    }
                }
            }
        } else if self.interns.str(link_name).is_none() {
            self.disqualify_call_maps(args, res_ty);
        }
    }

    fn record_indirect_supported_map_target(&mut self, op: &Op, target_str: &str) {
        let Some(info) = self.shared.supported_map_items.get(target_str) else {
            return;
        };
        if !self.shared.active_maps.contains(&info.map_ty) {
            return;
        }
        match info.op {
            CollectionItemOp::Basic(
                MapOp::GetMut | MapOp::Entry | MapOp::IterMut | MapOp::ValuesMut,
            )
            | CollectionItemOp::BTreeExt(
                BTreeExtOp::IterMut
                | BTreeExtOp::ValuesMut
                | BTreeExtOp::RangeMut
                | BTreeExtOp::FirstEntry
                | BTreeExtOp::LastEntry,
            )
            | CollectionItemOp::Retain => {
                if info.kind != NativeCollectionKind::StdHashSet {
                    self.audit.maps_with_mut_handle.insert(info.map_ty);
                }
            }
            CollectionItemOp::HashAux(HashAuxOp::IterNext(HashIterFamily::MapValues)) => {
                self.audit
                    .maps_with_tier2_values_reuse_unsafe
                    .insert(info.map_ty);
                if let Some(res) = op.result {
                    self.ensure_uses();
                    if !get_result_is_identity_free(
                        self.shared,
                        self.interns,
                        self.item_name,
                        self.func,
                        self.uses(),
                        res,
                    ) {
                        self.audit.maps_with_get_identity.insert(info.map_ty);
                    }
                }
            }
            CollectionItemOp::Basic(MapOp::Get) => {
                if let Some(res) = op.result {
                    self.ensure_uses();
                    if !get_result_is_identity_free(
                        self.shared,
                        self.interns,
                        self.item_name,
                        self.func,
                        self.uses(),
                        res,
                    ) {
                        self.audit.maps_with_get_identity.insert(info.map_ty);
                    }
                }
            }
            CollectionItemOp::Basic(MapOp::GetKeyValue)
            | CollectionItemOp::BTreeExt(
                BTreeExtOp::FirstKeyValue
                | BTreeExtOp::LastKeyValue
                | BTreeExtOp::IterNext(BTreeExtIterFamily::Range)
                | BTreeExtOp::IterNextBack(BTreeExtIterFamily::Range),
            )
            | CollectionItemOp::HashAux(HashAuxOp::IterNext(
                HashIterFamily::HostIter | HashIterFamily::MapIter,
            )) => {
                if let Some(res) = op.result {
                    self.ensure_uses();
                    if !get_pair_result_is_identity_free(
                        self.shared,
                        self.interns,
                        self.item_name,
                        self.func,
                        self.uses(),
                        res,
                    ) {
                        self.audit.maps_with_get_identity.insert(info.map_ty);
                    }
                }
            }
            CollectionItemOp::BTreeOrdered(
                StandardOperation::BTreeMapValues
                | StandardOperation::BTreeMapValuesNext
                | StandardOperation::BTreeMapValuesNextBack
                | StandardOperation::BTreeMapValuesClone
                | StandardOperation::BTreeMapValuesDefault,
            ) => {
                self.audit
                    .maps_with_values_next_reuse_unsafe
                    .insert(info.map_ty);
            }
            CollectionItemOp::Basic(MapOp::Values)
            | CollectionItemOp::HashAux(
                HashAuxOp::IterSizeHint(HashIterFamily::MapValues)
                | HashAuxOp::IterLen(HashIterFamily::MapValues)
                | HashAuxOp::IterClone(HashIterFamily::MapValues)
                | HashAuxOp::IterDefault(HashIterFamily::MapValues)
                | HashAuxOp::IterDrop(HashIterFamily::MapValues),
            ) => {
                self.audit
                    .maps_with_tier2_values_reuse_unsafe
                    .insert(info.map_ty);
            }
            CollectionItemOp::Basic(
                MapOp::New
                | MapOp::WithCapacity
                | MapOp::WithHasher
                | MapOp::WithCapacityAndHasher
                | MapOp::FromIter
                | MapOp::Clone
                | MapOp::Len
                | MapOp::IsEmpty
                | MapOp::Clear
                | MapOp::ContainsKey
                | MapOp::Insert
                | MapOp::Remove
                | MapOp::RemoveEntry
                | MapOp::Iter
                | MapOp::Keys
                | MapOp::IntoIter
                | MapOp::IntoKeys
                | MapOp::IntoValues
                | MapOp::Reserve
                | MapOp::ShrinkToFit
                | MapOp::ShrinkTo
                | MapOp::Drop,
            )
            | CollectionItemOp::BTreeOrdered(_)
            | CollectionItemOp::BTreeExt(
                BTreeExtOp::PopFirst
                | BTreeExtOp::PopLast
                | BTreeExtOp::IntoKeys
                | BTreeExtOp::IntoValues
                | BTreeExtOp::Range
                | BTreeExtOp::IterNext(
                    BTreeExtIterFamily::IterMut
                    | BTreeExtIterFamily::ValuesMut
                    | BTreeExtIterFamily::IntoKeys
                    | BTreeExtIterFamily::IntoValues
                    | BTreeExtIterFamily::RangeMut,
                )
                | BTreeExtOp::IterNextBack(
                    BTreeExtIterFamily::IterMut
                    | BTreeExtIterFamily::ValuesMut
                    | BTreeExtIterFamily::IntoKeys
                    | BTreeExtIterFamily::IntoValues
                    | BTreeExtIterFamily::RangeMut,
                )
                | BTreeExtOp::IterSizeHint(_)
                | BTreeExtOp::IterLen(_)
                | BTreeExtOp::IterClone(_)
                | BTreeExtOp::IterDefault(_)
                | BTreeExtOp::IterDrop(_),
            )
            | CollectionItemOp::HashAux(
                HashAuxOp::OccupiedKey
                | HashAuxOp::OccupiedGet
                | HashAuxOp::OccupiedGetMut
                | HashAuxOp::OccupiedIntoMut
                | HashAuxOp::OccupiedInsert
                | HashAuxOp::OccupiedRemove
                | HashAuxOp::OccupiedRemoveEntry
                | HashAuxOp::VacantKey
                | HashAuxOp::VacantIntoKey
                | HashAuxOp::VacantInsert
                | HashAuxOp::VacantInsertEntry
                | HashAuxOp::VacantDrop
                | HashAuxOp::IterNext(
                    HashIterFamily::HostIterMut
                    | HashIterFamily::HostKeys
                    | HashIterFamily::MapIterMut
                    | HashIterFamily::MapKeys
                    | HashIterFamily::MapValuesMut
                    | HashIterFamily::MapIntoIter
                    | HashIterFamily::MapIntoKeys
                    | HashIterFamily::MapIntoValues
                    | HashIterFamily::SetIter
                    | HashIterFamily::SetIntoIter,
                )
                | HashAuxOp::IterSizeHint(_)
                | HashAuxOp::IterLen(_)
                | HashAuxOp::IterClone(_)
                | HashAuxOp::IterDefault(_)
                | HashAuxOp::IterDrop(_),
            ) => {}
        }
    }

    fn audit_indirect_call(
        &mut self,
        op: &Op,
        function: ValueId,
        signature: TypeId,
        args: &[ValueId],
        res_ty: Option<TypeId>,
    ) {
        // Tier A: local constant-target resolution (traces `Copy`/`Move`/
        // `Cast(PointerCoercion|Subtype)`, `Deref(BorrowView)`, single-store cells, and
        // single-pred block params to a known audited function symbol).
        self.ensure_single_pred_params();
        let tier_a_target = resolve_indirect_fn_target(
            self.func,
            self.types,
            self.interns,
            &self.def_map,
            self.single_pred_params(),
            function,
        );
        let indirect_audited = if let Some(target_str) = tier_a_target {
            if (self.shared.is_audited_fn)(target_str) {
                self.record_indirect_supported_map_target(op, target_str);
                true
            } else {
                false
            }
        } else if self
            .shared
            .fn_ptr_audit
            .is_sig_audited(self.types, self.interns, signature)
        {
            // Tier B: closed-world `FnPtr` signature audit.
            true
        } else if self.func.sig.abi.spread.is_some() {
            // Interprocedural Tier A for `extern "rust-call"` callable-trait forwarding shims
            // (`FnOnce::call_once`, `FnMut::call_mut`, `Fn::call`, `impl_4::call_once`): verify
            // that every reachable direct caller chain passes a statically audited callee symbol.
            let interproc = trace_indirect_fn_to_entry_param(
                self.func,
                &self.def_map,
                self.single_pred_params(),
                function,
            )
            .and_then(|(p_idx, derefed)| {
                let mut visiting = BTreeSet::new();
                let mut targets = BTreeSet::new();
                self.shared
                    .forwarding_shims
                    .resolve_targets(
                        self.shared,
                        self.item_name,
                        p_idx,
                        derefed,
                        6,
                        &mut visiting,
                        &mut targets,
                    )
                    .then_some(targets)
            });
            if let Some(targets) = interproc {
                if !targets.is_empty() && targets.iter().all(|t| (self.shared.is_audited_fn)(t)) {
                    for target_str in targets {
                        self.record_indirect_supported_map_target(op, target_str);
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };
        if !indirect_audited {
            self.disqualify_call_maps(args, res_ty);
        }
    }

    fn audit_discriminant_op(&mut self, base: ValueId) {
        // Direct discriminant reads/writes on a candidate collection or active iterator/entry-handle
        // would observe/mutate `.TAG` on baseline fields. (`Entry<K, V>` is intentionally NOT in
        // `active_iter_types`, so user `match map.entry(k)` remains legal.)
        if let Some(ty) = self.val_ty(base) {
            let unpeeled_base = unpeeled_pointee_or_self(self.types, ty);
            if let Some(owners) = self.shared.active_iter_types.get(&unpeeled_base) {
                self.audit.disqualified_maps.extend(owners.iter().copied());
            }
            if let Some((_, map_ty)) = map::deref_collection_kind(self.types, ty) {
                self.audit.disqualified_maps.insert(map_ty);
            }
            if let Some(owners) = deref_iter_maps(self.types, ty, self.shared.active_iter_types) {
                self.audit.disqualified_maps.extend(owners.iter().copied());
            }
        }
    }

    fn audit_slice_view(&mut self, ptr: ValueId, res_ty: Option<TypeId>) {
        // Forming a slice view (`from_raw_parts` / `Vec::as_slice`) over matching non-iterator
        // elements preserves element carriers without observing baseline fields. Fail closed on
        // mismatched pointee element types or active iterators.
        let active_iters = self.shared.active_iter_types;
        let safe_slice_view = self
            .val_ty(ptr)
            .zip(res_ty)
            .is_some_and(|(src_ty, dst_ty)| {
                let (Some(src_pt), Some(dst_pt)) = (
                    ptr_pointee_unpeeled(self.types, src_ty),
                    ptr_pointee_unpeeled(self.types, dst_ty),
                ) else {
                    return false;
                };
                let src_elem =
                    unwrap_seq_and_maybe_uninit_keeping_iter(self.types, src_pt, active_iters);
                let dst_elem =
                    unwrap_seq_and_maybe_uninit_keeping_iter(self.types, dst_pt, active_iters);
                self.types.peeled(src_elem) == self.types.peeled(dst_elem)
                    && lookup_active_iter(self.types, src_pt, active_iters).is_none()
                    && lookup_active_iter(self.types, dst_pt, active_iters).is_none()
                    && lookup_active_iter(self.types, src_elem, active_iters).is_none()
                    && lookup_active_iter(self.types, dst_elem, active_iters).is_none()
            });
        if !safe_slice_view {
            if let Some(ty) = self.val_ty(ptr) {
                self.disqualify_all_maps(ty);
            }
            if let Some(ty) = res_ty {
                self.disqualify_all_maps(ty);
            }
        }
    }

    fn audit_binary(&mut self, bin_op: BinaryOp, l: ValueId, res_ty: Option<TypeId>) {
        match bin_op {
            BinaryOp::Offset => {
                // Pointer arithmetic (`BinaryOp::Offset`) mirrors `Intrinsic("offset")`: only safe
                // over non-map/non-iter element pointers.
                let safe_offset = self.val_ty(l).is_some_and(|ty| {
                    is_non_map_elem_ptr(self.types, ty, self.shared.active_iter_types)
                });
                if !safe_offset {
                    if let Some(ty) = self.val_ty(l) {
                        self.disqualify_all_maps(ty);
                    }
                    if let Some(ty) = res_ty {
                        self.disqualify_all_maps(ty);
                    }
                }
            }
            BinaryOp::Add
            | BinaryOp::AddUnchecked
            | BinaryOp::AddWithOverflow
            | BinaryOp::Sub
            | BinaryOp::SubUnchecked
            | BinaryOp::SubWithOverflow
            | BinaryOp::Mul
            | BinaryOp::MulUnchecked
            | BinaryOp::MulWithOverflow
            | BinaryOp::Div
            | BinaryOp::Rem
            | BinaryOp::BitXor
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::Shl
            | BinaryOp::ShlUnchecked
            | BinaryOp::Shr
            | BinaryOp::ShrUnchecked
            | BinaryOp::Eq
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Ne
            | BinaryOp::Ge
            | BinaryOp::Gt
            | BinaryOp::Cmp => {}
        }
    }

    fn audit_native_map(
        &mut self,
        b_id: RBlockId,
        op_idx: usize,
        op: &Op,
        nm: &mires_jir_ssa::repr::NativeMapOp,
        res_ty: Option<TypeId>,
    ) {
        // Already-inlined `OpKind::NativeMap` from pass-1 B1 can appear when pass-2 re-plans after
        // a post-O `HeapPlan` mode upgrade (`driver.rs`). Verify receiver/key consistency (fail
        // closed on mismatch), preserve boxed Tier-2 value layout, and audit
        // `SlotReadRef`/`SlotReadVal` uses.
        use mires_jir_ssa::repr::NativeMapAction;
        let map_ty = nm.meta.map_ty;
        let receiver_matches = match nm.action.map_operand() {
            Some(map_v) => self
                .val_ty(map_v)
                .and_then(|t| map::deref_collection_kind(self.types, t))
                .is_some_and(|(_, m)| m == map_ty),
            None => match &nm.action {
                NativeMapAction::New | NativeMapAction::WithCapacity { .. } => res_ty
                    .and_then(|t| map::collection_kind_of(self.types, t))
                    .is_some_and(|(_, m)| m == map_ty),
                NativeMapAction::SlotIsHit { slot } => self
                    .val_ty(*slot)
                    .and_then(|t| map::collection_kind_of(self.types, t))
                    .is_some_and(|(_, m)| m == map_ty),
                NativeMapAction::Len { .. }
                | NativeMapAction::IsEmpty { .. }
                | NativeMapAction::Has { .. }
                | NativeMapAction::Probe { .. }
                | NativeMapAction::SlotReadVal { .. }
                | NativeMapAction::SlotReadRef { .. }
                | NativeMapAction::SlotWriteVal { .. }
                | NativeMapAction::Tier1Field { .. }
                | NativeMapAction::Insert { .. }
                | NativeMapAction::SetInsert { .. }
                | NativeMapAction::Remove { .. }
                | NativeMapAction::Clear { .. }
                | NativeMapAction::Reserve { .. } => false,
            },
        };
        let mut key_has_map_or_iter = false;
        match &nm.action {
            NativeMapAction::Has { key, .. }
            | NativeMapAction::Probe { key, .. }
            | NativeMapAction::Insert { key, .. }
            | NativeMapAction::SetInsert { key, .. }
            | NativeMapAction::Remove { key, .. } => {
                key.for_each_use(|kv| {
                    if let Some(kt) = self.val_ty(kv) {
                        if ty_contains_map_or_iter(self.types, kt, self.shared.active_iter_types) {
                            key_has_map_or_iter = true;
                        }
                    }
                });
            }
            NativeMapAction::New
            | NativeMapAction::WithCapacity { .. }
            | NativeMapAction::Len { .. }
            | NativeMapAction::IsEmpty { .. }
            | NativeMapAction::SlotIsHit { .. }
            | NativeMapAction::SlotReadVal { .. }
            | NativeMapAction::SlotReadRef { .. }
            | NativeMapAction::SlotWriteVal { .. }
            | NativeMapAction::Tier1Field { .. }
            | NativeMapAction::Clear { .. }
            | NativeMapAction::Reserve { .. } => {}
        }
        if !receiver_matches || key_has_map_or_iter {
            self.audit.disqualified_maps.insert(map_ty);
            let mut used = Vec::new();
            nm.action.for_each_use(|u| used.push(u));
            self.disqualify_host_boundary(&used, res_ty);
            return;
        }
        if self.shared.active_maps.contains(&map_ty) {
            match self.audit.baked_native_map_meta.entry(map_ty) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(Some(nm.meta));
                }
                std::collections::btree_map::Entry::Occupied(mut slot) => {
                    if *slot.get() != Some(nm.meta) {
                        *slot.get_mut() = None;
                    }
                }
            }
        }
        if !nm.meta.kind().is_tier1()
            && !nm.meta.unboxed_values()
            && self.shared.active_maps.contains(&map_ty)
        {
            self.audit.maps_with_mut_handle.insert(map_ty);
        }
        match &nm.action {
            NativeMapAction::SlotReadRef { mutable: true, .. }
                if self.shared.active_maps.contains(&map_ty) =>
            {
                if let Some(res) = op.result {
                    self.ensure_uses();
                    if !get_mut_result_is_local_only_from(
                        self.shared,
                        map_ty,
                        self.item_name,
                        self.func,
                        self.types,
                        self.interns,
                        self.uses(),
                        b_id,
                        op_idx,
                        res,
                        GetRefAuditKind::Direct,
                    ) {
                        self.audit.maps_with_mut_handle.insert(map_ty);
                    }
                }
            }
            NativeMapAction::SlotReadRef { mutable: false, .. }
                if self.shared.active_maps.contains(&map_ty) =>
            {
                if let Some(res) = op.result {
                    self.ensure_uses();
                    let mut visited_callees = BTreeSet::new();
                    if get_result_is_identity_free_from(
                        self.shared,
                        self.interns,
                        self.item_name,
                        self.func,
                        self.uses(),
                        res,
                        GetRefAuditKind::Direct,
                        false,
                        6,
                        &mut visited_callees,
                    ) != CalleeIdentityOutcome::Consumed
                    {
                        self.audit.maps_with_get_identity.insert(map_ty);
                    }
                }
            }
            NativeMapAction::SlotReadVal { .. } => {
                if let Some(ty) = res_ty {
                    self.memo.collect_copied_iter_types(
                        self.types,
                        ty,
                        self.shared.active_iter_types,
                        &mut self.audit.copied_iter_types,
                    );
                }
            }
            NativeMapAction::New
            | NativeMapAction::WithCapacity { .. }
            | NativeMapAction::Len { .. }
            | NativeMapAction::IsEmpty { .. }
            | NativeMapAction::Has { .. }
            | NativeMapAction::Probe { .. }
            | NativeMapAction::SlotIsHit { .. }
            | NativeMapAction::SlotReadRef { .. }
            | NativeMapAction::SlotWriteVal { .. }
            | NativeMapAction::Tier1Field { .. }
            | NativeMapAction::Insert { .. }
            | NativeMapAction::SetInsert { .. }
            | NativeMapAction::Remove { .. }
            | NativeMapAction::Clear { .. }
            | NativeMapAction::Reserve { .. } => {}
        }
    }

    fn log_op_disqualify(&self, op: &Op, before_op: &BTreeSet<TypeId>) {
        if !repr_debug() || self.audit.disqualified_maps.len() <= before_op.len() {
            return;
        }
        let op_tag = match &op.kind {
            OpKind::Const(_) => "Const",
            OpKind::Copy(_) => "Copy",
            OpKind::Move(_) => "Move",
            OpKind::Deref(_) => "Deref",
            OpKind::Repeat { .. } => "Repeat",
            OpKind::Aggregate { .. } => "Aggregate",
            OpKind::Field { .. } => "Field",
            OpKind::SetField { .. } => "SetField",
            OpKind::Discriminant(_) => "Discriminant",
            OpKind::SetDiscriminant { .. } => "SetDiscriminant",
            OpKind::CellAlloc(_) => "CellAlloc",
            OpKind::CellLoad(_) => "CellLoad",
            OpKind::CellStore { .. } => "CellStore",
            OpKind::BorrowView { .. } => "BorrowView",
            OpKind::Drop { .. } => "Drop",
            OpKind::StoreThrough { .. } => "StoreThrough",
            OpKind::RawView { .. } => "RawView",
            OpKind::SliceView { .. } => "SliceView",
            OpKind::Binary { .. } => "Binary",
            OpKind::Unary { .. } => "Unary",
            OpKind::Cast { .. } => "Cast",
            OpKind::Intrinsic { name, .. } => self.interns.str(*name).unwrap_or("Intrinsic"),
            OpKind::Host { .. } => "Host",
            OpKind::Call { .. } => "Call",
            OpKind::Assert { .. } => "Assert",
            OpKind::SpillRead(_) => "SpillRead",
            OpKind::SpillWrite { .. } => "SpillWrite",
            OpKind::NativeMap(_) => "NativeMap",
            OpKind::NativeRc(_) => "NativeRc",
            OpKind::NativeVec(_) => "NativeVec",
            OpKind::SoaVec(_) => "SoaVec",
            OpKind::VtableEq { .. } => "VtableEq",
        };
        log_disqualify(
            op_tag,
            self.item_name,
            before_op,
            self.audit,
            self.shared.active_maps,
        );
    }
}

/// True when every reachable `CellStore` to `target` lies in mutually-exclusive initialization
/// branches with zero prior loads/borrows/raw-views/drops reaching any store:
/// - No `CellStore(target)` can reach any `CellStore(target)` along a non-empty CFG path
///   (ruling out sequential overwrites and loop-carried re-stores).
/// - No `CellLoad`/`BorrowView`/`RawView`/`Drop` on `target` can reach any `CellStore(target)`
///   along a non-empty CFG path (ruling out read/borrow-then-overwrite and ensuring `target` is
///   still `undefined` when any `CellStore` executes).
fn cell_is_mutually_exclusive_init_only(
    func: &Func,
    reached: &BTreeSet<RBlockId>,
    target: CellId,
) -> bool {
    let n_blocks = func.blocks.len();
    let mut block_has_store = vec![false; n_blocks];
    let mut store_sites: Vec<(RBlockId, usize)> = Vec::new();
    let mut use_sites: Vec<(RBlockId, usize)> = Vec::new();

    for (bi, block) in func.blocks.iter().enumerate() {
        let bb = RBlockId(bi as u32);
        if !reached.contains(&bb) {
            continue;
        }
        for (oi, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::CellStore { cell, .. } if *cell == target => {
                    block_has_store[bi] = true;
                    store_sites.push((bb, oi));
                }
                OpKind::CellLoad(c)
                | OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::Drop {
                    root: Root::Cell(c),
                    ..
                } if *c == target => {
                    use_sites.push((bb, oi));
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    if store_sites.len() <= 1 {
        return true;
    }

    // Compute which reachable blocks can reach at least one block containing a `CellStore(target)`
    // starting at block entry (including the block itself).
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
    for (bi, block) in func.blocks.iter().enumerate() {
        let src = RBlockId(bi as u32);
        if !reached.contains(&src) {
            continue;
        }
        for (dst, _) in block.term.edges() {
            let di = dst.0 as usize;
            if di < n_blocks && reached.contains(&dst) {
                preds[di].push(bi);
            }
        }
    }
    let mut can_reach_store_from_entry = vec![false; n_blocks];
    let mut work: Vec<usize> = Vec::new();
    for (bi, &has) in block_has_store.iter().enumerate() {
        if has {
            can_reach_store_from_entry[bi] = true;
            work.push(bi);
        }
    }
    while let Some(cur) = work.pop() {
        for &p in &preds[cur] {
            if !can_reach_store_from_entry[p] {
                can_reach_store_from_entry[p] = true;
                work.push(p);
            }
        }
    }

    let site_can_reach_store =
        |bb: RBlockId, oi: usize| -> bool {
            let block = &func.blocks[bb];
            if block.all_ops().enumerate().skip(oi + 1).any(
                |(_, op)| matches!(&op.kind, OpKind::CellStore { cell, .. } if *cell == target),
            ) {
                return true;
            }
            block.term.edges().into_iter().any(|(dst, _)| {
                let di = dst.0 as usize;
                di < n_blocks && can_reach_store_from_entry[di]
            })
        };

    for &(bb, oi) in &store_sites {
        if site_can_reach_store(bb, oi) {
            return false;
        }
    }
    for &(bb, oi) in &use_sites {
        if site_can_reach_store(bb, oi) {
            return false;
        }
    }
    true
}

/// True if `ty` is a slice reference/raw-pointer (`&[T]`, `&mut [T]`, `*const [T]`, `*mut [T]`)
/// whose element `T` is NOT itself a native collection or active iterator.
fn is_slice_or_elem_non_map_ptr(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let peeled = types.peeled(ty);
    let pointee = match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            types.peeled(*pointee)
        }
        _ => return false,
    };
    let elem = match types.get(pointee).map(|d| &d.kind) {
        Some(TypeKind::Slice(e)) => *e,
        _ => return false,
    };
    !is_direct_map_or_iter(types, elem, active_iter_types)
}

/// True if `ty` is a raw pointer / reference to a sized container `T` that is NOT directly a
/// native collection or active iterator.
fn is_non_map_elem_ptr(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let peeled = types.peeled(ty);
    let pointee = match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => return false,
    };
    !is_direct_map_or_iter(types, pointee, active_iter_types)
}

fn is_direct_map_or_iter(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    map::collection_kind_of(types, ty).is_some()
        || lookup_active_iter(types, ty, active_iter_types).is_some()
}

fn unwrap_seq_and_maybe_uninit_keeping_iter(
    types: &TypeTable,
    mut ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> TypeId {
    for _ in 0..4 {
        if is_direct_map_or_iter(types, ty, active_iter_types) {
            return ty;
        }
        let peeled = types.peeled(ty);
        match types.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => {
                ty = *e;
            }
            Some(TypeKind::Adt {
                kind: AdtKind::Union { fields, .. },
                ..
            }) => {
                let mut non_zst = fields.iter().filter(|f| !types.is_zst(f.ty));
                let Some(first) = non_zst.next() else {
                    break;
                };
                if non_zst.next().is_some() {
                    break;
                }
                ty = first.ty;
            }
            _ => break,
        }
    }
    if is_direct_map_or_iter(types, ty, active_iter_types) {
        ty
    } else {
        types.peeled(ty)
    }
}

fn ptr_pointee_unpeeled(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let p = types.peeled(ty);
    let desc = types.get(p)?;
    match &desc.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            Some(*pointee)
        }
        TypeKind::Adt { args, .. } if desc.candidate() == RepresentationCandidate::Box => {
            args.first().copied()
        }
        TypeKind::Adt { .. }
        | TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Tuple(_)
        | TypeKind::FnPtr { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Pattern { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Opaque => None,
    }
}

fn virtual_receiver_principal(types: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let mut cur = types.peeled(ty);
    for _ in 0..4 {
        let desc = types.get(cur)?;
        match &desc.kind {
            TypeKind::Dynamic { principal, .. } => {
                return principal.map(mires_object::jir::semantic::TraitRefKey::def)
            }
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                cur = types.peeled(*pointee);
            }
            TypeKind::Adt { args, .. } if desc.candidate() == RepresentationCandidate::Box => {
                cur = types.peeled(*args.first()?);
            }
            TypeKind::Adt { .. }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::Str
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Tuple(_)
            | TypeKind::FnPtr { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine { .. }
            | TypeKind::Pattern { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Opaque => return None,
        }
    }
    None
}

/// Unwraps transparent wrappers (`ManuallyDrop`, `NonNull`, etc.) and single-non-ZST-field unions
/// (`MaybeUninit<T>`) while stopping before peeling a direct native collection or active iterator.
fn unwrap_maybe_uninit_wrapper(
    types: &TypeTable,
    mut ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> TypeId {
    for _ in 0..8 {
        if is_direct_map_or_iter(types, ty, active_iter_types) {
            return ty;
        }
        let Some(desc) = types.get(ty) else {
            break;
        };
        if let Some(tf) = desc.js.transparent {
            if tf.ty == ty {
                break;
            }
            ty = tf.ty;
            continue;
        }
        if let TypeKind::Adt {
            kind: AdtKind::Union { fields, .. },
            ..
        } = &desc.kind
        {
            let mut non_zst = fields.iter().filter(|f| !types.is_zst(f.ty));
            let Some(first) = non_zst.next() else {
                break;
            };
            if non_zst.next().is_some() || first.ty == ty {
                break;
            }
            ty = first.ty;
            continue;
        }
        let peeled = types.peeled(ty);
        if peeled == ty {
            break;
        }
        ty = peeled;
    }
    ty
}

/// True if `from` -> `to` is a non-type-punning pointer/ref cast between `T` and `T` or between
/// `[T]`/`[T; N]`/`MaybeUninit<T>` and `T`, where `T` is NOT directly a native collection or
/// active iterator. Also permits `MaybeUninit`/`ManuallyDrop` wrapping of the pointer itself
/// (`Ptr(Outer) <-> MaybeUninit<Ptr(Outer)>`, plus exact same-reference `&M <-> MaybeUninit<&M>`
/// with identical mutability and non-iterator pointee).
fn is_harmless_container_ptr_cast(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let uf = unwrap_maybe_uninit_wrapper(types, from, active_iter_types);
    let ut = unwrap_maybe_uninit_wrapper(types, to, active_iter_types);
    let (Some(a), Some(b)) = (
        ptr_pointee_unpeeled(types, uf),
        ptr_pointee_unpeeled(types, ut),
    ) else {
        return false;
    };
    let ea = unwrap_seq_and_maybe_uninit_keeping_iter(types, a, active_iter_types);
    let eb = unwrap_seq_and_maybe_uninit_keeping_iter(types, b, active_iter_types);
    if types.peeled(ea) == types.peeled(eb)
        && !is_direct_map_or_iter(types, ea, active_iter_types)
        && !is_direct_map_or_iter(types, eb, active_iter_types)
    {
        return true;
    }
    // Same-pointee `&M <-> MaybeUninit<&M>` (or `&mut M <-> MaybeUninit<&mut M>`): no mutability
    // change, no `&M -> *mut M` downgrade, no peeling of transparent `HostHashMap`, no active
    // iterators.
    matches!(
        (
            types.get(uf).map(|d| &d.kind),
            types.get(ut).map(|d| &d.kind),
        ),
        (
            Some(TypeKind::Reference {
                pointee: pa,
                mutable: ma,
            }),
            Some(TypeKind::Reference {
                pointee: pb,
                mutable: mb,
            }),
        ) if ma == mb
            && *pa == *pb
            && lookup_active_iter(types, *pa, active_iter_types).is_none()
    )
}

/// True if `from` <-> `to` is a lossless representation-preserving `MaybeUninit` / fixed-array
/// transmute matching `lower/js/unsize.rs` (`[T; N] <-> [MaybeUninit<T>; N]`,
/// `T <-> [MaybeUninit<T>; 1]`, or `Outer <-> MaybeUninit<Outer>`), where no byte reinterpretation
/// occurs and elements are never direct native collections (except identical non-iterator
/// references `&M <-> MaybeUninit<&M>`) or active iterators.
fn is_harmless_maybe_uninit_transmute(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let uf = unwrap_maybe_uninit_wrapper(types, from, active_iter_types);
    let ut = unwrap_maybe_uninit_wrapper(types, to, active_iter_types);
    let elem_equiv = |a: TypeId, b: TypeId| -> bool {
        if is_harmless_container_ptr_cast(types, a, b, active_iter_types) {
            return true;
        }
        let ua = unwrap_maybe_uninit_wrapper(types, a, active_iter_types);
        let ub = unwrap_maybe_uninit_wrapper(types, b, active_iter_types);
        ua == ub
            && !is_direct_map_or_iter(types, ua, active_iter_types)
            && !is_direct_map_or_iter(types, ub, active_iter_types)
            && !types.is_zst(ua)
            && !matches!(
                types.get(ua).map(|d| &d.kind),
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            )
    };
    if elem_equiv(uf, ut) {
        return true;
    }
    match (
        types.get(uf).map(|d| &d.kind),
        types.get(ut).map(|d| &d.kind),
    ) {
        (
            Some(TypeKind::Array {
                element: fa,
                length: fl,
            }),
            Some(TypeKind::Array {
                element: ta,
                length: tl,
            }),
        ) if fl == tl => elem_equiv(*fa, *ta),
        (
            Some(TypeKind::Array {
                element: fa,
                length: 1,
            }),
            _,
        ) => elem_equiv(*fa, ut),
        (
            _,
            Some(TypeKind::Array {
                element: ta,
                length: 1,
            }),
        ) => elem_equiv(uf, *ta),
        _ => false,
    }
}

/// Inside non-zeroed `Box` constructors (`Box::new` / `Box::try_new` / `Box::pin`), converting
/// `*mut T` into `Box<T>` is a same-pointee identity representation cast even when `T` is a
/// direct native map/set (still failing closed on active iterators/entries).
fn is_harmless_box_ctor_ptr_cast(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let (Some(a), Some(b)) = (
        ptr_pointee_unpeeled(types, from),
        ptr_pointee_unpeeled(types, to),
    ) else {
        return false;
    };
    let ea = unwrap_seq_and_maybe_uninit_keeping_iter(types, a, active_iter_types);
    let eb = unwrap_seq_and_maybe_uninit_keeping_iter(types, b, active_iter_types);
    types.peeled(ea) == types.peeled(eb)
        && lookup_active_iter(types, ea, active_iter_types).is_none()
        && lookup_active_iter(types, eb, active_iter_types).is_none()
}

/// Inside `alloc` backing-storage wrappers (`alloc_elems`, `mires_box_new`, `mires_typed_alloc`,
/// `RawVec`, `Box::drop`), casting between `*mut u8`/`*mut [u8]` and `*mut T` allocates or frees
/// typed JS element slots — valid both for containers holding maps and for direct native
/// `HashMap`/`HashSet`/`BTreeMap` elements (the slot holds the JS map/set value, never an
/// internal raw-table byte array), while still failing closed on active iterators/entries.
fn is_alloc_u8_container_ptr_cast(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let (Some(a), Some(b)) = (
        ptr_pointee_unpeeled(types, from),
        ptr_pointee_unpeeled(types, to),
    ) else {
        return false;
    };
    let ea = unwrap_seq_and_maybe_uninit_keeping_iter(types, a, active_iter_types);
    let eb = unwrap_seq_and_maybe_uninit_keeping_iter(types, b, active_iter_types);
    let is_u8 = |ty: TypeId| types.byte_element(types.peeled(ty));
    let is_iter = |ty: TypeId| lookup_active_iter(types, ty, active_iter_types).is_some();
    (is_u8(ea) && !is_iter(eb)) || (is_u8(eb) && !is_iter(ea))
}

/// Host callback / task / try / `HostBox` / opaque-carrier markers only capture a Rust closure
/// environment or move a Rust value behind an opaque JS carrier whose internal fields JS never
/// inspects or marshals. (`rawtojs` / `rawfromjs` pass raw Rust values directly as `JsValue` for
/// JS inspection and MUST remain excluded.)
fn is_opaque_closure_host_payload(interns: &Interns, payload: &HostPayload) -> bool {
    matches!(
        payload,
        HostPayload::Marker { section, .. }
            if matches!(
                interns.str(*section),
                Some(
                    "mires.host.callback0"
                        | "mires.host.callback1"
                        | "mires.host.callback2"
                        | "mires.host.callback3"
                        | "mires.host.callback4"
                        | "mires.host.callbackmut"
                        | "mires.host.callbackonce"
                        | "mires.host.callbackdisposable"
                        | "mires.host.callbackscoped"
                        | "mires.host.callbackscopedmut"
                        | "mires.host.callbackscopedonce"
                        | "mires.host.task"
                        | "mires.host.try"
                        | "mires.host.boxnew"
                        | "mires.host.boxref"
                        | "mires.host.boxmut"
                        | "mires.host.boxval"
                        | "mires.host.boxtake"
                        | "mires.host.boxdrop"
                        | "mires.host.boxalive"
                        | "mires.host.opaquetojs"
                        | "mires.host.opaquefromjs"
                )
            )
    )
}

fn is_transparent_unwrap_step(types: &TypeTable, unpeeled_ty: TypeId, field_ty: TypeId) -> bool {
    let peeled = types.peeled(unpeeled_ty);
    if unpeeled_ty == peeled || types.peeled(field_ty) != peeled {
        return false;
    }
    // Stepping from a transparent collection (such as `HostHashMap<K, V>`) into its raw inner
    // handle strips the collection boundary and exposes raw `mires.map.*` internals; never treat
    // that peel as a safe transparent wrapper unwrap.
    if map::collection_kind_of(types, unpeeled_ty).is_some()
        && map::collection_kind_of(types, field_ty).is_none()
    {
        return false;
    }
    true
}

fn unpeeled_pointee_or_self(types: &TypeTable, ty: TypeId) -> TypeId {
    match types.get(types.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => ty,
    }
}

/// Checks whether `StoreThrough { ptr, .. }` at `op_idx` is guaranteed to be fused by
/// `fuse.rs::inline_adjacent_place_views` into a direct JS property or array-index assignment
/// (never materializing `ptr` into `__rt.overwrite` and never landing on a transparent/erased
/// newtype or niche-enum payload).
fn is_inlined_non_transparent_member_store(
    func: &Func,
    types: &TypeTable,
    block: &mires_jir_ssa::repr::RBlock,
    op_idx: usize,
    ptr: ValueId,
    uses: &FuncUses<'_>,
) -> bool {
    if op_idx == 0 || op_idx >= block.plain_ops.len() {
        return false;
    }
    let prev = &block.plain_ops[op_idx - 1];
    if prev.result != Some(ptr) {
        return false;
    }
    let OpKind::BorrowView { root, path, .. } = &prev.kind else {
        return false;
    };
    let single_use = uses
        .op_uses
        .get(ptr.0 as usize)
        .is_some_and(|u| u.len() == 1)
        && uses.term_uses.get(ptr.0 as usize).is_none_or(Vec::is_empty);
    if !single_use {
        return false;
    }
    let Some((last, prefix)) = path.split_last() else {
        return false;
    };
    let Some(mut cur_ty) = func.root_ty(*root) else {
        return false;
    };
    for step in prefix {
        match step {
            Proj::Field { ty: field_ty, .. } => {
                cur_ty = *field_ty;
            }
            Proj::Downcast { .. } => {}
            Proj::Deref => {
                let Some(pointee) = deref_step_pointee(types, cur_ty) else {
                    return false;
                };
                cur_ty = pointee;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                let peeled = types.peeled(cur_ty);
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    types.get(peeled).map(|d| &d.kind)
                else {
                    return false;
                };
                cur_ty = *element;
            }
        }
    }
    match last {
        Proj::Field { .. } => {
            // Must inspect unpeeled `cur_ty`: a transparent/erased newtype or niche enum payload
            // projects in-place with no JS property, causing `StoreThrough` to call
            // `__rt.overwrite` on the collection itself.
            let Some(desc) = types.get(cur_ty) else {
                return false;
            };
            if desc.js.transparent.is_some() {
                return false;
            }
            match &desc.kind {
                TypeKind::Tuple(_) | TypeKind::Closure { .. } => true,
                TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                } => true,
                TypeKind::Adt {
                    kind: AdtKind::Enum { .. },
                    ..
                } => !matches!(
                    types.enum_repr(cur_ty),
                    Some(
                        mires_object::jir::types::EnumRepr::Specialized(
                            mires_object::jir::types::SpecializedEnumRepr::NullNiche { .. }
                                | mires_object::jir::types::SpecializedEnumRepr::SentinelNiche { .. }
                                | mires_object::jir::types::SpecializedEnumRepr::ZeroNicheU32 { .. }
                                | mires_object::jir::types::SpecializedEnumRepr::ErrBox { .. }
                                | mires_object::jir::types::SpecializedEnumRepr::TypeofUnion(_)
                                | mires_object::jir::types::SpecializedEnumRepr::TaggedInt(_)
                        ) | mires_object::jir::types::EnumRepr::Wire(
                            mires_object::jir::types::WireEnumRepr::Number { .. }
                        )
                    )
                ),
                TypeKind::Adt {
                    kind: AdtKind::Union { .. } | AdtKind::Opaque,
                    ..
                }
                | TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Never
                | TypeKind::Str
                | TypeKind::Array { .. }
                | TypeKind::Slice(_)
                | TypeKind::Reference { .. }
                | TypeKind::RawPointer { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::FnDef { .. }
                | TypeKind::CoroutineClosure { .. }
                | TypeKind::Coroutine { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Pattern { .. }
                | TypeKind::Foreign(_)
                | TypeKind::Opaque => false,
            }
        }
        Proj::Index(_) | Proj::ConstantIndex { .. } => {
            let peeled = types.peeled(cur_ty);
            matches!(
                types.get(peeled).map(|d| &d.kind),
                Some(TypeKind::Array { .. } | TypeKind::Slice(_))
            )
        }
        Proj::Deref | Proj::Downcast { .. } | Proj::Subslice { .. } => false,
    }
}

/// Checks if a projection path steps `Proj::Field` directly into a native collection or active
/// iterator struct (allowing transparent/newtype wrapper unwraps such as `Copied<Keys>.it`).
fn check_path_field_into_map(
    types: &TypeTable,
    mut ty: TypeId,
    path: &[Proj],
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    for step in path {
        if let Proj::Field { ty: field_ty, .. } = step {
            if let Some(owners) = active_iter_types.get(&ty) {
                disqualified.extend(owners.iter().copied());
                return;
            }
            if is_transparent_unwrap_step(types, ty, *field_ty) {
                ty = *field_ty;
                continue;
            }
            if let Some((kind, map_ty)) = map::collection_kind_of(types, ty) {
                if !types.is_zst(*field_ty)
                    || matches!(
                        kind,
                        NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet
                    )
                {
                    disqualified.insert(map_ty);
                    return;
                }
            }
            if types.is_zst(*field_ty) {
                ty = *field_ty;
                continue;
            }
            if let Some((_, owners)) = lookup_active_iter(types, ty, active_iter_types) {
                disqualified.extend(owners.iter().copied());
                return;
            }
            ty = *field_ty;
            continue;
        }
        ty = types.peeled(ty);
        let Some(desc) = types.get(ty) else {
            return;
        };
        match step {
            Proj::Deref => {
                let Some(pointee) = deref_step_pointee(types, ty) else {
                    return;
                };
                ty = pointee;
            }
            Proj::Field { .. } => unreachable!(),
            Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                let (TypeKind::Array { element, .. } | TypeKind::Slice(element)) = desc.kind else {
                    return;
                };
                ty = element;
            }
            Proj::Downcast { .. } => {}
        }
    }
}

/// Proves whole-program soundness preconditions for pure custom `BuildHasher`s and derived-`Eq`/
/// `Hash`/`Borrow` newtype struct keys on candidate collections.
///
/// Always fails closed: any custom hasher with interior mutability, drops, panics, host/FFI calls,
/// non-local writes, indirect/virtual dispatch, recursion, or unproven loops is declined, and any
/// newtype key without proven exact-forwarding `PartialEq`/`Hash` (and `Borrow` when `Q != K`) is
/// declined.
pub(super) fn prove_map_extensions<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    core_crate_id: Option<u64>,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    maps: &BTreeMap<TypeId, MapPlanEntry>,
) -> (BTreeMap<TypeId, MapProofs>, BTreeSet<JsName>) {
    let mut proofs: BTreeMap<TypeId, MapProofs> = BTreeMap::new();
    let mut exact_body_deps: BTreeSet<JsName> = BTreeSet::new();
    let mut pure_hasher_memo: BTreeMap<(JsName, u64), bool> = BTreeMap::new();

    for (&map_ty, entry) in maps {
        if !matches!(
            entry.kind,
            NativeCollectionKind::StdHashMap
                | NativeCollectionKind::StdHashSet
                | NativeCollectionKind::HostHashMap
        ) {
            continue;
        }
        let map_items: Vec<(&JsName, SupportedMapItem)> = supported_map_items
            .iter()
            .filter(|(_, info)| info.aux_ty.is_none() && info.map_ty == map_ty)
            .map(|(n, &info)| (n, info))
            .collect();
        if map_items.is_empty() {
            continue;
        }
        let Some(sample_interns) = map_items
            .iter()
            .filter_map(|(name, _)| table.get(*name)?.jir.interns())
            .find(|interns| interns.types.get(map_ty).is_some())
        else {
            continue;
        };
        let Some(map_desc) = sample_interns.types.get(map_ty) else {
            continue;
        };
        let TypeKind::Adt { def, args, .. } = &map_desc.kind else {
            continue;
        };
        let value_clone = map_items
            .iter()
            .find(|(_, info)| info.op == CollectionItemOp::Basic(MapOp::Clone))
            .and_then(|(name, _)| table.get(*name))
            .and_then(|item| {
                resolve_value_clone_plan_with_deps(
                    item,
                    table,
                    live,
                    entry.kind,
                    map_ty,
                    cx,
                    &mut exact_body_deps,
                )
            });

        let (pure_custom_hasher, newtype_key, obj_id_raw_ptr) = if matches!(
            entry.kind,
            NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet
        ) {
            let map_crate_id = def.crate_id;
            let hasher_ty = match entry.kind {
                NativeCollectionKind::StdHashMap => args.get(2).copied(),
                NativeCollectionKind::StdHashSet => args.get(1).copied(),
                NativeCollectionKind::BTreeMap | NativeCollectionKind::HostHashMap => None,
            };
            let pure_custom_hasher = hasher_ty.is_some_and(|h_ty| {
                !map::is_default_random_state(
                    &sample_interns.types,
                    sample_interns,
                    map_crate_id,
                    h_ty,
                ) && prove_pure_custom_hasher(
                    table,
                    funcs,
                    live,
                    cx.heap,
                    map_crate_id,
                    h_ty,
                    &map_items,
                    &sample_interns.types,
                    sample_interns,
                    &mut pure_hasher_memo,
                    &mut exact_body_deps,
                )
            });
            let newtype_key = args.first().copied().and_then(|k_ty| {
                prove_newtype_key(
                    table,
                    funcs,
                    live,
                    cx.heap,
                    core_crate_id,
                    entry.kind,
                    k_ty,
                    &map_items,
                    &sample_interns.types,
                    sample_interns,
                    &mut exact_body_deps,
                )
            });
            let obj_id_raw_ptr = if newtype_key.is_none() {
                args.first()
                    .copied()
                    .and_then(|k_ty| {
                        let k_desc = sample_interns
                            .types
                            .get(sample_interns.types.peeled(k_ty))?;
                        map::ty_is_obj_id_raw_ptr_eligible(&sample_interns.types, k_desc)
                    })
                    .and_then(|pointee_ty| {
                        prove_obj_id_raw_ptr_mode(
                            table,
                            funcs,
                            live,
                            cx,
                            map_ty,
                            pointee_ty,
                            &map_items,
                            supported_map_items,
                        )
                    })
            } else {
                None
            };
            (pure_custom_hasher, newtype_key, obj_id_raw_ptr)
        } else {
            (false, None, None)
        };

        if pure_custom_hasher
            || newtype_key.is_some()
            || value_clone.is_some()
            || obj_id_raw_ptr.is_some()
        {
            proofs.insert(
                map_ty,
                MapProofs {
                    pure_custom_hasher,
                    newtype_key,
                    value_clone,
                    obj_id_raw_ptr,
                    string_key_cap_unobserved: false,
                    btree_values_reuse_slot: false,
                    tier2_values_reuse_slot: false,
                },
            );
        }
    }

    (proofs, exact_body_deps)
}

/// True when `ty` is deeply immutable, drop-free, sized, and contains no `UnsafeCell`, references,
/// raw pointers, function pointers, unions, closures, or managed containers.
fn is_pure_immutable_hasher_ty(
    types: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    depth: u8,
) -> bool {
    if depth >= 8 {
        return false;
    }
    let Some(desc) = types.get(ty) else {
        return false;
    };
    if !desc.layout.is_sized()
        || desc.layout.needs_drop()
        || desc.js.crosses_transparent_union
        || crate::analysis::heap::is_unsafe_cell_descriptor(desc, interns)
    {
        return false;
    }
    if desc.layout.is_zst() {
        return true;
    }
    if desc.candidate() != RepresentationCandidate::None {
        return false;
    }
    match &desc.kind {
        TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Float(_) => true,
        TypeKind::Tuple(elems) => elems
            .iter()
            .all(|&e| is_pure_immutable_hasher_ty(types, interns, e, depth + 1)),
        TypeKind::Array { element, .. } => {
            is_pure_immutable_hasher_ty(types, interns, *element, depth + 1)
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields
            .iter()
            .all(|f| is_pure_immutable_hasher_ty(types, interns, f.ty, depth + 1)),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => variants.iter().all(|v| {
            v.fields
                .iter()
                .all(|f| is_pure_immutable_hasher_ty(types, interns, f.ty, depth + 1))
        }),
        TypeKind::Adt {
            kind: AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        }
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::Slice(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Foreign(_)
        | TypeKind::Opaque => false,
    }
}

fn is_pure_hasher_intrinsic(name: &str) -> bool {
    matches!(
        IntrinsicId::from_name(name),
        IntrinsicId::WrappingArith(_)
            | IntrinsicId::SaturatingArith(_)
            | IntrinsicId::OverflowingArith(_)
            | IntrinsicId::BitOp(_)
            | IntrinsicId::FloatOp(_)
            | IntrinsicId::ThreeWayCompare
            | IntrinsicId::CarryingMulAdd
            | IntrinsicId::SelectUnpredictable
            | IntrinsicId::Likely
            | IntrinsicId::Unlikely
            | IntrinsicId::Assume
            | IntrinsicId::BlackBox
            | IntrinsicId::ColdPath
            | IntrinsicId::SizeOf
            | IntrinsicId::AlignOf
            | IntrinsicId::PrefAlignOf
            | IntrinsicId::SizeOfVal
            | IntrinsicId::AlignOfVal
            | IntrinsicId::MinAlignOfVal
            | IntrinsicId::NeedsDrop
            | IntrinsicId::DiscriminantValue
            | IntrinsicId::VariantCount
            | IntrinsicId::UbChecks
            | IntrinsicId::ContractChecks
            | IntrinsicId::OverflowChecks
            | IntrinsicId::IsValStaticallyKnown
    )
}

fn sig_mentions_any_ty(
    types: &TypeTable,
    sig: &mires_object::jir::semantic::Signature,
    targets: &BTreeSet<TypeId>,
) -> bool {
    let matches_ty = |ty: TypeId| -> bool {
        if targets.contains(&ty) || targets.contains(&types.peeled(ty)) {
            return true;
        }
        if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
            types.get(types.peeled(ty)).map(|d| &d.kind)
        {
            return targets.contains(pointee) || targets.contains(&types.peeled(*pointee));
        }
        false
    };
    matches_ty(sig.result) || sig.arguments.iter().copied().any(matches_ty)
}

fn is_hasher_trait_path(path: &str) -> bool {
    path.contains("BuildHasher>::")
        || path.contains("Hasher>::")
        || path.contains("Hash>::hash")
        || path.ends_with("::make_hash")
        || path.ends_with("::hash_one")
}

fn is_allowed_stdlib_capacity_or_alloc_callee(path: &str, semantic: Option<BodySemantic>) -> bool {
    if matches!(
        semantic,
        Some(BodySemantic::Standard(
            StandardOperation::TypedAlloc
                | StandardOperation::TypedRealloc
                | StandardOperation::TypedDealloc
                | StandardOperation::TypedDeallocRaw
        ))
    ) {
        return true;
    }
    path.ends_with("::capacity_overflow")
        || path.ends_with("::handle_alloc_error")
        || path.contains("::alloc::handle_alloc_error")
        || path.contains("::raw::RawTable")
        || path.contains("::raw::RawTableInner")
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "closed-world custom BuildHasher purity prover requires program tables, shared memo, and exhaustive OpKind walk"
)]
fn prove_pure_custom_hasher<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    map_crate_id: u64,
    hasher_ty: TypeId,
    map_items: &[(&JsName, SupportedMapItem)],
    types: &TypeTable,
    interns: &Interns,
    memo: &mut BTreeMap<(JsName, u64), bool>,
    exact_body_deps: &mut BTreeSet<JsName>,
) -> bool {
    if !is_pure_immutable_hasher_ty(types, interns, hasher_ty, 0) {
        return false;
    }
    let hasher_crate_id = match types.get(types.peeled(hasher_ty)).map(|d| &d.kind) {
        Some(TypeKind::Adt { def, .. }) => Some(def.crate_id),
        _ => None,
    };
    let mut tracked_hasher_tys: BTreeSet<TypeId> =
        BTreeSet::from([hasher_ty, types.peeled(hasher_ty)]);

    // 1. Discover any concrete `Hasher` state type `H` returned by `<S as BuildHasher>::build_hasher`
    //    across `live` so we can verify every `Hasher` / `Default` / `Clone` impl for both `S` and `H`.
    for name in live {
        let Some(item) = table.get(name) else {
            return false;
        };
        if item.kind == ItemKind::Fn
            && !crate::analysis::heap::is_dead_native_hook_item(heap, item)
            && !crate::link::compile::is_weak_getrandom_fallback(item)
            && item.jir.fn_signature().is_none()
        {
            return false;
        }
        let (Some(sig), Some(item_interns)) = (item.jir.fn_signature(), item.jir.interns()) else {
            continue;
        };
        let (_, path) = semantic_ops::item_origin_info(item, item_interns);
        if path.contains("BuildHasher>::build_hasher")
            && sig.arguments.len() == 1
            && sig_mentions_any_ty(&item_interns.types, sig, &tracked_hasher_tys)
        {
            tracked_hasher_tys.insert(sig.result);
            tracked_hasher_tys.insert(item_interns.types.peeled(sig.result));
        }
    }

    // 2. Verify every reachable `live` item implementing `BuildHasher` / `Default` / `Clone` for
    //    `S` or `Hasher` / `Default` for `H`.
    let mut verified_any_hasher_item = false;
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(sig), Some(item_interns)) = (item.jir.fn_signature(), item.jir.interns()) else {
            continue;
        };
        let (_, path) = semantic_ops::item_origin_info(item, item_interns);
        if !sig_mentions_any_ty(&item_interns.types, sig, &tracked_hasher_tys) {
            continue;
        }
        let allowed_mut = if path.contains("BuildHasher>::build_hasher")
            || path.contains("BuildHasher>::hash_one")
            || path.contains("Default>::default")
            || path.contains("Clone>::clone")
            || path.contains("Hasher>::finish")
            || path.ends_with("::make_hash")
        {
            Some(0u64)
        } else if path.contains("Hasher>::write") {
            Some(1u64 << 0)
        } else if path.contains("Hash>::hash") {
            Some(1u64 << 1)
        } else {
            None
        };
        let Some(mask) = allowed_mut else {
            continue;
        };
        if !verify_pure_hasher_func(table, funcs, name, mask, &mut BTreeSet::new(), memo) {
            return false;
        }
        verified_any_hasher_item = true;
    }

    // 3. Walk direct callees of `map_ty`'s methods to catch inlined or closure-captured hasher
    //    calls (e.g. `make_hasher::{closure#0}`, `make_hash`, or inlined `build_hasher`/`write`).
    let mut visited: BTreeSet<JsName> = BTreeSet::new();
    let mut queue: VecDeque<(JsName, Option<MapOp>)> = VecDeque::new();
    for &(name, info) in map_items {
        let CollectionItemOp::Basic(op) = info.op else {
            continue;
        };
        if matches!(
            op,
            MapOp::New
                | MapOp::WithCapacity
                | MapOp::WithHasher
                | MapOp::WithCapacityAndHasher
                | MapOp::FromIter
                | MapOp::Clone
                | MapOp::ContainsKey
                | MapOp::Get
                | MapOp::GetKeyValue
                | MapOp::GetMut
                | MapOp::Insert
                | MapOp::Remove
                | MapOp::RemoveEntry
                | MapOp::Entry
                | MapOp::Reserve
        ) && visited.insert(name.clone())
        {
            queue.push_back((name.clone(), Some(op)));
        }
    }

    while let Some((cur_name, root_op)) = queue.pop_front() {
        let Some(item) = table.get(&cur_name) else {
            return false;
        };
        let Some(item_interns) = item.jir.interns() else {
            return false;
        };
        let Some(Ok(func_entry)) = funcs.get(&cur_name) else {
            return false;
        };
        let func = func_entry.borrow();
        let (_, cur_path) = semantic_ops::item_origin_info(item, item_interns);
        let cur_is_strict_ctor_or_hash = matches!(
            root_op,
            Some(MapOp::New | MapOp::WithHasher | MapOp::WithCapacityAndHasher)
        ) || is_hasher_trait_path(cur_path);

        let reachable_blocks = normal_reachable_blocks(func);
        for (bb_idx, block) in func.blocks.iter().enumerate() {
            if !reachable_blocks[bb_idx] {
                continue;
            }
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Host { .. } => return false,
                    OpKind::Call {
                        callee:
                            RCallee::Indirect { .. }
                            | RCallee::Virtual { .. }
                            | RCallee::Foreign { .. }
                            | RCallee::Runtime { .. },
                        ..
                    } => return false,
                    OpKind::Call {
                        callee: RCallee::Nop,
                        ..
                    } => {}
                    OpKind::Assert { .. } if cur_is_strict_ctor_or_hash => return false,
                    OpKind::Const(ConstTree::Global { .. }) if cur_is_strict_ctor_or_hash => {
                        // A `Global` constant inside a strict hasher/constructor function is only
                        // safe when verified by `verify_pure_hasher_func` (checked below).
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } => {
                        let Some(callee_str) = item_interns.str(*link_name) else {
                            return false;
                        };
                        let callee_name = JsName::new(callee_str.to_owned());
                        let Some(callee_item) = table.get(&callee_name) else {
                            return false;
                        };
                        let callee_sem = callee_item.jir.semantic();
                        if matches!(callee_sem, Some(BodySemantic::DropGlue { .. })) {
                            continue;
                        }
                        if matches!(callee_sem, Some(BodySemantic::PanicImpl)) {
                            return false;
                        }
                        let Some(callee_interns) = callee_item.jir.interns() else {
                            return false;
                        };
                        let (_, callee_path) =
                            semantic_ops::item_origin_info(callee_item, callee_interns);
                        if is_allowed_stdlib_capacity_or_alloc_callee(callee_path, callee_sem) {
                            continue;
                        }
                        let callee_sig = callee_item.jir.fn_signature();
                        let mentions_hasher = callee_sig.is_some_and(|sig| {
                            sig_mentions_any_ty(&callee_interns.types, sig, &tracked_hasher_tys)
                        });
                        if is_hasher_trait_path(callee_path) || mentions_hasher {
                            let mask = if callee_path.contains("Hasher>::write") {
                                1u64 << 0
                            } else if callee_path.contains("Hash>::hash") {
                                1u64 << 1
                            } else {
                                0u64
                            };
                            if !verify_pure_hasher_func(
                                table,
                                funcs,
                                &callee_name,
                                mask,
                                &mut BTreeSet::new(),
                                memo,
                            ) {
                                return false;
                            }
                            verified_any_hasher_item = true;
                            continue;
                        }
                        let callee_crate = callee_item
                            .jir
                            .body_item_id()
                            .map(|id| id.definition.crate_id);
                        // Descend into `std`/`hashbrown` wrappers and closures that may forward
                        // `&self.hash_builder` (e.g. `hashbrown::HashMap::*`, `make_hasher`).
                        let is_internal_map_helper = callee_crate == Some(map_crate_id)
                            || callee_path.contains("hash_map::")
                            || callee_path.contains("hash_set::")
                            || callee_path.contains("hashbrown::");
                        if is_internal_map_helper {
                            if visited.insert(callee_name.clone()) {
                                queue.push_back((callee_name, None));
                            }
                        } else if hasher_crate_id.is_some() && callee_crate == hasher_crate_id {
                            // Any direct call into the custom hasher's defining crate must be pure.
                            if !verify_pure_hasher_func(
                                table,
                                funcs,
                                &callee_name,
                                0,
                                &mut BTreeSet::new(),
                                memo,
                            ) {
                                return false;
                            }
                            verified_any_hasher_item = true;
                        }
                    }
                    OpKind::NativeRc(_) => return false,
                    OpKind::NativeVec(_) => return false,
                    OpKind::SoaVec(_) => return false,
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => {}
                }
            }
            if cur_is_strict_ctor_or_hash && matches!(block.term, RTerm::Throw(_)) {
                return false;
            }
        }

        // If `make_hash` or an inline hasher constructor was reached directly, also check it for
        // non-local static writes and purity when no out-of-line hasher items exist.
        if cur_is_strict_ctor_or_hash
            && !verify_pure_hasher_func(table, funcs, &cur_name, 0, &mut BTreeSet::new(), memo)
        {
            return false;
        }
    }

    // If all hasher methods were completely inlined into the map methods themselves (zero
    // out-of-line `BuildHasher`/`Hasher`/`make_hash` items found), require every inspected map
    // method to be free of any `Global` write / atomic / `PanicImpl` (already checked for
    // `Host`/`Indirect`/`Virtual`/`PanicImpl` above) — additionally check no `Global` pointer
    // feeds any write in the inspected methods.
    if !verified_any_hasher_item {
        for name in &visited {
            let Some(Ok(func_entry)) = funcs.get(name) else {
                return false;
            };
            let func = func_entry.borrow();
            if func_may_write_global_or_panic_inline(func) {
                return false;
            }
        }
    }

    exact_body_deps.extend(visited);
    for ((fn_name, _), &ok) in memo.iter() {
        if ok {
            exact_body_deps.insert(fn_name.clone());
        }
    }
    true
}

fn func_may_write_global_or_panic_inline(func: &Func) -> bool {
    let mut from_global = vec![false; func.values.len()];
    for _ in 0..8 {
        let mut changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                if from_global[res.0 as usize] {
                    continue;
                }
                let marks = match &op.kind {
                    OpKind::Const(ConstTree::Global { .. }) => true,
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast { v: s, .. }
                    | OpKind::Deref(s)
                    | OpKind::Field { base: s, .. }
                    | OpKind::SliceView { ptr: s, .. } => from_global[s.0 as usize],
                    OpKind::BorrowView {
                        root: Root::Value(s),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(s),
                        ..
                    } => from_global[s.0 as usize],
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        ..
                    } => from_global[l.0 as usize],
                    OpKind::NativeRc(rc) => {
                        let mut any_global = false;
                        rc.for_each_use(|u| {
                            if from_global[u.0 as usize] {
                                any_global = true;
                            }
                        });
                        any_global
                    }
                    OpKind::NativeVec(nv) => {
                        let mut any_global = false;
                        nv.action.for_each_use(|u| {
                            if from_global[u.0 as usize] {
                                any_global = true;
                            }
                        });
                        any_global
                    }
                    OpKind::SoaVec(soa) => {
                        let mut any_global = false;
                        soa.action.for_each_use(|u| {
                            if from_global[u.0 as usize] {
                                any_global = true;
                            }
                        });
                        any_global
                    }
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => false,
                };
                if marks {
                    from_global[res.0 as usize] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    for block in &func.blocks {
        if matches!(block.term, RTerm::Throw(_)) {
            return true;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::StoreThrough { ptr, .. }
                | OpKind::SetField { base: ptr, .. }
                | OpKind::SetDiscriminant { base: ptr, .. }
                    if from_global[ptr.0 as usize] =>
                {
                    return true;
                }
                OpKind::Intrinsic { name: _, args, .. }
                    if args.iter().any(|a| from_global[a.0 as usize]) =>
                {
                    return true;
                }
                OpKind::NativeRc(rc) if rc.effects().is_effect_barrier() => {
                    return true;
                }
                OpKind::NativeVec(nv) if nv.effects().is_effect_barrier() => {
                    return true;
                }
                OpKind::SoaVec(soa) if soa.effects().is_effect_barrier() => {
                    return true;
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    false
}

/// Strictly verifies that `name` (with `allowed_mut_params` bitmask naming which `&mut` parameter
/// slots point exclusively to caller-owned local hasher state) is pure, non-panicking, non-host,
/// non-recursive, writes ONLY to local cells / `allowed_mut_params`, and provably terminates.
fn verify_pure_hasher_func<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    name: &JsName,
    allowed_mut_params: u64,
    visiting: &mut BTreeSet<(JsName, u64)>,
    memo: &mut BTreeMap<(JsName, u64), bool>,
) -> bool {
    let key = (name.clone(), allowed_mut_params);
    if let Some(&cached) = memo.get(&key) {
        return cached;
    }
    if !visiting.insert(key.clone()) {
        // Recursion fails closed for termination.
        return false;
    }
    let result =
        verify_pure_hasher_func_inner(table, funcs, name, allowed_mut_params, visiting, memo);
    visiting.remove(&key);
    memo.insert(key, result);
    result
}

fn verify_pure_hasher_func_inner<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    name: &JsName,
    allowed_mut_params: u64,
    visiting: &mut BTreeSet<(JsName, u64)>,
    memo: &mut BTreeMap<(JsName, u64), bool>,
) -> bool {
    let Some(item) = table.get(name) else {
        return false;
    };
    if matches!(item.jir.semantic(), Some(BodySemantic::PanicImpl)) {
        return false;
    }
    let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) else {
        return false;
    };
    let (_, path) = semantic_ops::item_origin_info(item, interns);
    if path.contains("::panicking::") {
        return false;
    }
    let Some(Ok(func_entry)) = funcs.get(name) else {
        return false;
    };
    let func = func_entry.borrow();

    // Prove termination on normal CFG paths: either acyclic or every loop header has a verified
    // monotonic counter.
    if !cfg_provably_terminates(func) {
        return false;
    }

    let reachable_blocks = normal_reachable_blocks(func);

    // Track values pointing solely into function-local `CellAlloc`s or `allowed_mut_params`.
    let mut local_mut_vals = vec![false; func.values.len()];
    if let Some(entry) = func.blocks.get(RBlockId(0)) {
        for (idx, &param) in entry.params.iter().enumerate() {
            if idx < 64 && (allowed_mut_params & (1u64 << idx)) != 0 {
                let is_mut_ref = sig.arguments.get(idx).is_some_and(|&ty| {
                    matches!(
                        interns.types.get(interns.types.peeled(ty)).map(|d| &d.kind),
                        Some(TypeKind::Reference { mutable: true, .. })
                    )
                });
                if is_mut_ref {
                    local_mut_vals[param.0 as usize] = true;
                }
            }
        }
    }
    for _ in 0..8 {
        let mut changed = false;
        for (bb_idx, block) in func.blocks.iter().enumerate() {
            if !reachable_blocks[bb_idx] {
                continue;
            }
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                if local_mut_vals[res.0 as usize] {
                    continue;
                }
                let is_local = match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Cell(_),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(_),
                        ..
                    } => true,
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast { v: s, .. }
                    | OpKind::SliceView { ptr: s, .. } => local_mut_vals[s.0 as usize],
                    OpKind::BorrowView {
                        root: Root::Value(s),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(s),
                        path,
                        ..
                    } => {
                        // A projection starting with `Deref` or field/index on a local mutable ref
                        // stays inside that local root only when there is no second `Deref`
                        // hopping into external memory.
                        local_mut_vals[s.0 as usize]
                            && path.iter().filter(|p| matches!(p, Proj::Deref)).count() <= 1
                    }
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
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => false,
                };
                if is_local {
                    local_mut_vals[res.0 as usize] = true;
                    changed = true;
                }
            }
            for (target, args) in block.term.edges() {
                for (i, &arg) in args.iter().enumerate() {
                    if let Some(&param) = func.blocks[target].params.get(i) {
                        if !local_mut_vals[param.0 as usize] && local_mut_vals[arg.0 as usize] {
                            // Only propagate across block params when EVERY incoming edge passes
                            // a local mut val; handled conservatively by skipping multi-pred merge
                            // propagation here unless single-use.
                            let _ = param;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    for (bb_idx, block) in func.blocks.iter().enumerate() {
        if !reachable_blocks[bb_idx] {
            continue;
        }
        match &block.term {
            RTerm::Goto(_)
            | RTerm::Switch { .. }
            | RTerm::Return(_)
            | RTerm::Unreachable
            | RTerm::Invoke { .. } => {}
            RTerm::Throw(_) => return false,
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Host { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_) => return false,
                OpKind::StoreThrough { ptr, .. }
                | OpKind::SetField { base: ptr, .. }
                | OpKind::SetDiscriminant { base: ptr, .. } => {
                    if !local_mut_vals[ptr.0 as usize] {
                        return false;
                    }
                }
                OpKind::Intrinsic { name, .. } => {
                    let Some(iname) = interns.str(*name) else {
                        return false;
                    };
                    if !is_pure_hasher_intrinsic(iname) {
                        return false;
                    }
                }
                OpKind::Drop { glue, .. } => match glue {
                    DropGlue::None => {}
                    DropGlue::Direct(target) => {
                        let Some(glue_str) = interns.str(target.link_name) else {
                            return false;
                        };
                        let glue_name = JsName::new(glue_str.to_owned());
                        if !verify_pure_hasher_func(table, funcs, &glue_name, 1, visiting, memo) {
                            return false;
                        }
                    }
                    DropGlue::Dynamic => return false,
                },
                OpKind::Call { callee, args, .. } => match callee {
                    RCallee::Direct { link_name, .. } => {
                        let Some(callee_str) = interns.str(*link_name) else {
                            return false;
                        };
                        let callee_name = JsName::new(callee_str.to_owned());
                        let mut callee_mut_mask = 0u64;
                        for (idx, &arg) in args.iter().enumerate() {
                            if idx < 64 && local_mut_vals[arg.0 as usize] {
                                callee_mut_mask |= 1u64 << idx;
                            }
                        }
                        if !verify_pure_hasher_func(
                            table,
                            funcs,
                            &callee_name,
                            callee_mut_mask,
                            visiting,
                            memo,
                        ) {
                            return false;
                        }
                    }
                    RCallee::Nop => {}
                    RCallee::Indirect { .. }
                    | RCallee::Virtual { .. }
                    | RCallee::Foreign { .. }
                    | RCallee::Runtime { .. } => return false,
                },
                OpKind::Binary {
                    op: BinaryOp::Div | BinaryOp::Rem,
                    r,
                    ..
                } => {
                    // Reject potentially-panicking division/remainder unless divisor is non-zero const.
                    let is_nonzero_const = func.blocks.iter().any(|b| {
                        b.all_ops().any(|def_op| {
                            def_op.result == Some(*r)
                                && matches!(
                                    def_op.kind,
                                    OpKind::Const(ConstTree::Scalar { bits, .. }) if bits != 0
                                )
                        })
                    });
                    if !is_nonzero_const {
                        return false;
                    }
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::NativeMap(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }

    true
}

fn normal_succs(term: &RTerm) -> Vec<usize> {
    let mut v = Vec::new();
    match term {
        RTerm::Goto(t) => v.push(t.block.0 as usize),
        RTerm::Switch { cases, default, .. } => {
            for c in cases {
                v.push(c.target.block.0 as usize);
            }
            v.push(default.block.0 as usize);
        }
        RTerm::Invoke { normal, .. } => v.push(normal.block.0 as usize),
        RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
    }
    v
}

fn normal_reachable_blocks(func: &Func) -> Vec<bool> {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    if n == 0 {
        return visited;
    }
    let mut stack = vec![0usize];
    visited[0] = true;
    while let Some(u) = stack.pop() {
        for v in normal_succs(&func.blocks[RBlockId(u as u32)].term) {
            if v < n && !visited[v] {
                visited[v] = true;
                stack.push(v);
            }
        }
    }
    visited
}

/// Proves CFG termination on normal control-flow paths: returns `true` for any DAG, or for simple
/// natural loops whose header has a monotonically advancing induction variable compared against a
/// loop-invariant bound.
fn cfg_provably_terminates(func: &Func) -> bool {
    let n = func.blocks.len();
    if n == 0 {
        return true;
    }
    // 3-color iterative DFS to detect backedges `(tail -> header)`.
    let mut color = vec![0u8; n]; // 0 = unvisited, 1 = on-stack, 2 = done
    let mut backedges: Vec<(RBlockId, RBlockId)> = Vec::new();
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    color[0] = 1;
    let succs: Vec<Vec<usize>> = func.blocks.iter().map(|b| normal_succs(&b.term)).collect();
    while let Some((u, next_i)) = stack.last_mut() {
        let cur = *u;
        if *next_i < succs[cur].len() {
            let v = succs[cur][*next_i];
            *next_i += 1;
            if color[v] == 0 {
                color[v] = 1;
                stack.push((v, 0));
            } else if color[v] == 1 {
                backedges.push((RBlockId(cur as u32), RBlockId(v as u32)));
            }
        } else {
            color[cur] = 2;
            stack.pop();
        }
    }
    if backedges.is_empty() {
        return true;
    }

    // Group backedges by header and check each header has a single-step monotonic induction var.
    let mut by_header: BTreeMap<RBlockId, Vec<RBlockId>> = BTreeMap::new();
    for (tail, header) in backedges {
        by_header.entry(header).or_default().push(tail);
    }

    let mut const_ints: BTreeMap<ValueId, u128> = BTreeMap::new();
    let mut def_op: BTreeMap<ValueId, &OpKind> = BTreeMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                def_op.insert(res, &op.kind);
                if let OpKind::Const(ConstTree::Scalar { bits, .. }) = op.kind {
                    const_ints.insert(res, bits);
                }
            }
        }
    }

    for (header, tails) in by_header {
        let header_block = &func.blocks[header];
        let RTerm::Switch { scrut, .. } = header_block.term else {
            return false;
        };
        let Some(OpKind::Binary {
            op: cmp_op,
            l: cmp_lhs,
            r: cmp_rhs,
            ..
        }) = def_op.get(&scrut).copied()
        else {
            return false;
        };
        if !matches!(
            cmp_op,
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge | BinaryOp::Ne | BinaryOp::Eq
        ) {
            return false;
        }
        let header_has_iv = header_block.params.iter().enumerate().any(|(p_idx, &iv)| {
            let compared = *cmp_lhs == iv || *cmp_rhs == iv;
            if !compared {
                return false;
            }
            // Every backedge into `header` must pass `iv + 1` (Add/AddUnchecked) or `iv - c`
            // (Sub/SubUnchecked, c >= 1).
            tails.iter().all(|&tail| {
                let mut found_edge = false;
                let mut all_ok = true;
                func.blocks[tail].term.for_each_target(|t| {
                    if t.block == header {
                        found_edge = true;
                        let stepped_ok = t.args.get(p_idx).is_some_and(|&arg| {
                            matches!(
                                def_op.get(&arg).copied(),
                                Some(OpKind::Binary {
                                    op: BinaryOp::Add | BinaryOp::AddUnchecked,
                                    l,
                                    r,
                                    ..
                                }) if (*l == iv && const_ints.get(r) == Some(&1))
                                    || (*r == iv && const_ints.get(l) == Some(&1))
                            ) || matches!(
                                def_op.get(&arg).copied(),
                                Some(OpKind::Binary {
                                    op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                                    l,
                                    r,
                                    ..
                                }) if *l == iv && const_ints.get(r).is_some_and(|&c| c >= 1)
                            )
                        });
                        if !stepped_ok {
                            all_ok = false;
                        }
                    }
                });
                found_edge && all_ok
            })
        });
        if !header_has_iv {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NewtypeSym {
    Unknown,
    ArgRef(usize),
    ArgVal(usize),
    InnerRef(usize),
    InnerVal(usize),
    HasherRef,
    EqResult { negated: bool },
}

fn ref_pointee_eq(types: &TypeTable, ty: TypeId, target: TypeId) -> bool {
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false
        }) if *pointee == target || types.peeled(*pointee) == types.peeled(target)
    )
}

fn mut_ref_ty(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { mutable: true, .. })
    )
}

fn single_non_zst_field_idx(types: &TypeTable, ty: TypeId, inner_ty: TypeId) -> Option<u32> {
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &types.get(ty)?.kind
    else {
        return None;
    };
    let mut found = None;
    for (idx, field) in fields.iter().enumerate() {
        if types.is_zst(field.ty) {
            continue;
        }
        if field.ty != inner_ty || found.is_some() {
            return None;
        }
        found = Some(u32::try_from(idx).ok()?);
    }
    found
}

fn func_is_pure_acyclic_newtype_body(func: &Func) -> bool {
    if !cfg_is_acyclic(func) {
        return false;
    }
    let reachable = normal_reachable_blocks(func);
    for (bb_idx, block) in func.blocks.iter().enumerate() {
        if !reachable[bb_idx] {
            continue;
        }
        if !matches!(
            block.term,
            RTerm::Goto(_)
                | RTerm::Switch { .. }
                | RTerm::Return(_)
                | RTerm::Unreachable
                | RTerm::Invoke { .. }
        ) {
            return false;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Host { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::StoreThrough { .. }
                | OpKind::SetField { .. }
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellStore { .. }
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_) => return false,
                OpKind::Drop { glue, .. } if *glue != DropGlue::None => return false,
                OpKind::Call {
                    callee:
                        RCallee::Indirect { .. }
                        | RCallee::Virtual { .. }
                        | RCallee::Foreign { .. }
                        | RCallee::Runtime { .. },
                    ..
                } => return false,
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Drop { .. }
                | OpKind::NativeMap(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    true
}

fn cfg_is_acyclic(func: &Func) -> bool {
    let n = func.blocks.len();
    if n == 0 {
        return true;
    }
    let mut color = vec![0u8; n];
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    color[0] = 1;
    let succs: Vec<Vec<usize>> = func.blocks.iter().map(|b| normal_succs(&b.term)).collect();
    while let Some((u, next_i)) = stack.last_mut() {
        let cur = *u;
        if *next_i < succs[cur].len() {
            let v = succs[cur][*next_i];
            *next_i += 1;
            if color[v] == 0 {
                color[v] = 1;
                stack.push((v, 0));
            } else if color[v] == 1 {
                return false;
            }
        } else {
            color[cur] = 2;
            stack.pop();
        }
    }
    true
}

fn propagate_newtype_step(
    op: &Op,
    sym: &[NewtypeSym],
    inner_field_idx: u32,
    is_transparent: bool,
) -> Option<NewtypeSym> {
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) => match sym[s.0 as usize] {
            NewtypeSym::Unknown => None,
            other @ (NewtypeSym::ArgRef(_)
            | NewtypeSym::ArgVal(_)
            | NewtypeSym::InnerRef(_)
            | NewtypeSym::InnerVal(_)
            | NewtypeSym::HasherRef
            | NewtypeSym::EqResult { .. }) => Some(other),
        },
        OpKind::Deref(s) => match sym[s.0 as usize] {
            NewtypeSym::ArgRef(i) => {
                if is_transparent {
                    Some(NewtypeSym::InnerVal(i))
                } else {
                    Some(NewtypeSym::ArgVal(i))
                }
            }
            NewtypeSym::InnerRef(i) => Some(NewtypeSym::InnerVal(i)),
            NewtypeSym::Unknown
            | NewtypeSym::ArgVal(_)
            | NewtypeSym::InnerVal(_)
            | NewtypeSym::HasherRef
            | NewtypeSym::EqResult { .. } => None,
        },
        OpKind::Field { base, field, .. } if *field == inner_field_idx => {
            match sym[base.0 as usize] {
                NewtypeSym::ArgVal(i) | NewtypeSym::ArgRef(i) => Some(NewtypeSym::InnerVal(i)),
                NewtypeSym::Unknown
                | NewtypeSym::InnerRef(_)
                | NewtypeSym::InnerVal(_)
                | NewtypeSym::HasherRef
                | NewtypeSym::EqResult { .. } => None,
            }
        }
        OpKind::BorrowView {
            root: Root::Value(s),
            path,
            ..
        } => match (sym[s.0 as usize], path.as_slice()) {
            (NewtypeSym::ArgRef(i), [Proj::Deref]) => Some(NewtypeSym::ArgRef(i)),
            (NewtypeSym::InnerRef(i), [Proj::Deref]) => Some(NewtypeSym::InnerRef(i)),
            (NewtypeSym::HasherRef, [Proj::Deref]) => Some(NewtypeSym::HasherRef),
            (NewtypeSym::ArgRef(i), [Proj::Deref, Proj::Field { field, .. }])
                if *field == inner_field_idx =>
            {
                Some(NewtypeSym::InnerRef(i))
            }
            (NewtypeSym::ArgVal(i), [Proj::Field { field, .. }]) if *field == inner_field_idx => {
                Some(NewtypeSym::InnerRef(i))
            }
            _ => None,
        },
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
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::StoreThrough { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::Call { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => None,
    }
}

fn is_standard_inner_eq_callee(
    table: &BTreeMap<JsName, LinkItem>,
    callee_name: &str,
    inner_ty: TypeId,
) -> Option<bool> {
    let item = table.get(callee_name)?;
    let interns = item.jir.interns()?;
    if matches!(
        item.jir.semantic(),
        Some(BodySemantic::Standard(
            StandardOperation::StrEq | StandardOperation::BstrEq
        ))
    ) {
        return Some(false);
    }
    let sig = item.jir.fn_signature()?;
    if sig.arguments.len() != 2 {
        return None;
    }
    if !ref_pointee_eq(&interns.types, sig.arguments[0], inner_ty)
        || !ref_pointee_eq(&interns.types, sig.arguments[1], inner_ty)
    {
        return None;
    }
    let (_, path) = semantic_ops::item_origin_info(item, interns);
    let is_std = path.starts_with("<core::")
        || path.starts_with("<alloc::")
        || path.starts_with("<std::")
        || path.starts_with("<str as ")
        || path.starts_with("<&str as ")
        || path.starts_with("core::")
        || path.starts_with("alloc::")
        || path.starts_with("std::");
    if !is_std || !path.contains("PartialEq") {
        return None;
    }
    if path.ends_with("::eq") {
        Some(false)
    } else if path.ends_with("::ne") {
        Some(true)
    } else {
        None
    }
}

fn verify_forwarding_eq(
    table: &BTreeMap<JsName, LinkItem>,
    func: &Func,
    interns: &Interns,
    inner_ty: TypeId,
    inner_field_idx: u32,
    is_transparent: bool,
    expect_ne: bool,
) -> bool {
    if !func_is_pure_acyclic_newtype_body(func) {
        return false;
    }
    let Some(entry) = func.blocks.get(RBlockId(0)) else {
        return false;
    };
    if entry.params.len() != 2 {
        return false;
    }
    let mut sym = vec![NewtypeSym::Unknown; func.values.len()];
    sym[entry.params[0].0 as usize] = NewtypeSym::ArgRef(0);
    sym[entry.params[1].0 as usize] = NewtypeSym::ArgRef(1);

    for _ in 0..8 {
        let mut changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                if sym[res.0 as usize] != NewtypeSym::Unknown {
                    continue;
                }
                let next = match &op.kind {
                    OpKind::Binary {
                        op: bin @ (BinaryOp::Eq | BinaryOp::Ne),
                        l,
                        r,
                        ..
                    } => {
                        let pair = (sym[l.0 as usize], sym[r.0 as usize]);
                        let matched = matches!(
                            pair,
                            (NewtypeSym::InnerVal(0), NewtypeSym::InnerVal(1))
                                | (NewtypeSym::InnerVal(1), NewtypeSym::InnerVal(0))
                        );
                        matched.then_some(NewtypeSym::EqResult {
                            negated: *bin == BinaryOp::Ne,
                        })
                    }
                    OpKind::Unary {
                        op: UnaryOp::Not,
                        v,
                        ..
                    } => match sym[v.0 as usize] {
                        NewtypeSym::EqResult { negated } => {
                            Some(NewtypeSym::EqResult { negated: !negated })
                        }
                        NewtypeSym::Unknown
                        | NewtypeSym::ArgRef(_)
                        | NewtypeSym::ArgVal(_)
                        | NewtypeSym::InnerRef(_)
                        | NewtypeSym::InnerVal(_)
                        | NewtypeSym::HasherRef => None,
                    },
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } => {
                        let Some(callee_str) = interns.str(*link_name) else {
                            return false;
                        };
                        let Some(callee_ne) =
                            is_standard_inner_eq_callee(table, callee_str, inner_ty)
                        else {
                            return false;
                        };
                        if args.len() != 2 {
                            return false;
                        }
                        let a0 = sym[args[0].0 as usize];
                        let a1 = sym[args[1].0 as usize];
                        let args_match = matches!(
                            (a0, a1),
                            (NewtypeSym::InnerRef(0), NewtypeSym::InnerRef(1))
                                | (NewtypeSym::InnerRef(1), NewtypeSym::InnerRef(0))
                        ) || (is_transparent
                            && matches!(
                                (a0, a1),
                                (NewtypeSym::ArgRef(0), NewtypeSym::ArgRef(1))
                                    | (NewtypeSym::ArgRef(1), NewtypeSym::ArgRef(0))
                            ));
                        args_match.then_some(NewtypeSym::EqResult { negated: callee_ne })
                    }
                    OpKind::Intrinsic { .. } => return false,
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => {
                        propagate_newtype_step(op, &sym, inner_field_idx, is_transparent)
                    }
                };
                if let Some(val) = next {
                    sym[res.0 as usize] = val;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let reachable = normal_reachable_blocks(func);
    let mut saw_return = false;
    for (bb_idx, block) in func.blocks.iter().enumerate() {
        if !reachable[bb_idx] {
            continue;
        }
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                ..
            } = &op.kind
            {
                let Some(callee_str) = interns.str(*link_name) else {
                    return false;
                };
                if is_standard_inner_eq_callee(table, callee_str, inner_ty).is_none() {
                    return false;
                }
            }
        }
        if let RTerm::Return(ret) = block.term {
            let Some(v) = ret else {
                return false;
            };
            if sym[v.0 as usize] != (NewtypeSym::EqResult { negated: expect_ne }) {
                return false;
            }
            saw_return = true;
        }
    }
    saw_return
}

fn is_standard_inner_hash_call(
    table: &BTreeMap<JsName, LinkItem>,
    callee_name: &str,
    inner_ty: TypeId,
    types: &TypeTable,
) -> Option<bool> {
    // Returns `Some(true)` for `<Inner as Hash>::hash(&Inner, &mut H)` and `Some(false)` for
    // inlined `Hasher::write_*(&mut H, Inner)` matching `inner_ty`.
    let item = table.get(callee_name)?;
    let interns = item.jir.interns()?;
    let sig = item.jir.fn_signature()?;
    let (_, path) = semantic_ops::item_origin_info(item, interns);
    if sig.arguments.len() != 2 {
        return None;
    }
    if path.contains("Hash>::hash")
        && ref_pointee_eq(&interns.types, sig.arguments[0], inner_ty)
        && mut_ref_ty(&interns.types, sig.arguments[1])
    {
        return Some(true);
    }
    if path.contains("Hasher>::write") && mut_ref_ty(&interns.types, sig.arguments[0]) {
        let method = path.rsplit("::").next()?;
        let inner_kind = &types.get(inner_ty)?.kind;
        let expected_write = match inner_kind {
            TypeKind::Bool => method == "write_u8",
            TypeKind::Char => method == "write_u32",
            TypeKind::Integer {
                signed: false,
                width,
            } => match width {
                mires_object::jir::types::IntWidth::W8 => method == "write_u8",
                mires_object::jir::types::IntWidth::W16 => method == "write_u16",
                mires_object::jir::types::IntWidth::W32 => {
                    method == "write_u32" || method == "write_usize"
                }
                mires_object::jir::types::IntWidth::W64 => method == "write_u64",
                mires_object::jir::types::IntWidth::W128 => false,
            },
            TypeKind::Integer {
                signed: true,
                width,
            } => match width {
                mires_object::jir::types::IntWidth::W8 => method == "write_i8",
                mires_object::jir::types::IntWidth::W16 => method == "write_i16",
                mires_object::jir::types::IntWidth::W32 => {
                    method == "write_i32" || method == "write_isize"
                }
                mires_object::jir::types::IntWidth::W64 => method == "write_i64",
                mires_object::jir::types::IntWidth::W128 => false,
            },
            TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::Str
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Tuple(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::Adt { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::Dynamic { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Foreign(_)
            | TypeKind::Opaque => false,
        };
        if expected_write {
            return Some(false);
        }
    }
    None
}

fn verify_forwarding_hash(
    table: &BTreeMap<JsName, LinkItem>,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    inner_ty: TypeId,
    inner_field_idx: u32,
    is_transparent: bool,
) -> bool {
    if !func_is_pure_acyclic_newtype_body(func) {
        return false;
    }
    let Some(entry) = func.blocks.get(RBlockId(0)) else {
        return false;
    };
    if entry.params.len() != 2 {
        return false;
    }
    let inner_is_bool_or_char = matches!(
        types.get(inner_ty).map(|d| &d.kind),
        Some(TypeKind::Bool | TypeKind::Char)
    );
    let mut sym = vec![NewtypeSym::Unknown; func.values.len()];
    sym[entry.params[0].0 as usize] = NewtypeSym::ArgRef(0);
    sym[entry.params[1].0 as usize] = NewtypeSym::HasherRef;

    for _ in 0..8 {
        let mut changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                if sym[res.0 as usize] != NewtypeSym::Unknown {
                    continue;
                }
                let next = match &op.kind {
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v,
                        ..
                    } if inner_is_bool_or_char && sym[v.0 as usize] == NewtypeSym::InnerVal(0) => {
                        Some(NewtypeSym::InnerVal(0))
                    }
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => {
                        propagate_newtype_step(op, &sym, inner_field_idx, is_transparent)
                    }
                };
                if let Some(val) = next {
                    sym[res.0 as usize] = val;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let reachable = normal_reachable_blocks(func);
    let mut hash_calls = 0usize;
    for (bb_idx, block) in func.blocks.iter().enumerate() {
        if !reachable[bb_idx] {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Intrinsic { .. } => return false,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    ..
                } => {
                    let Some(callee_str) = interns.str(*link_name) else {
                        return false;
                    };
                    let Some(is_hash_trait) =
                        is_standard_inner_hash_call(table, callee_str, inner_ty, types)
                    else {
                        return false;
                    };
                    if args.len() != 2 {
                        return false;
                    }
                    let args_ok = if is_hash_trait {
                        (sym[args[0].0 as usize] == NewtypeSym::InnerRef(0)
                            || (is_transparent && sym[args[0].0 as usize] == NewtypeSym::ArgRef(0)))
                            && sym[args[1].0 as usize] == NewtypeSym::HasherRef
                    } else {
                        sym[args[0].0 as usize] == NewtypeSym::HasherRef
                            && sym[args[1].0 as usize] == NewtypeSym::InnerVal(0)
                    };
                    if !args_ok {
                        return false;
                    }
                    hash_calls += 1;
                }
                OpKind::NativeRc(_) => return false,
                OpKind::NativeVec(_) => return false,
                OpKind::SoaVec(_) => return false,
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    hash_calls == 1
}

fn verify_forwarding_borrow(
    table: &BTreeMap<JsName, LinkItem>,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    nt: &NewtypeKeyLayout,
    inner_field_idx: u32,
    result_ty: TypeId,
) -> bool {
    let outer_ty = nt.outer_ty;
    let inner_ty = nt.inner_ty;
    let is_transparent = nt.wrapper_prop.is_none();
    if !func_is_pure_acyclic_newtype_body(func) {
        return false;
    }
    let Some(entry) = func.blocks.get(RBlockId(0)) else {
        return false;
    };
    if entry.params.len() != 1 {
        return false;
    }
    let returns_outer_ref = ref_pointee_eq(types, result_ty, outer_ty);
    let returns_inner_ref = ref_pointee_eq(types, result_ty, inner_ty);
    let returns_str_ref = matches!(
        types.get(types.peeled(result_ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false
        }) if types
            .get(types.peeled(*pointee))
            .is_some_and(|p| p.kind == TypeKind::Str)
    ) && types
        .get(inner_ty)
        .is_some_and(|d| d.candidate() == RepresentationCandidate::String);
    if !returns_outer_ref && !returns_inner_ref && !returns_str_ref {
        return false;
    }

    let mut sym = vec![NewtypeSym::Unknown; func.values.len()];
    sym[entry.params[0].0 as usize] = NewtypeSym::ArgRef(0);
    let mut str_ref_vals = vec![false; func.values.len()];

    for _ in 0..8 {
        let mut changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                if returns_str_ref && !str_ref_vals[res.0 as usize] {
                    let produces_str = match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) => str_ref_vals[s.0 as usize],
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            args,
                            ..
                        } if args.len() == 1
                            && (sym[args[0].0 as usize] == NewtypeSym::InnerRef(0)
                                || (is_transparent
                                    && sym[args[0].0 as usize] == NewtypeSym::ArgRef(0))) =>
                        {
                            interns.str(*link_name).is_some_and(|s| {
                                table.get(s).is_some_and(|callee_item| {
                                    matches!(
                                        callee_item.jir.semantic(),
                                        Some(BodySemantic::Standard(
                                            StandardOperation::StringAsStr
                                                | StandardOperation::NativeStrAsStr
                                        ))
                                    )
                                })
                            })
                        }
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
                        | OpKind::BorrowView { .. }
                        | OpKind::RawView { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Cast { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => false,
                    };
                    if produces_str {
                        str_ref_vals[res.0 as usize] = true;
                        changed = true;
                        continue;
                    }
                }
                if sym[res.0 as usize] != NewtypeSym::Unknown {
                    continue;
                }
                if let Some(val) = propagate_newtype_step(op, &sym, inner_field_idx, is_transparent)
                {
                    sym[res.0 as usize] = val;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let reachable = normal_reachable_blocks(func);
    let mut saw_return = false;
    for (bb_idx, block) in func.blocks.iter().enumerate() {
        if !reachable[bb_idx] {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Intrinsic { .. } => return false,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => {
                    if !returns_str_ref {
                        return false;
                    }
                    let ok = interns.str(*link_name).is_some_and(|s| {
                        table.get(s).is_some_and(|callee_item| {
                            matches!(
                                callee_item.jir.semantic(),
                                Some(BodySemantic::Standard(
                                    StandardOperation::StringAsStr
                                        | StandardOperation::NativeStrAsStr
                                ))
                            )
                        })
                    });
                    if !ok {
                        return false;
                    }
                }
                OpKind::NativeRc(_) => return false,
                OpKind::NativeVec(_) => return false,
                OpKind::SoaVec(_) => return false,
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
        if let RTerm::Return(ret) = block.term {
            let Some(v) = ret else {
                return false;
            };
            let ret_ok = (returns_outer_ref && sym[v.0 as usize] == NewtypeSym::ArgRef(0))
                || (returns_inner_ref
                    && (sym[v.0 as usize] == NewtypeSym::InnerRef(0)
                        || (is_transparent && sym[v.0 as usize] == NewtypeSym::ArgRef(0))))
                || (returns_str_ref && str_ref_vals[v.0 as usize]);
            if !ret_ok {
                return false;
            }
            saw_return = true;
        }
    }
    saw_return
}

/// Recognizes authenticated `core::mem::Discriminant<T>` wrapping a `<= 64`-bit primitive integer
/// discriminant. Its `PartialEq`/`Eq`/`Hash` impls are fixed by `core` to forward directly to its
/// single integer field (and are frequently `#[inline]`d away from `live` by rustc).
fn is_core_mem_discriminant_key(
    types: &TypeTable,
    interns: &Interns,
    core_crate_id: Option<u64>,
    nt: &NewtypeKeyLayout,
) -> bool {
    let Some(expected_core_crate) = core_crate_id else {
        return false;
    };
    let Some(outer_desc) = types.get(nt.outer_ty) else {
        return false;
    };
    let TypeKind::Adt {
        def,
        args,
        kind: AdtKind::Struct { name, .. },
        ..
    } = &outer_desc.kind
    else {
        return false;
    };
    if def.crate_id != expected_core_crate
        || args.len() != 1
        || interns.str(*name) != Some("Discriminant")
    {
        return false;
    }
    matches!(
        types.get(nt.inner_ty).map(|d| &d.kind),
        Some(TypeKind::Integer { width, .. }) if width.bits() <= 64
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "closed-world newtype key Eq/Hash/Borrow prover requires program tables, core crate id, and map item set"
)]
fn prove_newtype_key<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    core_crate_id: Option<u64>,
    kind: NativeCollectionKind,
    k_ty: TypeId,
    map_items: &[(&JsName, SupportedMapItem)],
    types: &TypeTable,
    interns: &Interns,
    exact_body_deps: &mut BTreeSet<JsName>,
) -> Option<NewtypeKeyLayout> {
    let nt = map::classify_newtype_key_shape(types, interns, kind, k_ty)?;
    if types
        .get(nt.outer_ty)
        .is_none_or(|d| crate::analysis::heap::is_unsafe_cell_descriptor(d, interns))
        || types
            .get(nt.inner_ty)
            .is_none_or(|d| crate::analysis::heap::is_unsafe_cell_descriptor(d, interns))
    {
        return None;
    }
    let inner_field_idx = single_non_zst_field_idx(types, nt.outer_ty, nt.inner_ty)?;
    let is_transparent = nt.wrapper_prop.is_none();
    let is_core_discriminant = is_core_mem_discriminant_key(types, interns, core_crate_id, &nt);

    let mut verified_eq = is_core_discriminant;
    let mut verified_hash = is_core_discriminant;
    let mut verified_non_id_borrow = false;
    let mut verified_fns: BTreeSet<JsName> = BTreeSet::new();

    for name in live {
        let item = table.get(name)?;
        if item.kind == ItemKind::Fn
            && !crate::analysis::heap::is_dead_native_hook_item(heap, item)
            && !crate::link::compile::is_weak_getrandom_fallback(item)
            && item.jir.fn_signature().is_none()
        {
            return None;
        }
        let (Some(sig), Some(item_interns)) = (item.jir.fn_signature(), item.jir.interns()) else {
            continue;
        };
        let (_, path) = semantic_ops::item_origin_info(item, item_interns);
        let itypes = &item_interns.types;

        if !is_core_discriminant
            && path.contains("PartialEq")
            && (path.ends_with("::eq") || path.ends_with("::ne"))
            && sig.arguments.len() == 2
            && ref_pointee_eq(itypes, sig.arguments[0], nt.outer_ty)
            && ref_pointee_eq(itypes, sig.arguments[1], nt.outer_ty)
        {
            let Ok(func_entry) = funcs.get(name)? else {
                return None;
            };
            let is_ne = path.ends_with("::ne");
            if !verify_forwarding_eq(
                table,
                func_entry.borrow(),
                item_interns,
                nt.inner_ty,
                inner_field_idx,
                is_transparent,
                is_ne,
            ) {
                return None;
            }
            verified_fns.insert(name.clone());
            if !is_ne {
                verified_eq = true;
            }
        } else if !is_core_discriminant
            && path.contains("Hash>::hash")
            && sig.arguments.len() == 2
            && ref_pointee_eq(itypes, sig.arguments[0], nt.outer_ty)
            && mut_ref_ty(itypes, sig.arguments[1])
        {
            let Ok(func_entry) = funcs.get(name)? else {
                return None;
            };
            if !verify_forwarding_hash(
                table,
                func_entry.borrow(),
                itypes,
                item_interns,
                nt.inner_ty,
                inner_field_idx,
                is_transparent,
            ) {
                return None;
            }
            verified_fns.insert(name.clone());
            verified_hash = true;
        } else if path.contains("Borrow")
            && path.ends_with("::borrow")
            && sig.arguments.len() == 1
            && ref_pointee_eq(itypes, sig.arguments[0], nt.outer_ty)
        {
            let Ok(func_entry) = funcs.get(name)? else {
                return None;
            };
            if !verify_forwarding_borrow(
                table,
                func_entry.borrow(),
                itypes,
                item_interns,
                &nt,
                inner_field_idx,
                sig.result,
            ) {
                return None;
            }
            verified_fns.insert(name.clone());
            if !ref_pointee_eq(itypes, sig.result, nt.outer_ty) {
                verified_non_id_borrow = true;
            }
        }
    }

    let mut needs_eq_hash = false;
    let mut needs_non_id_borrow = false;
    for &(name, info) in map_items {
        let CollectionItemOp::Basic(op) = info.op else {
            continue;
        };
        if matches!(
            op,
            MapOp::ContainsKey
                | MapOp::Get
                | MapOp::GetKeyValue
                | MapOp::GetMut
                | MapOp::Insert
                | MapOp::Remove
                | MapOp::RemoveEntry
                | MapOp::Entry
        ) {
            needs_eq_hash = true;
        }
        if matches!(
            op,
            MapOp::ContainsKey
                | MapOp::Get
                | MapOp::GetKeyValue
                | MapOp::GetMut
                | MapOp::Remove
                | MapOp::RemoveEntry
        ) {
            if let Some(item) = table.get(name) {
                if let (Some(sig), Some(item_interns)) =
                    (item.jir.fn_signature(), item.jir.interns())
                {
                    if let Some(&q_arg) = sig.arguments.get(1) {
                        if !ref_pointee_eq(&item_interns.types, q_arg, nt.outer_ty) {
                            needs_non_id_borrow = true;
                        }
                    }
                }
            }
        }
    }

    if needs_eq_hash && (!verified_eq || !verified_hash) {
        return None;
    }
    if needs_non_id_borrow && !verified_non_id_borrow {
        return None;
    }
    exact_body_deps.extend(verified_fns);
    Some(nt)
}

fn raw_ptr_key_op_takes_owned(op: CollectionItemOp) -> Option<bool> {
    if matches!(op, CollectionItemOp::Basic(MapOp::Insert | MapOp::Entry)) {
        Some(true)
    } else if matches!(
        op,
        CollectionItemOp::Basic(
            MapOp::ContainsKey
                | MapOp::Get
                | MapOp::GetKeyValue
                | MapOp::GetMut
                | MapOp::Remove
                | MapOp::RemoveEntry
        )
    ) {
        Some(false)
    } else {
        None
    }
}

fn is_direct_native_rc_as_ptr_item(
    item: &LinkItem,
    heap: &crate::analysis::heap::HeapPlan,
    pointee_ty: TypeId,
) -> bool {
    if !matches!(
        item.jir.semantic(),
        Some(BodySemantic::Standard(StandardOperation::NativeRcAsPtr))
    ) {
        return false;
    }
    let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) else {
        return false;
    };
    if sig.arguments.len() != 1 {
        return false;
    }
    let types = &interns.types;
    let Some(TypeKind::Reference {
        pointee: rc_ty,
        mutable: false,
    }) = types.get(types.peeled(sig.arguments[0])).map(|d| &d.kind)
    else {
        return false;
    };
    if !crate::analysis::heap::is_global_rc_or_arc_ty(types, *rc_ty)
        || !heap.is_native_rc_ty(types, *rc_ty)
    {
        return false;
    }
    matches!(
        types.get(types.peeled(sig.result)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { pointee, .. }) if types.peeled(*pointee) == pointee_ty
    )
}

fn is_native_rc_as_ptr_callee<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    heap: &crate::analysis::heap::HeapPlan,
    callee_name: &JsName,
    pointee_ty: TypeId,
) -> bool {
    let Some(item) = table.get(callee_name) else {
        return false;
    };
    if is_direct_native_rc_as_ptr_item(item, heap, pointee_ty) {
        return true;
    }
    // Pre-Phase-O 1-hop `Rc::as_ptr` / `Arc::as_ptr` wrapper delegating solely to `NativeRcAsPtr`.
    let (Some(sig), Some(interns), Some(Ok(func_entry))) = (
        item.jir.fn_signature(),
        item.jir.interns(),
        funcs.get(callee_name),
    ) else {
        return false;
    };
    if sig.arguments.len() != 1 {
        return false;
    }
    let types = &interns.types;
    let Some(TypeKind::Reference {
        pointee: rc_ty,
        mutable: false,
    }) = types.get(types.peeled(sig.arguments[0])).map(|d| &d.kind)
    else {
        return false;
    };
    if !crate::analysis::heap::is_global_rc_or_arc_ty(types, *rc_ty)
        || !heap.is_native_rc_ty(types, *rc_ty)
    {
        return false;
    }
    if !matches!(
        types.get(types.peeled(sig.result)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { pointee, .. }) if types.peeled(*pointee) == pointee_ty
    ) {
        return false;
    }
    let func = func_entry.borrow();
    let mut defs: BTreeMap<ValueId, &Op> = BTreeMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                defs.insert(res, op);
            }
        }
    }
    let reachable = normal_reachable_blocks(func);
    let mut saw_ret = false;
    for (bb_idx, block) in func.blocks.iter().enumerate() {
        if !reachable[bb_idx] {
            continue;
        }
        let RTerm::Return(Some(ret_v)) = block.term else {
            continue;
        };
        saw_ret = true;
        let mut cur = ret_v;
        let mut seen = BTreeSet::new();
        let mut matched = false;
        while seen.insert(cur) {
            let Some(op) = defs.get(&cur) else {
                break;
            };
            if let OpKind::Copy(v) | OpKind::Move(v) = &op.kind {
                cur = *v;
            } else if let OpKind::Cast { v, from, to, .. } = &op.kind {
                let both_same_ptr = matches!(
                    types.get(types.peeled(*from)).map(|d| &d.kind),
                    Some(TypeKind::RawPointer { pointee, .. }) if types.peeled(*pointee) == pointee_ty
                ) && matches!(
                    types.get(types.peeled(*to)).map(|d| &d.kind),
                    Some(TypeKind::RawPointer { pointee, .. }) if types.peeled(*pointee) == pointee_ty
                );
                if both_same_ptr {
                    cur = *v;
                } else {
                    break;
                }
            } else if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                ..
            } = &op.kind
            {
                if let Some(target_str) = interns.str(*link_name) {
                    if table
                        .get(target_str)
                        .is_some_and(|t| is_direct_native_rc_as_ptr_item(t, heap, pointee_ty))
                    {
                        matched = true;
                    }
                }
                break;
            } else {
                break;
            }
        }
        if !matched {
            return false;
        }
    }
    saw_ret
}

fn is_immutable_from_ref_helper<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    callee_name: &JsName,
    pointee_ty: TypeId,
) -> bool {
    let Some(item) = table.get(callee_name) else {
        return false;
    };
    let (Some(sig), Some(interns), Some(Ok(func_entry))) = (
        item.jir.fn_signature(),
        item.jir.interns(),
        funcs.get(callee_name),
    ) else {
        return false;
    };
    if sig.arguments.len() != 1 {
        return false;
    }
    let types = &interns.types;
    let arg0_ok = matches!(
        types.get(types.peeled(sig.arguments[0])).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if types.peeled(*pointee) == pointee_ty
    );
    let res_ok = matches!(
        types.get(types.peeled(sig.result)).map(|d| &d.kind),
        Some(TypeKind::RawPointer {
            pointee,
            mutable: false,
        }) if types.peeled(*pointee) == pointee_ty
    );
    if !arg0_ok || !res_ok {
        return false;
    }
    let func = func_entry.borrow();
    let Some(&p0) = func.blocks[RBlockId(0)].params.first() else {
        return false;
    };
    let mut defs: BTreeMap<ValueId, &Op> = BTreeMap::new();
    let mut cell_stores: BTreeMap<mires_jir_ssa::repr::CellId, Vec<ValueId>> = BTreeMap::new();
    let mut unsafe_cells: BTreeSet<mires_jir_ssa::repr::CellId> = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                defs.insert(res, op);
            }
            if let OpKind::CellStore { cell, v } = &op.kind {
                cell_stores.entry(*cell).or_default().push(*v);
            } else if let OpKind::BorrowView {
                root: Root::Cell(c),
                mutable: true,
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                mutable: true,
                ..
            } = &op.kind
            {
                unsafe_cells.insert(*c);
            }
        }
    }
    let is_param0 = |start: ValueId| -> bool {
        let mut stack = vec![start];
        let mut seen = BTreeSet::from([start]);
        while let Some(v) = stack.pop() {
            if v == p0 {
                continue;
            }
            match defs.get(&v).map(|o| &o.kind) {
                Some(
                    OpKind::Copy(inner)
                    | OpKind::Move(inner)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: inner,
                        ..
                    },
                ) => {
                    if seen.insert(*inner) {
                        stack.push(*inner);
                    }
                }
                Some(OpKind::BorrowView {
                    root: Root::Value(inner),
                    path,
                    mutable: false,
                }) if path.as_slice() == [Proj::Deref] => {
                    if seen.insert(*inner) {
                        stack.push(*inner);
                    }
                }
                Some(OpKind::CellLoad(c)) if !unsafe_cells.contains(c) => {
                    let Some(stores) = cell_stores.get(c) else {
                        return false;
                    };
                    if stores.is_empty() {
                        return false;
                    }
                    for &sv in stores {
                        if seen.insert(sv) {
                            stack.push(sv);
                        }
                    }
                }
                _ => return false,
            }
        }
        true
    };
    let is_param0_cell = |c: mires_jir_ssa::repr::CellId| -> bool {
        !unsafe_cells.contains(&c)
            && cell_stores
                .get(&c)
                .is_some_and(|stores| !stores.is_empty() && stores.iter().all(|&sv| is_param0(sv)))
    };
    let reachable = normal_reachable_blocks(func);
    let mut saw_ret = false;
    for (bb_idx, block) in func.blocks.iter().enumerate() {
        if !reachable[bb_idx] {
            continue;
        }
        let RTerm::Return(Some(ret_v)) = block.term else {
            continue;
        };
        saw_ret = true;
        let mut cur = ret_v;
        let mut seen = BTreeSet::new();
        let mut matched = false;
        while seen.insert(cur) {
            let Some(op) = defs.get(&cur) else {
                break;
            };
            if let OpKind::Copy(v) | OpKind::Move(v) = &op.kind {
                cur = *v;
            } else if let OpKind::RawView {
                root,
                path,
                mutable: false,
            } = &op.kind
            {
                if matches!(path.as_slice(), [Proj::Deref])
                    && match *root {
                        Root::Value(r) => is_param0(r),
                        Root::Cell(c) => is_param0_cell(c),
                    }
                {
                    matched = true;
                }
                break;
            } else if let OpKind::Cast { v, from, to, .. } = &op.kind {
                if matches!(
                    types.get(types.peeled(*from)).map(|d| &d.kind),
                    Some(TypeKind::Reference {
                        pointee,
                        mutable: false,
                    }) if types.peeled(*pointee) == pointee_ty
                ) && matches!(
                    types.get(types.peeled(*to)).map(|d| &d.kind),
                    Some(TypeKind::RawPointer { pointee, .. }) if types.peeled(*pointee) == pointee_ty
                ) && is_param0(*v)
                {
                    matched = true;
                }
                break;
            } else {
                break;
            }
        }
        if !matched {
            return false;
        }
    }
    saw_ret
}

/// True when `ty` IS `pointee_ty` or embeds `pointee_ty` directly inline (including inside a
/// `Vec<T>` heap buffer that can reallocate/move elements), stopping at independent stable heap
/// indirections (`Box`, `Rc`, `Arc`, `Weak`, references, raw pointers).
fn ty_contains_pointee_inline(types: &TypeTable, root_ty: TypeId, pointee_ty: TypeId) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let peeled = types.peeled(ty);
        if ty == pointee_ty || peeled == pointee_ty {
            return true;
        }
        let Some(desc) = types.get(ty) else {
            return true;
        };
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Box
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
        ) {
            continue;
        }
        if desc.candidate() == RepresentationCandidate::Vec {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                if let Some(&elem) = args.first() {
                    stack.push(elem);
                }
            }
            continue;
        }
        if crate::analysis::heap::is_global_weak_ty(types, ty) {
            continue;
        }
        if peeled != ty && visited.insert(peeled) {
            stack.push(peeled);
        }
        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::Str
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => stack.push(*element),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                ..
            } => {
                for f in fields {
                    stack.push(f.ty);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                for v in variants {
                    for f in &v.fields {
                        stack.push(f.ty);
                    }
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Opaque,
                ..
            }
            | TypeKind::Coroutine(_)
            | TypeKind::Opaque => return true,
        }
    }
    false
}

fn ty_deref_contains_pointee_inline(types: &TypeTable, ty: TypeId, pointee_ty: TypeId) -> bool {
    if ty_contains_pointee_inline(types, ty, pointee_ty) {
        return true;
    }
    if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        types.get(types.peeled(ty)).map(|d| &d.kind)
    {
        return ty_contains_pointee_inline(types, *pointee, pointee_ty);
    }
    false
}

fn ty_mentions_pointee_anywhere(types: &TypeTable, root_ty: TypeId, pointee_ty: TypeId) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let peeled = types.peeled(ty);
        if ty == pointee_ty || peeled == pointee_ty {
            return true;
        }
        let Some(desc) = types.get(ty) else {
            return true;
        };
        if peeled != ty && visited.insert(peeled) {
            stack.push(peeled);
        }
        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::Str
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                stack.push(*pointee);
            }
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => stack.push(*element),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Adt {
                args,
                kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                ..
            } => {
                stack.extend(args.iter().copied());
                for f in fields {
                    stack.push(f.ty);
                }
            }
            TypeKind::Adt {
                args,
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                stack.extend(args.iter().copied());
                for v in variants {
                    for f in &v.fields {
                        stack.push(f.ty);
                    }
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Opaque,
                ..
            }
            | TypeKind::Coroutine(_)
            | TypeKind::Opaque => return true,
        }
    }
    false
}

/// Whole-program slot-stability proof required for `ObjIdRawPtrMode::UnwrapSlotToObj`: verifies
/// that `pointee_ty` has no custom `Drop` impl and no reachable operation can overwrite a
/// `pointee_ty` slot in place or move a previously borrowed `pointee_ty` local into another slot.
#[expect(
    clippy::too_many_lines,
    reason = "closed-world slot-immutability audit checks every live OpKind against pointee_ty"
)]
pub(super) fn pointee_slots_are_immutable<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    pointee_ty: TypeId,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    map_ty: TypeId,
) -> bool {
    for name in live {
        if supported_map_items
            .get(name)
            .is_some_and(|info| info.map_ty == map_ty)
        {
            continue;
        }
        let Some(item) = table.get(name) else {
            return false;
        };
        if crate::analysis::heap::is_dead_native_hook_item(heap, item)
            || crate::link::compile::is_weak_getrandom_fallback(item)
        {
            continue;
        }
        if let Some(interns) = item.jir.interns() {
            if interns
                .types
                .get(pointee_ty)
                .is_some_and(|d| d.layout.has_own_drop())
            {
                return false;
            }
        }
        match item.kind {
            ItemKind::Alloc | ItemKind::Const | ItemKind::Import | ItemKind::Vtable => continue,
            ItemKind::Static => {
                if item.linkage.is_exported() || item.linkage.is_root() {
                    let Some(interns) = item.jir.interns() else {
                        return false;
                    };
                    let Some(st) = item.jir.body().and_then(Body::as_static) else {
                        return false;
                    };
                    if st.mutable && ty_mentions_pointee_anywhere(&interns.types, st.ty, pointee_ty)
                    {
                        return false;
                    }
                }
                continue;
            }
            ItemKind::Fn => {}
        }
        let Some(interns) = item.jir.interns() else {
            return false;
        };
        let types = &interns.types;
        if matches!(item.jir.semantic(), Some(BodySemantic::DropGlue { .. })) {
            continue;
        }
        let Some(Ok(func_entry)) = funcs.get(name) else {
            // Fail closed on any live function without an audited SSA `Func` body (`SummaryOnly`,
            // `Encoded`, unbuilt `EvictedFn`, or declined): even a 0-arg function can overwrite a
            // `&mut T` obtained from a static or `RefCell`.
            return false;
        };
        let func = func_entry.borrow();
        let reachable = normal_reachable_blocks(func);
        let in_loop = crate::analysis::graph::cyclic_cfg_blocks(func);
        let mut cell_stores: BTreeMap<mires_jir_ssa::repr::CellId, u32> = BTreeMap::new();
        let mut cell_has_load: BTreeSet<mires_jir_ssa::repr::CellId> = BTreeSet::new();
        let mut cell_has_view: BTreeSet<mires_jir_ssa::repr::CellId> = BTreeSet::new();
        let mut val_has_view: BTreeSet<ValueId> = BTreeSet::new();
        let mut val_has_move: BTreeSet<ValueId> = BTreeSet::new();

        for (bb_idx, block) in func.blocks.iter().enumerate() {
            if !reachable[bb_idx] {
                continue;
            }
            let store_weight: u32 = if in_loop[bb_idx] { 2 } else { 1 };
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::StoreThrough { ptr, v } => {
                        let ptr_ty = func.values[*ptr].ty;
                        if let Some(
                            TypeKind::Reference { pointee, .. }
                            | TypeKind::RawPointer { pointee, .. },
                        ) = types.get(types.peeled(ptr_ty)).map(|d| &d.kind)
                        {
                            if ty_contains_pointee_inline(types, *pointee, pointee_ty) {
                                return false;
                            }
                        }
                        if ty_contains_pointee_inline(types, func.values[*v].ty, pointee_ty) {
                            val_has_move.insert(*v);
                        }
                    }
                    OpKind::SetField { v, .. } => {
                        // Mutating a non-`pointee_ty` field *inside* an indirect JS object `T`
                        // (e.g. `OnceCell`/`RefCell` interior mutability or builder field updates)
                        // never changes `T`'s JS object identity (`===`). Only fail closed when
                        // the written field value itself contains `pointee_ty` inline (which
                        // would replace a `pointee_ty` slot in place).
                        if ty_contains_pointee_inline(types, func.values[*v].ty, pointee_ty) {
                            return false;
                        }
                    }
                    OpKind::CellStore { cell, v } => {
                        let c_ty = func.cells[*cell].ty;
                        if ty_contains_pointee_inline(types, c_ty, pointee_ty) {
                            *cell_stores.entry(*cell).or_insert(0) += store_weight;
                            if cell_has_view.contains(cell) {
                                return false;
                            }
                        }
                        if ty_contains_pointee_inline(types, func.values[*v].ty, pointee_ty) {
                            val_has_move.insert(*v);
                        }
                    }
                    OpKind::CellLoad(cell) => {
                        let c_ty = func.cells[*cell].ty;
                        if ty_contains_pointee_inline(types, c_ty, pointee_ty) {
                            cell_has_load.insert(*cell);
                        }
                    }
                    OpKind::RawView {
                        root,
                        path,
                        mutable,
                    }
                    | OpKind::BorrowView {
                        root,
                        path,
                        mutable,
                    } => {
                        let res_pt_contains = op.result.is_some_and(|r| {
                            types.get(types.peeled(func.values[r].ty)).is_some_and(|d| {
                                matches!(
                                    d.kind,
                                    TypeKind::Reference { pointee, .. }
                                        | TypeKind::RawPointer { pointee, .. }
                                        if ty_contains_pointee_inline(types, pointee, pointee_ty)
                                )
                            })
                        });
                        if *mutable && res_pt_contains {
                            return false;
                        }
                        if res_pt_contains {
                            match *root {
                                Root::Cell(c) => {
                                    if ty_contains_pointee_inline(
                                        types,
                                        func.cells[c].ty,
                                        pointee_ty,
                                    ) {
                                        cell_has_view.insert(c);
                                    }
                                }
                                Root::Value(v) => {
                                    if path.first() != Some(&Proj::Deref)
                                        && ty_contains_pointee_inline(
                                            types,
                                            func.values[v].ty,
                                            pointee_ty,
                                        )
                                    {
                                        val_has_view.insert(v);
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Move(v) => {
                        if ty_contains_pointee_inline(types, func.values[*v].ty, pointee_ty) {
                            val_has_move.insert(*v);
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        for &f in fields {
                            if ty_contains_pointee_inline(types, func.values[f].ty, pointee_ty) {
                                val_has_move.insert(f);
                            }
                        }
                    }
                    OpKind::Repeat { v, .. } => {
                        if ty_contains_pointee_inline(types, func.values[*v].ty, pointee_ty) {
                            val_has_move.insert(*v);
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => {
                        if let Some(iname) = interns.str(*name) {
                            match IntrinsicId::from_name(iname) {
                                IntrinsicId::WriteViaMove => {
                                    // `ptr::write(dst: *mut E, val: E)` overwrites an inline
                                    // `pointee_ty` slot only if `E` contains `pointee_ty` inline
                                    // (not when writing an `Rc<T>` / `*const T` handle).
                                    let dst_overwrites = args.first().is_some_and(|&a| {
                                        ty_deref_contains_pointee_inline(
                                            types,
                                            func.values[a].ty,
                                            pointee_ty,
                                        )
                                    });
                                    let val_inline = args.get(1).is_some_and(|&a| {
                                        ty_contains_pointee_inline(
                                            types,
                                            func.values[a].ty,
                                            pointee_ty,
                                        )
                                    });
                                    if dst_overwrites || val_inline {
                                        return false;
                                    }
                                }
                                IntrinsicId::Copy
                                | IntrinsicId::CopyNonOverlapping
                                | IntrinsicId::TypedSwapNonOverlapping
                                | IntrinsicId::VolatileStore
                                | IntrinsicId::NontemporalStore
                                | IntrinsicId::AtomicStore
                                | IntrinsicId::AtomicRmw(_)
                                | IntrinsicId::AtomicCmpXchg { .. }
                                | IntrinsicId::AtomicOther => {
                                    // Typed element copy/swap/store overwrites a `pointee_ty`
                                    // slot only if its target element type contains `pointee_ty`
                                    // inline (moving `Rc<T>` or `*const T` handles does not
                                    // overwrite the `T` allocation).
                                    let target_inline = args.iter().enumerate().any(|(idx, &a)| {
                                        let a_ty = func.values[a].ty;
                                        if idx == 0
                                            || matches!(
                                                IntrinsicId::from_name(iname),
                                                IntrinsicId::Copy
                                                    | IntrinsicId::CopyNonOverlapping
                                                    | IntrinsicId::TypedSwapNonOverlapping
                                            )
                                        {
                                            ty_deref_contains_pointee_inline(
                                                types, a_ty, pointee_ty,
                                            )
                                        } else {
                                            ty_contains_pointee_inline(types, a_ty, pointee_ty)
                                        }
                                    });
                                    if target_inline {
                                        return false;
                                    }
                                }
                                IntrinsicId::WriteBytes
                                | IntrinsicId::VolatileMemOp
                                | IntrinsicId::Transmute
                                | IntrinsicId::TransmuteUnchecked
                                | IntrinsicId::Unknown
                                    if args.iter().any(|&a| {
                                        ty_mentions_pointee_anywhere(
                                            types,
                                            func.values[a].ty,
                                            pointee_ty,
                                        )
                                    }) =>
                                {
                                    return false;
                                }
                                IntrinsicId::WriteBytes
                                | IntrinsicId::VolatileMemOp
                                | IntrinsicId::Transmute
                                | IntrinsicId::TransmuteUnchecked
                                | IntrinsicId::Unknown
                                | IntrinsicId::PtrOffsetFrom
                                | IntrinsicId::PtrOffsetFromUnsigned
                                | IntrinsicId::SubPtr
                                | IntrinsicId::PtrGuaranteedCmp
                                | IntrinsicId::PtrMetadata
                                | IntrinsicId::PtrMask
                                | IntrinsicId::AggregateRawPtr
                                | IntrinsicId::SliceGetUnchecked
                                | IntrinsicId::ReadViaCopy
                                | IntrinsicId::VolatileLoad
                                | IntrinsicId::AtomicLoad
                                | IntrinsicId::AtomicFence
                                | IntrinsicId::AtomicSingleThreadFence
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
                                | IntrinsicId::VariantCount => {}
                            }
                        }
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        for &a in args {
                            let a_ty = func.values[a].ty;
                            if ty_contains_pointee_inline(types, a_ty, pointee_ty) {
                                val_has_move.insert(a);
                            }
                        }
                        if matches!(
                            semantic,
                            CallSemantic::Standard(
                                StandardOperation::RcGetMut
                                    | StandardOperation::RcMakeMut
                                    | StandardOperation::NativeRcGetMutUnchecked
                            )
                        ) && args.iter().any(|&a| {
                            ty_mentions_pointee_anywhere(types, func.values[a].ty, pointee_ty)
                        }) {
                            return false;
                        }
                        if matches!(
                            semantic,
                            CallSemantic::Standard(
                                StandardOperation::CellSwap
                                    | StandardOperation::RefCellBorrowMut
                                    | StandardOperation::RefCellReplace
                                    | StandardOperation::MutexLock
                                    | StandardOperation::MutexTryLock
                                    | StandardOperation::MutexGetMut
                                    | StandardOperation::RwLockWrite
                                    | StandardOperation::RwLockTryWrite
                                    | StandardOperation::RwLockGetMut
                                    | StandardOperation::SliceSwap
                                    | StandardOperation::SliceReverse
                                    | StandardOperation::SliceRevSwap
                                    | StandardOperation::SliceCopyFromSlice
                                    | StandardOperation::SliceSort
                                    | StandardOperation::SliceSortCmp
                                    | StandardOperation::PtrSwapNonOverlapping
                                    | StandardOperation::VecPush
                                    | StandardOperation::VecPushMut
                                    | StandardOperation::VecPop
                                    | StandardOperation::VecClear
                                    | StandardOperation::VecRemove
                                    | StandardOperation::VecSwapRemove
                                    | StandardOperation::VecInsert
                                    | StandardOperation::VecTruncate
                                    | StandardOperation::VecResize
                                    | StandardOperation::VecSplitOff
                                    | StandardOperation::VecAppend
                                    | StandardOperation::VecExtendFromSlice
                                    | StandardOperation::VecExtendFromVec
                                    | StandardOperation::VecReplace
                                    | StandardOperation::VecMemSwap
                                    | StandardOperation::NativeVecPush
                                    | StandardOperation::NativeVecPushMut
                                    | StandardOperation::NativeVecPop
                            )
                        ) {
                            // Container/cell mutations (`RefCell<E>`, `Cell<E>`, `Vec<E>`, `[E]`)
                            // can overwrite a `pointee_ty` slot only when `E` embeds `pointee_ty`
                            // inline — not when `E` holds `Rc<pointee_ty>` / `*const pointee_ty`
                            // handles or unrelated interior-mutable fields of `pointee_ty`.
                            let check_value_arg = matches!(
                                semantic,
                                CallSemantic::Standard(
                                    StandardOperation::RefCellReplace
                                        | StandardOperation::VecReplace
                                )
                            );
                            let mutates_inline = args.iter().enumerate().any(|(idx, &a)| {
                                let a_ty = func.values[a].ty;
                                if check_value_arg && idx == 1 {
                                    ty_contains_pointee_inline(types, a_ty, pointee_ty)
                                } else if ty_deref_contains_pointee_inline(types, a_ty, pointee_ty)
                                {
                                    true
                                } else {
                                    // Also check the outer container's type args (e.g. `Mutex<T>`
                                    // or `RwLock<T>` whose internal storage may box `T` while
                                    // still exposing `&mut T`).
                                    let inner_ty =
                                        match types.get(types.peeled(a_ty)).map(|d| &d.kind) {
                                            Some(
                                                TypeKind::Reference { pointee, .. }
                                                | TypeKind::RawPointer { pointee, .. },
                                            ) => *pointee,
                                            _ => a_ty,
                                        };
                                    matches!(
                                        types.get(types.peeled(inner_ty)).map(|d| &d.kind),
                                        Some(TypeKind::Adt { args: type_args, .. })
                                            if type_args.iter().any(|&ta| {
                                                ty_contains_pointee_inline(types, ta, pointee_ty)
                                            })
                                    )
                                }
                            });
                            if mutates_inline {
                                return false;
                            }
                        }
                        if !matches!(callee, RCallee::Direct { .. } | RCallee::Nop)
                            && args.iter().any(|&a| {
                                matches!(
                                    types.get(types.peeled(func.values[a].ty)).map(|d| &d.kind),
                                    Some(
                                        TypeKind::Reference {
                                            pointee,
                                            mutable: true,
                                        } | TypeKind::RawPointer {
                                            pointee,
                                            mutable: true,
                                        }
                                    ) if ty_contains_pointee_inline(types, *pointee, pointee_ty)
                                )
                            })
                        {
                            return false;
                        }
                    }
                    OpKind::Host { args, .. }
                        if args.iter().any(|&v| {
                            ty_mentions_pointee_anywhere(types, func.values[v].ty, pointee_ty)
                        }) =>
                    {
                        return false;
                    }
                    OpKind::NativeRc(rc) => {
                        let mut mut_mentions = false;
                        let is_mutating_rc = matches!(
                            rc.action,
                            mires_jir_ssa::repr::NativeRcAction::GetMutUnchecked { .. }
                                | mires_jir_ssa::repr::NativeRcAction::DetachWeak { .. }
                                | mires_jir_ssa::repr::NativeRcAction::TryTake { .. }
                                | mires_jir_ssa::repr::NativeRcAction::NewCyclicInit { .. }
                        ) || rc.effects().calls_unknown();
                        rc.for_each_use(|a| {
                            let a_ty = func.values[a].ty;
                            if ty_contains_pointee_inline(types, a_ty, pointee_ty) {
                                val_has_move.insert(a);
                            }
                            if is_mutating_rc
                                && ty_mentions_pointee_anywhere(types, a_ty, pointee_ty)
                            {
                                mut_mentions = true;
                            }
                        });
                        if mut_mentions {
                            return false;
                        }
                    }
                    OpKind::NativeVec(nv) => {
                        let mut mut_mentions = false;
                        let is_mutating_vec = nv.effects().may_mutate_memory();
                        nv.action.for_each_use(|a| {
                            let a_ty = func.values[a].ty;
                            if ty_contains_pointee_inline(types, a_ty, pointee_ty) {
                                val_has_move.insert(a);
                            }
                            if is_mutating_vec
                                && ty_mentions_pointee_anywhere(types, a_ty, pointee_ty)
                            {
                                mut_mentions = true;
                            }
                        });
                        if mut_mentions {
                            return false;
                        }
                    }
                    OpKind::SoaVec(soa) => {
                        let mut mut_mentions = false;
                        let is_mutating_vec = soa.effects().may_mutate_memory();
                        soa.action.for_each_use(|a| {
                            let a_ty = func.values[a].ty;
                            if ty_contains_pointee_inline(types, a_ty, pointee_ty) {
                                val_has_move.insert(a);
                            }
                            if is_mutating_vec
                                && ty_mentions_pointee_anywhere(types, a_ty, pointee_ty)
                            {
                                mut_mentions = true;
                            }
                        });
                        if mut_mentions {
                            return false;
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Field { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => {}
                }
            }
            if let RTerm::Return(Some(rv)) = block.term {
                if ty_contains_pointee_inline(types, func.values[rv].ty, pointee_ty) {
                    val_has_move.insert(rv);
                }
            }
        }

        for (&cell, &stores) in &cell_stores {
            if cell_has_view.contains(&cell)
                && (func.cells[cell].preserve_identity
                    || stores > 1
                    || cell_has_load.contains(&cell))
            {
                return false;
            }
        }
        for v in &val_has_view {
            if val_has_move.contains(v) {
                return false;
            }
        }
    }
    true
}

/// Closed-world provenance proof for `StdHashMap<*const T, V>` / `StdHashSet<*const T>` when `T`
/// is an eligible sized, non-ZST, indirect JS object (`ty_is_obj_id_raw_ptr_eligible`).
///
/// Always fails closed (`None`) unless every reachable key passed to every key-taking operation of
/// `map_ty` originates strictly from `NativeRc::as_ptr` (`ObjIdRawPtrMode::DirectObj`) or from
/// `NativeRc::as_ptr` / immutable `std::ptr::from_ref(&T)` on slot-immutable `T`
/// (`ObjIdRawPtrMode::UnwrapSlotToObj`).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "closed-world key-provenance worklist needs full program tables, reverse caller index, and slot-stability check"
)]
fn prove_obj_id_raw_ptr_mode<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    map_ty: TypeId,
    pointee_ty: TypeId,
    map_items: &[(&JsName, SupportedMapItem)],
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
) -> Option<ObjIdRawPtrMode> {
    let mut key_taking_ops: BTreeMap<JsName, bool> = BTreeMap::new();
    for &(name, info) in map_items {
        if let Some(owned) = raw_ptr_key_op_takes_owned(info.op) {
            key_taking_ops.insert(name.clone(), owned);
        }
    }
    if key_taking_ops.is_empty() {
        return None;
    }

    let extra_roots = cx.opts.roots();
    let mut unsafe_target_fns: BTreeSet<JsName> = BTreeSet::new();
    let mut direct_callers: BTreeMap<JsName, Vec<(JsName, Vec<ValueId>)>> = BTreeMap::new();

    for name in live {
        let item = table.get(name)?;
        if item.linkage.is_exported()
            || item.linkage.is_root()
            || extra_roots.iter().any(|r| r == name.as_str())
        {
            unsafe_target_fns.insert(name.clone());
        }
        if supported_map_items
            .get(name)
            .is_some_and(|info| info.map_ty == map_ty)
        {
            continue;
        }
        if crate::analysis::heap::is_dead_native_hook_item(cx.heap, item)
            || crate::link::compile::is_weak_getrandom_fallback(item)
        {
            continue;
        }
        match item.kind {
            ItemKind::Alloc | ItemKind::Const | ItemKind::Import => continue,
            ItemKind::Vtable => {
                if let (Some(vtable), Some(interns)) = (
                    item.jir.body().and_then(Body::as_vtable),
                    item.jir.interns(),
                ) {
                    if let Some(drop_fn) =
                        vtable.drop_in_place.and_then(|r| interns.str(r.link_name))
                    {
                        unsafe_target_fns.insert(JsName::new(drop_fn.to_owned()));
                    }
                    for method in &vtable.methods {
                        if let VtableMethod::Method(r) = method {
                            if let Some(s) = interns.str(r.link_name) {
                                unsafe_target_fns.insert(JsName::new(s.to_owned()));
                            }
                        }
                    }
                } else {
                    if let Some(mires_object::jir::summary::ThinSummaryKind::Vtable(tv)) =
                        item.jir.summary().and_then(|s| s.thin()).map(|t| &t.kind)
                    {
                        for m in tv.methods.iter().flatten() {
                            unsafe_target_fns.insert(m.clone());
                        }
                    }
                    for r in &item.refs {
                        unsafe_target_fns.insert(r.clone());
                    }
                    if item.jir.summary().is_none() && item.refs.is_empty() {
                        return None;
                    }
                }
                continue;
            }
            ItemKind::Static => {
                if let (Some(st), Some(interns)) = (
                    item.jir.body().and_then(Body::as_static),
                    item.jir.interns(),
                ) {
                    let mut links = BTreeSet::new();
                    collect_const_tree_links(&st.init, interns, &mut links);
                    for link in links {
                        unsafe_target_fns.insert(JsName::new(link.to_owned()));
                    }
                } else {
                    for r in &item.refs {
                        unsafe_target_fns.insert(r.clone());
                    }
                    if item.jir.summary().is_none() && item.refs.is_empty() {
                        return None;
                    }
                }
                continue;
            }
            ItemKind::Fn => {}
        }
        let interns = item.jir.interns()?;
        let Some(Ok(func_entry)) = funcs.get(name) else {
            // Declined, `SummaryOnly`, `Encoded`, or unbuilt `EvictedFn` caller:
            // mark every decoded MIR direct callee + `item.refs` unsafe; when no decoded MIR is
            // present (and not a known `DropGlue`), fail closed since we cannot inspect its calls.
            if let Some(fn_body) = item.jir.body().and_then(Body::as_fn) {
                for block in &fn_body.blocks {
                    if let mires_object::jir::semantic::Terminator::Call(call) = &block.terminator {
                        if let mires_object::jir::semantic::Callee::Direct(callee_ref) =
                            &call.callee
                        {
                            if let Some(s) = interns.str(callee_ref.link_name) {
                                unsafe_target_fns.insert(JsName::new(s.to_owned()));
                            }
                        }
                    }
                }
                for r in &item.refs {
                    unsafe_target_fns.insert(r.clone());
                }
                continue;
            }
            if matches!(item.jir.semantic(), Some(BodySemantic::DropGlue { .. })) {
                for r in &item.refs {
                    unsafe_target_fns.insert(r.clone());
                }
                continue;
            }
            return None;
        };
        let func = func_entry.borrow();
        let reachable = normal_reachable_blocks(func);
        for (bb_idx, block) in func.blocks.iter().enumerate() {
            if !reachable[bb_idx] {
                continue;
            }
            for op in block.all_ops() {
                if let OpKind::Const(tree) = &op.kind {
                    let mut links = BTreeSet::new();
                    collect_const_tree_links(tree, interns, &mut links);
                    for link in links {
                        unsafe_target_fns.insert(JsName::new(link.to_owned()));
                    }
                } else if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    ..
                } = &op.kind
                {
                    if let Some(callee_str) = interns.str(*link_name) {
                        direct_callers
                            .entry(JsName::new(callee_str.to_owned()))
                            .or_default()
                            .push((name.clone(), args.clone()));
                    }
                }
            }
        }
    }

    for op_name in key_taking_ops.keys() {
        if unsafe_target_fns.contains(op_name) {
            return None;
        }
    }

    // Seed the backward provenance worklist with every key argument at every direct call site to
    // every key-taking operation of `map_ty`.
    let mut worklist: VecDeque<(JsName, ValueId, bool, u8)> = VecDeque::new();
    let mut visited: BTreeSet<(JsName, ValueId, bool)> = BTreeSet::new();
    for (op_name, &takes_owned) in &key_taking_ops {
        let Some(callers) = direct_callers.get(op_name) else {
            continue;
        };
        for (caller_name, call_args) in callers {
            let &key_arg = call_args.get(1)?;
            let expect_ref = !takes_owned;
            if visited.insert((caller_name.clone(), key_arg, expect_ref)) {
                worklist.push_back((caller_name.clone(), key_arg, expect_ref, 0));
            }
        }
    }
    if worklist.is_empty() {
        return None;
    }

    let mut saw_direct_obj = false;
    let mut saw_unwrap_slot = false;
    let mut rc_as_ptr_memo: BTreeMap<JsName, bool> = BTreeMap::new();
    let mut from_ref_memo: BTreeMap<JsName, bool> = BTreeMap::new();

    while let Some((fn_name, val, expect_ref, depth)) = worklist.pop_front() {
        let item = table.get(&fn_name)?;
        let interns = item.jir.interns()?;
        let types = &interns.types;
        let func = funcs.get(&fn_name)?.as_ref().ok()?.borrow();

        // Build per-function def map, block-param predecessors, and cell-store index on demand.
        let mut defs: BTreeMap<ValueId, &Op> = BTreeMap::new();
        let mut cell_stores: BTreeMap<mires_jir_ssa::repr::CellId, Vec<ValueId>> = BTreeMap::new();
        let mut unsafe_cells: BTreeSet<mires_jir_ssa::repr::CellId> = BTreeSet::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    defs.insert(res, op);
                }
                if let OpKind::CellStore { cell, v } = &op.kind {
                    cell_stores.entry(*cell).or_default().push(*v);
                } else if let OpKind::BorrowView {
                    root: Root::Cell(c),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } = &op.kind
                {
                    unsafe_cells.insert(*c);
                }
            }
        }

        // Check if `val` is a function entry parameter or non-entry block parameter.
        if let Some(param_idx) = func.blocks[RBlockId(0)]
            .params
            .iter()
            .position(|&p| p == val)
        {
            if depth >= 8 || unsafe_target_fns.contains(&fn_name) {
                return None;
            }
            let callers = direct_callers.get(&fn_name)?;
            if callers.is_empty() {
                return None;
            }
            for (c_fn, c_args) in callers {
                let &c_arg = c_args.get(param_idx)?;
                if visited.insert((c_fn.clone(), c_arg, expect_ref)) {
                    worklist.push_back((c_fn.clone(), c_arg, expect_ref, depth + 1));
                }
            }
            continue;
        }
        let mut block_param_loc: Option<(RBlockId, usize)> = None;
        for (bb_idx, block) in func.blocks.iter().enumerate().skip(1) {
            if let Some(pos) = block.params.iter().position(|&p| p == val) {
                block_param_loc = Some((RBlockId(bb_idx as u32), pos));
                break;
            }
        }
        if let Some((target_bb, pos)) = block_param_loc {
            let mut found_edge = false;
            for block in &func.blocks {
                for (edge_target, edge_args) in block.term.edges() {
                    if edge_target == target_bb {
                        if let Some(&arg) = edge_args.get(pos) {
                            found_edge = true;
                            if visited.insert((fn_name.clone(), arg, expect_ref)) {
                                worklist.push_back((fn_name.clone(), arg, expect_ref, depth));
                            }
                        }
                    }
                }
            }
            if !found_edge {
                return None;
            }
            continue;
        }

        let op = *defs.get(&val)?;
        if expect_ref {
            if let OpKind::Copy(inner)
            | OpKind::Move(inner)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: inner,
                ..
            } = &op.kind
            {
                if visited.insert((fn_name.clone(), *inner, true)) {
                    worklist.push_back((fn_name, *inner, true, depth));
                }
            } else if let OpKind::CellLoad(c) = &op.kind {
                if unsafe_cells.contains(c) {
                    return None;
                }
                let stores = cell_stores.get(c)?;
                if stores.is_empty() {
                    return None;
                }
                for &sv in stores {
                    if visited.insert((fn_name.clone(), sv, true)) {
                        worklist.push_back((fn_name.clone(), sv, true, depth));
                    }
                }
            } else if let OpKind::BorrowView {
                root,
                path,
                mutable: false,
            } = &op.kind
            {
                if path.as_slice() == [Proj::Deref] {
                    match *root {
                        Root::Value(v) => {
                            if visited.insert((fn_name.clone(), v, true)) {
                                worklist.push_back((fn_name, v, true, depth));
                            }
                        }
                        Root::Cell(c) => {
                            if unsafe_cells.contains(&c) {
                                return None;
                            }
                            let stores = cell_stores.get(&c)?;
                            if stores.is_empty() {
                                return None;
                            }
                            for &sv in stores {
                                if visited.insert((fn_name.clone(), sv, true)) {
                                    worklist.push_back((fn_name.clone(), sv, true, depth));
                                }
                            }
                        }
                    }
                    continue;
                }
                if !path.is_empty() {
                    return None;
                }
                match *root {
                    Root::Value(v) => {
                        if visited.insert((fn_name.clone(), v, false)) {
                            worklist.push_back((fn_name, v, false, depth));
                        }
                    }
                    Root::Cell(c) => {
                        if unsafe_cells.contains(&c) {
                            return None;
                        }
                        let stores = cell_stores.get(&c)?;
                        if stores.is_empty() {
                            return None;
                        }
                        for &sv in stores {
                            if visited.insert((fn_name.clone(), sv, false)) {
                                worklist.push_back((fn_name.clone(), sv, false, depth));
                            }
                        }
                    }
                }
            } else {
                return None;
            }
            continue;
        }

        if let OpKind::Copy(inner)
        | OpKind::Move(inner)
        | OpKind::Cast {
            kind: CastKind::Subtype,
            v: inner,
            ..
        } = &op.kind
        {
            if visited.insert((fn_name.clone(), *inner, false)) {
                worklist.push_back((fn_name, *inner, false, depth));
            }
        } else if let OpKind::Deref(ptr) = &op.kind {
            if matches!(
                types.get(types.peeled(func.values[*ptr].ty)).map(|d| &d.kind),
                Some(TypeKind::Reference {
                    pointee,
                    mutable: false,
                }) if matches!(
                    types.get(types.peeled(*pointee)).map(|d| &d.kind),
                    Some(TypeKind::RawPointer { pointee: inner, .. })
                        if types.peeled(*inner) == pointee_ty
                )
            ) {
                if visited.insert((fn_name.clone(), *ptr, true)) {
                    worklist.push_back((fn_name, *ptr, true, depth));
                }
            } else {
                return None;
            }
        } else if let OpKind::CellLoad(c) = &op.kind {
            if unsafe_cells.contains(c) {
                return None;
            }
            let stores = cell_stores.get(c)?;
            if stores.is_empty() {
                return None;
            }
            for &sv in stores {
                if visited.insert((fn_name.clone(), sv, false)) {
                    worklist.push_back((fn_name.clone(), sv, false, depth));
                }
            }
        } else if let OpKind::Cast { v, from, to, .. } = &op.kind {
            let from_kind = types.get(types.peeled(*from)).map(|d| &d.kind);
            let to_kind = types.get(types.peeled(*to)).map(|d| &d.kind);
            if matches!(
                (from_kind, to_kind),
                (
                    Some(TypeKind::RawPointer { pointee: fp, .. }),
                    Some(TypeKind::RawPointer { pointee: tp, .. }),
                ) if types.peeled(*fp) == pointee_ty && types.peeled(*tp) == pointee_ty
            ) {
                if visited.insert((fn_name.clone(), *v, false)) {
                    worklist.push_back((fn_name, *v, false, depth));
                }
            } else if matches!(
                (from_kind, to_kind),
                (
                    Some(TypeKind::Reference {
                        pointee: fp,
                        mutable: false,
                    }),
                    Some(TypeKind::RawPointer { pointee: tp, .. }),
                ) if types.peeled(*fp) == pointee_ty && types.peeled(*tp) == pointee_ty
            ) {
                saw_unwrap_slot = true;
            } else {
                return None;
            }
        } else if let OpKind::RawView {
            root,
            path,
            mutable: false,
        } = &op.kind
        {
            let root_ty = match *root {
                Root::Value(r) => func.values[r].ty,
                Root::Cell(c) => func.cells[c].ty,
            };
            let res_is_pointee_ptr = matches!(
                types.get(types.peeled(func.values[val].ty)).map(|d| &d.kind),
                Some(TypeKind::RawPointer { pointee, .. }) if types.peeled(*pointee) == pointee_ty
            );
            let safe_place = match path.as_slice() {
                [] => types.peeled(root_ty) == pointee_ty,
                [Proj::Deref, rest @ ..] => {
                    matches!(
                        types.get(types.peeled(root_ty)).map(|d| &d.kind),
                        Some(TypeKind::Reference { mutable: false, .. })
                    ) && rest.iter().all(|p| {
                        matches!(
                            p,
                            Proj::Field { .. }
                                | Proj::Downcast { .. }
                                | Proj::Index(_)
                                | Proj::ConstantIndex { .. }
                        )
                    })
                }
                rest => rest.iter().all(|p| {
                    matches!(
                        p,
                        Proj::Field { .. }
                            | Proj::Downcast { .. }
                            | Proj::Index(_)
                            | Proj::ConstantIndex { .. }
                    )
                }),
            };
            if res_is_pointee_ptr && safe_place {
                saw_unwrap_slot = true;
            } else {
                return None;
            }
        } else if let OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            args,
            ..
        } = &op.kind
        {
            let callee_str = interns.str(*link_name)?;
            let callee_name = JsName::new(callee_str.to_owned());
            let is_rc_as_ptr = *rc_as_ptr_memo
                .entry(callee_name.clone())
                .or_insert_with(|| {
                    is_native_rc_as_ptr_callee(table, funcs, cx.heap, &callee_name, pointee_ty)
                });
            if is_rc_as_ptr {
                saw_direct_obj = true;
                continue;
            }
            let is_from_ref = *from_ref_memo.entry(callee_name.clone()).or_insert_with(|| {
                is_immutable_from_ref_helper(table, funcs, &callee_name, pointee_ty)
            });
            if is_from_ref && args.len() == 1 {
                saw_unwrap_slot = true;
                continue;
            }
            // Bounded helper return tracing: every return value of a direct helper must
            // itself come from proven sources (if it flows from a helper parameter, we
            // conservatively verify all direct callers of that helper).
            if depth >= 8 {
                return None;
            }
            let callee_func = funcs.get(&callee_name)?.as_ref().ok()?.borrow();
            let callee_reachable = normal_reachable_blocks(callee_func);
            let mut saw_ret = false;
            for (bb_idx, block) in callee_func.blocks.iter().enumerate() {
                if !callee_reachable[bb_idx] {
                    continue;
                }
                if let RTerm::Return(Some(ret_v)) = block.term {
                    saw_ret = true;
                    if visited.insert((callee_name.clone(), ret_v, false)) {
                        worklist.push_back((callee_name.clone(), ret_v, false, depth + 1));
                    }
                }
            }
            if !saw_ret {
                return None;
            }
        } else {
            return None;
        }
    }

    if !saw_direct_obj && !saw_unwrap_slot {
        return None;
    }
    if !saw_unwrap_slot {
        return Some(ObjIdRawPtrMode::DirectObj);
    }
    if pointee_slots_are_immutable(
        table,
        funcs,
        live,
        cx.heap,
        pointee_ty,
        supported_map_items,
        map_ty,
    ) {
        Some(ObjIdRawPtrMode::UnwrapSlotToObj)
    } else {
        None
    }
}

#[cfg(test)]
mod w9b_tests {
    use super::*;
    use mires_jir_ssa::repr::{FuncBuilder, RCallee};
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::types::{JsFacts, LayoutFacts};
    use mires_object::jir::CallerLocation;

    #[test]
    fn get_result_audit_allows_rc_ptr_eq_and_same_alloc_and_fails_closed() {
        let mut interns = Interns::new();
        let s_op = interns.intern_str("op");
        let bool_ty = TypeId(1);
        let rc_ref_ty = TypeId(2);
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(bool_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: rc_ref_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: bool_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(rc_ref_ty),
        });

        let table = BTreeMap::new();
        let supported_map_items = BTreeMap::new();
        let excluded_replaced_bodies = BTreeMap::new();
        let active_maps = BTreeSet::new();
        let active_iter_types = BTreeMap::new();
        let audited_vtables = BTreeSet::new();
        let virtual_audit = VirtualTraitAudit::default();
        let fn_ptr_audit = FnPtrAudit::default();
        let forwarding_shims = ForwardingShimIndex::default();
        let pure_ptr_helpers = BTreeMap::new();
        let safe_pure_cast_helpers = BTreeSet::new();
        let safe_raw_view_helpers = BTreeSet::new();
        let is_audited_fn = |_: &str| false;
        let lookup_func = |_: &str| -> Option<&Func> { None };
        let shared = SharedFuncAudit {
            table: &table,
            core_crate_id: None,
            supported_map_items: &supported_map_items,
            excluded_replaced_bodies: &excluded_replaced_bodies,
            active_maps: &active_maps,
            active_iter_types: &active_iter_types,
            audited_vtables: &audited_vtables,
            virtual_audit: &virtual_audit,
            fn_ptr_audit: &fn_ptr_audit,
            forwarding_shims: &forwarding_shims,
            used_forwarding_shims: None,
            pure_ptr_helpers: &pure_ptr_helpers,
            safe_pure_cast_helpers: &safe_pure_cast_helpers,
            safe_raw_view_helpers: &safe_raw_view_helpers,
            is_audited_fn: &is_audited_fn,
            lookup_func: &lookup_func,
        };

        let run_case = |semantic: CallSemantic, use_pos: u8| -> CalleeIdentityOutcome {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![rc_ref_ty, rc_ref_ty],
                    result: bool_ty,
                },
            );
            let p0 = b.param(rc_ref_ty, OriginId(0));
            let p1 = b.param(rc_ref_ty, OriginId(0));
            let args = match use_pos {
                0 => vec![p0, p1],
                1 => vec![p1, p0],
                _ => vec![p0, p0],
            };
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 2,
                            },
                            instantiation: 0,
                        },
                        link_name: s_op,
                    },
                    args,
                    track_caller: CallerLocation::None,
                    semantic,
                },
                bool_ty,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            let func = b.finish();
            let uses = FuncUses::build(&func);
            let mut visited_callees = BTreeSet::new();
            get_result_is_identity_free_from(
                &shared,
                &interns,
                "rc_ptr_eq_test",
                &func,
                &uses,
                p0,
                GetRefAuditKind::Direct,
                false,
                2,
                &mut visited_callees,
            )
        };

        for std_op in [StandardOperation::RcPtrEq, StandardOperation::RcSameAlloc] {
            for pos in [0u8, 1, 2] {
                assert_eq!(
                    run_case(CallSemantic::Standard(std_op), pos),
                    CalleeIdentityOutcome::Consumed,
                    "{std_op:?} at arg position {pos} must not observe &Rc<T> map slot identity"
                );
            }
        }
        // Fail closed: ordinary 2-arg call or unrelated standard op must remain Unsafe.
        assert_eq!(
            run_case(CallSemantic::Ordinary, 0),
            CalleeIdentityOutcome::Unsafe
        );
        assert_eq!(
            run_case(CallSemantic::Standard(StandardOperation::RcGetMut), 0),
            CalleeIdentityOutcome::Unsafe
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers move-equivalent Copy/Deref live iterator positives and loop/borrow/param fail-closed negatives"
    )]
    fn wave9b_copied_iter_audit_preserves_live_move_transfers_and_fails_closed() {
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RCallee};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
        use mires_object::jir::types::{
            FieldDescriptor, IntWidth, JsFacts, LayoutFacts, StructMeta,
        };
        use mires_object::jir::CallerLocation;

        let mut interns = Interns::new();
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let bool_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let map_ty = TypeId(3);
        let iter_ty = TypeId(4);
        let ref_iter_ty = TypeId(5);
        let adapter_ty = TypeId(6);
        let ref_adapter_ty = TypeId(7);

        let s_iter = interns.intern_str("SetIter");
        let s_adapter = interns.intern_str("FilterAdapter");
        let s_f0 = interns.intern_str("iter");
        let s_f1 = interns.intern_str("pred");
        let s_size_hint = interns.intern_str("iter_size_hint");
        let s_next = interns.intern_str("iter_next");
        let s_make_iter = interns.intern_str("make_iter");
        let s_consume = interns.intern_str("consume_iter");

        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(bool_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts::plain(u32_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: map_ty,
            name: None,
            kind: TypeKind::Opaque,
            layout: LayoutFacts::sized(8, align4),
            js: JsFacts::plain(map_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: iter_ty,
            name: Some(s_iter),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 100,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_iter,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: JsFacts::plain(iter_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_iter_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: iter_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts::plain(ref_iter_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: adapter_ty,
            name: Some(s_adapter),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 101,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_adapter,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: iter_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: u32_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: JsFacts::plain(adapter_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_adapter_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: adapter_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts::plain(ref_adapter_ty),
        });

        let table = BTreeMap::new();
        let mut supported_map_items = BTreeMap::new();
        supported_map_items.insert(
            JsName::new("iter_next".to_owned()),
            SupportedMapItem {
                map_ty,
                op: CollectionItemOp::HashAux(HashAuxOp::IterNext(HashIterFamily::SetIter)),
                aux_ty: Some(iter_ty),
                kind: NativeCollectionKind::StdHashSet,
            },
        );
        let excluded_replaced_bodies = BTreeMap::new();
        let active_maps = BTreeSet::from([map_ty]);
        let active_iter_types = BTreeMap::from([(iter_ty, BTreeSet::from([map_ty]))]);
        let audited_vtables = BTreeSet::new();
        let virtual_audit = VirtualTraitAudit::default();
        let fn_ptr_audit = FnPtrAudit::default();
        let forwarding_shims = ForwardingShimIndex::default();
        let pure_ptr_helpers = BTreeMap::new();
        let safe_pure_cast_helpers = BTreeSet::new();
        let safe_raw_view_helpers = BTreeSet::new();
        let is_audited_fn = |_: &str| false;
        let lookup_func = |_: &str| -> Option<&Func> { None };
        let shared = SharedFuncAudit {
            table: &table,
            core_crate_id: None,
            supported_map_items: &supported_map_items,
            excluded_replaced_bodies: &excluded_replaced_bodies,
            active_maps: &active_maps,
            active_iter_types: &active_iter_types,
            audited_vtables: &audited_vtables,
            virtual_audit: &virtual_audit,
            fn_ptr_audit: &fn_ptr_audit,
            forwarding_shims: &forwarding_shims,
            used_forwarding_shims: None,
            pure_ptr_helpers: &pure_ptr_helpers,
            safe_pure_cast_helpers: &safe_pure_cast_helpers,
            safe_raw_view_helpers: &safe_raw_view_helpers,
            is_audited_fn: &is_audited_fn,
            lookup_func: &lookup_func,
        };

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: h,
            },
            instantiation: 0,
        };
        let run_audit = |func: &Func| -> bool {
            let mut memo = AuditTypeMemo::default();
            let mut audit = TypeAudit::default();
            NativeTypeAuditor::new(
                "test_fn",
                &shared,
                func,
                &interns,
                AuditItemRole::default(),
                &mut memo,
                &mut audit,
            )
            .audit();
            audit.copied_iter_types.contains(&iter_ty)
        };

        // 1. Positive A: `BorrowView(Value(it))` -> `size_hint(&it) -> u32` BEFORE final `Copy(it)`
        //    (neither `it` nor borrow used after `Copy(it)`) MUST NOT mark `iter_ty` copied!
        {
            let mut b = FuncBuilder::new(
                mk_item(201),
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: u32_ty,
                },
            );
            let it = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(301),
                        link_name: s_make_iter,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                iter_ty,
                OriginId(0),
            );
            let bv = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(it),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_iter_ty,
                OriginId(0),
            );
            let hint = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(302),
                        link_name: s_size_hint,
                    },
                    args: vec![bv],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                u32_ty,
                OriginId(0),
            );
            let moved = b.op(FuncBuilder::ENTRY, OpKind::Copy(it), iter_ty, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(303),
                        link_name: s_consume,
                    },
                    args: vec![moved],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(hint)));
            assert!(
                !run_audit(&b.finish()),
                "prior non-escaping BorrowView(size_hint) before final Copy must keep iter Live"
            );
        }

        // 2. Positive B: loop redefining `it` each iteration with mutually-exclusive `Copy(it)`
        //    arms MUST NOT mark `iter_ty` copied!
        {
            let mut b = FuncBuilder::new(
                mk_item(202),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![bool_ty],
                    result: u32_ty,
                },
            );
            let cond = b.param(bool_ty, OriginId(0));
            let hdr = b.block();
            let bb_then = b.block();
            let bb_else = b.block();
            let bb_latch = b.block();
            let bb_exit = b.block();
            b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(hdr)));
            let it = b.op(
                hdr,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(301),
                        link_name: s_make_iter,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                iter_ty,
                OriginId(0),
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(1, bb_then)],
                    default: BlockTarget::bare(bb_else),
                },
            );
            let c1 = b.op(bb_then, OpKind::Copy(it), iter_ty, OriginId(0));
            b.effect(
                bb_then,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(303),
                        link_name: s_consume,
                    },
                    args: vec![c1],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            b.terminate(bb_then, RTerm::Goto(BlockTarget::bare(bb_latch)));
            let c2 = b.op(bb_else, OpKind::Copy(it), iter_ty, OriginId(0));
            b.effect(
                bb_else,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(303),
                        link_name: s_consume,
                    },
                    args: vec![c2],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            b.terminate(bb_else, RTerm::Goto(BlockTarget::bare(bb_latch)));
            b.terminate(
                bb_latch,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(1, hdr)],
                    default: BlockTarget::bare(bb_exit),
                },
            );
            let z = b.op(
                bb_exit,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            );
            b.terminate(bb_exit, RTerm::Return(Some(z)));
            assert!(
                !run_audit(&b.finish()),
                "mutually-exclusive Copy(it) in a loop redefining `it` every iteration must stay Live"
            );
        }

        // 3. Positive C: outer loop storing fresh `FilterAdapter { iter, pred }` into `Cell(c)`
        //    each iteration, calling `iter_next(&cell.iter)`, then deref-moving `&cell.iter` and
        //    reading disjoint `&cell.pred` afterwards MUST stay Live!
        {
            let mut b = FuncBuilder::new(
                mk_item(203),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![bool_ty],
                    result: u32_ty,
                },
            );
            let cond = b.param(bool_ty, OriginId(0));
            let cell = b.cell(adapter_ty, false, OriginId(0));
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), OriginId(0));
            let hdr = b.block();
            let exit = b.block();
            b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(hdr)));
            let it0 = b.op(
                hdr,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(301),
                        link_name: s_make_iter,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                iter_ty,
                OriginId(0),
            );
            let pred0 = b.op(
                hdr,
                OpKind::Const(ConstTree::Scalar {
                    bits: 7,
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            );
            let agg = b.op(
                hdr,
                OpKind::Aggregate {
                    ty: adapter_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![it0, pred0],
                },
                adapter_ty,
                OriginId(0),
            );
            b.effect(hdr, OpKind::CellStore { cell, v: agg }, OriginId(0));
            let bv_next = b.op(
                hdr,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: vec![Proj::Field {
                        field: 0,
                        ty: iter_ty,
                    }],
                    mutable: false,
                },
                ref_iter_ty,
                OriginId(0),
            );
            b.effect(
                hdr,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(304),
                        link_name: s_next,
                    },
                    args: vec![bv_next],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            let bv_move = b.op(
                hdr,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: vec![Proj::Field {
                        field: 0,
                        ty: iter_ty,
                    }],
                    mutable: false,
                },
                ref_iter_ty,
                OriginId(0),
            );
            let moved = b.op(hdr, OpKind::Deref(bv_move), iter_ty, OriginId(0));
            // Disjoint field `Field(1)` read after moving `Field(0)` must NOT force Snapshot.
            let _bv_pred = b.op(
                hdr,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: vec![Proj::Field {
                        field: 1,
                        ty: u32_ty,
                    }],
                    mutable: false,
                },
                ref_adapter_ty,
                OriginId(0),
            );
            b.effect(
                hdr,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(303),
                        link_name: s_consume,
                    },
                    args: vec![moved],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(1, hdr)],
                    default: BlockTarget::bare(exit),
                },
            );
            let z = b.op(
                exit,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            );
            b.terminate(exit, RTerm::Return(Some(z)));
            assert!(
                !run_audit(&b.finish()),
                "CellStore-killed loop + prior non-escaping iter_next + disjoint field read must stay Live"
            );
        }

        // 4. Negative A (fail-closed): `Copy(it)` inside a loop where `it` is defined OUTSIDE the
        //    loop MUST mark `iter_ty` copied (Snapshot)!
        {
            let mut b = FuncBuilder::new(
                mk_item(204),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![bool_ty],
                    result: u32_ty,
                },
            );
            let cond = b.param(bool_ty, OriginId(0));
            let it = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(301),
                        link_name: s_make_iter,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                iter_ty,
                OriginId(0),
            );
            let hdr = b.block();
            let exit = b.block();
            b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(hdr)));
            let c = b.op(hdr, OpKind::Copy(it), iter_ty, OriginId(0));
            b.effect(
                hdr,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(303),
                        link_name: s_consume,
                    },
                    args: vec![c],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(1, hdr)],
                    default: BlockTarget::bare(exit),
                },
            );
            let z = b.op(
                exit,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            );
            b.terminate(exit, RTerm::Return(Some(z)));
            assert!(
                run_audit(&b.finish()),
                "Copy(it) inside a loop from outer-defined `it` MUST force Snapshot"
            );
        }

        // 5. Negative B (fail-closed): prior `BorrowView(Value(it))` used AFTER `Copy(it)` MUST
        //    mark `iter_ty` copied (Snapshot)!
        {
            let mut b = FuncBuilder::new(
                mk_item(205),
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: u32_ty,
                },
            );
            let it = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(301),
                        link_name: s_make_iter,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                iter_ty,
                OriginId(0),
            );
            let bv = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(it),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_iter_ty,
                OriginId(0),
            );
            let c = b.op(FuncBuilder::ENTRY, OpKind::Copy(it), iter_ty, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(303),
                        link_name: s_consume,
                    },
                    args: vec![c],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            let hint = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(302),
                        link_name: s_size_hint,
                    },
                    args: vec![bv],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                u32_ty,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(hint)));
            assert!(
                run_audit(&b.finish()),
                "BorrowView used AFTER Copy(it) MUST force Snapshot"
            );
        }

        // 6. Negative C (fail-closed): `Deref(param: &Iter)` from a caller-provided reference MUST
        //    mark `iter_ty` copied (Snapshot)!
        {
            let mut b = FuncBuilder::new(
                mk_item(206),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_iter_ty],
                    result: iter_ty,
                },
            );
            let p_ref = b.param(ref_iter_ty, OriginId(0));
            let cloned = b.op(
                FuncBuilder::ENTRY,
                OpKind::Deref(p_ref),
                iter_ty,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cloned)));
            assert!(
                run_audit(&b.finish()),
                "Deref of a parameter &Iter MUST force Snapshot"
            );
        }

        // 7. Positive (Wave 9C): `BorrowView(Cell(iter))` passed to an `RTerm::Invoke` call
        //    (`size_hint(&iter) -> u32`, as emitted under `panic = unwind` in `HashMap::from_iter`
        //    / `HashMap::extend`) before a unique-move `Deref(BorrowView(Cell(iter)))` in the
        //    `normal` successor MUST keep `iter_ty` Live (`!copied_iter_types.contains`).
        //    Fail-closed negatives: passing `bv` on `normal.args` / `unwind.args` OR calling a
        //    borrow-returning `Invoke` MUST force Snapshot.
        {
            let run_invoke_case = |escape_on_edge: bool, return_ref: bool| -> bool {
                let ret_ty = if return_ref { ref_iter_ty } else { u32_ty };
                let mut b = FuncBuilder::new(
                    mk_item(207),
                    Signature {
                        abi: AbiSignature {
                            parameters: 0,
                            ..AbiSignature::default()
                        },
                        arguments: vec![],
                        result: iter_ty,
                    },
                );
                let cell = b.cell(iter_ty, false, OriginId(0));
                let it0 = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(301),
                            link_name: s_make_iter,
                        },
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    iter_ty,
                    OriginId(0),
                );
                b.effect(
                    FuncBuilder::ENTRY,
                    OpKind::CellStore { cell, v: it0 },
                    OriginId(0),
                );
                let bv_hint = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: vec![],
                        mutable: false,
                    },
                    ref_iter_ty,
                    OriginId(0),
                );
                let normal_bb = b.block();
                let unwind_bb = b.block();
                if escape_on_edge {
                    let _ = b.block_param(normal_bb, ref_iter_ty, OriginId(0));
                }
                let normal_target = if escape_on_edge {
                    BlockTarget::new(normal_bb, vec![bv_hint])
                } else {
                    BlockTarget::bare(normal_bb)
                };
                let _inv_res = b.invoke_op(
                    FuncBuilder::ENTRY,
                    crate::jir::repr::CallLikeThrowingOpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(302),
                            link_name: s_size_hint,
                        },
                        args: vec![bv_hint],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    ret_ty,
                    OriginId(0),
                    normal_target,
                    BlockTarget::bare(unwind_bb),
                );
                b.terminate(unwind_bb, RTerm::Unreachable);
                let bv_move = b.op(
                    normal_bb,
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: vec![],
                        mutable: false,
                    },
                    ref_iter_ty,
                    OriginId(0),
                );
                let moved = b.op(normal_bb, OpKind::Deref(bv_move), iter_ty, OriginId(0));
                b.terminate(normal_bb, RTerm::Return(Some(moved)));
                run_audit(&b.finish())
            };

            assert!(
                !run_invoke_case(false, false),
                "prior non-escaping RTerm::Invoke(size_hint) borrow before unique Cell Deref must keep iter Live"
            );
            assert!(
                run_invoke_case(true, false),
                "passing prior borrow on RTerm::Invoke normal edge MUST force Snapshot"
            );
            assert!(
                run_invoke_case(false, true),
                "prior RTerm::Invoke returning a reference MUST force Snapshot"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests WrapperDouble/WrapperDoubleRef closure identity-free propagation and tier2_values_next_reuse_safe positive + negative cases"
    )]
    fn wrapper_double_closure_and_tier2_values_reuse_safe_audit() {
        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::types::{
            EnumBoundaryKind, EnumMeta, FieldDescriptor, FieldKey, VariantDescriptor,
        };

        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_rc_deref = interns.intern_str("rc_deref");
        let s_make_iter = interns.intern_str("make_iter");
        let s_iter_next = interns.intern_str("values_next");
        let s_body_helper = interns.intern_str("body_helper");

        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let unit_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let ref_u32 = TypeId(3);
        let double_ref_u32 = TypeId(4);
        let closure_ty = TypeId(5);
        let ref_closure = TypeId(6);
        let map_ty = TypeId(7);
        let iter_ty = TypeId(8);
        let mut_iter_ty = TypeId(9);
        let opt_ref_u32 = TypeId(10);

        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(unit_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(u32_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: u32_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(ref_u32),
        });
        interns.intern_type(TypeDescriptor {
            id: double_ref_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: ref_u32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(double_ref_u32),
        });
        interns.intern_type(TypeDescriptor {
            id: closure_ty,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 5,
                },
                upvars: vec![double_ref_u32],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(closure_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_closure,
            name: None,
            kind: TypeKind::Reference {
                pointee: closure_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(ref_closure),
        });
        interns.intern_type(TypeDescriptor {
            id: map_ty,
            name: None,
            kind: TypeKind::Tuple(vec![u32_ty]),
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(map_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: iter_ty,
            name: None,
            kind: TypeKind::Tuple(vec![u32_ty]),
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(iter_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: mut_iter_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: iter_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(mut_iter_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: opt_ref_u32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: vec![ref_u32],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: ref_u32,
                                offset: 0,
                            }]),
                        },
                    ]),
                    meta: EnumMeta {
                        structural_eq: false,
                        boundary_kind: EnumBoundaryKind::Option,
                    },
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts::plain(opt_ref_u32),
        });

        let table = BTreeMap::new();
        let mut supported_map_items = BTreeMap::new();
        supported_map_items.insert(
            JsName::new("values_next".to_owned()),
            SupportedMapItem {
                kind: NativeCollectionKind::HostHashMap,
                map_ty,
                aux_ty: None,
                op: CollectionItemOp::HashAux(HashAuxOp::IterNext(HashIterFamily::MapValues)),
            },
        );
        let excluded_replaced_bodies = BTreeMap::new();
        let active_maps = BTreeSet::from([map_ty]);
        let active_iter_types = BTreeMap::new();
        let audited_vtables = BTreeSet::new();
        let virtual_audit = VirtualTraitAudit::default();
        let fn_ptr_audit = FnPtrAudit::default();
        let forwarding_shims = ForwardingShimIndex::default();
        let pure_ptr_helpers = BTreeMap::new();
        let safe_pure_cast_helpers = BTreeSet::new();
        let safe_raw_view_helpers = BTreeSet::new();
        let is_audited_fn = |_: &str| false;
        let lookup_func = |_: &str| -> Option<&Func> { None };
        let shared = SharedFuncAudit {
            table: &table,
            core_crate_id: None,
            supported_map_items: &supported_map_items,
            excluded_replaced_bodies: &excluded_replaced_bodies,
            active_maps: &active_maps,
            active_iter_types: &active_iter_types,
            audited_vtables: &audited_vtables,
            virtual_audit: &virtual_audit,
            fn_ptr_audit: &fn_ptr_audit,
            forwarding_shims: &forwarding_shims,
            used_forwarding_shims: None,
            pure_ptr_helpers: &pure_ptr_helpers,
            safe_pure_cast_helpers: &safe_pure_cast_helpers,
            safe_raw_view_helpers: &safe_raw_view_helpers,
            is_audited_fn: &is_audited_fn,
            lookup_func: &lookup_func,
        };
        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: h,
            },
            instantiation: 0,
        };

        // 1. `Direct` -> `BorrowView([])` (`Double`) -> `Aggregate` (`WrapperDouble(0)`) ->
        //    `BorrowView([])` (`WrapperDoubleRef(0)`) -> `Deref` -> `Field(0)` -> `Deref` ->
        //    `NativeRcDeref` must prove `CalleeIdentityOutcome::Consumed`.
        {
            let mut b = FuncBuilder::new(
                mk_item(400),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_u32],
                    result: u32_ty,
                },
            );
            let p0 = b.param(ref_u32, OriginId(0));
            let dbl = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(p0),
                    path: vec![],
                    mutable: false,
                },
                double_ref_u32,
                OriginId(0),
            );
            let cl = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: closure_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![dbl],
                },
                closure_ty,
                OriginId(0),
            );
            let cl_ref = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(cl),
                    path: vec![],
                    mutable: false,
                },
                ref_closure,
                OriginId(0),
            );
            let cl_val = b.op(
                FuncBuilder::ENTRY,
                OpKind::Deref(cl_ref),
                closure_ty,
                OriginId(0),
            );
            let dbl2 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: cl_val,
                    variant: None,
                    field: 0,
                },
                double_ref_u32,
                OriginId(0),
            );
            let dir = b.op(
                FuncBuilder::ENTRY,
                OpKind::Deref(dbl2),
                ref_u32,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(401),
                        link_name: s_rc_deref,
                    },
                    args: vec![dir],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                },
                u32_ty,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            let func = b.finish();
            let uses = FuncUses::build(&func);
            let mut visited = BTreeSet::new();
            assert_eq!(
                get_result_is_identity_free_from(
                    &shared,
                    &interns,
                    "closure_capture_test",
                    &func,
                    &uses,
                    p0,
                    GetRefAuditKind::Direct,
                    false,
                    8,
                    &mut visited,
                ),
                CalleeIdentityOutcome::Consumed,
                "non-move closure capturing &V by ref (WrapperDouble/WrapperDoubleRef) must remain identity-free"
            );
        }

        // 2. `tier2_values_next_reuse_safe` positive (local iter_cell loop with body call) vs
        //    negative (overlapping second `.next()` before reading first result).
        let run_reuse_case = |overlapping_second_next: bool| -> bool {
            let mut b = FuncBuilder::new(
                mk_item(410),
                Signature {
                    abi: AbiSignature {
                        parameters: 0,
                        ..AbiSignature::default()
                    },
                    arguments: vec![],
                    result: unit_ty,
                },
            );
            let iter_cell = b.cell(iter_ty, false, OriginId(0));
            let it0 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(411),
                        link_name: s_make_iter,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                iter_ty,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore {
                    cell: iter_cell,
                    v: it0,
                },
                OriginId(0),
            );
            let loop_bb = b.block();
            let body_bb = b.block();
            let exit_bb = b.block();
            b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(loop_bb)));

            let iter_ref = b.op(
                loop_bb,
                OpKind::BorrowView {
                    root: Root::Cell(iter_cell),
                    path: vec![],
                    mutable: true,
                },
                mut_iter_ty,
                OriginId(0),
            );
            let opt = b.op(
                loop_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(412),
                        link_name: s_iter_next,
                    },
                    args: vec![iter_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                opt_ref_u32,
                OriginId(0),
            );
            let discr = b.op(loop_bb, OpKind::Discriminant(opt), u32_ty, OriginId(0));
            b.terminate(
                loop_bb,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: u32_ty,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget::bare(exit_bb),
                    }],
                    default: BlockTarget::bare(body_bb),
                },
            );

            let elem = b.op(
                body_bb,
                OpKind::Field {
                    base: opt,
                    variant: Some(1),
                    field: 0,
                },
                ref_u32,
                OriginId(0),
            );
            if overlapping_second_next {
                let iter_ref2 = b.op(
                    body_bb,
                    OpKind::BorrowView {
                        root: Root::Cell(iter_cell),
                        path: vec![],
                        mutable: true,
                    },
                    mut_iter_ty,
                    OriginId(0),
                );
                let _ = b.op(
                    body_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(412),
                            link_name: s_iter_next,
                        },
                        args: vec![iter_ref2],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    opt_ref_u32,
                    OriginId(0),
                );
            }
            let _val = b.op(body_bb, OpKind::Deref(elem), u32_ty, OriginId(0));
            let _ = b.op(
                body_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(413),
                        link_name: s_body_helper,
                    },
                    args: vec![elem],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                unit_ty,
                OriginId(0),
            );
            b.terminate(body_bb, RTerm::Goto(BlockTarget::bare(loop_bb)));
            b.terminate(exit_bb, RTerm::Return(None));

            let func = b.finish();
            let uses = FuncUses::build(&func);
            tier2_values_next_reuse_safe(
                &shared,
                &interns.types,
                &interns,
                &func,
                &uses,
                map_ty,
                loop_bb,
                1,
                &[iter_ref],
                opt,
            )
        };

        assert!(
            run_reuse_case(false),
            "unaliased local Values loop calling non-escaping helper must pass tier2_values_next_reuse_safe"
        );
        assert!(
            !run_reuse_case(true),
            "reading first Values::next result after a second Values::next MUST fail closed"
        );
    }
}
