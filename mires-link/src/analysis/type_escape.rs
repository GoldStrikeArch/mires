//! Shared whole-program type-escape audit, boundary classification, and `TypeTable` traversal.
//!
//! Representation planners ([`crate::plan::enum_repr`], [`crate::plan::smi_fields`], and
//! [`crate::plan::soa_vec`]) all ask overlapping whole-program questions about which [`TypeId`]s
//! escape across exports, host/FFI boundaries, `#[repr(C)]` layouts, `dyn` vtables, statics,
//! raw pointers, transmutes, `UnsafeCell`s, or unlowered/declined items.
//!
//! This module is the single source of truth for:
//! - [`TypeEscapeFlags`] and [`TypeEscapeAudit`]: compact bitmask facts and incremental
//!   transitive closure propagation over `TypeTable` / global descriptor maps.
//! - [`for_each_child_type`] and [`visit_reachable_types`]: one exhaustive `TypeKind` traversal
//!   replacing duplicated recursive matchers across planners.
//! - [`body_mentioned_types`] and [`func_referenced_types`]: canonical JIR-S / JIR-R type-mention
//!   collectors.
//! - [`descriptor_escape_flags`], [`is_js_boundary_item`], [`is_root_or_js_boundary_item`], and
//!   [`audit_post_ssa_boundaries`]: shared boundary classification helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::{BitOr, BitOrAssign};

use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, BodySemantic, Callee, Operand, OperandKind, Place, Projection, Rvalue, StatementKind,
    Terminator, TypeId,
};
use mires_object::jir::types::{
    BoundaryKind, NominalAbi, PinnedBoundary, TypeDescriptor, TypeKind, TypeTable,
};
use mires_object::object::ItemKind;

use crate::analysis::heap::is_unsafe_cell_descriptor;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{Func, OpKind};
use crate::opts::Opts;
use crate::ptr_key::{InternsKey as BrandedInternsKey, TypeTableKey as BrandedTypeTableKey};

/// Identity key for a borrowed [`TypeTable`] allocation during a single immutable pass.
///
/// Used solely to deduplicate per-table caches/indices across items sharing one `Arc<Interns>`
/// without repeating raw pointer-to-`usize` casts.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) struct TypeTableKey(usize);

impl TypeTableKey {
    /// Returns the identity key for `table`.
    #[inline]
    pub(crate) fn of(table: &TypeTable) -> Self {
        Self(BrandedTypeTableKey::new(table).as_usize())
    }
}

/// Identity key for a borrowed [`Interns`] allocation during a single immutable pass.
///
/// Used solely to deduplicate per-`Interns` traversals and caches across items sharing one
/// `Arc<Interns>` without repeating raw pointer-to-`usize` casts.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) struct InternsKey(usize);

impl InternsKey {
    /// Returns the identity key for `interns`.
    #[inline]
    pub(crate) fn of(interns: &Interns) -> Self {
        Self(BrandedInternsKey::new(interns).as_usize())
    }

    /// Raw address value for bridging tables not yet migrated to [`InternsKey`].
    #[inline]
    pub(crate) const fn as_usize(self) -> usize {
        self.0
    }
}

/// Canonical finite-or-all set replacing correlated `(bool, BTreeSet<T>)` pairs where
/// `All` absorbs every element and makes impossible states (saturated with stale items)
/// unrepresentable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum TrackedSet<T> {
    Specific(BTreeSet<T>),
    All,
}

impl<T> Default for TrackedSet<T> {
    #[inline]
    fn default() -> Self {
        Self::Specific(BTreeSet::new())
    }
}

impl<T: Ord> TrackedSet<T> {
    /// Builds a [`TrackedSet`] from a legacy `(all, specific)` pair.
    #[inline]
    pub(crate) fn from_parts(all: bool, specific: BTreeSet<T>) -> Self {
        if all {
            Self::All
        } else {
            Self::Specific(specific)
        }
    }

    /// Splits this set into `(all, specific)` for compatibility seams.
    #[inline]
    pub(crate) fn into_parts(self) -> (bool, BTreeSet<T>) {
        match self {
            Self::All => (true, BTreeSet::new()),
            Self::Specific(set) => (false, set),
        }
    }

    /// Returns `true` iff `self` is [`Self::All`] or contains `value`.
    #[inline]
    pub(crate) fn contains(&self, value: &T) -> bool {
        match self {
            Self::All => true,
            Self::Specific(set) => set.contains(value),
        }
    }

    /// Returns `true` iff `self` is [`Self::Specific`] with zero elements.
    #[cfg(test)]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        matches!(self, Self::Specific(set) if set.is_empty())
    }

    /// Returns `true` iff `self` is saturated to [`Self::All`].
    #[inline]
    pub(crate) fn is_all(&self) -> bool {
        matches!(self, Self::All)
    }

    /// Inserts `value` when still finite; no-op once saturated to [`Self::All`].
    #[inline]
    pub(crate) fn insert(&mut self, value: T) -> bool {
        match self {
            Self::All => false,
            Self::Specific(set) => set.insert(value),
        }
    }

    /// Saturates this set to [`Self::All`], releasing any finite backing storage.
    #[inline]
    pub(crate) fn saturate(&mut self) {
        *self = Self::All;
    }

    /// Extends this set with an iterator of elements when still finite.
    #[inline]
    pub(crate) fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        if let Self::Specific(set) = self {
            set.extend(iter);
        }
    }

    /// Unions `other` into `self`, saturating to [`Self::All`] if either side is `All`.
    #[inline]
    pub(crate) fn merge(&mut self, other: Self) {
        match (&mut *self, other) {
            (Self::All, _) => {}
            (_, Self::All) => *self = Self::All,
            (Self::Specific(dst), Self::Specific(src)) => dst.extend(src),
        }
    }

    /// Returns the finite element slice iterator when [`Self::Specific`], or `None` when [`Self::All`].
    #[cfg(test)]
    #[inline]
    pub(crate) fn as_specific(&self) -> Option<&BTreeSet<T>> {
        match self {
            Self::Specific(set) => Some(set),
            Self::All => None,
        }
    }
}

/// Compact `Copy` bitmask of whole-program escape, boundary, and pinning facts for a [`TypeId`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) struct TypeEscapeFlags(u16);

impl TypeEscapeFlags {
    pub(crate) const NONE: Self = Self(0);
    /// Crosses a module export, import, `.d.ts`, root entry, or JS marshal/codec ABI boundary.
    pub(crate) const EXPORTED: Self = Self(1 << 0);
    /// Crosses a host/JS/FFI boundary (`PinnedBoundary::Host`, host/raw-JS/external-foreign/
    /// non-opaque-runtime call, or JS boundary item).
    pub(crate) const HOST_BOUNDARY: Self = Self(1 << 1);
    /// Descriptor carries `NominalAbi::C` (`#[repr(C)]`).
    pub(crate) const REPR_C: Self = Self(1 << 2);
    /// Concrete type erased behind a `dyn Trait` vtable (`Body::Vtable` or `ConstTree::Dyn`).
    pub(crate) const VTABLE_CONCRETE: Self = Self(1 << 3);
    /// Address taken via raw pointer, reference, or reborrow.
    pub(crate) const RAW_PTR_TAKEN: Self = Self(1 << 4);
    /// Participates in a non-trivial `Transmute` / `PtrToPtr` cast or `transmute*` intrinsic.
    pub(crate) const TRANSMUTED: Self = Self(1 << 5);
    /// `UnsafeCell` / `SyncUnsafeCell` interior-mutability wrapper descriptor.
    pub(crate) const UNSAFE_CELL: Self = Self(1 << 6);
    /// Reachable from an `ItemKind::Static` item's type or initializer.
    pub(crate) const STATIC_INIT: Self = Self(1 << 7);
    /// Crosses a non-offered / fallback / declined / repr-overridden item, unoffered
    /// call/drop/fn-ptr/vtable, or explicit retry exclusion.
    pub(crate) const UNLOWERED_REF: Self = Self(1 << 8);
    /// Subject to in-place mutation (`&mut`, raw pointer, field/discriminant write, `static mut`,
    /// `UnsafeCell`, `CopyNonOverlapping`, or pointer-level cast).
    pub(crate) const MUTATED: Self = Self(1 << 9);
    /// Disqualified from link-time single-field newtype erasure (special container/range struct,
    /// `ConstTree::Aggregate` shape mismatch, static path field key, `#[repr(C)]`, vtable, etc.).
    pub(crate) const NEWTYPE_PINNED: Self = Self(1 << 10);

    /// Flags that pin an enum to its baseline `EnumRepr::Tag` representation.
    pub(crate) const ENUM_PINNED: Self =
        Self(Self::EXPORTED.0 | Self::HOST_BOUNDARY.0 | Self::REPR_C.0 | Self::UNLOWERED_REF.0);

    /// Flags propagated across boundary type-closure walks (used to distinguish exported /
    /// host-escaping `BoundaryKind::HostHashMap` instances from purely internal ones).
    pub(crate) const BOUNDARY_WALK: Self =
        Self(Self::EXPORTED.0 | Self::HOST_BOUNDARY.0 | Self::UNLOWERED_REF.0);

    /// Flags that disqualify a struct from signed-`Int32` Smi `u32` field storage.
    pub(crate) const SMI_DISQUALIFIED: Self =
        Self(Self::ENUM_PINNED.0 | Self::STATIC_INIT.0 | Self::TRANSMUTED.0);

    /// Whole-program item-boundary flags that disqualify a candidate element type from SoA.
    /// `VTABLE_CONCRETE` is audited per-vtable by `soa_vec::discover::audit_vtable_items` so
    /// outer structs containing SoA fields can implement `dyn Trait`.
    pub(crate) const SOA_BOUNDARY_DISQUALIFIED: Self = Self(
        Self::EXPORTED.0 | Self::HOST_BOUNDARY.0 | Self::STATIC_INIT.0 | Self::UNLOWERED_REF.0,
    );

    /// Mask of JS-boundary escape flags (`EXPORTED | HOST_BOUNDARY`) that do NOT cross an opaque
    /// `BoundaryKind::HostBox` handle wrapper into its inner `T` payload.
    pub(crate) const HOST_BOX_OPAQUE_MASK: Self = Self(Self::EXPORTED.0 | Self::HOST_BOUNDARY.0);

    #[inline]
    pub(crate) const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub(crate) const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub(crate) const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub(crate) const fn difference(self, mask: Self) -> Self {
        Self(self.0 & !mask.0)
    }

    #[inline]
    pub(crate) fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

impl BitOr for TypeEscapeFlags {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for TypeEscapeFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.insert(rhs);
    }
}

/// Whole-program per-[`TypeId`] escape and boundary audit.
///
/// Tracks both directly stamped descriptor/site facts (`flags`) and which flag bits have already
/// had their full transitive type closure propagated (`closure_done`), so repeated multi-flag
/// boundary walks stay linear without maintaining separate `visited_*` sets per predicate.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct TypeEscapeAudit {
    flags: BTreeMap<TypeId, TypeEscapeFlags>,
    closure_done: BTreeMap<TypeId, TypeEscapeFlags>,
}

impl TypeEscapeAudit {
    /// Returns all flags currently recorded for `ty`.
    #[inline]
    pub(crate) fn flags(&self, ty: TypeId) -> TypeEscapeFlags {
        self.flags
            .get(&ty)
            .copied()
            .unwrap_or(TypeEscapeFlags::NONE)
    }

    /// Whether `ty` carries every bit in `flag`.
    #[inline]
    pub(crate) fn has(&self, ty: TypeId, flag: TypeEscapeFlags) -> bool {
        self.flags(ty).contains(flag)
    }

    /// Whether `ty` carries any bit in `mask`.
    #[inline]
    pub(crate) fn intersects(&self, ty: TypeId, mask: TypeEscapeFlags) -> bool {
        self.flags(ty).intersects(mask)
    }

    /// Whether `ty` is pinned to baseline `EnumRepr::Tag`.
    #[inline]
    pub(crate) fn is_enum_pinned(&self, ty: TypeId) -> bool {
        self.intersects(ty, TypeEscapeFlags::ENUM_PINNED)
    }

    /// Whether `ty` is disqualified from signed-`Int32` Smi `u32` struct-field storage.
    #[inline]
    pub(crate) fn is_smi_disqualified(&self, ty: TypeId) -> bool {
        self.intersects(ty, TypeEscapeFlags::SMI_DISQUALIFIED)
    }

    /// Whether `ty` crossed a whole-program boundary that disqualifies SoA layout.
    #[inline]
    pub(crate) fn is_soa_boundary_disqualified(&self, ty: TypeId) -> bool {
        self.intersects(ty, TypeEscapeFlags::SOA_BOUNDARY_DISQUALIFIED)
    }

    /// Yields every [`TypeId`] that was reached by a transitive closure walk carrying any bit
    /// in `mask` (excluding types only pinned via [`Self::mark_direct`]).
    pub(crate) fn types_with_closure_flags(
        &self,
        mask: TypeEscapeFlags,
    ) -> impl Iterator<Item = TypeId> + '_ {
        self.closure_done
            .iter()
            .filter_map(move |(&ty, &done)| done.intersects(mask).then_some(ty))
    }

    /// Records `flags` directly on `ty` without walking its children or marking `closure_done`.
    #[inline]
    pub(crate) fn mark_direct(&mut self, ty: TypeId, flags: TypeEscapeFlags) {
        if !flags.is_empty() {
            self.flags.entry(ty).or_default().insert(flags);
        }
    }

    /// Propagates `flags` across `root` and every type transitively reachable through
    /// [`ChildTypeMode::Full`], resolving descriptors in `interns.types` then `global`.
    pub(crate) fn mark_closure(
        &mut self,
        root: TypeId,
        flags: TypeEscapeFlags,
        interns: &Interns,
        global: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        self.mark_closure_with(
            [root],
            flags,
            |ty| lookup_desc(ty, &interns.types, global),
            Some(interns),
        );
    }

    /// Propagates `flags` across `root` and every transitively reachable type in `global`.
    pub(crate) fn mark_closure_global(
        &mut self,
        root: TypeId,
        flags: TypeEscapeFlags,
        global: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        self.mark_closure_with([root], flags, |ty| global.get(&ty), None);
    }

    /// Propagates `flags` across `roots` and every transitively reachable type in a single
    /// item's local [`TypeTable`].
    pub(crate) fn mark_closure_local(
        &mut self,
        roots: impl IntoIterator<Item = TypeId>,
        flags: TypeEscapeFlags,
        types: &TypeTable,
        interns: Option<&Interns>,
    ) {
        self.mark_closure_with(roots, flags, |ty| types.get(ty), interns);
    }

    /// Core worklist closure propagator: stamps `flags` onto every [`TypeId`] reachable from
    /// `roots` under [`ChildTypeMode::Full`], skipping nodes whose `closure_done` already covers
    /// every bit of `flags` and respecting [`child_escape_flags`] across opaque `HostBox<T>`.
    pub(crate) fn mark_closure_with<'a>(
        &mut self,
        roots: impl IntoIterator<Item = TypeId>,
        flags: TypeEscapeFlags,
        lookup: impl Fn(TypeId) -> Option<&'a TypeDescriptor>,
        interns: Option<&Interns>,
    ) {
        if flags.is_empty() {
            return;
        }
        let mut stack: Vec<(TypeId, TypeEscapeFlags)> =
            roots.into_iter().map(|ty| (ty, flags)).collect();
        while let Some((ty, cur_flags)) = stack.pop() {
            if cur_flags.is_empty() {
                continue;
            }
            let done = self.closure_done.entry(ty).or_default();
            let new_flags = cur_flags.difference(*done);
            if new_flags.is_empty() {
                continue;
            }
            done.insert(new_flags);
            self.flags.entry(ty).or_default().insert(new_flags);
            let Some(desc) = lookup(ty) else {
                continue;
            };
            let child_flags = child_escape_flags(desc, new_flags);
            if child_flags.is_empty() {
                continue;
            }
            for_each_child_type(desc, interns, ChildTypeMode::Full, |child| {
                if !self
                    .closure_done
                    .get(&child)
                    .is_some_and(|d| d.contains(child_flags))
                {
                    stack.push((child, child_flags));
                }
            });
        }
    }
}

/// Outcome of auditing whole-program item boundaries over post-SSA functions.
pub(crate) enum PostSsaBoundaryAudit {
    /// Every live non-JIR / boundary item had inspectable metadata; `audit` holds the
    /// transitive boundary escape flags for every mentioned type.
    Complete(TypeEscapeAudit),
    /// A live opaque item lacked JIR body/func/interns metadata, so fail-closed planners must
    /// conservatively disqualify all candidates.
    OpaqueItem { item: JsName, reason: &'static str },
}

/// Audits whole-program item-level boundaries across `effective_live` post-SSA items.
///
/// Marks types crossing `repr_bodies`, `Alloc`/`Import`/`Const`/`Vtable` items, boundary
/// `Static`s, declined functions, and exported/root/JS-boundary function signatures into a
/// [`TypeEscapeAudit`]. Returns [`PostSsaBoundaryAudit::OpaqueItem`] if any non-synthesized live
/// item lacks inspectable metadata.
pub(crate) fn audit_post_ssa_boundaries<F: std::borrow::Borrow<Func>, V>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    effective_live: &BTreeSet<JsName>,
    opts: &Opts,
    is_synthesized_opaque: impl Fn(&str, &LinkItem) -> bool,
) -> PostSsaBoundaryAudit {
    audit_post_ssa_boundaries_with_repr(
        table,
        funcs,
        repr_bodies,
        effective_live,
        opts,
        is_synthesized_opaque,
        |_| false,
    )
}

/// Variant of [`audit_post_ssa_boundaries`] that skips `UNLOWERED_REF` taint on `repr_bodies`
/// entries proven inert by `is_inert_repr_body` (e.g. empty no-op drop stubs or unconditional
/// constant-Error unreachable fallback traps that never read/write any parameter, global, or
/// Rust value representation).
pub(crate) fn audit_post_ssa_boundaries_with_repr<F: std::borrow::Borrow<Func>, V>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    effective_live: &BTreeSet<JsName>,
    opts: &Opts,
    is_synthesized_opaque: impl Fn(&str, &LinkItem) -> bool,
    is_inert_repr_body: impl Fn(&V) -> bool,
) -> PostSsaBoundaryAudit {
    let mut audit = TypeEscapeAudit::default();

    for name in effective_live {
        let Some(item) = table.get(name) else {
            continue;
        };

        if let Some(repr_body) = repr_bodies.get(name) {
            if is_inert_repr_body(repr_body) {
                continue;
            }
            if let (Some(body), Some(interns)) = (item.jir.body(), item.jir.interns()) {
                audit.mark_closure_local(
                    body_mentioned_types(body),
                    TypeEscapeFlags::UNLOWERED_REF,
                    &interns.types,
                    Some(interns),
                );
            } else if let (Some(Ok(func)), Some(interns)) = (funcs.get(name), item.jir.interns()) {
                audit.mark_closure_local(
                    func_referenced_types(func.borrow()),
                    TypeEscapeFlags::UNLOWERED_REF,
                    &interns.types,
                    Some(interns),
                );
            } else {
                return PostSsaBoundaryAudit::OpaqueItem {
                    item: name.clone(),
                    reason: "repr_body lacks body/func metadata",
                };
            }
            continue;
        }

        match item.kind {
            ItemKind::Alloc | ItemKind::Import | ItemKind::Const => {
                if let (Some(body), Some(interns)) = (item.jir.body(), item.jir.interns()) {
                    let flags = if item.kind == ItemKind::Import {
                        TypeEscapeFlags::EXPORTED | TypeEscapeFlags::HOST_BOUNDARY
                    } else {
                        TypeEscapeFlags::UNLOWERED_REF
                    };
                    audit.mark_closure_local(
                        body_mentioned_types(body),
                        flags,
                        &interns.types,
                        Some(interns),
                    );
                }
                continue;
            }
            ItemKind::Vtable => {
                if let (Some(body), Some(interns)) = (item.jir.body(), item.jir.interns()) {
                    audit.mark_closure_local(
                        body_mentioned_types(body),
                        TypeEscapeFlags::VTABLE_CONCRETE,
                        &interns.types,
                        Some(interns),
                    );
                } else if !is_synthesized_opaque(name.as_str(), item) {
                    return PostSsaBoundaryAudit::OpaqueItem {
                        item: name.clone(),
                        reason: "Vtable item has no JIR body",
                    };
                }
                continue;
            }
            ItemKind::Static => {
                if let (Some(body), Some(interns)) = (item.jir.body(), item.jir.interns()) {
                    if is_root_or_js_boundary_item(item, opts) {
                        audit.mark_closure_local(
                            body_mentioned_types(body),
                            TypeEscapeFlags::EXPORTED | TypeEscapeFlags::STATIC_INIT,
                            &interns.types,
                            Some(interns),
                        );
                    } else if !body.is_static() {
                        audit.mark_closure_local(
                            body_mentioned_types(body),
                            TypeEscapeFlags::STATIC_INIT,
                            &interns.types,
                            Some(interns),
                        );
                    }
                } else if !is_synthesized_opaque(name.as_str(), item) {
                    return PostSsaBoundaryAudit::OpaqueItem {
                        item: name.clone(),
                        reason: "Static item has no JIR body",
                    };
                }
                continue;
            }
            ItemKind::Fn => {}
        }

        let Some(Ok(func)) = funcs.get(name) else {
            if let (Some(body), Some(interns)) = (item.jir.body(), item.jir.interns()) {
                audit.mark_closure_local(
                    body_mentioned_types(body),
                    TypeEscapeFlags::UNLOWERED_REF,
                    &interns.types,
                    Some(interns),
                );
            } else if !is_synthesized_opaque(name.as_str(), item) {
                return PostSsaBoundaryAudit::OpaqueItem {
                    item: name.clone(),
                    reason: "non-JIR fn has no JIR body",
                };
            }
            continue;
        };

        let func: &Func = func.borrow();
        let Some(interns) = item.jir.interns() else {
            return PostSsaBoundaryAudit::OpaqueItem {
                item: name.clone(),
                reason: "fn missing interns",
            };
        };

        if is_root_or_js_boundary_item(item, opts) {
            let sig_roots = func
                .sig
                .arguments
                .iter()
                .copied()
                .chain(std::iter::once(func.sig.result));
            audit.mark_closure_local(
                sig_roots,
                TypeEscapeFlags::EXPORTED | TypeEscapeFlags::HOST_BOUNDARY,
                &interns.types,
                Some(interns),
            );
        }
    }

    PostSsaBoundaryAudit::Complete(audit)
}

/// Filters closure-propagated `flags` across `desc`: `BoundaryKind::HostBox` (`mires::HostBox<T>`)
/// exposes only its opaque JS handle wrapper across exports/host calls, never `T`'s fields or
/// `.TAG`, so `EXPORTED` / `HOST_BOUNDARY` do not transitively taint `T` through `HostBox<T>`
/// (while `UNLOWERED_REF`, `STATIC_INIT`, `TRANSMUTED`, `MUTATED`, etc. still propagate into `T`).
#[inline]
pub(crate) fn child_escape_flags(desc: &TypeDescriptor, flags: TypeEscapeFlags) -> TypeEscapeFlags {
    if desc.boundary_kind() == BoundaryKind::HostBox {
        flags.difference(TypeEscapeFlags::HOST_BOX_OPAQUE_MASK)
    } else {
        flags
    }
}

/// Intrinsic descriptor-level escape flags (`REPR_C`, `HOST_BOUNDARY`, `UNSAFE_CELL`).
pub(crate) fn descriptor_escape_flags(desc: &TypeDescriptor, interns: &Interns) -> TypeEscapeFlags {
    let mut flags = TypeEscapeFlags::NONE;
    if desc.abi() == NominalAbi::C {
        flags.insert(TypeEscapeFlags::REPR_C);
    }
    if desc.boundary() == PinnedBoundary::Host {
        flags.insert(TypeEscapeFlags::HOST_BOUNDARY);
    }
    if is_unsafe_cell_descriptor(desc, interns) {
        flags.insert(TypeEscapeFlags::UNSAFE_CELL);
    }
    flags
}

/// Whether `semantic` is a compiler-generated JS export/marshaling/codec boundary body.
#[inline]
pub(crate) const fn is_js_boundary_semantic(semantic: BodySemantic) -> bool {
    matches!(
        semantic,
        BodySemantic::JsExportOut
            | BodySemantic::JsMarshalToJs
            | BodySemantic::JsMarshalFromJs
            | BodySemantic::JsCodecToJs
            | BodySemantic::JsCodecFromJs
    )
}

/// Whether `item` crosses the JS export/import/`.d.ts`/marshaling boundary.
#[inline]
pub(crate) fn is_js_boundary_item(item: &LinkItem) -> bool {
    item.linkage.is_exported()
        || item.kind == ItemKind::Import
        || item.dts.is_some()
        || item
            .jir
            .body()
            .and_then(Body::semantic)
            .is_some_and(is_js_boundary_semantic)
}

/// Whether `item` is either a JS boundary item or an explicit linker root in `opts.roots`.
#[inline]
pub(crate) fn is_root_or_js_boundary_item(item: &LinkItem, opts: &Opts) -> bool {
    is_js_boundary_item(item) || opts.roots.iter().any(|r| r == item.name.as_str())
}

/// Merges every unique [`Interns::types`] descriptor table across the given `interns` universes
/// into one global map.
pub(crate) fn build_global_type_map_from_interns<'a>(
    interns: impl IntoIterator<Item = &'a Interns>,
) -> BTreeMap<TypeId, TypeDescriptor> {
    let mut out = BTreeMap::new();
    let mut seen_interns: BTreeSet<BrandedInternsKey<'a>> = BTreeSet::new();
    for interns in interns {
        if !seen_interns.insert(BrandedInternsKey::new(interns)) {
            continue;
        }
        for desc in interns.types.iter() {
            out.entry(desc.id).or_insert_with(|| desc.clone());
        }
    }
    out
}

/// Merges every unique [`Interns::types`] descriptor table across `table` into one global map.
pub(crate) fn build_global_type_map(
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeMap<TypeId, TypeDescriptor> {
    build_global_type_map_from_interns(table.values().filter_map(|item| item.jir.interns()))
}

/// Looks up `ty` in `local`, falling back to the merged `global` map.
#[inline]
pub(crate) fn lookup_desc<'a>(
    ty: TypeId,
    local: &'a TypeTable,
    global: &'a BTreeMap<TypeId, TypeDescriptor>,
) -> Option<&'a TypeDescriptor> {
    local.get(ty).or_else(|| global.get(&ty))
}

/// Exact cycle guard for short linear type-wrapper chains (`0..=8` inline without heap
/// allocation, spilling to a [`BTreeSet`] only for unusually deep chains).
pub(crate) enum TypeCycleGuard {
    Inline { buf: [TypeId; 8], len: u8 },
    Spill(BTreeSet<TypeId>),
}

impl Default for TypeCycleGuard {
    #[inline]
    fn default() -> Self {
        Self::Inline {
            buf: [TypeId(0); 8],
            len: 0,
        }
    }
}

impl TypeCycleGuard {
    /// Records `ty` and returns `true` if it has not been seen yet.
    #[inline]
    pub(crate) fn insert(&mut self, ty: TypeId) -> bool {
        match self {
            Self::Spill(set) => set.insert(ty),
            Self::Inline { buf, len } => {
                let n = usize::from(*len);
                if buf[..n].contains(&ty) {
                    return false;
                }
                if n < buf.len() {
                    buf[n] = ty;
                    *len += 1;
                    return true;
                }
                let mut set: BTreeSet<TypeId> = buf.iter().copied().collect();
                set.insert(ty);
                *self = Self::Spill(set);
                true
            }
        }
    }
}

/// One transparent-wrapper or `Pattern` peel step from `desc`, excluding self-loops.
#[inline]
pub(crate) fn transparent_step(desc: &TypeDescriptor) -> Option<TypeId> {
    if let Some(inner) = desc.js.transparent {
        return (inner.ty != desc.id).then_some(inner.ty);
    }
    if let TypeKind::Pattern(base) = desc.kind {
        return (base != desc.id).then_some(base);
    }
    None
}

/// Follows `desc.js.peeled` in `global` until reaching a fixed point or detecting a cycle.
pub(crate) fn peel_global(mut ty: TypeId, global: &BTreeMap<TypeId, TypeDescriptor>) -> TypeId {
    // Fast path for the common 0- or 1-hop case: zero cycle-guard overhead.
    let Some(first) = global.get(&ty) else {
        return ty;
    };
    if first.js.peeled == ty {
        return ty;
    }
    let start = ty;
    ty = first.js.peeled;
    let Some(second) = global.get(&ty) else {
        return ty;
    };
    if second.js.peeled == ty {
        return ty;
    }
    let mut seen = TypeCycleGuard::default();
    seen.insert(start);
    while seen.insert(ty) {
        let Some(desc) = global.get(&ty) else {
            break;
        };
        if desc.js.peeled == ty {
            break;
        }
        ty = desc.js.peeled;
    }
    ty
}

/// Controls which child edges [`for_each_child_type`] yields for a [`TypeDescriptor`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ChildTypeMode {
    /// Structural storage containment: transparent wrappers, pointers, slices, arrays, patterns,
    /// tuples, ADT variant fields, closure upvars, and coroutine upvars/saved locals. Excludes
    /// phantom `Adt::args` and `FnDef`/`FnPtr` signatures.
    Structural,
    /// Full reachability closure: structural edges plus `js.peeled`, `js.unsized_tail`,
    /// `js.fields`, `Adt::args`, coroutine variant fields, and `FnDef`/`FnPtr` signatures (when
    /// [`Interns`] is supplied).
    Full,
}

/// Invokes `f` for every direct child [`TypeId`] referenced by `desc` under `mode`.
///
/// Exhaustively matches [`TypeKind`] so new variants cannot silently escape traversal.
pub(crate) fn for_each_child_type(
    desc: &TypeDescriptor,
    interns: Option<&Interns>,
    mode: ChildTypeMode,
    mut f: impl FnMut(TypeId),
) {
    let full = mode == ChildTypeMode::Full;
    if full && desc.js.peeled != desc.id {
        f(desc.js.peeled);
    }
    if let Some(inner) = desc.js.transparent {
        f(inner.ty);
    }
    if full {
        if let Some(tail) = desc.js.unsized_tail {
            f(tail.ty);
        }
        for field in &desc.js.fields {
            f(field.ty);
        }
    }
    match &desc.kind {
        TypeKind::Reference { pointee, .. }
        | TypeKind::RawPointer { pointee, .. }
        | TypeKind::Slice(pointee)
        | TypeKind::Array {
            element: pointee, ..
        }
        | TypeKind::Pattern(pointee) => f(*pointee),
        TypeKind::Tuple(elems) => {
            for &e in elems {
                f(e);
            }
        }
        TypeKind::Adt { args, kind, .. } => {
            if full {
                for &a in args {
                    f(a);
                }
            }
            match kind {
                mires_object::jir::types::AdtKind::Struct { fields, .. }
                | mires_object::jir::types::AdtKind::Union { fields, .. } => {
                    for field in fields {
                        f(field.ty);
                    }
                }
                mires_object::jir::types::AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        for field in &v.fields {
                            f(field.ty);
                        }
                    }
                }
                mires_object::jir::types::AdtKind::Opaque => {}
            }
        }
        TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
            for &u in upvars {
                f(u);
            }
        }
        TypeKind::Coroutine(coro) => {
            for &u in &coro.upvars {
                f(u);
            }
            for saved in coro.saved_locals.iter() {
                f(saved.ty);
            }
        }
        TypeKind::FnDef { sig, .. } | TypeKind::FnPtr { sig } => {
            if full {
                if let Some(sig_desc) = interns.and_then(|i| i.sig(*sig)) {
                    for &inp in &sig_desc.inputs {
                        f(inp);
                    }
                    f(sig_desc.output);
                }
            }
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float { .. }
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Opaque
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_) => {}
    }
}

/// Walks the transitive [`ChildTypeMode`] closure of `roots` using an explicit worklist, invoking
/// `on_visit(ty, desc)` for every newly reached [`TypeId`] not already in `visited`.
///
/// Returning `false` from `on_visit` prunes descent into that node's children while keeping `ty`
/// recorded in `visited`.
pub(crate) fn visit_reachable_types<'a>(
    roots: impl IntoIterator<Item = TypeId>,
    lookup: impl Fn(TypeId) -> Option<&'a TypeDescriptor>,
    interns: Option<&Interns>,
    mode: ChildTypeMode,
    visited: &mut BTreeSet<TypeId>,
    mut on_visit: impl FnMut(TypeId, Option<&'a TypeDescriptor>) -> bool,
) {
    let mut stack: Vec<TypeId> = roots.into_iter().collect();
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let desc = lookup(ty);
        if !on_visit(ty, desc) {
            continue;
        }
        if let Some(desc) = desc {
            for_each_child_type(desc, interns, mode, |child| {
                if !visited.contains(&child) {
                    stack.push(child);
                }
            });
        }
    }
}

fn collect_operand_types(op: &Operand, out: &mut BTreeSet<TypeId>) {
    out.insert(op.ty);
    match &op.kind {
        OperandKind::Copy(place) | OperandKind::Move(place) => collect_place_types(place, out),
        OperandKind::Constant(_) | OperandKind::RuntimeCheck(_) => {}
    }
}

fn collect_place_types(place: &Place, out: &mut BTreeSet<TypeId>) {
    out.insert(place.ty);
    for proj in &place.projection {
        match proj {
            Projection::Field { ty, .. }
            | Projection::OpaqueCast(ty)
            | Projection::UnwrapUnsafeBinder(ty) => {
                out.insert(*ty);
            }
            _ => {}
        }
    }
}

/// Collects every [`TypeId`] referenced directly by a single JIR-S [`Body`].
pub(crate) fn body_mentioned_types(body: &Body) -> BTreeSet<TypeId> {
    let mut out = BTreeSet::new();
    match body {
        Body::Static(static_body) => {
            out.insert(static_body.ty);
        }
        Body::Vtable(vtable) => {
            out.insert(vtable.concrete);
        }
        Body::Function(fn_body) => {
            for &arg in &fn_body.signature.arguments {
                out.insert(arg);
            }
            out.insert(fn_body.signature.result);
            for local in &fn_body.locals {
                out.insert(local.ty);
            }
            for block in &fn_body.blocks {
                for stmt in &block.statements {
                    match &stmt.kind {
                        StatementKind::Assign { destination, value } => {
                            collect_place_types(destination, &mut out);
                            match value {
                                Rvalue::Use(op)
                                | Rvalue::Unary { value: op, .. }
                                | Rvalue::WrapUnsafeBinder(op) => {
                                    collect_operand_types(op, &mut out);
                                }
                                Rvalue::Repeat { value, .. } => {
                                    collect_operand_types(value, &mut out);
                                }
                                Rvalue::Reference { place, .. }
                                | Rvalue::RawPointer { place, .. }
                                | Rvalue::Discriminant(place)
                                | Rvalue::CopyForDeref(place)
                                | Rvalue::Reborrow { place, .. } => {
                                    collect_place_types(place, &mut out);
                                }
                                Rvalue::Cast { value, result, .. } => {
                                    collect_operand_types(value, &mut out);
                                    out.insert(*result);
                                }
                                Rvalue::Binary { left, right, .. } => {
                                    collect_operand_types(left, &mut out);
                                    collect_operand_types(right, &mut out);
                                }
                                Rvalue::Aggregate {
                                    result, operands, ..
                                } => {
                                    out.insert(*result);
                                    for op in operands {
                                        collect_operand_types(op, &mut out);
                                    }
                                }
                            }
                        }
                        StatementKind::SetDiscriminant { place, .. } => {
                            collect_place_types(place, &mut out);
                        }
                        StatementKind::Assume(op) => collect_operand_types(op, &mut out),
                        StatementKind::CopyNonOverlapping {
                            source,
                            destination,
                            count,
                        } => {
                            collect_operand_types(source, &mut out);
                            collect_operand_types(destination, &mut out);
                            collect_operand_types(count, &mut out);
                        }
                        StatementKind::StorageLive(_)
                        | StatementKind::StorageDead(_)
                        | StatementKind::Nop => {}
                    }
                }
                match &block.terminator {
                    Terminator::Call(call) => {
                        if let Some(function) = call.callee.indirect_function() {
                            collect_operand_types(function, &mut out);
                        }
                        for arg in &call.arguments {
                            collect_operand_types(arg, &mut out);
                        }
                        collect_place_types(&call.destination, &mut out);
                        if let Callee::Intrinsic { types, .. } = &call.callee {
                            out.extend(types.iter().copied());
                        }
                    }
                    Terminator::Drop { place, .. } => collect_place_types(place, &mut out),
                    Terminator::Switch { discriminant, .. } => {
                        collect_operand_types(discriminant, &mut out);
                    }
                    Terminator::Assert { condition, .. } => {
                        collect_operand_types(condition, &mut out);
                    }
                    _ => {}
                }
            }
        }
    }
    out
}

/// Collects every [`TypeId`] referenced directly by a post-SSA JIR-R [`Func`].
pub(crate) fn func_referenced_types(func: &Func) -> BTreeSet<TypeId> {
    let mut out = BTreeSet::new();
    for &arg in &func.sig.arguments {
        out.insert(arg);
    }
    out.insert(func.sig.result);
    for v in &func.values {
        out.insert(v.ty);
    }
    for c in &func.cells {
        out.insert(c.ty);
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Aggregate { ty, .. } => {
                    out.insert(*ty);
                }
                OpKind::Cast { from, to, .. } => {
                    out.insert(*from);
                    out.insert(*to);
                }
                OpKind::Intrinsic { types, .. } => {
                    out.extend(types.iter().copied());
                }
                _ => {}
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_object::jir::interns::StrId;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, JsFacts, LayoutFacts, SigAbi, SigDescriptor, TransparentField,
    };

    fn base_facts(id: TypeId) -> JsFacts {
        JsFacts {
            int: None,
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
        }
    }

    fn u32_desc(id: TypeId) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(id),
        }
    }

    fn struct_desc(
        id: TypeId,
        name: StrId,
        args: Vec<TypeId>,
        fields: Vec<TypeId>,
    ) -> TypeDescriptor {
        let fds: Vec<FieldDescriptor> = fields
            .into_iter()
            .enumerate()
            .map(|(i, ty)| FieldDescriptor {
                key: FieldKey::Index(i as u32),
                ty,
                offset: 0,
            })
            .collect();
        TypeDescriptor {
            id,
            name: Some(name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id.0 as u64,
                },
                args,
                kind: mires_object::jir::types::AdtKind::Struct { name, fields: fds },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(id),
        }
    }

    #[test]
    fn flags_and_composite_masks_behave_consistently() {
        let mut f = TypeEscapeFlags::NONE;
        assert!(f.is_empty());
        assert!(!f.intersects(TypeEscapeFlags::ENUM_PINNED));

        f |= TypeEscapeFlags::EXPORTED | TypeEscapeFlags::TRANSMUTED;
        assert!(f.contains(TypeEscapeFlags::EXPORTED));
        assert!(f.contains(TypeEscapeFlags::TRANSMUTED));
        assert!(!f.contains(TypeEscapeFlags::REPR_C));
        assert!(f.intersects(TypeEscapeFlags::ENUM_PINNED));
        assert!(f.intersects(TypeEscapeFlags::SMI_DISQUALIFIED));
        assert!(f.intersects(TypeEscapeFlags::SOA_BOUNDARY_DISQUALIFIED));

        assert!(!TypeEscapeFlags::STATIC_INIT.intersects(TypeEscapeFlags::ENUM_PINNED));
        assert!(TypeEscapeFlags::STATIC_INIT.intersects(TypeEscapeFlags::SMI_DISQUALIFIED));
        assert!(!TypeEscapeFlags::VTABLE_CONCRETE
            .intersects(TypeEscapeFlags::SOA_BOUNDARY_DISQUALIFIED));
    }

    #[test]
    fn for_each_child_type_distinguishes_structural_and_full_modes() {
        let mut interns = Interns::new();
        let s_wrap = interns.intern_str("Wrap");
        let t_u32 = TypeId(1);
        let t_phantom = TypeId(2);
        let t_fn_arg = TypeId(3);
        let t_fn_ret = TypeId(4);
        let t_fn_ptr = TypeId(5);
        let t_wrap = TypeId(6);

        let sig_id = interns.intern_sig(SigDescriptor {
            inputs: vec![t_fn_arg],
            output: t_fn_ret,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let fn_desc = TypeDescriptor {
            id: t_fn_ptr,
            name: None,
            kind: TypeKind::FnPtr { sig: sig_id },
            layout: LayoutFacts::default(),
            js: base_facts(t_fn_ptr),
        };
        let wrap_desc = struct_desc(t_wrap, s_wrap, vec![t_phantom], vec![t_u32, t_fn_ptr]);

        interns.types.insert(u32_desc(t_u32));
        interns.types.insert(u32_desc(t_phantom));
        interns.types.insert(u32_desc(t_fn_arg));
        interns.types.insert(u32_desc(t_fn_ret));
        interns.types.insert(fn_desc);
        interns.types.insert(wrap_desc);

        let mut structural = BTreeSet::new();
        visit_reachable_types(
            [t_wrap],
            |ty| interns.types.get(ty),
            Some(&interns),
            ChildTypeMode::Structural,
            &mut structural,
            |_, _| true,
        );
        assert_eq!(structural, BTreeSet::from([t_wrap, t_u32, t_fn_ptr]));

        let mut full = BTreeSet::new();
        visit_reachable_types(
            [t_wrap],
            |ty| interns.types.get(ty),
            Some(&interns),
            ChildTypeMode::Full,
            &mut full,
            |_, _| true,
        );
        assert_eq!(
            full,
            BTreeSet::from([t_wrap, t_u32, t_phantom, t_fn_ptr, t_fn_arg, t_fn_ret])
        );
    }

    #[test]
    fn audit_direct_vs_closure_and_incremental_flag_propagation() {
        let mut interns = Interns::new();
        let s_a = interns.intern_str("A");
        let s_b = interns.intern_str("B");
        let t_a = TypeId(10);
        let t_b = TypeId(11);
        // Cyclic graph: A -> B -> A
        let d_a = struct_desc(t_a, s_a, Vec::new(), vec![t_b]);
        let d_b = struct_desc(t_b, s_b, Vec::new(), vec![t_a]);
        interns.types.insert(d_a.clone());
        interns.types.insert(d_b.clone());
        let global = BTreeMap::from([(t_a, d_a), (t_b, d_b)]);

        let mut audit = TypeEscapeAudit::default();
        // Direct pin on A does NOT mark B and does NOT populate closure_done.
        audit.mark_direct(t_a, TypeEscapeFlags::HOST_BOUNDARY);
        assert!(audit.has(t_a, TypeEscapeFlags::HOST_BOUNDARY));
        assert!(!audit.has(t_b, TypeEscapeFlags::HOST_BOUNDARY));
        assert_eq!(
            audit
                .types_with_closure_flags(TypeEscapeFlags::BOUNDARY_WALK)
                .count(),
            0
        );

        // Closure walk with EXPORTED visits A and B despite direct pin and cycle.
        audit.mark_closure(t_a, TypeEscapeFlags::EXPORTED, &interns, &global);
        assert!(audit.has(t_a, TypeEscapeFlags::EXPORTED));
        assert!(audit.has(t_b, TypeEscapeFlags::EXPORTED));
        assert!(!audit.has(t_b, TypeEscapeFlags::HOST_BOUNDARY));
        assert_eq!(
            audit
                .types_with_closure_flags(TypeEscapeFlags::BOUNDARY_WALK)
                .collect::<BTreeSet<_>>(),
            BTreeSet::from([t_a, t_b])
        );

        // Incremental closure walk with a new flag (HOST_BOUNDARY) still reaches B.
        audit.mark_closure(t_a, TypeEscapeFlags::HOST_BOUNDARY, &interns, &global);
        assert!(audit.has(t_b, TypeEscapeFlags::HOST_BOUNDARY));
    }

    #[test]
    fn peel_global_handles_deep_chains_and_cycles_without_cap() {
        let mut global = BTreeMap::new();
        // 24-hop acyclic chain (exceeds old fixed 16-iteration bound).
        for i in 1u128..=25 {
            let mut d = u32_desc(TypeId(i));
            d.js.peeled = TypeId(if i < 25 { i + 1 } else { 25 });
            if i < 25 {
                d.js.transparent = Some(TransparentField {
                    field: 0,
                    ty: TypeId(i + 1),
                });
            }
            global.insert(TypeId(i), d);
        }
        assert_eq!(peel_global(TypeId(1), &global), TypeId(25));

        // 2-node cycle terminates cleanly without spinning.
        let mut c1 = u32_desc(TypeId(100));
        c1.js.peeled = TypeId(101);
        let mut c2 = u32_desc(TypeId(101));
        c2.js.peeled = TypeId(100);
        global.insert(TypeId(100), c1);
        global.insert(TypeId(101), c2);
        let peeled = peel_global(TypeId(100), &global);
        assert!(peeled == TypeId(100) || peeled == TypeId(101));
    }

    #[test]
    fn descriptor_escape_flags_detects_repr_c_host_and_unsafe_cell() {
        let mut interns = Interns::new();
        let s_uc = interns.intern_str("UnsafeCell");
        let mut desc = struct_desc(TypeId(1), s_uc, Vec::new(), Vec::new());
        desc.adt_meta_mut().unwrap().abi = NominalAbi::C;
        desc.adt_meta_mut().unwrap().boundary = PinnedBoundary::Host;
        let flags = descriptor_escape_flags(&desc, &interns);
        assert!(flags.contains(TypeEscapeFlags::REPR_C));
        assert!(flags.contains(TypeEscapeFlags::HOST_BOUNDARY));
        assert!(flags.contains(TypeEscapeFlags::UNSAFE_CELL));
    }

    #[test]
    fn tracked_set_and_type_cycle_guard_invariants() {
        let mut set: TrackedSet<u32> = TrackedSet::default();
        assert!(set.is_empty());
        assert!(!set.is_all());
        assert!(!set.contains(&7));

        assert!(set.insert(7));
        assert!(!set.insert(7));
        assert!(!set.is_empty());
        assert!(set.contains(&7));
        set.extend([8, 9]);
        assert!(set.contains(&9));

        set.saturate();
        assert!(set.is_all());
        assert!(!set.is_empty());
        assert!(set.contains(&42));
        assert!(!set.insert(42));
        assert_eq!(set.as_specific(), None);

        let mut other = TrackedSet::default();
        other.insert(1);
        other.merge(TrackedSet::All);
        assert!(other.is_all());

        let mut guard = TypeCycleGuard::default();
        for i in 1u128..=8 {
            assert!(guard.insert(TypeId(i)));
            assert!(!guard.insert(TypeId(i)));
        }
        assert!(matches!(guard, TypeCycleGuard::Inline { len: 8, .. }));
        assert!(guard.insert(TypeId(9)));
        assert!(matches!(guard, TypeCycleGuard::Spill(_)));
        assert!(!guard.insert(TypeId(1)));
        assert!(!guard.insert(TypeId(9)));
        assert!(guard.insert(TypeId(10)));
    }

    #[test]
    fn host_box_blocks_exported_and_host_boundary_but_propagates_unlowered_ref() {
        let mut interns = Interns::new();
        let s_inner = interns.intern_str("Inner");
        let s_handle = interns.intern_str("HostHandle");
        let s_phantom = interns.intern_str("PhantomData");
        let s_box = interns.intern_str("HostBox");

        let t_u32 = TypeId(1);
        let t_inner = TypeId(2);
        let t_handle = TypeId(3);
        let t_phantom = TypeId(4);
        let t_box = TypeId(5);

        let d_inner = struct_desc(t_inner, s_inner, Vec::new(), vec![t_u32]);
        let mut d_handle = struct_desc(t_handle, s_handle, Vec::new(), vec![t_u32]);
        d_handle.adt_meta_mut().unwrap().boundary = PinnedBoundary::Host;
        let d_phantom = struct_desc(t_phantom, s_phantom, vec![t_inner], Vec::new());
        let mut d_box = struct_desc(t_box, s_box, vec![t_inner], vec![t_handle, t_phantom]);
        d_box.adt_meta_mut().unwrap().boundary = PinnedBoundary::Host;
        d_box.adt_meta_mut().unwrap().boundary_kind = BoundaryKind::HostBox;
        d_box.js.transparent = Some(TransparentField {
            field: 0,
            ty: t_handle,
        });
        d_box.js.peeled = t_handle;

        let global = BTreeMap::from([
            (t_u32, u32_desc(t_u32)),
            (t_inner, d_inner),
            (t_handle, d_handle),
            (t_phantom, d_phantom),
            (t_box, d_box),
        ]);

        let mut audit = TypeEscapeAudit::default();
        audit.mark_closure_global(
            t_box,
            TypeEscapeFlags::EXPORTED | TypeEscapeFlags::HOST_BOUNDARY,
            &global,
        );
        assert!(audit.has(t_box, TypeEscapeFlags::EXPORTED));
        assert!(audit.has(t_box, TypeEscapeFlags::HOST_BOUNDARY));
        assert!(
            !audit.intersects(
                t_inner,
                TypeEscapeFlags::EXPORTED | TypeEscapeFlags::HOST_BOUNDARY
            ),
            "HostBox<T> must not transitively taint T with EXPORTED/HOST_BOUNDARY"
        );

        audit.mark_closure_global(t_box, TypeEscapeFlags::UNLOWERED_REF, &global);
        assert!(
            audit.has(t_inner, TypeEscapeFlags::UNLOWERED_REF),
            "UNLOWERED_REF must still propagate through HostBox<T> into T"
        );
    }
}
