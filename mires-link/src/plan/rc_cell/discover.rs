//! Candidate discovery and coinductive payload drop-freeness checks for `rcfree`
//! (`Rc<T>` / `Arc<T>`) and `cell_form` (`RefCell<T>` / `Mutex<T>` / `RwLock<T>`).

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

use mires_jir_ssa::repr::{
    CellId, Func, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use mires_object::item::{AllocShimBody, SynthesizedItem};
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::CallerLocation;
use mires_object::jir::semantic::{
    Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue, HostPayload,
    Signature, StandardOperation, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, IntRepr, IntWidth,
    IteratorIdentity, NominalAbi, PinnedBoundary, RepresentationCandidate, TypeId, TypeKind,
    TypeTable,
};
use mires_object::object::ItemKind;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::lower::js::ast_util::{TypedArrayKind, TypedArrayKindExt};
use crate::plan::native_types::{NativeBody, ReprCx};
use crate::ptr_key::TypeTableKey;

use super::{
    CellCandidate, CellKind, CellOpKind, LockOkRepr, PlanState, RcCandidate, RcIntrusiveMode,
    RcMakeMutClone, RcOpKind, RcOptionRepr, RcPayloadKind, RcPlanState, RcResultRepr, RcTier,
    SupportedCellItem, SupportedRcItem,
};

pub(super) fn deref_peeled(table: &TypeTable, ty: TypeId) -> TypeId {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            table.peeled(*pointee)
        }
        _ => peeled,
    }
}

/// Unwraps a direct `Reference` or `RawPointer` layer WITHOUT peeling nominal ADTs such as
/// newtype-erased `Rc<T>` / `Arc<T>` or `RwLockReadGuard<'_, T>` into their inner field.
pub(super) fn deref_unpeeled(table: &TypeTable, ty: TypeId) -> TypeId {
    match table.get(ty).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => ty,
    }
}

fn adt_first_arg(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    match table.get(ty).map(|d| &d.kind) {
        Some(TypeKind::Adt { args, .. }) => args.first().copied(),
        _ => None,
    }
}

fn payload_facts(table: &TypeTable, payload_ty: TypeId) -> Option<(bool, bool, bool)> {
    let desc = table.get(payload_ty)?;
    if !desc.layout.is_sized() {
        return None;
    }
    let peeled = table.peeled(payload_ty);
    let indirect = table.is_indirect(peeled);
    let zst = table.is_zst(peeled);
    let needs_drop = desc.layout.needs_drop();
    Some((indirect, zst, needs_drop))
}

/// Closed-world `rc_cell`-local drop-free `dyn Trait` facts supplementing
/// `HeapPlan::is_noop_drop_dyn_ty` at both bare-principal and monomorphized-`dyn_ty` granularity.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct LocalNoopDropDyn {
    pub(super) principals: BTreeSet<DefinitionId>,
    pub(super) tys: BTreeSet<TypeId>,
}

/// Closed-world per-`Rc`/`Arc` refcount-observation facts computed over `live` during `rc_cell`
/// discovery. Defaults to fail-closed (`all: true`) so unit tests that invoke
/// `payload_is_drop_free` directly without whole-program discovery stay conservative and defer to
/// `HeapPlan::native_rc_plan()`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct LocalCountObservedRc {
    pub(super) all: bool,
    pub(super) handles: BTreeSet<TypeId>,
}

impl Default for LocalCountObservedRc {
    fn default() -> Self {
        Self {
            all: true,
            handles: BTreeSet::new(),
        }
    }
}

impl LocalCountObservedRc {
    #[inline]
    pub(super) fn is_observed(&self, ty: TypeId) -> bool {
        self.all || self.handles.contains(&ty)
    }
}

#[derive(Clone, Debug)]
struct LocalVtableEntry {
    name: JsName,
    trait_ref: Option<DefinitionId>,
    concrete: TypeId,
    peeled_concrete: TypeId,
    drop_is_none: bool,
    super_vtables: Vec<JsName>,
}

/// Reusable closed-world `dyn Trait` vtable/unsize/upcast graph scanned once during discovery and
/// re-solved monotonically inside the `plan_rc_cell` fixpoint loop against the current
/// `active_rcfree` and `committed_native_types` sets.
#[derive(Clone, Debug, Default)]
pub(super) struct LocalNoopDropDynGraph {
    fail_closed_all: bool,
    vtables: Vec<LocalVtableEntry>,
    vtable_trait_by_name: BTreeMap<JsName, Option<DefinitionId>>,
    seen_principals: BTreeSet<DefinitionId>,
    disqualified_principals: BTreeSet<DefinitionId>,
    upcast_edges: BTreeSet<(DefinitionId, DefinitionId)>,
    unsize_edges: BTreeSet<(TypeId, DefinitionId, TypeId)>,
    dyn_ty_upcast_edges: BTreeSet<((TypeId, DefinitionId), (TypeId, DefinitionId))>,
    opaque_unsize_principals: BTreeSet<DefinitionId>,
    disqualified_dyn_tys: BTreeSet<TypeId>,
}

impl LocalNoopDropDynGraph {
    /// Returns `true` iff `ty` (peeled `TypeKind::Dynamic`) is structurally eligible to enter
    /// `rc_candidates` for coinductive drop-free screening in the fixpoint loop.
    pub(super) fn can_discover_dyn(
        &self,
        table: &TypeTable,
        ty: TypeId,
        heap: &crate::analysis::heap::HeapPlan,
    ) -> bool {
        if heap.is_noop_drop_dyn_ty(table, ty) {
            return true;
        }
        if self.fail_closed_all || self.vtables.is_empty() {
            return false;
        }
        let peeled = table.peeled(ty);
        matches!(
            table.get(peeled).map(|d| &d.kind),
            Some(TypeKind::Dynamic {
                principal: Some(key),
                ..
            }) if self.seen_principals.contains(&key.def)
                && !self.disqualified_principals.contains(&key.def)
                && !self.disqualified_dyn_tys.contains(&peeled)
        )
    }

    /// Coinductively solves the closed-world drop-free `dyn Trait` principals and monomorphized
    /// `dyn_ty`s against the current `active_rcfree` and `committed_native_types` sets.
    ///
    /// Strictly monotone in `active_rcfree`: shrinking `active_rcfree` can only shrink the
    /// returned [`LocalNoopDropDyn`] sets. Fails closed on custom `Drop`, opaque drop, `Weak`,
    /// count/weak-observed `Rc`, forging hazards, and unaccounted droppable vtables.
    pub(super) fn solve(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        active_rcfree: &BTreeSet<TypeId>,
        committed_native_types: &BTreeSet<TypeId>,
        default_allocator: bool,
        heap: &crate::analysis::heap::HeapPlan,
        local_count_observed_rc: &LocalCountObservedRc,
    ) -> LocalNoopDropDyn {
        if !default_allocator || self.fail_closed_all || self.vtables.is_empty() {
            return LocalNoopDropDyn::default();
        }
        let mut cand_principals: BTreeSet<DefinitionId> = self
            .seen_principals
            .iter()
            .copied()
            .filter(|def| !self.disqualified_principals.contains(def))
            .collect();

        let mut dyn_ty_principal: BTreeMap<TypeId, DefinitionId> = BTreeMap::new();
        let mut concrete_to_dyn_tys: BTreeMap<(DefinitionId, TypeId), Vec<TypeId>> =
            BTreeMap::new();
        let mut accounted_concretes: BTreeMap<DefinitionId, BTreeSet<TypeId>> = BTreeMap::new();
        for &(dyn_ty, def, concrete) in &self.unsize_edges {
            dyn_ty_principal.insert(dyn_ty, def);
            concrete_to_dyn_tys
                .entry((def, concrete))
                .or_default()
                .push(dyn_ty);
            accounted_concretes.entry(def).or_default().insert(concrete);
        }
        for &((from_ty, from_def), (to_ty, to_def)) in &self.dyn_ty_upcast_edges {
            dyn_ty_principal.insert(from_ty, from_def);
            dyn_ty_principal.insert(to_ty, to_def);
        }

        let mut cand_tys: BTreeSet<TypeId> = dyn_ty_principal
            .iter()
            .filter_map(|(&dyn_ty, &def)| {
                (!self.disqualified_principals.contains(&def)
                    && !self.opaque_unsize_principals.contains(&def)
                    && !self.disqualified_dyn_tys.contains(&dyn_ty))
                .then_some(dyn_ty)
            })
            .collect();

        if cand_principals.is_empty() && cand_tys.is_empty() {
            return LocalNoopDropDyn::default();
        }

        // Resolve peeled concrete types in `concrete_to_dyn_tys` / `accounted_concretes` using
        // vtable interns so wrapper-peeled unsizes match their vtable's `concrete` / `peeled_concrete`.
        for vt in &self.vtables {
            let Some(def) = vt.trait_ref else {
                continue;
            };
            if let Some(vt_interns) = table.get(&vt.name).and_then(|i| i.jir.interns()) {
                let mut extra_edges = Vec::new();
                for &(dyn_ty, edge_def, concrete) in &self.unsize_edges {
                    if edge_def == def {
                        let p = vt_interns.types.peeled(concrete);
                        if p != concrete && (p == vt.concrete || p == vt.peeled_concrete) {
                            extra_edges.push((p, dyn_ty));
                        }
                    }
                }
                for (p, dyn_ty) in extra_edges {
                    concrete_to_dyn_tys
                        .entry((def, p))
                        .or_default()
                        .push(dyn_ty);
                    accounted_concretes.entry(def).or_default().insert(p);
                }
            }
        }

        let remove_all_tys_for_principal =
            |principal: DefinitionId, cand_tys: &mut BTreeSet<TypeId>| -> bool {
                let before = cand_tys.len();
                cand_tys.retain(|ty| dyn_ty_principal.get(ty) != Some(&principal));
                cand_tys.len() != before
            };

        loop {
            let mut changed = false;
            let cur = LocalNoopDropDyn {
                principals: cand_principals.clone(),
                tys: cand_tys.clone(),
            };
            for vt in &self.vtables {
                let Some(vt_interns) = table.get(&vt.name).and_then(|i| i.jir.interns()) else {
                    return LocalNoopDropDyn::default();
                };
                let needs_drop = !vt.drop_is_none
                    && !payload_is_drop_free_with_dyn(
                        &vt_interns.types,
                        vt.concrete,
                        active_rcfree,
                        committed_native_types,
                        default_allocator,
                        heap,
                        &cur,
                        local_count_observed_rc,
                    );
                if needs_drop {
                    let Some(def) = vt.trait_ref else {
                        return LocalNoopDropDyn::default();
                    };
                    changed |= cand_principals.remove(&def);
                    for super_name in &vt.super_vtables {
                        let Some(sup_def) =
                            self.vtable_trait_by_name.get(super_name).copied().flatten()
                        else {
                            return LocalNoopDropDyn::default();
                        };
                        changed |= cand_principals.remove(&sup_def);
                        changed |= remove_all_tys_for_principal(sup_def, &mut cand_tys);
                    }
                    let accounted = accounted_concretes.get(&def).is_some_and(|set| {
                        set.contains(&vt.concrete) || set.contains(&vt.peeled_concrete)
                    });
                    if accounted {
                        for key_c in [vt.concrete, vt.peeled_concrete] {
                            if let Some(dyn_tys) = concrete_to_dyn_tys.get(&(def, key_c)) {
                                for &dyn_ty in dyn_tys {
                                    changed |= cand_tys.remove(&dyn_ty);
                                }
                            }
                        }
                    } else {
                        changed |= remove_all_tys_for_principal(def, &mut cand_tys);
                    }
                }
            }
            for &(from_def, to_def) in &self.upcast_edges {
                if !cand_principals.contains(&from_def) {
                    changed |= cand_principals.remove(&to_def);
                }
            }
            for &((from_ty, from_def), (to_ty, _to_def)) in &self.dyn_ty_upcast_edges {
                if !cand_principals.contains(&from_def) && !cand_tys.contains(&from_ty) {
                    changed |= cand_tys.remove(&to_ty);
                }
            }
            if !changed {
                break;
            }
        }

        // Remove redundant `cand_tys` already covered by `cand_principals`? Keeping both makes
        // direct `tys.contains` lookups O(log n) and mirrors `HeapPlanExt::noop_drop_dyn_tys`.
        LocalNoopDropDyn {
            principals: cand_principals,
            tys: cand_tys,
        }
    }
}

pub(super) fn dyn_ty_is_noop_drop(
    table: &TypeTable,
    ty: TypeId,
    heap: &crate::analysis::heap::HeapPlan,
    local_noop_dyn: &LocalNoopDropDyn,
) -> bool {
    if heap.is_noop_drop_dyn_ty(table, ty) {
        return true;
    }
    let peeled = table.peeled(ty);
    if local_noop_dyn.tys.contains(&ty) || local_noop_dyn.tys.contains(&peeled) {
        return true;
    }
    matches!(
        table.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Dynamic {
            principal: Some(key),
            ..
        }) if local_noop_dyn.principals.contains(&key.def)
    )
}

fn rc_payload_kind(
    table: &TypeTable,
    interns: &Interns,
    payload_ty: TypeId,
    heap: &crate::analysis::heap::HeapPlan,
    local_noop_dyn_graph: &LocalNoopDropDynGraph,
) -> Option<(RcPayloadKind, Option<DefinitionId>)> {
    let fat_str = heap.fat_str();
    let utf16_str_enabled = heap.utf16_str_enabled();
    let desc = table.get(payload_ty)?;
    if desc.layout.is_sized() {
        let peeled = table.peeled(payload_ty);
        let zst = table.is_zst(peeled);
        return Some((
            RcPayloadKind::Sized {
                indirect: !zst && table.is_indirect(peeled),
                zst,
            },
            None,
        ));
    }
    let peeled = table.peeled(payload_ty);
    match &table.get(peeled)?.kind {
        TypeKind::Slice(elem_ty) => {
            let elem_desc = table.get(*elem_ty)?;
            if !elem_desc.layout.is_sized() {
                return None;
            }
            let elem_peeled = table.peeled(*elem_ty);
            let elem_zst = table.is_zst(elem_peeled);
            let elem_align = elem_desc.layout.align().unwrap_or(1).max(1);
            let elem_indirect =
                !elem_zst && (table.is_indirect(elem_peeled) || table.needs_clone(elem_peeled));
            let elem_ta = (!elem_zst && !elem_indirect)
                .then(|| TypedArrayKind::from_native_vec_elem(table, interns, *elem_ty))
                .flatten();
            let elem_utf16_str =
                utf16_str_enabled && crate::analysis::utf16_str::is_u16_ty(table, *elem_ty);
            Some((
                RcPayloadKind::Slice {
                    elem_ty: *elem_ty,
                    elem_zst,
                    elem_align,
                    elem_indirect,
                    elem_ta,
                    elem_utf16_str,
                },
                None,
            ))
        }
        TypeKind::Str if !fat_str => Some((RcPayloadKind::Str, None)),
        // CHA-closed `Rc<dyn Trait>` (`rcfree` only): structurally eligible when the closed-world
        // `dyn` graph has no forging hazard for this trait object (coinductively screened in
        // `plan_rc_cell`'s fixpoint loop against `active_rcfree`).
        TypeKind::Dynamic {
            principal: Some(key),
            ..
        } if local_noop_dyn_graph.can_discover_dyn(table, peeled, heap) => Some((
            RcPayloadKind::Sized {
                indirect: true,
                zst: false,
            },
            Some(key.def),
        )),
        TypeKind::Str
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Adt { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. } => None,
    }
}

/// Returns `true` when `ty` (or any nested field) could structurally qualify for `PodFlatPlan`
/// (which runs after `rc_cell` and lowers >=4-byte pure `u8`/`i8` structs to `Uint8Array`/`Int8Array`
/// rather than plain JS objects).
fn is_potential_pod_flat_struct(table: &TypeTable, peeled: TypeId) -> bool {
    let Some(desc) = table.get(peeled) else {
        return true;
    };
    if desc.layout.needs_drop()
        || desc.layout.has_own_drop()
        || !desc.layout.size().is_some_and(|sz| sz >= 4)
    {
        return false;
    }
    let mut stack = vec![peeled];
    let mut seen = BTreeSet::new();
    let mut has_byte_leaf = false;
    while let Some(cur) = stack.pop() {
        let cur_peeled = table.peeled(cur);
        if !seen.insert(cur_peeled) {
            continue;
        }
        let Some(d) = table.get(cur_peeled) else {
            return true;
        };
        if d.layout.is_zst() {
            continue;
        }
        if !d.layout.is_sized() || d.layout.needs_drop() || d.layout.has_own_drop() {
            return false;
        }
        match &d.kind {
            TypeKind::Integer {
                width: IntWidth::W8,
                ..
            } => {
                has_byte_leaf = true;
            }
            TypeKind::Array { element, length } => {
                if *length == 0 {
                    return false;
                }
                let el = table.peeled(*element);
                if matches!(
                    table.get(el).map(|ed| &ed.kind),
                    Some(TypeKind::Integer {
                        width: IntWidth::W8,
                        ..
                    })
                ) {
                    has_byte_leaf = true;
                } else {
                    return false;
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for f in fields {
                    stack.push(f.ty);
                }
            }
            TypeKind::Tuple(elems) => {
                for &e in elems {
                    stack.push(e);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { .. } | AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer {
                width: IntWidth::W16 | IntWidth::W32 | IntWidth::W64 | IntWidth::W128,
                ..
            }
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
            | TypeKind::Foreign(_) => return false,
        }
    }
    has_byte_leaf
}

/// Level of intrusive `$rc` support for an `Rc<T>` payload under `RcTier::Counted`.
///
/// - [`Self::Full`]: `try_inline_overwrite`, `bare_swap_access_for`, and `clone_expr` all preserve
///   `$rc`, so even `&mut T` operations (`GetMut`/`MakeMut`) are sound.
/// - [`Self::ReadOnly`]: `clone_struct_inline` preserves `$rc` by copying declared Rust fields
///   only, while `try_inline_overwrite_struct` caps inline overwrite at 12 keys (falling back to
///   `__rt.overwrite`, which deletes `$rc`), so any `&mut T` operation (`GetMut`/`MakeMut`)
///   disqualifies intrusive `$rc` while read-only `Rc<T>` still embeds `$rc` directly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IntrusivePayloadSupport {
    None,
    ReadOnly,
    Full,
}

/// Determines whether `payload_ty` can safely embed `$rc` directly on the JS object
/// (`{ $rc: 1, ...fields }`) under `RcTier::Counted` instead of allocating a `{ $rc: 1, v: payload }`
/// wrapper cell.
///
/// Fails closed unless `payload_ty` is a sized, non-ZST, uniquely-owned (`needs_clone`) plain JS
/// object `Struct` (1..=12 worst-case property keys -> [`IntrusivePayloadSupport::Full`]; `> 12`
/// keys -> [`IntrusivePayloadSupport::ReadOnly`], non-`PodFlat`) or an `IntTag` `Enum`
/// (`IntTagShape::Uniform` or `IntTagShape::CompactPerVariant` within
/// [`COMPACT_ENUM_MAX_INLINE_OVERWRITE_VARIANTS`] -> [`IntrusivePayloadSupport::Full`], since both
/// `try_inline_overwrite_compact_enum`, `clone_value`, and `typed_swap` preserve `$rc`),
/// with no `$rc`/`__proto__` field, no boundary/candidate/iterator representation, and no
/// box-tracking or raw in-place-overwrite obligations.
fn intrusive_rc_payload_support(
    table: &TypeTable,
    interns: &Interns,
    payload_ty: TypeId,
    heap: &crate::analysis::heap::HeapPlan,
) -> IntrusivePayloadSupport {
    let Some(raw_desc) = table.get(payload_ty) else {
        return IntrusivePayloadSupport::None;
    };
    if !raw_desc.layout.is_sized()
        || raw_desc.layout.is_zst()
        || table.crosses_transparent_union(payload_ty)
    {
        return IntrusivePayloadSupport::None;
    }
    let peeled = table.peeled(payload_ty);
    if table.crosses_transparent_union(peeled)
        || !table.is_indirect(peeled)
        || table.is_zst(peeled)
        || !table.needs_clone(peeled)
        || table.unsized_tail(peeled).is_some()
        || heap.needs_box_tracking(table, payload_ty)
        || heap.needs_box_tracking(table, peeled)
        || heap.needs_in_place_overwrite(table, payload_ty)
        || heap.needs_in_place_overwrite(table, peeled)
    {
        return IntrusivePayloadSupport::None;
    }
    let Some(desc) = table.get(peeled) else {
        return IntrusivePayloadSupport::None;
    };
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.candidate() != RepresentationCandidate::None
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
        || desc.iterator() != IteratorIdentity::None
        || desc.tag_key().is_some()
    {
        return IntrusivePayloadSupport::None;
    }
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            if fields.is_empty() || is_potential_pod_flat_struct(table, peeled) {
                return IntrusivePayloadSupport::None;
            }
            let mut worst_case_keys = 0usize;
            let mut seen_keys: BTreeSet<String> = BTreeSet::new();
            for field in fields {
                let Some(key) = crate::lower::js::value::key_name(interns, field.key) else {
                    return IntrusivePayloadSupport::None;
                };
                if key == "$rc"
                    || mires_jsast::jsast::PropName::try_new(key.clone()).is_none()
                    || !seen_keys.insert(key)
                {
                    return IntrusivePayloadSupport::None;
                }
                // `SplitI64Fields` runs after `rc_cell` and can split a 64-bit integer field into
                // two JS properties (`<k>$lo` / `<k>$hi`), so budget 2 keys per W64 field to ensure
                // `try_inline_overwrite_struct`'s 12-key cap is never exceeded on `&mut T` ops.
                let key_budget = if matches!(
                    table.get(table.peeled(field.ty)).map(|d| &d.kind),
                    Some(TypeKind::Integer {
                        width: IntWidth::W64,
                        ..
                    })
                ) {
                    2
                } else {
                    1
                };
                worst_case_keys += key_budget;
            }
            if worst_case_keys <= 12 {
                IntrusivePayloadSupport::Full
            } else {
                IntrusivePayloadSupport::ReadOnly
            }
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            let Some(shape) = crate::lower::js::value::int_tag_shape(table, interns, peeled) else {
                return IntrusivePayloadSupport::None;
            };
            let (union_keys, support) = match &shape {
                crate::lower::js::value::IntTagShape::Uniform(keys) => {
                    (keys.as_slice(), IntrusivePayloadSupport::Full)
                }
                crate::lower::js::value::IntTagShape::CompactPerVariant {
                    variants: compact_variants,
                    union_keys,
                } => {
                    if compact_variants.len()
                        > crate::lower::js::value::COMPACT_ENUM_MAX_INLINE_OVERWRITE_VARIANTS
                    {
                        return IntrusivePayloadSupport::None;
                    }
                    (union_keys.as_slice(), IntrusivePayloadSupport::Full)
                }
            };
            if union_keys
                .iter()
                .any(|k| k == "$rc" || mires_jsast::jsast::PropName::try_new(k.clone()).is_none())
            {
                return IntrusivePayloadSupport::None;
            }
            for variant in variants {
                for field in &variant.fields {
                    if matches!(field.key, FieldKey::Transparent) {
                        continue;
                    }
                    if matches!(
                        crate::lower::js::value::key_name(interns, field.key).as_deref(),
                        Some("$rc" | "__proto__")
                    ) {
                        return IntrusivePayloadSupport::None;
                    }
                }
            }
            support
        }
        TypeKind::Adt {
            kind: AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        }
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
        | TypeKind::Foreign(_) => IntrusivePayloadSupport::None,
    }
}

fn is_intrusive_disqualifying_rc_op(op: RcOpKind, support: IntrusivePayloadSupport) -> bool {
    match support {
        IntrusivePayloadSupport::None => true,
        IntrusivePayloadSupport::ReadOnly => matches!(
            op,
            RcOpKind::GetMut
                | RcOpKind::MakeMut
                | RcOpKind::TryUnwrap
                | RcOpKind::FromBox
                | RcOpKind::FromVec
                | RcOpKind::FromSliceCopy
                | RcOpKind::FromStr
                | RcOpKind::FromString
                | RcOpKind::AsPtr
        ),
        IntrusivePayloadSupport::Full => matches!(
            op,
            RcOpKind::TryUnwrap
                | RcOpKind::FromBox
                | RcOpKind::FromVec
                | RcOpKind::FromSliceCopy
                | RcOpKind::FromStr
                | RcOpKind::FromString
                | RcOpKind::AsPtr
        ),
    }
}

fn valid_rc_ty(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    heap: &crate::analysis::heap::HeapPlan,
    local_noop_dyn_graph: &LocalNoopDropDynGraph,
) -> Option<(
    bool,
    bool,
    TypeId,
    RcPayloadKind,
    Option<DefinitionId>,
    bool,
)> {
    let desc = table.get(ty)?;
    let is_arc = match desc.candidate() {
        RepresentationCandidate::Rc => false,
        RepresentationCandidate::Arc => true,
        RepresentationCandidate::None
        | RepresentationCandidate::Box
        | RepresentationCandidate::Vec
        | RepresentationCandidate::String
        | RepresentationCandidate::BTreeMap
        | RepresentationCandidate::StructuralEqEnum
        | RepresentationCandidate::RefCell
        | RepresentationCandidate::RefCellRef
        | RepresentationCandidate::RefCellRefMut
        | RepresentationCandidate::Mutex
        | RepresentationCandidate::MutexGuard
        | RepresentationCandidate::RwLock
        | RepresentationCandidate::RwLockReadGuard
        | RepresentationCandidate::RwLockWriteGuard => return None,
    };
    if desc.allocator() != AllocatorIdentity::Global
        || desc.abi() != NominalAbi::Rust
        || desc.boundary() != PinnedBoundary::None
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
    {
        return None;
    }
    let rc_direct = !table.is_indirect(ty);
    let payload_ty = adt_first_arg(table, ty)?;
    let payload_needs_drop = table.get(payload_ty)?.layout.needs_drop();
    let (payload_kind, dyn_principal) =
        rc_payload_kind(table, interns, payload_ty, heap, local_noop_dyn_graph)?;
    Some((
        is_arc,
        rc_direct,
        payload_ty,
        payload_kind,
        dyn_principal,
        payload_needs_drop,
    ))
}

fn valid_cell_ty(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<(CellKind, bool, TypeId, bool, bool, bool)> {
    let desc = table.get(ty)?;
    let kind = match desc.candidate() {
        RepresentationCandidate::RefCell => CellKind::RefCell,
        RepresentationCandidate::Mutex => CellKind::Mutex,
        RepresentationCandidate::RwLock => CellKind::RwLock,
        RepresentationCandidate::None
        | RepresentationCandidate::Box
        | RepresentationCandidate::Vec
        | RepresentationCandidate::String
        | RepresentationCandidate::BTreeMap
        | RepresentationCandidate::StructuralEqEnum
        | RepresentationCandidate::Rc
        | RepresentationCandidate::Arc
        | RepresentationCandidate::RefCellRef
        | RepresentationCandidate::RefCellRefMut
        | RepresentationCandidate::MutexGuard
        | RepresentationCandidate::RwLockReadGuard
        | RepresentationCandidate::RwLockWriteGuard => return None,
    };
    if desc.abi() != NominalAbi::Rust
        || desc.boundary() != PinnedBoundary::None
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || !table.is_indirect(ty)
    {
        return None;
    }
    let can_poison = match kind {
        CellKind::RefCell => false,
        CellKind::Mutex | CellKind::RwLock => {
            if let TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } = &desc.kind
            {
                if fields.is_empty() {
                    true
                } else {
                    fields.iter().any(|f| {
                        matches!(f.key, FieldKey::Name(id) if interns.str(id) == Some("poisoned"))
                    })
                }
            } else {
                true
            }
        }
    };
    let payload_ty = adt_first_arg(table, ty)?;
    let (indirect, zst, needs_drop) = payload_facts(table, payload_ty)?;
    Some((kind, can_poison, payload_ty, indirect, zst, needs_drop))
}

fn guard_cell_kind(candidate: RepresentationCandidate) -> Option<CellKind> {
    match candidate {
        RepresentationCandidate::RefCellRef | RepresentationCandidate::RefCellRefMut => {
            Some(CellKind::RefCell)
        }
        RepresentationCandidate::MutexGuard => Some(CellKind::Mutex),
        RepresentationCandidate::RwLockReadGuard | RepresentationCandidate::RwLockWriteGuard => {
            Some(CellKind::RwLock)
        }
        RepresentationCandidate::None
        | RepresentationCandidate::Box
        | RepresentationCandidate::Vec
        | RepresentationCandidate::String
        | RepresentationCandidate::BTreeMap
        | RepresentationCandidate::StructuralEqEnum
        | RepresentationCandidate::Rc
        | RepresentationCandidate::Arc
        | RepresentationCandidate::RefCell
        | RepresentationCandidate::Mutex
        | RepresentationCandidate::RwLock => None,
    }
}

fn field_key_is_underscore(interns: &Interns, key: FieldKey) -> Option<bool> {
    match key {
        FieldKey::Name(id) => match interns.str(id) {
            Some("_0") => Some(true),
            Some("0") => Some(false),
            _ => None,
        },
        FieldKey::Index(0) => Some(false),
        FieldKey::Index(_) | FieldKey::Transparent => None,
    }
}

fn classify_rc_option_repr(
    types: &TypeTable,
    interns: &Interns,
    option_ty: TypeId,
    payload_ty: TypeId,
) -> Option<RcOptionRepr> {
    use mires_object::jir::types::{FieldIdx, SpecializedEnumRepr, WireEnumRepr};
    let peeled = types.peeled(option_ty);
    let desc = types.get(peeled)?;
    if desc.tag_key().is_some() {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let mut none_idx = None;
    let mut some_idx = None;
    let mut some_field = None;
    for (idx, v) in variants.iter_enumerated() {
        match interns.str(v.name) {
            Some("None") if v.fields.is_empty() => none_idx = Some(idx),
            Some("Some") if v.fields.len() == 1 => {
                let f = &v.fields[FieldIdx(0)];
                let is_mut_ref_payload = matches!(
                    types.get(types.peeled(f.ty)).map(|d| &d.kind),
                    Some(TypeKind::Reference {
                        pointee,
                        mutable: true,
                    }) if types.peeled(*pointee) == types.peeled(payload_ty)
                );
                if !is_mut_ref_payload {
                    return None;
                }
                some_idx = Some(idx);
                some_field = Some(f.clone());
            }
            _ => return None,
        }
    }
    let (none_idx, some_idx, some_field) = (none_idx?, some_idx?, some_field?);
    let repr = types.enum_repr(peeled)?;
    match repr {
        EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
            none_variant,
            some_variant,
        }) if none_variant == none_idx && some_variant == some_idx => Some(RcOptionRepr::NullNiche),
        EnumRepr::Specialized(SpecializedEnumRepr::SentinelNiche {
            none_variant,
            some_variant,
            some_field: FieldIdx(0),
        }) if none_variant == none_idx && some_variant == some_idx => {
            Some(RcOptionRepr::SentinelNiche {
                sentinel: types.sentinel_none()?.to_owned(),
            })
        }
        EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }) => {
            Some(RcOptionRepr::IntTag {
                none_tag: none_idx.as_u32(),
                some_tag: some_idx.as_u32(),
                key_is_underscore: field_key_is_underscore(interns, some_field.key)?,
            })
        }
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }) => Some(RcOptionRepr::Tag {
            key_is_underscore: field_key_is_underscore(interns, some_field.key)?,
        }),
        EnumRepr::Specialized(
            SpecializedEnumRepr::NullNiche { .. }
            | SpecializedEnumRepr::SentinelNiche { .. }
            | SpecializedEnumRepr::ZeroNicheU32 { .. }
            | SpecializedEnumRepr::ErrBox { .. }
            | SpecializedEnumRepr::TypeofUnion(_)
            | SpecializedEnumRepr::TaggedInt(_)
            | SpecializedEnumRepr::IntTag { fieldless: true },
        )
        | EnumRepr::Wire(
            WireEnumRepr::Tag { fieldless: true }
            | WireEnumRepr::Number { .. }
            | WireEnumRepr::State,
        ) => None,
    }
}

fn classify_rc_result_repr(
    types: &TypeTable,
    interns: &Interns,
    result_ty: TypeId,
    payload_ty: TypeId,
    rc_ty: TypeId,
) -> Option<RcResultRepr> {
    use mires_object::jir::types::{FieldIdx, SpecializedEnumRepr, VariantIdx, WireEnumRepr};
    let peeled = types.peeled(result_ty);
    let desc = types.get(peeled)?;
    if desc.tag_key().is_some() {
        return None;
    }
    let TypeKind::Adt {
        kind:
            AdtKind::Enum {
                variants,
                result_ok_variant,
                ..
            },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if *result_ok_variant != Some(VariantIdx(0)) || variants.len() != 2 {
        return None;
    }
    if interns.str(variants[VariantIdx(0)].name) != Some("Ok")
        || interns.str(variants[VariantIdx(1)].name) != Some("Err")
    {
        return None;
    }
    let [ok_field] = variants[VariantIdx(0)].fields.as_slice() else {
        return None;
    };
    let [err_field] = variants[VariantIdx(1)].fields.as_slice() else {
        return None;
    };
    if types.peeled(ok_field.ty) != types.peeled(payload_ty)
        || (err_field.ty != rc_ty && types.peeled(err_field.ty) != types.peeled(rc_ty))
    {
        return None;
    }
    let ok_zst = types.is_zst(ok_field.ty) || matches!(ok_field.key, FieldKey::Transparent);
    let repr = types.enum_repr(peeled)?;
    match repr {
        EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        }) if ok_zst => Some(RcResultRepr::NullNicheOkNone),
        EnumRepr::Specialized(SpecializedEnumRepr::SentinelNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(0),
        }) if ok_zst => Some(RcResultRepr::SentinelNicheOkNone {
            sentinel: types.sentinel_none()?.to_owned(),
        }),
        EnumRepr::Specialized(SpecializedEnumRepr::ErrBox {
            ok_variant: VariantIdx(0),
            ok_field: FieldIdx(0),
            err_variant: VariantIdx(1),
            err_field: FieldIdx(0),
        }) => Some(RcResultRepr::ErrBox {
            ctor: types.err_box_ctor()?.to_owned(),
        }),
        EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }) => {
            Some(RcResultRepr::IntTag {
                ok_zst,
                ok_key_is_underscore: if ok_zst {
                    true
                } else {
                    field_key_is_underscore(interns, ok_field.key)?
                },
                err_key_is_underscore: field_key_is_underscore(interns, err_field.key)?,
            })
        }
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }) => Some(RcResultRepr::Tag {
            ok_zst,
            ok_key_is_underscore: if ok_zst {
                true
            } else {
                field_key_is_underscore(interns, ok_field.key)?
            },
            err_key_is_underscore: field_key_is_underscore(interns, err_field.key)?,
        }),
        EnumRepr::Specialized(
            SpecializedEnumRepr::NullNiche { .. }
            | SpecializedEnumRepr::SentinelNiche { .. }
            | SpecializedEnumRepr::ZeroNicheU32 { .. }
            | SpecializedEnumRepr::ErrBox { .. }
            | SpecializedEnumRepr::TypeofUnion(_)
            | SpecializedEnumRepr::TaggedInt(_)
            | SpecializedEnumRepr::IntTag { fieldless: true },
        )
        | EnumRepr::Wire(
            WireEnumRepr::Tag { fieldless: true }
            | WireEnumRepr::Number { .. }
            | WireEnumRepr::State,
        ) => None,
    }
}

/// Returns `true` when `item`/`func` is a stdlib (`core`/`alloc`/`std`) helper monomorphized
/// either in a stdlib CGU (`item.crate_name`) or in a downstream crate (`definition.crate_id`
/// in `std_crate_ids`), and whose signature takes `&mut rc_ty` or `&payload_ty` (matching
/// `NativeRcMakeMutOps::rc_make_mut`, `Rc::clone_from_ref_in`, `RcCloneFromRef::clone_to_rc_global`,
/// `CloneToUninit::clone_to_uninit`, and `core::clone::uninit::CopySpec::clone_one`).
fn is_std_make_mut_clone_helper(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    rc_ty: TypeId,
    payload_ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    if item.jir.semantic() != Some(BodySemantic::Ordinary) {
        return false;
    }
    let in_std_crate = matches!(
        item.crate_name.as_str(),
        "core" | "alloc" | "std" | "mires_std"
    ) || std_crate_ids.contains(&func.item.definition.crate_id)
        || (std_crate_ids.is_empty() && {
            let (_, path) = crate::lower::semantic_ops::item_origin_info(item, interns);
            path.starts_with("core::")
                || path.starts_with("alloc::")
                || path.starts_with("std::")
                || path.starts_with("<core::")
                || path.starts_with("<alloc::")
                || path.starts_with("<std::")
                || path.contains(" as core::")
                || path.contains(" as alloc::")
                || path.contains(" as std::")
        });
    if !in_std_crate {
        return false;
    }
    let types = &interns.types;
    func.sig.arguments.iter().any(|&arg_ty| {
        matches!(
            types.get(arg_ty).map(|d| &d.kind),
            Some(TypeKind::Reference {
                pointee,
                mutable: true,
            }) if *pointee == rc_ty
        ) || matches!(
            types.get(arg_ty).map(|d| &d.kind),
            Some(TypeKind::Reference {
                pointee,
                mutable: false,
            }) if *pointee == payload_ty
        )
    })
}

/// Returns `true` when `func` is a pure stdlib `CopySpec::clone_one` specialization for a
/// `TrivialClone` direct scalar payload (`(&T, *mut T) -> ()` whose only memory effect is a
/// single-element `copy_nonoverlapping` or `StoreThrough` from `src` to `dst`).
fn is_trivial_clone_one_body(func: &Func, interns: &Interns, payload_ty: TypeId) -> bool {
    let types = &interns.types;
    let peeled = types.peeled(payload_ty);
    if types.is_indirect(peeled) || types.needs_clone(peeled) || types.is_zst(peeled) {
        return false;
    }
    if func.blocks.len() != 1 || func.sig.arguments.len() != 2 {
        return false;
    }
    let arg0_ok = matches!(
        types.get(func.sig.arguments[0]).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if *pointee == payload_ty
    );
    let arg1_ok = matches!(
        types.get(func.sig.arguments[1]).map(|d| &d.kind),
        Some(TypeKind::RawPointer {
            pointee,
            mutable: true,
        }) if *pointee == payload_ty
    );
    if !arg0_ok || !arg1_ok || !types.is_zst(func.sig.result) {
        return false;
    }
    let block = &func.blocks[RBlockId(0)];
    if !matches!(block.term, RTerm::Return(_)) {
        return false;
    }
    let mut saw_copy = false;
    for op in &block.plain_ops {
        match &op.kind {
            OpKind::Intrinsic { name, .. }
                if matches!(
                    interns.str(*name),
                    Some("copy_nonoverlapping" | "copy" | "write_via_move" | "read_via_copy")
                ) =>
            {
                saw_copy = true;
            }
            OpKind::Deref(_) | OpKind::StoreThrough { .. } => {
                saw_copy = true;
            }
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Cast {
                kind:
                    CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Subtype
                    | CastKind::Transmute,
                ..
            }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            OpKind::Aggregate { .. }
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
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast {
                kind:
                    CastKind::IntToInt
                    | CastKind::FloatToInt
                    | CastKind::IntToFloat
                    | CastKind::FloatToFloat
                    | CastKind::PointerExposeProvenance
                    | CastKind::PointerWithExposedProvenance
                    | CastKind::FnPtrToPtr
                    | CastKind::DynUpcast { .. },
                ..
            }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop {
                glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                ..
            }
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
    saw_copy
}

/// Resolves how `Rc::make_mut` / `Arc::make_mut` clones `payload_ty` when `$rc !== 1` (fail-closed).
///
/// Unpeeled primitive scalars (`bool`, `char`, integers, floats) always have pure bitwise-copy
/// `Clone` in `core`. Every other type (including ZST structs and transparent newtypes, which may
/// carry a custom side-effecting `impl Clone`) MUST have a unique direct `(&T) -> T` callee
/// reachable within bounded depth through `alloc`/`core` helper wrappers inside `make_mut`
/// (including `NativeRcMakeMutOps::rc_make_mut` -> `RcCloneFromRef::clone_to_rc_global` ->
/// `CloneToUninit::clone_to_uninit` -> `CopySpec::clone_one` -> `T::clone`), or a verified pure
/// `TrivialClone` bitwise-copy specialization for a non-indirect scalar type.
#[expect(
    clippy::too_many_arguments,
    reason = "fail-closed clone callee resolution threads target types, std crate ids, and whole-program tables"
)]
fn resolve_rc_make_mut_clone<F: Borrow<Func>>(
    name: &JsName,
    rc_ty: TypeId,
    payload_ty: TypeId,
    types: &TypeTable,
    _interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
) -> Option<RcMakeMutClone> {
    if matches!(
        types.get(payload_ty).map(|d| &d.kind),
        Some(TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Float(_))
    ) {
        return Some(RcMakeMutClone::CopyScalar);
    }
    const MAX_DEPTH: u8 = 8;
    const MAX_VISITED: usize = 32;
    let mut visited: BTreeSet<JsName> = BTreeSet::new();
    let mut queue: VecDeque<(JsName, u8)> = VecDeque::new();
    let mut matched: BTreeSet<JsName> = BTreeSet::new();
    let mut saw_trivial_copy = false;
    visited.insert(name.clone());
    queue.push_back((name.clone(), 0));

    while let Some((cur_name, depth)) = queue.pop_front() {
        let Some(cur_item) = table.get(&cur_name) else {
            continue;
        };
        let Some(cur_interns) = cur_item.jir.interns() else {
            continue;
        };
        let Some(Ok(cur_func_ref)) = funcs.get(&cur_name) else {
            continue;
        };
        let cur_func = cur_func_ref.borrow();
        let cur_types = &cur_interns.types;
        if depth > 0 && is_trivial_clone_one_body(cur_func, cur_interns, payload_ty) {
            saw_trivial_copy = true;
            continue;
        }
        for block in &cur_func.blocks {
            for op in block.all_ops() {
                let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    semantic,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                if semantic.is_host() {
                    continue;
                }
                let Some(callee_str) = cur_interns.str(*link_name) else {
                    continue;
                };
                let direct_clone_sig = args.len() == 1
                    && cur_func
                        .ty(args[0])
                        .and_then(|t| cur_types.get(t).map(|d| &d.kind))
                        .is_some_and(|k| {
                            matches!(
                                k,
                                TypeKind::Reference {
                                    pointee,
                                    mutable: false,
                                } if *pointee == payload_ty
                            )
                        })
                    && op.result.and_then(|r| cur_func.ty(r)) == Some(payload_ty);
                if direct_clone_sig {
                    if let Some(callee_name) = live.get(callee_str) {
                        if let Some(callee_item) = table.get(callee_name) {
                            if let (Some(callee_sig), Some(callee_interns)) =
                                (callee_item.jir.fn_signature(), callee_item.jir.interns())
                            {
                                let callee_arg_ok = !callee_sig.abi.caller_location
                                    && callee_sig.abi.spread.is_none()
                                    && callee_sig.arguments.len() == 1
                                    && callee_sig.abi.parameters == 1
                                    && callee_sig.result == payload_ty
                                    && callee_interns
                                        .types
                                        .get(callee_sig.arguments[0])
                                        .is_some_and(|d| {
                                            matches!(
                                                d.kind,
                                                TypeKind::Reference {
                                                    pointee,
                                                    mutable: false,
                                                } if pointee == payload_ty
                                            )
                                        });
                                if callee_arg_ok {
                                    matched.insert(callee_name.clone());
                                    continue;
                                }
                            }
                        }
                    }
                }
                if depth < MAX_DEPTH && visited.len() < MAX_VISITED {
                    if let Some((next_key, next_item)) = table.get_key_value(callee_str) {
                        if let (Some(Ok(next_func_ref)), Some(next_interns)) =
                            (funcs.get(next_key), next_item.jir.interns())
                        {
                            if is_std_make_mut_clone_helper(
                                next_item,
                                next_func_ref.borrow(),
                                next_interns,
                                rc_ty,
                                payload_ty,
                                std_crate_ids,
                            ) && visited.insert(next_key.clone())
                            {
                                queue.push_back((next_key.clone(), depth + 1));
                            }
                        }
                    }
                }
            }
        }
    }
    if matched.len() == 1 && !saw_trivial_copy {
        Some(RcMakeMutClone::Call(matched.into_iter().next()?))
    } else if matched.is_empty() && saw_trivial_copy {
        Some(RcMakeMutClone::CopyScalar)
    } else {
        None
    }
}

fn classify_lock_ok_repr(
    types: &TypeTable,
    interns: &Interns,
    result_ty: TypeId,
) -> Option<LockOkRepr> {
    let peeled = types.peeled(result_ty);
    let desc = types.get(peeled)?;
    if desc.tag_key().is_some() {
        return None;
    }
    let TypeKind::Adt {
        kind:
            AdtKind::Enum {
                variants,
                result_ok_variant,
                ..
            },
        ..
    } = &desc.kind
    else {
        return None;
    };
    use mires_object::jir::types::{FieldIdx, SpecializedEnumRepr, VariantIdx, WireEnumRepr};
    if *result_ok_variant != Some(VariantIdx(0)) || variants.len() != 2 {
        return None;
    }
    let [ok_field] = variants[VariantIdx(0)].fields.as_slice() else {
        return None;
    };
    let repr = types.enum_repr(peeled)?;
    let key_is_underscore = |key: FieldKey| match key {
        FieldKey::Name(id) => match interns.str(id) {
            Some("_0") => Some(true),
            Some("0") => Some(false),
            _ => None,
        },
        FieldKey::Index(0) => Some(false),
        FieldKey::Index(_) | FieldKey::Transparent => None,
    };
    match repr {
        EnumRepr::Specialized(
            SpecializedEnumRepr::ErrBox {
                ok_variant: VariantIdx(0),
                ok_field: FieldIdx(0),
                ..
            }
            | SpecializedEnumRepr::NullNiche {
                some_variant: VariantIdx(0),
                none_variant: VariantIdx(1),
            }
            | SpecializedEnumRepr::SentinelNiche {
                some_variant: VariantIdx(0),
                none_variant: VariantIdx(1),
                some_field: FieldIdx(0),
            },
        ) => Some(LockOkRepr::Bare),
        EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        }) => Some(LockOkRepr::NullNone),
        EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }) => {
            Some(LockOkRepr::IntTagZero)
        }
        EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }) => {
            if types.is_zst(ok_field.ty) || matches!(ok_field.key, FieldKey::Transparent) {
                Some(LockOkRepr::IntTagEmptyObj)
            } else {
                Some(LockOkRepr::IntTagField0 {
                    key_is_underscore: key_is_underscore(ok_field.key)?,
                })
            }
        }
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: true }) => {
            (interns.str(variants[VariantIdx(0)].name) == Some("Ok"))
                .then_some(LockOkRepr::TagOkStr)
        }
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }) => {
            if interns.str(variants[VariantIdx(0)].name) != Some("Ok") {
                return None;
            }
            if types.is_zst(ok_field.ty) || matches!(ok_field.key, FieldKey::Transparent) {
                Some(LockOkRepr::TagOkEmptyObj)
            } else {
                Some(LockOkRepr::TagOkField0 {
                    key_is_underscore: key_is_underscore(ok_field.key)?,
                })
            }
        }
        EnumRepr::Wire(WireEnumRepr::Number { width, .. })
            if width.int_repr() == IntRepr::Number
                && types.logical_discriminant(peeled, VariantIdx(0)) == Some(0) =>
        {
            Some(LockOkRepr::IntTagZero)
        }
        EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::State)
        | EnumRepr::Specialized(
            SpecializedEnumRepr::NullNiche { .. }
            | SpecializedEnumRepr::SentinelNiche { .. }
            | SpecializedEnumRepr::ZeroNicheU32 { .. }
            | SpecializedEnumRepr::ErrBox { .. }
            | SpecializedEnumRepr::TypeofUnion(_)
            | SpecializedEnumRepr::TaggedInt(_),
        ) => None,
    }
}

fn lock_result_guard_and_err_tys(
    types: &TypeTable,
    result_ty: TypeId,
    expected_kind: CellKind,
) -> Option<(TypeId, TypeId, Option<TypeId>)> {
    let desc = types.get(result_ty)?;
    let TypeKind::Adt {
        kind:
            AdtKind::Enum {
                variants,
                result_ok_variant,
                ..
            },
        ..
    } = &desc.kind
    else {
        return None;
    };
    use mires_object::jir::types::VariantIdx;
    if *result_ok_variant != Some(VariantIdx(0)) || variants.len() != 2 {
        return None;
    }
    let [ok_field] = variants[VariantIdx(0)].fields.as_slice() else {
        return None;
    };
    let [err_field] = variants[VariantIdx(1)].fields.as_slice() else {
        return None;
    };
    let guard_ty = ok_field.ty;
    let guard_kind = types
        .get(guard_ty)
        .and_then(|d| guard_cell_kind(d.candidate()))?;
    if guard_kind != expected_kind {
        return None;
    }
    let err_ty = err_field.ty;
    let inner_poison_err = match types.get(err_ty).map(|d| &d.kind) {
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants: ev, .. },
            ..
        }) => ev.first().and_then(|v| match v.fields.as_slice() {
            [f] => Some(f.ty),
            _ => None,
        }),
        _ => None,
    };
    Some((guard_ty, err_ty, inner_poison_err))
}

pub(super) struct Discovery {
    pub(super) rc_candidates: BTreeMap<TypeId, RcCandidate>,
    pub(super) cell_candidates: BTreeMap<TypeId, CellCandidate>,
    pub(super) supported_rc_items: BTreeMap<JsName, SupportedRcItem>,
    pub(super) supported_cell_items: BTreeMap<JsName, SupportedCellItem>,
    /// `Rc::ptr_eq` / `Arc::ptr_eq` items (plus pure forwarding wrappers) on `Rc<str>` /
    /// `Arc<str>` that require every reachable call site to be a verified `PartialEq` shortcut.
    pub(super) rc_str_ptr_eq_items: BTreeSet<JsName>,
    /// `Rc::as_ptr` / `Arc::as_ptr` items (plus pure forwarding wrappers) on `rcfree` `Rc<T>` /
    /// `Arc<T>` that require every reachable call site to use the returned `*const T` strictly for
    /// pointer identity (`Eq`/`Ne` or committed `ObjIdRawPtr` map key).
    pub(super) rc_as_ptr_items: BTreeSet<JsName>,
    /// Maps UNPEELED guard `TypeId` (`Ref`/`RefMut`/`MutexGuard`/`RwLockReadGuard`/
    /// `RwLockWriteGuard`) to its owning cell `TypeId`.
    pub(super) guard_to_cell: BTreeMap<TypeId, TypeId>,
    /// Maps UNPEELED `LockResult<Guard>` / `TryLockResult<Guard>` `TypeId` to its owning cell.
    pub(super) guard_result_to_cell: BTreeMap<TypeId, TypeId>,
    /// Maps UNPEELED `Option<Guard>` (or `Result<Guard, Copy>` / `Result<Copy, Guard>` whose
    /// non-guard variant needs no drop) `TypeId` to `(owning_cell_ty, guard_variant_idx)`.
    pub(super) guard_option_to_cell: BTreeMap<TypeId, (TypeId, u32)>,
    /// Maps UNPEELED `Option<&Guard>` / `Option<&mut Guard>` `TypeId` (e.g. `Option::as_ref` on
    /// `Option<Ref<T>>`) to `(owning_cell_ty, guard_variant_idx)`. Non-owning (`Copy`): never
    /// acquires or releases a guard token in `GuardOverlapChecker`.
    pub(super) guard_ref_option_to_cell: BTreeMap<TypeId, (TypeId, u32)>,
    /// Maps UNPEELED `Result<Guard, Guard>` `TypeId` (where BOTH variants hold guards of the same
    /// cell) to `owning_cell_ty` (drop glue is a no-op).
    pub(super) guard_both_result_to_cell: BTreeMap<TypeId, TypeId>,
    /// Maps UNPEELED `Result<Ref/RefMut<U>, Ref/RefMut<T>>` `TypeId` (e.g. from `Ref::filter_map`)
    /// where at least one variant holds an owned cell guard and both variants are `Ref`/`RefMut`
    /// guards (never the same owning cell — that goes to [`Self::guard_both_result_to_cell`]).
    /// Entry `[o0, o1]` records the optional owning cell of variant 0 and variant 1.
    pub(super) guard_mixed_result_to_cell: BTreeMap<TypeId, [Option<TypeId>; 2]>,
    /// `DropGlue` items for [`Self::guard_mixed_result_to_cell`] types (`drop_glue_name ->
    /// (result_ty, [o0, o1])`). These keep their real MIR body so any non-committed `Ref` variant
    /// still releases its borrow flag, while skipping `sig_guards` once body-verified.
    pub(super) mixed_guard_result_drop_glues: BTreeMap<JsName, (TypeId, [Option<TypeId>; 2])>,
    /// Maps UNPEELED `PoisonError<Guard>` / `TryLockError<Guard>` `TypeId` to its owning cell.
    pub(super) guard_err_to_cell: BTreeMap<TypeId, TypeId>,
    /// Strictly authenticated `core::any::Any` trait `DefinitionId`s (verified against rustc-tagged
    /// `core` crate IDs + `core::any::Any::type_id` vtable method; never matched by user trait name).
    pub(super) authenticated_any_principals: BTreeSet<DefinitionId>,
    /// Closed-world `rc_cell`-local drop-free `dyn Trait` graph (scanned once; re-solved per
    /// fixpoint iteration against current `active_rcfree`).
    pub(super) local_noop_drop_dyn_graph: LocalNoopDropDynGraph,
    /// Current iteration's closed-world `rc_cell`-local drop-free `dyn Trait` principals and
    /// monomorphized `dyn_ty`s supplementing `HeapPlan::is_noop_drop_dyn_ty`.
    pub(super) local_noop_drop_dyn: LocalNoopDropDyn,
    /// Closed-world per-`Rc`/`Arc` refcount-observation facts computed once during discovery.
    pub(super) local_count_observed_rc: LocalCountObservedRc,
}

#[derive(Clone, Copy)]
enum RcTypeSource {
    Result,
    ArgDeref,
    ArgValue,
    TwoArgDeref,
}

#[derive(Clone, Copy)]
struct RcStdOpSpec {
    op: RcOpKind,
    expected_args: usize,
    rc_source: RcTypeSource,
}

#[derive(Clone, Copy)]
enum CellTypeSource {
    ArgValue,
    ArgDeref,
    Result,
}

#[derive(Clone, Copy)]
enum CellReturnKind {
    Plain,
    LockResult,
    GuardLockResult,
}

#[derive(Clone, Copy)]
struct CellStdOpSpec {
    op: CellOpKind,
    expected_args: usize,
    cell_source: CellTypeSource,
    return_kind: CellReturnKind,
}

enum RcCellStdOp {
    Rc(RcStdOpSpec),
    Cell(CellStdOpSpec),
    GuardDeref(CellOpKind),
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive StandardOperation match required by wildcard_enum_match_arm"
)]
fn classify_rc_cell_std_op(op: StandardOperation) -> Option<RcCellStdOp> {
    use StandardOperation as S;
    match op {
        S::RcNew | S::NativeRcNew => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::New,
            expected_args: 1,
            rc_source: RcTypeSource::Result,
        })),
        S::RcClone | S::NativeRcClone => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::Clone,
            expected_args: 1,
            rc_source: RcTypeSource::ArgDeref,
        })),
        S::RcDeref | S::NativeRcDeref => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::Deref,
            expected_args: 1,
            rc_source: RcTypeSource::ArgDeref,
        })),
        S::RcDrop | S::NativeRcDrop => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::Drop,
            expected_args: 1,
            rc_source: RcTypeSource::ArgDeref,
        })),
        S::RcFromVec | S::NativeRcFromVec => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::FromVec,
            expected_args: 1,
            rc_source: RcTypeSource::Result,
        })),
        S::RcFromSliceCopy | S::NativeRcFromSliceCopy => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::FromSliceCopy,
            expected_args: 1,
            rc_source: RcTypeSource::Result,
        })),
        S::RcFromBox => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::FromBox,
            expected_args: 1,
            rc_source: RcTypeSource::Result,
        })),
        S::RcFromStr | S::NativeRcFromStr => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::FromStr,
            expected_args: 1,
            rc_source: RcTypeSource::Result,
        })),
        S::RcFromString | S::NativeRcFromString => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::FromString,
            expected_args: 1,
            rc_source: RcTypeSource::Result,
        })),
        S::RcSameAlloc => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::SameAlloc,
            expected_args: 2,
            rc_source: RcTypeSource::TwoArgDeref,
        })),
        S::RcPtrEq => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::PtrEq,
            expected_args: 2,
            rc_source: RcTypeSource::TwoArgDeref,
        })),
        S::RcStrongCount | S::NativeRcStrongCount => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::StrongCount,
            expected_args: 1,
            rc_source: RcTypeSource::ArgDeref,
        })),
        S::NativeRcWeakCount => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::WeakCount,
            expected_args: 1,
            rc_source: RcTypeSource::ArgDeref,
        })),
        S::RcGetMut => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::GetMut,
            expected_args: 1,
            rc_source: RcTypeSource::ArgDeref,
        })),
        S::RcMakeMut => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::MakeMut,
            expected_args: 1,
            rc_source: RcTypeSource::ArgDeref,
        })),
        S::RcTryUnwrap | S::NativeRcTryTake => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::TryUnwrap,
            expected_args: 1,
            rc_source: RcTypeSource::ArgValue,
        })),
        S::RefCellNew | S::MutexNew | S::RwLockNew => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::New,
            expected_args: 1,
            cell_source: CellTypeSource::Result,
            return_kind: CellReturnKind::Plain,
        })),
        S::RefCellBorrow => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::Borrow,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::Plain,
        })),
        S::RefCellBorrowMut => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::BorrowMut,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::Plain,
        })),
        S::RefCellIntoInner => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::IntoInner,
            expected_args: 1,
            cell_source: CellTypeSource::ArgValue,
            return_kind: CellReturnKind::Plain,
        })),
        S::RefCellGetMut => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::GetMut,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::Plain,
        })),
        S::RefCellReplace => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::Replace,
            expected_args: 2,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::Plain,
        })),
        S::MutexLock | S::RwLockWrite => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::BorrowMut,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::GuardLockResult,
        })),
        S::MutexTryLock | S::RwLockTryWrite => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::TryBorrowMut,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::GuardLockResult,
        })),
        S::RwLockRead => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::Borrow,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::GuardLockResult,
        })),
        S::RwLockTryRead => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::TryBorrow,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::GuardLockResult,
        })),
        S::MutexIntoInner | S::RwLockIntoInner => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::IntoInner,
            expected_args: 1,
            cell_source: CellTypeSource::ArgValue,
            return_kind: CellReturnKind::LockResult,
        })),
        S::MutexGetMut | S::RwLockGetMut => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::GetMut,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::LockResult,
        })),
        S::MutexIsPoisoned | S::RwLockIsPoisoned => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::IsPoisoned,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::Plain,
        })),
        S::MutexClearPoison | S::RwLockClearPoison => Some(RcCellStdOp::Cell(CellStdOpSpec {
            op: CellOpKind::ClearPoison,
            expected_args: 1,
            cell_source: CellTypeSource::ArgDeref,
            return_kind: CellReturnKind::Plain,
        })),
        S::RefCellRefDeref | S::RwLockReadGuardDeref => {
            Some(RcCellStdOp::GuardDeref(CellOpKind::RefDeref))
        }
        S::RefCellRefMutDeref | S::MutexGuardDeref | S::RwLockWriteGuardDeref => {
            Some(RcCellStdOp::GuardDeref(CellOpKind::RefMutDeref))
        }
        S::RefCellRefMutDerefMut | S::MutexGuardDerefMut | S::RwLockWriteGuardDerefMut => {
            Some(RcCellStdOp::GuardDeref(CellOpKind::RefMutDerefMut))
        }
        S::NativeRcAsPtr => Some(RcCellStdOp::Rc(RcStdOpSpec {
            op: RcOpKind::AsPtr,
            expected_args: 1,
            rc_source: RcTypeSource::ArgDeref,
        })),
        S::VecNew
        | S::VecWithCapacity
        | S::VecLen
        | S::VecCapacity
        | S::VecPush
        | S::VecClear
        | S::VecReserve
        | S::VecAsSlice
        | S::VecAsMutSlice
        | S::VecPop
        | S::VecIsEmpty
        | S::VecRemove
        | S::VecInsert
        | S::VecSplitOff
        | S::VecAppend
        | S::CellSwap
        | S::SliceCopyFromSlice
        | S::ManagedDealloc
        | S::DropInPlace
        | S::NoAllocShimMarker
        | S::NativeRcDowngrade
        | S::NativeRcGetMutUnchecked
        | S::NativeRcIsUnique
        | S::NativeRcDetachWeak
        | S::NativeRcIntoRaw
        | S::NativeRcFromRaw
        | S::NativeRcIncStrong
        | S::NativeRcDecStrong
        | S::NativeRcNewCyclicAlloc
        | S::NativeRcNewCyclicInit
        | S::NativeWeakNew
        | S::NativeWeakClone
        | S::NativeWeakDrop
        | S::NativeWeakUpgrade
        | S::NativeWeakStrongCount
        | S::NativeWeakWeakCount
        | S::NativeWeakPtrEq
        | S::NativeWeakAsPtr
        | S::NativeWeakIntoRaw
        | S::NativeWeakFromRaw
        | S::VecIndex
        | S::VecIndexMut
        | S::VecDrop
        | S::StringNew
        | S::StringWithCapacity
        | S::StringLen
        | S::StringCapacity
        | S::StringPush
        | S::StringPushStr
        | S::StringClear
        | S::StringAsStr
        | S::StringDrop
        | S::SliceSwap
        | S::StringFmtWriteStr
        | S::StringFmtWriteChar
        | S::StringFmtWriteFmt
        | S::F64SpecToString
        | S::IntToString
        | S::BoolToString
        | S::CharToString
        | S::FormatArgumentNewDisplay
        | S::FormatArgsNew
        | S::FormatArgsToString
        | S::BoxDrop
        | S::StrLen
        | S::StrIsCharBoundary
        | S::StrStartsWith
        | S::StrEndsWith
        | S::StrFind
        | S::StrRFind
        | S::StrContains
        | S::StrIndex
        | S::StrEq
        | S::StrCmp
        | S::StrStripPrefix
        | S::StrStripSuffix
        | S::StrTrim
        | S::StrTrimStart
        | S::StrTrimEnd
        | S::StrGet
        | S::StrPartialCmp
        | S::StrIsAscii
        | S::SliceIsAscii
        | S::FormatArgumentNewLowerHex
        | S::FormatArgumentNewUpperHex
        | S::F64FromStr
        | S::F32FromStr
        | S::SliceSort
        | S::SliceSortCmp
        | S::StrToLowercase
        | S::StrToUppercase
        | S::StrByteAt
        | S::StrSliceUnchecked
        | S::VecPushMut
        | S::VecReserveExact
        | S::VecShrinkToFit
        | S::VecTruncate
        | S::VecResize
        | S::VecSwapRemove
        | S::VecFromElem
        | S::VecExtendFromSlice
        | S::VecClone
        | S::SliceToVec
        | S::VecRangeIndex
        | S::VecRangeIndexMut
        | S::VecFromBoxArray
        | S::VecIter
        | S::VecIterMut
        | S::VecReplace
        | S::VecMemSwap
        | S::BTreeMapNew
        | S::BTreeMapLen
        | S::BTreeMapIsEmpty
        | S::BTreeMapClear
        | S::BTreeMapContainsKey
        | S::BTreeMapGet
        | S::BTreeMapGetMut
        | S::BTreeMapInsert
        | S::BTreeMapRemove
        | S::BTreeMapDrop
        | S::TypedAlloc
        | S::TypedRealloc
        | S::TypedDealloc
        | S::BoxNew
        | S::TypedDeallocRaw
        | S::NativeStrNew
        | S::NativeStrWithCapacity
        | S::NativeStrFromStr
        | S::NativeStrAsStr
        | S::NativeStrLen
        | S::NativeStrCapacity
        | S::NativeStrPushStr
        | S::NativeStrPush
        | S::NativeStrClear
        | S::NativeStrTruncate
        | S::NativeStrReserve
        | S::NativeStrShrinkTo
        | S::NativeStrFromVec
        | S::NativeStrIntoBytes
        | S::NativeStrReplaceSlice
        | S::NativeStrExtendWithin
        | S::NativeStrCloneFrom
        | S::NativeStrToAsciiLowercase
        | S::NativeStrToAsciiUppercase
        | S::NativeStrRepeat
        | S::BstrEq
        | S::BstrCmp
        | S::BstrStartsWith
        | S::BstrEndsWith
        | S::BstrContains
        | S::BstrFindChar
        | S::BstrRfindChar
        | S::BstrFindStr
        | S::BstrRfindStr
        | S::RcAllocSlice
        | S::ArcAllocSlice
        | S::NativeVecNew
        | S::NativeVecWithCapacity
        | S::NativeVecFromElemZeroed
        | S::NativeVecFromArray
        | S::NativeVecFromRawParts
        | S::NativeVecCapacity
        | S::NativeVecAsPtr
        | S::NativeVecAsMutPtr
        | S::NativeVecAsSlice
        | S::NativeVecAsMutSlice
        | S::NativeVecReserve
        | S::NativeVecReserveExact
        | S::NativeVecTryReserve
        | S::NativeVecTryReserveExact
        | S::NativeVecShrinkTo
        | S::NativeVecTryShrinkTo
        | S::NativeVecGrowOne
        | S::NativeVecPush
        | S::NativeVecPushMut
        | S::NativeVecPop
        | S::NativeVecIntoBoxedSlice
        | S::BTreeMapIter
        | S::BTreeMapIterNext
        | S::BTreeMapIterNextBack
        | S::BTreeMapIterSizeHint
        | S::BTreeMapIterLen
        | S::BTreeMapIterClone
        | S::BTreeMapIterDefault
        | S::BTreeMapKeys
        | S::BTreeMapKeysNext
        | S::BTreeMapKeysNextBack
        | S::BTreeMapKeysSizeHint
        | S::BTreeMapKeysLen
        | S::BTreeMapKeysClone
        | S::BTreeMapKeysDefault
        | S::BTreeMapValues
        | S::BTreeMapValuesNext
        | S::BTreeMapValuesNextBack
        | S::BTreeMapValuesSizeHint
        | S::BTreeMapValuesLen
        | S::BTreeMapValuesClone
        | S::BTreeMapValuesDefault
        | S::BTreeMapIntoIter
        | S::BTreeMapIntoIterNext
        | S::BTreeMapIntoIterNextBack
        | S::BTreeMapIntoIterSizeHint
        | S::BTreeMapIntoIterLen
        | S::BTreeMapIntoIterDrop
        | S::BTreeMapIntoIterDefault
        | S::BTreeMapClone
        | S::TypeIdEq
        | S::TypeIdPartialEq
        | S::TypeIdPartialNe
        | S::StrFromUtf16
        | S::StrEncodeUtf16
        | S::EncodeUtf16Next
        | S::EncodeUtf16SizeHint
        | S::EncodeUtf16Count
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16
        | S::StrFromUtf16Lossy
        | S::StrEqIgnoreAsciiCase
        | S::StrTrimAscii
        | S::StrTrimAsciiStart
        | S::StrTrimAsciiEnd
        | S::StrReplace
        | S::StrReplacen
        | S::StrSplitOnce
        | S::StrRsplitOnce
        | S::StrChars
        | S::CharsNext
        | S::CharsNextBack
        | S::CharsCount
        | S::CharsAsStr
        | S::CharsSizeHint
        | S::SliceContainsU8
        | S::SliceStartsWithU8
        | S::SliceEndsWithU8
        | S::NativeStrPop
        | S::SliceReverse
        | S::SliceStartsWithU16
        | S::SliceEndsWithU16
        | S::SliceEqU16
        | S::SliceCmpU16
        | S::VecExtendFromVec
        | S::PanicHasCustomHook
        | S::PanicHookInstall
        | S::SliceRevSwap
        | S::SliceAlignTo
        | S::SliceCmp
        | S::PtrSwapNonOverlapping
        | S::PartialOrdLt
        | S::ZipNew
        | S::NativeRcDowncastUnchecked => None,
    }
}

/// Extracts the unpeeled `Rc<T>`/`Arc<T>` `TypeId` from a committed `Rc*` inline operation's
/// function signature (`arguments`, `result`).
pub(super) fn rc_ty_from_committed_std_op(
    op: StandardOperation,
    arguments: &[TypeId],
    result: Option<TypeId>,
    table: &TypeTable,
) -> Option<TypeId> {
    let Some(RcCellStdOp::Rc(spec)) = classify_rc_cell_std_op(op) else {
        return None;
    };
    match spec.rc_source {
        RcTypeSource::Result => result,
        RcTypeSource::ArgValue => arguments.first().copied(),
        RcTypeSource::ArgDeref | RcTypeSource::TwoArgDeref => {
            arguments.first().map(|&arg| deref_unpeeled(table, arg))
        }
    }
}

struct PendingGuardItem {
    name: JsName,
    guard_ty: TypeId,
    op: CellOpKind,
    std_op: Option<StandardOperation>,
    cell_kind: CellKind,
    peeled_payload: TypeId,
    guard_direct: bool,
}

enum RcOpValidation {
    AllowFreeOrCounted,
    RequireFree,
    RequireCounted {
        option_repr: Option<RcOptionRepr>,
        result_repr: Option<RcResultRepr>,
        make_mut_clone: Option<RcMakeMutClone>,
    },
    Decline(&'static str),
}

/// Returns `true` when `bb` is a pure unwind cleanup block containing only `Copy`/`Move`/`Const`/
/// `Drop(None)` and ending in `Throw` or `Unreachable` (no user drop glue or calls).
fn is_pure_rc_unwind_block(func: &Func, bb: RBlockId) -> bool {
    let block = &func.blocks[bb];
    let ops_ok = block.plain_ops.iter().all(|op| {
        matches!(
            op.kind,
            OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Const(_)
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
        )
    });
    ops_ok && matches!(block.term, RTerm::Throw(_) | RTerm::Unreachable)
}

/// Recognizes a pure forwarding wrapper (either single-block or multi-block `Invoke` under
/// `panic = "unwind"` with a pure unwind block, such as `<Global as NativeRcOps<T>>::rc_deref`,
/// `rc_clone`, `rc_drop`, `rc_from_vec`, `rc_strong_count`, `rc_try_unwrap`, `rc_ptr_eq`,
/// `rc_ptr_eq_global`, `<Rc<str> as From<&str>>::from`, `<Rc<str> as From<String>>::from`,
/// `Into::into`, or `<str as RcCloneFromRef>::clone_to_rc_global`) whose sole call forwards its
/// parameters 1:1 to a directly-called `supported_rc_items` entry with identical signature and
/// returns its result directly.
fn match_pure_rc_forwarding_wrapper(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    supported_rc_items: &BTreeMap<JsName, SupportedRcItem>,
) -> Option<SupportedRcItem> {
    if func.blocks.is_empty()
        || func.blocks.len() > 4
        || func.sig.abi.caller_location
        || func.sig.abi.spread.is_some()
    {
        return None;
    }
    let mut alias: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut unit_consts: BTreeSet<ValueId> = BTreeSet::new();
    let mut sole_call: Option<(&str, Vec<ValueId>, Option<ValueId>)> = None;

    let resolve = |mut v: ValueId, alias: &BTreeMap<ValueId, ValueId>| -> ValueId {
        for _ in 0..16 {
            match alias.get(&v) {
                Some(&src) if src != v => v = src,
                _ => break,
            }
        }
        v
    };

    let mut cur_bb = RBlockId(0);
    let mut visited: BTreeSet<RBlockId> = BTreeSet::new();
    let ret_val = loop {
        if !visited.insert(cur_bb) {
            return None;
        }
        let block = &func.blocks[cur_bb];
        for op in &block.plain_ops {
            match &op.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => {
                    if let Some(res) = op.result {
                        let root = resolve(*src, &alias);
                        alias.insert(res, root);
                    }
                }
                OpKind::Const(ConstTree::Unit) => {
                    if let Some(res) = op.result {
                        unit_consts.insert(res);
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    track_caller,
                    semantic,
                } => {
                    if sole_call.is_some()
                        || semantic.is_host()
                        || !matches!(
                            track_caller,
                            CallerLocation::None | CallerLocation::NotTracked
                        )
                    {
                        return None;
                    }
                    let callee_name = interns.str(*link_name)?;
                    sole_call = Some((callee_name, args.clone(), op.result));
                }
                OpKind::Const(
                    ConstTree::Scalar { .. }
                    | ConstTree::Str(_)
                    | ConstTree::Address(_)
                    | ConstTree::SliceAddress { .. }
                    | ConstTree::Aggregate(_)
                    | ConstTree::Variant { .. }
                    | ConstTree::Slice(_)
                    | ConstTree::Reference(_)
                    | ConstTree::ConstSlot { .. }
                    | ConstTree::Dyn { .. }
                    | ConstTree::Global { .. }
                    | ConstTree::StaticField { .. }
                    | ConstTree::StaticSlice { .. },
                )
                | OpKind::Call {
                    callee:
                        RCallee::Foreign { .. }
                        | RCallee::Indirect { .. }
                        | RCallee::Virtual { .. }
                        | RCallee::Runtime { .. }
                        | RCallee::Nop,
                    ..
                }
                | OpKind::Cast {
                    kind:
                        CastKind::IntToInt
                        | CastKind::FloatToInt
                        | CastKind::IntToFloat
                        | CastKind::FloatToFloat
                        | CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::PointerExposeProvenance
                        | CastKind::PointerWithExposedProvenance
                        | CastKind::FnPtrToPtr
                        | CastKind::Transmute
                        | CastKind::DynUpcast { .. },
                    ..
                }
                | OpKind::Drop {
                    glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                    ..
                }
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
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => return None,
            }
        }
        match &block.term {
            RTerm::Return(rv) => break *rv,
            RTerm::Goto(next) => {
                let next_params = &func.blocks[next.block].params;
                if next.args.len() != next_params.len() {
                    return None;
                }
                for (&arg, &param) in next.args.iter().zip(next_params) {
                    let root = resolve(arg, &alias);
                    alias.insert(param, root);
                    if unit_consts.contains(&root) {
                        unit_consts.insert(param);
                    }
                }
                cur_bb = next.block;
            }
            RTerm::Invoke { op, normal, unwind } => {
                if sole_call.is_some() || !is_pure_rc_unwind_block(func, unwind.block) {
                    return None;
                }
                let raw_op = op.as_op();
                let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    track_caller,
                    semantic,
                } = &raw_op.kind
                else {
                    return None;
                };
                if semantic.is_host()
                    || !matches!(
                        track_caller,
                        CallerLocation::None | CallerLocation::NotTracked
                    )
                {
                    return None;
                }
                let callee_name = interns.str(*link_name)?;
                sole_call = Some((callee_name, args.clone(), raw_op.result));
                let next_params = &func.blocks[normal.block].params;
                if normal.args.len() != next_params.len() {
                    return None;
                }
                for (&arg, &param) in normal.args.iter().zip(next_params) {
                    let root = resolve(arg, &alias);
                    alias.insert(param, root);
                    if unit_consts.contains(&root) {
                        unit_consts.insert(param);
                    }
                }
                cur_bb = normal.block;
            }
            RTerm::Switch { .. } | RTerm::Throw(_) | RTerm::Unreachable => return None,
        }
    };

    let (callee_name, call_args, call_res) = sole_call?;
    let target_info = supported_rc_items.get(callee_name)?;
    if target_info.op == RcOpKind::DropGlue {
        return None;
    }
    let callee_sig = table.get(callee_name)?.jir.fn_signature()?;
    if callee_sig.abi.caller_location
        || callee_sig.abi.spread.is_some()
        || func.sig.arguments != callee_sig.arguments
        || func.sig.result != callee_sig.result
        || func.sig.abi.parameters != callee_sig.abi.parameters
    {
        return None;
    }
    let params = func.params();
    if call_args.len() != params.len() {
        return None;
    }
    for (i, &arg) in call_args.iter().enumerate() {
        if resolve(arg, &alias) != params[i] {
            return None;
        }
    }
    let ret_ok = if interns.types.is_zst(func.sig.result) {
        match ret_val {
            None => true,
            Some(rv) => {
                let rr = resolve(rv, &alias);
                call_res.is_some_and(|cr| rr == cr) || unit_consts.contains(&rr)
            }
        }
    } else {
        let rv = ret_val?;
        let cr = call_res?;
        resolve(rv, &alias) == cr
    };
    ret_ok.then(|| target_info.clone())
}

/// Stateful two-pass candidate discovery builder for `Rc`/`Arc` and `RefCell`/`Mutex`/`RwLock`.
struct DiscoveryBuilder<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    live: &'a BTreeSet<JsName>,
    cx: &'a ReprCx<'a>,
    default_allocator: bool,
    std_crate_ids: BTreeSet<u64>,
    authenticated_any_principals: BTreeSet<DefinitionId>,
    local_noop_drop_dyn_graph: LocalNoopDropDynGraph,
    local_noop_drop_dyn: LocalNoopDropDyn,
    local_count_observed_rc: LocalCountObservedRc,
    existing_bodies: &'a BTreeMap<JsName, NativeBody>,
    existing_ssa_bodies: &'a BTreeMap<JsName, VerifiedFunc<PreAbi>>,
    rc_candidates: BTreeMap<TypeId, RcCandidate>,
    cell_candidates: BTreeMap<TypeId, CellCandidate>,
    supported_rc_items: BTreeMap<JsName, SupportedRcItem>,
    supported_cell_items: BTreeMap<JsName, SupportedCellItem>,
    rc_str_ptr_eq_items: BTreeSet<JsName>,
    rc_as_ptr_items: BTreeSet<JsName>,
    payload_to_cell: BTreeMap<(CellKind, TypeId), Option<TypeId>>,
    guard_to_cell: BTreeMap<TypeId, TypeId>,
    guard_result_to_cell: BTreeMap<TypeId, TypeId>,
    guard_option_to_cell: BTreeMap<TypeId, (TypeId, u32)>,
    guard_ref_option_to_cell: BTreeMap<TypeId, (TypeId, u32)>,
    guard_both_result_to_cell: BTreeMap<TypeId, TypeId>,
    guard_mixed_result_to_cell: BTreeMap<TypeId, [Option<TypeId>; 2]>,
    mixed_guard_result_drop_glues: BTreeMap<JsName, (TypeId, [Option<TypeId>; 2])>,
    guard_err_to_cell: BTreeMap<TypeId, TypeId>,
    pending_guards: Vec<PendingGuardItem>,
    pending_other_drop_glues: Vec<(JsName, TypeId)>,
}

impl<'a, F: Borrow<Func>> DiscoveryBuilder<'a, F> {
    fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
        live: &'a BTreeSet<JsName>,
        cx: &'a ReprCx<'a>,
        default_allocator: bool,
        existing_bodies: &'a BTreeMap<JsName, NativeBody>,
        existing_ssa_bodies: &'a BTreeMap<JsName, VerifiedFunc<PreAbi>>,
    ) -> Self {
        let std_crate_ids = if cx.heap.std_crate_ids().is_empty() {
            crate::analysis::byte_views::collect_std_crate_ids(table)
        } else {
            cx.heap.std_crate_ids().clone()
        };
        let authenticated_any_principals = authenticate_core_any_principals(table);
        let local_noop_drop_dyn_graph = build_local_noop_drop_dyn_graph(
            table,
            funcs,
            live,
            cx,
            default_allocator,
            existing_bodies,
            existing_ssa_bodies,
            &authenticated_any_principals,
        );
        let local_noop_drop_dyn = LocalNoopDropDyn::default();
        let local_count_observed_rc = build_local_count_observed_rc(
            table,
            funcs,
            live,
            cx,
            default_allocator,
            &std_crate_ids,
            existing_bodies,
            existing_ssa_bodies,
            &authenticated_any_principals,
        );
        Self {
            table,
            funcs,
            live,
            cx,
            default_allocator,
            std_crate_ids,
            authenticated_any_principals,
            local_noop_drop_dyn_graph,
            local_noop_drop_dyn,
            local_count_observed_rc,
            existing_bodies,
            existing_ssa_bodies,
            rc_candidates: BTreeMap::new(),
            cell_candidates: BTreeMap::new(),
            supported_rc_items: BTreeMap::new(),
            supported_cell_items: BTreeMap::new(),
            rc_str_ptr_eq_items: BTreeSet::new(),
            rc_as_ptr_items: BTreeSet::new(),
            payload_to_cell: BTreeMap::new(),
            guard_to_cell: BTreeMap::new(),
            guard_result_to_cell: BTreeMap::new(),
            guard_option_to_cell: BTreeMap::new(),
            guard_ref_option_to_cell: BTreeMap::new(),
            guard_both_result_to_cell: BTreeMap::new(),
            guard_mixed_result_to_cell: BTreeMap::new(),
            mixed_guard_result_drop_glues: BTreeMap::new(),
            guard_err_to_cell: BTreeMap::new(),
            pending_guards: Vec::new(),
            pending_other_drop_glues: Vec::new(),
        }
    }

    fn resolve_elem_drop_glue(
        &self,
        payload_ty: TypeId,
        peeled_payload: TypeId,
        payload_needs_drop: bool,
    ) -> Option<JsName> {
        if !payload_needs_drop {
            return None;
        }
        self.cx
            .drop_glue
            .get(&payload_ty)
            .or_else(|| self.cx.drop_glue.get(&peeled_payload))
            .and_then(|g| self.live.get(g.as_str()).cloned())
    }

    fn record_payload_to_cell(
        &mut self,
        cell_kind: CellKind,
        peeled_payload: TypeId,
        cell_ty: TypeId,
    ) {
        self.payload_to_cell
            .entry((cell_kind, peeled_payload))
            .and_modify(|slot| {
                if *slot != Some(cell_ty) {
                    *slot = None;
                }
            })
            .or_insert(Some(cell_ty));
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive per-RcOpKind signature and payload validator covering sized, slice, and dyn Rc/Arc ops"
    )]
    fn validate_rc_std_op(
        &self,
        name: &JsName,
        rc_ty: TypeId,
        interns: &Interns,
        sig: &Signature,
        kind: RcOpKind,
        payload: (TypeId, &RcPayloadKind, Option<DefinitionId>),
    ) -> RcOpValidation {
        let (payload_ty, payload_kind, dyn_principal) = payload;
        let types = &interns.types;
        if dyn_principal.is_some() {
            return match kind {
                RcOpKind::Clone | RcOpKind::Deref | RcOpKind::Drop | RcOpKind::DropGlue => {
                    RcOpValidation::RequireFree
                }
                RcOpKind::WeakCount => {
                    let arg_is_shared_ref = matches!(
                        types.get(sig.arguments[0]).map(|d| &d.kind),
                        Some(TypeKind::Reference { mutable: false, .. })
                    );
                    let ret_is_uint = matches!(
                        types.get(types.peeled(sig.result)).map(|d| &d.kind),
                        Some(TypeKind::Integer { signed: false, .. })
                    );
                    if arg_is_shared_ref && ret_is_uint {
                        RcOpValidation::RequireFree
                    } else {
                        RcOpValidation::Decline(
                            "legality.rc-weak-count requires (&Rc<T>) -> usize signature",
                        )
                    }
                }
                RcOpKind::New
                | RcOpKind::FromVec
                | RcOpKind::FromSliceCopy
                | RcOpKind::FromBox
                | RcOpKind::FromStr
                | RcOpKind::FromString
                | RcOpKind::SameAlloc
                | RcOpKind::PtrEq
                | RcOpKind::AsPtr
                | RcOpKind::StrongCount
                | RcOpKind::GetMut
                | RcOpKind::MakeMut
                | RcOpKind::TryUnwrap => {
                    RcOpValidation::Decline("legality.rc-dyn-op unsupported op on Rc<dyn Trait>")
                }
            };
        }
        match kind {
            RcOpKind::New => {
                if matches!(payload_kind, RcPayloadKind::Sized { indirect, zst } if !(*indirect && *zst))
                {
                    RcOpValidation::AllowFreeOrCounted
                } else {
                    RcOpValidation::Decline("legality.rc-new requires sized payload")
                }
            }
            RcOpKind::FromVec => match payload_kind {
                RcPayloadKind::Slice { elem_ty, .. }
                    if self.cx.heap.is_native_vec_ty(types, sig.arguments[0])
                        && crate::analysis::heap::global_vec_elem_ty(types, sig.arguments[0])
                            .is_some_and(|e| types.peeled(e) == types.peeled(*elem_ty)) =>
                {
                    RcOpValidation::RequireFree
                }
                RcPayloadKind::Sized { .. }
                | RcPayloadKind::Slice { .. }
                | RcPayloadKind::Str
                | RcPayloadKind::Counted { .. } => RcOpValidation::Decline(
                    "legality.rc-from-vec requires native_vec_enabled and matching Vec<T>",
                ),
            },
            RcOpKind::FromSliceCopy => match payload_kind {
                RcPayloadKind::Slice {
                    elem_ty,
                    elem_indirect,
                    ..
                } => {
                    let src_matches = matches!(
                        types.get(deref_peeled(types, sig.arguments[0])).map(|d| &d.kind),
                        Some(TypeKind::Slice(src_elem))
                            if types.peeled(*src_elem) == types.peeled(*elem_ty)
                    );
                    if !src_matches {
                        RcOpValidation::Decline(
                            "legality.rc-from-slice-copy mismatched slice argument",
                        )
                    } else if *elem_indirect {
                        RcOpValidation::Decline(
                            "legality.rc-from-slice-copy indirect slice element",
                        )
                    } else {
                        RcOpValidation::RequireFree
                    }
                }
                RcPayloadKind::Sized { .. }
                | RcPayloadKind::Str
                | RcPayloadKind::Counted { .. } => {
                    RcOpValidation::Decline("legality.rc-from-slice-copy requires slice payload")
                }
            },
            RcOpKind::FromBox => {
                let arg0_desc = types.get(sig.arguments[0]);
                let box_matches = arg0_desc.is_some_and(|d| {
                    d.candidate() == RepresentationCandidate::Box
                        && d.allocator() == AllocatorIdentity::Global
                        && adt_first_arg(types, sig.arguments[0]) == Some(payload_ty)
                });
                if !box_matches {
                    RcOpValidation::Decline("legality.rc-from-box requires matching global Box<T>")
                } else {
                    match payload_kind {
                        RcPayloadKind::Slice { .. } | RcPayloadKind::Str => {
                            RcOpValidation::RequireFree
                        }
                        RcPayloadKind::Sized { indirect, zst } => {
                            let is_array = matches!(
                                types.get(types.peeled(payload_ty)).map(|d| &d.kind),
                                Some(TypeKind::Array { .. })
                            );
                            if !(*indirect && *zst)
                                && self.cx.heap.typed_heap_enabled()
                                && !self.cx.heap.non_rc_raw_alloc_reachable()
                                && !is_array
                            {
                                RcOpValidation::AllowFreeOrCounted
                            } else {
                                RcOpValidation::Decline(
                                    "legality.rc-from-box unsupported sized Box target",
                                )
                            }
                        }
                        RcPayloadKind::Counted { .. } => {
                            RcOpValidation::Decline("legality.rc-from-box invalid payload kind")
                        }
                    }
                }
            }
            RcOpKind::FromStr => {
                let is_shared_str_arg = matches!(
                    types.get(types.peeled(sig.arguments[0])).map(|d| &d.kind),
                    Some(TypeKind::Reference {
                        pointee,
                        mutable: false,
                    }) if types
                        .get(types.peeled(*pointee))
                        .is_some_and(|p| p.kind == TypeKind::Str)
                );
                if *payload_kind == RcPayloadKind::Str && is_shared_str_arg {
                    RcOpValidation::RequireFree
                } else {
                    RcOpValidation::Decline("legality.rc-from-str requires non-fat &str")
                }
            }
            RcOpKind::FromString => {
                let is_global_string = types.get(sig.arguments[0]).is_some_and(|d| {
                    d.candidate() == RepresentationCandidate::String
                        && d.allocator() == AllocatorIdentity::Global
                });
                if *payload_kind == RcPayloadKind::Str
                    && self.cx.heap.native_string_enabled()
                    && is_global_string
                {
                    RcOpValidation::RequireFree
                } else {
                    RcOpValidation::Decline(
                        "legality.rc-from-string requires native_string_enabled and global String",
                    )
                }
            }
            RcOpKind::PtrEq => match payload_kind {
                // `Rc::ptr_eq` on `Rc<str>` is provisionally admitted for `rcfree` ONLY when
                // every reachable caller is audited as a pure `PartialEq` identity shortcut
                // (`ptr_eq(a, b) || *a == *b` / `!ptr_eq(a, b) && *a != *b`), where value-equal
                // JS strings (`a === b`) are 100% observationally identical. Any non-`PartialEq`
                // caller or escape fails closed in `audit.rs`.
                RcPayloadKind::Str => RcOpValidation::RequireFree,
                // Non-ZST, non-UTF-16 `Rc<[T]>` allocates a fresh `{ $b, $o, $l }` fat-slice JS
                // object on every `FromVec` / `FromSliceCopy`, so strict JS object identity
                // (`ta === tb`) distinguishes distinct allocations (even empty slices whose `$b`
                // shares `_nv_ea`). `finish()` still declines slices that combine `PtrEq` with
                // `FromBox` because empty `Box<[T]>::default()` can share hoisted `$es_esl`.
                RcPayloadKind::Slice {
                    elem_zst: false,
                    elem_utf16_str: false,
                    ..
                } => RcOpValidation::RequireFree,
                // ZST slices, UTF-16 JS-string slices, and counted-only payloads cannot guarantee
                // unique JS object identity per allocation.
                RcPayloadKind::Slice { .. } | RcPayloadKind::Counted { .. } => {
                    RcOpValidation::Decline(
                        "legality.rc-ptr-eq requires sized or non-ZST/non-UTF16 slice payload with unique object identity",
                    )
                }
                // Direct scalars and ZSTs allocate a fresh 1-element JS array slot
                // `{ $b: [v], $o: 0 }` on every `Rc::new` (or fresh `{ $rc, v }` in `rc_counted`).
                RcPayloadKind::Sized {
                    indirect: false, ..
                } => RcOpValidation::AllowFreeOrCounted,
                // Indirect payloads preserve exact allocation identity in `rcfree` iff every
                // construction and `Copy` produces a fresh JS object; otherwise `rc_counted`
                // (`GcBox1`) still guarantees unique per-allocation `{ $rc, v }` identity.
                RcPayloadKind::Sized {
                    indirect: true,
                    zst: false,
                } => {
                    let peeled = types.peeled(payload_ty);
                    let unique_obj = types.needs_clone(peeled)
                        && matches!(
                            types.get(peeled).map(|d| &d.kind),
                            Some(
                                TypeKind::Adt {
                                    kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                                    ..
                                } | TypeKind::Tuple(_)
                            )
                        );
                    if unique_obj {
                        RcOpValidation::AllowFreeOrCounted
                    } else {
                        RcOpValidation::RequireCounted {
                            option_repr: None,
                            result_repr: None,
                            make_mut_clone: None,
                        }
                    }
                }
                RcPayloadKind::Sized {
                    indirect: true,
                    zst: true,
                } => RcOpValidation::Decline("legality.rc-ptr-eq unexpected indirect zst payload"),
            },
            RcOpKind::AsPtr => {
                let arg_is_shared_ref = matches!(
                    types.get(types.peeled(sig.arguments[0])).map(|d| &d.kind),
                    Some(TypeKind::Reference { mutable: false, .. })
                );
                let ret_is_const_ptr = matches!(
                    types.get(types.peeled(sig.result)).map(|d| &d.kind),
                    Some(TypeKind::RawPointer {
                        pointee,
                        mutable: false,
                    }) if types.peeled(*pointee) == types.peeled(payload_ty)
                );
                let unique_indirect_obj = dyn_principal.is_none()
                    && matches!(
                        payload_kind,
                        RcPayloadKind::Sized {
                            indirect: true,
                            zst: false,
                        }
                    )
                    && {
                        let peeled = types.peeled(payload_ty);
                        types.needs_clone(peeled)
                            && matches!(
                                types.get(peeled).map(|d| &d.kind),
                                Some(
                                    TypeKind::Adt {
                                        kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                                        ..
                                    } | TypeKind::Tuple(_)
                                )
                            )
                    };
                if arg_is_shared_ref && ret_is_const_ptr && unique_indirect_obj {
                    RcOpValidation::RequireFree
                } else {
                    RcOpValidation::Decline(
                        "legality.rc-as-ptr requires rcfree indirect non-ZST unique-identity payload",
                    )
                }
            }
            RcOpKind::WeakCount => {
                let arg_is_shared_ref = matches!(
                    types.get(sig.arguments[0]).map(|d| &d.kind),
                    Some(TypeKind::Reference { mutable: false, .. })
                );
                let ret_is_uint = matches!(
                    types.get(types.peeled(sig.result)).map(|d| &d.kind),
                    Some(TypeKind::Integer { signed: false, .. })
                );
                if !arg_is_shared_ref || !ret_is_uint {
                    RcOpValidation::Decline(
                        "legality.rc-weak-count requires (&Rc<T>) -> usize signature",
                    )
                } else if matches!(
                    payload_kind,
                    RcPayloadKind::Sized { indirect, zst } if !(*indirect && *zst)
                ) {
                    RcOpValidation::AllowFreeOrCounted
                } else {
                    RcOpValidation::RequireFree
                }
            }
            RcOpKind::StrongCount | RcOpKind::GetMut | RcOpKind::MakeMut | RcOpKind::TryUnwrap => {
                self.validate_rc_counted_op(
                    name,
                    rc_ty,
                    interns,
                    sig,
                    kind,
                    (payload_ty, payload_kind),
                )
            }
            RcOpKind::Clone
            | RcOpKind::Deref
            | RcOpKind::Drop
            | RcOpKind::DropGlue
            | RcOpKind::SameAlloc => RcOpValidation::AllowFreeOrCounted,
        }
    }

    fn validate_rc_counted_op(
        &self,
        name: &JsName,
        rc_ty: TypeId,
        interns: &Interns,
        sig: &Signature,
        kind: RcOpKind,
        (payload_ty, payload_kind): (TypeId, &RcPayloadKind),
    ) -> RcOpValidation {
        let types = &interns.types;
        let valid_sized =
            matches!(payload_kind, RcPayloadKind::Sized { indirect, zst } if !(*indirect && *zst));
        match kind {
            RcOpKind::StrongCount => {
                let arg_is_shared_ref = matches!(
                    types.get(sig.arguments[0]).map(|d| &d.kind),
                    Some(TypeKind::Reference { mutable: false, .. })
                );
                let ret_is_uint = matches!(
                    types.get(types.peeled(sig.result)).map(|d| &d.kind),
                    Some(TypeKind::Integer { signed: false, .. })
                );
                if valid_sized && arg_is_shared_ref && ret_is_uint {
                    RcOpValidation::RequireCounted {
                        option_repr: None,
                        result_repr: None,
                        make_mut_clone: None,
                    }
                } else {
                    RcOpValidation::Decline(
                        "legality.rc-strong-count requires sized Rc payload and (&Rc<T>) -> usize",
                    )
                }
            }
            RcOpKind::GetMut => {
                let arg_is_mut_ref = matches!(
                    types.get(sig.arguments[0]).map(|d| &d.kind),
                    Some(TypeKind::Reference { mutable: true, .. })
                );
                if !valid_sized || !arg_is_mut_ref {
                    return RcOpValidation::Decline(
                        "legality.rc-get-mut requires sized Rc payload and &mut Rc<T>",
                    );
                }
                let Some(option_repr) =
                    classify_rc_option_repr(types, interns, sig.result, payload_ty)
                else {
                    return RcOpValidation::Decline(
                        "legality.rc-get-mut unsupported Option<&mut T> enum representation",
                    );
                };
                RcOpValidation::RequireCounted {
                    option_repr: Some(option_repr),
                    result_repr: None,
                    make_mut_clone: None,
                }
            }
            RcOpKind::MakeMut => {
                let arg_is_mut_ref = matches!(
                    types.get(sig.arguments[0]).map(|d| &d.kind),
                    Some(TypeKind::Reference { mutable: true, .. })
                );
                let ret_is_mut_payload = matches!(
                    types.get(types.peeled(sig.result)).map(|d| &d.kind),
                    Some(TypeKind::Reference {
                        pointee,
                        mutable: true,
                    }) if types.peeled(*pointee) == types.peeled(payload_ty)
                );
                if !valid_sized || !arg_is_mut_ref || !ret_is_mut_payload {
                    return RcOpValidation::Decline(
                        "legality.rc-make-mut requires sized Rc payload and (&mut Rc<T>) -> &mut T",
                    );
                }
                let Some(clone_mode) = resolve_rc_make_mut_clone(
                    name,
                    rc_ty,
                    payload_ty,
                    types,
                    interns,
                    &self.std_crate_ids,
                    self.table,
                    self.funcs,
                    self.live,
                ) else {
                    return RcOpValidation::Decline(
                        "legality.rc-make-mut cannot resolve T::clone callee from make_mut body",
                    );
                };
                RcOpValidation::RequireCounted {
                    option_repr: None,
                    result_repr: None,
                    make_mut_clone: Some(clone_mode),
                }
            }
            RcOpKind::TryUnwrap => {
                let arg_is_owned = !matches!(
                    types.get(sig.arguments[0]).map(|d| &d.kind),
                    Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                );
                if !valid_sized || !arg_is_owned {
                    return RcOpValidation::Decline(
                        "legality.rc-try-unwrap requires sized Rc payload and owned Rc<T>",
                    );
                }
                let Some(result_repr) =
                    classify_rc_result_repr(types, interns, sig.result, payload_ty, rc_ty)
                else {
                    return RcOpValidation::Decline(
                        "legality.rc-try-unwrap unsupported Result<T, Rc<T>> enum representation",
                    );
                };
                RcOpValidation::RequireCounted {
                    option_repr: None,
                    result_repr: Some(result_repr),
                    make_mut_clone: None,
                }
            }
            RcOpKind::New
            | RcOpKind::Clone
            | RcOpKind::Deref
            | RcOpKind::Drop
            | RcOpKind::DropGlue
            | RcOpKind::FromVec
            | RcOpKind::FromSliceCopy
            | RcOpKind::FromBox
            | RcOpKind::FromStr
            | RcOpKind::FromString
            | RcOpKind::SameAlloc
            | RcOpKind::PtrEq
            | RcOpKind::AsPtr
            | RcOpKind::WeakCount => unreachable!("only counted-only Rc ops route here"),
        }
    }

    fn register_rc_std_op(
        &mut self,
        name: &JsName,
        sig: &Signature,
        interns: &Interns,
        spec: RcStdOpSpec,
    ) {
        let types = &interns.types;
        if !self.default_allocator
            || sig.abi.caller_location
            || sig.arguments.len() != spec.expected_args
            || usize::from(sig.abi.parameters) != spec.expected_args
        {
            return;
        }
        let rc_ty = match spec.rc_source {
            RcTypeSource::Result => sig.result,
            RcTypeSource::ArgValue => sig.arguments[0],
            RcTypeSource::TwoArgDeref => {
                let rc0 = deref_unpeeled(types, sig.arguments[0]);
                let rc1 = deref_unpeeled(types, sig.arguments[1]);
                if rc0 != rc1
                    || !types
                        .get(types.peeled(sig.result))
                        .is_some_and(|d| d.kind == TypeKind::Bool)
                {
                    return;
                }
                rc0
            }
            RcTypeSource::ArgDeref => deref_unpeeled(types, sig.arguments[0]),
        };
        let Some((is_arc, rc_direct, payload_ty, payload_kind, dyn_principal, payload_needs_drop)) =
            valid_rc_ty(
                types,
                interns,
                rc_ty,
                self.cx.heap,
                &self.local_noop_drop_dyn_graph,
            )
        else {
            return;
        };
        let peeled_payload = types.peeled(payload_ty);
        let elem_drop_glue =
            self.resolve_elem_drop_glue(payload_ty, peeled_payload, payload_needs_drop);
        let payload_support = if dyn_principal.is_some() {
            IntrusivePayloadSupport::None
        } else {
            intrusive_rc_payload_support(types, interns, payload_ty, self.cx.heap)
        };
        let intrusive_eligible = !is_intrusive_disqualifying_rc_op(spec.op, payload_support);
        let is_rc_str_ptr_eq = spec.op == RcOpKind::PtrEq
            && payload_kind == RcPayloadKind::Str
            && dyn_principal.is_none();
        match self.validate_rc_std_op(
            name,
            rc_ty,
            interns,
            sig,
            spec.op,
            (payload_ty, &payload_kind, dyn_principal),
        ) {
            RcOpValidation::Decline(reason) => {
                self.rc_candidates
                    .entry(rc_ty)
                    .and_modify(|c| {
                        c.intrusive = RcIntrusiveMode::Disqualified;
                        if c.state.is_active() {
                            c.state = RcPlanState::Declined(reason);
                        }
                    })
                    .or_insert(RcCandidate {
                        is_arc,
                        rc_direct,
                        payload_ty,
                        payload_kind,
                        dyn_principal,
                        payload_needs_drop,
                        elem_drop_glue,
                        intrusive: RcIntrusiveMode::Disqualified,
                        state: RcPlanState::Declined(reason),
                    });
            }
            RcOpValidation::AllowFreeOrCounted => {
                let entry = self.rc_candidates.entry(rc_ty).or_insert(RcCandidate {
                    is_arc,
                    rc_direct,
                    payload_ty,
                    payload_kind,
                    dyn_principal,
                    payload_needs_drop,
                    elem_drop_glue,
                    intrusive: RcIntrusiveMode::from_bool(intrusive_eligible),
                    state: RcPlanState::Active(RcTier::Free),
                });
                if !intrusive_eligible {
                    entry.intrusive = RcIntrusiveMode::Disqualified;
                }
                self.supported_rc_items.insert(
                    name.clone(),
                    SupportedRcItem {
                        rc_ty,
                        op: spec.op,
                        option_repr: None,
                        result_repr: None,
                        make_mut_clone: None,
                    },
                );
            }
            RcOpValidation::RequireFree => {
                let entry = self.rc_candidates.entry(rc_ty).or_insert(RcCandidate {
                    is_arc,
                    rc_direct,
                    payload_ty,
                    payload_kind,
                    dyn_principal,
                    payload_needs_drop,
                    elem_drop_glue,
                    intrusive: RcIntrusiveMode::Disqualified,
                    state: RcPlanState::Active(RcTier::Free),
                });
                entry.intrusive = RcIntrusiveMode::Disqualified;
                if entry.state == RcPlanState::Active(RcTier::Counted) {
                    entry.state = RcPlanState::Declined(
                        "legality.rc-tier-conflict unsized op incompatible with rc_counted",
                    );
                    return;
                }
                if is_rc_str_ptr_eq {
                    self.rc_str_ptr_eq_items.insert(name.clone());
                }
                if spec.op == RcOpKind::AsPtr {
                    self.rc_as_ptr_items.insert(name.clone());
                }
                self.supported_rc_items.insert(
                    name.clone(),
                    SupportedRcItem {
                        rc_ty,
                        op: spec.op,
                        option_repr: None,
                        result_repr: None,
                        make_mut_clone: None,
                    },
                );
            }
            RcOpValidation::RequireCounted {
                option_repr,
                result_repr,
                make_mut_clone,
            } => {
                let intrusive_ok = intrusive_eligible
                    && !matches!(make_mut_clone, Some(RcMakeMutClone::CopyScalar));
                let entry = self.rc_candidates.entry(rc_ty).or_insert(RcCandidate {
                    is_arc,
                    rc_direct,
                    payload_ty,
                    payload_kind,
                    dyn_principal,
                    payload_needs_drop,
                    elem_drop_glue,
                    intrusive: RcIntrusiveMode::from_bool(intrusive_ok),
                    state: RcPlanState::Active(RcTier::Counted),
                });
                if !intrusive_ok {
                    entry.intrusive = RcIntrusiveMode::Disqualified;
                }
                if entry.state == RcPlanState::Active(RcTier::Free) {
                    entry.state = RcPlanState::Active(RcTier::Counted);
                }
                self.supported_rc_items.insert(
                    name.clone(),
                    SupportedRcItem {
                        rc_ty,
                        op: spec.op,
                        option_repr,
                        result_repr,
                        make_mut_clone,
                    },
                );
            }
        }
    }

    fn register_cell_std_op(
        &mut self,
        name: &JsName,
        op: StandardOperation,
        sig: &Signature,
        interns: &Interns,
        spec: CellStdOpSpec,
    ) {
        let types = &interns.types;
        let expected_abi_params = spec.expected_args + usize::from(sig.abi.caller_location);
        if sig.arguments.len() != spec.expected_args
            || usize::from(sig.abi.parameters) != expected_abi_params
        {
            return;
        }
        let cell_ty = match spec.cell_source {
            CellTypeSource::Result => types.peeled(sig.result),
            CellTypeSource::ArgDeref => deref_peeled(types, sig.arguments[0]),
            CellTypeSource::ArgValue => types.peeled(sig.arguments[0]),
        };
        let Some((
            cell_kind,
            can_poison,
            payload_ty,
            payload_indirect,
            payload_zst,
            payload_needs_drop,
        )) = valid_cell_ty(types, interns, cell_ty)
        else {
            return;
        };
        let lock_ok_repr = match spec.return_kind {
            CellReturnKind::LockResult | CellReturnKind::GuardLockResult => {
                let Some(repr) = classify_lock_ok_repr(types, interns, sig.result) else {
                    return;
                };
                Some(repr)
            }
            CellReturnKind::Plain => None,
        };
        let guard_res_info = match spec.return_kind {
            CellReturnKind::GuardLockResult => {
                let Some(info) = lock_result_guard_and_err_tys(types, sig.result, cell_kind) else {
                    return;
                };
                Some(info)
            }
            CellReturnKind::Plain | CellReturnKind::LockResult => None,
        };
        let peeled_payload = types.peeled(payload_ty);
        let elem_drop_glue =
            self.resolve_elem_drop_glue(payload_ty, peeled_payload, payload_needs_drop);
        let entry = self
            .cell_candidates
            .entry(cell_ty)
            .or_insert_with(|| CellCandidate {
                kind: cell_kind,
                can_poison,
                payload_ty,
                payload_layout: super::CellPayloadLayout {
                    indirect: payload_indirect,
                    zst: payload_zst,
                    needs_drop: payload_needs_drop,
                },
                elem_drop_glue,
                guard_tys: BTreeSet::new(),
                state: PlanState::Active,
            });
        if cell_kind == CellKind::RefCell
            && matches!(spec.op, CellOpKind::Borrow | CellOpKind::BorrowMut)
        {
            let guard_ty = sig.result;
            if matches!(
                types.get(guard_ty).map(|d| d.candidate()),
                Some(RepresentationCandidate::RefCellRef | RepresentationCandidate::RefCellRefMut)
            ) {
                entry.guard_tys.insert(guard_ty);
                self.guard_to_cell.insert(guard_ty, cell_ty);
            }
        } else if let Some((guard_ty, err_ty, inner_poison_err)) = guard_res_info {
            entry.guard_tys.insert(guard_ty);
            self.guard_to_cell.insert(guard_ty, cell_ty);
            self.guard_result_to_cell.insert(sig.result, cell_ty);
            self.guard_err_to_cell.insert(err_ty, cell_ty);
            if let Some(poison_ty) = inner_poison_err {
                self.guard_err_to_cell.insert(poison_ty, cell_ty);
            }
        }
        self.record_payload_to_cell(cell_kind, peeled_payload, cell_ty);
        self.supported_cell_items.insert(
            name.clone(),
            SupportedCellItem {
                cell_ty,
                op: spec.op,
                std_op: Some(op),
                guard_direct: false,
                lock_ok_repr,
            },
        );
    }

    fn register_guard_deref_op(
        &mut self,
        name: &JsName,
        op: StandardOperation,
        sig: &Signature,
        types: &TypeTable,
        kind: CellOpKind,
    ) {
        if sig.abi.caller_location || sig.arguments.len() != 1 || sig.abi.parameters != 1 {
            return;
        }
        // Keep guard_ty UNPEELED: `RwLockReadGuard` (and `MutexGuard`/`RwLockWriteGuard` under
        // `panic=abort`) peel to `&Lock<T>`.
        let guard_ty = deref_unpeeled(types, sig.arguments[0]);
        let Some(cell_kind) = types
            .get(guard_ty)
            .and_then(|d| guard_cell_kind(d.candidate()))
        else {
            return;
        };
        let Some(payload_ty) = adt_first_arg(types, guard_ty) else {
            return;
        };
        self.pending_guards.push(PendingGuardItem {
            name: name.clone(),
            guard_ty,
            op: kind,
            std_op: Some(op),
            cell_kind,
            peeled_payload: types.peeled(payload_ty),
            guard_direct: !types.is_indirect(guard_ty),
        });
    }

    fn register_drop_glue(
        &mut self,
        name: &JsName,
        ty: TypeId,
        sig: &Signature,
        interns: &Interns,
    ) {
        let types = &interns.types;
        if sig.abi.caller_location || sig.arguments.len() != 1 || sig.abi.parameters != 1 {
            return;
        }
        // Check UNPEELED `ty`: a single-field newtype with its own `impl Drop` (`struct R(Rc<T>)`)
        // peels to `Rc<T>`, so peeling here would mistake `DropGlue(R)` for `DropGlue(Rc<T>)` and
        // delete user destructors.
        let Some(desc) = types.get(ty) else {
            return;
        };
        match desc.candidate() {
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
                if self.default_allocator =>
            {
                if let Some((
                    is_arc,
                    rc_direct,
                    payload_ty,
                    payload_kind,
                    dyn_principal,
                    payload_needs_drop,
                )) = valid_rc_ty(
                    types,
                    interns,
                    ty,
                    self.cx.heap,
                    &self.local_noop_drop_dyn_graph,
                ) {
                    let peeled_payload = types.peeled(payload_ty);
                    let elem_drop_glue =
                        self.resolve_elem_drop_glue(payload_ty, peeled_payload, payload_needs_drop);
                    let intrusive_eligible = dyn_principal.is_none()
                        && intrusive_rc_payload_support(types, interns, payload_ty, self.cx.heap)
                            != IntrusivePayloadSupport::None;
                    let entry = self.rc_candidates.entry(ty).or_insert(RcCandidate {
                        is_arc,
                        rc_direct,
                        payload_ty,
                        payload_kind,
                        dyn_principal,
                        payload_needs_drop,
                        elem_drop_glue,
                        intrusive: RcIntrusiveMode::from_bool(intrusive_eligible),
                        state: RcPlanState::Active(RcTier::Free),
                    });
                    if !intrusive_eligible {
                        entry.intrusive = RcIntrusiveMode::Disqualified;
                    }
                    self.supported_rc_items.insert(
                        name.clone(),
                        SupportedRcItem {
                            rc_ty: ty,
                            op: RcOpKind::DropGlue,
                            option_repr: None,
                            result_repr: None,
                            make_mut_clone: None,
                        },
                    );
                }
            }
            RepresentationCandidate::RefCell
            | RepresentationCandidate::Mutex
            | RepresentationCandidate::RwLock => {
                if let Some((
                    cell_kind,
                    can_poison,
                    payload_ty,
                    payload_indirect,
                    payload_zst,
                    payload_needs_drop,
                )) = valid_cell_ty(types, interns, ty)
                {
                    let peeled_payload = types.peeled(payload_ty);
                    let elem_drop_glue =
                        self.resolve_elem_drop_glue(payload_ty, peeled_payload, payload_needs_drop);
                    self.cell_candidates
                        .entry(ty)
                        .or_insert_with(|| CellCandidate {
                            kind: cell_kind,
                            can_poison,
                            payload_ty,
                            payload_layout: super::CellPayloadLayout {
                                indirect: payload_indirect,
                                zst: payload_zst,
                                needs_drop: payload_needs_drop,
                            },
                            elem_drop_glue,
                            guard_tys: BTreeSet::new(),
                            state: PlanState::Active,
                        });
                    self.record_payload_to_cell(cell_kind, peeled_payload, ty);
                    self.supported_cell_items.insert(
                        name.clone(),
                        SupportedCellItem {
                            cell_ty: ty,
                            op: CellOpKind::DropGlue,
                            std_op: None,
                            guard_direct: false,
                            lock_ok_repr: None,
                        },
                    );
                }
            }
            cand @ (RepresentationCandidate::RefCellRef
            | RepresentationCandidate::RefCellRefMut
            | RepresentationCandidate::MutexGuard
            | RepresentationCandidate::RwLockReadGuard
            | RepresentationCandidate::RwLockWriteGuard) => {
                let cell_kind = guard_cell_kind(cand).expect("checked");
                if let Some(payload_ty) = adt_first_arg(types, ty) {
                    self.pending_guards.push(PendingGuardItem {
                        name: name.clone(),
                        guard_ty: ty,
                        op: CellOpKind::GuardDropGlue,
                        std_op: None,
                        cell_kind,
                        peeled_payload: types.peeled(payload_ty),
                        guard_direct: !types.is_indirect(ty),
                    });
                }
            }
            RepresentationCandidate::None
            | RepresentationCandidate::Box
            | RepresentationCandidate::Vec
            | RepresentationCandidate::String
            | RepresentationCandidate::BTreeMap
            | RepresentationCandidate::StructuralEqEnum
            | RepresentationCandidate::Rc
            | RepresentationCandidate::Arc => {
                if matches!(desc.kind, TypeKind::Adt { .. }) {
                    self.pending_other_drop_glues.push((name.clone(), ty));
                }
            }
        }
    }

    /// Pass 1: discover `Rc`/`Arc` items and direct `RefCell`/`Mutex`/`RwLock` items, deferring
    /// guard deref and drop-glue items until every `(CellKind, payload)` mapping is collected.
    ///
    /// Also inspects direct `NativeRc*` hook callees referenced by `live` items even when
    /// `filter_live_for_repr` pruned those hook fallback bodies under `NativeRc`, so MIR-inlined
    /// `Rc::new`/`Rc::clone`/`Rc::deref`/`Rc::drop` call sites (which call `mires_rc_*` directly)
    /// still promote eligible types to Tier-0 `rcfree` or Tier-1 intrusive `rc_counted`.
    fn scan_live_items(&mut self) {
        let mut pruned_native_rc_hooks: BTreeSet<JsName> = BTreeSet::new();
        for name in self.live {
            if self.existing_bodies.contains_key(name) {
                continue;
            }
            let Some(item) = self.table.get(name) else {
                continue;
            };
            for r in &item.refs {
                if !self.live.contains(r) {
                    pruned_native_rc_hooks.insert(r.clone());
                }
            }
            let existing_ssa = self.existing_ssa_bodies.get(name);
            let scanned_func: Option<&Func> =
                existing_ssa.map(VerifiedFunc::as_func).or_else(|| {
                    self.funcs
                        .get(name)
                        .and_then(|res| res.as_ref().ok().map(Borrow::borrow))
                });
            if let (Some(func), Some(interns)) = (scanned_func, item.jir.interns()) {
                for block in &func.blocks {
                    for op in block.all_ops() {
                        if let OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            ..
                        } = &op.kind
                        {
                            if let Some(s) = interns.str(*link_name) {
                                if !self.live.contains(s) {
                                    if let Some((k, _)) = self.table.get_key_value(s) {
                                        pruned_native_rc_hooks.insert(k.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if existing_ssa.is_some() {
                continue;
            }
            let (Some(body_ref), Some(interns)) = (item.jir.body_ref(), item.jir.interns()) else {
                continue;
            };
            let Some(sig) = body_ref.fn_signature() else {
                continue;
            };
            if sig.abi.spread.is_some() {
                continue;
            }
            match body_ref.semantic() {
                Some(BodySemantic::Standard(op)) => match classify_rc_cell_std_op(op) {
                    Some(RcCellStdOp::Rc(spec)) => {
                        self.register_rc_std_op(name, sig, interns, spec)
                    }
                    Some(RcCellStdOp::Cell(spec)) => {
                        self.register_cell_std_op(name, op, sig, interns, spec);
                    }
                    Some(RcCellStdOp::GuardDeref(kind)) => {
                        self.register_guard_deref_op(name, op, sig, &interns.types, kind);
                    }
                    None => {}
                },
                Some(BodySemantic::DropGlue { ty, .. }) => {
                    self.register_drop_glue(name, ty, sig, interns);
                }
                Some(
                    BodySemantic::Ordinary
                    | BodySemantic::PanicImpl
                    | BodySemantic::JsExport
                    | BodySemantic::JsExportUnchecked
                    | BodySemantic::JsExportOut
                    | BodySemantic::JsMarshalToJs
                    | BodySemantic::JsMarshalFromJs
                    | BodySemantic::JsCodecToJs
                    | BodySemantic::JsCodecFromJs
                    | BodySemantic::StdContainerDrop,
                )
                | None => {}
            }
        }
        // Transitively expand pruned NativeRc / Rc / DropGlue callees (up to 6 hops) so multi-hop
        // chains such as `drop_in_place::<Rc<str>>` -> `<Rc<str> as Drop>::drop` ->
        // `<Global as NativeRcOps>::rc_drop` -> `std::rc::mires_rc_drop` are always discovered
        // even when `filter_live_for_repr` pruned intermediate hook bodies.
        let mut hook_queue: Vec<(JsName, u8)> = pruned_native_rc_hooks
            .iter()
            .cloned()
            .map(|k| (k, 0))
            .collect();
        while let Some((hook_name, depth)) = hook_queue.pop() {
            if depth >= 6 {
                continue;
            }
            let Some(item) = self.table.get(&hook_name) else {
                continue;
            };
            let is_rc_or_drop_chain = match item.jir.semantic() {
                Some(BodySemantic::Standard(op)) => {
                    op.is_native_rc()
                        || classify_rc_cell_std_op(op)
                            .is_some_and(|c| matches!(c, RcCellStdOp::Rc(_)))
                }
                Some(BodySemantic::DropGlue { ty, .. }) => {
                    item.jir.interns().is_some_and(|interns| {
                        matches!(
                            interns
                                .types
                                .get(interns.types.peeled(ty))
                                .map(|d| d.candidate()),
                            Some(RepresentationCandidate::Rc | RepresentationCandidate::Arc)
                        )
                    })
                }
                Some(BodySemantic::Ordinary) => item.refs.len() <= 4,
                _ => false,
            };
            if !is_rc_or_drop_chain {
                continue;
            }
            for r in &item.refs {
                if !self.live.contains(r) && pruned_native_rc_hooks.insert(r.clone()) {
                    hook_queue.push((r.clone(), depth + 1));
                }
            }
        }
        for hook_name in &pruned_native_rc_hooks {
            if self.existing_bodies.contains_key(hook_name)
                || self.existing_ssa_bodies.contains_key(hook_name)
            {
                continue;
            }
            let Some(item) = self.table.get(hook_name) else {
                continue;
            };
            let (Some(body_ref), Some(interns)) = (item.jir.body_ref(), item.jir.interns()) else {
                continue;
            };
            let Some(sig) = body_ref.fn_signature() else {
                continue;
            };
            if sig.abi.spread.is_some() {
                continue;
            }
            match body_ref.semantic() {
                Some(BodySemantic::Standard(op)) => {
                    if op.is_native_rc()
                        || matches!(
                            op,
                            StandardOperation::RcDrop
                                | StandardOperation::RcPtrEq
                                | StandardOperation::RcSameAlloc
                        )
                    {
                        if let Some(RcCellStdOp::Rc(spec)) = classify_rc_cell_std_op(op) {
                            self.register_rc_std_op(hook_name, sig, interns, spec);
                        }
                    }
                }
                Some(BodySemantic::DropGlue { ty, .. }) => {
                    if matches!(
                        interns
                            .types
                            .get(interns.types.peeled(ty))
                            .map(|d| d.candidate()),
                        Some(RepresentationCandidate::Rc | RepresentationCandidate::Arc)
                    ) {
                        self.register_drop_glue(hook_name, ty, sig, interns);
                    }
                }
                _ => {}
            }
        }
        self.register_rc_forwarding_wrappers();
        // Catch any remaining `RcDrop` / `NativeRcDrop` / `DropGlue` items in `self.table` for
        // already-discovered `rc_candidates` that may become directly referenced after Phase O
        // inlining (e.g. `Vec<Rc<str>>::drop` inlining into a caller and exposing
        // `std::rc::mires_rc_drop`).
        if !self.rc_candidates.is_empty() {
            let discovered_rc_tys: BTreeSet<TypeId> = self.rc_candidates.keys().copied().collect();
            let mut extra_drops: Vec<(JsName, Option<RcStdOpSpec>, Option<TypeId>)> = Vec::new();
            for (name, item) in self.table {
                if self.supported_rc_items.contains_key(name)
                    || self.existing_bodies.contains_key(name)
                    || self.existing_ssa_bodies.contains_key(name)
                {
                    continue;
                }
                let (Some(body_ref), Some(interns)) = (item.jir.body_ref(), item.jir.interns())
                else {
                    continue;
                };
                let Some(sig) = body_ref.fn_signature() else {
                    continue;
                };
                if sig.abi.spread.is_some() {
                    continue;
                }
                match body_ref.semantic() {
                    Some(BodySemantic::Standard(
                        op @ (StandardOperation::RcDrop | StandardOperation::NativeRcDrop),
                    )) => {
                        if let Some(RcCellStdOp::Rc(spec)) = classify_rc_cell_std_op(op) {
                            if let Some(&arg0) = sig.arguments.first() {
                                let rc_ty = deref_unpeeled(&interns.types, arg0);
                                if discovered_rc_tys.contains(&rc_ty) {
                                    extra_drops.push((name.clone(), Some(spec), None));
                                }
                            }
                        }
                    }
                    Some(BodySemantic::DropGlue { ty, .. }) if discovered_rc_tys.contains(&ty) => {
                        extra_drops.push((name.clone(), None, Some(ty)));
                    }
                    _ => {}
                }
            }
            for (name, spec, drop_ty) in extra_drops {
                let Some(item) = self.table.get(&name) else {
                    continue;
                };
                let (Some(body_ref), Some(interns)) = (item.jir.body_ref(), item.jir.interns())
                else {
                    continue;
                };
                let Some(sig) = body_ref.fn_signature() else {
                    continue;
                };
                if let Some(spec) = spec {
                    self.register_rc_std_op(&name, sig, interns, spec);
                } else if let Some(ty) = drop_ty {
                    self.register_drop_glue(&name, ty, sig, interns);
                }
            }
        }
    }

    /// Recognizes single-block pure forwarding wrappers (such as
    /// `<Global as NativeRcOps<T>>::rc_deref`, `rc_clone`, `rc_drop`, `rc_from_vec`,
    /// `rc_strong_count`, `rc_try_unwrap`, `rc_ptr_eq`, `rc_ptr_eq_global`, and
    /// `<str as RcCloneFromRef>::clone_to_rc_global`) whose entire body passes its parameters 1:1
    /// to an already-registered `supported_rc_items` entry and returns its result directly.
    ///
    /// Registering them in `supported_rc_items` ensures direct calls to these wrappers inline
    /// directly via `ReprOutcome::rc_cell_ops` with zero JS wrapper-call overhead once the target
    /// `Rc<T>`/`Arc<T>` commits.
    fn register_rc_forwarding_wrappers(&mut self) {
        if !self.default_allocator || self.supported_rc_items.is_empty() {
            return;
        }
        // Bounded passes catch multi-hop chains such as `NativeRcPtrEqOps::rc_ptr_eq` ->
        // `RcPtrEqGlobal::rc_ptr_eq_global` -> `mires_rc_ptr_eq`.
        for _ in 0..4 {
            let mut newly_matched: Vec<(JsName, SupportedRcItem)> = Vec::new();
            for name in self.live {
                if self.supported_rc_items.contains_key(name)
                    || self.supported_cell_items.contains_key(name)
                    || self.existing_bodies.contains_key(name)
                    || self.existing_ssa_bodies.contains_key(name)
                {
                    continue;
                }
                let Some(item) = self.table.get(name) else {
                    continue;
                };
                if item.linkage.is_exported()
                    || item.linkage.is_root()
                    || item.jir.semantic() != Some(BodySemantic::Ordinary)
                {
                    continue;
                }
                let (Some(Ok(func_ref)), Some(interns)) =
                    (self.funcs.get(name), item.jir.interns())
                else {
                    continue;
                };
                if let Some(info) = match_pure_rc_forwarding_wrapper(
                    func_ref.borrow(),
                    interns,
                    self.table,
                    &self.supported_rc_items,
                ) {
                    newly_matched.push((name.clone(), info));
                }
            }
            if newly_matched.is_empty() {
                break;
            }
            for (name, info) in newly_matched {
                if info.op == RcOpKind::PtrEq
                    && self
                        .rc_candidates
                        .get(&info.rc_ty)
                        .is_some_and(|c| c.payload_kind == RcPayloadKind::Str)
                {
                    self.rc_str_ptr_eq_items.insert(name.clone());
                }
                if info.op == RcOpKind::AsPtr {
                    self.rc_as_ptr_items.insert(name.clone());
                }
                self.supported_rc_items.insert(name, info);
            }
        }
    }

    /// Pass 2: attach guard deref/drop-glue items, any remaining unpeeled guard types observed in
    /// live `TypeTable`s, and `LockResult`/`TryLockResult`/`PoisonError`/`TryLockError` drop glues.
    #[expect(
        clippy::too_many_lines,
        reason = "completes Pass 2 guard/wrapper/drop-glue discovery across all live type tables"
    )]
    fn finish(mut self) -> Discovery {
        // Fail closed on `Rc<[T]>` combining `PtrEq` with `FromBox`: `FromBox` forwards the
        // `Box<[T]>` fat-slice object verbatim, which for empty `Box::<[T]>::default()` can share
        // the hoisted `$es_esl` singleton across distinct allocations.
        let mut slice_has_ptr_eq: BTreeSet<TypeId> = BTreeSet::new();
        let mut slice_has_from_box: BTreeSet<TypeId> = BTreeSet::new();
        for info in self.supported_rc_items.values() {
            match info.op {
                RcOpKind::PtrEq | RcOpKind::SameAlloc => {
                    slice_has_ptr_eq.insert(info.rc_ty);
                }
                RcOpKind::FromBox => {
                    slice_has_from_box.insert(info.rc_ty);
                }
                RcOpKind::New
                | RcOpKind::Clone
                | RcOpKind::Deref
                | RcOpKind::Drop
                | RcOpKind::DropGlue
                | RcOpKind::FromVec
                | RcOpKind::FromSliceCopy
                | RcOpKind::FromStr
                | RcOpKind::FromString
                | RcOpKind::AsPtr
                | RcOpKind::StrongCount
                | RcOpKind::WeakCount
                | RcOpKind::GetMut
                | RcOpKind::MakeMut
                | RcOpKind::TryUnwrap => {}
            }
        }
        for (&rc_ty, cand) in &mut self.rc_candidates {
            if matches!(cand.payload_kind, RcPayloadKind::Slice { .. })
                && cand.state.is_active()
                && slice_has_ptr_eq.contains(&rc_ty)
                && slice_has_from_box.contains(&rc_ty)
            {
                cand.intrusive = RcIntrusiveMode::Disqualified;
                cand.state = RcPlanState::Declined(
                    "legality.rc-ptr-eq slice FromBox may share hoisted empty slice",
                );
            }
        }

        for pg in self.pending_guards {
            let cell_ty = self.guard_to_cell.get(&pg.guard_ty).copied().or_else(|| {
                self.payload_to_cell
                    .get(&(pg.cell_kind, pg.peeled_payload))
                    .and_then(|opt| *opt)
            });
            let Some(cell_ty) = cell_ty else {
                continue;
            };
            if let Some(cand) = self.cell_candidates.get_mut(&cell_ty) {
                cand.guard_tys.insert(pg.guard_ty);
                self.guard_to_cell.insert(pg.guard_ty, cell_ty);
                self.supported_cell_items.insert(
                    pg.name,
                    SupportedCellItem {
                        cell_ty,
                        op: pg.op,
                        std_op: pg.std_op,
                        guard_direct: pg.guard_direct,
                        lock_ok_repr: None,
                    },
                );
            }
        }

        // Also associate any unpeeled guard `TypeId` appearing in any live item's `TypeTable`
        // whose `(CellKind, payload)` matches a candidate cell (catches guards produced by
        // unsupported methods like `RefCell::try_borrow`, `Ref::map`, etc.).
        for name in self.live {
            let Some(interns) = self.table.get(name).and_then(|i| i.jir.interns()) else {
                continue;
            };
            let types = &interns.types;
            for desc in types.iter() {
                let Some(cell_kind) = guard_cell_kind(desc.candidate()) else {
                    continue;
                };
                let guard_ty = desc.id;
                if self.guard_to_cell.contains_key(&guard_ty) {
                    continue;
                }
                let Some(payload_ty) = adt_first_arg(types, guard_ty) else {
                    continue;
                };
                if let Some(Some(cell_ty)) = self
                    .payload_to_cell
                    .get(&(cell_kind, types.peeled(payload_ty)))
                {
                    if let Some(cand) = self.cell_candidates.get_mut(cell_ty) {
                        cand.guard_tys.insert(guard_ty);
                        self.guard_to_cell.insert(guard_ty, *cell_ty);
                    }
                }
            }
        }

        // Also discover `Option<Guard>` (`BoundaryKind::Option`) and 2-variant `Result<Guard, ...>`
        // (`BoundaryKind::Result`, e.g. from `Ref::filter_map` / `RefMut::filter_map`) types:
        // - `Option<Guard>` / `Result<Guard, CopyType>` / `Result<CopyType, Guard>` ->
        //   `guard_option_to_cell` (drop glue is a no-op `GuardResultDropGlue`),
        // - `Result<Guard, Guard>` (both variants belong to the same `cell_ty`) ->
        //   `guard_both_result_to_cell` (drop glue is a no-op `GuardResultDropGlue`),
        // - `Result<Ref/RefMut<U>, Ref/RefMut<T>>` (one variant belongs to `cell_ty`, the other
        //   is a distinct `RefCellRef`/`RefCellRefMut` guard not owned by `cell_ty`) ->
        //   `guard_mixed_result_to_cell` (keeps its real `DropGlue` body so the other `Ref` still
        //   releases its borrow flag, while skipping `sig_guards` once body-verified).
        if !self.guard_to_cell.is_empty() {
            for name in self.live {
                let Some(interns) = self.table.get(name).and_then(|i| i.jir.interns()) else {
                    continue;
                };
                let types = &interns.types;
                for desc in types.iter() {
                    let bkind = desc.boundary_kind();
                    if !matches!(bkind, BoundaryKind::Option | BoundaryKind::Result)
                        || self.guard_result_to_cell.contains_key(&desc.id)
                        || self.guard_option_to_cell.contains_key(&desc.id)
                        || self.guard_ref_option_to_cell.contains_key(&desc.id)
                        || self.guard_both_result_to_cell.contains_key(&desc.id)
                        || self.guard_mixed_result_to_cell.contains_key(&desc.id)
                    {
                        continue;
                    }
                    let TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    } = &desc.kind
                    else {
                        continue;
                    };
                    if variants.len() != 2 {
                        continue;
                    }
                    // Classify each variant's sole non-ZST field (or empty/ZST).
                    #[derive(Clone, Copy)]
                    enum VarShape {
                        Empty,
                        OwnedGuard(TypeId),
                        OwnedGuardRef(TypeId),
                        OtherRefCellGuard,
                        DropFreeNonGuard,
                        Unsupported,
                    }
                    let classify_variant =
                        |v: &mires_object::jir::types::VariantDescriptor| -> VarShape {
                            let mut non_zst = v.fields.iter().filter(|f| !types.is_zst(f.ty));
                            match (non_zst.next(), non_zst.next()) {
                                (None, _) => VarShape::Empty,
                                (Some(f), None) => {
                                    if let Some(&cell_ty) = self.guard_to_cell.get(&f.ty) {
                                        VarShape::OwnedGuard(cell_ty)
                                    } else if bkind == BoundaryKind::Option
                                        && matches!(
                                            types.get(f.ty).map(|d| &d.kind),
                                            Some(TypeKind::Reference { pointee, .. })
                                                if self.guard_to_cell.contains_key(pointee)
                                        )
                                    {
                                        let Some(TypeKind::Reference { pointee, .. }) =
                                            types.get(f.ty).map(|d| &d.kind)
                                        else {
                                            unreachable!("guarded above");
                                        };
                                        VarShape::OwnedGuardRef(self.guard_to_cell[pointee])
                                    } else if types.get(f.ty).is_some_and(|d| {
                                        matches!(
                                            d.candidate(),
                                            RepresentationCandidate::RefCellRef
                                                | RepresentationCandidate::RefCellRefMut
                                        )
                                    }) {
                                        VarShape::OtherRefCellGuard
                                    } else if bkind == BoundaryKind::Result
                                        && types.get(f.ty).is_some_and(|d| !d.layout.needs_drop())
                                    {
                                        VarShape::DropFreeNonGuard
                                    } else {
                                        VarShape::Unsupported
                                    }
                                }
                                _ => VarShape::Unsupported,
                            }
                        };
                    let s0 = classify_variant(&variants[mires_object::jir::types::VariantIdx(0)]);
                    let s1 = classify_variant(&variants[mires_object::jir::types::VariantIdx(1)]);
                    match (s0, s1) {
                        (VarShape::OwnedGuard(c), VarShape::Empty | VarShape::DropFreeNonGuard) => {
                            self.guard_option_to_cell.insert(desc.id, (c, 0));
                        }
                        (VarShape::Empty | VarShape::DropFreeNonGuard, VarShape::OwnedGuard(c)) => {
                            self.guard_option_to_cell.insert(desc.id, (c, 1));
                        }
                        (VarShape::OwnedGuardRef(c), VarShape::Empty)
                            if bkind == BoundaryKind::Option =>
                        {
                            self.guard_ref_option_to_cell.insert(desc.id, (c, 0));
                        }
                        (VarShape::Empty, VarShape::OwnedGuardRef(c))
                            if bkind == BoundaryKind::Option =>
                        {
                            self.guard_ref_option_to_cell.insert(desc.id, (c, 1));
                        }
                        (VarShape::OwnedGuard(c0), VarShape::OwnedGuard(c1))
                            if bkind == BoundaryKind::Result && c0 == c1 =>
                        {
                            self.guard_both_result_to_cell.insert(desc.id, c0);
                        }
                        (VarShape::OwnedGuard(c0), VarShape::OwnedGuard(c1))
                            if bkind == BoundaryKind::Result =>
                        {
                            self.guard_mixed_result_to_cell
                                .insert(desc.id, [Some(c0), Some(c1)]);
                        }
                        (VarShape::OwnedGuard(c), VarShape::OtherRefCellGuard)
                            if bkind == BoundaryKind::Result =>
                        {
                            self.guard_mixed_result_to_cell
                                .insert(desc.id, [Some(c), None]);
                        }
                        (VarShape::OtherRefCellGuard, VarShape::OwnedGuard(c))
                            if bkind == BoundaryKind::Result =>
                        {
                            self.guard_mixed_result_to_cell
                                .insert(desc.id, [None, Some(c)]);
                        }
                        _ => {}
                    }
                }
            }
        }

        // Attach `DropGlue(LockResult<Guard> | TryLockResult<Guard> | Option<Guard> | Result<Guard, Guard> | PoisonError<Guard> | TryLockError<Guard>)`,
        // and record mixed `Result<Ref/RefMut<U>, Ref/RefMut<T>>` drop glues without replacing them
        // with a no-op.
        for (name, ty) in self.pending_other_drop_glues {
            let cell_ty = self
                .guard_result_to_cell
                .get(&ty)
                .copied()
                .or_else(|| self.guard_option_to_cell.get(&ty).map(|&(c, _)| c))
                .or_else(|| self.guard_both_result_to_cell.get(&ty).copied())
                .or_else(|| self.guard_err_to_cell.get(&ty).copied());
            if let Some(cell_ty) = cell_ty {
                self.supported_cell_items.insert(
                    name,
                    SupportedCellItem {
                        cell_ty,
                        op: CellOpKind::GuardResultDropGlue,
                        std_op: None,
                        guard_direct: false,
                        lock_ok_repr: None,
                    },
                );
            } else if let Some(&owners) = self.guard_mixed_result_to_cell.get(&ty) {
                self.mixed_guard_result_drop_glues
                    .insert(name, (ty, owners));
            }
        }

        // Defense in depth: any `Rc`/`Arc` candidate carrying a counted-only op (`StrongCount`,
        // `GetMut`, `MakeMut`, `TryUnwrap`) is definitively count-observed.
        if !self.local_count_observed_rc.all {
            for info in self.supported_rc_items.values() {
                if matches!(
                    info.op,
                    RcOpKind::StrongCount
                        | RcOpKind::GetMut
                        | RcOpKind::MakeMut
                        | RcOpKind::TryUnwrap
                ) {
                    self.local_count_observed_rc.handles.insert(info.rc_ty);
                }
            }
        }

        Discovery {
            rc_candidates: self.rc_candidates,
            cell_candidates: self.cell_candidates,
            supported_rc_items: self.supported_rc_items,
            supported_cell_items: self.supported_cell_items,
            rc_str_ptr_eq_items: self.rc_str_ptr_eq_items,
            rc_as_ptr_items: self.rc_as_ptr_items,
            guard_to_cell: self.guard_to_cell,
            guard_result_to_cell: self.guard_result_to_cell,
            guard_option_to_cell: self.guard_option_to_cell,
            guard_ref_option_to_cell: self.guard_ref_option_to_cell,
            guard_both_result_to_cell: self.guard_both_result_to_cell,
            guard_mixed_result_to_cell: self.guard_mixed_result_to_cell,
            mixed_guard_result_drop_glues: self.mixed_guard_result_drop_glues,
            guard_err_to_cell: self.guard_err_to_cell,
            authenticated_any_principals: self.authenticated_any_principals,
            local_noop_drop_dyn_graph: self.local_noop_drop_dyn_graph,
            local_noop_drop_dyn: self.local_noop_drop_dyn,
            local_count_observed_rc: self.local_count_observed_rc,
        }
    }
}

pub(super) fn discover_candidates<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    default_allocator: bool,
    existing_bodies: &BTreeMap<JsName, NativeBody>,
    existing_ssa_bodies: &BTreeMap<JsName, VerifiedFunc<PreAbi>>,
) -> Discovery {
    let mut builder = DiscoveryBuilder::new(
        table,
        funcs,
        live,
        cx,
        default_allocator,
        existing_bodies,
        existing_ssa_bodies,
    );
    builder.scan_live_items();
    builder.finish()
}

/// Coinductive drop-free check for `ty` under `default_allocator` and the current `active_rc` set.
/// Returns `true` only when dropping a value of type `ty` has NO observable user `Drop` side
/// effects (never runs custom `Drop::drop` impls and never observes deallocation via raw pointers).
/// Pushes child element types of a known stdlib container carrying `has_own_drop()` onto `stack`,
/// returning `false` (fail closed) if the container is unsupported or its backing allocator/mode
/// makes dropping it observable.
fn rc_drop_is_count_unobserved(
    table: &TypeTable,
    ty: TypeId,
    desc: &mires_object::jir::types::TypeDescriptor,
    heap: &crate::analysis::heap::HeapPlan,
    local_count_observed_rc: &LocalCountObservedRc,
) -> bool {
    if desc.allocator() != AllocatorIdentity::Global
        || desc.abi() != NominalAbi::Rust
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
    {
        return false;
    }
    let is_dyn_pointee = matches!(&desc.kind, TypeKind::Adt { args, .. } if args.first().is_some_and(|&pt| {
        matches!(
            table.get(table.peeled(pt)).map(|d| &d.kind),
            Some(TypeKind::Dynamic { .. })
        )
    }));
    match heap.native_rc_plan() {
        Some(plan) if !plan.count_observed_handles.is_all() => {
            if !plan.is_count_observed(ty) {
                heap.is_native_rc_ty(table, ty) || !local_count_observed_rc.is_observed(ty)
            } else {
                // `close_native_rc_plan_from_entries` conservatively inserts every `Rc<dyn Trait>`
                // into `raw_map_handles` (and thus `count_observed_handles`) whenever any
                // unrelated concrete `Rc` uses `from_raw`. When `local_count_observed_rc` proves
                // this specific `Rc<dyn Trait>` has zero count/raw-map observations and never
                // crosses external boundaries, it is still provably count-unobserved.
                is_dyn_pointee && plan.needs_raw_map(ty) && !local_count_observed_rc.is_observed(ty)
            }
        }
        _ => !local_count_observed_rc.is_observed(ty),
    }
}

fn push_own_drop_container_children(
    table: &TypeTable,
    ty: TypeId,
    desc: &mires_object::jir::types::TypeDescriptor,
    is_committed_native: bool,
    heap: &crate::analysis::heap::HeapPlan,
    local_count_observed_rc: &LocalCountObservedRc,
    stack: &mut Vec<TypeId>,
) -> bool {
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return false;
    };
    if desc.allocator() != AllocatorIdentity::Global {
        return false;
    }
    match desc.candidate() {
        RepresentationCandidate::String
            if !heap.non_rc_raw_alloc_reachable() || heap.native_string_enabled() =>
        {
            true
        }
        RepresentationCandidate::Vec
            if heap.is_native_vec_ty(table, ty)
                || (!heap.non_rc_raw_alloc_reachable()
                    && heap.is_unregistered_typed_heap()
                    && !heap.has_vec_from_raw_disqualified()) =>
        {
            args.first().is_some_and(|&elem| {
                stack.push(elem);
                true
            })
        }
        RepresentationCandidate::Box
            if heap.typed_heap_enabled() && !heap.non_rc_raw_alloc_reachable() =>
        {
            args.first().is_some_and(|&elem| {
                stack.push(elem);
                true
            })
        }
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
            if rc_drop_is_count_unobserved(table, ty, desc, heap, local_count_observed_rc) =>
        {
            args.first().is_some_and(|&elem| {
                stack.push(elem);
                true
            })
        }
        RepresentationCandidate::BTreeMap
            if !heap.non_rc_raw_alloc_reachable() || is_committed_native =>
        {
            if args.len() >= 2 {
                stack.push(args[0]);
                stack.push(args[1]);
                true
            } else {
                false
            }
        }
        RepresentationCandidate::None
        | RepresentationCandidate::Box
        | RepresentationCandidate::Vec
        | RepresentationCandidate::String
        | RepresentationCandidate::BTreeMap
        | RepresentationCandidate::StructuralEqEnum
        | RepresentationCandidate::Rc
        | RepresentationCandidate::Arc
        | RepresentationCandidate::RefCell
        | RepresentationCandidate::RefCellRef
        | RepresentationCandidate::RefCellRefMut
        | RepresentationCandidate::Mutex
        | RepresentationCandidate::MutexGuard
        | RepresentationCandidate::RwLock
        | RepresentationCandidate::RwLockReadGuard
        | RepresentationCandidate::RwLockWriteGuard => match desc.boundary_kind() {
            BoundaryKind::BTreeMap if !heap.non_rc_raw_alloc_reachable() || is_committed_native => {
                if args.len() >= 2 {
                    stack.push(args[0]);
                    stack.push(args[1]);
                    true
                } else {
                    false
                }
            }
            BoundaryKind::BTreeSet if !heap.non_rc_raw_alloc_reachable() || is_committed_native => {
                args.first().is_some_and(|&elem| {
                    stack.push(elem);
                    true
                })
            }
            BoundaryKind::BTreeMap
            | BoundaryKind::BTreeSet
            | BoundaryKind::None
            | BoundaryKind::String
            | BoundaryKind::Vec
            | BoundaryKind::Option
            | BoundaryKind::Result
            | BoundaryKind::Box
            | BoundaryKind::StdHashMap
            | BoundaryKind::HostHashMap
            | BoundaryKind::StdHashSet
            | BoundaryKind::HostHashSet
            | BoundaryKind::JsMapEntries
            | BoundaryKind::JsBTreeMapEntries
            | BoundaryKind::JsSetEntries
            | BoundaryKind::JsBTreeSetEntries
            | BoundaryKind::HostAny
            | BoundaryKind::JsString
            | BoundaryKind::JsArray
            | BoundaryKind::JsUint8Array
            | BoundaryKind::JsFn
            | BoundaryKind::Promise
            | BoundaryKind::TypedPromise
            | BoundaryKind::Opaque
            | BoundaryKind::JsObject
            | BoundaryKind::HostBox
            | BoundaryKind::DisposableCallback
            | BoundaryKind::JsCallback => false,
        },
    }
}

#[cfg(test)]
pub(super) fn payload_is_drop_free(
    table: &TypeTable,
    raw_ty: TypeId,
    active_rc: &BTreeSet<TypeId>,
    committed_native_types: &BTreeSet<TypeId>,
    default_allocator: bool,
    heap: &crate::analysis::heap::HeapPlan,
) -> bool {
    payload_is_drop_free_with_dyn(
        table,
        raw_ty,
        active_rc,
        committed_native_types,
        default_allocator,
        heap,
        &LocalNoopDropDyn::default(),
        &LocalCountObservedRc::default(),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "coinductive payload drop-freeness check threads active rcfree, native types, dyn noop-drop, and refcount-observation facts"
)]
pub(super) fn payload_is_drop_free_with_dyn(
    table: &TypeTable,
    raw_ty: TypeId,
    active_rc: &BTreeSet<TypeId>,
    committed_native_types: &BTreeSet<TypeId>,
    default_allocator: bool,
    heap: &crate::analysis::heap::HeapPlan,
    local_noop_dyn: &LocalNoopDropDyn,
    local_count_observed_rc: &LocalCountObservedRc,
) -> bool {
    if !default_allocator {
        return false;
    }
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![raw_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let Some(desc) = table.get(ty) else {
            return false;
        };
        if !desc.layout.needs_drop() {
            continue;
        }
        let peeled = table.peeled(ty);
        let is_committed_native =
            committed_native_types.contains(&ty) || committed_native_types.contains(&peeled);
        // Check unpeeled standard/host hash maps and sets before `has_own_drop()` so both
        // `mires_std` (`has_own_drop == false`, Vec-backed) and `std`/`hashbrown`
        // (`has_own_drop == true`) follow the same drop-freeness proof without bypassing
        // transparent user newtypes that carry their own `impl Drop`.
        if let TypeKind::Adt { args, .. } = &desc.kind {
            match desc.boundary_kind() {
                BoundaryKind::StdHashMap
                    if args.len() == 3
                        && desc.allocator() != AllocatorIdentity::Custom
                        && (!heap.non_rc_raw_alloc_reachable() || is_committed_native) =>
                {
                    stack.push(args[0]);
                    stack.push(args[1]);
                    stack.push(args[2]);
                    continue;
                }
                BoundaryKind::StdHashSet
                    if args.len() == 2
                        && desc.allocator() != AllocatorIdentity::Custom
                        && (!heap.non_rc_raw_alloc_reachable() || is_committed_native) =>
                {
                    stack.push(args[0]);
                    stack.push(args[1]);
                    continue;
                }
                BoundaryKind::HostHashMap if args.len() == 2 => {
                    stack.push(args[0]);
                    stack.push(args[1]);
                    continue;
                }
                BoundaryKind::HostHashSet if args.len() == 1 => {
                    stack.push(args[0]);
                    continue;
                }
                BoundaryKind::StdHashMap
                | BoundaryKind::StdHashSet
                | BoundaryKind::HostHashMap
                | BoundaryKind::HostHashSet
                | BoundaryKind::None
                | BoundaryKind::String
                | BoundaryKind::Vec
                | BoundaryKind::Option
                | BoundaryKind::Result
                | BoundaryKind::Box
                | BoundaryKind::BTreeMap
                | BoundaryKind::BTreeSet
                | BoundaryKind::JsMapEntries
                | BoundaryKind::JsBTreeMapEntries
                | BoundaryKind::JsSetEntries
                | BoundaryKind::JsBTreeSetEntries
                | BoundaryKind::HostAny
                | BoundaryKind::JsString
                | BoundaryKind::JsArray
                | BoundaryKind::JsUint8Array
                | BoundaryKind::JsFn
                | BoundaryKind::Promise
                | BoundaryKind::TypedPromise
                | BoundaryKind::Opaque
                | BoundaryKind::JsObject
                | BoundaryKind::HostBox
                | BoundaryKind::DisposableCallback
                | BoundaryKind::JsCallback => {}
            }
        }
        // Check `TypeKind::Dynamic` before `has_own_drop()` because trait objects may carry
        // `DropKind::Own`; closed-world CHA proves every concrete implementor's drop is a no-op.
        if let TypeKind::Dynamic { .. } = &desc.kind {
            if dyn_ty_is_noop_drop(table, ty, heap, local_noop_dyn) {
                continue;
            }
            return false;
        }
        if desc.layout.has_own_drop() {
            if active_rc.contains(&ty) || active_rc.contains(&peeled) {
                continue;
            }
            if push_own_drop_container_children(
                table,
                ty,
                desc,
                is_committed_native,
                heap,
                local_count_observed_rc,
                &mut stack,
            ) {
                continue;
            }
            return false;
        }
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
            continue;
        }
        match &desc.kind {
            TypeKind::Tuple(fields) => {
                for &f in fields {
                    stack.push(f);
                }
            }
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                stack.push(*element);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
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
            TypeKind::Closure { upvars, .. } => {
                for &u in upvars {
                    stack.push(u);
                }
            }
            TypeKind::Pattern(base) => {
                stack.push(*base);
            }
            // Fail closed on unions, opaque ADTs, coroutines, unverified trait objects, and any
            // other non-structurally-decomposable type that reported `needs_drop()`.
            TypeKind::Adt {
                kind: AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => return false,
        }
    }
    true
}

/// Strictly authenticates `core::any::Any` trait `DefinitionId`s in `table`.
///
/// Rejects user-defined `trait Any` (even in a crate compiled with `--crate-name core`) by
/// anchoring `core` crate IDs exclusively to rustc-tagged standard/diagnostic items (`StdCrateIndex`
/// `auth_core` + `RefCell*` lang/diagnostic items) and verifying either a vtable whose sole method
/// is `core::any::Any::type_id` in an authenticated `core` crate or a `TypeDescriptor` in an
/// authenticated `core` crate named `"dyn core::any::Any"`.
pub(super) fn authenticate_core_any_principals(
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeSet<DefinitionId> {
    let std_idx = crate::analysis::std_index::StdCrateIndex::discover(table);
    let mut auth_core = std_idx.auth_core;
    let mut seen_tables: HashSet<TypeTableKey<'_>> = HashSet::new();

    for item in table.values() {
        if let Some(body_ref) = item.jir.body_ref() {
            if let Some(BodySemantic::Standard(op)) = body_ref.semantic() {
                if matches!(
                    op,
                    StandardOperation::RefCellNew
                        | StandardOperation::RefCellBorrow
                        | StandardOperation::RefCellBorrowMut
                        | StandardOperation::RefCellIntoInner
                        | StandardOperation::RefCellGetMut
                        | StandardOperation::RefCellReplace
                        | StandardOperation::RefCellRefDeref
                        | StandardOperation::RefCellRefMutDeref
                        | StandardOperation::RefCellRefMutDerefMut
                ) {
                    auth_core.insert(body_ref.item().definition.crate_id);
                }
            }
        }
        if let Some(interns) = item.jir.interns() {
            if seen_tables.insert(TypeTableKey::new(&interns.types)) {
                for desc in interns.types.iter() {
                    if matches!(
                        desc.candidate(),
                        RepresentationCandidate::RefCell
                            | RepresentationCandidate::RefCellRef
                            | RepresentationCandidate::RefCellRefMut
                    ) {
                        if let TypeKind::Adt { def, .. } = desc.kind {
                            auth_core.insert(def.crate_id);
                        }
                    }
                }
            }
        }
    }

    if auth_core.is_empty() {
        return BTreeSet::new();
    }

    let mut principals = BTreeSet::new();
    let mut seen_name_tables: HashSet<TypeTableKey<'_>> = HashSet::new();

    for item in table.values() {
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if item.kind == ItemKind::Vtable {
            if let Some(vt) = item.jir.body().and_then(Body::as_vtable) {
                if let Some(def) = vt.trait_def() {
                    if auth_core.contains(&def.crate_id) && vt.methods.len() == 1 {
                        if let VtableMethod::Method(target) = &vt.methods[0] {
                            if auth_core.contains(&target.item.definition.crate_id) {
                                if let Some(link) = interns.str(target.link_name) {
                                    if let Some(t_item) = table.get(link) {
                                        if let Some(t_interns) = t_item.jir.interns() {
                                            let (origin_crate, path) =
                                                crate::lower::semantic_ops::item_origin_info(
                                                    t_item, t_interns,
                                                );
                                            if origin_crate == "core"
                                                && path.contains("any::")
                                                && path.ends_with("::type_id")
                                            {
                                                principals.insert(def);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if seen_name_tables.insert(TypeTableKey::new(&interns.types)) {
            for desc in interns.types.iter() {
                if let TypeKind::Dynamic {
                    principal: Some(key),
                    ..
                } = desc.kind
                {
                    let def = key.def;
                    if auth_core.contains(&def.crate_id) {
                        if let Some(name) = desc.name.and_then(|s| interns.str(s)) {
                            if name == "dyn core::any::Any"
                                || name.starts_with("dyn core::any::Any + ")
                            {
                                principals.insert(def);
                            }
                        }
                    }
                }
            }
        }
    }

    principals
}

pub(super) fn host_payload_cannot_forge_dyn_local(
    interns: &Interns,
    payload: &HostPayload,
) -> bool {
    match payload {
        HostPayload::Map { marker } => interns
            .str(*marker)
            .and_then(MapIntrinsic::from_marker)
            .is_some(),
        HostPayload::Marker { section, .. } => interns
            .str(*section)
            .and_then(HostIntrinsic::from_section)
            .is_some_and(|intrinsic| {
                matches!(
                    intrinsic,
                    HostIntrinsic::BoxNew
                        | HostIntrinsic::BoxRef
                        | HostIntrinsic::BoxMut
                        | HostIntrinsic::BoxVal
                        | HostIntrinsic::BoxTake
                        | HostIntrinsic::BoxDrop
                        | HostIntrinsic::BoxAlive
                        | HostIntrinsic::Callback0
                        | HostIntrinsic::Callback1
                        | HostIntrinsic::Callback2
                        | HostIntrinsic::Callback3
                        | HostIntrinsic::Callback4
                        | HostIntrinsic::CallbackMut
                        | HostIntrinsic::CallbackOnce
                        | HostIntrinsic::CallbackDisposable
                        | HostIntrinsic::CallbackScoped
                        | HostIntrinsic::CallbackScopedMut
                        | HostIntrinsic::CallbackScopedOnce
                        | HostIntrinsic::Try
                        | HostIntrinsic::Settled
                        | HostIntrinsic::Task
                        | HostIntrinsic::Spawn
                        | HostIntrinsic::FuturePromise
                        | HostIntrinsic::Init
                        | HostIntrinsic::Once
                        | HostIntrinsic::Abort
                        | HostIntrinsic::Throw
                        | HostIntrinsic::NoMemo
                        | HostIntrinsic::OpaqueToJs
                        | HostIntrinsic::OpaqueFromJs
                        | HostIntrinsic::Map(_)
                )
            }),
        HostPayload::Extern(_) | HostPayload::Block(_) => false,
    }
}

fn collect_dyn_principals_strict(
    types: &TypeTable,
    interns: &Interns,
    roots: impl IntoIterator<Item = TypeId>,
    disqualified: &mut BTreeSet<DefinitionId>,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack: Vec<TypeId> = roots.into_iter().collect();
    let mut ok = true;
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let Some(desc) = types.get(ty) else {
            ok = false;
            continue;
        };
        if let Some(inner) = desc.js.transparent {
            if inner.ty != ty {
                stack.push(inner.ty);
            }
        }
        match &desc.kind {
            TypeKind::Dynamic { principal, .. } => match principal {
                Some(key) => {
                    disqualified.insert(key.def);
                }
                None => {
                    ok = false;
                }
            },
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Slice(pointee)
            | TypeKind::Pattern(pointee) => stack.push(*pointee),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Adt { args, kind, .. } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        stack.extend(fields.iter().map(|f| f.ty));
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(cd) => {
                stack.extend(cd.upvars.iter().copied());
                stack.extend(cd.saved_locals.iter().map(|l| l.ty));
            }
            TypeKind::FnPtr { sig } => {
                if let Some(sd) = interns.sig(*sig) {
                    stack.extend(sd.inputs.iter().copied());
                    stack.push(sd.output);
                } else {
                    ok = false;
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
            | TypeKind::Foreign(_) => {}
        }
    }
    ok
}

fn direct_dyn_principal_local(types: &TypeTable, mut ty: TypeId) -> Option<DefinitionId> {
    let mut seen = BTreeSet::new();
    while seen.insert(ty) {
        let peeled = types.peeled(ty);
        let desc = types.get(peeled)?;
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Box
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
        ) {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                ty = *args.first()?;
                continue;
            }
            return None;
        }
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            TypeKind::Pattern(base) => ty = *base,
            TypeKind::Dynamic {
                principal: Some(key),
                ..
            } => return Some(key.def),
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
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic {
                principal: None, ..
            }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => {
                if let Some(tail) = types.unsized_tail(peeled) {
                    ty = tail.ty;
                    continue;
                }
                return None;
            }
        }
    }
    None
}

fn const_tree_vtables_all_live(
    tree: &ConstTree,
    interns: &Interns,
    live: &BTreeSet<JsName>,
) -> bool {
    let mut stack = vec![tree];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Dyn { data, vtable, .. } => {
                if interns.str(*vtable).is_none_or(|s| !live.contains(s)) {
                    return false;
                }
                stack.push(data);
            }
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Aggregate(fields)
            | ConstTree::Variant { fields, .. }
            | ConstTree::Slice(fields)
            | ConstTree::ConstSlot {
                elements: fields, ..
            } => stack.extend(fields.iter()),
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
    true
}

/// Closed-world per-principal drop-free `dyn Trait` solver internal to `plan/rc_cell/`.
///
/// Supplements `HeapPlan::is_noop_drop_dyn_ty`: allows clean per-principal isolation even when
/// unrelated `AllocShim`/`PanicImpl` items exist, while failing closed globally on unknown
/// missing-body `ItemKind::Fn`, opaque/principal-less droppable vtables, unresolved `TraitVPtr`
/// supertrait links, or principal-less `dyn` forging hazards.
pub(super) type DynTyUpcastEdge = ((TypeId, DefinitionId), (TypeId, DefinitionId));

pub(super) struct DynUnsizeAcc<'a> {
    pub(super) unsize_edges: &'a mut BTreeSet<(TypeId, DefinitionId, TypeId)>,
    pub(super) dyn_ty_upcast_edges: &'a mut BTreeSet<DynTyUpcastEdge>,
    pub(super) upcast_edges: &'a mut BTreeSet<(DefinitionId, DefinitionId)>,
    pub(super) opaque_unsize_principals: &'a mut BTreeSet<DefinitionId>,
}

pub(super) fn direct_dyn_ty_and_principal(
    types: &TypeTable,
    mut ty: TypeId,
) -> Option<(TypeId, DefinitionId)> {
    let mut seen = BTreeSet::new();
    while seen.insert(ty) {
        let peeled = types.peeled(ty);
        let desc = types.get(peeled)?;
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Box
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
        ) {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                ty = *args.first()?;
                continue;
            }
            return None;
        }
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            TypeKind::Pattern(base) => {
                ty = *base;
            }
            TypeKind::Dynamic {
                principal: Some(key),
                ..
            } => return Some((peeled, key.def)),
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
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic {
                principal: None, ..
            }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => {
                if let Some(tail) = types.unsized_tail(peeled) {
                    ty = tail.ty;
                    continue;
                }
                return None;
            }
        }
    }
    None
}

pub(super) fn collect_dyn_unsize_edges(
    types: &TypeTable,
    src_ty: TypeId,
    dst_ty: TypeId,
    acc: &mut DynUnsizeAcc<'_>,
    depth: u32,
) -> bool {
    if depth >= 8 || src_ty == dst_ty {
        return false;
    }
    let check_pointee = |concrete: TypeId, target: TypeId, acc: &mut DynUnsizeAcc<'_>| -> bool {
        let dst_peeled = types.peeled(target);
        let Some(TypeKind::Dynamic {
            principal: Some(key),
            ..
        }) = types.get(dst_peeled).map(|d| &d.kind)
        else {
            return false;
        };
        let def = key.def;
        let conc_peeled = types.peeled(concrete);
        if conc_peeled == dst_peeled {
            return true;
        }
        match types.get(conc_peeled).map(|d| &d.kind) {
            Some(TypeKind::Dynamic {
                principal: Some(from_key),
                ..
            }) => {
                acc.upcast_edges.insert((from_key.def, def));
                acc.dyn_ty_upcast_edges
                    .insert(((conc_peeled, from_key.def), (dst_peeled, def)));
            }
            Some(TypeKind::Dynamic {
                principal: None, ..
            })
            | None => {
                acc.opaque_unsize_principals.insert(def);
            }
            Some(_) => {
                acc.unsize_edges.insert((dst_peeled, def, concrete));
            }
        }
        true
    };

    if let (Some(src_pt), Some(dst_pt)) = (
        crate::lower::js::value::pointee_of(types, src_ty),
        crate::lower::js::value::pointee_of(types, dst_ty),
    ) {
        let mut matched = false;
        let (mut source, mut target) = (src_pt, dst_pt);
        for _ in 0..16 {
            if check_pointee(source, target, acc) {
                matched = true;
            }
            let step_pair = |a_id: TypeId, b_id: TypeId| -> Option<(TypeId, TypeId)> {
                let (a, b) = (types.get(a_id)?, types.get(b_id)?);
                match (&a.kind, &b.kind) {
                    (
                        TypeKind::Adt {
                            def: def_a,
                            kind: AdtKind::Struct { fields: fa, .. },
                            ..
                        },
                        TypeKind::Adt {
                            def: def_b,
                            kind: AdtKind::Struct { fields: fb, .. },
                            ..
                        },
                    ) if def_a == def_b => Some((fa.last()?.ty, fb.last()?.ty)),
                    (TypeKind::Tuple(ta), TypeKind::Tuple(tb)) if ta.len() == tb.len() => {
                        Some((*ta.last()?, *tb.last()?))
                    }
                    _ => None,
                }
            };
            if let Some((ns, nt)) = step_pair(source, target) {
                source = ns;
                target = nt;
                continue;
            }
            let (ps, pt) = (types.peeled(source), types.peeled(target));
            if let Some((ns, nt)) = step_pair(ps, pt) {
                source = ns;
                target = nt;
                continue;
            }
            break;
        }
        if let (Some(st), Some(dt)) = (types.unsized_tail(src_pt), types.unsized_tail(dst_pt)) {
            if check_pointee(st.ty, dt.ty, acc) {
                matched = true;
            }
        }
        return matched;
    }

    let s_peeled = types.peeled(src_ty);
    let d_peeled = types.peeled(dst_ty);
    if let (Some(s_fields), Some(d_fields)) =
        (types.struct_fields(s_peeled), types.struct_fields(d_peeled))
    {
        if !s_fields.is_empty() && s_fields.len() == d_fields.len() {
            let mut matched = false;
            for (sf, df) in s_fields.iter().zip(d_fields.iter()) {
                if sf.ty != df.ty && collect_dyn_unsize_edges(types, sf.ty, df.ty, acc, depth + 1) {
                    matched = true;
                }
            }
            if matched {
                return true;
            }
        }
    }
    if let (Some(sd), Some(dd)) = (types.get(s_peeled), types.get(d_peeled)) {
        if sd.candidate() == dd.candidate()
            && matches!(
                sd.candidate(),
                RepresentationCandidate::Box
                    | RepresentationCandidate::Rc
                    | RepresentationCandidate::Arc
            )
        {
            if let (TypeKind::Adt { args: sa, .. }, TypeKind::Adt { args: da, .. }) =
                (&sd.kind, &dd.kind)
            {
                if let (Some(&s0), Some(&d0)) = (sa.first(), da.first()) {
                    if check_pointee(s0, d0, acc) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

pub(super) fn scan_const_tree_dyn_facts(
    types: &TypeTable,
    interns: &Interns,
    root: &ConstTree,
    root_ty: Option<TypeId>,
    unsize_edges: &mut BTreeSet<(TypeId, DefinitionId, TypeId)>,
    opaque_unsize_principals: &mut BTreeSet<DefinitionId>,
    fail_closed_all: &mut bool,
) {
    let mut stack: Vec<(&ConstTree, Option<TypeId>)> = vec![(root, root_ty)];
    while let Some((node, ty_opt)) = stack.pop() {
        match node {
            ConstTree::Dyn {
                data,
                concrete,
                vtable,
            } => {
                if interns.str(*vtable).is_none() {
                    *fail_closed_all = true;
                } else if let Some((dyn_ty, def)) =
                    ty_opt.and_then(|t| direct_dyn_ty_and_principal(types, t))
                {
                    unsize_edges.insert((dyn_ty, def, *concrete));
                } else {
                    *fail_closed_all = true;
                }
                stack.push((data, Some(*concrete)));
            }
            ConstTree::Aggregate(fs) => {
                let mut pushed = false;
                if let Some(ty) = ty_opt {
                    let peeled = types.peeled(ty);
                    for check_ty in [ty, peeled] {
                        let Some(desc) = types.get(check_ty) else {
                            continue;
                        };
                        match &desc.kind {
                            TypeKind::Adt {
                                kind: AdtKind::Struct { fields, .. },
                                ..
                            } if fields.len() == fs.len() => {
                                for (f_node, f_desc) in fs.iter().zip(fields) {
                                    stack.push((f_node, Some(f_desc.ty)));
                                }
                                pushed = true;
                                break;
                            }
                            TypeKind::Tuple(elems) if elems.len() == fs.len() => {
                                for (f_node, &e_ty) in fs.iter().zip(elems) {
                                    stack.push((f_node, Some(e_ty)));
                                }
                                pushed = true;
                                break;
                            }
                            TypeKind::Array { element, .. } => {
                                for f_node in fs {
                                    stack.push((f_node, Some(*element)));
                                }
                                pushed = true;
                                break;
                            }
                            TypeKind::Closure { upvars, .. }
                            | TypeKind::CoroutineClosure { upvars, .. }
                                if upvars.len() == fs.len() =>
                            {
                                for (f_node, &u_ty) in fs.iter().zip(upvars) {
                                    stack.push((f_node, Some(u_ty)));
                                }
                                pushed = true;
                                break;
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
                            | TypeKind::Adt { .. }
                            | TypeKind::Tuple(_)
                            | TypeKind::Pattern(_)
                            | TypeKind::Opaque
                            | TypeKind::FnDef { .. }
                            | TypeKind::FnPtr { .. }
                            | TypeKind::Dynamic { .. }
                            | TypeKind::Closure { .. }
                            | TypeKind::Coroutine(_)
                            | TypeKind::CoroutineClosure { .. }
                            | TypeKind::Foreign(_) => {}
                        }
                    }
                }
                if !pushed {
                    for f_node in fs {
                        stack.push((f_node, None));
                    }
                }
            }
            ConstTree::Variant { variant, fields } => {
                let mut pushed = false;
                if let Some(ty) = ty_opt {
                    if let Some(TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    }) = types.get(types.peeled(ty)).map(|d| &d.kind)
                    {
                        if let Some(v) = variants.get(*variant) {
                            if v.fields.len() == fields.len() {
                                for (f_node, f_desc) in fields.iter().zip(&v.fields) {
                                    stack.push((f_node, Some(f_desc.ty)));
                                }
                                pushed = true;
                            }
                        }
                    }
                }
                if !pushed {
                    for f_node in fields {
                        stack.push((f_node, None));
                    }
                }
            }
            ConstTree::Slice(fs) => {
                let elem_ty =
                    ty_opt.and_then(|ty| match types.get(types.peeled(ty)).map(|d| &d.kind) {
                        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => Some(*e),
                        _ => None,
                    });
                for f_node in fs {
                    stack.push((f_node, elem_ty));
                }
            }
            ConstTree::ConstSlot { elements, .. } => {
                let elem_ty = ty_opt.and_then(|ty| {
                    let pt = crate::lower::js::value::pointee_of(types, ty)?;
                    match types.get(types.peeled(pt)).map(|d| &d.kind) {
                        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => Some(*e),
                        _ => Some(pt),
                    }
                });
                for f_node in elements {
                    stack.push((f_node, elem_ty));
                }
            }
            ConstTree::Reference(inner) => {
                let pt = ty_opt.and_then(|ty| crate::lower::js::value::pointee_of(types, ty));
                stack.push((inner, pt));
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
    let _ = opaque_unsize_principals;
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "closed-world per-principal and per-dyn_ty drop-freeness graph builder over live vtables, statics, and SSA functions"
)]
fn build_local_noop_drop_dyn_graph<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    default_allocator: bool,
    existing_bodies: &BTreeMap<JsName, NativeBody>,
    existing_ssa_bodies: &BTreeMap<JsName, VerifiedFunc<PreAbi>>,
    authenticated_any_principals: &BTreeSet<DefinitionId>,
) -> LocalNoopDropDynGraph {
    let mut graph = LocalNoopDropDynGraph::default();
    let fail_closed = || LocalNoopDropDynGraph {
        fail_closed_all: true,
        ..LocalNoopDropDynGraph::default()
    };

    for name in live {
        let Some(item) = table.get(name) else {
            return fail_closed();
        };
        match item.kind {
            ItemKind::Vtable => {
                let (Some(vt), Some(interns)) = (
                    item.jir.body().and_then(Body::as_vtable),
                    item.jir.interns(),
                ) else {
                    return fail_closed();
                };
                if vt.trait_ref.is_none() && vt.drop_in_place.is_some() {
                    return fail_closed();
                }
                let mut super_vtables = Vec::new();
                for m in &vt.methods {
                    if let VtableMethod::TraitVPtr(super_s) = m {
                        let Some(s) = interns.str(*super_s) else {
                            return fail_closed();
                        };
                        let Some(live_name) = live.get(s) else {
                            return fail_closed();
                        };
                        super_vtables.push(live_name.clone());
                    }
                }
                if let Some(def) = vt.trait_def() {
                    graph.seen_principals.insert(def);
                }
                let drop_is_none = vt.drop_in_place.is_none()
                    && interns
                        .types
                        .get(vt.concrete)
                        .is_some_and(|d| !d.layout.needs_drop());
                let peeled_concrete = interns.types.peeled(vt.concrete);
                graph
                    .vtable_trait_by_name
                    .insert(name.clone(), vt.trait_def());
                graph.vtables.push(LocalVtableEntry {
                    name: name.clone(),
                    trait_ref: vt.trait_def(),
                    concrete: vt.concrete,
                    peeled_concrete,
                    drop_is_none,
                    super_vtables,
                });
            }
            ItemKind::Static => {
                let Some(interns) = item.jir.interns() else {
                    return fail_closed();
                };
                let Some(st) = item.jir.body().and_then(Body::as_static) else {
                    return fail_closed();
                };
                if (item.linkage.is_exported() || item.linkage.is_root())
                    && !collect_dyn_principals_strict(
                        &interns.types,
                        interns,
                        [st.ty],
                        &mut graph.disqualified_principals,
                    )
                {
                    return fail_closed();
                }
                if !const_tree_vtables_all_live(&st.init, interns, live) {
                    return fail_closed();
                }
                scan_const_tree_dyn_facts(
                    &interns.types,
                    interns,
                    &st.init,
                    Some(st.ty),
                    &mut graph.unsize_edges,
                    &mut graph.opaque_unsize_principals,
                    &mut graph.fail_closed_all,
                );
                if graph.fail_closed_all {
                    return fail_closed();
                }
            }
            ItemKind::Import => {
                if let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) {
                    let tys = sig
                        .arguments
                        .iter()
                        .copied()
                        .chain(std::iter::once(sig.result));
                    if !collect_dyn_principals_strict(
                        &interns.types,
                        interns,
                        tys,
                        &mut graph.disqualified_principals,
                    ) {
                        return fail_closed();
                    }
                }
            }
            ItemKind::Fn => {
                if item.linkage.is_exported() || item.linkage.is_root() {
                    let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns())
                    else {
                        return fail_closed();
                    };
                    let tys = sig
                        .arguments
                        .iter()
                        .copied()
                        .chain(std::iter::once(sig.result));
                    if !collect_dyn_principals_strict(
                        &interns.types,
                        interns,
                        tys,
                        &mut graph.disqualified_principals,
                    ) {
                        return fail_closed();
                    }
                }
                let func_opt: Option<&Func> = existing_ssa_bodies
                    .get(name)
                    .map(VerifiedFunc::as_func)
                    .or_else(|| {
                        funcs
                            .get(name)
                            .and_then(|r| r.as_ref().ok().map(Borrow::borrow))
                    });
                let Some(func) = func_opt else {
                    let known_non_forging = existing_bodies.contains_key(name)
                        || crate::analysis::heap::is_dead_native_hook_item(cx.heap, item)
                        || crate::analysis::heap::native_vec_drop_glue_elem(cx.heap, item)
                            .is_some()
                        || matches!(
                            item.synthesized,
                            Some(SynthesizedItem::AllocShim {
                                body: AllocShimBody::Empty | AllocShimBody::Runtime { .. },
                                ..
                            })
                        )
                        || (item.jir.semantic() == Some(BodySemantic::PanicImpl)
                            && item.refs.is_empty())
                        || matches!(
                            item.jir.semantic(),
                            Some(BodySemantic::Standard(op)) if op.is_native_rc_or_weak()
                        );
                    if !known_non_forging {
                        return fail_closed();
                    }
                    continue;
                };
                let Some(interns) = item.jir.interns() else {
                    return fail_closed();
                };
                let types = &interns.types;
                let live_blocks = super::audit::live_blocks_with_const_switches(
                    func,
                    table,
                    interns,
                    super::audit::func_returns_never(func, types),
                    false,
                );
                for (bi, block) in func.blocks.iter().enumerate() {
                    if !live_blocks[bi] {
                        continue;
                    }
                    for op in block.all_ops() {
                        match &op.kind {
                            OpKind::Host { payload, args } => {
                                if !host_payload_cannot_forge_dyn_local(interns, payload) {
                                    let tys = args
                                        .iter()
                                        .filter_map(|v| func.ty(*v))
                                        .chain(op.result.and_then(|r| func.ty(r)));
                                    if !collect_dyn_principals_strict(
                                        types,
                                        interns,
                                        tys,
                                        &mut graph.disqualified_principals,
                                    ) {
                                        return fail_closed();
                                    }
                                }
                            }
                            OpKind::Call {
                                callee,
                                args,
                                semantic,
                                ..
                            } => {
                                if let mires_object::jir::semantic::CallSemantic::Host(payload) =
                                    semantic
                                {
                                    if !host_payload_cannot_forge_dyn_local(interns, payload) {
                                        let tys = args
                                            .iter()
                                            .filter_map(|v| func.ty(*v))
                                            .chain(op.result.and_then(|r| func.ty(r)));
                                        if !collect_dyn_principals_strict(
                                            types,
                                            interns,
                                            tys,
                                            &mut graph.disqualified_principals,
                                        ) {
                                            return fail_closed();
                                        }
                                    }
                                    continue;
                                }
                                let non_forging_runtime =
                                    match callee {
                                        RCallee::Runtime { sysroot: true, .. } => true,
                                        RCallee::Foreign { symbol, .. } => default_allocator
                                            && interns.str(*symbol).is_some_and(|s| {
                                                crate::analysis::ptr_world::is_raw_alloc_shim_name(
                                                    s,
                                                ) || s.contains("__rust_no_alloc_shim_is_unstable")
                                                    || s.contains("__rust_alloc_error_handler")
                                                    || table.get(s).is_some_and(|it| {
                                                        it.kind == ItemKind::Fn && live.contains(s)
                                                    })
                                            }),
                                        RCallee::Direct { .. }
                                        | RCallee::Indirect { .. }
                                        | RCallee::Virtual { .. }
                                        | RCallee::Runtime { sysroot: false, .. }
                                        | RCallee::Nop => false,
                                    };
                                if !non_forging_runtime
                                    && matches!(
                                        callee,
                                        RCallee::Foreign { .. } | RCallee::Runtime { .. }
                                    )
                                {
                                    let tys = args
                                        .iter()
                                        .filter_map(|v| func.ty(*v))
                                        .chain(op.result.and_then(|r| func.ty(r)));
                                    if !collect_dyn_principals_strict(
                                        types,
                                        interns,
                                        tys,
                                        &mut graph.disqualified_principals,
                                    ) {
                                        return fail_closed();
                                    }
                                }
                            }
                            OpKind::Cast { kind, v, from, to } => match kind {
                                CastKind::PointerCoercion => {
                                    let mut acc = DynUnsizeAcc {
                                        unsize_edges: &mut graph.unsize_edges,
                                        dyn_ty_upcast_edges: &mut graph.dyn_ty_upcast_edges,
                                        upcast_edges: &mut graph.upcast_edges,
                                        opaque_unsize_principals: &mut graph
                                            .opaque_unsize_principals,
                                    };
                                    if !collect_dyn_unsize_edges(types, *from, *to, &mut acc, 0)
                                        && !collect_dyn_principals_strict(
                                            types,
                                            interns,
                                            [*to],
                                            &mut graph.opaque_unsize_principals,
                                        )
                                    {
                                        return fail_closed();
                                    }
                                }
                                CastKind::Transmute => {
                                    let fp = direct_dyn_principal_local(types, *from);
                                    let tp = direct_dyn_principal_local(types, *to);
                                    let harmless = super::audit::is_harmless_dyn_cast(
                                        item,
                                        func,
                                        interns,
                                        cx.heap.std_crate_ids(),
                                        Some(*v),
                                        op.result,
                                        kind,
                                        *from,
                                        *to,
                                    );
                                    if !harmless
                                        && (tp.is_none() || fp != tp)
                                        && !collect_dyn_principals_strict(
                                            types,
                                            interns,
                                            [*from, *to],
                                            &mut graph.disqualified_principals,
                                        )
                                    {
                                        return fail_closed();
                                    }
                                }
                                CastKind::PointerWithExposedProvenance => {
                                    let fp = direct_dyn_principal_local(types, *from);
                                    let tp = direct_dyn_principal_local(types, *to);
                                    if (tp.is_none() || fp != tp)
                                        && !collect_dyn_principals_strict(
                                            types,
                                            interns,
                                            [*from, *to],
                                            &mut graph.disqualified_principals,
                                        )
                                    {
                                        return fail_closed();
                                    }
                                }
                                CastKind::PtrToPtr => {
                                    let fp = direct_dyn_principal_local(types, *from);
                                    let tp = direct_dyn_principal_local(types, *to);
                                    let is_auth_any_downcast = fp
                                        .is_some_and(|d| authenticated_any_principals.contains(&d))
                                        && tp.is_none();
                                    let harmless = super::audit::is_harmless_dyn_cast(
                                        item,
                                        func,
                                        interns,
                                        cx.heap.std_crate_ids(),
                                        Some(*v),
                                        op.result,
                                        kind,
                                        *from,
                                        *to,
                                    );
                                    if !is_auth_any_downcast
                                        && !harmless
                                        && (tp.is_none() || fp != tp)
                                        && !collect_dyn_principals_strict(
                                            types,
                                            interns,
                                            [*to],
                                            &mut graph.disqualified_principals,
                                        )
                                    {
                                        return fail_closed();
                                    }
                                }
                                CastKind::DynUpcast { .. } => {
                                    match (
                                        direct_dyn_ty_and_principal(types, *from),
                                        direct_dyn_ty_and_principal(types, *to),
                                    ) {
                                        (Some((ft, fd)), Some((tt, td))) => {
                                            if fd != td {
                                                graph.upcast_edges.insert((fd, td));
                                            }
                                            if ft != tt || fd != td {
                                                graph
                                                    .dyn_ty_upcast_edges
                                                    .insert(((ft, fd), (tt, td)));
                                            }
                                        }
                                        _ => {
                                            if !collect_dyn_principals_strict(
                                                types,
                                                interns,
                                                [*from, *to],
                                                &mut graph.disqualified_principals,
                                            ) {
                                                return fail_closed();
                                            }
                                        }
                                    }
                                }
                                CastKind::Subtype
                                | CastKind::IntToInt
                                | CastKind::FloatToInt
                                | CastKind::FloatToFloat
                                | CastKind::IntToFloat
                                | CastKind::PointerExposeProvenance
                                | CastKind::FnPtrToPtr => {}
                            },
                            OpKind::Intrinsic {
                                name: iname,
                                types: ity,
                                args,
                                ..
                            } => {
                                if matches!(
                                    interns.str(*iname),
                                    Some("transmute" | "transmute_unchecked")
                                ) {
                                    let harmless = args.len() == 1
                                        && (ity.is_empty() || ity.len() == 2)
                                        && func
                                            .ty(args[0])
                                            .zip(op.result.and_then(|r| func.ty(r)))
                                            .is_some_and(|(s, d)| {
                                                super::audit::is_harmless_dyn_cast(
                                                    item,
                                                    func,
                                                    interns,
                                                    cx.heap.std_crate_ids(),
                                                    Some(args[0]),
                                                    op.result,
                                                    &CastKind::Transmute,
                                                    s,
                                                    d,
                                                ) && (ity.len() != 2
                                                    || super::audit::is_harmless_dyn_cast(
                                                        item,
                                                        func,
                                                        interns,
                                                        cx.heap.std_crate_ids(),
                                                        Some(args[0]),
                                                        op.result,
                                                        &CastKind::Transmute,
                                                        ity[0],
                                                        ity[1],
                                                    ))
                                            });
                                    if !harmless {
                                        let tys = args
                                            .iter()
                                            .filter_map(|v| func.ty(*v))
                                            .chain(op.result.and_then(|r| func.ty(r)))
                                            .chain(ity.iter().copied());
                                        if !collect_dyn_principals_strict(
                                            types,
                                            interns,
                                            tys,
                                            &mut graph.disqualified_principals,
                                        ) {
                                            return fail_closed();
                                        }
                                    }
                                } else if interns.str(*iname) == Some("aggregate_raw_ptr") {
                                    let tys = args
                                        .iter()
                                        .filter_map(|v| func.ty(*v))
                                        .chain(op.result.and_then(|r| func.ty(r)))
                                        .chain(ity.iter().copied());
                                    if !collect_dyn_principals_strict(
                                        types,
                                        interns,
                                        tys,
                                        &mut graph.disqualified_principals,
                                    ) {
                                        return fail_closed();
                                    }
                                }
                            }
                            OpKind::Const(tree) => {
                                if !const_tree_vtables_all_live(tree, interns, live) {
                                    return fail_closed();
                                }
                                scan_const_tree_dyn_facts(
                                    types,
                                    interns,
                                    tree,
                                    op.result.and_then(|r| func.ty(r)),
                                    &mut graph.unsize_edges,
                                    &mut graph.opaque_unsize_principals,
                                    &mut graph.fail_closed_all,
                                );
                                if graph.fail_closed_all {
                                    return fail_closed();
                                }
                            }
                            OpKind::NativeRc(rc) => {
                                if matches!(
                                    rc.action,
                                    mires_jir_ssa::repr::NativeRcAction::FromRaw { .. }
                                        | mires_jir_ssa::repr::NativeRcAction::WeakFromRaw { .. }
                                ) {
                                    let mut tys = Vec::new();
                                    rc.for_each_type(|ty| tys.push(ty));
                                    if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                                        tys.push(res_ty);
                                    }
                                    if !collect_dyn_principals_strict(
                                        types,
                                        interns,
                                        tys,
                                        &mut graph.disqualified_principals,
                                    ) {
                                        return fail_closed();
                                    }
                                }
                            }
                            OpKind::NativeVec(nv) => {
                                if matches!(
                                    nv.action,
                                    mires_jir_ssa::repr::NativeVecAction::FromRawParts { .. }
                                ) {
                                    let mut tys = Vec::new();
                                    nv.for_each_type(|ty| tys.push(ty));
                                    if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                                        tys.push(res_ty);
                                    }
                                    if !collect_dyn_principals_strict(
                                        types,
                                        interns,
                                        tys,
                                        &mut graph.disqualified_principals,
                                    ) {
                                        return fail_closed();
                                    }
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
                            | OpKind::Drop { .. }
                            | OpKind::Assert { .. }
                            | OpKind::SpillRead(_)
                            | OpKind::SpillWrite { .. }
                            | OpKind::NativeMap(_)
                            | OpKind::SoaVec(_)
                            | OpKind::VtableEq { .. } => {}
                        }
                    }
                }
            }
            ItemKind::Alloc | ItemKind::Const => {}
        }
    }

    graph
}

fn is_rc_count_observing_std_op(op: StandardOperation) -> bool {
    crate::analysis::heap::native_rc::std_op_observes_rc_count(op)
        || crate::analysis::heap::native_rc::std_op_needs_rc_raw_map(op)
        || op == StandardOperation::NativeRcIntoRaw
}

fn is_non_count_rc_hook_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::NativeRcNew
            | StandardOperation::NativeRcClone
            | StandardOperation::NativeRcDeref
            | StandardOperation::NativeRcDrop
            | StandardOperation::NativeRcFromVec
            | StandardOperation::NativeRcFromSliceCopy
            | StandardOperation::NativeRcFromStr
            | StandardOperation::NativeRcFromString
            | StandardOperation::NativeRcAsPtr
            | StandardOperation::NativeRcDowncastUnchecked
            | StandardOperation::RcNew
            | StandardOperation::RcClone
            | StandardOperation::RcDeref
            | StandardOperation::RcDrop
            | StandardOperation::RcFromVec
            | StandardOperation::RcFromSliceCopy
            | StandardOperation::RcFromBox
            | StandardOperation::RcFromStr
            | StandardOperation::RcFromString
            | StandardOperation::RcPtrEq
            | StandardOperation::RcSameAlloc
            | StandardOperation::RcAllocSlice
            | StandardOperation::ArcAllocSlice
    )
}

fn collect_exported_rc_or_inner_mentioned(
    types: &TypeTable,
    root_ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
    out_handles: &mut BTreeSet<TypeId>,
    out_inners: &mut BTreeSet<TypeId>,
) {
    let mut seen: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !seen.insert(ty) {
            continue;
        }
        let Some(desc) = types.get(ty) else {
            continue;
        };
        if matches!(
            desc.boundary_kind(),
            BoundaryKind::HostBox | BoundaryKind::Opaque
        ) {
            continue;
        }
        if crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
            types,
            ty,
            std_crate_ids,
        )
        .is_some()
        {
            out_handles.insert(ty);
        }
        let peeled = types.peeled(ty);
        if crate::analysis::heap::native_rc::is_rc_or_arc_inner_ty(types, peeled, std_crate_ids) {
            out_inners.insert(peeled);
        }
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
        }
        match &desc.kind {
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Slice(pointee)
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Pattern(pointee) => stack.push(*pointee),
            TypeKind::Tuple(elems)
            | TypeKind::Closure { upvars: elems, .. }
            | TypeKind::CoroutineClosure { upvars: elems, .. } => {
                stack.extend(elems.iter().copied());
            }
            TypeKind::Adt { args, kind, .. } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        for f in fields {
                            stack.push(f.ty);
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            for f in &v.fields {
                                stack.push(f.ty);
                            }
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|l| l.ty));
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
}

fn unwrap_maybe_uninit_discover(types: &TypeTable, mut ty: TypeId) -> TypeId {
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
            if let Some(first) = non_zst.next() {
                if non_zst.next().is_none() && first.ty != ty {
                    ty = first.ty;
                    continue;
                }
            }
        }
        let peeled = types.peeled(ty);
        if peeled == ty {
            break;
        }
        ty = peeled;
    }
    ty
}

fn unwrap_seq_and_maybe_uninit_discover(types: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..4 {
        let unwrapped = unwrap_maybe_uninit_discover(types, ty);
        match types.get(unwrapped).map(|d| &d.kind) {
            Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => ty = *e,
            _ => return unwrapped,
        }
    }
    unwrap_maybe_uninit_discover(types, ty)
}

fn is_same_pointee_discover(types: &TypeTable, fpt: TypeId, tpt: TypeId) -> bool {
    let ea = unwrap_seq_and_maybe_uninit_discover(types, fpt);
    let eb = unwrap_seq_and_maybe_uninit_discover(types, tpt);
    types.peeled(ea) == types.peeled(eb)
}

fn is_identity_or_maybe_uninit_transmute_discover(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> bool {
    let uf = unwrap_maybe_uninit_discover(types, from);
    let ut = unwrap_maybe_uninit_discover(types, to);
    let elem_eq = |a: TypeId, b: TypeId| -> bool {
        let ua = unwrap_maybe_uninit_discover(types, a);
        let ub = unwrap_maybe_uninit_discover(types, b);
        if ua == ub
            && !matches!(
                types.get(ua).map(|d| &d.kind),
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            )
        {
            return true;
        }
        match (
            types.get(types.peeled(ua)).map(|d| &d.kind),
            types.get(types.peeled(ub)).map(|d| &d.kind),
        ) {
            (
                Some(
                    TypeKind::Reference { pointee: pa, .. }
                    | TypeKind::RawPointer { pointee: pa, .. },
                ),
                Some(
                    TypeKind::Reference { pointee: pb, .. }
                    | TypeKind::RawPointer { pointee: pb, .. },
                ),
            ) => is_same_pointee_discover(types, *pa, *pb),
            _ => false,
        }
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

fn is_alloc_backing_discover(item: &LinkItem, interns: &Interns) -> bool {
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
    let (_, path) = crate::lower::semantic_ops::item_origin_info(item, interns);
    if path.contains("zeroed") {
        return false;
    }
    path.starts_with("alloc::raw_vec::")
        || path.starts_with("alloc::alloc::")
        || path.starts_with("std::raw_vec::")
        || path.starts_with("std::alloc::")
        || path.contains(" as alloc::alloc::ManagedAlloc")
        || path.contains(" as std::alloc::ManagedAlloc")
}

fn classify_rc_count_call_target(
    func: &Func,
    types: &TypeTable,
    op_result: Option<ValueId>,
    std_op: StandardOperation,
    args: &[ValueId],
) -> Option<crate::analysis::heap::NativeRcHookTarget> {
    if std_op.is_native_rc_or_weak() {
        return crate::analysis::heap::native_rc::classify_native_rc_call_target(
            func, types, op_result, std_op, args,
        );
    }
    let arg0_ty = args.first().and_then(|&v| func.ty(v))?;
    if matches!(
        std_op,
        StandardOperation::RcStrongCount
            | StandardOperation::RcGetMut
            | StandardOperation::RcMakeMut
    ) {
        Some(crate::analysis::heap::NativeRcHookTarget::Handle(
            deref_unpeeled(types, arg0_ty),
        ))
    } else if std_op == StandardOperation::RcTryUnwrap {
        Some(crate::analysis::heap::NativeRcHookTarget::Handle(arg0_ty))
    } else {
        None
    }
}

fn classify_rc_count_item_target(
    item: Option<&LinkItem>,
) -> Option<(StandardOperation, crate::analysis::heap::NativeRcHookTarget)> {
    let item = item?;
    if let Some(res) = crate::analysis::heap::native_rc::classify_native_rc_hook_item(Some(item)) {
        return Some(res);
    }
    let Some(BodySemantic::Standard(op)) = item.jir.semantic() else {
        return None;
    };
    if !is_rc_count_observing_std_op(op) {
        return None;
    }
    let sig = item.jir.fn_signature()?;
    let interns = item.jir.interns()?;
    let arg0_ty = sig.arguments.first().copied()?;
    let target = if matches!(
        op,
        StandardOperation::RcStrongCount
            | StandardOperation::RcGetMut
            | StandardOperation::RcMakeMut
    ) {
        crate::analysis::heap::NativeRcHookTarget::Handle(deref_unpeeled(&interns.types, arg0_ty))
    } else if op == StandardOperation::RcTryUnwrap {
        crate::analysis::heap::NativeRcHookTarget::Handle(arg0_ty)
    } else {
        return None;
    };
    Some((op, target))
}

fn collect_rc_or_inner_mentioned(
    types: &TypeTable,
    root_ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
    out_handles: &mut BTreeSet<TypeId>,
    out_inners: &mut BTreeSet<TypeId>,
) {
    let mut seen: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !seen.insert(ty) {
            continue;
        }
        if crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
            types,
            ty,
            std_crate_ids,
        )
        .is_some()
        {
            out_handles.insert(ty);
        }
        let peeled = types.peeled(ty);
        if crate::analysis::heap::native_rc::is_rc_or_arc_inner_ty(types, peeled, std_crate_ids) {
            out_inners.insert(peeled);
        }
        let Some(desc) = types.get(ty) else {
            continue;
        };
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
        }
        match &desc.kind {
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Slice(pointee)
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Pattern(pointee) => stack.push(*pointee),
            TypeKind::Tuple(elems) | TypeKind::Closure { upvars: elems, .. } => {
                stack.extend(elems.iter().copied());
            }
            TypeKind::Adt { args, kind, .. } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        for f in fields {
                            stack.push(f.ty);
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            for f in &v.fields {
                                stack.push(f.ty);
                            }
                        }
                    }
                    AdtKind::Opaque => {}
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
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => {}
        }
    }
}

fn step_proj_ty_discover(types: &TypeTable, cur: TypeId, proj: &Proj) -> Option<TypeId> {
    let peeled = types.peeled(cur);
    let desc = types.get(peeled)?;
    match proj {
        Proj::Deref => {
            if let TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } =
                desc.kind
            {
                Some(pointee)
            } else {
                None
            }
        }
        Proj::Field { ty, .. } => Some(*ty),
        Proj::Index(_) | Proj::ConstantIndex { .. } => {
            if let TypeKind::Array { element, .. } | TypeKind::Slice(element) = desc.kind {
                Some(element)
            } else {
                None
            }
        }
        Proj::Subslice { .. } | Proj::Downcast { .. } => Some(cur),
    }
}

/// Recognizes a pure ephemeral `Rc::ptr_eq` / `Arc::ptr_eq` wrapper on unsized `T` (such as
/// `<T as RcPtrEqGlobal>::rc_ptr_eq_global` under both `panic = "abort"` and `panic = "unwind"`,
/// including multi-block `Invoke` + cleanup blocks): takes two `&Rc<T, Global>` / `&Arc<T, Global>`
/// args, returns `bool`, and ONLY downgrades those args into local `Weak<T, Global>`s solely for
/// `NativeWeakPtrEq` before dropping them without escaping or calling `upgrade`/`strong_count`/
/// `weak_count`.
fn is_pure_ephemeral_dyn_rc_ptr_eq_fn(
    func: &Func,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    let types = &interns.types;
    if func.sig.arguments.len() != 2
        || types
            .get(types.peeled(func.sig.result))
            .is_none_or(|d| d.kind != TypeKind::Bool)
    {
        return false;
    }
    let Some(rc_ty) = (match (
        types
            .get(types.peeled(func.sig.arguments[0]))
            .map(|d| &d.kind),
        types
            .get(types.peeled(func.sig.arguments[1]))
            .map(|d| &d.kind),
    ) {
        (
            Some(TypeKind::Reference {
                pointee: p0,
                mutable: false,
            }),
            Some(TypeKind::Reference {
                pointee: p1,
                mutable: false,
            }),
        ) if p0 == p1 => Some(*p0),
        _ => None,
    }) else {
        return false;
    };
    let Some(rc_parts) = crate::analysis::heap::native_rc::global_rc_or_arc_parts(types, rc_ty)
    else {
        return false;
    };
    let is_matching_weak = |ty: TypeId| -> bool {
        crate::analysis::heap::native_rc::global_weak_parts(types, ty).is_some_and(|w| {
            (std_crate_ids.is_empty() || std_crate_ids.contains(&w.crate_id))
                && (w.pointee_ty == rc_parts.pointee_ty
                    || types.peeled(w.pointee_ty) == types.peeled(rc_parts.pointee_ty))
        })
    };
    let is_matching_weak_ref = |ty: TypeId| -> bool {
        matches!(
            types.get(types.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, .. }) if is_matching_weak(*pointee)
        )
    };
    let is_matching_rc_ref = |ty: TypeId| -> bool {
        matches!(
            types.get(types.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Reference {
                pointee,
                mutable: false,
            }) if *pointee == rc_ty
        )
    };

    let mut saw_ptr_eq = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Const(ConstTree::Unit)
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    ..
                }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::BorrowView { path, .. } if path.is_empty() => {}
                OpKind::Drop { root, path, .. } if path.is_empty() => {
                    let rty = match root {
                        Root::Value(v) => func.ty(*v),
                        Root::Cell(c) => func.cells.get(*c).map(|cell| cell.ty),
                    };
                    if !rty.is_some_and(is_matching_weak) {
                        return false;
                    }
                }
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                    args,
                    ..
                } if args.len() == 1
                    && func.ty(args[0]).is_some_and(is_matching_rc_ref)
                    && op
                        .result
                        .and_then(|r| func.ty(r))
                        .is_some_and(is_matching_weak) => {}
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                    args,
                    ..
                } if args.len() == 2
                    && func.ty(args[0]).is_some_and(is_matching_weak_ref)
                    && func.ty(args[1]).is_some_and(is_matching_weak_ref) =>
                {
                    saw_ptr_eq = true;
                }
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
                    args,
                    ..
                } if args.len() == 1 && func.ty(args[0]).is_some_and(is_matching_weak_ref) => {}
                OpKind::Call { .. }
                | OpKind::Drop { .. }
                | OpKind::Const(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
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
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => return false,
            }
        }
    }
    saw_ptr_eq
}

fn is_non_count_rc_drop_glue(item: &LinkItem) -> bool {
    let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() else {
        return false;
    };
    let Some(interns) = item.jir.interns() else {
        return false;
    };
    crate::analysis::heap::native_rc::global_rc_or_arc_parts(&interns.types, ty).is_some()
}

/// Closed-world set of `Weak<T, Global>` pointees for which at least one `Weak` value can be
/// constructed anywhere in the scanned item graph.
///
/// Defaults to fail-closed (`all: true`). When `all == false` and a handle's pointee is absent,
/// no runtime `Weak<T, Global>` can ever exist, so dead `Weak::drop` (`NativeWeakDrop`) paths are
/// unreachable at runtime and `Rc::weak_count` (`NativeRcWeakCount`) is guaranteed to return `0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct ConstructedWeaks {
    all: bool,
    pointees: BTreeSet<TypeId>,
}

impl Default for ConstructedWeaks {
    fn default() -> Self {
        Self {
            all: true,
            pointees: BTreeSet::new(),
        }
    }
}

impl ConstructedWeaks {
    /// Returns `true` if a `Weak` sharing an allocation with `handle_ty` (`Rc<T>`, `Arc<T>`, or
    /// `Weak<T>`) could be constructed anywhere in the closed world (or if analysis failed closed).
    pub(super) fn is_weak_constructed(
        &self,
        types: &TypeTable,
        handle_ty: TypeId,
        std_crate_ids: &BTreeSet<u64>,
    ) -> bool {
        if self.all {
            return true;
        }
        let Some((pt, _)) = crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
            types,
            handle_ty,
            std_crate_ids,
        ) else {
            return true;
        };
        self.pointees.contains(&pt) || self.pointees.contains(&types.peeled(pt))
    }
}

fn is_weak_constructing_std_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::NativeWeakNew
            | StandardOperation::NativeRcDowngrade
            | StandardOperation::NativeWeakFromRaw
            | StandardOperation::NativeRcNewCyclicAlloc
            | StandardOperation::NativeRcIntoRaw
            | StandardOperation::NativeRcFromRaw
            | StandardOperation::NativeWeakIntoRaw
    )
}

fn collect_weak_pointees_mentioned(
    types: &TypeTable,
    root_ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
    out_pointees: &mut BTreeSet<TypeId>,
) {
    let mut seen: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !seen.insert(ty) {
            continue;
        }
        if let Some(w) = crate::analysis::heap::native_rc::global_weak_parts(types, ty) {
            if std_crate_ids.is_empty() || std_crate_ids.contains(&w.crate_id) {
                out_pointees.insert(w.pointee_ty);
                out_pointees.insert(types.peeled(w.pointee_ty));
            }
        }
        let Some(desc) = types.get(ty) else {
            continue;
        };
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
        }
        match &desc.kind {
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Slice(pointee)
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Pattern(pointee) => stack.push(*pointee),
            TypeKind::Tuple(elems) | TypeKind::Closure { upvars: elems, .. } => {
                stack.extend(elems.iter().copied());
            }
            TypeKind::Adt { args, kind, .. } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        for f in fields {
                            stack.push(f.ty);
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            for f in &v.fields {
                                stack.push(f.ty);
                            }
                        }
                    }
                    AdtKind::Opaque => {}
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
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => {}
        }
    }
}

/// Branch- and `Goto`-chain-aware ephemeral `NativeRcDowngrade -> NativeWeakPtrEq ->
/// NativeWeakDrop / Drop` verifier for `rc_cell` analysis.
///
/// Mirrors `lower::js::call::native_rc::find_ephemeral_ptr_eq_weak_ops_for_lowering` (allowing
/// entry-block `CellAlloc` with ephemeral ops in branch blocks or linear single-predecessor `Goto`
/// chains, while failing closed on reused/escaping cells) and additionally records both-sides-
/// ephemeral `NativeWeakPtrEq` op locations in `elided_ops`.
#[expect(
    clippy::too_many_lines,
    reason = "fail-closed whole-function verifier for ephemeral NativeRcDowngrade + NativeWeakPtrEq + Drop chains"
)]
fn find_ephemeral_ptr_eq_weak_ops_wide(
    func: &Func,
    table: &TypeTable,
) -> crate::analysis::heap::native_rc::EphemeralPtrEqWeakOps {
    let has_weak_ptr_eq = func.blocks.iter().any(|block| {
        block.plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                    ..
                }
            )
        })
    });
    if !has_weak_ptr_eq {
        return crate::analysis::heap::native_rc::EphemeralPtrEqWeakOps::default();
    }

    let n_blocks = func.blocks.len();
    let mut pred_count = vec![0u32; n_blocks];
    let mut goto_succ: Vec<Option<usize>> = vec![None; n_blocks];
    for (bi, block) in func.blocks.iter().enumerate() {
        for (target, _) in block.term.edges() {
            if let Some(c) = pred_count.get_mut(target.0 as usize) {
                *c = c.saturating_add(1);
            }
        }
        if let RTerm::Goto(target) = &block.term {
            let succ = target.block.0 as usize;
            if succ != bi
                && target.args.is_empty()
                && func
                    .blocks
                    .get(target.block)
                    .is_some_and(|b| b.params.is_empty())
            {
                goto_succ[bi] = Some(succ);
            }
        }
    }

    let mut chain_id_of = vec![usize::MAX; n_blocks];
    let mut chains: Vec<Vec<usize>> = Vec::new();
    for start in 0..n_blocks {
        if chain_id_of[start] != usize::MAX {
            continue;
        }
        let is_continuation =
            pred_count[start] == 1 && (0..n_blocks).any(|p| goto_succ[p] == Some(start));
        if is_continuation {
            continue;
        }
        let cid = chains.len();
        let mut chain = Vec::new();
        let mut cur = start;
        while chain_id_of[cur] == usize::MAX {
            chain_id_of[cur] = cid;
            chain.push(cur);
            match goto_succ[cur] {
                Some(next) if pred_count[next] == 1 => cur = next,
                Some(_) | None => break,
            }
        }
        chains.push(chain);
    }
    for (bi, cid_slot) in chain_id_of.iter_mut().enumerate() {
        if *cid_slot == usize::MAX {
            let cid = chains.len();
            *cid_slot = cid;
            chains.push(vec![bi]);
        }
    }

    const MULTI_CHAIN: usize = usize::MAX - 1;
    const UNSEEN_CHAIN: usize = usize::MAX;
    let mut val_use_chain = vec![UNSEEN_CHAIN; func.values.len()];
    let mut val_in_term = vec![false; func.values.len()];
    let mut cell_use_chain = vec![UNSEEN_CHAIN; func.cells.len()];
    let mut cell_in_term = vec![false; func.cells.len()];
    let mut cell_has_raw_view = vec![false; func.cells.len()];
    let mut cell_store_count = vec![0u32; func.cells.len()];
    let mut cell_first_non_alloc_is_store = vec![true; func.cells.len()];

    let mark_chain = |slot: &mut usize, cid: usize| {
        if *slot == UNSEEN_CHAIN {
            *slot = cid;
        } else if *slot != cid {
            *slot = MULTI_CHAIN;
        }
    };

    for (cid, chain) in chains.iter().enumerate() {
        let mut seen_cell_in_chain: BTreeSet<CellId> = BTreeSet::new();
        for &bi in chain {
            let block = &func.blocks[RBlockId(bi as u32)];
            for op in &block.plain_ops {
                op.kind.for_each_use(|u| {
                    if let Some(slot) = val_use_chain.get_mut(u.0 as usize) {
                        mark_chain(slot, cid);
                    }
                });
                let cell_access = match &op.kind {
                    OpKind::CellStore { cell, .. } => Some((*cell, true, false)),
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        ..
                    } => Some((*c, false, false)),
                    OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => Some((*c, false, true)),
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
                    | OpKind::BorrowView {
                        root: Root::Value(_),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(_),
                        ..
                    }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop {
                        root: Root::Value(_),
                        ..
                    }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => None,
                };
                if let Some((c, is_store, is_raw)) = cell_access {
                    let cidx = c.0 as usize;
                    if let Some(slot) = cell_use_chain.get_mut(cidx) {
                        mark_chain(slot, cid);
                    }
                    if is_raw {
                        if let Some(flag) = cell_has_raw_view.get_mut(cidx) {
                            *flag = true;
                        }
                    }
                    if is_store {
                        if let Some(cnt) = cell_store_count.get_mut(cidx) {
                            *cnt = cnt.saturating_add(1);
                        }
                    }
                    if seen_cell_in_chain.insert(c) && !is_store {
                        if let Some(flag) = cell_first_non_alloc_is_store.get_mut(cidx) {
                            *flag = false;
                        }
                    }
                }
            }
            block.term.for_each_use(|u| {
                if let Some(slot) = val_use_chain.get_mut(u.0 as usize) {
                    mark_chain(slot, cid);
                }
                if let Some(flag) = val_in_term.get_mut(u.0 as usize) {
                    *flag = true;
                }
            });
            if let RTerm::Invoke { op, .. } = &block.term {
                match &op.kind {
                    OpKind::CellLoad(c)
                    | OpKind::CellStore { cell: c, .. }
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
                    } => {
                        if let Some(flag) = cell_in_term.get_mut(c.0 as usize) {
                            *flag = true;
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
                    | OpKind::BorrowView {
                        root: Root::Value(_),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(_),
                        ..
                    }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop {
                        root: Root::Value(_),
                        ..
                    }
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

    let val_local_to_chain = |v: ValueId, cid: usize| -> bool {
        let idx = v.0 as usize;
        !val_in_term.get(idx).copied().unwrap_or(true)
            && matches!(
                val_use_chain.get(idx).copied(),
                Some(c) if c == cid || c == UNSEEN_CHAIN
            )
    };
    let cell_eligible_in_chain = |c: CellId, cid: usize, chain_stores: u32| -> bool {
        let idx = c.0 as usize;
        !cell_in_term.get(idx).copied().unwrap_or(true)
            && !cell_has_raw_view.get(idx).copied().unwrap_or(true)
            && chain_stores == 1
            && (cell_use_chain.get(idx).copied() == Some(cid)
                || cell_first_non_alloc_is_store
                    .get(idx)
                    .copied()
                    .unwrap_or(false))
    };

    struct EphemeralCand {
        downgrade_val: ValueId,
        start_pos: usize,
        last_pos: usize,
        weak_vals: BTreeSet<ValueId>,
        weak_cells: BTreeSet<CellId>,
        weak_refs: BTreeSet<ValueId>,
        drop_args: Vec<ValueId>,
        drop_positions: Vec<(usize, usize)>,
        op_loc: (usize, usize),
    }

    let mut all_cands: Vec<EphemeralCand> = Vec::new();
    let mut ptr_eq_sites: Vec<(usize, usize, ValueId, ValueId)> = Vec::new();

    for (cid, chain) in chains.iter().enumerate() {
        let mut flat_ops: Vec<(usize, usize, &mires_jir_ssa::repr::Op)> = Vec::new();
        let mut has_ptr_eq_here = false;
        let mut chain_cell_stores: BTreeMap<CellId, u32> = BTreeMap::new();
        for &bi in chain {
            for (oi, op) in func.blocks[RBlockId(bi as u32)]
                .plain_ops
                .iter()
                .enumerate()
            {
                if let OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                    args,
                    ..
                } = &op.kind
                {
                    has_ptr_eq_here = true;
                    if args.len() == 2 {
                        ptr_eq_sites.push((bi, oi, args[0], args[1]));
                    }
                }
                if let OpKind::CellStore { cell, .. } = op.kind {
                    *chain_cell_stores.entry(cell).or_default() += 1;
                }
                flat_ops.push((bi, oi, op));
            }
        }
        if !has_ptr_eq_here {
            continue;
        }

        let mut cands: Vec<EphemeralCand> = Vec::new();
        for (start_pos, &(start_bi, start_oi, op)) in flat_ops.iter().enumerate() {
            let OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            let (Some(w), true) = (op.result, args.len() == 1) else {
                continue;
            };
            if !func
                .ty(w)
                .is_some_and(|t| crate::analysis::heap::is_global_weak_ty(table, t))
                || !val_local_to_chain(w, cid)
            {
                continue;
            }

            let mut weak_vals = BTreeSet::from([w]);
            let mut weak_cells = BTreeSet::new();
            let mut weak_refs = BTreeSet::new();
            let mut drop_args = Vec::new();
            let mut drop_positions = Vec::new();
            let mut saw_ptr_eq = false;
            let mut saw_drop = false;
            let mut last_pos = start_pos;
            let mut valid = true;

            let mut changed = true;
            while changed && valid {
                changed = false;
                for (pos, &(ubi, uoi, uop)) in flat_ops.iter().enumerate() {
                    let mut touches_val_or_ref = false;
                    uop.kind.for_each_use(|u| {
                        if weak_vals.contains(&u) || weak_refs.contains(&u) {
                            touches_val_or_ref = true;
                        }
                    });
                    let touches_cell = match &uop.kind {
                        OpKind::CellAlloc(_) => false,
                        OpKind::CellLoad(c)
                        | OpKind::CellStore { cell: c, .. }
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
                        } => weak_cells.contains(c),
                        OpKind::Const(_)
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::BorrowView {
                            root: Root::Value(_),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(_),
                            ..
                        }
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Cast { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop {
                            root: Root::Value(_),
                            ..
                        }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => false,
                    };
                    if !touches_val_or_ref && !touches_cell {
                        continue;
                    }
                    if pos <= start_pos {
                        valid = false;
                        break;
                    }
                    last_pos = last_pos.max(pos);
                    match &uop.kind {
                        OpKind::Copy(u)
                        | OpKind::Move(u)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: u,
                            ..
                        } if weak_vals.contains(u) => {
                            let Some(r) = uop.result.filter(|&r| val_local_to_chain(r, cid)) else {
                                valid = false;
                                break;
                            };
                            if weak_vals.insert(r) {
                                changed = true;
                            }
                        }
                        OpKind::Copy(u)
                        | OpKind::Move(u)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: u,
                            ..
                        } if weak_refs.contains(u) => {
                            let Some(r) = uop.result.filter(|&r| val_local_to_chain(r, cid)) else {
                                valid = false;
                                break;
                            };
                            if weak_refs.insert(r) {
                                changed = true;
                            }
                        }
                        OpKind::CellStore { cell, v } if weak_vals.contains(v) => {
                            let local_stores = chain_cell_stores.get(cell).copied().unwrap_or(0);
                            if !cell_eligible_in_chain(*cell, cid, local_stores) {
                                valid = false;
                                break;
                            }
                            if weak_cells.insert(*cell) {
                                changed = true;
                            }
                        }
                        OpKind::CellLoad(c) if weak_cells.contains(c) => {
                            let Some(r) = uop.result.filter(|&r| val_local_to_chain(r, cid)) else {
                                valid = false;
                                break;
                            };
                            if weak_vals.insert(r) {
                                changed = true;
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(rv),
                            path,
                            ..
                        } if path.is_empty() && weak_vals.contains(rv) => {
                            let Some(r) = uop.result.filter(|&r| val_local_to_chain(r, cid)) else {
                                valid = false;
                                break;
                            };
                            if weak_refs.insert(r) {
                                changed = true;
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(rv),
                            path,
                            ..
                        } if path.as_slice() == [Proj::Deref] && weak_refs.contains(rv) => {
                            let Some(r) = uop.result.filter(|&r| val_local_to_chain(r, cid)) else {
                                valid = false;
                                break;
                            };
                            if weak_refs.insert(r) {
                                changed = true;
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            path,
                            ..
                        } if path.is_empty() && weak_cells.contains(c) => {
                            let Some(r) = uop.result.filter(|&r| val_local_to_chain(r, cid)) else {
                                valid = false;
                                break;
                            };
                            if weak_refs.insert(r) {
                                changed = true;
                            }
                        }
                        OpKind::Call {
                            semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                            args: call_args,
                            ..
                        } if call_args.len() == 2
                            && !weak_vals.contains(&call_args[0])
                            && !weak_vals.contains(&call_args[1])
                            && (weak_refs.contains(&call_args[0])
                                || weak_refs.contains(&call_args[1])) =>
                        {
                            saw_ptr_eq = true;
                        }
                        OpKind::Call {
                            semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
                            args: call_args,
                            ..
                        } if call_args.len() == 1 && weak_refs.contains(&call_args[0]) => {
                            saw_drop = true;
                            drop_args.push(call_args[0]);
                            drop_positions.push((ubi, uoi));
                        }
                        OpKind::Drop {
                            root: Root::Value(rv),
                            path,
                            ..
                        } if path.is_empty() && weak_vals.contains(rv) => {
                            saw_drop = true;
                            drop_positions.push((ubi, uoi));
                        }
                        OpKind::Drop {
                            root: Root::Cell(c),
                            path,
                            ..
                        } if path.is_empty() && weak_cells.contains(c) => {
                            saw_drop = true;
                            drop_positions.push((ubi, uoi));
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
                            valid = false;
                            break;
                        }
                    }
                }
            }
            if !valid || !saw_ptr_eq || !saw_drop {
                continue;
            }
            drop_args.sort_unstable();
            drop_args.dedup();
            drop_positions.sort_unstable();
            drop_positions.dedup();
            cands.push(EphemeralCand {
                downgrade_val: w,
                start_pos,
                last_pos,
                weak_vals,
                weak_cells,
                weak_refs,
                drop_args,
                drop_positions,
                op_loc: (start_bi, start_oi),
            });
        }

        let mut alive = vec![true; cands.len()];
        loop {
            let mut allowed_drop_locs = BTreeSet::new();
            for (ci, c) in cands.iter().enumerate() {
                if alive[ci] {
                    allowed_drop_locs.extend(c.drop_positions.iter().copied());
                }
            }
            let mut removed_any = false;
            for (ci, c) in cands.iter().enumerate() {
                if !alive[ci] {
                    continue;
                }
                let window_ok = (c.start_pos + 1..=c.last_pos).all(|k| {
                    let (kbi, koi, kop) = flat_ops[k];
                    match &kop.kind {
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
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::VtableEq { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::Cast {
                            kind:
                                CastKind::Subtype
                                | CastKind::IntToInt
                                | CastKind::FloatToInt
                                | CastKind::FloatToFloat
                                | CastKind::IntToFloat,
                            ..
                        }
                        | OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => true,
                        OpKind::Call {
                            semantic:
                                CallSemantic::Standard(
                                    StandardOperation::NativeRcDowngrade
                                    | StandardOperation::NativeWeakPtrEq
                                    | StandardOperation::NativeRcDeref
                                    | StandardOperation::RcDeref,
                                ),
                            ..
                        } => true,
                        OpKind::Call {
                            semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
                            ..
                        }
                        | OpKind::Drop { .. } => allowed_drop_locs.contains(&(kbi, koi)),
                        OpKind::StoreThrough { .. }
                        | OpKind::Cast { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Assert { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_) => false,
                    }
                });
                if !window_ok {
                    alive[ci] = false;
                    removed_any = true;
                }
            }
            if !removed_any {
                break;
            }
        }

        for (ci, c) in cands.into_iter().enumerate() {
            if alive[ci] {
                all_cands.push(c);
            }
        }
    }

    let mut kept = vec![true; all_cands.len()];
    loop {
        let mut covered_stores: BTreeMap<CellId, u32> = BTreeMap::new();
        for (i, c) in all_cands.iter().enumerate() {
            if kept[i] {
                for &cell in &c.weak_cells {
                    *covered_stores.entry(cell).or_default() += 1;
                }
            }
        }
        let mut changed = false;
        for (i, c) in all_cands.iter().enumerate() {
            if !kept[i] {
                continue;
            }
            let all_cells_fully_covered = c.weak_cells.iter().all(|cell| {
                let total = cell_store_count.get(cell.0 as usize).copied().unwrap_or(0);
                let covered = covered_stores.get(cell).copied().unwrap_or(0);
                total > 0 && covered == total
            });
            if !all_cells_fully_covered {
                kept[i] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut out = crate::analysis::heap::native_rc::EphemeralPtrEqWeakOps::default();
    let mut accepted_refs: BTreeSet<ValueId> = BTreeSet::new();
    for (i, c) in all_cands.into_iter().enumerate() {
        if !kept[i] {
            continue;
        }
        out.elided_downgrade_vals.insert(c.downgrade_val);
        out.elided_weak_vals.extend(c.weak_vals);
        out.elided_weak_cells.extend(c.weak_cells);
        out.elided_weak_drop_args.extend(c.drop_args);
        out.elided_ops.insert(c.op_loc);
        for drop_loc in c.drop_positions {
            out.elided_ops.insert(drop_loc);
        }
        accepted_refs.extend(c.weak_refs);
    }
    for (bi, oi, a0, a1) in ptr_eq_sites {
        if accepted_refs.contains(&a0) && accepted_refs.contains(&a1) {
            out.elided_ops.insert((bi, oi));
        }
    }
    out
}

/// Computes the closed-world set of `Weak<T, Global>` pointees that can ever be constructed in
/// `items_to_scan`, closing across `Weak`/`Rc`/`Arc` coercion and downcast edges.
///
/// Fails closed (`all: true`) on non-default allocator, un-decoded/unknown reachable items, or
/// untyped `Weak`-constructing hooks.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "closed-world Weak construction scan across functions, statics, vtables, imports, and coercion edges"
)]
pub(super) fn compute_constructed_weaks<F: Borrow<Func>>(
    items_to_scan: &BTreeSet<JsName>,
    skip_active_rc: Option<(&BTreeSet<TypeId>, &BTreeMap<JsName, SupportedRcItem>)>,
    ignore_ephemeral_ptr_eq: bool,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    existing_bodies: &BTreeMap<JsName, NativeBody>,
    existing_ssa_bodies: &BTreeMap<JsName, VerifiedFunc<PreAbi>>,
    heap: &crate::analysis::heap::HeapPlan,
    std_crate_ids: &BTreeSet<u64>,
    default_allocator: bool,
) -> ConstructedWeaks {
    if !default_allocator {
        return ConstructedWeaks::default();
    }
    let mut pointees: BTreeSet<TypeId> = BTreeSet::new();
    let mut equiv_edges: BTreeSet<(TypeId, TypeId)> = BTreeSet::new();
    let mut saturated_all = false;

    let record_std_target = |types: Option<&TypeTable>,
                             op: StandardOperation,
                             target: Option<crate::analysis::heap::NativeRcHookTarget>,
                             pointees: &mut BTreeSet<TypeId>,
                             saturated_all: &mut bool| {
        if !is_weak_constructing_std_op(op) {
            return;
        }
        match target {
            Some(crate::analysis::heap::NativeRcHookTarget::Handle(h)) => {
                if let Some(t) = types {
                    if let Some((pt, _)) =
                        crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                            t,
                            h,
                            std_crate_ids,
                        )
                    {
                        pointees.insert(pt);
                        pointees.insert(t.peeled(pt));
                        return;
                    }
                }
                *saturated_all = true;
            }
            Some(crate::analysis::heap::NativeRcHookTarget::Pointee(pt)) => {
                pointees.insert(pt);
                if let Some(t) = types {
                    pointees.insert(t.peeled(pt));
                }
            }
            None => {
                *saturated_all = true;
            }
        }
    };

    for name in items_to_scan {
        if saturated_all {
            return ConstructedWeaks::default();
        }
        if existing_bodies.contains_key(name) {
            continue;
        }
        if let Some((active_rc, supported_rc_items)) = skip_active_rc {
            if supported_rc_items
                .get(name)
                .is_some_and(|info| active_rc.contains(&info.rc_ty))
            {
                continue;
            }
        }
        let Some(item) = table.get(name) else {
            return ConstructedWeaks::default();
        };
        if crate::analysis::heap::is_dead_native_hook_item(heap, item)
            || crate::analysis::heap::native_vec_drop_glue_elem(heap, item).is_some()
        {
            if let Some((op, target)) =
                crate::analysis::heap::native_rc::classify_native_rc_hook_item(Some(item))
            {
                if !(ignore_ephemeral_ptr_eq && op == StandardOperation::NativeRcDowngrade) {
                    record_std_target(
                        item.jir.interns().map(|i| &i.types),
                        op,
                        Some(target),
                        &mut pointees,
                        &mut saturated_all,
                    );
                }
            }
            continue;
        }
        match item.kind {
            ItemKind::Import => {
                if let Some(body) = item.jir.body_ref() {
                    let Some(interns) = item.jir.interns() else {
                        return ConstructedWeaks::default();
                    };
                    if let Some(sig) = body.fn_signature() {
                        for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                            collect_weak_pointees_mentioned(
                                &interns.types,
                                ty,
                                std_crate_ids,
                                &mut pointees,
                            );
                        }
                    } else if let Some(st) = body.as_static() {
                        collect_weak_pointees_mentioned(
                            &interns.types,
                            st.ty,
                            std_crate_ids,
                            &mut pointees,
                        );
                    }
                }
            }
            ItemKind::Static => {
                let (Some(st), Some(interns)) = (
                    item.jir.body().and_then(Body::as_static),
                    item.jir.interns(),
                ) else {
                    return ConstructedWeaks::default();
                };
                collect_weak_pointees_mentioned(
                    &interns.types,
                    st.ty,
                    std_crate_ids,
                    &mut pointees,
                );
                crate::analysis::std_index::visit_const_fn_names(&st.init, interns, &mut |sym| {
                    if let Some((op, target)) =
                        crate::analysis::heap::native_rc::classify_native_rc_hook_item(
                            table.get(sym),
                        )
                    {
                        record_std_target(
                            Some(&interns.types),
                            op,
                            Some(target),
                            &mut pointees,
                            &mut saturated_all,
                        );
                    }
                });
            }
            ItemKind::Vtable => {
                let (Some(vt), Some(interns)) = (
                    item.jir.body().and_then(Body::as_vtable),
                    item.jir.interns(),
                ) else {
                    return ConstructedWeaks::default();
                };
                let mut check_vtable_fn = |sym: &str| {
                    if let Some((op, target)) =
                        crate::analysis::heap::native_rc::classify_native_rc_hook_item(
                            table.get(sym),
                        )
                    {
                        record_std_target(
                            Some(&interns.types),
                            op,
                            Some(target),
                            &mut pointees,
                            &mut saturated_all,
                        );
                    }
                };
                if let Some(dg) = &vt.drop_in_place {
                    if let Some(s) = interns.str(dg.link_name) {
                        check_vtable_fn(s);
                    }
                }
                for m in &vt.methods {
                    if let VtableMethod::Method(r) = m {
                        if let Some(s) = interns.str(r.link_name) {
                            check_vtable_fn(s);
                        }
                    }
                }
            }
            ItemKind::Fn => {
                if item.linkage.is_exported() || item.linkage.is_root() {
                    let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns())
                    else {
                        return ConstructedWeaks::default();
                    };
                    for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                        collect_weak_pointees_mentioned(
                            &interns.types,
                            ty,
                            std_crate_ids,
                            &mut pointees,
                        );
                    }
                }
                if is_non_count_rc_drop_glue(item) {
                    continue;
                }
                if let Some(BodySemantic::Standard(op)) = item.jir.semantic() {
                    if is_non_count_rc_hook_op(op)
                        || matches!(
                            op,
                            StandardOperation::NativeWeakDrop
                                | StandardOperation::NativeWeakPtrEq
                                | StandardOperation::NativeRcWeakCount
                        )
                        || (ignore_ephemeral_ptr_eq && op == StandardOperation::NativeRcDowngrade)
                    {
                        continue;
                    }
                    if is_weak_constructing_std_op(op) {
                        let target =
                            crate::analysis::heap::native_rc::classify_native_rc_hook_item(Some(
                                item,
                            ))
                            .map(|(_, t)| t);
                        record_std_target(
                            item.jir.interns().map(|i| &i.types),
                            op,
                            target,
                            &mut pointees,
                            &mut saturated_all,
                        );
                        continue;
                    }
                }
                let func_opt: Option<&Func> = existing_ssa_bodies
                    .get(name)
                    .map(VerifiedFunc::as_func)
                    .or_else(|| {
                        funcs
                            .get(name)
                            .and_then(|r| r.as_ref().ok().map(Borrow::borrow))
                    });
                let Some(func) = func_opt else {
                    let known_safe = matches!(
                        item.synthesized,
                        Some(SynthesizedItem::AllocShim {
                            body: AllocShimBody::Empty | AllocShimBody::Runtime { .. },
                            ..
                        })
                    ) || (item.jir.semantic() == Some(BodySemantic::PanicImpl)
                        && item.refs.is_empty())
                        || crate::link::compile::is_weak_getrandom_fallback(item);
                    if !known_safe {
                        return ConstructedWeaks::default();
                    }
                    continue;
                };
                let Some(interns) = item.jir.interns() else {
                    return ConstructedWeaks::default();
                };
                if ignore_ephemeral_ptr_eq
                    && is_pure_ephemeral_dyn_rc_ptr_eq_fn(func, interns, std_crate_ids)
                {
                    continue;
                }
                let types = &interns.types;
                let ephemeral = if ignore_ephemeral_ptr_eq {
                    find_ephemeral_ptr_eq_weak_ops_wide(func, types)
                } else {
                    crate::analysis::heap::native_rc::EphemeralPtrEqWeakOps::default()
                };
                let cfg_live = super::audit::cfg_reachable_blocks(func);
                for (bi, block) in func.blocks.iter().enumerate() {
                    if !cfg_live[bi] {
                        continue;
                    }
                    for (op_idx, op) in block.all_ops().enumerate() {
                        let is_ephemeral_op = ephemeral.elided_ops.contains(&(bi, op_idx));
                        match &op.kind {
                            OpKind::Call {
                                callee,
                                args,
                                semantic,
                                ..
                            } => {
                                if let CallSemantic::Standard(std_op) = *semantic {
                                    if !is_ephemeral_op && is_weak_constructing_std_op(std_op) {
                                        let target = crate::analysis::heap::native_rc::classify_native_rc_call_target(
                                            func, types, op.result, std_op, args,
                                        );
                                        record_std_target(
                                            Some(types),
                                            std_op,
                                            target,
                                            &mut pointees,
                                            &mut saturated_all,
                                        );
                                    }
                                    if std_op == StandardOperation::NativeRcDowncastUnchecked {
                                        if let (Some(src_ty), Some(res_ty)) = (
                                            args.first().and_then(|&a| func.ty(a)),
                                            op.result.and_then(|r| func.ty(r)),
                                        ) {
                                            if let (Some((fpt, _)), Some((tpt, _))) = (
                                                crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(types, src_ty, std_crate_ids),
                                                crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(types, res_ty, std_crate_ids),
                                            ) {
                                                equiv_edges.insert((types.peeled(fpt), types.peeled(tpt)));
                                            }
                                        }
                                    }
                                } else if let RCallee::Direct { link_name, .. } = callee {
                                    if !is_ephemeral_op {
                                        if let Some(sym) = interns.str(*link_name) {
                                            if let Some((std_op, target)) =
                                                crate::analysis::heap::native_rc::classify_native_rc_hook_item(
                                                    table.get(sym),
                                                )
                                            {
                                                record_std_target(
                                                    Some(types),
                                                    std_op,
                                                    Some(target),
                                                    &mut pointees,
                                                    &mut saturated_all,
                                                );
                                            }
                                        }
                                    }
                                }
                                let may_construct_weak = match semantic {
                                    CallSemantic::Host(payload) => {
                                        !host_payload_cannot_forge_dyn_local(interns, payload)
                                    }
                                    CallSemantic::Ordinary
                                    | CallSemantic::GlobalAllocator
                                    | CallSemantic::RawParts
                                    | CallSemantic::Standard(_) => match callee {
                                        RCallee::Indirect { .. }
                                        | RCallee::Virtual { .. }
                                        | RCallee::Runtime { sysroot: false, .. } => true,
                                        RCallee::Foreign { symbol, .. } => {
                                            !interns.str(*symbol).is_some_and(|s| {
                                                crate::analysis::ptr_world::is_raw_alloc_shim_name(
                                                    s,
                                                ) || s.contains("__rust_no_alloc_shim_is_unstable")
                                                    || s.contains("__rust_alloc_error_handler")
                                                    || table.get(s).is_some_and(|it| {
                                                        it.kind == ItemKind::Fn
                                                            && items_to_scan.contains(s)
                                                    })
                                            })
                                        }
                                        RCallee::Direct { .. }
                                        | RCallee::Runtime { sysroot: true, .. }
                                        | RCallee::Nop => false,
                                    },
                                };
                                if may_construct_weak {
                                    for ty in args
                                        .iter()
                                        .filter_map(|&a| func.ty(a))
                                        .chain(op.result.and_then(|r| func.ty(r)))
                                    {
                                        collect_weak_pointees_mentioned(
                                            types,
                                            ty,
                                            std_crate_ids,
                                            &mut pointees,
                                        );
                                    }
                                }
                            }
                            OpKind::Host { payload, args } => {
                                if !host_payload_cannot_forge_dyn_local(interns, payload) {
                                    for ty in args
                                        .iter()
                                        .filter_map(|&a| func.ty(a))
                                        .chain(op.result.and_then(|r| func.ty(r)))
                                    {
                                        collect_weak_pointees_mentioned(
                                            types,
                                            ty,
                                            std_crate_ids,
                                            &mut pointees,
                                        );
                                    }
                                }
                            }
                            OpKind::Aggregate { ty, .. } => {
                                if let Some(w) =
                                    crate::analysis::heap::native_rc::global_weak_parts(types, *ty)
                                {
                                    if std_crate_ids.is_empty()
                                        || std_crate_ids.contains(&w.crate_id)
                                    {
                                        pointees.insert(w.pointee_ty);
                                        pointees.insert(types.peeled(w.pointee_ty));
                                    }
                                }
                            }
                            OpKind::RawView { mutable: true, .. } => {
                                if let Some(rty) = op.result.and_then(|r| func.ty(r)) {
                                    collect_weak_pointees_mentioned(
                                        types,
                                        rty,
                                        std_crate_ids,
                                        &mut pointees,
                                    );
                                }
                            }
                            OpKind::Cast { kind, from, to, .. } => match kind {
                                CastKind::PointerCoercion | CastKind::DynUpcast { .. } => {
                                    if let Some(TypeKind::FnDef {
                                        instance: Some(inst),
                                        ..
                                    }) = types.get(types.peeled(*from)).map(|d| &d.kind)
                                    {
                                        if let Some(sym) = interns.str(inst.link_name) {
                                            if let Some((std_op, target)) =
                                                crate::analysis::heap::native_rc::classify_native_rc_hook_item(
                                                    table.get(sym),
                                                )
                                            {
                                                record_std_target(
                                                    Some(types),
                                                    std_op,
                                                    Some(target),
                                                    &mut pointees,
                                                    &mut saturated_all,
                                                );
                                            }
                                        }
                                    }
                                    let from_rc = crate::analysis::heap::native_rc::peel_transparent_to_rc_or_weak(
                                        types,
                                        *from,
                                        std_crate_ids,
                                    );
                                    let to_rc = crate::analysis::heap::native_rc::peel_transparent_to_rc_or_weak(
                                        types,
                                        *to,
                                        std_crate_ids,
                                    );
                                    let f_parts = crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                                        types,
                                        from_rc,
                                        std_crate_ids,
                                    );
                                    let t_parts = crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                                        types,
                                        to_rc,
                                        std_crate_ids,
                                    );
                                    if let (Some((fpt, _)), Some((tpt, _))) = (f_parts, t_parts) {
                                        equiv_edges.insert((types.peeled(fpt), types.peeled(tpt)));
                                    } else if let Some(w) =
                                        crate::analysis::heap::native_rc::global_weak_parts(
                                            types, to_rc,
                                        )
                                    {
                                        if std_crate_ids.is_empty()
                                            || std_crate_ids.contains(&w.crate_id)
                                        {
                                            pointees.insert(w.pointee_ty);
                                            pointees.insert(types.peeled(w.pointee_ty));
                                        }
                                    }
                                }
                                CastKind::PtrToPtr
                                | CastKind::Transmute
                                | CastKind::PointerWithExposedProvenance => {
                                    if !is_identity_or_maybe_uninit_transmute_discover(
                                        types, *from, *to,
                                    ) {
                                        collect_weak_pointees_mentioned(
                                            types,
                                            *from,
                                            std_crate_ids,
                                            &mut pointees,
                                        );
                                        collect_weak_pointees_mentioned(
                                            types,
                                            *to,
                                            std_crate_ids,
                                            &mut pointees,
                                        );
                                    }
                                }
                                CastKind::PointerExposeProvenance
                                | CastKind::Subtype
                                | CastKind::IntToInt
                                | CastKind::FloatToInt
                                | CastKind::FloatToFloat
                                | CastKind::IntToFloat
                                | CastKind::FnPtrToPtr => {}
                            },
                            OpKind::Intrinsic {
                                name: iname,
                                types: ity,
                                ..
                            } => {
                                let iname_str = interns.str(*iname).unwrap_or("");
                                if matches!(
                                    iname_str,
                                    "transmute"
                                        | "transmute_unchecked"
                                        | "zeroed"
                                        | "write_bytes"
                                        | "volatile_set_memory"
                                        | "copy"
                                        | "copy_nonoverlapping"
                                        | "aggregate_raw_ptr"
                                ) {
                                    for &t in ity {
                                        collect_weak_pointees_mentioned(
                                            types,
                                            t,
                                            std_crate_ids,
                                            &mut pointees,
                                        );
                                    }
                                }
                            }
                            OpKind::Const(tree) => {
                                if let Some(rty) = op.result.and_then(|r| func.ty(r)) {
                                    collect_weak_pointees_mentioned(
                                        types,
                                        rty,
                                        std_crate_ids,
                                        &mut pointees,
                                    );
                                }
                                crate::analysis::std_index::visit_const_fn_names(
                                    tree,
                                    interns,
                                    &mut |sym| {
                                        if let Some((std_op, target)) =
                                            crate::analysis::heap::native_rc::classify_native_rc_hook_item(
                                                table.get(sym),
                                            )
                                        {
                                            record_std_target(
                                                Some(types),
                                                std_op,
                                                Some(target),
                                                &mut pointees,
                                                &mut saturated_all,
                                            );
                                        }
                                    },
                                );
                            }
                            OpKind::NativeRc(rc) => {
                                if let mires_jir_ssa::repr::NativeRcAction::DowncastUnchecked {
                                    target_rc_ty,
                                    ..
                                } = rc.action
                                {
                                    if let Some((tpt, _)) =
                                        crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                                            types,
                                            target_rc_ty,
                                            std_crate_ids,
                                        )
                                    {
                                        equiv_edges.insert((
                                            types.peeled(rc.meta.pointee_ty),
                                            types.peeled(tpt),
                                        ));
                                    }
                                }
                                if rc.is_weak_action()
                                    || matches!(
                                        rc.action,
                                        mires_jir_ssa::repr::NativeRcAction::Downgrade { .. }
                                            | mires_jir_ssa::repr::NativeRcAction::NewCyclicAlloc
                                            | mires_jir_ssa::repr::NativeRcAction::NewCyclicInit { .. }
                                    )
                                {
                                    pointees.insert(rc.meta.pointee_ty);
                                    pointees.insert(types.peeled(rc.meta.pointee_ty));
                                }
                            }
                            OpKind::Copy(_)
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
                            | OpKind::RawView { mutable: false, .. }
                            | OpKind::SliceView { .. }
                            | OpKind::Deref(_)
                            | OpKind::StoreThrough { .. }
                            | OpKind::Binary { .. }
                            | OpKind::Unary { .. }
                            | OpKind::Drop { .. }
                            | OpKind::Assert { .. }
                            | OpKind::SpillRead(_)
                            | OpKind::SpillWrite { .. }
                            | OpKind::NativeMap(_)
                            | OpKind::NativeVec(_)
                            | OpKind::SoaVec(_)
                            | OpKind::VtableEq { .. } => {}
                        }
                    }
                }
            }
            ItemKind::Alloc | ItemKind::Const => {}
        }
    }

    if saturated_all {
        return ConstructedWeaks::default();
    }

    if !pointees.is_empty() && !equiv_edges.is_empty() {
        let mut adj: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
        for (a, b) in equiv_edges {
            adj.entry(a).or_default().insert(b);
            adj.entry(b).or_default().insert(a);
        }
        let mut queue: VecDeque<TypeId> = pointees.iter().copied().collect();
        while let Some(cur) = queue.pop_front() {
            if let Some(neighbors) = adj.get(&cur) {
                for &next in neighbors {
                    if pointees.insert(next) {
                        queue.push_back(next);
                    }
                }
            }
        }
    }

    ConstructedWeaks {
        all: false,
        pointees,
    }
}

/// Computes closed-world per-`Rc`/`Arc` refcount-observation facts over items reachable from
/// program roots (excluding non-count `Rc` standard hooks and committed `existing_bodies`, while
/// still following their pointee drop glues).
///
/// Fails closed (`all: true`) on missing/unlowered unknown functions, unknown raw-count recovery,
/// or non-const integer-to-pointer forging feeding raw recovery.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "closed-world Rc/Arc refcount-observation scan and equivalence closure over live items"
)]
fn build_local_count_observed_rc<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    default_allocator: bool,
    std_crate_ids: &BTreeSet<u64>,
    existing_bodies: &BTreeMap<JsName, NativeBody>,
    existing_ssa_bodies: &BTreeMap<JsName, VerifiedFunc<PreAbi>>,
    authenticated_any_principals: &BTreeSet<DefinitionId>,
) -> LocalCountObservedRc {
    if !default_allocator {
        return LocalCountObservedRc::default();
    }
    let fail_closed = || LocalCountObservedRc::default();

    // 1. Reachability walk from roots (falling back to all `live` for rootless synthetic fixtures),
    //    skipping non-count `Rc`/`Arc` hook bodies so internal `Rc::clone`/`Rc::drop`/`drop_slow`
    //    field accesses never falsely taint count-unobserved `Rc`s, while still traversing
    //    pointee/slice drop glues and committed `existing_bodies` idents.
    let seeds: Vec<JsName> = crate::analysis::reach::root_seeds(table, cx.opts.roots(), true)
        .into_iter()
        .filter(|s| live.contains(s))
        .collect();
    let scan_set: BTreeSet<JsName> = if seeds.is_empty() {
        live.clone()
    } else {
        let mut seen: BTreeSet<JsName> = BTreeSet::new();
        let mut queue: VecDeque<JsName> = VecDeque::new();
        for s in seeds {
            if seen.insert(s.clone()) {
                queue.push_back(s);
            }
        }
        let enqueue_drop_glue_for_ty =
            |types: &TypeTable,
             ty: TypeId,
             seen: &mut BTreeSet<JsName>,
             queue: &mut VecDeque<JsName>| {
                let peeled = types.peeled(ty);
                for cand_ty in [ty, peeled] {
                    if let Some(g) = cx
                        .drop_glue
                        .get(&cand_ty)
                        .and_then(|s| live.get(s.as_str()))
                    {
                        if seen.insert(g.clone()) {
                            queue.push_back(g.clone());
                        }
                    }
                }
                if let Some(TypeKind::Slice(elem)) = types.get(peeled).map(|d| &d.kind) {
                    let ep = types.peeled(*elem);
                    for cand_ty in [*elem, ep] {
                        if let Some(g) = cx
                            .drop_glue
                            .get(&cand_ty)
                            .and_then(|s| live.get(s.as_str()))
                        {
                            if seen.insert(g.clone()) {
                                queue.push_back(g.clone());
                            }
                        }
                    }
                }
            };
        while let Some(name) = queue.pop_front() {
            if let Some(native) = existing_bodies.get(&name) {
                for ident in crate::analysis::reach::native_body_idents(native) {
                    if let Some(target) = live.get(ident.as_str()) {
                        if seen.insert(target.clone()) {
                            queue.push_back(target.clone());
                        }
                    }
                }
                continue;
            }
            let Some(item) = table.get(&name) else {
                continue;
            };
            if crate::analysis::heap::is_dead_native_hook_item(cx.heap, item) {
                if let Some((pt, slice_elem)) =
                    crate::analysis::heap::native_rc::native_rc_drop_item_elem_tys(item)
                {
                    if let Some(interns) = item.jir.interns() {
                        enqueue_drop_glue_for_ty(&interns.types, pt, &mut seen, &mut queue);
                        if let Some(se) = slice_elem {
                            enqueue_drop_glue_for_ty(&interns.types, se, &mut seen, &mut queue);
                        }
                    }
                }
                continue;
            }
            if let Some(elem_ty) = crate::analysis::heap::native_vec_drop_glue_elem(cx.heap, item) {
                if let Some(interns) = item.jir.interns() {
                    enqueue_drop_glue_for_ty(&interns.types, elem_ty, &mut seen, &mut queue);
                }
                continue;
            }
            if let Some(BodySemantic::Standard(op)) = item.jir.semantic() {
                if is_non_count_rc_hook_op(op)
                    || matches!(
                        op,
                        StandardOperation::NativeRcDowngrade
                            | StandardOperation::NativeWeakPtrEq
                            | StandardOperation::NativeWeakDrop
                            | StandardOperation::NativeRcWeakCount
                    )
                {
                    if matches!(
                        op,
                        StandardOperation::RcDrop | StandardOperation::NativeRcDrop
                    ) {
                        if let (Some(sig), Some(interns)) =
                            (item.jir.fn_signature(), item.jir.interns())
                        {
                            if let Some(&arg0) = sig.arguments.first() {
                                let rc_ty = deref_unpeeled(&interns.types, arg0);
                                if let Some(parts) =
                                    crate::analysis::heap::native_rc::global_rc_or_arc_parts(
                                        &interns.types,
                                        rc_ty,
                                    )
                                {
                                    enqueue_drop_glue_for_ty(
                                        &interns.types,
                                        parts.pointee_ty,
                                        &mut seen,
                                        &mut queue,
                                    );
                                }
                            }
                        }
                    }
                    continue;
                }
            }
            if item.kind == ItemKind::Fn {
                if let (Some(Ok(func)), Some(interns)) = (funcs.get(&name), item.jir.interns()) {
                    if is_pure_ephemeral_dyn_rc_ptr_eq_fn(func.borrow(), interns, std_crate_ids) {
                        continue;
                    }
                }
            }
            if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
                if let Some(interns) = item.jir.interns() {
                    if let Some(parts) =
                        crate::analysis::heap::native_rc::global_rc_or_arc_parts(&interns.types, ty)
                    {
                        enqueue_drop_glue_for_ty(
                            &interns.types,
                            parts.pointee_ty,
                            &mut seen,
                            &mut queue,
                        );
                        continue;
                    }
                }
            }
            if let Some(ssa_func) = existing_ssa_bodies.get(&name) {
                if let Some(interns) = item.jir.interns() {
                    for block in &ssa_func.as_func().blocks {
                        for op in block.all_ops() {
                            let target_str = if let OpKind::Call {
                                callee: RCallee::Direct { link_name, .. },
                                ..
                            } = &op.kind
                            {
                                interns.str(*link_name)
                            } else if let OpKind::Drop {
                                glue: DropGlue::Direct(d),
                                ..
                            } = &op.kind
                            {
                                interns.str(d.link_name)
                            } else {
                                None
                            };
                            if let Some(target) = target_str.and_then(|s| live.get(s)) {
                                if seen.insert(target.clone()) {
                                    queue.push_back(target.clone());
                                }
                            }
                        }
                    }
                }
                continue;
            }
            let mut dead_only_refs: BTreeSet<&str> = BTreeSet::new();
            if item.kind == ItemKind::Fn {
                if let (Some(Ok(func_ref)), Some(interns)) = (funcs.get(&name), item.jir.interns())
                {
                    let func = func_ref.borrow();
                    let cfg_live = super::audit::cfg_reachable_blocks(func);
                    if cfg_live.iter().any(|&b| !b) {
                        let mut live_syms: BTreeSet<&str> = BTreeSet::new();
                        let mut dead_syms: BTreeSet<&str> = BTreeSet::new();
                        for (bi, block) in func.blocks.iter().enumerate() {
                            let target_set = if cfg_live[bi] {
                                &mut live_syms
                            } else {
                                &mut dead_syms
                            };
                            for op in block.all_ops() {
                                match &op.kind {
                                    OpKind::Call {
                                        callee: RCallee::Direct { link_name, .. },
                                        ..
                                    } => {
                                        if let Some(s) = interns.str(*link_name) {
                                            target_set.insert(s);
                                        }
                                    }
                                    OpKind::Drop {
                                        glue: DropGlue::Direct(d),
                                        ..
                                    } => {
                                        if let Some(s) = interns.str(d.link_name) {
                                            target_set.insert(s);
                                        }
                                    }
                                    OpKind::Const(tree) => {
                                        crate::analysis::std_index::visit_const_fn_names(
                                            tree,
                                            interns,
                                            &mut |sym| {
                                                target_set.insert(sym);
                                            },
                                        );
                                    }
                                    OpKind::Cast {
                                        kind: CastKind::PointerCoercion,
                                        from,
                                        ..
                                    } => {
                                        if let Some(desc) =
                                            interns.types.get(interns.types.peeled(*from))
                                        {
                                            if let TypeKind::FnDef {
                                                instance: Some(r), ..
                                            }
                                            | TypeKind::Closure {
                                                fn_pointer_shim: Some(r),
                                                ..
                                            } = &desc.kind
                                            {
                                                if let Some(s) = interns.str(r.link_name) {
                                                    target_set.insert(s);
                                                }
                                            }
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
                        for sym in dead_syms {
                            if !live_syms.contains(sym) {
                                dead_only_refs.insert(sym);
                            }
                        }
                    }
                }
            }
            for r in &item.refs {
                if dead_only_refs.contains(r.as_str()) {
                    continue;
                }
                if let Some(target) = live.get(r.as_str()) {
                    if seen.insert(target.clone()) {
                        queue.push_back(target.clone());
                    }
                }
            }
        }
        seen
    };

    let constructed_weaks = compute_constructed_weaks(
        &scan_set,
        None,
        /* ignore_ephemeral_ptr_eq */ true,
        table,
        funcs,
        existing_bodies,
        existing_ssa_bodies,
        cx.heap,
        std_crate_ids,
        default_allocator,
    );

    // 2. Catalog all global `Rc`/`Arc`/`Weak` families across `TypeTable`s in `live`.
    let mut family_adj: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut handles_by_pointee: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut known_inners: BTreeSet<TypeId> = BTreeSet::new();
    let mut seen_tables: HashSet<TypeTableKey<'_>> = HashSet::new();
    for name in live {
        let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        if !seen_tables.insert(TypeTableKey::new(&interns.types)) {
            continue;
        }
        let types = &interns.types;
        for desc in types.iter() {
            let Some((pointee_ty, inner_ty)) =
                crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                    types,
                    desc.id,
                    std_crate_ids,
                )
            else {
                continue;
            };
            let peeled_h = types.peeled(desc.id);
            if peeled_h != desc.id {
                family_adj.entry(desc.id).or_default().insert(peeled_h);
                family_adj.entry(peeled_h).or_default().insert(desc.id);
            }
            if let Some(inner) = inner_ty {
                known_inners.insert(inner);
                family_adj.entry(desc.id).or_default().insert(inner);
                family_adj.entry(inner).or_default().insert(desc.id);
            }
            handles_by_pointee
                .entry(pointee_ty)
                .or_default()
                .insert(desc.id);
            handles_by_pointee
                .entry(types.peeled(pointee_ty))
                .or_default()
                .insert(desc.id);
        }
    }

    let mut obs_handles: BTreeSet<TypeId> = BTreeSet::new();
    let mut obs_inners: BTreeSet<TypeId> = BTreeSet::new();
    let mut obs_pointees: BTreeSet<TypeId> = BTreeSet::new();
    let mut raw_pointees: BTreeSet<TypeId> = BTreeSet::new();
    let mut raw_ptr_cast_edges: BTreeSet<(TypeId, TypeId)> = BTreeSet::new();
    let mut raw_int_to_ptr_pointees: BTreeSet<TypeId> = BTreeSet::new();
    let mut equiv_edges: BTreeSet<(TypeId, TypeId)> = BTreeSet::new();
    let mut saturated_all = false;

    let record_target = |types: Option<&TypeTable>,
                         op: StandardOperation,
                         target: Option<crate::analysis::heap::NativeRcHookTarget>,
                         obs_handles: &mut BTreeSet<TypeId>,
                         obs_pointees: &mut BTreeSet<TypeId>,
                         raw_pointees: &mut BTreeSet<TypeId>,
                         saturated_all: &mut bool| {
        if !is_rc_count_observing_std_op(op) {
            return;
        }
        let needs_raw = crate::analysis::heap::native_rc::std_op_needs_rc_raw_map(op);
        match target {
            Some(crate::analysis::heap::NativeRcHookTarget::Handle(h)) => {
                obs_handles.insert(h);
                if needs_raw {
                    if let Some(t) = types {
                        if let Some((pt, _)) =
                            crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                                t,
                                h,
                                std_crate_ids,
                            )
                        {
                            let peeled_pt = t.peeled(pt);
                            if matches!(
                                t.get(peeled_pt).map(|d| &d.kind),
                                Some(TypeKind::Dynamic { .. })
                            ) {
                                *saturated_all = true;
                            } else {
                                raw_pointees.insert(pt);
                                raw_pointees.insert(peeled_pt);
                            }
                        }
                    }
                }
            }
            Some(crate::analysis::heap::NativeRcHookTarget::Pointee(pt)) => {
                let peeled_pt = types.map_or(pt, |t| t.peeled(pt));
                obs_pointees.insert(pt);
                obs_pointees.insert(peeled_pt);
                if needs_raw {
                    if types.is_some_and(|t| {
                        matches!(
                            t.get(peeled_pt).map(|d| &d.kind),
                            Some(TypeKind::Dynamic { .. })
                        )
                    }) {
                        *saturated_all = true;
                    } else {
                        raw_pointees.insert(pt);
                        raw_pointees.insert(peeled_pt);
                    }
                }
            }
            None => {
                *saturated_all = true;
            }
        }
    };

    let extract_raw_pt = |types: &TypeTable, ty: TypeId| -> Option<TypeId> {
        let p = types.peeled(ty);
        match types.get(p).map(|d| &d.kind) {
            Some(TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. }) => {
                Some(*pointee)
            }
            _ => None,
        }
    };

    // 3. Scan every item in `scan_set`.
    for name in &scan_set {
        if saturated_all {
            return fail_closed();
        }
        if existing_bodies.contains_key(name) {
            continue;
        }
        let Some(item) = table.get(name) else {
            return fail_closed();
        };
        match item.kind {
            ItemKind::Import => {
                // Untyped JS ESM value/module imports (e.g. `import { Fragment } from "react/jsx-runtime"`)
                // carry no JIR body/signature and can only be accessed via `OpKind::Host` /
                // `CallSemantic::Host` ops which are scanned directly at every use site.
                if let Some(body) = item.jir.body_ref() {
                    let Some(interns) = item.jir.interns() else {
                        return fail_closed();
                    };
                    if let Some(sig) = body.fn_signature() {
                        for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                            collect_rc_or_inner_mentioned(
                                &interns.types,
                                ty,
                                std_crate_ids,
                                &mut obs_handles,
                                &mut obs_inners,
                            );
                        }
                    } else if let Some(st) = body.as_static() {
                        collect_rc_or_inner_mentioned(
                            &interns.types,
                            st.ty,
                            std_crate_ids,
                            &mut obs_handles,
                            &mut obs_inners,
                        );
                    }
                }
            }
            ItemKind::Static => {
                let (Some(st), Some(interns)) = (
                    item.jir.body().and_then(Body::as_static),
                    item.jir.interns(),
                ) else {
                    return fail_closed();
                };
                if item.linkage.is_exported() || item.linkage.is_root() {
                    collect_rc_or_inner_mentioned(
                        &interns.types,
                        st.ty,
                        std_crate_ids,
                        &mut obs_handles,
                        &mut obs_inners,
                    );
                }
                crate::analysis::std_index::visit_const_fn_names(&st.init, interns, &mut |sym| {
                    if let Some((op, target)) = classify_rc_count_item_target(table.get(sym)) {
                        record_target(
                            Some(&interns.types),
                            op,
                            Some(target),
                            &mut obs_handles,
                            &mut obs_pointees,
                            &mut raw_pointees,
                            &mut saturated_all,
                        );
                    }
                });
                // Any static holding a `Weak<T, Global>` observes refcount/weak liveness.
                let mut static_handles = BTreeSet::new();
                collect_rc_or_inner_mentioned(
                    &interns.types,
                    st.ty,
                    std_crate_ids,
                    &mut static_handles,
                    &mut obs_inners,
                );
                for h in static_handles {
                    if crate::analysis::heap::is_global_weak_ty(&interns.types, h) {
                        obs_handles.insert(h);
                    }
                }
            }
            ItemKind::Vtable => {
                let (Some(vt), Some(interns)) = (
                    item.jir.body().and_then(Body::as_vtable),
                    item.jir.interns(),
                ) else {
                    return fail_closed();
                };
                let mut check_vtable_fn = |sym: &str| {
                    if let Some((op, target)) = classify_rc_count_item_target(table.get(sym)) {
                        record_target(
                            Some(&interns.types),
                            op,
                            Some(target),
                            &mut obs_handles,
                            &mut obs_pointees,
                            &mut raw_pointees,
                            &mut saturated_all,
                        );
                    }
                };
                if let Some(dg) = &vt.drop_in_place {
                    if let Some(s) = interns.str(dg.link_name) {
                        check_vtable_fn(s);
                    }
                }
                for m in &vt.methods {
                    if let VtableMethod::Method(r) = m {
                        if let Some(s) = interns.str(r.link_name) {
                            check_vtable_fn(s);
                        }
                    }
                }
            }
            ItemKind::Fn => {
                if item.linkage.is_exported() || item.linkage.is_root() {
                    let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns())
                    else {
                        return fail_closed();
                    };
                    for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                        collect_exported_rc_or_inner_mentioned(
                            &interns.types,
                            ty,
                            std_crate_ids,
                            &mut obs_handles,
                            &mut obs_inners,
                        );
                    }
                }
                if is_non_count_rc_drop_glue(item) {
                    continue;
                }
                if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
                    if let Some(interns) = item.jir.interns() {
                        if crate::analysis::heap::is_global_weak_ty(&interns.types, ty)
                            && !constructed_weaks.is_weak_constructed(
                                &interns.types,
                                ty,
                                std_crate_ids,
                            )
                        {
                            continue;
                        }
                    }
                }
                if let Some(BodySemantic::Standard(op)) = item.jir.semantic() {
                    if is_non_count_rc_hook_op(op)
                        || matches!(
                            op,
                            StandardOperation::NativeRcDowngrade
                                | StandardOperation::NativeWeakPtrEq
                                | StandardOperation::NativeWeakDrop
                                | StandardOperation::NativeRcWeakCount
                        )
                    {
                        continue;
                    }
                }
                let func_opt: Option<&Func> = existing_ssa_bodies
                    .get(name)
                    .map(VerifiedFunc::as_func)
                    .or_else(|| {
                        funcs
                            .get(name)
                            .and_then(|r| r.as_ref().ok().map(Borrow::borrow))
                    });
                let Some(func) = func_opt else {
                    if let Some((op, target)) = classify_rc_count_item_target(Some(item)) {
                        record_target(
                            item.jir.interns().map(|i| &i.types),
                            op,
                            Some(target),
                            &mut obs_handles,
                            &mut obs_pointees,
                            &mut raw_pointees,
                            &mut saturated_all,
                        );
                        continue;
                    }
                    let known_safe = crate::analysis::heap::is_dead_native_hook_item(cx.heap, item)
                        || crate::analysis::heap::native_vec_drop_glue_elem(cx.heap, item)
                            .is_some()
                        || matches!(
                            item.synthesized,
                            Some(SynthesizedItem::AllocShim {
                                body: AllocShimBody::Empty | AllocShimBody::Runtime { .. },
                                ..
                            })
                        )
                        || (item.jir.semantic() == Some(BodySemantic::PanicImpl)
                            && item.refs.is_empty());
                    if !known_safe {
                        return fail_closed();
                    }
                    continue;
                };
                let Some(interns) = item.jir.interns() else {
                    return fail_closed();
                };
                if is_pure_ephemeral_dyn_rc_ptr_eq_fn(func, interns, std_crate_ids) {
                    continue;
                }
                let types = &interns.types;
                let ephemeral_ptr_eq = find_ephemeral_ptr_eq_weak_ops_wide(func, types);

                // Any non-ephemeral local `Cell` holding a constructible `Weak<T, Global>` marks
                // `Weak<T, Global>`. Unconstructed `Weak<T, Global>` cells (e.g. dead/unreachable
                // branches or `Option<Weak<T>>` that is never `Some`) have no runtime instances.
                for (ci, cell) in func.cells.iter().enumerate() {
                    let cid = CellId(ci as u32);
                    if !ephemeral_ptr_eq.elided_weak_cells.contains(&cid)
                        && crate::analysis::heap::is_global_weak_ty(types, cell.ty)
                        && constructed_weaks.is_weak_constructed(types, cell.ty, std_crate_ids)
                    {
                        obs_handles.insert(cell.ty);
                    }
                }

                let cfg_live = super::audit::cfg_reachable_blocks(func);
                for (bi, block) in func.blocks.iter().enumerate() {
                    if !cfg_live[bi] {
                        continue;
                    }
                    for (op_idx, op) in block.all_ops().enumerate() {
                        let is_ephemeral_op = ephemeral_ptr_eq.elided_ops.contains(&(bi, op_idx));
                        if !is_ephemeral_op {
                            if let Some(res) = op.result {
                                if !ephemeral_ptr_eq.elided_weak_vals.contains(&res) {
                                    if let Some(rty) = func.ty(res) {
                                        if crate::analysis::heap::is_global_weak_ty(types, rty)
                                            && constructed_weaks.is_weak_constructed(
                                                types,
                                                rty,
                                                std_crate_ids,
                                            )
                                        {
                                            obs_handles.insert(rty);
                                        }
                                    }
                                }
                            }
                        }
                        match &op.kind {
                            OpKind::Call {
                                callee,
                                args,
                                semantic,
                                ..
                            } => {
                                if let CallSemantic::Standard(std_op) = *semantic {
                                    if !is_ephemeral_op && is_rc_count_observing_std_op(std_op) {
                                        let target = classify_rc_count_call_target(
                                            func, types, op.result, std_op, args,
                                        );
                                        let unconstructed_dead_weak_op = matches!(
                                            std_op,
                                            StandardOperation::NativeWeakDrop
                                                | StandardOperation::NativeRcWeakCount
                                        ) && matches!(
                                            target,
                                            Some(crate::analysis::heap::NativeRcHookTarget::Handle(
                                                h
                                            )) if !constructed_weaks.is_weak_constructed(
                                                types,
                                                h,
                                                std_crate_ids
                                            )
                                        );
                                        if !unconstructed_dead_weak_op {
                                            record_target(
                                                Some(types),
                                                std_op,
                                                target,
                                                &mut obs_handles,
                                                &mut obs_pointees,
                                                &mut raw_pointees,
                                                &mut saturated_all,
                                            );
                                        }
                                    }
                                    if std_op == StandardOperation::NativeRcDowncastUnchecked {
                                        if let (Some(src_ty), Some(res_ty)) = (
                                            args.first().and_then(|&a| func.ty(a)),
                                            op.result.and_then(|r| func.ty(r)),
                                        ) {
                                            equiv_edges.insert((src_ty, res_ty));
                                        }
                                    }
                                } else if let RCallee::Direct { link_name, .. } = callee {
                                    if !is_ephemeral_op {
                                        if let Some(sym) = interns.str(*link_name) {
                                            if let Some((std_op, target)) =
                                                classify_rc_count_item_target(table.get(sym))
                                            {
                                                let unconstructed_dead_weak_op = matches!(
                                                    std_op,
                                                    StandardOperation::NativeWeakDrop
                                                        | StandardOperation::NativeRcWeakCount
                                                ) && matches!(
                                                    target,
                                                    crate::analysis::heap::NativeRcHookTarget::Handle(
                                                        h
                                                    ) if !constructed_weaks.is_weak_constructed(
                                                        types,
                                                        h,
                                                        std_crate_ids
                                                    )
                                                );
                                                if !unconstructed_dead_weak_op {
                                                    record_target(
                                                        Some(types),
                                                        std_op,
                                                        Some(target),
                                                        &mut obs_handles,
                                                        &mut obs_pointees,
                                                        &mut raw_pointees,
                                                        &mut saturated_all,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                                if let CallSemantic::Host(payload) = semantic {
                                    if !host_payload_cannot_forge_dyn_local(interns, payload) {
                                        for ty in args
                                            .iter()
                                            .filter_map(|&a| func.ty(a))
                                            .chain(op.result.and_then(|r| func.ty(r)))
                                        {
                                            collect_rc_or_inner_mentioned(
                                                types,
                                                ty,
                                                std_crate_ids,
                                                &mut obs_handles,
                                                &mut obs_inners,
                                            );
                                        }
                                    }
                                }
                                let is_external_call = match callee {
                                    RCallee::Runtime { sysroot: false, .. } => true,
                                    RCallee::Foreign { symbol, .. } => {
                                        !interns.str(*symbol).is_some_and(|s| {
                                            crate::analysis::ptr_world::is_raw_alloc_shim_name(s)
                                                || s.contains("__rust_no_alloc_shim_is_unstable")
                                                || s.contains("__rust_alloc_error_handler")
                                                || table.get(s).is_some_and(|it| {
                                                    it.kind == ItemKind::Fn && live.contains(s)
                                                })
                                        })
                                    }
                                    RCallee::Direct { .. }
                                    | RCallee::Indirect { .. }
                                    | RCallee::Virtual { .. }
                                    | RCallee::Runtime { sysroot: true, .. }
                                    | RCallee::Nop => false,
                                };
                                if is_external_call {
                                    for ty in args
                                        .iter()
                                        .filter_map(|&a| func.ty(a))
                                        .chain(op.result.and_then(|r| func.ty(r)))
                                    {
                                        collect_rc_or_inner_mentioned(
                                            types,
                                            ty,
                                            std_crate_ids,
                                            &mut obs_handles,
                                            &mut obs_inners,
                                        );
                                    }
                                }
                            }
                            OpKind::Host { payload, args } => {
                                if !host_payload_cannot_forge_dyn_local(interns, payload) {
                                    for ty in args
                                        .iter()
                                        .filter_map(|&a| func.ty(a))
                                        .chain(op.result.and_then(|r| func.ty(r)))
                                    {
                                        collect_rc_or_inner_mentioned(
                                            types,
                                            ty,
                                            std_crate_ids,
                                            &mut obs_handles,
                                            &mut obs_inners,
                                        );
                                    }
                                }
                            }
                            OpKind::Aggregate { ty, .. } => {
                                if crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                                    types,
                                    *ty,
                                    std_crate_ids,
                                )
                                .is_some()
                                {
                                    obs_handles.insert(*ty);
                                }
                                let p = types.peeled(*ty);
                                if crate::analysis::heap::native_rc::is_rc_or_arc_inner_ty(
                                    types,
                                    p,
                                    std_crate_ids,
                                ) {
                                    obs_inners.insert(p);
                                }
                            }
                            OpKind::Field { base, .. } | OpKind::SetField { base, .. } => {
                                if let Some(bty) = func.ty(*base) {
                                    if crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                                        types,
                                        bty,
                                        std_crate_ids,
                                    )
                                    .is_some()
                                    {
                                        obs_handles.insert(bty);
                                    }
                                    let p = types.peeled(bty);
                                    if crate::analysis::heap::native_rc::is_rc_or_arc_inner_ty(
                                        types,
                                        p,
                                        std_crate_ids,
                                    ) {
                                        obs_inners.insert(p);
                                    }
                                }
                            }
                            OpKind::BorrowView { root, path, .. }
                            | OpKind::RawView { root, path, .. } => {
                                let is_raw = matches!(&op.kind, OpKind::RawView { .. });
                                let root_ty = match root {
                                    Root::Value(v) => func.ty(*v),
                                    Root::Cell(c) => func.cells.get(*c).map(|cell| cell.ty),
                                };
                                if let Some(mut cur) = root_ty {
                                    for proj in path {
                                        if matches!(proj, Proj::Field { .. }) {
                                            if crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                                                types,
                                                cur,
                                                std_crate_ids,
                                            )
                                            .is_some()
                                            {
                                                obs_handles.insert(cur);
                                            }
                                            let p = types.peeled(cur);
                                            if crate::analysis::heap::native_rc::is_rc_or_arc_inner_ty(
                                                types,
                                                p,
                                                std_crate_ids,
                                            ) {
                                                obs_inners.insert(p);
                                            }
                                        }
                                        let Some(next) = step_proj_ty_discover(types, cur, proj)
                                        else {
                                            break;
                                        };
                                        cur = next;
                                    }
                                    if is_raw {
                                        if crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                                            types,
                                            cur,
                                            std_crate_ids,
                                        )
                                        .is_some()
                                        {
                                            obs_handles.insert(cur);
                                        }
                                        let p = types.peeled(cur);
                                        if crate::analysis::heap::native_rc::is_rc_or_arc_inner_ty(
                                            types,
                                            p,
                                            std_crate_ids,
                                        ) {
                                            obs_inners.insert(p);
                                        }
                                    }
                                }
                            }
                            OpKind::Cast { kind, v, from, to } => match kind {
                                CastKind::PointerCoercion | CastKind::DynUpcast { .. } => {
                                    if let Some(TypeKind::FnDef {
                                        instance: Some(inst),
                                        ..
                                    }) = types.get(types.peeled(*from)).map(|d| &d.kind)
                                    {
                                        if let Some(sym) = interns.str(inst.link_name) {
                                            if let Some((op, target)) =
                                                classify_rc_count_item_target(table.get(sym))
                                            {
                                                record_target(
                                                    Some(types),
                                                    op,
                                                    Some(target),
                                                    &mut obs_handles,
                                                    &mut obs_pointees,
                                                    &mut raw_pointees,
                                                    &mut saturated_all,
                                                );
                                            }
                                        }
                                    }
                                    let from_rc_ty =
                                        crate::analysis::heap::native_rc::peel_transparent_to_rc_or_weak(
                                            types,
                                            *from,
                                            std_crate_ids,
                                        );
                                    let to_rc_ty =
                                        crate::analysis::heap::native_rc::peel_transparent_to_rc_or_weak(
                                            types,
                                            *to,
                                            std_crate_ids,
                                        );
                                    let from_rc =
                                        crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                                            types,
                                            from_rc_ty,
                                            std_crate_ids,
                                        )
                                        .is_some();
                                    let to_rc =
                                        crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                                            types,
                                            to_rc_ty,
                                            std_crate_ids,
                                        )
                                        .is_some();
                                    if from_rc && to_rc {
                                        equiv_edges.insert((from_rc_ty, to_rc_ty));
                                    } else if from_rc {
                                        obs_handles.insert(from_rc_ty);
                                    } else if to_rc {
                                        obs_handles.insert(to_rc_ty);
                                    } else if let (Some(fp), Some(tp)) =
                                        (extract_raw_pt(types, *from), extract_raw_pt(types, *to))
                                    {
                                        let p_fp = types.peeled(fp);
                                        let p_tp = types.peeled(tp);
                                        if p_fp != p_tp {
                                            raw_ptr_cast_edges.insert((p_fp, p_tp));
                                        }
                                        if crate::analysis::heap::native_rc::is_rc_or_arc_inner_ty(
                                            types,
                                            p_tp,
                                            std_crate_ids,
                                        ) {
                                            obs_inners.insert(p_tp);
                                        }
                                    }
                                }
                                CastKind::PtrToPtr => {
                                    let fp = extract_raw_pt(types, *from);
                                    let tp = extract_raw_pt(types, *to);
                                    if let (Some(fpt), Some(tpt)) = (fp, tp) {
                                        let p_fpt = types.peeled(fpt);
                                        let p_tpt = types.peeled(tpt);
                                        if p_fpt != p_tpt {
                                            raw_ptr_cast_edges.insert((p_fpt, p_tpt));
                                        }
                                        let is_auth_any_downcast = matches!(
                                            types.get(p_fpt).map(|d| &d.kind),
                                            Some(TypeKind::Dynamic {
                                                principal: Some(key),
                                                ..
                                            }) if authenticated_any_principals.contains(&key.def)
                                        ) && crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                                            types,
                                            tpt,
                                            std_crate_ids,
                                        )
                                        .is_none()
                                            && !crate::analysis::heap::native_rc::is_rc_or_arc_inner_ty(
                                                types,
                                                p_tpt,
                                                std_crate_ids,
                                            );
                                        let same_or_maybe_uninit =
                                            is_same_pointee_discover(types, fpt, tpt);
                                        let harmless_zst_target = types.is_zst(p_tpt);
                                        let harmless_u8_dealloc = types.byte_element(types.peeled(
                                            unwrap_seq_and_maybe_uninit_discover(types, tpt),
                                        ))
                                            && super::audit::u8_ptr_only_flows_to_dealloc(
                                                func, interns, op.result,
                                            );
                                        let alloc_backing_u8 =
                                            is_alloc_backing_discover(item, interns)
                                                && (types.byte_element(types.peeled(
                                                    unwrap_seq_and_maybe_uninit_discover(
                                                        types, fpt,
                                                    ),
                                                )) || types.byte_element(types.peeled(
                                                    unwrap_seq_and_maybe_uninit_discover(
                                                        types, tpt,
                                                    ),
                                                )));
                                        let repr_c_prefix = !crate::analysis::heap::native_rc::is_rc_or_arc_inner_ty(
                                            types,
                                            p_fpt,
                                            std_crate_ids,
                                        ) && !crate::analysis::heap::native_rc::is_rc_or_arc_inner_ty(
                                            types,
                                            p_tpt,
                                            std_crate_ids,
                                        ) && super::audit::is_repr_c_struct_prefix_pair(
                                            types, fpt, tpt,
                                        );
                                        if !is_auth_any_downcast
                                            && !same_or_maybe_uninit
                                            && !repr_c_prefix
                                            && !harmless_zst_target
                                            && !harmless_u8_dealloc
                                            && !alloc_backing_u8
                                        {
                                            collect_rc_or_inner_mentioned(
                                                types,
                                                *from,
                                                std_crate_ids,
                                                &mut obs_handles,
                                                &mut obs_inners,
                                            );
                                            collect_rc_or_inner_mentioned(
                                                types,
                                                *to,
                                                std_crate_ids,
                                                &mut obs_handles,
                                                &mut obs_inners,
                                            );
                                        }
                                    } else {
                                        collect_rc_or_inner_mentioned(
                                            types,
                                            *from,
                                            std_crate_ids,
                                            &mut obs_handles,
                                            &mut obs_inners,
                                        );
                                        collect_rc_or_inner_mentioned(
                                            types,
                                            *to,
                                            std_crate_ids,
                                            &mut obs_handles,
                                            &mut obs_inners,
                                        );
                                    }
                                }
                                CastKind::Transmute => {
                                    let ptr_to_int = matches!(
                                        types
                                            .get(super::audit::peel_pattern_ty(types, *to))
                                            .map(|d| &d.kind),
                                        Some(TypeKind::Integer { .. })
                                    ) && crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                                        types,
                                        *from,
                                        std_crate_ids,
                                    )
                                    .is_none()
                                        && super::audit::ptr_or_niche_option_elem(types, *from)
                                            .is_some_and(|(e, _)| {
                                                !crate::analysis::heap::native_rc::is_rc_or_arc_inner_ty(
                                                    types,
                                                    types.peeled(e),
                                                    std_crate_ids,
                                                )
                                            });
                                    let dangling_int_to_raw_ptr =
                                        super::audit::is_int_or_numeric_enum_ty(types, *from)
                                            && matches!(
                                                types
                                                    .get(super::audit::peel_pattern_ty(types, *to))
                                                    .map(|d| &d.kind),
                                                Some(TypeKind::RawPointer { pointee, .. })
                                                    if types
                                                        .get(*pointee)
                                                        .is_some_and(|d| d.layout.is_sized())
                                                        && !crate::analysis::heap::native_rc::is_rc_or_arc_inner_ty(
                                                            types,
                                                            types.peeled(*pointee),
                                                            std_crate_ids,
                                                        )
                                            )
                                            && super::audit::is_provenance_free_int(
                                                func, types, *v,
                                            );
                                    if let Some(tpt) = extract_raw_pt(types, *to) {
                                        if let Some(fpt) = extract_raw_pt(types, *from) {
                                            let p_fpt = types.peeled(fpt);
                                            let p_tpt = types.peeled(tpt);
                                            if p_fpt != p_tpt {
                                                raw_ptr_cast_edges.insert((p_fpt, p_tpt));
                                            }
                                        } else if !dangling_int_to_raw_ptr {
                                            raw_int_to_ptr_pointees.insert(types.peeled(tpt));
                                        }
                                    }
                                    if !is_identity_or_maybe_uninit_transmute_discover(
                                        types, *from, *to,
                                    ) && !ptr_to_int
                                        && !dangling_int_to_raw_ptr
                                    {
                                        collect_rc_or_inner_mentioned(
                                            types,
                                            *from,
                                            std_crate_ids,
                                            &mut obs_handles,
                                            &mut obs_inners,
                                        );
                                        collect_rc_or_inner_mentioned(
                                            types,
                                            *to,
                                            std_crate_ids,
                                            &mut obs_handles,
                                            &mut obs_inners,
                                        );
                                    }
                                }
                                CastKind::PointerWithExposedProvenance => {
                                    if let Some(tpt) = extract_raw_pt(types, *to) {
                                        raw_int_to_ptr_pointees.insert(types.peeled(tpt));
                                    }
                                    collect_rc_or_inner_mentioned(
                                        types,
                                        *to,
                                        std_crate_ids,
                                        &mut obs_handles,
                                        &mut obs_inners,
                                    );
                                }
                                CastKind::PointerExposeProvenance
                                | CastKind::Subtype
                                | CastKind::IntToInt
                                | CastKind::FloatToInt
                                | CastKind::FloatToFloat
                                | CastKind::IntToFloat
                                | CastKind::FnPtrToPtr => {}
                            },
                            OpKind::Intrinsic {
                                name: iname,
                                types: ity,
                                ..
                            } => {
                                let iname_str = interns.str(*iname).unwrap_or("");
                                if matches!(iname_str, "transmute" | "transmute_unchecked") {
                                    if ity.len() >= 2 {
                                        if let Some(tpt) = extract_raw_pt(types, ity[1]) {
                                            if let Some(fpt) = extract_raw_pt(types, ity[0]) {
                                                let p_fpt = types.peeled(fpt);
                                                let p_tpt = types.peeled(tpt);
                                                if p_fpt != p_tpt {
                                                    raw_ptr_cast_edges.insert((p_fpt, p_tpt));
                                                }
                                            } else {
                                                raw_int_to_ptr_pointees.insert(types.peeled(tpt));
                                            }
                                        }
                                        if !is_identity_or_maybe_uninit_transmute_discover(
                                            types, ity[0], ity[1],
                                        ) {
                                            for &t in ity {
                                                collect_rc_or_inner_mentioned(
                                                    types,
                                                    t,
                                                    std_crate_ids,
                                                    &mut obs_handles,
                                                    &mut obs_inners,
                                                );
                                            }
                                        }
                                    } else {
                                        for &t in ity {
                                            collect_rc_or_inner_mentioned(
                                                types,
                                                t,
                                                std_crate_ids,
                                                &mut obs_handles,
                                                &mut obs_inners,
                                            );
                                        }
                                    }
                                } else if matches!(
                                    iname_str,
                                    "write_bytes"
                                        | "volatile_set_memory"
                                        | "zeroed"
                                        | "compare_bytes"
                                        | "raw_eq"
                                        | "aggregate_raw_ptr"
                                ) {
                                    for &t in ity {
                                        collect_rc_or_inner_mentioned(
                                            types,
                                            t,
                                            std_crate_ids,
                                            &mut obs_handles,
                                            &mut obs_inners,
                                        );
                                    }
                                }
                            }
                            OpKind::Const(tree) => {
                                crate::analysis::std_index::visit_const_fn_names(
                                    tree,
                                    interns,
                                    &mut |sym| {
                                        if let Some((std_op, target)) =
                                            classify_rc_count_item_target(table.get(sym))
                                        {
                                            record_target(
                                                Some(types),
                                                std_op,
                                                Some(target),
                                                &mut obs_handles,
                                                &mut obs_pointees,
                                                &mut raw_pointees,
                                                &mut saturated_all,
                                            );
                                        }
                                    },
                                );
                            }
                            OpKind::NativeRc(rc) => {
                                use mires_jir_ssa::repr::NativeRcAction as A;
                                if let A::DowncastUnchecked { target_rc_ty, .. } = rc.action {
                                    if let Some(h) = rc.meta.handle_ty {
                                        equiv_edges.insert((h, target_rc_ty));
                                    }
                                }
                                if !rc.action.allowed_in_count_free()
                                    || matches!(rc.action, A::IntoRaw { .. })
                                {
                                    if let Some(h) = rc.meta.handle_ty {
                                        obs_handles.insert(h);
                                    }
                                    let peeled_pt = types.peeled(rc.meta.pointee_ty);
                                    obs_pointees.insert(rc.meta.pointee_ty);
                                    obs_pointees.insert(peeled_pt);
                                    if matches!(
                                        rc.action,
                                        A::FromRaw { .. }
                                            | A::WeakFromRaw { .. }
                                            | A::IncStrong { .. }
                                            | A::DecStrong { .. }
                                    ) {
                                        if matches!(
                                            types.get(peeled_pt).map(|d| &d.kind),
                                            Some(TypeKind::Dynamic { .. })
                                        ) {
                                            saturated_all = true;
                                        } else {
                                            raw_pointees.insert(rc.meta.pointee_ty);
                                            raw_pointees.insert(peeled_pt);
                                        }
                                    }
                                }
                            }
                            OpKind::Copy(_)
                            | OpKind::Move(_)
                            | OpKind::Repeat { .. }
                            | OpKind::Discriminant(_)
                            | OpKind::SetDiscriminant { .. }
                            | OpKind::CellAlloc(_)
                            | OpKind::CellLoad(_)
                            | OpKind::CellStore { .. }
                            | OpKind::SliceView { .. }
                            | OpKind::Deref(_)
                            | OpKind::StoreThrough { .. }
                            | OpKind::Binary { .. }
                            | OpKind::Unary { .. }
                            | OpKind::Drop { .. }
                            | OpKind::Assert { .. }
                            | OpKind::SpillRead(_)
                            | OpKind::SpillWrite { .. }
                            | OpKind::NativeMap(_)
                            | OpKind::NativeVec(_)
                            | OpKind::SoaVec(_)
                            | OpKind::VtableEq { .. } => {}
                        }
                    }
                }
            }
            ItemKind::Alloc | ItemKind::Const => {}
        }
    }

    if saturated_all {
        return fail_closed();
    }

    // 4. Close observed handles symmetrically across coercion edges, `RcInner`/`ArcInner`
    //    adjacency, and backward raw-pointer cast chains from raw-recovery pointees.
    for (a, b) in equiv_edges {
        family_adj.entry(a).or_default().insert(b);
        family_adj.entry(b).or_default().insert(a);
    }
    if !raw_pointees.is_empty() {
        let mut rev_cast: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
        for (from_pt, to_pt) in raw_ptr_cast_edges {
            rev_cast.entry(to_pt).or_default().insert(from_pt);
        }
        let mut pt_queue: VecDeque<TypeId> = raw_pointees.iter().copied().collect();
        let mut closed_raw_pts: BTreeSet<TypeId> = raw_pointees;
        while let Some(pt) = pt_queue.pop_front() {
            if raw_int_to_ptr_pointees.contains(&pt) {
                return fail_closed();
            }
            obs_pointees.insert(pt);
            if let Some(prevs) = rev_cast.get(&pt) {
                for &prev in prevs {
                    if closed_raw_pts.insert(prev) {
                        pt_queue.push_back(prev);
                    }
                }
            }
        }
    }

    let mut closed: BTreeSet<TypeId> = BTreeSet::new();
    let mut queue: VecDeque<TypeId> = VecDeque::new();
    for ty in obs_handles.into_iter().chain(obs_inners) {
        if closed.insert(ty) {
            queue.push_back(ty);
        }
    }
    for pt in obs_pointees {
        if let Some(handles) = handles_by_pointee.get(&pt) {
            for &h in handles {
                if closed.insert(h) {
                    queue.push_back(h);
                }
            }
        }
    }
    while let Some(cur) = queue.pop_front() {
        if let Some(neighbors) = family_adj.get(&cur) {
            for &next in neighbors {
                if closed.insert(next) {
                    queue.push_back(next);
                }
            }
        }
    }
    let handles: BTreeSet<TypeId> = closed
        .into_iter()
        .filter(|ty| !known_inners.contains(ty))
        .collect();
    LocalCountObservedRc {
        all: false,
        handles,
    }
}

#[cfg(test)]
mod intrusive_compact_enum_tests {
    use super::*;
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::types::{
        EnumMeta, EnumTagLayout, FieldDescriptor, JsFacts, JsShape, LayoutFacts, NominalAbi,
        SpecializedEnumRepr, TypeDescriptor, VariantDescriptor, WireEnumRepr,
    };

    fn mk_u32(table: &mut TypeTable, id: TypeId) {
        let mut d = TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: JsShape::Plain,
                is_freeze: false,
            },
        };
        d.js.shape = JsShape::Int(mires_object::jir::types::IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        table.insert(d);
    }

    fn mk_int_tag_enum(
        interns: &mut Interns,
        id: TypeId,
        variants: Vec<(&str, Vec<(&str, TypeId)>)>,
    ) {
        let mut vdescs = Vec::with_capacity(variants.len());
        for (vi, (vname, fields)) in variants.into_iter().enumerate() {
            let vname = interns.intern_str(vname);
            let mut fdescs = Vec::with_capacity(fields.len());
            for (fi, (fname, fty)) in fields.into_iter().enumerate() {
                let fname = interns.intern_str(fname);
                fdescs.push(FieldDescriptor {
                    key: FieldKey::Name(fname),
                    ty: fty,
                    offset: (fi as u64 + 1) * 4,
                });
            }
            vdescs.push(VariantDescriptor {
                name: vname,
                fields: IndexVec::from(fdescs),
                logical_discr: vi as i128,
            });
        }
        let desc = TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: mires_object::jir::semantic::DefinitionId {
                    crate_id: 7,
                    local_hash: id.0 as u64,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vdescs),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                is_freeze: false,
            },
        };
        interns.types.insert(desc);
        interns
            .types
            .set_specialized_enum_repr(id, SpecializedEnumRepr::IntTag { fieldless: false });
    }

    #[test]
    fn intrusive_rc_compact_per_variant_enum_is_readonly_and_fails_closed_on_mut_ops_or_rc_key() {
        let mut interns = Interns::new();
        let t_u32 = TypeId(1);
        let t_compact = TypeId(2);
        let t_uniform = TypeId(3);
        let t_bad_rc_key = TypeId(4);
        mk_u32(&mut interns.types, t_u32);

        // 5-variant compact per-variant enum (6 union keys, max 2 per variant).
        mk_int_tag_enum(
            &mut interns,
            t_compact,
            vec![
                ("Empty", vec![]),
                ("Value", vec![("key_hash", t_u32), ("entry", t_u32)]),
                ("Bitmap", vec![("bitmap", t_u32), ("nodes", t_u32)]),
                ("Array", vec![("count", t_u32), ("nodes", t_u32)]),
                ("Collision", vec![("key_hash", t_u32), ("entries", t_u32)]),
            ],
        );
        // 2-variant uniform enum.
        mk_int_tag_enum(
            &mut interns,
            t_uniform,
            vec![("A", vec![("x", t_u32)]), ("B", vec![("y", t_u32)])],
        );
        // 5-variant compact enum containing a literal `$rc` field -> must fail closed (`None`).
        mk_int_tag_enum(
            &mut interns,
            t_bad_rc_key,
            vec![
                ("Empty", vec![]),
                ("Value", vec![("$rc", t_u32), ("entry", t_u32)]),
                ("Bitmap", vec![("bitmap", t_u32), ("nodes", t_u32)]),
                ("Array", vec![("count", t_u32), ("nodes", t_u32)]),
                ("Collision", vec![("key_hash", t_u32), ("entries", t_u32)]),
            ],
        );

        let heap = crate::analysis::heap::HeapPlan::test_unregistered();
        assert!(matches!(
            crate::lower::js::value::int_tag_shape(&interns.types, &interns, t_compact),
            Some(crate::lower::js::value::IntTagShape::CompactPerVariant { .. })
        ));
        assert!(matches!(
            crate::lower::js::value::int_tag_shape(&interns.types, &interns, t_uniform),
            Some(crate::lower::js::value::IntTagShape::Uniform(_))
        ));

        let compact_support =
            intrusive_rc_payload_support(&interns.types, &interns, t_compact, &heap);
        assert_eq!(compact_support, IntrusivePayloadSupport::Full);
        for allowed_op in [
            RcOpKind::New,
            RcOpKind::Clone,
            RcOpKind::Deref,
            RcOpKind::GetMut,
            RcOpKind::MakeMut,
            RcOpKind::Drop,
            RcOpKind::DropGlue,
            RcOpKind::SameAlloc,
            RcOpKind::PtrEq,
            RcOpKind::StrongCount,
        ] {
            assert!(
                !is_intrusive_disqualifying_rc_op(allowed_op, compact_support),
                "compact per-variant Rc<{allowed_op:?}> must allow intrusive $rc"
            );
        }
        for blocked_op in [RcOpKind::TryUnwrap, RcOpKind::FromBox] {
            assert!(
                is_intrusive_disqualifying_rc_op(blocked_op, compact_support),
                "compact per-variant Rc<{blocked_op:?}> must fail closed (disqualify intrusive $rc)"
            );
        }

        let uniform_support =
            intrusive_rc_payload_support(&interns.types, &interns, t_uniform, &heap);
        assert_eq!(uniform_support, IntrusivePayloadSupport::Full);
        assert!(!is_intrusive_disqualifying_rc_op(
            RcOpKind::GetMut,
            uniform_support
        ));
        assert!(!is_intrusive_disqualifying_rc_op(
            RcOpKind::MakeMut,
            uniform_support
        ));
        assert!(is_intrusive_disqualifying_rc_op(
            RcOpKind::TryUnwrap,
            uniform_support
        ));

        assert_eq!(
            intrusive_rc_payload_support(&interns.types, &interns, t_bad_rc_key, &heap),
            IntrusivePayloadSupport::None,
            "compact enum with literal $rc field must fail closed"
        );

        // 16-field plain struct (> 12 keys) qualifies as ReadOnly intrusive $rc: allows
        // read-only Rc ops while disqualifying intrusive $rc on GetMut / MakeMut / TryUnwrap.
        let t_wide_struct = TypeId(5);
        let mut wide_fields = Vec::with_capacity(16);
        for fi in 0..16u32 {
            let fname = interns.intern_str(&format!("f{fi}"));
            wide_fields.push(FieldDescriptor {
                key: FieldKey::Name(fname),
                ty: t_u32,
                offset: u64::from(fi) * 4,
            });
        }
        let wide_name = interns.intern_str("WideStruct");
        interns.types.insert(TypeDescriptor {
            id: t_wide_struct,
            name: None,
            kind: TypeKind::Adt {
                def: mires_object::jir::semantic::DefinitionId {
                    crate_id: 7,
                    local_hash: 5,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: wide_name,
                    fields: IndexVec::from(wide_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(64, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_wide_struct,
                byte_element: false,
                shape: JsShape::Plain,
                is_freeze: false,
            },
        });
        let wide_support =
            intrusive_rc_payload_support(&interns.types, &interns, t_wide_struct, &heap);
        assert_eq!(wide_support, IntrusivePayloadSupport::ReadOnly);
        for allowed_op in [
            RcOpKind::New,
            RcOpKind::Clone,
            RcOpKind::Deref,
            RcOpKind::Drop,
            RcOpKind::DropGlue,
            RcOpKind::SameAlloc,
            RcOpKind::PtrEq,
            RcOpKind::StrongCount,
        ] {
            assert!(
                !is_intrusive_disqualifying_rc_op(allowed_op, wide_support),
                "wide struct Rc<{allowed_op:?}> must allow ReadOnly intrusive $rc"
            );
        }
        for blocked_op in [
            RcOpKind::GetMut,
            RcOpKind::MakeMut,
            RcOpKind::TryUnwrap,
            RcOpKind::FromBox,
        ] {
            assert!(
                is_intrusive_disqualifying_rc_op(blocked_op, wide_support),
                "wide struct Rc<{blocked_op:?}> must disqualify ReadOnly intrusive $rc"
            );
        }
    }
}
