//! Per-type universal GC-native `Rc<T, Global>` / `Arc<T, Global>` / `Weak<T, Global>`
//! classification, hook-target extraction, drop-glue forwarding, and layout-escape audit.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::ControlFlow;

use mires_jir_ssa::repr::{
    CellId, Func, NativeRcAction, NativeRcOp, OpKind, RCallee, Root, ValueId,
};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BodySemantic, CallSemantic, CastKind, ConstTree, DropGlue, HostPayload, Signature,
    StandardOperation,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumTagLayout, FieldKey, IntWidth, IteratorIdentity,
    NominalAbi, PinnedBoundary, RepresentationCandidate, StructBoundaryKind, StructCandidate,
    TypeId, TypeKind, TypeTable, VariantIdx,
};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::reachable_blocks;
use crate::item::{JsName, LinkItem};

use super::{item_std_op, peel_ptr_pointee, walk_place_fields, HeapPlan, TrackedSet};

/// Parses an optional raw `MIRES_NATIVE_RC` value (`0`/`false`/`no`/`off` disables; unset or
/// truthy enables).
#[cfg(test)]
pub(crate) fn parse_native_rc_env(raw: Option<&str>) -> bool {
    let Some(raw) = raw else {
        return true;
    };
    crate::env::parse_env_bool(raw.trim()).unwrap_or(true)
}

/// Per-link `MIRES_NATIVE_RC` kill-switch (enabled by default; `MIRES_NATIVE_RC=0` disables).
pub(crate) fn native_rc_env_enabled() -> bool {
    crate::env::read_bool_knob(crate::env::EnvKnob::NativeRc) != Some(false)
}

/// Opt-in `MIRES_NATIVE_RC_DEBUG=1` diagnostic trace logging every disqualified
/// `(item, reason, ty)` and closure propagation summary to `stderr`.
pub(super) fn native_rc_debug_enabled() -> bool {
    crate::env::knob_enabled(crate::env::EnvKnob::NativeRcDebug)
}

fn fmt_ty_label(ty: TypeId, table: &TypeTable, interns: Option<&Interns>) -> String {
    let name = interns
        .and_then(|i| table.get(ty).and_then(|d| d.name).and_then(|s| i.str(s)))
        .unwrap_or("<anon>");
    format!("{ty:?}({name})")
}

fn log_native_rc_disq(
    item_name: &str,
    reason: &str,
    ty: TypeId,
    table: &TypeTable,
    interns: Option<&Interns>,
) {
    if native_rc_debug_enabled() {
        eprintln!(
            "[native-rc.disq] item={item_name} reason={reason} ty={}",
            fmt_ty_label(ty, table, interns)
        );
    }
}

/// Catalog entry describing one global `Rc<T, Global>` / `Arc<T, Global>` / `Weak<T, Global>`
/// handle discovered in a `TypeTable`, used identically by monolithic and ThinLTO partition
/// closure solving without needing to decode sibling `TypeTable`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "compact wire-matched per-handle catalog flags for monolithic and ThinLTO NativeRc closure"
)]
pub(super) struct RcFamilyEntry {
    pub(super) handle_ty: TypeId,
    pub(super) pointee_ty: TypeId,
    pub(super) peeled_pointee_ty: TypeId,
    pub(super) inner_ty: Option<TypeId>,
    pub(super) elig_non_fat: bool,
    pub(super) elig_fat: bool,
    pub(super) is_dyn_pointee: bool,
    /// Structural eligibility of `pointee_ty` for intrusive `NativeRc { $rc, $wc, ...fields }`.
    pub(super) intrusive_payload_elig: bool,
    /// Whether `pointee_ty` (or its peeled target) declares custom `impl Drop` (`has_own_drop`).
    pub(super) pointee_has_own_drop: bool,
}

impl RcFamilyEntry {
    #[inline]
    pub(super) const fn is_eligible(self, fat_str: bool) -> bool {
        if fat_str {
            self.elig_fat
        } else {
            self.elig_non_fat
        }
    }
}

/// Whole-program per-`Rc`/`Arc`/`Weak`-family optimization facts for active `NativeRc` types.
///
/// Both sets use [`TrackedSet::All`] as their fail-closed default:
/// - `raw_map_handles`: `Rc`/`Arc`/`Weak` handle types whose family can reach raw-pointer recovery
///   (`Rc::from_raw`, `Rc::increment_strong_count`, `Rc::decrement_strong_count`,
///   `Weak::from_raw`). When absent, `as_ptr` / `into_raw` elide `__rt.rc_raw_map().set(...)`.
/// - `count_observed_handles`: `Rc`/`Arc`/`Weak` handle types whose family can observe strong/weak
///   refcounts or `Weak` liveness (`strong_count`, `weak_count`, `is_unique`, `get_mut*`,
///   `make_mut`, `detach_weak`, `try_unwrap`/`try_take`, `downgrade`, `new_cyclic*`, `from_raw`,
///   `inc_strong`, `dec_strong`, or any `Weak` op). Always a superset of `raw_map_handles`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NativeRcPlan {
    pub(crate) raw_map_handles: TrackedSet<TypeId>,
    pub(crate) count_observed_handles: TrackedSet<TypeId>,
    /// Whole-program set of pointee `T` (and `peeled(T)`) types for which at least one global
    /// `Rc<T>`/`Arc<T>`/`Weak<T>` handle was disqualified from `NativeRc`. Enables cross-CGU
    /// `Rc::increment_strong_count`/`decrement_strong_count` and hook-reachability fail-closed
    /// checks even when the local CGU's `TypeTable` does not contain `Rc<T>`.
    pub(crate) disqualified_pointees: TrackedSet<TypeId>,
}

impl Default for NativeRcPlan {
    /// Conservative fail-closed default so synthetic `HeapPlanExt::default()` fixtures retain
    /// `_rc_raw` registration and drop obligations unless whole-program analysis proves elision.
    #[inline]
    fn default() -> Self {
        Self::conservative()
    }
}

impl NativeRcPlan {
    /// Conservative fail-closed plan (`All` raw-map and `All` count-observed).
    #[inline]
    pub(crate) const fn conservative() -> Self {
        Self {
            raw_map_handles: TrackedSet::all(),
            count_observed_handles: TrackedSet::all(),
            disqualified_pointees: TrackedSet::empty(),
        }
    }

    /// Clean plan with zero raw-map or count-observed families.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            raw_map_handles: TrackedSet::empty(),
            count_observed_handles: TrackedSet::empty(),
            disqualified_pointees: TrackedSet::empty(),
        }
    }

    /// Whether `handle_ty` (`Rc<T>`, `Arc<T>`, or `Weak<T>`) requires `__rt.rc_raw_map().set(...)`
    /// on `as_ptr` / `into_raw`.
    #[inline]
    pub(crate) fn needs_raw_map(&self, handle_ty: TypeId) -> bool {
        self.raw_map_handles.contains(&handle_ty)
    }

    /// Whether `handle_ty` (`Rc<T>`, `Arc<T>`, or `Weak<T>`) has any reachable count-observing or
    /// `Weak` operation.
    #[inline]
    pub(crate) fn is_count_observed(&self, handle_ty: TypeId) -> bool {
        self.count_observed_handles.contains(&handle_ty)
    }
}

impl HeapPlan {
    /// Whole-program per-family `NativeRc` optimization plan (`needs_raw_map` and
    /// `count_observed`). Fails closed (`None`) when `HeapPlanExt` is absent.
    #[inline]
    pub(crate) fn native_rc_plan(&self) -> Option<&NativeRcPlan> {
        self.ext().map(|e| &e.native_rc)
    }

    /// Whether `handle_ty` (`Rc<T>`, `Arc<T>`, or `Weak<T>`) requires `__rt.rc_raw_map().set(...)`
    /// when producing a raw pointer (`as_ptr` / `into_raw`).
    ///
    /// Fails closed (`true`) when `NativeRc` is disabled or [`NativeRcPlan`] is absent.
    #[inline]
    pub fn native_rc_needs_raw_map(&self, handle_ty: TypeId) -> bool {
        if !self.native_rc_enabled() {
            return true;
        }
        self.native_rc_plan()
            .is_none_or(|plan| plan.needs_raw_map(handle_ty))
    }

    /// Whether `handle_ty` (`Rc<T>`, `Arc<T>`, or `Weak<T>`) has any reachable refcount-observing
    /// or `Weak` operation.
    ///
    /// Fails closed (`true`) when `NativeRc` is disabled or [`NativeRcPlan`] is absent.
    #[inline]
    pub fn native_rc_is_count_observed(&self, handle_ty: TypeId) -> bool {
        if !self.native_rc_enabled() {
            return true;
        }
        self.native_rc_plan()
            .is_none_or(|plan| plan.is_count_observed(handle_ty))
    }
}

/// Property names reserved by mires runtime carriers, pointers, enums, or JS prototypes that
/// must never collide with an intrusive `NativeRc` payload struct field.
const RESERVED_INTRUSIVE_RC_KEYS: &[&str] = &[
    "$rc",
    "$wc",
    "$v",
    "$b",
    "$o",
    "$l",
    "$w",
    "$s",
    "$p",
    "$m",
    "$f",
    "$bo",
    "$es",
    "$pr",
    "$ps",
    "$rp",
    "$r",
    "TAG",
    "__proto__",
];

#[inline]
fn is_reserved_intrusive_rc_key(key: &str) -> bool {
    RESERVED_INTRUSIVE_RC_KEYS.contains(&key)
}

/// Returns `true` when `peeled` (or any nested field) could structurally qualify for
/// `PodFlatPlan` (>=4-byte pure `u8`/`i8` non-drop struct lowered to `Uint8Array`/`Int8Array`
/// rather than a plain JS object).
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
            _ => return false,
        }
    }
    has_byte_leaf
}

/// Single-source-of-truth structural eligibility & JS property key extraction for intrusive
/// `NativeRc { $rc, $wc, ...fields }` payloads.
///
/// Returns `Some(field_keys)` in exact declaration order (honoring
/// [`crate::lower::js::value::can_omit_zst_struct_fields`]) iff `pointee_ty` is a non-transparent,
/// sized, non-ZST, indirect, plain Rust-ABI `AdtKind::Struct` with no special representation,
/// boundary, iterator, `UnsafeCell`, `export_schemas`, `PodFlat`, or reserved-key collision, and
/// at least one non-ZST field.
pub(crate) fn extract_intrusive_struct_field_keys(
    table: &TypeTable,
    interns: &Interns,
    pointee_ty: TypeId,
) -> Option<Vec<String>> {
    if table.peeled(pointee_ty) != pointee_ty {
        return None;
    }
    let desc = table.get(pointee_ty)?;
    if desc.js.peeled != desc.id
        || desc.js.transparent.is_some()
        || desc.js.crosses_transparent_union
        || desc.js.unsized_tail().is_some()
        || !desc.js.is_indirect
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.candidate() != RepresentationCandidate::None
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
        || desc.iterator() != IteratorIdentity::None
        || desc.abi() != NominalAbi::Rust
        || super::is_unsafe_cell_descriptor(desc, interns)
        || interns.export_schemas.contains_key(&pointee_ty)
    {
        return None;
    }
    let TypeKind::Adt {
        abi: NominalAbi::Rust,
        boundary: PinnedBoundary::None,
        kind: AdtKind::Struct { fields, meta, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if meta.candidate != StructCandidate::None
        || meta.boundary_kind != StructBoundaryKind::None
        || meta.iterator != IteratorIdentity::None
        || is_potential_pod_flat_struct(table, pointee_ty)
    {
        return None;
    }
    let omit_zst = crate::lower::js::value::can_omit_zst_struct_fields(table, interns, pointee_ty);
    let mut keys = Vec::with_capacity(fields.len());
    let mut seen = BTreeSet::new();
    let mut non_zst_count = 0usize;
    for field in fields {
        let is_zst = table.is_zst(field.ty);
        if !is_zst {
            non_zst_count += 1;
        }
        if omit_zst && is_zst {
            continue;
        }
        let key = match field.key {
            FieldKey::Name(id) => interns.str(id)?.to_owned(),
            FieldKey::Index(i) => i.to_string(),
            FieldKey::Transparent => return None,
        };
        if key.is_empty() || is_reserved_intrusive_rc_key(&key) || !seen.insert(key.clone()) {
            return None;
        }
        keys.push(key);
    }
    (non_zst_count > 0 && !keys.is_empty()).then_some(keys)
}

/// Whether `pointee_ty` structurally qualifies for intrusive `NativeRc { $rc, $wc, ...fields }`.
#[inline]
pub(crate) fn is_intrusive_payload_struct_eligible(
    table: &TypeTable,
    interns: &Interns,
    pointee_ty: TypeId,
) -> bool {
    extract_intrusive_struct_field_keys(table, interns, pointee_ty).is_some()
}

/// Collects every global `Rc`/`Arc`/`Weak` family record in `table` in deterministic `TypeId` order.
pub(super) fn collect_rc_family_entries(
    table: &TypeTable,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
) -> Vec<RcFamilyEntry> {
    let mut entries = Vec::new();
    for desc in table.iter() {
        let Some((pointee_ty, inner_ty)) =
            global_rc_or_weak_pointee_and_inner(table, desc.id, std_crate_ids)
        else {
            continue;
        };
        let peeled_pointee_ty = table.peeled(pointee_ty);
        let is_dyn_pointee = matches!(
            table.get(peeled_pointee_ty).map(|d| &d.kind),
            Some(TypeKind::Dynamic { .. })
        );
        let intrusive_payload_elig =
            is_intrusive_payload_struct_eligible(table, interns, pointee_ty);
        let pointee_has_own_drop = table
            .get(pointee_ty)
            .is_some_and(|d| d.layout.has_own_drop())
            || table
                .get(peeled_pointee_ty)
                .is_some_and(|d| d.layout.has_own_drop());
        entries.push(RcFamilyEntry {
            handle_ty: desc.id,
            pointee_ty,
            peeled_pointee_ty,
            inner_ty,
            elig_non_fat: pointee_is_native_rc_eligible(table, pointee_ty, false, false),
            elig_fat: pointee_is_native_rc_eligible(table, pointee_ty, true, false),
            is_dyn_pointee,
            intrusive_payload_elig,
            pointee_has_own_drop,
        });
    }
    entries.sort_unstable();
    entries.dedup();
    entries
}

/// Structural parts extracted from a global-allocator `Rc<T, Global>` or `Arc<T, Global>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GlobalRcParts {
    pub(crate) pointee_ty: TypeId,
    pub(crate) inner_ty: Option<TypeId>,
}

/// Structural parts extracted from a global-allocator `rc::Weak<T, Global>` or
/// `sync::Weak<T, Global>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GlobalWeakParts {
    pub(crate) pointee_ty: TypeId,
    pub(crate) inner_ty: TypeId,
    pub(crate) crate_id: u64,
}

/// Target identity of one of the 32 `NativeRc*` / `NativeWeak*` hooks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NativeRcHookTarget {
    /// Hook signature carries an unpeeled `Rc<T, Global>`, `Arc<T, Global>`, or `Weak<T, Global>`.
    Handle(TypeId),
    /// Hook signature carries only `*const T` (`NativeRcIncStrong` / `NativeRcDecStrong`).
    Pointee(TypeId),
}

/// Unwraps up to 6 layers of transparent or single-non-ZST-field struct wrappers
/// (`Cell<usize>` -> `UnsafeCell<usize>` -> `usize`, or `#[repr(C)] Atomic<usize>` ->
/// `UnsafeCell<Align4<usize>>` -> `Align4<usize>` -> `usize`) and checks for `wasm32` `usize`.
fn is_refcount_word_ty(table: &TypeTable, mut ty: TypeId) -> bool {
    for _ in 0..6 {
        ty = table.peeled(ty);
        let Some(desc) = table.get(ty) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            } => return true,
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let mut non_zst = fields.iter().filter(|f| !table.is_zst(f.ty));
                let Some(first) = non_zst.next() else {
                    return false;
                };
                if non_zst.next().is_some() {
                    return false;
                }
                ty = first.ty;
            }
            _ => return false,
        }
    }
    false
}

/// Extracts `(pointee_ty, inner_ty)` when `ty` is an unpeeled global-allocator
/// `Rc<T, Global>` or `Arc<T, Global>` with Rust ABI and no pinned boundary.
pub(crate) fn global_rc_or_arc_parts(table: &TypeTable, ty: TypeId) -> Option<GlobalRcParts> {
    let desc = table.get(ty)?;
    if !matches!(
        desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) {
        return None;
    }
    if desc.allocator() != AllocatorIdentity::Global
        || desc.abi() != NominalAbi::Rust
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
    {
        return None;
    }
    let TypeKind::Adt { args, kind, .. } = &desc.kind else {
        return None;
    };
    let pointee_ty = *args.first()?;
    let inner_ty = match kind {
        AdtKind::Struct { fields, .. } => {
            fields
                .first()
                .and_then(|f| match table.get(table.peeled(f.ty)).map(|d| &d.kind) {
                    Some(TypeKind::RawPointer { pointee, .. }) => Some(*pointee),
                    _ => None,
                })
        }
        _ => None,
    };
    Some(GlobalRcParts {
        pointee_ty,
        inner_ty,
    })
}

/// Whether `ty` is an unpeeled global-allocator `Rc<T, Global>` or `Arc<T, Global>`.
pub fn is_global_rc_or_arc_ty(table: &TypeTable, ty: TypeId) -> bool {
    global_rc_or_arc_parts(table, ty).is_some()
}

/// Extracts structural parts when `ty` is an unpeeled `alloc::rc::Weak<T, Global>` or
/// `alloc::sync::Weak<T, Global>`.
///
/// Matches the exact `alloc` layout (`struct Weak<T: ?Sized, A: Allocator> { ptr: NonNull<Inner>,
/// alloc: A }` with `has_own_drop`, same-crate 0-field ZST `Global` allocator, and same-crate
/// `#[repr(C)]` 3-field `RcInner<T>` / `ArcInner<T>`).
pub(crate) fn global_weak_parts(table: &TypeTable, ty: TypeId) -> Option<GlobalWeakParts> {
    let desc = table.get(ty)?;
    if desc.candidate() != RepresentationCandidate::None
        || desc.abi() != NominalAbi::Rust
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || !desc.layout.has_own_drop()
    {
        return None;
    }
    let TypeKind::Adt {
        def: weak_def,
        args,
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if args.len() != 2 || fields.len() != 2 {
        return None;
    }
    let pointee_ty = args[0];
    let alloc_ty = args[1];
    if fields[mires_object::jir::types::FieldIdx(1)].ty != alloc_ty {
        return None;
    }
    let alloc_desc = table.get(alloc_ty)?;
    if !alloc_desc.layout.is_zst()
        || alloc_desc.layout.needs_drop()
        || alloc_desc.abi() != NominalAbi::Rust
    {
        return None;
    }
    let TypeKind::Adt {
        def: alloc_def,
        args: alloc_args,
        kind: AdtKind::Struct {
            fields: alloc_fields,
            ..
        },
        ..
    } = &alloc_desc.kind
    else {
        return None;
    };
    if !alloc_args.is_empty() || !alloc_fields.is_empty() || alloc_def.crate_id != weak_def.crate_id
    {
        return None;
    }
    let TypeKind::RawPointer {
        mutable: false,
        pointee: inner_ty,
    } = table
        .get(table.peeled(fields[mires_object::jir::types::FieldIdx(0)].ty))?
        .kind
    else {
        return None;
    };
    let inner_desc = table.get(inner_ty)?;
    if inner_desc.abi() != NominalAbi::C {
        return None;
    }
    let TypeKind::Adt {
        def: inner_def,
        args: inner_args,
        kind: AdtKind::Struct {
            fields: inner_fields,
            ..
        },
        ..
    } = &inner_desc.kind
    else {
        return None;
    };
    if inner_def.crate_id != weak_def.crate_id
        || inner_args.len() != 1
        || inner_args[0] != pointee_ty
        || inner_fields.len() != 3
        || inner_fields[mires_object::jir::types::FieldIdx(0)].ty
            != inner_fields[mires_object::jir::types::FieldIdx(1)].ty
        || inner_fields[mires_object::jir::types::FieldIdx(2)].ty != pointee_ty
        || !is_refcount_word_ty(
            table,
            inner_fields[mires_object::jir::types::FieldIdx(0)].ty,
        )
    {
        return None;
    }
    Some(GlobalWeakParts {
        pointee_ty,
        inner_ty,
        crate_id: weak_def.crate_id,
    })
}

/// Whether `ty` is an unpeeled global-allocator `rc::Weak<T, Global>` or `sync::Weak<T, Global>`.
pub fn is_global_weak_ty(table: &TypeTable, ty: TypeId) -> bool {
    global_weak_parts(table, ty).is_some()
}

/// Whether `ty` is a `#[repr(C)]` `RcInner<T>` or `ArcInner<T>` record in a stdlib crate.
pub(crate) fn is_rc_or_arc_inner_ty(
    table: &TypeTable,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if desc.abi() != NominalAbi::C {
        return false;
    }
    let TypeKind::Adt {
        def,
        args,
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    if (!std_crate_ids.is_empty() && !std_crate_ids.contains(&def.crate_id))
        || args.len() != 1
        || fields.len() != 3
        || fields[mires_object::jir::types::FieldIdx(0)].ty
            != fields[mires_object::jir::types::FieldIdx(1)].ty
        || fields[mires_object::jir::types::FieldIdx(2)].ty != args[0]
    {
        return false;
    }
    is_refcount_word_ty(table, fields[mires_object::jir::types::FieldIdx(0)].ty)
}

/// Peels `#[repr(transparent)]` wrappers (such as `Pin<Rc<T>>` / `Pin<Arc<T>>`) until reaching
/// a global `Rc<T>` / `Arc<T>` / `Weak<T>` handle, or returns `ty` unchanged if none is reached.
pub(crate) fn peel_transparent_to_rc_or_weak(
    table: &TypeTable,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> TypeId {
    let mut cur = ty;
    for _ in 0..8 {
        if global_rc_or_weak_pointee_and_inner(table, cur, std_crate_ids).is_some() {
            return cur;
        }
        let Some(tf) = table.transparent_field(cur) else {
            return ty;
        };
        cur = tf.ty;
    }
    ty
}

/// Extracts the pointee `T` of a global `Rc<T>` / `Arc<T>` / `Weak<T>` (and its backing
/// `RcInner<T>` / `ArcInner<T>` when present).
pub(crate) fn global_rc_or_weak_pointee_and_inner(
    table: &TypeTable,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> Option<(TypeId, Option<TypeId>)> {
    if let Some(parts) = global_rc_or_arc_parts(table, ty) {
        return Some((parts.pointee_ty, parts.inner_ty));
    }
    if let Some(parts) = global_weak_parts(table, ty) {
        if std_crate_ids.is_empty() || std_crate_ids.contains(&parts.crate_id) {
            return Some((parts.pointee_ty, Some(parts.inner_ty)));
        }
    }
    None
}

/// Whether pointee `T` is eligible for GC-native `NativeRc` / `NativeWeak` representation:
/// sized `T`, `[U]` (excluding `[u16]` under `Utf16StrPlan`), `str` (excluding `fat_str`), or
/// `dyn Trait`. Rejects custom unsized tail structs and opaque/foreign unsized types.
pub(crate) fn pointee_is_native_rc_eligible(
    table: &TypeTable,
    pointee: TypeId,
    fat_str: bool,
    utf16_str_enabled: bool,
) -> bool {
    let Some(desc) = table.get(pointee) else {
        return false;
    };
    if desc.layout.is_sized() {
        return true;
    }
    let peeled = table.peeled(pointee);
    let Some(peeled_desc) = table.get(peeled) else {
        return false;
    };
    match &peeled_desc.kind {
        TypeKind::Slice(elem) => {
            if !table.get(*elem).is_some_and(|d| d.layout.is_sized()) {
                return false;
            }
            !(utf16_str_enabled && crate::analysis::utf16_str::is_u16_ty(table, *elem))
        }
        TypeKind::Str => !fat_str,
        TypeKind::Dynamic { .. } => true,
        _ => false,
    }
}

fn deref_one_unpeeled(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    match table.get(ty).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            Some(*pointee)
        }
        _ => match table.get(table.peeled(ty)).map(|d| &d.kind) {
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
                Some(*pointee)
            }
            _ => None,
        },
    }
}

fn classify_hook_target_from_types(
    table: &TypeTable,
    op: StandardOperation,
    arg0_ty: Option<TypeId>,
    result_ty: Option<TypeId>,
) -> Option<NativeRcHookTarget> {
    use StandardOperation as S;
    match op {
        S::NativeRcClone
        | S::NativeRcDeref
        | S::NativeRcDrop
        | S::NativeRcStrongCount
        | S::NativeRcWeakCount
        | S::NativeRcDowngrade
        | S::NativeRcGetMutUnchecked
        | S::NativeRcIsUnique
        | S::NativeRcDetachWeak
        | S::NativeRcAsPtr
        | S::NativeWeakClone
        | S::NativeWeakDrop
        | S::NativeWeakUpgrade
        | S::NativeWeakStrongCount
        | S::NativeWeakWeakCount
        | S::NativeWeakPtrEq
        | S::NativeWeakAsPtr => Some(NativeRcHookTarget::Handle(deref_one_unpeeled(
            table, arg0_ty?,
        )?)),

        S::NativeRcTryTake | S::NativeRcIntoRaw | S::NativeWeakIntoRaw => {
            Some(NativeRcHookTarget::Handle(arg0_ty?))
        }

        S::NativeRcNew
        | S::NativeRcFromVec
        | S::NativeRcFromSliceCopy
        | S::NativeRcFromStr
        | S::NativeRcFromString
        | S::NativeRcFromRaw
        | S::NativeRcNewCyclicInit
        | S::NativeRcNewCyclicAlloc
        | S::NativeRcDowncastUnchecked
        | S::NativeWeakNew
        | S::NativeWeakFromRaw => Some(NativeRcHookTarget::Handle(result_ty?)),

        S::NativeRcIncStrong | S::NativeRcDecStrong => Some(NativeRcHookTarget::Pointee(
            deref_one_unpeeled(table, arg0_ty?)?,
        )),

        _ => None,
    }
}

/// Extracts the target `Rc`/`Arc`/`Weak` handle (or pointee for `IncStrong`/`DecStrong`) from a
/// `NativeRc*`/`NativeWeak*` hook item's JIR signature.
pub(crate) fn classify_native_rc_hook_item(
    item: Option<&LinkItem>,
) -> Option<(StandardOperation, NativeRcHookTarget)> {
    let item = item?;
    let op = item_std_op(Some(item))?;
    if !op.is_native_rc_or_weak() {
        return None;
    }
    let sig: &Signature = item.jir.fn_signature()?;
    let interns = item.jir.interns()?;
    let target = classify_hook_target_from_types(
        &interns.types,
        op,
        sig.arguments.first().copied(),
        Some(sig.result),
    )?;
    Some((op, target))
}

/// Extracts the target `Rc`/`Arc`/`Weak` handle (or pointee for `IncStrong`/`DecStrong`) at a
/// JIR call site invoking a `NativeRc*`/`NativeWeak*` standard operation.
pub(crate) fn classify_native_rc_call_target(
    func: &Func,
    table: &TypeTable,
    op_result: Option<ValueId>,
    std_op: StandardOperation,
    args: &[ValueId],
) -> Option<NativeRcHookTarget> {
    if !std_op.is_native_rc_or_weak() {
        return None;
    }
    let arg0_ty = args.first().and_then(|&v| func.ty(v));
    let result_ty = op_result.and_then(|r| func.ty(r));
    classify_hook_target_from_types(table, std_op, arg0_ty, result_ty)
}

/// Resolves whether a `NativeRc*`/`NativeWeak*` hook target is eligible and NOT disqualified
/// given the current disqualification set (`None` = saturated `All`, fail closed).
pub(crate) fn hook_target_is_native_rc(
    table: &TypeTable,
    target: NativeRcHookTarget,
    fat_str: bool,
    utf16_str_enabled: bool,
    std_crate_ids: &BTreeSet<u64>,
    disqualified: Option<&BTreeSet<TypeId>>,
) -> bool {
    let Some(exact) = disqualified else {
        return false;
    };
    match target {
        NativeRcHookTarget::Handle(handle_ty) => {
            if exact.contains(&handle_ty) {
                return false;
            }
            let Some((pointee_ty, _)) =
                global_rc_or_weak_pointee_and_inner(table, handle_ty, std_crate_ids)
            else {
                return false;
            };
            pointee_is_native_rc_eligible(table, pointee_ty, fat_str, utf16_str_enabled)
        }
        NativeRcHookTarget::Pointee(pointee_ty) => {
            if !pointee_is_native_rc_eligible(table, pointee_ty, fat_str, utf16_str_enabled) {
                return false;
            }
            if exact.is_empty() {
                return true;
            }
            let peeled_pointee = table.peeled(pointee_ty);
            for desc in table.iter() {
                if !exact.contains(&desc.id) {
                    continue;
                }
                if let Some((pt, _)) =
                    global_rc_or_weak_pointee_and_inner(table, desc.id, std_crate_ids)
                {
                    if pt == pointee_ty || table.peeled(pt) == peeled_pointee {
                        return false;
                    }
                }
            }
            true
        }
    }
}

/// Extracts `(pointee_ty, optional_slice_elem_ty)` dropped when a `NativeRcDrop` or
/// `NativeRcDecStrong` call reaches strong count 0, so reachability and borrow-effect analyses
/// always keep `DropGlue(T)` (and `DropGlue(U)` for `[U]`) alive when the hook fallback body is
/// skipped.
pub(crate) fn native_rc_drop_elem_tys(
    table: &TypeTable,
    std_op: StandardOperation,
    arg0_ty: Option<TypeId>,
) -> Option<(TypeId, Option<TypeId>)> {
    let pointee = match std_op {
        StandardOperation::NativeRcDrop => {
            let rc_ty = deref_one_unpeeled(table, arg0_ty?)?;
            global_rc_or_arc_parts(table, rc_ty)?.pointee_ty
        }
        StandardOperation::NativeRcDecStrong => deref_one_unpeeled(table, arg0_ty?)?,
        _ => return None,
    };
    let slice_elem = match table.get(table.peeled(pointee)).map(|d| &d.kind) {
        Some(TypeKind::Slice(elem)) => Some(*elem),
        _ => None,
    };
    Some((pointee, slice_elem))
}

/// Extracts dropped pointee/element types from a `NativeRcDrop` or `NativeRcDecStrong` item.
pub(crate) fn native_rc_drop_item_elem_tys(item: &LinkItem) -> Option<(TypeId, Option<TypeId>)> {
    let op = item_std_op(Some(item))?;
    if !matches!(
        op,
        StandardOperation::NativeRcDrop | StandardOperation::NativeRcDecStrong
    ) {
        return None;
    }
    let sig = item.jir.fn_signature()?;
    let interns = item.jir.interns()?;
    native_rc_drop_elem_tys(&interns.types, op, sig.arguments.first().copied())
}

/// Builds a `TypeId -> JsName` lookup map for all `BodySemantic::DropGlue` items in `table`.
pub(crate) fn build_drop_glue_map(table: &BTreeMap<JsName, LinkItem>) -> BTreeMap<TypeId, JsName> {
    let mut map = BTreeMap::new();
    for (name, item) in table {
        if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
            map.entry(ty).or_insert_with(|| name.clone());
            if let Some(interns) = item.jir.interns() {
                let peeled = interns.types.peeled(ty);
                map.entry(peeled).or_insert_with(|| name.clone());
            }
        }
    }
    map
}

/// Whether `op` recovers a `NativeRc`/`NativeWeak` cell from a raw pointer via
/// `__rt.rc_raw_map().get(...)`.
#[inline]
pub(crate) const fn std_op_needs_rc_raw_map(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::NativeRcFromRaw
            | StandardOperation::NativeRcIncStrong
            | StandardOperation::NativeRcDecStrong
            | StandardOperation::NativeWeakFromRaw
    )
}

/// Whether `op` exposes `&mut T`, detaches `Weak` cells in-place, or downcasts from `dyn Trait`
/// and therefore disqualifies its target `Rc`/`Arc` family from intrusive
/// `{ $rc, $wc, ...fields }` layout (preventing `__rt.overwrite` from stripping `$rc`/`$wc` or
/// colliding with non-intrusive `Rc<dyn Trait>` cells).
#[inline]
pub(crate) const fn std_op_disqualifies_intrusive_rc(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::NativeRcGetMutUnchecked
            | StandardOperation::NativeRcDetachWeak
            | StandardOperation::NativeRcDowncastUnchecked
            | StandardOperation::RcGetMut
            | StandardOperation::RcMakeMut
    )
}

/// Whether `op` produces a raw `*const T` pointer directly from a `NativeRc`/`NativeWeak` cell.
#[inline]
pub(crate) const fn std_op_produces_rc_raw_ptr(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::NativeRcAsPtr
            | StandardOperation::NativeRcIntoRaw
            | StandardOperation::NativeWeakAsPtr
            | StandardOperation::NativeWeakIntoRaw
    )
}

/// Whether `op` observes strong/weak refcounts, `Weak` liveness, or raw refcount manipulation on
/// a `NativeRc`/`NativeWeak` family.
#[inline]
pub(crate) const fn std_op_observes_rc_count(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::NativeRcStrongCount
            | StandardOperation::NativeRcWeakCount
            | StandardOperation::NativeRcDowngrade
            | StandardOperation::NativeRcGetMutUnchecked
            | StandardOperation::NativeRcIsUnique
            | StandardOperation::NativeRcDetachWeak
            | StandardOperation::NativeRcTryTake
            | StandardOperation::NativeRcFromRaw
            | StandardOperation::NativeRcIncStrong
            | StandardOperation::NativeRcDecStrong
            | StandardOperation::NativeRcNewCyclicAlloc
            | StandardOperation::NativeRcNewCyclicInit
            | StandardOperation::NativeWeakNew
            | StandardOperation::NativeWeakClone
            | StandardOperation::NativeWeakDrop
            | StandardOperation::NativeWeakUpgrade
            | StandardOperation::NativeWeakStrongCount
            | StandardOperation::NativeWeakWeakCount
            | StandardOperation::NativeWeakPtrEq
            | StandardOperation::NativeWeakAsPtr
            | StandardOperation::NativeWeakIntoRaw
            | StandardOperation::NativeWeakFromRaw
            | StandardOperation::RcStrongCount
            | StandardOperation::RcGetMut
            | StandardOperation::RcMakeMut
            | StandardOperation::RcTryUnwrap
    )
}

fn classify_rc_op_target_for_plan(
    func: &Func,
    table: &TypeTable,
    op_result: Option<ValueId>,
    std_op: StandardOperation,
    args: &[ValueId],
) -> Option<NativeRcHookTarget> {
    if std_op.is_native_rc_or_weak() {
        return classify_native_rc_call_target(func, table, op_result, std_op, args);
    }
    let arg0_ty = args.first().and_then(|&v| func.ty(v))?;
    match std_op {
        StandardOperation::RcStrongCount
        | StandardOperation::RcGetMut
        | StandardOperation::RcMakeMut => Some(NativeRcHookTarget::Handle(deref_one_unpeeled(
            table, arg0_ty,
        )?)),
        StandardOperation::RcTryUnwrap => Some(NativeRcHookTarget::Handle(arg0_ty)),
        _ => None,
    }
}

fn classify_rc_plan_item_target(
    item: Option<&LinkItem>,
) -> Option<(StandardOperation, NativeRcHookTarget)> {
    let item = item?;
    if let Some(res) = classify_native_rc_hook_item(Some(item)) {
        return Some(res);
    }
    let op = item_std_op(Some(item))?;
    if !std_op_observes_rc_count(op) && !std_op_needs_rc_raw_map(op) {
        return None;
    }
    let sig = item.jir.fn_signature()?;
    let interns = item.jir.interns()?;
    let arg0_ty = sig.arguments.first().copied()?;
    let target = match op {
        StandardOperation::RcStrongCount
        | StandardOperation::RcGetMut
        | StandardOperation::RcMakeMut => {
            NativeRcHookTarget::Handle(deref_one_unpeeled(&interns.types, arg0_ty)?)
        }
        StandardOperation::RcTryUnwrap => NativeRcHookTarget::Handle(arg0_ty),
        _ => return None,
    };
    Some((op, target))
}

/// Accumulated per-function `NativeRc` layout-escape disqualifications, coercion equivalence
/// edges, container-mode conversion dependencies, raw-map / count-observation facts, and
/// intrusive-`NativeRc` eligibility disqualifiers collected during heap analysis.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct NativeRcAuditAcc {
    pub(super) disqualified_handles: TrackedSet<TypeId>,
    pub(super) disqualified_inners: BTreeSet<TypeId>,
    pub(super) equiv_edges: BTreeSet<(TypeId, TypeId)>,
    /// Deferred `NativeRcFromVec` dependencies `(arg0_peeled_vec_ty, result_rc_ty)` evaluated
    /// against `(native_vec_enabled, disqualified_vecs)` during whole-program convergence.
    pub(super) from_vec_deps: BTreeSet<(Option<TypeId>, TypeId)>,
    /// Deferred `NativeRcFromString` dependencies `result_rc_ty` evaluated against
    /// `native_string_enabled` during whole-program convergence.
    pub(super) from_string_deps: BTreeSet<TypeId>,
    /// Handles (`Rc<T>`/`Arc<T>`/`Weak<T>`) that directly reach raw-pointer recovery
    /// (`NativeRcFromRaw`, `NativeWeakFromRaw`), or `All` on unknown/dyn/fallback recovery.
    pub(super) raw_map_handles: TrackedSet<TypeId>,
    /// Pointee types (unpeeled + peeled) targeted by `NativeRcIncStrong` / `NativeRcDecStrong`.
    pub(super) raw_map_pointees: BTreeSet<TypeId>,
    /// Directed raw pointer cast edges `(peeled_from_pt, peeled_to_pt)` so `raw_map` propagates
    /// backward across `ptr.cast()` / `transmute` before `Rc::from_raw`.
    pub(super) raw_ptr_cast_edges: BTreeSet<(TypeId, TypeId)>,
    /// Peeled pointee types produced by non-small-const `int -> ptr` casts / transmutes so
    /// raw-pointer recovery from an integer-forged pointer saturates `raw_map_handles` safely.
    pub(super) raw_int_to_ptr_pointees: BTreeSet<TypeId>,
    /// Handles (`Rc<T>`/`Arc<T>`/`Weak<T>`) with reachable count-observing or `Weak` ops.
    pub(super) count_observed_handles: TrackedSet<TypeId>,
    /// Pointee types (unpeeled + peeled) targeted by count-observing pointee-only ops.
    pub(super) count_observed_pointees: BTreeSet<TypeId>,
    /// Globally disables intrusive `NativeRc` (unknown-target mutable RC op or fallback item).
    pub(super) intrusive_disq_all: bool,
    /// Global `Rc`/`Arc`/`Weak` handle `TypeId`s disqualified from intrusive `NativeRc`
    /// (`PointerCoercion`/`DynUpcast`, `get_mut*`, `make_mut`, `detach_weak`, `downcast`).
    pub(super) intrusive_disq_handles: BTreeSet<TypeId>,
    /// Peeled indirect struct `TypeId`s disqualified from intrusive `NativeRc` (JS export,
    /// foreign, non-opaque host boundary, raw-byte intrinsics, non-preserving transmutes).
    pub(super) intrusive_disq_pointees: BTreeSet<TypeId>,
    /// Peeled indirect struct `TypeId`s from which a raw pointer can be produced (`RawView`,
    /// `PtrToPtr` to struct ptr, `NativeRcAsPtr`/`IntoRaw`, `NativeWeakAsPtr`/`IntoRaw`).
    pub(super) intrusive_raw_ptr_pointees: BTreeSet<TypeId>,
    /// Peeled indirect struct `TypeId`s that undergo whole-struct overwrite (`StoreThrough`,
    /// `copy*`, `swap*`, `write_via_move`, `volatile_store`).
    pub(super) whole_struct_mutated_pointees: BTreeSet<TypeId>,
    /// Peeled pointee `TypeId`s involved in a raw pointer cast/transmute between two distinct
    /// non-ZST pointee types (guards intrusive raw-pointer recovery).
    pub(super) non_zst_raw_ptr_cast_pointees: BTreeSet<TypeId>,
}

impl NativeRcAuditAcc {
    pub(super) fn is_empty(&self) -> bool {
        self.disqualified_handles.is_empty()
            && self.disqualified_inners.is_empty()
            && self.equiv_edges.is_empty()
            && self.from_vec_deps.is_empty()
            && self.from_string_deps.is_empty()
            && self.raw_map_handles.is_empty()
            && self.raw_map_pointees.is_empty()
            && self.raw_ptr_cast_edges.is_empty()
            && self.raw_int_to_ptr_pointees.is_empty()
            && self.count_observed_handles.is_empty()
            && self.count_observed_pointees.is_empty()
            && !self.intrusive_disq_all
            && self.intrusive_disq_handles.is_empty()
            && self.intrusive_disq_pointees.is_empty()
            && self.intrusive_raw_ptr_pointees.is_empty()
            && self.whole_struct_mutated_pointees.is_empty()
            && self.non_zst_raw_ptr_cast_pointees.is_empty()
    }

    pub(super) fn merge(&mut self, other: Self) {
        self.disqualified_handles.merge(other.disqualified_handles);
        self.disqualified_inners.extend(other.disqualified_inners);
        self.equiv_edges.extend(other.equiv_edges);
        self.from_vec_deps.extend(other.from_vec_deps);
        self.from_string_deps.extend(other.from_string_deps);
        self.raw_map_handles.merge(other.raw_map_handles);
        self.raw_map_pointees.extend(other.raw_map_pointees);
        self.raw_ptr_cast_edges.extend(other.raw_ptr_cast_edges);
        self.raw_int_to_ptr_pointees
            .extend(other.raw_int_to_ptr_pointees);
        self.count_observed_handles
            .merge(other.count_observed_handles);
        self.count_observed_pointees
            .extend(other.count_observed_pointees);
        self.intrusive_disq_all |= other.intrusive_disq_all;
        self.intrusive_disq_handles
            .extend(other.intrusive_disq_handles);
        self.intrusive_disq_pointees
            .extend(other.intrusive_disq_pointees);
        self.intrusive_raw_ptr_pointees
            .extend(other.intrusive_raw_ptr_pointees);
        self.whole_struct_mutated_pointees
            .extend(other.whole_struct_mutated_pointees);
        self.non_zst_raw_ptr_cast_pointees
            .extend(other.non_zst_raw_ptr_cast_pointees);
    }

    pub(super) fn mark_all(&mut self) {
        self.disqualified_handles.mark_all();
        self.raw_map_handles.mark_all();
        self.count_observed_handles.mark_all();
        self.intrusive_disq_all = true;
    }

    pub(super) fn record_intrusive_rc_op_target(
        &mut self,
        table: Option<&TypeTable>,
        std_crate_ids: &BTreeSet<u64>,
        op: StandardOperation,
        target: Option<NativeRcHookTarget>,
    ) {
        if std_op_disqualifies_intrusive_rc(op) {
            match target {
                Some(NativeRcHookTarget::Handle(h)) => {
                    self.intrusive_disq_handles.insert(h);
                }
                Some(NativeRcHookTarget::Pointee(pt)) => {
                    self.intrusive_disq_pointees
                        .insert(table.map_or(pt, |t| t.peeled(pt)));
                }
                None => {
                    self.intrusive_disq_all = true;
                }
            }
        }
        if std_op_produces_rc_raw_ptr(op) {
            match (target, table) {
                (Some(NativeRcHookTarget::Handle(h)), Some(t)) => {
                    if let Some((pt, _)) = global_rc_or_weak_pointee_and_inner(t, h, std_crate_ids)
                    {
                        let peeled = t.peeled(pt);
                        if is_indirect_struct_ty(t, peeled) {
                            self.intrusive_raw_ptr_pointees.insert(peeled);
                        }
                    } else {
                        self.intrusive_disq_handles.insert(h);
                    }
                }
                (Some(NativeRcHookTarget::Handle(h)), None) => {
                    self.intrusive_disq_handles.insert(h);
                }
                (Some(NativeRcHookTarget::Pointee(pt)), t_opt) => {
                    let peeled = t_opt.map_or(pt, |t| t.peeled(pt));
                    self.intrusive_raw_ptr_pointees.insert(peeled);
                }
                (None, _) => {
                    self.intrusive_disq_all = true;
                }
            }
        }
    }

    pub(super) fn record_rc_op_target(
        &mut self,
        table: Option<&TypeTable>,
        op: StandardOperation,
        target: Option<NativeRcHookTarget>,
    ) {
        let needs_raw = std_op_needs_rc_raw_map(op);
        let obs_count = std_op_observes_rc_count(op);
        if !needs_raw && !obs_count {
            return;
        }
        match target {
            Some(NativeRcHookTarget::Handle(h)) => {
                if needs_raw {
                    self.raw_map_handles.insert(h);
                }
                if obs_count {
                    self.count_observed_handles.insert(h);
                }
            }
            Some(NativeRcHookTarget::Pointee(pt)) => {
                let peeled_pt = table.map_or(pt, |t| t.peeled(pt));
                if needs_raw {
                    let is_dyn = table.is_some_and(|t| {
                        matches!(
                            t.get(peeled_pt).map(|d| &d.kind),
                            Some(TypeKind::Dynamic { .. })
                        )
                    });
                    if is_dyn {
                        self.raw_map_handles.mark_all();
                    } else {
                        self.raw_map_pointees.insert(pt);
                        self.raw_map_pointees.insert(peeled_pt);
                    }
                }
                if obs_count {
                    self.count_observed_pointees.insert(pt);
                    self.count_observed_pointees.insert(peeled_pt);
                }
            }
            None => {
                if needs_raw {
                    self.raw_map_handles.mark_all();
                }
                if obs_count {
                    self.count_observed_handles.mark_all();
                }
            }
        }
    }
}

/// Dangling sentinel address encoded by `Weak::new()` (`usize::MAX` on `wasm32`).
const DANGLING_WEAK_SENTINEL: u128 = u32::MAX as u128;

/// Whether `tree` is a provenance-free dangling `Weak::new()` sentinel (`usize::MAX` on `wasm32`)
/// that lowers directly to the shared frozen dead-cell singleton in `lower::js::constant`.
pub(crate) fn is_dangling_weak_const_tree(tree: &ConstTree) -> bool {
    match tree {
        ConstTree::Address(addr) => u128::from(*addr) == DANGLING_WEAK_SENTINEL,
        ConstTree::Scalar { bits, .. } => *bits == DANGLING_WEAK_SENTINEL,
        ConstTree::Aggregate(fields) => {
            let mut ptr_seen = false;
            for f in fields {
                match f {
                    ConstTree::Unit => {}
                    ConstTree::Aggregate(inner) if inner.is_empty() => {}
                    other if !ptr_seen && is_dangling_weak_const_tree(other) => {
                        ptr_seen = true;
                    }
                    _ => return false,
                }
            }
            ptr_seen
        }
        _ => false,
    }
}

/// Strips transparent / single-non-ZST-field wrapper layers (`Pin<T>`, `ManuallyDrop<T>`,
/// `MaybeUninit<T>`, `UnsafeCell<T>`, `Cell<T>`, `#[repr(transparent)]` newtypes, pattern types),
/// stopping strictly BEFORE crossing into any global `Rc`/`Arc`/`Weak` handle or
/// `RcInner`/`ArcInner` so layout-breaking transmutes such as `Rc<T> -> NonNull<RcInner<T>>`
/// never collapse to equal types.
fn unwrap_transparent_stop_at_rc(
    table: &TypeTable,
    mut ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> TypeId {
    for _ in 0..12 {
        if global_rc_or_weak_pointee_and_inner(table, ty, std_crate_ids).is_some()
            || is_rc_or_arc_inner_ty(table, table.peeled(ty), std_crate_ids)
        {
            return ty;
        }
        let Some(desc) = table.get(ty) else {
            return ty;
        };
        if let Some(inner) = desc.js.transparent {
            if inner.ty == ty {
                return ty;
            }
            ty = inner.ty;
            continue;
        }
        match &desc.kind {
            TypeKind::Pattern(base) => {
                if *base == ty {
                    return ty;
                }
                ty = *base;
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                ..
            } => {
                let mut non_zst = fields.iter().filter(|f| !table.is_zst(f.ty));
                let Some(first) = non_zst.next() else {
                    return ty;
                };
                if non_zst.next().is_some() || first.ty == ty {
                    return ty;
                }
                ty = first.ty;
            }
            _ => return ty,
        }
    }
    ty
}

/// Extracts the pointee type from a reference, raw pointer, single-field pointer wrapper
/// (`NonNull<P>`, `Unique<P>`, `Box<P, Global>`), or null-niche `Option<NonNull<P>>` /
/// `Option<&P>` / `Option<&mut P>`, strictly stopping before unwrapping any `Rc`/`Arc`/`Weak`
/// handle (so `Rc<T>` and `Option<Rc<T>>` return `None`).
fn extract_ptr_pointee_stop_at_rc(
    table: &TypeTable,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> Option<TypeId> {
    let core_ty = unwrap_transparent_stop_at_rc(table, ty, std_crate_ids);
    if global_rc_or_weak_pointee_and_inner(table, core_ty, std_crate_ids).is_some() {
        return None;
    }
    let desc = table.get(core_ty)?;
    match &desc.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            Some(*pointee)
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if desc.boundary_kind() == BoundaryKind::Option => {
            let mut payload_field = None;
            for v in variants {
                let mut non_zst = v.fields.iter().filter(|f| !table.is_zst(f.ty));
                if let Some(first) = non_zst.next() {
                    if non_zst.next().is_some() || payload_field.is_some() {
                        return None;
                    }
                    payload_field = Some(first.ty);
                }
            }
            let inner = unwrap_transparent_stop_at_rc(table, payload_field?, std_crate_ids);
            if global_rc_or_weak_pointee_and_inner(table, inner, std_crate_ids).is_some() {
                return None;
            }
            match table.get(inner).map(|d| &d.kind) {
                Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) => Some(*pointee),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether `outer` is a `#[repr(C)]` struct (not an `Rc`/`Arc`/`Weak` handle or `RcInner`/`ArcInner`)
/// whose offset-0 first field matches `inner` under [`transmute_preserves_rc_repr`], e.g.
/// `#[repr(C)] struct InternalNode<K, V> { data: LeafNode<K, V>, edges: ... }` <-> `LeafNode<K, V>`.
fn is_repr_c_prefix_struct(
    table: &TypeTable,
    outer: TypeId,
    inner: TypeId,
    std_crate_ids: &BTreeSet<u64>,
    depth: u8,
) -> bool {
    if depth >= 8
        || global_rc_or_weak_pointee_and_inner(table, outer, std_crate_ids).is_some()
        || is_rc_or_arc_inner_ty(table, table.peeled(outer), std_crate_ids)
    {
        return false;
    }
    let Some(desc) = table.get(outer) else {
        return false;
    };
    let TypeKind::Adt {
        abi: NominalAbi::C,
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    fields
        .iter()
        .find(|f| !table.is_zst(f.ty))
        .is_some_and(|first| {
            first.offset == 0
                && first.ty != outer
                && transmute_preserves_rc_repr(table, first.ty, inner, std_crate_ids, depth + 1)
        })
}

fn is_usize_or_fieldless_int_enum(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        }) => true,
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        }) => !variants.is_empty() && variants.iter().all(|v| v.fields.is_empty()),
        _ => false,
    }
}

/// Whether transmuting `from -> to` is a pure wrapper/pointer/aggregate representation identity
/// (e.g. `NonNull<T> <-> *mut T`, `&T <-> NonNull<T>`, `Option<NonNull<T>> <-> *mut T`,
/// `[T; N] <-> [MaybeUninit<T>; N]`, `&[T] <-> &[MaybeUninit<T>]`, `ManuallyDrop<T> <-> T`,
/// `Pin<Rc<T>> <-> Rc<T>`, or a `#[repr(C)]` prefix-struct pointer cast) that never inspects,
/// forges, or reinterprets any `Rc`/`Arc`/`Weak` internal layout or `RcInner`/`ArcInner` pointer.
fn transmute_preserves_rc_repr(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
    std_crate_ids: &BTreeSet<u64>,
    depth: u8,
) -> bool {
    if depth > 8 {
        return false;
    }
    if from == to {
        return true;
    }
    let a = unwrap_transparent_stop_at_rc(table, from, std_crate_ids);
    let b = unwrap_transparent_stop_at_rc(table, to, std_crate_ids);
    if is_rc_or_arc_inner_ty(table, table.peeled(a), std_crate_ids)
        || is_rc_or_arc_inner_ty(table, table.peeled(b), std_crate_ids)
    {
        return false;
    }
    if a == b {
        return true;
    }
    if let (Some(pa), Some(pb)) = (
        extract_ptr_pointee_stop_at_rc(table, a, std_crate_ids),
        extract_ptr_pointee_stop_at_rc(table, b, std_crate_ids),
    ) {
        if is_rc_or_arc_inner_ty(table, table.peeled(pa), std_crate_ids)
            || is_rc_or_arc_inner_ty(table, table.peeled(pb), std_crate_ids)
        {
            return false;
        }
        // Type-erased pointers to ZST markers (`*const T -> NonNull<core::fmt::rt::Opaque>`,
        // `*const T -> *const ()` UB null-checks) match `CastKind::PtrToPtr` and never touch
        // `Rc`/`Arc`/`Weak` internal layout (both `Rc<T>` itself and `*const RcInner<T>` are
        // rejected above).
        if table.is_zst(pa) || table.is_zst(pb) {
            return true;
        }
        if is_repr_c_prefix_struct(table, pa, pb, std_crate_ids, depth)
            || is_repr_c_prefix_struct(table, pb, pa, std_crate_ids, depth)
        {
            return true;
        }
        return transmute_preserves_rc_repr(table, pa, pb, std_crate_ids, depth + 1);
    }
    // Pointer-to-usize (`ptr.addr()`) and usize-to-pointer (`NonNull::dangling()` /
    // `ptr::without_provenance`, e.g. `core::ptr::Alignment` / `NonZero<usize> -> NonNull<T>`):
    // matches `CastKind::PointerExposeProvenance` / `CastKind::PointerWithExposedProvenance`.
    // Strictly rejects `Rc`/`Arc`/`Weak` handles (`extract_ptr_pointee_stop_at_rc` returns `None`)
    // and `*const/*mut RcInner<T>` / `NonNull<RcInner<T>>`.
    if let Some(pa) = extract_ptr_pointee_stop_at_rc(table, a, std_crate_ids) {
        if !is_rc_or_arc_inner_ty(table, table.peeled(pa), std_crate_ids)
            && is_usize_or_fieldless_int_enum(table, b)
        {
            return true;
        }
    }
    if let Some(pb) = extract_ptr_pointee_stop_at_rc(table, b, std_crate_ids) {
        if !is_rc_or_arc_inner_ty(table, table.peeled(pb), std_crate_ids)
            && is_usize_or_fieldless_int_enum(table, a)
        {
            return true;
        }
    }
    match (table.get(a).map(|d| &d.kind), table.get(b).map(|d| &d.kind)) {
        (
            Some(TypeKind::Array {
                element: ea,
                length: la,
            }),
            Some(TypeKind::Array {
                element: eb,
                length: lb,
            }),
        ) if la == lb => transmute_preserves_rc_repr(table, *ea, *eb, std_crate_ids, depth + 1),
        (
            Some(TypeKind::Array {
                element: ea,
                length: 1,
            }),
            _,
        ) => transmute_preserves_rc_repr(table, *ea, b, std_crate_ids, depth + 1),
        (
            _,
            Some(TypeKind::Array {
                element: eb,
                length: 1,
            }),
        ) => transmute_preserves_rc_repr(table, a, *eb, std_crate_ids, depth + 1),
        (Some(TypeKind::Slice(ea)), Some(TypeKind::Slice(eb))) => {
            transmute_preserves_rc_repr(table, *ea, *eb, std_crate_ids, depth + 1)
        }
        (Some(TypeKind::Tuple(ea)), Some(TypeKind::Tuple(eb))) if ea.len() == eb.len() => ea
            .iter()
            .zip(eb)
            .all(|(&x, &y)| transmute_preserves_rc_repr(table, x, y, std_crate_ids, depth + 1)),
        _ => false,
    }
}

/// Context describing the enclosing function/static being audited for `NativeRc` disqualifiers.
#[derive(Clone, Copy)]
struct DisqCtx<'a> {
    table: &'a TypeTable,
    std_crate_ids: &'a BTreeSet<u64>,
    item_name: &'a str,
    interns: Option<&'a Interns>,
}

/// Whether `peeled` is a sized, non-ZST, indirect `AdtKind::Struct` (potential intrusive
/// `NativeRc` payload).
#[inline]
fn is_indirect_struct_ty(table: &TypeTable, peeled: TypeId) -> bool {
    table.get(peeled).is_some_and(|d| {
        d.js.is_indirect
            && d.layout.is_sized()
            && !d.layout.is_zst()
            && matches!(
                d.kind,
                TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                }
            )
    })
}

/// Whether `payload` is a representation-opaque host carrier (callbacks, `HostBox`, tasks,
/// `mires.map.*`, `opaquetojs`/`opaquefromjs`) that never inspects or reflects on JS object
/// property keys (`Object.keys`, `for..in`, `JSON.stringify`), matching
/// `plan::rc_cell::audit::is_repr_opaque_host_payload` and
/// `plan::flat_fields::is_opaque_flat_fields_host_payload`.
/// `rawtojs`/`rawfromjs`, dynamic JS ops (`propget`, `invoke`, etc.), `#[js_extern]`, and
/// `js!{}` blocks MUST return `false`.
fn is_intrusive_safe_host_payload(interns: &Interns, payload: &HostPayload) -> bool {
    match payload {
        HostPayload::Map { .. } => true,
        HostPayload::Marker { section, .. } => matches!(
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
                    | "mires.host.spawn"
                    | "mires.host.futurepromise"
                    | "mires.host.settled"
                    | "mires.host.try"
                    | "mires.host.once"
                    | "mires.host.init"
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
        ),
        HostPayload::Extern(_) | HostPayload::Block(_) => false,
    }
}

/// Iteratively collects any sized indirect struct reachable inside `root_ty` and disqualifies it
/// from intrusive `NativeRc { $rc, $wc, ...fields }` (protecting JS export, foreign, host,
/// raw-byte intrinsic, and non-preserving transmute boundaries against observing `$rc`/`$wc`).
fn disqualify_intrusive_mentioned_structs(
    ctx: DisqCtx<'_>,
    root_ty: TypeId,
    opaque_boundary: bool,
    reason: &str,
    acc: &mut NativeRcAuditAcc,
) {
    let DisqCtx {
        table,
        std_crate_ids,
        item_name,
        interns,
    } = ctx;
    if acc.intrusive_disq_all || acc.disqualified_handles.is_all() {
        return;
    }
    let mut visited = BTreeSet::new();
    let mut stack = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let peeled = table.peeled(ty);
        if global_rc_or_weak_pointee_and_inner(table, ty, std_crate_ids).is_none()
            && is_indirect_struct_ty(table, peeled)
            && acc.intrusive_disq_pointees.insert(peeled)
        {
            log_native_rc_disq(item_name, reason, peeled, table, interns);
        }
        let Some(desc) = table.get(ty) else {
            continue;
        };
        if opaque_boundary
            && matches!(
                desc.boundary_kind(),
                BoundaryKind::HostBox
                    | BoundaryKind::JsFn
                    | BoundaryKind::JsCallback
                    | BoundaryKind::DisposableCallback
                    | BoundaryKind::Opaque
            )
        {
            continue;
        }
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
        }
        match &desc.kind {
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Slice(pointee)
            | TypeKind::Pattern(pointee) => stack.push(*pointee),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Adt { args, kind, .. } => {
                let walk_args = !opaque_boundary
                    || matches!(kind, AdtKind::Opaque)
                    || desc.candidate() != RepresentationCandidate::None
                    || global_rc_or_weak_pointee_and_inner(table, ty, std_crate_ids).is_some()
                    || matches!(
                        desc.boundary_kind(),
                        BoundaryKind::StdHashMap
                            | BoundaryKind::StdHashSet
                            | BoundaryKind::HostHashMap
                    );
                if walk_args {
                    stack.extend(args.iter().copied());
                }
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        for f in fields {
                            if !opaque_boundary || !table.is_zst(f.ty) {
                                stack.push(f.ty);
                            }
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            for f in &v.fields {
                                if !opaque_boundary || !table.is_zst(f.ty) {
                                    stack.push(f.ty);
                                }
                            }
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            _ => {}
        }
    }
}

/// Iteratively collects any global `Rc`/`Arc`/`Weak` handle or `RcInner`/`ArcInner` reachable
/// inside `root_ty` and records them as disqualified in `acc`.
///
/// When `opaque_boundary` is `true` (JS export or external foreign call signature), traversal
/// stops at opaque JS handle wrappers (`HostBox<T>`, `JsFn`, `JsCallback`, `DisposableCallback`,
/// `Opaque`) and skips ZST `PhantomData` fields, matching `analysis::type_escape::child_escape_flags`.
fn disqualify_mentioned_rc_types_inner(
    ctx: DisqCtx<'_>,
    root_ty: TypeId,
    opaque_boundary: bool,
    reason: &str,
    acc: &mut NativeRcAuditAcc,
) {
    let DisqCtx {
        table,
        std_crate_ids,
        item_name,
        interns,
    } = ctx;
    if acc.disqualified_handles.is_all() {
        return;
    }
    let mut visited = BTreeSet::new();
    let mut stack = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        if global_rc_or_weak_pointee_and_inner(table, ty, std_crate_ids).is_some() {
            log_native_rc_disq(item_name, reason, ty, table, interns);
            acc.disqualified_handles.insert(ty);
        }
        let peeled = table.peeled(ty);
        if is_rc_or_arc_inner_ty(table, peeled, std_crate_ids) {
            log_native_rc_disq(item_name, reason, peeled, table, interns);
            acc.disqualified_inners.insert(peeled);
        }
        let Some(desc) = table.get(ty) else {
            continue;
        };
        if opaque_boundary
            && matches!(
                desc.boundary_kind(),
                BoundaryKind::HostBox
                    | BoundaryKind::JsFn
                    | BoundaryKind::JsCallback
                    | BoundaryKind::DisposableCallback
                    | BoundaryKind::Opaque
            )
        {
            continue;
        }
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
        }
        match &desc.kind {
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Slice(pointee)
            | TypeKind::Pattern(pointee) => stack.push(*pointee),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Adt { args, kind, .. } => {
                let walk_args = !opaque_boundary
                    || matches!(kind, AdtKind::Opaque)
                    || desc.candidate() != RepresentationCandidate::None
                    || matches!(
                        desc.boundary_kind(),
                        BoundaryKind::StdHashMap
                            | BoundaryKind::StdHashSet
                            | BoundaryKind::HostHashMap
                    );
                if walk_args {
                    stack.extend(args.iter().copied());
                }
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        for f in fields {
                            if !opaque_boundary || !table.is_zst(f.ty) {
                                stack.push(f.ty);
                            }
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            for f in &v.fields {
                                if !opaque_boundary || !table.is_zst(f.ty) {
                                    stack.push(f.ty);
                                }
                            }
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            _ => {}
        }
    }
}

/// Structurally audits a materialized `ConstTree` (`OpKind::Const` or `Body::Static`),
/// disqualifying any `Rc`/`Arc`/`Weak` actually constructed inside the constant while ignoring
/// inactive enum variants (such as `Option::<Rc<T>>::None`), uninitialized `ConstTree::Unit`,
/// and provenance-free dangling `Weak::new()` sentinels lowered by `lower::js::constant`.
pub(super) fn scan_const_tree_for_native_rc(
    tree: &ConstTree,
    root_ty: TypeId,
    table: &TypeTable,
    std_crate_ids: &BTreeSet<u64>,
    item_name: &str,
    interns: Option<&Interns>,
    acc: &mut NativeRcAuditAcc,
) {
    if acc.disqualified_handles.is_all() {
        return;
    }
    let mut stack: Vec<(&ConstTree, TypeId)> = vec![(tree, root_ty)];
    while let Some((node, ty)) = stack.pop() {
        if matches!(node, ConstTree::Unit) {
            continue;
        }
        let peeled = table.peeled(ty);
        if let Some((pointee_ty, _)) = global_rc_or_weak_pointee_and_inner(table, ty, std_crate_ids)
        {
            let dangling_sized_weak = global_weak_parts(table, ty).is_some()
                && table.get(pointee_ty).is_some_and(|d| d.layout.is_sized())
                && is_dangling_weak_const_tree(node);
            if !dangling_sized_weak {
                log_native_rc_disq(item_name, "const_tree_handle", ty, table, interns);
                acc.disqualified_handles.insert(ty);
            }
            continue;
        }
        if is_rc_or_arc_inner_ty(table, peeled, std_crate_ids) {
            log_native_rc_disq(item_name, "const_tree_inner", peeled, table, interns);
            acc.disqualified_inners.insert(peeled);
            continue;
        }
        match node {
            ConstTree::Unit
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::Global { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. } => {}
            ConstTree::Scalar { bits, .. } => {
                let core_ty = unwrap_transparent_stop_at_rc(table, ty, std_crate_ids);
                if core_ty != ty {
                    stack.push((node, core_ty));
                    continue;
                }
                if let Some(TypeKind::Adt {
                    kind:
                        AdtKind::Enum {
                            variants,
                            tag_layout: EnumTagLayout::Niche(niche),
                            ..
                        },
                    ..
                }) = table.get(core_ty).map(|d| &d.kind)
                {
                    let idx = crate::lower::js::value::niche_variant(
                        table,
                        variants.as_slice(),
                        niche,
                        *bits,
                    );
                    if idx == niche.untagged_variant.as_u32() {
                        if let Some(v) = variants.get(VariantIdx(idx)) {
                            for f in &v.fields {
                                if !table.is_zst(f.ty) {
                                    stack.push((node, f.ty));
                                }
                            }
                        }
                    }
                }
            }
            ConstTree::Reference(inner) => {
                if let Some(pt) = deref_one_unpeeled(table, ty) {
                    stack.push((inner, pt));
                }
            }
            ConstTree::Slice(elems) => {
                if let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
                    table.get(peeled).map(|d| &d.kind)
                {
                    for e in elems {
                        stack.push((e, *elem));
                    }
                }
            }
            ConstTree::ConstSlot { elements, .. } => {
                if let Some(pt) = deref_one_unpeeled(table, ty) {
                    let elem_ty = match table.get(table.peeled(pt)).map(|d| &d.kind) {
                        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                        _ => pt,
                    };
                    for e in elements {
                        stack.push((e, elem_ty));
                    }
                }
            }
            ConstTree::Variant { variant, fields } => {
                if fields.is_empty() {
                    continue;
                }
                if let Some(TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                }) = table.get(peeled).map(|d| &d.kind)
                {
                    if let Some(v) = variants.get(*variant) {
                        for (f_node, f_desc) in fields.iter().zip(&v.fields) {
                            stack.push((f_node, f_desc.ty));
                        }
                        continue;
                    }
                }
                disqualify_mentioned_rc_types_inner(
                    DisqCtx {
                        table,
                        std_crate_ids,
                        item_name,
                        interns,
                    },
                    ty,
                    false,
                    "const_tree_unmatched_variant",
                    acc,
                );
            }
            ConstTree::Aggregate(fields) => {
                let mut matched = false;
                for check_ty in [ty, peeled] {
                    let Some(desc) = table.get(check_ty) else {
                        continue;
                    };
                    match &desc.kind {
                        TypeKind::Adt {
                            kind:
                                AdtKind::Struct {
                                    fields: sfields, ..
                                },
                            ..
                        } if sfields.len() == fields.len() => {
                            for (f_node, f_desc) in fields.iter().zip(sfields) {
                                stack.push((f_node, f_desc.ty));
                            }
                            matched = true;
                            break;
                        }
                        TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        } if fields.iter().all(|f| matches!(f, ConstTree::Unit)) => {
                            matched = true;
                            break;
                        }
                        TypeKind::Tuple(elems) if elems.len() == fields.len() => {
                            for (f_node, &e_ty) in fields.iter().zip(elems) {
                                stack.push((f_node, e_ty));
                            }
                            matched = true;
                            break;
                        }
                        TypeKind::Array { element, .. } => {
                            for f_node in fields {
                                stack.push((f_node, *element));
                            }
                            matched = true;
                            break;
                        }
                        _ => {}
                    }
                }
                if !matched {
                    disqualify_mentioned_rc_types_inner(
                        DisqCtx {
                            table,
                            std_crate_ids,
                            item_name,
                            interns,
                        },
                        ty,
                        false,
                        "const_tree_unmatched_aggregate",
                        acc,
                    );
                }
            }
            ConstTree::Dyn { .. } => {
                disqualify_mentioned_rc_types_inner(
                    DisqCtx {
                        table,
                        std_crate_ids,
                        item_name,
                        interns,
                    },
                    ty,
                    false,
                    "const_tree_dyn",
                    acc,
                );
            }
        }
    }
}

/// Verifies that a byte-erased pointer produced by `CastKind::Transmute(NonNull<T> -> NonNull<u8>)`
/// (e.g. `alloc.deallocate(node.cast::<u8>(), layout)` in `BTreeMap` node cleanup) is strictly
/// consumed by allocator deallocation or null-checks and never dereferenced, sliced, stored, or
/// escaped to ordinary calls.
fn is_dealloc_only_u8_ptr(
    func: &Func,
    table: &TypeTable,
    std_crate_ids: &BTreeSet<u64>,
    root: ValueId,
    from: TypeId,
    to: TypeId,
) -> bool {
    let Some(pa) = extract_ptr_pointee_stop_at_rc(table, from, std_crate_ids) else {
        return false;
    };
    let Some(pb) = extract_ptr_pointee_stop_at_rc(table, to, std_crate_ids) else {
        return false;
    };
    if is_rc_or_arc_inner_ty(table, table.peeled(pa), std_crate_ids)
        || !matches!(
            table.get(table.peeled(pb)).map(|d| &d.kind),
            Some(TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            })
        )
    {
        return false;
    }
    let mut visited = BTreeSet::new();
    let mut worklist = vec![root];
    let mut saw_dealloc = false;
    while let Some(v) = worklist.pop() {
        if !visited.insert(v) {
            continue;
        }
        for block in &func.blocks {
            // Track value flow across branch/goto block parameters; reject return/throw escapes.
            match &block.term {
                mires_jir_ssa::repr::RTerm::Return(Some(r))
                | mires_jir_ssa::repr::RTerm::Throw(Some(r))
                    if *r == v =>
                {
                    return false;
                }
                mires_jir_ssa::repr::RTerm::Goto(t) => {
                    for (idx, &arg) in t.args.iter().enumerate() {
                        if arg == v {
                            let Some(&param) =
                                func.blocks.get(t.block).and_then(|tb| tb.params.get(idx))
                            else {
                                return false;
                            };
                            worklist.push(param);
                        }
                    }
                }
                mires_jir_ssa::repr::RTerm::Switch { cases, default, .. } => {
                    for t in cases
                        .iter()
                        .map(|c| &c.target)
                        .chain(std::iter::once(default))
                    {
                        for (idx, &arg) in t.args.iter().enumerate() {
                            if arg == v {
                                let Some(&param) =
                                    func.blocks.get(t.block).and_then(|tb| tb.params.get(idx))
                                else {
                                    return false;
                                };
                                worklist.push(param);
                            }
                        }
                    }
                }
                mires_jir_ssa::repr::RTerm::Invoke { normal, unwind, .. } => {
                    for t in [normal, unwind] {
                        for (idx, &arg) in t.args.iter().enumerate() {
                            if arg == v {
                                let Some(&param) =
                                    func.blocks.get(t.block).and_then(|tb| tb.params.get(idx))
                                else {
                                    return false;
                                };
                                worklist.push(param);
                            }
                        }
                    }
                }
                mires_jir_ssa::repr::RTerm::Return(_)
                | mires_jir_ssa::repr::RTerm::Throw(_)
                | mires_jir_ssa::repr::RTerm::Unreachable => {}
            }
            for op in block.all_ops() {
                let mut uses_v = false;
                op.kind.for_each_use(|used| {
                    if used == v {
                        uses_v = true;
                    }
                });
                if !uses_v {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        if let Some(res) = op.result {
                            worklist.push(res);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype | CastKind::PtrToPtr | CastKind::Transmute,
                        to: cto,
                        ..
                    } => {
                        let Some(cpt) = extract_ptr_pointee_stop_at_rc(table, *cto, std_crate_ids)
                        else {
                            return false;
                        };
                        if !table.is_zst(cpt)
                            && !matches!(
                                table.get(table.peeled(cpt)).map(|d| &d.kind),
                                Some(TypeKind::Integer {
                                    signed: false,
                                    width: IntWidth::W8,
                                })
                            )
                        {
                            return false;
                        }
                        if let Some(res) = op.result {
                            worklist.push(res);
                        }
                    }
                    OpKind::Field { base, .. } if *base == v => {
                        if let Some(res) = op.result {
                            worklist.push(res);
                        }
                    }
                    OpKind::Aggregate { fields, .. }
                        if fields.iter().filter(|&&f| f == v).count() == 1 =>
                    {
                        if let Some(res) = op.result {
                            worklist.push(res);
                        }
                    }
                    OpKind::Discriminant(_)
                    | OpKind::Binary {
                        op:
                            mires_object::jir::semantic::BinaryOp::Eq
                            | mires_object::jir::semantic::BinaryOp::Ne,
                        ..
                    }
                    | OpKind::Assert { .. }
                    | OpKind::Drop {
                        glue: mires_object::jir::semantic::DropGlue::None,
                        ..
                    } => {}
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::TypedDealloc
                                | StandardOperation::TypedDeallocRaw
                                | StandardOperation::ManagedDealloc,
                            )
                            | CallSemantic::GlobalAllocator,
                        ..
                    } => {
                        saw_dealloc = true;
                    }
                    other => {
                        if native_rc_debug_enabled() {
                            eprintln!("[native-rc.dealloc-u8-reject] op={other:?}");
                        }
                        return false;
                    }
                }
            }
        }
    }
    saw_dealloc
}

fn check_transmute_pair(
    ctx: DisqCtx<'_>,
    func: Option<&Func>,
    result: Option<ValueId>,
    from: TypeId,
    to: TypeId,
    acc: &mut NativeRcAuditAcc,
) {
    if transmute_preserves_rc_repr(ctx.table, from, to, ctx.std_crate_ids, 0) {
        return;
    }
    if let (Some(f), Some(res)) = (func, result) {
        if is_dealloc_only_u8_ptr(f, ctx.table, ctx.std_crate_ids, res, from, to) {
            return;
        }
    }
    let before = (
        acc.disqualified_handles.exact_len(),
        acc.disqualified_inners.len(),
    );
    disqualify_mentioned_rc_types_inner(ctx, from, false, "transmute_from", acc);
    disqualify_mentioned_rc_types_inner(ctx, to, false, "transmute_to", acc);
    disqualify_intrusive_mentioned_structs(ctx, from, false, "intrusive_transmute_from", acc);
    disqualify_intrusive_mentioned_structs(ctx, to, false, "intrusive_transmute_to", acc);
    if native_rc_debug_enabled()
        && (
            acc.disqualified_handles.exact_len(),
            acc.disqualified_inners.len(),
        ) != before
    {
        let from_kind = ctx.table.get(from).map(|d| &d.kind);
        let to_kind = ctx.table.get(to).map(|d| &d.kind);
        eprintln!(
            "[native-rc.transmute] item={} from={} ({from_kind:?}) -> to={} ({to_kind:?})",
            ctx.item_name,
            fmt_ty_label(from, ctx.table, ctx.interns),
            fmt_ty_label(to, ctx.table, ctx.interns),
        );
    }
}

fn is_small_const_addr_simple(func: &Func, table: &TypeTable, mut v: ValueId) -> bool {
    for _ in 0..8 {
        let mut found = None;
        'search: for block in &func.blocks {
            for op in block.all_ops() {
                if op.result == Some(v) {
                    found = Some(op);
                    break 'search;
                }
            }
        }
        let Some(def) = found else {
            return false;
        };
        match &def.kind {
            OpKind::Const(ConstTree::Scalar { bits, .. }) => return *bits < 4096,
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } => v = *src,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: src,
                from,
                ..
            } if table
                .int_info(table.peeled(*from))
                .is_some_and(|(signed, _)| !signed) =>
            {
                v = *src;
            }
            _ => return false,
        }
    }
    false
}

fn record_raw_ptr_cast_edge(
    table: &TypeTable,
    std_crate_ids: &BTreeSet<u64>,
    from: TypeId,
    to: TypeId,
    acc: &mut NativeRcAuditAcc,
) {
    if let (Some(from_pt), Some(to_pt)) = (
        extract_ptr_pointee_stop_at_rc(table, from, std_crate_ids),
        extract_ptr_pointee_stop_at_rc(table, to, std_crate_ids),
    ) {
        let a = table.peeled(from_pt);
        let b = table.peeled(to_pt);
        if a != b {
            acc.raw_ptr_cast_edges.insert((a, b));
            if !table.is_zst(from_pt) && !table.is_zst(to_pt) {
                acc.non_zst_raw_ptr_cast_pointees.insert(a);
                acc.non_zst_raw_ptr_cast_pointees.insert(b);
            }
        }
    }
}

fn scan_cast_for_native_rc(
    ctx: DisqCtx<'_>,
    func: &Func,
    link_table: &BTreeMap<JsName, LinkItem>,
    op: &mires_jir_ssa::repr::Op,
    acc: &mut NativeRcAuditAcc,
) {
    let OpKind::Cast { kind, v, from, to } = &op.kind else {
        return;
    };
    let result = op.result;
    let v = *v;
    let from = *from;
    let to = *to;
    let DisqCtx {
        table,
        std_crate_ids,
        item_name,
        interns,
    } = ctx;
    match kind {
        CastKind::PointerCoercion | CastKind::DynUpcast { .. } => {
            if let Some(TypeKind::FnDef {
                instance: Some(inst),
                ..
            }) = table.get(table.peeled(from)).map(|d| &d.kind)
            {
                if let Some(sym) = interns.and_then(|i| i.str(inst.link_name)) {
                    if let Some((op, target)) = classify_rc_plan_item_target(link_table.get(sym)) {
                        acc.record_rc_op_target(Some(table), op, Some(target));
                        acc.record_intrusive_rc_op_target(
                            Some(table),
                            std_crate_ids,
                            op,
                            Some(target),
                        );
                    }
                }
            }
            let from = peel_transparent_to_rc_or_weak(table, from, std_crate_ids);
            let to = peel_transparent_to_rc_or_weak(table, to, std_crate_ids);
            let from_rc = global_rc_or_weak_pointee_and_inner(table, from, std_crate_ids).is_some();
            let to_rc = global_rc_or_weak_pointee_and_inner(table, to, std_crate_ids).is_some();
            if from_rc {
                acc.intrusive_disq_handles.insert(from);
            }
            if to_rc {
                acc.intrusive_disq_handles.insert(to);
            }
            if from_rc && to_rc {
                acc.equiv_edges.insert((from, to));
            } else if from_rc {
                log_native_rc_disq(item_name, "coerce_from_rc_only", from, table, interns);
                acc.disqualified_handles.insert(from);
            } else if to_rc {
                log_native_rc_disq(item_name, "coerce_to_rc_only", to, table, interns);
                acc.disqualified_handles.insert(to);
            } else {
                record_raw_ptr_cast_edge(table, std_crate_ids, from, to, acc);
            }
        }
        CastKind::PtrToPtr => {
            record_raw_ptr_cast_edge(table, std_crate_ids, from, to, acc);
            if let Some(to_pt) = extract_ptr_pointee_stop_at_rc(table, to, std_crate_ids) {
                let peeled_to = table.peeled(to_pt);
                if is_indirect_struct_ty(table, peeled_to) {
                    acc.intrusive_raw_ptr_pointees.insert(peeled_to);
                }
            }
            let from_pt = peel_ptr_pointee(table, from);
            let to_pt = peel_ptr_pointee(table, to);
            let from_inner = from_pt.filter(|&p| is_rc_or_arc_inner_ty(table, p, std_crate_ids));
            let to_inner = to_pt.filter(|&p| is_rc_or_arc_inner_ty(table, p, std_crate_ids));
            let harmless_addr_eq = from_inner.is_some() && to_pt.is_some_and(|p| table.is_zst(p));
            if !harmless_addr_eq {
                if let Some(a) = from_inner {
                    log_native_rc_disq(item_name, "ptr_to_ptr_from_inner", a, table, interns);
                    acc.disqualified_inners.insert(a);
                }
                if let Some(b) = to_inner {
                    log_native_rc_disq(item_name, "ptr_to_ptr_to_inner", b, table, interns);
                    acc.disqualified_inners.insert(b);
                }
                if let (Some(a), Some(b)) = (from_inner, to_inner) {
                    acc.equiv_edges.insert((a, b));
                }
            }
        }
        CastKind::Transmute => {
            if let (Some(from_pt), Some(to_pt)) = (
                extract_ptr_pointee_stop_at_rc(table, from, std_crate_ids),
                extract_ptr_pointee_stop_at_rc(table, to, std_crate_ids),
            ) {
                let a = table.peeled(from_pt);
                let b = table.peeled(to_pt);
                if a != b {
                    acc.raw_ptr_cast_edges.insert((a, b));
                    if !table.is_zst(from_pt) && !table.is_zst(to_pt) {
                        acc.non_zst_raw_ptr_cast_pointees.insert(a);
                        acc.non_zst_raw_ptr_cast_pointees.insert(b);
                    }
                }
            } else if let Some(to_pt) = extract_ptr_pointee_stop_at_rc(table, to, std_crate_ids) {
                if !is_small_const_addr_simple(func, table, v) {
                    acc.raw_int_to_ptr_pointees.insert(table.peeled(to_pt));
                }
            }
            check_transmute_pair(ctx, Some(func), result, from, to, acc);
        }
        CastKind::PointerWithExposedProvenance => {
            if let Some(to_pt) = extract_ptr_pointee_stop_at_rc(table, to, std_crate_ids) {
                if !is_small_const_addr_simple(func, table, v) {
                    acc.raw_int_to_ptr_pointees.insert(table.peeled(to_pt));
                }
            }
            for ty in [from, to] {
                if let Some(pt) = peel_ptr_pointee(table, ty) {
                    if is_rc_or_arc_inner_ty(table, pt, std_crate_ids) {
                        log_native_rc_disq(item_name, "ptr_provenance_inner", pt, table, interns);
                        acc.disqualified_inners.insert(pt);
                    }
                }
            }
        }
        CastKind::PointerExposeProvenance | CastKind::FnPtrToPtr => {
            for ty in [from, to] {
                if let Some(pt) = peel_ptr_pointee(table, ty) {
                    if is_rc_or_arc_inner_ty(table, pt, std_crate_ids) {
                        log_native_rc_disq(item_name, "ptr_provenance_inner", pt, table, interns);
                        acc.disqualified_inners.insert(pt);
                    }
                }
            }
        }
        CastKind::Subtype
        | CastKind::IntToInt
        | CastKind::FloatToInt
        | CastKind::FloatToFloat
        | CastKind::IntToFloat => {}
    }
}

/// Same-block ephemeral `NativeRcDowngrade -> NativeWeakPtrEq -> NativeWeakDrop / Drop`
/// operations whose temporary `$wc += 1` / `$wc -= 1` mutation is strictly unobservable.
///
/// Soundness: every `Weak` recorded here is created by `NativeRcDowngrade(&rc)` inside a single
/// basic block, never escapes that block or its terminator, is consumed solely by
/// `NativeWeakPtrEq` and a matching `NativeWeakDrop` / `OpKind::Drop` in that same block, and
/// has ZERO intervening calls, host ops, intrinsics, `StoreThrough` writes, or non-ephemeral
/// drops between downgrade and final weak drop. Because `&rc` is live (`$rc >= 1`, `$wc >= 1`),
/// eliding `+$wc` / `-$wc` is observationally identical in every execution.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct EphemeralPtrEqWeakOps {
    /// Result `ValueId` of each elided `NativeRcDowngrade`.
    pub(crate) elided_downgrade_vals: BTreeSet<ValueId>,
    /// All SSA `ValueId` aliases of elided ephemeral `Weak` values (for `OpKind::Drop(Value)`).
    pub(crate) elided_weak_vals: BTreeSet<ValueId>,
    /// Single-store same-block `CellId`s holding ONLY an elided ephemeral `Weak`.
    pub(crate) elided_weak_cells: BTreeSet<CellId>,
    /// `&mut Weak` argument `ValueId`s passed to elided `NativeWeakDrop` calls.
    pub(crate) elided_weak_drop_args: BTreeSet<ValueId>,
    /// `(block_idx, op_idx)` of `NativeRcDowngrade`, `NativeWeakDrop`, and both-sides-ephemeral
    /// `NativeWeakPtrEq` ops that should NOT mark `count_observed_handles`.
    pub(crate) elided_ops: BTreeSet<(usize, usize)>,
}

/// Recognizes same-block ephemeral `NativeRcDowngrade + NativeWeakPtrEq + NativeWeakDrop / Drop`
/// chains (generated by `Rc::ptr_eq` on unsized `T`, e.g. `Rc<dyn Fn>`). Fails closed on any
/// cross-block flow, escape, other `Weak` op, or intervening arbitrary call/drop/store.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass block verifier checking ephemeral NativeRcDowngrade + NativeWeakPtrEq + NativeWeakDrop chains"
)]
pub(crate) fn find_ephemeral_ptr_eq_weak_ops(
    func: &Func,
    table: &TypeTable,
) -> EphemeralPtrEqWeakOps {
    let mut blocks_with_ptr_eq = Vec::new();
    for (bi, block) in func.blocks.iter().enumerate() {
        if block.plain_ops.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                    ..
                }
            ) || matches!(
                &op.kind,
                OpKind::NativeRc(rc) if matches!(rc.action, NativeRcAction::WeakPtrEq { .. })
            )
        }) {
            blocks_with_ptr_eq.push(bi);
        }
    }
    if blocks_with_ptr_eq.is_empty() {
        return EphemeralPtrEqWeakOps::default();
    }

    // Track per-value and per-cell block locality across the entire function (including terms).
    const MULTI_BLOCK: u32 = u32::MAX - 1;
    const UNSEEN_BLOCK: u32 = u32::MAX;
    let mut val_use_block = vec![UNSEEN_BLOCK; func.values.len()];
    let mut val_in_term = vec![false; func.values.len()];
    let mut cell_use_block = vec![UNSEEN_BLOCK; func.cells.len()];
    let mut cell_in_term = vec![false; func.cells.len()];
    let mut cell_store_count = vec![0u32; func.cells.len()];

    let mark_block = |slot: &mut u32, bi: u32| {
        if *slot == UNSEEN_BLOCK {
            *slot = bi;
        } else if *slot != bi {
            *slot = MULTI_BLOCK;
        }
    };
    let record_op_cells =
        |kind: &OpKind, bi: u32, cell_use_block: &mut [u32], cell_store_count: &mut [u32]| {
            let mut mark_cell = |c: CellId, is_store: bool| {
                if let Some(slot) = cell_use_block.get_mut(c.0 as usize) {
                    mark_block(slot, bi);
                }
                if is_store {
                    if let Some(cnt) = cell_store_count.get_mut(c.0 as usize) {
                        *cnt = cnt.saturating_add(1);
                    }
                }
            };
            match kind {
                OpKind::CellAlloc(c) | OpKind::CellLoad(c) => mark_cell(*c, false),
                OpKind::CellStore { cell, .. } => mark_cell(*cell, true),
                OpKind::BorrowView {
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
                } => mark_cell(*c, false),
                _ => {}
            }
        };

    for (bi_usize, block) in func.blocks.iter().enumerate() {
        let bi = bi_usize as u32;
        for op in &block.plain_ops {
            op.kind.for_each_use(|u| {
                if let Some(slot) = val_use_block.get_mut(u.0 as usize) {
                    mark_block(slot, bi);
                }
            });
            record_op_cells(&op.kind, bi, &mut cell_use_block, &mut cell_store_count);
        }
        block.term.for_each_use(|u| {
            if let Some(slot) = val_use_block.get_mut(u.0 as usize) {
                mark_block(slot, bi);
            }
            if let Some(flag) = val_in_term.get_mut(u.0 as usize) {
                *flag = true;
            }
        });
        if let mires_jir_ssa::repr::RTerm::Invoke { op, .. } = &block.term {
            record_op_cells(&op.kind, bi, &mut cell_use_block, &mut cell_store_count);
            match &op.kind {
                OpKind::CellAlloc(c)
                | OpKind::CellLoad(c)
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
                _ => {}
            }
        }
    }

    let val_local_to_block = |v: ValueId, bi: u32| -> bool {
        let idx = v.0 as usize;
        !val_in_term.get(idx).copied().unwrap_or(true)
            && matches!(
                val_use_block.get(idx).copied(),
                Some(b) if b == bi || b == UNSEEN_BLOCK
            )
    };
    let cell_local_single_store = |c: CellId, bi: u32| -> bool {
        let idx = c.0 as usize;
        !cell_in_term.get(idx).copied().unwrap_or(true)
            && cell_store_count.get(idx).copied() == Some(1)
            && cell_use_block.get(idx).copied() == Some(bi)
    };

    struct EphemeralCand {
        downgrade_val: ValueId,
        start_idx: usize,
        last_idx: usize,
        weak_vals: BTreeSet<ValueId>,
        weak_cells: BTreeSet<CellId>,
        weak_refs: BTreeSet<ValueId>,
        drop_args: Vec<ValueId>,
        drop_op_indices: Vec<usize>,
    }

    let mut out = EphemeralPtrEqWeakOps::default();

    for bi_usize in blocks_with_ptr_eq {
        let bi = bi_usize as u32;
        let ops = &func.blocks[mires_jir_ssa::repr::RBlockId(bi)].plain_ops;
        let mut cands: Vec<EphemeralCand> = Vec::new();

        for (start_idx, op) in ops.iter().enumerate() {
            let is_downgrade = match &op.kind {
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                    args,
                    ..
                } => args.len() == 1,
                OpKind::NativeRc(rc) => matches!(rc.action, NativeRcAction::Downgrade { .. }),
                _ => false,
            };
            let (Some(w), true) = (op.result, is_downgrade) else {
                continue;
            };
            if !func.ty(w).is_some_and(|t| is_global_weak_ty(table, t))
                || !val_local_to_block(w, bi)
            {
                continue;
            }

            let mut weak_vals = BTreeSet::from([w]);
            let mut weak_cells = BTreeSet::new();
            let mut weak_refs = BTreeSet::new();
            let mut drop_args = Vec::new();
            let mut drop_op_indices = Vec::new();
            let mut saw_ptr_eq = false;
            let mut saw_drop = false;
            let mut last_idx = start_idx;
            let mut valid = true;

            // Fixed-point growth over same-block uses of `weak_vals`, `weak_cells`, `weak_refs`.
            let mut changed = true;
            while changed && valid {
                changed = false;
                for (idx, uop) in ops.iter().enumerate() {
                    let mut touches_val_or_ref = false;
                    uop.kind.for_each_use(|u| {
                        if weak_vals.contains(&u) || weak_refs.contains(&u) {
                            touches_val_or_ref = true;
                        }
                    });
                    let touches_cell = match &uop.kind {
                        OpKind::CellAlloc(c) => {
                            if weak_cells.contains(c) {
                                continue;
                            }
                            false
                        }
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
                        _ => false,
                    };
                    if !touches_val_or_ref && !touches_cell {
                        continue;
                    }
                    if idx <= start_idx {
                        valid = false;
                        break;
                    }
                    last_idx = last_idx.max(idx);
                    match &uop.kind {
                        OpKind::Copy(u)
                        | OpKind::Move(u)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: u,
                            ..
                        } if weak_vals.contains(u) => {
                            let Some(r) = uop.result.filter(|&r| val_local_to_block(r, bi)) else {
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
                            let Some(r) = uop.result.filter(|&r| val_local_to_block(r, bi)) else {
                                valid = false;
                                break;
                            };
                            if weak_refs.insert(r) {
                                changed = true;
                            }
                        }
                        OpKind::CellStore { cell, v } if weak_vals.contains(v) => {
                            if !cell_local_single_store(*cell, bi) {
                                valid = false;
                                break;
                            }
                            if weak_cells.insert(*cell) {
                                changed = true;
                            }
                        }
                        OpKind::CellLoad(c) if weak_cells.contains(c) => {
                            let Some(r) = uop.result.filter(|&r| val_local_to_block(r, bi)) else {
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
                            let Some(r) = uop.result.filter(|&r| val_local_to_block(r, bi)) else {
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
                            let Some(r) = uop.result.filter(|&r| val_local_to_block(r, bi)) else {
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
                        OpKind::NativeRc(rc)
                            if matches!(
                                rc.action,
                                NativeRcAction::WeakPtrEq { lhs, rhs }
                                    if !weak_vals.contains(&lhs)
                                        && !weak_vals.contains(&rhs)
                                        && (weak_refs.contains(&lhs) || weak_refs.contains(&rhs))
                            ) =>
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
                            drop_op_indices.push(idx);
                        }
                        OpKind::NativeRc(rc)
                            if matches!(
                                rc.action,
                                NativeRcAction::WeakDrop { recv } if weak_refs.contains(&recv)
                            ) =>
                        {
                            if let NativeRcAction::WeakDrop { recv } = rc.action {
                                saw_drop = true;
                                drop_args.push(recv);
                                drop_op_indices.push(idx);
                            }
                        }
                        OpKind::Drop {
                            root: Root::Value(rv),
                            path,
                            ..
                        } if path.is_empty() && weak_vals.contains(rv) => {
                            saw_drop = true;
                            drop_op_indices.push(idx);
                        }
                        OpKind::Drop {
                            root: Root::Cell(c),
                            path,
                            ..
                        } if path.is_empty() && weak_cells.contains(c) => {
                            saw_drop = true;
                            drop_op_indices.push(idx);
                        }
                        _ => {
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
            drop_op_indices.sort_unstable();
            drop_op_indices.dedup();
            cands.push(EphemeralCand {
                downgrade_val: w,
                start_idx,
                last_idx,
                weak_vals,
                weak_cells,
                weak_refs,
                drop_args,
                drop_op_indices,
            });
        }

        // Fixed-point filter: keep only candidates whose `[start_idx + 1 ..= last_idx]` window
        // contains ZERO arbitrary calls/host/intrinsic/store-through ops and whose only non-None
        // `Drop` / `NativeWeakDrop` / `NativeRcDowngrade` ops belong to surviving candidates in
        // this same block (or `NativeWeakPtrEq`).
        let mut alive = vec![true; cands.len()];
        loop {
            let mut allowed_drop_ops = BTreeSet::new();
            for (ci, c) in cands.iter().enumerate() {
                if alive[ci] {
                    allowed_drop_ops.extend(c.drop_op_indices.iter().copied());
                }
            }
            let mut removed_any = false;
            for (ci, c) in cands.iter().enumerate() {
                if !alive[ci] {
                    continue;
                }
                let window_ok = (c.start_idx + 1..=c.last_idx).all(|k| match &ops[k].kind {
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
                                | StandardOperation::NativeWeakPtrEq,
                            ),
                        ..
                    } => true,
                    OpKind::NativeRc(rc)
                        if matches!(
                            rc.action,
                            NativeRcAction::Downgrade { .. } | NativeRcAction::WeakPtrEq { .. }
                        ) =>
                    {
                        true
                    }
                    OpKind::Call {
                        semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
                        ..
                    }
                    | OpKind::Drop { .. } => allowed_drop_ops.contains(&k),
                    OpKind::NativeRc(rc)
                        if matches!(rc.action, NativeRcAction::WeakDrop { .. }) =>
                    {
                        allowed_drop_ops.contains(&k)
                    }
                    _ => false,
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

        let mut accepted_weak_refs = BTreeSet::new();
        for (ci, c) in cands.into_iter().enumerate() {
            if !alive[ci] {
                continue;
            }
            out.elided_downgrade_vals.insert(c.downgrade_val);
            out.elided_weak_vals.extend(c.weak_vals);
            out.elided_weak_cells.extend(c.weak_cells);
            accepted_weak_refs.extend(c.weak_refs);
            out.elided_weak_drop_args.extend(c.drop_args);
            out.elided_ops.insert((bi_usize, c.start_idx));
            for drop_idx in c.drop_op_indices {
                out.elided_ops.insert((bi_usize, drop_idx));
            }
        }

        // Only mark `NativeWeakPtrEq(a, b)` as count-unobserved when BOTH operands come from
        // accepted ephemeral downgrades in this block.
        for (idx, op) in ops.iter().enumerate() {
            match &op.kind {
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                    args,
                    ..
                } if args.len() == 2
                    && accepted_weak_refs.contains(&args[0])
                    && accepted_weak_refs.contains(&args[1]) =>
                {
                    out.elided_ops.insert((bi_usize, idx));
                }
                OpKind::NativeRc(rc)
                    if matches!(
                        rc.action,
                        NativeRcAction::WeakPtrEq { lhs, rhs }
                            if accepted_weak_refs.contains(&lhs)
                                && accepted_weak_refs.contains(&rhs)
                    ) =>
                {
                    out.elided_ops.insert((bi_usize, idx));
                }
                _ => {}
            }
        }
    }

    out
}

fn native_rc_action_to_std_op(action: &NativeRcAction) -> StandardOperation {
    match action {
        NativeRcAction::New { .. } => StandardOperation::NativeRcNew,
        NativeRcAction::FromVec { .. } => StandardOperation::NativeRcFromVec,
        NativeRcAction::FromSliceCopy { .. } => StandardOperation::NativeRcFromSliceCopy,
        NativeRcAction::FromStr { .. } => StandardOperation::NativeRcFromStr,
        NativeRcAction::FromString { .. } => StandardOperation::NativeRcFromString,
        NativeRcAction::NewCyclicAlloc => StandardOperation::NativeRcNewCyclicAlloc,
        NativeRcAction::NewCyclicInit { .. } => StandardOperation::NativeRcNewCyclicInit,
        NativeRcAction::WeakNew => StandardOperation::NativeWeakNew,
        NativeRcAction::Clone { .. } => StandardOperation::NativeRcClone,
        NativeRcAction::Drop { .. } => StandardOperation::NativeRcDrop,
        NativeRcAction::Downgrade { .. } => StandardOperation::NativeRcDowngrade,
        NativeRcAction::DetachWeak { .. } => StandardOperation::NativeRcDetachWeak,
        NativeRcAction::TryTake { .. } => StandardOperation::NativeRcTryTake,
        NativeRcAction::DowncastUnchecked { .. } => StandardOperation::NativeRcDowncastUnchecked,
        NativeRcAction::WeakClone { .. } => StandardOperation::NativeWeakClone,
        NativeRcAction::WeakDrop { .. } => StandardOperation::NativeWeakDrop,
        NativeRcAction::WeakUpgrade { .. } => StandardOperation::NativeWeakUpgrade,
        NativeRcAction::Deref { .. } => StandardOperation::NativeRcDeref,
        NativeRcAction::GetMutUnchecked { .. } => StandardOperation::NativeRcGetMutUnchecked,
        NativeRcAction::StrongCount { .. } => StandardOperation::NativeRcStrongCount,
        NativeRcAction::WeakCount { .. } => StandardOperation::NativeRcWeakCount,
        NativeRcAction::IsUnique { .. } => StandardOperation::NativeRcIsUnique,
        NativeRcAction::PtrEq {
            check_meta: false, ..
        } => StandardOperation::RcPtrEq,
        NativeRcAction::PtrEq {
            check_meta: true, ..
        } => StandardOperation::RcSameAlloc,
        NativeRcAction::WeakStrongCount { .. } => StandardOperation::NativeWeakStrongCount,
        NativeRcAction::WeakWeakCount { .. } => StandardOperation::NativeWeakWeakCount,
        NativeRcAction::WeakPtrEq { .. } => StandardOperation::NativeWeakPtrEq,
        NativeRcAction::AsPtr { .. } => StandardOperation::NativeRcAsPtr,
        NativeRcAction::IntoRaw { .. } => StandardOperation::NativeRcIntoRaw,
        NativeRcAction::FromRaw { .. } => StandardOperation::NativeRcFromRaw,
        NativeRcAction::IncStrong { .. } => StandardOperation::NativeRcIncStrong,
        NativeRcAction::DecStrong { .. } => StandardOperation::NativeRcDecStrong,
        NativeRcAction::WeakAsPtr { .. } => StandardOperation::NativeWeakAsPtr,
        NativeRcAction::WeakIntoRaw { .. } => StandardOperation::NativeWeakIntoRaw,
        NativeRcAction::WeakFromRaw { .. } => StandardOperation::NativeWeakFromRaw,
    }
}

fn scan_call_or_native_rc_for_audit(
    ctx: DisqCtx<'_>,
    func: &Func,
    link_table: &BTreeMap<JsName, LinkItem>,
    container_modes: Option<(bool, bool, &BTreeSet<TypeId>)>,
    op: &mires_jir_ssa::repr::Op,
    skip_count: bool,
    acc: &mut NativeRcAuditAcc,
) {
    match &op.kind {
        OpKind::Call { .. } => {
            scan_call_for_native_rc(ctx, func, link_table, container_modes, op, skip_count, acc);
        }
        OpKind::NativeRc(rc) => {
            scan_native_rc_op_for_audit(ctx, func, container_modes, op, rc, skip_count, acc);
        }
        _ => {}
    }
}

fn scan_native_rc_op_for_audit(
    ctx: DisqCtx<'_>,
    func: &Func,
    container_modes: Option<(bool, bool, &BTreeSet<TypeId>)>,
    op: &mires_jir_ssa::repr::Op,
    rc: &NativeRcOp,
    skip_count_observed: bool,
    acc: &mut NativeRcAuditAcc,
) {
    let DisqCtx {
        table,
        item_name,
        interns,
        ..
    } = ctx;
    let std_op = native_rc_action_to_std_op(&rc.action);
    let target = Some(match rc.meta.handle_ty {
        Some(handle_ty) => NativeRcHookTarget::Handle(handle_ty),
        None => NativeRcHookTarget::Pointee(rc.meta.pointee_ty),
    });
    if !skip_count_observed
        && !rc.meta.ephemeral_weak
        && (std_op_needs_rc_raw_map(std_op) || std_op_observes_rc_count(std_op))
    {
        acc.record_rc_op_target(Some(table), std_op, target);
    }
    if std_op_disqualifies_intrusive_rc(std_op) || std_op_produces_rc_raw_ptr(std_op) {
        acc.record_intrusive_rc_op_target(Some(table), ctx.std_crate_ids, std_op, target);
    }
    match rc.action {
        NativeRcAction::FromVec { vec } => {
            if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                let arg0_peeled = func.ty(vec).map(|vt| table.peeled(vt));
                match container_modes {
                    Some((native_vec_enabled, _, disqualified_vecs)) => {
                        let vec_ok = native_vec_enabled
                            && arg0_peeled.is_some_and(|vt| !disqualified_vecs.contains(&vt));
                        if !vec_ok {
                            log_native_rc_disq(
                                item_name,
                                "from_vec_disqualified_vec",
                                res_ty,
                                table,
                                interns,
                            );
                            acc.disqualified_handles.insert(res_ty);
                        }
                    }
                    None => {
                        acc.from_vec_deps.insert((arg0_peeled, res_ty));
                    }
                }
            }
        }
        NativeRcAction::DowncastUnchecked { rc: src, .. } => {
            if let (Some(src_ty), Some(res_ty)) = (func.ty(src), op.result.and_then(|r| func.ty(r)))
            {
                acc.intrusive_disq_handles.insert(src_ty);
                acc.intrusive_disq_handles.insert(res_ty);
                if global_rc_or_weak_pointee_and_inner(table, src_ty, ctx.std_crate_ids).is_some()
                    && global_rc_or_weak_pointee_and_inner(table, res_ty, ctx.std_crate_ids)
                        .is_some()
                {
                    acc.equiv_edges.insert((src_ty, res_ty));
                } else {
                    acc.disqualified_handles.insert(src_ty);
                    acc.disqualified_handles.insert(res_ty);
                }
            }
        }
        NativeRcAction::FromString { .. } => {
            if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                match container_modes {
                    Some((_, native_string_enabled, _)) => {
                        if !native_string_enabled {
                            log_native_rc_disq(
                                item_name,
                                "from_string_no_native_string",
                                res_ty,
                                table,
                                interns,
                            );
                            acc.disqualified_handles.insert(res_ty);
                        }
                    }
                    None => {
                        acc.from_string_deps.insert(res_ty);
                    }
                }
            }
        }
        _ => {}
    }
}

fn scan_call_for_native_rc(
    ctx: DisqCtx<'_>,
    func: &Func,
    link_table: &BTreeMap<JsName, LinkItem>,
    container_modes: Option<(bool, bool, &BTreeSet<TypeId>)>,
    op: &mires_jir_ssa::repr::Op,
    skip_count_observed: bool,
    acc: &mut NativeRcAuditAcc,
) {
    let OpKind::Call {
        callee,
        args,
        semantic,
        ..
    } = &op.kind
    else {
        return;
    };
    let DisqCtx {
        table,
        item_name,
        interns,
        ..
    } = ctx;
    if let CallSemantic::Standard(std_op) = *semantic {
        if !skip_count_observed
            && (std_op_needs_rc_raw_map(std_op) || std_op_observes_rc_count(std_op))
        {
            let target = classify_rc_op_target_for_plan(func, table, op.result, std_op, args);
            acc.record_rc_op_target(Some(table), std_op, target);
        }
        if std_op_disqualifies_intrusive_rc(std_op) || std_op_produces_rc_raw_ptr(std_op) {
            let target = classify_rc_op_target_for_plan(func, table, op.result, std_op, args);
            acc.record_intrusive_rc_op_target(Some(table), ctx.std_crate_ids, std_op, target);
        }
        if std_op == StandardOperation::NativeRcFromVec {
            if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                let arg0_peeled = args
                    .first()
                    .and_then(|&a| func.ty(a))
                    .map(|vt| table.peeled(vt));
                match container_modes {
                    Some((native_vec_enabled, _, disqualified_vecs)) => {
                        let vec_ok = native_vec_enabled
                            && arg0_peeled.is_some_and(|vt| !disqualified_vecs.contains(&vt));
                        if !vec_ok {
                            log_native_rc_disq(
                                item_name,
                                "from_vec_disqualified_vec",
                                res_ty,
                                table,
                                interns,
                            );
                            acc.disqualified_handles.insert(res_ty);
                        }
                    }
                    None => {
                        acc.from_vec_deps.insert((arg0_peeled, res_ty));
                    }
                }
            }
        } else if std_op == StandardOperation::NativeRcDowncastUnchecked {
            if let (Some(src_ty), Some(res_ty)) = (
                args.first().and_then(|&a| func.ty(a)),
                op.result.and_then(|r| func.ty(r)),
            ) {
                acc.intrusive_disq_handles.insert(src_ty);
                acc.intrusive_disq_handles.insert(res_ty);
                if global_rc_or_weak_pointee_and_inner(table, src_ty, ctx.std_crate_ids).is_some()
                    && global_rc_or_weak_pointee_and_inner(table, res_ty, ctx.std_crate_ids)
                        .is_some()
                {
                    acc.equiv_edges.insert((src_ty, res_ty));
                } else {
                    acc.disqualified_handles.insert(src_ty);
                    acc.disqualified_handles.insert(res_ty);
                }
            }
        } else if std_op == StandardOperation::NativeRcFromString {
            if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                match container_modes {
                    Some((_, native_string_enabled, _)) => {
                        if !native_string_enabled {
                            log_native_rc_disq(
                                item_name,
                                "from_string_no_native_string",
                                res_ty,
                                table,
                                interns,
                            );
                            acc.disqualified_handles.insert(res_ty);
                        }
                    }
                    None => {
                        acc.from_string_deps.insert(res_ty);
                    }
                }
            }
        }
    } else if let CallSemantic::Host(payload) = semantic {
        if let Some(interns) = interns {
            if !is_intrusive_safe_host_payload(interns, payload) {
                for &arg in args {
                    if let Some(aty) = func.ty(arg) {
                        disqualify_intrusive_mentioned_structs(
                            ctx,
                            aty,
                            true,
                            "intrusive_host_call_arg",
                            acc,
                        );
                    }
                }
                if let Some(rty) = op.result.and_then(|r| func.ty(r)) {
                    disqualify_intrusive_mentioned_structs(
                        ctx,
                        rty,
                        true,
                        "intrusive_host_call_ret",
                        acc,
                    );
                }
            }
        }
    } else if let RCallee::Direct { link_name, .. } = callee {
        if let Some(sym) = interns.and_then(|i| i.str(*link_name)) {
            if let Some((std_op, target)) = classify_rc_plan_item_target(link_table.get(sym)) {
                acc.record_rc_op_target(Some(table), std_op, Some(target));
                acc.record_intrusive_rc_op_target(
                    Some(table),
                    ctx.std_crate_ids,
                    std_op,
                    Some(target),
                );
            }
        }
    }
    if let RCallee::Foreign { symbol, .. } = callee {
        let is_internal_fn = interns
            .and_then(|i| i.str(*symbol))
            .is_some_and(|s| link_table.get(s).is_some_and(|it| it.kind == ItemKind::Fn));
        if !is_internal_fn {
            for &arg in args {
                if let Some(aty) = func.ty(arg) {
                    disqualify_mentioned_rc_types_inner(ctx, aty, true, "foreign_arg", acc);
                    disqualify_intrusive_mentioned_structs(
                        ctx,
                        aty,
                        true,
                        "intrusive_foreign_arg",
                        acc,
                    );
                }
            }
            if let Some(rty) = op.result.and_then(|r| func.ty(r)) {
                disqualify_mentioned_rc_types_inner(ctx, rty, true, "foreign_ret", acc);
                disqualify_intrusive_mentioned_structs(
                    ctx,
                    rty,
                    true,
                    "intrusive_foreign_ret",
                    acc,
                );
            }
        }
    }
}

fn scan_intrinsic_for_native_rc(
    ctx: DisqCtx<'_>,
    func: &Func,
    interns: &Interns,
    op: &mires_jir_ssa::repr::Op,
    acc: &mut NativeRcAuditAcc,
) {
    let OpKind::Intrinsic {
        name,
        types: itypes,
        args,
        ..
    } = &op.kind
    else {
        return;
    };
    let table = ctx.table;
    let std_crate_ids = ctx.std_crate_ids;
    let iname = interns.str(*name).unwrap_or("");
    if matches!(iname, "transmute" | "transmute_unchecked") && itypes.len() >= 2 {
        if let (Some(from_pt), Some(to_pt)) = (
            extract_ptr_pointee_stop_at_rc(table, itypes[0], std_crate_ids),
            extract_ptr_pointee_stop_at_rc(table, itypes[1], std_crate_ids),
        ) {
            let a = table.peeled(from_pt);
            let b = table.peeled(to_pt);
            if a != b {
                acc.raw_ptr_cast_edges.insert((a, b));
                if !table.is_zst(from_pt) && !table.is_zst(to_pt) {
                    acc.non_zst_raw_ptr_cast_pointees.insert(a);
                    acc.non_zst_raw_ptr_cast_pointees.insert(b);
                }
            }
        } else if let Some(to_pt) = extract_ptr_pointee_stop_at_rc(table, itypes[1], std_crate_ids)
        {
            if !args
                .first()
                .is_some_and(|&a| is_small_const_addr_simple(func, table, a))
            {
                acc.raw_int_to_ptr_pointees.insert(table.peeled(to_pt));
            }
        }
        check_transmute_pair(ctx, Some(func), op.result, itypes[0], itypes[1], acc);
    } else if iname.contains("exposed_provenance") {
        if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
            if let Some(to_pt) = extract_ptr_pointee_stop_at_rc(table, res_ty, std_crate_ids) {
                if !args
                    .first()
                    .is_some_and(|&a| is_small_const_addr_simple(func, table, a))
                {
                    acc.raw_int_to_ptr_pointees.insert(table.peeled(to_pt));
                }
            }
        }
    } else if matches!(
        iname,
        "write_bytes" | "volatile_set_memory" | "zeroed" | "compare_bytes" | "raw_eq"
    ) {
        for &ity in itypes {
            disqualify_mentioned_rc_types_inner(ctx, ity, false, iname, acc);
            disqualify_intrusive_mentioned_structs(ctx, ity, false, iname, acc);
        }
    } else if matches!(
        iname,
        "copy"
            | "copy_nonoverlapping"
            | "swap_nonoverlapping"
            | "typed_swap_nonoverlapping"
            | "volatile_copy_memory"
            | "volatile_copy_nonoverlapping_memory"
            | "write_via_move"
            | "volatile_store"
            | "unaligned_volatile_store"
    ) {
        for &ity in itypes {
            let peeled = table.peeled(ity);
            if is_indirect_struct_ty(table, peeled) {
                acc.whole_struct_mutated_pointees.insert(peeled);
            }
        }
    }
}

/// Scans one reachable JIR function for direct `RcInner`/`ArcInner` or `Rc`/`Arc`/`Weak`
/// internal layout observations, incompatible casts/transmutes, boundary exposures, and
/// coercion equivalence edges.
///
/// When `container_modes` is `Some((native_vec_enabled, native_string_enabled, disqualified_vecs))`
/// (monolithic mode), `NativeRcFromVec` and `NativeRcFromString` dependencies are evaluated
/// immediately; when `None` (ThinLTO partition scanning), they are recorded into
/// `acc.from_vec_deps` / `acc.from_string_deps` for whole-program convergence.
pub(super) fn scan_func_for_native_rc_core(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    link_table: &BTreeMap<JsName, LinkItem>,
    std_crate_ids: &BTreeSet<u64>,
    container_modes: Option<(bool, bool, &BTreeSet<TypeId>)>,
    acc: &mut NativeRcAuditAcc,
) {
    if acc.disqualified_handles.is_all() {
        return;
    }
    // `mires_rc_ptr_eq` / `mires_arc_ptr_eq` (`StandardOperation::RcPtrEq`) and
    // `mires_rc_same_alloc` / `mires_arc_same_alloc` (`StandardOperation::RcSameAlloc`) are
    // lowered directly at every call site by `lower::js::call::native_rc::try_lower_native_rc_ptr_eq`
    // whenever `NativeRc` is active; their fallback bodies (`ptr::addr_eq` / `ptr::eq`) never
    // execute on `NativeRc` values and must not self-disqualify `Rc<T>` / `Arc<T>`.
    if matches!(
        item_std_op(Some(item)),
        Some(StandardOperation::RcPtrEq | StandardOperation::RcSameAlloc)
    ) {
        return;
    }
    let table = &interns.types;
    let item_name = item.name.as_str();
    let ctx = DisqCtx {
        table,
        std_crate_ids,
        item_name,
        interns: Some(interns),
    };

    if item.linkage.is_exported() {
        for &arg_ty in &func.sig.arguments {
            disqualify_mentioned_rc_types_inner(ctx, arg_ty, true, "exported_arg", acc);
            disqualify_intrusive_mentioned_structs(
                ctx,
                arg_ty,
                true,
                "intrusive_exported_arg",
                acc,
            );
        }
        disqualify_mentioned_rc_types_inner(ctx, func.sig.result, true, "exported_ret", acc);
        disqualify_intrusive_mentioned_structs(
            ctx,
            func.sig.result,
            true,
            "intrusive_exported_ret",
            acc,
        );
    }

    let ephemeral_ptr_eq = find_ephemeral_ptr_eq_weak_ops(func, table);

    for b_id in reachable_blocks(func, table) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for (op_idx, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::Aggregate { ty, .. } => {
                    if global_rc_or_weak_pointee_and_inner(table, *ty, std_crate_ids).is_some() {
                        log_native_rc_disq(
                            item_name,
                            "aggregate_handle",
                            *ty,
                            table,
                            Some(interns),
                        );
                        acc.disqualified_handles.insert(*ty);
                    }
                    let peeled = table.peeled(*ty);
                    if is_rc_or_arc_inner_ty(table, peeled, std_crate_ids) {
                        log_native_rc_disq(
                            item_name,
                            "aggregate_inner",
                            peeled,
                            table,
                            Some(interns),
                        );
                        acc.disqualified_inners.insert(peeled);
                    }
                }
                OpKind::Field { base, .. } | OpKind::SetField { base, .. } => {
                    if let Some(bty) = func.ty(*base) {
                        if global_rc_or_weak_pointee_and_inner(table, bty, std_crate_ids).is_some()
                        {
                            log_native_rc_disq(
                                item_name,
                                "field_handle",
                                bty,
                                table,
                                Some(interns),
                            );
                            acc.disqualified_handles.insert(bty);
                        }
                        let peeled = table.peeled(bty);
                        if is_rc_or_arc_inner_ty(table, peeled, std_crate_ids) {
                            log_native_rc_disq(
                                item_name,
                                "field_inner",
                                peeled,
                                table,
                                Some(interns),
                            );
                            acc.disqualified_inners.insert(peeled);
                        }
                    }
                }
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                    let is_raw = matches!(&op.kind, OpKind::RawView { .. });
                    let (final_ty, _) =
                        walk_place_fields(func, table, root, path, |container_ty, _| {
                            if global_rc_or_weak_pointee_and_inner(
                                table,
                                container_ty,
                                std_crate_ids,
                            )
                            .is_some()
                            {
                                log_native_rc_disq(
                                    item_name,
                                    "place_field_handle",
                                    container_ty,
                                    table,
                                    Some(interns),
                                );
                                acc.disqualified_handles.insert(container_ty);
                            }
                            let peeled = table.peeled(container_ty);
                            if is_rc_or_arc_inner_ty(table, peeled, std_crate_ids) {
                                log_native_rc_disq(
                                    item_name,
                                    "place_field_inner",
                                    peeled,
                                    table,
                                    Some(interns),
                                );
                                acc.disqualified_inners.insert(peeled);
                            }
                            ControlFlow::Continue(())
                        });
                    if is_raw {
                        if let Some(ft) = final_ty {
                            let peeled = table.peeled(ft);
                            if is_rc_or_arc_inner_ty(table, peeled, std_crate_ids) {
                                log_native_rc_disq(
                                    item_name,
                                    "raw_view_inner",
                                    peeled,
                                    table,
                                    Some(interns),
                                );
                                acc.disqualified_inners.insert(peeled);
                            }
                            if is_indirect_struct_ty(table, peeled) {
                                acc.intrusive_raw_ptr_pointees.insert(peeled);
                            }
                        }
                    }
                }
                OpKind::StoreThrough { v, .. } => {
                    if let Some(vty) = func.ty(*v) {
                        let peeled = table.peeled(vty);
                        if is_indirect_struct_ty(table, peeled) {
                            acc.whole_struct_mutated_pointees.insert(peeled);
                        }
                    }
                }
                OpKind::Host { payload, args } => {
                    if !is_intrusive_safe_host_payload(interns, payload) {
                        for &arg in args {
                            if let Some(aty) = func.ty(arg) {
                                disqualify_intrusive_mentioned_structs(
                                    ctx,
                                    aty,
                                    true,
                                    "intrusive_host_op_arg",
                                    acc,
                                );
                            }
                        }
                        if let Some(rty) = op.result.and_then(|r| func.ty(r)) {
                            disqualify_intrusive_mentioned_structs(
                                ctx,
                                rty,
                                true,
                                "intrusive_host_op_ret",
                                acc,
                            );
                        }
                    }
                }
                OpKind::Cast { .. } => {
                    scan_cast_for_native_rc(ctx, func, link_table, op, acc);
                }
                OpKind::Intrinsic { .. } => {
                    scan_intrinsic_for_native_rc(ctx, func, interns, op, acc);
                }
                OpKind::Const(tree) => {
                    crate::analysis::std_index::visit_const_fn_names(tree, interns, &mut |sym| {
                        if let Some((std_op, target)) =
                            classify_rc_plan_item_target(link_table.get(sym))
                        {
                            acc.record_rc_op_target(Some(table), std_op, Some(target));
                            acc.record_intrusive_rc_op_target(
                                Some(table),
                                std_crate_ids,
                                std_op,
                                Some(target),
                            );
                        }
                    });
                    if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                        scan_const_tree_for_native_rc(
                            tree,
                            res_ty,
                            table,
                            std_crate_ids,
                            item_name,
                            Some(interns),
                            acc,
                        );
                    }
                }
                OpKind::Call { .. } | OpKind::NativeRc(_) => {
                    let skip_count = ephemeral_ptr_eq
                        .elided_ops
                        .contains(&(b_id.0 as usize, op_idx));
                    scan_call_or_native_rc_for_audit(
                        ctx,
                        func,
                        link_table,
                        container_modes,
                        op,
                        skip_count,
                        acc,
                    );
                }
                _ => {}
            }
        }
    }
}

/// Monolithic per-function `NativeRc` disqualifier scan evaluating container-mode dependencies
/// inline against the current fixpoint iteration's `native_vec_enabled` / `native_string_enabled`.
#[expect(
    clippy::too_many_arguments,
    reason = "per-function audit needs item linkage, std-crate filter, active container flags, and accumulator"
)]
pub(super) fn scan_func_for_native_rc_disqualifiers(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    link_table: &BTreeMap<JsName, LinkItem>,
    std_crate_ids: &BTreeSet<u64>,
    native_vec_enabled: bool,
    native_string_enabled: bool,
    disqualified_vecs: &BTreeSet<TypeId>,
    acc: &mut NativeRcAuditAcc,
) {
    scan_func_for_native_rc_core(
        item,
        func,
        interns,
        link_table,
        std_crate_ids,
        Some((native_vec_enabled, native_string_enabled, disqualified_vecs)),
        acc,
    );
}

/// Computes the transitive closure of disqualified `Rc`/`Arc`/`Weak` handle types over an
/// iterator of [`RcFamilyEntry`] records, linking each `(Rc<T>, Weak<T>)` family via their shared
/// `RcInner<T>`/`ArcInner<T>` and propagating coercion/cast equivalence edges iteratively.
///
/// Returned `TypeId`s are strictly unpeeled `Rc`/`Arc`/`Weak` handles (never `RcInner`/`ArcInner`
/// or slice tails), keeping the key space disjoint from `RcAllocSlice` `retype_rc` pointees.
pub(super) fn close_disqualified_rcs_from_entries(
    acc: &NativeRcAuditAcc,
    entries: impl IntoIterator<Item = RcFamilyEntry>,
    fat_str: bool,
) -> TrackedSet<TypeId> {
    if acc.disqualified_handles.is_all() {
        if native_rc_debug_enabled() {
            eprintln!("[native-rc.close] saturated=ALL");
        }
        return TrackedSet::All;
    }

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum DisqNode {
        Type(TypeId),
        RawPointee(TypeId),
    }

    let entries_vec: Vec<RcFamilyEntry> = entries.into_iter().collect();
    let mut adj: BTreeMap<DisqNode, BTreeSet<DisqNode>> = BTreeMap::new();
    let mut known_inners: BTreeSet<TypeId> = acc.disqualified_inners.clone();
    let mut seed_ineligible: BTreeSet<TypeId> = BTreeSet::new();

    for &entry in &entries_vec {
        if let Some(inner_ty) = entry.inner_ty {
            known_inners.insert(inner_ty);
            adj.entry(DisqNode::Type(entry.handle_ty))
                .or_default()
                .insert(DisqNode::Type(inner_ty));
            adj.entry(DisqNode::Type(inner_ty))
                .or_default()
                .insert(DisqNode::Type(entry.handle_ty));
        }
        if !entry.is_eligible(fat_str) {
            seed_ineligible.insert(entry.handle_ty);
        }
    }
    for &(a, b) in &acc.equiv_edges {
        adj.entry(DisqNode::Type(a))
            .or_default()
            .insert(DisqNode::Type(b));
        adj.entry(DisqNode::Type(b))
            .or_default()
            .insert(DisqNode::Type(a));
    }

    // Couple `Rc`/`Arc`/`Weak` families that can exchange raw pointers into a reachable
    // raw-pointer recovery (`from_raw` / `increment_strong_count` / `decrement_strong_count`)
    // via `raw_ptr_cast_edges` or shared peeled pointee types (e.g. `Rc<[u8]>::into_raw as
    // *const CStr` -> `Rc::<CStr>::from_raw`). If either side is disqualified to raw `RcInner`,
    // both sides must stay on raw `RcInner` so `into_raw` and `from_raw` agree on layout.
    if !acc.raw_map_handles.is_empty() || !acc.raw_map_pointees.is_empty() {
        let mut handles_by_pointee: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
        let mut entry_by_handle: BTreeMap<TypeId, RcFamilyEntry> = BTreeMap::new();
        for &entry in &entries_vec {
            handles_by_pointee
                .entry(entry.pointee_ty)
                .or_default()
                .insert(entry.handle_ty);
            handles_by_pointee
                .entry(entry.peeled_pointee_ty)
                .or_default()
                .insert(entry.handle_ty);
            entry_by_handle.insert(entry.handle_ty, entry);
        }
        let mut rev_ptr_cast: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
        for &(from_pt, to_pt) in &acc.raw_ptr_cast_edges {
            rev_ptr_cast.entry(to_pt).or_default().insert(from_pt);
        }

        let mut raw_pointees: BTreeSet<TypeId> = BTreeSet::new();
        let mut pt_queue: VecDeque<TypeId> = VecDeque::new();
        if acc.raw_map_handles.is_all() {
            for &entry in &entries_vec {
                if raw_pointees.insert(entry.pointee_ty) {
                    pt_queue.push_back(entry.pointee_ty);
                }
                if raw_pointees.insert(entry.peeled_pointee_ty) {
                    pt_queue.push_back(entry.peeled_pointee_ty);
                }
            }
        } else {
            let mut raw_handles: BTreeSet<TypeId> = BTreeSet::new();
            let mut h_queue: VecDeque<TypeId> = VecDeque::new();
            if let Some(exact) = acc.raw_map_handles.exact() {
                for &h in exact {
                    if raw_handles.insert(h) {
                        h_queue.push_back(h);
                    }
                }
            }
            while let Some(cur) = h_queue.pop_front() {
                if let Some(neighbors) = adj.get(&DisqNode::Type(cur)) {
                    for &next in neighbors {
                        if let DisqNode::Type(ty) = next {
                            if raw_handles.insert(ty) {
                                h_queue.push_back(ty);
                            }
                        }
                    }
                }
                if let Some(e) = entry_by_handle.get(&cur) {
                    if raw_pointees.insert(e.pointee_ty) {
                        pt_queue.push_back(e.pointee_ty);
                    }
                    if raw_pointees.insert(e.peeled_pointee_ty) {
                        pt_queue.push_back(e.peeled_pointee_ty);
                    }
                }
            }
            for &pt in &acc.raw_map_pointees {
                if raw_pointees.insert(pt) {
                    pt_queue.push_back(pt);
                }
            }
        }

        while let Some(pt) = pt_queue.pop_front() {
            if let Some(handles) = handles_by_pointee.get(&pt) {
                for &h in handles {
                    adj.entry(DisqNode::Type(h))
                        .or_default()
                        .insert(DisqNode::RawPointee(pt));
                    adj.entry(DisqNode::RawPointee(pt))
                        .or_default()
                        .insert(DisqNode::Type(h));
                }
            }
            if let Some(prev_pts) = rev_ptr_cast.get(&pt) {
                for &prev in prev_pts {
                    adj.entry(DisqNode::RawPointee(prev))
                        .or_default()
                        .insert(DisqNode::RawPointee(pt));
                    adj.entry(DisqNode::RawPointee(pt))
                        .or_default()
                        .insert(DisqNode::RawPointee(prev));
                    if raw_pointees.insert(prev) {
                        pt_queue.push_back(prev);
                    }
                }
            }
        }
    }

    let mut closed: BTreeSet<DisqNode> = BTreeSet::new();
    let mut queue: VecDeque<DisqNode> = VecDeque::new();
    if let Some(exact) = acc.disqualified_handles.exact() {
        for &h in exact {
            let node = DisqNode::Type(h);
            if closed.insert(node) {
                queue.push_back(node);
            }
        }
    }
    for &inner in &acc.disqualified_inners {
        let node = DisqNode::Type(inner);
        if closed.insert(node) {
            queue.push_back(node);
        }
    }
    for &ineligible in &seed_ineligible {
        let node = DisqNode::Type(ineligible);
        if closed.insert(node) {
            queue.push_back(node);
        }
    }

    while let Some(cur) = queue.pop_front() {
        if let Some(neighbors) = adj.get(&cur) {
            for &next in neighbors {
                if closed.insert(next) {
                    queue.push_back(next);
                }
            }
        }
    }

    let handles: BTreeSet<TypeId> = closed
        .into_iter()
        .filter_map(|node| match node {
            DisqNode::Type(ty) if !known_inners.contains(&ty) => Some(ty),
            _ => None,
        })
        .collect();
    if native_rc_debug_enabled() {
        eprintln!(
            "[native-rc.close] seed_handles={} seed_inners={} seed_ineligible={} equiv_edges={} closed_handles={}",
            acc.disqualified_handles.exact_len(),
            acc.disqualified_inners.len(),
            seed_ineligible.len(),
            acc.equiv_edges.len(),
            handles.len(),
        );
    }
    TrackedSet::Exact(handles)
}

/// Computes the transitive closure of disqualified `Rc`/`Arc`/`Weak` handle types across every
/// unique reachable [`TypeTable`].
pub(super) fn close_disqualified_rcs(
    acc: &NativeRcAuditAcc,
    tables: &[&TypeTable],
    fat_str: bool,
    utf16_str_enabled: bool,
    std_crate_ids: &BTreeSet<u64>,
) -> TrackedSet<TypeId> {
    if acc.disqualified_handles.is_all() {
        if native_rc_debug_enabled() {
            eprintln!("[native-rc.close] saturated=ALL");
        }
        return TrackedSet::All;
    }
    let mut entries = Vec::new();
    for &table in tables {
        for desc in table.iter() {
            let Some((pointee_ty, inner_ty)) =
                global_rc_or_weak_pointee_and_inner(table, desc.id, std_crate_ids)
            else {
                continue;
            };
            let eligible =
                pointee_is_native_rc_eligible(table, pointee_ty, fat_str, utf16_str_enabled);
            let peeled_pointee_ty = table.peeled(pointee_ty);
            let is_dyn_pointee = matches!(
                table.get(peeled_pointee_ty).map(|d| &d.kind),
                Some(TypeKind::Dynamic { .. })
            );
            entries.push(RcFamilyEntry {
                handle_ty: desc.id,
                pointee_ty,
                peeled_pointee_ty,
                inner_ty,
                elig_non_fat: eligible,
                elig_fat: eligible,
                is_dyn_pointee,
                intrusive_payload_elig: false,
                pointee_has_own_drop: false,
            });
        }
    }
    close_disqualified_rcs_from_entries(acc, entries, fat_str)
}

/// Computes the whole-program [`NativeRcPlan`] (`raw_map_handles` and `count_observed_handles`)
/// by closing over `(Rc<T>, Weak<T>)` family links (`inner_ty`), coercion/downcast equivalence
/// edges (`equiv_edges`), pointee-only ops (`inc_strong`/`dec_strong`), and directed backward
/// raw-pointer cast edges (`raw_ptr_cast_edges`).
///
/// Fails closed to [`NativeRcPlan::conservative`] whenever `saturate_all` is `true` or
/// `acc.disqualified_handles.is_all()`. Enforces `raw_map_handles ⊆ count_observed_handles`.
pub(super) fn close_native_rc_plan_from_entries(
    acc: &NativeRcAuditAcc,
    entries: impl IntoIterator<Item = RcFamilyEntry>,
    saturate_all: bool,
) -> NativeRcPlan {
    if saturate_all || acc.disqualified_handles.is_all() {
        return NativeRcPlan::conservative();
    }

    let entries_vec: Vec<RcFamilyEntry> = entries.into_iter().collect();
    let mut family_adj: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut known_inners: BTreeSet<TypeId> = acc.disqualified_inners.clone();
    let mut handles_by_pointee: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut entry_by_handle: BTreeMap<TypeId, RcFamilyEntry> = BTreeMap::new();
    let mut dyn_handles: BTreeSet<TypeId> = BTreeSet::new();

    for entry in entries_vec {
        if let Some(inner_ty) = entry.inner_ty {
            known_inners.insert(inner_ty);
            family_adj
                .entry(entry.handle_ty)
                .or_default()
                .insert(inner_ty);
            family_adj
                .entry(inner_ty)
                .or_default()
                .insert(entry.handle_ty);
        }
        handles_by_pointee
            .entry(entry.pointee_ty)
            .or_default()
            .insert(entry.handle_ty);
        handles_by_pointee
            .entry(entry.peeled_pointee_ty)
            .or_default()
            .insert(entry.handle_ty);
        entry_by_handle.insert(entry.handle_ty, entry);
        if entry.is_dyn_pointee {
            dyn_handles.insert(entry.handle_ty);
        }
    }
    for &(a, b) in &acc.equiv_edges {
        family_adj.entry(a).or_default().insert(b);
        family_adj.entry(b).or_default().insert(a);
    }

    // 1. Close `raw_map_handles`.
    let raw_map_handles = if acc.raw_map_handles.is_all() {
        TrackedSet::All
    } else if acc.raw_map_handles.is_empty() && acc.raw_map_pointees.is_empty() {
        TrackedSet::Exact(BTreeSet::new())
    } else {
        let mut rev_ptr_cast: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
        for &(from_pt, to_pt) in &acc.raw_ptr_cast_edges {
            rev_ptr_cast.entry(to_pt).or_default().insert(from_pt);
        }
        let mut closed_handles: BTreeSet<TypeId> = BTreeSet::new();
        let mut handle_queue: VecDeque<TypeId> = VecDeque::new();
        let mut closed_pointees: BTreeSet<TypeId> = BTreeSet::new();
        let mut pointee_queue: VecDeque<TypeId> = VecDeque::new();

        if let Some(exact) = acc.raw_map_handles.exact() {
            for &h in exact {
                if closed_handles.insert(h) {
                    handle_queue.push_back(h);
                }
            }
        }
        for &pt in &acc.raw_map_pointees {
            if closed_pointees.insert(pt) {
                pointee_queue.push_back(pt);
            }
        }

        let mut saturated = false;
        while !saturated && (!handle_queue.is_empty() || !pointee_queue.is_empty()) {
            while let Some(cur) = handle_queue.pop_front() {
                if dyn_handles.contains(&cur) {
                    saturated = true;
                    break;
                }
                if let Some(neighbors) = family_adj.get(&cur) {
                    for &next in neighbors {
                        if closed_handles.insert(next) {
                            handle_queue.push_back(next);
                        }
                    }
                }
                if let Some(e) = entry_by_handle.get(&cur) {
                    if closed_pointees.insert(e.pointee_ty) {
                        pointee_queue.push_back(e.pointee_ty);
                    }
                    if closed_pointees.insert(e.peeled_pointee_ty) {
                        pointee_queue.push_back(e.peeled_pointee_ty);
                    }
                }
            }
            if saturated {
                break;
            }
            while let Some(pt) = pointee_queue.pop_front() {
                if acc.raw_int_to_ptr_pointees.contains(&pt) {
                    saturated = true;
                    break;
                }
                if let Some(handles) = handles_by_pointee.get(&pt) {
                    for &h in handles {
                        if closed_handles.insert(h) {
                            handle_queue.push_back(h);
                        }
                    }
                }
                if let Some(prev_pts) = rev_ptr_cast.get(&pt) {
                    for &prev in prev_pts {
                        if closed_pointees.insert(prev) {
                            pointee_queue.push_back(prev);
                        }
                    }
                }
            }
        }

        if saturated {
            TrackedSet::All
        } else {
            // Conservatively retain `_rc_raw` on `Rc<dyn Trait>` whenever any concrete raw-pointer
            // recovery is reachable (guards `*const dyn Trait -> *const Concrete` downcasts).
            closed_handles.extend(dyn_handles.iter().copied());
            let handles: BTreeSet<TypeId> = closed_handles
                .into_iter()
                .filter(|ty| !known_inners.contains(ty))
                .collect();
            TrackedSet::Exact(handles)
        }
    };

    // 2. Close `count_observed_handles` (always a superset of `raw_map_handles`).
    let count_observed_handles = if acc.count_observed_handles.is_all() || raw_map_handles.is_all()
    {
        TrackedSet::All
    } else if acc.count_observed_handles.is_empty()
        && acc.count_observed_pointees.is_empty()
        && raw_map_handles.is_empty()
    {
        TrackedSet::Exact(BTreeSet::new())
    } else {
        let mut closed: BTreeSet<TypeId> = BTreeSet::new();
        let mut queue: VecDeque<TypeId> = VecDeque::new();
        if let Some(exact) = acc.count_observed_handles.exact() {
            for &h in exact {
                if closed.insert(h) {
                    queue.push_back(h);
                }
            }
        }
        if let Some(exact) = raw_map_handles.exact() {
            for &h in exact {
                if closed.insert(h) {
                    queue.push_back(h);
                }
            }
        }
        for &pt in &acc.count_observed_pointees {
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
        TrackedSet::Exact(handles)
    };

    NativeRcPlan {
        raw_map_handles,
        count_observed_handles,
        disqualified_pointees: TrackedSet::empty(),
    }
}

/// Maps whole-program disqualified `Rc`/`Arc`/`Weak` handle `TypeId`s to their unpeeled and
/// peeled pointee `TypeId`s across all reachable [`RcFamilyEntry`] catalogs.
pub(super) fn disqualified_rc_pointees_from_entries(
    disqualified_handles: &TrackedSet<TypeId>,
    entries: impl IntoIterator<Item = RcFamilyEntry>,
) -> TrackedSet<TypeId> {
    if disqualified_handles.is_all() {
        return TrackedSet::All;
    }
    let Some(exact) = disqualified_handles.exact() else {
        return TrackedSet::All;
    };
    if exact.is_empty() {
        return TrackedSet::empty();
    }
    let mut pointees = BTreeSet::new();
    for entry in entries {
        if exact.contains(&entry.handle_ty) {
            pointees.insert(entry.pointee_ty);
            pointees.insert(entry.peeled_pointee_ty);
        }
    }
    TrackedSet::Exact(pointees)
}

/// Records any reachable address-taken `NativeRc*` / `NativeWeak*` hook items (including those
/// referenced solely from `static` initializers or vtables) into `acc` before closing
/// [`NativeRcPlan`] and intrusive `NativeRc` sets in monolithic mode.
pub(super) fn record_addr_taken_rc_hooks(
    acc: &mut NativeRcAuditAcc,
    addr_taken: &BTreeSet<JsName>,
    table: &BTreeMap<JsName, LinkItem>,
    std_crate_ids: &BTreeSet<u64>,
) {
    for name in addr_taken {
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(op) = item_std_op(Some(item)) else {
            continue;
        };
        let needs_plan = std_op_needs_rc_raw_map(op) || std_op_observes_rc_count(op);
        let affects_intrusive =
            std_op_disqualifies_intrusive_rc(op) || std_op_produces_rc_raw_ptr(op);
        if !needs_plan && !affects_intrusive {
            continue;
        }
        let target = classify_rc_plan_item_target(Some(item)).map(|(_, t)| t);
        let ty_table = item.jir.interns().map(|i| &i.types);
        if needs_plan {
            acc.record_rc_op_target(ty_table, op, target);
        }
        if affects_intrusive {
            acc.record_intrusive_rc_op_target(ty_table, std_crate_ids, op, target);
        }
    }
}

/// Monolithic helper computing [`NativeRcPlan`] across every unique reachable [`TypeTable`].
pub(super) fn close_native_rc_plan(
    acc: &NativeRcAuditAcc,
    disqualified_handles: &TrackedSet<TypeId>,
    tables: &[&TypeTable],
    fat_str: bool,
    utf16_str_enabled: bool,
    std_crate_ids: &BTreeSet<u64>,
    saturate_all: bool,
) -> NativeRcPlan {
    if saturate_all || acc.disqualified_handles.is_all() || disqualified_handles.is_all() {
        let mut plan = NativeRcPlan::conservative();
        if saturate_all || disqualified_handles.is_all() {
            plan.disqualified_pointees = TrackedSet::All;
        }
        return plan;
    }
    let mut entries = Vec::new();
    for &table in tables {
        for desc in table.iter() {
            let Some((pointee_ty, inner_ty)) =
                global_rc_or_weak_pointee_and_inner(table, desc.id, std_crate_ids)
            else {
                continue;
            };
            let eligible =
                pointee_is_native_rc_eligible(table, pointee_ty, fat_str, utf16_str_enabled);
            let peeled_pointee_ty = table.peeled(pointee_ty);
            let is_dyn_pointee = matches!(
                table.get(peeled_pointee_ty).map(|d| &d.kind),
                Some(TypeKind::Dynamic { .. })
            );
            entries.push(RcFamilyEntry {
                handle_ty: desc.id,
                pointee_ty,
                peeled_pointee_ty,
                inner_ty,
                elig_non_fat: eligible,
                elig_fat: eligible,
                is_dyn_pointee,
                intrusive_payload_elig: false,
                pointee_has_own_drop: false,
            });
        }
    }
    let mut plan = close_native_rc_plan_from_entries(acc, entries.iter().copied(), saturate_all);
    plan.disqualified_pointees =
        disqualified_rc_pointees_from_entries(disqualified_handles, entries.iter().copied());
    plan
}

/// Solves `(intrusive_native_rc_types, intrusive_native_rc_pointees)` identically across
/// monolithic and ThinLTO partition closure solving.
///
/// Groups all global `Rc<T>` / `Arc<T>` / `Weak<T>` entries by `peeled_pointee_ty` and admits a
/// family ONLY when EVERY entry in that family passes structural intrusive eligibility and no
/// handle, inner, coercion partner, boundary exposure, raw-ptr/custom-drop overwrite, or non-ZST
/// raw-pointer cast disqualifies it.
pub(super) fn close_intrusive_native_rc_from_entries(
    acc: &NativeRcAuditAcc,
    entries: &[RcFamilyEntry],
    disqualified_rcs: &TrackedSet<TypeId>,
    native_rc_plan: &NativeRcPlan,
    fat_str: bool,
    saturate_all: bool,
) -> (BTreeSet<TypeId>, BTreeSet<TypeId>) {
    if saturate_all
        || acc.disqualified_handles.is_all()
        || acc.intrusive_disq_all
        || disqualified_rcs.is_all()
        || entries.is_empty()
    {
        return (BTreeSet::new(), BTreeSet::new());
    }

    let mut by_peeled_pointee: BTreeMap<TypeId, Vec<RcFamilyEntry>> = BTreeMap::new();
    let mut adj: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    for &entry in entries {
        by_peeled_pointee
            .entry(entry.peeled_pointee_ty)
            .or_default()
            .push(entry);
        if let Some(inner_ty) = entry.inner_ty {
            adj.entry(entry.handle_ty).or_default().insert(inner_ty);
            adj.entry(inner_ty).or_default().insert(entry.handle_ty);
        }
    }
    for &(a, b) in &acc.equiv_edges {
        adj.entry(a).or_default().insert(b);
        adj.entry(b).or_default().insert(a);
    }

    // Transitively close handle disqualifications across `(Rc<T>, Weak<T>)` inner links and
    // coercion/downcast equivalence edges.
    let mut closed_disq_handles: BTreeSet<TypeId> = BTreeSet::new();
    let mut queue: VecDeque<TypeId> = VecDeque::new();
    for &h in &acc.intrusive_disq_handles {
        if closed_disq_handles.insert(h) {
            queue.push_back(h);
        }
    }
    if let Some(exact) = disqualified_rcs.exact() {
        for &h in exact {
            if closed_disq_handles.insert(h) {
                queue.push_back(h);
            }
        }
    }
    while let Some(cur) = queue.pop_front() {
        if let Some(neighbors) = adj.get(&cur) {
            for &next in neighbors {
                if closed_disq_handles.insert(next) {
                    queue.push_back(next);
                }
            }
        }
    }

    let mut intrusive_handles = BTreeSet::new();
    let mut intrusive_pointees = BTreeSet::new();

    for (peeled_pt, group) in by_peeled_pointee {
        if group.is_empty() || acc.intrusive_disq_pointees.contains(&peeled_pt) {
            continue;
        }
        let whole_mutated = acc.whole_struct_mutated_pointees.contains(&peeled_pt);
        if whole_mutated && acc.intrusive_raw_ptr_pointees.contains(&peeled_pt) {
            continue;
        }
        if whole_mutated && group.iter().any(|e| e.pointee_has_own_drop) {
            continue;
        }
        if group.iter().any(|e| {
            !e.intrusive_payload_elig
                || !e.is_eligible(fat_str)
                || closed_disq_handles.contains(&e.handle_ty)
        }) {
            continue;
        }
        let raw_recovery_possible = group
            .iter()
            .any(|e| native_rc_plan.needs_raw_map(e.handle_ty))
            || acc.raw_map_pointees.contains(&peeled_pt);
        if raw_recovery_possible
            && (acc.non_zst_raw_ptr_cast_pointees.contains(&peeled_pt)
                || acc.raw_int_to_ptr_pointees.contains(&peeled_pt))
        {
            continue;
        }
        intrusive_pointees.insert(peeled_pt);
        for e in group {
            intrusive_handles.insert(e.handle_ty);
        }
    }

    if native_rc_debug_enabled() {
        eprintln!(
            "[native-rc.intrusive] handles={} pointees={} disq_handles={} disq_pointees={} raw_ptrs={} whole_mut={}",
            intrusive_handles.len(),
            intrusive_pointees.len(),
            closed_disq_handles.len(),
            acc.intrusive_disq_pointees.len(),
            acc.intrusive_raw_ptr_pointees.len(),
            acc.whole_struct_mutated_pointees.len(),
        );
    }
    (intrusive_handles, intrusive_pointees)
}

/// Monolithic helper computing `(intrusive_native_rc_types, intrusive_native_rc_pointees)` across
/// every unique reachable [`Interns`] universe.
#[expect(
    clippy::too_many_arguments,
    reason = "monolithic intrusive NativeRc solver mirrors close_intrusive_native_rc_from_entries parameters"
)]
pub(super) fn close_intrusive_native_rc(
    acc: &NativeRcAuditAcc,
    interns_list: &[&Interns],
    disqualified_rcs: &TrackedSet<TypeId>,
    native_rc_plan: &NativeRcPlan,
    fat_str: bool,
    utf16_str_enabled: bool,
    std_crate_ids: &BTreeSet<u64>,
    saturate_all: bool,
) -> (BTreeSet<TypeId>, BTreeSet<TypeId>) {
    if saturate_all
        || acc.disqualified_handles.is_all()
        || acc.intrusive_disq_all
        || disqualified_rcs.is_all()
    {
        return (BTreeSet::new(), BTreeSet::new());
    }
    let mut entries = Vec::new();
    for &interns in interns_list {
        let table = &interns.types;
        for desc in table.iter() {
            let Some((pointee_ty, inner_ty)) =
                global_rc_or_weak_pointee_and_inner(table, desc.id, std_crate_ids)
            else {
                continue;
            };
            let eligible =
                pointee_is_native_rc_eligible(table, pointee_ty, fat_str, utf16_str_enabled);
            let peeled_pointee_ty = table.peeled(pointee_ty);
            let is_dyn_pointee = matches!(
                table.get(peeled_pointee_ty).map(|d| &d.kind),
                Some(TypeKind::Dynamic { .. })
            );
            let intrusive_payload_elig =
                is_intrusive_payload_struct_eligible(table, interns, pointee_ty);
            let pointee_has_own_drop = table
                .get(pointee_ty)
                .is_some_and(|d| d.layout.has_own_drop())
                || table
                    .get(peeled_pointee_ty)
                    .is_some_and(|d| d.layout.has_own_drop());
            entries.push(RcFamilyEntry {
                handle_ty: desc.id,
                pointee_ty,
                peeled_pointee_ty,
                inner_ty,
                elig_non_fat: eligible,
                elig_fat: eligible,
                is_dyn_pointee,
                intrusive_payload_elig,
                pointee_has_own_drop,
            });
        }
    }
    close_intrusive_native_rc_from_entries(
        acc,
        &entries,
        disqualified_rcs,
        native_rc_plan,
        fat_str,
        saturate_all,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::heap::containers::ty_effectively_needs_drop_for_heap_with_rc_plan;
    use crate::analysis::heap::{HeapPlan, HeapPlanExt};
    use crate::item::{LinkItem, LinkJir};
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{AllocatorProvider, ItemSummary, Linkage};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, FnBody,
        ItemId, Signature, StandardOperation,
    };
    use mires_object::jir::types::{
        AdtKind, DropKind, FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsFacts,
        LayoutFacts, NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TransparentField,
        TypeDescriptor, TypeId, TypeKind,
    };
    use std::num::NonZeroU64;
    use std::sync::Arc;

    const O: OriginId = OriginId(0);
    const ALLOC_CRATE: u64 = 2;
    const APP_CRATE: u64 = 10;

    fn nz(n: u64) -> NonZeroU64 {
        NonZeroU64::new(n).unwrap()
    }

    #[expect(
        dead_code,
        reason = "synthetic test fixture retains full TypeId catalog for future NativeRc plan tests"
    )]
    struct RcPlanTestFixture {
        interns: Arc<Interns>,
        std_crates: BTreeSet<u64>,
        unit_ty: TypeId,
        u32_ty: TypeId,
        ind_a: TypeId,
        ind_b: TypeId,
        ind_c: TypeId,
        mu_ind_a: TypeId,
        drop_ty: TypeId,
        str_ty: TypeId,
        slice_u32: TypeId,
        slice_drop: TypeId,
        dyn_ty: TypeId,
        string_ty: TypeId,
        vec_u32: TypeId,
        refcell_str: TypeId,
        rc_u32: TypeId,
        weak_u32: TypeId,
        rc_a: TypeId,
        weak_a: TypeId,
        rc_mu_a: TypeId,
        rc_b: TypeId,
        rc_c: TypeId,
        rc_str: TypeId,
        rc_slice_u32: TypeId,
        rc_slice_drop: TypeId,
        rc_drop: TypeId,
        rc_dyn: TypeId,
        rc_string: TypeId,
        rc_vec_u32: TypeId,
        rc_refcell_str: TypeId,
        guard_rc_u32: TypeId,
        closure_clean: TypeId,
        closure_with_dyn: TypeId,
        ptr_u32: TypeId,
        ptr_a: TypeId,
        ptr_b: TypeId,
        ref_rc_a: TypeId,
        ref_rc_c: TypeId,
        ref_rc_dyn: TypeId,
    }

    impl RcPlanTestFixture {
        #[expect(
            clippy::too_many_lines,
            reason = "synthetic TypeTable setup covering Rc/Arc/Weak/dyn/slice/drop-free combinations"
        )]
        fn new() -> Self {
            let mut interns = Interns::new();
            let s_global = interns.intern_str("Global");
            let s_inner = interns.intern_str("RcInner");
            let s_rc = interns.intern_str("Rc");
            let s_weak = interns.intern_str("Weak");
            let s_strong = interns.intern_str("strong");
            let s_weak_f = interns.intern_str("weak");
            let s_val = interns.intern_str("value");
            let s_ptr = interns.intern_str("ptr");
            let s_alloc = interns.intern_str("alloc");
            let s_ind = interns.intern_str("Ind");
            let s_drop = interns.intern_str("CustomDrop");
            let s_mu = interns.intern_str("MaybeUninit");
            let s_string = interns.intern_str("String");
            let s_vec = interns.intern_str("Vec");
            let s_refcell = interns.intern_str("RefCell");
            let s_guard = interns.intern_str("Guard");

            let mut next_id = 1u128;
            let mut alloc_id = || {
                let id = TypeId(next_id);
                next_id += 1;
                id
            };

            let unit_ty = alloc_id();
            let u32_ty = alloc_id();
            let global_ty = alloc_id();
            let ind_a = alloc_id();
            let ind_b = alloc_id();
            let ind_c = alloc_id();
            let mu_ind_a = alloc_id();
            let drop_ty = alloc_id();
            let str_ty = alloc_id();
            let slice_u32 = alloc_id();
            let slice_drop = alloc_id();
            let dyn_ty = alloc_id();
            let string_ty = alloc_id();
            let vec_u32 = alloc_id();
            let refcell_str = alloc_id();

            interns.types.insert(TypeDescriptor {
                id: unit_ty,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::sized(0, nz(1)),
                js: JsFacts::plain(unit_ty),
            });
            interns.types.insert(TypeDescriptor {
                id: u32_ty,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, nz(4)),
                js: JsFacts::plain(u32_ty),
            });
            interns.types.insert(TypeDescriptor {
                id: global_ty,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: ALLOC_CRATE,
                        local_hash: 1,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_global,
                        fields: IndexVec::new(),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(0, nz(1)),
                js: JsFacts::plain(global_ty),
            });
            for (ty, hash) in [(ind_a, 10), (ind_b, 11), (ind_c, 12)] {
                interns.types.insert(TypeDescriptor {
                    id: ty,
                    name: None,
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: APP_CRATE,
                            local_hash: hash,
                        },
                        args: Vec::new(),
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: s_ind,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_val),
                                ty: u32_ty,
                                offset: 0,
                            }]),
                            meta: StructMeta::default(),
                        },
                    },
                    layout: LayoutFacts::sized(4, nz(4)),
                    js: JsFacts {
                        is_indirect: true,
                        ..JsFacts::plain(ty)
                    },
                });
            }
            // Transparent `MaybeUninit<IndA>` peeling to `ind_a`.
            interns.types.insert(TypeDescriptor {
                id: mu_ind_a,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 13,
                    },
                    args: vec![ind_a],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_mu,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: ind_a,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, nz(4)),
                js: JsFacts {
                    peeled: ind_a,
                    is_indirect: true,
                    transparent: Some(TransparentField {
                        field: mires_object::jir::types::FieldIdx(0),
                        ty: ind_a,
                    }),
                    ..JsFacts::plain(mu_ind_a)
                },
            });
            let mut drop_desc = TypeDescriptor {
                id: drop_ty,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: APP_CRATE,
                        local_hash: 14,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_drop,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: u32_ty,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, nz(4)),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(drop_ty)
                },
            };
            drop_desc.layout.drop = DropKind::Own;
            interns.types.insert(drop_desc);

            interns.types.insert(TypeDescriptor {
                id: str_ty,
                name: None,
                kind: TypeKind::Str,
                layout: LayoutFacts::unsized_layout(0, nz(1)),
                js: JsFacts::plain(str_ty),
            });
            interns.types.insert(TypeDescriptor {
                id: slice_u32,
                name: None,
                kind: TypeKind::Slice(u32_ty),
                layout: LayoutFacts::unsized_layout(0, nz(4)),
                js: JsFacts::plain(slice_u32),
            });
            let mut sl_drop_desc = TypeDescriptor {
                id: slice_drop,
                name: None,
                kind: TypeKind::Slice(drop_ty),
                layout: LayoutFacts::unsized_layout(0, nz(4)),
                js: JsFacts::plain(slice_drop),
            };
            sl_drop_desc.layout.drop = DropKind::Structural;
            interns.types.insert(sl_drop_desc);

            let mut dyn_desc = TypeDescriptor {
                id: dyn_ty,
                name: None,
                kind: TypeKind::Dynamic {
                    principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        DefinitionId {
                            crate_id: APP_CRATE,
                            local_hash: 15,
                        },
                    )),
                    auto: Vec::new(),
                },
                layout: LayoutFacts::unsized_layout(0, nz(4)),
                js: JsFacts::plain(dyn_ty),
            };
            dyn_desc.layout.drop = DropKind::Own;
            interns.types.insert(dyn_desc);

            let mut string_desc = TypeDescriptor {
                id: string_ty,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: ALLOC_CRATE,
                        local_hash: 16,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_string,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::String,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, nz(4)),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(string_ty)
                },
            };
            string_desc.layout.drop = DropKind::Own;
            interns.types.insert(string_desc);

            let mut vec_desc = TypeDescriptor {
                id: vec_u32,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: ALLOC_CRATE,
                        local_hash: 17,
                    },
                    args: vec![u32_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, nz(4)),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(vec_u32)
                },
            };
            vec_desc.layout.drop = DropKind::Own;
            interns.types.insert(vec_desc);

            let mut refcell_desc = TypeDescriptor {
                id: refcell_str,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 18,
                    },
                    args: vec![string_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_refcell,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_strong),
                                ty: u32_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_val),
                                ty: string_ty,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(16, nz(4)),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(refcell_str)
                },
            };
            refcell_desc.layout.drop = DropKind::Structural;
            interns.types.insert(refcell_desc);

            let mut mk_rc_pair = |pointee: TypeId, hash_base: u64| -> (TypeId, TypeId) {
                let inner_ty = alloc_id();
                let ptr_inner = alloc_id();
                let rc_ty = alloc_id();
                let weak_ty = alloc_id();
                let is_sized = interns
                    .types
                    .get(pointee)
                    .is_some_and(|d| d.layout.is_sized());
                interns.types.insert(TypeDescriptor {
                    id: inner_ty,
                    name: None,
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: ALLOC_CRATE,
                            local_hash: hash_base,
                        },
                        args: vec![pointee],
                        abi: NominalAbi::C,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: s_inner,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_strong),
                                    ty: u32_ty,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_weak_f),
                                    ty: u32_ty,
                                    offset: 4,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_val),
                                    ty: pointee,
                                    offset: 8,
                                },
                            ]),
                            meta: StructMeta::default(),
                        },
                    },
                    layout: if is_sized {
                        LayoutFacts::sized(12, nz(4))
                    } else {
                        LayoutFacts::unsized_layout(8, nz(4))
                    },
                    js: JsFacts::plain(inner_ty),
                });
                let ptr_size = if is_sized { 4 } else { 8 };
                interns.types.insert(TypeDescriptor {
                    id: ptr_inner,
                    name: None,
                    kind: TypeKind::RawPointer {
                        pointee: inner_ty,
                        mutable: false,
                    },
                    layout: LayoutFacts::sized(ptr_size, nz(4)),
                    js: JsFacts::plain(ptr_inner),
                });
                let mut rc_desc = TypeDescriptor {
                    id: rc_ty,
                    name: None,
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: ALLOC_CRATE,
                            local_hash: hash_base + 1,
                        },
                        args: vec![pointee, global_ty],
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: s_rc,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_ptr),
                                    ty: ptr_inner,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_alloc),
                                    ty: global_ty,
                                    offset: ptr_size,
                                },
                            ]),
                            meta: StructMeta {
                                candidate: StructCandidate::Rc(HeapAllocator::Global),
                                ..StructMeta::default()
                            },
                        },
                    },
                    layout: LayoutFacts::sized(ptr_size, nz(4)),
                    js: JsFacts::plain(rc_ty),
                };
                rc_desc.layout.drop = DropKind::Own;
                interns.types.insert(rc_desc);

                let mut wk_desc = TypeDescriptor {
                    id: weak_ty,
                    name: None,
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: ALLOC_CRATE,
                            local_hash: hash_base + 2,
                        },
                        args: vec![pointee, global_ty],
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: s_weak,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_ptr),
                                    ty: ptr_inner,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_alloc),
                                    ty: global_ty,
                                    offset: ptr_size,
                                },
                            ]),
                            meta: StructMeta::default(),
                        },
                    },
                    layout: LayoutFacts::sized(ptr_size, nz(4)),
                    js: JsFacts::plain(weak_ty),
                };
                wk_desc.layout.drop = DropKind::Own;
                interns.types.insert(wk_desc);
                (rc_ty, weak_ty)
            };

            let (rc_u32, weak_u32) = mk_rc_pair(u32_ty, 100);
            let (rc_a, weak_a) = mk_rc_pair(ind_a, 110);
            let (rc_mu_a, _) = mk_rc_pair(mu_ind_a, 120);
            let (rc_b, _) = mk_rc_pair(ind_b, 130);
            let (rc_c, _) = mk_rc_pair(ind_c, 140);
            let (rc_str, _) = mk_rc_pair(str_ty, 150);
            let (rc_slice_u32, _) = mk_rc_pair(slice_u32, 160);
            let (rc_slice_drop, _) = mk_rc_pair(slice_drop, 170);
            let (rc_drop, _) = mk_rc_pair(drop_ty, 180);
            let (rc_dyn, _) = mk_rc_pair(dyn_ty, 190);
            let (rc_string, _) = mk_rc_pair(string_ty, 200);
            let (rc_vec_u32, _) = mk_rc_pair(vec_u32, 210);
            let (rc_refcell_str, _) = mk_rc_pair(refcell_str, 220);

            let guard_rc_u32 = alloc_id();
            let mut guard_desc = TypeDescriptor {
                id: guard_rc_u32,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: APP_CRATE,
                        local_hash: 230,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_guard,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: rc_u32,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, nz(4)),
                js: JsFacts {
                    peeled: rc_u32,
                    transparent: Some(TransparentField {
                        field: mires_object::jir::types::FieldIdx(0),
                        ty: rc_u32,
                    }),
                    ..JsFacts::plain(guard_rc_u32)
                },
            };
            guard_desc.layout.drop = DropKind::Own;
            interns.types.insert(guard_desc);

            let closure_clean = alloc_id();
            let mut cc_desc = TypeDescriptor {
                id: closure_clean,
                name: None,
                kind: TypeKind::Closure {
                    def: DefinitionId {
                        crate_id: APP_CRATE,
                        local_hash: 240,
                    },
                    upvars: vec![rc_refcell_str, rc_str, rc_slice_u32, rc_vec_u32],
                    fn_pointer_shim: None,
                },
                layout: LayoutFacts::sized(24, nz(4)),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(closure_clean)
                },
            };
            cc_desc.layout.drop = DropKind::Structural;
            interns.types.insert(cc_desc);

            let closure_with_dyn = alloc_id();
            let mut cd_desc = TypeDescriptor {
                id: closure_with_dyn,
                name: None,
                kind: TypeKind::Closure {
                    def: DefinitionId {
                        crate_id: APP_CRATE,
                        local_hash: 241,
                    },
                    upvars: vec![rc_str, rc_dyn],
                    fn_pointer_shim: None,
                },
                layout: LayoutFacts::sized(16, nz(4)),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(closure_with_dyn)
                },
            };
            cd_desc.layout.drop = DropKind::Structural;
            interns.types.insert(cd_desc);

            let mut mk_ptr = |pointee: TypeId, is_ref: bool| -> TypeId {
                let id = alloc_id();
                let is_sized = interns
                    .types
                    .get(pointee)
                    .is_some_and(|d| d.layout.is_sized());
                interns.types.insert(TypeDescriptor {
                    id,
                    name: None,
                    kind: if is_ref {
                        TypeKind::Reference {
                            pointee,
                            mutable: false,
                        }
                    } else {
                        TypeKind::RawPointer {
                            pointee,
                            mutable: false,
                        }
                    },
                    layout: LayoutFacts::sized(if is_sized { 4 } else { 8 }, nz(4)),
                    js: JsFacts::plain(id),
                });
                id
            };
            let ptr_u32 = mk_ptr(u32_ty, false);
            let ptr_a = mk_ptr(ind_a, false);
            let ptr_b = mk_ptr(ind_b, false);
            let ref_rc_a = mk_ptr(rc_a, true);
            let ref_rc_c = mk_ptr(rc_c, true);
            let ref_rc_dyn = mk_ptr(rc_dyn, true);

            Self {
                interns: Arc::new(interns),
                std_crates: BTreeSet::from([1, ALLOC_CRATE]),
                unit_ty,
                u32_ty,
                ind_a,
                ind_b,
                ind_c,
                mu_ind_a,
                drop_ty,
                str_ty,
                slice_u32,
                slice_drop,
                dyn_ty,
                string_ty,
                vec_u32,
                refcell_str,
                rc_u32,
                weak_u32,
                rc_a,
                weak_a,
                rc_mu_a,
                rc_b,
                rc_c,
                rc_str,
                rc_slice_u32,
                rc_slice_drop,
                rc_drop,
                rc_dyn,
                rc_string,
                rc_vec_u32,
                rc_refcell_str,
                guard_rc_u32,
                closure_clean,
                closure_with_dyn,
                ptr_u32,
                ptr_a,
                ptr_b,
                ref_rc_a,
                ref_rc_c,
                ref_rc_dyn,
            }
        }

        fn mk_item(&self, name: &str, hash: u64, sig: Signature) -> LinkItem {
            let id = ItemId {
                definition: DefinitionId {
                    crate_id: APP_CRATE,
                    local_hash: hash,
                },
                instantiation: 0,
            };
            let body = Body::Function(FnBody {
                item: id,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: sig,
            });
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Fn,
                crate_name: "app".to_owned(),
                debug_path: format!("app::{name}"),
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Default,
                jir: LinkJir::from_decoded(
                    ItemSummary::synthetic_available(JsName::from(name), Some(id)),
                    body,
                    OriginTable::empty(mires_object::jir::StrId(0)),
                    Arc::clone(&self.interns),
                ),
            }
        }

        fn solve(&self, acc: &NativeRcAuditAcc, saturate_all: bool) -> NativeRcPlan {
            let empty_disq = TrackedSet::default();
            close_native_rc_plan(
                acc,
                &empty_disq,
                &[&self.interns.types],
                false,
                false,
                &self.std_crates,
                saturate_all,
            )
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "multi-case test exercising NativeRcPlan family closure, casts, coercions, and saturation"
    )]
    fn native_rc_plan_tracks_raw_map_and_count_observation_across_families_casts_and_coercions() {
        let fx = RcPlanTestFixture::new();
        let link_table = BTreeMap::new();
        let hook_ref = |hash: u64| RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: ALLOC_CRATE,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            link_name: mires_object::jir::StrId(0),
        };

        // 1. `as_ptr` + `into_raw` only -> zero `needs_raw_map` and zero `count_observed`.
        {
            let sig = Signature {
                arguments: vec![fx.ref_rc_a, fx.rc_c],
                result: fx.unit_ty,
                abi: AbiSignature::default(),
            };
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: APP_CRATE,
                        local_hash: 500,
                    },
                    instantiation: 0,
                },
                sig.clone(),
            );
            let p_ref = b.param(fx.ref_rc_a, O);
            let p_val = b.param(fx.rc_c, O);
            let e = FuncBuilder::ENTRY;
            let _ = b.op(
                e,
                OpKind::Call {
                    callee: hook_ref(1),
                    args: vec![p_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcAsPtr),
                },
                fx.ptr_a,
                O,
            );
            let _ = b.op(
                e,
                OpKind::Call {
                    callee: hook_ref(2),
                    args: vec![p_val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcIntoRaw),
                },
                fx.ptr_a,
                O,
            );
            b.terminate(e, RTerm::Return(None));
            let func = b.finish();
            let item = fx.mk_item("as_ptr_only", 500, sig);
            let mut acc = NativeRcAuditAcc::default();
            scan_func_for_native_rc_core(
                &item,
                &func,
                &fx.interns,
                &link_table,
                &fx.std_crates,
                None,
                &mut acc,
            );
            let plan = fx.solve(&acc, false);
            for h in [fx.rc_a, fx.weak_a, fx.rc_c, fx.rc_str, fx.rc_dyn] {
                assert!(
                    !plan.needs_raw_map(h),
                    "as_ptr/into_raw alone must not need raw_map"
                );
                assert!(
                    !plan.is_count_observed(h),
                    "as_ptr/into_raw alone must not mark count_observed"
                );
            }
        }

        // 2. `NativeRcFromRaw(Rc<IndA>)` + `PtrToPtr(*const IndB -> *const IndA)`:
        //    marks `Rc<IndA>`, `Weak<IndA>` (shared inner), `Rc<MaybeUninit<IndA>>` (peeled
        //    pointee), `Rc<IndB>` (backward cast), and `Rc<dyn Trait>` (conservative dyn guard),
        //    while unrelated `Rc<IndC>` and `Rc<str>` stay clean!
        {
            let sig = Signature {
                arguments: vec![fx.ptr_b],
                result: fx.rc_a,
                abi: AbiSignature::default(),
            };
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: APP_CRATE,
                        local_hash: 501,
                    },
                    instantiation: 0,
                },
                sig.clone(),
            );
            let pb = b.param(fx.ptr_b, O);
            let e = FuncBuilder::ENTRY;
            let pa = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: pb,
                    from: fx.ptr_b,
                    to: fx.ptr_a,
                },
                fx.ptr_a,
                O,
            );
            let rc = b.op(
                e,
                OpKind::Call {
                    callee: hook_ref(3),
                    args: vec![pa],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcFromRaw),
                },
                fx.rc_a,
                O,
            );
            b.terminate(e, RTerm::Return(Some(rc)));
            let func = b.finish();
            let item = fx.mk_item("from_raw_cast", 501, sig);
            let mut acc = NativeRcAuditAcc::default();
            scan_func_for_native_rc_core(
                &item,
                &func,
                &fx.interns,
                &link_table,
                &fx.std_crates,
                None,
                &mut acc,
            );
            let plan = fx.solve(&acc, false);
            for h in [fx.rc_a, fx.weak_a, fx.rc_mu_a, fx.rc_b, fx.rc_dyn] {
                assert!(plan.needs_raw_map(h), "expected needs_raw_map for {h:?}");
                assert!(
                    plan.is_count_observed(h),
                    "raw_map family {h:?} must also be count_observed"
                );
            }
            for h in [fx.rc_c, fx.rc_str, fx.rc_u32] {
                assert!(!plan.needs_raw_map(h), "unrelated {h:?} must elide raw_map");
                assert!(
                    !plan.is_count_observed(h),
                    "unrelated {h:?} must stay count-unobserved"
                );
            }
        }

        // 3. `NativeRcIncStrong(*const u32)` -> marks `Rc<u32>` & `Weak<u32>`, leaves `Rc<IndC>` clean.
        {
            let mut acc = NativeRcAuditAcc::default();
            acc.record_rc_op_target(
                Some(&fx.interns.types),
                StandardOperation::NativeRcIncStrong,
                Some(NativeRcHookTarget::Pointee(fx.u32_ty)),
            );
            let plan = fx.solve(&acc, false);
            assert!(plan.needs_raw_map(fx.rc_u32) && plan.needs_raw_map(fx.weak_u32));
            assert!(plan.is_count_observed(fx.rc_u32) && plan.is_count_observed(fx.weak_u32));
            assert!(!plan.needs_raw_map(fx.rc_c) && !plan.is_count_observed(fx.rc_c));
        }

        // 4. `NativeWeakFromRaw(Weak<u32>)` -> propagates through `RcInner<u32>` to `Rc<u32>`.
        {
            let mut acc = NativeRcAuditAcc::default();
            acc.record_rc_op_target(
                Some(&fx.interns.types),
                StandardOperation::NativeWeakFromRaw,
                Some(NativeRcHookTarget::Handle(fx.weak_u32)),
            );
            let plan = fx.solve(&acc, false);
            assert!(plan.needs_raw_map(fx.rc_u32) && plan.is_count_observed(fx.rc_u32));
            assert!(!plan.needs_raw_map(fx.rc_c));
        }

        // 5. `strong_count` on `Rc<dyn Trait>` + coercion `Rc<IndC> -> Rc<dyn Trait>`:
        //    propagates `count_observed` back to `Rc<IndC>` while keeping `needs_raw_map == false`!
        {
            let sig = Signature {
                arguments: vec![fx.rc_c, fx.ref_rc_dyn],
                result: fx.u32_ty,
                abi: AbiSignature::default(),
            };
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: APP_CRATE,
                        local_hash: 502,
                    },
                    instantiation: 0,
                },
                sig.clone(),
            );
            let p_c = b.param(fx.rc_c, O);
            let p_rdyn = b.param(fx.ref_rc_dyn, O);
            let e = FuncBuilder::ENTRY;
            let _ = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: p_c,
                    from: fx.rc_c,
                    to: fx.rc_dyn,
                },
                fx.rc_dyn,
                O,
            );
            let cnt = b.op(
                e,
                OpKind::Call {
                    callee: hook_ref(4),
                    args: vec![p_rdyn],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcStrongCount),
                },
                fx.u32_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(cnt)));
            let func = b.finish();
            let item = fx.mk_item("coerce_strong_count", 502, sig);
            let mut acc = NativeRcAuditAcc::default();
            scan_func_for_native_rc_core(
                &item,
                &func,
                &fx.interns,
                &link_table,
                &fx.std_crates,
                None,
                &mut acc,
            );
            let plan = fx.solve(&acc, false);
            assert!(plan.is_count_observed(fx.rc_dyn));
            assert!(plan.is_count_observed(fx.rc_c));
            assert!(!plan.needs_raw_map(fx.rc_dyn) && !plan.needs_raw_map(fx.rc_c));
            assert!(!plan.is_count_observed(fx.rc_a) && !plan.is_count_observed(fx.rc_str));
        }

        // 6. `NativeRcFromRaw` on `Rc<dyn Trait>` MUST saturate `raw_map` & `count_observed` to All.
        {
            let mut acc = NativeRcAuditAcc::default();
            acc.record_rc_op_target(
                Some(&fx.interns.types),
                StandardOperation::NativeRcFromRaw,
                Some(NativeRcHookTarget::Handle(fx.rc_dyn)),
            );
            let plan = fx.solve(&acc, false);
            assert!(plan.raw_map_handles.is_all() && plan.count_observed_handles.is_all());
        }

        // 7. `PointerWithExposedProvenance` (non-small-const) -> `*const IndA` + `from_raw(Rc<IndA>)`
        //    saturates `raw_map_handles = All`; small const (< 4096) does NOT saturate.
        {
            let sig = Signature {
                arguments: vec![fx.u32_ty],
                result: fx.rc_a,
                abi: AbiSignature::default(),
            };
            let run_exposed = |use_small_const: bool| -> NativeRcPlan {
                let mut b = FuncBuilder::new(
                    ItemId {
                        definition: DefinitionId {
                            crate_id: APP_CRATE,
                            local_hash: 503,
                        },
                        instantiation: 0,
                    },
                    sig.clone(),
                );
                let p_addr = b.param(fx.u32_ty, O);
                let e = FuncBuilder::ENTRY;
                let src = if use_small_const {
                    b.op(
                        e,
                        OpKind::Const(ConstTree::Scalar {
                            bits: 4,
                            width: IntWidth::W32,
                        }),
                        fx.u32_ty,
                        O,
                    )
                } else {
                    p_addr
                };
                let pa = b.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PointerWithExposedProvenance,
                        v: src,
                        from: fx.u32_ty,
                        to: fx.ptr_a,
                    },
                    fx.ptr_a,
                    O,
                );
                let rc = b.op(
                    e,
                    OpKind::Call {
                        callee: hook_ref(5),
                        args: vec![pa],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeRcFromRaw),
                    },
                    fx.rc_a,
                    O,
                );
                b.terminate(e, RTerm::Return(Some(rc)));
                let func = b.finish();
                let item = fx.mk_item("exposed_from_raw", 503, sig.clone());
                let mut acc = NativeRcAuditAcc::default();
                scan_func_for_native_rc_core(
                    &item,
                    &func,
                    &fx.interns,
                    &link_table,
                    &fx.std_crates,
                    None,
                    &mut acc,
                );
                fx.solve(&acc, false)
            };
            let sat_plan = run_exposed(false);
            assert!(sat_plan.raw_map_handles.is_all());
            let dangling_plan = run_exposed(true);
            assert!(!dangling_plan.raw_map_handles.is_all());
            assert!(dangling_plan.needs_raw_map(fx.rc_a));
            assert!(!dangling_plan.needs_raw_map(fx.rc_c));
        }

        // 8. Fallback function (`saturate_all = true`) fails closed to conservative All.
        let fallback_plan = fx.solve(&NativeRcAuditAcc::default(), true);
        assert!(fallback_plan.raw_map_handles.is_all());
        assert!(fallback_plan.count_observed_handles.is_all());
    }

    #[test]
    fn ty_effectively_needs_drop_elides_count_unobserved_native_rc_and_fails_closed() {
        let fx = RcPlanTestFixture::new();
        let table = &fx.interns.types;
        let empty_rcfree = BTreeSet::new();
        let heap = HeapPlan::test_unregistered().with_native_rc(true);
        let clean_rc = NativeRcPlan::empty();

        // Count-unobserved concrete drop-free `NativeRc` types elide drop obligation!
        for (ty, label) in [
            (fx.rc_u32, "Rc<u32>"),
            (fx.rc_a, "Rc<IndA>"),
            (fx.rc_str, "Rc<str>"),
            (fx.rc_slice_u32, "Rc<[u32]>"),
            (fx.rc_string, "Rc<String>"),
            (fx.rc_vec_u32, "Rc<Vec<u32>>"),
            (fx.rc_refcell_str, "Rc<RefCell<String>>"),
            (fx.closure_clean, "Closure capturing clean NativeRc values"),
        ] {
            assert!(
                !ty_effectively_needs_drop_for_heap_with_rc_plan(
                    table,
                    ty,
                    &heap,
                    &empty_rcfree,
                    Some(&clean_rc),
                ),
                "{label} must elide drop obligation when count-unobserved"
            );
        }

        // Fail closed when `rc_plan` is absent (`None`) or conservative (`All`).
        assert!(ty_effectively_needs_drop_for_heap_with_rc_plan(
            table,
            fx.rc_u32,
            &heap,
            &empty_rcfree,
            None,
        ));
        assert!(ty_effectively_needs_drop_for_heap_with_rc_plan(
            table,
            fx.rc_u32,
            &heap,
            &empty_rcfree,
            Some(&NativeRcPlan::conservative()),
        ));

        // Fail closed on droppable pointee, `dyn Trait`, own-drop wrapper, `Weak`, or closure
        // capturing `Rc<dyn Trait>`.
        for (ty, label) in [
            (fx.rc_drop, "Rc<CustomDrop>"),
            (fx.rc_slice_drop, "Rc<[CustomDrop]>"),
            (fx.rc_dyn, "Rc<dyn Trait>"),
            (fx.closure_with_dyn, "Closure capturing Rc<dyn Trait>"),
            (fx.guard_rc_u32, "Own-drop Guard(Rc<u32>)"),
            (fx.weak_u32, "Weak<u32>"),
        ] {
            assert!(
                ty_effectively_needs_drop_for_heap_with_rc_plan(
                    table,
                    ty,
                    &heap,
                    &empty_rcfree,
                    Some(&clean_rc),
                ),
                "{label} must fail closed and retain drop obligation"
            );
        }

        // Count-observed `Rc<u32>` MUST retain drop obligation while `Rc<str>` stays drop-free.
        let obs_u32 = NativeRcPlan {
            raw_map_handles: TrackedSet::empty(),
            count_observed_handles: TrackedSet::Exact(BTreeSet::from([fx.rc_u32])),
            disqualified_pointees: TrackedSet::empty(),
        };
        assert!(ty_effectively_needs_drop_for_heap_with_rc_plan(
            table,
            fx.rc_u32,
            &heap,
            &empty_rcfree,
            Some(&obs_u32),
        ));
        assert!(!ty_effectively_needs_drop_for_heap_with_rc_plan(
            table,
            fx.rc_str,
            &heap,
            &empty_rcfree,
            Some(&obs_u32),
        ));

        // Disqualified `Rc<u32>` (in `ext.rc_retyped`) or `fat_str = true` on `Rc<str>` MUST fail closed.
        let mut disq_heap = heap.clone();
        disq_heap.set_ext(HeapPlanExt {
            rc_retyped: TrackedSet::Exact(BTreeSet::from([fx.rc_u32])),
            ..HeapPlanExt::default()
        });
        assert!(ty_effectively_needs_drop_for_heap_with_rc_plan(
            table,
            fx.rc_u32,
            &disq_heap,
            &empty_rcfree,
            Some(&clean_rc),
        ));
        let fat_heap = heap.clone().with_fat_str(true);
        assert!(ty_effectively_needs_drop_for_heap_with_rc_plan(
            table,
            fx.rc_str,
            &fat_heap,
            &empty_rcfree,
            Some(&clean_rc),
        ));
        // `Rc<String>` when `native_string_enabled = false` MUST retain drop obligation.
        let no_nstr_heap = heap.with_native_string(false);
        assert!(ty_effectively_needs_drop_for_heap_with_rc_plan(
            table,
            fx.rc_string,
            &no_nstr_heap,
            &empty_rcfree,
            Some(&clean_rc),
        ));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies positive Value/Cell ephemeral Rc::ptr_eq weak elision and 3 fail-closed hazards"
    )]
    fn ephemeral_ptr_eq_weak_elision_and_fail_closed() {
        use mires_object::jir::semantic::{DirectItemRef, DropGlue};
        use mires_object::jir::types::{JsShape, PointerForm};

        #[derive(Clone, Copy)]
        enum Case {
            PositiveValue,
            PositiveCell,
            FailInterveningCall,
            FailWeakUpgradeEscape,
            FailMixedRealWeak,
        }

        let mut interns = Interns::new();
        let nz4 = NonZeroU64::new(4).unwrap();
        let nz8 = NonZeroU64::new(8).unwrap();
        let unit_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let global_ty = TypeId(4);
        let dyn_ty = TypeId(5);
        let inner_ty = TypeId(6);
        let ptr_inner_ty = TypeId(7);
        let rc_dyn = TypeId(8);
        let weak_dyn = TypeId(9);
        let ref_rc_dyn = TypeId(10);
        let ref_weak_dyn = TypeId(11);
        let mut_weak_dyn = TypeId(12);
        let opt_rc_dyn = TypeId(13);

        let s_global = interns.intern_str("Global");
        let s_inner = interns.intern_str("RcInner");
        let s_strong = interns.intern_str("strong");
        let s_weak_f = interns.intern_str("weak");
        let s_val = interns.intern_str("value");
        let s_ptr = interns.intern_str("ptr");
        let s_alloc = interns.intern_str("alloc");
        let s_rc = interns.intern_str("Rc");
        let s_weak = interns.intern_str("Weak");
        let s_opt = interns.intern_str("Option");
        let s_side = interns.intern_str("user$side_effect");
        let s_weak_dg = interns.intern_str("weak_dyn_drop_glue");

        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(bool_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(u32_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: global_ty,
            name: Some(s_global),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: ALLOC_CRATE,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_global,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(global_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: dyn_ty,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    DefinitionId {
                        crate_id: APP_CRATE,
                        local_hash: 77,
                    },
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts {
                shape: mires_object::jir::types::LayoutShape::Unsized {
                    prefix_size: 0,
                    align: NonZeroU64::new(1).unwrap(),
                },
                drop: DropKind::None,
            },
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(dyn_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: inner_ty,
            name: Some(s_inner),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: ALLOC_CRATE,
                    local_hash: 9,
                },
                args: vec![dyn_ty],
                abi: NominalAbi::C,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_weak_f),
                            ty: u32_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: dyn_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::unsized_layout(8, nz4),
            js: JsFacts::plain(inner_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: ptr_inner_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: inner_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts::plain(ptr_inner_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: rc_dyn,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: ALLOC_CRATE,
                    local_hash: 10,
                },
                args: vec![dyn_ty, global_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_inner_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: global_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, nz8).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(rc_dyn)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: weak_dyn,
            name: Some(s_weak),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: ALLOC_CRATE,
                    local_hash: 11,
                },
                args: vec![dyn_ty, global_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_weak,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_inner_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: global_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz8).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(weak_dyn)
            },
        });
        for (id, pointee, mutable) in [
            (ref_rc_dyn, rc_dyn, false),
            (ref_weak_dyn, weak_dyn, false),
            (mut_weak_dyn, weak_dyn, true),
        ] {
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Thin),
                    ..JsFacts::plain(id)
                },
            });
        }
        interns.types.insert(TypeDescriptor {
            id: opt_rc_dyn,
            name: Some(s_opt),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                args: vec![rc_dyn],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_opt,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz8).with_drop(DropKind::Structural),
            js: JsFacts::plain(opt_rc_dyn),
        });

        let interns = Arc::new(interns);
        let std_crates = BTreeSet::from([1, ALLOC_CRATE]);
        let link_table = BTreeMap::new();
        let hook_ref = |hash: u64| RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: ALLOC_CRATE,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            link_name: mires_object::jir::StrId(0),
        };

        let run = |case: Case| -> (EphemeralPtrEqWeakOps, NativeRcPlan) {
            let sig = Signature {
                arguments: vec![ref_rc_dyn, ref_rc_dyn, ref_weak_dyn],
                result: bool_ty,
                abi: AbiSignature::default(),
            };
            let fn_id = ItemId {
                definition: DefinitionId {
                    crate_id: APP_CRATE,
                    local_hash: 990,
                },
                instantiation: 0,
            };
            let mut b = FuncBuilder::new(fn_id, sig.clone());
            let e = FuncBuilder::ENTRY;
            let p_a = b.param(ref_rc_dyn, O);
            let p_b = b.param(ref_rc_dyn, O);
            let p_real_w = b.param(ref_weak_dyn, O);

            let wa = b.op(
                e,
                OpKind::Call {
                    callee: hook_ref(1),
                    args: vec![p_a],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                },
                weak_dyn,
                O,
            );
            let wb = b.op(
                e,
                OpKind::Call {
                    callee: hook_ref(1),
                    args: vec![p_b],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                },
                weak_dyn,
                O,
            );

            let (rwa, rwb, drop_a_cell, drop_b_cell) = if matches!(case, Case::PositiveCell) {
                let ca = b.cell(weak_dyn, false, O);
                let cb = b.cell(weak_dyn, false, O);
                b.effect(e, OpKind::CellStore { cell: ca, v: wa }, O);
                b.effect(e, OpKind::CellStore { cell: cb, v: wb }, O);
                let ra = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Cell(ca),
                        path: Vec::new(),
                        mutable: false,
                    },
                    ref_weak_dyn,
                    O,
                );
                let rb = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Cell(cb),
                        path: Vec::new(),
                        mutable: false,
                    },
                    ref_weak_dyn,
                    O,
                );
                (ra, rb, Some(ca), Some(cb))
            } else {
                let ra = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(wa),
                        path: Vec::new(),
                        mutable: false,
                    },
                    ref_weak_dyn,
                    O,
                );
                let rb = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(wb),
                        path: Vec::new(),
                        mutable: false,
                    },
                    ref_weak_dyn,
                    O,
                );
                (ra, rb, None, None)
            };

            let eq = b.op(
                e,
                OpKind::Call {
                    callee: hook_ref(2),
                    args: vec![
                        rwa,
                        if matches!(case, Case::FailMixedRealWeak) {
                            p_real_w
                        } else {
                            rwb
                        },
                    ],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                },
                bool_ty,
                O,
            );

            match case {
                Case::FailInterveningCall => {
                    b.effect(
                        e,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: APP_CRATE,
                                        local_hash: 991,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_side,
                            },
                            args: Vec::new(),
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        O,
                    );
                }
                Case::FailWeakUpgradeEscape => {
                    let _ = b.op(
                        e,
                        OpKind::Call {
                            callee: hook_ref(4),
                            args: vec![rwa],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::NativeWeakUpgrade),
                        },
                        opt_rc_dyn,
                        O,
                    );
                }
                Case::PositiveValue | Case::PositiveCell | Case::FailMixedRealWeak => {}
            }

            if let (Some(ca), Some(cb)) = (drop_a_cell, drop_b_cell) {
                let d_wdg = DirectItemRef {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: ALLOC_CRATE,
                            local_hash: 99,
                        },
                        instantiation: 0,
                    },
                    link_name: s_weak_dg,
                };
                b.effect(
                    e,
                    OpKind::Drop {
                        root: Root::Cell(ca),
                        path: Vec::new(),
                        glue: DropGlue::Direct(d_wdg),
                    },
                    O,
                );
                b.effect(
                    e,
                    OpKind::Drop {
                        root: Root::Cell(cb),
                        path: Vec::new(),
                        glue: DropGlue::Direct(d_wdg),
                    },
                    O,
                );
            } else {
                let mwa = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(wa),
                        path: Vec::new(),
                        mutable: true,
                    },
                    mut_weak_dyn,
                    O,
                );
                let mwb = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(wb),
                        path: Vec::new(),
                        mutable: true,
                    },
                    mut_weak_dyn,
                    O,
                );
                b.effect(
                    e,
                    OpKind::Call {
                        callee: hook_ref(3),
                        args: vec![mwa],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
                    },
                    O,
                );
                b.effect(
                    e,
                    OpKind::Call {
                        callee: hook_ref(3),
                        args: vec![mwb],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
                    },
                    O,
                );
            }

            b.terminate(e, RTerm::Return(Some(eq)));
            let func = b.finish();
            let item = LinkItem {
                name: JsName::from("ephemeral_ptr_eq"),
                kind: ItemKind::Fn,
                crate_name: "app".to_owned(),
                debug_path: "app::ephemeral_ptr_eq".to_owned(),
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Default,
                jir: LinkJir::from_decoded(
                    ItemSummary::synthetic_available(JsName::from("ephemeral_ptr_eq"), Some(fn_id)),
                    Body::Function(FnBody {
                        item: fn_id,
                        locals: IndexVec::new(),
                        blocks: IndexVec::new(),
                        semantic: BodySemantic::Ordinary,
                        signature: sig,
                    }),
                    OriginTable::empty(mires_object::jir::StrId(0)),
                    Arc::clone(&interns),
                ),
            };
            let ephemeral = find_ephemeral_ptr_eq_weak_ops(&func, &interns.types);
            let mut acc = NativeRcAuditAcc::default();
            scan_func_for_native_rc_core(
                &item,
                &func,
                &interns,
                &link_table,
                &std_crates,
                None,
                &mut acc,
            );
            let empty_disq = TrackedSet::default();
            let plan = close_native_rc_plan(
                &acc,
                &empty_disq,
                &[&interns.types],
                false,
                false,
                &std_crates,
                false,
            );
            (ephemeral, plan)
        };

        let (eph_val, plan_val) = run(Case::PositiveValue);
        assert_eq!(eph_val.elided_downgrade_vals.len(), 2);
        assert_eq!(eph_val.elided_weak_drop_args.len(), 2);
        assert_eq!(eph_val.elided_ops.len(), 5);
        assert!(
            !plan_val.is_count_observed(rc_dyn) && !plan_val.is_count_observed(weak_dyn),
            "ephemeral Value Rc::ptr_eq must NOT mark rc_dyn/weak_dyn count_observed"
        );

        let (eph_cell, plan_cell) = run(Case::PositiveCell);
        assert_eq!(eph_cell.elided_downgrade_vals.len(), 2);
        assert_eq!(eph_cell.elided_weak_cells.len(), 2);
        assert_eq!(eph_cell.elided_ops.len(), 5);
        assert!(
            !plan_cell.is_count_observed(rc_dyn) && !plan_cell.is_count_observed(weak_dyn),
            "ephemeral single-store Cell Rc::ptr_eq must NOT mark rc_dyn/weak_dyn count_observed"
        );

        let (eph_call, plan_call) = run(Case::FailInterveningCall);
        assert!(
            eph_call.elided_downgrade_vals.is_empty() && eph_call.elided_ops.is_empty(),
            "intervening side-effecting call MUST fail closed and forbid elision"
        );
        assert!(plan_call.is_count_observed(rc_dyn));

        let (eph_upg, plan_upg) = run(Case::FailWeakUpgradeEscape);
        assert!(
            eph_upg.elided_ops.is_empty(),
            "NativeWeakUpgrade on downgraded weak MUST fail closed"
        );
        assert!(plan_upg.is_count_observed(rc_dyn));

        let (eph_mix, plan_mix) = run(Case::FailMixedRealWeak);
        assert!(
            !eph_mix.elided_downgrade_vals.is_empty() && eph_mix.elided_ops.len() < 5,
            "NativeWeakPtrEq mixing a real Weak param with an ephemeral Weak MUST NOT elide the PtrEq op"
        );
        assert!(plan_mix.is_count_observed(rc_dyn));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive structural and whole-program soundness matrix for intrusive NativeRc"
    )]
    fn intrusive_native_rc_structural_and_whole_program_soundness() {
        use mires_object::jir::semantic::HostPayload;
        use mires_object::jir::types::{EnumMeta, EnumTagLayout, ExportSchema, VariantDescriptor};

        let mut interns = Interns::new();
        let s_global = interns.intern_str("Global");
        let s_inner = interns.intern_str("RcInner");
        let s_rc = interns.intern_str("Rc");
        let s_weak = interns.intern_str("Weak");
        let s_strong = interns.intern_str("strong");
        let s_weak_f = interns.intern_str("weak");
        let s_val = interns.intern_str("value");
        let s_ptr = interns.intern_str("ptr");
        let s_alloc = interns.intern_str("alloc");
        let s_kind = interns.intern_str("kind");
        let s_dom = interns.intern_str("dom");
        let s_marker = interns.intern_str("_marker");
        let s_bad_rc = interns.intern_str("$rc");
        let s_bad_wc = interns.intern_str("$wc");
        let s_bytes = interns.intern_str("bytes");
        let s_struct = interns.intern_str("Payload");
        let s_rawtojs = interns.intern_str("mires.host.rawtojs");
        let s_opaquetojs = interns.intern_str("mires.host.opaquetojs");
        let s_cb0 = interns.intern_str("mires.host.callback0");
        let s_get_mut = interns.intern_str("mires_rc_get_mut_unchecked");
        let s_as_ptr = interns.intern_str("mires_rc_as_ptr");
        let s_ext = interns.intern_str("js_extern_fn");

        let mut next_id = 1u128;
        let mut alloc_id = || {
            let id = TypeId(next_id);
            next_id += 1;
            id
        };

        let unit_ty = alloc_id();
        let u8_ty = alloc_id();
        let u32_ty = alloc_id();
        let arr4_u8 = alloc_id();
        let global_ty = alloc_id();
        let zst_ty = alloc_id();
        let tuple_ty = alloc_id();
        let enum_ty = alloc_id();
        let slice_ty = alloc_id();
        let dyn_ty = alloc_id();

        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, nz(1)),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: u8_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, nz(1)),
            js: JsFacts::plain(u8_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz(4)),
            js: JsFacts::plain(u32_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: arr4_u8,
            name: None,
            kind: TypeKind::Array {
                element: u8_ty,
                length: 4,
            },
            layout: LayoutFacts::sized(4, nz(1)),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(arr4_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: global_ty,
            name: Some(s_global),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: ALLOC_CRATE,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_global,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(0, nz(1)),
            js: JsFacts::plain(global_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: zst_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: APP_CRATE,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_struct,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(0, nz(1)),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(zst_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: tuple_ty,
            name: None,
            kind: TypeKind::Tuple(vec![u32_ty, u32_ty]),
            layout: LayoutFacts::sized(8, nz(4)),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(tuple_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: enum_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: APP_CRATE,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![VariantDescriptor {
                        name: s_kind,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: u32_ty,
                            offset: 0,
                        }]),
                    }]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz(4)),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(enum_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: slice_ty,
            name: None,
            kind: TypeKind::Slice(u32_ty),
            layout: LayoutFacts::unsized_layout(0, nz(4)),
            js: JsFacts::plain(slice_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: dyn_ty,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    DefinitionId {
                        crate_id: APP_CRATE,
                        local_hash: 4,
                    },
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, nz(1)),
            js: JsFacts::plain(dyn_ty),
        });

        let mut add_struct = |hash: u64,
                              fields: Vec<FieldDescriptor>,
                              size: u64,
                              drop: DropKind,
                              boundary: PinnedBoundary|
         -> TypeId {
            let id = alloc_id();
            interns.types.insert(TypeDescriptor {
                id,
                name: Some(s_struct),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: APP_CRATE,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary,
                    kind: AdtKind::Struct {
                        name: s_struct,
                        fields: IndexVec::from(fields),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(size, nz(4)).with_drop(drop),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(id)
                },
            });
            id
        };

        let plain_fields = || {
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_kind),
                    ty: u32_ty,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_dom),
                    ty: u32_ty,
                    offset: 4,
                },
            ]
        };

        // Structs under test:
        let s_good = add_struct(
            100,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_kind),
                    ty: u32_ty,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_dom),
                    ty: u32_ty,
                    offset: 4,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_marker),
                    ty: zst_ty,
                    offset: 8,
                },
            ],
            8,
            DropKind::None,
            PinnedBoundary::None,
        );
        let s_good_cb = add_struct(101, plain_fields(), 8, DropKind::None, PinnedBoundary::None);
        let s_good_drop = add_struct(102, plain_fields(), 8, DropKind::Own, PinnedBoundary::None);
        let s_bad_drop_mut =
            add_struct(103, plain_fields(), 8, DropKind::Own, PinnedBoundary::None);
        let s_bad_dyn = add_struct(104, plain_fields(), 8, DropKind::None, PinnedBoundary::None);
        let s_bad_getmut = add_struct(105, plain_fields(), 8, DropKind::None, PinnedBoundary::None);
        let s_bad_raw_mut =
            add_struct(106, plain_fields(), 8, DropKind::None, PinnedBoundary::None);
        let s_bad_exported_sig =
            add_struct(107, plain_fields(), 8, DropKind::None, PinnedBoundary::None);
        let s_bad_rawtojs =
            add_struct(108, plain_fields(), 8, DropKind::None, PinnedBoundary::None);
        let s_bad_opaquetojs =
            add_struct(109, plain_fields(), 8, DropKind::None, PinnedBoundary::None);
        let s_bad_extern = add_struct(110, plain_fields(), 8, DropKind::None, PinnedBoundary::None);
        let s_bad_schema = add_struct(111, plain_fields(), 8, DropKind::None, PinnedBoundary::None);
        interns
            .export_schemas
            .insert(s_bad_schema, ExportSchema::default());
        let s_bad_rc_field = add_struct(
            112,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_bad_rc),
                ty: u32_ty,
                offset: 0,
            }],
            4,
            DropKind::None,
            PinnedBoundary::None,
        );
        let s_bad_wc_field = add_struct(
            113,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_bad_wc),
                ty: u32_ty,
                offset: 0,
            }],
            4,
            DropKind::None,
            PinnedBoundary::None,
        );
        let s_bad_pod_flat = add_struct(
            114,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_bytes),
                ty: arr4_u8,
                offset: 0,
            }],
            4,
            DropKind::None,
            PinnedBoundary::None,
        );

        // Structural checks directly via `extract_intrusive_struct_field_keys`.
        assert_eq!(
            extract_intrusive_struct_field_keys(&interns.types, &interns, s_good),
            Some(vec!["kind".to_owned(), "dom".to_owned()]),
            "plain struct with ZST field must omit ZST and expose declared keys in order"
        );
        for (label, bad_ty) in [
            ("$rc field", s_bad_rc_field),
            ("$wc field", s_bad_wc_field),
            ("PodFlat byte struct", s_bad_pod_flat),
            ("export_schemas struct", s_bad_schema),
            ("0-field ZST struct", zst_ty),
            ("Tuple", tuple_ty),
            ("Enum", enum_ty),
            ("Slice", slice_ty),
            ("Dynamic", dyn_ty),
        ] {
            assert!(
                !is_intrusive_payload_struct_eligible(&interns.types, &interns, bad_ty),
                "SOUNDNESS: {label} MUST fail structural intrusive NativeRc eligibility"
            );
        }

        let mut add_rc_family = |pointee: TypeId, base_hash: u64| -> (TypeId, TypeId) {
            let inner = alloc_id();
            let ptr_inner = alloc_id();
            let rc = alloc_id();
            let wk = alloc_id();
            let sized = interns
                .types
                .get(pointee)
                .is_some_and(|d| d.layout.is_sized());
            interns.types.insert(TypeDescriptor {
                id: inner,
                name: Some(s_inner),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: ALLOC_CRATE,
                        local_hash: base_hash,
                    },
                    args: vec![pointee],
                    abi: NominalAbi::C,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_inner,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_strong),
                                ty: u32_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_weak_f),
                                ty: u32_ty,
                                offset: 4,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_val),
                                ty: pointee,
                                offset: 8,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                layout: if sized {
                    LayoutFacts::sized(16, nz(4))
                } else {
                    LayoutFacts::unsized_layout(8, nz(4))
                },
                js: JsFacts::plain(inner),
            });
            interns.types.insert(TypeDescriptor {
                id: ptr_inner,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: inner,
                    mutable: false,
                },
                layout: LayoutFacts::sized(if sized { 4 } else { 8 }, nz(4)),
                js: JsFacts::plain(ptr_inner),
            });
            interns.types.insert(TypeDescriptor {
                id: rc,
                name: Some(s_rc),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: ALLOC_CRATE,
                        local_hash: base_hash + 1,
                    },
                    args: vec![pointee, global_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_ptr),
                                ty: ptr_inner,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_alloc),
                                ty: global_ty,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(if sized { 4 } else { 8 }, nz(4))
                    .with_drop(DropKind::Own),
                js: JsFacts::plain(rc),
            });
            interns.types.insert(TypeDescriptor {
                id: wk,
                name: Some(s_weak),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: ALLOC_CRATE,
                        local_hash: base_hash + 2,
                    },
                    args: vec![pointee, global_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_weak,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_ptr),
                                ty: ptr_inner,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_alloc),
                                ty: global_ty,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(if sized { 4 } else { 8 }, nz(4))
                    .with_drop(DropKind::Own),
                js: JsFacts::plain(wk),
            });
            (rc, wk)
        };

        let (rc_good, wk_good) = add_rc_family(s_good, 200);
        let (rc_good_cb, _) = add_rc_family(s_good_cb, 210);
        let (rc_good_drop, _) = add_rc_family(s_good_drop, 220);
        let (rc_bad_drop_mut, _) = add_rc_family(s_bad_drop_mut, 230);
        let (rc_bad_dyn, wk_bad_dyn) = add_rc_family(s_bad_dyn, 240);
        let (rc_dyn, _) = add_rc_family(dyn_ty, 250);
        let (rc_bad_getmut, wk_bad_getmut) = add_rc_family(s_bad_getmut, 260);
        let (rc_bad_raw_mut, _) = add_rc_family(s_bad_raw_mut, 270);
        let (rc_bad_exported_sig, _) = add_rc_family(s_bad_exported_sig, 280);
        let (rc_bad_rawtojs, _) = add_rc_family(s_bad_rawtojs, 290);
        let (rc_bad_opaquetojs, _) = add_rc_family(s_bad_opaquetojs, 300);
        let (rc_bad_extern, _) = add_rc_family(s_bad_extern, 310);
        let (rc_bad_schema, _) = add_rc_family(s_bad_schema, 320);
        let (rc_bad_rc_field, _) = add_rc_family(s_bad_rc_field, 330);
        let (rc_bad_pod_flat, _) = add_rc_family(s_bad_pod_flat, 340);

        let mut add_ptr = |pointee: TypeId, is_raw: bool, mutable: bool| -> TypeId {
            let id = alloc_id();
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: if is_raw {
                    TypeKind::RawPointer { pointee, mutable }
                } else {
                    TypeKind::Reference { pointee, mutable }
                },
                layout: LayoutFacts::sized(4, nz(4)),
                js: JsFacts::plain(id),
            });
            id
        };

        let mut_rc_getmut = add_ptr(rc_bad_getmut, false, true);
        let ref_rc_raw_mut = add_ptr(rc_bad_raw_mut, false, false);
        let ptr_raw_mut = add_ptr(s_bad_raw_mut, true, true);
        let ptr_drop_mut = add_ptr(s_bad_drop_mut, true, true);
        let ref_rawtojs = add_ptr(s_bad_rawtojs, false, false);
        let ref_opaquetojs = add_ptr(s_bad_opaquetojs, false, false);
        let ref_extern = add_ptr(s_bad_extern, false, false);
        let ref_cb = add_ptr(s_good_cb, false, false);
        let ext_bytes = interns.intern_bytes(b"extern");

        let interns = Arc::new(interns);
        let std_crates = BTreeSet::from([ALLOC_CRATE]);
        let link_table = BTreeMap::new();

        let mk_item = |name: &str, hash: u64, linkage: Linkage, sig: Signature| LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Fn,
            crate_name: "app".to_owned(),
            debug_path: format!("app::{name}"),
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage,
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: LinkJir::from_decoded(
                ItemSummary::synthetic_available(
                    JsName::from(name),
                    Some(ItemId {
                        definition: DefinitionId {
                            crate_id: APP_CRATE,
                            local_hash: hash,
                        },
                        instantiation: 0,
                    }),
                ),
                Body::Function(FnBody {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: APP_CRATE,
                            local_hash: hash,
                        },
                        instantiation: 0,
                    },
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                    signature: sig,
                }),
                OriginTable::empty(mires_object::jir::StrId(0)),
                Arc::clone(&interns),
            ),
        };

        // Function 1 (internal): exercises every whole-program disqualifier plus safe callback0.
        let sig_main = Signature {
            arguments: vec![
                rc_bad_dyn,
                mut_rc_getmut,
                ref_rc_raw_mut,
                s_bad_raw_mut,
                ptr_drop_mut,
                s_bad_drop_mut,
                ref_rawtojs,
                ref_opaquetojs,
                ref_extern,
                ref_cb,
            ],
            result: unit_ty,
            abi: AbiSignature::default(),
        };
        let fn_main = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: APP_CRATE,
                        local_hash: 500,
                    },
                    instantiation: 0,
                },
                sig_main.clone(),
            );
            let e = FuncBuilder::ENTRY;
            let p_dyn = b.param(rc_bad_dyn, O);
            let p_getmut = b.param(mut_rc_getmut, O);
            let p_raw_rc = b.param(ref_rc_raw_mut, O);
            let p_raw_val = b.param(s_bad_raw_mut, O);
            let p_drop_ptr = b.param(ptr_drop_mut, O);
            let p_drop_val = b.param(s_bad_drop_mut, O);
            let p_rawtojs = b.param(ref_rawtojs, O);
            let p_opaquetojs = b.param(ref_opaquetojs, O);
            let p_extern = b.param(ref_extern, O);
            let p_cb = b.param(ref_cb, O);

            // 1. Rc<T> -> Rc<dyn Trait>
            let _ = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: p_dyn,
                    from: rc_bad_dyn,
                    to: rc_dyn,
                },
                rc_dyn,
                O,
            );
            // 2. NativeRcGetMutUnchecked(&mut Rc<T>)
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: ALLOC_CRATE,
                                local_hash: 501,
                            },
                            instantiation: 0,
                        },
                        link_name: s_get_mut,
                    },
                    args: vec![p_getmut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcGetMutUnchecked),
                },
                O,
            );
            // 3. Coupled NativeRcAsPtr + StoreThrough on s_bad_raw_mut
            let raw_p = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: ALLOC_CRATE,
                                local_hash: 502,
                            },
                            instantiation: 0,
                        },
                        link_name: s_as_ptr,
                    },
                    args: vec![p_raw_rc],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcAsPtr),
                },
                ptr_raw_mut,
                O,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: raw_p,
                    v: p_raw_val,
                },
                O,
            );
            // 4. Custom Drop struct + StoreThrough on s_bad_drop_mut
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: p_drop_ptr,
                    v: p_drop_val,
                },
                O,
            );
            // 5. Non-opaque host ops: rawtojs, opaquetojs, Extern
            let marker_def = DefinitionId {
                crate_id: 1,
                local_hash: 99,
            };
            b.effect(
                e,
                OpKind::Host {
                    payload: HostPayload::Marker {
                        section: s_rawtojs,
                        def: marker_def,
                        helpers: Vec::new(),
                    },
                    args: vec![p_rawtojs],
                },
                O,
            );
            b.effect(
                e,
                OpKind::Host {
                    payload: HostPayload::Marker {
                        section: s_opaquetojs,
                        def: marker_def,
                        helpers: Vec::new(),
                    },
                    args: vec![p_opaquetojs],
                },
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: APP_CRATE,
                                local_hash: 503,
                            },
                            instantiation: 0,
                        },
                        link_name: s_ext,
                    },
                    args: vec![p_extern],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(ext_bytes)),
                },
                O,
            );
            // 6. Safe internal host callback0 does NOT disqualify s_good_cb
            b.effect(
                e,
                OpKind::Host {
                    payload: HostPayload::Marker {
                        section: s_cb0,
                        def: marker_def,
                        helpers: Vec::new(),
                    },
                    args: vec![p_cb],
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };

        // Function 2 (exported): takes s_bad_exported_sig in its exported JS signature.
        let sig_exp = Signature {
            arguments: vec![s_bad_exported_sig],
            result: unit_ty,
            abi: AbiSignature::default(),
        };
        let fn_exp = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: APP_CRATE,
                        local_hash: 510,
                    },
                    instantiation: 0,
                },
                sig_exp.clone(),
            );
            let _ = b.param(s_bad_exported_sig, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };

        let item_main = mk_item("main", 500, Linkage::internal(), sig_main);
        let item_exp = mk_item(
            "exported_entry",
            510,
            Linkage::exported(JsName::from("exported_entry")),
            sig_exp,
        );

        let mut acc = NativeRcAuditAcc::default();
        scan_func_for_native_rc_core(
            &item_main,
            &fn_main,
            &interns,
            &link_table,
            &std_crates,
            None,
            &mut acc,
        );
        scan_func_for_native_rc_core(
            &item_exp,
            &fn_exp,
            &interns,
            &link_table,
            &std_crates,
            None,
            &mut acc,
        );

        let disq = close_disqualified_rcs(&acc, &[&interns.types], false, false, &std_crates);
        let plan = close_native_rc_plan(
            &acc,
            &disq,
            &[&interns.types],
            false,
            false,
            &std_crates,
            false,
        );
        let (intrusive_handles, intrusive_pointees) = close_intrusive_native_rc(
            &acc,
            &[interns.as_ref()],
            &disq,
            &plan,
            false,
            false,
            &std_crates,
            false,
        );

        // Positives:
        assert!(intrusive_handles.contains(&rc_good));
        assert!(intrusive_handles.contains(&wk_good));
        assert!(intrusive_pointees.contains(&s_good));
        assert!(
            intrusive_handles.contains(&rc_good_cb),
            "mires.host.callback0 must preserve intrusive NativeRc"
        );
        assert!(
            intrusive_handles.contains(&rc_good_drop),
            "custom Drop struct without StoreThrough must remain intrusive"
        );
        assert!(
            intrusive_handles.contains(&rc_bad_opaquetojs),
            "repr-opaque mires.host.opaquetojs must preserve intrusive NativeRc"
        );

        // Negatives (all MUST fail closed!):
        for (label, h) in [
            ("Rc<T> -> Rc<dyn Trait>", rc_bad_dyn),
            ("Weak<T> sibling of Rc<dyn Trait>", wk_bad_dyn),
            ("Rc<dyn Trait>", rc_dyn),
            ("NativeRcGetMutUnchecked", rc_bad_getmut),
            ("Weak<T> sibling of get_mut", wk_bad_getmut),
            ("Rc::as_ptr + StoreThrough", rc_bad_raw_mut),
            ("custom Drop + StoreThrough", rc_bad_drop_mut),
            ("exported fn signature", rc_bad_exported_sig),
            ("mires.host.rawtojs", rc_bad_rawtojs),
            ("HostPayload::Extern", rc_bad_extern),
            ("export_schemas struct", rc_bad_schema),
            ("$rc colliding field", rc_bad_rc_field),
            ("PodFlat byte struct", rc_bad_pod_flat),
        ] {
            assert!(
                !intrusive_handles.contains(&h),
                "SOUNDNESS: {label} MUST NOT enter intrusive_native_rc_types"
            );
        }

        // Saturated / raw_byte_derefs fail closed globally.
        let (sat_h, sat_p) = close_intrusive_native_rc(
            &acc,
            &[interns.as_ref()],
            &disq,
            &plan,
            false,
            false,
            &std_crates,
            true,
        );
        assert!(sat_h.is_empty() && sat_p.is_empty());

        // `HeapPlan::is_intrusive_native_rc` fails closed when `split_i64_fields` targets `T`.
        let mut hp = HeapPlan::test_unregistered()
            .with_intrusive_native_rc(intrusive_handles, intrusive_pointees);
        assert!(hp.is_intrusive_native_rc(&interns.types, rc_good));
        assert!(hp.is_intrusive_native_rc(&interns.types, wk_good));
        hp.set_split_i64_fields(BTreeSet::from([(s_good, 0)]));
        assert!(
            !hp.is_intrusive_native_rc(&interns.types, rc_good),
            "SOUNDNESS: split_i64_fields on T must disable intrusive NativeRc"
        );
        assert!(!hp.is_intrusive_native_rc_pointee(&interns.types, s_good));
    }

    #[test]
    fn close_disqualified_rcs_couples_families_across_raw_ptr_casts_into_from_raw() {
        let rc_u8 = TypeId(100);
        let inner_u8 = TypeId(101);
        let pt_u8 = TypeId(102);

        let rc_cstr = TypeId(200);
        let inner_cstr = TypeId(201);
        let pt_cstr = TypeId(202);

        let rc_i32 = TypeId(300);
        let inner_i32 = TypeId(301);
        let pt_i32 = TypeId(302);

        let pt_void = TypeId(400);

        let entries = [
            RcFamilyEntry {
                handle_ty: rc_u8,
                pointee_ty: pt_u8,
                peeled_pointee_ty: pt_u8,
                inner_ty: Some(inner_u8),
                elig_non_fat: true,
                elig_fat: true,
                is_dyn_pointee: false,
                intrusive_payload_elig: false,
                pointee_has_own_drop: false,
            },
            RcFamilyEntry {
                handle_ty: rc_cstr,
                pointee_ty: pt_cstr,
                peeled_pointee_ty: pt_cstr,
                inner_ty: Some(inner_cstr),
                elig_non_fat: true,
                elig_fat: true,
                is_dyn_pointee: false,
                intrusive_payload_elig: false,
                pointee_has_own_drop: false,
            },
            RcFamilyEntry {
                handle_ty: rc_i32,
                pointee_ty: pt_i32,
                peeled_pointee_ty: pt_i32,
                inner_ty: Some(inner_i32),
                elig_non_fat: true,
                elig_fat: true,
                is_dyn_pointee: false,
                intrusive_payload_elig: false,
                pointee_has_own_drop: false,
            },
        ];

        // Direction 1: Rc<[u8]> disqualified, `*const [u8] -> *const () -> *const CStr`, and
        // `Rc<CStr>::from_raw` is reachable -> Rc<CStr> MUST also be disqualified, while an
        // unrelated Rc<i32> without a cast path into `from_raw` stays NativeRc.
        let mut acc = NativeRcAuditAcc::default();
        acc.disqualified_handles.insert(rc_u8);
        acc.raw_map_handles.insert(rc_cstr);
        acc.raw_ptr_cast_edges.insert((pt_u8, pt_void));
        acc.raw_ptr_cast_edges.insert((pt_void, pt_cstr));
        let closed = close_disqualified_rcs_from_entries(&acc, entries, false);
        assert!(closed.contains(&rc_u8));
        assert!(
            closed.contains(&rc_cstr),
            "SOUNDNESS: Rc<CStr>::from_raw reachable from disqualified Rc<[u8]> via raw ptr cast must also be disqualified"
        );
        assert!(
            !closed.contains(&rc_i32),
            "unrelated Rc<i32> without cast path into from_raw must remain NativeRc"
        );

        // Direction 2: Rc<CStr> disqualified, `*const [u8] -> *const CStr`, `Rc<CStr>::from_raw`
        // reachable -> Rc<[u8]> MUST also be disqualified so `into_raw` emits raw RcInner.
        let mut acc_rev = NativeRcAuditAcc::default();
        acc_rev.disqualified_handles.insert(rc_cstr);
        acc_rev.raw_map_handles.insert(rc_cstr);
        acc_rev.raw_ptr_cast_edges.insert((pt_u8, pt_cstr));
        let closed_rev = close_disqualified_rcs_from_entries(&acc_rev, entries, false);
        assert!(closed_rev.contains(&rc_cstr));
        assert!(
            closed_rev.contains(&rc_u8),
            "SOUNDNESS: Rc<[u8]> feeding disqualified Rc<CStr>::from_raw must also be disqualified"
        );
        assert!(!closed_rev.contains(&rc_i32));
    }
}
