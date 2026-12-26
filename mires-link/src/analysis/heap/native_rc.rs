//! Per-type universal GC-native `Rc<T, Global>` / `Arc<T, Global>` / `Weak<T, Global>`
//! classification, hook-target extraction, drop-glue forwarding, and layout-escape audit.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::ControlFlow;
use std::sync::OnceLock;

use mires_jir_ssa::repr::{Func, OpKind, RCallee, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BodySemantic, CallSemantic, CastKind, ConstTree, Signature, StandardOperation,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumTagLayout, IntWidth, NominalAbi, PinnedBoundary,
    RepresentationCandidate, TypeId, TypeKind, TypeTable, VariantIdx,
};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::reachable_blocks;
use crate::item::{JsName, LinkItem};

use super::{item_std_op, peel_ptr_pointee, walk_place_fields, TrackedSet};

/// Parses an optional raw `MIRES_NATIVE_RC` value (`0`/`false`/`no`/`off` disables; unset or
/// truthy enables).
pub(crate) fn parse_native_rc_env(raw: Option<&str>) -> bool {
    let Some(raw) = raw else {
        return true;
    };
    crate::env::parse_env_bool(raw.trim()).unwrap_or(true)
}

/// Process-wide `MIRES_NATIVE_RC` kill-switch (enabled by default; `MIRES_NATIVE_RC=0` disables).
pub(crate) fn native_rc_env_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        #[expect(
            clippy::disallowed_methods,
            reason = "MIRES_NATIVE_RC kill-switch; EnvKnob registration in mires-config is outside this module's ownership"
        )]
        let raw = std::env::var("MIRES_NATIVE_RC").ok();
        parse_native_rc_env(raw.as_deref())
    })
}

/// Opt-in `MIRES_NATIVE_RC_DEBUG=1` diagnostic trace logging every disqualified
/// `(item, reason, ty)` and closure propagation summary to `stderr`.
pub(super) fn native_rc_debug_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        #[expect(
            clippy::disallowed_methods,
            reason = "MIRES_NATIVE_RC_DEBUG opt-in diagnostic trace; EnvKnob registration in mires-config is outside this module's ownership"
        )]
        let raw = std::env::var("MIRES_NATIVE_RC_DEBUG").ok();
        raw.as_deref()
            .and_then(|s| crate::env::parse_env_bool(s.trim()))
            .unwrap_or(false)
    })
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
pub(super) struct RcFamilyEntry {
    pub(super) handle_ty: TypeId,
    pub(super) pointee_ty: TypeId,
    pub(super) peeled_pointee_ty: TypeId,
    pub(super) inner_ty: Option<TypeId>,
    pub(super) elig_non_fat: bool,
    pub(super) elig_fat: bool,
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

/// Collects every global `Rc`/`Arc`/`Weak` family record in `table` in deterministic `TypeId` order.
pub(super) fn collect_rc_family_entries(
    table: &TypeTable,
    std_crate_ids: &BTreeSet<u64>,
) -> Vec<RcFamilyEntry> {
    let mut entries = Vec::new();
    for desc in table.iter() {
        let Some((pointee_ty, inner_ty)) =
            global_rc_or_weak_pointee_and_inner(table, desc.id, std_crate_ids)
        else {
            continue;
        };
        entries.push(RcFamilyEntry {
            handle_ty: desc.id,
            pointee_ty,
            peeled_pointee_ty: table.peeled(pointee_ty),
            inner_ty,
            elig_non_fat: pointee_is_native_rc_eligible(table, pointee_ty, false, false),
            elig_fat: pointee_is_native_rc_eligible(table, pointee_ty, true, false),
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
pub(super) fn build_drop_glue_map(table: &BTreeMap<JsName, LinkItem>) -> BTreeMap<TypeId, JsName> {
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

/// Accumulated per-function `NativeRc` layout-escape disqualifications, coercion equivalence
/// edges, and container-mode conversion dependencies collected during heap analysis.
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
}

impl NativeRcAuditAcc {
    pub(super) fn is_empty(&self) -> bool {
        self.disqualified_handles.is_empty()
            && self.disqualified_inners.is_empty()
            && self.equiv_edges.is_empty()
            && self.from_vec_deps.is_empty()
            && self.from_string_deps.is_empty()
    }

    pub(super) fn merge(&mut self, other: Self) {
        self.disqualified_handles.merge(other.disqualified_handles);
        self.disqualified_inners.extend(other.disqualified_inners);
        self.equiv_edges.extend(other.equiv_edges);
        self.from_vec_deps.extend(other.from_vec_deps);
        self.from_string_deps.extend(other.from_string_deps);
    }

    pub(super) fn mark_all(&mut self) {
        self.disqualified_handles.mark_all();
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

fn scan_cast_for_native_rc(
    ctx: DisqCtx<'_>,
    func: &Func,
    result: Option<ValueId>,
    kind: &CastKind,
    from: TypeId,
    to: TypeId,
    acc: &mut NativeRcAuditAcc,
) {
    let DisqCtx {
        table,
        std_crate_ids,
        item_name,
        interns,
    } = ctx;
    match kind {
        CastKind::PointerCoercion | CastKind::DynUpcast { .. } => {
            let from_rc = global_rc_or_weak_pointee_and_inner(table, from, std_crate_ids).is_some();
            let to_rc = global_rc_or_weak_pointee_and_inner(table, to, std_crate_ids).is_some();
            if from_rc && to_rc {
                acc.equiv_edges.insert((from, to));
            } else if from_rc {
                log_native_rc_disq(item_name, "coerce_from_rc_only", from, table, interns);
                acc.disqualified_handles.insert(from);
            } else if to_rc {
                log_native_rc_disq(item_name, "coerce_to_rc_only", to, table, interns);
                acc.disqualified_handles.insert(to);
            }
        }
        CastKind::PtrToPtr => {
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
        CastKind::Transmute => check_transmute_pair(ctx, Some(func), result, from, to, acc),
        CastKind::PointerExposeProvenance
        | CastKind::PointerWithExposedProvenance
        | CastKind::FnPtrToPtr => {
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

fn scan_call_for_native_rc(
    ctx: DisqCtx<'_>,
    func: &Func,
    link_table: &BTreeMap<JsName, LinkItem>,
    container_modes: Option<(bool, bool, &BTreeSet<TypeId>)>,
    op: &mires_jir_ssa::repr::Op,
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
    }
    if let RCallee::Foreign { symbol, .. } = callee {
        let is_internal_fn = interns
            .and_then(|i| i.str(*symbol))
            .is_some_and(|s| link_table.get(s).is_some_and(|it| it.kind == ItemKind::Fn));
        if !is_internal_fn {
            for &arg in args {
                if let Some(aty) = func.ty(arg) {
                    disqualify_mentioned_rc_types_inner(ctx, aty, true, "foreign_arg", acc);
                }
            }
            if let Some(rty) = op.result.and_then(|r| func.ty(r)) {
                disqualify_mentioned_rc_types_inner(ctx, rty, true, "foreign_ret", acc);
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
        }
        disqualify_mentioned_rc_types_inner(ctx, func.sig.result, true, "exported_ret", acc);
    }

    for b_id in reachable_blocks(func, table) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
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
                        }
                    }
                }
                OpKind::Cast { kind, from, to, .. } => {
                    scan_cast_for_native_rc(ctx, func, op.result, kind, *from, *to, acc);
                }
                OpKind::Intrinsic {
                    name,
                    types: itypes,
                    ..
                } => {
                    let iname = interns.str(*name).unwrap_or("");
                    if matches!(iname, "transmute" | "transmute_unchecked") && itypes.len() >= 2 {
                        check_transmute_pair(ctx, Some(func), op.result, itypes[0], itypes[1], acc);
                    } else if matches!(
                        iname,
                        "write_bytes"
                            | "volatile_set_memory"
                            | "zeroed"
                            | "compare_bytes"
                            | "raw_eq"
                    ) {
                        for &ity in itypes {
                            disqualify_mentioned_rc_types_inner(ctx, ity, false, iname, acc);
                        }
                    }
                }
                OpKind::Const(tree) => {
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
                OpKind::Call { .. } => {
                    scan_call_for_native_rc(ctx, func, link_table, container_modes, op, acc);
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
    let mut adj: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut known_inners: BTreeSet<TypeId> = acc.disqualified_inners.clone();
    let mut seed_ineligible: BTreeSet<TypeId> = BTreeSet::new();

    for entry in entries {
        if let Some(inner_ty) = entry.inner_ty {
            known_inners.insert(inner_ty);
            adj.entry(entry.handle_ty).or_default().insert(inner_ty);
            adj.entry(inner_ty).or_default().insert(entry.handle_ty);
        }
        if !entry.is_eligible(fat_str) {
            seed_ineligible.insert(entry.handle_ty);
        }
    }
    for &(a, b) in &acc.equiv_edges {
        adj.entry(a).or_default().insert(b);
        adj.entry(b).or_default().insert(a);
    }

    let mut closed: BTreeSet<TypeId> = BTreeSet::new();
    let mut queue: VecDeque<TypeId> = VecDeque::new();
    if let Some(exact) = acc.disqualified_handles.exact() {
        for &h in exact {
            if closed.insert(h) {
                queue.push_back(h);
            }
        }
    }
    for &inner in &acc.disqualified_inners {
        if closed.insert(inner) {
            queue.push_back(inner);
        }
    }
    for &ineligible in &seed_ineligible {
        if closed.insert(ineligible) {
            queue.push_back(ineligible);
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
        .filter(|ty| !known_inners.contains(ty))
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
            entries.push(RcFamilyEntry {
                handle_ty: desc.id,
                pointee_ty,
                peeled_pointee_ty: table.peeled(pointee_ty),
                inner_ty,
                elig_non_fat: eligible,
                elig_fat: eligible,
            });
        }
    }
    close_disqualified_rcs_from_entries(acc, entries, fat_str)
}
