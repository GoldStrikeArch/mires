//! Nominal ADT metadata ([`StructMeta`], [`EnumMeta`]), structural-eq/hash detection,
//! host-boundary handle detection, allocator identity, well-known ADT detection, and iterator
//! identity classification.

use rustc_attr_ir::LangItem;
use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId;
use rustc_hir::Mutability;
use rustc_middle::ty::{self, Ty, TyCtxt, TypeVisitableExt};
use rustc_span::{sym, Symbol};

use mires_object::jir::types::{
    BoundaryKind, EnumBoundaryKind, EnumMeta, HeapAllocator, IteratorIdentity, NominalAbi,
    PinnedBoundary, StructBoundaryKind, StructCandidate, StructMeta, WellKnownAdt,
};

use crate::value::typing_env;

use super::enclosing_mods_eq;
use super::known::{classify_boundary_cached, classify_known_type, KnownType};

pub(crate) fn nominal_abi(definition: ty::AdtDef<'_>) -> NominalAbi {
    if definition.repr().transparent() {
        NominalAbi::Transparent
    } else if definition.repr().c() {
        NominalAbi::C
    } else {
        NominalAbi::Rust
    }
}

pub(crate) fn pinned_boundary<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> PinnedBoundary {
    if is_host_boundary_ty(tcx, ty) {
        PinnedBoundary::Host
    } else {
        PinnedBoundary::None
    }
}

pub(crate) fn struct_meta<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    definition: ty::AdtDef<'tcx>,
    arguments: ty::GenericArgs<'tcx>,
    boundary_cache: &mut FxHashMap<DefId, BoundaryKind>,
) -> StructMeta {
    let did = definition.did();
    let candidate = classify_struct_candidate(tcx, did, arguments);
    let boundary_kind = struct_boundary_kind(
        classify_boundary_cached(tcx, did, boundary_cache),
        tcx,
        arguments,
    );
    StructMeta {
        candidate,
        iterator: iterator_identity(tcx, ty),
        boundary_kind,
        well_known: well_known_adt(tcx, did),
    }
}

pub(crate) fn enum_meta<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    definition: ty::AdtDef<'tcx>,
    boundary_cache: &mut FxHashMap<DefId, BoundaryKind>,
) -> EnumMeta {
    let boundary_kind = enum_boundary_kind(classify_boundary_cached(
        tcx,
        definition.did(),
        boundary_cache,
    ));
    EnumMeta {
        structural_eq: is_structural_eq_enum(tcx, ty, definition),
        boundary_kind,
    }
}

pub(crate) fn union_is_opaque(
    tcx: TyCtxt<'_>,
    definition: ty::AdtDef<'_>,
    boundary_cache: &mut FxHashMap<DefId, BoundaryKind>,
) -> bool {
    classify_boundary_cached(tcx, definition.did(), boundary_cache) == BoundaryKind::Opaque
}

fn heap_allocator<'tcx>(
    tcx: TyCtxt<'tcx>,
    arguments: ty::GenericArgs<'tcx>,
    arg_index: usize,
) -> HeapAllocator {
    match allocator_matches_global(tcx, arguments, arg_index) {
        Some(true) => HeapAllocator::Global,
        Some(false) => HeapAllocator::Custom,
        None => HeapAllocator::Unknown,
    }
}

fn classify_struct_candidate<'tcx>(
    tcx: TyCtxt<'tcx>,
    did: DefId,
    arguments: ty::GenericArgs<'tcx>,
) -> StructCandidate {
    match classify_known_type(tcx, did) {
        Some(KnownType::Box) => StructCandidate::Box(heap_allocator(tcx, arguments, 1)),
        Some(KnownType::String) => StructCandidate::String,
        Some(KnownType::Vec) => StructCandidate::Vec(heap_allocator(tcx, arguments, 1)),
        Some(KnownType::BTreeMap) => StructCandidate::BTreeMap(heap_allocator(tcx, arguments, 2)),
        Some(KnownType::Rc) => StructCandidate::Rc(heap_allocator(tcx, arguments, 1)),
        Some(KnownType::Arc) => StructCandidate::Arc(heap_allocator(tcx, arguments, 1)),
        Some(KnownType::RefCell) => StructCandidate::RefCell,
        Some(KnownType::RefCellRef) => StructCandidate::RefCellRef,
        Some(KnownType::RefCellRefMut) => StructCandidate::RefCellRefMut,
        Some(KnownType::Mutex) => StructCandidate::Mutex,
        Some(KnownType::MutexGuard) => StructCandidate::MutexGuard,
        Some(KnownType::RwLock) => StructCandidate::RwLock,
        Some(KnownType::RwLockReadGuard) => StructCandidate::RwLockReadGuard,
        Some(KnownType::RwLockWriteGuard) => StructCandidate::RwLockWriteGuard,
        _ => StructCandidate::None,
    }
}

fn struct_boundary_kind<'tcx>(
    kind: BoundaryKind,
    tcx: TyCtxt<'tcx>,
    arguments: ty::GenericArgs<'tcx>,
) -> StructBoundaryKind {
    match kind {
        BoundaryKind::None | BoundaryKind::Option | BoundaryKind::Result => {
            StructBoundaryKind::None
        }
        BoundaryKind::String => StructBoundaryKind::String,
        BoundaryKind::Vec => StructBoundaryKind::Vec(heap_allocator(tcx, arguments, 1)),
        BoundaryKind::Box => StructBoundaryKind::Box(heap_allocator(tcx, arguments, 1)),
        BoundaryKind::StdHashMap => StructBoundaryKind::StdHashMap,
        BoundaryKind::HostHashMap => StructBoundaryKind::HostHashMap,
        BoundaryKind::BTreeMap => StructBoundaryKind::BTreeMap(heap_allocator(tcx, arguments, 2)),
        BoundaryKind::StdHashSet => StructBoundaryKind::StdHashSet,
        BoundaryKind::HostHashSet => StructBoundaryKind::HostHashSet,
        BoundaryKind::BTreeSet => StructBoundaryKind::BTreeSet,
        BoundaryKind::JsMapEntries => StructBoundaryKind::JsMapEntries,
        BoundaryKind::JsBTreeMapEntries => StructBoundaryKind::JsBTreeMapEntries,
        BoundaryKind::JsSetEntries => StructBoundaryKind::JsSetEntries,
        BoundaryKind::JsBTreeSetEntries => StructBoundaryKind::JsBTreeSetEntries,
        BoundaryKind::HostAny => StructBoundaryKind::HostAny,
        BoundaryKind::JsString => StructBoundaryKind::JsString,
        BoundaryKind::JsArray => StructBoundaryKind::JsArray,
        BoundaryKind::JsUint8Array => StructBoundaryKind::JsUint8Array,
        BoundaryKind::JsFn => StructBoundaryKind::JsFn,
        BoundaryKind::Promise => StructBoundaryKind::Promise,
        BoundaryKind::TypedPromise => StructBoundaryKind::TypedPromise,
        BoundaryKind::Opaque => StructBoundaryKind::Opaque,
        BoundaryKind::JsObject => StructBoundaryKind::JsObject,
        BoundaryKind::HostBox => StructBoundaryKind::HostBox,
        BoundaryKind::DisposableCallback => StructBoundaryKind::DisposableCallback,
        BoundaryKind::JsCallback => StructBoundaryKind::JsCallback,
    }
}

fn enum_boundary_kind(kind: BoundaryKind) -> EnumBoundaryKind {
    match kind {
        BoundaryKind::Option => EnumBoundaryKind::Option,
        BoundaryKind::Result => EnumBoundaryKind::Result,
        BoundaryKind::Opaque => EnumBoundaryKind::Opaque,
        _ => EnumBoundaryKind::None,
    }
}

fn well_known_adt(tcx: TyCtxt<'_>, did: DefId) -> Option<WellKnownAdt> {
    if tcx.lang_items().get(LangItem::PanicInfo) == Some(did) {
        return Some(WellKnownAdt::PanicInfo);
    }
    let krate = tcx.crate_name(did.krate);
    let item_sym = tcx.item_name(did);
    let is_direct_mod_item = || {
        tcx.opt_parent(did)
            .is_some_and(|parent| matches!(tcx.def_kind(parent), DefKind::Mod))
    };
    match (krate.as_str(), item_sym.as_str()) {
        ("core", "PanicInfo") => (is_direct_mod_item()
            && (enclosing_mods_eq(tcx, did, &["panic", "panic_info"])
                || enclosing_mods_eq(tcx, did, &["panic"])))
        .then_some(WellKnownAdt::PanicInfo),
        ("core", "TwoWaySearcher") => (is_direct_mod_item()
            && enclosing_mods_eq(tcx, did, &["str", "pattern"]))
        .then_some(WellKnownAdt::TwoWaySearcher),
        ("alloc", "RawVec") => (is_direct_mod_item() && enclosing_mods_eq(tcx, did, &["raw_vec"]))
            .then_some(WellKnownAdt::RawVec),
        ("alloc", "RawVecInner" | "Cap") => (is_direct_mod_item()
            && enclosing_mods_eq(tcx, did, &["raw_vec"]))
        .then_some(WellKnownAdt::RawVecInner),
        _ => None,
    }
}

pub(super) fn impl_is_automatically_derived<'tcx>(
    tcx: TyCtxt<'tcx>,
    trait_def: DefId,
    args: &[ty::GenericArg<'tcx>],
) -> bool {
    let trait_ref = ty::TraitRef::new(tcx, trait_def, args.iter().copied());
    matches!(
        tcx.codegen_select_candidate(typing_env().as_query_input(trait_ref)),
        Ok(rustc_middle::traits::ImplSource::UserDefined(src))
            if tcx.is_automatically_derived(src.impl_def_id)
    )
}

fn has_derived_structural_eq_and_hash<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    if ty.has_non_region_param() || ty.has_infer() || ty.has_placeholders() || ty.references_error()
    {
        return false;
    }
    let Some(partial_eq_trait) = tcx.lang_items().get(LangItem::PartialEq) else {
        return false;
    };
    let Some(eq_trait) = tcx.get_diagnostic_item(sym::Eq) else {
        return false;
    };
    let Some(hash_trait) = tcx.get_diagnostic_item(sym::Hash) else {
        return false;
    };
    impl_is_automatically_derived(tcx, partial_eq_trait, &[ty.into(), ty.into()])
        && impl_is_automatically_derived(tcx, eq_trait, &[ty.into()])
        && impl_is_automatically_derived(tcx, hash_trait, &[ty.into()])
}

fn is_structural_eq_enum<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    definition: ty::AdtDef<'tcx>,
) -> bool {
    if !definition.is_enum()
        || definition.variants().len() < 2
        || definition.repr().transparent()
        || !ty.is_sized(tcx, typing_env())
    {
        return false;
    }
    if tcx
        .layout_of(typing_env().as_query_input(ty))
        .is_ok_and(|l| l.is_zst())
    {
        return false;
    }
    if !has_derived_structural_eq_and_hash(tcx, ty) {
        return false;
    }
    let mut visited = FxHashSet::default();
    visited.insert(ty);
    let ty::Adt(_, args) = ty.kind() else {
        return false;
    };
    definition.variants().iter().all(|variant| {
        variant.fields.iter().all(|field| {
            let field_ty = tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, args));
            is_pure_structural_eq_hash_ty(tcx, field_ty, &mut visited)
        })
    })
}

fn is_pure_structural_eq_hash_ty<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    visited: &mut FxHashSet<Ty<'tcx>>,
) -> bool {
    if ty.has_non_region_param() || ty.has_infer() || ty.has_placeholders() || ty.references_error()
    {
        return false;
    }
    let ty = tcx.normalize_erasing_regions(typing_env(), ty::Unnormalized::new_wip(ty));
    if !visited.insert(ty) {
        return true;
    }
    match ty.kind() {
        ty::Bool | ty::Char | ty::Int(_) | ty::Uint(_) | ty::Str | ty::Never => true,
        ty::Ref(_, pointee, Mutability::Not) => {
            is_pure_structural_eq_hash_ty(tcx, pointee, visited)
        }
        ty::Tuple(elems) => elems
            .iter()
            .all(|e| is_pure_structural_eq_hash_ty(tcx, e, visited)),
        ty::Array(elem, _) | ty::Slice(elem) => is_pure_structural_eq_hash_ty(tcx, elem, visited),
        ty::Adt(def, args) => {
            let did = def.did();
            match classify_known_type(tcx, did) {
                Some(KnownType::String) => return true,
                Some(KnownType::Box | KnownType::Option | KnownType::Vec | KnownType::BTreeSet) => {
                    return args
                        .types()
                        .next()
                        .is_some_and(|inner| is_pure_structural_eq_hash_ty(tcx, inner, visited));
                }
                Some(KnownType::Result | KnownType::BTreeMap) => {
                    let mut ts = args.types();
                    return ts
                        .next()
                        .is_some_and(|a| is_pure_structural_eq_hash_ty(tcx, a, visited))
                        && ts
                            .next()
                            .is_some_and(|b| is_pure_structural_eq_hash_ty(tcx, b, visited));
                }
                _ => {}
            }
            if def.is_union() || !has_derived_structural_eq_and_hash(tcx, ty) {
                return false;
            }
            def.variants().iter().all(|variant| {
                variant.fields.iter().all(|field| {
                    let fty = tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, args));
                    is_pure_structural_eq_hash_ty(tcx, fty, visited)
                })
            })
        }
        _ => false,
    }
}

/// Resolves an explicit custom JS discriminant property name (`#[js_export(tag = "..")]` /
/// `__MIRES_EXPORT_TAG`) for an enum type `ty`, returning `None` for non-enums or default `"TAG"`.
pub(crate) fn enum_tag_key<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<String> {
    let ty::Adt(def, _) = ty.kind() else {
        return None;
    };
    if !def.is_enum() {
        return None;
    }
    crate::naming::export_enum_tag(tcx, def.did())
}

/// Whether `ty` is a host-boundary handle type: either `mires::HostHandle` or any
/// `#[repr(transparent)]` struct from any crate whose single non-ZST field recursively resolves
/// (through transparent single-field structs) to `mires::HostHandle`.
fn is_host_boundary_ty<'tcx>(tcx: TyCtxt<'tcx>, mut ty: Ty<'tcx>) -> bool {
    let mut visited = FxHashSet::default();
    for _ in 0..32 {
        let peeled = crate::value::peel_pattern(ty);
        if !visited.insert(peeled) {
            return false;
        }
        let ty::Adt(definition, arguments) = peeled.kind() else {
            return false;
        };
        let did = definition.did();
        if tcx.crate_name(did.krate).as_str() == "mires"
            && tcx.item_name(did).as_str() == "HostHandle"
        {
            return true;
        }
        if !definition.is_struct() || !definition.repr().transparent() {
            return false;
        }
        let Some((_, inner)) = crate::value::single_non_zst_field(tcx, definition, arguments)
        else {
            return false;
        };
        ty = inner;
    }
    false
}

pub(crate) fn ty_matches_global_allocator<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    let Some(global) = tcx.lang_items().global_alloc_ty() else {
        return false;
    };
    matches!(
        ty.kind(),
        ty::Adt(definition, arguments)
            if definition.did() == global && arguments.is_empty()
    )
}

pub(crate) fn allocator_matches_global<'tcx>(
    tcx: TyCtxt<'tcx>,
    arguments: ty::GenericArgs<'tcx>,
    arg_index: usize,
) -> Option<bool> {
    let allocator = arguments.types().nth(arg_index)?;
    let _ = tcx.lang_items().global_alloc_ty()?;
    Some(ty_matches_global_allocator(tcx, allocator))
}

fn iterator_identity(tcx: TyCtxt<'_>, ty: Ty<'_>) -> IteratorIdentity {
    let ty::Adt(definition, _) = ty.kind() else {
        return IteratorIdentity::None;
    };
    if let Some(name) = tcx.get_diagnostic_name(definition.did()) {
        return match name.as_str() {
            "SliceIter" => IteratorIdentity::Slice,
            "Enumerate" => IteratorIdentity::Enumerate,
            "Take" => IteratorIdentity::Take,
            "Skip" => IteratorIdentity::Skip,
            _ => IteratorIdentity::None,
        };
    }
    // `core::slice::IterMut` has no `#[rustc_diagnostic_item]` on this toolchain,
    // so identify it unforgeably as the `IterMut` sibling inside `SliceIter`'s `core` module.
    if let Some(slice_iter) = tcx.get_diagnostic_item(Symbol::intern("SliceIter")) {
        if tcx.parent(definition.did()) == tcx.parent(slice_iter)
            && tcx.item_name(definition.did()).as_str() == "IterMut"
        {
            return IteratorIdentity::SliceMut;
        }
    }
    IteratorIdentity::None
}
