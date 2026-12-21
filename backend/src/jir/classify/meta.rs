//! Nominal ADT metadata (`AdtMeta`), structural-eq/hash detection, host-boundary handle detection,
//! allocator identity, and iterator identity classification.

use rustc_attr_ir::LangItem;
use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_hir::def_id::DefId;
use rustc_hir::Mutability;
use rustc_middle::ty::{self, Ty, TyCtxt, TypeVisitableExt};
use rustc_span::{sym, Symbol};

use mires_object::jir::types::{
    AdtMeta, AllocatorIdentity, BoundaryKind, IteratorIdentity, NominalAbi, PinnedBoundary,
    RepresentationCandidate,
};

use crate::value::typing_env;

use super::known::{classify_boundary_cached, classify_known_type, KnownType};

pub(crate) fn adt_meta<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    definition: ty::AdtDef<'tcx>,
    arguments: ty::GenericArgs<'tcx>,
    boundary_cache: &mut FxHashMap<DefId, BoundaryKind>,
) -> AdtMeta {
    let did = definition.did();
    let candidate = classify_representation_candidate(tcx, ty, definition, arguments);
    let abi = if definition.repr().transparent() {
        NominalAbi::Transparent
    } else if definition.repr().c() {
        NominalAbi::C
    } else {
        NominalAbi::Rust
    };
    let boundary = if is_host_boundary_ty(tcx, ty) {
        PinnedBoundary::Host
    } else {
        PinnedBoundary::None
    };
    let matches_default = match candidate {
        RepresentationCandidate::Box
        | RepresentationCandidate::Vec
        | RepresentationCandidate::Rc
        | RepresentationCandidate::Arc => allocator_matches_global(tcx, arguments, 1),
        RepresentationCandidate::BTreeMap => allocator_matches_global(tcx, arguments, 2),
        _ => None,
    };
    let allocator = allocator_identity(candidate, matches_default);
    let boundary_kind = classify_boundary_cached(tcx, did, boundary_cache);
    AdtMeta {
        candidate,
        abi,
        boundary,
        allocator,
        iterator: iterator_identity(tcx, ty),
        boundary_kind,
    }
}

fn classify_representation_candidate<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    definition: ty::AdtDef<'tcx>,
    _arguments: ty::GenericArgs<'tcx>,
) -> RepresentationCandidate {
    match classify_known_type(tcx, definition.did()) {
        Some(KnownType::Box) => return RepresentationCandidate::Box,
        Some(KnownType::String) => return RepresentationCandidate::String,
        Some(KnownType::Vec) => return RepresentationCandidate::Vec,
        Some(KnownType::BTreeMap) => return RepresentationCandidate::BTreeMap,
        Some(KnownType::Rc) => return RepresentationCandidate::Rc,
        Some(KnownType::Arc) => return RepresentationCandidate::Arc,
        Some(KnownType::RefCell) => return RepresentationCandidate::RefCell,
        Some(KnownType::RefCellRef) => return RepresentationCandidate::RefCellRef,
        Some(KnownType::RefCellRefMut) => return RepresentationCandidate::RefCellRefMut,
        Some(KnownType::Mutex) => return RepresentationCandidate::Mutex,
        Some(KnownType::MutexGuard) => return RepresentationCandidate::MutexGuard,
        Some(KnownType::RwLock) => return RepresentationCandidate::RwLock,
        Some(KnownType::RwLockReadGuard) => return RepresentationCandidate::RwLockReadGuard,
        Some(KnownType::RwLockWriteGuard) => return RepresentationCandidate::RwLockWriteGuard,
        _ => {}
    }
    if definition.is_enum() && is_structural_eq_enum(tcx, ty, definition) {
        return RepresentationCandidate::StructuralEqEnum;
    }
    RepresentationCandidate::None
}

fn impl_is_automatically_derived<'tcx>(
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

pub(crate) fn allocator_matches_global<'tcx>(
    tcx: TyCtxt<'tcx>,
    arguments: ty::GenericArgs<'tcx>,
    arg_index: usize,
) -> Option<bool> {
    let allocator = arguments.types().nth(arg_index)?;
    let global = tcx.lang_items().global_alloc_ty()?;
    Some(matches!(
        allocator.kind(),
        ty::Adt(definition, arguments)
            if definition.did() == global && arguments.is_empty()
    ))
}

fn allocator_identity(
    candidate: RepresentationCandidate,
    matches_global: Option<bool>,
) -> AllocatorIdentity {
    match candidate {
        RepresentationCandidate::None
        | RepresentationCandidate::StructuralEqEnum
        | RepresentationCandidate::RefCell
        | RepresentationCandidate::RefCellRef
        | RepresentationCandidate::RefCellRefMut
        | RepresentationCandidate::Mutex
        | RepresentationCandidate::MutexGuard
        | RepresentationCandidate::RwLock
        | RepresentationCandidate::RwLockReadGuard
        | RepresentationCandidate::RwLockWriteGuard => AllocatorIdentity::NotApplicable,
        RepresentationCandidate::String => AllocatorIdentity::Global,
        RepresentationCandidate::Box
        | RepresentationCandidate::Vec
        | RepresentationCandidate::BTreeMap
        | RepresentationCandidate::Rc
        | RepresentationCandidate::Arc => match matches_global {
            Some(true) => AllocatorIdentity::Global,
            Some(false) => AllocatorIdentity::Custom,
            None => AllocatorIdentity::Unknown,
        },
    }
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
