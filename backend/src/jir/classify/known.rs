//! Canonical nominal ADT identity (`KnownType`) and JS↔Rust boundary classification.

use rustc_hir::def_id::DefId;
use rustc_middle::ty::{self, Ty, TyCtxt};
use rustc_span::Symbol;

use mires_object::jir::types::{BoundaryKind, RepresentationCandidate};

use crate::cgu::BoundaryCache;

/// Canonical nominal ADT identity recognized across MIR inline suppression, representation-
/// candidate planning, structural-eq/hash analysis, and JS↔Rust boundary classification.
///
/// Single source of truth for lang-item, diagnostic-item, and crate/module/item path matching.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum KnownType {
    Box,
    String,
    Vec,
    Option,
    Result,
    StdHashMap,
    StdHashSet,
    StdRandomState,
    BTreeMap,
    BTreeSet,
    Rc,
    Arc,
    Weak,
    RefCell,
    RefCellRef,
    RefCellRefMut,
    Mutex,
    MutexGuard,
    RwLock,
    RwLockReadGuard,
    RwLockWriteGuard,
    MiresJs(BoundaryKind),
}

/// Pure crate/module/item path classifier for standard hash collection ADTs.
///
/// Only queries crate/item/parent metadata (never `lang_items` or `def_path_str`), so it is
/// safe and cheap inside `codegen_fn_attrs` query providers.
pub(crate) fn classify_known_path(tcx: TyCtxt<'_>, did: DefId) -> Option<KnownType> {
    let crate_sym = tcx.crate_name(did.krate);
    let item_sym = tcx.item_name(did);
    classify_known_path_parts(tcx, did, crate_sym.as_str(), item_sym.as_str())
}

fn classify_known_path_parts(
    tcx: TyCtxt<'_>,
    did: DefId,
    crate_name: &str,
    item_name: &str,
) -> Option<KnownType> {
    if !matches!(crate_name, "core" | "alloc" | "mires_std" | "std") {
        return None;
    }
    let parent = tcx.opt_parent(did);
    let mod_sym = parent.and_then(|p| tcx.opt_item_name(p));
    let mod_name = mod_sym.as_ref().map(Symbol::as_str);

    match (crate_name, mod_name, item_name) {
        ("mires_std" | "std", Some("hash_map" | "map"), "HashMap") => Some(KnownType::StdHashMap),
        ("mires_std" | "std", Some("hash_set" | "set"), "HashSet") => Some(KnownType::StdHashSet),
        ("mires_std" | "std", Some("hash_map" | "random"), "RandomState") => {
            Some(KnownType::StdRandomState)
        }
        ("alloc", Some("map"), "BTreeMap")
            if parent
                .and_then(|p| tcx.opt_parent(p))
                .and_then(|gp| tcx.opt_item_name(gp))
                .is_some_and(|s| s.as_str() == "btree") =>
        {
            Some(KnownType::BTreeMap)
        }
        ("alloc", Some("rc"), "Rc") => Some(KnownType::Rc),
        ("alloc", Some("arc" | "sync"), "Arc") => Some(KnownType::Arc),
        ("alloc", Some("rc" | "arc" | "sync"), "Weak") => Some(KnownType::Weak),
        ("core", Some("cell"), "RefCell") => Some(KnownType::RefCell),
        ("core", Some("cell"), "Ref") => Some(KnownType::RefCellRef),
        ("core", Some("cell"), "RefMut") => Some(KnownType::RefCellRefMut),
        ("mires_std" | "std", Some("mutex" | "sync"), "Mutex") => Some(KnownType::Mutex),
        ("mires_std" | "std", Some("mutex" | "sync"), "MutexGuard") => Some(KnownType::MutexGuard),
        ("mires_std" | "std", Some("rwlock" | "sync"), "RwLock") => Some(KnownType::RwLock),
        ("mires_std" | "std", Some("rwlock" | "sync"), "RwLockReadGuard") => {
            Some(KnownType::RwLockReadGuard)
        }
        ("mires_std" | "std", Some("rwlock" | "sync"), "RwLockWriteGuard") => {
            Some(KnownType::RwLockWriteGuard)
        }
        _ => None,
    }
}

fn classify_mires_item(item_name: &str) -> Option<BoundaryKind> {
    Some(match item_name {
        "JsValue" | "HostHandle" => BoundaryKind::HostAny,
        "JsUint8Array" => BoundaryKind::JsUint8Array,
        "JsString" => BoundaryKind::JsString,
        "JsArray" => BoundaryKind::JsArray,
        "JsObject" => BoundaryKind::JsObject,
        "HostBox" => BoundaryKind::HostBox,
        "DisposableCallback" => BoundaryKind::DisposableCallback,
        "Promise" => BoundaryKind::Promise,
        "TypedPromise" => BoundaryKind::TypedPromise,
        "JsFn" => BoundaryKind::JsFn,
        "JsCallback" => BoundaryKind::JsCallback,
        "JsMapEntries" => BoundaryKind::JsMapEntries,
        "JsBTreeMapEntries" => BoundaryKind::JsBTreeMapEntries,
        "JsSetEntries" => BoundaryKind::JsSetEntries,
        "JsBTreeSetEntries" => BoundaryKind::JsBTreeSetEntries,
        "HashMap" => BoundaryKind::HostHashMap,
        "HashSet" => BoundaryKind::HostHashSet,
        _ => return None,
    })
}

fn classify_std_path_fallback(
    tcx: TyCtxt<'_>,
    did: DefId,
    crate_name: &str,
    item_name: &str,
) -> Option<KnownType> {
    match (crate_name, item_name) {
        ("std" | "mires_std", "HashMap") => return Some(KnownType::StdHashMap),
        ("std" | "mires_std", "HashSet") => return Some(KnownType::StdHashSet),
        ("alloc" | "std" | "mires_std", "BTreeMap") => return Some(KnownType::BTreeMap),
        ("alloc" | "std" | "mires_std", "BTreeSet") => return Some(KnownType::BTreeSet),
        (_, "String" | "Vec" | "Option" | "Result" | "Box") => {}
        _ => return None,
    }
    match tcx.def_path_str(did).as_str() {
        "alloc::string::String" | "std::string::String" => Some(KnownType::String),
        "alloc::vec::Vec" | "std::vec::Vec" => Some(KnownType::Vec),
        "core::option::Option" | "std::option::Option" => Some(KnownType::Option),
        "core::result::Result" | "std::result::Result" => Some(KnownType::Result),
        "alloc::boxed::Box" | "std::boxed::Box" => Some(KnownType::Box),
        _ => None,
    }
}

/// Classifies nominal ADT definition `did` into its canonical [`KnownType`].
pub(super) fn classify_known_type(tcx: TyCtxt<'_>, did: DefId) -> Option<KnownType> {
    let crate_sym = tcx.crate_name(did.krate);
    let crate_name = crate_sym.as_str();
    let item_sym = tcx.item_name(did);
    let item_name = item_sym.as_str();

    // 1. Canonical `mires` host handle and boundary adapter types.
    if crate_name == "mires" {
        if let Some(kind) = classify_mires_item(item_name) {
            return Some(KnownType::MiresJs(kind));
        }
    }

    // 2. Crate/module/item matches for `mires_std`/`std` hash collections.
    if let Some(known) = classify_known_path_parts(tcx, did, crate_name, item_name) {
        return Some(known);
    }

    // 3. Canonical Rust lang items and diagnostic items.
    let lang = tcx.lang_items();
    if lang.owned_box() == Some(did) {
        return Some(KnownType::Box);
    }
    if lang.string() == Some(did) {
        return Some(KnownType::String);
    }
    if lang.option_type() == Some(did) {
        return Some(KnownType::Option);
    }
    if let Some(diag) = tcx.get_diagnostic_name(did) {
        match diag.as_str() {
            "String" => return Some(KnownType::String),
            "Vec" => return Some(KnownType::Vec),
            "Option" => return Some(KnownType::Option),
            "Result" => return Some(KnownType::Result),
            "HashMap" => return Some(KnownType::StdHashMap),
            "BTreeMap" => return Some(KnownType::BTreeMap),
            "HashSet" => return Some(KnownType::StdHashSet),
            "BTreeSet" => return Some(KnownType::BTreeSet),
            "Rc" => return Some(KnownType::Rc),
            "Arc" => return Some(KnownType::Arc),
            "RcWeak" | "ArcWeak" => return Some(KnownType::Weak),
            "RefCell" => return Some(KnownType::RefCell),
            "RefCellRef" => return Some(KnownType::RefCellRef),
            "RefCellRefMut" => return Some(KnownType::RefCellRefMut),
            _ => {}
        }
    }

    // 4. `core`/`alloc`/`std`/`mires_std` path fallbacks when diagnostic items are absent.
    if matches!(crate_name, "core" | "alloc" | "std" | "mires_std") {
        return classify_std_path_fallback(tcx, did, crate_name, item_name);
    }

    // 5. Re-exported `mires` path suffix fallback (only invoke `def_path_str` on matching leaf).
    if classify_mires_item(item_name).is_some() {
        let path = tcx.def_path_str(did);
        if let Some(kind) = classify_mires_path(&path) {
            return Some(KnownType::MiresJs(kind));
        }
    }

    None
}

pub(super) fn standard_owner(tcx: TyCtxt<'_>, ty: Ty<'_>) -> Option<RepresentationCandidate> {
    let ty::Adt(definition, _) = ty.kind() else {
        return None;
    };
    match classify_known_type(tcx, definition.did()) {
        Some(KnownType::String) => Some(RepresentationCandidate::String),
        Some(KnownType::Vec) => Some(RepresentationCandidate::Vec),
        Some(KnownType::BTreeMap) => Some(RepresentationCandidate::BTreeMap),
        Some(KnownType::Rc) => Some(RepresentationCandidate::Rc),
        Some(KnownType::Arc) => Some(RepresentationCandidate::Arc),
        Some(KnownType::RefCell) => Some(RepresentationCandidate::RefCell),
        Some(KnownType::RefCellRef) => Some(RepresentationCandidate::RefCellRef),
        Some(KnownType::RefCellRefMut) => Some(RepresentationCandidate::RefCellRefMut),
        Some(KnownType::Mutex) => Some(RepresentationCandidate::Mutex),
        Some(KnownType::MutexGuard) => Some(RepresentationCandidate::MutexGuard),
        Some(KnownType::RwLock) => Some(RepresentationCandidate::RwLock),
        Some(KnownType::RwLockReadGuard) => Some(RepresentationCandidate::RwLockReadGuard),
        Some(KnownType::RwLockWriteGuard) => Some(RepresentationCandidate::RwLockWriteGuard),
        _ => None,
    }
}

/// Canonical JS↔Rust boundary classification for nominal ADT definition `did`.
///
/// Shared by both JIR ADT-metadata encoding ([`super::adt_meta`]) and `.d.mts` synthesis
/// (`crate::dts`) so TypeScript declarations and link-time boundary marshaling operate from one
/// single source of truth.
pub(crate) fn classify_boundary(tcx: TyCtxt<'_>, did: DefId) -> BoundaryKind {
    match classify_known_type(tcx, did) {
        Some(KnownType::MiresJs(kind)) => return kind,
        Some(KnownType::Box) => return BoundaryKind::Box,
        Some(KnownType::String) => return BoundaryKind::String,
        Some(KnownType::Vec) => return BoundaryKind::Vec,
        Some(KnownType::Option) => return BoundaryKind::Option,
        Some(KnownType::Result) => return BoundaryKind::Result,
        Some(KnownType::StdHashMap) => return BoundaryKind::StdHashMap,
        Some(KnownType::BTreeMap) => return BoundaryKind::BTreeMap,
        Some(KnownType::StdHashSet) => return BoundaryKind::StdHashSet,
        Some(KnownType::BTreeSet) => return BoundaryKind::BTreeSet,
        Some(
            KnownType::StdRandomState
            | KnownType::Rc
            | KnownType::Arc
            | KnownType::Weak
            | KnownType::RefCell
            | KnownType::RefCellRef
            | KnownType::RefCellRefMut
            | KnownType::Mutex
            | KnownType::MutexGuard
            | KnownType::RwLock
            | KnownType::RwLockReadGuard
            | KnownType::RwLockWriteGuard,
        )
        | None => {}
    }

    // User/framework `#[js_opaque]` / `#[js_opaque(ts = "...")]` handles: check inherent impls
    // once and only invoke `const_eval_poly` when an associated const named `__MIRES_TS_TYPE`
    // actually exists on `did`.
    if crate::naming::find_inherent_const(tcx, did, mires_marker_abi::export::OPAQUE_TS_CONST_NAME)
        .is_some_and(|item_id| crate::naming::eval_str_const_item(tcx, item_id).is_some())
    {
        return BoundaryKind::Opaque;
    }

    BoundaryKind::None
}

/// Returns a short diagnostic reason when `ty` is an unsupported std/core/alloc interior-mutability,
/// shared-ownership, synchronization, or raw-pointer type that must fail closed at a `#[js_export]`
/// value boundary instead of having its private fields walked into plain JS objects.
pub(crate) fn unsupported_export_boundary_reason<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
) -> Option<&'static str> {
    match ty.kind() {
        ty::RawPtr(..) => Some("raw pointer"),
        ty::Adt(def, _) => {
            if def.is_union() {
                return Some("union");
            }
            let did = def.did();
            if let Some(known) = classify_known_type(tcx, did) {
                return match known {
                    KnownType::Rc => Some("Rc"),
                    KnownType::Arc => Some("Arc"),
                    KnownType::Weak => Some("Weak"),
                    KnownType::RefCell => Some("RefCell"),
                    KnownType::RefCellRef => Some("Ref"),
                    KnownType::RefCellRefMut => Some("RefMut"),
                    KnownType::Mutex => Some("Mutex"),
                    KnownType::MutexGuard => Some("MutexGuard"),
                    KnownType::RwLock => Some("RwLock"),
                    KnownType::RwLockReadGuard => Some("RwLockReadGuard"),
                    KnownType::RwLockWriteGuard => Some("RwLockWriteGuard"),
                    _ => None,
                };
            }
            if tcx.lang_items().unsafe_cell_type() == Some(did) {
                return Some("UnsafeCell");
            }
            let crate_sym = tcx.crate_name(did.krate);
            if matches!(crate_sym.as_str(), "core" | "alloc" | "std" | "mires_std") {
                let item_sym = tcx.item_name(did);
                match item_sym.as_str() {
                    "Cell" => return Some("Cell"),
                    "UnsafeCell" => return Some("UnsafeCell"),
                    "SyncUnsafeCell" => return Some("SyncUnsafeCell"),
                    "NonNull" => return Some("NonNull"),
                    "Unique" => return Some("Unique"),
                    "Weak" => return Some("Weak"),
                    "OnceCell" | "LazyCell" | "OnceLock" | "LazyLock" => {
                        return Some("interior-mutability cell");
                    }
                    _ => {}
                }
            }
            None
        }
        _ => None,
    }
}

/// Cached variant of [`classify_boundary`] that runs inherent-impl / `__MIRES_TS_TYPE` evaluation
/// at most once per `DefId` (per CGU, or per crate when incremental dep-graph tracking is off).
pub(crate) fn classify_boundary_cached(
    tcx: TyCtxt<'_>,
    did: DefId,
    cache: &mut BoundaryCache<'_>,
) -> BoundaryKind {
    cache.get_or_compute(did, || classify_boundary(tcx, did))
}

fn classify_mires_path(path: &str) -> Option<BoundaryKind> {
    const TABLE: &[(&str, BoundaryKind)] = &[
        ("mires::host::JsValue", BoundaryKind::HostAny),
        ("mires::HostHandle", BoundaryKind::HostAny),
        (
            "mires::typed_array::JsUint8Array",
            BoundaryKind::JsUint8Array,
        ),
        ("mires::host_value::JsString", BoundaryKind::JsString),
        ("mires::host_value::JsArray", BoundaryKind::JsArray),
        ("mires::codec::JsObject", BoundaryKind::JsObject),
        ("mires::JsObject", BoundaryKind::JsObject),
        ("mires::host_box::HostBox", BoundaryKind::HostBox),
        ("mires::HostBox", BoundaryKind::HostBox),
        (
            "mires::host::DisposableCallback",
            BoundaryKind::DisposableCallback,
        ),
        (
            "mires::DisposableCallback",
            BoundaryKind::DisposableCallback,
        ),
        ("mires::promise::Promise", BoundaryKind::Promise),
        ("mires::promise::TypedPromise", BoundaryKind::TypedPromise),
        ("mires::host::JsFn", BoundaryKind::JsFn),
        ("mires::callback::JsCallback", BoundaryKind::JsCallback),
        ("mires::JsCallback", BoundaryKind::JsCallback),
        (
            "mires::map_entries::JsMapEntries",
            BoundaryKind::JsMapEntries,
        ),
        (
            "mires::map_entries::JsBTreeMapEntries",
            BoundaryKind::JsBTreeMapEntries,
        ),
        (
            "mires::map_entries::JsSetEntries",
            BoundaryKind::JsSetEntries,
        ),
        (
            "mires::map_entries::JsBTreeSetEntries",
            BoundaryKind::JsBTreeSetEntries,
        ),
        (
            "mires::collections::map::HashMap",
            BoundaryKind::HostHashMap,
        ),
        (
            "mires::collections::set::HashSet",
            BoundaryKind::HostHashSet,
        ),
    ];
    for &(suffix, kind) in TABLE {
        if path == suffix
            || path
                .strip_suffix(suffix)
                .is_some_and(|prefix| prefix.ends_with("::"))
        {
            return Some(kind);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_wave4_mires_boundary_paths() {
        assert_eq!(
            classify_mires_path("mires::codec::JsObject"),
            Some(BoundaryKind::JsObject)
        );
        assert_eq!(
            classify_mires_path("mires::JsObject"),
            Some(BoundaryKind::JsObject)
        );
        assert_eq!(
            classify_mires_path("wrapper::mires::codec::JsObject"),
            Some(BoundaryKind::JsObject)
        );
        assert_eq!(
            classify_mires_path("mires::host_box::HostBox"),
            Some(BoundaryKind::HostBox)
        );
        assert_eq!(
            classify_mires_path("mires::HostBox"),
            Some(BoundaryKind::HostBox)
        );
        assert_eq!(
            classify_mires_path("mires::host::DisposableCallback"),
            Some(BoundaryKind::DisposableCallback)
        );
        assert_eq!(
            classify_mires_path("mires::DisposableCallback"),
            Some(BoundaryKind::DisposableCallback)
        );
        assert_eq!(
            classify_mires_path("wrapper::mires::host::DisposableCallback"),
            Some(BoundaryKind::DisposableCallback)
        );

        // Unrelated user types with matching item names must not misclassify.
        assert_eq!(classify_mires_path("user_crate::JsObject"), None);
        assert_eq!(classify_mires_path("user_crate::HostBox"), None);
        assert_eq!(classify_mires_path("user_crate::DisposableCallback"), None);
        assert_eq!(classify_mires_path("not_mires::codec::JsObject"), None);
    }
}
