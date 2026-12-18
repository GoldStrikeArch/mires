//! Whole-type native lowering for `Box<T, Global>` drop-glue elision and native JS `Map` / `Set`
//! lowering for `BTreeMap<K, V, Global>` (including ordered iterators and `Clone`),
//! `std::collections::HashMap<K, V, RandomState>`, `std::collections::HashSet<T, RandomState>`,
//! and `mires_js::collections::HashMap<K, V>` (replaces the Gen-1 B1 min-cut planner).
//!
//! Gen-2 universal `String` (`{ s, cap }`) and `Vec` (`{ buf, len }` / `{ buf, len, cap }`)
//! in `analysis/heap.rs` and `lower/js/call.rs` now serve all release profiles directly.
//! This module retains the whole-type standard-container optimizations:
//!
//! 1. **Native `Box<T, Global>` drop-glue elision (`Carrier::NativeBox`)**: when the program uses
//!    the default allocator and no reachable code derives raw pointers or observes allocation
//!    identity of `Box<T>`, replace `DropGlue(Box<T>)` with `drop::box_drop` (calling exact
//!    structural pointee glue if `T` needs drop and leaving deallocation to JS GC). Because
//!    `Box<T>` keeps its exact baseline `{ buf, off }` shape, direct and indirect callers agree
//!    without any private `$n1` version cloning.
//! 2. **Whole-type native JS `Map` / `Set` lowering (`Carrier::NativeMap`)**: when every reachable
//!    use of a concrete `BTreeMap<K, V, Global>` (and any `Iter`/`Keys`/`Values`/`IntoIter` it
//!    produces), `std::collections::HashMap<K, V, RandomState>`,
//!    `std::collections::HashSet<T, RandomState>`, or `mires_js::collections::HashMap<K, V>`
//!    `TypeId` only passes through supported operations plus plain moves/borrows/field containment,
//!    replace all reachable collection, iterator, and `DropGlue` bodies for that type with native
//!    JS `Map` / `Set` + sorted-snapshot iterator bodies (storing direct non-`undefined` values
//!    unboxed whenever `preserve_key`, `get_mut`, and `&V`-yielding iterators are absent and `get`
//!    reference identity is unobserved).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{
    Carrier, Func, Op, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use mires_jsast::jsast;
use mires_object::item::AllocatorProvider;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, DropGlue, GlobalReference,
    HostPayload, StandardOperation, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, FieldKey, NominalAbi, PinnedBoundary, RepresentationCandidate,
    TypeDescriptor, TypeId, TypeKind, TypeTable, TypeWalk,
};

use crate::analysis::type_escape::TypeTableKey;
use crate::item::{JsName, LinkItem};
use crate::link::compile::{ReprBlock, ReprDecision};
use crate::lower::semantic_ops::map::{
    self, HashAuxOp, HashIterFamily, MapInlineOp, MapOp, MapRewriteOpts, NativeCollectionKind,
    Tier1Layout,
};
use crate::lower::semantic_ops::{self, LowerCx, MapLowerConfig, SemanticDecline};

/// What one lane pass hands the whole-type native-container planner.
pub(crate) struct ReprCx<'a> {
    pub opts: &'a crate::opts::Opts,
    pub drop_glue: &'a crate::lower::js::host::DropGlueIndex,
    pub heap: &'a crate::analysis::heap::HeapPlan,
}

/// A committed standard-operation item's replacement body, installed by phase C.
#[derive(Clone, Debug)]
pub(crate) struct NativeBody {
    pub parameters: Vec<String>,
    pub statements: Vec<jsast::Stmt>,
}

/// Everything the whole-type planner decided. `bodies` and `touched` are empty unless applied.
#[derive(Debug, Default)]
pub(crate) struct ReprOutcome {
    pub block: ReprBlock,
    /// Every item whose printed body this plan replaces.
    pub touched: BTreeSet<JsName>,
    /// The standard-operation / drop-glue items phase C prints instead of their `Func`.
    pub bodies: BTreeMap<JsName, NativeBody>,
    /// Verified typed SSA `Func` bodies for committed native collection ops (`OpKind::NativeMap`),
    /// installed into Phase O / Phase C so `inline`, `partial_escape`, `gvn`, `licm`, and `dce`
    /// optimize directly across collection boundaries.
    pub ssa_bodies: BTreeMap<JsName, VerifiedFunc<PreAbi>>,
    /// Committed collection `TypeId`s paired with their [`NativeCollectionKind`] (single source
    /// of truth for [`Self::has_native_map`]).
    committed_collections: BTreeMap<TypeId, NativeCollectionKind>,
    /// Every collection, iterator, `Rc`/`Arc`, and `RefCell`/`Ref`/`RefMut` `TypeId` whose runtime
    /// representation was committed to a native JS carrier, so Phase B2 `abi_flat` never expands
    /// their baseline Rust struct fields.
    pub committed_native_types: BTreeSet<TypeId>,
    /// Committed `Rc`/`Arc` (`rcfree`) and `RefCell`/`Ref`/`RefMut` (`cell_form`) `TypeId`s.
    pub committed_rc_cell_types: BTreeSet<TypeId>,
    /// Committed no-op drop glues (`DropGlue(Rc/Arc)`, `RcDrop`, `DropGlue(Ref/RefMut)`, and
    /// drop-free `DropGlue(RefCell)`) seeded into `opt::prune_drops`.
    pub noop_drop_glues: BTreeSet<JsName>,
    /// Direct call-site inline lowering metadata for committed `rcfree` / `cell_form` operations.
    pub rc_cell_ops: BTreeMap<JsName, crate::plan::rc_cell::RcCellInlineOp>,
    /// Direct call-site lowering metadata for committed `StdHashMap::entry` + `OccupiedEntry` /
    /// `VacantEntry` methods, enabling Phase C zero-alloc non-escaping `entry()` scalarization.
    pub map_inline_ops: BTreeMap<JsName, MapInlineOp>,
}

impl ReprOutcome {
    /// True when at least one `BTreeMap`, `StdHashMap`, or `StdHashSet` type committed to native
    /// JS lowering, so nested struct copies in `value::clone_expr_with` and
    /// `ptr::try_inline_overwrite` guard against native map carriers.
    pub(crate) fn has_native_map(&self) -> bool {
        self.committed_collections.values().any(|kind| {
            matches!(
                kind,
                NativeCollectionKind::BTreeMap
                    | NativeCollectionKind::StdHashMap
                    | NativeCollectionKind::StdHashSet
            )
        })
    }

    /// True when at least one `Rc`/`Arc` or `RefCell` type committed to `rcfree`/`cell_form`.
    pub(crate) fn has_rc_cell(&self) -> bool {
        !self.committed_rc_cell_types.is_empty()
    }

    /// What a lane retry falls back to: accounting kept, commit disowned.
    pub fn emptied(&self) -> ReprOutcome {
        let mut block = self.block.clone();
        block.committed = 0;
        block.applied = 0;
        block.emits = true;
        block.bytes_after = block.bytes_before;
        for decision in &mut block.decisions {
            decision.rollback_to_baseline(
                "version.carrier-commit-rollback a phase-C decline emptied the plan",
            );
        }
        ReprOutcome {
            block,
            touched: BTreeSet::new(),
            bodies: BTreeMap::new(),
            ssa_bodies: BTreeMap::new(),
            committed_collections: BTreeMap::new(),
            committed_native_types: BTreeSet::new(),
            committed_rc_cell_types: BTreeSet::new(),
            noop_drop_glues: BTreeSet::new(),
            rc_cell_ops: BTreeMap::new(),
            map_inline_ops: BTreeMap::new(),
        }
    }
}

/// Canonical algebraic representation decision choice in `native_types`, replacing `"baseline"`
/// string sentinels.
enum ReprChoice {
    Baseline(String),
    Native(&'static str),
}

impl ReprChoice {
    const BASELINE_LABEL: &'static str = "baseline";

    fn alternatives(native_label: &'static str) -> Vec<String> {
        vec![Self::BASELINE_LABEL.to_owned(), native_label.to_owned()]
    }

    fn into_decision(
        self,
        subject: String,
        family: &'static str,
        alternatives: Vec<String>,
        items: BTreeSet<JsName>,
    ) -> ReprDecision {
        match self {
            Self::Baseline(reason) => {
                ReprDecision::declined(subject, family, reason, alternatives, items)
            }
            Self::Native(carrier) => {
                ReprDecision::committed(subject, family, carrier, alternatives, items)
            }
        }
    }
}

/// Lifecycle state of one candidate collection `TypeId` across discovery, legality screening, and
/// the fixpoint — replacing parallel `all_seen_maps` / `conflicting_maps` / `active_maps` /
/// `decline_reasons` / `collection_drop_glues` maps.
enum MapPlanState {
    /// Discovered in `live`, pending allocator/drop-glue legality screening.
    Candidate,
    /// Eligible and active in the fixpoint, carrying any resolved custom element `DropGlue`.
    Active { drop_glue: Option<JsName> },
    /// Disqualified up front or demoted during the fixpoint with its terminal decline reason.
    Declined(String),
}

struct MapPlanEntry {
    kind: NativeCollectionKind,
    state: MapPlanState,
}

impl MapPlanEntry {
    #[inline]
    const fn is_active(&self) -> bool {
        matches!(self.state, MapPlanState::Active { .. })
    }

    #[inline]
    fn active_drop_glue(&self) -> Option<&JsName> {
        match &self.state {
            MapPlanState::Active { drop_glue } => drop_glue.as_ref(),
            MapPlanState::Candidate | MapPlanState::Declined(_) => None,
        }
    }

    fn decline(&mut self, reason: String) {
        self.state = MapPlanState::Declined(reason);
    }
}

/// Makes the non-emitting table placeholder for a private clone (used by `plan/abi_flat.rs`).
pub(crate) fn clone_link_item(mut source: LinkItem, name: &JsName) -> LinkItem {
    source.name = name.clone();
    source.linkage = crate::item::Linkage::internal();
    source.dts = None;
    source.debug_path = format!("{} [native version]", source.debug_path);
    source
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CollectionItemOp {
    /// Collection method lowered via `map::rewrite_collection_with_config` (`BTreeMap` basic ops,
    /// `StdHashMap`, `StdHashSet`, `HostHashMap`).
    Basic(MapOp),
    /// Ordered `BTreeMap` method, `BTreeMapClone`, iterator method, or `DropGlue(IntoIter)`.
    BTreeOrdered(StandardOperation),
    /// Auxiliary `HashMap` / `HashSet` / `HostHashMap` `OccupiedEntry`, `VacantEntry`, or iterator
    /// operation lowered via `map::rewrite_hash_aux`.
    HashAux(HashAuxOp),
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum AuxTypeRole {
    BTreeIter,
    OccupiedEntry,
    VacantEntry,
    HashIter(HashIterFamily),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SupportedMapItem {
    kind: NativeCollectionKind,
    map_ty: TypeId,
    op: CollectionItemOp,
}

/// Indexed collection and auxiliary (`Entry` handle / iterator) items discovered across `live`.
struct CollectionIndex {
    /// Every supported collection method, `DropGlue(collection)`, auxiliary Entry/iterator method,
    /// and `DropGlue(IntoIter / VacantEntry)` item mapped to its owning collection `TypeId` and op.
    supported_map_items: BTreeMap<JsName, SupportedMapItem>,
    /// Single unified state table for every candidate collection `TypeId` observed across `live`.
    maps: BTreeMap<TypeId, MapPlanEntry>,
    /// Auxiliary `TypeId` (`BTreeMap` iters, `OccupiedEntry`, `VacantEntry`, hash/host iters)
    /// mapped to its unique owning collection `TypeId`. Note: `Entry<'a, K, V>` itself is NOT
    /// listed here because user code legitimately inspects its discriminant and variant payloads.
    iter_to_map: BTreeMap<TypeId, TypeId>,
    /// `DropGlue(IntoIter)` items for `BTreeMap` whose body lowers as `BTreeMapIntoIterDrop`.
    into_iter_drop_glues: BTreeSet<JsName>,
}

fn hash_iter_family_for(kind: NativeCollectionKind, op: MapOp) -> Option<HashIterFamily> {
    match (kind, op) {
        (NativeCollectionKind::HostHashMap, MapOp::Iter) => Some(HashIterFamily::HostIter),
        (NativeCollectionKind::StdHashSet, MapOp::Iter) => Some(HashIterFamily::SetIter),
        (NativeCollectionKind::StdHashSet, MapOp::IntoIter) => Some(HashIterFamily::SetIntoIter),
        (NativeCollectionKind::StdHashMap, MapOp::Iter) => Some(HashIterFamily::MapIter),
        (NativeCollectionKind::StdHashMap, MapOp::IterMut) => Some(HashIterFamily::MapIterMut),
        (NativeCollectionKind::StdHashMap, MapOp::Keys) => Some(HashIterFamily::MapKeys),
        (NativeCollectionKind::StdHashMap, MapOp::Values) => Some(HashIterFamily::MapValues),
        (NativeCollectionKind::StdHashMap, MapOp::ValuesMut) => Some(HashIterFamily::MapValuesMut),
        (NativeCollectionKind::StdHashMap, MapOp::IntoIter) => Some(HashIterFamily::MapIntoIter),
        (NativeCollectionKind::StdHashMap, MapOp::IntoKeys) => Some(HashIterFamily::MapIntoKeys),
        (NativeCollectionKind::StdHashMap, MapOp::IntoValues) => {
            Some(HashIterFamily::MapIntoValues)
        }
        _ => None,
    }
}

fn extract_entry_inner_types(
    table: &TypeTable,
    interns: &Interns,
    entry_ty: TypeId,
) -> Option<(TypeId, TypeId)> {
    let desc = table.get(table.peeled(entry_ty))?;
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
    let mut occ = None;
    let mut vac = None;
    for v in variants {
        let [field] = v.fields.as_slice() else {
            return None;
        };
        match interns.str(v.name) {
            Some("Occupied") => occ = Some(table.peeled(field.ty)),
            Some("Vacant") => vac = Some(table.peeled(field.ty)),
            _ => {}
        }
    }
    Some((occ?, vac?))
}

fn classify_hash_aux_item(
    item: &LinkItem,
    interns: &Interns,
    body: crate::item::BodyRef<'_>,
    iter_to_map: &BTreeMap<TypeId, TypeId>,
    aux_roles: &BTreeMap<TypeId, AuxTypeRole>,
    maps: &BTreeMap<TypeId, MapPlanEntry>,
) -> Option<SupportedMapItem> {
    let table = &interns.types;
    let sig = body.fn_signature()?;
    if body.semantic()? != BodySemantic::Ordinary {
        return None;
    }
    let (_, path) = semantic_ops::item_origin_info(item, interns);
    if path.is_empty() {
        return None;
    }
    let method = path.rsplit("::").next()?;
    let args = &sig.arguments;
    let raw_ty = if method == "default" && args.is_empty() && path.contains("Default>::default") {
        sig.result
    } else {
        *args.first()?
    };
    let peeled = table.peeled(raw_ty);
    let aux_ty = match table.get(peeled).map(|d| &d.kind)? {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            table.peeled(*pointee)
        }
        _ => peeled,
    };
    let &map_ty = iter_to_map.get(&aux_ty)?;
    let &role = aux_roles.get(&aux_ty)?;
    let kind = maps.get(&map_ty)?.kind;
    let TypeKind::Adt { def, .. } = &table.get(aux_ty)?.kind else {
        return None;
    };
    if def.crate_id != body.item().definition.crate_id {
        return None;
    }

    let aux_op = match role {
        AuxTypeRole::BTreeIter => return None,
        AuxTypeRole::OccupiedEntry => match (method, args.len()) {
            ("key", 1) => HashAuxOp::OccupiedKey,
            ("get", 1) => HashAuxOp::OccupiedGet,
            ("get_mut", 1) => HashAuxOp::OccupiedGetMut,
            ("into_mut", 1) => HashAuxOp::OccupiedIntoMut,
            ("insert", 2) => HashAuxOp::OccupiedInsert,
            ("remove", 1) => HashAuxOp::OccupiedRemove,
            ("remove_entry", 1) => HashAuxOp::OccupiedRemoveEntry,
            _ => return None,
        },
        AuxTypeRole::VacantEntry => match (method, args.len()) {
            ("key", 1) => HashAuxOp::VacantKey,
            ("into_key", 1) => HashAuxOp::VacantIntoKey,
            ("insert", 2) => HashAuxOp::VacantInsert,
            ("insert_entry", 2) => HashAuxOp::VacantInsertEntry,
            _ => return None,
        },
        AuxTypeRole::HashIter(family) => match (method, args.len()) {
            ("next", 1) if path.contains("Iterator>::next") => HashAuxOp::IterNext(family),
            ("size_hint", 1) if path.contains("Iterator>::size_hint") => {
                HashAuxOp::IterSizeHint(family)
            }
            ("len", 1) if path.contains("ExactSizeIterator>::len") => HashAuxOp::IterLen(family),
            ("clone", 1) if path.contains("Clone>::clone") => HashAuxOp::IterClone(family),
            ("default", 0) if path.contains("Default>::default") => HashAuxOp::IterDefault(family),
            _ => return None,
        },
    };
    Some(SupportedMapItem {
        kind,
        map_ty,
        op: CollectionItemOp::HashAux(aux_op),
    })
}

fn index_collection_items(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> CollectionIndex {
    let mut supported_map_items: BTreeMap<JsName, SupportedMapItem> = BTreeMap::new();
    let mut maps: BTreeMap<TypeId, MapPlanEntry> = BTreeMap::new();
    let mut iter_owners: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut aux_role_candidates: BTreeMap<TypeId, BTreeSet<AuxTypeRole>> = BTreeMap::new();
    let mut btree_into_iter_tys: BTreeSet<TypeId> = BTreeSet::new();

    // Pass 1: index direct collection methods and `DropGlue(collection)` items, and record
    // auxiliary iterator / `OccupiedEntry` / `VacantEntry` types produced by each collection.
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(body_ref), Some(interns)) = (item.jir.body_ref(), item.jir.interns()) else {
            continue;
        };
        if let Some(info) = classify_collection_item(item, interns, body_ref) {
            maps.entry(info.map_ty).or_insert(MapPlanEntry {
                kind: info.kind,
                state: MapPlanState::Candidate,
            });
            supported_map_items.insert(name.clone(), info);
            if info.kind == NativeCollectionKind::BTreeMap {
                if let (Some(BodySemantic::Standard(op)), Some(sig)) =
                    (body_ref.semantic(), body_ref.fn_signature())
                {
                    if op.is_btree_map_iter_producer()
                        && interns
                            .types
                            .get(info.map_ty)
                            .is_some_and(|d| d.allocator() == AllocatorIdentity::Global)
                    {
                        let iter_ty = interns.types.peeled(sig.result);
                        iter_owners.entry(iter_ty).or_default().insert(info.map_ty);
                        aux_role_candidates
                            .entry(iter_ty)
                            .or_default()
                            .insert(AuxTypeRole::BTreeIter);
                        if op == StandardOperation::BTreeMapIntoIter {
                            btree_into_iter_tys.insert(iter_ty);
                        }
                    }
                }
            } else if let Some(sig) = body_ref.fn_signature() {
                if let CollectionItemOp::Basic(op) = info.op {
                    if op == MapOp::Entry {
                        if let Some((occ_ty, vac_ty)) =
                            extract_entry_inner_types(&interns.types, interns, sig.result)
                        {
                            iter_owners.entry(occ_ty).or_default().insert(info.map_ty);
                            aux_role_candidates
                                .entry(occ_ty)
                                .or_default()
                                .insert(AuxTypeRole::OccupiedEntry);
                            iter_owners.entry(vac_ty).or_default().insert(info.map_ty);
                            aux_role_candidates
                                .entry(vac_ty)
                                .or_default()
                                .insert(AuxTypeRole::VacantEntry);
                        }
                    } else if let Some(family) = hash_iter_family_for(info.kind, op) {
                        let iter_ty = interns.types.peeled(sig.result);
                        iter_owners.entry(iter_ty).or_default().insert(info.map_ty);
                        aux_role_candidates
                            .entry(iter_ty)
                            .or_default()
                            .insert(AuxTypeRole::HashIter(family));
                    }
                }
            }
        }
    }

    let mut iter_to_map: BTreeMap<TypeId, TypeId> = BTreeMap::new();
    let mut aux_roles: BTreeMap<TypeId, AuxTypeRole> = BTreeMap::new();
    for (aux_ty, owners) in iter_owners {
        let roles = aux_role_candidates.get(&aux_ty);
        let single_role = roles
            .filter(|r| r.len() == 1)
            .and_then(|r| r.iter().next().copied());
        if owners.len() == 1 {
            if let Some(role) = single_role {
                iter_to_map.insert(aux_ty, *owners.iter().next().expect("non-empty"));
                aux_roles.insert(aux_ty, role);
                continue;
            }
        }
        for owner in owners {
            if let Some(entry) = maps.get_mut(&owner) {
                entry.decline(
                    "legality.order-or-escape collection iterator or entry shared by multiple map types"
                        .to_owned(),
                );
            }
        }
    }

    // Pass 2: attach `btree_map` iterators, `hash_map`/`hash_set`/`HostHashMap` Entry/iterator
    // methods, and their `DropGlue` items to their unique owning collection.
    let mut into_iter_drop_glues: BTreeSet<JsName> = BTreeSet::new();
    for name in live {
        if supported_map_items.contains_key(name) {
            continue;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(body_ref), Some(semantic), Some(signature), Some(interns)) = (
            item.jir.body_ref(),
            item.jir.semantic(),
            item.jir.fn_signature(),
            item.jir.interns(),
        ) else {
            continue;
        };
        match semantic {
            BodySemantic::Standard(op) if op.is_btree_map_iter_method() => {
                if let Some(iter_ty) = btree_map_iter_ty_of_semantic(&interns.types, op, signature)
                {
                    if let Some(&map_ty) = iter_to_map.get(&iter_ty) {
                        if aux_roles.get(&iter_ty) == Some(&AuxTypeRole::BTreeIter) {
                            supported_map_items.insert(
                                name.clone(),
                                SupportedMapItem {
                                    kind: NativeCollectionKind::BTreeMap,
                                    map_ty,
                                    op: CollectionItemOp::BTreeOrdered(op),
                                },
                            );
                        }
                    }
                }
            }
            BodySemantic::DropGlue { ty: dropped, .. } => {
                let aux_ty = interns.types.peeled(dropped);
                if let Some(&map_ty) = iter_to_map.get(&aux_ty) {
                    let Some(&role) = aux_roles.get(&aux_ty) else {
                        continue;
                    };
                    let Some(kind) = maps.get(&map_ty).map(|m| m.kind) else {
                        continue;
                    };
                    match role {
                        AuxTypeRole::BTreeIter if btree_into_iter_tys.contains(&aux_ty) => {
                            supported_map_items.insert(
                                name.clone(),
                                SupportedMapItem {
                                    kind: NativeCollectionKind::BTreeMap,
                                    map_ty,
                                    op: CollectionItemOp::BTreeOrdered(
                                        StandardOperation::BTreeMapIntoIterDrop,
                                    ),
                                },
                            );
                            into_iter_drop_glues.insert(name.clone());
                        }
                        AuxTypeRole::VacantEntry => {
                            supported_map_items.insert(
                                name.clone(),
                                SupportedMapItem {
                                    kind,
                                    map_ty,
                                    op: CollectionItemOp::HashAux(HashAuxOp::VacantDrop),
                                },
                            );
                        }
                        AuxTypeRole::HashIter(family)
                            if matches!(
                                family,
                                HashIterFamily::MapIntoIter
                                    | HashIterFamily::MapIntoKeys
                                    | HashIterFamily::MapIntoValues
                                    | HashIterFamily::SetIntoIter
                            ) =>
                        {
                            supported_map_items.insert(
                                name.clone(),
                                SupportedMapItem {
                                    kind,
                                    map_ty,
                                    op: CollectionItemOp::HashAux(HashAuxOp::IterDrop(family)),
                                },
                            );
                        }
                        _ => {}
                    }
                }
            }
            BodySemantic::Ordinary => {
                if let Some(info) =
                    classify_hash_aux_item(item, interns, body_ref, &iter_to_map, &aux_roles, &maps)
                {
                    supported_map_items.insert(name.clone(), info);
                }
            }
            _ => {}
        }
    }

    CollectionIndex {
        supported_map_items,
        maps,
        iter_to_map,
        into_iter_drop_glues,
    }
}

fn repr_debug() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("MIRES_REPR_DEBUG").is_some())
}

fn log_disqualify(
    site: &str,
    item_name: &str,
    before: &BTreeSet<TypeId>,
    audit: &TypeAudit,
    active_maps: &BTreeSet<TypeId>,
) {
    if repr_debug() && audit.disqualified_maps.len() > before.len() {
        for &m in &audit.disqualified_maps {
            if active_maps.contains(&m) && !before.contains(&m) {
                eprintln!(
                    "[repr-debug] disqualify map {:032x} at {site} in {item_name}",
                    m.0
                );
            }
        }
    }
}

/// Whole-type planner entry point for `Box<T, Global>` drop elision and native JS `Map` / `Set`
/// lowering (`BTreeMap` with ordered iterators, `StdHashMap`, `StdHashSet`, `HostHashMap`).
pub(crate) fn plan_and_commit<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
) -> ReprOutcome {
    let allocator_provider = table
        .values()
        .fold(AllocatorProvider::Unknown, |acc, item| {
            acc.merge(item.allocator_provider)
        });
    let default_allocator = allocator_provider == AllocatorProvider::Default;

    let mut outcome = ReprOutcome::default();
    outcome.block.emits = cx.opts.is_optimized();
    outcome.block.families = 4;

    // 1. Index every reachable supported collection method, `BTreeMap` iterator, and `DropGlue`.
    let mut index = index_collection_items(table, live);

    // 1b. Resolve required element drop glues (for `StdHashMap` and `HostHashMap`) and
    //     default-allocator / iterator-conflict constraints before the fixpoint.
    for (&map_ty, entry) in &mut index.maps {
        if !default_allocator && entry.kind != NativeCollectionKind::HostHashMap {
            entry.decline("legality.custom-allocator non-default global allocator".to_owned());
            continue;
        }
        if matches!(entry.state, MapPlanState::Declined(_)) {
            continue;
        }
        let sample_interns = index
            .supported_map_items
            .iter()
            .filter(|(_, info)| info.map_ty == map_ty)
            .filter_map(|(name, _)| table.get(name)?.jir.interns())
            .find(|interns| interns.types.get(map_ty).is_some());
        let Some(interns) = sample_interns else {
            entry.decline("legality.missing-jir missing JIR interns".to_owned());
            continue;
        };

        match map::required_value_drop_ty(&interns.types, interns, entry.kind, map_ty) {
            Ok(None) => {
                entry.state = MapPlanState::Active { drop_glue: None };
            }
            Ok(Some(raw_v_ty)) => {
                let peeled_v_ty = interns.types.peeled(raw_v_ty);
                let glue = cx
                    .drop_glue
                    .get(&raw_v_ty)
                    .or_else(|| cx.drop_glue.get(&peeled_v_ty))
                    .and_then(|g| live.get(g.as_str()).cloned());
                if let Some(glue_name) = glue {
                    entry.state = MapPlanState::Active {
                        drop_glue: Some(glue_name),
                    };
                } else {
                    entry.decline(decline_label(SemanticDecline::ElementDropRequired));
                }
            }
            Err(decline) => {
                entry.decline(decline_label(decline));
            }
        }
    }

    // 2. Fixpoint: compute the items reachable from program roots WITHOUT descending into the
    //    bodies of still-candidate collection / iterator items (whose internal `btree::*`,
    //    `hash_map::*`, `hashbrown::*`, `LazyLeafRange`, or `MapEntry` helpers become dead once
    //    replaced with JS `Map`/`Set` bodies), while still enqueuing any resolved element
    //    `DropGlue` helpers that replaced bodies call. If any candidate collection `TypeId` is
    //    disqualified by user code or fails legality, demote it and re-run so its unreplaced
    //    bodies' callees are also audited.
    let (final_audit, final_map_items, validated_rewrites) = loop {
        let active_maps: BTreeSet<TypeId> = index
            .maps
            .iter()
            .filter_map(|(&ty, entry)| entry.is_active().then_some(ty))
            .collect();
        let active_iter_types: BTreeMap<TypeId, TypeId> = index
            .iter_to_map
            .iter()
            .filter(|(_, map_ty)| active_maps.contains(map_ty))
            .map(|(&iter_ty, &map_ty)| (iter_ty, map_ty))
            .collect();
        let reachable = user_reachable_excluding_maps(
            table,
            funcs,
            live,
            cx,
            &index.supported_map_items,
            &index.maps,
        );
        let audit = audit_reachable_items(
            table,
            funcs,
            &reachable,
            cx.heap,
            &index.supported_map_items,
            &active_maps,
            &active_iter_types,
        );

        let mut map_items: BTreeMap<TypeId, Vec<JsName>> = BTreeMap::new();
        for name in &reachable {
            if let Some(info) = index.supported_map_items.get(name) {
                map_items.entry(info.map_ty).or_default().push(name.clone());
            }
        }

        let mut demoted = false;
        let mut next_rewrites: BTreeMap<TypeId, ValidatedMapRewrites> = BTreeMap::new();
        for map_ty in active_maps {
            let entry = index.maps.get_mut(&map_ty).expect("active map exists");
            if audit.disqualified_maps.contains(&map_ty) {
                entry.decline(
                    "legality.order-or-escape collection observed by unsupported operation or escape"
                        .to_owned(),
                );
                demoted = true;
                continue;
            }
            let Some(items_for_map) = map_items.get(&map_ty) else {
                entry.decline("legality.unreachable-map no reachable collection ops".to_owned());
                demoted = true;
                continue;
            };
            match validate_collection_items(
                table,
                entry.kind,
                map_ty,
                items_for_map,
                &index.supported_map_items,
                &index.into_iter_drop_glues,
                &audit,
                entry.active_drop_glue(),
                cx,
            ) {
                Ok(validated) => {
                    next_rewrites.insert(map_ty, validated);
                }
                Err(reason) => {
                    entry.decline(reason);
                    demoted = true;
                }
            }
        }

        if !demoted {
            break (audit, map_items, next_rewrites);
        }
    };

    // 3. Plan `Box<T, Global>` drop-glue elision.
    plan_box_drops(
        table,
        live,
        cx,
        default_allocator,
        &final_audit,
        &mut outcome,
    );

    // 4. Commit surviving collection -> JS `Map` / `Set` plans and record decisions.
    commit_collections(
        &index.maps,
        &index.iter_to_map,
        &final_map_items,
        &index.supported_map_items,
        validated_rewrites,
        &mut outcome,
    );

    // 5. Plan and commit whole-type `rcfree` (`Rc`/`Arc`) and `cell_form` (`RefCell`).
    crate::plan::rc_cell::plan_and_commit(table, funcs, live, cx, default_allocator, &mut outcome);

    outcome.block.applied = outcome.block.committed;
    outcome
}

#[derive(Default)]
struct TypeAudit {
    /// `Box<T>` TypeIds observed through raw pointers, unsafe `Box` provenance, or host boundaries.
    disqualified_boxes: BTreeSet<TypeId>,
    /// Collection TypeIds touched by any unsupported op, raw view, cast, const, unsafe store,
    /// host boundary, export signature, or unlowered/declined item (either directly or through
    /// any of a `BTreeMap`'s `Iter`/`Keys`/`Values`/`IntoIter` iterator types).
    disqualified_maps: BTreeSet<TypeId>,
    /// Map TypeIds whose `get_mut`, `entry`, `iter_mut`, or `values_mut` operation is reachable
    /// (must keep `[v]` boxed slots for direct `V` on Tier-2 JS `Map`).
    maps_with_get_mut: BTreeSet<TypeId>,
    /// Map TypeIds whose `get` result (`Option<&V>`) may have its reference identity observed
    /// (must keep `[v]` boxed slots for direct `V` on Tier-2 JS `Map`).
    maps_with_get_identity: BTreeSet<TypeId>,
    /// `HostHashMap` TypeIds observed through inlined raw `mires.map.*` ops (`new`/`len`/`has`),
    /// which assume JS `Map` representation and therefore must stay on Tier-2 (never Tier-1).
    maps_with_inlined_raw_map: BTreeSet<TypeId>,
}

fn btree_map_op_of(op: StandardOperation) -> Option<MapOp> {
    match op {
        StandardOperation::BTreeMapNew => Some(MapOp::New),
        StandardOperation::BTreeMapLen => Some(MapOp::Len),
        StandardOperation::BTreeMapIsEmpty => Some(MapOp::IsEmpty),
        StandardOperation::BTreeMapClear => Some(MapOp::Clear),
        StandardOperation::BTreeMapContainsKey => Some(MapOp::ContainsKey),
        StandardOperation::BTreeMapGet => Some(MapOp::Get),
        StandardOperation::BTreeMapGetMut => Some(MapOp::GetMut),
        StandardOperation::BTreeMapInsert => Some(MapOp::Insert),
        StandardOperation::BTreeMapRemove => Some(MapOp::Remove),
        StandardOperation::BTreeMapDrop => Some(MapOp::Drop),
        _ => None,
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
    match desc.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            candidate_of(table, pointee)
        }
        _ => candidate_of(table, peeled),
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
struct AuditTypeMemo {
    all_maps: HashMap<TypeTableKey, HashSet<TypeId>>,
    all_boxes: HashMap<TypeTableKey, HashSet<TypeId>>,
    iter_maps_by_value: HashMap<TypeTableKey, HashSet<TypeId>>,
    iter_maps_with_adt_args: HashMap<TypeTableKey, HashSet<TypeId>>,
    contains_iter_by_value: HashMap<TypeTableKey, HashMap<TypeId, bool>>,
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
        for_each_walk_child(descriptor, walk, |child| {
            if visited.insert(child) {
                stack.push(child);
            }
        });
    }
}

impl AuditTypeMemo {
    fn collect_boxes(&mut self, table: &TypeTable, ty: TypeId, out: &mut BTreeSet<TypeId>) {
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

    fn collect_collections(&mut self, table: &TypeTable, ty: TypeId, out: &mut BTreeSet<TypeId>) {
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

    fn collect_iter_maps_by_value(
        &mut self,
        table: &TypeTable,
        ty: TypeId,
        active_iter_types: &BTreeMap<TypeId, TypeId>,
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
                let peeled = table.peeled(current);
                if let Some(&map_ty) = active_iter_types.get(&peeled) {
                    out.insert(map_ty);
                }
            },
        );
    }

    fn collect_iter_maps_with_adt_args(
        &mut self,
        table: &TypeTable,
        ty: TypeId,
        active_iter_types: &BTreeMap<TypeId, TypeId>,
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
                let peeled = table.peeled(current);
                if let Some(&map_ty) = active_iter_types.get(&peeled) {
                    out.insert(map_ty);
                }
            },
        );
    }

    fn contains_iter_map(
        &mut self,
        table: &TypeTable,
        ty: TypeId,
        active_iter_types: &BTreeMap<TypeId, TypeId>,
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
            let peeled = table.peeled(current);
            if active_iter_types.contains_key(&peeled) {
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

fn is_box_raw_provenance_item(item: &LinkItem, interns: &Interns) -> bool {
    let (crate_name, path) = semantic_ops::item_origin_info(item, interns);
    if crate_name != "alloc" && !path.starts_with("alloc::") {
        return false;
    }
    path.contains("boxed::Box")
        && (path.contains("into_raw")
            || path.contains("from_raw")
            || path.contains("into_non_null")
            || path.contains("from_non_null")
            || path.contains("leak"))
}

fn is_box_constructor_or_drop(item: &LinkItem, interns: &Interns) -> bool {
    if matches!(item.jir.semantic(), Some(BodySemantic::DropGlue { .. })) {
        return true;
    }
    let (crate_name, path) = semantic_ops::item_origin_info(item, interns);
    (crate_name == "alloc" || path.starts_with("alloc::"))
        && (path.contains("boxed::Box::new")
            || path.contains("boxed::Box::try_new")
            || path.contains("boxed::Box::pin"))
}

fn classify_collection_item(
    item: &LinkItem,
    interns: &Interns,
    body: crate::item::BodyRef<'_>,
) -> Option<SupportedMapItem> {
    let table = &interns.types;
    let sig = body.fn_signature()?;
    match body.semantic()? {
        BodySemantic::DropGlue { ty: dropped, .. } => {
            let (kind, map_ty) = map::collection_kind_of(table, dropped)?;
            return Some(SupportedMapItem {
                kind,
                map_ty,
                op: CollectionItemOp::Basic(MapOp::Drop),
            });
        }
        BodySemantic::Standard(std_op) => {
            let op = if let Some(basic) = btree_map_op_of(std_op) {
                CollectionItemOp::Basic(basic)
            } else if std_op.is_btree_map_direct_op() {
                CollectionItemOp::BTreeOrdered(std_op)
            } else {
                return None;
            };
            let raw = if std_op == StandardOperation::BTreeMapNew {
                sig.result
            } else {
                *sig.arguments.first()?
            };
            let (kind, map_ty) = map::deref_collection_kind(table, raw)?;
            return (kind == NativeCollectionKind::BTreeMap).then_some(SupportedMapItem {
                kind,
                map_ty,
                op,
            });
        }
        BodySemantic::Ordinary => {}
        _ => return None,
    }

    let (_, path) = semantic_ops::item_origin_info(item, interns);
    let owner_path = path.split(" as ").next().unwrap_or(path);
    if path.is_empty()
        || owner_path.contains("::Entry")
        || owner_path.contains("::OccupiedEntry")
        || owner_path.contains("::VacantEntry")
        || owner_path.contains("::Iter")
        || owner_path.contains("::IntoIter")
        || owner_path.contains("::IntoKeys")
        || owner_path.contains("::IntoValues")
        || owner_path.contains("::Keys")
        || owner_path.contains("::Values")
        || owner_path.contains("::Drain")
        || owner_path.contains("::ExtractIf")
        || owner_path.contains("::RawEntry")
        || owner_path.contains("::RawOccupiedEntry")
        || owner_path.contains("::RawVacantEntry")
        || owner_path.contains("::OccupiedError")
    {
        return None;
    }
    let method = path.rsplit("::").next()?;
    let args = &sig.arguments;
    let raw_ty = match method {
        "new" if args.is_empty() => sig.result,
        "default" if args.is_empty() && path.contains("Default>::default") => sig.result,
        "with_capacity" if args.len() == 1 => sig.result,
        "with_hasher" if args.len() == 1 => sig.result,
        "with_capacity_and_hasher" if args.len() == 2 => sig.result,
        _ => *args.first()?,
    };

    let (kind, map_ty) = map::deref_collection_kind(table, raw_ty)?;
    if kind == NativeCollectionKind::BTreeMap {
        return None;
    }
    // Verify the method belongs to the exact same crate that defines the collection ADT.
    let TypeKind::Adt { def, .. } = &table.get(map_ty)?.kind else {
        return None;
    };
    if def.crate_id != body.item().definition.crate_id {
        return None;
    }

    match kind {
        NativeCollectionKind::StdHashMap
        | NativeCollectionKind::StdHashSet
        | NativeCollectionKind::HostHashMap => {
            let arg0_ref_mut =
                args.first()
                    .and_then(|&a| match table.get(table.peeled(a)).map(|d| &d.kind) {
                        Some(TypeKind::Reference { mutable, .. }) => Some(*mutable),
                        _ => None,
                    });
            let op = match method {
                "new" if args.is_empty() => MapOp::New,
                "default" if args.is_empty() && path.contains("Default>::default") => MapOp::New,
                "with_capacity" if args.len() == 1 => MapOp::WithCapacity,
                "with_hasher" if args.len() == 1 => MapOp::WithHasher,
                "with_capacity_and_hasher" if args.len() == 2 => MapOp::WithCapacityAndHasher,
                "clone" if args.len() == 1 && path.contains("Clone>::clone") => MapOp::Clone,
                "len" if args.len() == 1 => MapOp::Len,
                "is_empty" if args.len() == 1 => MapOp::IsEmpty,
                "clear" if args.len() == 1 => MapOp::Clear,
                "contains_key" if args.len() == 2 => MapOp::ContainsKey,
                "contains" if args.len() == 2 => MapOp::ContainsKey,
                "get" if args.len() == 2 => MapOp::Get,
                "get_key_value" if args.len() == 2 => MapOp::GetKeyValue,
                "get_mut" if args.len() == 2 => MapOp::GetMut,
                "insert" if args.len() == 2 || args.len() == 3 => MapOp::Insert,
                "remove" if args.len() == 2 => MapOp::Remove,
                "remove_entry" if args.len() == 2 => MapOp::RemoveEntry,
                "entry" if args.len() == 2 => MapOp::Entry,
                "iter" if args.len() == 1 => MapOp::Iter,
                "iter_mut" if args.len() == 1 => MapOp::IterMut,
                "keys" if args.len() == 1 => MapOp::Keys,
                "values" if args.len() == 1 => MapOp::Values,
                "values_mut" if args.len() == 1 => MapOp::ValuesMut,
                "into_keys" if args.len() == 1 => MapOp::IntoKeys,
                "into_values" if args.len() == 1 => MapOp::IntoValues,
                "into_iter" if args.len() == 1 && path.contains("IntoIterator>::into_iter") => {
                    match arg0_ref_mut {
                        Some(false) => MapOp::Iter,
                        Some(true) => MapOp::IterMut,
                        None => MapOp::IntoIter,
                    }
                }
                "reserve" if args.len() == 2 => MapOp::Reserve,
                "shrink_to_fit" if args.len() == 1 => MapOp::ShrinkToFit,
                "shrink_to" if args.len() == 2 => MapOp::ShrinkTo,
                "drop" if args.len() == 1 && path.contains("Drop>::drop") => MapOp::Drop,
                _ => return None,
            };
            let valid_for_kind = match kind {
                NativeCollectionKind::StdHashMap => {
                    owner_path.contains("HashMap")
                        && match op {
                            MapOp::ContainsKey => method == "contains_key",
                            MapOp::Insert => args.len() == 3,
                            _ => true,
                        }
                }
                NativeCollectionKind::StdHashSet => {
                    owner_path.contains("HashSet")
                        && !matches!(
                            op,
                            MapOp::Get
                                | MapOp::GetKeyValue
                                | MapOp::GetMut
                                | MapOp::RemoveEntry
                                | MapOp::Entry
                                | MapOp::IterMut
                                | MapOp::Keys
                                | MapOp::Values
                                | MapOp::ValuesMut
                                | MapOp::IntoKeys
                                | MapOp::IntoValues
                        )
                        && match op {
                            MapOp::ContainsKey => method == "contains",
                            MapOp::Insert => args.len() == 2,
                            _ => true,
                        }
                }
                NativeCollectionKind::HostHashMap => {
                    owner_path.contains("HashMap")
                        && matches!(
                            op,
                            MapOp::New
                                | MapOp::Len
                                | MapOp::IsEmpty
                                | MapOp::Clear
                                | MapOp::ContainsKey
                                | MapOp::Get
                                | MapOp::GetMut
                                | MapOp::Insert
                                | MapOp::Remove
                                | MapOp::Iter
                                | MapOp::Drop
                        )
                        && match op {
                            MapOp::ContainsKey => method == "contains_key",
                            MapOp::Insert => args.len() == 3,
                            _ => true,
                        }
                }
                NativeCollectionKind::BTreeMap => false,
            };
            valid_for_kind.then_some(SupportedMapItem {
                kind,
                map_ty,
                op: CollectionItemOp::Basic(op),
            })
        }
        NativeCollectionKind::BTreeMap => None,
    }
}

fn btree_map_iter_ty_of_semantic(
    table: &TypeTable,
    op: StandardOperation,
    sig: &mires_object::jir::semantic::Signature,
) -> Option<TypeId> {
    let raw = match op {
        StandardOperation::BTreeMapIterDefault
        | StandardOperation::BTreeMapKeysDefault
        | StandardOperation::BTreeMapValuesDefault
        | StandardOperation::BTreeMapIntoIterDefault => sig.result,
        op if op.is_btree_map_iter_method() => *sig.arguments.first()?,
        _ => return None,
    };
    let peeled = table.peeled(raw);
    let desc = table.get(peeled)?;
    let target = match desc.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            table.peeled(pointee)
        }
        _ => peeled,
    };
    Some(target)
}

/// Proves that `tree` (evaluated at `ty`) carries zero runtime values of any native collection or
/// active iterator (e.g. a fieldless enum variant, `Option::<BTreeMap<K, V>>::None`, or an empty
/// slice). Fails closed (`false`) on anything else.
fn const_tree_is_map_free(
    tree: &ConstTree,
    types: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    table: &BTreeMap<JsName, LinkItem>,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
    depth: u32,
) -> bool {
    if depth >= 16 {
        return false;
    }
    let peeled = types.peeled(ty);
    if is_direct_map_or_iter(types, peeled, active_iter_types) {
        return false;
    }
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
            let Some(vdesc) = variants.get(*variant as usize) else {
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
        _ => false,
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
        _ => {}
    }
}

fn deref_iter_map(
    table: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
) -> Option<TypeId> {
    if active_iter_types.is_empty() {
        return None;
    }
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    let target = match desc.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            table.peeled(pointee)
        }
        _ => peeled,
    };
    active_iter_types.get(&target).copied()
}

/// BFS from program roots within `live`, treating every `supported_map_items` entry whose
/// collection `TypeId` is still in `active_maps` as an opaque terminal (since replacing its body
/// with a JS `Map` / `Set` operation drops its internal Rust implementation callees), while still
/// traversing any resolved element `DropGlue(V)` that replaced `clear`/`drop` bodies call.
fn user_reachable_excluding_maps<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    maps: &BTreeMap<TypeId, MapPlanEntry>,
) -> BTreeSet<JsName> {
    let extra_roots = &cx.opts.roots;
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
                    !supported_map_items
                        .get(*name)
                        .and_then(|info| maps.get(&info.map_ty))
                        .is_some_and(MapPlanEntry::is_active)
                })
                .cloned(),
        );
        if queue.is_empty() {
            queue.extend(live.iter().cloned());
        }
    }

    let mut seen: BTreeSet<JsName> = queue.iter().cloned().collect();
    while let Some(name) = queue.pop_front() {
        // Replaced collection bodies do not execute their Rust internals, but still invoke any
        // resolved custom element `DropGlue`.
        if let Some(info) = supported_map_items.get(&name) {
            if let Some(entry) = maps.get(&info.map_ty).filter(|e| e.is_active()) {
                if let Some(glue) = entry.active_drop_glue() {
                    if live.contains(glue) && seen.insert(glue.clone()) {
                        queue.push_back(glue.clone());
                    }
                }
                continue;
            }
        }
        let Some(item) = table.get(&name) else {
            continue;
        };
        if crate::analysis::heap::is_dead_native_hook_item(heap, item) {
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
                    if let Some(target) = live.get(target_str) {
                        if seen.insert(target.clone()) {
                            queue.push_back(target.clone());
                        }
                    }
                }
            };
            if let Some(drop_glue) = &vtable.drop_in_place {
                enqueue_link(interns.str(drop_glue.link_name));
            }
            for method in &vtable.methods {
                let link = match method {
                    VtableMethod::Method(r) => interns.str(r.link_name),
                    VtableMethod::TraitVPtr(s) => interns.str(*s),
                    VtableMethod::Vacant => None,
                };
                enqueue_link(link);
            }
        }
        // Collect dead `typed_swap_nonoverlapping` intrinsic fallbacks (`core::ptr::swap_nonoverlapping`)
        // that `lower/js/intrinsics.rs` unconditionally lowers inline via `self.typed_swap()?` and
        // never calls, unless `func` also references the same symbol directly.
        let mut dead_inline_intrinsic_fallbacks: BTreeSet<&str> = BTreeSet::new();
        if let (Some(Ok(func)), Some(interns)) = (funcs.get(&name), item.jir.interns()) {
            let func: &Func = func.borrow();
            let mut live_in_func: BTreeSet<&str> = BTreeSet::new();
            for block in &func.blocks {
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Intrinsic {
                            name: iname,
                            fallback: Some(d),
                            ..
                        } if interns.str(*iname) == Some("typed_swap_nonoverlapping") => {
                            if let Some(s) = interns.str(d.link_name) {
                                dead_inline_intrinsic_fallbacks.insert(s);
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
                        _ => {}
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
            dead_inline_intrinsic_fallbacks.retain(|s| !live_in_func.contains(s));
        }
        for referenced in &item.refs {
            if dead_inline_intrinsic_fallbacks.contains(referenced.as_str()) {
                continue;
            }
            if live.contains(referenced) {
                if table.get(referenced).is_some_and(|callee| {
                    crate::analysis::heap::is_dead_native_hook_item(heap, callee)
                }) {
                    continue;
                }
                if seen.insert(referenced.clone()) {
                    queue.push_back(referenced.clone());
                }
            }
        }
        // Also follow direct calls / drop glues spliced in by pre-B1 inlining.
        if let (Some(Ok(func)), Some(interns)) = (funcs.get(&name), item.jir.interns()) {
            let func: &Func = func.borrow();
            for block in &func.blocks {
                for op in block.all_ops() {
                    let direct_name = match &op.kind {
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            ..
                        } => interns.str(*link_name),
                        OpKind::Drop {
                            glue: DropGlue::Direct(target),
                            ..
                        } => interns.str(target.link_name),
                        _ => None,
                    };
                    if let Some(target_str) = direct_name {
                        if let Some(target) = live.get(target_str) {
                            if table.get(target).is_some_and(|callee| {
                                crate::analysis::heap::is_dead_native_hook_item(heap, callee)
                            }) {
                                continue;
                            }
                            if seen.insert(target.clone()) {
                                queue.push_back(target.clone());
                            }
                        }
                    }
                }
            }
        }
    }
    seen
}

fn item_is_audited_callable<F>(
    target_str: &str,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
) -> bool {
    let Some(target) = reachable.get(target_str) else {
        return false;
    };
    if supported_map_items
        .get(target)
        .is_some_and(|info| active_maps.contains(&info.map_ty))
    {
        return true;
    }
    if table.get(target).is_some_and(|item| {
        crate::analysis::heap::is_dead_native_hook_item(heap, item)
            || crate::analysis::heap::native_vec_drop_glue_elem(heap, item).is_some()
    }) {
        return true;
    }
    funcs.get(target).is_some_and(Result::is_ok)
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursive vtable verification walks supertrait vtables within reachable items"
)]
fn vtable_is_audited<F>(
    vtable_name: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
    visited: &mut BTreeSet<JsName>,
) -> bool {
    let Some(item) = table.get(vtable_name) else {
        return false;
    };
    let (Some(vtable), Some(interns)) = (
        item.jir.body().and_then(Body::as_vtable),
        item.jir.interns(),
    ) else {
        return false;
    };
    let types = &interns.types;
    let peeled = types.peeled(vtable.concrete);
    if active_iter_types.contains_key(&peeled) {
        return false;
    }
    if let Some(drop_glue) = &vtable.drop_in_place {
        let Some(target_str) = interns.str(drop_glue.link_name) else {
            return false;
        };
        if !item_is_audited_callable(
            target_str,
            table,
            funcs,
            reachable,
            heap,
            supported_map_items,
            active_maps,
        ) {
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
                if !item_is_audited_callable(
                    target_str,
                    table,
                    funcs,
                    reachable,
                    heap,
                    supported_map_items,
                    active_maps,
                ) {
                    return false;
                }
            }
            VtableMethod::TraitVPtr(super_s) => {
                let Some(super_str) = interns.str(*super_s) else {
                    return false;
                };
                let Some(super_name) = reachable.get(super_str) else {
                    return false;
                };
                if visited.insert(super_name.clone())
                    && !vtable_is_audited(
                        super_name,
                        table,
                        funcs,
                        reachable,
                        heap,
                        supported_map_items,
                        active_maps,
                        active_iter_types,
                        visited,
                    )
                {
                    return false;
                }
            }
        }
    }
    true
}

fn audit_reachable_items<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
) -> TypeAudit {
    let mut audit = TypeAudit::default();
    let mut memo = AuditTypeMemo::default();
    let mut audited_vtables: BTreeSet<(TypeId, Option<DefinitionId>)> = BTreeSet::new();
    let mut audited_vtable_names: BTreeSet<JsName> = BTreeSet::new();
    let mut audited_traits: BTreeSet<DefinitionId> = BTreeSet::new();
    let mut unaudited_traits: BTreeSet<DefinitionId> = BTreeSet::new();

    // Pass 0: audit every reachable vtable. A vtable passes only when its concrete type is
    // indirect (not an active iterator) and every method, drop glue, and supertrait vtable in its
    // entries is reachable and either an active native map op or an `Ok(Func)` audited below.
    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(body), Some(interns)) = (item.jir.body(), item.jir.interns()) else {
            continue;
        };
        if let Some(vtable) = body.as_vtable() {
            let mut visited = BTreeSet::from([name.clone()]);
            if vtable_is_audited(
                name,
                table,
                funcs,
                reachable,
                heap,
                supported_map_items,
                active_maps,
                active_iter_types,
                &mut visited,
            ) {
                audited_vtable_names.insert(name.clone());
                audited_vtables.insert((vtable.concrete, vtable.trait_ref));
                audited_vtables.insert((interns.types.peeled(vtable.concrete), vtable.trait_ref));
                if let Some(trait_def) = vtable.trait_ref {
                    audited_traits.insert(trait_def);
                }
            } else if let Some(trait_def) = vtable.trait_ref {
                unaudited_traits.insert(trait_def);
            }
        }
    }

    let core_crate_id = table.values().find_map(|item| {
        let id = item.jir.body_item_id()?;
        let interns = item.jir.interns()?;
        let (crate_name, _) = semantic_ops::item_origin_info(item, interns);
        (crate_name == "core").then_some(id.definition.crate_id)
    });

    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let types = &interns.types;

        // Exported / root functions cannot change their ABI for native collections / iterators or
        // escape `Box` to host.
        if item.linkage.is_exported() || item.linkage.is_root() {
            if let Some(body) = item.jir.body_ref() {
                let mut record_ty = |ty: TypeId| {
                    memo.collect_collections(types, ty, &mut audit.disqualified_maps);
                    memo.collect_iter_maps_with_adt_args(
                        types,
                        ty,
                        active_iter_types,
                        &mut audit.disqualified_maps,
                    );
                };
                if let Some(sig) = body.fn_signature() {
                    for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                        record_ty(ty);
                    }
                } else if let Some(static_body) = body.as_static() {
                    record_ty(static_body.ty);
                } else if let Some(vtable) = body.as_vtable() {
                    record_ty(vtable.concrete);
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

        // Active collection / iterator / `DropGlue` bodies and intercepted `NativeVec` drop bodies
        // will be replaced wholesale.
        if let Some(info) = supported_map_items.get(name) {
            if active_maps.contains(&info.map_ty) {
                if matches!(
                    info.op,
                    CollectionItemOp::Basic(
                        MapOp::GetMut | MapOp::Entry | MapOp::IterMut | MapOp::ValuesMut
                    )
                ) {
                    audit.maps_with_get_mut.insert(info.map_ty);
                }
                continue;
            }
        }
        if crate::analysis::heap::is_dead_native_hook_item(heap, item)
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
        let func: &Func = match funcs.get(name) {
            Some(Ok(func)) => func.borrow(),
            _ => {
                if let Some(body) = item.jir.body() {
                    if let Body::Static(static_body) = body {
                        if !static_body.mutable
                            && const_tree_is_map_free(
                                &static_body.init,
                                types,
                                interns,
                                static_body.ty,
                                table,
                                active_iter_types,
                                0,
                            )
                        {
                            continue;
                        }
                    }
                    let before = if repr_debug() {
                        audit.disqualified_maps.clone()
                    } else {
                        BTreeSet::new()
                    };
                    let mut disqualify_ty = |ty: TypeId| {
                        memo.collect_collections(types, ty, &mut audit.disqualified_maps);
                        memo.collect_iter_maps_with_adt_args(
                            types,
                            ty,
                            active_iter_types,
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
                        &audit,
                        active_maps,
                    );
                }
                continue;
            }
        };

        let box_internal = is_box_constructor_or_drop(item, interns);
        let (item_crate_name, item_path) = semantic_ops::item_origin_info(item, interns);
        let alloc_raw_vec_internal = (item_crate_name == "alloc"
            || item_path.starts_with("alloc::"))
            && item_path.contains("raw_vec");
        let is_audited_fn = |target_str: &str| {
            item_is_audited_callable(
                target_str,
                table,
                funcs,
                reachable,
                heap,
                supported_map_items,
                active_maps,
            )
        };
        audit_func(
            name.as_str(),
            table,
            func,
            types,
            interns,
            core_crate_id,
            box_internal,
            alloc_raw_vec_internal,
            supported_map_items,
            active_maps,
            &audited_vtables,
            &audited_traits,
            &unaudited_traits,
            &is_audited_fn,
            &mut memo,
            active_iter_types,
            &mut audit,
        );
    }

    audit
}

fn mires_map_marker<'a>(op: &Op, interns: &'a Interns) -> Option<&'a str> {
    let OpKind::Call {
        callee, semantic, ..
    } = &op.kind
    else {
        return None;
    };
    match semantic.host_payload() {
        Some(HostPayload::Map { marker }) => interns.str(*marker),
        None => match callee {
            RCallee::Direct { link_name, .. } => {
                interns.str(*link_name)?.strip_prefix("mires.map.")
            }
            _ => None,
        },
        _ => None,
    }
}

/// Per-value use index built lazily only when a function needs fine-grained escape auditing
/// (either a `MapOp::Get` call or an inlined `HostHashMap` field read).
struct FuncUses<'a> {
    op_uses: Vec<Vec<&'a Op>>,
    term_uses: Vec<Vec<RBlockId>>,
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
    fn build(func: &'a Func) -> Self {
        let n = func.values.len();
        let mut op_uses: Vec<Vec<&'a Op>> = vec![Vec::new(); n];
        let mut term_uses: Vec<Vec<RBlockId>> = vec![Vec::new(); n];
        for (bi, block) in func.blocks.iter().enumerate() {
            let b_id = RBlockId(bi as u32);
            for op in block.all_ops() {
                for u in op.kind.uses() {
                    if let Some(slot) = op_uses.get_mut(u.0 as usize) {
                        slot.push(op);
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
        mut classify_op: impl FnMut(ValueId, &Op) -> UseStep,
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
                                    if visited.insert(param) {
                                        stack.push(param);
                                    }
                                }
                            }
                        }
                    }
                    _ => return false,
                }
            }
            for &op in self.op_uses.get(v.0 as usize).into_iter().flatten() {
                let step = match &op.kind {
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    } if *r == v => UseStep::Ignore,
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => UseStep::FollowResult,
                    _ => classify_op(v, op),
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
    uses.walk_value_uses(func, root_val, false, |v, op| match &op.kind {
        OpKind::Call { args, .. }
            if matches!(mires_map_marker(op, interns), Some("len" | "has"))
                && args.first() == Some(&v)
                && !args.iter().skip(1).any(|&a| a == v) =>
        {
            UseStep::Ignore
        }
        _ => UseStep::Escape,
    })
}

#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
enum GetRefAuditKind {
    /// `Option<&V>` returned by `map.get(&k)`.
    Option,
    /// `&&V` obtained by borrowing the payload field of `Option<&V>`.
    Double,
    /// `&V` extracted from `Option<&V>`.
    Direct,
}

/// True when `opt_ref` (an `Option<&V>` returned by `map.get(&k)`) is only ever inspected for
/// discriminant and dereferenced to read `V` by value — never escaping to a call, return, cast,
/// pointer comparison, raw pointer, or aggregate where `&V` address identity could be observed.
fn get_result_is_identity_free(func: &Func, uses: &FuncUses<'_>, opt_ref: ValueId) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack = vec![(opt_ref, GetRefAuditKind::Option)];
    visited.insert((opt_ref, GetRefAuditKind::Option));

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

        for &op in uses.op_uses.get(v.0 as usize).into_iter().flatten() {
            match (kind, &op.kind) {
                (
                    _,
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    },
                ) if *r == v => {}
                (_, OpKind::Copy(src) | OpKind::Move(src)) if *src == v => {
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
                        mutable: false,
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
                    // Reads the scalar `V` value; reference identity is not observed.
                }
                (
                    GetRefAuditKind::Direct,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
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
    true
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
    active_iter_types: &BTreeMap<TypeId, TypeId>,
) -> bool {
    let peeled = types.peeled(ty);
    let pointee = match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            types.peeled(*pointee)
        }
        _ => return false,
    };
    !active_iter_types.contains_key(&pointee)
}

fn is_audited_dyn_coercion(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    audited_vtables: &BTreeSet<(TypeId, Option<DefinitionId>)>,
) -> bool {
    if audited_vtables.is_empty() {
        return false;
    }
    let Some(TypeKind::Reference {
        pointee: src_pt, ..
    }) = types.get(types.peeled(from)).map(|d| &d.kind)
    else {
        return false;
    };
    let Some(TypeKind::Reference {
        pointee: dst_pt, ..
    }) = types.get(types.peeled(to)).map(|d| &d.kind)
    else {
        return false;
    };
    let Some(TypeKind::Dynamic { principal, .. }) =
        types.get(types.peeled(*dst_pt)).map(|d| &d.kind)
    else {
        return false;
    };
    audited_vtables.contains(&(*src_pt, *principal))
        || audited_vtables.contains(&(types.peeled(*src_pt), *principal))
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
    let v0 = &variants[0];
    let v1 = &variants[1];
    if interns.str(v0.name) != Some("Placeholder") || interns.str(v1.name) != Some("Count") {
        return false;
    }
    if v0.fields.len() != 3 {
        return false;
    }
    let is_name = |key: FieldKey, expected: &str| match key {
        FieldKey::Name(id) => interns.str(id) == Some(expected),
        _ => false,
    };
    is_name(v0.fields[0].key, "value")
        && is_raw_ptr_or_non_null(types, v0.fields[0].ty)
        && is_name(v0.fields[1].key, "formatter")
        && matches!(
            types.get(types.peeled(v0.fields[1].ty)).map(|d| &d.kind),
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

#[expect(
    clippy::too_many_arguments,
    reason = "formatter validation checks link table, core crate id, pointee type, and audited status"
)]
fn formatter_is_audited_fn(
    table: &BTreeMap<JsName, LinkItem>,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    core_crate_id: Option<u64>,
    expected_pointee: Option<TypeId>,
    def_map: &[Option<&OpKind>],
    mut cur: ValueId,
    is_audited_fn: &dyn Fn(&str) -> bool,
) -> bool {
    let (Some(expected_core_crate), Some(expected_pointee)) = (core_crate_id, expected_pointee)
    else {
        return false;
    };
    for _ in 0..16 {
        if let Some(ty) = func.values.get(cur).map(|d| types.peeled(d.ty)) {
            if let Some(TypeKind::FnDef {
                instance: Some(fn_ref),
                ..
            }) = types.get(ty).map(|d| &d.kind)
            {
                let Some(link_name) = interns.str(fn_ref.link_name) else {
                    return false;
                };
                if !is_audited_fn(link_name) {
                    return false;
                }
                let Some(fmt_item) = table.get(link_name) else {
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
        match def_map.get(cur.0 as usize).copied().flatten() {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => cur = *src,
            Some(OpKind::Cast {
                kind:
                    mires_object::jir::semantic::CastKind::PointerCoercion
                    | mires_object::jir::semantic::CastKind::Transmute
                    | mires_object::jir::semantic::CastKind::Subtype,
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
#[expect(
    clippy::too_many_arguments,
    reason = "escape analysis needs link table, func, type table, interns, uses, defs, and callable audit"
)]
fn raw_ptr_only_feeds_fmt_placeholder(
    table: &BTreeMap<JsName, LinkItem>,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    core_crate_id: Option<u64>,
    expected_pointee: Option<TypeId>,
    uses: &FuncUses<'_>,
    def_map: &[Option<&OpKind>],
    root_val: ValueId,
    is_audited_fn: &dyn Fn(&str) -> bool,
) -> bool {
    let val_ty = |v: ValueId| func.values.get(v).map(|d| d.ty);
    uses.walk_value_uses(func, root_val, true, |v, op| match &op.kind {
        OpKind::Cast {
            kind:
                mires_object::jir::semantic::CastKind::PtrToPtr
                | mires_object::jir::semantic::CastKind::PointerCoercion
                | mires_object::jir::semantic::CastKind::Subtype
                | mires_object::jir::semantic::CastKind::Transmute,
            v: src,
            ..
        } if *src == v
            && op
                .result
                .and_then(val_ty)
                .is_some_and(|t| is_raw_ptr_or_non_null(types, t)) =>
        {
            UseStep::FollowResult
        }
        OpKind::Field { base, .. }
            if *base == v && val_ty(*base).is_some_and(|t| is_raw_ptr_or_non_null(types, t)) =>
        {
            UseStep::FollowResult
        }
        OpKind::Aggregate { ty, .. } if is_raw_ptr_or_non_null(types, *ty) => UseStep::FollowResult,
        OpKind::Aggregate {
            ty,
            variant: 0,
            fields,
            ..
        } if is_fmt_argument_type(types, interns, *ty, core_crate_id)
            && fields.len() == 3
            && fields[0] == v
            && fields[1] != v
            && fields[2] != v
            && formatter_is_audited_fn(
                table,
                func,
                types,
                interns,
                core_crate_id,
                expected_pointee,
                def_map,
                fields[1],
                is_audited_fn,
            ) =>
        {
            UseStep::Matched
        }
        _ => UseStep::Escape,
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
    active_iter_types: &BTreeMap<TypeId, TypeId>,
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
        } if interns.str(*name) == Some("typed_swap_nonoverlapping")
            && targs
                .first()
                .is_some_and(|&t| !is_direct_map_or_iter(types, t, active_iter_types)) =>
        {
            UseStep::Matched
        }
        _ => UseStep::Escape,
    })
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single whole-function audit pass checking every op/terminator use of candidate collections"
)]
fn audit_func(
    item_name: &str,
    table: &BTreeMap<JsName, LinkItem>,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    core_crate_id: Option<u64>,
    box_internal: bool,
    alloc_raw_vec_internal: bool,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    audited_vtables: &BTreeSet<(TypeId, Option<DefinitionId>)>,
    audited_traits: &BTreeSet<DefinitionId>,
    unaudited_traits: &BTreeSet<DefinitionId>,
    is_audited_fn: &dyn Fn(&str) -> bool,
    memo: &mut AuditTypeMemo,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
    audit: &mut TypeAudit,
) {
    let val_ty = |v: ValueId| func.values.get(v).map(|d| d.ty);
    let mut def_map: Vec<Option<&OpKind>> = vec![None; func.values.len()];
    let mut cell_store_counts: Vec<(u32, Option<RBlockId>)> = vec![(0, None); func.cells.len()];
    for (bi, block) in func.blocks.iter().enumerate() {
        let b_id = RBlockId(bi as u32);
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

    // Disqualify any direct native collection or active iterator stored into a multi-store `Cell`
    // (`emit.rs::cell_preserves_identity` triggers on `stores > 1`, where `overwrite_indirect`
    // would copy baseline struct fields). Enclosing structs/enums containing a native collection
    // are safely handled via `nested_clone.map` in `value::clone_expr_with`.
    for (ci, cell_def) in func.cells.iter().enumerate() {
        let before = if repr_debug() {
            audit.disqualified_maps.clone()
        } else {
            BTreeSet::new()
        };
        let (count, _) = cell_store_counts[ci];
        if count > 1 {
            if let Some((_, map_ty)) = map::collection_kind_of(types, cell_def.ty) {
                audit.disqualified_maps.insert(map_ty);
            }
            memo.collect_iter_maps_by_value(
                types,
                cell_def.ty,
                active_iter_types,
                &mut audit.disqualified_maps,
            );
        }
        log_disqualify("cell", item_name, &before, audit, active_maps);
    }

    let mut lazy_uses: Option<FuncUses<'_>> = None;
    let disqualify_all_maps = |ty: TypeId, memo: &mut AuditTypeMemo, audit: &mut TypeAudit| {
        memo.collect_collections(types, ty, &mut audit.disqualified_maps);
        memo.collect_iter_maps_with_adt_args(
            types,
            ty,
            active_iter_types,
            &mut audit.disqualified_maps,
        );
    };
    let disqualify_all_boxes = |ty: TypeId, memo: &mut AuditTypeMemo, audit: &mut TypeAudit| {
        memo.collect_boxes(types, ty, &mut audit.disqualified_boxes);
    };

    for block in &func.blocks {
        for (op_idx, op) in block.all_ops().enumerate() {
            let before_op = if repr_debug() {
                audit.disqualified_maps.clone()
            } else {
                BTreeSet::new()
            };
            let res_ty = op.result.and_then(val_ty);
            match &op.kind {
                OpKind::Const(tree) => {
                    // A fieldless enum variant (e.g. `Option::<BTreeMap<K, V>>::None`),
                    // zero-field aggregate, or immutable static carrying no runtime collection or
                    // iterator values is map-free.
                    if let Some(ty) = res_ty {
                        if !const_tree_is_map_free(
                            tree,
                            types,
                            interns,
                            ty,
                            table,
                            active_iter_types,
                            0,
                        ) {
                            disqualify_all_maps(ty, memo, audit);
                        }
                    }
                }
                OpKind::Copy(src) | OpKind::Deref(src) => {
                    // `value::clone_expr_with` guards native collection carriers via
                    // `nested_clone.map`, but NOT `BTreeMap` iterator structs (`{ a, i, e }`):
                    // cloning one by baseline fields would read `.range` / `.length`.
                    if let Some(ty) = val_ty(*src) {
                        if matches!(op.kind, OpKind::Copy(_)) {
                            memo.collect_iter_maps_by_value(
                                types,
                                ty,
                                active_iter_types,
                                &mut audit.disqualified_maps,
                            );
                        }
                    }
                    if let Some(ty) = res_ty {
                        memo.collect_iter_maps_by_value(
                            types,
                            ty,
                            active_iter_types,
                            &mut audit.disqualified_maps,
                        );
                    }
                }
                OpKind::Repeat { v, .. } => {
                    if let Some(ty) = val_ty(*v) {
                        memo.collect_iter_maps_by_value(
                            types,
                            ty,
                            active_iter_types,
                            &mut audit.disqualified_maps,
                        );
                    }
                    if let Some(ty) = res_ty {
                        memo.collect_iter_maps_by_value(
                            types,
                            ty,
                            active_iter_types,
                            &mut audit.disqualified_maps,
                        );
                    }
                }
                OpKind::Aggregate { ty, fields, .. } => {
                    // Directly constructing a collection or iterator struct literal (not enclosing it
                    // and not wrapping an already-constructed value in a transparent newtype such as
                    // `Copied { it: keys }` or `ManuallyDrop::new(map)`).
                    let peeled_agg = types.peeled(*ty);
                    let is_transparent_wrap = *ty != peeled_agg
                        && fields
                            .iter()
                            .any(|&f| val_ty(f).is_some_and(|ft| types.peeled(ft) == peeled_agg));
                    if !is_transparent_wrap {
                        if let Some((kind, map_ty)) = map::collection_kind_of(types, *ty) {
                            let safe_inlined_host_new = kind == NativeCollectionKind::HostHashMap
                                && fields.iter().all(|&f| {
                                    let f_ty = val_ty(f);
                                    if f_ty.is_some_and(|t| types.is_zst(t)) {
                                        return true;
                                    }
                                    let Some(OpKind::Call {
                                        callee, semantic, ..
                                    }) = def_map.get(f.0 as usize).copied().flatten()
                                    else {
                                        return false;
                                    };
                                    match semantic.host_payload() {
                                        Some(HostPayload::Map { marker }) => {
                                            interns.str(*marker) == Some("new")
                                        }
                                        None => matches!(
                                            callee,
                                            RCallee::Direct { link_name, .. }
                                                if interns.str(*link_name) == Some("mires.map.new")
                                        ),
                                        _ => false,
                                    }
                                });
                            if safe_inlined_host_new {
                                audit.maps_with_inlined_raw_map.insert(map_ty);
                            } else {
                                audit.disqualified_maps.insert(map_ty);
                            }
                        }
                        if let Some(&map_ty) = active_iter_types.get(&peeled_agg) {
                            audit.disqualified_maps.insert(map_ty);
                        }
                    }
                }
                OpKind::Field { base, .. } => {
                    if let Some(ty) = val_ty(*base) {
                        let unpeeled_base = unpeeled_pointee_or_self(types, ty);
                        let is_transparent_unwrap = res_ty.is_some_and(|r| {
                            types.is_zst(r) || is_transparent_unwrap_step(types, unpeeled_base, r)
                        });
                        if !is_transparent_unwrap {
                            if let Some((kind, map_ty)) = map::deref_collection_kind(types, ty) {
                                let safe_host_raw_read = kind == NativeCollectionKind::HostHashMap
                                    && op.result.is_some_and(|res| {
                                        let uses =
                                            lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                                        raw_map_field_only_feeds_len_or_has(
                                            func, interns, uses, res,
                                        )
                                    });
                                if safe_host_raw_read {
                                    audit.maps_with_inlined_raw_map.insert(map_ty);
                                } else {
                                    audit.disqualified_maps.insert(map_ty);
                                }
                            }
                            if let Some(map_ty) = deref_iter_map(types, ty, active_iter_types) {
                                audit.disqualified_maps.insert(map_ty);
                            }
                        }
                    }
                }
                OpKind::SetField { base, .. } => {
                    if let Some(ty) = val_ty(*base) {
                        if let Some((_, map_ty)) = map::deref_collection_kind(types, ty) {
                            audit.disqualified_maps.insert(map_ty);
                        }
                        if let Some(map_ty) = deref_iter_map(types, ty, active_iter_types) {
                            audit.disqualified_maps.insert(map_ty);
                        }
                    }
                }
                OpKind::BorrowView { root, path, .. } | OpKind::Drop { root, path, .. } => {
                    if let Some(r_ty) = func.root_ty(*root) {
                        check_path_field_into_map(
                            types,
                            r_ty,
                            path,
                            active_iter_types,
                            &mut audit.disqualified_maps,
                        );
                    }
                }
                OpKind::StoreThrough { ptr, v } => {
                    // `ptr::try_inline_overwrite` / `__rt.overwrite` cannot overwrite a JS `Map`
                    // or `Set` directly, and writing through `&mut Iter` would overwrite baseline
                    // fields. Storing a collection into a struct field or array slot (`s.map = m`,
                    // `arr[i] = m`) is safe ONLY when `fuse.rs::inline_adjacent_place_views` is
                    // guaranteed to inline `ptr` (immediately preceding single-use `BorrowView` in
                    // the same block) AND the final projection writes a real non-transparent
                    // property/index (not an erased newtype or niche enum payload).
                    if let Some(v_ty) = val_ty(*v) {
                        let is_direct_map_or_iter_store = map::collection_kind_of(types, v_ty)
                            .is_some()
                            || memo.contains_iter_map(types, v_ty, active_iter_types);
                        let is_member_store = if !is_direct_map_or_iter_store {
                            true
                        } else {
                            let uses = lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                            is_inlined_non_transparent_member_store(
                                func, types, block, op_idx, *ptr, uses,
                            )
                        };
                        if !is_member_store {
                            if let Some((_, map_ty)) = map::collection_kind_of(types, v_ty) {
                                audit.disqualified_maps.insert(map_ty);
                            }
                            memo.collect_iter_maps_by_value(
                                types,
                                v_ty,
                                active_iter_types,
                                &mut audit.disqualified_maps,
                            );
                        }
                    }
                }
                OpKind::RawView {
                    root,
                    path,
                    mutable,
                } => {
                    let is_slice_ptr_raw_view = res_ty.is_some_and(|ty| {
                        is_slice_or_elem_non_map_ptr(types, ty, active_iter_types)
                    }) && func.root_ty(*root).is_some_and(|r_ty| {
                        is_slice_or_elem_non_map_ptr(types, r_ty, active_iter_types)
                    });
                    let is_fmt_placeholder_raw_view = !*mutable
                        && res_ty.is_some_and(|ty| is_non_iter_ptr(types, ty, active_iter_types))
                        && op.result.is_some_and(|res| {
                            let uses = lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                            raw_ptr_only_feeds_fmt_placeholder(
                                table,
                                func,
                                types,
                                interns,
                                core_crate_id,
                                res_ty.and_then(|t| ptr_or_non_null_pointee(types, t)),
                                uses,
                                &def_map,
                                res,
                                is_audited_fn,
                            )
                        });
                    let is_typed_swap_raw_view = res_ty
                        .is_some_and(|ty| is_non_map_elem_ptr(types, ty, active_iter_types))
                        && op.result.is_some_and(|res| {
                            let uses = lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                            raw_ptr_only_feeds_safe_typed_swap(
                                func,
                                types,
                                interns,
                                uses,
                                res,
                                active_iter_types,
                            )
                        });
                    if !is_slice_ptr_raw_view
                        && !is_fmt_placeholder_raw_view
                        && !is_typed_swap_raw_view
                    {
                        if let Some(r_ty) = func.root_ty(*root) {
                            disqualify_all_maps(r_ty, memo, audit);
                        }
                        if let Some(ty) = res_ty {
                            disqualify_all_maps(ty, memo, audit);
                        }
                    }
                    if let Some(r_ty) = func.root_ty(*root) {
                        if !box_internal {
                            disqualify_all_boxes(r_ty, memo, audit);
                        }
                    }
                    if let Some(ty) = res_ty {
                        if !box_internal {
                            disqualify_all_boxes(ty, memo, audit);
                        }
                    }
                    let _ = path;
                }
                OpKind::Cast { v, kind, .. } => {
                    let is_same_elem_ptr_cast = matches!(
                        kind,
                        mires_object::jir::semantic::CastKind::PtrToPtr
                            | mires_object::jir::semantic::CastKind::PointerCoercion
                            | mires_object::jir::semantic::CastKind::Subtype
                            | mires_object::jir::semantic::CastKind::Transmute
                    ) && val_ty(*v).zip(res_ty).is_some_and(
                        |(s, d)| is_harmless_container_ptr_cast(types, s, d, active_iter_types),
                    );
                    let is_dyn_coercion =
                        matches!(kind, mires_object::jir::semantic::CastKind::PointerCoercion)
                            && val_ty(*v).zip(res_ty).is_some_and(|(s, d)| {
                                is_audited_dyn_coercion(types, s, d, audited_vtables)
                            });
                    let is_fmt_placeholder_cast = matches!(
                        kind,
                        mires_object::jir::semantic::CastKind::PtrToPtr
                            | mires_object::jir::semantic::CastKind::PointerCoercion
                            | mires_object::jir::semantic::CastKind::Subtype
                            | mires_object::jir::semantic::CastKind::Transmute
                    ) && val_ty(*v)
                        .is_some_and(|s| is_non_iter_ptr(types, s, active_iter_types))
                        && res_ty.is_some_and(|d| is_raw_ptr_or_non_null(types, d))
                        && op.result.is_some_and(|res| {
                            let uses = lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                            raw_ptr_only_feeds_fmt_placeholder(
                                table,
                                func,
                                types,
                                interns,
                                core_crate_id,
                                val_ty(*v).and_then(|s| ptr_or_non_null_pointee(types, s)),
                                uses,
                                &def_map,
                                res,
                                is_audited_fn,
                            )
                        });
                    let is_alloc_raw_vec_cast = alloc_raw_vec_internal
                        && matches!(
                            kind,
                            mires_object::jir::semantic::CastKind::PtrToPtr
                                | mires_object::jir::semantic::CastKind::PointerCoercion
                                | mires_object::jir::semantic::CastKind::Subtype
                        )
                        && val_ty(*v).zip(res_ty).is_some_and(|(s, d)| {
                            is_alloc_u8_container_ptr_cast(types, s, d, active_iter_types)
                        });
                    let skip_map_disqualify = is_same_elem_ptr_cast
                        || is_alloc_raw_vec_cast
                        || is_dyn_coercion
                        || is_fmt_placeholder_cast;
                    if let Some(s_ty) = val_ty(*v) {
                        if !skip_map_disqualify {
                            disqualify_all_maps(s_ty, memo, audit);
                        }
                        if !box_internal
                            && !matches!(
                                kind,
                                mires_object::jir::semantic::CastKind::PointerCoercion
                            )
                        {
                            if let Some((RepresentationCandidate::Box, box_ty)) =
                                deref_candidate(types, s_ty)
                            {
                                audit.disqualified_boxes.insert(box_ty);
                            }
                        }
                    }
                    if let Some(d_ty) = res_ty {
                        if !skip_map_disqualify {
                            disqualify_all_maps(d_ty, memo, audit);
                        }
                    }
                }
                OpKind::Intrinsic {
                    name,
                    args,
                    types: targs,
                    ..
                } => {
                    // Pure compile-time metadata intrinsics (`size_of`, `min_align_of`,
                    // `needs_drop`, etc.) take no runtime value arguments and lower to constants
                    // without observing any JS carrier layout (e.g. `Layout::new::<Service>()` in
                    // `RawVec::deallocate`).
                    let is_const_meta = args.is_empty()
                        && matches!(
                            interns.str(*name),
                            Some(
                                "size_of"
                                    | "min_align_of"
                                    | "pref_align_of"
                                    | "needs_drop"
                                    | "type_id"
                                    | "type_name"
                            )
                        );
                    // Pointer arithmetic (`offset`/`arith_offset`) over elements of a container
                    // struct `T` (e.g. `slice::IterMut<Service>`) only advances `$o` and never
                    // observes a nested collection field's JS carrier layout.
                    let is_container_ptr_offset =
                        matches!(interns.str(*name), Some("offset" | "arith_offset"))
                            && args.first().and_then(|&a| val_ty(a)).is_some_and(|ty| {
                                is_non_map_elem_ptr(types, ty, active_iter_types)
                            });
                    // `core::mem::swap` / `core::mem::replace` (`typed_swap_nonoverlapping::<T>`)
                    // over a container enum/struct `T` that is NOT directly a native collection or
                    // active iterator uses `nested_clone.map` and object property overwrite without
                    // touching the nested map's baseline fields.
                    let is_container_typed_swap = interns.str(*name)
                        == Some("typed_swap_nonoverlapping")
                        && targs.first().is_some_and(|&ty| {
                            !is_direct_map_or_iter(types, ty, active_iter_types)
                        });
                    if !is_const_meta && !is_container_ptr_offset && !is_container_typed_swap {
                        for &arg in args {
                            if let Some(ty) = val_ty(arg) {
                                disqualify_all_maps(ty, memo, audit);
                            }
                        }
                        for &ty in targs {
                            disqualify_all_maps(ty, memo, audit);
                        }
                        if let Some(ty) = res_ty {
                            disqualify_all_maps(ty, memo, audit);
                        }
                    }
                }
                OpKind::Host { payload, args, .. } => {
                    if !is_opaque_closure_host_payload(interns, payload) {
                        for &arg in args {
                            if let Some(ty) = val_ty(arg) {
                                disqualify_all_maps(ty, memo, audit);
                                disqualify_all_boxes(ty, memo, audit);
                            }
                        }
                        if let Some(ty) = res_ty {
                            disqualify_all_maps(ty, memo, audit);
                            disqualify_all_boxes(ty, memo, audit);
                        }
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if semantic.is_host() {
                        let is_opaque_closure_host = semantic
                            .host_payload()
                            .is_some_and(|p| is_opaque_closure_host_payload(interns, p));
                        if !is_opaque_closure_host {
                            for &arg in args {
                                if let Some(ty) = val_ty(arg) {
                                    disqualify_all_maps(ty, memo, audit);
                                    disqualify_all_boxes(ty, memo, audit);
                                }
                            }
                            if let Some(ty) = res_ty {
                                disqualify_all_maps(ty, memo, audit);
                                disqualify_all_boxes(ty, memo, audit);
                            }
                            if repr_debug() && audit.disqualified_maps.len() > before_op.len() {
                                log_disqualify(
                                    "HostCall",
                                    item_name,
                                    &before_op,
                                    audit,
                                    active_maps,
                                );
                            }
                        }
                        continue;
                    }
                    match callee {
                        RCallee::Direct { link_name, .. } => {
                            let target_info = interns
                                .str(*link_name)
                                .and_then(|s| supported_map_items.get(s))
                                .copied();
                            let call_op = target_info.map(|i| (i.map_ty, i.op)).or_else(|| {
                                let CallSemantic::Standard(std_op) = semantic else {
                                    return None;
                                };
                                if let Some(op) = btree_map_op_of(*std_op) {
                                    let raw = if op == MapOp::New {
                                        res_ty?
                                    } else {
                                        val_ty(*args.first()?)?
                                    };
                                    let (_, map_ty) = map::deref_collection_kind(types, raw)?;
                                    Some((map_ty, CollectionItemOp::Basic(op)))
                                } else if std_op.is_btree_map_direct_op() {
                                    let raw = val_ty(*args.first()?)?;
                                    let (_, map_ty) = map::deref_collection_kind(types, raw)?;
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
                                        val_ty(*args.first()?)?
                                    };
                                    let map_ty = deref_iter_map(types, iter_ty, active_iter_types)?;
                                    Some((map_ty, CollectionItemOp::BTreeOrdered(*std_op)))
                                } else {
                                    None
                                }
                            });
                            if let Some((map_ty, op_kind)) = call_op {
                                if matches!(
                                    op_kind,
                                    CollectionItemOp::Basic(
                                        MapOp::GetMut
                                            | MapOp::Entry
                                            | MapOp::IterMut
                                            | MapOp::ValuesMut
                                    )
                                ) {
                                    audit.maps_with_get_mut.insert(map_ty);
                                } else if op_kind == CollectionItemOp::Basic(MapOp::Get)
                                    && active_maps.contains(&map_ty)
                                {
                                    if let Some(res) = op.result {
                                        let uses =
                                            lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                                        if !get_result_is_identity_free(func, uses, res) {
                                            audit.maps_with_get_identity.insert(map_ty);
                                        }
                                    }
                                }
                            } else if interns.str(*link_name).is_none() {
                                for &arg in args {
                                    if let Some(ty) = val_ty(arg) {
                                        disqualify_all_maps(ty, memo, audit);
                                    }
                                }
                                if let Some(ty) = res_ty {
                                    disqualify_all_maps(ty, memo, audit);
                                }
                            }
                        }
                        RCallee::Nop => {}
                        RCallee::Virtual { receiver, .. } => {
                            let trait_audited = virtual_receiver_principal(types, *receiver)
                                .is_some_and(|trait_def| {
                                    audited_traits.contains(&trait_def)
                                        && !unaudited_traits.contains(&trait_def)
                                });
                            if !trait_audited {
                                for &arg in args {
                                    if let Some(ty) = val_ty(arg) {
                                        disqualify_all_maps(ty, memo, audit);
                                    }
                                }
                                if let Some(ty) = res_ty {
                                    disqualify_all_maps(ty, memo, audit);
                                }
                            }
                        }
                        RCallee::Indirect { .. }
                        | RCallee::Runtime { .. }
                        | RCallee::Foreign { .. } => {
                            for &arg in args {
                                if let Some(ty) = val_ty(arg) {
                                    disqualify_all_maps(ty, memo, audit);
                                }
                            }
                            if let Some(ty) = res_ty {
                                disqualify_all_maps(ty, memo, audit);
                            }
                        }
                    }
                }
                _ => {}
            }
            if repr_debug() && audit.disqualified_maps.len() > before_op.len() {
                let op_tag = match &op.kind {
                    OpKind::Const(_) => "Const",
                    OpKind::Copy(_) => "Copy",
                    OpKind::Deref(_) => "Deref",
                    OpKind::Repeat { .. } => "Repeat",
                    OpKind::Aggregate { .. } => "Aggregate",
                    OpKind::Field { .. } => "Field",
                    OpKind::SetField { .. } => "SetField",
                    OpKind::BorrowView { .. } => "BorrowView",
                    OpKind::Drop { .. } => "Drop",
                    OpKind::StoreThrough { .. } => "StoreThrough",
                    OpKind::RawView { .. } => "RawView",
                    OpKind::Cast { .. } => "Cast",
                    OpKind::Intrinsic { name, .. } => interns.str(*name).unwrap_or("Intrinsic"),
                    OpKind::Host { .. } => "Host",
                    OpKind::Call { .. } => "Call",
                    _ => "Other",
                };
                log_disqualify(op_tag, item_name, &before_op, audit, active_maps);
            }
        }
    }
}

/// True if `ty` is a slice reference/raw-pointer (`&[T]`, `&mut [T]`, `*const [T]`, `*mut [T]`)
/// whose element `T` is NOT itself a native collection or active iterator.
fn is_slice_or_elem_non_map_ptr(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
) -> bool {
    let peeled = types.peeled(ty);
    let pointee = match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            types.peeled(*pointee)
        }
        _ => return false,
    };
    let elem = match types.get(pointee).map(|d| &d.kind) {
        Some(TypeKind::Slice(e)) => types.peeled(*e),
        _ => return false,
    };
    !is_direct_map_or_iter(types, elem, active_iter_types)
}

/// True if `ty` is a raw pointer / reference to a sized container `T` that is NOT directly a
/// native collection or active iterator.
fn is_non_map_elem_ptr(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
) -> bool {
    let peeled = types.peeled(ty);
    let pointee = match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            types.peeled(*pointee)
        }
        _ => return false,
    };
    !is_direct_map_or_iter(types, pointee, active_iter_types)
}

fn is_direct_map_or_iter(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
) -> bool {
    let peeled = types.peeled(ty);
    map::collection_kind_of(types, ty).is_some() || active_iter_types.contains_key(&peeled)
}

fn unwrap_seq_and_maybe_uninit(types: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..4 {
        ty = types.peeled(ty);
        match types.get(ty).map(|d| &d.kind) {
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
    types.peeled(ty)
}

fn ptr_pointee(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let p = types.peeled(ty);
    match types.get(p).map(|d| &d.kind)? {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            Some(types.peeled(*pointee))
        }
        _ => None,
    }
}

fn virtual_receiver_principal(types: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let mut cur = types.peeled(ty);
    for _ in 0..4 {
        let desc = types.get(cur)?;
        match &desc.kind {
            TypeKind::Dynamic { principal, .. } => return *principal,
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                cur = types.peeled(*pointee);
            }
            TypeKind::Adt { args, .. } if desc.candidate() == RepresentationCandidate::Box => {
                cur = types.peeled(*args.first()?);
            }
            _ => return None,
        }
    }
    None
}

/// True if `from` -> `to` is a non-type-punning pointer/ref cast between `T` and `T` or between
/// `[T]`/`[T; N]`/`MaybeUninit<T>` and `T`, where `T` is NOT directly a native collection or
/// active iterator.
fn is_harmless_container_ptr_cast(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
) -> bool {
    let (Some(a), Some(b)) = (ptr_pointee(types, from), ptr_pointee(types, to)) else {
        return false;
    };
    let ea = unwrap_seq_and_maybe_uninit(types, a);
    let eb = unwrap_seq_and_maybe_uninit(types, b);
    ea == eb && !is_direct_map_or_iter(types, ea, active_iter_types)
}

/// Inside `alloc::raw_vec`, casting between `*mut u8`/`*mut [u8]` and `*mut T` allocates/deallocates
/// backing storage without inspecting any nested native collection fields inside `T`.
fn is_alloc_u8_container_ptr_cast(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
) -> bool {
    let (Some(a), Some(b)) = (ptr_pointee(types, from), ptr_pointee(types, to)) else {
        return false;
    };
    let ea = unwrap_seq_and_maybe_uninit(types, a);
    let eb = unwrap_seq_and_maybe_uninit(types, b);
    let is_u8 = |ty: TypeId| types.byte_element(ty);
    (is_u8(ea) && !is_direct_map_or_iter(types, eb, active_iter_types))
        || (is_u8(eb) && !is_direct_map_or_iter(types, ea, active_iter_types))
}

/// Host callback / task / try markers only capture a Rust closure environment behind an opaque JS
/// arrow invoking the audited Rust body and drop glue; JS never inspects or marshals captured
/// fields.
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
                )
            )
    )
}

fn is_transparent_unwrap_step(types: &TypeTable, unpeeled_ty: TypeId, field_ty: TypeId) -> bool {
    let peeled = types.peeled(unpeeled_ty);
    unpeeled_ty != peeled && types.peeled(field_ty) == peeled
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
                let peeled = types.peeled(cur_ty);
                let Some(desc) = types.get(peeled) else {
                    return false;
                };
                match &desc.kind {
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                        cur_ty = *pointee;
                    }
                    TypeKind::Adt { args, .. }
                        if desc.candidate() == RepresentationCandidate::Box =>
                    {
                        let Some(&pointee) = args.first() else {
                            return false;
                        };
                        cur_ty = pointee;
                    }
                    _ => return false,
                }
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                let peeled = types.peeled(cur_ty);
                match types.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                        cur_ty = *element;
                    }
                    _ => return false,
                }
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
                        mires_object::jir::types::EnumRepr::NullNiche { .. }
                            | mires_object::jir::types::EnumRepr::SentinelNiche { .. }
                            | mires_object::jir::types::EnumRepr::ErrBox { .. }
                            | mires_object::jir::types::EnumRepr::Number { .. }
                    )
                ),
                _ => false,
            }
        }
        Proj::Index(_) | Proj::ConstantIndex { .. } => {
            let peeled = types.peeled(cur_ty);
            matches!(
                types.get(peeled).map(|d| &d.kind),
                Some(TypeKind::Array { .. } | TypeKind::Slice(_))
            )
        }
        _ => false,
    }
}

/// Checks if a projection path steps `Proj::Field` directly into a native collection or active
/// iterator struct (allowing transparent/newtype wrapper unwraps such as `Copied<Keys>.it`).
fn check_path_field_into_map(
    types: &TypeTable,
    mut ty: TypeId,
    path: &[Proj],
    active_iter_types: &BTreeMap<TypeId, TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    for step in path {
        if let Proj::Field { ty: field_ty, .. } = step {
            if types.is_zst(*field_ty) || is_transparent_unwrap_step(types, ty, *field_ty) {
                ty = *field_ty;
                continue;
            }
            if let Some((_, map_ty)) = map::collection_kind_of(types, ty) {
                disqualified.insert(map_ty);
                return;
            }
            let peeled = types.peeled(ty);
            if let Some(&map_ty) = active_iter_types.get(&peeled) {
                disqualified.insert(map_ty);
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
            Proj::Deref => match desc.kind {
                TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                    ty = pointee;
                }
                TypeKind::Adt { ref args, .. }
                    if desc.candidate() == RepresentationCandidate::Box =>
                {
                    let Some(&pointee) = args.first() else {
                        return;
                    };
                    ty = pointee;
                }
                _ => return,
            },
            Proj::Field { .. } => unreachable!(),
            Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                match desc.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => ty = element,
                    _ => return,
                }
            }
            Proj::Downcast { .. } => {}
        }
    }
}

fn decline_label(decline: SemanticDecline) -> String {
    let code = match decline {
        SemanticDecline::ElementHasOwnDrop => "legality.element-has-own-drop",
        SemanticDecline::ElementDropRequired => "legality.element-drop-required",
        SemanticDecline::ZeroSizedElement => "legality.zero-sized",
        SemanticDecline::UnknownElementLayout | SemanticDecline::UnknownLayout => {
            "legality.unknown-layout"
        }
        _ => "legality.unsupported-shape",
    };
    format!("{code} {}", decline.reason())
}

fn plan_box_drops(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    default_allocator: bool,
    audit: &TypeAudit,
    outcome: &mut ReprOutcome,
) {
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(fn_semantic), Some(fn_signature), Some(interns)) = (
            item.jir.semantic(),
            item.jir.fn_signature(),
            item.jir.interns(),
        ) else {
            continue;
        };
        let BodySemantic::DropGlue { ty: dropped, .. } = fn_semantic else {
            continue;
        };
        let Some(desc) = interns.types.get(dropped) else {
            continue;
        };
        if desc.candidate() != RepresentationCandidate::Box {
            continue;
        }
        outcome.block.candidates += 1;
        let subject = format!("{}/box-drop", name.as_str());
        let alternatives = ReprChoice::alternatives("native-box");
        let items = BTreeSet::from([name.clone()]);

        if !default_allocator {
            outcome.block.decisions.push(
                ReprChoice::Baseline(
                    "legality.custom-allocator non-default global allocator".to_owned(),
                )
                .into_decision(subject, "box", alternatives, items),
            );
            continue;
        }
        if audit
            .disqualified_boxes
            .contains(&interns.types.peeled(dropped))
        {
            outcome.block.decisions.push(
                ReprChoice::Baseline(
                    "legality.raw-provenance Box observed via raw pointer or host boundary"
                        .to_owned(),
                )
                .into_decision(subject, "box", alternatives, items),
            );
            continue;
        }

        let probe_cx = LowerCx {
            semantic: fn_semantic,
            sig: fn_signature,
            table: &interns.types,
            interns,
            element_glue: None,
            native_string_enabled: cx.heap.native_string_enabled,
            native_vec_enabled: cx.heap.native_vec_enabled,
            fat_str: cx.heap.fat_str,
        };
        let pointee_drop = match semantic_ops::drop::required_box_pointee_drop(&probe_cx) {
            Ok(drop_ty) => drop_ty,
            Err(decline) => {
                outcome.block.decisions.push(
                    ReprChoice::Baseline(decline_label(decline)).into_decision(
                        subject,
                        "box",
                        alternatives,
                        items,
                    ),
                );
                continue;
            }
        };
        let element_glue: Option<JsName> = match pointee_drop {
            Some(ty) => match cx.drop_glue.get(&ty) {
                Some(glue) => Some(JsName::new(glue.clone())),
                None => {
                    outcome.block.decisions.push(
                        ReprChoice::Baseline(decline_label(SemanticDecline::ElementDropRequired))
                            .into_decision(subject, "box", alternatives, items),
                    );
                    continue;
                }
            },
            None => None,
        };

        let lcx = LowerCx {
            semantic: fn_semantic,
            sig: fn_signature,
            table: &interns.types,
            interns,
            element_glue: element_glue.as_ref(),
            native_string_enabled: cx.heap.native_string_enabled,
            native_vec_enabled: cx.heap.native_vec_enabled,
            fat_str: cx.heap.fat_str,
        };
        let rewrite = match semantic_ops::rewrite(&lcx, &[Carrier::NativeBox]) {
            Ok(rewrite) => rewrite,
            Err(decline) => {
                outcome.block.decisions.push(
                    ReprChoice::Baseline(decline_label(decline)).into_decision(
                        subject,
                        "box",
                        alternatives,
                        items,
                    ),
                );
                continue;
            }
        };

        outcome.block.legal += 1;
        outcome.block.planned += 1;
        outcome.block.cost_positive += 1;
        outcome.block.committed += 1;
        outcome
            .block
            .decisions
            .push(ReprChoice::Native("native-box").into_decision(
                subject,
                "box",
                alternatives,
                items,
            ));
        outcome.touched.insert(name.clone());
        outcome.bodies.insert(
            name.clone(),
            NativeBody {
                parameters: rewrite.parameters,
                statements: rewrite.statements,
            },
        );
    }
}

fn op_needs_preserved_key(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::BTreeMapIter
            | StandardOperation::BTreeMapKeys
            | StandardOperation::BTreeMapIntoIter
    ) || (op.is_btree_map_iter_method()
        && !matches!(
            op,
            StandardOperation::BTreeMapValuesNext
                | StandardOperation::BTreeMapValuesNextBack
                | StandardOperation::BTreeMapValuesSizeHint
                | StandardOperation::BTreeMapValuesLen
                | StandardOperation::BTreeMapValuesClone
                | StandardOperation::BTreeMapValuesDefault
        ))
}

fn op_yields_value_ref(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::BTreeMapIter
            | StandardOperation::BTreeMapIterNext
            | StandardOperation::BTreeMapIterNextBack
            | StandardOperation::BTreeMapValues
            | StandardOperation::BTreeMapValuesNext
            | StandardOperation::BTreeMapValuesNextBack
    )
}

fn map_has_owned_heap_key(
    table: &BTreeMap<JsName, LinkItem>,
    map_ty: TypeId,
    items_for_map: &[JsName],
    allow_byte_or_u16_vec: bool,
) -> bool {
    for name in items_for_map {
        let Some(interns) = table.get(name).and_then(|item| item.jir.interns()) else {
            continue;
        };
        if let Some(desc) = interns.types.get(map_ty) {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                if let Some(&k_ty) = args.first() {
                    return interns
                        .types
                        .get(interns.types.peeled(k_ty))
                        .is_some_and(|k| {
                            if k.allocator() != AllocatorIdentity::Global || k.layout.has_own_drop()
                            {
                                return false;
                            }
                            if k.candidate() == RepresentationCandidate::String {
                                return true;
                            }
                            if allow_byte_or_u16_vec
                                && k.candidate() == RepresentationCandidate::Vec
                            {
                                if let TypeKind::Adt { args: vec_args, .. } = &k.kind {
                                    return vec_args.first().is_some_and(|&elem| {
                                        matches!(
                                            interns
                                                .types
                                                .get(interns.types.peeled(elem))
                                                .map(|d| &d.kind),
                                            Some(TypeKind::Integer {
                                                signed: false,
                                                width: mires_object::jir::types::IntWidth::W8
                                                    | mires_object::jir::types::IntWidth::W16,
                                            })
                                        )
                                    });
                                }
                            }
                            false
                        });
                }
            }
        }
    }
    false
}

fn hash_op_needs_preserved_key(op: CollectionItemOp) -> bool {
    matches!(
        op,
        CollectionItemOp::Basic(
            MapOp::Iter
                | MapOp::IterMut
                | MapOp::Keys
                | MapOp::IntoIter
                | MapOp::IntoKeys
                | MapOp::GetKeyValue
                | MapOp::RemoveEntry
        ) | CollectionItemOp::HashAux(
            HashAuxOp::OccupiedKey
                | HashAuxOp::OccupiedRemoveEntry
                | HashAuxOp::VacantKey
                | HashAuxOp::VacantIntoKey
                | HashAuxOp::IterNext(
                    HashIterFamily::MapIter
                        | HashIterFamily::MapIterMut
                        | HashIterFamily::MapKeys
                        | HashIterFamily::MapIntoIter
                        | HashIterFamily::MapIntoKeys
                )
        )
    )
}

struct ValidatedMapRewrites {
    bodies: Vec<(JsName, NativeBody)>,
    ssa_bodies: Vec<(JsName, VerifiedFunc<PreAbi>)>,
    noop_drops: Vec<JsName>,
    tier1: Option<Tier1Layout>,
    inline_ops: Vec<(JsName, MapInlineOp)>,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "collection validation reads linker tables, iterator drop glues, audit flags, and repr context across all MapOp variants"
)]
fn validate_collection_items(
    table: &BTreeMap<JsName, LinkItem>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    items_for_map: &[JsName],
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    into_iter_drop_glues: &BTreeSet<JsName>,
    audit: &TypeAudit,
    element_glue: Option<&JsName>,
    cx: &ReprCx<'_>,
) -> Result<ValidatedMapRewrites, String> {
    let bstr = true;
    let needs_key = match kind {
        NativeCollectionKind::BTreeMap => items_for_map.iter().any(|name| {
            into_iter_drop_glues.contains(name)
                || supported_map_items.get(name).is_some_and(|info| {
                    matches!(info.op, CollectionItemOp::BTreeOrdered(op) if op_needs_preserved_key(op))
                })
        }),
        NativeCollectionKind::StdHashMap => items_for_map.iter().any(|name| {
            supported_map_items
                .get(name)
                .is_some_and(|info| hash_op_needs_preserved_key(info.op))
        }),
        NativeCollectionKind::StdHashSet | NativeCollectionKind::HostHashMap => false,
    };
    let preserve_key = needs_key
        && map_has_owned_heap_key(
            table,
            map_ty,
            items_for_map,
            kind == NativeCollectionKind::StdHashMap,
        );
    let map_cfg = MapLowerConfig { bstr, preserve_key };

    let has_value_ref_iter = items_for_map.iter().any(|name| {
        supported_map_items
            .get(name)
            .is_some_and(|info| match info.op {
                CollectionItemOp::BTreeOrdered(op) => op_yields_value_ref(op),
                CollectionItemOp::Basic(
                    MapOp::Iter
                    | MapOp::IterMut
                    | MapOp::Values
                    | MapOp::ValuesMut
                    | MapOp::GetKeyValue
                    | MapOp::Entry,
                ) => kind != NativeCollectionKind::StdHashSet,
                CollectionItemOp::HashAux(
                    HashAuxOp::OccupiedGet
                    | HashAuxOp::OccupiedGetMut
                    | HashAuxOp::OccupiedIntoMut
                    | HashAuxOp::VacantInsert
                    | HashAuxOp::IterNext(
                        HashIterFamily::MapIter
                        | HashIterFamily::MapIterMut
                        | HashIterFamily::MapValues
                        | HashIterFamily::MapValuesMut
                        | HashIterFamily::HostIter,
                    ),
                ) => true,
                _ => false,
            })
    });
    let has_get_mut = audit.maps_with_get_mut.contains(&map_ty)
        || items_for_map.iter().any(|name| {
            supported_map_items.get(name).is_some_and(|info| {
                matches!(
                    info.op,
                    CollectionItemOp::Basic(
                        MapOp::GetMut | MapOp::Entry | MapOp::IterMut | MapOp::ValuesMut
                    ) | CollectionItemOp::HashAux(
                        HashAuxOp::OccupiedGetMut
                            | HashAuxOp::OccupiedIntoMut
                            | HashAuxOp::OccupiedInsert
                            | HashAuxOp::VacantInsert
                            | HashAuxOp::VacantInsertEntry
                    )
                )
            })
        });
    let iter_snapshot = items_for_map.iter().any(|name| {
        supported_map_items.get(name).is_some_and(|info| {
            matches!(info.op, CollectionItemOp::HashAux(HashAuxOp::IterClone(_)))
        })
    });
    let has_host_iter = kind == NativeCollectionKind::HostHashMap
        && items_for_map.iter().any(|name| {
            supported_map_items.get(name).is_some_and(|info| {
                matches!(
                    info.op,
                    CollectionItemOp::Basic(MapOp::Iter)
                        | CollectionItemOp::HashAux(HashAuxOp::IterNext(HashIterFamily::HostIter))
                )
            })
        });
    let get_identity = audit.maps_with_get_identity.contains(&map_ty);
    let sample_interns = items_for_map
        .iter()
        .filter_map(|name| table.get(name)?.jir.interns())
        .find(|interns| interns.types.get(map_ty).is_some());
    let tier1 = if !preserve_key
        && !(kind == NativeCollectionKind::HostHashMap
            && audit.maps_with_inlined_raw_map.contains(&map_ty))
    {
        sample_interns.and_then(|interns| {
            map::classify_tier1_layout(&interns.types, interns, kind, map_ty, has_host_iter)
        })
    } else {
        None
    };
    let unboxed_values = tier1.is_none()
        && !preserve_key
        && !has_get_mut
        && !get_identity
        && !has_value_ref_iter
        && sample_interns.is_some_and(|interns| {
            map::collection_value_ty(&interns.types, kind, map_ty).is_some_and(|raw_v_ty| {
                let peeled = interns.types.peeled(raw_v_ty);
                interns.types.get(peeled).is_some_and(|d| !d.js.is_indirect)
                    && map::value_is_provably_non_undefined(
                        &interns.types,
                        raw_v_ty,
                        cx.heap.fat_str,
                    )
            })
        });
    let opts = MapRewriteOpts {
        unboxed_values,
        tier1,
        iter_snapshot,
    };

    let mut rewrites: Vec<(JsName, NativeBody)> = Vec::with_capacity(items_for_map.len());
    let mut ssa_bodies: Vec<(JsName, VerifiedFunc<PreAbi>)> = Vec::new();
    let mut noop_drops: Vec<JsName> = Vec::new();
    let mut inline_ops: Vec<(JsName, MapInlineOp)> = Vec::new();
    for name in items_for_map {
        let Some(item) = table.get(name) else {
            return Err("legality.missing-item missing collection item".to_owned());
        };
        let (Some(fn_semantic), Some(fn_signature), Some(interns)) = (
            item.jir.semantic(),
            item.jir.fn_signature(),
            item.jir.interns(),
        ) else {
            return Err("legality.missing-jir missing JIR body".to_owned());
        };
        let Some(info) = supported_map_items.get(name) else {
            return Err("legality.missing-item unclassified collection item".to_owned());
        };
        if let Some(desc) = interns.types.get(map_ty) {
            let abi_ok = desc.abi() == NominalAbi::Rust
                || (kind == NativeCollectionKind::HostHashMap
                    && desc.abi() == NominalAbi::Transparent);
            if !abi_ok
                || (kind == NativeCollectionKind::BTreeMap
                    && desc.allocator() != AllocatorIdentity::Global)
                || desc.boundary() != PinnedBoundary::None
                || !desc.layout.is_sized()
                || desc.layout.is_zst()
            {
                return Err(decline_label(SemanticDecline::WrongNativeType(
                    semantic_ops::SignatureSlot::Argument(0),
                )));
            }
        }
        let semantic = if into_iter_drop_glues.contains(name) {
            BodySemantic::Standard(StandardOperation::BTreeMapIntoIterDrop)
        } else {
            fn_semantic
        };
        let lcx = LowerCx {
            semantic,
            sig: fn_signature,
            table: &interns.types,
            interns,
            element_glue,
            native_string_enabled: cx.heap.native_string_enabled,
            native_vec_enabled: cx.heap.native_vec_enabled,
            fat_str: cx.heap.fat_str,
        };
        let native_body = match info.op {
            CollectionItemOp::Basic(map_op) if kind == NativeCollectionKind::BTreeMap => {
                match semantic_ops::rewrite_map_with_opts(&lcx, map_cfg, opts.unboxed_values) {
                    Ok(rewrite) => {
                        if map_op == MapOp::Drop && element_glue.is_none() {
                            noop_drops.push(name.clone());
                        }
                        if let Some(ssa_func) = item.jir.body_item_id().and_then(|item_id| {
                            map::try_build_ssa_op(item_id, &lcx, kind, map_op, opts, map_cfg)
                        }) {
                            ssa_bodies.push((name.clone(), ssa_func));
                            continue;
                        }
                        NativeBody {
                            parameters: rewrite.parameters,
                            statements: rewrite.statements,
                        }
                    }
                    Err(decline) => return Err(decline_label(decline)),
                }
            }
            CollectionItemOp::BTreeOrdered(_) if kind == NativeCollectionKind::BTreeMap => {
                match semantic_ops::rewrite_map_with_opts(&lcx, map_cfg, opts.unboxed_values) {
                    Ok(rewrite) => NativeBody {
                        parameters: rewrite.parameters,
                        statements: rewrite.statements,
                    },
                    Err(decline) => return Err(decline_label(decline)),
                }
            }
            CollectionItemOp::Basic(map_op) => {
                match map::rewrite_collection_with_config(&lcx, kind, map_op, opts, map_cfg) {
                    Ok(rewrite) => {
                        if map_op == MapOp::Drop && element_glue.is_none() {
                            noop_drops.push(name.clone());
                        }
                        if map_op == MapOp::Entry {
                            if let Some(meta) =
                                map::classify_entry_meta(&lcx, kind, map_ty, opts, map_cfg)
                            {
                                inline_ops.push((name.clone(), MapInlineOp::Entry(meta)));
                            }
                        } else if let Some(ssa_func) = item.jir.body_item_id().and_then(|item_id| {
                            map::try_build_ssa_op(item_id, &lcx, kind, map_op, opts, map_cfg)
                        }) {
                            ssa_bodies.push((name.clone(), ssa_func));
                            continue;
                        }
                        NativeBody {
                            parameters: rewrite.parameters,
                            statements: rewrite.statements,
                        }
                    }
                    Err(decline) => return Err(decline_label(decline)),
                }
            }
            CollectionItemOp::HashAux(aux_op) => {
                match map::rewrite_hash_aux(&lcx, kind, map_ty, aux_op, opts, map_cfg) {
                    Ok(rewrite) => {
                        if matches!(
                            aux_op,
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
                        ) {
                            inline_ops
                                .push((name.clone(), MapInlineOp::EntryAux { map_ty, op: aux_op }));
                        }
                        NativeBody {
                            parameters: rewrite.parameters,
                            statements: rewrite.statements,
                        }
                    }
                    Err(decline) => return Err(decline_label(decline)),
                }
            }
            CollectionItemOp::BTreeOrdered(_) => {
                return Err(decline_label(SemanticDecline::WrongNativeType(
                    semantic_ops::SignatureSlot::Argument(0),
                )));
            }
        };
        rewrites.push((name.clone(), native_body));
    }
    Ok(ValidatedMapRewrites {
        bodies: rewrites,
        ssa_bodies,
        noop_drops,
        tier1,
        inline_ops,
    })
}

fn commit_collections(
    maps: &BTreeMap<TypeId, MapPlanEntry>,
    iter_to_map: &BTreeMap<TypeId, TypeId>,
    final_map_items: &BTreeMap<TypeId, Vec<JsName>>,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    mut validated_rewrites: BTreeMap<TypeId, ValidatedMapRewrites>,
    outcome: &mut ReprOutcome,
) {
    for (&map_ty, entry) in maps {
        let kind = entry.kind;
        outcome.block.candidates += 1;
        let (prefix, base_native_label) = match kind {
            NativeCollectionKind::BTreeMap => ("btreemap", "native-map"),
            NativeCollectionKind::StdHashMap => ("hashmap", "native-map"),
            NativeCollectionKind::StdHashSet => ("hashset", "native-set"),
            NativeCollectionKind::HostHashMap => ("hostmap", "native-map"),
        };
        let subject = format!("{prefix}:{:032x}", map_ty.0);
        let item_set: BTreeSet<JsName> = final_map_items
            .get(&map_ty)
            .map(|items| items.iter().cloned().collect())
            .unwrap_or_else(|| {
                supported_map_items
                    .iter()
                    .filter(|(_, info)| info.map_ty == map_ty)
                    .map(|(name, _)| name.clone())
                    .collect()
            });

        if entry.is_active() {
            if let Some(validated) = validated_rewrites.remove(&map_ty) {
                let native_label = match (kind, validated.tier1.is_some()) {
                    (NativeCollectionKind::StdHashSet, true) => "native-set-tier1",
                    (_, true) => "native-map-tier1",
                    _ => base_native_label,
                };
                let alternatives = ReprChoice::alternatives(native_label);
                outcome.block.legal += 1;
                outcome.block.planned += 1;
                outcome.block.cost_positive += 1;
                outcome.block.committed += 1;
                outcome.committed_collections.insert(map_ty, kind);
                outcome.committed_native_types.insert(map_ty);
                for (&iter_ty, &owner) in iter_to_map {
                    if owner == map_ty {
                        outcome.committed_native_types.insert(iter_ty);
                    }
                }
                if repr_debug() {
                    eprintln!(
                        "[repr-debug] commit {subject} as {native_label} ({} bodies, {} ssa)",
                        validated.bodies.len(),
                        validated.ssa_bodies.len()
                    );
                }
                outcome
                    .block
                    .decisions
                    .push(ReprChoice::Native(native_label).into_decision(
                        subject,
                        "map",
                        alternatives,
                        item_set,
                    ));
                for (name, body) in validated.bodies {
                    outcome.touched.insert(name.clone());
                    outcome.bodies.insert(name, body);
                }
                for (name, ssa_func) in validated.ssa_bodies {
                    outcome.touched.insert(name.clone());
                    outcome.ssa_bodies.insert(name, ssa_func);
                }
                for name in validated.noop_drops {
                    outcome.noop_drop_glues.insert(name);
                }
                for (name, inline_op) in validated.inline_ops {
                    outcome.map_inline_ops.insert(name, inline_op);
                }
                continue;
            }
        }

        let alternatives = ReprChoice::alternatives(base_native_label);
        let reason = match &entry.state {
            MapPlanState::Declined(reason) => reason.clone(),
            MapPlanState::Candidate | MapPlanState::Active { .. } => {
                "legality.unreachable-map no reachable collection ops".to_owned()
            }
        };
        if repr_debug() {
            eprintln!("[repr-debug] decline {subject}: {reason}");
        }
        outcome
            .block
            .decisions
            .push(ReprChoice::Baseline(reason).into_decision(
                subject,
                "map",
                alternatives,
                item_set,
            ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::heap::HeapPlan;
    use crate::item::Linkage as ItemLinkage;
    use crate::jir::semantic::{DropGlueLoop, FnBody};
    use crate::lower::js::host::DropGlueIndex;
    use crate::opts::Opts;
    use mires_jir_ssa::repr::{FuncBuilder, RTerm, Root};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, DefinitionId, InlineHint, ItemId, Signature,
    };
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor,
        VariantDescriptor,
    };
    use mires_object::object::ItemKind;

    const O: OriginId = OriginId(0);

    fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: is_indirect,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        }
    }

    fn mk_option(interns: &mut Interns, id: u128, payload: TypeId) -> TypeId {
        let none_name = interns.intern_str("None");
        let some_name = interns.intern_str("Some");
        let f0 = interns.intern_str("_0");
        let mut opt = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                args: vec![payload],
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: none_name,
                            fields: Vec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: some_name,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0),
                                ty: payload,
                                offset: 0,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            8,
            true,
        );
        opt.js.enum_repr = Some(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(opt);
        interns.types.set_specialized_enum_repr(
            TypeId(id),
            mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
        );
        TypeId(id)
    }

    fn mk_ref(interns: &mut Interns, id: u128, pointee: TypeId, mutable: bool) -> TypeId {
        let mut r = mk_desc(id, TypeKind::Reference { pointee, mutable }, 4, false);
        r.js.pointer_form = Some(PointerForm::Slot);
        interns.types.insert(r);
        TypeId(id)
    }

    fn mk_sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: u16::try_from(arguments.len()).unwrap(),
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments,
            result,
        }
    }

    fn mk_item(
        name: &str,
        id_hash: u64,
        interns: &Interns,
        semantic: BodySemantic,
        sig: Signature,
        refs: Vec<&str>,
        root: bool,
    ) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: refs
                .into_iter()
                .map(|r| JsName::new(r.to_owned()))
                .collect(),
            zombies: Vec::new(),
            linkage: if root {
                ItemLinkage::rooted(name.into())
            } else {
                ItemLinkage::internal()
            },
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from(name),
                    Some(ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: id_hash,
                        },
                        instantiation: u128::from(id_hash),
                    }),
                ),
                Body::Function(FnBody {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: id_hash,
                        },
                        instantiation: u128::from(id_hash),
                    },
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic,
                    signature: sig,
                }),
                crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
                std::sync::Arc::new(interns.clone()),
            ),
        }
    }

    struct MapPlanFixture {
        interns: Interns,
        unit: TypeId,
        usize_ty: TypeId,
        str_ty: TypeId,
        u64_ty: TypeId,
        map_ty: TypeId,
        map_ref: TypeId,
        map_mut_ref: TypeId,
        iter_ty: TypeId,
        iter_ref: TypeId,
        iter_mut_ref: TypeId,
        opt_u64: TypeId,
        opt_kv_ref: TypeId,
        size_hint_ty: TypeId,
    }

    fn build_plan_fixture() -> MapPlanFixture {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let usize_ty = TypeId(2);
        let str_ty = TypeId(10);
        let u64_ty = TypeId(11);
        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        let mut s_desc = mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: Vec::new(),
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: Vec::new(),
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            12,
            true,
        );
        s_desc.adt_meta_mut().unwrap().candidate = RepresentationCandidate::String;
        s_desc.adt_meta_mut().unwrap().allocator = AllocatorIdentity::Global;
        s_desc.layout.drop = mires_object::jir::types::DropKind::Structural;
        interns.types.insert(s_desc);
        interns.types.insert(mk_desc(
            11,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W64,
            },
            8,
            false,
        ));
        let str_ref = mk_ref(&mut interns, 12, str_ty, false);
        let u64_ref = mk_ref(&mut interns, 13, u64_ty, false);

        let map_ty = TypeId(15);
        let mut map_desc = mk_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 150,
                },
                args: vec![str_ty, u64_ty],
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: Vec::new(),
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            24,
            true,
        );
        map_desc.adt_meta_mut().unwrap().candidate = RepresentationCandidate::BTreeMap;
        map_desc.adt_meta_mut().unwrap().allocator = AllocatorIdentity::Global;
        interns.types.insert(map_desc);
        let map_ref = mk_ref(&mut interns, 16, map_ty, false);
        let map_mut_ref = mk_ref(&mut interns, 17, map_ty, true);

        let iter_ty = TypeId(20);
        interns.types.insert(mk_desc(
            20,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 200,
                },
                args: vec![str_ty, u64_ty],
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: Vec::new(),
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            16,
            true,
        ));
        let iter_ref = mk_ref(&mut interns, 21, iter_ty, false);
        let iter_mut_ref = mk_ref(&mut interns, 22, iter_ty, true);

        let kv_ref = TypeId(30);
        interns.types.insert(mk_desc(
            30,
            TypeKind::Tuple(vec![str_ref, u64_ref]),
            8,
            true,
        ));
        let opt_u64 = mk_option(&mut interns, 40, u64_ty);
        let opt_kv_ref = mk_option(&mut interns, 41, kv_ref);
        let opt_usize = mk_option(&mut interns, 42, usize_ty);
        let size_hint_ty = TypeId(43);
        interns.types.insert(mk_desc(
            43,
            TypeKind::Tuple(vec![usize_ty, opt_usize]),
            8,
            true,
        ));

        MapPlanFixture {
            interns,
            unit,
            usize_ty,
            str_ty,
            u64_ty,
            map_ty,
            map_ref,
            map_mut_ref,
            iter_ty,
            iter_ref,
            iter_mut_ref,
            opt_u64,
            opt_kv_ref,
            size_hint_ty,
        }
    }

    struct TestProgram {
        table: BTreeMap<JsName, LinkItem>,
        funcs: BTreeMap<JsName, Result<Func, Decline>>,
        live: BTreeSet<JsName>,
    }

    fn build_base_program(f: &MapPlanFixture, extra_root_ref: Option<&str>) -> TestProgram {
        let mut root_refs = vec![
            "m_new",
            "m_insert",
            "m_iter",
            "it_next",
            "it_size_hint",
            "it_len",
            "m_clone",
            "m_drop",
        ];
        if let Some(extra) = extra_root_ref {
            root_refs.push(extra);
        }
        let root_sig = mk_sig(vec![], f.unit);
        let mut root_b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            root_sig.clone(),
        );
        root_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &f.interns,
                BodySemantic::Ordinary,
                root_sig,
                root_refs,
                true,
            ),
            mk_item(
                "m_new",
                2,
                &f.interns,
                BodySemantic::Standard(StandardOperation::BTreeMapNew),
                mk_sig(vec![], f.map_ty),
                vec![],
                false,
            ),
            mk_item(
                "m_insert",
                3,
                &f.interns,
                BodySemantic::Standard(StandardOperation::BTreeMapInsert),
                mk_sig(vec![f.map_mut_ref, f.str_ty, f.u64_ty], f.opt_u64),
                vec![],
                false,
            ),
            mk_item(
                "m_iter",
                4,
                &f.interns,
                BodySemantic::Standard(StandardOperation::BTreeMapIter),
                mk_sig(vec![f.map_ref], f.iter_ty),
                vec![],
                false,
            ),
            mk_item(
                "it_next",
                5,
                &f.interns,
                BodySemantic::Standard(StandardOperation::BTreeMapIterNext),
                mk_sig(vec![f.iter_mut_ref], f.opt_kv_ref),
                vec![],
                false,
            ),
            mk_item(
                "it_size_hint",
                6,
                &f.interns,
                BodySemantic::Standard(StandardOperation::BTreeMapIterSizeHint),
                mk_sig(vec![f.iter_ref], f.size_hint_ty),
                vec![],
                false,
            ),
            mk_item(
                "it_len",
                7,
                &f.interns,
                BodySemantic::Standard(StandardOperation::BTreeMapIterLen),
                mk_sig(vec![f.iter_ref], f.usize_ty),
                vec![],
                false,
            ),
            mk_item(
                "m_clone",
                8,
                &f.interns,
                BodySemantic::Standard(StandardOperation::BTreeMapClone),
                mk_sig(vec![f.map_ref], f.map_ty),
                vec![],
                false,
            ),
            mk_item(
                "m_drop",
                9,
                &f.interns,
                BodySemantic::DropGlue {
                    ty: f.map_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![f.map_mut_ref], f.unit),
                vec![],
                false,
            ),
        ];

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(root_b.finish()));
        TestProgram { table, funcs, live }
    }

    #[test]
    fn ordered_btree_map_commits_under_bstr_and_declines_under_utf16_or_fat_str() {
        let f = build_plan_fixture();
        let prog = build_base_program(&f, None);
        let drop_glue = DropGlueIndex::default();

        // 1. Under js-str=bytes + native_string_enabled + !fat_str: commits all 8 items!
        let heap = HeapPlan {
            native_string_enabled: true,
            fat_str: false,
            ..HeapPlan::default()
        };
        let opts_bstr = Opts::default();
        let cx_ok = ReprCx {
            opts: &opts_bstr,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let out_ok = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx_ok);
        assert!(
            out_ok.has_native_map(),
            "ordered BTreeMap<String, u64> must commit under bstr"
        );
        for name in ["m_new", "m_insert", "m_drop"] {
            assert!(
                out_ok
                    .ssa_bodies
                    .contains_key(&JsName::new(name.to_owned())),
                "expected SSA native map body for {name}"
            );
        }
        for name in ["m_iter", "it_next", "it_size_hint", "it_len", "m_clone"] {
            assert!(
                out_ok.bodies.contains_key(&JsName::new(name.to_owned())),
                "expected native body for {name}"
            );
        }
        let insert_func = &out_ok.ssa_bodies[&JsName::new("m_insert".to_owned())];
        let has_preserve_insert = insert_func.blocks.iter().any(|b| {
            b.plain_ops.iter().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::NativeMap(m)
                        if m.meta.preserve_key
                            && matches!(
                                &m.action,
                                mires_jir_ssa::repr::NativeMapAction::Insert { key, .. }
                                    if key.preserve_orig.is_some()
                            )
                )
            })
        });
        assert!(
            has_preserve_insert,
            "ordered OwnedString map SSA insert must set preserve_key and preserve_orig"
        );

        // 2. Under fat_str = true: declines cleanly!
        let heap_fat = HeapPlan {
            native_string_enabled: false,
            fat_str: true,
            ..HeapPlan::default()
        };
        let cx_fat = ReprCx {
            opts: &opts_bstr,
            drop_glue: &drop_glue,
            heap: &heap_fat,
        };
        let out_fat = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx_fat);
        assert!(!out_fat.has_native_map());
        assert!(out_fat.bodies.is_empty());
    }

    #[test]
    fn unsupported_op_on_btree_map_iter_disqualifies_owning_map() {
        let f = build_plan_fixture();
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan {
            native_string_enabled: true,
            ..HeapPlan::default()
        };
        let opts = Opts::default();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };

        let run_case = |label: &str, bad_sig: Signature, build_bad: &dyn Fn(&mut FuncBuilder)| {
            let mut prog = build_base_program(&f, Some("bad_iter_user"));
            let bad_item = mk_item(
                "bad_iter_user",
                99,
                &f.interns,
                BodySemantic::Ordinary,
                bad_sig.clone(),
                vec![],
                false,
            );
            let mut b = FuncBuilder::new(bad_item.jir.body().unwrap().item(), bad_sig);
            build_bad(&mut b);
            prog.live.insert(bad_item.name.clone());
            prog.table.insert(bad_item.name.clone(), bad_item);
            prog.funcs
                .insert(JsName::new("bad_iter_user".to_owned()), Ok(b.finish()));

            let out = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx);
            assert!(
                !out.has_native_map() && out.bodies.is_empty(),
                "case `{label}` must disqualify owning BTreeMap and rewrite 0 items"
            );
        };

        // 1. Field read on Iter
        run_case("field_on_iter", mk_sig(vec![f.iter_ref], f.unit), &|b| {
            let p = b.param(f.iter_ref, O);
            let _ = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: p,
                    variant: None,
                    field: 0,
                },
                f.usize_ty,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        });

        // 2. OpKind::Copy on Iter
        run_case("copy_iter", mk_sig(vec![f.iter_ty], f.unit), &|b| {
            let p = b.param(f.iter_ty, O);
            let _ = b.op(FuncBuilder::ENTRY, OpKind::Copy(p), f.iter_ty, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        });

        // 3. Aggregate constructing baseline Iter (e.g. from CustomAlloc BTreeMap::iter or IterMut::iter)
        run_case("aggregate_iter", mk_sig(vec![], f.iter_ty), &|b| {
            let it = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: f.iter_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![],
                },
                f.iter_ty,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(it)));
        });

        // 4. Direct StoreThrough on &mut Iter (non-member overwrite)
        run_case(
            "store_through_iter",
            mk_sig(vec![f.iter_mut_ref, f.iter_ty], f.unit),
            &|b| {
                let ptr = b.param(f.iter_mut_ref, O);
                let v = b.param(f.iter_ty, O);
                b.effect(FuncBuilder::ENTRY, OpKind::StoreThrough { ptr, v }, O);
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );

        // 5. RawView on Iter
        run_case("raw_view_iter", mk_sig(vec![f.iter_ty], f.unit), &|b| {
            let p = b.param(f.iter_ty, O);
            let _ = b.op(
                FuncBuilder::ENTRY,
                OpKind::RawView {
                    root: Root::Value(p),
                    path: vec![],
                    mutable: false,
                },
                f.iter_ref,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        });

        // 6. Control: indirect call with Iter
        let mut f_sig = mk_sig(vec![f.iter_ref], f.unit);
        f_sig.abi.parameters = 1;
        run_case("indirect_call_iter", f_sig, &|b| {
            let p = b.param(f.iter_ref, O);
            let fn_val = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Unit),
                f.unit,
                O,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Indirect {
                        function: fn_val,
                        signature: f.iter_ref,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        });
        // 7. Direct non-member StoreThrough on &mut BTreeMap
        run_case(
            "store_through_map",
            mk_sig(vec![f.map_mut_ref, f.map_ty], f.unit),
            &|b| {
                let ptr = b.param(f.map_mut_ref, O);
                let v = b.param(f.map_ty, O);
                b.effect(FuncBuilder::ENTRY, OpKind::StoreThrough { ptr, v }, O);
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );

        // 8. Multi-store Cell<BTreeMap> (count > 1)
        run_case(
            "multistore_cell_map",
            mk_sig(vec![f.map_ty, f.map_ty], f.unit),
            &|b| {
                let m0 = b.param(f.map_ty, O);
                let m1 = b.param(f.map_ty, O);
                let cell = b.cell(f.map_ty, false, O);
                b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: m0 }, O);
                b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: m1 }, O);
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );

        // 9. Direct field read on &BTreeMap
        run_case("field_on_map", mk_sig(vec![f.map_ref], f.unit), &|b| {
            let mp = b.param(f.map_ref, O);
            let _ = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: mp,
                    variant: None,
                    field: 0,
                },
                f.usize_ty,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        });
    }

    #[test]
    fn audit_type_memo_iter_maps_and_contains_match_unmemoized_walks() {
        let mut f = build_plan_fixture();
        let f_next = f.interns.intern_str("next");
        let f_it = f.interns.intern_str("it");
        let s_node = f.interns.intern_str("Node");
        let s_wrap = f.interns.intern_str("Wrap");
        let s_phantom = f.interns.intern_str("PhantomIter");

        // Cyclic non-iter struct: `Node { next: *const Node }`
        let node_ty = TypeId(100);
        let node_ptr = TypeId(101);
        f.interns.types.insert(mk_desc(
            101,
            TypeKind::RawPointer {
                pointee: node_ty,
                mutable: false,
            },
            4,
            false,
        ));
        f.interns.types.insert(mk_desc(
            100,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1000,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f_next),
                        ty: node_ptr,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            4,
            true,
        ));

        // By-value wrapper containing `iter_ty`
        let by_val_wrap = TypeId(102);
        f.interns.types.insert(mk_desc(
            102,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1002,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_wrap,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f_it),
                        ty: f.iter_ty,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            16,
            true,
        ));

        // ZST phantom carrying `iter_ty` only in `Adt::args` (WithAdtArgs finds it, ByValue does not)
        let phantom_iter = TypeId(103);
        let mut phantom_desc = mk_desc(
            103,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1003,
                },
                args: vec![f.iter_ty],
                kind: AdtKind::Struct {
                    name: s_phantom,
                    fields: Vec::new(),
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            0,
            false,
        );
        phantom_desc.layout = LayoutFacts::zst();
        f.interns.types.insert(phantom_desc);

        // Pair `(Node, ByValWrap)`: first branch is false, second branch is true.
        let pair_ty = TypeId(104);
        f.interns.types.insert(mk_desc(
            104,
            TypeKind::Tuple(vec![node_ty, by_val_wrap]),
            20,
            true,
        ));

        let active_iters = BTreeMap::from([(f.iter_ty, f.map_ty)]);
        let table = &f.interns.types;
        let mut memo = AuditTypeMemo::default();

        // `contains_iter_map` must match unmemoized `TypeWalk::ByValue` across repeated/mixed queries.
        for ty in [
            pair_ty,
            node_ty,
            f.iter_ref,
            phantom_iter,
            by_val_wrap,
            pair_ty,
            node_ty,
        ] {
            let mut expected = false;
            table.visit_types(ty, TypeWalk::ByValue, &mut |cur| {
                if active_iters.contains_key(&table.peeled(cur)) {
                    expected = true;
                }
            });
            assert_eq!(
                memo.contains_iter_map(table, ty, &active_iters),
                expected,
                "contains_iter_map mismatch for {ty:?}"
            );
        }

        // `collect_iter_maps_by_value` must NOT follow pointers or `Adt::args`.
        let mut by_val_out = BTreeSet::new();
        memo.collect_iter_maps_by_value(table, node_ty, &active_iters, &mut by_val_out);
        memo.collect_iter_maps_by_value(table, f.iter_ref, &active_iters, &mut by_val_out);
        memo.collect_iter_maps_by_value(table, phantom_iter, &active_iters, &mut by_val_out);
        assert!(by_val_out.is_empty());
        memo.collect_iter_maps_by_value(table, pair_ty, &active_iters, &mut by_val_out);
        assert_eq!(by_val_out, BTreeSet::from([f.map_ty]));

        // `collect_iter_maps_with_adt_args` matches `TypeTable::visit_types(WithAdtArgs)` including ZST `Adt::args`.
        let mut with_args_out = BTreeSet::new();
        memo.collect_iter_maps_with_adt_args(table, node_ty, &active_iters, &mut with_args_out);
        assert!(with_args_out.is_empty());
        memo.collect_iter_maps_with_adt_args(
            table,
            phantom_iter,
            &active_iters,
            &mut with_args_out,
        );
        assert_eq!(with_args_out, BTreeSet::from([f.map_ty]));
    }
}
