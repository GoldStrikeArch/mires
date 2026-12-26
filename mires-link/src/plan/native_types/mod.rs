//! Replacing a collection's representation requires compatible operations for
//! every reachable use of that type, including iterators and drop glue.
//! Box deallocation can be elided only when its effects are unobservable.
//! Destructors on the pointee must still run.

#![deny(clippy::wildcard_enum_match_arm)]

mod audit;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{
    Carrier, Func, Op, OpKind, PreAbi, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use mires_jsast::jsast;
use mires_object::item::AllocatorProvider;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BodySemantic, CallSemantic, ConstTree, DropGlue, StandardOperation,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, NominalAbi, PinnedBoundary, RepresentationCandidate,
    TypeId, TypeKind, TypeTable,
};

use crate::item::{JsName, LinkItem};
use crate::link::compile::{ReprBlock, ReprDecision};
use crate::lower::semantic_ops::map::{
    self, HashAuxOp, HashIterFamily, JsMapIterMode, JsMapValueMode, MapInlineOp, MapOp, MapProofs,
    MapStorage, NativeCollectionKind, Tier1Layout,
};
use crate::lower::semantic_ops::{self, LowerCx, MapLowerConfig, SemanticDecline};
use crate::lower::StrWireRepr;
use crate::ptr_key::TypeTableKey;

pub(crate) use self::audit::TypeAudit;
use self::audit::{
    audit_reachable_items, prove_map_extensions, user_reachable_excluding_maps, FuncUses,
};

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

impl NativeBody {
    /// Returns `true` when this replacement body executes zero reads or writes of any parameter,
    /// global, or Rust representation (an empty no-op body or an unconditional constant-Error
    /// trap such as `Utf16StrPlan`'s unreachable fallback stub).
    pub(crate) fn is_inert_stub(&self) -> bool {
        self.statements.is_empty()
            || matches!(
                self.statements.as_slice(),
                [jsast::Stmt::Throw(jsast::Expr::New(callee, args))]
                    if matches!(callee.as_ref(), jsast::Expr::Ident(c) if c == "Error")
                        && args.iter().all(|a| matches!(
                            a,
                            jsast::ArgOrElem::Value(
                                jsast::Expr::Str(_)
                                    | jsast::Expr::Num(_)
                                    | jsast::Expr::Bool(_)
                                    | jsast::Expr::Null
                                    | jsast::Expr::Undefined
                            )
                        ))
            )
    }
}

/// Everything the whole-type planner decided. `bodies` and `touched` are empty unless applied.
#[derive(Clone, Debug, Default)]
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
    /// Committed per-collection `(MapStorage, MapLowerConfig)` decisions from this planning
    /// pass, used to keep post-Phase-O re-planning consistent with any `OpKind::NativeMap` ops
    /// already inlined into callers during Phase O.
    pub(crate) committed_map_configs: BTreeMap<TypeId, (MapStorage, MapLowerConfig)>,
    /// Committed per-collection [`MapProofs`] (pure custom `BuildHasher` and verified derived
    /// newtype keys) preserved across post-Phase-O re-planning once Phase O prunes dead trait
    /// items.
    pub(crate) committed_map_proofs: BTreeMap<TypeId, MapProofs>,
    /// Every collection, iterator, `Rc`/`Arc`, and `RefCell`/`Ref`/`RefMut` `TypeId` whose runtime
    /// representation was committed to a native JS carrier, so Phase B2 `abi_flat` never expands
    /// their baseline Rust struct fields.
    pub committed_native_types: BTreeSet<TypeId>,
    /// Committed native map iterator and entry `TypeId`s whose runtime JS objects use native
    /// cursor shapes (`{ a, i, e }`, `{ a, i }`, `{ it, n }`, `{ m, i }`) rather than baseline
    /// Rust fields, so `value::clone_struct_inline` clones them via `shallow_clone`.
    pub committed_iter_types: BTreeSet<TypeId>,
    /// Committed `Rc`/`Arc` (`rcfree` and `rc_counted`) and `RefCell`/`Ref`/`RefMut` (`cell_form`)
    /// `TypeId`s.
    pub committed_rc_cell_types: BTreeSet<TypeId>,
    /// Committed `Rc`/`Arc` (`rcfree` ONLY — never `rc_counted` or `RefCell`/`Mutex`/`RwLock`)
    /// `TypeId`s.
    pub committed_rcfree_types: BTreeSet<TypeId>,
    /// Committed `Rc`/`Arc` (`rc_counted` / `GcBox1`: `{ $rc, v }`) `TypeId`s.
    pub committed_rc_counted_types: BTreeSet<TypeId>,
    /// Committed no-op drop glues (`DropGlue(Rc/Arc)`, `RcDrop`, `DropGlue(Ref/RefMut)`, and
    /// drop-free `DropGlue(RefCell)`) seeded into `opt::prune_drops`.
    pub noop_drop_glues: BTreeSet<JsName>,
    /// Direct call-site inline lowering metadata for committed `rcfree` / `cell_form` operations.
    pub rc_cell_ops: BTreeMap<JsName, crate::plan::rc_cell::RcCellInlineOp>,
    /// Direct call-site lowering metadata for committed `StdHashMap::entry` + `OccupiedEntry` /
    /// `VacantEntry` methods, enabling Phase C zero-alloc non-escaping `entry()` scalarization.
    pub map_inline_ops: BTreeMap<JsName, MapInlineOp>,
    /// Committed `WithHasher` (arg 0) / `WithCapacityAndHasher` (arg 1) callees whose hasher
    /// argument is completely ignored by native JS `Map`/`Set` lowering.
    pub discarding_hasher_callees: BTreeMap<JsName, usize>,
    /// Reachable authenticated `RandomState::{new, default}` constructors eligible for dead/
    /// discarded-only elimination after native `HashMap`/`HashSet` commitment.
    pub authenticated_random_state_ctors: BTreeSet<JsName>,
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

    /// Returns `true` when `new_repr` preserves every `rcfree`, `rc_counted`, no-op drop,
    /// native-type, and collection-lowering config committed in `self` so post-Phase-O re-planning
    /// cannot contradict `OpKind::NativeMap` ops or pruned drops already baked into callers during
    /// Phase O.
    pub(crate) fn is_compatible_post_o_upgrade(&self, new_repr: &Self) -> bool {
        self.committed_rcfree_types
            .is_subset(&new_repr.committed_rcfree_types)
            && self.committed_rc_counted_types.iter().all(|ty| {
                new_repr.committed_rc_counted_types.contains(ty)
                    || new_repr.committed_rcfree_types.contains(ty)
            })
            && self.noop_drop_glues.is_subset(&new_repr.noop_drop_glues)
            && self
                .committed_native_types
                .is_subset(&new_repr.committed_native_types)
            && self
                .committed_map_configs
                .iter()
                .all(|(ty, prev)| new_repr.committed_map_configs.get(ty) == Some(prev))
            && self
                .committed_map_proofs
                .iter()
                .all(|(ty, prev)| new_repr.committed_map_proofs.get(ty) == Some(prev))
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
            committed_map_configs: BTreeMap::new(),
            committed_map_proofs: BTreeMap::new(),
            committed_native_types: BTreeSet::new(),
            committed_iter_types: BTreeSet::new(),
            committed_rc_cell_types: BTreeSet::new(),
            committed_rcfree_types: BTreeSet::new(),
            committed_rc_counted_types: BTreeSet::new(),
            noop_drop_glues: BTreeSet::new(),
            rc_cell_ops: BTreeMap::new(),
            map_inline_ops: BTreeMap::new(),
            discarding_hasher_callees: BTreeMap::new(),
            authenticated_random_state_ctors: BTreeSet::new(),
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
    /// Present for auxiliary iterator / `OccupiedEntry` / `VacantEntry` methods and their
    /// `DropGlue`s, whose full owning collection set lives in `CollectionIndex::iter_to_maps`.
    aux_ty: Option<TypeId>,
    op: CollectionItemOp,
}

impl SupportedMapItem {
    fn is_active_in(
        self,
        active_maps: &BTreeSet<TypeId>,
        active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    ) -> bool {
        match self.aux_ty {
            Some(aux) => active_iter_types.contains_key(&aux),
            None => active_maps.contains(&self.map_ty),
        }
    }
}

/// Indexed collection and auxiliary (`Entry` handle / iterator) items discovered across `live`.
struct CollectionIndex {
    /// Every supported collection method, `DropGlue(collection)`, auxiliary Entry/iterator method,
    /// and `DropGlue(IntoIter / VacantEntry)` item mapped to its owning collection `TypeId` and op.
    supported_map_items: BTreeMap<JsName, SupportedMapItem>,
    /// Single unified state table for every candidate collection `TypeId` observed across `live`.
    maps: BTreeMap<TypeId, MapPlanEntry>,
    /// Unpeeled auxiliary `TypeId` (`BTreeMap` iters, `OccupiedEntry`, `VacantEntry`, hash/host
    /// iters) mapped to all owning candidate collection `TypeId`s sharing the same role and kind.
    /// Keyed by unpeeled `TypeId` so transparent wrappers (`Keys`, `Values`, `hash_set::Iter`)
    /// stay distinct from their shared inner `hash_map::Iter` type.
    /// Note: `Entry<'a, K, V>` itself is NOT listed here because user code legitimately inspects
    /// its discriminant and variant payloads.
    iter_to_maps: BTreeMap<TypeId, BTreeSet<TypeId>>,
    /// Peeled `TypeId` corresponding to each unpeeled `aux_ty` in `iter_to_maps`.
    aux_peeled: BTreeMap<TypeId, TypeId>,
    /// `DropGlue(IntoIter)` items for `BTreeMap` whose body lowers as `BTreeMapIntoIterDrop`.
    into_iter_drop_glues: BTreeSet<JsName>,
}

fn hash_iter_family_for(kind: NativeCollectionKind, op: MapOp) -> Option<HashIterFamily> {
    match (kind, op) {
        (NativeCollectionKind::HostHashMap, MapOp::Iter) => Some(HashIterFamily::HostIter),
        (NativeCollectionKind::HostHashMap, MapOp::IterMut) => Some(HashIterFamily::HostIterMut),
        (NativeCollectionKind::HostHashMap, MapOp::Keys) => Some(HashIterFamily::HostKeys),
        (NativeCollectionKind::HostHashMap, MapOp::Values) => Some(HashIterFamily::MapValues),
        (NativeCollectionKind::HostHashMap, MapOp::ValuesMut) => Some(HashIterFamily::MapValuesMut),
        (NativeCollectionKind::HostHashMap, MapOp::IntoIter) => Some(HashIterFamily::MapIntoIter),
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
            Some("Occupied") => occ = Some(field.ty),
            Some("Vacant") => vac = Some(field.ty),
            _ => {}
        }
    }
    Some((occ?, vac?))
}

fn classify_hash_aux_item(
    item: &LinkItem,
    interns: &Interns,
    body: crate::item::BodyRef<'_>,
    iter_to_maps: &BTreeMap<TypeId, BTreeSet<TypeId>>,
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
    let aux_ty = if let TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } =
        table.get(table.peeled(raw_ty))?.kind
    {
        pointee
    } else {
        raw_ty
    };
    let owners = iter_to_maps.get(&aux_ty)?;
    let map_ty = *owners.iter().next()?;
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
            // `BTreeMap` `OccupiedEntry::remove` / `remove_entry` inline to `OccupiedEntry::remove_kv(self) -> (K, V)`.
            ("remove_kv", 1)
                if kind == NativeCollectionKind::BTreeMap
                    && matches!(
                        table.get(table.peeled(sig.result)).map(|d| &d.kind),
                        Some(TypeKind::Tuple(elems)) if elems.len() == 2
                    ) =>
            {
                HashAuxOp::OccupiedRemoveEntry
            }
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
        aux_ty: Some(aux_ty),
        op: CollectionItemOp::HashAux(aux_op),
    })
}

fn record_collection_aux_types(
    info: SupportedMapItem,
    body_ref: crate::item::BodyRef<'_>,
    interns: &Interns,
    iter_owners: &mut BTreeMap<TypeId, BTreeSet<TypeId>>,
    aux_role_candidates: &mut BTreeMap<TypeId, BTreeSet<AuxTypeRole>>,
    aux_peeled: &mut BTreeMap<TypeId, TypeId>,
    btree_into_iter_tys: &mut BTreeSet<TypeId>,
) {
    let Some(sig) = body_ref.fn_signature() else {
        return;
    };
    let mut record = |aux_ty: TypeId, role: AuxTypeRole| {
        aux_peeled
            .entry(aux_ty)
            .or_insert_with(|| interns.types.peeled(aux_ty));
        iter_owners.entry(aux_ty).or_default().insert(info.map_ty);
        aux_role_candidates.entry(aux_ty).or_default().insert(role);
    };
    if info.kind == NativeCollectionKind::BTreeMap {
        let is_global = interns
            .types
            .get(info.map_ty)
            .is_some_and(|d| d.allocator() == AllocatorIdentity::Global);
        if !is_global {
            return;
        }
        if let Some(BodySemantic::Standard(op)) = body_ref.semantic() {
            if op.is_btree_map_iter_producer() {
                record(sig.result, AuxTypeRole::BTreeIter);
                if op == StandardOperation::BTreeMapIntoIter {
                    btree_into_iter_tys.insert(sig.result);
                }
            }
        } else if info.op == CollectionItemOp::Basic(MapOp::Entry) {
            if let Some((occ_ty, vac_ty)) =
                extract_entry_inner_types(&interns.types, interns, sig.result)
            {
                record(occ_ty, AuxTypeRole::OccupiedEntry);
                record(vac_ty, AuxTypeRole::VacantEntry);
            }
        }
        return;
    }
    if let CollectionItemOp::Basic(op) = info.op {
        if op == MapOp::Entry {
            if let Some((occ_ty, vac_ty)) =
                extract_entry_inner_types(&interns.types, interns, sig.result)
            {
                record(occ_ty, AuxTypeRole::OccupiedEntry);
                record(vac_ty, AuxTypeRole::VacantEntry);
            }
        } else if let Some(family) = hash_iter_family_for(info.kind, op) {
            record(sig.result, AuxTypeRole::HashIter(family));
        }
    }
}

fn index_collection_items(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> CollectionIndex {
    let mut supported_map_items: BTreeMap<JsName, SupportedMapItem> = BTreeMap::new();
    let mut maps: BTreeMap<TypeId, MapPlanEntry> = BTreeMap::new();
    let mut iter_owners: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut aux_role_candidates: BTreeMap<TypeId, BTreeSet<AuxTypeRole>> = BTreeMap::new();
    let mut aux_peeled: BTreeMap<TypeId, TypeId> = BTreeMap::new();
    let mut btree_into_iter_tys: BTreeSet<TypeId> = BTreeSet::new();

    // Pass 1: index direct collection methods and `DropGlue(collection)` items, and record
    // unpeeled auxiliary iterator / `OccupiedEntry` / `VacantEntry` types produced by each map.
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
            record_collection_aux_types(
                info,
                body_ref,
                interns,
                &mut iter_owners,
                &mut aux_role_candidates,
                &mut aux_peeled,
                &mut btree_into_iter_tys,
            );
        }
    }

    let mut iter_to_maps: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut aux_roles: BTreeMap<TypeId, AuxTypeRole> = BTreeMap::new();
    for (aux_ty, owners) in iter_owners {
        let roles = aux_role_candidates.get(&aux_ty);
        let single_role = roles
            .filter(|r| r.len() == 1)
            .and_then(|r| r.iter().next().copied());
        let same_kind = owners
            .iter()
            .next()
            .and_then(|first| maps.get(first).map(|e| e.kind))
            .is_some_and(|first_kind| {
                owners
                    .iter()
                    .all(|o| maps.get(o).is_some_and(|e| e.kind == first_kind))
            });
        if same_kind {
            if let Some(role) = single_role {
                iter_to_maps.insert(aux_ty, owners);
                aux_roles.insert(aux_ty, role);
                continue;
            }
        }
        for owner in owners {
            if let Some(entry) = maps.get_mut(&owner) {
                entry.decline(
                    "legality.order-or-escape collection iterator or entry shared by incompatible map types"
                        .to_owned(),
                );
            }
        }
    }

    // Pass 2: attach `btree_map` iterators, `hash_map`/`hash_set`/`HostHashMap`/`BTreeMap`
    // Entry/iterator methods, and their `DropGlue` items to their owning collection set.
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
                    if let Some(owners) = iter_to_maps.get(&iter_ty) {
                        if aux_roles.get(&iter_ty) == Some(&AuxTypeRole::BTreeIter) {
                            let map_ty = *owners.iter().next().expect("non-empty owners");
                            supported_map_items.insert(
                                name.clone(),
                                SupportedMapItem {
                                    kind: NativeCollectionKind::BTreeMap,
                                    map_ty,
                                    aux_ty: Some(iter_ty),
                                    op: CollectionItemOp::BTreeOrdered(op),
                                },
                            );
                        }
                    }
                }
            }
            BodySemantic::DropGlue { ty: dropped, .. } => {
                if let Some(owners) = iter_to_maps.get(&dropped) {
                    let Some(&role) = aux_roles.get(&dropped) else {
                        continue;
                    };
                    let map_ty = *owners.iter().next().expect("non-empty owners");
                    let Some(kind) = maps.get(&map_ty).map(|m| m.kind) else {
                        continue;
                    };
                    match role {
                        AuxTypeRole::BTreeIter if btree_into_iter_tys.contains(&dropped) => {
                            supported_map_items.insert(
                                name.clone(),
                                SupportedMapItem {
                                    kind: NativeCollectionKind::BTreeMap,
                                    map_ty,
                                    aux_ty: Some(dropped),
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
                                    aux_ty: Some(dropped),
                                    op: CollectionItemOp::HashAux(HashAuxOp::VacantDrop),
                                },
                            );
                        }
                        AuxTypeRole::OccupiedEntry if kind == NativeCollectionKind::HostHashMap => {
                            // `mires::collections::map::OccupiedEntry` owns `key: K` just like
                            // `VacantEntry`, so dropping an unused `OccupiedEntry` with a drop key
                            // (`String`) routes through the same trivially-nonthrowing key drop.
                            supported_map_items.insert(
                                name.clone(),
                                SupportedMapItem {
                                    kind,
                                    map_ty,
                                    aux_ty: Some(dropped),
                                    op: CollectionItemOp::HashAux(HashAuxOp::VacantDrop),
                                },
                            );
                        }
                        AuxTypeRole::HashIter(
                            family @ (HashIterFamily::MapIntoIter
                            | HashIterFamily::MapIntoKeys
                            | HashIterFamily::MapIntoValues
                            | HashIterFamily::SetIntoIter),
                        ) => {
                            supported_map_items.insert(
                                name.clone(),
                                SupportedMapItem {
                                    kind,
                                    map_ty,
                                    aux_ty: Some(dropped),
                                    op: CollectionItemOp::HashAux(HashAuxOp::IterDrop(family)),
                                },
                            );
                        }
                        AuxTypeRole::BTreeIter
                        | AuxTypeRole::OccupiedEntry
                        | AuxTypeRole::HashIter(
                            HashIterFamily::MapIter
                            | HashIterFamily::MapIterMut
                            | HashIterFamily::MapKeys
                            | HashIterFamily::MapValues
                            | HashIterFamily::MapValuesMut
                            | HashIterFamily::SetIter
                            | HashIterFamily::HostIter
                            | HashIterFamily::HostIterMut
                            | HashIterFamily::HostKeys,
                        ) => {}
                    }
                }
            }
            BodySemantic::Ordinary => {
                if let Some(info) = classify_hash_aux_item(
                    item,
                    interns,
                    body_ref,
                    &iter_to_maps,
                    &aux_roles,
                    &maps,
                ) {
                    supported_map_items.insert(name.clone(), info);
                }
            }
            BodySemantic::Standard(_)
            | BodySemantic::PanicImpl
            | BodySemantic::JsExport
            | BodySemantic::JsExportOut
            | BodySemantic::JsMarshalToJs
            | BodySemantic::JsMarshalFromJs
            | BodySemantic::JsCodecToJs
            | BodySemantic::JsCodecFromJs
            | BodySemantic::StdContainerDrop
            | BodySemantic::JsExportUnchecked => {}
        }
    }

    CollectionIndex {
        supported_map_items,
        maps,
        iter_to_maps,
        aux_peeled,
        into_iter_drop_glues,
    }
}

fn repr_debug() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::env::knob_enabled(crate::env::EnvKnob::ReprDebug))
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
    plan_and_commit_with_locked(table, funcs, live, cx, None, None, None, None)
}

/// Like [`plan_and_commit`], reusing per-function audit results from `ram_cache` on warm builds.
pub(crate) fn plan_and_commit_cached<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> ReprOutcome {
    plan_and_commit_with_locked(table, funcs, live, cx, None, None, ram_cache, digests)
}

/// Post-Phase-O re-planning entry point that pins already-committed collection lowering configs
/// (`unboxed_values`, `tier1`, `preserve_key`, `iter_snapshot`) to `prev` so un-inlined methods
/// and `NativeBody` rewrites stay 100% representation-identical with `OpKind::NativeMap` ops
/// already inlined into callers during Phase O.
pub(crate) fn plan_and_commit_post_o<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    prev: &ReprOutcome,
) -> ReprOutcome {
    plan_and_commit_post_o_cached(table, funcs, live, cx, prev, None, None)
}

/// Like [`plan_and_commit_post_o`], reusing per-function audit results from `ram_cache`.
pub(crate) fn plan_and_commit_post_o_cached<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    prev: &ReprOutcome,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> ReprOutcome {
    plan_and_commit_with_locked(
        table,
        funcs,
        live,
        cx,
        Some(&prev.committed_map_configs),
        Some(&prev.committed_map_proofs),
        ram_cache,
        digests,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal native_types driver threads tables, locked post-O configs, and optional daemon cache"
)]
fn plan_and_commit_with_locked<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    locked_map_configs: Option<&BTreeMap<TypeId, (MapStorage, MapLowerConfig)>>,
    locked_map_proofs: Option<&BTreeMap<TypeId, MapProofs>>,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> ReprOutcome {
    let empty_excluded = BTreeMap::new();
    let (outcome1, rc_only_bodies1, has_declined_maps1) = run_plan_and_commit_once(
        table,
        funcs,
        live,
        cx,
        locked_map_configs,
        locked_map_proofs,
        &empty_excluded,
        ram_cache,
        digests,
    );

    // Joint `rc_cell` + `native_types` pass-2 refinement: when `rc_cell` replaced `Rc::drop` /
    // `Weak::drop` / `RefCell` methods in pass 1 and at least one candidate map was declined,
    // re-run once treating those replaced `rc_cell` bodies as opaque native bodies (still
    // following all `native_body_idents` they invoke). Commit pass 2 ONLY if strictly more maps
    // commit, pass-1 compatibility holds, and every assumed `rc_cell` body remains replaced in
    // pass 2 with a subset of the assumed identifier calls (fail closed back to pass 1 otherwise).
    if has_declined_maps1 && !rc_only_bodies1.is_empty() {
        let (outcome2, rc_only_bodies2, _) = run_plan_and_commit_once(
            table,
            funcs,
            live,
            cx,
            locked_map_configs,
            locked_map_proofs,
            &rc_only_bodies1,
            ram_cache,
            digests,
        );
        let rc_assumptions_verified = outcome2.committed_collections.len()
            > outcome1.committed_collections.len()
            && outcome1.is_compatible_post_o_upgrade(&outcome2)
            && rc_only_bodies1.iter().all(|(name, assumed_body)| {
                rc_only_bodies2.get(name).is_some_and(|actual_body| {
                    let assumed_idents = crate::analysis::reach::native_body_idents(assumed_body);
                    crate::analysis::reach::native_body_idents(actual_body)
                        .is_subset(&assumed_idents)
                })
            });
        if rc_assumptions_verified {
            return outcome2;
        }
    }

    outcome1
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single-pass whole-type native-container planning fixpoint and commitment pipeline"
)]
fn run_plan_and_commit_once<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    locked_map_configs: Option<&BTreeMap<TypeId, (MapStorage, MapLowerConfig)>>,
    locked_map_proofs: Option<&BTreeMap<TypeId, MapProofs>>,
    excluded_replaced_bodies: &BTreeMap<JsName, NativeBody>,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> (ReprOutcome, BTreeMap<JsName, NativeBody>, bool) {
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

    // 1a. Prove pure custom `BuildHasher`s and derived-`Eq`/`Hash`/`Borrow` newtype keys,
    //     preserving already-proven post-Phase-O maps whose dead trait methods were pruned.
    let mut map_proofs =
        prove_map_extensions(table, funcs, live, &index.supported_map_items, &index.maps);
    if let Some(prev_proofs) = locked_map_proofs {
        for (&map_ty, prev) in prev_proofs {
            if locked_map_configs.is_some_and(|cfg| cfg.contains_key(&map_ty)) {
                map_proofs.entry(map_ty).or_insert_with(|| prev.clone());
            }
        }
    }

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
    let vtable_map = crate::analysis::byte_views::build_vtable_ref_map(table);
    let (final_audit, final_map_items, final_groups, validated_rewrites) = loop {
        let active_maps: BTreeSet<TypeId> = index
            .maps
            .iter()
            .filter_map(|(&ty, entry)| entry.is_active().then_some(ty))
            .collect();
        let active_iter_types: BTreeMap<TypeId, BTreeSet<TypeId>> = index
            .iter_to_maps
            .iter()
            .filter_map(|(&iter_ty, owners)| {
                let active_owners: BTreeSet<TypeId> = owners
                    .iter()
                    .copied()
                    .filter(|o| active_maps.contains(o))
                    .collect();
                (!active_owners.is_empty()).then_some((iter_ty, active_owners))
            })
            .collect();
        let reachable = user_reachable_excluding_maps(
            table,
            funcs,
            live,
            &vtable_map,
            cx,
            &index.supported_map_items,
            &index.maps,
            &index.iter_to_maps,
            excluded_replaced_bodies,
        );
        let audit = audit_reachable_items(
            table,
            funcs,
            &reachable,
            cx.heap,
            &index.supported_map_items,
            &active_maps,
            &active_iter_types,
            excluded_replaced_bodies,
            ram_cache,
            digests,
        );

        let mut direct_map_items: BTreeMap<TypeId, Vec<JsName>> = BTreeMap::new();
        let mut reachable_aux_items: BTreeMap<TypeId, Vec<JsName>> = BTreeMap::new();
        for name in &reachable {
            if let Some(info) = index.supported_map_items.get(name) {
                match info.aux_ty {
                    Some(aux_ty) => reachable_aux_items
                        .entry(aux_ty)
                        .or_default()
                        .push(name.clone()),
                    None => direct_map_items
                        .entry(info.map_ty)
                        .or_default()
                        .push(name.clone()),
                }
            }
        }

        let live_declined_maps: BTreeSet<TypeId> = index
            .maps
            .iter()
            .filter_map(|(&m, entry)| {
                (!entry.is_active()
                    && (direct_map_items.contains_key(&m) || audit.disqualified_maps.contains(&m)))
                .then_some(m)
            })
            .collect();

        let mut demoted = false;
        for &map_ty in &active_maps {
            let entry = index.maps.get_mut(&map_ty).expect("active map exists");
            if audit.disqualified_maps.contains(&map_ty) {
                entry.decline(
                    "legality.order-or-escape collection observed by unsupported operation or escape"
                        .to_owned(),
                );
                demoted = true;
            } else if !direct_map_items.contains_key(&map_ty) {
                entry.decline("legality.unreachable-map no reachable collection ops".to_owned());
                demoted = true;
            }
        }

        // Fail closed when an active map shares an `aux_ty` (or a peeled iterator `TypeId`
        // consulted by `lower/js/value.rs`) with a live declined baseline map.
        demoted |= demote_declined_shared_aux_maps(&mut index, &live_declined_maps);
        if demoted {
            continue;
        }

        // Group surviving active maps into connected components via shared auxiliary types and
        // validate each group under one consistent native collection representation.
        let surviving: BTreeSet<TypeId> = index
            .maps
            .iter()
            .filter_map(|(&ty, entry)| entry.is_active().then_some(ty))
            .collect();
        let groups = build_shared_map_groups(&surviving, &index.iter_to_maps);
        let mut map_items: BTreeMap<TypeId, Vec<JsName>> = BTreeMap::new();
        let mut next_rewrites: BTreeMap<TypeId, ValidatedMapRewrites> = BTreeMap::new();
        for group in &groups {
            let canon = *group.iter().next().expect("non-empty map group");
            let kind = index.maps[&canon].kind;
            let first_glue = index.maps[&canon].active_drop_glue().cloned();
            let first_newtype = map_proofs.get(&canon).and_then(|p| p.newtype_key.as_ref());
            let glue_compatible = group.iter().all(|m| {
                let e = &index.maps[m];
                e.kind == kind
                    && e.active_drop_glue().cloned() == first_glue
                    && map_proofs.get(m).and_then(|p| p.newtype_key.as_ref()) == first_newtype
            });
            if !glue_compatible {
                for &m in group {
                    if let Some(entry) = index.maps.get_mut(&m) {
                        entry.decline(
                            "legality.order-or-escape shared iterator or entry maps have incompatible drop glue"
                                .to_owned(),
                        );
                    }
                }
                demoted = true;
                continue;
            }
            let mut items_set: BTreeSet<JsName> = BTreeSet::new();
            for &m in group {
                if let Some(direct) = direct_map_items.get(&m) {
                    items_set.extend(direct.iter().cloned());
                }
            }
            for (&aux_ty, owners) in &index.iter_to_maps {
                if owners.iter().any(|o| group.contains(o)) {
                    if let Some(aux_items) = reachable_aux_items.get(&aux_ty) {
                        items_set.extend(aux_items.iter().cloned());
                    }
                }
            }
            let group_items: Vec<JsName> = items_set.into_iter().collect();
            for &m in group {
                map_items.insert(m, group_items.clone());
            }
            match validate_collection_group_items(
                table,
                group,
                &group_items,
                &index,
                &audit,
                &map_proofs,
                cx,
                locked_map_configs,
            ) {
                Ok(validated) => {
                    next_rewrites.insert(canon, validated);
                }
                Err(reason) => {
                    for &m in group {
                        if let Some(entry) = index.maps.get_mut(&m) {
                            entry.decline(reason.clone());
                        }
                    }
                    demoted = true;
                }
            }
        }

        if !demoted {
            break (audit, map_items, groups, next_rewrites);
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
    let committed_map_configs = commit_collections(
        &index,
        &final_map_items,
        &final_groups,
        validated_rewrites,
        &map_proofs,
        &mut outcome,
    );

    // 5. Plan and commit whole-type `rcfree` (`Rc`/`Arc`) and `cell_form` (`RefCell`).
    let pre_rc_body_keys: BTreeSet<JsName> = outcome.bodies.keys().cloned().collect();
    crate::plan::rc_cell::plan_and_commit(table, funcs, live, cx, default_allocator, &mut outcome);
    let rc_only_bodies: BTreeMap<JsName, NativeBody> = outcome
        .bodies
        .iter()
        .filter(|(k, _)| !pre_rc_body_keys.contains(*k))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    // 5b. Refine committed collection `Drop` / `Clear` / `IterDrop` bodies whose element drop
    //     glue became a no-op once `Rc`/`Arc` payloads committed to `rcfree`.
    refine_drops_after_rcfree(
        table,
        &index,
        &final_map_items,
        &committed_map_configs,
        &map_proofs,
        cx,
        &mut outcome,
    );
    outcome.committed_map_configs = committed_map_configs;

    // 6. Authenticate reachable `RandomState::{new, default}` constructors for dead/discarded
    //    elimination right before post-repr Phase O.
    if cx.opts.is_optimized() {
        outcome.authenticated_random_state_ctors = authenticate_random_state_ctors(table, live);
    }

    outcome.block.applied = outcome.block.committed;
    let has_declined_maps = index.maps.values().any(|entry| !entry.is_active());
    (outcome, rc_only_bodies, has_declined_maps)
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive StandardOperation match required by wildcard_enum_match_arm"
)]
fn btree_map_op_of(op: StandardOperation) -> Option<MapOp> {
    use StandardOperation as S;
    match op {
        S::BTreeMapNew => Some(MapOp::New),
        S::BTreeMapLen => Some(MapOp::Len),
        S::BTreeMapIsEmpty => Some(MapOp::IsEmpty),
        S::BTreeMapClear => Some(MapOp::Clear),
        S::BTreeMapContainsKey => Some(MapOp::ContainsKey),
        S::BTreeMapGet => Some(MapOp::Get),
        S::BTreeMapGetMut => Some(MapOp::GetMut),
        S::BTreeMapInsert => Some(MapOp::Insert),
        S::BTreeMapRemove => Some(MapOp::Remove),
        S::BTreeMapDrop => Some(MapOp::Drop),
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
        | S::RcStrongCount
        | S::RcGetMut
        | S::RcMakeMut
        | S::RcTryUnwrap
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
        | S::RcNew
        | S::RcClone
        | S::RcDeref
        | S::RcDrop
        | S::RefCellNew
        | S::RefCellBorrow
        | S::RefCellBorrowMut
        | S::RefCellIntoInner
        | S::RefCellGetMut
        | S::RefCellReplace
        | S::RefCellRefDeref
        | S::RefCellRefMutDeref
        | S::RefCellRefMutDerefMut
        | S::StrFromUtf16
        | S::StrEncodeUtf16
        | S::EncodeUtf16Next
        | S::EncodeUtf16SizeHint
        | S::EncodeUtf16Count
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16
        | S::MutexNew
        | S::MutexLock
        | S::MutexTryLock
        | S::MutexIntoInner
        | S::MutexGetMut
        | S::MutexIsPoisoned
        | S::MutexClearPoison
        | S::MutexGuardDeref
        | S::MutexGuardDerefMut
        | S::RwLockNew
        | S::RwLockRead
        | S::RwLockTryRead
        | S::RwLockWrite
        | S::RwLockTryWrite
        | S::RwLockIntoInner
        | S::RwLockGetMut
        | S::RwLockIsPoisoned
        | S::RwLockClearPoison
        | S::RwLockReadGuardDeref
        | S::RwLockWriteGuardDeref
        | S::RwLockWriteGuardDerefMut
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
        | S::RcFromVec
        | S::RcFromSliceCopy
        | S::RcFromBox
        | S::RcFromStr
        | S::RcFromString
        | S::RcSameAlloc
        | S::RcPtrEq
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
        | S::ZipNew => None,
    }
}

/// Classifies `ty` as a native collection whose `DropGlue` is semantically identical to dropping
/// the collection itself: either directly, or through zero or more drop-transparent non-union
/// struct wrappers (such as `UnsafeCell<HashMap<K, V, S>>`) that have no own `Drop` impl, preserve
/// `needs_drop()` (excluding `ManuallyDrop`), and have no other fields needing drop.
///
/// Mirrors `lower::semantic_ops::map::classify::drop_glue_collection_kind_of`.
fn drop_glue_collection_kind_of(
    table: &TypeTable,
    mut ty: TypeId,
) -> Option<(NativeCollectionKind, TypeId)> {
    for _ in 0..8 {
        let desc = table.get(ty)?;
        if let Some((kind, found_ty)) = map::collection_kind_of(table, ty) {
            if found_ty == ty {
                return Some((kind, ty));
            }
        }
        let tf = desc.js.transparent?;
        if desc.js.crosses_transparent_union
            || !desc.layout.needs_drop()
            || desc.layout.has_own_drop()
        {
            return None;
        }
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            return None;
        };
        let other_needs_drop = fields.iter_enumerated().any(|(idx, f)| {
            idx != tf.field && table.get(f.ty).is_none_or(|fd| fd.layout.needs_drop())
        });
        if other_needs_drop {
            return None;
        }
        if tf.ty == ty {
            return None;
        }
        ty = tf.ty;
    }
    None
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
            let (kind, map_ty) = drop_glue_collection_kind_of(table, dropped)?;
            return Some(SupportedMapItem {
                kind,
                map_ty,
                aux_ty: None,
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
                aux_ty: None,
                op,
            });
        }
        BodySemantic::Ordinary => {}
        BodySemantic::PanicImpl
        | BodySemantic::JsExport
        | BodySemantic::JsExportOut
        | BodySemantic::JsMarshalToJs
        | BodySemantic::JsMarshalFromJs
        | BodySemantic::JsCodecToJs
        | BodySemantic::JsCodecFromJs
        | BodySemantic::StdContainerDrop
        | BodySemantic::JsExportUnchecked => return None,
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
    // Verify the method belongs to the exact same crate that defines the collection ADT.
    let TypeKind::Adt { def, .. } = &table.get(map_ty)?.kind else {
        return None;
    };
    if def.crate_id != body.item().definition.crate_id {
        return None;
    }

    match kind {
        NativeCollectionKind::BTreeMap => {
            if !owner_path.contains("BTreeMap")
                || !table
                    .get(map_ty)
                    .is_some_and(|d| d.allocator() == AllocatorIdentity::Global)
            {
                return None;
            }
            let op = match (method, args.len()) {
                ("entry", 2) => MapOp::Entry,
                ("get_key_value", 2) => MapOp::GetKeyValue,
                ("remove_entry", 2) => MapOp::RemoveEntry,
                _ => return None,
            };
            Some(SupportedMapItem {
                kind,
                map_ty,
                aux_ty: None,
                op: CollectionItemOp::Basic(op),
            })
        }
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
                        && if op == MapOp::ContainsKey {
                            method == "contains_key"
                        } else if op == MapOp::Insert {
                            args.len() == 3
                        } else {
                            true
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
                        && if op == MapOp::ContainsKey {
                            method == "contains"
                        } else if op == MapOp::Insert {
                            args.len() == 2
                        } else {
                            true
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
                                | MapOp::Entry
                                | MapOp::Iter
                                | MapOp::IterMut
                                | MapOp::Keys
                                | MapOp::Values
                                | MapOp::ValuesMut
                                | MapOp::IntoIter
                                | MapOp::Drop
                        )
                        && if op == MapOp::ContainsKey {
                            method == "contains_key"
                        } else if op == MapOp::Insert {
                            args.len() == 3
                        } else {
                            true
                        }
                }
                NativeCollectionKind::BTreeMap => false,
            };
            valid_for_kind.then_some(SupportedMapItem {
                kind,
                map_ty,
                aux_ty: None,
                op: CollectionItemOp::Basic(op),
            })
        }
    }
}

fn btree_map_iter_ty_of_semantic(
    table: &TypeTable,
    op: StandardOperation,
    sig: &mires_object::jir::semantic::Signature,
) -> Option<TypeId> {
    let raw = if matches!(
        op,
        StandardOperation::BTreeMapIterDefault
            | StandardOperation::BTreeMapKeysDefault
            | StandardOperation::BTreeMapValuesDefault
            | StandardOperation::BTreeMapIntoIterDefault
    ) {
        sig.result
    } else if op.is_btree_map_iter_method() {
        *sig.arguments.first()?
    } else {
        return None;
    };
    let peeled = table.peeled(raw);
    let desc = table.get(peeled)?;
    let target = if let TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } =
        desc.kind
    {
        pointee
    } else {
        raw
    };
    Some(target)
}

fn demote_declined_shared_aux_maps(
    index: &mut CollectionIndex,
    live_declined_maps: &BTreeSet<TypeId>,
) -> bool {
    let mut demoted = false;
    let mut declined_peeled_aux: BTreeSet<TypeId> = BTreeSet::new();
    for (&aux_ty, owners) in &index.iter_to_maps {
        if owners.iter().any(|o| live_declined_maps.contains(o)) {
            if let Some(&p) = index.aux_peeled.get(&aux_ty) {
                declined_peeled_aux.insert(p);
            }
            for &owner in owners {
                if let Some(entry) = index.maps.get_mut(&owner) {
                    if entry.is_active() {
                        entry.decline(
                            "legality.order-or-escape collection iterator or entry shared with declined baseline map"
                                .to_owned(),
                        );
                        demoted = true;
                    }
                }
            }
        }
    }
    if !declined_peeled_aux.is_empty() {
        for (&aux_ty, owners) in &index.iter_to_maps {
            let Some(&p) = index.aux_peeled.get(&aux_ty) else {
                continue;
            };
            if !declined_peeled_aux.contains(&p) {
                continue;
            }
            for &owner in owners {
                if let Some(entry) = index.maps.get_mut(&owner) {
                    if entry.is_active() {
                        entry.decline(
                            "legality.order-or-escape peeled iterator type collides with declined baseline map"
                                .to_owned(),
                        );
                        demoted = true;
                    }
                }
            }
        }
    }
    demoted
}

fn build_shared_map_groups(
    surviving: &BTreeSet<TypeId>,
    iter_to_maps: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> Vec<BTreeSet<TypeId>> {
    let mut adj: BTreeMap<TypeId, BTreeSet<TypeId>> =
        surviving.iter().map(|&m| (m, BTreeSet::new())).collect();
    for owners in iter_to_maps.values() {
        let active_owners: Vec<TypeId> = owners
            .iter()
            .copied()
            .filter(|o| surviving.contains(o))
            .collect();
        if active_owners.len() > 1 {
            let first = active_owners[0];
            for &other in &active_owners[1..] {
                adj.entry(first).or_default().insert(other);
                adj.entry(other).or_default().insert(first);
            }
        }
    }
    let mut seen: BTreeSet<TypeId> = BTreeSet::new();
    let mut groups: Vec<BTreeSet<TypeId>> = Vec::new();
    for &seed in surviving {
        if !seen.insert(seed) {
            continue;
        }
        let mut group = BTreeSet::new();
        let mut stack = vec![seed];
        while let Some(cur) = stack.pop() {
            group.insert(cur);
            if let Some(neighbors) = adj.get(&cur) {
                for &next in neighbors {
                    if seen.insert(next) {
                        stack.push(next);
                    }
                }
            }
        }
        groups.push(group);
    }
    groups
}

fn decline_label(decline: SemanticDecline) -> String {
    let code = match decline {
        SemanticDecline::ElementHasOwnDrop => "legality.element-has-own-drop",
        SemanticDecline::ElementDropRequired => "legality.element-drop-required",
        SemanticDecline::ZeroSizedElement => "legality.zero-sized",
        SemanticDecline::UnknownElementLayout | SemanticDecline::UnknownLayout => {
            "legality.unknown-layout"
        }
        SemanticDecline::NotAStandardOperation
        | SemanticDecline::UnsupportedOperation(_)
        | SemanticDecline::SpreadAbi
        | SemanticDecline::CallerLocationAbi
        | SemanticDecline::ParameterCount { .. }
        | SemanticDecline::SignatureArgumentCount { .. }
        | SemanticDecline::MissingSlot(_)
        | SemanticDecline::MissingType(_)
        | SemanticDecline::WrongReferenceKind(_)
        | SemanticDecline::WrongNativeType(_)
        | SemanticDecline::WrongArgumentType(_)
        | SemanticDecline::WrongCarrier(_)
        | SemanticDecline::WrongReturnType
        | SemanticDecline::UnsupportedPointerWidth(_) => "legality.unsupported-shape",
    };
    format!("{code} {}", decline.reason())
}

/// Coinductively verifies that dropping a `Box<T, Global>` pointee `root_ty` has zero observable
/// side effects on finite Rust ownership trees: every transitively reachable type with
/// `needs_drop()` is either a plain structural ADT/tuple/array/slice without custom `Drop`, a
/// non-disqualified `Box<U, Global>`, a GC-managed `Vec<U, Global>`, or a GC-managed `String`.
fn box_pointee_is_coinductively_drop_free(
    table: &TypeTable,
    root_ty: TypeId,
    default_allocator: bool,
    audit: &TypeAudit,
    heap: &crate::analysis::heap::HeapPlan,
) -> bool {
    if !default_allocator {
        return false;
    }
    let unregistered_no_raw = heap.is_unregistered_typed_heap()
        && !heap.has_vec_from_raw_disqualified()
        && !heap.raw_alloc_reachable();
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root_ty];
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
        if desc.layout.has_own_drop() {
            match desc.candidate() {
                RepresentationCandidate::Box => {
                    let peeled = table.peeled(ty);
                    if desc.abi() != NominalAbi::Rust
                        || desc.allocator() != AllocatorIdentity::Global
                        || desc.boundary() != PinnedBoundary::None
                        || audit.disqualified_boxes.contains(&ty)
                        || audit.disqualified_boxes.contains(&peeled)
                    {
                        return false;
                    }
                    let TypeKind::Adt { args, .. } = &desc.kind else {
                        return false;
                    };
                    let Some(&pointee) = args.first() else {
                        return false;
                    };
                    stack.push(pointee);
                }
                RepresentationCandidate::Vec => {
                    if desc.allocator() != AllocatorIdentity::Global
                        || desc.boundary() != PinnedBoundary::None
                    {
                        return false;
                    }
                    let vec_ok = (heap.native_vec_enabled() && heap.is_native_vec_ty(table, ty))
                        || unregistered_no_raw;
                    if !vec_ok {
                        return false;
                    }
                    let TypeKind::Adt { args, .. } = &desc.kind else {
                        return false;
                    };
                    let Some(&elem) = args.first() else {
                        return false;
                    };
                    stack.push(elem);
                }
                RepresentationCandidate::String => {
                    if desc.boundary() != PinnedBoundary::None {
                        return false;
                    }
                    if !(heap.native_string_enabled() || unregistered_no_raw) {
                        return false;
                    }
                }
                RepresentationCandidate::None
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
                | RepresentationCandidate::RwLockWriteGuard => return false,
            }
            continue;
        }
        // Do NOT peel `table.peeled(ty)` here: enum_repr newtype erasure makes single-field
        // wrappers around `Box<T>` peel transitively to `Box<T>`'s raw pointer `*const T`,
        // skipping `Box<T>`'s `has_own_drop()` and any custom `Drop` inside `T`.
        match &desc.kind {
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => stack.push(*element),
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for field in fields {
                    stack.push(field.ty);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                for variant in variants {
                    for field in &variant.fields {
                        stack.push(field.ty);
                    }
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Opaque => return false,
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::Str
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. } => {}
        }
    }
    true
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
            native_string_enabled: cx.heap.native_string_enabled(),
            native_vec_enabled: cx.heap.native_vec_enabled(),
            str_repr: StrWireRepr::from_fat(cx.heap.fat_str()),
            utf16_str_enabled: cx.heap.utf16_str_enabled(),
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
        let coinductive_noop = pointee_drop.is_some_and(|ty| {
            box_pointee_is_coinductively_drop_free(
                &interns.types,
                ty,
                default_allocator,
                audit,
                cx.heap,
            )
        });
        let element_glue: Option<JsName> = match pointee_drop {
            Some(ty) if coinductive_noop => Some(
                cx.drop_glue
                    .get(&ty)
                    .cloned()
                    .map(JsName::new)
                    .unwrap_or_else(|| name.clone()),
            ),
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
            native_string_enabled: cx.heap.native_string_enabled(),
            native_vec_enabled: cx.heap.native_vec_enabled(),
            str_repr: StrWireRepr::from_fat(cx.heap.fat_str()),
            utf16_str_enabled: cx.heap.utf16_str_enabled(),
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

        let is_noop_drop = pointee_drop.is_none() || coinductive_noop;
        let statements = if is_noop_drop {
            vec![jsast::ret_void()]
        } else {
            rewrite.statements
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
        if is_noop_drop {
            outcome.noop_drop_glues.insert(name.clone());
        }
        outcome.bodies.insert(
            name.clone(),
            NativeBody {
                parameters: rewrite.parameters,
                statements,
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

fn ty_is_owned_heap_key_leaf(types: &TypeTable, ty: TypeId, allow_byte_or_u16_vec: bool) -> bool {
    types.get(ty).is_some_and(|k| {
        if k.allocator() != AllocatorIdentity::Global || k.layout.has_own_drop() {
            return false;
        }
        if k.candidate() == RepresentationCandidate::String {
            return true;
        }
        if allow_byte_or_u16_vec && k.candidate() == RepresentationCandidate::Vec {
            if let TypeKind::Adt { args: vec_args, .. } = &k.kind {
                return vec_args.first().is_some_and(|&elem| {
                    matches!(
                        types.get(elem).map(|d| &d.kind),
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
    })
}

fn map_has_owned_heap_key(
    table: &BTreeMap<JsName, LinkItem>,
    map_ty: TypeId,
    items_for_map: &[JsName],
    allow_byte_or_u16_vec: bool,
    proofs: &MapProofs,
) -> bool {
    for name in items_for_map {
        let Some(interns) = table.get(name).and_then(|item| item.jir.interns()) else {
            continue;
        };
        if let Some(desc) = interns.types.get(map_ty) {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                if let Some(&raw_k_ty) = args.first() {
                    let k_ty = proofs
                        .newtype_key
                        .as_ref()
                        .filter(|nt| nt.outer_ty == raw_k_ty)
                        .map_or(raw_k_ty, |nt| nt.inner_ty);
                    if ty_is_owned_heap_key_leaf(&interns.types, k_ty, allow_byte_or_u16_vec) {
                        return true;
                    }
                    if let Some(TypeKind::Tuple(elems)) = interns.types.get(k_ty).map(|d| &d.kind) {
                        if elems.len() == 2
                            && elems
                                .iter()
                                .any(|&e| ty_is_owned_heap_key_leaf(&interns.types, e, false))
                        {
                            return true;
                        }
                    }
                    return false;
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
    inline_ops: Vec<(JsName, MapInlineOp)>,
    storage: MapStorage,
    cfg: MapLowerConfig,
    discarding_hasher_callees: Vec<(JsName, usize)>,
}

fn op_yields_collection_value_ref(kind: NativeCollectionKind, op: CollectionItemOp) -> bool {
    match op {
        CollectionItemOp::BTreeOrdered(std_op) => op_yields_value_ref(std_op),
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
                | HashIterFamily::HostIter
                | HashIterFamily::HostIterMut,
            ),
        ) => true,
        CollectionItemOp::Basic(
            MapOp::New
            | MapOp::WithCapacity
            | MapOp::WithHasher
            | MapOp::WithCapacityAndHasher
            | MapOp::Clone
            | MapOp::Len
            | MapOp::IsEmpty
            | MapOp::Clear
            | MapOp::ContainsKey
            | MapOp::Get
            | MapOp::GetMut
            | MapOp::Insert
            | MapOp::Remove
            | MapOp::RemoveEntry
            | MapOp::Keys
            | MapOp::IntoIter
            | MapOp::IntoKeys
            | MapOp::IntoValues
            | MapOp::Reserve
            | MapOp::ShrinkToFit
            | MapOp::ShrinkTo
            | MapOp::Drop,
        )
        | CollectionItemOp::HashAux(
            HashAuxOp::OccupiedKey
            | HashAuxOp::OccupiedInsert
            | HashAuxOp::OccupiedRemove
            | HashAuxOp::OccupiedRemoveEntry
            | HashAuxOp::VacantKey
            | HashAuxOp::VacantIntoKey
            | HashAuxOp::VacantInsertEntry
            | HashAuxOp::VacantDrop
            | HashAuxOp::IterNext(
                HashIterFamily::MapKeys
                | HashIterFamily::MapIntoIter
                | HashIterFamily::MapIntoKeys
                | HashIterFamily::MapIntoValues
                | HashIterFamily::SetIter
                | HashIterFamily::SetIntoIter
                | HashIterFamily::HostKeys,
            )
            | HashAuxOp::IterSizeHint(_)
            | HashAuxOp::IterLen(_)
            | HashAuxOp::IterClone(_)
            | HashAuxOp::IterDefault(_)
            | HashAuxOp::IterDrop(_),
        ) => false,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "storage planner combines collection group, audit facts, proofs, and repr context"
)]
fn compute_group_storage(
    table: &BTreeMap<JsName, LinkItem>,
    kind: NativeCollectionKind,
    group: &BTreeSet<TypeId>,
    items_for_group: &[JsName],
    index: &CollectionIndex,
    audit: &TypeAudit,
    map_proofs: &BTreeMap<TypeId, MapProofs>,
    cx: &ReprCx<'_>,
) -> (MapStorage, MapLowerConfig, JsMapIterMode) {
    let default_proofs = MapProofs::default();
    let proofs_for = |m: TypeId| map_proofs.get(&m).unwrap_or(&default_proofs);
    let supported_map_items = &index.supported_map_items;
    let into_iter_drop_glues = &index.into_iter_drop_glues;
    let needs_key = match kind {
        NativeCollectionKind::BTreeMap => items_for_group.iter().any(|name| {
            into_iter_drop_glues.contains(name)
                || supported_map_items.get(name).is_some_and(|info| {
                    matches!(info.op, CollectionItemOp::BTreeOrdered(op) if op_needs_preserved_key(op))
                        || hash_op_needs_preserved_key(info.op)
                })
        }),
        NativeCollectionKind::StdHashMap => items_for_group.iter().any(|name| {
            supported_map_items
                .get(name)
                .is_some_and(|info| hash_op_needs_preserved_key(info.op))
        }),
        NativeCollectionKind::StdHashSet | NativeCollectionKind::HostHashMap => false,
    };
    let preserve_key = needs_key
        && group.iter().any(|&m| {
            map_has_owned_heap_key(
                table,
                m,
                items_for_group,
                kind == NativeCollectionKind::StdHashMap,
                proofs_for(m),
            )
        });
    let str_repr = StrWireRepr::from_fat(cx.heap.fat_str());
    let map_cfg = MapLowerConfig {
        str_repr,
        preserve_key,
    };

    let has_value_ref_iter = items_for_group.iter().any(|name| {
        supported_map_items
            .get(name)
            .is_some_and(|info| op_yields_collection_value_ref(kind, info.op))
    });
    let has_get_mut = items_for_group.iter().any(|name| {
        supported_map_items
            .get(name)
            .is_some_and(|info| info.op == CollectionItemOp::Basic(MapOp::GetMut))
    });
    let has_mut_handle = group.iter().any(|m| audit.maps_with_mut_handle.contains(m))
        || items_for_group.iter().any(|name| {
            supported_map_items.get(name).is_some_and(|info| {
                matches!(
                    info.op,
                    CollectionItemOp::Basic(MapOp::Entry | MapOp::IterMut | MapOp::ValuesMut)
                        | CollectionItemOp::HashAux(
                            HashAuxOp::OccupiedGetMut
                                | HashAuxOp::OccupiedIntoMut
                                | HashAuxOp::OccupiedInsert
                                | HashAuxOp::VacantInsert
                                | HashAuxOp::VacantInsertEntry
                                | HashAuxOp::IterNext(
                                    HashIterFamily::MapIterMut
                                        | HashIterFamily::MapValuesMut
                                        | HashIterFamily::HostIterMut
                                )
                        )
                )
            })
        });
    let iter_snapshot = group.iter().any(|m| audit.maps_with_iter_copy.contains(m))
        || items_for_group.iter().any(|name| {
            supported_map_items.get(name).is_some_and(|info| {
                matches!(info.op, CollectionItemOp::HashAux(HashAuxOp::IterClone(_)))
            })
        });
    let iter_mode = if iter_snapshot {
        JsMapIterMode::Snapshot
    } else {
        JsMapIterMode::Live
    };
    let has_host_iter = kind == NativeCollectionKind::HostHashMap
        && items_for_group.iter().any(|name| {
            supported_map_items.get(name).is_some_and(|info| {
                matches!(
                    info.op,
                    CollectionItemOp::Basic(
                        MapOp::Iter
                            | MapOp::IterMut
                            | MapOp::Keys
                            | MapOp::Values
                            | MapOp::ValuesMut
                            | MapOp::IntoIter
                    ) | CollectionItemOp::HashAux(HashAuxOp::IterNext(
                        HashIterFamily::HostIter
                            | HashIterFamily::HostIterMut
                            | HashIterFamily::HostKeys
                            | HashIterFamily::MapValues
                            | HashIterFamily::MapValuesMut
                            | HashIterFamily::MapIntoIter
                    ))
                )
            })
        });
    let get_identity = group
        .iter()
        .any(|m| audit.maps_with_get_identity.contains(m));
    let any_inlined_raw_map = group
        .iter()
        .any(|m| audit.maps_with_inlined_raw_map.contains(m));
    let sample_interns_for = |m: TypeId| {
        items_for_group
            .iter()
            .filter_map(|name| table.get(name)?.jir.interns())
            .find(|interns| interns.types.get(m).is_some())
    };
    let is_str_pair = group.iter().all(|&m| {
        sample_interns_for(m)
            .is_some_and(|interns| map::is_str_pair_key_map(&interns.types, kind, m))
    });
    // `BTreeMap` ordered snapshot iterators decline `UnboxedDirect` on `Iter`/`Values`, while
    // `StdHashMap` and `HostHashMap` lower shared-ref iterators (`HostIter`/`MapIter`/`MapValues`)
    // and `GetKeyValue` directly under `UnboxedDirect` once `audit.maps_with_get_identity` proves
    // `&V` address identity is never observed (mutable value-ref ops stay gated by `!has_mut_handle`).
    let direct_unboxed_ok = || {
        !preserve_key
            && !has_mut_handle
            && !get_identity
            && !(kind == NativeCollectionKind::BTreeMap && has_value_ref_iter)
            && group.iter().all(|&m| {
                sample_interns_for(m).is_some_and(|interns| {
                    map::collection_value_ty(&interns.types, kind, m).is_some_and(|raw_v_ty| {
                        let peeled = interns.types.peeled(raw_v_ty);
                        interns.types.get(peeled).is_some_and(|d| !d.js.is_indirect)
                            && map::value_is_provably_non_undefined(
                                &interns.types,
                                raw_v_ty,
                                str_repr,
                            )
                    })
                })
            })
    };
    if is_str_pair {
        // `NestedStrMap` lowers via `NativeBody` (not SSA `OpKind::NativeMap`), so any reachable
        // `GetMut` requires boxed `[v]` slots to hand out `&mut V`.
        let unboxed_values = !has_get_mut && direct_unboxed_ok();
        let storage = MapStorage::NestedStrMap {
            values: if unboxed_values {
                JsMapValueMode::UnboxedDirect
            } else {
                JsMapValueMode::BoxedSlot
            },
            iter: iter_mode,
        };
        return (storage, map_cfg, iter_mode);
    }
    let tier1_eligible =
        !preserve_key && !(kind == NativeCollectionKind::HostHashMap && any_inlined_raw_map);
    let tier1 = if tier1_eligible {
        let mut group_tier1: Option<Option<Tier1Layout>> = None;
        for &m in group {
            let t1 = sample_interns_for(m).and_then(|interns| {
                map::classify_tier1_layout_with_proofs(
                    &interns.types,
                    interns,
                    kind,
                    m,
                    has_host_iter,
                    proofs_for(m),
                )
            });
            match group_tier1 {
                None => group_tier1 = Some(t1),
                Some(prev) if prev == t1 => {}
                Some(_) => {
                    group_tier1 = Some(None);
                    break;
                }
            }
        }
        group_tier1.flatten()
    } else {
        None
    };
    let tier1_i64 = if tier1.is_none() && tier1_eligible {
        let mut group_i64: Option<Option<(map::Tier1ValKind, bool)>> = None;
        for &m in group {
            let t1 = sample_interns_for(m).and_then(|interns| {
                map::classify_tier1_i64_layout(
                    &interns.types,
                    interns,
                    kind,
                    m,
                    has_host_iter,
                    proofs_for(m),
                )
            });
            match group_i64 {
                None => group_i64 = Some(t1),
                Some(prev) if prev == t1 => {}
                Some(_) => {
                    group_i64 = Some(None);
                    break;
                }
            }
        }
        group_i64.flatten()
    } else {
        None
    };
    let storage = if let Some(layout) = tier1 {
        MapStorage::Tier1(layout)
    } else if let Some((val, signed)) = tier1_i64 {
        MapStorage::Tier1I64 { val, signed }
    } else {
        let unboxed_values = direct_unboxed_ok();
        MapStorage::JsMap {
            values: if unboxed_values {
                JsMapValueMode::UnboxedDirect
            } else {
                JsMapValueMode::BoxedSlot
            },
            iter: iter_mode,
        }
    };
    (storage, map_cfg, iter_mode)
}

struct GroupRewriteParams<'a> {
    kind: NativeCollectionKind,
    canon_map_ty: TypeId,
    group: &'a BTreeSet<TypeId>,
    element_glue: Option<&'a JsName>,
    storage: MapStorage,
    map_cfg: MapLowerConfig,
    map_proofs: &'a BTreeMap<TypeId, MapProofs>,
    cx: &'a ReprCx<'a>,
}

fn rewrite_collection_group_item(
    name: &JsName,
    item: &LinkItem,
    info: SupportedMapItem,
    is_into_iter_drop: bool,
    params: &GroupRewriteParams<'_>,
    out: &mut ValidatedMapRewrites,
) -> Result<(), String> {
    let (Some(fn_semantic), Some(fn_signature), Some(interns)) = (
        item.jir.semantic(),
        item.jir.fn_signature(),
        item.jir.interns(),
    ) else {
        return Err("legality.missing-jir missing JIR body".to_owned());
    };
    let item_map_ty = match info.aux_ty {
        None => info.map_ty,
        Some(_) => params
            .group
            .iter()
            .copied()
            .find(|&m| interns.types.get(m).is_some())
            .unwrap_or(params.canon_map_ty),
    };
    if let Some(desc) = interns.types.get(item_map_ty) {
        let abi_ok = desc.abi() == NominalAbi::Rust
            || (params.kind == NativeCollectionKind::HostHashMap
                && desc.abi() == NominalAbi::Transparent);
        let boundary_ok = desc.boundary() == PinnedBoundary::None
            || (params.kind == NativeCollectionKind::HostHashMap
                && desc.boundary() == PinnedBoundary::Host);
        if !abi_ok
            || !boundary_ok
            || (params.kind == NativeCollectionKind::BTreeMap
                && desc.allocator() != AllocatorIdentity::Global)
            || !desc.layout.is_sized()
            || desc.layout.is_zst()
        {
            return Err(decline_label(SemanticDecline::WrongNativeType(
                semantic_ops::SignatureSlot::Argument(0),
            )));
        }
    }
    let semantic = if is_into_iter_drop {
        BodySemantic::Standard(StandardOperation::BTreeMapIntoIterDrop)
    } else {
        fn_semantic
    };
    let lcx = LowerCx {
        semantic,
        sig: fn_signature,
        table: &interns.types,
        interns,
        element_glue: params.element_glue,
        native_string_enabled: params.cx.heap.native_string_enabled(),
        native_vec_enabled: params.cx.heap.native_vec_enabled(),
        str_repr: StrWireRepr::from_fat(params.cx.heap.fat_str()),
        utf16_str_enabled: params.cx.heap.utf16_str_enabled(),
    };
    let record_basic_meta = |map_op: MapOp, out: &mut ValidatedMapRewrites| {
        if map_op == MapOp::WithHasher {
            out.discarding_hasher_callees.push((name.clone(), 0));
        } else if map_op == MapOp::WithCapacityAndHasher {
            out.discarding_hasher_callees.push((name.clone(), 1));
        }
        if map_op == MapOp::Drop && params.element_glue.is_none() {
            out.noop_drops.push(name.clone());
        }
    };
    let native_body = match info.op {
        CollectionItemOp::Basic(map_op)
            if params.kind == NativeCollectionKind::BTreeMap
                && !matches!(
                    map_op,
                    MapOp::Entry | MapOp::GetKeyValue | MapOp::RemoveEntry
                ) =>
        {
            let rewrite = semantic_ops::rewrite_map_with_value_mode(
                &lcx,
                params.map_cfg,
                params.storage.js_map_value_mode(),
            )
            .map_err(decline_label)?;
            record_basic_meta(map_op, out);
            if let Some(ssa_func) = item.jir.body_item_id().and_then(|item_id| {
                map::try_build_ssa_op(
                    item_id,
                    &lcx,
                    params.kind,
                    map_op,
                    params.storage,
                    params.map_cfg,
                )
            }) {
                out.ssa_bodies.push((name.clone(), ssa_func));
                return Ok(());
            }
            NativeBody {
                parameters: rewrite.parameters,
                statements: rewrite.statements,
            }
        }
        CollectionItemOp::BTreeOrdered(_) if params.kind == NativeCollectionKind::BTreeMap => {
            let rewrite = semantic_ops::rewrite_map_with_value_mode(
                &lcx,
                params.map_cfg,
                params.storage.js_map_value_mode(),
            )
            .map_err(decline_label)?;
            NativeBody {
                parameters: rewrite.parameters,
                statements: rewrite.statements,
            }
        }
        CollectionItemOp::Basic(map_op) => {
            let default_proofs = MapProofs::default();
            let proofs = params
                .map_proofs
                .get(&item_map_ty)
                .unwrap_or(&default_proofs);
            let rewrite = map::rewrite_collection_with_proofs(
                &lcx,
                params.kind,
                map_op,
                params.storage,
                params.map_cfg,
                &BTreeSet::new(),
                proofs,
            )
            .map_err(decline_label)?;
            record_basic_meta(map_op, out);
            if map_op == MapOp::Entry {
                if let Some(mut meta) = map::classify_entry_meta_with_proofs(
                    &lcx,
                    params.kind,
                    item_map_ty,
                    params.storage,
                    params.map_cfg,
                    proofs,
                ) {
                    // Tag both `Entry` and its shared `EntryAux` helpers with the group's
                    // canonical `TypeId` so `map_entry.rs` matches them.
                    meta.map_ty = params.canon_map_ty;
                    out.inline_ops
                        .push((name.clone(), MapInlineOp::Entry(meta)));
                }
            } else if let Some(ssa_func) = item.jir.body_item_id().and_then(|item_id| {
                map::try_build_ssa_op_with_proofs(
                    item_id,
                    &lcx,
                    params.kind,
                    map_op,
                    params.storage,
                    params.map_cfg,
                    &BTreeSet::new(),
                    proofs,
                )
            }) {
                out.ssa_bodies.push((name.clone(), ssa_func));
                return Ok(());
            }
            NativeBody {
                parameters: rewrite.parameters,
                statements: rewrite.statements,
            }
        }
        CollectionItemOp::HashAux(aux_op) => {
            let default_proofs = MapProofs::default();
            let proofs = params
                .map_proofs
                .get(&item_map_ty)
                .unwrap_or(&default_proofs);
            let rewrite = map::rewrite_hash_aux_with_proofs(
                &lcx,
                params.kind,
                item_map_ty,
                aux_op,
                params.storage,
                params.map_cfg,
                &BTreeSet::new(),
                proofs,
            )
            .map_err(decline_label)?;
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
                out.inline_ops.push((
                    name.clone(),
                    MapInlineOp::EntryAux {
                        map_ty: params.canon_map_ty,
                        op: aux_op,
                    },
                ));
            }
            NativeBody {
                parameters: rewrite.parameters,
                statements: rewrite.statements,
            }
        }
        CollectionItemOp::BTreeOrdered(_) => {
            return Err(decline_label(SemanticDecline::WrongNativeType(
                semantic_ops::SignatureSlot::Argument(0),
            )));
        }
    };
    out.bodies.push((name.clone(), native_body));
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "group validation threads program table, proofs, audit facts, and locked post-O configs"
)]
fn validate_collection_group_items(
    table: &BTreeMap<JsName, LinkItem>,
    group: &BTreeSet<TypeId>,
    items_for_group: &[JsName],
    index: &CollectionIndex,
    audit: &TypeAudit,
    map_proofs: &BTreeMap<TypeId, MapProofs>,
    cx: &ReprCx<'_>,
    locked_map_configs: Option<&BTreeMap<TypeId, (MapStorage, MapLowerConfig)>>,
) -> Result<ValidatedMapRewrites, String> {
    let canon_map_ty = *group.iter().next().expect("non-empty map group");
    let canon_entry = &index.maps[&canon_map_ty];
    let kind = canon_entry.kind;
    let element_glue = canon_entry.active_drop_glue();
    let (mut storage, mut map_cfg, iter_mode) = compute_group_storage(
        table,
        kind,
        group,
        items_for_group,
        index,
        audit,
        map_proofs,
        cx,
    );

    // Pin to any previously committed post-Phase-O config so un-inlined methods and `NativeBody`
    // rewrites cannot diverge from `OpKind::NativeMap` ops already inlined into callers.
    if let Some(locked) = locked_map_configs {
        let mut group_locked: Option<(MapStorage, MapLowerConfig)> = None;
        for &m in group {
            if let Some(&prev) = locked.get(&m) {
                match group_locked {
                    None => group_locked = Some(prev),
                    Some(existing) if existing == prev => {}
                    Some(_) => {
                        return Err(
                            "legality.post-o-map-config-conflict group has conflicting prior configs"
                                .to_owned(),
                        );
                    }
                }
            }
        }
        if let Some((prev_storage, prev_cfg)) = group_locked {
            let storage_drifted = match (prev_storage, storage) {
                (MapStorage::Tier1(prev_t1), MapStorage::Tier1(cur_t1)) => prev_t1 != cur_t1,
                (
                    MapStorage::Tier1(_),
                    MapStorage::JsMap { .. }
                    | MapStorage::Tier1I64 { .. }
                    | MapStorage::NestedStrMap { .. },
                ) => true,
                (
                    MapStorage::Tier1I64 {
                        val: pv,
                        signed: ps,
                    },
                    MapStorage::Tier1I64 {
                        val: cv,
                        signed: cs,
                    },
                ) => pv != cv || ps != cs,
                (
                    MapStorage::Tier1I64 { .. },
                    MapStorage::JsMap { .. }
                    | MapStorage::Tier1(_)
                    | MapStorage::NestedStrMap { .. },
                ) => true,
                (
                    MapStorage::JsMap {
                        values: prev_vals,
                        iter: prev_iter,
                    },
                    MapStorage::JsMap {
                        values: cur_vals,
                        iter: cur_iter,
                    },
                ) => {
                    (prev_vals.is_unboxed() && !cur_vals.is_unboxed())
                        || (!prev_iter.is_snapshot() && cur_iter.is_snapshot())
                }
                (
                    MapStorage::JsMap {
                        values: prev_vals,
                        iter: prev_iter,
                    },
                    MapStorage::Tier1(_) | MapStorage::Tier1I64 { .. },
                ) => {
                    prev_vals.is_unboxed() || (!prev_iter.is_snapshot() && iter_mode.is_snapshot())
                }
                (MapStorage::JsMap { .. }, MapStorage::NestedStrMap { .. }) => true,
                (
                    MapStorage::NestedStrMap {
                        values: prev_vals,
                        iter: prev_iter,
                    },
                    MapStorage::NestedStrMap {
                        values: cur_vals,
                        iter: cur_iter,
                    },
                ) => {
                    (prev_vals.is_unboxed() && !cur_vals.is_unboxed())
                        || (!prev_iter.is_snapshot() && cur_iter.is_snapshot())
                }
                (
                    MapStorage::NestedStrMap { .. },
                    MapStorage::JsMap { .. } | MapStorage::Tier1(_) | MapStorage::Tier1I64 { .. },
                ) => true,
            };
            if storage_drifted
                || (!prev_cfg.preserve_key && map_cfg.preserve_key)
                || prev_cfg.str_repr != map_cfg.str_repr
            {
                return Err(
                    "legality.post-o-map-config-drift post-O audit stricter than prior config"
                        .to_owned(),
                );
            }
            storage = prev_storage;
            map_cfg = prev_cfg;
        }
    }

    // Defense in depth: even without `locked_map_configs`, honor any `OpKind::NativeMap` metadata
    // already baked into live caller functions and fail closed on conflicting metas.
    for &m in group {
        if let Some(baked_slot) = audit.baked_native_map_meta.get(&m) {
            let Some(baked) = baked_slot else {
                return Err(
                    "legality.post-o-baked-meta-conflict conflicting NativeMapMeta in callers"
                        .to_owned(),
                );
            };
            if baked.preserve_key() {
                map_cfg.preserve_key = true;
            } else if map_cfg.preserve_key {
                return Err(
                    "legality.post-o-baked-meta-drift baked non-preserved key conflicts with preserve_key"
                        .to_owned(),
                );
            }
            match baked.kind() {
                mires_jir_ssa::repr::NativeMapKind::JsMap
                | mires_jir_ssa::repr::NativeMapKind::JsSet => {
                    let values = if baked.unboxed_values() {
                        if !storage.is_unboxed_js_map() {
                            return Err(
                                "legality.post-o-baked-meta-drift baked unboxed NativeMap conflicts with boxed audit"
                                    .to_owned(),
                            );
                        }
                        JsMapValueMode::UnboxedDirect
                    } else {
                        JsMapValueMode::BoxedSlot
                    };
                    storage = MapStorage::JsMap {
                        values,
                        iter: iter_mode,
                    };
                }
                mires_jir_ssa::repr::NativeMapKind::Tier1Map
                | mires_jir_ssa::repr::NativeMapKind::Tier1Set => {
                    if baked.unboxed_values() {
                        return Err(
                            "legality.post-o-baked-meta-drift baked unboxed NativeMap conflicts with boxed audit"
                                .to_owned(),
                        );
                    }
                    if storage.tier1_layout().is_none() {
                        return Err(
                            "legality.post-o-baked-meta-drift baked Tier1 NativeMap conflicts with JsMap audit"
                                .to_owned(),
                        );
                    }
                }
            }
        }
    }

    let params = GroupRewriteParams {
        kind,
        canon_map_ty,
        group,
        element_glue,
        storage,
        map_cfg,
        map_proofs,
        cx,
    };
    let mut out = ValidatedMapRewrites {
        bodies: Vec::with_capacity(items_for_group.len()),
        ssa_bodies: Vec::new(),
        noop_drops: Vec::new(),
        inline_ops: Vec::new(),
        storage,
        cfg: map_cfg,
        discarding_hasher_callees: Vec::new(),
    };
    for name in items_for_group {
        let Some(item) = table.get(name) else {
            return Err("legality.missing-item missing collection item".to_owned());
        };
        let Some(&info) = index.supported_map_items.get(name) else {
            return Err("legality.missing-item unclassified collection item".to_owned());
        };
        rewrite_collection_group_item(
            name,
            item,
            info,
            index.into_iter_drop_glues.contains(name),
            &params,
            &mut out,
        )?;
    }
    for (_, ssa_func) in &out.ssa_bodies {
        for block in &ssa_func.blocks {
            for op in &block.plain_ops {
                if let OpKind::NativeMap(nm) = &op.kind {
                    if let Some(baked_slot) = audit.baked_native_map_meta.get(&nm.meta.map_ty) {
                        if *baked_slot != Some(nm.meta) {
                            return Err(
                                "legality.post-o-baked-meta-mismatch emitted NativeMapMeta differs from caller"
                                    .to_owned(),
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

fn commit_collections(
    index: &CollectionIndex,
    final_map_items: &BTreeMap<TypeId, Vec<JsName>>,
    final_groups: &[BTreeSet<TypeId>],
    mut validated_rewrites: BTreeMap<TypeId, ValidatedMapRewrites>,
    map_proofs: &BTreeMap<TypeId, MapProofs>,
    outcome: &mut ReprOutcome,
) -> BTreeMap<TypeId, (MapStorage, MapLowerConfig)> {
    let maps = &index.maps;
    let iter_to_maps = &index.iter_to_maps;
    let aux_peeled = &index.aux_peeled;
    let supported_map_items = &index.supported_map_items;
    let mut committed_configs: BTreeMap<TypeId, (MapStorage, MapLowerConfig)> = BTreeMap::new();
    let mut canon_of: BTreeMap<TypeId, TypeId> = BTreeMap::new();
    for group in final_groups {
        let Some(&canon) = group.iter().next() else {
            continue;
        };
        for &m in group {
            canon_of.insert(m, canon);
        }
    }
    let mut group_meta: BTreeMap<TypeId, (MapStorage, MapLowerConfig, bool)> = BTreeMap::new();
    for (&canon, validated) in &validated_rewrites {
        let is_tier1 = matches!(
            validated.storage,
            MapStorage::Tier1(_) | MapStorage::Tier1I64 { .. }
        );
        group_meta.insert(canon, (validated.storage, validated.cfg, is_tier1));
    }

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
            if let Some(&canon) = canon_of.get(&map_ty) {
                if let Some(&(opts, cfg, is_tier1)) = group_meta.get(&canon) {
                    let native_label = match (kind, is_tier1) {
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
                    for (&iter_ty, owners) in iter_to_maps {
                        if owners.contains(&map_ty) {
                            outcome.committed_native_types.insert(iter_ty);
                            outcome.committed_iter_types.insert(iter_ty);
                            if let Some(&peeled) = aux_peeled.get(&iter_ty) {
                                outcome.committed_native_types.insert(peeled);
                                outcome.committed_iter_types.insert(peeled);
                            }
                        }
                    }
                    if let Some(validated) = validated_rewrites.remove(&map_ty) {
                        if repr_debug() {
                            eprintln!(
                                "[repr-debug] commit {subject} as {native_label} ({} bodies, {} ssa)",
                                validated.bodies.len(),
                                validated.ssa_bodies.len()
                            );
                        }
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
                        for (name, hasher_arg_idx) in validated.discarding_hasher_callees {
                            outcome
                                .discarding_hasher_callees
                                .insert(name, hasher_arg_idx);
                        }
                    } else if repr_debug() {
                        eprintln!(
                            "[repr-debug] commit {subject} as {native_label} (shared group {:032x})",
                            canon.0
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
                    committed_configs.insert(map_ty, (opts, cfg));
                    if let Some(proofs) = map_proofs.get(&map_ty) {
                        outcome.committed_map_proofs.insert(map_ty, proofs.clone());
                    }
                    continue;
                }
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
    committed_configs
}

/// Refines committed collection `Drop` / `Clear` / `IterDrop` items whose element drop glue is
/// now provably a no-op because its `Rc`/`Arc` payload committed to `rcfree`.
fn refine_drops_after_rcfree(
    table: &BTreeMap<JsName, LinkItem>,
    index: &CollectionIndex,
    final_map_items: &BTreeMap<TypeId, Vec<JsName>>,
    committed_map_configs: &BTreeMap<TypeId, (MapStorage, MapLowerConfig)>,
    map_proofs: &BTreeMap<TypeId, MapProofs>,
    cx: &ReprCx<'_>,
    outcome: &mut ReprOutcome,
) {
    let default_proofs = MapProofs::default();
    let maps = &index.maps;
    let iter_to_maps = &index.iter_to_maps;
    let supported_map_items = &index.supported_map_items;
    if outcome.committed_rcfree_types.is_empty() || committed_map_configs.is_empty() {
        return;
    }
    let committed_rcfree = outcome.committed_rcfree_types.clone();
    let mut refined_items: BTreeSet<JsName> = BTreeSet::new();
    for (&map_ty, &(storage, map_cfg)) in committed_map_configs {
        let Some(entry) = maps.get(&map_ty) else {
            continue;
        };
        if entry.active_drop_glue().is_none() {
            continue;
        }
        let Some(items_for_map) = final_map_items.get(&map_ty) else {
            continue;
        };
        let Some(sample_interns) = items_for_map
            .iter()
            .filter_map(|name| table.get(name)?.jir.interns())
            .find(|interns| interns.types.get(map_ty).is_some())
        else {
            continue;
        };
        if !matches!(
            map::required_value_drop_ty_with_rcfree(
                &sample_interns.types,
                sample_interns,
                entry.kind,
                map_ty,
                &committed_rcfree,
            ),
            Ok(None)
        ) {
            continue;
        }

        for name in items_for_map {
            let Some(info) = supported_map_items.get(name) else {
                continue;
            };
            if info.aux_ty.is_none() && info.map_ty != map_ty {
                continue;
            }
            if !refined_items.insert(name.clone()) {
                continue;
            }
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
            let lcx = LowerCx {
                semantic: fn_semantic,
                sig: fn_signature,
                table: &interns.types,
                interns,
                element_glue: None,
                native_string_enabled: cx.heap.native_string_enabled(),
                native_vec_enabled: cx.heap.native_vec_enabled(),
                str_repr: StrWireRepr::from_fat(cx.heap.fat_str()),
                utf16_str_enabled: cx.heap.utf16_str_enabled(),
            };
            let proofs = map_proofs.get(&map_ty).unwrap_or(&default_proofs);
            match info.op {
                CollectionItemOp::Basic(map_op @ (MapOp::Drop | MapOp::Clear)) => {
                    if let Some(ssa_func) = item.jir.body_item_id().and_then(|item_id| {
                        map::try_build_ssa_op_with_proofs(
                            item_id,
                            &lcx,
                            entry.kind,
                            map_op,
                            storage,
                            map_cfg,
                            &committed_rcfree,
                            proofs,
                        )
                    }) {
                        outcome.bodies.remove(name);
                        outcome.ssa_bodies.insert(name.clone(), ssa_func);
                        if map_op == MapOp::Drop {
                            outcome.noop_drop_glues.insert(name.clone());
                        }
                    } else if entry.kind != NativeCollectionKind::BTreeMap {
                        if let Ok(rewrite) = map::rewrite_collection_with_proofs(
                            &lcx,
                            entry.kind,
                            map_op,
                            storage,
                            map_cfg,
                            &committed_rcfree,
                            proofs,
                        ) {
                            outcome.bodies.insert(
                                name.clone(),
                                NativeBody {
                                    parameters: rewrite.parameters,
                                    statements: rewrite.statements,
                                },
                            );
                            if map_op == MapOp::Drop {
                                outcome.noop_drop_glues.insert(name.clone());
                            }
                        }
                    }
                }
                CollectionItemOp::HashAux(aux_op @ HashAuxOp::IterDrop(_)) => {
                    let aux_map_ty = info
                        .aux_ty
                        .and_then(|aux| iter_to_maps.get(&aux))
                        .and_then(|owners| {
                            owners
                                .iter()
                                .copied()
                                .find(|&m| interns.types.get(m).is_some())
                        })
                        .unwrap_or(map_ty);
                    let aux_proofs = map_proofs.get(&aux_map_ty).unwrap_or(&default_proofs);
                    if let Ok(rewrite) = map::rewrite_hash_aux_with_proofs(
                        &lcx,
                        entry.kind,
                        aux_map_ty,
                        aux_op,
                        storage,
                        map_cfg,
                        &committed_rcfree,
                        aux_proofs,
                    ) {
                        outcome.bodies.insert(
                            name.clone(),
                            NativeBody {
                                parameters: rewrite.parameters,
                                statements: rewrite.statements,
                            },
                        );
                        outcome.noop_drop_glues.insert(name.clone());
                    }
                }
                CollectionItemOp::Basic(
                    MapOp::New
                    | MapOp::WithCapacity
                    | MapOp::WithHasher
                    | MapOp::WithCapacityAndHasher
                    | MapOp::Clone
                    | MapOp::Len
                    | MapOp::IsEmpty
                    | MapOp::ContainsKey
                    | MapOp::Get
                    | MapOp::GetKeyValue
                    | MapOp::GetMut
                    | MapOp::Insert
                    | MapOp::Remove
                    | MapOp::RemoveEntry
                    | MapOp::Entry
                    | MapOp::Iter
                    | MapOp::IterMut
                    | MapOp::Keys
                    | MapOp::Values
                    | MapOp::ValuesMut
                    | MapOp::IntoIter
                    | MapOp::IntoKeys
                    | MapOp::IntoValues
                    | MapOp::Reserve
                    | MapOp::ShrinkToFit
                    | MapOp::ShrinkTo,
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
                    | HashAuxOp::IterNext(_)
                    | HashAuxOp::IterSizeHint(_)
                    | HashAuxOp::IterLen(_)
                    | HashAuxOp::IterClone(_)
                    | HashAuxOp::IterDefault(_),
                )
                | CollectionItemOp::BTreeOrdered(_) => {}
            }
        }
    }
}

/// Builds a pure zero-initialized `ConstTree` for a scalar/ZST-only struct such as `RandomState`.
/// Returns `None` (fail closed) if any field is not a scalar integer, bool, or ZST.
fn zero_const_tree_for_scalar_struct(
    types: &TypeTable,
    ty: TypeId,
    depth: u8,
) -> Option<ConstTree> {
    if depth >= 8 {
        return None;
    }
    let desc = types.get(ty)?;
    if !desc.layout.is_sized() || desc.layout.needs_drop() {
        return None;
    }
    if desc.layout.is_zst() {
        return Some(ConstTree::Unit);
    }
    if let Some(inner) = desc.js.transparent {
        return zero_const_tree_for_scalar_struct(types, inner.ty, depth + 1);
    }
    match &desc.kind {
        TypeKind::Bool => Some(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W8,
        }),
        TypeKind::Integer { width, .. } => Some(ConstTree::Scalar {
            bits: 0,
            width: *width,
        }),
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            let mut out = Vec::with_capacity(fields.len());
            for field in fields {
                out.push(zero_const_tree_for_scalar_struct(
                    types,
                    field.ty,
                    depth + 1,
                )?);
            }
            Some(ConstTree::Aggregate(out))
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { .. } | AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        }
        | TypeKind::Char
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Tuple(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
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

/// Authenticates reachable `RandomState::{new, default}` constructors fail-closed against the
/// `crate_id`s of canonical `BoundaryKind::StdHashMap | BoundaryKind::StdHashSet` ADTs.
pub(crate) fn authenticate_random_state_ctors(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut std_hash_crates: BTreeSet<u64> = BTreeSet::new();
    let mut scanned_tables: HashSet<TypeTableKey<'_>> = HashSet::new();
    for name in live {
        let Some(interns) = table.get(name).and_then(|item| item.jir.interns()) else {
            continue;
        };
        if !scanned_tables.insert(TypeTableKey::of(&interns.types)) {
            continue;
        }
        for desc in interns.types.iter() {
            if matches!(
                desc.boundary_kind(),
                BoundaryKind::StdHashMap | BoundaryKind::StdHashSet
            ) {
                if let TypeKind::Adt { def, .. } = &desc.kind {
                    std_hash_crates.insert(def.crate_id);
                }
            }
        }
    }
    if std_hash_crates.is_empty() {
        return BTreeSet::new();
    }

    let mut out = BTreeSet::new();
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if !item.zombies.is_empty() {
            continue;
        }
        let (Some(body_ref), Some(interns)) = (item.jir.body_ref(), item.jir.interns()) else {
            continue;
        };
        let Some(sig) = body_ref.fn_signature() else {
            continue;
        };
        if !sig.arguments.is_empty()
            || sig.abi.parameters != 0
            || sig.abi.spread.is_some()
            || sig.abi.caller_location
        {
            continue;
        }
        let item_crate_id = body_ref.item().definition.crate_id;
        if !std_hash_crates.contains(&item_crate_id) {
            continue;
        }
        if !map::is_default_random_state(&interns.types, interns, item_crate_id, sig.result) {
            continue;
        }
        let (_, path) = semantic_ops::item_origin_info(item, interns);
        let sym = name.as_str();
        let is_ctor_path = path.ends_with("RandomState::new")
            || path.ends_with("RandomState::default")
            || (path.contains("RandomState") && path.ends_with("Default>::default"))
            || path.ends_with("::new")
            || path.ends_with("::default")
            || sym.contains("_new$h")
            || sym.contains("_default$h");
        if !is_ctor_path {
            continue;
        }
        if zero_const_tree_for_scalar_struct(&interns.types, sig.result, 0).is_some() {
            out.insert(name.clone());
        }
    }
    out
}

fn value_has_any_use(uses: &FuncUses<'_>, v: ValueId) -> bool {
    uses.op_uses
        .get(v.0 as usize)
        .is_some_and(|u| !u.is_empty())
        || uses
            .term_uses
            .get(v.0 as usize)
            .is_some_and(|u| !u.is_empty())
}

/// True when every transitive use of `root_val` (following `Copy`/`Move`, edge params, and
/// non-address-taken local `CellStore` -> `CellLoad`) is solely the ignored hasher argument of a
/// `discarding_hasher_callees` call or `Drop(DropGlue::None)`.
fn random_state_only_feeds_discarding_hasher(
    func: &Func,
    interns: &Interns,
    uses: &FuncUses<'_>,
    root_val: ValueId,
    discarding_hasher_callees: &BTreeMap<JsName, usize>,
) -> bool {
    if discarding_hasher_callees.is_empty() {
        return false;
    }
    let mut cell_addr_taken = vec![false; func.cells.len()];
    let mut cell_loads: Vec<Vec<ValueId>> = vec![Vec::new(); func.cells.len()];
    let mut cell_other_uses = vec![false; func.cells.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } => {
                    if let Some(slot) = cell_addr_taken.get_mut(c.0 as usize) {
                        *slot = true;
                    }
                }
                OpKind::CellLoad(c) => {
                    if let Some(res) = op.result {
                        if let Some(loads) = cell_loads.get_mut(c.0 as usize) {
                            loads.push(res);
                        }
                    } else if let Some(slot) = cell_other_uses.get_mut(c.0 as usize) {
                        *slot = true;
                    }
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue,
                    ..
                } if *glue != DropGlue::None => {
                    if let Some(slot) = cell_other_uses.get_mut(c.0 as usize) {
                        *slot = true;
                    }
                }
                OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::Drop { .. }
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
                | OpKind::CellStore { .. }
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
                | OpKind::VtableEq { .. } => {}
            }
        }
    }

    let mut visited_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut visited_cells: BTreeSet<mires_jir_ssa::repr::CellId> = BTreeSet::new();
    let mut stack: Vec<ValueId> = vec![root_val];
    visited_vals.insert(root_val);

    while let Some(v) = stack.pop() {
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
                                if visited_vals.insert(param) {
                                    stack.push(param);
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
                OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited_vals.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::CellStore { cell, v: stored } if *stored == v => {
                    let idx = cell.0 as usize;
                    if cell_addr_taken.get(idx).copied().unwrap_or(true)
                        || cell_other_uses.get(idx).copied().unwrap_or(true)
                    {
                        return false;
                    }
                    if visited_cells.insert(*cell) {
                        for &loaded in cell_loads.get(idx).into_iter().flatten() {
                            if visited_vals.insert(loaded) {
                                stack.push(loaded);
                            }
                        }
                    }
                }
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    ..
                } => {
                    let Some(&hasher_idx) = interns
                        .str(*link_name)
                        .and_then(|s| discarding_hasher_callees.get(s))
                    else {
                        return false;
                    };
                    if args.get(hasher_idx) != Some(&v)
                        || args
                            .iter()
                            .enumerate()
                            .any(|(i, &a)| i != hasher_idx && a == v)
                    {
                        return false;
                    }
                }
                OpKind::Drop { .. }
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::CellStore { .. }
                | OpKind::Call { .. }
                | OpKind::Const(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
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
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::VtableEq { .. } => return false,
            }
        }
    }
    true
}

/// Eliminates dead (0-use) and discarded-only calls to authenticated `RandomState::{new, default}`
/// constructors without marking `RandomState::new` pure in `effects.rs` (so live calls are never
/// CSE'd or LICM-hoisted).
pub(crate) fn eliminate_dead_random_state_calls(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    authenticated_ctors: &BTreeSet<JsName>,
    discarding_hasher_callees: &BTreeMap<JsName, usize>,
) -> BTreeSet<JsName> {
    if authenticated_ctors.is_empty() {
        return BTreeSet::new();
    }
    let mut modified = BTreeSet::new();
    let names: Vec<JsName> = funcs.keys().cloned().collect();
    for name in names {
        let Some(interns) = table.get(&name).and_then(|item| item.jir.interns()) else {
            continue;
        };
        let Some(Ok(verified)) = funcs.get(&name) else {
            continue;
        };
        let func = verified.as_func();
        let is_auth_rs_call = |op: &Op| -> bool {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    semantic: CallSemantic::Ordinary,
                    ..
                } if args.is_empty()
                    && interns
                        .str(*link_name)
                        .is_some_and(|s| authenticated_ctors.contains(s))
            )
        };
        let has_candidate = func.blocks.iter().any(|b| b.all_ops().any(is_auth_rs_call));
        if !has_candidate {
            continue;
        }

        let uses = FuncUses::build(func);
        let candidate = verified.clone();
        if let Ok((verified_new, (), true)) =
            candidate.try_pass_tracked_with_interns(interns, |f| {
                let mut changed = false;
                let mut cfg_changed = false;
                let block_count = f.blocks.len();
                for block_idx in 0..block_count {
                    let block_id = mires_jir_ssa::repr::RBlockId(block_idx as u32);
                    let plain_has_rewrite = f.blocks[block_id].plain_ops.iter().any(|op| {
                        if !is_auth_rs_call(op) {
                            return false;
                        }
                        match op.result {
                            None => true,
                            Some(res) if !value_has_any_use(&uses, res) => true,
                            Some(res)
                                if random_state_only_feeds_discarding_hasher(
                                    func,
                                    interns,
                                    &uses,
                                    res,
                                    discarding_hasher_callees,
                                ) =>
                            {
                                func.ty(res)
                                    .and_then(|res_ty| {
                                        zero_const_tree_for_scalar_struct(&interns.types, res_ty, 0)
                                    })
                                    .is_some()
                            }
                            _ => false,
                        }
                    });
                    if plain_has_rewrite {
                        let plain_ops = f.plain_ops_mut(block_id);
                        let mut new_plain = Vec::with_capacity(plain_ops.len());
                        for mut op in std::mem::take(plain_ops) {
                            if is_auth_rs_call(&op) {
                                match op.result {
                                    None => {
                                        changed = true;
                                        continue;
                                    }
                                    Some(res) if !value_has_any_use(&uses, res) => {
                                        changed = true;
                                        continue;
                                    }
                                    Some(res)
                                        if random_state_only_feeds_discarding_hasher(
                                            func,
                                            interns,
                                            &uses,
                                            res,
                                            discarding_hasher_callees,
                                        ) =>
                                    {
                                        if let Some(res_ty) = func.ty(res) {
                                            if let Some(zero_tree) =
                                                zero_const_tree_for_scalar_struct(
                                                    &interns.types,
                                                    res_ty,
                                                    0,
                                                )
                                            {
                                                op.kind = OpKind::Const(zero_tree);
                                                changed = true;
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            new_plain.push(op);
                        }
                        *plain_ops = new_plain;
                    }

                    let invoke_rewrite = if let RTerm::Invoke {
                        op,
                        normal,
                        unwind: _,
                    } = &f.blocks[block_id].term
                    {
                        let raw_op = op.as_op();
                        if is_auth_rs_call(raw_op) {
                            match raw_op.result {
                                None => Some((None, normal.clone())),
                                Some(res) if !value_has_any_use(&uses, res) => {
                                    Some((None, normal.clone()))
                                }
                                Some(res)
                                    if random_state_only_feeds_discarding_hasher(
                                        func,
                                        interns,
                                        &uses,
                                        res,
                                        discarding_hasher_callees,
                                    ) =>
                                {
                                    func.ty(res)
                                        .and_then(|res_ty| {
                                            zero_const_tree_for_scalar_struct(
                                                &interns.types,
                                                res_ty,
                                                0,
                                            )
                                        })
                                        .map(|zero_tree| {
                                            (
                                                Some(Op {
                                                    result: Some(res),
                                                    kind: OpKind::Const(zero_tree),
                                                    origin: raw_op.origin,
                                                }),
                                                normal.clone(),
                                            )
                                        })
                                }
                                _ => None,
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some((const_op, target)) = invoke_rewrite {
                        if let Some(op) = const_op {
                            f.plain_ops_mut(block_id).push(op);
                        }
                        *f.term_mut(block_id) = RTerm::Goto(target);
                        changed = true;
                        cfg_changed = true;
                    }
                }

                if !changed {
                    return;
                }
                let raw = f.raw_mut();
                if cfg_changed {
                    let cfg = crate::opt::dce::CfgCache::new();
                    let _ = crate::opt::dce::jump_thread::remove_unreachable_blocks(raw, &cfg);
                }
                crate::opt::dce::cleanup::compact_values(raw);
            })
        {
            funcs.insert(name.clone(), Ok(verified_new));
            modified.insert(name);
        }
    }
    modified
}
