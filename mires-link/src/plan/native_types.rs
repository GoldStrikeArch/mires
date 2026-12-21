//! Replacing a collection's representation requires compatible operations for
//! every reachable use of that type, including iterators and drop glue.
//! Box deallocation can be elided only when its effects are unobservable.
//! Destructors on the pointee must still run.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{
    Carrier, Func, Op, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use mires_jsast::jsast;
use mires_object::item::AllocatorProvider;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    GlobalReference, HostPayload, StandardOperation, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, FieldKey, NominalAbi, PinnedBoundary,
    RepresentationCandidate, TypeDescriptor, TypeId, TypeKind, TypeTable, TypeWalk,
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
    /// Committed per-collection `(MapRewriteOpts, MapLowerConfig)` decisions from this planning
    /// pass, used to keep post-Phase-O re-planning consistent with any `OpKind::NativeMap` ops
    /// already inlined into callers during Phase O.
    pub(crate) committed_map_configs: BTreeMap<TypeId, (MapRewriteOpts, MapLowerConfig)>,
    /// Every collection, iterator, `Rc`/`Arc`, and `RefCell`/`Ref`/`RefMut` `TypeId` whose runtime
    /// representation was committed to a native JS carrier, so Phase B2 `abi_flat` never expands
    /// their baseline Rust struct fields.
    pub committed_native_types: BTreeSet<TypeId>,
    /// Committed native map iterator and entry `TypeId`s whose runtime JS objects use native
    /// cursor shapes (`{ a, i, e }`, `{ a, i }`, `{ it, n }`, `{ m, i }`) rather than baseline
    /// Rust fields, so `value::clone_struct_inline` clones them via `shallow_clone`.
    pub committed_iter_types: BTreeSet<TypeId>,
    /// Committed `Rc`/`Arc` (`rcfree`) and `RefCell`/`Ref`/`RefMut` (`cell_form`) `TypeId`s.
    pub committed_rc_cell_types: BTreeSet<TypeId>,
    /// Committed `Rc`/`Arc` (`rcfree` ONLY — never `RefCell`/`Mutex`/`RwLock`) `TypeId`s.
    pub committed_rcfree_types: BTreeSet<TypeId>,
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

    /// Returns `true` when `new_repr` preserves every `rcfree`, no-op drop, native-type, and
    /// collection-lowering config committed in `self` so post-Phase-O re-planning cannot
    /// contradict `OpKind::NativeMap` ops or pruned drops already baked into callers during Phase O.
    pub(crate) fn is_compatible_post_o_upgrade(&self, new_repr: &Self) -> bool {
        self.committed_rcfree_types
            .is_subset(&new_repr.committed_rcfree_types)
            && self.noop_drop_glues.is_subset(&new_repr.noop_drop_glues)
            && self
                .committed_native_types
                .is_subset(&new_repr.committed_native_types)
            && self
                .committed_map_configs
                .iter()
                .all(|(ty, prev)| new_repr.committed_map_configs.get(ty) == Some(prev))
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
            committed_native_types: BTreeSet::new(),
            committed_iter_types: BTreeSet::new(),
            committed_rc_cell_types: BTreeSet::new(),
            committed_rcfree_types: BTreeSet::new(),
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
    let aux_ty = match table.get(table.peeled(raw_ty)).map(|d| &d.kind)? {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => *pointee,
        _ => raw_ty,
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
                                    aux_ty: Some(dropped),
                                    op: CollectionItemOp::HashAux(HashAuxOp::IterDrop(family)),
                                },
                            );
                        }
                        _ => {}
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
            _ => {}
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
    plan_and_commit_with_locked(table, funcs, live, cx, None)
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
    plan_and_commit_with_locked(table, funcs, live, cx, Some(&prev.committed_map_configs))
}

fn plan_and_commit_with_locked<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    locked_map_configs: Option<&BTreeMap<TypeId, (MapRewriteOpts, MapLowerConfig)>>,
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
            cx,
            &index.supported_map_items,
            &index.maps,
            &index.iter_to_maps,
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
            let glue_compatible = group.iter().all(|m| {
                let e = &index.maps[m];
                e.kind == kind && e.active_drop_glue().cloned() == first_glue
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
                kind,
                group,
                &group_items,
                &index.supported_map_items,
                &index.into_iter_drop_glues,
                &audit,
                first_glue.as_ref(),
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
        &index.maps,
        &index.iter_to_maps,
        &index.aux_peeled,
        &final_map_items,
        &final_groups,
        &index.supported_map_items,
        validated_rewrites,
        &mut outcome,
    );

    // 5. Plan and commit whole-type `rcfree` (`Rc`/`Arc`) and `cell_form` (`RefCell`).
    crate::plan::rc_cell::plan_and_commit(table, funcs, live, cx, default_allocator, &mut outcome);

    // 5b. Refine committed collection `Drop` / `Clear` / `IterDrop` bodies whose element drop
    //     glue became a no-op once `Rc`/`Arc` payloads committed to `rcfree`.
    refine_drops_after_rcfree(
        table,
        &index.maps,
        &index.iter_to_maps,
        &final_map_items,
        &index.supported_map_items,
        &committed_map_configs,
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
    /// Map TypeIds whose `entry`, `iter_mut`, `values_mut`, or non-local/escaping `get_mut`
    /// operation requires `[v]` boxed slots for direct `V` on Tier-2 JS `Map`.
    maps_with_mut_handle: BTreeSet<TypeId>,
    /// Map TypeIds whose `get` result (`Option<&V>`) may have its reference identity observed
    /// (must keep `[v]` boxed slots for direct `V` on Tier-2 JS `Map`).
    maps_with_get_identity: BTreeSet<TypeId>,
    /// `HostHashMap` TypeIds observed through inlined raw `mires.map.*` ops (`new`/`len`/`has`),
    /// which assume JS `Map` representation and therefore must stay on Tier-2 (never Tier-1).
    maps_with_inlined_raw_map: BTreeSet<TypeId>,
    /// Map TypeIds whose native iterator appears in `OpKind::Deref` or a multi-use `OpKind::Copy`,
    /// requiring snapshot `{ a, i }` iterators so shallow copies remain independent cursors.
    maps_with_iter_copy: BTreeSet<TypeId>,
    /// `NativeMapMeta` already baked into reachable caller functions by an earlier pre-Phase-O
    /// `plan_and_commit` + Phase O inlining pass (`None` marks conflicting metas for the same map).
    baked_native_map_meta: BTreeMap<TypeId, Option<mires_jir_ssa::repr::NativeMapMeta>>,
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

    fn collect_iter_maps_with_adt_args(
        &mut self,
        table: &TypeTable,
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

    fn contains_iter_map(
        &mut self,
        table: &TypeTable,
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

fn is_box_non_zeroed_constructor(item: &LinkItem, interns: &Interns) -> bool {
    let (crate_name, path) = semantic_ops::item_origin_info(item, interns);
    (crate_name == "alloc" || path.starts_with("alloc::"))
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
    if path.starts_with("alloc::raw_vec::") || path.starts_with("alloc::alloc::") {
        return true;
    }
    // Trait impls defined in `alloc::alloc` / `alloc::raw_vec` (e.g.
    // `<alloc::alloc::Global as alloc::alloc::ManagedAlloc<T>>::alloc_elems`,
    // `<A as alloc::alloc::ManagedAlloc<T>>::alloc_elems`). Because `ManagedAlloc` and
    // `RawVec` traits belong to `alloc`, downstream crates cannot forge these trait paths.
    if let Some((_, trait_rest)) = path.split_once(" as ") {
        if trait_rest.starts_with("alloc::alloc::") || trait_rest.starts_with("alloc::raw_vec::") {
            return true;
        }
    }
    if path.starts_with("alloc::boxed::Box::new_uninit")
        || path.starts_with("alloc::boxed::Box::try_new_uninit")
        || (path.starts_with("<alloc::boxed::Box<") && path.contains("> as core::ops::Drop>::drop"))
    {
        return true;
    }
    (crate_name == "alloc" || path.starts_with("alloc::"))
        && (path.contains("raw_vec")
            || path.starts_with("alloc::alloc::")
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

#[derive(Clone, Copy, Debug)]
struct AuditItemRole {
    box_internal: bool,
    box_constructor: bool,
    alloc_backing_storage: bool,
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
                                | MapOp::IterMut
                                | MapOp::Keys
                                | MapOp::Values
                                | MapOp::ValuesMut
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
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => pointee,
        _ => raw,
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
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    depth: u32,
) -> bool {
    if depth >= 16 {
        return false;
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
    match table.get(peeled).map(|d| &d.kind)? {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            lookup_active_iter(table, *pointee, active_iter_types).map(|(_, owners)| owners)
        }
        _ => None,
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
    iter_to_maps: &BTreeMap<TypeId, BTreeSet<TypeId>>,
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
                    !supported_map_items.get(*name).is_some_and(|info| {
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
    while let Some(name) = queue.pop_front() {
        // Replaced collection bodies do not execute their Rust internals, but still invoke any
        // resolved custom element `DropGlue`.
        if let Some(&info) = supported_map_items.get(&name) {
            if supported_item_active_in_maps(info, maps, iter_to_maps) {
                match info.aux_ty {
                    Some(aux_ty) => {
                        if let Some(owners) = iter_to_maps.get(&aux_ty) {
                            for owner in owners {
                                if let Some(glue) =
                                    maps.get(owner).and_then(MapPlanEntry::active_drop_glue)
                                {
                                    if live.contains(glue) && seen.insert(glue.clone()) {
                                        queue.push_back(glue.clone());
                                    }
                                }
                            }
                        }
                    }
                    None => {
                        if let Some(glue) = maps
                            .get(&info.map_ty)
                            .and_then(MapPlanEntry::active_drop_glue)
                        {
                            if live.contains(glue) && seen.insert(glue.clone()) {
                                queue.push_back(glue.clone());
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
                        OpKind::VtableEq { vtable, .. } => {
                            if let Some(s) = interns.str(*vtable) {
                                live_in_func.insert(s);
                            }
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

#[expect(
    clippy::too_many_arguments,
    reason = "callable audit receives linker tables and active map/iter sets explicitly"
)]
fn item_is_audited_callable<F>(
    target_str: &str,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let Some(target) = reachable.get(target_str) else {
        return false;
    };
    if supported_map_items
        .get(target)
        .is_some_and(|info| info.is_active_in(active_maps, active_iter_types))
    {
        return true;
    }
    if table.get(target).is_some_and(|item| {
        crate::analysis::heap::is_dead_native_hook_item(heap, item)
            || is_intercepted_blk_box_new_item(heap, item)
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
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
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
    if lookup_active_iter(types, vtable.concrete, active_iter_types).is_some() {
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
            active_iter_types,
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
                    active_iter_types,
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

/// Closed-world `FnPtr` audit result built in Pass 0 of [`audit_reachable_items`].
#[derive(Default)]
struct FnPtrAudit {
    all_unaudited: bool,
    audited: BTreeSet<TypeId>,
    unaudited: BTreeSet<TypeId>,
}

impl FnPtrAudit {
    fn is_sig_audited(&self, types: &TypeTable, signature: TypeId) -> bool {
        if self.all_unaudited {
            return false;
        }
        let sig_p = types.peeled(signature);
        matches!(
            types.get(sig_p).map(|d| &d.kind),
            Some(TypeKind::FnPtr { .. })
        ) && self.audited.contains(&sig_p)
            && !self.unaudited.contains(&sig_p)
    }
}

fn collect_fn_ptrs_in_ty(types: &TypeTable, root_ty: TypeId, out: &mut BTreeSet<TypeId>) {
    let mut visited = HashSet::new();
    visit_types_with_memo(
        types,
        root_ty,
        TypeWalk::WithAdtArgs,
        ZstPolicy::Traverse,
        &mut visited,
        &mut |current| {
            let peeled = types.peeled(current);
            if matches!(
                types.get(peeled).map(|d| &d.kind),
                Some(TypeKind::FnPtr { .. })
            ) {
                out.insert(peeled);
            }
        },
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "type-directed ConstTree walk audits FnPtr reifications into audited/unaudited sets"
)]
fn audit_fn_ptr_const_tree(
    tree: &ConstTree,
    ty: TypeId,
    types: &TypeTable,
    interns: &Interns,
    is_audited_fn_ptr_target: &dyn Fn(&str) -> bool,
    audited: &mut BTreeSet<TypeId>,
    unaudited: &mut BTreeSet<TypeId>,
    depth: u32,
) {
    if depth >= 16 {
        collect_fn_ptrs_in_ty(types, ty, unaudited);
        return;
    }
    let peeled = types.peeled(ty);
    if let Some(TypeKind::Adt {
        kind: AdtKind::Union { .. },
        ..
    }) = types.get(peeled).map(|d| &d.kind)
    {
        match tree {
            ConstTree::Unit => return,
            ConstTree::Aggregate(fields) if fields.is_empty() => return,
            _ => {
                collect_fn_ptrs_in_ty(types, ty, unaudited);
                return;
            }
        }
    }
    if matches!(
        types.get(peeled).map(|d| &d.kind),
        Some(TypeKind::FnPtr { .. })
    ) {
        match tree {
            ConstTree::Global {
                target: GlobalReference::Function(r),
                offset: 0,
            } if interns
                .str(r.link_name)
                .is_some_and(is_audited_fn_ptr_target) =>
            {
                audited.insert(peeled);
            }
            _ => {
                unaudited.insert(peeled);
            }
        }
        return;
    }
    if matches!(tree, ConstTree::Unit) {
        return;
    }
    match tree {
        ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. }
        | ConstTree::Global { .. } => {
            collect_fn_ptrs_in_ty(types, ty, unaudited);
        }
        ConstTree::Aggregate(fields) => match types.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Struct {
                    fields: sfields, ..
                },
                ..
            }) if sfields.len() == fields.len() => {
                for (sub, fd) in fields.iter().zip(sfields) {
                    audit_fn_ptr_const_tree(
                        sub,
                        fd.ty,
                        types,
                        interns,
                        is_audited_fn_ptr_target,
                        audited,
                        unaudited,
                        depth + 1,
                    );
                }
            }
            Some(TypeKind::Tuple(elems)) if elems.len() == fields.len() => {
                for (sub, &et) in fields.iter().zip(elems) {
                    audit_fn_ptr_const_tree(
                        sub,
                        et,
                        types,
                        interns,
                        is_audited_fn_ptr_target,
                        audited,
                        unaudited,
                        depth + 1,
                    );
                }
            }
            Some(TypeKind::Array { element, .. }) => {
                for sub in fields {
                    audit_fn_ptr_const_tree(
                        sub,
                        *element,
                        types,
                        interns,
                        is_audited_fn_ptr_target,
                        audited,
                        unaudited,
                        depth + 1,
                    );
                }
            }
            _ => collect_fn_ptrs_in_ty(types, ty, unaudited),
        },
        ConstTree::Variant { variant, fields } => {
            if let Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) = types.get(peeled).map(|d| &d.kind)
            {
                if let Some(vdesc) = variants.get(*variant as usize) {
                    if vdesc.fields.len() == fields.len() {
                        for (sub, fd) in fields.iter().zip(&vdesc.fields) {
                            audit_fn_ptr_const_tree(
                                sub,
                                fd.ty,
                                types,
                                interns,
                                is_audited_fn_ptr_target,
                                audited,
                                unaudited,
                                depth + 1,
                            );
                        }
                        return;
                    }
                }
            }
            collect_fn_ptrs_in_ty(types, ty, unaudited);
        }
        ConstTree::Slice(elems) => match types.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) => {
                for sub in elems {
                    audit_fn_ptr_const_tree(
                        sub,
                        *elem,
                        types,
                        interns,
                        is_audited_fn_ptr_target,
                        audited,
                        unaudited,
                        depth + 1,
                    );
                }
            }
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
                let elem = match types.get(types.peeled(*pointee)).map(|d| &d.kind) {
                    Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                    _ => *pointee,
                };
                for sub in elems {
                    audit_fn_ptr_const_tree(
                        sub,
                        elem,
                        types,
                        interns,
                        is_audited_fn_ptr_target,
                        audited,
                        unaudited,
                        depth + 1,
                    );
                }
            }
            _ => collect_fn_ptrs_in_ty(types, ty, unaudited),
        },
        ConstTree::ConstSlot { elements, .. } => match types.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
                let elem = match types.get(types.peeled(*pointee)).map(|d| &d.kind) {
                    Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                    _ => *pointee,
                };
                for sub in elements {
                    audit_fn_ptr_const_tree(
                        sub,
                        elem,
                        types,
                        interns,
                        is_audited_fn_ptr_target,
                        audited,
                        unaudited,
                        depth + 1,
                    );
                }
            }
            _ => collect_fn_ptrs_in_ty(types, ty, unaudited),
        },
        ConstTree::Reference(inner) => match types.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
                audit_fn_ptr_const_tree(
                    inner,
                    *pointee,
                    types,
                    interns,
                    is_audited_fn_ptr_target,
                    audited,
                    unaudited,
                    depth + 1,
                );
            }
            _ => collect_fn_ptrs_in_ty(types, ty, unaudited),
        },
        ConstTree::Dyn { data, concrete, .. } => {
            audit_fn_ptr_const_tree(
                data,
                *concrete,
                types,
                interns,
                is_audited_fn_ptr_target,
                audited,
                unaudited,
                depth + 1,
            );
        }
        ConstTree::Unit => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "closed-world FnPtr audit scans reachable items once to mirror audited_vtables/audited_traits"
)]
fn compute_fn_ptr_audit<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    audited_vtable_names: &BTreeSet<JsName>,
    audited_traits: &BTreeSet<DefinitionId>,
    unaudited_traits: &BTreeSet<DefinitionId>,
) -> FnPtrAudit {
    let mut out = FnPtrAudit::default();
    let mut subtype_edges: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let is_audited_fn = |target_str: &str| {
        item_is_audited_callable(
            target_str,
            table,
            funcs,
            reachable,
            heap,
            supported_map_items,
            active_maps,
            active_iter_types,
        )
    };
    // Never admit reified native collection methods as Tier-B FnPtr targets so indirect calls
    // cannot bypass `Get` / `GetMut` escape tracking.
    let is_audited_fn_ptr_target = |target_str: &str| {
        is_audited_fn(target_str) && !supported_map_items.contains_key(target_str)
    };

    for name in reachable {
        let Some(item) = table.get(name) else {
            out.all_unaudited = true;
            return out;
        };
        let Some(interns) = item.jir.interns() else {
            if item.kind == crate::item::ItemKind::Fn {
                out.all_unaudited = true;
                return out;
            }
            continue;
        };
        let types = &interns.types;

        if item.linkage.is_exported() || item.linkage.is_root() {
            if let Some(body) = item.jir.body_ref() {
                if let Some(sig) = body.fn_signature() {
                    for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                        collect_fn_ptrs_in_ty(types, ty, &mut out.unaudited);
                    }
                } else if let Some(st) = body.as_static() {
                    collect_fn_ptrs_in_ty(types, st.ty, &mut out.unaudited);
                } else if let Some(vt) = body.as_vtable() {
                    collect_fn_ptrs_in_ty(types, vt.concrete, &mut out.unaudited);
                }
            }
        }

        if supported_map_items
            .get(name)
            .is_some_and(|info| info.is_active_in(active_maps, active_iter_types))
            || crate::analysis::heap::is_dead_native_hook_item(heap, item)
            || crate::analysis::heap::native_vec_drop_glue_elem(heap, item).is_some()
            || audited_vtable_names.contains(name)
        {
            continue;
        }

        let func: &Func = match funcs.get(name) {
            Some(Ok(func)) => func.borrow(),
            _ => {
                match item.jir.body() {
                    Some(Body::Static(st)) => {
                        audit_fn_ptr_const_tree(
                            &st.init,
                            st.ty,
                            types,
                            interns,
                            &is_audited_fn_ptr_target,
                            &mut out.audited,
                            &mut out.unaudited,
                            0,
                        );
                    }
                    Some(Body::Vtable(vt)) => {
                        collect_fn_ptrs_in_ty(types, vt.concrete, &mut out.unaudited);
                    }
                    Some(Body::Function(fn_body)) => {
                        for &ty in fn_body
                            .signature
                            .arguments
                            .iter()
                            .chain(std::iter::once(&fn_body.signature.result))
                            .chain(fn_body.locals.iter().map(|l| &l.ty))
                        {
                            collect_fn_ptrs_in_ty(types, ty, &mut out.unaudited);
                        }
                    }
                    None if item.kind == crate::item::ItemKind::Fn => {
                        out.all_unaudited = true;
                        return out;
                    }
                    None => {}
                }
                continue;
            }
        };

        let val_ty = |v: ValueId| func.values.get(v).map(|d| d.ty);
        let reached = crate::analysis::byte_views::reachable_blocks(func, types);
        for (bi, block) in func.blocks.iter().enumerate() {
            if !reached.contains(&RBlockId(bi as u32)) {
                continue;
            }
            for op in block.all_ops() {
                let res_ty = op.result.and_then(val_ty);
                match &op.kind {
                    OpKind::Const(tree) => {
                        if let Some(ty) = res_ty {
                            audit_fn_ptr_const_tree(
                                tree,
                                ty,
                                types,
                                interns,
                                &is_audited_fn_ptr_target,
                                &mut out.audited,
                                &mut out.unaudited,
                                0,
                            );
                        }
                    }
                    OpKind::Cast { kind, from, to, .. } => match kind {
                        CastKind::PointerCoercion => {
                            let to_p = types.peeled(*to);
                            if matches!(
                                types.get(to_p).map(|d| &d.kind),
                                Some(TypeKind::FnPtr { .. })
                            ) {
                                let target_ok =
                                    match types.get(types.peeled(*from)).map(|d| &d.kind) {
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
                                            .is_some_and(is_audited_fn_ptr_target),
                                        _ => false,
                                    };
                                if target_ok {
                                    out.audited.insert(to_p);
                                } else {
                                    out.unaudited.insert(to_p);
                                }
                            }
                        }
                        CastKind::Subtype => {
                            let fp = types.peeled(*from);
                            let tp = types.peeled(*to);
                            if fp != tp {
                                let from_is_fnptr = matches!(
                                    types.get(fp).map(|d| &d.kind),
                                    Some(TypeKind::FnPtr { .. })
                                );
                                let to_is_fnptr = matches!(
                                    types.get(tp).map(|d| &d.kind),
                                    Some(TypeKind::FnPtr { .. })
                                );
                                if from_is_fnptr && to_is_fnptr {
                                    subtype_edges.entry(fp).or_default().insert(tp);
                                } else {
                                    collect_fn_ptrs_in_ty(types, *to, &mut out.unaudited);
                                }
                            }
                        }
                        CastKind::Transmute
                        | CastKind::FnPtrToPtr
                        | CastKind::PtrToPtr
                        | CastKind::PointerWithExposedProvenance => {
                            collect_fn_ptrs_in_ty(types, *from, &mut out.unaudited);
                            collect_fn_ptrs_in_ty(types, *to, &mut out.unaudited);
                        }
                        _ => {}
                    },
                    OpKind::Intrinsic {
                        name: iname,
                        types: targs,
                        args,
                        ..
                    } => {
                        if matches!(
                            interns.str(*iname),
                            Some("transmute" | "transmute_unchecked")
                        ) {
                            for &a in args {
                                if let Some(ty) = val_ty(a) {
                                    collect_fn_ptrs_in_ty(types, ty, &mut out.unaudited);
                                }
                            }
                            for &ty in targs {
                                collect_fn_ptrs_in_ty(types, ty, &mut out.unaudited);
                            }
                            if let Some(ty) = res_ty {
                                collect_fn_ptrs_in_ty(types, ty, &mut out.unaudited);
                            }
                        }
                    }
                    OpKind::Host { args, .. } => {
                        for &a in args {
                            if let Some(ty) = val_ty(a) {
                                collect_fn_ptrs_in_ty(types, ty, &mut out.unaudited);
                            }
                        }
                        if let Some(ty) = res_ty {
                            collect_fn_ptrs_in_ty(types, ty, &mut out.unaudited);
                        }
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        let taints_fn_ptrs = if semantic.is_host() {
                            true
                        } else {
                            match callee {
                                RCallee::Foreign { .. } | RCallee::Runtime { .. } => true,
                                RCallee::Direct { link_name, .. } => {
                                    !interns.str(*link_name).is_some_and(is_audited_fn)
                                }
                                RCallee::Virtual { receiver, .. } => {
                                    !virtual_receiver_principal(types, *receiver).is_some_and(|t| {
                                        audited_traits.contains(&t)
                                            && !unaudited_traits.contains(&t)
                                    })
                                }
                                RCallee::Indirect { .. } | RCallee::Nop => false,
                            }
                        };
                        if taints_fn_ptrs {
                            for &a in args {
                                if let Some(ty) = val_ty(a) {
                                    collect_fn_ptrs_in_ty(types, ty, &mut out.unaudited);
                                }
                            }
                            if let Some(ty) = res_ty {
                                collect_fn_ptrs_in_ty(types, ty, &mut out.unaudited);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Propagate `FnPtr` `Subtype` coercions to fixpoint.
    if !subtype_edges.is_empty() {
        let mut work: VecDeque<TypeId> = out
            .audited
            .iter()
            .chain(out.unaudited.iter())
            .copied()
            .collect();
        while let Some(src) = work.pop_front() {
            let src_audited = out.audited.contains(&src);
            let src_unaudited = out.unaudited.contains(&src);
            if let Some(dsts) = subtype_edges.get(&src) {
                for &dst in dsts {
                    let mut changed = false;
                    if src_audited && out.audited.insert(dst) {
                        changed = true;
                    }
                    if src_unaudited && out.unaudited.insert(dst) {
                        changed = true;
                    }
                    if changed {
                        work.push_back(dst);
                    }
                }
            }
        }
    }
    out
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

/// Tier-A local constant-target resolution for `RCallee::Indirect { function, .. }`: traces
/// `function` through `Copy`/`Move`/`Cast(PointerCoercion|Subtype)` and single-predecessor block
/// parameters to a known constant function symbol.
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

fn audit_reachable_items<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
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
                                    ) => {
                                        audit.maps_with_mut_handle.insert(info.map_ty);
                                    }
                                    CollectionItemOp::Basic(MapOp::Get) => {
                                        audit.maps_with_get_identity.insert(info.map_ty);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            } else if let Some(trait_def) = vtable.trait_ref {
                unaudited_traits.insert(trait_def);
            }
        }
    }

    let fn_ptr_audit = compute_fn_ptr_audit(
        table,
        funcs,
        reachable,
        heap,
        supported_map_items,
        active_maps,
        active_iter_types,
        &audited_vtable_names,
        &audited_traits,
        &unaudited_traits,
    );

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
            if info.is_active_in(active_maps, active_iter_types) {
                if info.aux_ty.is_none()
                    && matches!(
                        info.op,
                        CollectionItemOp::Basic(MapOp::Entry | MapOp::IterMut | MapOp::ValuesMut)
                    )
                {
                    audit.maps_with_mut_handle.insert(info.map_ty);
                }
                continue;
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

        let item_role = AuditItemRole {
            box_internal: is_box_constructor_or_drop(item, interns),
            box_constructor: is_box_non_zeroed_constructor(item, interns),
            alloc_backing_storage: is_alloc_backing_storage_item(item, interns),
        };
        let is_audited_fn = |target_str: &str| {
            item_is_audited_callable(
                target_str,
                table,
                funcs,
                reachable,
                heap,
                supported_map_items,
                active_maps,
                active_iter_types,
            )
        };
        audit_func(
            name.as_str(),
            table,
            func,
            types,
            interns,
            core_crate_id,
            item_role,
            supported_map_items,
            active_maps,
            &audited_vtables,
            &audited_traits,
            &unaudited_traits,
            &fn_ptr_audit,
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
    op_uses: Vec<Vec<(RBlockId, usize, &'a Op)>>,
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
            for &(_, _, op) in self.op_uses.get(v.0 as usize).into_iter().flatten() {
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

/// True when `opt_ref` (an `Option<&mut V>` returned by `map.get_mut(&k)` at `(call_bb, call_idx)`)
/// only unpacks, reads (`Deref`), or writes (`StoreThrough`) locally without escaping or crossing
/// any rehash / mutation barrier, so Tier-2 JS `Map` may keep direct `V` unboxed and fold
/// `StoreThrough(SlotReadRef, val)` directly into `m.set(k, val)`.
fn get_mut_result_is_local_only(
    func: &Func,
    uses: &FuncUses<'_>,
    call_bb: RBlockId,
    call_idx: usize,
    opt_ref: ValueId,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack = vec![(opt_ref, GetRefAuditKind::Option)];
    visited.insert((opt_ref, GetRefAuditKind::Option));
    let mut access_locs: Vec<(RBlockId, usize)> = Vec::new();
    let mut tracked_stores: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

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
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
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

    // Verify no path from `(call_bb, call_idx)` to any `Deref` or `StoreThrough` crosses a
    // call, host op, drop, cell/field/other-pointer store, or mutating `NativeMap` op.
    let is_barrier = |bb: RBlockId, oi: usize, op: &Op| -> bool {
        match &op.kind {
            OpKind::Call { .. }
            | OpKind::Host { .. }
            | OpKind::SetField { .. }
            | OpKind::CellStore { .. } => true,
            OpKind::Drop { glue, .. } => *glue != DropGlue::None,
            OpKind::StoreThrough { .. } => !tracked_stores.contains(&(bb, oi)),
            OpKind::Intrinsic { name, .. } => {
                // Conservatively treat all intrinsics as barriers; local scalar updates use
                // ordinary SSA ops (`Deref`, `Binary`, `Unary`, `Cast`, `Assert`, `StoreThrough`).
                let _ = name;
                true
            }
            OpKind::NativeMap(nm) => !matches!(
                nm.action,
                mires_jir_ssa::repr::NativeMapAction::SlotIsHit { .. }
                    | mires_jir_ssa::repr::NativeMapAction::SlotReadVal { .. }
                    | mires_jir_ssa::repr::NativeMapAction::SlotReadRef { .. }
            ),
            _ => false,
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

fn is_audited_dyn_coercion(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    audited_vtables: &BTreeSet<(TypeId, Option<DefinitionId>)>,
) -> bool {
    fn go(
        types: &TypeTable,
        from: TypeId,
        to: TypeId,
        audited_vtables: &BTreeSet<(TypeId, Option<DefinitionId>)>,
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
                        && fa[..fa.len() - 1]
                            .iter()
                            .zip(&fb[..fb.len() - 1])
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

/// True when `v` resolves through `Copy`/`Move` to an exact null (`0`) or `Weak::new()` dangling
/// sentinel (`usize::MAX`) scalar constant.
fn is_null_or_dangling_sentinel_const(def_map: &[Option<&OpKind>], mut v: ValueId) -> bool {
    for _ in 0..8 {
        match def_map.get(v.0 as usize).copied().flatten() {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
            Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) => {
                return *bits == 0
                    || (*bytes == 4 && *bits == u128::from(u32::MAX))
                    || (*bytes == 8 && *bits == u128::from(u64::MAX));
            }
            _ => return false,
        }
    }
    false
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
    if !matches!(
        types.get(types.peeled(*to)).map(|d| &d.kind),
        Some(TypeKind::Integer { .. })
    ) {
        return false;
    }
    let Some(res) = cast_op.result else {
        return false;
    };
    uses.walk_value_uses(func, res, true, |v, use_op| match &use_op.kind {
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
        _ => UseStep::Escape,
    })
}

/// True when `cast_op` is `PtrToPtr` erasing a non-iterator pointer to a ZST pointer (`*const ()`)
/// whose result ONLY feeds null/dangling sentinel checks (e.g. `rc::Weak::upgrade`'s `is_dangling`).
fn is_zst_ptr_sentinel_cast(
    func: &Func,
    types: &TypeTable,
    uses: &FuncUses<'_>,
    def_map: &[Option<&OpKind>],
    cast_op: &Op,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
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
        ptr_pointee_unpeeled(types, *from),
        ptr_pointee_unpeeled(types, *to),
    ) else {
        return false;
    };
    if !types.is_zst(to_pt) {
        return false;
    }
    let elem = unwrap_seq_and_maybe_uninit_keeping_iter(types, from_pt, active_iter_types);
    if lookup_active_iter(types, from_pt, active_iter_types).is_some()
        || lookup_active_iter(types, elem, active_iter_types).is_some()
    {
        return false;
    }
    let Some(res) = cast_op.result else {
        return false;
    };
    uses.walk_value_uses(func, res, true, |v, use_op| match &use_op.kind {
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
        _ => UseStep::Escape,
    })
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
        } if interns.str(*name) == Some("typed_swap_nonoverlapping")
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
        } if matches!(interns.str(*name), Some("copy" | "copy_nonoverlapping"))
            && args.len() == 3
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
        _ => UseStep::Escape,
    })
}

/// True when `callee` is a direct call to an `alloc` backing-storage deallocator
/// (`ManagedDealloc::deallocate_managed` or `Allocator::deallocate`).
fn is_alloc_deallocate_callee(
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
    if !is_alloc_backing_storage_item(item, callee_interns) {
        return false;
    }
    let (_, path) = semantic_ops::item_origin_info(item, callee_interns);
    path.ends_with("::deallocate_managed") || path.ends_with("::deallocate")
}

/// True when `cast_op` casts a non-iterator pointer to `*mut u8` / `*const u8` whose result ONLY
/// flows (through `Copy`/`Move` and same-pointee `*u8`/`NonNull<u8>` casts) into the pointer
/// argument of `StandardOperation::TypedDeallocRaw` or an `alloc` backing-storage deallocator
/// (`ManagedDealloc::deallocate_managed` / `Allocator::deallocate`), e.g. `rc::Weak::drop` /
/// `arc::Weak::drop` freeing an already-dropped `RcInner`/`ArcInner` allocation.
fn is_typed_dealloc_raw_ptr_cast(
    table: &BTreeMap<JsName, LinkItem>,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    uses: &FuncUses<'_>,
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
        ptr_pointee_unpeeled(types, *from),
        ptr_pointee_unpeeled(types, *to),
    ) else {
        return false;
    };
    if !types.byte_element(types.peeled(to_pt)) {
        return false;
    }
    let elem = unwrap_seq_and_maybe_uninit_keeping_iter(types, from_pt, active_iter_types);
    if lookup_active_iter(types, from_pt, active_iter_types).is_some()
        || lookup_active_iter(types, elem, active_iter_types).is_some()
    {
        return false;
    }
    let Some(res) = cast_op.result else {
        return false;
    };
    uses.walk_value_uses(func, res, true, |v, use_op| match &use_op.kind {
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
            && ptr_pointee_unpeeled(types, *cf)
                .is_some_and(|p| types.byte_element(types.peeled(p)))
            && ptr_pointee_unpeeled(types, *ct)
                .is_some_and(|p| types.byte_element(types.peeled(p))) =>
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
        } if args.len() == 3
            && args[1] == v
            && args[0] != v
            && args[2] != v
            && is_alloc_deallocate_callee(table, interns, *link_name) =>
        {
            UseStep::Matched
        }
        _ => UseStep::Escape,
    })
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

/// True when `root_val` ONLY flows (through `Copy`/`Move` and same-peeled non-union non-iter
/// pointer casts) into safe `BorrowView([Proj::Deref])` reborrows (`&T` / `&mut T`) or audited
/// direct `Drop([Proj::Deref])` calls (`ptr::drop_in_place`).
fn raw_ptr_only_feeds_safe_reborrow_or_drop(
    func: &Func,
    types: &TypeTable,
    uses: &FuncUses<'_>,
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
            OpKind::BorrowView {
                root: Root::Value(r),
                path: bpath,
                ..
            } if *r == v && bpath.as_slice() == [Proj::Deref] => UseStep::Matched,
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
            _ => UseStep::Escape,
        }
    })
}

/// True when `RawView { root, path, .. }` projects cleanly (never crossing a union, enum
/// downcast, subslice, or stepping into a direct map or active iterator) to a non-iterator pointee
/// (e.g. `*const UnsafeCell<T>` in `MutexGuard::deref` / `RefCell::borrow` or `&raw mut slice[i]`
/// in `Vec::Drain::drop`) whose result ONLY flows through same-peeled non-union casts into safe
/// `BorrowView([Proj::Deref])` references (`&T` / `&mut T`) or audited direct `Drop([Proj::Deref])`
/// calls, never escaping or being observed as a raw pointer.
fn raw_view_only_feeds_safe_reborrow(
    func: &Func,
    types: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    uses: &FuncUses<'_>,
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
    for step in path {
        if active_iter_types.contains_key(&cur)
            || lookup_active_iter(types, cur, active_iter_types).is_some()
            || map::collection_kind_of(types, cur).is_some()
        {
            return false;
        }
        match step {
            Proj::Deref => {
                let p = types.peeled(cur);
                let Some(desc) = types.get(p) else {
                    return false;
                };
                match &desc.kind {
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                        cur = *pointee;
                    }
                    TypeKind::Adt { args, .. }
                        if desc.candidate() == RepresentationCandidate::Box =>
                    {
                        let Some(&pointee) = args.first() else {
                            return false;
                        };
                        cur = pointee;
                    }
                    _ => return false,
                }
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
                if is_transparent_unwrap_step(types, cur, *field_ty) {
                    cur = *field_ty;
                    continue;
                }
                let is_struct_or_tuple = |t: TypeId| {
                    matches!(
                        types.get(t).map(|d| &d.kind),
                        Some(
                            TypeKind::Adt {
                                kind: AdtKind::Struct { .. },
                                ..
                            } | TypeKind::Tuple(_)
                        )
                    )
                };
                if !(is_struct_or_tuple(cur) || is_struct_or_tuple(p)) {
                    return false;
                }
                cur = *field_ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                if types.crosses_transparent_union(cur) {
                    return false;
                }
                match types.get(types.peeled(cur)).map(|d| &d.kind) {
                    Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) => {
                        saw_index = true;
                        cur = *elem;
                    }
                    _ => return false,
                }
            }
            Proj::Downcast { .. } | Proj::Subslice { .. } => return false,
        }
    }
    if lookup_active_iter(types, cur, active_iter_types).is_some()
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
        uses,
        root_val,
        !allow_dead_slice_elem,
        active_iter_types,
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
                    _ => true,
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
        _ => false,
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
    for step in path {
        if active_iter_types.contains_key(&cur)
            || lookup_active_iter(types, cur, active_iter_types).is_some()
            || map::collection_kind_of(types, cur).is_some()
        {
            return false;
        }
        match step {
            Proj::Deref => {
                let p = types.peeled(cur);
                let Some(desc) = types.get(p) else {
                    return false;
                };
                match &desc.kind {
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                        cur = *pointee;
                    }
                    TypeKind::Adt { args, .. }
                        if desc.candidate() == RepresentationCandidate::Box =>
                    {
                        let Some(&pointee) = args.first() else {
                            return false;
                        };
                        cur = pointee;
                    }
                    _ => return false,
                }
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
                if is_transparent_unwrap_step(types, cur, *field_ty) {
                    cur = *field_ty;
                    continue;
                }
                let is_struct_or_tuple = |t: TypeId| {
                    matches!(
                        types.get(t).map(|d| &d.kind),
                        Some(
                            TypeKind::Adt {
                                kind: AdtKind::Struct { .. },
                                ..
                            } | TypeKind::Tuple(_)
                        )
                    )
                };
                if !(is_struct_or_tuple(cur) || is_struct_or_tuple(p)) {
                    return false;
                }
                saw_real_field = true;
                cur = *field_ty;
            }
            Proj::Downcast { .. }
            | Proj::Index(_)
            | Proj::ConstantIndex { .. }
            | Proj::Subslice { .. } => return false,
        }
    }
    saw_real_field
        && !ty_contains_map_or_iter(types, cur, active_iter_types)
        && !ty_contains_map_or_iter(types, res_ty, active_iter_types)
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
    item_role: AuditItemRole,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    audited_vtables: &BTreeSet<(TypeId, Option<DefinitionId>)>,
    audited_traits: &BTreeSet<DefinitionId>,
    unaudited_traits: &BTreeSet<DefinitionId>,
    fn_ptr_audit: &FnPtrAudit,
    is_audited_fn: &dyn Fn(&str) -> bool,
    memo: &mut AuditTypeMemo,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    audit: &mut TypeAudit,
) {
    let val_ty = |v: ValueId| func.values.get(v).map(|d| d.ty);
    let reached = crate::analysis::byte_views::reachable_blocks(func, types);
    let mut def_map: Vec<Option<&OpKind>> = vec![None; func.values.len()];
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
    let mut lazy_single_pred_params: Option<BTreeMap<ValueId, ValueId>> = None;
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

    for (bi, block) in func.blocks.iter().enumerate() {
        let b_id = RBlockId(bi as u32);
        if !reached.contains(&b_id) {
            continue;
        }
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
                    // `value::clone_struct_inline` clones committed native iterators via
                    // `shallow_clone` (`Object.assign({}, v)`). Single-use `OpKind::Copy` is a
                    // move-equivalent transfer safe for any iterator shape; `OpKind::Deref` or
                    // multi-use `OpKind::Copy` forces snapshot `{ a, i }` iterators so cloned
                    // cursors remain independent.
                    let needs_snapshot = matches!(op.kind, OpKind::Deref(_)) || {
                        let u = lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                        u.op_uses.get(src.0 as usize).map_or(0, Vec::len)
                            + u.term_uses.get(src.0 as usize).map_or(0, Vec::len)
                            > 1
                    };
                    if needs_snapshot {
                        if let Some(ty) = val_ty(*src) {
                            if matches!(op.kind, OpKind::Copy(_)) {
                                memo.collect_iter_maps_by_value(
                                    types,
                                    ty,
                                    active_iter_types,
                                    &mut audit.maps_with_iter_copy,
                                );
                            }
                        }
                        if let Some(ty) = res_ty {
                            memo.collect_iter_maps_by_value(
                                types,
                                ty,
                                active_iter_types,
                                &mut audit.maps_with_iter_copy,
                            );
                        }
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
                    // Check exact unpeeled `active_iter_types` BEFORE transparent-wrap skipping so
                    // constructing a transparent iterator struct (e.g. `Keys { inner: iter }`) still
                    // disqualifies its owning maps.
                    if let Some(owners) = active_iter_types.get(ty) {
                        audit.disqualified_maps.extend(owners.iter().copied());
                    }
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
                        if let Some((_, owners)) = lookup_active_iter(types, *ty, active_iter_types)
                        {
                            audit.disqualified_maps.extend(owners.iter().copied());
                        }
                    }
                }
                OpKind::Field { base, .. } => {
                    if let Some(ty) = val_ty(*base) {
                        let unpeeled_base = unpeeled_pointee_or_self(types, ty);
                        // Reading a field directly out of a transparent active iterator/entry
                        // (e.g. `keys.inner`) must still disqualify even though the inner field is
                        // transparent.
                        if let Some(owners) = active_iter_types.get(&unpeeled_base) {
                            audit.disqualified_maps.extend(owners.iter().copied());
                        }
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
                            if let Some(owners) = deref_iter_maps(types, ty, active_iter_types) {
                                audit.disqualified_maps.extend(owners.iter().copied());
                            }
                        }
                    }
                }
                OpKind::SetField { base, .. } => {
                    if let Some(ty) = val_ty(*base) {
                        if let Some((_, map_ty)) = map::deref_collection_kind(types, ty) {
                            audit.disqualified_maps.insert(map_ty);
                        }
                        if let Some(owners) = deref_iter_maps(types, ty, active_iter_types) {
                            audit.disqualified_maps.extend(owners.iter().copied());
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
                    let is_identity_same_pointee_raw_view = path.as_slice() == [Proj::Deref]
                        && func.root_ty(*root).zip(res_ty).is_some_and(|(r_ty, d_ty)| {
                            is_same_pointee_allowed_ptr_cast(
                                types,
                                r_ty,
                                d_ty,
                                item_role,
                                active_iter_types,
                            )
                        })
                        && op.result.is_some_and(|res| {
                            let uses = lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                            raw_view_only_feeds_same_pointee_cast(
                                func,
                                types,
                                uses,
                                &def_map,
                                item_role,
                                active_iter_types,
                                res,
                            )
                        });
                    let is_map_free_sibling_field_raw_view =
                        func.root_ty(*root).zip(res_ty).is_some_and(|(r_ty, d_ty)| {
                            is_map_free_field_raw_view(types, r_ty, path, d_ty, active_iter_types)
                        });
                    let is_safe_reborrow_raw_view =
                        func.root_ty(*root)
                            .zip(op.result)
                            .is_some_and(|(r_ty, res)| {
                                let uses = lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                                raw_view_only_feeds_safe_reborrow(
                                    func,
                                    types,
                                    r_ty,
                                    path,
                                    uses,
                                    res,
                                    active_iter_types,
                                )
                            });
                    if !is_slice_ptr_raw_view
                        && !is_fmt_placeholder_raw_view
                        && !is_typed_swap_raw_view
                        && !is_identity_same_pointee_raw_view
                        && !is_map_free_sibling_field_raw_view
                        && !is_safe_reborrow_raw_view
                    {
                        if let Some(r_ty) = func.root_ty(*root) {
                            disqualify_all_maps(r_ty, memo, audit);
                        }
                        if let Some(ty) = res_ty {
                            disqualify_all_maps(ty, memo, audit);
                        }
                    }
                    if let Some(r_ty) = func.root_ty(*root) {
                        if !item_role.box_internal {
                            disqualify_all_boxes(r_ty, memo, audit);
                        }
                    }
                    if let Some(ty) = res_ty {
                        if !item_role.box_internal {
                            disqualify_all_boxes(ty, memo, audit);
                        }
                    }
                }
                OpKind::Cast { v, kind, from, to } => {
                    let is_same_elem_ptr_cast =
                        matches!(
                            kind,
                            CastKind::PtrToPtr
                                | CastKind::PointerCoercion
                                | CastKind::Subtype
                                | CastKind::Transmute
                        ) && val_ty(*v).zip(res_ty).is_some_and(|(s, d)| {
                            is_same_pointee_allowed_ptr_cast(
                                types,
                                s,
                                d,
                                item_role,
                                active_iter_types,
                            )
                        });
                    let is_dyn_coercion = matches!(kind, CastKind::PointerCoercion)
                        && val_ty(*v).zip(res_ty).is_some_and(|(s, d)| {
                            is_audited_dyn_coercion(types, s, d, audited_vtables)
                        });
                    let is_fmt_placeholder_cast = matches!(
                        kind,
                        CastKind::PtrToPtr
                            | CastKind::PointerCoercion
                            | CastKind::Subtype
                            | CastKind::Transmute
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
                    let is_alloc_raw_vec_cast = item_role.alloc_backing_storage
                        && matches!(
                            kind,
                            CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype
                        )
                        && val_ty(*v).zip(res_ty).is_some_and(|(s, d)| {
                            is_alloc_u8_container_ptr_cast(types, s, d, active_iter_types)
                        });
                    let is_null_check_cast = matches!(
                        kind,
                        CastKind::Transmute | CastKind::PointerExposeProvenance
                    ) && ptr_pointee_unpeeled(types, *from).is_some()
                        && matches!(
                            types.get(types.peeled(*to)).map(|d| &d.kind),
                            Some(TypeKind::Integer { .. })
                        )
                        && op.result.is_some()
                        && {
                            let uses = lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                            is_null_check_ptr_cast(
                                func,
                                types,
                                uses,
                                &def_map,
                                op,
                                active_iter_types,
                            )
                        };
                    let is_zst_sentinel_cast = matches!(kind, CastKind::PtrToPtr)
                        && op.result.is_some()
                        && ptr_pointee_unpeeled(types, *to).is_some_and(|pt| types.is_zst(pt))
                        && {
                            let uses = lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                            is_zst_ptr_sentinel_cast(
                                func,
                                types,
                                uses,
                                &def_map,
                                op,
                                active_iter_types,
                            )
                        };
                    let is_typed_dealloc_raw_cast =
                        matches!(kind, CastKind::PtrToPtr | CastKind::Transmute)
                            && op.result.is_some()
                            && ptr_pointee_unpeeled(types, *to)
                                .is_some_and(|pt| types.byte_element(types.peeled(pt)))
                            && {
                                let uses = lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                                is_typed_dealloc_raw_ptr_cast(
                                    table,
                                    func,
                                    types,
                                    interns,
                                    uses,
                                    op,
                                    active_iter_types,
                                )
                            };
                    let is_safe_reborrow_ptr_cast = matches!(
                        kind,
                        CastKind::PtrToPtr
                            | CastKind::Transmute
                            | CastKind::PointerCoercion
                            | CastKind::Subtype
                    ) && val_ty(*v).zip(res_ty).is_some_and(
                        |(s, d)| is_same_peeled_non_iter_ptr_cast(types, s, d, active_iter_types),
                    ) && op.result.is_some_and(|res| {
                        let uses = lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                        raw_ptr_only_feeds_safe_reborrow_or_drop(
                            func,
                            types,
                            uses,
                            res,
                            true,
                            active_iter_types,
                        )
                    });
                    let skip_map_disqualify = is_same_elem_ptr_cast
                        || is_alloc_raw_vec_cast
                        || is_dyn_coercion
                        || is_fmt_placeholder_cast
                        || is_null_check_cast
                        || is_zst_sentinel_cast
                        || is_typed_dealloc_raw_cast
                        || is_safe_reborrow_ptr_cast;
                    if let Some(s_ty) = val_ty(*v) {
                        if !skip_map_disqualify {
                            disqualify_all_maps(s_ty, memo, audit);
                        }
                        if !item_role.box_internal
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
                    let is_const_meta = (args.is_empty()
                        && matches!(
                            interns.str(*name),
                            Some(
                                "size_of"
                                    | "min_align_of"
                                    | "pref_align_of"
                                    | "needs_drop"
                                    | "type_id"
                                    | "type_name"
                                    | "assert_inhabited"
                            )
                        ))
                        || (matches!(
                            interns.str(*name),
                            Some("size_of_val" | "align_of_val" | "min_align_of_val")
                        ) && args
                            .first()
                            .and_then(|&a| val_ty(a))
                            .is_some_and(|ty| is_non_iter_ptr(types, ty, active_iter_types)));
                    // Pointer arithmetic (`offset`/`arith_offset`) and element-distance queries
                    // (`ptr_offset_from`/`ptr_offset_from_unsigned`) over elements of a container
                    // struct `T` (e.g. `slice::IterMut<Service>`, `Vec::drain::Drain<Service>`)
                    // only touch `$o` and never observe a nested collection field's JS carrier.
                    let is_container_ptr_offset =
                        (matches!(interns.str(*name), Some("offset" | "arith_offset"))
                            && args.first().and_then(|&a| val_ty(a)).is_some_and(|ty| {
                                is_non_map_elem_ptr(types, ty, active_iter_types)
                            }))
                            || (matches!(
                                interns.str(*name),
                                Some("ptr_offset_from" | "ptr_offset_from_unsigned")
                            ) && args.len() >= 2
                                && args[..2].iter().all(|&a| {
                                    val_ty(a).is_some_and(|ty| {
                                        is_non_map_elem_ptr(types, ty, active_iter_types)
                                    })
                                })
                                && targs.iter().all(|&ty| {
                                    !is_direct_map_or_iter(types, ty, active_iter_types)
                                }));
                    // `core::mem::swap` / `core::mem::replace` (`typed_swap_nonoverlapping::<T>`)
                    // over a container enum/struct `T` that is NOT directly a native collection or
                    // active iterator uses `nested_clone.map` and object property overwrite without
                    // touching the nested map's baseline fields.
                    let is_container_typed_swap = interns.str(*name)
                        == Some("typed_swap_nonoverlapping")
                        && targs.first().is_some_and(|&ty| {
                            !is_direct_map_or_iter(types, ty, active_iter_types)
                        });
                    // Typed element copy (`copy` / `copy_nonoverlapping` e.g. `Vec::Drain` tail
                    // shift) over a non-union container `T` whose JS value is never directly a
                    // native `Map`/`Set` or active iterator uses `nested_clone.map` and top-level
                    // element overwrite without inspecting nested collection fields.
                    let is_container_typed_copy =
                        matches!(interns.str(*name), Some("copy" | "copy_nonoverlapping"))
                            && args.len() == 3
                            && targs.first().is_some_and(|&elem_ty| {
                                is_plain_copy_container_ty(types, elem_ty, active_iter_types, 0)
                                    && args[..2].iter().all(|&a| {
                                        val_ty(a)
                                            .and_then(|pty| ptr_pointee_unpeeled(types, pty))
                                            .is_some_and(|pt| {
                                                types.peeled(pt) == types.peeled(elem_ty)
                                                    && is_plain_copy_container_ty(
                                                        types,
                                                        pt,
                                                        active_iter_types,
                                                        0,
                                                    )
                                            })
                                    })
                            });
                    if !is_const_meta
                        && !is_container_ptr_offset
                        && !is_container_typed_swap
                        && !is_container_typed_copy
                    {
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
                                    let owners =
                                        deref_iter_maps(types, iter_ty, active_iter_types)?;
                                    let map_ty = *owners.iter().next()?;
                                    Some((map_ty, CollectionItemOp::BTreeOrdered(*std_op)))
                                } else {
                                    None
                                }
                            });
                            if let Some((map_ty, op_kind)) = call_op {
                                if matches!(
                                    op_kind,
                                    CollectionItemOp::Basic(
                                        MapOp::Entry | MapOp::IterMut | MapOp::ValuesMut
                                    )
                                ) {
                                    audit.maps_with_mut_handle.insert(map_ty);
                                } else if op_kind == CollectionItemOp::Basic(MapOp::GetMut)
                                    && active_maps.contains(&map_ty)
                                {
                                    if let Some(res) = op.result {
                                        let uses =
                                            lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                                        if !get_mut_result_is_local_only(
                                            func, uses, b_id, op_idx, res,
                                        ) {
                                            audit.maps_with_mut_handle.insert(map_ty);
                                        }
                                    }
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
                        RCallee::Indirect {
                            function,
                            signature,
                        } => {
                            // Tier A: local constant-target resolution (traces `Copy`/`Move`/
                            // `Cast(PointerCoercion|Subtype)` and single-pred block params to a
                            // known audited function symbol).
                            let sp = lazy_single_pred_params
                                .get_or_insert_with(|| build_single_pred_params(func));
                            let tier_a_target = resolve_indirect_fn_target(
                                func, types, interns, &def_map, sp, *function,
                            );
                            let indirect_audited = if let Some(target_str) = tier_a_target {
                                if is_audited_fn(target_str) {
                                    if let Some(info) = supported_map_items.get(target_str) {
                                        if active_maps.contains(&info.map_ty) {
                                            match info.op {
                                                CollectionItemOp::Basic(
                                                    MapOp::GetMut
                                                    | MapOp::Entry
                                                    | MapOp::IterMut
                                                    | MapOp::ValuesMut,
                                                ) => {
                                                    audit.maps_with_mut_handle.insert(info.map_ty);
                                                }
                                                CollectionItemOp::Basic(MapOp::Get) => {
                                                    if let Some(res) = op.result {
                                                        let uses =
                                                            lazy_uses.get_or_insert_with(|| {
                                                                FuncUses::build(func)
                                                            });
                                                        if !get_result_is_identity_free(
                                                            func, uses, res,
                                                        ) {
                                                            audit
                                                                .maps_with_get_identity
                                                                .insert(info.map_ty);
                                                        }
                                                    }
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                    true
                                } else {
                                    false
                                }
                            } else {
                                // Tier B: closed-world `FnPtr` signature audit.
                                fn_ptr_audit.is_sig_audited(types, *signature)
                            };
                            if !indirect_audited {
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
                        RCallee::Runtime { .. } | RCallee::Foreign { .. } => {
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
                OpKind::NativeMap(nm) if active_maps.contains(&nm.meta.map_ty) => {
                    match audit.baked_native_map_meta.entry(nm.meta.map_ty) {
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
        if lookup_active_iter(types, ty, active_iter_types).is_some() {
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
    if lookup_active_iter(types, ty, active_iter_types).is_some() {
        ty
    } else {
        types.peeled(ty)
    }
}

fn ptr_pointee_unpeeled(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let p = types.peeled(ty);
    match types.get(p).map(|d| &d.kind)? {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            Some(*pointee)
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
        && !is_direct_map_or_iter(types, ea, active_iter_types)
        && !is_direct_map_or_iter(types, eb, active_iter_types)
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

/// Host callback / task / try / `HostBox` markers only capture a Rust closure environment or boxed
/// value behind an opaque JS wrapper invoking the audited Rust body and drop glue; JS never
/// inspects or marshals captured or boxed fields. (`rawtojs` / `rawfromjs` pass raw Rust values
/// directly as `JsValue` and MUST remain excluded.)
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
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    for step in path {
        if let Proj::Field { ty: field_ty, .. } = step {
            if let Some(owners) = active_iter_types.get(&ty) {
                disqualified.extend(owners.iter().copied());
                return;
            }
            if types.is_zst(*field_ty) || is_transparent_unwrap_step(types, ty, *field_ty) {
                ty = *field_ty;
                continue;
            }
            if let Some((_, map_ty)) = map::collection_kind_of(types, ty) {
                disqualified.insert(map_ty);
                return;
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
            utf16_str_enabled: cx.heap.utf16_str_enabled,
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
            utf16_str_enabled: cx.heap.utf16_str_enabled,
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
                    return interns.types.get(k_ty).is_some_and(|k| {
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
                                        interns.types.get(elem).map(|d| &d.kind),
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
    opts: MapRewriteOpts,
    cfg: MapLowerConfig,
    discarding_hasher_callees: Vec<(JsName, usize)>,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "collection group validation reads linker tables, iterator drop glues, audit flags, and repr context across all MapOp variants"
)]
fn validate_collection_group_items(
    table: &BTreeMap<JsName, LinkItem>,
    kind: NativeCollectionKind,
    group: &BTreeSet<TypeId>,
    items_for_group: &[JsName],
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    into_iter_drop_glues: &BTreeSet<JsName>,
    audit: &TypeAudit,
    element_glue: Option<&JsName>,
    cx: &ReprCx<'_>,
    locked_map_configs: Option<&BTreeMap<TypeId, (MapRewriteOpts, MapLowerConfig)>>,
) -> Result<ValidatedMapRewrites, String> {
    let canon_map_ty = *group.iter().next().expect("non-empty map group");
    let bstr = true;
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
            )
        });
    let mut map_cfg = MapLowerConfig { bstr, preserve_key };

    let has_value_ref_iter = items_for_group.iter().any(|name| {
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
                        | HashIterFamily::HostIter
                        | HashIterFamily::HostIterMut,
                    ),
                ) => true,
                _ => false,
            })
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
                    ) | CollectionItemOp::HashAux(HashAuxOp::IterNext(
                        HashIterFamily::HostIter
                            | HashIterFamily::HostIterMut
                            | HashIterFamily::HostKeys
                            | HashIterFamily::MapValues
                            | HashIterFamily::MapValuesMut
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
    let tier1 =
        if !preserve_key && !(kind == NativeCollectionKind::HostHashMap && any_inlined_raw_map) {
            let mut group_tier1: Option<Option<Tier1Layout>> = None;
            for &m in group {
                let t1 = sample_interns_for(m).and_then(|interns| {
                    map::classify_tier1_layout(&interns.types, interns, kind, m, has_host_iter)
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
    let unboxed_values = tier1.is_none()
        && !preserve_key
        && !has_mut_handle
        && !get_identity
        && !has_value_ref_iter
        && group.iter().all(|&m| {
            sample_interns_for(m).is_some_and(|interns| {
                map::collection_value_ty(&interns.types, kind, m).is_some_and(|raw_v_ty| {
                    let peeled = interns.types.peeled(raw_v_ty);
                    interns.types.get(peeled).is_some_and(|d| !d.js.is_indirect)
                        && map::value_is_provably_non_undefined(
                            &interns.types,
                            raw_v_ty,
                            cx.heap.fat_str,
                        )
                })
            })
        });
    let mut opts = MapRewriteOpts {
        unboxed_values,
        tier1,
        iter_snapshot,
    };

    // Pin to any previously committed post-Phase-O config so un-inlined methods and `NativeBody`
    // rewrites cannot diverge from `OpKind::NativeMap` ops already inlined into callers.
    if let Some(locked) = locked_map_configs {
        let mut group_locked: Option<(MapRewriteOpts, MapLowerConfig)> = None;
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
        if let Some((prev_opts, prev_cfg)) = group_locked {
            if (prev_opts.unboxed_values && !opts.unboxed_values)
                || (!prev_cfg.preserve_key && map_cfg.preserve_key)
                || (prev_opts.tier1.is_some() && opts.tier1 != prev_opts.tier1)
                || (!prev_opts.iter_snapshot && opts.iter_snapshot)
                || prev_cfg.bstr != map_cfg.bstr
            {
                return Err(
                    "legality.post-o-map-config-drift post-O audit stricter than prior config"
                        .to_owned(),
                );
            }
            opts = prev_opts;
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
            if !baked.unboxed_values {
                opts.unboxed_values = false;
            } else if !opts.unboxed_values {
                return Err(
                    "legality.post-o-baked-meta-drift baked unboxed NativeMap conflicts with boxed audit"
                        .to_owned(),
                );
            }
            if baked.preserve_key {
                map_cfg.preserve_key = true;
            } else if map_cfg.preserve_key {
                return Err(
                    "legality.post-o-baked-meta-drift baked non-preserved key conflicts with preserve_key"
                        .to_owned(),
                );
            }
            match baked.kind {
                mires_jir_ssa::repr::NativeMapKind::JsMap
                | mires_jir_ssa::repr::NativeMapKind::JsSet => {
                    opts.tier1 = None;
                }
                mires_jir_ssa::repr::NativeMapKind::Tier1Map
                | mires_jir_ssa::repr::NativeMapKind::Tier1Set => {
                    if opts.tier1.is_none() {
                        return Err(
                            "legality.post-o-baked-meta-drift baked Tier1 NativeMap conflicts with JsMap audit"
                                .to_owned(),
                        );
                    }
                }
            }
        }
    }
    let tier1 = opts.tier1;
    let check_ssa_baked_meta = |ssa_func: &VerifiedFunc<PreAbi>| -> Result<(), String> {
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
        Ok(())
    };

    let mut rewrites: Vec<(JsName, NativeBody)> = Vec::with_capacity(items_for_group.len());
    let mut ssa_bodies: Vec<(JsName, VerifiedFunc<PreAbi>)> = Vec::new();
    let mut noop_drops: Vec<JsName> = Vec::new();
    let mut inline_ops: Vec<(JsName, MapInlineOp)> = Vec::new();
    let mut discarding_hasher_callees: Vec<(JsName, usize)> = Vec::new();
    for name in items_for_group {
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
        let item_map_ty = match info.aux_ty {
            None => info.map_ty,
            Some(_) => group
                .iter()
                .copied()
                .find(|&m| interns.types.get(m).is_some())
                .unwrap_or(canon_map_ty),
        };
        if let Some(desc) = interns.types.get(item_map_ty) {
            let abi_ok = desc.abi() == NominalAbi::Rust
                || (kind == NativeCollectionKind::HostHashMap
                    && desc.abi() == NominalAbi::Transparent);
            let boundary_ok = desc.boundary() == PinnedBoundary::None
                || (kind == NativeCollectionKind::HostHashMap
                    && desc.boundary() == PinnedBoundary::Host);
            if !abi_ok
                || !boundary_ok
                || (kind == NativeCollectionKind::BTreeMap
                    && desc.allocator() != AllocatorIdentity::Global)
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
            utf16_str_enabled: cx.heap.utf16_str_enabled,
        };
        let native_body = match info.op {
            CollectionItemOp::Basic(map_op)
                if kind == NativeCollectionKind::BTreeMap
                    && !matches!(
                        map_op,
                        MapOp::Entry | MapOp::GetKeyValue | MapOp::RemoveEntry
                    ) =>
            {
                match semantic_ops::rewrite_map_with_opts(&lcx, map_cfg, opts.unboxed_values) {
                    Ok(rewrite) => {
                        if map_op == MapOp::WithHasher {
                            discarding_hasher_callees.push((name.clone(), 0));
                        } else if map_op == MapOp::WithCapacityAndHasher {
                            discarding_hasher_callees.push((name.clone(), 1));
                        }
                        if map_op == MapOp::Drop && element_glue.is_none() {
                            noop_drops.push(name.clone());
                        }
                        if let Some(ssa_func) = item.jir.body_item_id().and_then(|item_id| {
                            map::try_build_ssa_op(item_id, &lcx, kind, map_op, opts, map_cfg)
                        }) {
                            check_ssa_baked_meta(&ssa_func)?;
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
                        if map_op == MapOp::WithHasher {
                            discarding_hasher_callees.push((name.clone(), 0));
                        } else if map_op == MapOp::WithCapacityAndHasher {
                            discarding_hasher_callees.push((name.clone(), 1));
                        }
                        if map_op == MapOp::Drop && element_glue.is_none() {
                            noop_drops.push(name.clone());
                        }
                        if map_op == MapOp::Entry {
                            if let Some(mut meta) =
                                map::classify_entry_meta(&lcx, kind, item_map_ty, opts, map_cfg)
                            {
                                // Tag both `Entry` and its shared `EntryAux` helpers with the
                                // group's canonical `TypeId` so `map_entry.rs` matches them.
                                meta.map_ty = canon_map_ty;
                                inline_ops.push((name.clone(), MapInlineOp::Entry(meta)));
                            }
                        } else if let Some(ssa_func) = item.jir.body_item_id().and_then(|item_id| {
                            map::try_build_ssa_op(item_id, &lcx, kind, map_op, opts, map_cfg)
                        }) {
                            check_ssa_baked_meta(&ssa_func)?;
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
                match map::rewrite_hash_aux(&lcx, kind, item_map_ty, aux_op, opts, map_cfg) {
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
                            inline_ops.push((
                                name.clone(),
                                MapInlineOp::EntryAux {
                                    map_ty: canon_map_ty,
                                    op: aux_op,
                                },
                            ));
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
        opts,
        cfg: map_cfg,
        discarding_hasher_callees,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "collection commitment records per-map decisions, shared-group rewrites, and aux iterator metadata"
)]
fn commit_collections(
    maps: &BTreeMap<TypeId, MapPlanEntry>,
    iter_to_maps: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    aux_peeled: &BTreeMap<TypeId, TypeId>,
    final_map_items: &BTreeMap<TypeId, Vec<JsName>>,
    final_groups: &[BTreeSet<TypeId>],
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    mut validated_rewrites: BTreeMap<TypeId, ValidatedMapRewrites>,
    outcome: &mut ReprOutcome,
) -> BTreeMap<TypeId, (MapRewriteOpts, MapLowerConfig)> {
    let mut committed_configs: BTreeMap<TypeId, (MapRewriteOpts, MapLowerConfig)> = BTreeMap::new();
    let mut canon_of: BTreeMap<TypeId, TypeId> = BTreeMap::new();
    for group in final_groups {
        let Some(&canon) = group.iter().next() else {
            continue;
        };
        for &m in group {
            canon_of.insert(m, canon);
        }
    }
    let mut group_meta: BTreeMap<TypeId, (MapRewriteOpts, MapLowerConfig, bool)> = BTreeMap::new();
    for (&canon, validated) in &validated_rewrites {
        group_meta.insert(
            canon,
            (validated.opts, validated.cfg, validated.tier1.is_some()),
        );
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
#[expect(
    clippy::too_many_arguments,
    reason = "post-rcfree refinement receives linker tables, map/iter ownership, committed configs, and outcome"
)]
fn refine_drops_after_rcfree(
    table: &BTreeMap<JsName, LinkItem>,
    maps: &BTreeMap<TypeId, MapPlanEntry>,
    iter_to_maps: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    final_map_items: &BTreeMap<TypeId, Vec<JsName>>,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    committed_map_configs: &BTreeMap<TypeId, (MapRewriteOpts, MapLowerConfig)>,
    cx: &ReprCx<'_>,
    outcome: &mut ReprOutcome,
) {
    if outcome.committed_rcfree_types.is_empty() || committed_map_configs.is_empty() {
        return;
    }
    let committed_rcfree = outcome.committed_rcfree_types.clone();
    let mut refined_items: BTreeSet<JsName> = BTreeSet::new();
    for (&map_ty, &(opts, map_cfg)) in committed_map_configs {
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
                native_string_enabled: cx.heap.native_string_enabled,
                native_vec_enabled: cx.heap.native_vec_enabled,
                fat_str: cx.heap.fat_str,
                utf16_str_enabled: cx.heap.utf16_str_enabled,
            };
            match info.op {
                CollectionItemOp::Basic(map_op @ (MapOp::Drop | MapOp::Clear)) => {
                    if let Some(ssa_func) = item.jir.body_item_id().and_then(|item_id| {
                        map::try_build_ssa_op(item_id, &lcx, entry.kind, map_op, opts, map_cfg)
                    }) {
                        outcome.bodies.remove(name);
                        outcome.ssa_bodies.insert(name.clone(), ssa_func);
                        if map_op == MapOp::Drop {
                            outcome.noop_drop_glues.insert(name.clone());
                        }
                    } else if entry.kind != NativeCollectionKind::BTreeMap {
                        if let Ok(rewrite) = map::rewrite_collection_with_config_and_rcfree(
                            &lcx,
                            entry.kind,
                            map_op,
                            opts,
                            map_cfg,
                            &committed_rcfree,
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
                    if let Ok(rewrite) = map::rewrite_hash_aux_with_rcfree(
                        &lcx,
                        entry.kind,
                        aux_map_ty,
                        aux_op,
                        opts,
                        map_cfg,
                        &committed_rcfree,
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
                _ => {}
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
        TypeKind::Bool => Some(ConstTree::Scalar { bits: 0, bytes: 1 }),
        TypeKind::Integer { width, .. } => Some(ConstTree::Scalar {
            bits: 0,
            bytes: (width.bits() / 8) as u8,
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
        _ => None,
    }
}

/// Authenticates reachable `RandomState::{new, default}` constructors fail-closed against the
/// `crate_id`s of canonical `BoundaryKind::StdHashMap | BoundaryKind::StdHashSet` ADTs.
pub(crate) fn authenticate_random_state_ctors(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut std_hash_crates: BTreeSet<u64> = BTreeSet::new();
    let mut scanned_tables: HashSet<TypeTableKey> = HashSet::new();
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
                _ => {}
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
                _ => return false,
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
        let mut rewritten = func.clone();
        let mut changed = false;
        let mut cfg_changed = false;

        for block in &mut rewritten.blocks {
            let mut new_plain = Vec::with_capacity(block.plain_ops.len());
            for mut op in std::mem::take(&mut block.plain_ops) {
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
                                    zero_const_tree_for_scalar_struct(&interns.types, res_ty, 0)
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
            block.plain_ops = new_plain;

            if let RTerm::Invoke {
                op,
                normal,
                unwind: _,
            } = &block.term
            {
                let raw_op = op.as_op();
                if is_auth_rs_call(raw_op) {
                    match raw_op.result {
                        None => {
                            let target = normal.clone();
                            block.term = RTerm::Goto(target);
                            changed = true;
                            cfg_changed = true;
                        }
                        Some(res) if !value_has_any_use(&uses, res) => {
                            let target = normal.clone();
                            block.term = RTerm::Goto(target);
                            changed = true;
                            cfg_changed = true;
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
                                    zero_const_tree_for_scalar_struct(&interns.types, res_ty, 0)
                                {
                                    let const_op = Op {
                                        result: Some(res),
                                        kind: OpKind::Const(zero_tree),
                                        origin: raw_op.origin,
                                    };
                                    let target = normal.clone();
                                    block.plain_ops.push(const_op);
                                    block.term = RTerm::Goto(target);
                                    changed = true;
                                    cfg_changed = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        if !changed {
            continue;
        }
        if cfg_changed {
            let cfg = crate::opt::dce::CfgCache::new();
            let _ = crate::opt::dce::jump_thread::remove_unreachable_blocks(&mut rewritten, &cfg);
        }
        crate::opt::dce::cleanup::compact_values(&mut rewritten);
        let carriers = crate::opt::observed_carriers(&rewritten);
        if let Ok(verified_new) =
            rewritten.into_verified_carriers::<PreAbi>(&interns.types, carriers)
        {
            funcs.insert(name.clone(), Ok(verified_new));
            modified.insert(name);
        }
    }
    modified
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

        // 2. OpKind::Repeat on Iter (bulk repeat not supported for native iterators)
        run_case("repeat_iter", mk_sig(vec![f.iter_ty], f.unit), &|b| {
            let p = b.param(f.iter_ty, O);
            let _ = b.op(
                FuncBuilder::ENTRY,
                OpKind::Repeat { v: p, count: 2 },
                f.unit,
                O,
            );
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

        let active_iters = BTreeMap::from([(f.iter_ty, BTreeSet::from([f.map_ty]))]);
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

    #[expect(
        clippy::too_many_arguments,
        reason = "test helper constructs a LinkItem with explicit origin path and signature"
    )]
    fn mk_item_with_path(
        name: &str,
        crate_id: u64,
        id_hash: u64,
        debug_path: &str,
        path_id: mires_object::jir::StrId,
        interns: &Interns,
        semantic: BodySemantic,
        sig: Signature,
        refs: Vec<&str>,
        root: bool,
    ) -> LinkItem {
        let mut item = mk_item(name, id_hash, interns, semantic, sig.clone(), refs, root);
        item.debug_path = debug_path.to_owned();
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash: id_hash,
            },
            instantiation: u128::from(id_hash),
        };
        item.jir = crate::item::LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(item_id),
            ),
            Body::Function(FnBody {
                item: item_id,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic,
                signature: sig,
            }),
            crate::jir::origin::OriginTable::empty(path_id),
            std::sync::Arc::new(interns.clone()),
        );
        item
    }

    #[test]
    fn indirect_call_tier_a_and_tier_b_audit_and_fail_closed() {
        let mut f = build_plan_fixture();
        let helper_link = f.interns.intern_str("audited_helper");
        let disp_link = f.interns.intern_str("tier_b_dispatch");
        let helper_item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 500,
            },
            instantiation: 500,
        };
        let helper_ref = mires_object::jir::semantic::DirectItemRef {
            item: helper_item_id,
            link_name: helper_link,
        };
        let fn_def_ty = TypeId(200);
        let fn_ptr_ty = TypeId(201);
        let mut fn_def_desc = mk_desc(
            200,
            TypeKind::FnDef {
                def: helper_item_id.definition,
                instance: Some(helper_ref),
                sig: mires_object::jir::SigId(0),
            },
            0,
            false,
        );
        fn_def_desc.layout = LayoutFacts::zst();
        f.interns.types.insert(fn_def_desc);
        f.interns.types.insert(mk_desc(
            201,
            TypeKind::FnPtr {
                sig: mires_object::jir::SigId(0),
            },
            4,
            false,
        ));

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

        let add_helper = |prog: &mut TestProgram| {
            let sig = mk_sig(vec![f.iter_ref], f.unit);
            let item = mk_item(
                "audited_helper",
                500,
                &f.interns,
                BodySemantic::Ordinary,
                sig.clone(),
                vec![],
                false,
            );
            let mut b = FuncBuilder::new(helper_item_id, sig);
            let _ = b.param(f.iter_ref, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            prog.live.insert(item.name.clone());
            prog.table.insert(item.name.clone(), item);
            prog.funcs
                .insert(JsName::new("audited_helper".to_owned()), Ok(b.finish()));
        };

        // 1. Tier A: local constant target `Global(Function(audited_helper))` via `Copy` -> COMMITS!
        {
            let mut prog = build_base_program(&f, Some("tier_a_caller"));
            add_helper(&mut prog);
            let sig = mk_sig(vec![f.iter_ref], f.unit);
            let item = mk_item(
                "tier_a_caller",
                501,
                &f.interns,
                BodySemantic::Ordinary,
                sig.clone(),
                vec!["audited_helper"],
                false,
            );
            let mut b = FuncBuilder::new(item.jir.body().unwrap().item(), sig);
            let p = b.param(f.iter_ref, O);
            let fn_c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Function(helper_ref),
                    offset: 0,
                }),
                fn_ptr_ty,
                O,
            );
            let fn_cp = b.op(FuncBuilder::ENTRY, OpKind::Copy(fn_c), fn_ptr_ty, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Indirect {
                        function: fn_cp,
                        signature: fn_ptr_ty,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            prog.live.insert(item.name.clone());
            prog.table.insert(item.name.clone(), item);
            prog.funcs
                .insert(JsName::new("tier_a_caller".to_owned()), Ok(b.finish()));

            let out = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx);
            assert!(
                out.has_native_map(),
                "Tier-A indirect call to local constant audited function must commit BTreeMap"
            );
        }

        // 2. Tier B: closed-world `FnPtr` reified only from `FnDef(audited_helper)` and dispatched
        //    through an opaque parameter -> COMMITS; adding a `Transmute` to `fn_ptr_ty` FAILS CLOSED!
        for taint_with_transmute in [false, true] {
            let mut prog = build_base_program(&f, Some("tier_b_reifier"));
            add_helper(&mut prog);
            let disp_id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 503,
                },
                instantiation: 503,
            };
            let disp_sig = mk_sig(vec![fn_ptr_ty, f.iter_ref], f.unit);
            let disp_item = mk_item(
                "tier_b_dispatch",
                503,
                &f.interns,
                BodySemantic::Ordinary,
                disp_sig.clone(),
                vec![],
                false,
            );
            let mut db = FuncBuilder::new(disp_id, disp_sig);
            let fp_param = db.param(fn_ptr_ty, O);
            let it_param = db.param(f.iter_ref, O);
            db.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Indirect {
                        function: fp_param,
                        signature: fn_ptr_ty,
                    },
                    args: vec![it_param],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            db.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            prog.live.insert(disp_item.name.clone());
            prog.table.insert(disp_item.name.clone(), disp_item);
            prog.funcs
                .insert(JsName::new("tier_b_dispatch".to_owned()), Ok(db.finish()));

            let reifier_sig = mk_sig(vec![f.iter_ref], f.unit);
            let reifier_item = mk_item(
                "tier_b_reifier",
                502,
                &f.interns,
                BodySemantic::Ordinary,
                reifier_sig.clone(),
                vec!["audited_helper", "tier_b_dispatch"],
                false,
            );
            let mut rb = FuncBuilder::new(reifier_item.jir.body().unwrap().item(), reifier_sig);
            let it_p = rb.param(f.iter_ref, O);
            let zst_fn = rb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Unit),
                fn_def_ty,
                O,
            );
            let fp = rb.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: zst_fn,
                    from: fn_def_ty,
                    to: fn_ptr_ty,
                },
                fn_ptr_ty,
                O,
            );
            let call_fp = if taint_with_transmute {
                let raw = rb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                    f.usize_ty,
                    O,
                );
                rb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: raw,
                        from: f.usize_ty,
                        to: fn_ptr_ty,
                    },
                    fn_ptr_ty,
                    O,
                )
            } else {
                fp
            };
            rb.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: disp_id,
                        link_name: disp_link,
                    },
                    args: vec![call_fp, it_p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            rb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            prog.live.insert(reifier_item.name.clone());
            prog.table.insert(reifier_item.name.clone(), reifier_item);
            prog.funcs
                .insert(JsName::new("tier_b_reifier".to_owned()), Ok(rb.finish()));

            let out = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx);
            if taint_with_transmute {
                assert!(
                    !out.has_native_map(),
                    "Tier-B FnPtr tainted by Transmute must fail closed"
                );
            } else {
                assert!(
                    out.has_native_map(),
                    "Tier-B closed-world audited FnPtr must commit BTreeMap"
                );
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "full end-to-end fixture testing HashMap<u32, Rc<[u16]>> post-rc_cell drop refinement and transparent-Drop soundness"
    )]
    fn post_rc_cell_drop_refinement_eliminates_map_drop_loop_for_rcfree_values() {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let u16_ty = TypeId(3);
        let slice_u16 = TypeId(4);
        let vec_u16 = TypeId(5);
        let rc_u16 = TypeId(6);
        let rc_u16_mut = TypeId(7);
        let opt_rc_u16 = TypeId(8);
        let rs_ty = TypeId(9);
        let map_ty = TypeId(10);
        let map_mut = TypeId(11);
        let custom_drop_wrap = TypeId(12);

        let rs_name = interns.intern_str("RandomState");
        let k0_name = interns.intern_str("k0");
        let hm_name = interns.intern_str("HashMap");
        let p_new = "std::collections::HashMap::new";
        let p_ins = "std::collections::HashMap::insert";
        let p_clr = "std::collections::HashMap::clear";
        let p_drp = "<std::collections::HashMap as core::ops::Drop>::drop";
        let p_dg = "core::ptr::drop_in_place";
        let p_rc_fv = "alloc::rc::Rc::from";
        let id_new = interns.intern_str(p_new);
        let id_ins = interns.intern_str(p_ins);
        let id_clr = interns.intern_str(p_clr);
        let id_drp = interns.intern_str(p_drp);
        let id_dg = interns.intern_str(p_dg);
        let id_rc_fv = interns.intern_str(p_rc_fv);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W16,
            },
            2,
            false,
        ));
        let mut sl = mk_desc(4, TypeKind::Slice(u16_ty), 0, true);
        sl.layout = LayoutFacts::unknown(false);
        interns.types.insert(sl);

        let mut vec_d = mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 5,
                },
                args: vec![u16_ty],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            12,
            true,
        );
        vec_d.layout = vec_d
            .layout
            .with_drop(mires_object::jir::types::DropKind::Own);
        vec_d.adt_meta_mut().unwrap().candidate = RepresentationCandidate::Vec;
        vec_d.adt_meta_mut().unwrap().allocator = AllocatorIdentity::Global;
        interns.types.insert(vec_d);

        let mut rc_d = mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 6,
                },
                args: vec![slice_u16],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            8,
            true,
        );
        rc_d.layout = rc_d
            .layout
            .with_drop(mires_object::jir::types::DropKind::Own);
        rc_d.adt_meta_mut().unwrap().candidate = RepresentationCandidate::Rc;
        rc_d.adt_meta_mut().unwrap().allocator = AllocatorIdentity::Global;
        interns.types.insert(rc_d);
        let _ = mk_ref(&mut interns, 7, rc_u16, true);
        let _ = mk_option(&mut interns, 8, rc_u16);

        // `#[repr(transparent)] struct CustomDropRc(Rc<[u16]>)` with its own `impl Drop`.
        let mut wrap_d = mk_desc(
            12,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 12,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: rc_u16,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            8,
            true,
        );
        wrap_d.layout = wrap_d
            .layout
            .with_drop(mires_object::jir::types::DropKind::Own);
        wrap_d.js.peeled = rc_u16;
        wrap_d.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: 0,
            ty: rc_u16,
        });
        interns.types.insert(wrap_d);

        let std_crate = 7u64;
        interns.types.insert(mk_desc(
            9,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 9,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: rs_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(k0_name),
                        ty: u32_ty,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            4,
            true,
        ));
        let mut hm_d = mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 10,
                },
                args: vec![u32_ty, rc_u16, rs_ty],
                kind: AdtKind::Struct {
                    name: hm_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            16,
            true,
        );
        hm_d.layout = hm_d
            .layout
            .with_drop(mires_object::jir::types::DropKind::Own);
        hm_d.adt_meta_mut().unwrap().boundary_kind = BoundaryKind::StdHashMap;
        interns.types.insert(hm_d);
        let _ = mk_ref(&mut interns, 11, map_ty, true);

        let mk_dref = |interns: &mut Interns, name: &str, crate_id: u64, h: u64| {
            mires_object::jir::semantic::DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id,
                        local_hash: h,
                    },
                    instantiation: u128::from(h),
                },
                link_name: interns.intern_str(name),
            }
        };
        let r_hm_new = mk_dref(&mut interns, "hm_new", std_crate, 101);
        let r_hm_ins = mk_dref(&mut interns, "hm_insert", std_crate, 102);
        let r_hm_clr = mk_dref(&mut interns, "hm_clear", std_crate, 103);
        let r_hm_drp = mk_dref(&mut interns, "hm_drop", std_crate, 104);
        let r_hm_dg = mk_dref(&mut interns, "hm_dg", std_crate, 105);
        let r_rc_fv = mk_dref(&mut interns, "rc_fv", 2, 201);

        let entry_sig = mk_sig(vec![vec_u16, u32_ty], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let p_vec = eb.param(vec_u16, O);
        let p_key = eb.param(u32_ty, O);
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_hm_new.item,
                    link_name: r_hm_new.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            map_ty,
            O,
        );
        let rc_v = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_rc_fv.item,
                    link_name: r_rc_fv.link_name,
                },
                args: vec![p_vec],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcFromVec),
            },
            rc_u16,
            O,
        );
        let m_ref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(m),
                path: vec![],
                mutable: true,
            },
            map_mut,
            O,
        );
        let _old = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_hm_ins.item,
                    link_name: r_hm_ins.link_name,
                },
                args: vec![m_ref, p_key, rc_v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            opt_rc_u16,
            O,
        );
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_hm_clr.item,
                    link_name: r_hm_clr.link_name,
                },
                args: vec![m_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_hm_drp.item,
                    link_name: r_hm_drp.link_name,
                },
                args: vec![m_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Value(m),
                path: vec![],
                glue: DropGlue::Direct(r_hm_dg),
            },
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec![
                    "hm_new",
                    "hm_insert",
                    "hm_clear",
                    "hm_drop",
                    "hm_dg",
                    "rc_fv",
                    "rc_dg",
                ],
                true,
            ),
            mk_item_with_path(
                "hm_new",
                std_crate,
                101,
                p_new,
                id_new,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], map_ty),
                vec![],
                false,
            ),
            mk_item_with_path(
                "hm_insert",
                std_crate,
                102,
                p_ins,
                id_ins,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![map_mut, u32_ty, rc_u16], opt_rc_u16),
                vec![],
                false,
            ),
            mk_item_with_path(
                "hm_clear",
                std_crate,
                103,
                p_clr,
                id_clr,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![map_mut], unit),
                vec![],
                false,
            ),
            mk_item_with_path(
                "hm_drop",
                std_crate,
                104,
                p_drp,
                id_drp,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![map_mut], unit),
                vec![],
                false,
            ),
            mk_item_with_path(
                "hm_dg",
                std_crate,
                105,
                p_dg,
                id_dg,
                &interns,
                BodySemantic::DropGlue {
                    ty: map_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![map_mut], unit),
                vec![],
                false,
            ),
            mk_item_with_path(
                "rc_fv",
                2,
                201,
                p_rc_fv,
                id_rc_fv,
                &interns,
                BodySemantic::Standard(StandardOperation::RcFromVec),
                mk_sig(vec![vec_u16], rc_u16),
                vec![],
                false,
            ),
            mk_item_with_path(
                "rc_dg",
                2,
                202,
                p_dg,
                id_dg,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_u16,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![rc_u16_mut], unit),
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
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));

        let mut drop_glue = DropGlueIndex::default();
        drop_glue.insert(rc_u16, "rc_dg".to_owned());
        let heap = HeapPlan {
            native_vec_enabled: true,
            ..HeapPlan::default()
        };
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let out = plan_and_commit(&table, &funcs, &live, &cx);

        assert!(
            out.committed_rcfree_types.contains(&rc_u16),
            "Rc<[u16]> must commit to rcfree"
        );
        assert!(out.has_native_map(), "HashMap<u32, Rc<[u16]>> must commit");
        for name in ["hm_clear", "hm_drop", "hm_dg"] {
            assert!(
                out.ssa_bodies.contains_key(name),
                "post-rc_cell drop refinement must promote {name} to SSA body"
            );
            assert!(
                !out.bodies.contains_key(name),
                "post-rc_cell drop refinement must remove stale NativeBody for {name}"
            );
        }
        assert!(
            out.noop_drop_glues.contains("hm_drop") && out.noop_drop_glues.contains("hm_dg"),
            "refined HashMap Drop and DropGlue must be seeded into noop_drop_glues"
        );

        // Soundness guard: a `#[repr(transparent)]` newtype with its own `impl Drop` wrapping an
        // rcfree `Rc<[u16]>` must NOT be classified as trivially nonthrowing.
        let mut fake_map = mk_desc(
            13,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 13,
                },
                args: vec![u32_ty, custom_drop_wrap, rs_ty],
                kind: AdtKind::Struct {
                    name: hm_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            16,
            true,
        );
        fake_map.adt_meta_mut().unwrap().boundary_kind = BoundaryKind::StdHashMap;
        interns.types.insert(fake_map);
        assert_eq!(
            map::required_value_drop_ty_with_rcfree(
                &interns.types,
                &interns,
                NativeCollectionKind::StdHashMap,
                TypeId(13),
                &out.committed_rcfree_types,
            ),
            Ok(Some(custom_drop_wrap)),
            "transparent wrapper with custom impl Drop must still require drop glue"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests local get_mut unboxed_values admission vs escaping get_mut fail-closed boxing"
    )]
    fn local_get_mut_allows_unboxed_values_and_escaping_get_mut_stays_boxed() {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let u32_mut = TypeId(3);
        let opt_u32_mut = TypeId(4);
        let str_ty = TypeId(5);
        let str_ref = TypeId(6);
        let str_ref_ref = TypeId(7);
        let rs_ty = TypeId(8);
        let map_ty = TypeId(9);
        let map_mut = TypeId(10);
        let bool_ty = TypeId(11);

        let rs_name = interns.intern_str("RandomState");
        let k0_name = interns.intern_str("k0");
        let hm_name = interns.intern_str("HashMap");
        let p_new = "std::collections::HashMap::new";
        let p_gm = "std::collections::HashMap::get_mut";
        let p_drp = "<std::collections::HashMap as core::ops::Drop>::drop";
        let id_new = interns.intern_str(p_new);
        let id_gm = interns.intern_str(p_gm);
        let id_drp = interns.intern_str(p_drp);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        let _ = mk_ref(&mut interns, 3, u32_ty, true);
        let _ = mk_option(&mut interns, 4, u32_mut);
        let mut str_d = mk_desc(5, TypeKind::Str, 0, true);
        str_d.layout = LayoutFacts::unknown(false);
        interns.types.insert(str_d);
        let _ = mk_ref(&mut interns, 6, str_ty, false);
        let _ = mk_ref(&mut interns, 7, str_ref, false);
        interns.types.insert(mk_desc(11, TypeKind::Bool, 1, false));

        let std_crate = 7u64;
        interns.types.insert(mk_desc(
            8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 8,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: rs_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(k0_name),
                        ty: u32_ty,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            4,
            true,
        ));
        let mut hm_d = mk_desc(
            9,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 9,
                },
                args: vec![str_ref, u32_ty, rs_ty],
                kind: AdtKind::Struct {
                    name: hm_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            16,
            true,
        );
        hm_d.adt_meta_mut().unwrap().boundary_kind = BoundaryKind::StdHashMap;
        interns.types.insert(hm_d);
        let _ = mk_ref(&mut interns, 10, map_ty, true);

        let mk_dref = |interns: &mut Interns, name: &str, crate_id: u64, h: u64| {
            mires_object::jir::semantic::DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id,
                        local_hash: h,
                    },
                    instantiation: u128::from(h),
                },
                link_name: interns.intern_str(name),
            }
        };
        let r_new = mk_dref(&mut interns, "hm_new", std_crate, 101);
        let r_gm = mk_dref(&mut interns, "hm_get_mut", std_crate, 102);
        let r_drp = mk_dref(&mut interns, "hm_drop", std_crate, 103);
        let r_sink = mk_dref(&mut interns, "escape_sink", 1, 200);

        let run = |escape_ref: bool| -> ReprOutcome {
            let entry_sig = mk_sig(vec![str_ref_ref], unit);
            let mut eb = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                entry_sig.clone(),
            );
            let k_ref = eb.param(str_ref_ref, O);
            let m = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: r_new.item,
                        link_name: r_new.link_name,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                map_ty,
                O,
            );
            let m_ref = eb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(m),
                    path: vec![],
                    mutable: true,
                },
                map_mut,
                O,
            );
            let opt = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: r_gm.item,
                        link_name: r_gm.link_name,
                    },
                    args: vec![m_ref, k_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                opt_u32_mut,
                O,
            );
            let discr = eb.op(FuncBuilder::ENTRY, OpKind::Discriminant(opt), u32_ty, O);
            let bb_some = eb.block();
            let bb_end = eb.block();
            eb.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: u32_ty,
                    cases: vec![mires_jir_ssa::repr::SwitchCase {
                        value: 1,
                        target: mires_jir_ssa::repr::BlockTarget::bare(bb_some),
                    }],
                    default: mires_jir_ssa::repr::BlockTarget::bare(bb_end),
                },
            );
            let r_val = eb.op(
                bb_some,
                OpKind::Field {
                    base: opt,
                    variant: Some(1),
                    field: 0,
                },
                u32_mut,
                O,
            );
            if escape_ref {
                eb.effect(
                    bb_some,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: r_sink.item,
                            link_name: r_sink.link_name,
                        },
                        args: vec![r_val],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    O,
                );
            } else {
                let cur = eb.op(bb_some, OpKind::Deref(r_val), u32_ty, O);
                let one = eb.op(
                    bb_some,
                    OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                    u32_ty,
                    O,
                );
                let next = eb.op(
                    bb_some,
                    OpKind::Binary {
                        op: mires_object::jir::semantic::BinaryOp::Add,
                        l: cur,
                        r: one,
                        ty: u32_ty,
                    },
                    u32_ty,
                    O,
                );
                eb.effect(
                    bb_some,
                    OpKind::StoreThrough {
                        ptr: r_val,
                        v: next,
                    },
                    O,
                );
            }
            eb.terminate(
                bb_some,
                RTerm::Goto(mires_jir_ssa::repr::BlockTarget::bare(bb_end)),
            );
            eb.effect(
                bb_end,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: r_drp.item,
                        link_name: r_drp.link_name,
                    },
                    args: vec![m_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            eb.terminate(bb_end, RTerm::Return(None));

            let sink_sig = mk_sig(vec![u32_mut], unit);
            let mut sb = FuncBuilder::new(r_sink.item, sink_sig.clone());
            let _ = sb.param(u32_mut, O);
            sb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

            let mut refs = vec!["hm_new", "hm_get_mut", "hm_drop"];
            if escape_ref {
                refs.push("escape_sink");
            }
            let mut items = vec![
                mk_item(
                    "entry",
                    1,
                    &interns,
                    BodySemantic::Ordinary,
                    entry_sig,
                    refs,
                    true,
                ),
                mk_item_with_path(
                    "hm_new",
                    std_crate,
                    101,
                    p_new,
                    id_new,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![], map_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "hm_get_mut",
                    std_crate,
                    102,
                    p_gm,
                    id_gm,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![map_mut, str_ref_ref], opt_u32_mut),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "hm_drop",
                    std_crate,
                    103,
                    p_drp,
                    id_drp,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![map_mut], unit),
                    vec![],
                    false,
                ),
            ];
            let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
            funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
            if escape_ref {
                items.push(mk_item(
                    "escape_sink",
                    200,
                    &interns,
                    BodySemantic::Ordinary,
                    sink_sig,
                    vec![],
                    false,
                ));
                funcs.insert(JsName::new("escape_sink".to_owned()), Ok(sb.finish()));
            }
            let mut table = BTreeMap::new();
            let mut live = BTreeSet::new();
            for item in items {
                live.insert(item.name.clone());
                table.insert(item.name.clone(), item);
            }
            let drop_glue = DropGlueIndex::default();
            let heap = HeapPlan::default();
            let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let cx = ReprCx {
                opts: &opts,
                drop_glue: &drop_glue,
                heap: &heap,
            };
            plan_and_commit(&table, &funcs, &live, &cx)
        };

        let _ = bool_ty;
        let out_local = run(false);
        assert!(out_local.has_native_map());
        let gm_ssa_local = &out_local.ssa_bodies["hm_get_mut"];
        let is_unboxed = |f: &VerifiedFunc<PreAbi>| {
            f.blocks.iter().any(|b| {
                b.plain_ops
                    .iter()
                    .any(|op| matches!(&op.kind, OpKind::NativeMap(nm) if nm.meta.unboxed_values))
            })
        };
        assert!(
            is_unboxed(gm_ssa_local),
            "local-only get_mut on Tier-2 JsMap with non-undefined direct V must enable unboxed_values"
        );

        let out_escape = run(true);
        assert!(out_escape.has_native_map());
        let gm_ssa_escape = &out_escape.ssa_bodies["hm_get_mut"];
        assert!(
            !is_unboxed(gm_ssa_escape),
            "escaping get_mut reference must fail closed to boxed [v] values"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests RandomState::{new, default} authentication, 0-use Invoke deletion, discarded hasher replacement, and live preservation"
    )]
    fn dead_and_discarded_random_state_ctors_eliminated_while_live_preserved() {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let rs_ty = TypeId(3);
        let map_ty = TypeId(4);

        let rs_name = interns.intern_str("RandomState");
        let k0_name = interns.intern_str("k0");
        let k1_name = interns.intern_str("k1");
        let hm_name = interns.intern_str("HashMap");
        let p_rs_new = "mires_std::collections::hash_map::RandomState::new";
        let p_with_hasher = "mires_std::collections::hash_map::HashMap::with_hasher";
        let id_rs_new = interns.intern_str(p_rs_new);
        let id_with_hasher = interns.intern_str(p_with_hasher);

        let std_crate = 7u64;
        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 3,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: rs_name,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k0_name),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k1_name),
                            ty: u32_ty,
                            offset: 4,
                        },
                    ],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            8,
            true,
        ));
        let mut hm_d = mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 4,
                },
                args: vec![u32_ty, u32_ty, rs_ty],
                kind: AdtKind::Struct {
                    name: hm_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            16,
            true,
        );
        hm_d.adt_meta_mut().unwrap().boundary_kind = BoundaryKind::StdHashMap;
        interns.types.insert(hm_d);

        let rs_item_id = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 100,
            },
            instantiation: 100,
        };
        let rs_link = interns.intern_str("rs_new");
        let wh_item_id = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 101,
            },
            instantiation: 101,
        };
        let wh_link = interns.intern_str("hm_with_hasher");

        // 1. Caller with: (a) dead 0-use Invoke to rs_new, and (b) rs_new -> CellStore -> CellLoad
        //    -> hm_with_hasher(arg 0).
        let dead_caller_sig = mk_sig(vec![], map_ty);
        let dead_caller_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 200,
            },
            instantiation: 200,
        };
        let mut db = FuncBuilder::new(dead_caller_id, dead_caller_sig.clone());
        let bb_norm = db.block();
        let bb_unw = db.block();
        let _dead_rs = db.invoke_op(
            FuncBuilder::ENTRY,
            mires_jir_ssa::repr::ThrowingOpKind::try_from(OpKind::Call {
                callee: RCallee::Direct {
                    item: rs_item_id,
                    link_name: rs_link,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            })
            .expect("call is throwing op"),
            rs_ty,
            O,
            mires_jir_ssa::repr::BlockTarget::bare(bb_norm),
            mires_jir_ssa::repr::BlockTarget::bare(bb_unw),
        );
        db.terminate(bb_unw, RTerm::Unreachable);
        let rs_val = db.op(
            bb_norm,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: rs_item_id,
                    link_name: rs_link,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            rs_ty,
            O,
        );
        let cell = db.cell(rs_ty, false, O);
        db.effect(bb_norm, OpKind::CellAlloc(cell), O);
        db.effect(bb_norm, OpKind::CellStore { cell, v: rs_val }, O);
        let loaded = db.op(bb_norm, OpKind::CellLoad(cell), rs_ty, O);
        let map_val = db.op(
            bb_norm,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: wh_item_id,
                    link_name: wh_link,
                },
                args: vec![loaded],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            map_ty,
            O,
        );
        db.terminate(bb_norm, RTerm::Return(Some(map_val)));
        let dead_caller_vf = db
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("valid dead_caller");

        // 2. Live caller returning RandomState directly: must NOT be eliminated!
        let live_caller_sig = mk_sig(vec![], rs_ty);
        let live_caller_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 201,
            },
            instantiation: 201,
        };
        let mut lb = FuncBuilder::new(live_caller_id, live_caller_sig.clone());
        let live_rs = lb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: rs_item_id,
                    link_name: rs_link,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            rs_ty,
            O,
        );
        lb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(live_rs)));
        let live_caller_vf = lb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("valid live_caller");

        let rs_item = mk_item_with_path(
            "rs_new",
            std_crate,
            100,
            p_rs_new,
            id_rs_new,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], rs_ty),
            vec![],
            false,
        );
        let mut fake_zombie_rs = mk_item_with_path(
            "rs_new_zombie",
            std_crate,
            102,
            p_rs_new,
            id_rs_new,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], rs_ty),
            vec![],
            false,
        );
        fake_zombie_rs.zombies.push(crate::item::Zombie {
            loc: String::new(),
            message: "diag".to_owned(),
        });
        let wrong_crate_rs = mk_item_with_path(
            "rs_new_wrong_crate",
            999,
            103,
            p_rs_new,
            id_rs_new,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], rs_ty),
            vec![],
            false,
        );
        let wh_item = mk_item_with_path(
            "hm_with_hasher",
            std_crate,
            101,
            p_with_hasher,
            id_with_hasher,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![rs_ty], map_ty),
            vec![],
            false,
        );
        let dead_caller_item = mk_item(
            "dead_caller",
            200,
            &interns,
            BodySemantic::Ordinary,
            dead_caller_sig,
            vec!["rs_new", "hm_with_hasher"],
            true,
        );
        let live_caller_item = mk_item(
            "live_caller",
            201,
            &interns,
            BodySemantic::Ordinary,
            live_caller_sig,
            vec!["rs_new"],
            true,
        );

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in [
            rs_item,
            fake_zombie_rs,
            wrong_crate_rs,
            wh_item,
            dead_caller_item,
            live_caller_item,
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }

        let auth = authenticate_random_state_ctors(&table, &live);
        assert!(auth.contains("rs_new"));
        assert!(
            !auth.contains("rs_new_zombie"),
            "RandomState::new with diagnostics must not be authenticated"
        );
        assert!(
            !auth.contains("rs_new_wrong_crate"),
            "RandomState::new from foreign crate must not be authenticated"
        );

        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("dead_caller".to_owned()), Ok(dead_caller_vf));
        funcs.insert(JsName::new("live_caller".to_owned()), Ok(live_caller_vf));
        let discarding = BTreeMap::from([(JsName::new("hm_with_hasher".to_owned()), 0usize)]);

        let modified = eliminate_dead_random_state_calls(&table, &mut funcs, &auth, &discarding);
        assert_eq!(
            modified,
            BTreeSet::from([JsName::new("dead_caller".to_owned())]),
            "only dead_caller should be rewritten; live_caller must remain intact"
        );

        let dead_after = funcs["dead_caller"].as_ref().unwrap();
        let has_rs_call = |f: &VerifiedFunc<PreAbi>| {
            f.blocks.iter().any(|b| {
                b.all_ops().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            ..
                        } if interns.str(*link_name) == Some("rs_new")
                    )
                })
            })
        };
        assert!(
            !has_rs_call(dead_after),
            "both 0-use Invoke and discarded-hasher rs_new calls must be eliminated"
        );
        assert!(
            !dead_after.has_invoke(),
            "0-use Invoke to rs_new must become Goto(normal)"
        );
        let has_zero_agg = dead_after.blocks.iter().any(|b| {
            b.plain_ops.iter().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Const(ConstTree::Aggregate(fields))
                        if fields == &[
                            ConstTree::Scalar { bits: 0, bytes: 4 },
                            ConstTree::Scalar { bits: 0, bytes: 4 },
                        ]
                )
            })
        });
        assert!(
            has_zero_agg,
            "discarded-hasher rs_new call must be replaced with zero-initialized ConstTree::Aggregate"
        );
        let live_after = funcs["live_caller"].as_ref().unwrap();
        assert!(
            has_rs_call(live_after),
            "live RandomState::new returning to caller must never be eliminated"
        );
        let _ = unit;
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "synthetic JIR fixture sets up two HashMaps, Iter, transparent Keys/Values, and 3 audit scenarios"
    )]
    fn shared_iter_and_transparent_keys_values_commit_and_fail_closed_on_declined_sibling() {
        let mut interns = Interns::default();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let u32_ref = TypeId(3);
        let pair_ref = TypeId(4);
        let opt_pair_ref = TypeId(5);
        let opt_u32_ref = TypeId(6);
        let s1_ty = TypeId(7);
        let s2_ty = TypeId(8);
        let map1_ty = TypeId(9);
        let map1_ref = TypeId(10);
        let map2_ty = TypeId(11);
        let map2_ref = TypeId(12);
        let iter_ty = TypeId(13);
        let iter_mut = TypeId(14);
        let keys_ty = TypeId(15);
        let keys_mut = TypeId(16);
        let values_ty = TypeId(17);
        let values_mut = TypeId(18);
        let map2_raw = TypeId(19);

        let std_crate = 7u64;
        let hm_name = interns.intern_str("HashMap");
        let iter_name = interns.intern_str("Iter");
        let keys_name = interns.intern_str("Keys");
        let values_name = interns.intern_str("Values");
        let rs_name = interns.intern_str("RandomState");

        let p_new1 = "std::collections::hash_map::HashMap::new";
        let p_iter1 = "std::collections::hash_map::HashMap::iter";
        let p_keys1 = "std::collections::hash_map::HashMap::keys";
        let p_values1 = "std::collections::hash_map::HashMap::values";
        let p_iter_next = "<std::collections::hash_map::Iter as core::iter::Iterator>::next";
        let p_keys_next = "<std::collections::hash_map::Keys as core::iter::Iterator>::next";
        let p_values_next = "<std::collections::hash_map::Values as core::iter::Iterator>::next";
        let id_new1 = interns.intern_str(p_new1);
        let id_iter1 = interns.intern_str(p_iter1);
        let id_keys1 = interns.intern_str(p_keys1);
        let id_values1 = interns.intern_str(p_values1);
        let id_iter_next = interns.intern_str(p_iter_next);
        let id_keys_next = interns.intern_str(p_keys_next);
        let id_values_next = interns.intern_str(p_values_next);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        let _ = mk_ref(&mut interns, 3, u32_ty, false);
        interns
            .types
            .insert(mk_desc(4, TypeKind::Tuple(vec![u32_ref, u32_ref]), 8, true));
        let _ = mk_option(&mut interns, 5, pair_ref);
        let _ = mk_option(&mut interns, 6, u32_ref);
        for (id, hash) in [(7u128, 7u64), (8u128, 8u64)] {
            interns.types.insert(mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: std_crate,
                        local_hash: hash,
                    },
                    args: vec![],
                    kind: AdtKind::Struct {
                        name: rs_name,
                        fields: vec![],
                    },
                    meta: mires_object::jir::types::AdtMeta::default(),
                },
                0,
                false,
            ));
        }
        for (id, hasher_ty, hash) in [(9u128, s1_ty, 9u64), (11u128, s2_ty, 11u64)] {
            let mut hm_d = mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: std_crate,
                        local_hash: hash,
                    },
                    args: vec![u32_ty, u32_ty, hasher_ty],
                    kind: AdtKind::Struct {
                        name: hm_name,
                        fields: vec![],
                    },
                    meta: mires_object::jir::types::AdtMeta::default(),
                },
                16,
                true,
            );
            hm_d.adt_meta_mut().unwrap().boundary_kind = BoundaryKind::StdHashMap;
            interns.types.insert(hm_d);
        }
        let _ = mk_ref(&mut interns, 10, map1_ty, false);
        let _ = mk_ref(&mut interns, 12, map2_ty, false);
        interns.types.insert(mk_desc(
            19,
            TypeKind::RawPointer {
                mutable: false,
                pointee: map2_ty,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            13,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 13,
                },
                args: vec![u32_ty, u32_ty],
                kind: AdtKind::Struct {
                    name: iter_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            8,
            true,
        ));
        let _ = mk_ref(&mut interns, 14, iter_ty, true);
        // `Keys` and `Values` transparently wrap `Iter` (exact mirror of `mires-std`!).
        for (id, name, hash) in [(15u128, keys_name, 15u64), (17u128, values_name, 17u64)] {
            let mut d = mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: std_crate,
                        local_hash: hash,
                    },
                    args: vec![u32_ty, u32_ty],
                    kind: AdtKind::Struct {
                        name,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: iter_ty,
                            offset: 0,
                        }],
                    },
                    meta: mires_object::jir::types::AdtMeta::default(),
                },
                8,
                true,
            );
            d.js.transparent = Some(mires_object::jir::types::TransparentField {
                field: 0,
                ty: iter_ty,
            });
            d.js.peeled = iter_ty;
            interns.types.insert(d);
        }
        let _ = mk_ref(&mut interns, 16, keys_ty, true);
        let _ = mk_ref(&mut interns, 18, values_ty, true);

        let mk_dref = |interns: &mut Interns, name: &str, h: u64| {
            mires_object::jir::semantic::DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: std_crate,
                        local_hash: h,
                    },
                    instantiation: u128::from(h),
                },
                link_name: interns.intern_str(name),
            }
        };
        let r_new1 = mk_dref(&mut interns, "hm1_new", 101);
        let r_iter1 = mk_dref(&mut interns, "hm1_iter", 102);
        let r_keys1 = mk_dref(&mut interns, "hm1_keys", 103);
        let r_values1 = mk_dref(&mut interns, "hm1_values", 104);
        let r_new2 = mk_dref(&mut interns, "hm2_new", 105);
        let r_iter2 = mk_dref(&mut interns, "hm2_iter", 106);
        let r_iter_next = mk_dref(&mut interns, "iter_next", 107);
        let r_keys_next = mk_dref(&mut interns, "keys_next", 108);
        let r_values_next = mk_dref(&mut interns, "values_next", 109);

        #[derive(Clone, Copy)]
        enum Mode {
            BothClean,
            SiblingDeclined,
            SiblingDead,
        }

        let run = |mode: Mode| -> ReprOutcome {
            let entry_sig = mk_sig(vec![], unit);
            let mut eb = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                entry_sig.clone(),
            );
            let call = |eb: &mut FuncBuilder,
                        dref: mires_object::jir::semantic::DirectItemRef,
                        args: Vec<ValueId>,
                        res_ty: TypeId| {
                eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: dref.item,
                            link_name: dref.link_name,
                        },
                        args,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    res_ty,
                    O,
                )
            };
            let m1 = call(&mut eb, r_new1, vec![], map1_ty);
            let m1_r = eb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(m1),
                    path: vec![],
                    mutable: false,
                },
                map1_ref,
                O,
            );
            let it1 = call(&mut eb, r_iter1, vec![m1_r], iter_ty);
            let it1_r = eb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(it1),
                    path: vec![],
                    mutable: true,
                },
                iter_mut,
                O,
            );
            let _ = call(&mut eb, r_iter_next, vec![it1_r], opt_pair_ref);
            let k1 = call(&mut eb, r_keys1, vec![m1_r], keys_ty);
            let k1_r = eb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(k1),
                    path: vec![],
                    mutable: true,
                },
                keys_mut,
                O,
            );
            let _ = call(&mut eb, r_keys_next, vec![k1_r], opt_u32_ref);
            let v1 = call(&mut eb, r_values1, vec![m1_r], values_ty);
            let v1_r = eb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(v1),
                    path: vec![],
                    mutable: true,
                },
                values_mut,
                O,
            );
            let _ = call(&mut eb, r_values_next, vec![v1_r], opt_u32_ref);

            let mut refs = vec![
                "hm1_new",
                "hm1_iter",
                "hm1_keys",
                "hm1_values",
                "iter_next",
                "keys_next",
                "values_next",
            ];
            if !matches!(mode, Mode::SiblingDead) {
                let m2 = call(&mut eb, r_new2, vec![], map2_ty);
                let m2_r = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Value(m2),
                        path: vec![],
                        mutable: false,
                    },
                    map2_ref,
                    O,
                );
                let it2 = call(&mut eb, r_iter2, vec![m2_r], iter_ty);
                let it2_r = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Value(it2),
                        path: vec![],
                        mutable: true,
                    },
                    iter_mut,
                    O,
                );
                let _ = call(&mut eb, r_iter_next, vec![it2_r], opt_pair_ref);
                if matches!(mode, Mode::SiblingDeclined) {
                    let _raw = eb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(m2),
                            path: vec![],
                            mutable: false,
                        },
                        map2_raw,
                        O,
                    );
                }
                refs.push("hm2_new");
                refs.push("hm2_iter");
            }
            eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

            let items = vec![
                mk_item(
                    "entry",
                    1,
                    &interns,
                    BodySemantic::Ordinary,
                    entry_sig,
                    refs,
                    true,
                ),
                mk_item_with_path(
                    "hm1_new",
                    std_crate,
                    101,
                    p_new1,
                    id_new1,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![], map1_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "hm1_iter",
                    std_crate,
                    102,
                    p_iter1,
                    id_iter1,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![map1_ref], iter_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "hm1_keys",
                    std_crate,
                    103,
                    p_keys1,
                    id_keys1,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![map1_ref], keys_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "hm1_values",
                    std_crate,
                    104,
                    p_values1,
                    id_values1,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![map1_ref], values_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "hm2_new",
                    std_crate,
                    105,
                    p_new1,
                    id_new1,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![], map2_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "hm2_iter",
                    std_crate,
                    106,
                    p_iter1,
                    id_iter1,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![map2_ref], iter_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "iter_next",
                    std_crate,
                    107,
                    p_iter_next,
                    id_iter_next,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![iter_mut], opt_pair_ref),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "keys_next",
                    std_crate,
                    108,
                    p_keys_next,
                    id_keys_next,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![keys_mut], opt_u32_ref),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "values_next",
                    std_crate,
                    109,
                    p_values_next,
                    id_values_next,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![values_mut], opt_u32_ref),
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
            let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
            funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
            let drop_glue = DropGlueIndex::default();
            let heap = HeapPlan::default();
            let opts = Opts::default();
            let cx = ReprCx {
                opts: &opts,
                heap: &heap,
                drop_glue: &drop_glue,
            };
            plan_and_commit(&table, &funcs, &live, &cx)
        };

        let both = run(Mode::BothClean);
        assert!(
            both.committed_native_types.contains(&map1_ty)
                && both.committed_native_types.contains(&map2_ty),
            "both maps sharing Iter + transparent Keys/Values must commit: {:?}",
            both.block.decisions
        );
        assert!(
            both.bodies.contains_key("iter_next")
                && both.bodies.contains_key("keys_next")
                && both.bodies.contains_key("values_next"),
            "Iter, Keys, and Values next() must all rewrite cleanly"
        );

        let declined = run(Mode::SiblingDeclined);
        assert!(
            !declined.committed_native_types.contains(&map1_ty)
                && !declined.committed_native_types.contains(&map2_ty),
            "reachable declined sibling sharing Iter must fail closed for both maps"
        );

        let dead = run(Mode::SiblingDead);
        assert!(
            dead.committed_native_types.contains(&map1_ty)
                && !dead.committed_native_types.contains(&map2_ty),
            "dead/unreachable sibling must not poison active map sharing Iter: {:?}",
            dead.block.decisions
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "synthetic JIR fixture sets up BTreeMap, Entry/VacantEntry/OccupiedEntry, and alloc_elems"
    )]
    fn btreemap_entry_insert_entry_and_alloc_elems_cast_commit() {
        let mut interns = Interns::default();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let u32_mut = TypeId(3);
        let u8_ty = TypeId(4);
        let raw_u8 = TypeId(5);
        let map_ty = TypeId(6);
        let map_mut = TypeId(7);
        let vac_ty = TypeId(8);
        let occ_ty = TypeId(9);
        let occ_mut = TypeId(10);
        let entry_ty = TypeId(11);
        let holder_ty = TypeId(12);
        let raw_holder = TypeId(13);

        let alloc_crate = 5u64;
        let bt_name = interns.intern_str("BTreeMap");
        let vac_name = interns.intern_str("VacantEntry");
        let occ_name = interns.intern_str("OccupiedEntry");
        let v_vac_name = interns.intern_str("Vacant");
        let v_occ_name = interns.intern_str("Occupied");
        let holder_name = interns.intern_str("Holder");
        let f_map_name = interns.intern_str("map");
        let f_tag_name = interns.intern_str("tag");

        let p_entry = "alloc::collections::btree::map::BTreeMap::entry";
        let p_vac_ins = "alloc::collections::btree::map::entry::VacantEntry::insert_entry";
        let p_occ_gm = "alloc::collections::btree::map::entry::OccupiedEntry::get_mut";
        let p_alloc_elems = "alloc::alloc::alloc_elems";
        let id_entry = interns.intern_str(p_entry);
        let id_vac_ins = interns.intern_str(p_vac_ins);
        let id_occ_gm = interns.intern_str(p_occ_gm);
        let id_alloc_elems = interns.intern_str(p_alloc_elems);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        let _ = mk_ref(&mut interns, 3, u32_ty, true);
        let mut u8_d = mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
            1,
            false,
        );
        u8_d.js.byte_element = true;
        interns.types.insert(u8_d);
        interns.types.insert(mk_desc(
            5,
            TypeKind::RawPointer {
                mutable: true,
                pointee: u8_ty,
            },
            4,
            false,
        ));

        let mut bt_d = mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 6,
                },
                args: vec![u32_ty, u32_ty],
                kind: AdtKind::Struct {
                    name: bt_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            16,
            true,
        );
        bt_d.adt_meta_mut().unwrap().candidate = RepresentationCandidate::BTreeMap;
        bt_d.adt_meta_mut().unwrap().allocator = AllocatorIdentity::Global;
        interns.types.insert(bt_d);
        let _ = mk_ref(&mut interns, 7, map_ty, true);

        interns.types.insert(mk_desc(
            8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 8,
                },
                args: vec![u32_ty, u32_ty],
                kind: AdtKind::Struct {
                    name: vac_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            12,
            true,
        ));
        interns.types.insert(mk_desc(
            9,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 9,
                },
                args: vec![u32_ty, u32_ty],
                kind: AdtKind::Struct {
                    name: occ_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            12,
            true,
        ));
        let _ = mk_ref(&mut interns, 10, occ_ty, true);

        // Mirror `alloc::collections::btree::map::Entry` variant order (`Vacant = 0, Occupied = 1`).
        let mut entry_d = mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 11,
                },
                args: vec![u32_ty, u32_ty],
                kind: AdtKind::Enum {
                    variants: vec![
                        mires_object::jir::types::VariantDescriptor {
                            name: v_vac_name,
                            logical_discr: 0,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: vac_ty,
                                offset: 4,
                            }],
                        },
                        mires_object::jir::types::VariantDescriptor {
                            name: v_occ_name,
                            logical_discr: 1,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: occ_ty,
                                offset: 4,
                            }],
                        },
                    ],
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: Some(f_tag_name),
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            16,
            true,
        );
        entry_d.js.enum_repr =
            Some(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(entry_d);

        interns.types.insert(mk_desc(
            12,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: holder_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f_map_name),
                        ty: map_ty,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            16,
            true,
        ));
        interns.types.insert(mk_desc(
            13,
            TypeKind::RawPointer {
                mutable: true,
                pointee: holder_ty,
            },
            4,
            false,
        ));

        let mk_dref = |interns: &mut Interns, name: &str, h: u64| {
            mires_object::jir::semantic::DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: alloc_crate,
                        local_hash: h,
                    },
                    instantiation: u128::from(h),
                },
                link_name: interns.intern_str(name),
            }
        };
        let r_new = mk_dref(&mut interns, "bt_new", 201);
        let r_entry = mk_dref(&mut interns, "bt_entry", 202);
        let r_vac_ins = mk_dref(&mut interns, "bt_vac_ins", 203);
        let r_occ_gm = mk_dref(&mut interns, "bt_occ_gm", 204);
        let r_alloc_elems = mk_dref(&mut interns, "alloc_elems", 205);

        // `alloc::alloc::alloc_elems` casting `*mut u8 -> *mut Holder` must NOT disqualify BTreeMap.
        let alloc_sig = mk_sig(vec![raw_u8], raw_holder);
        let mut ab = FuncBuilder::new(r_alloc_elems.item, alloc_sig.clone());
        let p_u8 = ab.param(raw_u8, O);
        let p_h = ab.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: mires_object::jir::semantic::CastKind::PtrToPtr,
                v: p_u8,
                from: raw_u8,
                to: raw_holder,
            },
            raw_holder,
            O,
        );
        ab.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p_h)));

        let entry_sig = mk_sig(vec![raw_u8], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let raw_arg = eb.param(raw_u8, O);
        let _h_ptr = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_alloc_elems.item,
                    link_name: r_alloc_elems.link_name,
                },
                args: vec![raw_arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            raw_holder,
            O,
        );
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_new.item,
                    link_name: r_new.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::BTreeMapNew),
            },
            map_ty,
            O,
        );
        let m_ref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(m),
                path: vec![],
                mutable: true,
            },
            map_mut,
            O,
        );
        let k0 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
            u32_ty,
            O,
        );
        let v0 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 4 }),
            u32_ty,
            O,
        );
        let ent = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_entry.item,
                    link_name: r_entry.link_name,
                },
                args: vec![m_ref, k0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            entry_ty,
            O,
        );
        let vac = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: ent,
                variant: Some(0),
                field: 0,
            },
            vac_ty,
            O,
        );
        let occ = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_vac_ins.item,
                    link_name: r_vac_ins.link_name,
                },
                args: vec![vac, v0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            occ_ty,
            O,
        );
        let occ_r = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(occ),
                path: vec![],
                mutable: true,
            },
            occ_mut,
            O,
        );
        let _gm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_occ_gm.item,
                    link_name: r_occ_gm.link_name,
                },
                args: vec![occ_r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            u32_mut,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec![
                    "alloc_elems",
                    "bt_new",
                    "bt_entry",
                    "bt_vac_ins",
                    "bt_occ_gm",
                ],
                true,
            ),
            mk_item_with_path(
                "alloc_elems",
                alloc_crate,
                205,
                p_alloc_elems,
                id_alloc_elems,
                &interns,
                BodySemantic::Ordinary,
                alloc_sig,
                vec![],
                false,
            ),
            mk_item(
                "bt_new",
                201,
                &interns,
                BodySemantic::Standard(StandardOperation::BTreeMapNew),
                mk_sig(vec![], map_ty),
                vec![],
                false,
            ),
            mk_item_with_path(
                "bt_entry",
                alloc_crate,
                202,
                p_entry,
                id_entry,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![map_mut, u32_ty], entry_ty),
                vec![],
                false,
            ),
            mk_item_with_path(
                "bt_vac_ins",
                alloc_crate,
                203,
                p_vac_ins,
                id_vac_ins,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![vac_ty, u32_ty], occ_ty),
                vec![],
                false,
            ),
            mk_item_with_path(
                "bt_occ_gm",
                alloc_crate,
                204,
                p_occ_gm,
                id_occ_gm,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![occ_mut], u32_mut),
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
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(JsName::new("alloc_elems".to_owned()), Ok(ab.finish()));
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::default();
        let opts = Opts::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        let outcome = plan_and_commit(&table, &funcs, &live, &cx);
        assert!(
            outcome.committed_native_types.contains(&map_ty),
            "BTreeMap with entry()/insert_entry() + alloc_elems cast must commit: {:?}",
            outcome.block.decisions
        );
        assert!(
            outcome.bodies.contains_key("bt_entry")
                && outcome.bodies.contains_key("bt_vac_ins")
                && outcome.bodies.contains_key("bt_occ_gm"),
            "BTreeMap entry/VacantEntry/OccupiedEntry items must all rewrite"
        );
        assert!(
            matches!(
                outcome.map_inline_ops.get("bt_entry"),
                Some(MapInlineOp::Entry(meta)) if meta.vac_variant == 0 && meta.occ_variant == 1
            ),
            "BTreeMap::entry must register MapInlineOp::Entry with Vacant=0, Occupied=1: {:?}",
            outcome.map_inline_ops
        );
        assert!(
            matches!(
                outcome.map_inline_ops.get("bt_vac_ins"),
                Some(MapInlineOp::EntryAux {
                    op: HashAuxOp::VacantInsertEntry,
                    ..
                })
            ),
            "BTreeMap VacantEntry::insert_entry must register EntryAux"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "synthetic JIR fixture tests Box<HashMap>/Vec<HashMap> alloc_elems/mires_box_new positive and adversarial fail-closed casts plus BTreeMap remove_kv"
    )]
    fn alloc_elems_mires_box_new_direct_map_and_btreemap_remove_kv_with_fail_closed() {
        let mut interns = Interns::default();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let u8_ty = TypeId(3);
        let raw_u8 = TypeId(4);
        let raw_u32 = TypeId(5);
        let rs_ty = TypeId(6);
        let hm_ty = TypeId(7);
        let raw_hm = TypeId(8);
        let box_hm = TypeId(9);
        let bt_ty = TypeId(10);
        let bt_mut = TypeId(11);
        let vac_ty = TypeId(12);
        let occ_ty = TypeId(13);
        let raw_occ = TypeId(14);
        let entry_ty = TypeId(15);
        let kv_ty = TypeId(16);
        let opt_bt = TypeId(17);
        let raw_opt_bt = TypeId(18);

        let std_crate = 4u64;
        let alloc_crate = 5u64;
        let rs_name = interns.intern_str("RandomState");
        let hm_name = interns.intern_str("HashMap");
        let box_name = interns.intern_str("Box");
        let bt_name = interns.intern_str("BTreeMap");
        let vac_name = interns.intern_str("VacantEntry");
        let occ_name = interns.intern_str("OccupiedEntry");
        let v_vac_name = interns.intern_str("Vacant");
        let v_occ_name = interns.intern_str("Occupied");
        let v_none_name = interns.intern_str("None");
        let v_some_name = interns.intern_str("Some");
        let f_tag_name = interns.intern_str("tag");
        let f_ptr_name = interns.intern_str("ptr");
        let wvm_sym = interns.intern_str("write_via_move");

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        let mut u8_d = mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
            1,
            false,
        );
        u8_d.js.byte_element = true;
        interns.types.insert(u8_d);
        interns.types.insert(mk_desc(
            4,
            TypeKind::RawPointer {
                mutable: true,
                pointee: u8_ty,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::RawPointer {
                mutable: true,
                pointee: u32_ty,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 6,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: rs_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            16,
            false,
        ));
        let mut hm_d = mk_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 7,
                },
                args: vec![u32_ty, u32_ty, rs_ty],
                kind: AdtKind::Struct {
                    name: hm_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            24,
            true,
        );
        hm_d.layout = LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap());
        hm_d.adt_meta_mut().unwrap().boundary_kind = BoundaryKind::StdHashMap;
        interns.types.insert(hm_d);
        interns.types.insert(mk_desc(
            8,
            TypeKind::RawPointer {
                mutable: true,
                pointee: hm_ty,
            },
            4,
            false,
        ));
        let mut box_hm_d = mk_desc(
            9,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 9,
                },
                args: vec![hm_ty],
                kind: AdtKind::Struct {
                    name: box_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f_ptr_name),
                        ty: raw_hm,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            4,
            false,
        );
        box_hm_d.adt_meta_mut().unwrap().candidate = RepresentationCandidate::Box;
        box_hm_d.adt_meta_mut().unwrap().allocator = AllocatorIdentity::Global;
        box_hm_d.js.peeled = raw_hm;
        box_hm_d.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: 0,
            ty: raw_hm,
        });
        interns.types.insert(box_hm_d);

        let mut bt_d = mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 10,
                },
                args: vec![u32_ty, u32_ty],
                kind: AdtKind::Struct {
                    name: bt_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            16,
            true,
        );
        bt_d.layout = LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap());
        bt_d.adt_meta_mut().unwrap().candidate = RepresentationCandidate::BTreeMap;
        bt_d.adt_meta_mut().unwrap().allocator = AllocatorIdentity::Global;
        interns.types.insert(bt_d);
        let _ = mk_ref(&mut interns, 11, bt_ty, true);
        interns.types.insert(mk_desc(
            12,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 12,
                },
                args: vec![u32_ty, u32_ty],
                kind: AdtKind::Struct {
                    name: vac_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            12,
            true,
        ));
        interns.types.insert(mk_desc(
            13,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 13,
                },
                args: vec![u32_ty, u32_ty],
                kind: AdtKind::Struct {
                    name: occ_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            12,
            true,
        ));
        interns.types.insert(mk_desc(
            14,
            TypeKind::RawPointer {
                mutable: true,
                pointee: occ_ty,
            },
            4,
            false,
        ));
        let mut entry_d = mk_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 15,
                },
                args: vec![u32_ty, u32_ty],
                kind: AdtKind::Enum {
                    variants: vec![
                        mires_object::jir::types::VariantDescriptor {
                            name: v_vac_name,
                            logical_discr: 0,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: vac_ty,
                                offset: 4,
                            }],
                        },
                        mires_object::jir::types::VariantDescriptor {
                            name: v_occ_name,
                            logical_discr: 1,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: occ_ty,
                                offset: 4,
                            }],
                        },
                    ],
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: Some(f_tag_name),
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            16,
            true,
        );
        entry_d.js.enum_repr =
            Some(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(entry_d);
        interns
            .types
            .insert(mk_desc(16, TypeKind::Tuple(vec![u32_ty, u32_ty]), 8, true));
        let mut opt_bt_d = mk_desc(
            17,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 17,
                },
                args: vec![bt_ty],
                kind: AdtKind::Enum {
                    variants: vec![
                        mires_object::jir::types::VariantDescriptor {
                            name: v_none_name,
                            logical_discr: 0,
                            fields: vec![],
                        },
                        mires_object::jir::types::VariantDescriptor {
                            name: v_some_name,
                            logical_discr: 1,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: bt_ty,
                                offset: 4,
                            }],
                        },
                    ],
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: Some(f_tag_name),
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            20,
            true,
        );
        opt_bt_d.layout = LayoutFacts::sized(20, std::num::NonZeroU64::new(8).unwrap());
        opt_bt_d.js.enum_repr =
            Some(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(opt_bt_d);
        interns.types.insert(mk_desc(
            18,
            TypeKind::RawPointer {
                mutable: true,
                pointee: opt_bt,
            },
            4,
            false,
        ));

        let mk_dref = |interns: &mut Interns, crate_id: u64, name: &str, h: u64| {
            mires_object::jir::semantic::DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id,
                        local_hash: h,
                    },
                    instantiation: u128::from(h),
                },
                link_name: interns.intern_str(name),
            }
        };

        let p_hm_new = "std::collections::hash::map::HashMap::new";
        let p_bt_entry = "alloc::collections::btree::map::BTreeMap::entry";
        let p_bt_rem_kv = "alloc::collections::btree::map::entry::OccupiedEntry::remove_kv";
        let p_alloc_hm =
            "<alloc::alloc::Global as alloc::alloc::ManagedAlloc<HashMap>>::alloc_elems";
        let p_alloc_opt_bt =
            "<alloc::alloc::Global as alloc::alloc::ManagedAlloc<Option<BTreeMap>>>::alloc_elems";
        let p_box_new_hook = "alloc::alloc::mires_box_new";
        let p_box_new = "alloc::boxed::Box::new";
        let p_box_drop =
            "<alloc::boxed::Box<HashMap, alloc::alloc::Global> as core::ops::Drop>::drop";
        let p_user_cast = "app::bad_cast";
        let p_evil_trait = "<alloc::alloc::Global as app::EvilAlloc>::cast";
        let p_btree_node_cast = "alloc::collections::btree::node::LeafNode::cast_raw";

        let id_hm_new = interns.intern_str(p_hm_new);
        let id_bt_entry = interns.intern_str(p_bt_entry);
        let id_bt_rem_kv = interns.intern_str(p_bt_rem_kv);
        let id_alloc_hm = interns.intern_str(p_alloc_hm);
        let id_alloc_opt_bt = interns.intern_str(p_alloc_opt_bt);
        let id_box_new_hook = interns.intern_str(p_box_new_hook);
        let id_box_new = interns.intern_str(p_box_new);
        let id_box_drop = interns.intern_str(p_box_drop);
        let id_user_cast = interns.intern_str(p_user_cast);
        let id_evil_trait = interns.intern_str(p_evil_trait);
        let id_btree_node_cast = interns.intern_str(p_btree_node_cast);

        let r_hm_new = mk_dref(&mut interns, std_crate, "hm_new", 301);
        let r_bt_new = mk_dref(&mut interns, alloc_crate, "bt_new", 302);
        let r_bt_entry = mk_dref(&mut interns, alloc_crate, "bt_entry", 303);
        let r_bt_rem_kv = mk_dref(&mut interns, alloc_crate, "bt_rem_kv", 304);
        let r_alloc_hm = mk_dref(&mut interns, alloc_crate, "alloc_elems_hm", 305);
        let r_alloc_opt_bt = mk_dref(&mut interns, alloc_crate, "alloc_elems_opt_bt", 306);
        let r_box_new_hook = mk_dref(&mut interns, alloc_crate, "mires_box_new_hm", 307);
        let r_box_new = mk_dref(&mut interns, alloc_crate, "box_new_hm", 308);
        let r_box_drop = mk_dref(&mut interns, alloc_crate, "box_drop_hm", 309);
        let r_adv = mk_dref(&mut interns, 1, "adv_cast", 310);

        let mk_cast_fn = |item_id: ItemId, from_ty: TypeId, to_ty: TypeId| {
            let sig = mk_sig(vec![from_ty], to_ty);
            let mut b = FuncBuilder::new(item_id, sig.clone());
            let p = b.param(from_ty, O);
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: mires_object::jir::semantic::CastKind::PtrToPtr,
                    v: p,
                    from: from_ty,
                    to: to_ty,
                },
                to_ty,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            (sig, b.finish())
        };

        // 1. Positive `alloc_elems` casting `*mut u8 -> *mut HashMap` and `*mut u8 -> *mut Option<BTreeMap>`.
        let (sig_alloc_hm, fn_alloc_hm) = mk_cast_fn(r_alloc_hm.item, raw_u8, raw_hm);
        let (sig_alloc_opt_bt, fn_alloc_opt_bt) =
            mk_cast_fn(r_alloc_opt_bt.item, raw_u8, raw_opt_bt);
        // 2. Positive `mires_box_new::<HashMap>` casting `*mut u8 -> *mut HashMap` + `write_via_move`
        //    (under `BlkRegistered`, `StandardOperation::BoxNew` is intercepted inline; we also test
        //    pure cast-only `mires_box_new` with `TypedHeapMode::Off` below).
        let sig_box_hook = mk_sig(vec![hm_ty], raw_hm);
        let mut bh = FuncBuilder::new(r_box_new_hook.item, sig_box_hook.clone());
        let bh_x = bh.param(hm_ty, O);
        let bh_raw = bh.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Address(8)),
            raw_u8,
            O,
        );
        let bh_ptr = bh.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: mires_object::jir::semantic::CastKind::PtrToPtr,
                v: bh_raw,
                from: raw_u8,
                to: raw_hm,
            },
            raw_hm,
            O,
        );
        bh.effect(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: wvm_sym,
                args: vec![bh_ptr, bh_x],
                types: vec![hm_ty],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            O,
        );
        bh.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bh_ptr)));
        let fn_box_hook_wvm = bh.finish();

        // 3. `Box::new::<HashMap>` calling `mires_box_new` and transmuting `*mut HashMap -> Box<HashMap>`.
        let sig_box_new = mk_sig(vec![hm_ty], box_hm);
        let mut bn = FuncBuilder::new(r_box_new.item, sig_box_new.clone());
        let bn_x = bn.param(hm_ty, O);
        let bn_p = bn.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_box_new_hook.item,
                    link_name: r_box_new_hook.link_name,
                },
                args: vec![bn_x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::BoxNew),
            },
            raw_hm,
            O,
        );
        let bn_b = bn.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: mires_object::jir::semantic::CastKind::Transmute,
                v: bn_p,
                from: raw_hm,
                to: box_hm,
            },
            box_hm,
            O,
        );
        bn.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bn_b)));
        let fn_box_new = bn.finish();

        // 4. `<Box<HashMap, Global> as Drop>::drop` casting `*mut HashMap -> *mut u8`.
        let (sig_box_drop, fn_box_drop) = mk_cast_fn(r_box_drop.item, raw_hm, raw_u8);

        let entry_sig = mk_sig(vec![raw_u8, raw_u32], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let p_u8 = eb.param(raw_u8, O);
        let _p_u32 = eb.param(raw_u32, O);
        let hm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_hm_new.item,
                    link_name: r_hm_new.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            hm_ty,
            O,
        );
        let _hm_box = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_box_new.item,
                    link_name: r_box_new.link_name,
                },
                args: vec![hm],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            box_hm,
            O,
        );
        let hm_ptr = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_alloc_hm.item,
                    link_name: r_alloc_hm.link_name,
                },
                args: vec![p_u8],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            raw_hm,
            O,
        );
        let _drop_u8 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_box_drop.item,
                    link_name: r_box_drop.link_name,
                },
                args: vec![hm_ptr],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            raw_u8,
            O,
        );
        let _opt_bt_ptr = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_alloc_opt_bt.item,
                    link_name: r_alloc_opt_bt.link_name,
                },
                args: vec![p_u8],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            raw_opt_bt,
            O,
        );
        let bt = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_bt_new.item,
                    link_name: r_bt_new.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::BTreeMapNew),
            },
            bt_ty,
            O,
        );
        let bt_r = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(bt),
                path: vec![],
                mutable: true,
            },
            bt_mut,
            O,
        );
        let k0 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 5, bytes: 4 }),
            u32_ty,
            O,
        );
        let ent = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_bt_entry.item,
                    link_name: r_bt_entry.link_name,
                },
                args: vec![bt_r, k0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            entry_ty,
            O,
        );
        let occ = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: ent,
                variant: Some(1),
                field: 0,
            },
            occ_ty,
            O,
        );
        let _kv = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_bt_rem_kv.item,
                    link_name: r_bt_rem_kv.link_name,
                },
                args: vec![occ],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            kv_ty,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let fn_entry = eb.finish();

        let base_items = || -> Vec<LinkItem> {
            vec![
                mk_item(
                    "entry",
                    1,
                    &interns,
                    BodySemantic::Ordinary,
                    entry_sig.clone(),
                    vec![
                        "hm_new",
                        "box_new_hm",
                        "alloc_elems_hm",
                        "box_drop_hm",
                        "alloc_elems_opt_bt",
                        "bt_new",
                        "bt_entry",
                        "bt_rem_kv",
                    ],
                    true,
                ),
                mk_item_with_path(
                    "hm_new",
                    std_crate,
                    301,
                    p_hm_new,
                    id_hm_new,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![], hm_ty),
                    vec![],
                    false,
                ),
                mk_item(
                    "bt_new",
                    302,
                    &interns,
                    BodySemantic::Standard(StandardOperation::BTreeMapNew),
                    mk_sig(vec![], bt_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "bt_entry",
                    alloc_crate,
                    303,
                    p_bt_entry,
                    id_bt_entry,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![bt_mut, u32_ty], entry_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "bt_rem_kv",
                    alloc_crate,
                    304,
                    p_bt_rem_kv,
                    id_bt_rem_kv,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![occ_ty], kv_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "alloc_elems_hm",
                    alloc_crate,
                    305,
                    p_alloc_hm,
                    id_alloc_hm,
                    &interns,
                    BodySemantic::Ordinary,
                    sig_alloc_hm.clone(),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "alloc_elems_opt_bt",
                    alloc_crate,
                    306,
                    p_alloc_opt_bt,
                    id_alloc_opt_bt,
                    &interns,
                    BodySemantic::Ordinary,
                    sig_alloc_opt_bt.clone(),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "mires_box_new_hm",
                    alloc_crate,
                    307,
                    p_box_new_hook,
                    id_box_new_hook,
                    &interns,
                    BodySemantic::Standard(StandardOperation::BoxNew),
                    sig_box_hook.clone(),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "box_new_hm",
                    alloc_crate,
                    308,
                    p_box_new,
                    id_box_new,
                    &interns,
                    BodySemantic::Ordinary,
                    sig_box_new.clone(),
                    vec!["mires_box_new_hm"],
                    false,
                ),
                mk_item_with_path(
                    "box_drop_hm",
                    alloc_crate,
                    309,
                    p_box_drop,
                    id_box_drop,
                    &interns,
                    BodySemantic::Ordinary,
                    sig_box_drop.clone(),
                    vec![],
                    false,
                ),
            ]
        };

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap_blk = HeapPlan {
            typed_heap_mode: crate::analysis::heap::TypedHeapMode::BlkRegistered,
            non_rc_raw_alloc_reachable: true,
            ..HeapPlan::default()
        };

        let run_case = |extra: Option<(LinkItem, Func)>, heap: &HeapPlan| {
            let mut table = BTreeMap::new();
            let mut live = BTreeSet::new();
            for mut item in base_items() {
                if item.name.as_str() == "entry" {
                    if let Some((ref adv, _)) = extra {
                        item.refs.insert(adv.name.clone());
                    }
                }
                live.insert(item.name.clone());
                table.insert(item.name.clone(), item);
            }
            let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
            funcs.insert(JsName::new("entry".to_owned()), Ok(fn_entry.clone()));
            funcs.insert(
                JsName::new("alloc_elems_hm".to_owned()),
                Ok(fn_alloc_hm.clone()),
            );
            funcs.insert(
                JsName::new("alloc_elems_opt_bt".to_owned()),
                Ok(fn_alloc_opt_bt.clone()),
            );
            funcs.insert(
                JsName::new("mires_box_new_hm".to_owned()),
                Ok(fn_box_hook_wvm.clone()),
            );
            funcs.insert(JsName::new("box_new_hm".to_owned()), Ok(fn_box_new.clone()));
            funcs.insert(
                JsName::new("box_drop_hm".to_owned()),
                Ok(fn_box_drop.clone()),
            );
            if let Some((adv_item, adv_fn)) = extra {
                live.insert(adv_item.name.clone());
                funcs.insert(adv_item.name.clone(), Ok(adv_fn));
                table.insert(adv_item.name.clone(), adv_item);
            }
            let cx = ReprCx {
                opts: &opts,
                heap,
                drop_glue: &drop_glue,
            };
            plan_and_commit(&table, &funcs, &live, &cx)
        };

        // Positive: Box<HashMap> + Vec<HashMap> (trait-qualified alloc_elems) + Option<BTreeMap> +
        // OccupiedEntry::remove_kv all commit under BlkRegistered.
        let pos = run_case(None, &heap_blk);
        assert!(
            pos.committed_native_types.contains(&hm_ty),
            "Box<HashMap> + alloc_elems<HashMap> must commit: {:?}",
            pos.block.decisions
        );
        assert!(
            pos.committed_native_types.contains(&bt_ty),
            "BTreeMap with alloc_elems<Option<BTreeMap>> + OccupiedEntry::remove_kv must commit: {:?}",
            pos.block.decisions
        );
        assert!(
            matches!(
                pos.map_inline_ops.get("bt_rem_kv"),
                Some(MapInlineOp::EntryAux {
                    op: HashAuxOp::OccupiedRemoveEntry,
                    ..
                })
            ),
            "BTreeMap OccupiedEntry::remove_kv must lower as OccupiedRemoveEntry: {:?}",
            pos.map_inline_ops
        );

        // Positive: pure cast-only `mires_box_new::<HashMap>` also passes `is_alloc_u8_container_ptr_cast`
        // even under `TypedHeapMode::Off` when the cast itself is audited directly.
        let mut cast_only_hook_fn = mk_cast_fn(r_box_new_hook.item, raw_u8, raw_hm).1;
        cast_only_hook_fn.sig = mk_sig(vec![raw_u8], raw_hm);
        {
            let mut table = BTreeMap::new();
            let mut live = BTreeSet::new();
            for item in base_items() {
                if item.name.as_str() == "mires_box_new_hm" {
                    let mut hook = mk_item_with_path(
                        "mires_box_new_hm",
                        alloc_crate,
                        307,
                        p_box_new_hook,
                        id_box_new_hook,
                        &interns,
                        BodySemantic::Ordinary,
                        mk_sig(vec![raw_u8], raw_hm),
                        vec![],
                        false,
                    );
                    hook.crate_name = "app".to_owned();
                    live.insert(hook.name.clone());
                    table.insert(hook.name.clone(), hook);
                    continue;
                }
                live.insert(item.name.clone());
                table.insert(item.name.clone(), item);
            }
            let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
            funcs.insert(JsName::new("entry".to_owned()), Ok(fn_entry.clone()));
            funcs.insert(
                JsName::new("alloc_elems_hm".to_owned()),
                Ok(fn_alloc_hm.clone()),
            );
            funcs.insert(
                JsName::new("alloc_elems_opt_bt".to_owned()),
                Ok(fn_alloc_opt_bt.clone()),
            );
            funcs.insert(
                JsName::new("mires_box_new_hm".to_owned()),
                Ok(cast_only_hook_fn),
            );
            funcs.insert(JsName::new("box_new_hm".to_owned()), Ok(fn_box_new.clone()));
            funcs.insert(
                JsName::new("box_drop_hm".to_owned()),
                Ok(fn_box_drop.clone()),
            );
            let heap_off = HeapPlan::default();
            let cx = ReprCx {
                opts: &opts,
                heap: &heap_off,
                drop_glue: &drop_glue,
            };
            let out_off = plan_and_commit(&table, &funcs, &live, &cx);
            assert!(
                out_off.committed_native_types.contains(&hm_ty),
                "mires_box_new *mut u8 -> *mut HashMap cast must pass is_alloc_u8_container_ptr_cast: {:?}",
                out_off.block.decisions
            );
        }

        // Adversarial 1: user function casting `*mut u8 -> *mut HashMap` must fail closed.
        let (sig_adv_hm, fn_adv_hm) = mk_cast_fn(r_adv.item, raw_u8, raw_hm);
        let adv_user = mk_item_with_path(
            "adv_cast",
            1,
            310,
            p_user_cast,
            id_user_cast,
            &interns,
            BodySemantic::Ordinary,
            sig_adv_hm.clone(),
            vec![],
            false,
        );
        let out_user = run_case(Some((adv_user, fn_adv_hm.clone())), &heap_blk);
        assert!(
            !out_user.committed_native_types.contains(&hm_ty),
            "user *mut u8 -> *mut HashMap cast must disqualify HashMap"
        );

        // Adversarial 2: user trait impl for `alloc::alloc::Global` must fail closed.
        let adv_trait = mk_item_with_path(
            "adv_cast",
            1,
            310,
            p_evil_trait,
            id_evil_trait,
            &interns,
            BodySemantic::Ordinary,
            sig_adv_hm,
            vec![],
            false,
        );
        let out_trait = run_case(Some((adv_trait, fn_adv_hm)), &heap_blk);
        assert!(
            !out_trait.committed_native_types.contains(&hm_ty),
            "<alloc::alloc::Global as app::EvilAlloc>::cast must disqualify HashMap"
        );

        // Adversarial 3: map-internal `btree::node` raw byte cast must fail closed.
        let (sig_adv_bt, fn_adv_bt) = mk_cast_fn(r_adv.item, raw_u8, raw_opt_bt);
        let adv_node = mk_item_with_path(
            "adv_cast",
            alloc_crate,
            310,
            p_btree_node_cast,
            id_btree_node_cast,
            &interns,
            BodySemantic::Ordinary,
            sig_adv_bt,
            vec![],
            false,
        );
        let out_node = run_case(Some((adv_node, fn_adv_bt)), &heap_blk);
        assert!(
            !out_node.committed_native_types.contains(&bt_ty),
            "btree::node raw byte cast must disqualify BTreeMap"
        );

        // Adversarial 4: non-u8 punning cast (`*mut u32 -> *mut HashMap`) even inside `alloc_elems`
        // must fail closed.
        let (sig_adv_pun, fn_adv_pun) = mk_cast_fn(r_adv.item, raw_u32, raw_hm);
        let adv_pun = mk_item_with_path(
            "adv_cast",
            alloc_crate,
            310,
            p_alloc_hm,
            id_alloc_hm,
            &interns,
            BodySemantic::Ordinary,
            sig_adv_pun,
            vec![],
            false,
        );
        let out_pun = run_case(Some((adv_pun, fn_adv_pun)), &heap_blk);
        assert!(
            !out_pun.committed_native_types.contains(&hm_ty),
            "non-u8 *mut u32 -> *mut HashMap cast in alloc_elems must disqualify HashMap"
        );

        // Adversarial 5: casting `*mut u8 -> *mut OccupiedEntry` (active aux iterator/entry) even
        // inside `alloc_elems` must fail closed.
        let (sig_adv_iter, fn_adv_iter) = mk_cast_fn(r_adv.item, raw_u8, raw_occ);
        let adv_iter = mk_item_with_path(
            "adv_cast",
            alloc_crate,
            310,
            p_alloc_opt_bt,
            id_alloc_opt_bt,
            &interns,
            BodySemantic::Ordinary,
            sig_adv_iter,
            vec![],
            false,
        );
        let out_iter = run_case(Some((adv_iter, fn_adv_iter)), &heap_blk);
        assert!(
            !out_iter.committed_native_types.contains(&bt_ty),
            "*mut u8 -> *mut OccupiedEntry cast in alloc_elems must disqualify BTreeMap"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "eight-case positive and adversarial audit fixture for null-check ptr casts, alloc_elems NonNull casts, and identity [Proj::Deref] RawViews"
    )]
    fn null_check_ptr_cast_alloc_elems_non_null_and_identity_raw_view_audit() {
        #[derive(Clone, Copy, Debug)]
        enum Case {
            Valid,
            NullCheckCompareAgainstOne,
            NullCheckAddrEscapes,
            NonIdentityRawViewEmptyPath,
            NonIdentityRawViewFieldPath,
            IdentityRawViewEscapes,
            IdentityRawViewBytePuns,
            IdentityRawViewOnDirectMap,
        }

        const O: OriginId = OriginId(0);
        let mut interns = Interns::default();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let u8_ty = TypeId(3);
        let bool_ty = TypeId(4);
        let raw_u8 = TypeId(5);
        let rs_ty = TypeId(6);
        let hm_ty = TypeId(7);
        let raw_hm = TypeId(8);
        let nn_hm = TypeId(9);
        let ref_hm = TypeId(10);
        let wrap_ty = TypeId(11);
        let ref_wrap = TypeId(12);
        let raw_wrap = TypeId(13);
        let nn_wrap = TypeId(14);

        let std_crate = 4u64;
        let alloc_crate = 5u64;
        let rs_name = interns.intern_str("RandomState");
        let hm_name = interns.intern_str("HashMap");
        let nn_name = interns.intern_str("NonNull");
        let wrap_name = interns.intern_str("ArcInner");
        let f_ptr = interns.intern_str("pointer");
        let f_data = interns.intern_str("data");
        let f_strong = interns.intern_str("strong");

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        let mut u8_d = mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
            1,
            false,
        );
        u8_d.js.byte_element = true;
        interns.types.insert(u8_d);
        interns.types.insert(mk_desc(4, TypeKind::Bool, 1, false));
        interns.types.insert(mk_desc(
            5,
            TypeKind::RawPointer {
                mutable: true,
                pointee: u8_ty,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 6,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: rs_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            16,
            false,
        ));
        let mut hm_d = mk_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 7,
                },
                args: vec![u32_ty, u32_ty, rs_ty],
                kind: AdtKind::Struct {
                    name: hm_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            24,
            true,
        );
        hm_d.layout = LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap());
        hm_d.adt_meta_mut().unwrap().boundary_kind = BoundaryKind::StdHashMap;
        interns.types.insert(hm_d);
        interns.types.insert(mk_desc(
            8,
            TypeKind::RawPointer {
                mutable: true,
                pointee: hm_ty,
            },
            4,
            false,
        ));
        let mut nn_hm_d = mk_desc(
            9,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 9,
                },
                args: vec![hm_ty],
                kind: AdtKind::Struct {
                    name: nn_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f_ptr),
                        ty: raw_hm,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            4,
            false,
        );
        nn_hm_d.js.peeled = raw_hm;
        nn_hm_d.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: 0,
            ty: raw_hm,
        });
        interns.types.insert(nn_hm_d);
        let _ = mk_ref(&mut interns, 10, hm_ty, true);
        interns.types.insert(mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 11,
                },
                args: vec![hm_ty],
                kind: AdtKind::Struct {
                    name: wrap_name,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_data),
                            ty: hm_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_strong),
                            ty: u32_ty,
                            offset: 24,
                        },
                    ],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            32,
            true,
        ));
        let _ = mk_ref(&mut interns, 12, wrap_ty, true);
        interns.types.insert(mk_desc(
            13,
            TypeKind::RawPointer {
                mutable: true,
                pointee: wrap_ty,
            },
            4,
            false,
        ));
        let mut nn_wrap_d = mk_desc(
            14,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 14,
                },
                args: vec![wrap_ty],
                kind: AdtKind::Struct {
                    name: nn_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f_ptr),
                        ty: raw_wrap,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            4,
            false,
        );
        nn_wrap_d.js.peeled = raw_wrap;
        nn_wrap_d.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: 0,
            ty: raw_wrap,
        });
        interns.types.insert(nn_wrap_d);

        let mk_dref = |interns: &mut Interns, crate_id: u64, name: &str, h: u64| {
            mires_object::jir::semantic::DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id,
                        local_hash: h,
                    },
                    instantiation: u128::from(h),
                },
                link_name: interns.intern_str(name),
            }
        };

        let p_hm_new = "std::collections::hash::map::HashMap::new";
        let p_alloc_hm =
            "<alloc::alloc::Global as alloc::alloc::ManagedAlloc<HashMap>>::alloc_elems";
        let p_arc_new = "alloc::sync::Arc::new";
        let p_probe = "app::probe";
        let id_hm_new = interns.intern_str(p_hm_new);
        let id_alloc_hm = interns.intern_str(p_alloc_hm);
        let id_arc_new = interns.intern_str(p_arc_new);
        let id_probe = interns.intern_str(p_probe);

        let r_hm_new = mk_dref(&mut interns, std_crate, "hm_new", 401);
        let r_alloc_hm = mk_dref(&mut interns, alloc_crate, "alloc_elems_hm", 402);
        let r_arc_new = mk_dref(&mut interns, alloc_crate, "arc_new_wrap", 403);
        let r_probe = mk_dref(&mut interns, 1, "probe", 404);

        // `alloc_elems::<HashMap>`: casts `*mut u8 -> *mut HashMap`, null-checks
        // `Transmute(*mut HashMap -> usize) == 0`, and casts `*mut HashMap -> NonNull<HashMap>`.
        let sig_alloc_hm = mk_sig(vec![raw_u8], nn_hm);
        let mut ab = FuncBuilder::new(r_alloc_hm.item, sig_alloc_hm.clone());
        let ap_u8 = ab.param(raw_u8, O);
        let ap = ab.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: ap_u8,
                from: raw_u8,
                to: raw_hm,
            },
            raw_hm,
            O,
        );
        let a_addr = ab.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: ap,
                from: raw_hm,
                to: u32_ty,
            },
            u32_ty,
            O,
        );
        let a_zero = ab.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            u32_ty,
            O,
        );
        let _a_is_null = ab.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: a_addr,
                r: a_zero,
                ty: u32_ty,
            },
            bool_ty,
            O,
        );
        let a_nn = ab.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: ap,
                from: raw_hm,
                to: nn_hm,
            },
            nn_hm,
            O,
        );
        ab.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(a_nn)));
        let fn_alloc_hm = ab.finish();

        // `Arc::new`-shaped helper on `ArcInner<HashMap>`: identity `[Proj::Deref]` `RawView`
        // feeding ONLY null-check `Transmute -> usize == 0` and `Transmute -> NonNull<ArcInner>`,
        // plus `PointerExposeProvenance(*mut ArcInner -> usize) != 0`.
        let sig_arc_new = mk_sig(vec![ref_wrap], nn_wrap);
        let mut arc_b = FuncBuilder::new(r_arc_new.item, sig_arc_new.clone());
        let arc_r = arc_b.param(ref_wrap, O);
        let arc_raw = arc_b.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Value(arc_r),
                path: vec![Proj::Deref],
                mutable: true,
            },
            raw_wrap,
            O,
        );
        let arc_addr = arc_b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: arc_raw,
                from: raw_wrap,
                to: u32_ty,
            },
            u32_ty,
            O,
        );
        let arc_zero = arc_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            u32_ty,
            O,
        );
        let _arc_is_null = arc_b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: arc_addr,
                r: arc_zero,
                ty: u32_ty,
            },
            bool_ty,
            O,
        );
        let arc_nn = arc_b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: arc_raw,
                from: raw_wrap,
                to: nn_wrap,
            },
            nn_wrap,
            O,
        );
        let arc_exp = arc_b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: arc_nn,
                from: nn_wrap,
                to: u32_ty,
            },
            u32_ty,
            O,
        );
        let _arc_non_null = arc_b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Ne,
                l: arc_exp,
                r: arc_zero,
                ty: u32_ty,
            },
            bool_ty,
            O,
        );
        arc_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(arc_nn)));
        let fn_arc_new = arc_b.finish();

        let run = |case: Case| -> ReprOutcome {
            let entry_sig = mk_sig(vec![raw_u8], unit);
            let mut eb = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                entry_sig.clone(),
            );
            let p_raw_u8 = eb.param(raw_u8, O);
            let hm = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: r_hm_new.item,
                        link_name: r_hm_new.link_name,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                hm_ty,
                O,
            );
            let one = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                u32_ty,
                O,
            );
            let wrap = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: wrap_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![hm, one],
                },
                wrap_ty,
                O,
            );
            let wrap_ref = eb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(wrap),
                    path: vec![],
                    mutable: true,
                },
                ref_wrap,
                O,
            );
            let _nn_hm = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: r_alloc_hm.item,
                        link_name: r_alloc_hm.link_name,
                    },
                    args: vec![p_raw_u8],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                nn_hm,
                O,
            );
            let _nn_wrap = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: r_arc_new.item,
                        link_name: r_arc_new.link_name,
                    },
                    args: vec![wrap_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                nn_wrap,
                O,
            );

            let mut entry_refs = vec!["hm_new", "alloc_elems_hm", "arc_new_wrap"];
            let extra: Option<(Signature, Func)> = match case {
                Case::Valid => None,
                Case::NullCheckCompareAgainstOne => {
                    let sig = mk_sig(vec![ref_wrap], bool_ty);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let r = pb.param(ref_wrap, O);
                    let addr = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: r,
                            from: ref_wrap,
                            to: u32_ty,
                        },
                        u32_ty,
                        O,
                    );
                    let c1 = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                        u32_ty,
                        O,
                    );
                    let cmp = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: addr,
                            r: c1,
                            ty: u32_ty,
                        },
                        bool_ty,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cmp)));
                    Some((sig, pb.finish()))
                }
                Case::NullCheckAddrEscapes => {
                    let sig = mk_sig(vec![ref_wrap], u32_ty);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let r = pb.param(ref_wrap, O);
                    let addr = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: r,
                            from: ref_wrap,
                            to: u32_ty,
                        },
                        u32_ty,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(addr)));
                    Some((sig, pb.finish()))
                }
                Case::NonIdentityRawViewEmptyPath => {
                    let sig = mk_sig(vec![wrap_ty], nn_wrap);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let w = pb.param(wrap_ty, O);
                    let raw = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(w),
                            path: vec![],
                            mutable: true,
                        },
                        raw_wrap,
                        O,
                    );
                    let nn = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: raw,
                            from: raw_wrap,
                            to: nn_wrap,
                        },
                        nn_wrap,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(nn)));
                    Some((sig, pb.finish()))
                }
                Case::NonIdentityRawViewFieldPath => {
                    let sig = mk_sig(vec![ref_wrap], nn_hm);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let r = pb.param(ref_wrap, O);
                    let raw = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(r),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: hm_ty,
                                },
                            ],
                            mutable: true,
                        },
                        raw_hm,
                        O,
                    );
                    let nn = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: raw,
                            from: raw_hm,
                            to: nn_hm,
                        },
                        nn_hm,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(nn)));
                    Some((sig, pb.finish()))
                }
                Case::IdentityRawViewEscapes => {
                    let sig = mk_sig(vec![ref_wrap], raw_wrap);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let r = pb.param(ref_wrap, O);
                    let raw = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(r),
                            path: vec![Proj::Deref],
                            mutable: true,
                        },
                        raw_wrap,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(raw)));
                    Some((sig, pb.finish()))
                }
                Case::IdentityRawViewBytePuns => {
                    let sig = mk_sig(vec![ref_wrap], raw_u8);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let r = pb.param(ref_wrap, O);
                    let raw = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(r),
                            path: vec![Proj::Deref],
                            mutable: true,
                        },
                        raw_wrap,
                        O,
                    );
                    let bytes = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: raw,
                            from: raw_wrap,
                            to: raw_u8,
                        },
                        raw_u8,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bytes)));
                    Some((sig, pb.finish()))
                }
                Case::IdentityRawViewOnDirectMap => {
                    let sig = mk_sig(vec![ref_hm], nn_hm);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let r = pb.param(ref_hm, O);
                    let raw = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(r),
                            path: vec![Proj::Deref],
                            mutable: true,
                        },
                        raw_hm,
                        O,
                    );
                    let nn = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: raw,
                            from: raw_hm,
                            to: nn_hm,
                        },
                        nn_hm,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(nn)));
                    Some((sig, pb.finish()))
                }
            };

            if extra.is_some() {
                entry_refs.push("probe");
            }
            eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let fn_entry = eb.finish();

            let mut table = BTreeMap::new();
            let mut live = BTreeSet::new();
            let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
            let items = vec![
                mk_item(
                    "entry",
                    1,
                    &interns,
                    BodySemantic::Ordinary,
                    entry_sig,
                    entry_refs,
                    true,
                ),
                mk_item_with_path(
                    "hm_new",
                    std_crate,
                    401,
                    p_hm_new,
                    id_hm_new,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![], hm_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "alloc_elems_hm",
                    alloc_crate,
                    402,
                    p_alloc_hm,
                    id_alloc_hm,
                    &interns,
                    BodySemantic::Ordinary,
                    sig_alloc_hm.clone(),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "arc_new_wrap",
                    alloc_crate,
                    403,
                    p_arc_new,
                    id_arc_new,
                    &interns,
                    BodySemantic::Ordinary,
                    sig_arc_new.clone(),
                    vec![],
                    false,
                ),
            ];
            for item in items {
                live.insert(item.name.clone());
                table.insert(item.name.clone(), item);
            }
            funcs.insert(JsName::new("entry".to_owned()), Ok(fn_entry));
            funcs.insert(
                JsName::new("alloc_elems_hm".to_owned()),
                Ok(fn_alloc_hm.clone()),
            );
            funcs.insert(
                JsName::new("arc_new_wrap".to_owned()),
                Ok(fn_arc_new.clone()),
            );
            if let Some((sig, f)) = extra {
                let probe_item = mk_item_with_path(
                    "probe",
                    1,
                    404,
                    p_probe,
                    id_probe,
                    &interns,
                    BodySemantic::Ordinary,
                    sig,
                    vec![],
                    false,
                );
                live.insert(probe_item.name.clone());
                table.insert(probe_item.name.clone(), probe_item);
                funcs.insert(JsName::new("probe".to_owned()), Ok(f));
            }

            let drop_glue = DropGlueIndex::default();
            let opts = Opts::default();
            let heap = HeapPlan {
                typed_heap_mode: crate::analysis::heap::TypedHeapMode::BlkRegistered,
                non_rc_raw_alloc_reachable: true,
                ..HeapPlan::default()
            };
            let cx = ReprCx {
                opts: &opts,
                heap: &heap,
                drop_glue: &drop_glue,
            };
            plan_and_commit(&table, &funcs, &live, &cx)
        };

        let ok = run(Case::Valid);
        assert!(
            ok.committed_native_types.contains(&hm_ty),
            "pure null-check ptr casts, alloc_elems *mut T -> NonNull<T>, and identity [Proj::Deref] RawView -> NonNull<ArcInner<T>> must allow HashMap to commit: {:?}",
            ok.block.decisions
        );

        for bad in [
            Case::NullCheckCompareAgainstOne,
            Case::NullCheckAddrEscapes,
            Case::NonIdentityRawViewEmptyPath,
            Case::NonIdentityRawViewFieldPath,
            Case::IdentityRawViewEscapes,
            Case::IdentityRawViewBytePuns,
            Case::IdentityRawViewOnDirectMap,
        ] {
            let out = run(bad);
            assert!(
                !out.committed_native_types.contains(&hm_ty),
                "adversarial case {bad:?} MUST disqualify HashMap"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies constant-folded dead branch casts, map-free sibling-field RawView, and container ptr_offset_from with fail-closed adversarial cases"
    )]
    fn native_map_dead_branch_cast_map_free_field_raw_view_and_ptr_offset_from() {
        #[derive(Clone, Copy, Debug)]
        enum Case {
            /// Dead constant-false ZST branch with `Transmute(usize -> *mut Wrap)`,
            /// sibling-field `RawView` through `RcInner -> Cell<u32> -> UnsafeCell<u32>`, and
            /// `ptr_offset_from_unsigned` on `*const Wrap` all allow `HashMap` to commit.
            ValidAllThree,
            /// Same ZST branch gated on `Const(true)` (live!) -> MUST fail closed.
            LiveZstBranchCastDisqualifies,
            /// `RawView` projecting to a scalar field of a `Union` sharing storage with `Wrap`
            /// -> MUST fail closed.
            UnionSiblingFieldRawViewDisqualifies,
            /// `RawView` projecting into a field of `HashMap` itself -> MUST fail closed.
            DirectMapFieldRawViewDisqualifies,
            /// `RawView` projecting to a sibling field whose type contains `HashMap` -> MUST fail closed.
            MapContainingSiblingFieldRawViewDisqualifies,
            /// `ptr_offset_from_unsigned` on `*const HashMap` directly -> MUST fail closed.
            DirectMapPtrOffsetFromDisqualifies,
        }

        let mut interns = Interns::new();
        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let rs_ty = TypeId(4);
        let hm_ty = TypeId(5);
        let raw_hm = TypeId(6);
        let uc_u32 = TypeId(7);
        let cell_u32 = TypeId(8);
        let raw_uc_u32 = TypeId(9);
        let rc_inner_ty = TypeId(10);
        let raw_rc_inner = TypeId(11);
        let union_ty = TypeId(12);
        let raw_union = TypeId(13);
        let raw_u32 = TypeId(14);
        let outer_ty = TypeId(15);
        let raw_outer = TypeId(16);

        let std_crate = 10u64;
        let alloc_crate = 11u64;
        let core_crate = 12u64;

        let rs_name = interns.intern_str("RandomState");
        let hm_name = interns.intern_str("HashMap");
        let uc_name = interns.intern_str("UnsafeCell");
        let cell_name = interns.intern_str("Cell");
        let rc_inner_name = interns.intern_str("RcInner");
        let union_name = interns.intern_str("BadUnion");
        let outer_name = interns.intern_str("Outer");
        let f_value = interns.intern_str("value");
        let f_strong = interns.intern_str("strong");
        let f_weak = interns.intern_str("weak");
        let f_data = interns.intern_str("data");
        let f_len = interns.intern_str("len");
        let f_flag = interns.intern_str("flag");
        let f_wrap = interns.intern_str("wrap");

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
        interns.types.insert(mk_desc(2, TypeKind::Bool, 1, false));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 4,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: rs_name,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            16,
            false,
        ));
        let mut hm_d = mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 5,
                },
                args: vec![u32_ty, u32_ty, rs_ty],
                kind: AdtKind::Struct {
                    name: hm_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f_len),
                        ty: u32_ty,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            24,
            true,
        );
        hm_d.layout = LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap());
        hm_d.adt_meta_mut().unwrap().boundary_kind = BoundaryKind::StdHashMap;
        interns.types.insert(hm_d);
        interns.types.insert(mk_desc(
            6,
            TypeKind::RawPointer {
                mutable: false,
                pointee: hm_ty,
            },
            4,
            false,
        ));
        let mut uc_d = mk_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 7,
                },
                args: vec![u32_ty],
                kind: AdtKind::Struct {
                    name: uc_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f_value),
                        ty: u32_ty,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            4,
            false,
        );
        uc_d.js.peeled = u32_ty;
        uc_d.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: 0,
            ty: u32_ty,
        });
        interns.types.insert(uc_d);
        let mut cell_d = mk_desc(
            8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 8,
                },
                args: vec![u32_ty],
                kind: AdtKind::Struct {
                    name: cell_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f_value),
                        ty: uc_u32,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            4,
            false,
        );
        cell_d.js.peeled = u32_ty;
        cell_d.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: 0,
            ty: uc_u32,
        });
        interns.types.insert(cell_d);
        interns.types.insert(mk_desc(
            9,
            TypeKind::RawPointer {
                mutable: false,
                pointee: uc_u32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 10,
                },
                args: vec![hm_ty],
                kind: AdtKind::Struct {
                    name: rc_inner_name,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_strong),
                            ty: cell_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_weak),
                            ty: cell_u32,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_data),
                            ty: hm_ty,
                            offset: 8,
                        },
                    ],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            32,
            true,
        ));
        interns.types.insert(mk_desc(
            11,
            TypeKind::RawPointer {
                mutable: false,
                pointee: rc_inner_ty,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            12,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                args: vec![hm_ty],
                kind: AdtKind::Union {
                    name: union_name,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_flag),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_data),
                            ty: hm_ty,
                            offset: 0,
                        },
                    ],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            24,
            true,
        ));
        interns.types.insert(mk_desc(
            13,
            TypeKind::RawPointer {
                mutable: false,
                pointee: union_ty,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            14,
            TypeKind::RawPointer {
                mutable: false,
                pointee: u32_ty,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 15,
                },
                args: vec![hm_ty],
                kind: AdtKind::Struct {
                    name: outer_name,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_wrap),
                            ty: rc_inner_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_flag),
                            ty: u32_ty,
                            offset: 32,
                        },
                    ],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            40,
            true,
        ));
        interns.types.insert(mk_desc(
            16,
            TypeKind::RawPointer {
                mutable: false,
                pointee: outer_ty,
            },
            4,
            false,
        ));

        let intr_offset_from_unsigned = interns.intern_str("ptr_offset_from_unsigned");
        let p_hm_new = "std::collections::hash::map::HashMap::new";
        let p_probe = "app::probe";
        let id_hm_new = interns.intern_str(p_hm_new);
        let id_probe = interns.intern_str(p_probe);

        let r_hm_new = mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 501,
                },
                instantiation: 501,
            },
            link_name: interns.intern_str("hm_new"),
        };
        let r_probe = mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 502,
                },
                instantiation: 502,
            },
            link_name: interns.intern_str("probe"),
        };

        let run = |case: Case| -> ReprOutcome {
            let entry_sig = mk_sig(vec![], unit);
            let mut eb = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                entry_sig.clone(),
            );
            let _hm = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: r_hm_new.item,
                        link_name: r_hm_new.link_name,
                    },
                    args: vec![],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                hm_ty,
                O,
            );
            eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let fn_entry = eb.finish();

            let (probe_sig, probe_fn) = match case {
                Case::ValidAllThree | Case::LiveZstBranchCastDisqualifies => {
                    let sig = mk_sig(vec![raw_rc_inner, raw_rc_inner], u32_ty);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let p0 = pb.param(raw_rc_inner, O);
                    let p1 = pb.param(raw_rc_inner, O);
                    let cond = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(matches!(case, Case::LiveZstBranchCastDisqualifies)),
                            bytes: 1,
                        }),
                        bool_ty,
                        O,
                    );
                    let dead_bb = pb.block();
                    let live_bb = pb.block();
                    pb.terminate(
                        FuncBuilder::ENTRY,
                        RTerm::Switch {
                            scrut: cond,
                            scrut_ty: bool_ty,
                            cases: vec![mires_jir_ssa::repr::SwitchCase::bare(0, live_bb)],
                            default: mires_jir_ssa::repr::BlockTarget::bare(dead_bb),
                        },
                    );
                    let align = pb.op(
                        dead_bb,
                        OpKind::Const(ConstTree::Scalar { bits: 8, bytes: 4 }),
                        u32_ty,
                        O,
                    );
                    let _dangling = pb.op(
                        dead_bb,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: align,
                            from: u32_ty,
                            to: raw_rc_inner,
                        },
                        raw_rc_inner,
                        O,
                    );
                    pb.terminate(
                        dead_bb,
                        RTerm::Goto(mires_jir_ssa::repr::BlockTarget::bare(live_bb)),
                    );

                    // Sibling-field RawView through `RcInner -> Cell<u32> -> UnsafeCell<u32>`.
                    let _weak_ptr = pb.op(
                        live_bb,
                        OpKind::RawView {
                            root: Root::Value(p0),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 1,
                                    ty: cell_u32,
                                },
                                Proj::Field {
                                    field: 0,
                                    ty: uc_u32,
                                },
                            ],
                            mutable: false,
                        },
                        raw_uc_u32,
                        O,
                    );
                    // `ptr_offset_from_unsigned` on `*const RcInner<HashMap>`.
                    let dist = pb.op(
                        live_bb,
                        OpKind::Intrinsic {
                            name: intr_offset_from_unsigned,
                            types: vec![rc_inner_ty],
                            args: vec![p0, p1],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                        u32_ty,
                        O,
                    );
                    pb.terminate(live_bb, RTerm::Return(Some(dist)));
                    (sig, pb.finish())
                }
                Case::UnionSiblingFieldRawViewDisqualifies => {
                    let sig = mk_sig(vec![raw_union], raw_u32);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let p0 = pb.param(raw_union, O);
                    let raw = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(p0),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: u32_ty,
                                },
                            ],
                            mutable: false,
                        },
                        raw_u32,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(raw)));
                    (sig, pb.finish())
                }
                Case::DirectMapFieldRawViewDisqualifies => {
                    let sig = mk_sig(vec![raw_hm], raw_u32);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let p0 = pb.param(raw_hm, O);
                    let raw = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(p0),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: u32_ty,
                                },
                            ],
                            mutable: false,
                        },
                        raw_u32,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(raw)));
                    (sig, pb.finish())
                }
                Case::MapContainingSiblingFieldRawViewDisqualifies => {
                    let sig = mk_sig(vec![raw_outer], raw_rc_inner);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let p0 = pb.param(raw_outer, O);
                    let raw = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(p0),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: rc_inner_ty,
                                },
                            ],
                            mutable: false,
                        },
                        raw_rc_inner,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(raw)));
                    (sig, pb.finish())
                }
                Case::DirectMapPtrOffsetFromDisqualifies => {
                    let sig = mk_sig(vec![raw_hm, raw_hm], u32_ty);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let p0 = pb.param(raw_hm, O);
                    let p1 = pb.param(raw_hm, O);
                    let dist = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Intrinsic {
                            name: intr_offset_from_unsigned,
                            types: vec![hm_ty],
                            args: vec![p0, p1],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                        u32_ty,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(dist)));
                    (sig, pb.finish())
                }
            };

            let mut table = BTreeMap::new();
            let mut live = BTreeSet::new();
            let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
            for item in [
                mk_item(
                    "entry",
                    1,
                    &interns,
                    BodySemantic::Ordinary,
                    entry_sig,
                    vec!["hm_new", "probe"],
                    true,
                ),
                mk_item_with_path(
                    "hm_new",
                    std_crate,
                    501,
                    p_hm_new,
                    id_hm_new,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![], hm_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "probe",
                    1,
                    502,
                    p_probe,
                    id_probe,
                    &interns,
                    BodySemantic::Ordinary,
                    probe_sig,
                    vec![],
                    false,
                ),
            ] {
                live.insert(item.name.clone());
                table.insert(item.name.clone(), item);
            }
            funcs.insert(JsName::new("entry".to_owned()), Ok(fn_entry));
            funcs.insert(JsName::new("probe".to_owned()), Ok(probe_fn));

            let drop_glue = DropGlueIndex::default();
            let opts = Opts::default();
            let heap = HeapPlan::default();
            let cx = ReprCx {
                opts: &opts,
                heap: &heap,
                drop_glue: &drop_glue,
            };
            plan_and_commit(&table, &funcs, &live, &cx)
        };

        let ok = run(Case::ValidAllThree);
        assert!(
            ok.committed_native_types.contains(&hm_ty),
            "dead-branch ZST cast, map-free sibling-field RawView, and container ptr_offset_from_unsigned must allow HashMap to commit: {:?}",
            ok.block.decisions
        );

        for bad in [
            Case::LiveZstBranchCastDisqualifies,
            Case::UnionSiblingFieldRawViewDisqualifies,
            Case::DirectMapFieldRawViewDisqualifies,
            Case::MapContainingSiblingFieldRawViewDisqualifies,
            Case::DirectMapPtrOffsetFromDisqualifies,
        ] {
            let out = run(bad);
            assert!(
                !out.committed_native_types.contains(&hm_ty),
                "adversarial case {bad:?} MUST disqualify HashMap"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive positive and adversarial fixture for stdlib map audit rules"
    )]
    fn native_map_stdlib_weak_mutex_refcell_drain_and_copy_audit_rules() {
        use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, VtableBody};
        use mires_object::jir::types::{
            AdtMeta, BoundaryKind, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, NominalAbi,
            TransparentField, VariantDescriptor,
        };
        use std::num::NonZeroU64;

        #[derive(Clone, Copy, Debug)]
        enum Case {
            ValidAll,
            UnauditedVtableArcCoercion,
            ZstSentinelCompareAgainstOne,
            DeallocCastToUserFunc,
            MutexRawPtrEscapes,
            RefCellAggregateToUserStruct,
            DirectMapCopyDisqualifies,
            OptionDirectMapCopyDisqualifies,
            DeadDirectMapSliceIndexRawViewDisqualifies,
        }

        let mut interns = Interns::new();
        let std_crate = 7100u64;
        let alloc_crate = 7101u64;
        let core_crate = 7102u64;

        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let u8_ty = TypeId(3);
        let bool_ty = TypeId(4);
        let rs_ty = TypeId(40);
        let hm_ty = TypeId(5);
        let raw_hm = TypeId(6);
        let ref_hm = TypeId(7);
        let uc_hm = TypeId(8);
        let raw_uc_hm = TypeId(9);
        let nn_hm = TypeId(10);
        let mutex_hm = TypeId(11);
        let ref_mutex_hm = TypeId(12);
        let refcell_hm = TypeId(13);
        let ref_refcell_hm = TypeId(14);
        let refcell_ref_hm = TypeId(15);
        let user_ref_hm = TypeId(16);
        let rc_inner_ty = TypeId(17);
        let raw_rc_inner = TypeId(18);
        let raw_u8 = TypeId(19);
        let nn_u8 = TypeId(20);
        let raw_unit = TypeId(21);
        let slice_rc_inner = TypeId(22);
        let ref_slice_rc_inner = TypeId(23);
        let slice_hm = TypeId(24);
        let ref_slice_hm = TypeId(25);
        let mu_rc_inner = TypeId(26);
        let raw_mu_rc_inner = TypeId(27);
        let opt_hm = TypeId(28);
        let raw_opt_hm = TypeId(29);
        let dyn_trait = TypeId(30);
        let arc_inner_dyn = TypeId(31);
        let nn_rc_inner = TypeId(32);
        let nn_arc_inner_dyn = TypeId(33);
        let arc_concrete = TypeId(34);
        let arc_dyn = TypeId(35);
        let global_ty = TypeId(36);
        let ref_global = TypeId(37);
        let layout_ty = TypeId(38);

        let trait_def = DefinitionId {
            crate_id: 1,
            local_hash: 999,
        };
        let s_rs = interns.intern_str("RandomState");
        let s_hm = interns.intern_str("HashMap");
        let s_uc = interns.intern_str("UnsafeCell");
        let s_nn = interns.intern_str("NonNull");
        let s_mutex = interns.intern_str("Mutex");
        let s_refcell = interns.intern_str("RefCell");
        let s_ref = interns.intern_str("Ref");
        let s_user_ref = interns.intern_str("UserRef");
        let s_rc_inner = interns.intern_str("RcInner");
        let s_mu = interns.intern_str("MaybeUninit");
        let s_arc = interns.intern_str("Arc");
        let s_global = interns.intern_str("Global");
        let s_layout = interns.intern_str("Layout");
        let f_value = interns.intern_str("value");
        let f_data = interns.intern_str("data");
        let f_flag = interns.intern_str("flag");
        let f_ptr = interns.intern_str("ptr");
        let f_borrow = interns.intern_str("borrow");
        let f_uninit = interns.intern_str("uninit");
        let v_none = interns.intern_str("None");
        let v_some = interns.intern_str("Some");

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        let mut u8_desc = mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        );
        u8_desc.js.byte_element = true;
        interns.types.insert(u8_desc);
        interns.types.insert(mk_desc(4, TypeKind::Bool, 1, false));

        interns.types.insert(mk_desc(
            40,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 99,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: s_rs,
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            16,
            false,
        ));

        // TypeId(5): std::collections::HashMap<u32, u32, RandomState>
        interns.types.insert(mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 100,
                },
                args: vec![u32_ty, u32_ty, rs_ty],
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: u32_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta {
                    allocator: AllocatorIdentity::Global,
                    boundary_kind: BoundaryKind::StdHashMap,
                    ..AdtMeta::default()
                },
            },
            24,
            true,
        ));
        interns.types.insert(mk_desc(
            6,
            TypeKind::RawPointer {
                mutable: true,
                pointee: hm_ty,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            7,
            TypeKind::Reference {
                mutable: false,
                pointee: hm_ty,
            },
            4,
            false,
        ));

        // TypeId(8): UnsafeCell<HashMap> (transparent -> hm_ty)
        let mut uc_desc = mk_desc(
            8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 101,
                },
                args: vec![hm_ty],
                kind: AdtKind::Struct {
                    name: s_uc,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: hm_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta {
                    abi: NominalAbi::Transparent,
                    ..AdtMeta::default()
                },
            },
            24,
            true,
        );
        uc_desc.js.transparent = Some(TransparentField {
            field: 0,
            ty: hm_ty,
        });
        uc_desc.js.peeled = hm_ty;
        interns.types.insert(uc_desc);
        interns.types.insert(mk_desc(
            9,
            TypeKind::RawPointer {
                mutable: false,
                pointee: uc_hm,
            },
            4,
            false,
        ));

        // TypeId(10): NonNull<HashMap> (transparent -> raw_hm)
        let mut nn_hm_desc = mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 102,
                },
                args: vec![hm_ty],
                kind: AdtKind::Struct {
                    name: s_nn,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: raw_hm,
                        offset: 0,
                    }],
                },
                meta: AdtMeta {
                    abi: NominalAbi::Transparent,
                    ..AdtMeta::default()
                },
            },
            4,
            false,
        );
        nn_hm_desc.js.transparent = Some(TransparentField {
            field: 0,
            ty: raw_hm,
        });
        nn_hm_desc.js.peeled = raw_hm;
        interns.types.insert(nn_hm_desc);

        // TypeId(11): Mutex<HashMap> { flag: u32, data: UnsafeCell<HashMap> }
        interns.types.insert(mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 103,
                },
                args: vec![hm_ty],
                kind: AdtKind::Struct {
                    name: s_mutex,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_flag),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_data),
                            ty: uc_hm,
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta {
                    candidate: RepresentationCandidate::Mutex,
                    ..AdtMeta::default()
                },
            },
            28,
            true,
        ));
        interns.types.insert(mk_desc(
            12,
            TypeKind::Reference {
                mutable: false,
                pointee: mutex_hm,
            },
            4,
            false,
        ));

        // TypeId(13): RefCell<HashMap> { borrow: u32, value: UnsafeCell<HashMap> }
        interns.types.insert(mk_desc(
            13,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 104,
                },
                args: vec![hm_ty],
                kind: AdtKind::Struct {
                    name: s_refcell,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_borrow),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_value),
                            ty: uc_hm,
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta {
                    candidate: RepresentationCandidate::RefCell,
                    ..AdtMeta::default()
                },
            },
            28,
            true,
        ));
        interns.types.insert(mk_desc(
            14,
            TypeKind::Reference {
                mutable: false,
                pointee: refcell_hm,
            },
            4,
            false,
        ));

        // TypeId(15): core::cell::Ref<HashMap> (RepresentationCandidate::RefCellRef)
        interns.types.insert(mk_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 105,
                },
                args: vec![hm_ty],
                kind: AdtKind::Struct {
                    name: s_ref,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_value),
                            ty: nn_hm,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_borrow),
                            ty: u32_ty,
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta {
                    candidate: RepresentationCandidate::RefCellRef,
                    ..AdtMeta::default()
                },
            },
            8,
            true,
        ));

        // TypeId(16): UserRef<HashMap> (RepresentationCandidate::None — adversarial)
        interns.types.insert(mk_desc(
            16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 106,
                },
                args: vec![hm_ty],
                kind: AdtKind::Struct {
                    name: s_user_ref,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_value),
                            ty: nn_hm,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_borrow),
                            ty: u32_ty,
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            8,
            true,
        ));

        // TypeId(17): RcInner<HashMap> { flag: u32, value: HashMap }
        let rc_inner_def = DefinitionId {
            crate_id: alloc_crate,
            local_hash: 107,
        };
        interns.types.insert(mk_desc(
            17,
            TypeKind::Adt {
                def: rc_inner_def,
                args: vec![hm_ty],
                kind: AdtKind::Struct {
                    name: s_rc_inner,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_flag),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_value),
                            ty: hm_ty,
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            28,
            true,
        ));
        interns.types.insert(mk_desc(
            18,
            TypeKind::RawPointer {
                mutable: true,
                pointee: rc_inner_ty,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            19,
            TypeKind::RawPointer {
                mutable: true,
                pointee: u8_ty,
            },
            4,
            false,
        ));
        // TypeId(20): NonNull<u8> (transparent -> raw_u8)
        let mut nn_u8_desc = mk_desc(
            20,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 102,
                },
                args: vec![u8_ty],
                kind: AdtKind::Struct {
                    name: s_nn,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: raw_u8,
                        offset: 0,
                    }],
                },
                meta: AdtMeta {
                    abi: NominalAbi::Transparent,
                    ..AdtMeta::default()
                },
            },
            4,
            false,
        );
        nn_u8_desc.js.transparent = Some(TransparentField {
            field: 0,
            ty: raw_u8,
        });
        nn_u8_desc.js.peeled = raw_u8;
        interns.types.insert(nn_u8_desc);
        interns.types.insert(mk_desc(
            21,
            TypeKind::RawPointer {
                mutable: false,
                pointee: unit,
            },
            4,
            false,
        ));
        interns
            .types
            .insert(mk_desc(22, TypeKind::Slice(rc_inner_ty), 0, true));
        interns.types.insert(mk_desc(
            23,
            TypeKind::Reference {
                mutable: true,
                pointee: slice_rc_inner,
            },
            8,
            false,
        ));
        interns
            .types
            .insert(mk_desc(24, TypeKind::Slice(hm_ty), 0, true));
        interns.types.insert(mk_desc(
            25,
            TypeKind::Reference {
                mutable: true,
                pointee: slice_hm,
            },
            8,
            false,
        ));

        // TypeId(26): MaybeUninit<RcInner<HashMap>> (transparent union -> rc_inner_ty)
        let mut mu_desc = mk_desc(
            26,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 108,
                },
                args: vec![rc_inner_ty],
                kind: AdtKind::Union {
                    name: s_mu,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_uninit),
                            ty: unit,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_value),
                            ty: rc_inner_ty,
                            offset: 0,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            28,
            true,
        );
        mu_desc.js.crosses_transparent_union = true;
        mu_desc.js.transparent = Some(TransparentField {
            field: 1,
            ty: rc_inner_ty,
        });
        mu_desc.js.peeled = rc_inner_ty;
        interns.types.insert(mu_desc);
        interns.types.insert(mk_desc(
            27,
            TypeKind::RawPointer {
                mutable: true,
                pointee: mu_rc_inner,
            },
            4,
            false,
        ));

        // TypeId(28): Option<HashMap> (2-variant enum whose Some payload is a direct HashMap)
        interns.types.insert(mk_desc(
            28,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 109,
                },
                args: vec![hm_ty],
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: v_none,
                            logical_discr: 0,
                            fields: vec![],
                        },
                        VariantDescriptor {
                            name: v_some,
                            logical_discr: 1,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: hm_ty,
                                offset: 0,
                            }],
                        },
                    ],
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            24,
            true,
        ));
        interns.types.insert(mk_desc(
            29,
            TypeKind::RawPointer {
                mutable: true,
                pointee: opt_hm,
            },
            4,
            false,
        ));

        // TypeId(30..35): `dyn Trait`, `ArcInner<dyn Trait>`, `Arc<HashMap>` -> `Arc<dyn Trait>`
        interns.types.insert(mk_desc(
            30,
            TypeKind::Dynamic {
                principal: Some(trait_def),
                auto: vec![],
            },
            0,
            true,
        ));
        interns.types.insert(mk_desc(
            31,
            TypeKind::Adt {
                def: rc_inner_def,
                args: vec![dyn_trait],
                kind: AdtKind::Struct {
                    name: s_rc_inner,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_flag),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_value),
                            ty: dyn_trait,
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            0,
            true,
        ));
        let raw_arc_inner_dyn = TypeId(39);
        interns.types.insert(mk_desc(
            39,
            TypeKind::RawPointer {
                mutable: true,
                pointee: arc_inner_dyn,
            },
            8,
            false,
        ));
        let mut nn_rc_desc = mk_desc(
            32,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 102,
                },
                args: vec![rc_inner_ty],
                kind: AdtKind::Struct {
                    name: s_nn,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: raw_rc_inner,
                        offset: 0,
                    }],
                },
                meta: AdtMeta {
                    abi: NominalAbi::Transparent,
                    ..AdtMeta::default()
                },
            },
            4,
            false,
        );
        nn_rc_desc.js.transparent = Some(TransparentField {
            field: 0,
            ty: raw_rc_inner,
        });
        nn_rc_desc.js.peeled = raw_rc_inner;
        interns.types.insert(nn_rc_desc);

        let mut nn_arc_dyn_desc = mk_desc(
            33,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 102,
                },
                args: vec![arc_inner_dyn],
                kind: AdtKind::Struct {
                    name: s_nn,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: raw_arc_inner_dyn,
                        offset: 0,
                    }],
                },
                meta: AdtMeta {
                    abi: NominalAbi::Transparent,
                    ..AdtMeta::default()
                },
            },
            8,
            false,
        );
        nn_arc_dyn_desc.js.transparent = Some(TransparentField {
            field: 0,
            ty: raw_arc_inner_dyn,
        });
        nn_arc_dyn_desc.js.peeled = raw_arc_inner_dyn;
        interns.types.insert(nn_arc_dyn_desc);

        let arc_def = DefinitionId {
            crate_id: alloc_crate,
            local_hash: 110,
        };
        interns.types.insert(mk_desc(
            34,
            TypeKind::Adt {
                def: arc_def,
                args: vec![hm_ty],
                kind: AdtKind::Struct {
                    name: s_arc,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f_ptr),
                        ty: nn_rc_inner,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            4,
            true,
        ));
        interns.types.insert(mk_desc(
            35,
            TypeKind::Adt {
                def: arc_def,
                args: vec![dyn_trait],
                kind: AdtKind::Struct {
                    name: s_arc,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f_ptr),
                        ty: nn_arc_inner_dyn,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            8,
            true,
        ));

        interns.types.insert(mk_desc(
            36,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 111,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: s_global,
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            0,
            false,
        ));
        interns.types.insert(mk_desc(
            37,
            TypeKind::Reference {
                mutable: false,
                pointee: global_ty,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            38,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 112,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: s_layout,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: u32_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            4,
            false,
        ));

        let intr_size_of_val = interns.intern_str("size_of_val");
        let intr_copy = interns.intern_str("copy");
        let intr_copy_nonoverlapping = interns.intern_str("copy_nonoverlapping");
        let p_hm_new = "std::collections::hash::map::HashMap::new";
        let p_probe = "app::probe";
        let p_dealloc_managed =
            "<alloc::alloc::Global as alloc::alloc::ManagedDealloc>::deallocate_managed";
        let p_evil_dealloc = "app::evil_dealloc";
        let p_drop_rc_inner = "core::ptr::drop_in_place<RcInner>";
        let id_hm_new = interns.intern_str(p_hm_new);
        let id_probe = interns.intern_str(p_probe);
        let id_dealloc_managed = interns.intern_str(p_dealloc_managed);
        let id_evil_dealloc = interns.intern_str(p_evil_dealloc);
        let id_drop_rc_inner = interns.intern_str(p_drop_rc_inner);
        let id_vtable = interns.intern_str("vtable::hm_trait");

        let r_hm_new = mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 601,
                },
                instantiation: 601,
            },
            link_name: interns.intern_str("hm_new"),
        };
        let r_probe = mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 602,
                },
                instantiation: 602,
            },
            link_name: interns.intern_str("probe"),
        };
        let r_dealloc_managed = mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 603,
                },
                instantiation: 603,
            },
            link_name: interns.intern_str("dealloc_managed"),
        };
        let r_evil_dealloc = mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 604,
                },
                instantiation: 604,
            },
            link_name: interns.intern_str("evil_dealloc"),
        };
        let r_drop_rc_inner = mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 605,
                },
                instantiation: 605,
            },
            link_name: interns.intern_str("drop_rc_inner"),
        };

        let run = |case: Case| -> ReprOutcome {
            let entry_sig = mk_sig(vec![], unit);
            let mut eb = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                entry_sig.clone(),
            );
            let _hm = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: r_hm_new.item,
                        link_name: r_hm_new.link_name,
                    },
                    args: vec![],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                hm_ty,
                O,
            );
            eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let fn_entry = eb.finish();

            let drop_sig = mk_sig(vec![raw_rc_inner], unit);
            let mut db = FuncBuilder::new(r_drop_rc_inner.item, drop_sig.clone());
            let _dp = db.param(raw_rc_inner, O);
            db.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let fn_drop_rc_inner = db.finish();

            let dealloc_sig = mk_sig(vec![ref_global, nn_u8, layout_ty], unit);
            let mut dmb = FuncBuilder::new(r_dealloc_managed.item, dealloc_sig.clone());
            let _a0 = dmb.param(ref_global, O);
            let _a1 = dmb.param(nn_u8, O);
            let _a2 = dmb.param(layout_ty, O);
            dmb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let fn_dealloc_managed = dmb.finish();

            let mut evb = FuncBuilder::new(r_evil_dealloc.item, dealloc_sig.clone());
            let _e0 = evb.param(ref_global, O);
            let _e1 = evb.param(nn_u8, O);
            let _e2 = evb.param(layout_ty, O);
            evb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let fn_evil_dealloc = evb.finish();

            let mut probe_refs = vec!["dealloc_managed", "drop_rc_inner"];
            let (probe_sig, probe_fn) = match case {
                Case::ValidAll | Case::UnauditedVtableArcCoercion => {
                    let sig = mk_sig(
                        vec![
                            arc_concrete,
                            raw_rc_inner,
                            ref_global,
                            layout_ty,
                            ref_mutex_hm,
                            ref_refcell_hm,
                            ref_slice_rc_inner,
                            u32_ty,
                        ],
                        ref_hm,
                    );
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let p_arc = pb.param(arc_concrete, O);
                    let p_rc = pb.param(raw_rc_inner, O);
                    let p_glob = pb.param(ref_global, O);
                    let p_lay = pb.param(layout_ty, O);
                    let p_mtx = pb.param(ref_mutex_hm, O);
                    let p_rcell = pb.param(ref_refcell_hm, O);
                    let p_slice = pb.param(ref_slice_rc_inner, O);
                    let p_idx = pb.param(u32_ty, O);

                    // 1. CoerceUnsized `Arc<HashMap> -> Arc<dyn Trait>`
                    let _arc_d = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: p_arc,
                            from: arc_concrete,
                            to: arc_dyn,
                        },
                        arc_dyn,
                        O,
                    );
                    // 2. Weak::upgrade ZST sentinel check (`*mut RcInner -> *const () -> u32 == u32::MAX`)
                    let zst_p = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: p_rc,
                            from: raw_rc_inner,
                            to: raw_unit,
                        },
                        raw_unit,
                        O,
                    );
                    let zst_addr = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: zst_p,
                            from: raw_unit,
                            to: u32_ty,
                        },
                        u32_ty,
                        O,
                    );
                    let c_max = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(u32::MAX),
                            bytes: 4,
                        }),
                        u32_ty,
                        O,
                    );
                    let _is_dangling = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: zst_addr,
                            r: c_max,
                            ty: u32_ty,
                        },
                        bool_ty,
                        O,
                    );
                    // 3. Weak::drop `size_of_val` + `*mut RcInner -> *mut u8 -> NonNull<u8>` into `deallocate_managed`
                    let _sz = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Intrinsic {
                            name: intr_size_of_val,
                            types: vec![rc_inner_ty],
                            args: vec![p_rc],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                        u32_ty,
                        O,
                    );
                    let rc_u8 = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: p_rc,
                            from: raw_rc_inner,
                            to: raw_u8,
                        },
                        raw_u8,
                        O,
                    );
                    let rc_nn = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: rc_u8,
                            from: raw_u8,
                            to: nn_u8,
                        },
                        nn_u8,
                        O,
                    );
                    pb.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: r_dealloc_managed.item,
                                link_name: r_dealloc_managed.link_name,
                            },
                            args: vec![p_glob, rc_nn, p_lay],
                            semantic: CallSemantic::Ordinary,
                            track_caller: CallerLocation::None,
                        },
                        O,
                    );
                    // 4. MutexGuard::deref on direct `Mutex<HashMap>` -> `&HashMap`
                    let mtx_raw = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(p_mtx),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 1,
                                    ty: uc_hm,
                                },
                            ],
                            mutable: false,
                        },
                        raw_uc_hm,
                        O,
                    );
                    let mtx_cast = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: mtx_raw,
                            from: raw_uc_hm,
                            to: raw_hm,
                        },
                        raw_hm,
                        O,
                    );
                    let hm_ref = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::BorrowView {
                            root: Root::Value(mtx_cast),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                        ref_hm,
                        O,
                    );
                    // 5. RefCell::borrow on direct `RefCell<HashMap>` -> `Ref<'_, HashMap>`
                    let rc_raw = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(p_rcell),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 1,
                                    ty: uc_hm,
                                },
                            ],
                            mutable: false,
                        },
                        raw_uc_hm,
                        O,
                    );
                    let rc_nn_hm = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: rc_raw,
                            from: raw_uc_hm,
                            to: nn_hm,
                        },
                        nn_hm,
                        O,
                    );
                    let _guard = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Aggregate {
                            ty: refcell_ref_hm,
                            variant: 0,
                            active_field: None,
                            fields: vec![rc_nn_hm, p_idx],
                        },
                        refcell_ref_hm,
                        O,
                    );
                    // 6. Drain::drop + IntoIter::drop slice-index `RawView`s
                    let elem_ptr = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(p_slice),
                            path: vec![Proj::Deref, Proj::Index(p_idx)],
                            mutable: true,
                        },
                        raw_rc_inner,
                        O,
                    );
                    pb.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Drop {
                            root: Root::Value(elem_ptr),
                            path: vec![Proj::Deref],
                            glue: DropGlue::Direct(r_drop_rc_inner),
                        },
                        O,
                    );
                    let _dead_elem_ptr = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(p_slice),
                            path: vec![Proj::Deref, Proj::Index(p_idx)],
                            mutable: true,
                        },
                        raw_rc_inner,
                        O,
                    );
                    // 7. `copy` + `slice::swap_unchecked` `MaybeUninit<RcInner>` -> `copy_nonoverlapping`
                    let c_one = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                        u32_ty,
                        O,
                    );
                    pb.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Intrinsic {
                            name: intr_copy,
                            types: vec![rc_inner_ty],
                            args: vec![p_rc, p_rc, c_one],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                        O,
                    );
                    let tmp_cell = pb.cell(mu_rc_inner, true, O);
                    let tmp_raw = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Cell(tmp_cell),
                            path: vec![],
                            mutable: true,
                        },
                        raw_mu_rc_inner,
                        O,
                    );
                    let tmp_cast = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: tmp_raw,
                            from: raw_mu_rc_inner,
                            to: raw_rc_inner,
                        },
                        raw_rc_inner,
                        O,
                    );
                    pb.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Intrinsic {
                            name: intr_copy_nonoverlapping,
                            types: vec![rc_inner_ty],
                            args: vec![p_rc, tmp_cast, c_one],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(hm_ref)));
                    (sig, pb.finish())
                }
                Case::ZstSentinelCompareAgainstOne => {
                    let sig = mk_sig(vec![raw_rc_inner], bool_ty);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let p_rc = pb.param(raw_rc_inner, O);
                    let zst_p = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: p_rc,
                            from: raw_rc_inner,
                            to: raw_unit,
                        },
                        raw_unit,
                        O,
                    );
                    let zst_addr = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: zst_p,
                            from: raw_unit,
                            to: u32_ty,
                        },
                        u32_ty,
                        O,
                    );
                    let c_one = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                        u32_ty,
                        O,
                    );
                    let cmp = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: zst_addr,
                            r: c_one,
                            ty: u32_ty,
                        },
                        bool_ty,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cmp)));
                    (sig, pb.finish())
                }
                Case::DeallocCastToUserFunc => {
                    probe_refs.push("evil_dealloc");
                    let sig = mk_sig(vec![raw_rc_inner, ref_global, layout_ty], unit);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let p_rc = pb.param(raw_rc_inner, O);
                    let p_glob = pb.param(ref_global, O);
                    let p_lay = pb.param(layout_ty, O);
                    let rc_u8 = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: p_rc,
                            from: raw_rc_inner,
                            to: raw_u8,
                        },
                        raw_u8,
                        O,
                    );
                    let rc_nn = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: rc_u8,
                            from: raw_u8,
                            to: nn_u8,
                        },
                        nn_u8,
                        O,
                    );
                    pb.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: r_evil_dealloc.item,
                                link_name: r_evil_dealloc.link_name,
                            },
                            args: vec![p_glob, rc_nn, p_lay],
                            semantic: CallSemantic::Ordinary,
                            track_caller: CallerLocation::None,
                        },
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                    (sig, pb.finish())
                }
                Case::MutexRawPtrEscapes => {
                    let sig = mk_sig(vec![ref_mutex_hm], raw_hm);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let p_mtx = pb.param(ref_mutex_hm, O);
                    let mtx_raw = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(p_mtx),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 1,
                                    ty: uc_hm,
                                },
                            ],
                            mutable: false,
                        },
                        raw_uc_hm,
                        O,
                    );
                    let mtx_cast = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: mtx_raw,
                            from: raw_uc_hm,
                            to: raw_hm,
                        },
                        raw_hm,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(mtx_cast)));
                    (sig, pb.finish())
                }
                Case::RefCellAggregateToUserStruct => {
                    let sig = mk_sig(vec![ref_refcell_hm, u32_ty], user_ref_hm);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let p_rcell = pb.param(ref_refcell_hm, O);
                    let p_idx = pb.param(u32_ty, O);
                    let rc_raw = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(p_rcell),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 1,
                                    ty: uc_hm,
                                },
                            ],
                            mutable: false,
                        },
                        raw_uc_hm,
                        O,
                    );
                    let rc_nn_hm = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: rc_raw,
                            from: raw_uc_hm,
                            to: nn_hm,
                        },
                        nn_hm,
                        O,
                    );
                    let guard = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Aggregate {
                            ty: user_ref_hm,
                            variant: 0,
                            active_field: None,
                            fields: vec![rc_nn_hm, p_idx],
                        },
                        user_ref_hm,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(guard)));
                    (sig, pb.finish())
                }
                Case::DirectMapCopyDisqualifies => {
                    let sig = mk_sig(vec![raw_hm, raw_hm, u32_ty], unit);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let p0 = pb.param(raw_hm, O);
                    let p1 = pb.param(raw_hm, O);
                    let n = pb.param(u32_ty, O);
                    pb.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Intrinsic {
                            name: intr_copy,
                            types: vec![hm_ty],
                            args: vec![p0, p1, n],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                    (sig, pb.finish())
                }
                Case::OptionDirectMapCopyDisqualifies => {
                    let sig = mk_sig(vec![raw_opt_hm, raw_opt_hm, u32_ty], unit);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let p0 = pb.param(raw_opt_hm, O);
                    let p1 = pb.param(raw_opt_hm, O);
                    let n = pb.param(u32_ty, O);
                    pb.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Intrinsic {
                            name: intr_copy,
                            types: vec![opt_hm],
                            args: vec![p0, p1, n],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                    (sig, pb.finish())
                }
                Case::DeadDirectMapSliceIndexRawViewDisqualifies => {
                    let sig = mk_sig(vec![ref_slice_hm, u32_ty], unit);
                    let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                    let p_slice = pb.param(ref_slice_hm, O);
                    let p_idx = pb.param(u32_ty, O);
                    let _dead = pb.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Value(p_slice),
                            path: vec![Proj::Deref, Proj::Index(p_idx)],
                            mutable: true,
                        },
                        raw_hm,
                        O,
                    );
                    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                    (sig, pb.finish())
                }
            };

            let mut table = BTreeMap::new();
            let mut live = BTreeSet::new();
            let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
            let mut entry_refs = vec!["hm_new", "probe"];
            if !matches!(case, Case::UnauditedVtableArcCoercion) {
                entry_refs.push("vtable_hm_trait");
            }
            for item in [
                mk_item(
                    "entry",
                    1,
                    &interns,
                    BodySemantic::Ordinary,
                    entry_sig,
                    entry_refs,
                    true,
                ),
                mk_item_with_path(
                    "hm_new",
                    std_crate,
                    601,
                    p_hm_new,
                    id_hm_new,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![], hm_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "probe",
                    1,
                    602,
                    p_probe,
                    id_probe,
                    &interns,
                    BodySemantic::Ordinary,
                    probe_sig,
                    probe_refs,
                    false,
                ),
                mk_item_with_path(
                    "dealloc_managed",
                    alloc_crate,
                    603,
                    p_dealloc_managed,
                    id_dealloc_managed,
                    &interns,
                    BodySemantic::Ordinary,
                    dealloc_sig.clone(),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "evil_dealloc",
                    1,
                    604,
                    p_evil_dealloc,
                    id_evil_dealloc,
                    &interns,
                    BodySemantic::Ordinary,
                    dealloc_sig,
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "drop_rc_inner",
                    core_crate,
                    605,
                    p_drop_rc_inner,
                    id_drop_rc_inner,
                    &interns,
                    BodySemantic::Ordinary,
                    drop_sig,
                    vec![],
                    false,
                ),
            ] {
                live.insert(item.name.clone());
                table.insert(item.name.clone(), item);
            }
            if !matches!(case, Case::UnauditedVtableArcCoercion) {
                let vt_id = ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 606,
                    },
                    instantiation: 606,
                };
                let mut vt_item = mk_item(
                    "vtable_hm_trait",
                    606,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![], unit),
                    vec![],
                    false,
                );
                vt_item.kind = crate::item::ItemKind::Vtable;
                vt_item.jir = crate::item::LinkJir::from_decoded(
                    crate::jir::summary::ItemSummary::synthetic_available(
                        JsName::from("vtable_hm_trait"),
                        Some(vt_id),
                    ),
                    Body::Vtable(VtableBody {
                        item: vt_id,
                        concrete: hm_ty,
                        trait_ref: Some(trait_def),
                        drop_in_place: None,
                        size: 24,
                        align: NonZeroU64::new(8).expect("non-zero"),
                        methods: vec![],
                    }),
                    crate::jir::origin::OriginTable::empty(id_vtable),
                    std::sync::Arc::new(interns.clone()),
                );
                live.insert(vt_item.name.clone());
                table.insert(vt_item.name.clone(), vt_item);
            }
            funcs.insert(JsName::new("entry".to_owned()), Ok(fn_entry));
            funcs.insert(JsName::new("probe".to_owned()), Ok(probe_fn));
            funcs.insert(
                JsName::new("drop_rc_inner".to_owned()),
                Ok(fn_drop_rc_inner),
            );
            funcs.insert(
                JsName::new("dealloc_managed".to_owned()),
                Ok(fn_dealloc_managed),
            );
            funcs.insert(JsName::new("evil_dealloc".to_owned()), Ok(fn_evil_dealloc));

            let drop_glue = DropGlueIndex::default();
            let opts = Opts::default();
            let heap = HeapPlan::default();
            let cx = ReprCx {
                opts: &opts,
                heap: &heap,
                drop_glue: &drop_glue,
            };
            plan_and_commit(&table, &funcs, &live, &cx)
        };

        let ok = run(Case::ValidAll);
        assert!(
            ok.committed_native_types.contains(&hm_ty),
            "valid stdlib CoerceUnsized, Weak sentinel/dealloc, Mutex/RefCell guards, Drain/IntoIter slice RawView, and container copy must allow HashMap to commit: {:?}",
            ok.block.decisions
        );

        for bad in [
            Case::UnauditedVtableArcCoercion,
            Case::ZstSentinelCompareAgainstOne,
            Case::DeallocCastToUserFunc,
            Case::MutexRawPtrEscapes,
            Case::RefCellAggregateToUserStruct,
            Case::DirectMapCopyDisqualifies,
            Case::OptionDirectMapCopyDisqualifies,
            Case::DeadDirectMapSliceIndexRawViewDisqualifies,
        ] {
            let out = run(bad);
            assert!(
                !out.committed_native_types.contains(&hm_ty),
                "adversarial case {bad:?} MUST disqualify HashMap"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds synthetic HashMap and HostHashMap fixtures to test assert_inhabited and HostHashMap iterators"
    )]
    fn assert_inhabited_allows_native_map_and_host_hashmap_keys_values_tier_and_boxing() {
        use crate::jir::types::{AdtMeta, IntWidth};
        use mires_jir_ssa::repr::NativeMapKind;

        let mut interns = Interns::new();
        let std_crate: u64 = 10;
        let mires_crate: u64 = 11;
        let s_rs = interns.intern_str("RandomState");
        let s_hm = interns.intern_str("HashMap");
        let s_host_hm = interns.intern_str("HostHashMap");
        let s_keys = interns.intern_str("Keys");
        let s_values_mut = interns.intern_str("ValuesMut");
        let s_assert_inhabited = interns.intern_str("assert_inhabited");
        let s_unknown_intr = interns.intern_str("unknown_stateful_intrinsic");
        let s_new = interns.intern_str("hm_new");
        let s_keys_fn = interns.intern_str("host_keys");
        let s_vmut_fn = interns.intern_str("host_values_mut");
        let p_new = interns.intern_str("std::collections::hash::map::HashMap::new");
        let p_host_new = interns.intern_str("mires::collections::map::HostHashMap::new");
        let p_host_keys = interns.intern_str("mires::collections::map::HostHashMap::keys");
        let p_host_vmut = interns.intern_str("mires::collections::map::HostHashMap::values_mut");

        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let rs_ty = TypeId(3);
        let hm_ty = TypeId(4);
        let host_hm_ty = TypeId(5);
        let ref_host_hm = TypeId(6);
        let mut_host_hm = TypeId(7);
        let host_keys_ty = TypeId(8);
        let host_vmut_ty = TypeId(9);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 3,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_rs,
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            16,
            false,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 4,
                },
                args: vec![u32_ty, u32_ty, rs_ty],
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: Vec::new(),
                },
                meta: AdtMeta {
                    allocator: AllocatorIdentity::Global,
                    boundary_kind: BoundaryKind::StdHashMap,
                    ..AdtMeta::default()
                },
            },
            24,
            true,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 5,
                },
                args: vec![u32_ty, u32_ty],
                kind: AdtKind::Struct {
                    name: s_host_hm,
                    fields: Vec::new(),
                },
                meta: AdtMeta {
                    boundary_kind: BoundaryKind::HostHashMap,
                    ..AdtMeta::default()
                },
            },
            4,
            true,
        ));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Reference {
                mutable: false,
                pointee: host_hm_ty,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            7,
            TypeKind::Reference {
                mutable: true,
                pointee: host_hm_ty,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 8,
                },
                args: vec![u32_ty, u32_ty],
                kind: AdtKind::Struct {
                    name: s_keys,
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            16,
            true,
        ));
        interns.types.insert(mk_desc(
            9,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 9,
                },
                args: vec![u32_ty, u32_ty],
                kind: AdtKind::Struct {
                    name: s_values_mut,
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            16,
            true,
        ));

        // Part 1: `assert_inhabited` (0-arg no-op intrinsic) must NOT disqualify HashMap, whereas
        // an unknown intrinsic taking HashMap MUST disqualify it.
        let run_intrinsic = |use_unknown: bool| {
            let id_entry = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 701,
                },
                instantiation: 701,
            };
            let id_new = ItemId {
                definition: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 702,
                },
                instantiation: 702,
            };
            let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![], unit));
            let m = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id_new,
                        link_name: s_new,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                hm_ty,
                OriginId(0),
            );
            if use_unknown {
                let _ = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: s_unknown_intr,
                        types: vec![hm_ty],
                        args: vec![m],
                        track_caller: CallerLocation::None,
                        fallback: None,
                    },
                    unit,
                    OriginId(0),
                );
            } else {
                let _ = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: s_assert_inhabited,
                        types: vec![hm_ty],
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        fallback: None,
                    },
                    unit,
                    OriginId(0),
                );
                let _ = m;
            }
            let u = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: unit,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                unit,
                OriginId(0),
            );
            eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(u)));

            let mut table = BTreeMap::new();
            let mut live = BTreeSet::new();
            let item_entry = mk_item(
                "entry",
                701,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit),
                vec!["hm_new"],
                true,
            );
            let item_new = mk_item_with_path(
                "hm_new",
                std_crate,
                702,
                "std::collections::hash::map::HashMap::new",
                p_new,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], hm_ty),
                vec![],
                false,
            );
            for it in [item_entry, item_new] {
                live.insert(it.name.clone());
                table.insert(it.name.clone(), it);
            }
            let mut funcs = BTreeMap::new();
            funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
            let drop_glue = DropGlueIndex::default();
            let opts = Opts::default();
            let heap = HeapPlan::default();
            let cx = ReprCx {
                opts: &opts,
                heap: &heap,
                drop_glue: &drop_glue,
            };
            plan_and_commit(&table, &funcs, &live, &cx)
        };

        assert!(
            run_intrinsic(false).committed_native_types.contains(&hm_ty),
            "assert_inhabited zero-arg intrinsic must NOT disqualify native HashMap"
        );
        assert!(
            !run_intrinsic(true).committed_native_types.contains(&hm_ty),
            "unknown intrinsic consuming HashMap MUST disqualify native HashMap"
        );

        // Part 2: `HostHashMap::keys()` commits as Tier-2 JS `Map` (preserving insertion order)
        // with `unboxed_values == true`, while adding `values_mut()` disables `unboxed_values`.
        let run_host_map = |with_values_mut: bool| {
            let id_entry = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 710,
                },
                instantiation: 710,
            };
            let id_hnew = ItemId {
                definition: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 711,
                },
                instantiation: 711,
            };
            let id_hkeys = ItemId {
                definition: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 712,
                },
                instantiation: 712,
            };
            let id_hvmut = ItemId {
                definition: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 713,
                },
                instantiation: 713,
            };

            let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![], unit));
            let cell = eb.cell(host_hm_ty, false, OriginId(0));
            eb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), OriginId(0));
            let m = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id_hnew,
                        link_name: s_new,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                host_hm_ty,
                OriginId(0),
            );
            eb.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell, v: m },
                OriginId(0),
            );
            let mref = eb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_host_hm,
                OriginId(0),
            );
            let _k = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id_hkeys,
                        link_name: s_keys_fn,
                    },
                    args: vec![mref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                host_keys_ty,
                OriginId(0),
            );
            if with_values_mut {
                let mmut = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: Vec::new(),
                        mutable: true,
                    },
                    mut_host_hm,
                    OriginId(0),
                );
                let _vm = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_hvmut,
                            link_name: s_vmut_fn,
                        },
                        args: vec![mmut],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    host_vmut_ty,
                    OriginId(0),
                );
            }
            let u = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: unit,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                unit,
                OriginId(0),
            );
            eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(u)));

            let mut refs = vec!["hm_new", "host_keys"];
            if with_values_mut {
                refs.push("host_values_mut");
            }
            let mut items = vec![
                mk_item(
                    "entry",
                    710,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![], unit),
                    refs,
                    true,
                ),
                mk_item_with_path(
                    "hm_new",
                    mires_crate,
                    711,
                    "mires::collections::map::HostHashMap::new",
                    p_host_new,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![], host_hm_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "host_keys",
                    mires_crate,
                    712,
                    "mires::collections::map::HostHashMap::keys",
                    p_host_keys,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![ref_host_hm], host_keys_ty),
                    vec![],
                    false,
                ),
            ];
            if with_values_mut {
                items.push(mk_item_with_path(
                    "host_values_mut",
                    mires_crate,
                    713,
                    "mires::collections::map::HostHashMap::values_mut",
                    p_host_vmut,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![mut_host_hm], host_vmut_ty),
                    vec![],
                    false,
                ));
            }
            let mut table = BTreeMap::new();
            let mut live = BTreeSet::new();
            for it in items {
                live.insert(it.name.clone());
                table.insert(it.name.clone(), it);
            }
            let mut funcs = BTreeMap::new();
            funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
            let drop_glue = DropGlueIndex::default();
            let opts = Opts::default();
            let heap = HeapPlan::default();
            let cx = ReprCx {
                opts: &opts,
                heap: &heap,
                drop_glue: &drop_glue,
            };
            plan_and_commit(&table, &funcs, &live, &cx)
        };

        let find_new_meta = |out: &ReprOutcome| {
            let func = out
                .ssa_bodies
                .get(&JsName::new("hm_new".to_owned()))
                .expect("HostHashMap::new must emit SSA body");
            func.blocks
                .iter()
                .flat_map(|b| b.plain_ops.iter())
                .find_map(|op| match &op.kind {
                    OpKind::NativeMap(m) => Some(m.meta),
                    _ => None,
                })
                .expect("HostHashMap::new SSA body must contain NativeMap op")
        };

        let out_keys = run_host_map(false);
        assert!(
            out_keys.committed_native_types.contains(&host_hm_ty),
            "HostHashMap::keys must commit as native map: {:?}",
            out_keys.block.decisions
        );
        let keys_meta = find_new_meta(&out_keys);
        assert_eq!(
            keys_meta.kind,
            NativeMapKind::JsMap,
            "HostHashMap with keys() must stay Tier-2 JS Map to preserve insertion order"
        );
        assert!(
            keys_meta.unboxed_values,
            "HostHashMap with only read-only keys() should allow unboxed_values"
        );
        assert!(
            out_keys
                .bodies
                .contains_key(&JsName::new("host_keys".to_owned())),
            "HostHashMap::keys must emit a native body"
        );

        let out_vmut = run_host_map(true);
        assert!(
            out_vmut.committed_native_types.contains(&host_hm_ty),
            "HostHashMap with values_mut() must commit as native map"
        );
        let vmut_meta = find_new_meta(&out_vmut);
        assert!(
            !vmut_meta.unboxed_values,
            "HostHashMap with values_mut() MUST disable unboxed_values"
        );

        // Post-Phase-O consistency: once `out_vmut` committed `unboxed_values = false`, a
        // post-O re-run (`plan_and_commit_post_o`) after `values_mut()` was inlined away MUST
        // stay pinned to `unboxed_values = false` instead of flipping to `true` and diverging
        // from already-inlined `OpKind::NativeMap` ops in callers.
        assert!(
            !out_vmut.is_compatible_post_o_upgrade(&out_keys),
            "post-O upgrade must reject unboxed_values drift (false -> true)"
        );
        let out_post_o = {
            let id_entry = ItemId {
                definition: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 710,
                },
                instantiation: 710,
            };
            let id_hnew = ItemId {
                definition: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 711,
                },
                instantiation: 711,
            };
            let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![], unit));
            let v_hm = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id_hnew,
                        link_name: s_new,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                host_hm_ty,
                OriginId(0),
            );
            let _ = eb.op(
                FuncBuilder::ENTRY,
                OpKind::NativeMap(Box::new(mires_jir_ssa::repr::NativeMapOp {
                    meta: vmut_meta,
                    action: mires_jir_ssa::repr::NativeMapAction::Len { map: v_hm },
                })),
                u32_ty,
                OriginId(0),
            );
            let u = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: unit,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                unit,
                OriginId(0),
            );
            eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(u)));
            let items = vec![
                mk_item(
                    "entry",
                    710,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![], unit),
                    vec!["hm_new"],
                    true,
                ),
                mk_item_with_path(
                    "hm_new",
                    mires_crate,
                    711,
                    "mires::collections::map::HostHashMap::new",
                    p_host_new,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![], host_hm_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "host_keys",
                    mires_crate,
                    712,
                    "mires::collections::map::HostHashMap::keys",
                    p_host_keys,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![ref_host_hm], host_keys_ty),
                    vec![],
                    false,
                ),
                mk_item_with_path(
                    "host_values_mut",
                    mires_crate,
                    713,
                    "mires::collections::map::HostHashMap::values_mut",
                    p_host_vmut,
                    &interns,
                    BodySemantic::Ordinary,
                    mk_sig(vec![mut_host_hm], host_vmut_ty),
                    vec![],
                    false,
                ),
            ];
            let mut table = BTreeMap::new();
            let mut live = BTreeSet::new();
            for it in items {
                live.insert(it.name.clone());
                table.insert(it.name.clone(), it);
            }
            let mut funcs = BTreeMap::new();
            funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
            let drop_glue = DropGlueIndex::default();
            let opts = Opts::default();
            let heap = HeapPlan::default();
            let cx = ReprCx {
                opts: &opts,
                heap: &heap,
                drop_glue: &drop_glue,
            };
            // Even plain `plan_and_commit` (without locked configs) must honor baked caller meta.
            let out_baked = plan_and_commit(&table, &funcs, &live, &cx);
            assert!(
                !find_new_meta(&out_baked).unboxed_values,
                "baked boxed NativeMapMeta in caller must keep unboxed_values = false"
            );
            plan_and_commit_post_o(&table, &funcs, &live, &cx, &out_vmut)
        };
        assert!(
            !find_new_meta(&out_post_o).unboxed_values,
            "plan_and_commit_post_o must pin unboxed_values = false to prior ReprOutcome"
        );
        assert!(
            out_vmut.is_compatible_post_o_upgrade(&out_post_o),
            "pinned post-O ReprOutcome must satisfy is_compatible_post_o_upgrade"
        );
    }
}
