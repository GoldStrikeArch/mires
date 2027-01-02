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
use mires_jsast::jsast::{self, BinOp, CompoundOp, Expr, Stmt};
use mires_object::item::AllocatorProvider;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    AggregateKind, AssertMessage, BinaryOp, BlockId, Body, BodySemantic, BorrowKind, Call,
    CallSemantic, Callee, CastKind, ConstTree, Constant, DropGlue, FnBody, LocalId, Operand,
    OperandKind, Place, Projection, Rvalue, StandardOperation, StatementKind, Terminator, UnaryOp,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, IntWidth, IteratorIdentity,
    NominalAbi, PinnedBoundary, PointerForm, RepresentationCandidate, SpecializedEnumRepr,
    TypeDescriptor, TypeId, TypeKind, TypeTable, WireEnumRepr,
};
use mires_runtime::rt_helper::ShimHelper;

use crate::item::{JsName, LinkItem};
use crate::link::compile::{ReprBlock, ReprDecision};
use crate::lower::semantic_ops::map::{
    self, HashAuxOp, HashIterFamily, JsMapIterMode, JsMapValueMode, MapInlineOp, MapOp, MapProofs,
    MapStorage, NativeCollectionKind, ObjIdRawPtrMode, Tier1IterNextMeta, Tier1Layout,
    ValueClonePlan,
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
    /// Committed `BTreeMap` `TypeId`s lowered via the Hybrid Managed B-Tree (`__rt.bt_*`) carrier
    /// rather than unordered JS `Map` (`OpKind::NativeMap`), preserved across post-Phase-O
    /// re-planning.
    pub(crate) committed_hybrid_btrees: BTreeSet<TypeId>,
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
    /// Functions whose exact MIR/SSA body (including scalar constants) was inspected to synthesize
    /// `bodies` / `map_inline_ops` or prove map/clone extensions (e.g. `HashMap::retain` /
    /// `HashSet::retain` predicate closures and proven pure trait helpers). `PostOB1MemCache`
    /// verifies exact (non-constant-erasing) digests for every function in this set so editing a
    /// baked scalar constant (`19 -> 29`) always invalidates cached `ReprOutcome`s fail-closed.
    pub(crate) exact_body_deps: BTreeSet<JsName>,
}

impl ReprOutcome {
    /// Committed collection `TypeId`s paired with their [`NativeCollectionKind`].
    pub(crate) fn committed_collections(&self) -> &BTreeMap<TypeId, NativeCollectionKind> {
        &self.committed_collections
    }

    /// True when at least one `BTreeMap`, `StdHashMap`, `StdHashSet`, or `HostHashMap` type
    /// committed to native JS lowering, so nested struct copies in `value::clone_expr_with` and
    /// `ptr::try_inline_overwrite` guard against native map carriers.
    pub(crate) fn has_native_map(&self) -> bool {
        self.committed_collections.values().any(|kind| {
            matches!(
                kind,
                NativeCollectionKind::BTreeMap
                    | NativeCollectionKind::StdHashMap
                    | NativeCollectionKind::StdHashSet
                    | NativeCollectionKind::HostHashMap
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
                .committed_hybrid_btrees
                .is_subset(&new_repr.committed_hybrid_btrees)
            && self.committed_collections.keys().all(|ty| {
                self.committed_hybrid_btrees.contains(ty)
                    || !new_repr.committed_hybrid_btrees.contains(ty)
            })
            && self.committed_map_proofs.iter().all(|(ty, prev)| {
                new_repr.committed_map_proofs.get(ty).is_some_and(|next| {
                    // `tier2_values_reuse_slot` only affects `NativeBody` `Values` iterators
                    // (never baked SSA ops), so post-Phase-O may safely upgrade `false -> true`.
                    let mut normalized_next = next.clone();
                    if !prev.tier2_values_reuse_slot {
                        normalized_next.tier2_values_reuse_slot = false;
                    }
                    normalized_next == *prev
                })
            })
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
            committed_hybrid_btrees: BTreeSet::new(),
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
            exact_body_deps: BTreeSet::new(),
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
    /// Eligible and active in the fixpoint, carrying any resolved custom value and key `DropGlue`s.
    Active {
        drop_glue: Option<JsName>,
        key_drop_glue: Option<JsName>,
    },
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
            MapPlanState::Active { drop_glue, .. } => drop_glue.as_ref(),
            MapPlanState::Candidate | MapPlanState::Declined(_) => None,
        }
    }

    #[inline]
    fn active_key_drop_glue(&self) -> Option<&JsName> {
        match &self.state {
            MapPlanState::Active { key_drop_glue, .. } => key_drop_glue.as_ref(),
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

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum BTreeExtIterFamily {
    IterMut,
    ValuesMut,
    IntoKeys,
    IntoValues,
    Range,
    RangeMut,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum BTreeExtOp {
    FirstKeyValue,
    LastKeyValue,
    PopFirst,
    PopLast,
    FirstEntry,
    LastEntry,
    IterMut,
    ValuesMut,
    IntoKeys,
    IntoValues,
    Range,
    RangeMut,
    IterNext(BTreeExtIterFamily),
    IterNextBack(BTreeExtIterFamily),
    IterSizeHint(BTreeExtIterFamily),
    IterLen(BTreeExtIterFamily),
    IterClone(BTreeExtIterFamily),
    IterDefault(BTreeExtIterFamily),
    IterDrop(BTreeExtIterFamily),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CollectionItemOp {
    /// Collection method lowered via `map::rewrite_collection_with_config` (`BTreeMap` basic ops,
    /// `StdHashMap`, `StdHashSet`, `HostHashMap`).
    Basic(MapOp),
    /// Ordered `BTreeMap` method, `BTreeMapClone`, iterator method, or `DropGlue(IntoIter)`.
    BTreeOrdered(StandardOperation),
    /// Extended `BTreeMap` / `BTreeSet` operations lowered via Hybrid Managed B-Tree (`__rt.bt_*`):
    /// `first_key_value`, `last_key_value`, `pop_first`, `pop_last`, `first_entry`, `last_entry`,
    /// `iter_mut`, `values_mut`, `into_keys`, `into_values`, `range`, `range_mut`, and their
    /// auxiliary iterator methods.
    BTreeExt(BTreeExtOp),
    /// Auxiliary `HashMap` / `HashSet` / `HostHashMap` `OccupiedEntry`, `VacantEntry`, or iterator
    /// operation lowered via `map::rewrite_hash_aux`.
    HashAux(HashAuxOp),
    /// `StdHashMap::retain(&mut self, f: F)` / `StdHashSet::retain(&mut self, f: F)`.
    Retain,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum AuxTypeRole {
    BTreeIter,
    BTreeExtIter(BTreeExtIterFamily),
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

fn extract_option_some_payload_ty(table: &TypeTable, opt_ty: TypeId) -> Option<TypeId> {
    let desc = table.get(table.peeled(opt_ty))?;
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
    let mut saw_none = false;
    let mut some_ty = None;
    for v in variants {
        match v.fields.as_slice() {
            [] if !saw_none => saw_none = true,
            [field] if some_ty.is_none() => some_ty = Some(field.ty),
            _ => return None,
        }
    }
    saw_none.then_some(some_ty?)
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

    match role {
        AuxTypeRole::BTreeIter => return None,
        AuxTypeRole::BTreeExtIter(family) => {
            let ext_op = match (method, args.len()) {
                ("next", 1) if path.contains("Iterator>::next") => BTreeExtOp::IterNext(family),
                ("next_back", 1) if path.contains("DoubleEndedIterator>::next_back") => {
                    BTreeExtOp::IterNextBack(family)
                }
                ("size_hint", 1) if path.contains("Iterator>::size_hint") => {
                    BTreeExtOp::IterSizeHint(family)
                }
                ("len", 1)
                    if path.contains("ExactSizeIterator>::len")
                        && !matches!(
                            family,
                            BTreeExtIterFamily::Range | BTreeExtIterFamily::RangeMut
                        ) =>
                {
                    BTreeExtOp::IterLen(family)
                }
                ("clone", 1)
                    if path.contains("Clone>::clone") && family == BTreeExtIterFamily::Range =>
                {
                    BTreeExtOp::IterClone(family)
                }
                ("default", 0) if path.contains("Default>::default") => {
                    BTreeExtOp::IterDefault(family)
                }
                ("drop", 1)
                    if path.contains("Drop>::drop")
                        && matches!(
                            family,
                            BTreeExtIterFamily::IntoKeys | BTreeExtIterFamily::IntoValues
                        ) =>
                {
                    BTreeExtOp::IterDrop(family)
                }
                _ => return None,
            };
            return Some(SupportedMapItem {
                kind,
                map_ty,
                aux_ty: Some(aux_ty),
                op: CollectionItemOp::BTreeExt(ext_op),
            });
        }
        AuxTypeRole::OccupiedEntry | AuxTypeRole::VacantEntry | AuxTypeRole::HashIter(_) => {}
    }

    let aux_op = match role {
        AuxTypeRole::BTreeIter | AuxTypeRole::BTreeExtIter(_) => return None,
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
        } else {
            match info.op {
                CollectionItemOp::Basic(MapOp::Entry) => {
                    if let Some((occ_ty, vac_ty)) =
                        extract_entry_inner_types(&interns.types, interns, sig.result)
                    {
                        record(occ_ty, AuxTypeRole::OccupiedEntry);
                        record(vac_ty, AuxTypeRole::VacantEntry);
                    }
                }
                CollectionItemOp::BTreeOrdered(
                    StandardOperation::BTreeMapIter
                    | StandardOperation::BTreeMapKeys
                    | StandardOperation::BTreeMapValues,
                ) => {
                    record(sig.result, AuxTypeRole::BTreeIter);
                }
                CollectionItemOp::BTreeOrdered(StandardOperation::BTreeMapIntoIter) => {
                    record(sig.result, AuxTypeRole::BTreeIter);
                    btree_into_iter_tys.insert(sig.result);
                }
                CollectionItemOp::BTreeExt(BTreeExtOp::FirstEntry | BTreeExtOp::LastEntry) => {
                    if let Some(occ_ty) = extract_option_some_payload_ty(&interns.types, sig.result)
                    {
                        record(occ_ty, AuxTypeRole::OccupiedEntry);
                    }
                }
                CollectionItemOp::BTreeExt(BTreeExtOp::IterMut) => {
                    record(
                        sig.result,
                        AuxTypeRole::BTreeExtIter(BTreeExtIterFamily::IterMut),
                    );
                }
                CollectionItemOp::BTreeExt(BTreeExtOp::ValuesMut) => {
                    record(
                        sig.result,
                        AuxTypeRole::BTreeExtIter(BTreeExtIterFamily::ValuesMut),
                    );
                }
                CollectionItemOp::BTreeExt(BTreeExtOp::IntoKeys) => {
                    record(
                        sig.result,
                        AuxTypeRole::BTreeExtIter(BTreeExtIterFamily::IntoKeys),
                    );
                }
                CollectionItemOp::BTreeExt(BTreeExtOp::IntoValues) => {
                    record(
                        sig.result,
                        AuxTypeRole::BTreeExtIter(BTreeExtIterFamily::IntoValues),
                    );
                }
                CollectionItemOp::BTreeExt(BTreeExtOp::Range) => {
                    record(
                        sig.result,
                        AuxTypeRole::BTreeExtIter(BTreeExtIterFamily::Range),
                    );
                }
                CollectionItemOp::BTreeExt(BTreeExtOp::RangeMut) => {
                    record(
                        sig.result,
                        AuxTypeRole::BTreeExtIter(BTreeExtIterFamily::RangeMut),
                    );
                }
                CollectionItemOp::Basic(_)
                | CollectionItemOp::BTreeOrdered(_)
                | CollectionItemOp::BTreeExt(_)
                | CollectionItemOp::HashAux(_)
                | CollectionItemOp::Retain => {}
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
    heap: &crate::analysis::heap::HeapPlan,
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
        if let Some(info) = classify_collection_item(item, interns, body_ref, heap) {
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
                        AuxTypeRole::BTreeExtIter(
                            family
                            @ (BTreeExtIterFamily::IntoKeys | BTreeExtIterFamily::IntoValues),
                        ) => {
                            supported_map_items.insert(
                                name.clone(),
                                SupportedMapItem {
                                    kind: NativeCollectionKind::BTreeMap,
                                    map_ty,
                                    aux_ty: Some(dropped),
                                    op: CollectionItemOp::BTreeExt(BTreeExtOp::IterDrop(family)),
                                },
                            );
                        }
                        AuxTypeRole::BTreeIter
                        | AuxTypeRole::BTreeExtIter(
                            BTreeExtIterFamily::IterMut
                            | BTreeExtIterFamily::ValuesMut
                            | BTreeExtIterFamily::Range
                            | BTreeExtIterFamily::RangeMut,
                        )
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

#[derive(Clone, Copy)]
struct LockedMapState<'a> {
    configs: &'a BTreeMap<TypeId, (MapStorage, MapLowerConfig)>,
    proofs: &'a BTreeMap<TypeId, MapProofs>,
    hybrid_btrees: &'a BTreeSet<TypeId>,
    committed_rcfree: &'a BTreeSet<TypeId>,
    prev_inline_ops: &'a BTreeMap<JsName, MapInlineOp>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BTreeBackend {
    JsMap,
    Hybrid { use_utf8_cmp: bool },
}

fn required_collection_value_drop_ty(
    table: &TypeTable,
    interns: &Interns,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    committed_rcfree: &BTreeSet<TypeId>,
) -> Result<Option<TypeId>, SemanticDecline> {
    match map::required_value_drop_ty_with_rcfree(table, interns, kind, map_ty, committed_rcfree) {
        Ok(res) => Ok(res),
        Err(SemanticDecline::ElementHasOwnDrop) if kind == NativeCollectionKind::BTreeMap => {
            Ok(map::collection_value_ty(table, kind, map_ty))
        }
        Err(err) => Err(err),
    }
}

/// Whole-type planner entry point for `Box<T, Global>` drop elision and native JS `Map` / `Set`
/// lowering (`BTreeMap` with Hybrid B-Tree or JS `Map`, `StdHashMap`, `StdHashSet`, `HostHashMap`).
pub(crate) fn plan_and_commit<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
) -> ReprOutcome {
    plan_and_commit_with_locked(table, funcs, live, cx, None, None, None)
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
    plan_and_commit_with_locked(table, funcs, live, cx, None, ram_cache, digests)
}

/// Post-Phase-O re-planning entry point that pins already-committed collection lowering configs
/// (`unboxed_values`, `tier1`, `preserve_key`, `iter_snapshot`, `hybrid_btrees`) to `prev` so
/// un-inlined methods and `NativeBody` rewrites stay 100% representation-identical with
/// `OpKind::NativeMap` ops already inlined into callers during Phase O.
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
        Some(LockedMapState {
            configs: &prev.committed_map_configs,
            proofs: &prev.committed_map_proofs,
            hybrid_btrees: &prev.committed_hybrid_btrees,
            committed_rcfree: &prev.committed_rcfree_types,
            prev_inline_ops: &prev.map_inline_ops,
        }),
        ram_cache,
        digests,
    )
}

/// Conservatively computes the set of `live` items reachable from roots under `outcome`'s
/// replaced `bodies` and `ssa_bodies` (non-replaced items follow all non-dead-hook `item.refs`).
fn reachable_under_outcome(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    outcome: &ReprOutcome,
) -> BTreeSet<JsName> {
    let extra_roots = cx.opts.roots();
    let mut seeds: Vec<JsName> = live
        .iter()
        .filter(|name| {
            table.get(*name).is_some_and(|item| {
                item.linkage.is_root()
                    || item.linkage.is_exported()
                    || extra_roots.iter().any(|r| r == name.as_str())
            })
        })
        .cloned()
        .collect();
    if seeds.is_empty() {
        seeds.extend(live.iter().cloned());
    }
    struct OutcomeReach<'a> {
        table: &'a BTreeMap<JsName, LinkItem>,
        live: &'a BTreeSet<JsName>,
        heap: &'a crate::analysis::heap::HeapPlan,
        outcome: &'a ReprOutcome,
    }
    impl crate::analysis::reach::ReachPolicy<JsName> for OutcomeReach<'_> {
        fn expand(&mut self, node: &JsName, enqueue: &mut dyn FnMut(JsName)) {
            if let Some(body) = self.outcome.bodies.get(node) {
                for ident in crate::analysis::reach::native_body_idents(body) {
                    if let Some((key, callee)) = self.table.get_key_value(ident.as_str()) {
                        if self.live.contains(key)
                            && !crate::analysis::heap::is_dead_native_hook_item(self.heap, callee)
                        {
                            enqueue(key.clone());
                        }
                    }
                }
                return;
            }
            if let Some(vfunc) = self.outcome.ssa_bodies.get(node) {
                let Some(interns) = self.table.get(node).and_then(|it| it.jir.interns()) else {
                    return;
                };
                let mut visit_link = |sym: mires_object::jir::StrId| {
                    if let Some(s) = interns.str(sym) {
                        if let Some((key, callee)) = self.table.get_key_value(s) {
                            if self.live.contains(key)
                                && !crate::analysis::heap::is_dead_native_hook_item(
                                    self.heap, callee,
                                )
                            {
                                enqueue(key.clone());
                            }
                        }
                    }
                };
                let mut visit_op_kind = |kind: &OpKind| {
                    if let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } = kind
                    {
                        visit_link(*link_name);
                    } else if let OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } = kind
                    {
                        visit_link(target.link_name);
                    }
                };
                for block in &vfunc.blocks {
                    for op in block.all_ops() {
                        visit_op_kind(&op.kind);
                    }
                    if let RTerm::Invoke { op, .. } = &block.term {
                        visit_op_kind(&op.kind);
                    }
                }
                return;
            }
            let Some(item) = self.table.get(node) else {
                return;
            };
            for r in &item.refs {
                if let Some((key, callee)) = self.table.get_key_value(r) {
                    if self.live.contains(key)
                        && !crate::analysis::heap::is_dead_native_hook_item(self.heap, callee)
                    {
                        enqueue(key.clone());
                    }
                }
            }
        }
    }
    let mut policy = OutcomeReach {
        table,
        live,
        heap: cx.heap,
        outcome,
    };
    crate::analysis::reach::walk_reachable(seeds, &mut policy)
}

fn plan_and_commit_with_locked<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    locked_state: Option<LockedMapState<'_>>,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> ReprOutcome {
    let empty_excluded = BTreeMap::new();
    let empty_rcfree = BTreeSet::new();
    let initial_rcfree = locked_state.map_or(&empty_rcfree, |s| s.committed_rcfree);
    let (outcome1, rc_only_bodies1, has_declined_maps1, has_rcfree_cell_refinement1) =
        run_plan_and_commit_once(
            table,
            funcs,
            live,
            cx,
            locked_state,
            &empty_excluded,
            initial_rcfree,
            ram_cache,
            digests,
        );

    // Joint `rc_cell` + `native_types` pass-2 refinement:
    // 1. When `rc_cell` replaced `Rc::drop`/`Weak::drop`/`RefCell` bodies in pass 1 and at least
    //    one candidate map was declined, re-run treating those replaced bodies as opaque native
    //    bodies to admit newly unblocked maps (and any `RefCell`s unlocked once those maps commit).
    // 2. On initial planning (`locked_state.is_none()`), when `rc_cell` committed `Rc<str>` /
    //    `Arc<str>` to `rcfree`, re-run with `assumed_rcfree = outcome1.committed_rcfree_types` so
    //    `HashMap<Rc<str>, V>` / `HashSet<Rc<str>>` drops `preserve_key`/`key_drop_glue`, gains
    //    `AdaptiveStrMap` + typed SSA `OpKind::NativeMap` lifting, and upgrades `Rc<str>` keys
    //    to zero-overhead plain JS strings.
    // 3. When `refine_drops_after_rcfree` eliminated drop glues on committed collection bodies in
    //    pass 1 while at least one `cell_form` candidate was declined, re-run with
    //    `assumed_rcfree = outcome1.committed_rcfree_types` so pass 2's `rc_cell` planner sees the
    //    drop-free collection `NativeBody`s directly.
    // Fail closed back to pass 1 unless every assumed `rcfree` type and replaced body still
    // commits (or becomes provably unreachable) in pass 2 without losing any committed collection.
    let has_rcfree_str_upgrade = locked_state.is_none()
        && !outcome1.committed_rcfree_types.is_empty()
        && outcome1.committed_map_configs.iter().any(|(&m, &(_, cfg))| {
            cfg.preserve_key
                && table.values().any(|it| {
                    it.jir.interns().is_some_and(|interns| {
                        interns.types.get(m).is_some_and(|d| {
                            matches!(&d.kind, TypeKind::Adt { args, .. } if args.first().is_some_and(|&kt| {
                                ty_is_rc_str_key(&interns.types, kt)
                                    && (outcome1.committed_rcfree_types.contains(&kt)
                                        || outcome1.committed_rcfree_types.contains(&interns.types.peeled(kt)))
                            }))
                        })
                    })
                })
        });
    let has_rcfree_cell_upgrade = locked_state.is_none() && has_rcfree_cell_refinement1;
    if (has_declined_maps1 && !rc_only_bodies1.is_empty())
        || has_rcfree_str_upgrade
        || has_rcfree_cell_upgrade
    {
        let assumed_rcfree = if locked_state.is_none() {
            &outcome1.committed_rcfree_types
        } else {
            initial_rcfree
        };
        let (outcome2, rc_only_bodies2, _, _) = run_plan_and_commit_once(
            table,
            funcs,
            live,
            cx,
            locked_state,
            &rc_only_bodies1,
            assumed_rcfree,
            ram_cache,
            digests,
        );
        let mut reachable2_cache: Option<BTreeSet<JsName>> = None;
        let bodies_verified = rc_only_bodies1.iter().all(|(name, assumed_body)| {
            if let Some(actual_body) = rc_only_bodies2
                .get(name)
                .or_else(|| outcome2.bodies.get(name))
            {
                let assumed_idents = crate::analysis::reach::native_body_idents(assumed_body);
                crate::analysis::reach::native_body_idents(actual_body).is_subset(&assumed_idents)
            } else {
                // If committing newly unblocked maps / dropping `preserve_key` in pass 2 made an
                // `Rc`/`RefCell` body (e.g. `DropGlue(Rc<str>)`) completely unreachable under
                // `outcome2`, `rc_cell` omits it from `rc_only_bodies2` cleanly; verify
                // unreachability conservatively before accepting.
                let reach2 = reachable2_cache
                    .get_or_insert_with(|| reachable_under_outcome(table, live, cx, &outcome2));
                !reach2.contains(name)
            }
        });
        let rcfree_verified = assumed_rcfree.is_subset(&outcome2.committed_rcfree_types);
        let maps_compatible = if locked_state.is_some() {
            outcome1.is_compatible_post_o_upgrade(&outcome2)
        } else {
            outcome1
                .committed_collections
                .keys()
                .all(|ty| outcome2.committed_collections.contains_key(ty))
        };
        let more_maps = outcome2.committed_collections.len() > outcome1.committed_collections.len()
            && maps_compatible;
        let rc_str_improved = has_rcfree_str_upgrade
            && outcome2.committed_collections.len() >= outcome1.committed_collections.len()
            && maps_compatible
            && (outcome2.ssa_bodies.len() > outcome1.ssa_bodies.len()
                || outcome2
                    .committed_map_configs
                    .values()
                    .filter(|(_, cfg)| cfg.preserve_key)
                    .count()
                    < outcome1
                        .committed_map_configs
                        .values()
                        .filter(|(_, cfg)| cfg.preserve_key)
                        .count());
        let more_rc_cell = maps_compatible
            && outcome2.committed_collections.len() >= outcome1.committed_collections.len()
            && outcome2.committed_rc_cell_types.len() > outcome1.committed_rc_cell_types.len();
        if bodies_verified && rcfree_verified && (more_maps || rc_str_improved || more_rc_cell) {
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
    locked_state: Option<LockedMapState<'_>>,
    excluded_replaced_bodies: &BTreeMap<JsName, NativeBody>,
    assumed_rcfree: &BTreeSet<TypeId>,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> (ReprOutcome, BTreeMap<JsName, NativeBody>, bool, bool) {
    let allocator_provider = table
        .values()
        .fold(AllocatorProvider::Unknown, |acc, item| {
            acc.merge(item.allocator_provider)
        });
    let default_allocator = allocator_provider == AllocatorProvider::Default;
    let core_crate_id = table.values().find_map(|item| {
        let id = item.jir.body_item_id()?;
        let interns = item.jir.interns()?;
        let (crate_name, _) = semantic_ops::item_origin_info(item, interns);
        (crate_name == "core").then_some(id.definition.crate_id)
    });

    let mut outcome = ReprOutcome::default();
    outcome.block.emits = cx.opts.is_optimized();
    outcome.block.families = 4;

    // 1. Index every reachable supported collection method, `BTreeMap` iterator, and `DropGlue`.
    let mut index = index_collection_items(table, live, cx.heap);

    // 1a. Prove pure custom `BuildHasher`s, derived-`Eq`/`Hash`/`Borrow` newtype keys,
    //     non-trivial `V: Clone` plans, and canonical object-identity raw-pointer keys,
    //     preserving already-proven post-Phase-O maps whose dead trait methods were pruned.
    let (mut map_proofs, proof_exact_deps) = prove_map_extensions(
        table,
        funcs,
        live,
        cx,
        core_crate_id,
        &index.supported_map_items,
        &index.maps,
    );
    outcome.exact_body_deps.extend(proof_exact_deps);
    if let Some(locked) = locked_state {
        for (&map_ty, prev) in locked.proofs {
            if locked.configs.contains_key(&map_ty) {
                let entry = map_proofs.entry(map_ty).or_default();
                entry.pure_custom_hasher |= prev.pure_custom_hasher;
                if entry.newtype_key.is_none() {
                    entry.newtype_key = prev.newtype_key.clone();
                }
                if entry.obj_id_raw_ptr.is_none() {
                    entry.obj_id_raw_ptr = prev.obj_id_raw_ptr;
                }
                if prev.string_key_cap_unobserved
                    && cx.heap.native_string_enabled()
                    && !cx.heap.string_capacity_observed()
                    && !cx.heap.fat_str()
                {
                    entry.string_key_cap_unobserved = true;
                }
                if entry.value_clone.is_none() {
                    let prev_clone_live = match &prev.value_clone {
                        Some(ValueClonePlan::CallFn { fn_name, .. }) => live.contains(fn_name),
                        Some(
                            ValueClonePlan::NativeRc { .. }
                            | ValueClonePlan::RcFree { .. }
                            | ValueClonePlan::RcCounted { .. }
                            | ValueClonePlan::ShallowCopy(_),
                        ) => true,
                        None => false,
                    };
                    if prev_clone_live {
                        entry.value_clone = prev.value_clone.clone();
                    }
                }
            }
        }
    }

    // 1b. Resolve required element drop glues (for `BTreeMap`, `StdHashMap`, and `HostHashMap`)
    //     and default-allocator / iterator-conflict constraints before the fixpoint.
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

        let key_drop_glue = match resolve_collection_key_drop_glue(
            &interns.types,
            entry.kind,
            map_ty,
            cx,
            live,
            assumed_rcfree,
        ) {
            Ok(glue) => glue,
            Err(reason) => {
                entry.decline(reason);
                continue;
            }
        };

        match required_collection_value_drop_ty(
            &interns.types,
            interns,
            entry.kind,
            map_ty,
            assumed_rcfree,
        ) {
            Ok(None) => {
                entry.state = MapPlanState::Active {
                    drop_glue: None,
                    key_drop_glue,
                };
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
                        key_drop_glue,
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
        // Always include every `live` `DropGlue` / `Drop` item for any already-reachable native
        // collection or auxiliary type. Pre-`rc_cell` reachability stops at transparent wrapper
        // drop glues (`DropGlue(UnsafeCell<BTreeMap>)`), so when `rc_cell::plan_and_commit`
        // subsequently synthesizes `DropGlue(RefCell<BTreeMap>)` calling `cx.drop_glue[BTreeMap]`,
        // `DropGlue(BTreeMap)` must already be validated and lowered into `outcome.bodies` rather
        // than emitting raw Rust `BTreeMap` drop MIR (`a.root` / `drop_tree`) on a native carrier.
        for (name, info) in &index.supported_map_items {
            match info.aux_ty {
                None if info.op == CollectionItemOp::Basic(MapOp::Drop)
                    && direct_map_items.contains_key(&info.map_ty) =>
                {
                    let list = direct_map_items.entry(info.map_ty).or_default();
                    if !list.contains(name) {
                        list.push(name.clone());
                    }
                }
                Some(aux_ty)
                    if matches!(
                        info.op,
                        CollectionItemOp::HashAux(HashAuxOp::IterDrop(_))
                            | CollectionItemOp::BTreeOrdered(
                                StandardOperation::BTreeMapIntoIterDrop
                            )
                            | CollectionItemOp::BTreeExt(BTreeExtOp::IterDrop(_))
                    ) && reachable_aux_items.contains_key(&aux_ty) =>
                {
                    let list = reachable_aux_items.entry(aux_ty).or_default();
                    if !list.contains(name) {
                        list.push(name.clone());
                    }
                }
                _ => {}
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
        // Unlock `SetIntoIter`/`SetIter` for `StdHashSet<String>` backed by `NativeString` JS
        // `Set<string>` when `String::capacity()` is globally unobserved and (if `SetIter` is live)
        // `&String` pointer identity is unobserved.
        if cx.heap.native_string_enabled()
            && !cx.heap.string_capacity_observed()
            && !cx.heap.fat_str()
        {
            for &m in &surviving {
                if index.maps[&m].kind != NativeCollectionKind::StdHashSet {
                    continue;
                }
                let has_set_iter = index.iter_to_maps.iter().any(|(aux_ty, owners)| {
                    owners.contains(&m)
                        && reachable_aux_items.get(aux_ty).is_some_and(|items| {
                            items.iter().any(|name| {
                                index.supported_map_items.get(name).is_some_and(|info| {
                                    matches!(
                                        info.op,
                                        CollectionItemOp::HashAux(HashAuxOp::IterNext(
                                            HashIterFamily::SetIter
                                        ))
                                    )
                                })
                            })
                        })
                });
                let cap_ok = !has_set_iter || !audit.maps_with_get_identity.contains(&m);
                let is_owned_string_key = direct_map_items
                    .get(&m)
                    .into_iter()
                    .flatten()
                    .filter_map(|name| table.get(name)?.jir.interns())
                    .find_map(|interns| {
                        let d = interns.types.get(m)?;
                        let TypeKind::Adt { args, .. } = &d.kind else {
                            return None;
                        };
                        let raw_k = *args.first()?;
                        let k_ty = map_proofs
                            .get(&m)
                            .and_then(|p| p.newtype_key.as_ref())
                            .filter(|nt| nt.outer_ty == raw_k)
                            .map_or(raw_k, |nt| nt.inner_ty);
                        let kd = interns.types.get(interns.types.peeled(k_ty))?;
                        Some(
                            kd.candidate() == RepresentationCandidate::String
                                && kd.allocator() == AllocatorIdentity::Global
                                && !kd.layout.has_own_drop(),
                        )
                    })
                    .unwrap_or(false);
                if is_owned_string_key {
                    map_proofs.entry(m).or_default().string_key_cap_unobserved = cap_ok;
                }
            }
        }
        // Unlock zero-allocation reusable per-iterator `$s` slot on Hybrid `BTreeMap::Values`
        // when every reachable `Values::{next, next_back}` call site dereferences immediately
        // before any call/effect or loop back-edge and no `Values` item is exported or copied.
        for &m in &surviving {
            if index.maps[&m].kind != NativeCollectionKind::BTreeMap {
                continue;
            }
            if audit.maps_with_values_next_reuse_unsafe.contains(&m) {
                continue;
            }
            let values_aux_safe = index.iter_to_maps.iter().all(|(aux_ty, owners)| {
                if !owners.contains(&m) {
                    return true;
                }
                let is_values_aux = reachable_aux_items.get(aux_ty).is_some_and(|items| {
                    items.iter().any(|name| {
                        index.supported_map_items.get(name).is_some_and(|info| {
                            matches!(
                                info.op,
                                CollectionItemOp::BTreeOrdered(
                                    StandardOperation::BTreeMapValuesNext
                                        | StandardOperation::BTreeMapValuesNextBack
                                        | StandardOperation::BTreeMapValuesClone
                                        | StandardOperation::BTreeMapValuesDefault
                                        | StandardOperation::BTreeMapValuesSizeHint
                                        | StandardOperation::BTreeMapValuesLen
                                )
                            )
                        })
                    })
                });
                if !is_values_aux {
                    return true;
                }
                !audit.copied_iter_types.contains(aux_ty)
                    && reachable_aux_items.get(aux_ty).is_some_and(|items| {
                        items
                            .iter()
                            .all(|name| table.get(name).is_some_and(|it| !it.linkage.is_exported()))
                    })
            });
            let values_ctor_safe = direct_map_items.get(&m).is_none_or(|items| {
                items.iter().all(|name| {
                    let is_values = index.supported_map_items.get(name).is_some_and(|info| {
                        matches!(
                            info.op,
                            CollectionItemOp::BTreeOrdered(StandardOperation::BTreeMapValues)
                        )
                    });
                    !is_values || table.get(name).is_some_and(|it| !it.linkage.is_exported())
                })
            });
            if values_aux_safe && values_ctor_safe {
                map_proofs.entry(m).or_default().btree_values_reuse_slot = true;
            }
        }
        // Unlock zero-allocation reusable per-iterator `$s` slot on Tier-2 `StdHashMap`/`HostHashMap`
        // `Values` iterators when every reachable `Values::next` call site uses an unaliased local
        // iterator cell whose `&V` is identity-free and never read after a subsequent `.next()` or
        // store to that cell, and no `Values` item is copied, exported, or called indirectly.
        for &m in &surviving {
            if !matches!(
                index.maps[&m].kind,
                NativeCollectionKind::StdHashMap | NativeCollectionKind::HostHashMap
            ) {
                continue;
            }
            if let Some(p) = map_proofs.get_mut(&m) {
                p.tier2_values_reuse_slot = false;
            }
            if audit.maps_with_tier2_values_reuse_unsafe.contains(&m) {
                continue;
            }
            let values_aux_safe = index.iter_to_maps.iter().all(|(aux_ty, owners)| {
                if !owners.contains(&m) {
                    return true;
                }
                let is_values_aux = reachable_aux_items.get(aux_ty).is_some_and(|items| {
                    items.iter().any(|name| {
                        index.supported_map_items.get(name).is_some_and(|info| {
                            matches!(
                                info.op,
                                CollectionItemOp::HashAux(
                                    HashAuxOp::IterNext(HashIterFamily::MapValues)
                                        | HashAuxOp::IterSizeHint(HashIterFamily::MapValues)
                                        | HashAuxOp::IterLen(HashIterFamily::MapValues)
                                        | HashAuxOp::IterClone(HashIterFamily::MapValues)
                                        | HashAuxOp::IterDefault(HashIterFamily::MapValues)
                                        | HashAuxOp::IterDrop(HashIterFamily::MapValues)
                                )
                            )
                        })
                    })
                });
                if !is_values_aux {
                    return true;
                }
                !audit.copied_iter_types.contains(aux_ty)
                    && reachable_aux_items.get(aux_ty).is_some_and(|items| {
                        items
                            .iter()
                            .all(|name| table.get(name).is_some_and(|it| !it.linkage.is_exported()))
                    })
            });
            let values_ctor_safe = direct_map_items.get(&m).is_none_or(|items| {
                items.iter().all(|name| {
                    let is_values = index
                        .supported_map_items
                        .get(name)
                        .is_some_and(|info| info.op == CollectionItemOp::Basic(MapOp::Values));
                    !is_values || table.get(name).is_some_and(|it| !it.linkage.is_exported())
                })
            });
            if values_aux_safe && values_ctor_safe {
                map_proofs.entry(m).or_default().tier2_values_reuse_slot = true;
            }
        }
        let groups = build_shared_map_groups(&surviving, &index.iter_to_maps);
        // Normalize group-wide proof flags conservatively so a shared iterator group never
        // declines merely because one member is stricter than another.
        for group in &groups {
            if group.len() > 1 {
                let all_str_cap = group.iter().all(|m| {
                    map_proofs
                        .get(m)
                        .is_some_and(|p| p.string_key_cap_unobserved)
                });
                if !all_str_cap {
                    for &m in group {
                        if let Some(p) = map_proofs.get_mut(&m) {
                            p.string_key_cap_unobserved = false;
                        }
                    }
                }
                let all_bt_reuse = group
                    .iter()
                    .all(|m| map_proofs.get(m).is_some_and(|p| p.btree_values_reuse_slot));
                if !all_bt_reuse {
                    for &m in group {
                        if let Some(p) = map_proofs.get_mut(&m) {
                            p.btree_values_reuse_slot = false;
                        }
                    }
                }
                let all_t2_reuse = group
                    .iter()
                    .all(|m| map_proofs.get(m).is_some_and(|p| p.tier2_values_reuse_slot));
                if !all_t2_reuse {
                    for &m in group {
                        if let Some(p) = map_proofs.get_mut(&m) {
                            p.tier2_values_reuse_slot = false;
                        }
                    }
                }
            }
        }
        let mut map_items: BTreeMap<TypeId, Vec<JsName>> = BTreeMap::new();
        let mut next_rewrites: BTreeMap<TypeId, ValidatedMapRewrites> = BTreeMap::new();
        for group in &groups {
            let canon = *group.iter().next().expect("non-empty map group");
            let kind = index.maps[&canon].kind;
            let first_glue = index.maps[&canon].active_drop_glue().cloned();
            let first_key_glue = index.maps[&canon].active_key_drop_glue().cloned();
            let first_newtype = map_proofs.get(&canon).and_then(|p| p.newtype_key.as_ref());
            let first_val_clone = map_proofs.get(&canon).and_then(|p| p.value_clone.as_ref());
            let first_obj_id = map_proofs.get(&canon).and_then(|p| p.obj_id_raw_ptr);
            let first_str_cap = map_proofs
                .get(&canon)
                .is_some_and(|p| p.string_key_cap_unobserved);
            let first_bt_reuse = map_proofs
                .get(&canon)
                .is_some_and(|p| p.btree_values_reuse_slot);
            let first_t2_reuse = map_proofs
                .get(&canon)
                .is_some_and(|p| p.tier2_values_reuse_slot);
            let glue_compatible = group.iter().all(|m| {
                let e = &index.maps[m];
                e.kind == kind
                    && e.active_drop_glue().cloned() == first_glue
                    && e.active_key_drop_glue().cloned() == first_key_glue
                    && map_proofs.get(m).and_then(|p| p.newtype_key.as_ref()) == first_newtype
                    && map_proofs.get(m).and_then(|p| p.value_clone.as_ref()) == first_val_clone
                    && map_proofs.get(m).and_then(|p| p.obj_id_raw_ptr) == first_obj_id
                    && map_proofs
                        .get(m)
                        .is_some_and(|p| p.string_key_cap_unobserved)
                        == first_str_cap
                    && map_proofs.get(m).is_some_and(|p| p.btree_values_reuse_slot)
                        == first_bt_reuse
                    && map_proofs.get(m).is_some_and(|p| p.tier2_values_reuse_slot)
                        == first_t2_reuse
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
                locked_state,
                core_crate_id,
                assumed_rcfree,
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
    let refined_after_rcfree = refine_drops_after_rcfree(
        table,
        &index,
        &final_map_items,
        &committed_map_configs,
        &map_proofs,
        cx,
        core_crate_id,
        &mut outcome,
    );
    outcome.committed_map_configs = committed_map_configs;

    // 6. Authenticate reachable `RandomState::{new, default}` constructors for dead/discarded
    //    elimination right before post-repr Phase O, and prove pure fieldwise transparent-newtype
    //    `Clone::clone` wrappers (e.g. `struct Node(Rc<NodeData>)`) for `<[T]>::to_vec` /
    //    `Vec<T>::clone` fast-path peeling in Phase C.
    if cx.opts.is_optimized() {
        outcome.authenticated_random_state_ctors = authenticate_random_state_ctors(table, live);
        collect_pure_transparent_clones_with_deps(
            table,
            live,
            locked_state.map(|s| s.prev_inline_ops),
            &mut outcome.map_inline_ops,
            &mut outcome.exact_body_deps,
        );
    }

    outcome.block.applied = outcome.block.committed;
    let has_declined_maps = index.maps.values().any(|entry| !entry.is_active());
    let has_declined_cells = outcome
        .block
        .decisions
        .iter()
        .any(|d| d.family == "cell_form" && !d.choice.is_native());
    (
        outcome,
        rc_only_bodies,
        has_declined_maps,
        refined_after_rcfree && has_declined_cells,
    )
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
        | S::NativeRcNew
        | S::NativeRcClone
        | S::NativeRcDeref
        | S::NativeRcDrop
        | S::NativeRcStrongCount
        | S::NativeRcWeakCount
        | S::NativeRcDowngrade
        | S::NativeRcGetMutUnchecked
        | S::NativeRcIsUnique
        | S::NativeRcDetachWeak
        | S::NativeRcTryTake
        | S::NativeRcFromVec
        | S::NativeRcFromSliceCopy
        | S::NativeRcFromStr
        | S::NativeRcFromString
        | S::NativeRcAsPtr
        | S::NativeRcIntoRaw
        | S::NativeRcFromRaw
        | S::NativeRcIncStrong
        | S::NativeRcDecStrong
        | S::NativeRcNewCyclicAlloc
        | S::NativeRcNewCyclicInit
        | S::NativeRcDowncastUnchecked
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

fn classify_btree_map_item(
    table: &TypeTable,
    map_ty: TypeId,
    owner_path: &str,
    path: &str,
    method: &str,
    args: &[TypeId],
) -> Option<SupportedMapItem> {
    if !owner_path.contains("BTreeMap")
        || !table
            .get(map_ty)
            .is_some_and(|d| d.allocator() == AllocatorIdentity::Global)
    {
        return None;
    }
    let arg0_ref_mut =
        args.first()
            .and_then(|&a| match table.get(table.peeled(a)).map(|d| &d.kind) {
                Some(TypeKind::Reference { mutable, .. }) => Some(*mutable),
                _ => None,
            });
    let op = match (method, args.len()) {
        ("new", 0) => CollectionItemOp::Basic(MapOp::New),
        ("default", 0) if path.contains("Default>::default") => CollectionItemOp::Basic(MapOp::New),
        ("len", 1) => CollectionItemOp::Basic(MapOp::Len),
        ("is_empty", 1) => CollectionItemOp::Basic(MapOp::IsEmpty),
        ("clear", 1) => CollectionItemOp::Basic(MapOp::Clear),
        ("contains_key", 2) => CollectionItemOp::Basic(MapOp::ContainsKey),
        ("get", 2) => CollectionItemOp::Basic(MapOp::Get),
        ("get_mut", 2) => CollectionItemOp::Basic(MapOp::GetMut),
        ("insert", 3) => CollectionItemOp::Basic(MapOp::Insert),
        ("remove", 2) => CollectionItemOp::Basic(MapOp::Remove),
        ("drop", 1) if path.contains("Drop>::drop") => CollectionItemOp::Basic(MapOp::Drop),
        ("clone", 1) if path.contains("Clone>::clone") => {
            CollectionItemOp::BTreeOrdered(StandardOperation::BTreeMapClone)
        }
        ("iter", 1) => CollectionItemOp::BTreeOrdered(StandardOperation::BTreeMapIter),
        ("keys", 1) => CollectionItemOp::BTreeOrdered(StandardOperation::BTreeMapKeys),
        ("values", 1) => CollectionItemOp::BTreeOrdered(StandardOperation::BTreeMapValues),
        ("entry", 2) => CollectionItemOp::Basic(MapOp::Entry),
        ("get_key_value", 2) => CollectionItemOp::Basic(MapOp::GetKeyValue),
        ("remove_entry", 2) => CollectionItemOp::Basic(MapOp::RemoveEntry),
        ("first_key_value", 1) => CollectionItemOp::BTreeExt(BTreeExtOp::FirstKeyValue),
        ("last_key_value", 1) => CollectionItemOp::BTreeExt(BTreeExtOp::LastKeyValue),
        ("pop_first", 1) => CollectionItemOp::BTreeExt(BTreeExtOp::PopFirst),
        ("pop_last", 1) => CollectionItemOp::BTreeExt(BTreeExtOp::PopLast),
        ("first_entry", 1) => CollectionItemOp::BTreeExt(BTreeExtOp::FirstEntry),
        ("last_entry", 1) => CollectionItemOp::BTreeExt(BTreeExtOp::LastEntry),
        ("iter_mut", 1) => CollectionItemOp::BTreeExt(BTreeExtOp::IterMut),
        ("values_mut", 1) => CollectionItemOp::BTreeExt(BTreeExtOp::ValuesMut),
        ("into_keys", 1) => CollectionItemOp::BTreeExt(BTreeExtOp::IntoKeys),
        ("into_values", 1) => CollectionItemOp::BTreeExt(BTreeExtOp::IntoValues),
        ("range", 2) => CollectionItemOp::BTreeExt(BTreeExtOp::Range),
        ("range_mut", 2) => CollectionItemOp::BTreeExt(BTreeExtOp::RangeMut),
        ("into_iter", 1) if path.contains("IntoIterator>::into_iter") => match arg0_ref_mut {
            Some(false) => CollectionItemOp::BTreeOrdered(StandardOperation::BTreeMapIter),
            Some(true) => CollectionItemOp::BTreeExt(BTreeExtOp::IterMut),
            None => CollectionItemOp::BTreeOrdered(StandardOperation::BTreeMapIntoIter),
        },
        _ => return None,
    };
    Some(SupportedMapItem {
        kind: NativeCollectionKind::BTreeMap,
        map_ty,
        aux_ty: None,
        op,
    })
}

fn from_iter_arg_is_fast_set_source(
    table: &TypeTable,
    heap: &crate::analysis::heap::HeapPlan,
    map_ty: TypeId,
    arg0: TypeId,
) -> bool {
    let Some(map_desc) = table.get(map_ty) else {
        return false;
    };
    let TypeKind::Adt { args, .. } = &map_desc.kind else {
        return false;
    };
    let Some(&raw_k_ty) = args.first() else {
        return false;
    };
    let k_peeled = table.peeled(raw_k_ty);
    let Some(k_desc) = table.get(k_peeled) else {
        return false;
    };
    let k_eligible = matches!(
        &k_desc.kind,
        TypeKind::Reference {
            pointee,
            mutable: false,
        } if !heap.fat_str()
            && table
                .get(table.peeled(*pointee))
                .is_some_and(|d| d.kind == TypeKind::Str)
    ) || matches!(
        &k_desc.kind,
        TypeKind::Char
            | TypeKind::Integer {
                width: mires_object::jir::types::IntWidth::W8
                    | mires_object::jir::types::IntWidth::W16
                    | mires_object::jir::types::IntWidth::W32,
                ..
            }
    ) || k_desc.boundary_kind() == BoundaryKind::JsString
        || (k_desc.candidate() == RepresentationCandidate::String
            && k_desc.allocator() == AllocatorIdentity::Global
            && !k_desc.layout.has_own_drop()
            && heap.native_string_enabled());
    if !k_eligible {
        return false;
    }
    let arg0_peeled = table.peeled(arg0);
    let Some(arg0_desc) = table.get(arg0_peeled) else {
        return false;
    };
    if let TypeKind::Array { element, .. } = arg0_desc.kind {
        return table.peeled(element) == k_peeled;
    }
    crate::analysis::heap::is_global_vec_ty(table, arg0_peeled)
        && heap.is_native_vec_ty(table, arg0_peeled)
        && crate::analysis::heap::global_vec_elem_ty(table, arg0_peeled).map(|e| table.peeled(e))
            == Some(k_peeled)
}

fn classify_collection_item(
    item: &LinkItem,
    interns: &Interns,
    body: crate::item::BodyRef<'_>,
    heap: &crate::analysis::heap::HeapPlan,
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
        || owner_path.contains("::Range")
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
        "from_iter" if args.len() == 1 && path.contains("FromIterator<") => sig.result,
        "from" if args.len() == 1 && path.contains("From<[") => sig.result,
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
            classify_btree_map_item(table, map_ty, owner_path, path, method, args)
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
            if method == "retain" && args.len() == 2 && arg0_ref_mut == Some(true) {
                let retain_ok = match kind {
                    NativeCollectionKind::StdHashMap => owner_path.contains("HashMap"),
                    NativeCollectionKind::StdHashSet => owner_path.contains("HashSet"),
                    NativeCollectionKind::HostHashMap | NativeCollectionKind::BTreeMap => false,
                };
                return retain_ok.then_some(SupportedMapItem {
                    kind,
                    map_ty,
                    aux_ty: None,
                    op: CollectionItemOp::Retain,
                });
            }
            let op = match method {
                "new" if args.is_empty() => MapOp::New,
                "default" if args.is_empty() && path.contains("Default>::default") => MapOp::New,
                "with_capacity" if args.len() == 1 => MapOp::WithCapacity,
                "with_hasher" if args.len() == 1 => MapOp::WithHasher,
                "with_capacity_and_hasher" if args.len() == 2 => MapOp::WithCapacityAndHasher,
                "from_iter"
                    if args.len() == 1
                        && path.contains("FromIterator<")
                        && kind == NativeCollectionKind::StdHashSet
                        && from_iter_arg_is_fast_set_source(table, heap, map_ty, args[0]) =>
                {
                    MapOp::FromIter
                }
                "from"
                    if args.len() == 1
                        && path.contains("From<[")
                        && kind == NativeCollectionKind::StdHashSet
                        && from_iter_arg_is_fast_set_source(table, heap, map_ty, args[0]) =>
                {
                    MapOp::FromIter
                }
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
                                | MapOp::Clone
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
                        || audit.all_boxes_disqualified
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
        if audit.all_boxes_disqualified
            || audit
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
        // Droppable indirect `Box<T, Global>` candidates eligible for `unboxed_box_types` must
        // not freeze a boxed `$nativeBox.$b[$nativeBox.$o]` `NativeBody` before post-O `HeapPlan`
        // refresh settles `unboxed_box_types`. Defer them to Phase C (`lower/js/function.rs`),
        // which lowers `DropGlue(Box<T>)` against the final `HeapPlan` and lets `tail_call`
        // loopify recursive drops. Coinductive no-op drops (`return;`) are representation-neutral.
        if pointee_drop.is_some()
            && !coinductive_noop
            && cx.opts.is_optimized()
            && crate::analysis::heap::eligible_unboxed_box_ty(&interns.types, dropped, None)
                .is_some()
        {
            outcome.block.decisions.push(
                ReprChoice::Baseline(
                    "legality.unboxed-box-candidate deferred to final Phase C heap plan".to_owned(),
                )
                .into_decision(subject, "box", alternatives, items),
            );
            continue;
        }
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

fn ty_is_rc_str_key(types: &TypeTable, ty: TypeId) -> bool {
    types.get(ty).is_some_and(|k| {
        if !matches!(
            k.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        ) || k.allocator() != AllocatorIdentity::Global
            || k.abi() != NominalAbi::Rust
            || k.boundary() != PinnedBoundary::None
        {
            return false;
        }
        if let TypeKind::Adt { args, .. } = &k.kind {
            args.first()
                .and_then(|&t| types.get(types.peeled(t)))
                .is_some_and(|p| p.kind == TypeKind::Str)
        } else {
            false
        }
    })
}

fn ty_is_cow_str_key(types: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let Some(k) = types.get(ty) else {
        return false;
    };
    if !k.layout.is_sized()
        || k.layout.is_zst()
        || k.layout.has_own_drop()
        || !k.js.is_indirect
        || k.abi() != NominalAbi::Rust
        || k.boundary() != PinnedBoundary::None
        || k.tag_key().is_some()
    {
        return false;
    }
    if !matches!(
        types.enum_repr(ty),
        Some(
            EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false })
        )
    ) {
        return false;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &k.kind
    else {
        return false;
    };
    if variants.len() != 2 {
        return false;
    }
    let mut saw_borrowed = false;
    let mut saw_owned = false;
    for v in variants {
        let [f] = v.fields.as_slice() else {
            return false;
        };
        let Some(fdesc) = types.get(types.peeled(f.ty)) else {
            return false;
        };
        match interns.str(v.name) {
            Some("Borrowed") => {
                saw_borrowed = matches!(
                    fdesc.kind,
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    } if types.get(types.peeled(pointee)).is_some_and(|d| d.kind == TypeKind::Str)
                );
            }
            Some("Owned") => {
                saw_owned = fdesc.candidate() == RepresentationCandidate::String
                    && fdesc.allocator() == AllocatorIdentity::Global
                    && !fdesc.layout.has_own_drop();
            }
            Some(_) | None => return false,
        }
    }
    saw_borrowed && saw_owned
}

fn ty_is_thin_raw_ptr_key(types: &TypeTable, ty: TypeId) -> bool {
    types.get(ty).is_some_and(|k| {
        if let TypeKind::RawPointer { pointee, .. } = k.kind {
            matches!(
                types.pointer_form(ty),
                Some(PointerForm::Thin | PointerForm::Slot)
            ) && types
                .get(types.peeled(pointee))
                .is_some_and(|p| p.layout.is_sized() && p.layout.size().is_some())
        } else {
            false
        }
    })
}

fn resolve_collection_key_drop_glue(
    types: &TypeTable,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    cx: &ReprCx<'_>,
    live: &BTreeSet<JsName>,
    assumed_rcfree: &BTreeSet<TypeId>,
) -> Result<Option<JsName>, String> {
    let Some(desc) = types.get(map_ty) else {
        return Ok(None);
    };
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return Ok(None);
    };
    let Some(&k_ty) = args.first() else {
        return Ok(None);
    };
    if !ty_is_rc_str_key(types, k_ty) {
        return Ok(None);
    }
    let peeled_k = types.peeled(k_ty);
    if !cx.heap.fat_str()
        && matches!(
            kind,
            NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet
        )
        && (assumed_rcfree.contains(&k_ty) || assumed_rcfree.contains(&peeled_k))
    {
        return Ok(None);
    }
    if kind != NativeCollectionKind::StdHashMap
        || !cx.heap.is_native_rc_ty(types, k_ty)
        || cx.heap.fat_str()
    {
        return Err(
            "legality.unsupported-rc-str-key Rc<str> key requires StdHashMap + native_rc + non-fat &str"
                .to_owned(),
        );
    }
    let glue = cx
        .drop_glue
        .get(&k_ty)
        .or_else(|| cx.drop_glue.get(&peeled_k))
        .and_then(|g| live.get(g.as_str()).cloned());
    match glue {
        Some(g) => Ok(Some(g)),
        None => Err(decline_label(SemanticDecline::ElementDropRequired)),
    }
}

fn ty_is_owned_heap_key_leaf(
    types: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    allow_extended: bool,
) -> bool {
    if map::ty_is_simple_tagged_enum_key(types, interns, ty) {
        return true;
    }
    if allow_extended
        && (ty_is_rc_str_key(types, ty)
            || ty_is_cow_str_key(types, interns, ty)
            || ty_is_thin_raw_ptr_key(types, ty))
    {
        return true;
    }
    types.get(ty).is_some_and(|k| {
        if k.allocator() != AllocatorIdentity::Global || k.layout.has_own_drop() {
            return false;
        }
        if k.candidate() == RepresentationCandidate::String {
            return true;
        }
        if allow_extended && k.candidate() == RepresentationCandidate::Vec {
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
    allow_extended: bool,
    proofs: &MapProofs,
    assumed_rcfree: &BTreeSet<TypeId>,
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
                    if proofs.obj_id_raw_ptr == Some(ObjIdRawPtrMode::DirectObj)
                        && ty_is_thin_raw_ptr_key(&interns.types, k_ty)
                    {
                        return false;
                    }
                    if ty_is_rc_str_key(&interns.types, k_ty)
                        && (assumed_rcfree.contains(&k_ty)
                            || assumed_rcfree.contains(&interns.types.peeled(k_ty)))
                    {
                        return false;
                    }
                    if ty_is_owned_heap_key_leaf(&interns.types, interns, k_ty, allow_extended) {
                        return true;
                    }
                    if let Some(TypeKind::Tuple(elems)) = interns.types.get(k_ty).map(|d| &d.kind) {
                        if elems.len() == 2
                            && elems.iter().any(|&e| {
                                ty_is_owned_heap_key_leaf(&interns.types, interns, e, false)
                            })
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
        CollectionItemOp::Retain
            | CollectionItemOp::Basic(
                MapOp::Iter
                    | MapOp::IterMut
                    | MapOp::Keys
                    | MapOp::IntoIter
                    | MapOp::IntoKeys
                    | MapOp::GetKeyValue
                    | MapOp::RemoveEntry
            )
            | CollectionItemOp::HashAux(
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

fn btree_ext_op_needs_preserved_key(op: BTreeExtOp) -> bool {
    match op {
        BTreeExtOp::FirstKeyValue
        | BTreeExtOp::LastKeyValue
        | BTreeExtOp::PopFirst
        | BTreeExtOp::PopLast
        | BTreeExtOp::FirstEntry
        | BTreeExtOp::LastEntry
        | BTreeExtOp::IterMut
        | BTreeExtOp::IntoKeys
        | BTreeExtOp::Range
        | BTreeExtOp::RangeMut
        | BTreeExtOp::IterNext(
            BTreeExtIterFamily::IterMut
            | BTreeExtIterFamily::IntoKeys
            | BTreeExtIterFamily::Range
            | BTreeExtIterFamily::RangeMut,
        )
        | BTreeExtOp::IterNextBack(
            BTreeExtIterFamily::IterMut
            | BTreeExtIterFamily::IntoKeys
            | BTreeExtIterFamily::Range
            | BTreeExtIterFamily::RangeMut,
        )
        | BTreeExtOp::IterDrop(BTreeExtIterFamily::IntoKeys) => true,
        BTreeExtOp::ValuesMut
        | BTreeExtOp::IntoValues
        | BTreeExtOp::IterNext(BTreeExtIterFamily::ValuesMut | BTreeExtIterFamily::IntoValues)
        | BTreeExtOp::IterNextBack(
            BTreeExtIterFamily::ValuesMut | BTreeExtIterFamily::IntoValues,
        )
        | BTreeExtOp::IterSizeHint(_)
        | BTreeExtOp::IterLen(_)
        | BTreeExtOp::IterClone(_)
        | BTreeExtOp::IterDefault(_)
        | BTreeExtOp::IterDrop(
            BTreeExtIterFamily::IterMut
            | BTreeExtIterFamily::ValuesMut
            | BTreeExtIterFamily::IntoValues
            | BTreeExtIterFamily::Range
            | BTreeExtIterFamily::RangeMut,
        ) => false,
    }
}

struct ValidatedMapRewrites {
    bodies: Vec<(JsName, NativeBody)>,
    ssa_bodies: Vec<(JsName, VerifiedFunc<PreAbi>)>,
    noop_drops: Vec<JsName>,
    inline_ops: Vec<(JsName, MapInlineOp)>,
    storage: MapStorage,
    cfg: MapLowerConfig,
    hybrid_btree: bool,
    discarding_hasher_callees: Vec<(JsName, usize)>,
    exact_body_deps: BTreeSet<JsName>,
}

fn op_yields_collection_value_ref(kind: NativeCollectionKind, op: CollectionItemOp) -> bool {
    match op {
        CollectionItemOp::BTreeOrdered(std_op) => op_yields_value_ref(std_op),
        CollectionItemOp::BTreeExt(
            BTreeExtOp::FirstKeyValue
            | BTreeExtOp::LastKeyValue
            | BTreeExtOp::FirstEntry
            | BTreeExtOp::LastEntry
            | BTreeExtOp::IterMut
            | BTreeExtOp::ValuesMut
            | BTreeExtOp::Range
            | BTreeExtOp::RangeMut
            | BTreeExtOp::IterNext(
                BTreeExtIterFamily::IterMut
                | BTreeExtIterFamily::ValuesMut
                | BTreeExtIterFamily::Range
                | BTreeExtIterFamily::RangeMut,
            )
            | BTreeExtOp::IterNextBack(
                BTreeExtIterFamily::IterMut
                | BTreeExtIterFamily::ValuesMut
                | BTreeExtIterFamily::Range
                | BTreeExtIterFamily::RangeMut,
            ),
        ) => true,
        CollectionItemOp::BTreeExt(
            BTreeExtOp::PopFirst
            | BTreeExtOp::PopLast
            | BTreeExtOp::IntoKeys
            | BTreeExtOp::IntoValues
            | BTreeExtOp::IterNext(BTreeExtIterFamily::IntoKeys | BTreeExtIterFamily::IntoValues)
            | BTreeExtOp::IterNextBack(BTreeExtIterFamily::IntoKeys | BTreeExtIterFamily::IntoValues)
            | BTreeExtOp::IterSizeHint(_)
            | BTreeExtOp::IterLen(_)
            | BTreeExtOp::IterClone(_)
            | BTreeExtOp::IterDefault(_)
            | BTreeExtOp::IterDrop(_),
        ) => false,
        CollectionItemOp::Retain
        | CollectionItemOp::Basic(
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
            | MapOp::FromIter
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

fn collection_op_has_mut_handle(kind: NativeCollectionKind, op: CollectionItemOp) -> bool {
    matches!(
        op,
        CollectionItemOp::Basic(MapOp::IterMut | MapOp::ValuesMut)
            | CollectionItemOp::BTreeExt(
                BTreeExtOp::FirstEntry
                    | BTreeExtOp::LastEntry
                    | BTreeExtOp::IterMut
                    | BTreeExtOp::ValuesMut
                    | BTreeExtOp::RangeMut
                    | BTreeExtOp::IterNext(
                        BTreeExtIterFamily::IterMut
                            | BTreeExtIterFamily::ValuesMut
                            | BTreeExtIterFamily::RangeMut,
                    )
                    | BTreeExtOp::IterNextBack(
                        BTreeExtIterFamily::IterMut
                            | BTreeExtIterFamily::ValuesMut
                            | BTreeExtIterFamily::RangeMut,
                    ),
            )
            | CollectionItemOp::HashAux(HashAuxOp::IterNext(
                HashIterFamily::MapIterMut
                    | HashIterFamily::MapValuesMut
                    | HashIterFamily::HostIterMut,
            ))
    ) || (op == CollectionItemOp::Retain && kind != NativeCollectionKind::StdHashSet)
}

fn collection_op_is_host_iter(op: CollectionItemOp) -> bool {
    matches!(
        op,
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
}

fn compute_group_iter_mode(
    table: &BTreeMap<JsName, LinkItem>,
    kind: NativeCollectionKind,
    group: &BTreeSet<TypeId>,
    items_for_group: &[JsName],
    index: &CollectionIndex,
    audit: &TypeAudit,
) -> JsMapIterMode {
    let supported_map_items = &index.supported_map_items;
    let mut reachable_iter_mask: u16 = 0;
    let mut snapshot_mask: u16 = 0;
    let mut group_iter_ty_to_family: BTreeMap<TypeId, HashIterFamily> = BTreeMap::new();
    for name in items_for_group {
        let Some(info) = supported_map_items.get(name) else {
            continue;
        };
        let fam_opt = match info.op {
            CollectionItemOp::Basic(map_op) => HashIterFamily::for_map_op(kind, map_op),
            CollectionItemOp::HashAux(aux_op) => match aux_op {
                HashAuxOp::IterNext(f)
                | HashAuxOp::IterSizeHint(f)
                | HashAuxOp::IterLen(f)
                | HashAuxOp::IterClone(f)
                | HashAuxOp::IterDefault(f)
                | HashAuxOp::IterDrop(f) => Some(f),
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
                | HashAuxOp::VacantDrop => None,
            },
            CollectionItemOp::BTreeOrdered(_)
            | CollectionItemOp::BTreeExt(_)
            | CollectionItemOp::Retain => None,
        };
        if let Some(fam) = fam_opt {
            reachable_iter_mask |= fam.bit();
            if matches!(info.op, CollectionItemOp::HashAux(HashAuxOp::IterClone(_))) {
                snapshot_mask |= fam.bit();
            }
            if let Some(aux_ty) = info.aux_ty {
                group_iter_ty_to_family.insert(aux_ty, fam);
            } else if let Some(ret_ty) = table
                .get(name)
                .and_then(|it| it.jir.fn_signature())
                .map(|s| s.result)
            {
                group_iter_ty_to_family.insert(ret_ty, fam);
            }
        }
    }
    for &copied_ty in &audit.copied_iter_types {
        if let Some(&fam) = group_iter_ty_to_family.get(&copied_ty) {
            snapshot_mask |= fam.bit();
        } else if index
            .iter_to_maps
            .get(&copied_ty)
            .is_some_and(|owners| owners.iter().any(|m| group.contains(m)))
        {
            // Fail closed to full snapshot if an active copied iterator owned by this group
            // could not be mapped to a specific `HashIterFamily`.
            return JsMapIterMode::Snapshot;
        }
    }
    if snapshot_mask == 0 {
        JsMapIterMode::Live
    } else if (reachable_iter_mask & !snapshot_mask) == 0 {
        JsMapIterMode::Snapshot
    } else {
        JsMapIterMode::PerFamily(snapshot_mask)
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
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
    assumed_rcfree: &BTreeSet<TypeId>,
) -> (MapStorage, MapLowerConfig, JsMapIterMode) {
    let default_proofs = MapProofs::default();
    let proofs_for = |m: TypeId| map_proofs.get(&m).unwrap_or(&default_proofs);
    let supported_map_items = &index.supported_map_items;
    let into_iter_drop_glues = &index.into_iter_drop_glues;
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
    let needs_key = match kind {
        NativeCollectionKind::BTreeMap => items_for_group.iter().any(|name| {
            into_iter_drop_glues.contains(name)
                || supported_map_items.get(name).is_some_and(|info| {
                    matches!(info.op, CollectionItemOp::BTreeOrdered(op) if op_needs_preserved_key(op))
                        || matches!(info.op, CollectionItemOp::BTreeExt(op) if btree_ext_op_needs_preserved_key(op))
                        || hash_op_needs_preserved_key(info.op)
                })
        }),
        NativeCollectionKind::StdHashMap => items_for_group.iter().any(|name| {
            supported_map_items
                .get(name)
                .is_some_and(|info| hash_op_needs_preserved_key(info.op))
        }),
        NativeCollectionKind::StdHashSet => items_for_group.iter().any(|name| {
            supported_map_items.get(name).is_some_and(|info| {
                matches!(
                    info.op,
                    CollectionItemOp::Retain
                        | CollectionItemOp::Basic(MapOp::Iter | MapOp::IntoIter)
                        | CollectionItemOp::HashAux(HashAuxOp::IterNext(
                            HashIterFamily::SetIter | HashIterFamily::SetIntoIter
                        ))
                )
            })
        }),
        NativeCollectionKind::HostHashMap => false,
    };
    let has_key_drop_glue = group.iter().any(|m| {
        index
            .maps
            .get(m)
            .and_then(MapPlanEntry::active_key_drop_glue)
            .is_some()
    });
    let preserve_key = has_key_drop_glue
        || (needs_key
            && match kind {
                // `StdHashSet<String>` stays on pure JS `Set<string>` whenever
                // `string_key_cap_unobserved` holds; when `&String` escapes/is identity-observed
                // or `String::capacity()` is observed, preserve the exact `String` object in a JS
                // `Map<string, String>` so `SetIter`/`SetIntoIter`/`Retain` are 100% sound.
                NativeCollectionKind::StdHashSet => {
                    !is_str_pair
                        && group.iter().any(|&m| {
                            !proofs_for(m).string_key_cap_unobserved
                                && map_has_owned_heap_key(
                                    table,
                                    m,
                                    items_for_group,
                                    false,
                                    proofs_for(m),
                                    assumed_rcfree,
                                )
                        })
                }
                NativeCollectionKind::BTreeMap
                | NativeCollectionKind::StdHashMap
                | NativeCollectionKind::HostHashMap => group.iter().any(|&m| {
                    map_has_owned_heap_key(
                        table,
                        m,
                        items_for_group,
                        kind == NativeCollectionKind::StdHashMap,
                        proofs_for(m),
                        assumed_rcfree,
                    )
                }),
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
    let has_entry = items_for_group.iter().any(|name| {
        supported_map_items
            .get(name)
            .is_some_and(|info| info.op == CollectionItemOp::Basic(MapOp::Entry))
    });
    let has_mut_handle = group.iter().any(|m| audit.maps_with_mut_handle.contains(m))
        || items_for_group.iter().any(|name| {
            supported_map_items
                .get(name)
                .is_some_and(|info| collection_op_has_mut_handle(kind, info.op))
        });
    let iter_mode = compute_group_iter_mode(table, kind, group, items_for_group, index, audit);
    let has_host_iter = kind == NativeCollectionKind::HostHashMap
        && items_for_group.iter().any(|name| {
            supported_map_items
                .get(name)
                .is_some_and(|info| collection_op_is_host_iter(info.op))
        });
    let get_identity = group
        .iter()
        .any(|m| audit.maps_with_get_identity.contains(m));
    let any_inlined_raw_map = group
        .iter()
        .any(|m| audit.maps_with_inlined_raw_map.contains(m));
    // `BTreeMap` ordered snapshot iterators decline `UnboxedDirect` on `Iter`/`Values`, while
    // `StdHashMap` and `HostHashMap` lower shared-ref iterators (`HostIter`/`MapIter`/`MapValues`)
    // and `GetKeyValue` directly under `UnboxedDirect` once `audit.maps_with_get_identity` proves
    // `&V` address identity is never observed (mutable value-ref ops stay gated by `!has_mut_handle`).
    //
    // Fail-closed anti-`Object.defineProperty` safety net: when a direct non-ZST map has live
    // `Entry` or `GetMut` operations, ONLY promote to `UnboxedDirect` if `Entry` scalarizes in
    // Phase C (`entry_unboxed_scalarization_supported` + `val_ty_supports_unboxed_mut_ref`) and
    // `GetMut` lifts to SSA `OpKind::NativeMap` (`get_mut_unboxed_ssa_supported` +
    // `val_ty_supports_unboxed_mut_ref`). Otherwise keep `BoxedSlot` (`[v]` 1-element array).
    let direct_unboxed_ok = || {
        !preserve_key
            && !has_mut_handle
            && !get_identity
            && !(kind == NativeCollectionKind::BTreeMap && (has_value_ref_iter || has_entry))
            && group.iter().all(|&m| {
                sample_interns_for(m).is_some_and(|interns| {
                    map::collection_value_ty(&interns.types, kind, m).is_some_and(|raw_v_ty| {
                        let peeled = interns.types.peeled(raw_v_ty);
                        interns.types.get(peeled).is_some_and(|d| {
                            let direct_non_zst = !d.js.is_indirect && !d.layout.is_zst();
                            let entry_safe = !has_entry
                                || !direct_non_zst
                                || (map::val_ty_supports_unboxed_mut_ref(&interns.types, raw_v_ty)
                                    && map::entry_unboxed_scalarization_supported(
                                        &interns.types,
                                        interns,
                                        kind,
                                        m,
                                        map_cfg,
                                        cx.heap.native_string_enabled(),
                                        cx.heap.native_vec_enabled(),
                                        cx.heap.utf16_str_enabled(),
                                        assumed_rcfree,
                                        proofs_for(m),
                                    ));
                            let get_mut_safe = !has_get_mut
                                || !direct_non_zst
                                || map::get_mut_unboxed_ssa_supported(
                                    &interns.types,
                                    interns,
                                    kind,
                                    m,
                                    map_cfg,
                                    assumed_rcfree,
                                    proofs_for(m),
                                );
                            (!d.js.is_indirect || !has_get_mut)
                                && entry_safe
                                && get_mut_safe
                                && map::value_is_provably_non_undefined_with_indirect(
                                    &interns.types,
                                    raw_v_ty,
                                    str_repr,
                                    d.js.is_indirect,
                                )
                        })
                    })
                })
            })
    };
    if is_str_pair {
        // `NestedStrMap` lowers via `NativeBody` (not SSA `OpKind::NativeMap`), so any reachable
        // `GetMut` or `Entry` requires boxed `[v]` slots to hand out `&mut V`.
        let unboxed_values = !has_get_mut && !has_entry && direct_unboxed_ok();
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
        let values = if unboxed_values {
            JsMapValueMode::UnboxedDirect
        } else {
            JsMapValueMode::BoxedSlot
        };
        // String-keyed `StdHashSet` stays on pure JS `Set` (never promoted to `Object.create(null)`
        // dict mode at `size >= 32`): `Set.prototype.has` hashes V8 `SlicedString`s directly
        // without forcing `String::Internalize` into the global string table.
        let is_adaptive_str = !has_key_drop_glue
            && kind == NativeCollectionKind::StdHashMap
            && group.iter().all(|&m| {
                sample_interns_for(m).is_some_and(|interns| {
                    let Some(desc) = interns.types.get(m) else {
                        return false;
                    };
                    let TypeKind::Adt { args, .. } = &desc.kind else {
                        return false;
                    };
                    let Some(&raw_k) = args.first() else {
                        return false;
                    };
                    let k_ty = proofs_for(m)
                        .newtype_key
                        .as_ref()
                        .filter(|nt| nt.outer_ty == raw_k)
                        .map_or(raw_k, |nt| nt.inner_ty);
                    map::key_ty_is_adaptive_str(&interns.types, interns, k_ty)
                })
            });
        if is_adaptive_str {
            MapStorage::AdaptiveStrMap {
                values,
                iter: iter_mode,
            }
        } else {
            MapStorage::JsMap {
                values,
                iter: iter_mode,
            }
        }
    };
    (storage, map_cfg, iter_mode)
}

fn is_pure_bitwise_copy_clone_fn(
    table: &BTreeMap<JsName, LinkItem>,
    fn_name: &JsName,
    v_peeled: TypeId,
) -> bool {
    let Some((b, ci)) = table.get(fn_name).and_then(|it| {
        let b = it.jir.body()?.as_fn()?;
        let ci = it.jir.interns()?;
        Some((b, ci))
    }) else {
        return false;
    };
    if b.blocks.len() != 1 || b.blocks[BlockId(0)].terminator != Terminator::Return {
        return false;
    }
    // Track locals provably holding either bitwise `Copy(*_1)` (of `v_peeled`) or `Copy((*_1).i)`
    // (one field of `v_peeled`), so `_0 = Copy(*_1)`, `_t = Copy(*_1); _0 = Move(_t)`, and pure
    // field-by-field `Copy` struct aggregates (`_0 = Aggregate([Copy((*_1).0), Copy((*_1).1), ...])`)
    // all verify as pure bitwise `Copy` clones.
    let mut whole_copies: BTreeSet<LocalId> = BTreeSet::new();
    let mut field_copies: BTreeMap<LocalId, u32> = BTreeMap::new();
    let mut wrote_ret = false;
    let is_deref_arg1 = |p: &mires_object::jir::semantic::Place| -> bool {
        p.local == LocalId(1) && p.projection.as_slice() == [Projection::Deref]
    };
    let field_idx_of_arg1 = |p: &mires_object::jir::semantic::Place| -> Option<u32> {
        if p.local != LocalId(1) {
            return None;
        }
        match p.projection.as_slice() {
            [Projection::Deref, Projection::Field { field, .. }] => Some(field.as_u32()),
            _ => None,
        }
    };
    let expected_field_count = ci.types.struct_fields(v_peeled).map(<[_]>::len);
    for s in &b.blocks[BlockId(0)].statements {
        match &s.kind {
            StatementKind::StorageLive(_) | StatementKind::StorageDead(_) | StatementKind::Nop => {}
            StatementKind::Assign { destination, value } if destination.projection.is_empty() => {
                let dst = destination.local;
                let ok = match value {
                    Rvalue::Use(Operand {
                        kind: OperandKind::Copy(p),
                        ty,
                    }) if is_deref_arg1(p) && ci.types.peeled(*ty) == v_peeled => {
                        whole_copies.insert(dst);
                        true
                    }
                    Rvalue::Use(Operand {
                        kind: OperandKind::Copy(p) | OperandKind::Move(p),
                        ty,
                    }) if p.projection.is_empty()
                        && whole_copies.contains(&p.local)
                        && ci.types.peeled(*ty) == v_peeled =>
                    {
                        whole_copies.insert(dst);
                        true
                    }
                    Rvalue::Use(Operand {
                        kind: OperandKind::Copy(p),
                        ..
                    }) => {
                        if let Some(fi) = field_idx_of_arg1(p) {
                            field_copies.insert(dst, fi);
                            true
                        } else {
                            false
                        }
                    }
                    Rvalue::Aggregate {
                        kind:
                            mires_object::jir::semantic::AggregateKind::Adt {
                                variant: mires_object::jir::types::VariantIdx(0),
                                active_field: None,
                                ..
                            },
                        result,
                        operands,
                    } if ci.types.peeled(*result) == v_peeled
                        && expected_field_count == Some(operands.len()) =>
                    {
                        let all_fields_copy =
                            operands.iter().enumerate().all(|(idx, op)| match &op.kind {
                                OperandKind::Copy(p) => field_idx_of_arg1(p) == Some(idx as u32),
                                OperandKind::Move(p) if p.projection.is_empty() => {
                                    field_copies.get(&p.local) == Some(&(idx as u32))
                                }
                                OperandKind::Move(_)
                                | OperandKind::Constant(_)
                                | OperandKind::RuntimeCheck(_) => false,
                            });
                        if all_fields_copy {
                            whole_copies.insert(dst);
                        }
                        all_fields_copy
                    }
                    Rvalue::Use(_)
                    | Rvalue::Repeat { .. }
                    | Rvalue::Reference { .. }
                    | Rvalue::RawPointer { .. }
                    | Rvalue::Cast { .. }
                    | Rvalue::Binary { .. }
                    | Rvalue::Unary { .. }
                    | Rvalue::Discriminant(_)
                    | Rvalue::Aggregate { .. }
                    | Rvalue::CopyForDeref(_)
                    | Rvalue::WrapUnsafeBinder(_)
                    | Rvalue::Reborrow { .. } => false,
                };
                if !ok {
                    return false;
                }
                if dst == LocalId(0) && whole_copies.contains(&LocalId(0)) {
                    wrote_ret = true;
                }
            }
            StatementKind::Assign { .. }
            | StatementKind::SetDiscriminant { .. }
            | StatementKind::Assume(_)
            | StatementKind::CopyNonOverlapping { .. } => return false,
        }
    }
    wrote_ret
}

fn resolve_native_rc_value_clone_plan(
    types: &TypeTable,
    interns: &Interns,
    raw_v_ty: TypeId,
    v_peeled: TypeId,
    val_is_indirect: bool,
    cx: &ReprCx<'_>,
) -> Option<ValueClonePlan> {
    if !crate::analysis::heap::is_global_rc_or_arc_ty(types, raw_v_ty)
        || !cx.heap.is_native_rc_ty(types, raw_v_ty)
    {
        return None;
    }
    let raw_v_desc = types.get(raw_v_ty)?;
    let TypeKind::Adt { args, .. } = &raw_v_desc.kind else {
        return None;
    };
    let pointee_ty = *args.first()?;
    let pointee_desc = types.get(pointee_ty)?;
    let is_fat = if pointee_desc.layout.is_sized() {
        false
    } else if matches!(
        &pointee_desc.kind,
        TypeKind::Slice(_) | TypeKind::Str | TypeKind::Dynamic { .. }
    ) {
        true
    } else {
        return None;
    };
    let ptr_field = types
        .struct_fields(v_peeled)
        .and_then(|fields| {
            fields.iter().find_map(|f| {
                if types.is_zst(f.ty) {
                    return None;
                }
                match f.key {
                    FieldKey::Name(sym) => interns.str(sym).map(str::to_owned),
                    FieldKey::Index(i) => Some(i.to_string()),
                    FieldKey::Transparent => None,
                }
            })
        })
        .unwrap_or_else(|| "ptr".to_owned());
    Some(ValueClonePlan::NativeRc {
        val_is_indirect,
        ptr_field,
        is_fat,
    })
}

/// Resolves how `MapOp::Clone` clones non-trivial map values `V` when `classify_clone_val`'s
/// built-in `Zst` / `DirectCopy` / `NativeString` fast paths do not apply.
///
/// Always fails closed (`None`) when no unique live non-dead-hook `<V as Clone>::clone` callee
/// (or eligible `NativeRc` / MIR-witnessed `Copy` shallow-copy carrier) can be proven from the
/// collection's own `Clone` body.
pub(super) fn resolve_value_clone_plan(
    item: &LinkItem,
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    cx: &ReprCx<'_>,
) -> Option<ValueClonePlan> {
    let mut ignored_deps = BTreeSet::new();
    resolve_value_clone_plan_with_deps(item, table, live, kind, map_ty, cx, &mut ignored_deps)
}

#[expect(
    clippy::too_many_lines,
    reason = "BFS over collection Clone MIR collects value Clone callees, bitwise Copy witnesses, and exact body deps"
)]
pub(super) fn resolve_value_clone_plan_with_deps(
    item: &LinkItem,
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    cx: &ReprCx<'_>,
    exact_body_deps: &mut BTreeSet<JsName>,
) -> Option<ValueClonePlan> {
    let interns = item.jir.interns()?;
    let types = &interns.types;
    let raw_v_ty = map::collection_value_ty(types, kind, map_ty)?;
    let raw_v_desc = types.get(raw_v_ty)?;
    let v_peeled = types.peeled(raw_v_ty);
    let v_desc = types.get(v_peeled)?;
    // Inspect UNPEELED `raw_v_desc` before treating ZSTs, primitives, `&str`, or `String` as
    // trivially copyable/clonable: a user ZST struct (`struct Probe;`) or transparent wrapper
    // (`#[repr(transparent)] struct Probe(u32);`) can define a custom `impl Clone` with
    // observable side effects or value transformation.
    let is_builtin_unit = matches!(&raw_v_desc.kind, TypeKind::Tuple(elems) if elems.is_empty());
    if is_builtin_unit {
        return None;
    }
    let is_direct_copy = !raw_v_desc.js.is_indirect
        && (matches!(
            raw_v_desc.kind,
            TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Float(_)
        ) || (!cx.heap.fat_str()
            && matches!(
                raw_v_desc.kind,
                TypeKind::Reference {
                    pointee,
                    mutable: false,
                } if types
                    .get(types.peeled(pointee))
                    .is_some_and(|d| d.kind == TypeKind::Str)
            )));
    if is_direct_copy {
        return None;
    }
    if raw_v_desc.js.is_indirect
        && raw_v_desc.candidate() == RepresentationCandidate::String
        && raw_v_desc.allocator() == AllocatorIdentity::Global
        && !raw_v_desc.layout.has_own_drop()
        && cx.heap.native_string_enabled()
        && !cx.heap.fat_str()
    {
        return None;
    }
    let val_is_indirect = v_desc.js.is_indirect;
    let map_crate_id = match types.get(map_ty).map(|d| &d.kind) {
        Some(TypeKind::Adt { def, .. }) => Some(def.crate_id),
        _ => None,
    };

    let mut found_clones: BTreeSet<JsName> = BTreeSet::new();
    let mut visited: BTreeSet<JsName> = BTreeSet::new();
    let mut queue: std::collections::VecDeque<(&LinkItem, u8)> = std::collections::VecDeque::new();
    let mut saw_bitwise_copy_of_v = false;
    let ty_mentions_v = |t_tbl: &TypeTable, ty: TypeId| -> bool {
        let p = t_tbl.peeled(ty);
        if p == v_peeled {
            return true;
        }
        match t_tbl.get(p).map(|d| &d.kind) {
            Some(
                TypeKind::Reference { pointee, .. }
                | TypeKind::RawPointer { pointee, .. }
                | TypeKind::Slice(pointee)
                | TypeKind::Array {
                    element: pointee, ..
                },
            ) => {
                let pt = t_tbl.peeled(*pointee);
                pt == v_peeled
                    || matches!(
                        t_tbl.get(pt).map(|d| &d.kind),
                        Some(TypeKind::Slice(e)) if t_tbl.peeled(*e) == v_peeled
                    )
                    || matches!(
                        t_tbl.get(pt).map(|d| &d.kind),
                        Some(TypeKind::Adt { args, .. })
                            if args.first().is_some_and(|&a| t_tbl.peeled(a) == v_peeled)
                    )
            }
            Some(TypeKind::Adt { args, .. }) => {
                args.first().is_some_and(|&a| t_tbl.peeled(a) == v_peeled)
            }
            _ => false,
        }
    };
    let ptr_pointee_is_v = |t_tbl: &TypeTable, ty: TypeId| -> bool {
        match t_tbl.get(t_tbl.peeled(ty)).map(|d| &d.kind) {
            Some(TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. }) => {
                t_tbl.peeled(*pointee) == v_peeled
            }
            _ => false,
        }
    };
    let is_std_vec_or_slice_path =
        |crate_name: &str, path: &str, sem: Option<BodySemantic>| -> bool {
            matches!(
                sem,
                Some(BodySemantic::Standard(
                    StandardOperation::VecClone
                        | StandardOperation::SliceToVec
                        | StandardOperation::SliceCopyFromSlice
                ))
            ) || path.contains("alloc::vec::")
                || path.contains("alloc::slice::")
                || path.contains("core::slice::")
                || (matches!(crate_name, "alloc" | "core" | "std")
                    && (path.contains("vec::")
                        || path.contains("slice::")
                        || path.contains("ConvertVec")
                        || path.contains("SpecFromElem")
                        || path.contains("SpecExtend")
                        || path.contains("to_vec")))
        };
    queue.push_back((item, 0));
    while let Some((cur_item, depth)) = queue.pop_front() {
        let (Some(fn_body), Some(cur_interns)) = (
            cur_item
                .jir
                .body()
                .and_then(mires_object::jir::semantic::Body::as_fn),
            cur_item.jir.interns(),
        ) else {
            return None;
        };
        let cur_types = &cur_interns.types;
        let (cur_crate_name, cur_path) = semantic_ops::item_origin_info(cur_item, cur_interns);
        let cur_is_v_vec_or_slice_helper =
            is_std_vec_or_slice_path(cur_crate_name, cur_path, cur_item.jir.semantic())
                && fn_body
                    .signature
                    .arguments
                    .iter()
                    .chain(std::iter::once(&fn_body.signature.result))
                    .any(|&t| ty_mentions_v(cur_types, t));
        for block in &fn_body.blocks {
            if !block.cleanup {
                for stmt in &block.statements {
                    match &stmt.kind {
                        StatementKind::CopyNonOverlapping {
                            source,
                            destination,
                            ..
                        } => {
                            if ptr_pointee_is_v(cur_types, source.ty)
                                || ptr_pointee_is_v(cur_types, destination.ty)
                                || cur_is_v_vec_or_slice_helper
                            {
                                saw_bitwise_copy_of_v = true;
                            }
                        }
                        StatementKind::Assign {
                            value:
                                Rvalue::Use(Operand {
                                    kind: OperandKind::Copy(_),
                                    ty,
                                }),
                            ..
                        } if cur_types.peeled(*ty) == v_peeled => {
                            saw_bitwise_copy_of_v = true;
                        }
                        StatementKind::Assign { .. }
                        | StatementKind::SetDiscriminant { .. }
                        | StatementKind::StorageLive(_)
                        | StatementKind::StorageDead(_)
                        | StatementKind::Assume(_)
                        | StatementKind::Nop => {}
                    }
                }
            }
            let Terminator::Call(call) = &block.terminator else {
                continue;
            };
            if !block.cleanup
                && call.arguments.iter().any(|arg| {
                    matches!(arg.kind, OperandKind::Copy(_)) && cur_types.peeled(arg.ty) == v_peeled
                })
            {
                saw_bitwise_copy_of_v = true;
            }
            if let Callee::Intrinsic {
                name: intr_sym,
                types: intr_tys,
                ..
            } = &call.callee
            {
                if !block.cleanup
                    && cur_interns
                        .str(*intr_sym)
                        .is_some_and(|s| s.contains("copy_nonoverlapping"))
                    && (intr_tys.iter().any(|&t| cur_types.peeled(t) == v_peeled)
                        || call.arguments.iter().any(|arg| {
                            ptr_pointee_is_v(cur_types, arg.ty) || ty_mentions_v(cur_types, arg.ty)
                        })
                        || cur_is_v_vec_or_slice_helper)
                {
                    saw_bitwise_copy_of_v = true;
                }
                continue;
            }
            let Callee::Direct(callee_ref) = &call.callee else {
                continue;
            };
            let Some(callee_str) = cur_interns.str(callee_ref.link_name) else {
                continue;
            };
            let callee_name = JsName::new(callee_str.to_owned());
            let Some(callee_item) = table.get(&callee_name) else {
                continue;
            };
            let Some(callee_interns) = callee_item.jir.interns() else {
                continue;
            };
            let Some(callee_sig) = callee_item.jir.fn_signature() else {
                continue;
            };
            let callee_types = &callee_interns.types;
            let (callee_crate_name, callee_path) =
                semantic_ops::item_origin_info(callee_item, callee_interns);
            if !block.cleanup
                && (callee_path.contains("copy_nonoverlapping")
                    || callee_path.contains("copy_to_nonoverlapping")
                    || callee_path.contains("copy_from_nonoverlapping")
                    || callee_path.contains("copy_from_slice")
                    || matches!(
                        call.semantic,
                        CallSemantic::Standard(StandardOperation::SliceCopyFromSlice)
                    ))
                && (call.arguments.iter().any(|arg| {
                    ptr_pointee_is_v(cur_types, arg.ty) || ty_mentions_v(cur_types, arg.ty)
                }) || cur_is_v_vec_or_slice_helper)
            {
                saw_bitwise_copy_of_v = true;
            }
            let is_clone_sig = callee_sig.arguments.len() == 1
                && callee_sig.abi.parameters == 1
                && callee_sig.abi.spread.is_none()
                && !callee_sig.abi.caller_location
                && callee_types.peeled(callee_sig.result) == v_peeled
                && callee_types
                    .get(callee_types.peeled(callee_sig.arguments[0]))
                    .is_some_and(|d| {
                        matches!(
                            d.kind,
                            TypeKind::Reference {
                                pointee,
                                mutable: false,
                            } if callee_types.peeled(pointee) == v_peeled
                        )
                    });
            let is_clone_item = is_clone_sig
                && (callee_path.contains("Clone>::clone")
                    || matches!(
                        callee_item.jir.semantic(),
                        Some(BodySemantic::Standard(
                            StandardOperation::RcClone | StandardOperation::VecClone
                        ))
                    ));
            if is_clone_item {
                if live.contains(&callee_name)
                    && !crate::analysis::heap::is_dead_native_hook_item(cx.heap, callee_item)
                {
                    found_clones.insert(callee_name);
                }
                continue;
            }
            if depth >= 12 || !visited.insert(callee_name.clone()) {
                continue;
            }
            let callee_crate = callee_item
                .jir
                .body_item_id()
                .map(|id| id.definition.crate_id);
            let callee_mentions_v = callee_sig
                .arguments
                .iter()
                .chain(std::iter::once(&callee_sig.result))
                .any(|&t| ty_mentions_v(callee_types, t));
            let is_internal_helper = callee_crate == map_crate_id
                || callee_path.contains("hash_map::")
                || callee_path.contains("hashbrown::")
                || callee_path.contains("btree::")
                || callee_path.contains("MapEntry")
                || callee_path.contains("Clone>::clone")
                || callee_path.contains("Clone>::clone_from")
                || (callee_mentions_v
                    && is_std_vec_or_slice_path(
                        callee_crate_name,
                        callee_path,
                        callee_item.jir.semantic(),
                    ));
            if is_internal_helper {
                queue.push_back((callee_item, depth + 1));
            }
        }
    }
    if found_clones.len() == 1 {
        let fn_name = found_clones.into_iter().next()?;
        exact_body_deps.insert(item.name.clone());
        exact_body_deps.extend(visited);
        exact_body_deps.insert(fn_name.clone());
        // If `<V as Clone>::clone` is a trivial 1-block pure `Copy(*_1)` body (e.g. derived
        // `Copy` struct whose `Clone::clone` was not inlined), emit direct inline shallow copy
        // rather than an indirect call per map entry.
        if let Some(plan) =
            map::classify_shallow_copy_plan(types, interns, v_peeled, cx.heap.fat_str())
        {
            if is_pure_bitwise_copy_clone_fn(table, &fn_name, v_peeled) {
                return Some(ValueClonePlan::ShallowCopy(plan));
            }
        }
        return Some(ValueClonePlan::CallFn {
            fn_name,
            val_is_indirect,
        });
    }
    if !found_clones.is_empty() {
        return None;
    }

    if saw_bitwise_copy_of_v {
        if let Some(plan) =
            map::classify_shallow_copy_plan(types, interns, v_peeled, cx.heap.fat_str())
        {
            exact_body_deps.insert(item.name.clone());
            exact_body_deps.extend(visited);
            return Some(ValueClonePlan::ShallowCopy(plan));
        }
    }

    resolve_native_rc_value_clone_plan(types, interns, raw_v_ty, v_peeled, val_is_indirect, cx)
}

struct GroupRewriteParams<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    kind: NativeCollectionKind,
    canon_map_ty: TypeId,
    group: &'a BTreeSet<TypeId>,
    element_glue: Option<&'a JsName>,
    key_drop_glue: Option<&'a JsName>,
    storage: MapStorage,
    map_cfg: MapLowerConfig,
    btree_backend: BTreeBackend,
    core_crate_id: Option<u64>,
    map_proofs: &'a BTreeMap<TypeId, MapProofs>,
    cx: &'a ReprCx<'a>,
    assumed_rcfree: &'a BTreeSet<TypeId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RetainCallAbi {
    Positional,
    Tuple,
}

/// Pure, side-effect-free scalar predicate expression over a collection key `K` and read-only
/// closure captures (`$native1`), extracted from either a non-inlined `FnMut::call_mut` closure
/// body or a rustc-inlined `HashMap::retain` / `HashSet::retain` MIR loop.
#[derive(Clone, Debug, PartialEq)]
enum InlinedRetainExpr {
    /// Unboxed 8/16/32-bit integer / `char` / `bool` key read directly from the collection slot.
    Key,
    /// Closure value (`$native1`).
    ClosureArg,
    /// Field projection off a closure struct/tuple capture.
    ClosureField {
        base: Box<Self>,
        prop: Option<String>,
        index: u32,
        is_tuple: bool,
    },
    /// Immutable dereference of a `{ $b, $o }` slot reference captured by the closure (`&u32`, etc.).
    DerefSlot(Box<Self>),
    ConstNum(f64),
    ConstBool(bool),
    Binary {
        op: BinOp,
        l: Box<Self>,
        r: Box<Self>,
        unsigned_u32: bool,
        signed_i32: bool,
    },
    Not(Box<Self>),
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
}

enum RetainPredicate {
    Call {
        call_mut: JsName,
        call_abi: RetainCallAbi,
    },
    Inline(InlinedRetainExpr),
}

pub(super) struct RetainPlan {
    pred: RetainPredicate,
    /// Non-inlined `FnMut::call_mut` closure item inspected to synthesize or call `pred`, if any.
    inspected_callee: Option<JsName>,
    f_ty: TypeId,
    pub(super) f_drop_glue: Option<JsName>,
}

impl RetainPlan {
    pub(super) fn call_mut(&self) -> Option<&JsName> {
        match &self.pred {
            RetainPredicate::Call { call_mut, .. } => Some(call_mut),
            RetainPredicate::Inline(_) => None,
        }
    }
}

fn is_scalar_inline_retain_ty(types: &TypeTable, ty: TypeId) -> bool {
    let peeled = types.peeled(ty);
    types.get(peeled).is_some_and(|d| {
        !d.js.is_indirect
            && !d.layout.is_zst()
            && !d.layout.has_own_drop()
            && matches!(
                d.kind,
                TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer {
                        width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                        ..
                    }
            )
    })
}

fn scalar_const_to_retain_expr(
    types: &TypeTable,
    ty: TypeId,
    tree: &ConstTree,
) -> Option<InlinedRetainExpr> {
    let peeled = types.peeled(ty);
    let desc = types.get(peeled)?;
    match (tree, &desc.kind) {
        (ConstTree::Scalar { bits, .. }, TypeKind::Bool) => {
            Some(InlinedRetainExpr::ConstBool(*bits != 0))
        }
        (ConstTree::Scalar { bits, .. }, TypeKind::Char) => {
            Some(InlinedRetainExpr::ConstNum((*bits as u32) as f64))
        }
        (
            ConstTree::Scalar { bits, .. },
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
        ) => Some(InlinedRetainExpr::ConstNum(f64::from(*bits as u8))),
        (
            ConstTree::Scalar { bits, .. },
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            },
        ) => Some(InlinedRetainExpr::ConstNum(f64::from(*bits as i8))),
        (
            ConstTree::Scalar { bits, .. },
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
        ) => Some(InlinedRetainExpr::ConstNum(f64::from(*bits as u16))),
        (
            ConstTree::Scalar { bits, .. },
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W16,
            },
        ) => Some(InlinedRetainExpr::ConstNum(f64::from(*bits as i16))),
        (
            ConstTree::Scalar { bits, .. },
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
        ) => Some(InlinedRetainExpr::ConstNum(f64::from(*bits as u32))),
        (
            ConstTree::Scalar { bits, .. },
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
        ) => Some(InlinedRetainExpr::ConstNum(f64::from(*bits as i32))),
        _ => None,
    }
}

fn project_closure_field_expr(
    types: &TypeTable,
    interns: &Interns,
    base_ty: TypeId,
    base_expr: InlinedRetainExpr,
    field: u32,
) -> Option<(InlinedRetainExpr, TypeId)> {
    let desc = types.get(base_ty)?;
    if desc.js.crosses_transparent_union {
        return None;
    }
    if let Some(tr) = desc.js.transparent {
        if tr.field.0 == field {
            return Some((base_expr, tr.ty));
        }
        return None;
    }
    let peeled = types.peeled(base_ty);
    let p_desc = types.get(peeled)?;
    match &p_desc.kind {
        TypeKind::Closure { upvars, .. } => {
            let &cap_ty = upvars.get(field as usize)?;
            Some((
                InlinedRetainExpr::ClosureField {
                    base: Box::new(base_expr),
                    prop: None,
                    index: field,
                    is_tuple: true,
                },
                cap_ty,
            ))
        }
        TypeKind::Tuple(elems) => {
            let &elem_ty = elems.get(field as usize)?;
            Some((
                InlinedRetainExpr::ClosureField {
                    base: Box::new(base_expr),
                    prop: None,
                    index: field,
                    is_tuple: true,
                },
                elem_ty,
            ))
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            let f_desc = fields.get(mires_object::jir::types::FieldIdx(field))?;
            match f_desc.key {
                FieldKey::Transparent => Some((base_expr, f_desc.ty)),
                FieldKey::Index(i) => Some((
                    InlinedRetainExpr::ClosureField {
                        base: Box::new(base_expr),
                        prop: None,
                        index: i,
                        is_tuple: true,
                    },
                    f_desc.ty,
                )),
                FieldKey::Name(sym) => Some((
                    InlinedRetainExpr::ClosureField {
                        base: Box::new(base_expr),
                        prop: Some(interns.str(sym)?.to_owned()),
                        index: field,
                        is_tuple: false,
                    },
                    f_desc.ty,
                )),
            }
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Adt { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => None,
    }
}

#[derive(Clone)]
enum MirRetainVal {
    /// Holds a pure scalar/closure expression of type `ty`.
    Expr { expr: InlinedRetainExpr, ty: TypeId },
    /// Holds a shared reference to a pure expression of pointee type `pointee_ty`.
    RefTo {
        expr: InlinedRetainExpr,
        pointee_ty: TypeId,
    },
    /// Holds a `FnMut::call_mut` argument tuple `(&K, &mut V)` or `(&K,)` whose field `0` is `&K`.
    ArgsTuple { key_ty: TypeId },
    /// Holds a `&[K]` slice referencing `self.keys` (valid for indexing by loop index `i`).
    KeysSlice,
    /// Holds a `&mut [V]` slice referencing `self.vals` (unused in pure key predicates).
    ValsSlice,
    /// Holds an unused `&mut V` / `&V` element reference derived from `ValsSlice`; any read or
    /// write through it fails closed.
    DeadValRef,
    /// Holds the loop index `i`.
    LoopIdx,
}

fn eval_mir_place_for_retain(
    place: &Place,
    env: &BTreeMap<LocalId, MirRetainVal>,
    types: &TypeTable,
    interns: &Interns,
    body: &FnBody,
    key_peeled: TypeId,
    loop_idx_local: Option<LocalId>,
) -> Option<MirRetainVal> {
    let mut cur = env.get(&place.local)?.clone();
    let mut cur_ty = body.locals.get(place.local)?.ty;
    for proj in &place.projection {
        match proj {
            Projection::Deref => match cur {
                MirRetainVal::RefTo { expr, pointee_ty } => {
                    cur = MirRetainVal::Expr {
                        expr,
                        ty: pointee_ty,
                    };
                    cur_ty = pointee_ty;
                }
                MirRetainVal::Expr { expr, ty } => {
                    let p_ty = types.peeled(ty);
                    let TypeKind::Reference {
                        pointee,
                        mutable: false,
                    } = types.get(p_ty)?.kind
                    else {
                        return None;
                    };
                    let pt_peeled = types.peeled(pointee);
                    let pt_desc = types.get(pt_peeled)?;
                    if pt_desc.js.is_indirect {
                        cur = MirRetainVal::Expr { expr, ty: pointee };
                    } else if is_scalar_inline_retain_ty(types, pointee) {
                        cur = MirRetainVal::Expr {
                            expr: InlinedRetainExpr::DerefSlot(Box::new(expr)),
                            ty: pointee,
                        };
                    } else {
                        return None;
                    }
                    cur_ty = pointee;
                }
                MirRetainVal::KeysSlice | MirRetainVal::ValsSlice => {
                    let TypeKind::Reference { pointee, .. } = types.get(types.peeled(cur_ty))?.kind
                    else {
                        return None;
                    };
                    cur_ty = pointee;
                }
                MirRetainVal::ArgsTuple { .. }
                | MirRetainVal::DeadValRef
                | MirRetainVal::LoopIdx => return None,
            },
            Projection::Index(idx_local) => {
                if loop_idx_local != Some(*idx_local) {
                    return None;
                }
                match cur {
                    MirRetainVal::KeysSlice => {
                        let TypeKind::Slice(elem_ty) = types.get(types.peeled(cur_ty))?.kind else {
                            return None;
                        };
                        if types.peeled(elem_ty) != key_peeled {
                            return None;
                        }
                        cur = MirRetainVal::Expr {
                            expr: InlinedRetainExpr::Key,
                            ty: elem_ty,
                        };
                        cur_ty = elem_ty;
                    }
                    MirRetainVal::ValsSlice => {
                        let TypeKind::Slice(elem_ty) = types.get(types.peeled(cur_ty))?.kind else {
                            return None;
                        };
                        cur = MirRetainVal::DeadValRef;
                        cur_ty = elem_ty;
                    }
                    MirRetainVal::Expr { .. }
                    | MirRetainVal::RefTo { .. }
                    | MirRetainVal::ArgsTuple { .. }
                    | MirRetainVal::DeadValRef
                    | MirRetainVal::LoopIdx => return None,
                }
            }
            Projection::Field { field, ty } => match cur {
                MirRetainVal::Expr { expr, ty: base_ty } => {
                    let (next_expr, next_ty) =
                        project_closure_field_expr(types, interns, base_ty, expr, field.0)?;
                    let resolved_ty = if types.get(*ty).is_some() {
                        *ty
                    } else {
                        next_ty
                    };
                    cur = MirRetainVal::Expr {
                        expr: next_expr,
                        ty: resolved_ty,
                    };
                    cur_ty = resolved_ty;
                }
                MirRetainVal::ArgsTuple { key_ty } if field.0 == 0 => {
                    cur = MirRetainVal::RefTo {
                        expr: InlinedRetainExpr::Key,
                        pointee_ty: key_ty,
                    };
                    cur_ty = *ty;
                }
                MirRetainVal::ArgsTuple { .. } if field.0 == 1 => {
                    cur = MirRetainVal::DeadValRef;
                    cur_ty = *ty;
                }
                MirRetainVal::RefTo { .. }
                | MirRetainVal::ArgsTuple { .. }
                | MirRetainVal::KeysSlice
                | MirRetainVal::ValsSlice
                | MirRetainVal::DeadValRef
                | MirRetainVal::LoopIdx => return None,
            },
            Projection::ConstantIndex { .. }
            | Projection::Subslice { .. }
            | Projection::Downcast { .. }
            | Projection::OpaqueCast(_)
            | Projection::UnwrapUnsafeBinder(_) => return None,
        }
    }
    Some(cur)
}

fn eval_mir_operand_for_retain(
    op: &Operand,
    env: &BTreeMap<LocalId, MirRetainVal>,
    types: &TypeTable,
    interns: &Interns,
    body: &FnBody,
    key_peeled: TypeId,
    loop_idx_local: Option<LocalId>,
) -> Option<MirRetainVal> {
    match &op.kind {
        OperandKind::Copy(place) | OperandKind::Move(place) => {
            eval_mir_place_for_retain(place, env, types, interns, body, key_peeled, loop_idx_local)
        }
        OperandKind::Constant(c) => {
            let tree = match c {
                Constant::Scalar { bits, width } => ConstTree::Scalar {
                    bits: *bits,
                    width: *width,
                },
                Constant::Memory(t) => t.clone(),
                Constant::ZeroSized | Constant::String(_) | Constant::Pointer { .. } => {
                    return None;
                }
            };
            let expr = scalar_const_to_retain_expr(types, op.ty, &tree)?;
            Some(MirRetainVal::Expr { expr, ty: op.ty })
        }
        OperandKind::RuntimeCheck(b) => Some(MirRetainVal::Expr {
            expr: InlinedRetainExpr::ConstBool(*b),
            ty: op.ty,
        }),
    }
}

fn eval_mir_binary_for_retain(
    op: BinaryOp,
    l: InlinedRetainExpr,
    r: InlinedRetainExpr,
    l_ty: TypeId,
    r_ty: TypeId,
    types: &TypeTable,
) -> Option<(InlinedRetainExpr, TypeId)> {
    if !is_scalar_inline_retain_ty(types, l_ty) || !is_scalar_inline_retain_ty(types, r_ty) {
        return None;
    }
    let l_peeled = types.peeled(l_ty);
    let r_peeled = types.peeled(r_ty);
    if l_peeled != r_peeled {
        return None;
    }
    let bool_ty = types
        .iter()
        .find_map(|d| (d.kind == TypeKind::Bool).then_some(d.id))
        .unwrap_or(l_ty);
    let (unsigned_u32, signed_i32) = match types.get(l_peeled).map(|d| &d.kind) {
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        }) => (true, false),
        Some(TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        }) => (false, true),
        _ => (false, false),
    };
    let (js_op, res_ty) = match op {
        BinaryOp::Eq => (BinOp::StrictEq, bool_ty),
        BinaryOp::Ne => (BinOp::StrictNe, bool_ty),
        BinaryOp::Lt => (BinOp::Lt, bool_ty),
        BinaryOp::Le => (BinOp::Le, bool_ty),
        BinaryOp::Gt => (BinOp::Gt, bool_ty),
        BinaryOp::Ge => (BinOp::Ge, bool_ty),
        BinaryOp::BitAnd => (BinOp::BitAnd, l_ty),
        BinaryOp::BitOr => (BinOp::BitOr, l_ty),
        BinaryOp::BitXor => (BinOp::BitXor, l_ty),
        BinaryOp::Add
        | BinaryOp::AddUnchecked
        | BinaryOp::AddWithOverflow
        | BinaryOp::Sub
        | BinaryOp::SubUnchecked
        | BinaryOp::SubWithOverflow
        | BinaryOp::Mul
        | BinaryOp::MulUnchecked
        | BinaryOp::MulWithOverflow
        | BinaryOp::Div
        | BinaryOp::Rem
        | BinaryOp::Shl
        | BinaryOp::ShlUnchecked
        | BinaryOp::Shr
        | BinaryOp::ShrUnchecked
        | BinaryOp::Cmp
        | BinaryOp::Offset => return None,
    };
    let apply_u32 = matches!(js_op, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor) && unsigned_u32;
    let apply_i32 = matches!(js_op, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor) && signed_i32;
    Some((
        InlinedRetainExpr::Binary {
            op: js_op,
            l: Box::new(l),
            r: Box::new(r),
            unsigned_u32: apply_u32,
            signed_i32: apply_i32,
        },
        res_ty,
    ))
}

#[expect(
    clippy::too_many_arguments,
    reason = "MIR retain block stepper needs block, env, type tables, body, key type, loop index, and prefix mode"
)]
fn step_mir_retain_block_stmts(
    block: &mires_object::jir::semantic::BasicBlock,
    env: &mut BTreeMap<LocalId, MirRetainVal>,
    types: &TypeTable,
    interns: &Interns,
    body: &FnBody,
    key_peeled: TypeId,
    loop_idx_local: Option<LocalId>,
    allow_unused_vals_setup: bool,
) -> bool {
    for stmt in &block.statements {
        match &stmt.kind {
            StatementKind::StorageLive(_) | StatementKind::StorageDead(_) | StatementKind::Nop => {}
            StatementKind::Assign { destination, value } => {
                // Reject any write through a pointer/field (e.g., mutating closure captures or `*v`).
                if !destination.projection.is_empty() {
                    return false;
                }
                let next_val = match value {
                    Rvalue::Use(op) => eval_mir_operand_for_retain(
                        op,
                        env,
                        types,
                        interns,
                        body,
                        key_peeled,
                        loop_idx_local,
                    ),
                    Rvalue::CopyForDeref(place) => eval_mir_place_for_retain(
                        place,
                        env,
                        types,
                        interns,
                        body,
                        key_peeled,
                        loop_idx_local,
                    ),
                    Rvalue::Reference {
                        kind: BorrowKind::Shared | BorrowKind::FakeShallow | BorrowKind::FakeDeep,
                        place,
                    } => {
                        match eval_mir_place_for_retain(
                            place,
                            env,
                            types,
                            interns,
                            body,
                            key_peeled,
                            loop_idx_local,
                        ) {
                            Some(MirRetainVal::Expr { expr, ty }) => Some(MirRetainVal::RefTo {
                                expr,
                                pointee_ty: ty,
                            }),
                            Some(MirRetainVal::DeadValRef) => Some(MirRetainVal::DeadValRef),
                            _ => None,
                        }
                    }
                    Rvalue::Reference {
                        kind: BorrowKind::Mutable | BorrowKind::TwoPhase,
                        place,
                    } => {
                        if allow_unused_vals_setup && place.local == LocalId(1) {
                            // Tolerate dead `&mut self.vals` preparation before `NativeVecAsMutSlice`
                            // inside `HashMap::retain`'s loop body; value is intentionally unbound so
                            // any actual use of it in the predicate fails closed.
                            env.remove(&destination.local);
                            continue;
                        }
                        if place.projection.as_slice() == [Projection::Deref]
                            && matches!(env.get(&place.local), Some(MirRetainVal::DeadValRef))
                        {
                            Some(MirRetainVal::DeadValRef)
                        } else {
                            match eval_mir_place_for_retain(
                                place,
                                env,
                                types,
                                interns,
                                body,
                                key_peeled,
                                loop_idx_local,
                            ) {
                                // Read-only `&mut f` created when rustc inlines `FnMut::call_mut`;
                                // any write through the borrow fails closed via
                                // `!destination.projection.is_empty()`.
                                Some(MirRetainVal::Expr { expr, ty }) => {
                                    Some(MirRetainVal::RefTo {
                                        expr,
                                        pointee_ty: ty,
                                    })
                                }
                                // Dead `&mut (*vals_slice)[i]` from `f(&self.keys[i], &mut self.vals[i])`;
                                // any read or write through it fails closed.
                                Some(MirRetainVal::DeadValRef) => Some(MirRetainVal::DeadValRef),
                                _ => None,
                            }
                        }
                    }
                    Rvalue::Binary { op, left, right } => {
                        let lv = eval_mir_operand_for_retain(
                            left,
                            env,
                            types,
                            interns,
                            body,
                            key_peeled,
                            loop_idx_local,
                        );
                        let rv = eval_mir_operand_for_retain(
                            right,
                            env,
                            types,
                            interns,
                            body,
                            key_peeled,
                            loop_idx_local,
                        );
                        match (lv, rv) {
                            (
                                Some(MirRetainVal::Expr { expr: le, ty: lt }),
                                Some(MirRetainVal::Expr { expr: re, ty: rt }),
                            ) => eval_mir_binary_for_retain(*op, le, re, lt, rt, types)
                                .map(|(expr, ty)| MirRetainVal::Expr { expr, ty }),
                            _ => None,
                        }
                    }
                    Rvalue::Unary {
                        op: UnaryOp::Not,
                        value: op,
                    } => match eval_mir_operand_for_retain(
                        op,
                        env,
                        types,
                        interns,
                        body,
                        key_peeled,
                        loop_idx_local,
                    ) {
                        Some(MirRetainVal::Expr { expr, ty })
                            if types
                                .get(types.peeled(ty))
                                .is_some_and(|d| d.kind == TypeKind::Bool) =>
                        {
                            Some(MirRetainVal::Expr {
                                expr: InlinedRetainExpr::Not(Box::new(expr)),
                                ty,
                            })
                        }
                        _ => None,
                    },
                    Rvalue::Unary {
                        op: UnaryOp::PtrMetadata,
                        ..
                    } if allow_unused_vals_setup => {
                        // Bounds check metadata for `self.keys`/`self.vals` slice length.
                        env.remove(&destination.local);
                        continue;
                    }
                    Rvalue::Repeat { .. }
                    | Rvalue::Reference { .. }
                    | Rvalue::RawPointer { .. }
                    | Rvalue::Cast { .. }
                    | Rvalue::Unary { .. }
                    | Rvalue::Discriminant(_)
                    | Rvalue::Aggregate { .. }
                    | Rvalue::WrapUnsafeBinder(_)
                    | Rvalue::Reborrow { .. } => None,
                };
                match next_val {
                    Some(v) => {
                        env.insert(destination.local, v);
                    }
                    None if allow_unused_vals_setup => {
                        // Only unbind locals for non-mutating reads (like `self.vals` bounds check
                        // comparisons); still reject calls/writes/derefs of unknown pointers.
                        let is_pure_bounds_read = matches!(
                            value,
                            Rvalue::Binary {
                                op: BinaryOp::Lt,
                                ..
                            } | Rvalue::Use(_)
                                | Rvalue::Reference {
                                    kind: BorrowKind::Shared,
                                    ..
                                }
                        );
                        if !is_pure_bounds_read {
                            return false;
                        }
                        env.remove(&destination.local);
                    }
                    None => return false,
                }
            }
            StatementKind::SetDiscriminant { .. }
            | StatementKind::Assume(_)
            | StatementKind::CopyNonOverlapping { .. } => return false,
        }
    }
    true
}

/// Evaluates an acyclic MIR predicate CFG rooted at `bb` into a single boolean
/// [`InlinedRetainExpr`] whose `true` paths land strictly on `keep_bb` and `false` paths land
/// strictly on `remove_bb` (or, for a standalone closure body, returns `_0: bool`).
#[expect(
    clippy::too_many_arguments,
    reason = "bounded recursive CFG evaluator carries MIR body, type tables, env, and keep/remove targets"
)]
fn eval_mir_pred_cfg(
    body: &FnBody,
    types: &TypeTable,
    interns: &Interns,
    bb: BlockId,
    mut env: BTreeMap<LocalId, MirRetainVal>,
    key_peeled: TypeId,
    loop_idx_local: Option<LocalId>,
    targets: Option<(BlockId, BlockId)>,
    depth: u8,
    visited: &mut BTreeSet<BlockId>,
) -> Option<InlinedRetainExpr> {
    if depth == 0 || !visited.insert(bb) {
        return None;
    }
    if let Some((keep_bb, remove_bb)) = targets {
        if bb == keep_bb {
            visited.remove(&bb);
            return Some(InlinedRetainExpr::ConstBool(true));
        }
        if bb == remove_bb {
            visited.remove(&bb);
            return Some(InlinedRetainExpr::ConstBool(false));
        }
    }
    let block = body.blocks.get(bb)?;
    if block.cleanup {
        visited.remove(&bb);
        return None;
    }
    if !step_mir_retain_block_stmts(
        block,
        &mut env,
        types,
        interns,
        body,
        key_peeled,
        loop_idx_local,
        false,
    ) {
        visited.remove(&bb);
        return None;
    }
    let res = match &block.terminator {
        Terminator::Goto(next) => eval_mir_pred_cfg(
            body,
            types,
            interns,
            *next,
            env,
            key_peeled,
            loop_idx_local,
            targets,
            depth - 1,
            visited,
        ),
        Terminator::Return if targets.is_none() => match env.get(&LocalId(0)) {
            Some(MirRetainVal::Expr { expr, ty })
                if types
                    .get(types.peeled(*ty))
                    .is_some_and(|d| d.kind == TypeKind::Bool) =>
            {
                Some(expr.clone())
            }
            _ => None,
        },
        Terminator::Switch {
            discriminant,
            targets: switch_targets,
            otherwise,
        } => {
            if switch_targets.len() != 1 || switch_targets[0].0 != 0 {
                visited.remove(&bb);
                return None;
            }
            let cond_val = eval_mir_operand_for_retain(
                discriminant,
                &env,
                types,
                interns,
                body,
                key_peeled,
                loop_idx_local,
            )?;
            let MirRetainVal::Expr {
                expr: cond_expr,
                ty: cond_ty,
            } = cond_val
            else {
                visited.remove(&bb);
                return None;
            };
            if types.get(types.peeled(cond_ty)).map(|d| &d.kind) != Some(&TypeKind::Bool) {
                visited.remove(&bb);
                return None;
            }
            let false_bb = switch_targets[0].1;
            let true_bb = *otherwise;
            let t_expr = eval_mir_pred_cfg(
                body,
                types,
                interns,
                true_bb,
                env.clone(),
                key_peeled,
                loop_idx_local,
                targets,
                depth - 1,
                visited,
            )?;
            let f_expr = eval_mir_pred_cfg(
                body,
                types,
                interns,
                false_bb,
                env,
                key_peeled,
                loop_idx_local,
                targets,
                depth - 1,
                visited,
            )?;
            Some(simplify_retain_bool_branch(cond_expr, t_expr, f_expr))
        }
        Terminator::Return
        | Terminator::Unreachable
        | Terminator::Call(_)
        | Terminator::Drop { .. }
        | Terminator::Assert { .. }
        | Terminator::UnwindResume
        | Terminator::UnwindTerminate(_)
        | Terminator::FalseEdge { .. }
        | Terminator::FalseUnwind { .. } => None,
    };
    visited.remove(&bb);
    res
}

fn simplify_retain_bool_branch(
    cond: InlinedRetainExpr,
    t_branch: InlinedRetainExpr,
    f_branch: InlinedRetainExpr,
) -> InlinedRetainExpr {
    match (t_branch, f_branch) {
        (InlinedRetainExpr::ConstBool(true), InlinedRetainExpr::ConstBool(false)) => cond,
        (InlinedRetainExpr::ConstBool(false), InlinedRetainExpr::ConstBool(true)) => {
            InlinedRetainExpr::Not(Box::new(cond))
        }
        (InlinedRetainExpr::ConstBool(true), InlinedRetainExpr::ConstBool(true)) => {
            InlinedRetainExpr::ConstBool(true)
        }
        (InlinedRetainExpr::ConstBool(false), InlinedRetainExpr::ConstBool(false)) => {
            InlinedRetainExpr::ConstBool(false)
        }
        (t, InlinedRetainExpr::ConstBool(false)) => {
            InlinedRetainExpr::And(Box::new(cond), Box::new(t))
        }
        (InlinedRetainExpr::ConstBool(true), f) => {
            InlinedRetainExpr::Or(Box::new(cond), Box::new(f))
        }
        (InlinedRetainExpr::ConstBool(false), f) => InlinedRetainExpr::And(
            Box::new(InlinedRetainExpr::Not(Box::new(cond))),
            Box::new(f),
        ),
        (t, InlinedRetainExpr::ConstBool(true)) => InlinedRetainExpr::Or(
            Box::new(InlinedRetainExpr::Not(Box::new(cond))),
            Box::new(t),
        ),
        (t, f) => InlinedRetainExpr::Or(
            Box::new(InlinedRetainExpr::And(Box::new(cond.clone()), Box::new(t))),
            Box::new(InlinedRetainExpr::And(
                Box::new(InlinedRetainExpr::Not(Box::new(cond))),
                Box::new(f),
            )),
        ),
    }
}

/// Attempts to extract a pure scalar key predicate from a non-inlined `FnMut::call_mut` closure
/// body so Tier-1 `HashMap::retain` / `HashSet::retain` can evaluate the predicate inline with
/// zero closure call and zero key-slot allocation.
fn extract_pure_closure_key_pred(
    callee_item: &LinkItem,
    f_peeled: TypeId,
    k_peeled: TypeId,
    call_abi: RetainCallAbi,
) -> Option<InlinedRetainExpr> {
    let interns = callee_item.jir.interns()?;
    let types = &interns.types;
    if !is_scalar_inline_retain_ty(types, k_peeled) {
        return None;
    }
    let body = callee_item.jir.body()?.as_fn()?;
    if body.signature.arguments.len() < 2 {
        return None;
    }
    let unpeeled_f_ty = match types
        .get(types.peeled(body.signature.arguments[0]))
        .map(|d| &d.kind)
    {
        Some(TypeKind::Reference { pointee, .. }) => *pointee,
        _ => f_peeled,
    };
    let mut env = BTreeMap::new();
    env.insert(
        LocalId(1),
        MirRetainVal::RefTo {
            expr: InlinedRetainExpr::ClosureArg,
            pointee_ty: unpeeled_f_ty,
        },
    );
    match call_abi {
        RetainCallAbi::Positional => {
            env.insert(
                LocalId(2),
                MirRetainVal::RefTo {
                    expr: InlinedRetainExpr::Key,
                    pointee_ty: k_peeled,
                },
            );
            if body.signature.arguments.len() >= 3 {
                env.insert(LocalId(3), MirRetainVal::DeadValRef);
            }
        }
        RetainCallAbi::Tuple => {
            env.insert(LocalId(2), MirRetainVal::ArgsTuple { key_ty: k_peeled });
        }
    }
    let mut visited = BTreeSet::new();
    eval_mir_pred_cfg(
        body,
        types,
        interns,
        BlockId(0),
        env,
        k_peeled,
        None,
        None,
        12,
        &mut visited,
    )
}

fn retain_call_origin_path<'a>(
    call: &Call,
    interns: &'a Interns,
    table: &'a BTreeMap<JsName, LinkItem>,
) -> Option<(&'a str, &'a str)> {
    let Callee::Direct(callee_ref) = &call.callee else {
        return None;
    };
    let link_str = interns.str(callee_ref.link_name)?;
    let origin = table
        .get(link_str)
        .and_then(|it| {
            it.jir
                .interns()
                .map(|ci| semantic_ops::item_origin_info(it, ci).1)
        })
        .unwrap_or(link_str);
    Some((link_str, origin))
}

fn is_std_vec_len_call(call: &Call, interns: &Interns, table: &BTreeMap<JsName, LinkItem>) -> bool {
    match call.semantic {
        CallSemantic::Standard(StandardOperation::VecLen) => true,
        CallSemantic::Ordinary => {
            call.arguments.len() == 1
                && retain_call_origin_path(call, interns, table)
                    .is_some_and(|(_, p)| p.contains("vec::Vec") && p.ends_with("::len"))
        }
        CallSemantic::Standard(_)
        | CallSemantic::GlobalAllocator
        | CallSemantic::RawParts
        | CallSemantic::Host(_) => false,
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum RetainPrefixCall {
    VecAsSlice,
    VecIndex,
    VecAsMutSlice,
    VecIndexMut,
    SliceIndex,
    SliceIndexMut,
}

fn classify_retain_prefix_call(
    call: &Call,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
) -> Option<RetainPrefixCall> {
    match call.semantic {
        CallSemantic::Standard(
            StandardOperation::NativeVecAsSlice | StandardOperation::VecAsSlice,
        ) => Some(RetainPrefixCall::VecAsSlice),
        CallSemantic::Standard(StandardOperation::VecIndex) => Some(RetainPrefixCall::VecIndex),
        CallSemantic::Standard(
            StandardOperation::NativeVecAsMutSlice | StandardOperation::VecAsMutSlice,
        ) => Some(RetainPrefixCall::VecAsMutSlice),
        CallSemantic::Standard(StandardOperation::VecIndexMut) => {
            Some(RetainPrefixCall::VecIndexMut)
        }
        CallSemantic::Ordinary => {
            let (_, path) = retain_call_origin_path(call, interns, table)?;
            if path.contains("vec::Vec") {
                if path.ends_with("::as_slice") || path.ends_with("::deref") {
                    Some(RetainPrefixCall::VecAsSlice)
                } else if path.ends_with("::as_mut_slice") || path.ends_with("::deref_mut") {
                    Some(RetainPrefixCall::VecAsMutSlice)
                } else if path.ends_with("::index") {
                    Some(RetainPrefixCall::VecIndex)
                } else if path.ends_with("::index_mut") {
                    Some(RetainPrefixCall::VecIndexMut)
                } else {
                    None
                }
            } else if path.contains("SliceIndex") {
                if path.ends_with("::index") {
                    Some(RetainPrefixCall::SliceIndex)
                } else if path.ends_with("::index_mut") {
                    Some(RetainPrefixCall::SliceIndexMut)
                } else {
                    None
                }
            } else {
                None
            }
        }
        CallSemantic::Standard(_)
        | CallSemantic::GlobalAllocator
        | CallSemantic::RawParts
        | CallSemantic::Host(_) => None,
    }
}

fn mir_place_uses_local(place: &Place, target: LocalId) -> bool {
    place.local == target
        || place
            .projection
            .iter()
            .any(|p| matches!(p, Projection::Index(l) if *l == target))
}

fn mir_operand_uses_local(op: &Operand, target: LocalId) -> bool {
    match &op.kind {
        OperandKind::Copy(place) | OperandKind::Move(place) => mir_place_uses_local(place, target),
        OperandKind::Constant(_) | OperandKind::RuntimeCheck(_) => false,
    }
}

fn mir_rvalue_uses_local(rv: &Rvalue, target: LocalId) -> bool {
    match rv {
        Rvalue::Use(op)
        | Rvalue::Repeat { value: op, .. }
        | Rvalue::Cast { value: op, .. }
        | Rvalue::Unary { value: op, .. }
        | Rvalue::WrapUnsafeBinder(op) => mir_operand_uses_local(op, target),
        Rvalue::Reference { place, .. }
        | Rvalue::RawPointer { place, .. }
        | Rvalue::Discriminant(place)
        | Rvalue::CopyForDeref(place)
        | Rvalue::Reborrow { place, .. } => mir_place_uses_local(place, target),
        Rvalue::Binary { left, right, .. } => {
            mir_operand_uses_local(left, target) || mir_operand_uses_local(right, target)
        }
        Rvalue::Aggregate { operands, .. } => {
            operands.iter().any(|op| mir_operand_uses_local(op, target))
        }
    }
}

fn mir_block_mentions_local(
    block: &mires_object::jir::semantic::BasicBlock,
    target: LocalId,
) -> bool {
    for stmt in &block.statements {
        let hit = match &stmt.kind {
            StatementKind::Assign { destination, value } => {
                mir_place_uses_local(destination, target) || mir_rvalue_uses_local(value, target)
            }
            StatementKind::SetDiscriminant { place, .. } => mir_place_uses_local(place, target),
            StatementKind::StorageLive(l) | StatementKind::StorageDead(l) => *l == target,
            StatementKind::Assume(op) => mir_operand_uses_local(op, target),
            StatementKind::CopyNonOverlapping {
                source,
                destination,
                count,
            } => {
                mir_operand_uses_local(source, target)
                    || mir_operand_uses_local(destination, target)
                    || mir_operand_uses_local(count, target)
            }
            StatementKind::Nop => false,
        };
        if hit {
            return true;
        }
    }
    match &block.terminator {
        Terminator::Switch { discriminant, .. } => mir_operand_uses_local(discriminant, target),
        Terminator::Call(call) => {
            let callee_hit = match &call.callee {
                Callee::Indirect { function, .. } => mir_operand_uses_local(function, target),
                Callee::Direct(_)
                | Callee::Foreign { .. }
                | Callee::Intrinsic { .. }
                | Callee::Virtual { .. }
                | Callee::Runtime { .. }
                | Callee::Nop => false,
            };
            callee_hit
                || mir_place_uses_local(&call.destination, target)
                || call
                    .arguments
                    .iter()
                    .any(|a| mir_operand_uses_local(a, target))
        }
        Terminator::Drop { place, .. } => mir_place_uses_local(place, target),
        Terminator::Assert { condition, .. } => mir_operand_uses_local(condition, target),
        Terminator::Goto(_)
        | Terminator::Return
        | Terminator::Unreachable
        | Terminator::UnwindResume
        | Terminator::UnwindTerminate(_)
        | Terminator::FalseEdge { .. }
        | Terminator::FalseUnwind { .. } => false,
    }
}

/// Returns `Some(is_removal_witness)` when `call` is a trusted `mires-std`/`core`/`alloc` helper
/// that can appear inside an inlined `HashMap::remove_dense_entry_at`, or `None` for any user,
/// closure, host, indirect, or unknown call.
fn is_trusted_inlined_remove_call(
    call: &Call,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
) -> Option<bool> {
    match call.semantic {
        CallSemantic::Standard(StandardOperation::VecSwapRemove) => return Some(true),
        CallSemantic::Standard(
            StandardOperation::VecLen
            | StandardOperation::VecIsEmpty
            | StandardOperation::VecAsSlice
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::VecAsMutSlice
            | StandardOperation::NativeVecAsMutSlice
            | StandardOperation::VecIndex
            | StandardOperation::VecIndexMut,
        ) => return Some(false),
        CallSemantic::Host(_) | CallSemantic::GlobalAllocator | CallSemantic::RawParts => {
            return None;
        }
        CallSemantic::Standard(_) | CallSemantic::Ordinary => {}
    }
    let (link_str, path) = retain_call_origin_path(call, interns, table)?;
    if path.contains("{{closure")
        || path.contains("::call_mut")
        || path.contains("::call_once")
        || path.contains("::call>")
    {
        return None;
    }
    if path.contains("remove_dense_entry_at")
        || link_str.contains("remove_dense_entry_at")
        || ((path.contains("collections::hash_map::") || path.contains("collections::hash_set::"))
            && path.contains("::remove_at"))
        || ((path.contains("vec::Vec") || path.contains("alloc::vec::"))
            && path.ends_with("::swap_remove"))
    {
        return Some(true);
    }
    if path.contains("find_slot_for_entry")
        || link_str.contains("find_slot_for_entry")
        || path.contains("ctrl_tag")
    {
        return Some(false);
    }
    if path.starts_with("<[")
        && (path.contains(" as core::ops::index::Index<")
            || path.contains(" as core::ops::index::IndexMut<"))
    {
        return Some(false);
    }
    let is_std_crate = path.starts_with("core::")
        || path.starts_with("<core::")
        || path.starts_with("alloc::")
        || path.starts_with("<alloc::")
        || path.starts_with("std::")
        || path.starts_with("<std::")
        || path.starts_with("mires_std::")
        || path.starts_with("<mires_std::");
    if is_std_crate
        && (path.contains("vec::Vec")
            || path.contains("slice::")
            || path.contains("SliceIndex")
            || path.contains("ops::range::")
            || path.contains("ops::index::")
            || path.contains("ops::deref::")
            || path.contains("iter::range::")
            || path.contains("mem::drop")
            || path.contains("panicking::")
            || path.contains("hint::")
            || path.contains("ptr::"))
    {
        return Some(false);
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "bounded DFS collects the unique non-keep target block of an inlined retain predicate CFG"
)]
fn find_inlined_remove_bb_rec(
    body: &FnBody,
    types: &TypeTable,
    interns: &Interns,
    bb: BlockId,
    mut env: BTreeMap<LocalId, MirRetainVal>,
    key_peeled: TypeId,
    idx_local: LocalId,
    keep_bb: BlockId,
    depth: u8,
    visiting: &mut BTreeSet<BlockId>,
    cand_removes: &mut BTreeSet<BlockId>,
) -> bool {
    if bb == keep_bb {
        return true;
    }
    if depth == 0 || !visiting.insert(bb) {
        return false;
    }
    let Some(block) = body.blocks.get(bb) else {
        visiting.remove(&bb);
        return false;
    };
    if block.cleanup {
        visiting.remove(&bb);
        return false;
    }
    if !step_mir_retain_block_stmts(
        block,
        &mut env,
        types,
        interns,
        body,
        key_peeled,
        Some(idx_local),
        false,
    ) {
        cand_removes.insert(bb);
        visiting.remove(&bb);
        return true;
    }
    let ok = match &block.terminator {
        Terminator::Goto(next) => find_inlined_remove_bb_rec(
            body,
            types,
            interns,
            *next,
            env,
            key_peeled,
            idx_local,
            keep_bb,
            depth - 1,
            visiting,
            cand_removes,
        ),
        Terminator::Switch {
            discriminant,
            targets,
            otherwise,
        } if targets.len() == 1 && targets[0].0 == 0 => {
            let cond_is_bool = eval_mir_operand_for_retain(
                discriminant,
                &env,
                types,
                interns,
                body,
                key_peeled,
                Some(idx_local),
            )
            .is_some_and(|v| {
                matches!(
                    v,
                    MirRetainVal::Expr { ty, .. }
                        if types.get(types.peeled(ty)).map(|d| &d.kind) == Some(&TypeKind::Bool)
                )
            });
            if !cond_is_bool {
                cand_removes.insert(bb);
                true
            } else {
                find_inlined_remove_bb_rec(
                    body,
                    types,
                    interns,
                    *otherwise,
                    env.clone(),
                    key_peeled,
                    idx_local,
                    keep_bb,
                    depth - 1,
                    visiting,
                    cand_removes,
                ) && find_inlined_remove_bb_rec(
                    body,
                    types,
                    interns,
                    targets[0].1,
                    env,
                    key_peeled,
                    idx_local,
                    keep_bb,
                    depth - 1,
                    visiting,
                    cand_removes,
                )
            }
        }
        Terminator::Switch { .. }
        | Terminator::Call(_)
        | Terminator::Drop { .. }
        | Terminator::Assert { .. }
        | Terminator::Return
        | Terminator::Unreachable
        | Terminator::UnwindResume
        | Terminator::UnwindTerminate(_)
        | Terminator::FalseEdge { .. }
        | Terminator::FalseUnwind { .. } => {
            cand_removes.insert(bb);
            true
        }
    };
    visiting.remove(&bb);
    ok
}

/// Verifies that every non-cleanup block reachable from `remove_bb` before returning to `loop_hdr`
/// belongs strictly to an inlined `HashMap::remove_dense_entry_at` (never touches `f`/`LocalId(2)`,
/// never returns, calls only trusted stdlib dense-table removal helpers, and witnesses at least one
/// `remove_dense_entry_at` / `remove_at` / `Vec::swap_remove` call).
#[expect(
    clippy::too_many_arguments,
    reason = "verifies isolated removal subgraph against loop header, exit, keep, and body-start boundaries"
)]
fn verify_inlined_remove_region(
    body: &FnBody,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    remove_bb: BlockId,
    loop_hdr: BlockId,
    exit_bb: BlockId,
    keep_bb: BlockId,
    body_start: BlockId,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut queue = std::collections::VecDeque::new();
    visited.insert(remove_bb);
    queue.push_back(remove_bb);
    let mut reached_hdr = false;
    let mut saw_witness = false;

    while let Some(bb) = queue.pop_front() {
        if bb == BlockId(0)
            || bb == loop_hdr
            || bb == exit_bb
            || bb == keep_bb
            || bb == body_start
            || visited.len() > 64
        {
            return false;
        }
        let Some(block) = body.blocks.get(bb) else {
            return false;
        };
        if block.cleanup {
            continue;
        }
        if mir_block_mentions_local(block, LocalId(2)) {
            return false;
        }
        let mut push_next = |next: BlockId, reached: &mut bool| {
            if next == loop_hdr {
                *reached = true;
            } else if visited.insert(next) {
                queue.push_back(next);
            }
        };
        match &block.terminator {
            Terminator::Return => return false,
            Terminator::Goto(t) => push_next(*t, &mut reached_hdr),
            Terminator::Switch {
                targets, otherwise, ..
            } => {
                for &(_, t) in targets {
                    push_next(t, &mut reached_hdr);
                }
                push_next(*otherwise, &mut reached_hdr);
            }
            Terminator::Assert { target, .. } => push_next(*target, &mut reached_hdr),
            Terminator::Drop { place, target, .. } => {
                if place.local == LocalId(1) || place.local == LocalId(2) {
                    return false;
                }
                push_next(*target, &mut reached_hdr);
            }
            Terminator::Call(call) => {
                let Some(is_witness) = is_trusted_inlined_remove_call(call, interns, table) else {
                    return false;
                };
                saw_witness |= is_witness;
                if let Some(t) = call.target {
                    push_next(t, &mut reached_hdr);
                }
            }
            Terminator::Unreachable | Terminator::UnwindResume | Terminator::UnwindTerminate(_) => {
            }
            Terminator::FalseEdge { real, .. } | Terminator::FalseUnwind { real, .. } => {
                push_next(*real, &mut reached_hdr);
            }
        }
    }
    reached_hdr && saw_witness
}

fn find_keep_bb_for_idx(body: &FnBody, loop_hdr: BlockId, idx_local: LocalId) -> Option<BlockId> {
    let mut keep_bb = None;
    for (bb_id, block) in body.blocks.iter_enumerated() {
        if block.cleanup || bb_id == BlockId(0) || bb_id == loop_hdr {
            continue;
        }
        let mut updates_idx_by_one = false;
        let mut only_idx_step = true;
        for stmt in &block.statements {
            match &stmt.kind {
                StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::Nop => {}
                StatementKind::Assign { destination, value }
                    if destination.projection.is_empty() =>
                {
                    let is_add_one = matches!(
                        value,
                        Rvalue::Binary {
                            op: BinaryOp::Add | BinaryOp::AddUnchecked | BinaryOp::AddWithOverflow,
                            left: Operand {
                                kind: OperandKind::Copy(lp) | OperandKind::Move(lp),
                                ..
                            },
                            right: Operand {
                                kind: OperandKind::Constant(rc),
                                ..
                            },
                        } if lp.local == idx_local
                            && lp.projection.is_empty()
                            && matches!(
                                rc,
                                Constant::Scalar { bits: 1, .. }
                                    | Constant::Memory(ConstTree::Scalar { bits: 1, .. })
                            )
                    );
                    if is_add_one {
                        updates_idx_by_one = true;
                    } else if destination.local == idx_local && matches!(value, Rvalue::Use(_)) {
                        // e.g. `idx_local = move tmp.0` after `AddWithOverflow`.
                    } else {
                        only_idx_step = false;
                    }
                }
                StatementKind::Assign { .. }
                | StatementKind::SetDiscriminant { .. }
                | StatementKind::Assume(_)
                | StatementKind::CopyNonOverlapping { .. } => only_idx_step = false,
            }
        }
        if !updates_idx_by_one || !only_idx_step {
            continue;
        }
        let reaches_hdr = match &block.terminator {
            Terminator::Goto(t) => *t == loop_hdr,
            Terminator::Assert {
                message: AssertMessage::Overflow { .. },
                target,
                ..
            } => body.blocks.get(*target).is_some_and(|nb| {
                nb.terminator == Terminator::Goto(loop_hdr)
                    && nb.statements.iter().all(|s| match &s.kind {
                        StatementKind::StorageLive(_)
                        | StatementKind::StorageDead(_)
                        | StatementKind::Nop => true,
                        StatementKind::Assign { destination, value } => {
                            destination.local == idx_local
                                && destination.projection.is_empty()
                                && matches!(value, Rvalue::Use(_))
                        }
                        StatementKind::SetDiscriminant { .. }
                        | StatementKind::Assume(_)
                        | StatementKind::CopyNonOverlapping { .. } => false,
                    })
            }),
            Terminator::Switch { .. }
            | Terminator::Return
            | Terminator::Unreachable
            | Terminator::Call(_)
            | Terminator::Drop { .. }
            | Terminator::Assert { .. }
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_)
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. } => false,
        };
        if reaches_hdr {
            if keep_bb.is_some() {
                return None;
            }
            keep_bb = Some(bb_id);
        }
    }
    keep_bb
}

/// Verifies a rustc-inlined `HashMap::retain` / `HashSet::retain` MIR body whose predicate was
/// inlined away (leaving no `Terminator::Call` to `FnMut::call_mut`) and extracts the exact pure
/// scalar key predicate expression.
///
/// Fails closed (`None`) unless the body strictly matches `mires-std`'s dense retain loop skeleton
/// (`i = 0; while i < keys.len() { if pure_key_pred(keys[i], f) { i += 1; } else {
/// remove_dense_entry_at(self, i); } }`, whether or not `remove_dense_entry_at`/`find_slot_for_entry`/
/// `remove_at` were also inlined) with zero mutations of `f` or `vals` and zero arbitrary calls or
/// side effects.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass MIR verification of inlined HashMap/HashSet::retain loop skeleton and predicate CFG"
)]
fn extract_inlined_retain_key_pred(
    body: &FnBody,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    k_peeled: TypeId,
    f_ty: TypeId,
) -> Option<InlinedRetainExpr> {
    let types = &interns.types;
    if !is_scalar_inline_retain_ty(types, k_peeled) {
        return None;
    }
    if body.blocks.len() < 5 || body.blocks.len() > 128 {
        return None;
    }

    // 1. Identify `loop_hdr`, candidate `idx_local`s initialized to 0 in `bb0`, and unique
    //    `(idx_local, keep_bb)` where `keep_bb` increments `idx_local += 1` back to `loop_hdr`.
    let bb0 = body.blocks.get(BlockId(0))?;
    let Terminator::Goto(loop_hdr) = bb0.terminator else {
        return None;
    };
    let mut direct_remove_bb: Option<(BlockId, LocalId)> = None;
    let mut direct_remove_ambiguous = false;
    for (bb_id, block) in body.blocks.iter_enumerated() {
        if block.cleanup {
            continue;
        }
        let Terminator::Call(call) = &block.terminator else {
            continue;
        };
        let Some((link_str, origin)) = retain_call_origin_path(call, interns, table) else {
            continue;
        };
        let is_remove_dense =
            origin.contains("remove_dense_entry_at") || link_str.contains("remove_dense_entry_at");
        if !is_remove_dense {
            continue;
        }
        if call.target != Some(loop_hdr) || call.arguments.len() != 2 {
            return None;
        }
        let (OperandKind::Copy(idx_place) | OperandKind::Move(idx_place)) = &call.arguments[1].kind
        else {
            return None;
        };
        if !idx_place.projection.is_empty() {
            return None;
        }
        let only_self_reborrow = block.statements.iter().all(|stmt| match &stmt.kind {
            StatementKind::StorageLive(_) | StatementKind::StorageDead(_) | StatementKind::Nop => {
                true
            }
            StatementKind::Assign {
                destination,
                value:
                    Rvalue::Reference {
                        kind: BorrowKind::Mutable | BorrowKind::TwoPhase,
                        place,
                    }
                    | Rvalue::Use(Operand {
                        kind: OperandKind::Copy(place) | OperandKind::Move(place),
                        ..
                    }),
            } if destination.projection.is_empty() && place.local == LocalId(1) => true,
            StatementKind::Assign { .. }
            | StatementKind::SetDiscriminant { .. }
            | StatementKind::Assume(_)
            | StatementKind::CopyNonOverlapping { .. } => false,
        });
        if !only_self_reborrow {
            return None;
        }
        if direct_remove_bb.is_some() {
            direct_remove_ambiguous = true;
            break;
        }
        direct_remove_bb = Some((bb_id, idx_place.local));
    }
    if direct_remove_ambiguous {
        return None;
    }

    let (idx_local, keep_bb) = if let Some((_, idx_l)) = direct_remove_bb {
        (idx_l, find_keep_bb_for_idx(body, loop_hdr, idx_l)?)
    } else {
        let mut zero_locals = BTreeSet::new();
        for stmt in &bb0.statements {
            if let StatementKind::Assign {
                destination,
                value:
                    Rvalue::Use(Operand {
                        kind: OperandKind::Constant(c),
                        ..
                    }),
            } = &stmt.kind
            {
                if destination.projection.is_empty()
                    && matches!(
                        c,
                        Constant::Scalar { bits: 0, .. }
                            | Constant::Memory(ConstTree::Scalar { bits: 0, .. })
                    )
                {
                    zero_locals.insert(destination.local);
                }
            }
        }
        let mut found: Option<(LocalId, BlockId)> = None;
        for cand_idx in zero_locals {
            if let Some(kbb) = find_keep_bb_for_idx(body, loop_hdr, cand_idx) {
                if found.is_some() {
                    return None;
                }
                found = Some((cand_idx, kbb));
            }
        }
        found?
    };

    // 2. Verify `bb0` initializes `idx_local = 0` and captures only pure aliases/borrows of
    //    closure arg `LocalId(2)` hoisted into `bb0`.
    let mut base_env = BTreeMap::new();
    base_env.insert(
        LocalId(2),
        MirRetainVal::Expr {
            expr: InlinedRetainExpr::ClosureArg,
            ty: f_ty,
        },
    );
    let mut saw_idx_zero = false;
    for stmt in &bb0.statements {
        match &stmt.kind {
            StatementKind::StorageLive(_) | StatementKind::StorageDead(_) | StatementKind::Nop => {}
            StatementKind::Assign { destination, value } if destination.projection.is_empty() => {
                if destination.local == idx_local {
                    if let Rvalue::Use(Operand {
                        kind: OperandKind::Constant(c),
                        ..
                    }) = value
                    {
                        if matches!(
                            c,
                            Constant::Scalar { bits: 0, .. }
                                | Constant::Memory(ConstTree::Scalar { bits: 0, .. })
                        ) {
                            saw_idx_zero = true;
                            base_env.insert(idx_local, MirRetainVal::LoopIdx);
                            continue;
                        }
                    }
                    return None;
                }
                match value {
                    Rvalue::Use(op) => {
                        let v = eval_mir_operand_for_retain(
                            op,
                            &base_env,
                            types,
                            interns,
                            body,
                            k_peeled,
                            Some(idx_local),
                        )?;
                        base_env.insert(destination.local, v);
                    }
                    Rvalue::CopyForDeref(place) => {
                        let v = eval_mir_place_for_retain(
                            place,
                            &base_env,
                            types,
                            interns,
                            body,
                            k_peeled,
                            Some(idx_local),
                        )?;
                        base_env.insert(destination.local, v);
                    }
                    Rvalue::Reference {
                        kind:
                            BorrowKind::Shared
                            | BorrowKind::FakeShallow
                            | BorrowKind::FakeDeep
                            | BorrowKind::Mutable
                            | BorrowKind::TwoPhase,
                        place,
                    } => {
                        let Some(MirRetainVal::Expr { expr, ty }) = eval_mir_place_for_retain(
                            place,
                            &base_env,
                            types,
                            interns,
                            body,
                            k_peeled,
                            Some(idx_local),
                        ) else {
                            return None;
                        };
                        base_env.insert(
                            destination.local,
                            MirRetainVal::RefTo {
                                expr,
                                pointee_ty: ty,
                            },
                        );
                    }
                    Rvalue::Repeat { .. }
                    | Rvalue::Reference { .. }
                    | Rvalue::RawPointer { .. }
                    | Rvalue::Cast { .. }
                    | Rvalue::Binary { .. }
                    | Rvalue::Unary { .. }
                    | Rvalue::Discriminant(_)
                    | Rvalue::Aggregate { .. }
                    | Rvalue::WrapUnsafeBinder(_)
                    | Rvalue::Reborrow { .. } => return None,
                }
            }
            StatementKind::Assign { .. }
            | StatementKind::SetDiscriminant { .. }
            | StatementKind::Assume(_)
            | StatementKind::CopyNonOverlapping { .. } => return None,
        }
    }
    if !saw_idx_zero {
        return None;
    }

    // 3. Verify `loop_hdr` checks `idx_local < self.keys.len()` (stepping past optional
    //    `VecLen` call block) and switches to `exit_bb` (`Return`) vs `body_start`.
    let mut hdr_bb = loop_hdr;
    let mut hdr_seen = BTreeSet::new();
    let (exit_bb, body_start) = loop {
        if !hdr_seen.insert(hdr_bb) || hdr_seen.len() > 4 {
            return None;
        }
        let hb = body.blocks.get(hdr_bb)?;
        if hb.cleanup {
            return None;
        }
        match &hb.terminator {
            Terminator::Call(call) if is_std_vec_len_call(call, interns, table) => {
                hdr_bb = call.target?;
            }
            Terminator::Goto(next) => {
                hdr_bb = *next;
            }
            Terminator::Switch {
                targets: hdr_targets,
                otherwise,
                ..
            } if hdr_targets.len() == 1 && hdr_targets[0].0 == 0 => {
                break (hdr_targets[0].1, *otherwise);
            }
            Terminator::Switch { .. }
            | Terminator::Return
            | Terminator::Unreachable
            | Terminator::Call(_)
            | Terminator::Drop { .. }
            | Terminator::Assert { .. }
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_)
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. } => return None,
        }
    };
    // Verify `exit_bb` only performs storage cleanup / drops of `LocalId(2)` (or pure `Return`).
    let mut cur_exit = exit_bb;
    for _ in 0..4 {
        let eb = body.blocks.get(cur_exit)?;
        if eb.cleanup {
            return None;
        }
        for stmt in &eb.statements {
            if !matches!(
                stmt.kind,
                StatementKind::StorageLive(_) | StatementKind::StorageDead(_) | StatementKind::Nop
            ) {
                return None;
            }
        }
        match &eb.terminator {
            Terminator::Return => break,
            Terminator::Goto(next) => cur_exit = *next,
            Terminator::Drop {
                place,
                target,
                glue: DropGlue::None | DropGlue::Direct(_),
                ..
            } if place.local == LocalId(2) && place.projection.is_empty() => {
                cur_exit = *target;
            }
            Terminator::Switch { .. }
            | Terminator::Unreachable
            | Terminator::Call(_)
            | Terminator::Drop { .. }
            | Terminator::Assert { .. }
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_)
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. } => return None,
        }
    }
    if body.blocks.get(cur_exit)?.terminator != Terminator::Return {
        return None;
    }

    // 4. Walk the linear loop-body prefix from `body_start` across `VecAsSlice` / `VecIndex` /
    //    `SliceIndex` (binding `KeysSlice` or `&K`), `VecAsMutSlice` / `VecIndexMut` /
    //    `SliceIndexMut` (binding `ValsSlice` / `DeadValRef`), and `BoundsCheck` asserts until
    //    we reach the predicate block.
    let mut env = base_env;
    let mut cur_bb = body_start;
    let mut saw_keys_slice = false;
    let mut prefix_seen = BTreeSet::new();
    for _ in 0..12 {
        if !prefix_seen.insert(cur_bb) {
            return None;
        }
        let block = body.blocks.get(cur_bb)?;
        if block.cleanup {
            return None;
        }
        match &block.terminator {
            Terminator::Call(call) => {
                if !step_mir_retain_block_stmts(
                    block,
                    &mut env,
                    types,
                    interns,
                    body,
                    k_peeled,
                    Some(idx_local),
                    true,
                ) {
                    return None;
                }
                let next_bb = call.target?;
                let prefix_kind = classify_retain_prefix_call(call, interns, table)?;
                match prefix_kind {
                    RetainPrefixCall::VecAsSlice => {
                        let dest = &call.destination;
                        if !dest.projection.is_empty() {
                            return None;
                        }
                        let TypeKind::Reference { pointee, .. } =
                            types.get(types.peeled(dest.ty))?.kind
                        else {
                            return None;
                        };
                        let TypeKind::Slice(elem_ty) = types.get(types.peeled(pointee))?.kind
                        else {
                            return None;
                        };
                        if types.peeled(elem_ty) == k_peeled {
                            env.insert(dest.local, MirRetainVal::KeysSlice);
                            saw_keys_slice = true;
                        }
                    }
                    RetainPrefixCall::VecIndex => {
                        let dest = &call.destination;
                        if !dest.projection.is_empty() || call.arguments.len() != 2 {
                            return None;
                        }
                        let (OperandKind::Copy(ip) | OperandKind::Move(ip)) =
                            &call.arguments[1].kind
                        else {
                            return None;
                        };
                        if ip.local != idx_local || !ip.projection.is_empty() {
                            return None;
                        }
                        let TypeKind::Reference {
                            pointee,
                            mutable: false,
                        } = types.get(types.peeled(dest.ty))?.kind
                        else {
                            return None;
                        };
                        if types.peeled(pointee) != k_peeled {
                            return None;
                        }
                        env.insert(
                            dest.local,
                            MirRetainVal::RefTo {
                                expr: InlinedRetainExpr::Key,
                                pointee_ty: pointee,
                            },
                        );
                        saw_keys_slice = true;
                    }
                    RetainPrefixCall::SliceIndex => {
                        let dest = &call.destination;
                        if !dest.projection.is_empty() || call.arguments.len() != 2 {
                            return None;
                        }
                        let (OperandKind::Copy(ip) | OperandKind::Move(ip)) =
                            &call.arguments[0].kind
                        else {
                            return None;
                        };
                        let (OperandKind::Copy(sp) | OperandKind::Move(sp)) =
                            &call.arguments[1].kind
                        else {
                            return None;
                        };
                        if ip.local != idx_local
                            || !ip.projection.is_empty()
                            || !sp.projection.is_empty()
                            || !matches!(env.get(&sp.local), Some(MirRetainVal::KeysSlice))
                        {
                            return None;
                        }
                        let TypeKind::Reference {
                            pointee,
                            mutable: false,
                        } = types.get(types.peeled(dest.ty))?.kind
                        else {
                            return None;
                        };
                        if types.peeled(pointee) != k_peeled {
                            return None;
                        }
                        env.insert(
                            dest.local,
                            MirRetainVal::RefTo {
                                expr: InlinedRetainExpr::Key,
                                pointee_ty: pointee,
                            },
                        );
                        saw_keys_slice = true;
                    }
                    RetainPrefixCall::VecAsMutSlice => {
                        let dest = &call.destination;
                        if dest.projection.is_empty() {
                            env.insert(dest.local, MirRetainVal::ValsSlice);
                        }
                    }
                    RetainPrefixCall::VecIndexMut | RetainPrefixCall::SliceIndexMut => {
                        let dest = &call.destination;
                        if dest.projection.is_empty() {
                            env.insert(dest.local, MirRetainVal::DeadValRef);
                        }
                    }
                }
                cur_bb = next_bb;
            }
            Terminator::Assert {
                message: AssertMessage::BoundsCheck { .. },
                target,
                ..
            } => {
                if !step_mir_retain_block_stmts(
                    block,
                    &mut env,
                    types,
                    interns,
                    body,
                    k_peeled,
                    Some(idx_local),
                    true,
                ) {
                    return None;
                }
                cur_bb = *target;
            }
            Terminator::Goto(_)
            | Terminator::Switch { .. }
            | Terminator::Return
            | Terminator::Unreachable
            | Terminator::Drop { .. }
            | Terminator::Assert { .. }
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_)
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. } => break,
        }
    }
    if !saw_keys_slice {
        return None;
    }

    // 5. Identify and verify `remove_bb` (either direct `remove_dense_entry_at` or an isolated
    //    inlined `remove_dense_entry_at` / `find_slot_for_entry` / `remove_at` region).
    let remove_bb = if let Some((rbb, _)) = direct_remove_bb {
        rbb
    } else {
        let mut visiting = BTreeSet::new();
        let mut cand_removes = BTreeSet::new();
        if !find_inlined_remove_bb_rec(
            body,
            types,
            interns,
            cur_bb,
            env.clone(),
            k_peeled,
            idx_local,
            keep_bb,
            12,
            &mut visiting,
            &mut cand_removes,
        ) || cand_removes.len() != 1
        {
            return None;
        }
        let rbb = *cand_removes.iter().next()?;
        if !verify_inlined_remove_region(
            body, interns, table, rbb, loop_hdr, exit_bb, keep_bb, body_start,
        ) {
            return None;
        }
        rbb
    };

    // 6. Evaluate the pure acyclic predicate CFG from `cur_bb` into `(keep_bb, remove_bb)`.
    let mut visited = BTreeSet::new();
    let pred_expr = eval_mir_pred_cfg(
        body,
        types,
        interns,
        cur_bb,
        env,
        k_peeled,
        Some(idx_local),
        Some((keep_bb, remove_bb)),
        12,
        &mut visited,
    )?;
    Some(pred_expr)
}

fn emit_inlined_retain_expr(expr: &InlinedRetainExpr, key_expr: &Expr, f_expr: &Expr) -> Expr {
    match expr {
        InlinedRetainExpr::Key => key_expr.clone(),
        InlinedRetainExpr::ClosureArg => f_expr.clone(),
        InlinedRetainExpr::ClosureField {
            base,
            prop,
            index,
            is_tuple,
        } => {
            let b = emit_inlined_retain_expr(base, key_expr, f_expr);
            if *is_tuple {
                jsast::index(b, jsast::num(f64::from(*index)))
            } else if let Some(p) = prop {
                jsast::member(b, p.as_str())
            } else {
                jsast::index(b, jsast::num(f64::from(*index)))
            }
        }
        InlinedRetainExpr::DerefSlot(inner) => {
            crate::ptr::slot_element(emit_inlined_retain_expr(inner, key_expr, f_expr))
        }
        InlinedRetainExpr::ConstNum(n) => jsast::num(*n),
        InlinedRetainExpr::ConstBool(b) => jsast::boolean(*b),
        InlinedRetainExpr::Binary {
            op,
            l,
            r,
            unsigned_u32,
            signed_i32,
        } => {
            let raw = jsast::binary(
                *op,
                emit_inlined_retain_expr(l, key_expr, f_expr),
                emit_inlined_retain_expr(r, key_expr, f_expr),
            );
            if *unsigned_u32 {
                jsast::binary(BinOp::UShr, raw, jsast::num(0))
            } else if *signed_i32 {
                jsast::binary(BinOp::BitOr, raw, jsast::num(0))
            } else {
                raw
            }
        }
        InlinedRetainExpr::Not(inner) => jsast::unary(
            jsast::UnOp::Not,
            emit_inlined_retain_expr(inner, key_expr, f_expr),
        ),
        InlinedRetainExpr::And(l, r) => jsast::binary(
            BinOp::And,
            emit_inlined_retain_expr(l, key_expr, f_expr),
            emit_inlined_retain_expr(r, key_expr, f_expr),
        ),
        InlinedRetainExpr::Or(l, r) => jsast::binary(
            BinOp::Or,
            emit_inlined_retain_expr(l, key_expr, f_expr),
            emit_inlined_retain_expr(r, key_expr, f_expr),
        ),
    }
}

fn is_ref_to_ty(table: &TypeTable, ty: TypeId, pointee_peeled: TypeId, mutable: bool) -> bool {
    table.get(table.peeled(ty)).is_some_and(|d| {
        matches!(
            d.kind,
            TypeKind::Reference { pointee, mutable: m }
                if m == mutable && table.peeled(pointee) == pointee_peeled
        )
    })
}

fn match_retain_predicate_sig(
    callee_table: &TypeTable,
    callee_sig: &mires_object::jir::semantic::Signature,
    f_peeled: TypeId,
    k_peeled: TypeId,
    v_peeled: Option<TypeId>,
) -> Option<RetainCallAbi> {
    if callee_sig.abi.caller_location {
        return None;
    }
    if callee_table
        .get(callee_table.peeled(callee_sig.result))
        .map(|d| &d.kind)
        != Some(&TypeKind::Bool)
    {
        return None;
    }
    let arg0 = *callee_sig.arguments.first()?;
    let recv_ok = is_ref_to_ty(callee_table, arg0, f_peeled, true)
        || is_ref_to_ty(callee_table, arg0, f_peeled, false);
    if !recv_ok {
        return None;
    }
    let expected_arity: u16 = if v_peeled.is_some() { 2 } else { 1 };
    let args_match_slice = |elems: &[TypeId]| -> bool {
        match v_peeled {
            Some(vp) => {
                elems.len() == 2
                    && is_ref_to_ty(callee_table, elems[0], k_peeled, false)
                    && is_ref_to_ty(callee_table, elems[1], vp, true)
            }
            None => elems.len() == 1 && is_ref_to_ty(callee_table, elems[0], k_peeled, false),
        }
    };
    if let Some(spread) = callee_sig.abi.spread {
        if spread.arity != expected_arity
            || callee_sig.arguments.len() != 2
            || callee_sig.abi.parameters != 1 + expected_arity
        {
            return None;
        }
        let tuple_desc = callee_table.get(callee_table.peeled(callee_sig.arguments[1]))?;
        let TypeKind::Tuple(elems) = &tuple_desc.kind else {
            return None;
        };
        return args_match_slice(elems).then_some(RetainCallAbi::Positional);
    }
    if callee_sig.arguments.len() == (1 + expected_arity) as usize
        && callee_sig.abi.parameters == 1 + expected_arity
        && args_match_slice(&callee_sig.arguments[1..])
    {
        return Some(RetainCallAbi::Positional);
    }
    if callee_sig.arguments.len() == 2 && callee_sig.abi.parameters == 2 {
        let tuple_desc = callee_table.get(callee_table.peeled(callee_sig.arguments[1]))?;
        let TypeKind::Tuple(elems) = &tuple_desc.kind else {
            return None;
        };
        if args_match_slice(elems) {
            return Some(RetainCallAbi::Tuple);
        }
    }
    None
}

pub(super) fn resolve_retain_plan(
    item: &LinkItem,
    table: &BTreeMap<JsName, LinkItem>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    cx: &ReprCx<'_>,
    committed_rcfree: &BTreeSet<TypeId>,
) -> Option<RetainPlan> {
    if !matches!(
        kind,
        NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet
    ) {
        return None;
    }
    let interns = item.jir.interns()?;
    let types = &interns.types;
    let body = item.jir.body()?.as_fn()?;
    let sig = &body.signature;
    if sig.abi.spread.is_some()
        || sig.abi.caller_location
        || sig.arguments.len() != 2
        || sig.abi.parameters != 2
        || !types.is_zst(sig.result)
    {
        return None;
    }
    let map_desc = types.get(map_ty)?;
    let TypeKind::Adt { args, .. } = &map_desc.kind else {
        return None;
    };
    let k_peeled = types.peeled(*args.first()?);
    let v_peeled = if kind == NativeCollectionKind::StdHashMap {
        Some(types.peeled(*args.get(1)?))
    } else {
        None
    };
    let f_ty = sig.arguments[1];
    let f_peeled = types.peeled(f_ty);

    let mut matched: Option<(JsName, RetainCallAbi, &LinkItem)> = None;
    for block in &body.blocks {
        let Terminator::Call(call) = &block.terminator else {
            continue;
        };
        let Callee::Direct(callee_ref) = &call.callee else {
            continue;
        };
        let Some(link_str) = interns.str(callee_ref.link_name) else {
            continue;
        };
        let Some((callee_name, callee_item)) = table.get_key_value(link_str) else {
            continue;
        };
        let (Some(callee_sig), Some(callee_interns)) =
            (callee_item.jir.fn_signature(), callee_item.jir.interns())
        else {
            continue;
        };
        if let Some(call_abi) = match_retain_predicate_sig(
            &callee_interns.types,
            callee_sig,
            f_peeled,
            k_peeled,
            v_peeled,
        ) {
            match &matched {
                None => matched = Some((callee_name.clone(), call_abi, callee_item)),
                Some((prev, prev_abi, _)) if prev == callee_name && *prev_abi == call_abi => {}
                Some(_) => return None,
            }
        }
    }
    let (pred, inspected_callee) = if let Some((call_mut, call_abi, callee_item)) = matched {
        if let Some(inline_expr) =
            extract_pure_closure_key_pred(callee_item, f_peeled, k_peeled, call_abi)
        {
            (RetainPredicate::Inline(inline_expr), Some(call_mut))
        } else {
            (
                RetainPredicate::Call {
                    call_mut: call_mut.clone(),
                    call_abi,
                },
                Some(call_mut),
            )
        }
    } else {
        let inline_expr = extract_inlined_retain_key_pred(body, interns, table, k_peeled, f_ty)?;
        (RetainPredicate::Inline(inline_expr), None)
    };
    let f_drop_glue =
        if crate::lower::semantic_ops::drop::element_drop_is_trivially_nonthrowing_with_rcfree(
            types,
            interns,
            f_ty,
            committed_rcfree,
        ) {
            None
        } else {
            let glue = cx
                .drop_glue
                .get(&f_ty)
                .or_else(|| cx.drop_glue.get(&f_peeled))?;
            Some(JsName::from(glue.clone()))
        };
    Some(RetainPlan {
        pred,
        inspected_callee,
        f_ty,
        f_drop_glue,
    })
}

fn retain_zst_ref(desc: &TypeDescriptor) -> Expr {
    let align = desc.layout.align().unwrap_or(1).max(1);
    crate::ptr::slot(jsast::null(), jsast::num(align as f64))
}

fn retain_drop_arg(val_expr: Expr, desc: &TypeDescriptor) -> Expr {
    if desc.js.is_indirect {
        val_expr
    } else {
        crate::ptr::slot(jsast::array(vec![val_expr]), jsast::num(0))
    }
}

fn js_abort_stmt() -> Stmt {
    jsast::expr_stmt(jsast::call(
        jsast::member(jsast::id("__rt"), "js_abort"),
        vec![jsast::string("panic in a destructor during cleanup")],
    ))
}

fn wrap_cleanup_on_unwind(loop_stmts: Vec<Stmt>, cleanup_stmts: Vec<Stmt>) -> Vec<Stmt> {
    if cleanup_stmts.is_empty() {
        return loop_stmts;
    }
    let mut out = vec![Stmt::TryCatch {
        body: loop_stmts,
        binding: "$nme".to_owned(),
        handler: vec![
            Stmt::TryCatch {
                body: cleanup_stmts.clone(),
                binding: "$nme2".to_owned(),
                handler: vec![js_abort_stmt()],
            },
            jsast::throw(jsast::id("$nme")),
        ],
    }];
    out.extend(cleanup_stmts);
    out
}

fn decode_scalar_bits(expr: Expr, bits: u8, signed: bool, is_bool: bool) -> Expr {
    if is_bool {
        jsast::binary(BinOp::StrictNe, expr, jsast::num(0))
    } else if !signed {
        expr
    } else if bits == 32 {
        jsast::binary(BinOp::BitOr, expr, jsast::num(0))
    } else {
        let shift = 32 - u32::from(bits);
        jsast::binary(
            BinOp::Shr,
            jsast::binary(BinOp::Shl, expr, jsast::num(f64::from(shift))),
            jsast::num(f64::from(shift)),
        )
    }
}

fn classify_tuple_elem_bits(types: &TypeTable, ty: TypeId) -> Option<(u8, bool, bool)> {
    let desc = types.get(ty)?;
    if !desc.layout.is_sized() || desc.layout.is_zst() || desc.layout.has_own_drop() {
        return None;
    }
    match desc.kind {
        TypeKind::Bool => Some((1, false, true)),
        TypeKind::Char => Some((21, false, false)),
        TypeKind::Integer { signed, width } => {
            let bits = match width {
                mires_object::jir::types::IntWidth::W8 => 8,
                mires_object::jir::types::IntWidth::W16 => 16,
                mires_object::jir::types::IntWidth::W32 => 32,
                mires_object::jir::types::IntWidth::W64
                | mires_object::jir::types::IntWidth::W128 => return None,
            };
            Some((bits, signed, false))
        }
        TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::Slice(_)
        | TypeKind::Array { .. }
        | TypeKind::Tuple(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Adt { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Pattern(_)
        | TypeKind::Opaque => None,
    }
}

fn decode_retain_scalar_key(
    types: &TypeTable,
    k_desc: &TypeDescriptor,
    k_outer_desc: &TypeDescriptor,
    newtype_prop: Option<&str>,
    raw_k: Expr,
    key_is_bool: bool,
    str_repr: StrWireRepr,
) -> Option<Expr> {
    let inner = match &k_desc.kind {
        TypeKind::Bool => {
            if key_is_bool {
                jsast::binary(BinOp::StrictNe, raw_k, jsast::num(0))
            } else {
                raw_k
            }
        }
        TypeKind::Char => raw_k,
        TypeKind::Integer { width, .. } if width.bits() <= 64 => raw_k,
        TypeKind::Reference {
            pointee,
            mutable: false,
        } if !str_repr.is_fat() && types.get(*pointee).is_some_and(|p| p.kind == TypeKind::Str) => {
            raw_k
        }
        TypeKind::Adt { .. }
            if (k_desc.boundary_kind() == BoundaryKind::JsString
                && !k_desc.js.is_indirect
                && !k_desc.layout.has_own_drop())
                || map::is_fieldless_structural_eq_enum(types, k_desc) =>
        {
            raw_k
        }
        TypeKind::Tuple(elems) if elems.len() == 2 => {
            let (ab, asig, abool) = classify_tuple_elem_bits(types, elems[0])?;
            let (bb, bsig, bbool) = classify_tuple_elem_bits(types, elems[1])?;
            let total = ab + bb;
            if total > 52 {
                return None;
            }
            if total <= 32 {
                let a_raw = jsast::binary(BinOp::UShr, raw_k.clone(), jsast::num(f64::from(bb)));
                let b_mask = (1u32 << bb) - 1;
                let b_raw = jsast::binary(BinOp::BitAnd, raw_k, jsast::num(f64::from(b_mask)));
                jsast::array(vec![
                    decode_scalar_bits(a_raw, ab, asig, abool),
                    decode_scalar_bits(b_raw, bb, bsig, bbool),
                ])
            } else {
                let mult = (1u64 << bb) as f64;
                let a_raw = jsast::method_call(
                    jsast::id("Math"),
                    "floor",
                    vec![jsast::binary(BinOp::Div, raw_k.clone(), jsast::num(mult))],
                );
                let b_raw = jsast::binary(BinOp::Rem, raw_k, jsast::num(mult));
                jsast::array(vec![
                    decode_scalar_bits(a_raw, ab, asig, abool),
                    decode_scalar_bits(b_raw, bb, bsig, bbool),
                ])
            }
        }
        TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::Slice(_)
        | TypeKind::Array { .. }
        | TypeKind::Tuple(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Adt { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Pattern(_)
        | TypeKind::Opaque => return None,
    };
    let owned = if let Some(prop) = newtype_prop {
        jsast::object_of(vec![(prop, inner)])
    } else {
        inner
    };
    if k_outer_desc.js.is_indirect {
        Some(owned)
    } else {
        Some(crate::ptr::slot(jsast::array(vec![owned]), jsast::num(0)))
    }
}

fn emit_retain_predicate_call(
    plan: &RetainPlan,
    f_ref: Expr,
    k_ref: Expr,
    v_ref: Option<Expr>,
    inline_key: Option<Expr>,
) -> Result<Expr, String> {
    match &plan.pred {
        RetainPredicate::Call { call_mut, call_abi } => {
            let callee = jsast::id(call_mut.as_str());
            Ok(match (*call_abi, v_ref) {
                (RetainCallAbi::Positional, Some(vr)) => {
                    jsast::call(callee, vec![f_ref, k_ref, vr])
                }
                (RetainCallAbi::Positional, None) => jsast::call(callee, vec![f_ref, k_ref]),
                (RetainCallAbi::Tuple, Some(vr)) => {
                    jsast::call(callee, vec![f_ref, jsast::array(vec![k_ref, vr])])
                }
                (RetainCallAbi::Tuple, None) => {
                    jsast::call(callee, vec![f_ref, jsast::array(vec![k_ref])])
                }
            })
        }
        RetainPredicate::Inline(expr) => {
            let key_expr = inline_key.ok_or_else(|| {
                "legality.unsupported-retain inline predicate requires scalar key".to_owned()
            })?;
            Ok(emit_inlined_retain_expr(
                expr,
                &key_expr,
                &jsast::id("$native1"),
            ))
        }
    }
}

fn emit_drop_pair_stmts(
    v_drop: Option<(&JsName, Expr)>,
    k_drop: Option<(&JsName, Expr)>,
) -> Vec<Stmt> {
    match (v_drop, k_drop) {
        (None, None) => Vec::new(),
        (Some((vg, va)), None) => {
            vec![jsast::expr_stmt(jsast::call(
                jsast::id(vg.as_str()),
                vec![va],
            ))]
        }
        (None, Some((kg, ka))) => {
            vec![jsast::expr_stmt(jsast::call(
                jsast::id(kg.as_str()),
                vec![ka],
            ))]
        }
        (Some((vg, va)), Some((kg, ka))) => wrap_cleanup_on_unwind(
            vec![jsast::expr_stmt(jsast::call(
                jsast::id(vg.as_str()),
                vec![va],
            ))],
            vec![jsast::expr_stmt(jsast::call(
                jsast::id(kg.as_str()),
                vec![ka],
            ))],
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "retain native body emitter threads collection metadata, drop glues, storage, and retain plan"
)]
fn emit_retain_native_body(
    item: &LinkItem,
    table: &BTreeMap<JsName, LinkItem>,
    interns: &Interns,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    element_glue: Option<&JsName>,
    key_drop_glue: Option<&JsName>,
    storage: MapStorage,
    map_cfg: MapLowerConfig,
    proofs: &MapProofs,
    cx: &ReprCx<'_>,
    committed_rcfree: &BTreeSet<TypeId>,
    exact_body_deps: &mut BTreeSet<JsName>,
) -> Result<NativeBody, String> {
    let plan = resolve_retain_plan(item, table, kind, map_ty, cx, committed_rcfree)
        .ok_or_else(|| "legality.unsupported-retain cannot resolve retain predicate".to_owned())?;
    exact_body_deps.insert(item.name.clone());
    if let Some(ref callee_name) = plan.inspected_callee {
        exact_body_deps.insert(callee_name.clone());
    }
    let types = &interns.types;
    let map_desc = types
        .get(map_ty)
        .ok_or_else(|| "legality.missing-type missing map descriptor".to_owned())?;
    let TypeKind::Adt { args, .. } = &map_desc.kind else {
        return Err("legality.unsupported-retain non-ADT map".to_owned());
    };
    let raw_k_ty = *args
        .first()
        .ok_or_else(|| "legality.missing-type missing key type".to_owned())?;
    let k_outer_desc = types
        .get(raw_k_ty)
        .ok_or_else(|| "legality.missing-type missing outer key descriptor".to_owned())?;
    let (k_desc, newtype_prop) = match proofs
        .newtype_key
        .as_ref()
        .filter(|nt| nt.outer_ty == raw_k_ty)
    {
        Some(nt) => (
            types
                .get(nt.inner_ty)
                .ok_or_else(|| "legality.missing-type missing inner key descriptor".to_owned())?,
            nt.wrapper_prop.as_deref(),
        ),
        None => (k_outer_desc, None),
    };
    let v_desc = if kind == NativeCollectionKind::StdHashMap {
        let raw_v_ty = *args
            .get(1)
            .ok_or_else(|| "legality.missing-type missing val type".to_owned())?;
        Some(
            types
                .get(types.peeled(raw_v_ty))
                .ok_or_else(|| "legality.missing-type missing val descriptor".to_owned())?,
        )
    } else {
        None
    };
    let f_desc = types
        .get(types.peeled(plan.f_ty))
        .ok_or_else(|| "legality.missing-type missing closure descriptor".to_owned())?;
    let recv_expr = if map_desc.js.is_indirect {
        jsast::id("$native0")
    } else {
        crate::ptr::slot_element(jsast::id("$native0"))
    };

    let mut prelude = vec![jsast::const_("$nm", recv_expr)];
    let f_ref = if f_desc.layout.is_zst() {
        retain_zst_ref(f_desc)
    } else if f_desc.js.is_indirect
        || (matches!(plan.pred, RetainPredicate::Inline(_)) && plan.f_drop_glue.is_none())
    {
        jsast::id("$native1")
    } else {
        prelude.push(jsast::const_(
            "$nfb",
            jsast::array(vec![jsast::id("$native1")]),
        ));
        prelude.push(jsast::const_(
            "$nf",
            crate::ptr::slot(jsast::id("$nfb"), jsast::num(0)),
        ));
        jsast::id("$nf")
    };
    let f_cleanup = match &plan.f_drop_glue {
        Some(f_glue) => vec![jsast::expr_stmt(jsast::call(
            jsast::id(f_glue.as_str()),
            vec![f_ref.clone()],
        ))],
        None => Vec::new(),
    };
    let loop_stmts = match storage {
        MapStorage::JsMap { values, .. } => emit_retain_js_map(
            types,
            kind,
            values,
            false,
            map_cfg,
            k_desc,
            k_outer_desc,
            newtype_prop,
            v_desc,
            element_glue,
            key_drop_glue,
            &plan,
            f_ref,
        )?,
        MapStorage::AdaptiveStrMap { values, .. } => emit_retain_js_map(
            types,
            kind,
            values,
            true,
            map_cfg,
            k_desc,
            k_outer_desc,
            newtype_prop,
            v_desc,
            element_glue,
            key_drop_glue,
            &plan,
            f_ref,
        )?,
        MapStorage::Tier1(layout) => emit_retain_tier1(
            types,
            layout,
            map_cfg.str_repr,
            k_desc,
            k_outer_desc,
            newtype_prop,
            v_desc,
            element_glue,
            &plan,
            f_ref,
        )?,
        MapStorage::Tier1I64 { val, signed } => emit_retain_tier1_i64(
            types,
            val,
            signed,
            k_desc,
            k_outer_desc,
            newtype_prop,
            v_desc,
            element_glue,
            &plan,
            f_ref,
        )?,
        MapStorage::NestedStrMap { values, .. } => emit_retain_nested_str(
            types,
            kind,
            values,
            map_cfg,
            k_desc,
            v_desc,
            element_glue,
            &plan,
            f_ref,
        )?,
    };
    prelude.extend(wrap_cleanup_on_unwind(loop_stmts, f_cleanup));
    prelude.push(jsast::ret_void());
    Ok(NativeBody {
        parameters: vec!["$native0".to_owned(), "$native1".to_owned()],
        statements: prelude,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "Tier-2 JsMap/JsSet retain loop needs key/val descriptors, drop glues, and retain plan"
)]
fn emit_retain_js_map(
    types: &TypeTable,
    kind: NativeCollectionKind,
    values: JsMapValueMode,
    adaptive_str: bool,
    map_cfg: MapLowerConfig,
    k_desc: &TypeDescriptor,
    k_outer_desc: &TypeDescriptor,
    newtype_prop: Option<&str>,
    v_desc: Option<&TypeDescriptor>,
    element_glue: Option<&JsName>,
    key_drop_glue: Option<&JsName>,
    plan: &RetainPlan,
    f_ref: Expr,
) -> Result<Vec<Stmt>, String> {
    let nm = jsast::id("$nm");
    let emit_delete_stmts = || -> Vec<Stmt> {
        if adaptive_str {
            vec![
                jsast::expr_stmt(jsast::method_call(
                    jsast::id("Reflect"),
                    "deleteProperty",
                    vec![jsast::member(nm.clone(), "d"), jsast::id("$rk")],
                )),
                jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Sub,
                    jsast::AssignTarget::member(nm.clone(), "size"),
                    jsast::num(1),
                )),
            ]
        } else {
            vec![jsast::expr_stmt(jsast::method_call(
                nm.clone(),
                "delete",
                vec![jsast::id("$rk")],
            ))]
        }
    };
    if kind == NativeCollectionKind::StdHashSet {
        if map_cfg.preserve_key {
            if adaptive_str || matches!(plan.pred, RetainPredicate::Inline(_)) {
                return Err(
                    "legality.unsupported-retain preserve_key StdHashSet requires JsMap + call predicate"
                        .to_owned(),
                );
            }
            let k_ref = if k_outer_desc.js.is_indirect {
                jsast::id("$rv")
            } else {
                crate::ptr::slot(jsast::array(vec![jsast::id("$rv")]), jsast::num(0))
            };
            let call_expr = emit_retain_predicate_call(plan, f_ref, k_ref, None, None)?;
            let body = vec![
                jsast::const_("$ns", jsast::method_call(jsast::id("$nit"), "next", vec![])),
                jsast::if_(
                    jsast::member(jsast::id("$ns"), "done"),
                    vec![Stmt::Break(None)],
                ),
                jsast::const_("$np", jsast::member(jsast::id("$ns"), "value")),
                jsast::const_("$rk", jsast::index(jsast::id("$np"), jsast::num(0))),
                jsast::const_("$rv", jsast::index(jsast::id("$np"), jsast::num(1))),
                jsast::if_(
                    jsast::unary(jsast::UnOp::Not, call_expr),
                    emit_delete_stmts(),
                ),
            ];
            return Ok(vec![jsast::if_(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(nm.clone(), "size"),
                    jsast::num(0),
                ),
                vec![
                    jsast::const_("$nit", jsast::method_call(nm, "entries", vec![])),
                    jsast::while_(jsast::boolean(true), body),
                ],
            )]);
        }
        let mut body = vec![
            jsast::const_("$ns", jsast::method_call(jsast::id("$nit"), "next", vec![])),
            jsast::if_(
                jsast::member(jsast::id("$ns"), "done"),
                vec![Stmt::Break(None)],
            ),
            jsast::const_("$rk", jsast::member(jsast::id("$ns"), "value")),
        ];
        let inline_key = (newtype_prop.is_none()
            && !k_outer_desc.js.is_indirect
            && matches!(
                k_desc.kind,
                TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer {
                        width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                        ..
                    }
            ))
        .then(|| jsast::id("$rk"));
        let k_ref = if matches!(plan.pred, RetainPredicate::Inline(_)) {
            jsast::undefined()
        } else {
            decode_retain_scalar_key(
                types,
                k_desc,
                k_outer_desc,
                newtype_prop,
                jsast::id("$rk"),
                false,
                map_cfg.str_repr,
            )
            .ok_or_else(|| "legality.unsupported-retain non-reconstructible set key".to_owned())?
        };
        let call_expr = emit_retain_predicate_call(plan, f_ref, k_ref, None, inline_key)?;
        body.push(jsast::if_(
            jsast::unary(jsast::UnOp::Not, call_expr),
            emit_delete_stmts(),
        ));
        let iter_init = if adaptive_str {
            jsast::method_call(
                jsast::method_call(
                    jsast::id("Object"),
                    "keys",
                    vec![jsast::member(nm.clone(), "d")],
                ),
                "values",
                vec![],
            )
        } else {
            jsast::method_call(nm.clone(), "values", vec![])
        };
        return Ok(vec![jsast::if_(
            jsast::binary(BinOp::StrictNe, jsast::member(nm, "size"), jsast::num(0)),
            vec![
                jsast::const_("$nit", iter_init),
                jsast::while_(jsast::boolean(true), body),
            ],
        )]);
    }
    let v_desc = v_desc.ok_or_else(|| "legality.missing-type missing map value desc".to_owned())?;
    if values.is_unboxed() && !v_desc.layout.is_zst() && !v_desc.js.is_indirect {
        return Err("legality.unsupported-retain unboxed direct value in retain".to_owned());
    }
    let preserve = map_cfg.preserve_key;
    let mut body = vec![
        jsast::const_("$ns", jsast::method_call(jsast::id("$nit"), "next", vec![])),
        jsast::if_(
            jsast::member(jsast::id("$ns"), "done"),
            vec![Stmt::Break(None)],
        ),
        jsast::const_("$np", jsast::member(jsast::id("$ns"), "value")),
        jsast::const_("$rk", jsast::index(jsast::id("$np"), jsast::num(0))),
        jsast::const_("$rv", jsast::index(jsast::id("$np"), jsast::num(1))),
    ];
    let inline_key = (!preserve
        && newtype_prop.is_none()
        && !k_outer_desc.js.is_indirect
        && matches!(
            k_desc.kind,
            TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer {
                    width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                    ..
                }
        ))
    .then(|| jsast::id("$rk"));
    let k_ref = if matches!(plan.pred, RetainPredicate::Inline(_)) {
        jsast::undefined()
    } else if preserve {
        let orig_k = jsast::index(jsast::id("$rv"), jsast::num(1));
        if k_outer_desc.js.is_indirect {
            orig_k
        } else {
            crate::ptr::slot(jsast::array(vec![orig_k]), jsast::num(0))
        }
    } else {
        decode_retain_scalar_key(
            types,
            k_desc,
            k_outer_desc,
            newtype_prop,
            jsast::id("$rk"),
            false,
            map_cfg.str_repr,
        )
        .ok_or_else(|| "legality.unsupported-retain non-reconstructible map key".to_owned())?
    };
    let v_ref = if v_desc.layout.is_zst() {
        retain_zst_ref(v_desc)
    } else if v_desc.js.is_indirect {
        if preserve {
            jsast::index(jsast::id("$rv"), jsast::num(0))
        } else {
            jsast::id("$rv")
        }
    } else {
        crate::ptr::slot(jsast::id("$rv"), jsast::num(0))
    };
    let call_expr = emit_retain_predicate_call(plan, f_ref, k_ref, Some(v_ref), inline_key)?;
    let mut remove_stmts = emit_delete_stmts();
    let v_drop = element_glue.map(|g| {
        let arg = if v_desc.js.is_indirect {
            if preserve {
                jsast::index(jsast::id("$rv"), jsast::num(0))
            } else {
                jsast::id("$rv")
            }
        } else {
            crate::ptr::slot(jsast::id("$rv"), jsast::num(0))
        };
        (g, arg)
    });
    let k_drop = if preserve {
        key_drop_glue.map(|g| {
            (
                g,
                retain_drop_arg(jsast::index(jsast::id("$rv"), jsast::num(1)), k_outer_desc),
            )
        })
    } else {
        None
    };
    remove_stmts.extend(emit_drop_pair_stmts(v_drop, k_drop));
    body.push(jsast::if_(
        jsast::unary(jsast::UnOp::Not, call_expr),
        remove_stmts,
    ));
    let iter_init = if adaptive_str {
        jsast::method_call(
            jsast::method_call(
                jsast::id("Object"),
                "entries",
                vec![jsast::member(nm.clone(), "d")],
            ),
            "values",
            vec![],
        )
    } else {
        jsast::method_call(nm.clone(), "entries", vec![])
    };
    Ok(vec![jsast::if_(
        jsast::binary(BinOp::StrictNe, jsast::member(nm, "size"), jsast::num(0)),
        vec![
            jsast::const_("$nit", iter_init),
            jsast::while_(jsast::boolean(true), body),
        ],
    )])
}

#[expect(
    clippy::too_many_arguments,
    reason = "Tier-1 flat TypedArray retain loop needs layout, key/val descriptors, drop glue, and retain plan"
)]
fn emit_retain_tier1(
    types: &TypeTable,
    layout: Tier1Layout,
    str_repr: StrWireRepr,
    k_desc: &TypeDescriptor,
    k_outer_desc: &TypeDescriptor,
    newtype_prop: Option<&str>,
    v_desc: Option<&TypeDescriptor>,
    element_glue: Option<&JsName>,
    plan: &RetainPlan,
    f_ref: Expr,
) -> Result<Vec<Stmt>, String> {
    let nm = jsast::id("$nm");
    let nc = jsast::id("$nc");
    let nk = jsast::id("$nk");
    let ni = jsast::id("$ni");
    let nrem = jsast::id("$nrem");
    let raw_key = jsast::index(nk.clone(), ni.clone());
    let inline_key = (newtype_prop.is_none()
        && !k_outer_desc.js.is_indirect
        && matches!(
            k_desc.kind,
            TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer {
                    width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                    ..
                }
        ))
    .then(|| {
        if layout.key_is_bool {
            jsast::binary(BinOp::StrictNe, raw_key.clone(), jsast::num(0))
        } else {
            raw_key.clone()
        }
    });
    let k_ref = if matches!(plan.pred, RetainPredicate::Inline(_)) {
        jsast::undefined()
    } else if newtype_prop.is_none()
        && !layout.key_is_bool
        && !k_outer_desc.js.is_indirect
        && k_desc.layout.size() == Some(4)
        && matches!(
            k_desc.kind,
            TypeKind::Char
                | TypeKind::Integer {
                    width: IntWidth::W32,
                    ..
                }
        )
    {
        // Tier-1 stores 4-byte scalar keys directly in a flat TypedArray (`$nk`); point the
        // shared `&K` slot straight at `$nk[$ni]` instead of allocating `[k]` on every entry.
        crate::ptr::slot(nk, ni.clone())
    } else {
        decode_retain_scalar_key(
            types,
            k_desc,
            k_outer_desc,
            newtype_prop,
            raw_key,
            layout.key_is_bool,
            str_repr,
        )
        .ok_or_else(|| "legality.unsupported-retain non-reconstructible tier1 key".to_owned())?
    };
    let v_ref = if matches!(plan.pred, RetainPredicate::Inline(_)) {
        None
    } else {
        v_desc.map(|vd| {
            if vd.layout.is_zst() {
                retain_zst_ref(vd)
            } else if vd.js.is_indirect {
                jsast::index(jsast::member(nm.clone(), "v"), ni.clone())
            } else {
                crate::ptr::slot(jsast::member(nm.clone(), "v"), ni.clone())
            }
        })
    };
    let call_expr = emit_retain_predicate_call(plan, f_ref, k_ref, v_ref, inline_key)?;
    let mut del_stmts = Vec::new();
    let v_drop_arg = if let (Some(g), Some(vd)) = (element_glue, v_desc) {
        if vd.layout.is_zst() {
            Some((g, retain_zst_ref(vd)))
        } else {
            del_stmts.push(jsast::const_(
                "$dv",
                jsast::index(jsast::member(nm.clone(), "v"), ni.clone()),
            ));
            Some((g, retain_drop_arg(jsast::id("$dv"), vd)))
        }
    } else {
        None
    };
    del_stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::index(nc.clone(), ni.clone()),
        jsast::num(1),
    ));
    del_stmts.push(jsast::expr_stmt(jsast::compound_assign(
        CompoundOp::Sub,
        jsast::AssignTarget::member(nm.clone(), "size"),
        jsast::num(1),
    )));
    del_stmts.push(jsast::expr_stmt(jsast::compound_assign(
        CompoundOp::Add,
        jsast::AssignTarget::member(nm.clone(), "tomb"),
        jsast::num(1),
    )));
    if layout.val.is_js_array() {
        del_stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::member(nm.clone(), "v"), ni.clone()),
            jsast::undefined(),
        ));
    }
    del_stmts.extend(emit_drop_pair_stmts(v_drop_arg, None));
    let scan_stmts = vec![
        jsast::const_("$nc", jsast::member(nm.clone(), "c")),
        jsast::const_("$nk", jsast::member(nm.clone(), "k")),
        jsast::let_("$nrem", jsast::member(nm.clone(), "size")),
        jsast::let_("$ni", jsast::num(0)),
        jsast::while_(
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Gt, nrem, jsast::num(0)),
                jsast::binary(BinOp::Lt, ni.clone(), jsast::member(nc.clone(), "length")),
            ),
            vec![
                jsast::if_(
                    jsast::binary(BinOp::Ge, jsast::index(nc.clone(), ni), jsast::num(128)),
                    vec![
                        jsast::expr_stmt(jsast::compound_assign(
                            CompoundOp::Sub,
                            jsast::AssignTarget::ident("$nrem"),
                            jsast::num(1),
                        )),
                        jsast::if_(jsast::unary(jsast::UnOp::Not, call_expr), del_stmts),
                    ],
                ),
                jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::AssignTarget::ident("$ni"),
                    jsast::num(1),
                )),
            ],
        ),
        jsast::if_(
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(nm.clone(), "size"),
                    jsast::num(0),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(nm.clone(), "tomb"),
                    jsast::num(0),
                ),
            ),
            vec![
                jsast::expr_stmt(jsast::method_call(nc, "fill", vec![jsast::num(0)])),
                jsast::assign_stmt(
                    jsast::AssignTarget::member(nm.clone(), "tomb"),
                    jsast::num(0),
                ),
            ],
        ),
    ];
    Ok(vec![jsast::if_(
        jsast::binary(BinOp::StrictNe, jsast::member(nm, "size"), jsast::num(0)),
        scan_stmts,
    )])
}

#[expect(
    clippy::too_many_arguments,
    reason = "Tier1I64 retain loop handles both 64-bit integers and 2-column IntPair64 keys"
)]
fn emit_retain_tier1_i64(
    types: &TypeTable,
    val: map::Tier1ValKind,
    signed: bool,
    k_desc: &TypeDescriptor,
    k_outer_desc: &TypeDescriptor,
    newtype_prop: Option<&str>,
    v_desc: Option<&TypeDescriptor>,
    element_glue: Option<&JsName>,
    plan: &RetainPlan,
    f_ref: Expr,
) -> Result<Vec<Stmt>, String> {
    let nm = jsast::id("$nm");
    let nc = jsast::id("$nc");
    let ni = jsast::id("$ni");
    let lo_expr = jsast::index(jsast::member(nm.clone(), "kl"), ni.clone());
    let hi_expr = jsast::index(jsast::member(nm.clone(), "kh"), ni.clone());
    let inner_k = match &k_desc.kind {
        TypeKind::Tuple(elems) if elems.len() == 2 => {
            let (ab, asig, abool) = classify_tuple_elem_bits(types, elems[0])
                .ok_or_else(|| "legality.unsupported-retain invalid IntPair64 elem 0".to_owned())?;
            let (bb, bsig, bbool) = classify_tuple_elem_bits(types, elems[1])
                .ok_or_else(|| "legality.unsupported-retain invalid IntPair64 elem 1".to_owned())?;
            jsast::array(vec![
                decode_scalar_bits(lo_expr, ab, asig, abool),
                decode_scalar_bits(hi_expr, bb, bsig, bbool),
            ])
        }
        TypeKind::Integer {
            width: mires_object::jir::types::IntWidth::W64,
            ..
        } => {
            let combined = jsast::binary(
                BinOp::BitOr,
                jsast::binary(
                    BinOp::Shl,
                    jsast::call(jsast::id("BigInt"), vec![hi_expr]),
                    Expr::BigInt("32".to_owned()),
                ),
                jsast::call(jsast::id("BigInt"), vec![lo_expr]),
            );
            if signed {
                jsast::method_call(
                    jsast::id("BigInt"),
                    "asIntN",
                    vec![jsast::num(64), combined],
                )
            } else {
                combined
            }
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::Slice(_)
        | TypeKind::Array { .. }
        | TypeKind::Tuple(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Adt { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Pattern(_)
        | TypeKind::Opaque => {
            return Err("legality.unsupported-retain invalid Tier1I64 key".to_owned());
        }
    };
    let owned_k = if let Some(prop) = newtype_prop {
        jsast::object_of(vec![(prop, inner_k)])
    } else {
        inner_k
    };
    let k_ref = if k_outer_desc.js.is_indirect {
        owned_k
    } else {
        crate::ptr::slot(jsast::array(vec![owned_k]), jsast::num(0))
    };
    let v_ref = v_desc.map(|vd| {
        if vd.layout.is_zst() {
            retain_zst_ref(vd)
        } else if vd.js.is_indirect {
            jsast::index(jsast::member(nm.clone(), "v"), ni.clone())
        } else {
            crate::ptr::slot(jsast::member(nm.clone(), "v"), ni.clone())
        }
    });
    let call_expr = emit_retain_predicate_call(plan, f_ref, k_ref, v_ref, None)?;
    let mut del_stmts = Vec::new();
    let v_drop_arg = if let (Some(g), Some(vd)) = (element_glue, v_desc) {
        if vd.layout.is_zst() {
            Some((g, retain_zst_ref(vd)))
        } else {
            del_stmts.push(jsast::const_(
                "$dv",
                jsast::index(jsast::member(nm.clone(), "v"), ni.clone()),
            ));
            Some((g, retain_drop_arg(jsast::id("$dv"), vd)))
        }
    } else {
        None
    };
    del_stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::index(nc.clone(), ni.clone()),
        jsast::num(1),
    ));
    del_stmts.push(jsast::expr_stmt(jsast::compound_assign(
        CompoundOp::Sub,
        jsast::AssignTarget::member(nm.clone(), "size"),
        jsast::num(1),
    )));
    del_stmts.push(jsast::expr_stmt(jsast::compound_assign(
        CompoundOp::Add,
        jsast::AssignTarget::member(nm.clone(), "tomb"),
        jsast::num(1),
    )));
    if val.is_js_array() {
        del_stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::member(nm.clone(), "v"), ni.clone()),
            jsast::undefined(),
        ));
    }
    del_stmts.extend(emit_drop_pair_stmts(v_drop_arg, None));
    let nrem = jsast::id("$nrem");
    let scan_stmts = vec![
        jsast::const_("$nc", jsast::member(nm.clone(), "c")),
        jsast::let_("$nrem", jsast::member(nm.clone(), "size")),
        jsast::let_("$ni", jsast::num(0)),
        jsast::while_(
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Gt, nrem, jsast::num(0)),
                jsast::binary(BinOp::Lt, ni.clone(), jsast::member(nc.clone(), "length")),
            ),
            vec![
                jsast::if_(
                    jsast::binary(BinOp::Ge, jsast::index(nc.clone(), ni), jsast::num(128)),
                    vec![
                        jsast::expr_stmt(jsast::compound_assign(
                            CompoundOp::Sub,
                            jsast::AssignTarget::ident("$nrem"),
                            jsast::num(1),
                        )),
                        jsast::if_(jsast::unary(jsast::UnOp::Not, call_expr), del_stmts),
                    ],
                ),
                jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::AssignTarget::ident("$ni"),
                    jsast::num(1),
                )),
            ],
        ),
        jsast::if_(
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(nm.clone(), "size"),
                    jsast::num(0),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(nm.clone(), "tomb"),
                    jsast::num(0),
                ),
            ),
            vec![
                jsast::expr_stmt(jsast::method_call(nc, "fill", vec![jsast::num(0)])),
                jsast::assign_stmt(
                    jsast::AssignTarget::member(nm.clone(), "tomb"),
                    jsast::num(0),
                ),
            ],
        ),
    ];
    Ok(vec![jsast::if_(
        jsast::binary(BinOp::StrictNe, jsast::member(nm, "size"), jsast::num(0)),
        scan_stmts,
    )])
}

#[expect(
    clippy::too_many_arguments,
    reason = "NestedStrMap retain loop handles (&str, &str) 2-level maps and sets"
)]
fn emit_retain_nested_str(
    types: &TypeTable,
    kind: NativeCollectionKind,
    values: JsMapValueMode,
    map_cfg: MapLowerConfig,
    k_desc: &TypeDescriptor,
    v_desc: Option<&TypeDescriptor>,
    element_glue: Option<&JsName>,
    plan: &RetainPlan,
    f_ref: Expr,
) -> Result<Vec<Stmt>, String> {
    if map_cfg.preserve_key || map_cfg.str_repr.is_fat() {
        return Err("legality.unsupported-retain nested string pair with owned/fat key".to_owned());
    }
    let TypeKind::Tuple(elems) = &k_desc.kind else {
        return Err("legality.unsupported-retain non-tuple nested str key".to_owned());
    };
    let both_str_ref = elems.len() == 2
        && elems.iter().all(|&e| {
            types.get(e).is_some_and(|d| {
                matches!(
                    d.kind,
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    } if types.get(pointee).is_some_and(|p| p.kind == TypeKind::Str)
                )
            })
        });
    if !both_str_ref {
        return Err("legality.unsupported-retain nested String key cannot reconstruct".to_owned());
    }
    let nm = jsast::id("$nm");
    let k_ref = jsast::array(vec![jsast::id("$k0"), jsast::id("$k1")]);
    let (inner_iter_method, inner_step_stmts, v_ref, v_drop) =
        if kind == NativeCollectionKind::StdHashSet {
            (
                "values",
                vec![jsast::const_(
                    "$k1",
                    jsast::member(jsast::id("$ns1"), "value"),
                )],
                None,
                None,
            )
        } else {
            let vd = v_desc.ok_or_else(|| "legality.missing-type missing val desc".to_owned())?;
            if values.is_unboxed() && !vd.layout.is_zst() && !vd.js.is_indirect {
                return Err("legality.unsupported-retain unboxed nested str val".to_owned());
            }
            let vr = if vd.layout.is_zst() {
                retain_zst_ref(vd)
            } else if vd.js.is_indirect {
                jsast::id("$rv")
            } else {
                crate::ptr::slot(jsast::id("$rv"), jsast::num(0))
            };
            let vdrop = element_glue.map(|g| {
                let arg = if vd.js.is_indirect {
                    jsast::id("$rv")
                } else {
                    crate::ptr::slot(jsast::id("$rv"), jsast::num(0))
                };
                (g, arg)
            });
            (
                "entries",
                vec![
                    jsast::const_("$np1", jsast::member(jsast::id("$ns1"), "value")),
                    jsast::const_("$k1", jsast::index(jsast::id("$np1"), jsast::num(0))),
                    jsast::const_("$rv", jsast::index(jsast::id("$np1"), jsast::num(1))),
                ],
                Some(vr),
                vdrop,
            )
        };
    let call_expr = emit_retain_predicate_call(plan, f_ref, k_ref, v_ref, None)?;
    let mut del_stmts = vec![
        jsast::expr_stmt(jsast::method_call(
            jsast::id("$im"),
            "delete",
            vec![jsast::id("$k1")],
        )),
        jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Sub,
            jsast::AssignTarget::member(nm.clone(), "size"),
            jsast::num(1),
        )),
    ];
    del_stmts.extend(emit_drop_pair_stmts(v_drop, None));
    let mut inner_body = vec![
        jsast::const_(
            "$ns1",
            jsast::method_call(jsast::id("$nit1"), "next", vec![]),
        ),
        jsast::if_(
            jsast::member(jsast::id("$ns1"), "done"),
            vec![Stmt::Break(None)],
        ),
    ];
    inner_body.extend(inner_step_stmts);
    inner_body.push(jsast::if_(
        jsast::unary(jsast::UnOp::Not, call_expr),
        del_stmts,
    ));
    Ok(vec![jsast::if_(
        jsast::binary(
            BinOp::StrictNe,
            jsast::member(nm.clone(), "size"),
            jsast::num(0),
        ),
        vec![
            jsast::const_(
                "$nit0",
                jsast::method_call(jsast::member(nm.clone(), "m"), "entries", vec![]),
            ),
            jsast::while_(
                jsast::boolean(true),
                vec![
                    jsast::const_(
                        "$ns0",
                        jsast::method_call(jsast::id("$nit0"), "next", vec![]),
                    ),
                    jsast::if_(
                        jsast::member(jsast::id("$ns0"), "done"),
                        vec![Stmt::Break(None)],
                    ),
                    jsast::const_("$np0", jsast::member(jsast::id("$ns0"), "value")),
                    jsast::const_("$k0", jsast::index(jsast::id("$np0"), jsast::num(0))),
                    jsast::const_("$im", jsast::index(jsast::id("$np0"), jsast::num(1))),
                    jsast::const_(
                        "$nit1",
                        jsast::method_call(jsast::id("$im"), inner_iter_method, vec![]),
                    ),
                    jsast::while_(jsast::boolean(true), inner_body),
                    jsast::if_(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(jsast::id("$im"), "size"),
                            jsast::num(0),
                        ),
                        vec![jsast::expr_stmt(jsast::method_call(
                            jsast::member(nm, "m"),
                            "delete",
                            vec![jsast::id("$k0")],
                        ))],
                    ),
                ],
            ),
        ],
    )])
}

fn rc_str_extract_expr(
    types: &TypeTable,
    interns: &Interns,
    k_desc: &TypeDescriptor,
    arg: Expr,
    is_ref_lookup: bool,
) -> Option<(Option<Stmt>, Expr)> {
    let base = if is_ref_lookup && !k_desc.js.is_indirect {
        crate::ptr::slot_element(arg)
    } else if k_desc.js.is_indirect {
        let fields = types.struct_fields(k_desc.id)?;
        let fname = if fields.is_empty() {
            "ptr".to_owned()
        } else {
            let mut real = fields.iter().filter(|f| !types.is_zst(f.ty));
            let first = real.next()?;
            if real.next().is_some() {
                return None;
            }
            match first.key {
                FieldKey::Name(id) => interns.str(id)?.to_owned(),
                FieldKey::Index(i) => format!("_{i}"),
                FieldKey::Transparent => return None,
            }
        };
        jsast::member(arg, fname)
    } else {
        arg
    };
    let setup = jsast::const_("$nmr", base);
    let r = jsast::id("$nmr");
    let expr = jsast::cond(
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(jsast::UnOp::TypeOf, r.clone()),
            jsast::string("string"),
        ),
        r.clone(),
        jsast::member(jsast::member(r, "$p"), "$v"),
    );
    Some((Some(setup), expr))
}

fn extract_option_none_some_layout(
    types: &TypeTable,
    interns: &Interns,
    opt_ty: TypeId,
) -> Result<(u32, u32, String), String> {
    let opt_desc = types
        .get(types.peeled(opt_ty))
        .ok_or_else(|| "legality.missing-type missing Option desc".to_owned())?;
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &opt_desc.kind
    else {
        return Err("legality.unsupported-key-drop return not Option".to_owned());
    };
    let (mut none_idx, mut some_info) = (None, None);
    for (idx, v) in variants.iter().enumerate() {
        match v.fields.as_slice() {
            [] => none_idx = Some(idx as u32),
            [f] => {
                let fname = match f.key {
                    FieldKey::Name(id) => interns
                        .str(id)
                        .ok_or_else(|| "legality.missing-type field name".to_owned())?
                        .to_owned(),
                    FieldKey::Index(i) => format!("_{i}"),
                    FieldKey::Transparent => {
                        return Err("legality.unsupported-key-drop transparent".to_owned())
                    }
                };
                some_info = Some((idx as u32, fname));
            }
            _ => return Err("legality.unsupported-key-drop option shape".to_owned()),
        }
    }
    let (Some(none_idx), Some((some_idx, some_field))) = (none_idx, some_info) else {
        return Err("legality.unsupported-key-drop option variants".to_owned());
    };
    Ok((none_idx, some_idx, some_field))
}

fn emit_key_drop_insert(
    lcx: &LowerCx<'_>,
    recv_expr: Expr,
    k_desc: &TypeDescriptor,
    v_desc: &TypeDescriptor,
    key_drop_glue: &JsName,
) -> Result<NativeBody, String> {
    if lcx.sig.arguments.len() != 3 || lcx.sig.abi.parameters != 3 {
        return Err("legality.unsupported-key-drop insert arity mismatch".to_owned());
    }
    let types = lcx.table;
    let (setup, key_expr) =
        rc_str_extract_expr(types, lcx.interns, k_desc, jsast::id("$native1"), false)
            .ok_or_else(|| "legality.unsupported-key-drop Rc<str> extract".to_owned())?;
    let (none_idx, some_idx, some_field) =
        extract_option_none_some_layout(types, lcx.interns, lcx.sig.result)?;
    let none_e =
        crate::lower::js::value::enum_value(types, lcx.interns, lcx.sig.result, none_idx, vec![])
            .ok_or_else(|| "legality.unsupported-key-drop none_value".to_owned())?;
    let insert_val = if v_desc.layout.is_zst() {
        jsast::num(0)
    } else {
        jsast::id("$native2")
    };
    let mut stmts = vec![jsast::const_("$nm", recv_expr)];
    if let Some(s) = setup {
        stmts.push(s);
    }
    stmts.push(jsast::const_("$nmk", key_expr));
    stmts.push(jsast::const_(
        "$nmp",
        jsast::method_call(jsast::id("$nm"), "get", vec![jsast::id("$nmk")]),
    ));
    stmts.push(jsast::if_(
        jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
        vec![
            jsast::expr_stmt(jsast::method_call(
                jsast::id("$nm"),
                "set",
                vec![
                    jsast::id("$nmk"),
                    jsast::array(vec![insert_val.clone(), jsast::id("$native1")]),
                ],
            )),
            jsast::ret(none_e),
        ],
    ));
    let old_payload = if v_desc.layout.is_zst() {
        jsast::undefined()
    } else {
        stmts.push(jsast::const_(
            "$nmo",
            jsast::index(jsast::id("$nmp"), jsast::num(0)),
        ));
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id("$nmp"), jsast::num(0)),
            insert_val,
        ));
        jsast::id("$nmo")
    };
    // Rust `HashMap::insert` preserves the existing stored key and drops the new key.
    stmts.push(jsast::expr_stmt(jsast::call(
        jsast::id(key_drop_glue.as_str()),
        vec![retain_drop_arg(jsast::id("$native1"), k_desc)],
    )));
    let some_e = crate::lower::js::value::enum_value(
        types,
        lcx.interns,
        lcx.sig.result,
        some_idx,
        vec![(some_field, old_payload)],
    )
    .ok_or_else(|| "legality.unsupported-key-drop some_value".to_owned())?;
    stmts.push(jsast::ret(some_e));
    Ok(NativeBody {
        parameters: vec![
            "$native0".to_owned(),
            "$native1".to_owned(),
            "$native2".to_owned(),
        ],
        statements: stmts,
    })
}

fn emit_key_drop_remove(
    lcx: &LowerCx<'_>,
    recv_expr: Expr,
    k_desc: &TypeDescriptor,
    v_desc: &TypeDescriptor,
    key_drop_glue: &JsName,
) -> Result<NativeBody, String> {
    if lcx.sig.arguments.len() != 2 || lcx.sig.abi.parameters != 2 {
        return Err("legality.unsupported-key-drop remove arity mismatch".to_owned());
    }
    let types = lcx.table;
    let arg1_desc = types
        .get(types.peeled(lcx.sig.arguments[1]))
        .ok_or_else(|| "legality.missing-type missing remove arg1".to_owned())?;
    let TypeKind::Reference {
        pointee,
        mutable: false,
    } = arg1_desc.kind
    else {
        return Err("legality.unsupported-key-drop remove arg1 not &Q".to_owned());
    };
    let q_ty = types.peeled(pointee);
    let q_desc = types
        .get(q_ty)
        .ok_or_else(|| "legality.missing-type missing Q desc".to_owned())?;
    let (setup, key_expr) = if q_desc.kind == TypeKind::Str {
        (None, jsast::id("$native1"))
    } else if q_ty == k_desc.id {
        rc_str_extract_expr(types, lcx.interns, k_desc, jsast::id("$native1"), true)
            .ok_or_else(|| "legality.unsupported-key-drop Rc<str> lookup".to_owned())?
    } else {
        return Err("legality.unsupported-key-drop unsupported remove Q".to_owned());
    };
    let (none_idx, some_idx, some_field) =
        extract_option_none_some_layout(types, lcx.interns, lcx.sig.result)?;
    let none_e =
        crate::lower::js::value::enum_value(types, lcx.interns, lcx.sig.result, none_idx, vec![])
            .ok_or_else(|| "legality.unsupported-key-drop none_value".to_owned())?;
    let payload = if v_desc.layout.is_zst() {
        jsast::undefined()
    } else {
        jsast::index(jsast::id("$nmp"), jsast::num(0))
    };
    let some_e = crate::lower::js::value::enum_value(
        types,
        lcx.interns,
        lcx.sig.result,
        some_idx,
        vec![(some_field, payload)],
    )
    .ok_or_else(|| "legality.unsupported-key-drop some_value".to_owned())?;
    let mut stmts = vec![jsast::const_("$nm", recv_expr)];
    if let Some(s) = setup {
        stmts.push(s);
    }
    stmts.push(jsast::const_("$nmk", key_expr));
    stmts.push(jsast::const_(
        "$nmp",
        jsast::method_call(jsast::id("$nm"), "get", vec![jsast::id("$nmk")]),
    ));
    stmts.push(jsast::if_(
        jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
        vec![jsast::ret(none_e)],
    ));
    stmts.push(jsast::expr_stmt(jsast::method_call(
        jsast::id("$nm"),
        "delete",
        vec![jsast::id("$nmk")],
    )));
    stmts.push(jsast::expr_stmt(jsast::call(
        jsast::id(key_drop_glue.as_str()),
        vec![retain_drop_arg(
            jsast::index(jsast::id("$nmp"), jsast::num(1)),
            k_desc,
        )],
    )));
    stmts.push(jsast::ret(some_e));
    Ok(NativeBody {
        parameters: vec!["$native0".to_owned(), "$native1".to_owned()],
        statements: stmts,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "emits key-dropping Tier-2 JsMap override bodies for non-rcfree Rc<str>/Arc<str> keys"
)]
#[expect(
    clippy::too_many_lines,
    reason = "dispatches all collection key-drop override operations across JsMap/Tier1 storage modes"
)]
fn try_emit_key_drop_override_body(
    lcx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: CollectionItemOp,
    map_ty: TypeId,
    storage: MapStorage,
    map_cfg: MapLowerConfig,
    element_glue: Option<&JsName>,
    key_drop_glue: &JsName,
) -> Result<Option<NativeBody>, String> {
    if kind != NativeCollectionKind::StdHashMap || map_cfg.str_repr.is_fat() {
        return Err(
            "legality.unsupported-key-drop key_drop_glue requires StdHashMap + non-fat &str"
                .to_owned(),
        );
    }
    let MapStorage::JsMap { values, iter } = storage else {
        return Err("legality.unsupported-key-drop key_drop_glue requires JsMap".to_owned());
    };
    if !map_cfg.preserve_key || values.is_unboxed() {
        return Err(
            "legality.unsupported-key-drop key_drop_glue requires boxed preserve_key".to_owned(),
        );
    }
    let types = lcx.table;
    let map_desc = types
        .get(map_ty)
        .ok_or_else(|| "legality.missing-type missing map desc".to_owned())?;
    let TypeKind::Adt { args, .. } = &map_desc.kind else {
        return Err("legality.missing-type non-ADT map".to_owned());
    };
    let k_ty = *args
        .first()
        .ok_or_else(|| "legality.missing-type missing key ty".to_owned())?;
    let v_ty = *args
        .get(1)
        .ok_or_else(|| "legality.missing-type missing val ty".to_owned())?;
    let k_desc = types
        .get(k_ty)
        .ok_or_else(|| "legality.missing-type missing key desc".to_owned())?;
    let v_desc = types
        .get(types.peeled(v_ty))
        .ok_or_else(|| "legality.missing-type missing val desc".to_owned())?;
    let recv_expr = if map_desc.js.is_indirect {
        jsast::id("$native0")
    } else {
        crate::ptr::slot_element(jsast::id("$native0"))
    };

    let make_entry_drop_loop = |arr_id: &str, idx_id: &str| -> Stmt {
        let entry = jsast::id("$nmv");
        let v_drop = element_glue.map(|g| {
            let va = if v_desc.js.is_indirect {
                jsast::index(entry.clone(), jsast::num(0))
            } else {
                crate::ptr::slot(entry.clone(), jsast::num(0))
            };
            (g, va)
        });
        let k_drop = Some((
            key_drop_glue,
            retain_drop_arg(jsast::index(entry.clone(), jsast::num(1)), k_desc),
        ));
        let mut step = vec![
            jsast::const_("$nmv", jsast::index(jsast::id(arr_id), jsast::id(idx_id))),
            jsast::assign_stmt(
                jsast::AssignTarget::ident(idx_id),
                jsast::binary(BinOp::Add, jsast::id(idx_id), jsast::num(1)),
            ),
        ];
        step.extend(emit_drop_pair_stmts(v_drop, k_drop));
        jsast::while_(
            jsast::binary(
                BinOp::Lt,
                jsast::id(idx_id),
                jsast::member(jsast::id(arr_id), "length"),
            ),
            step,
        )
    };

    match op {
        CollectionItemOp::Basic(MapOp::Drop | MapOp::Clear) => {
            let clear_map = op == CollectionItemOp::Basic(MapOp::Clear);
            let mut stmts = vec![
                jsast::const_("$nm", recv_expr),
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(jsast::id("$nm"), "size"),
                        jsast::num(0),
                    ),
                    vec![jsast::ret_void()],
                ),
                jsast::const_(
                    "$nma",
                    jsast::method_call(
                        jsast::id("Array"),
                        "from",
                        vec![jsast::method_call(jsast::id("$nm"), "values", vec![])],
                    ),
                ),
            ];
            if clear_map {
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    jsast::id("$nm"),
                    "clear",
                    vec![],
                )));
            }
            stmts.push(jsast::let_("$nmi", jsast::num(0)));
            stmts.push(Stmt::TryCatch {
                body: vec![make_entry_drop_loop("$nma", "$nmi")],
                binding: "$nme".to_owned(),
                handler: vec![
                    Stmt::TryCatch {
                        body: vec![make_entry_drop_loop("$nma", "$nmi")],
                        binding: "$nme2".to_owned(),
                        handler: vec![js_abort_stmt()],
                    },
                    jsast::throw(jsast::id("$nme")),
                ],
            });
            stmts.push(jsast::ret_void());
            Ok(Some(NativeBody {
                parameters: vec!["$native0".to_owned()],
                statements: stmts,
            }))
        }
        CollectionItemOp::Basic(MapOp::Insert) => Ok(Some(emit_key_drop_insert(
            lcx,
            recv_expr,
            k_desc,
            v_desc,
            key_drop_glue,
        )?)),
        CollectionItemOp::Basic(MapOp::Remove) => Ok(Some(emit_key_drop_remove(
            lcx,
            recv_expr,
            k_desc,
            v_desc,
            key_drop_glue,
        )?)),
        CollectionItemOp::HashAux(HashAuxOp::OccupiedRemove) => {
            let e = jsast::id("$native0");
            let ret_val = if v_desc.layout.is_zst() {
                jsast::undefined()
            } else {
                jsast::index(jsast::id("$nmp"), jsast::num(0))
            };
            Ok(Some(NativeBody {
                parameters: vec!["$native0".to_owned()],
                statements: vec![
                    jsast::const_("$nmp", jsast::member(e.clone(), "v")),
                    jsast::expr_stmt(jsast::method_call(
                        jsast::member(e.clone(), "m"),
                        "delete",
                        vec![jsast::member(e, "k")],
                    )),
                    jsast::expr_stmt(jsast::call(
                        jsast::id(key_drop_glue.as_str()),
                        vec![retain_drop_arg(
                            jsast::index(jsast::id("$nmp"), jsast::num(1)),
                            k_desc,
                        )],
                    )),
                    jsast::ret(ret_val),
                ],
            }))
        }
        CollectionItemOp::HashAux(HashAuxOp::IterDrop(
            family @ (HashIterFamily::MapIntoIter
            | HashIterFamily::MapIntoValues
            | HashIterFamily::MapIntoKeys),
        )) => {
            let e = jsast::id("$native0");
            let mut stmts = if iter.is_snapshot_for(family) {
                vec![
                    jsast::const_("$nma", jsast::member(e.clone(), "a")),
                    jsast::let_("$nmi", jsast::member(e, "i")),
                ]
            } else {
                vec![
                    jsast::if_(
                        jsast::binary(
                            BinOp::Or,
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::member(e.clone(), "n"),
                                jsast::num(0),
                            ),
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::member(e.clone(), "it"),
                                jsast::null(),
                            ),
                        ),
                        vec![jsast::ret_void()],
                    ),
                    jsast::const_(
                        "$nma",
                        jsast::method_call(
                            jsast::id("Array"),
                            "from",
                            vec![jsast::member(e, "it")],
                        ),
                    ),
                    jsast::let_("$nmi", jsast::num(0)),
                ]
            };
            stmts.push(Stmt::TryCatch {
                body: vec![make_entry_drop_loop("$nma", "$nmi")],
                binding: "$nme".to_owned(),
                handler: vec![
                    Stmt::TryCatch {
                        body: vec![make_entry_drop_loop("$nma", "$nmi")],
                        binding: "$nme2".to_owned(),
                        handler: vec![js_abort_stmt()],
                    },
                    jsast::throw(jsast::id("$nme")),
                ],
            });
            stmts.push(jsast::ret_void());
            Ok(Some(NativeBody {
                parameters: vec!["$native0".to_owned()],
                statements: stmts,
            }))
        }
        CollectionItemOp::Basic(MapOp::Entry)
        | CollectionItemOp::HashAux(
            HashAuxOp::VacantDrop | HashAuxOp::IterNext(HashIterFamily::MapIntoValues),
        ) => Err(
            "legality.unsupported-key-drop entry/into_values require key drop with non-rcfree Rc<str>"
                .to_owned(),
        ),
        CollectionItemOp::Basic(
            MapOp::New
            | MapOp::WithCapacity
            | MapOp::WithHasher
            | MapOp::WithCapacityAndHasher
            | MapOp::FromIter
            | MapOp::Clone
            | MapOp::Len
            | MapOp::IsEmpty
            | MapOp::ContainsKey
            | MapOp::Get
            | MapOp::GetKeyValue
            | MapOp::GetMut
            | MapOp::RemoveEntry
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
            | HashAuxOp::OccupiedRemoveEntry
            | HashAuxOp::VacantKey
            | HashAuxOp::VacantIntoKey
            | HashAuxOp::VacantInsert
            | HashAuxOp::VacantInsertEntry
            | HashAuxOp::IterNext(
                HashIterFamily::MapIter
                | HashIterFamily::MapIterMut
                | HashIterFamily::MapKeys
                | HashIterFamily::MapValues
                | HashIterFamily::MapValuesMut
                | HashIterFamily::MapIntoIter
                | HashIterFamily::MapIntoKeys
                | HashIterFamily::SetIter
                | HashIterFamily::SetIntoIter
                | HashIterFamily::HostIter
                | HashIterFamily::HostIterMut
                | HashIterFamily::HostKeys,
            )
            | HashAuxOp::IterSizeHint(_)
            | HashAuxOp::IterLen(_)
            | HashAuxOp::IterClone(_)
            | HashAuxOp::IterDefault(_)
            | HashAuxOp::IterDrop(
                HashIterFamily::MapIter
                | HashIterFamily::MapIterMut
                | HashIterFamily::MapKeys
                | HashIterFamily::MapValues
                | HashIterFamily::MapValuesMut
                | HashIterFamily::SetIter
                | HashIterFamily::SetIntoIter
                | HashIterFamily::HostIter
                | HashIterFamily::HostIterMut
                | HashIterFamily::HostKeys,
            ),
        )
        | CollectionItemOp::BTreeOrdered(_)
        | CollectionItemOp::BTreeExt(_)
        | CollectionItemOp::Retain => Ok(None),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HybridKeyKind {
    Primitive,
    StrRef,
    OwnedString,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HybridValRepr {
    Zst { align: u64 },
    Direct,
    Indirect,
}

struct HybridBTreeMeta<'a> {
    map_desc: &'a TypeDescriptor,
    k_desc: &'a TypeDescriptor,
    k_kind: HybridKeyKind,
    raw_v_desc: &'a TypeDescriptor,
    v_desc: &'a TypeDescriptor,
    v_repr: HybridValRepr,
    preserve_key: bool,
    use_utf8_cmp: bool,
    reuse_values_slot: bool,
    str_repr: StrWireRepr,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HybridOptionPayload {
    Value(TypeId),
    Ref { pointee: TypeId, mutable: bool },
    RefPair { first: TypeId, second: TypeId },
    RefMutPair { first: TypeId, second: TypeId },
    ValuePair { first: TypeId, second: TypeId },
    KvStruct { k_id: TypeId, v_id: TypeId },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HybridIterFamily {
    Iter,
    IterMut,
    Keys,
    Values,
    ValuesMut,
    IntoIter,
    IntoKeys,
    IntoValues,
    Range,
    RangeMut,
}

impl HybridIterFamily {
    fn from_ext(family: BTreeExtIterFamily) -> Self {
        match family {
            BTreeExtIterFamily::IterMut => Self::IterMut,
            BTreeExtIterFamily::ValuesMut => Self::ValuesMut,
            BTreeExtIterFamily::IntoKeys => Self::IntoKeys,
            BTreeExtIterFamily::IntoValues => Self::IntoValues,
            BTreeExtIterFamily::Range => Self::Range,
            BTreeExtIterFamily::RangeMut => Self::RangeMut,
        }
    }

    const fn yields_key(self) -> bool {
        matches!(
            self,
            Self::Iter
                | Self::IterMut
                | Self::Keys
                | Self::IntoIter
                | Self::IntoKeys
                | Self::Range
                | Self::RangeMut
        )
    }

    const fn is_range(self) -> bool {
        matches!(self, Self::Range | Self::RangeMut)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HybridCloneValKind {
    Zst,
    DirectCopy,
    NativeString,
}

struct HybridBTreeCx<'a> {
    lcx: &'a LowerCx<'a>,
    meta: HybridBTreeMeta<'a>,
    core_crate_id: Option<u64>,
}

fn bt_rt_call(helper: ShimHelper, args: Vec<Expr>) -> Expr {
    jsast::call(jsast::member(jsast::id("__rt"), helper.name()), args)
}

fn bt_rt_res(idx: u32) -> Expr {
    jsast::index(
        jsast::member(jsast::id("__rt"), ShimHelper::BtRes.name()),
        jsast::num(f64::from(idx)),
    )
}

fn hybrid_params(count: usize) -> Vec<String> {
    (0..count).map(|i| format!("$native{i}")).collect()
}

fn hybrid_check_sig(
    sig: &mires_object::jir::semantic::Signature,
    expected: usize,
) -> Result<(), String> {
    if sig.abi.spread.is_some()
        || sig.abi.caller_location
        || sig.arguments.len() != expected
        || usize::from(sig.abi.parameters) != expected
    {
        return Err("legality.unsupported-btree-abi signature arity mismatch".to_owned());
    }
    Ok(())
}

fn hybrid_is_str_ref(types: &TypeTable, desc: &TypeDescriptor) -> bool {
    matches!(
        desc.kind,
        TypeKind::Reference {
            pointee,
            mutable: false,
        } if types.get(types.peeled(pointee)).is_some_and(|p| p.kind == TypeKind::Str)
    )
}

fn hybrid_btree_meta<'a>(
    lcx: &'a LowerCx<'a>,
    map_ty: TypeId,
    preserve_key: bool,
    use_utf8_cmp: bool,
    reuse_values_slot: bool,
) -> Result<HybridBTreeMeta<'a>, String> {
    let types = lcx.table;
    let map_desc = types
        .get(types.peeled(map_ty))
        .ok_or_else(|| "legality.missing-type missing BTreeMap desc".to_owned())?;
    if map_desc.candidate() != RepresentationCandidate::BTreeMap
        || map_desc.abi() != NominalAbi::Rust
        || map_desc.allocator() != AllocatorIdentity::Global
        || map_desc.boundary() != PinnedBoundary::None
        || !map_desc.layout.is_sized()
        || map_desc.layout.is_zst()
    {
        return Err("legality.unsupported-btree invalid BTreeMap descriptor".to_owned());
    }
    let TypeKind::Adt { args, .. } = &map_desc.kind else {
        return Err("legality.unsupported-btree non-ADT BTreeMap".to_owned());
    };
    let (Some(&k_ty), Some(&raw_v_ty)) = (args.first(), args.get(1)) else {
        return Err("legality.missing-type missing BTreeMap K/V args".to_owned());
    };
    // Inspect UNPEELED `k_ty` so newtype wrappers with custom `Ord` (e.g. `Reverse(u32)`) never
    // silently peel to their inner primitive and reverse ordering.
    let k_desc = types
        .get(k_ty)
        .ok_or_else(|| "legality.missing-type missing BTreeMap key desc".to_owned())?;
    if !k_desc.layout.is_sized() || k_desc.layout.is_zst() || k_desc.layout.has_own_drop() {
        return Err("legality.unsupported-btree-key unsupported key layout".to_owned());
    }
    let k_kind = match k_desc.kind {
        TypeKind::Bool | TypeKind::Char => HybridKeyKind::Primitive,
        TypeKind::Integer { width, .. } if width.bits() <= 64 => HybridKeyKind::Primitive,
        TypeKind::Reference {
            pointee,
            mutable: false,
        } if types
            .get(types.peeled(pointee))
            .is_some_and(|p| p.kind == TypeKind::Str) =>
        {
            HybridKeyKind::StrRef
        }
        TypeKind::Adt { .. }
            if k_desc.candidate() == RepresentationCandidate::String
                && k_desc.allocator() == AllocatorIdentity::Global =>
        {
            HybridKeyKind::OwnedString
        }
        TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::Slice(_)
        | TypeKind::Array { .. }
        | TypeKind::Tuple(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Adt { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Pattern(_)
        | TypeKind::Opaque => {
            return Err("legality.unsupported-btree-key non-primitive/non-string key".to_owned());
        }
    };
    match k_kind {
        HybridKeyKind::Primitive => {}
        HybridKeyKind::StrRef => {
            if lcx.str_repr.is_fat() {
                return Err("legality.unsupported-btree-key fat &str key".to_owned());
            }
        }
        HybridKeyKind::OwnedString => {
            if !lcx.str_repr.is_bytes() {
                return Err(
                    "legality.unsupported-btree-key OwnedString requires Bytes str repr".to_owned(),
                );
            }
        }
    }
    if preserve_key && k_kind != HybridKeyKind::OwnedString {
        return Err("legality.unsupported-btree-key preserve_key mismatch".to_owned());
    }
    let raw_v_desc = types
        .get(raw_v_ty)
        .ok_or_else(|| "legality.missing-type missing BTreeMap raw val desc".to_owned())?;
    let v_desc = types
        .get(types.peeled(raw_v_ty))
        .ok_or_else(|| "legality.missing-type missing BTreeMap val desc".to_owned())?;
    if !v_desc.layout.is_sized()
        || v_desc.layout.size().is_none()
        || v_desc.layout.align().is_none()
    {
        return Err("legality.unknown-layout invalid BTreeMap val layout".to_owned());
    }
    let v_repr = if v_desc.layout.is_zst() {
        HybridValRepr::Zst {
            align: v_desc.layout.align().unwrap_or(1).max(1),
        }
    } else if v_desc.js.is_indirect {
        HybridValRepr::Indirect
    } else {
        HybridValRepr::Direct
    };
    Ok(HybridBTreeMeta {
        map_desc,
        k_desc,
        k_kind,
        raw_v_desc,
        v_desc,
        v_repr,
        preserve_key,
        use_utf8_cmp,
        reuse_values_slot,
        str_repr: lcx.str_repr,
    })
}

fn hybrid_recv(meta: &HybridBTreeMeta<'_>) -> Expr {
    if meta.map_desc.js.is_indirect {
        jsast::id("$native0")
    } else {
        crate::ptr::slot_element(jsast::id("$native0"))
    }
}

fn hybrid_cmp(meta: &HybridBTreeMeta<'_>) -> Expr {
    if meta.k_kind == HybridKeyKind::StrRef && (meta.use_utf8_cmp || !meta.str_repr.is_bytes()) {
        jsast::num(1)
    } else {
        jsast::null()
    }
}

fn hybrid_val_ref(node: Expr, idx: Expr, meta: &HybridBTreeMeta<'_>) -> Expr {
    match meta.v_repr {
        HybridValRepr::Zst { align } => crate::ptr::slot(jsast::null(), jsast::num(align as f64)),
        HybridValRepr::Direct => {
            if meta.preserve_key {
                crate::ptr::slot(jsast::index(jsast::member(node, "v"), idx), jsast::num(0))
            } else {
                crate::ptr::slot(jsast::member(node, "v"), idx)
            }
        }
        HybridValRepr::Indirect => {
            if meta.preserve_key {
                jsast::index(jsast::index(jsast::member(node, "v"), idx), jsast::num(0))
            } else {
                jsast::index(jsast::member(node, "v"), idx)
            }
        }
    }
}

fn hybrid_key_ref(node: Expr, idx: Expr, meta: &HybridBTreeMeta<'_>) -> Result<Expr, String> {
    if meta.k_kind == HybridKeyKind::OwnedString && !meta.preserve_key {
        return Err(
            "legality.unsupported-btree-key OwnedString ref requires preserve_key".to_owned(),
        );
    }
    if meta.preserve_key {
        Ok(jsast::index(
            jsast::index(jsast::member(node, "v"), idx),
            jsast::num(1),
        ))
    } else {
        Ok(crate::ptr::slot(jsast::member(node, "k"), idx))
    }
}

fn hybrid_owned_key_from_node(
    node: Expr,
    idx: Expr,
    meta: &HybridBTreeMeta<'_>,
) -> Result<Expr, String> {
    if meta.k_kind == HybridKeyKind::OwnedString && !meta.preserve_key {
        return Err(
            "legality.unsupported-btree-key OwnedString value requires preserve_key".to_owned(),
        );
    }
    if meta.preserve_key {
        Ok(jsast::index(
            jsast::index(jsast::member(node, "v"), idx),
            jsast::num(1),
        ))
    } else {
        Ok(jsast::index(jsast::member(node, "k"), idx))
    }
}

fn hybrid_owned_val_from_node(node: Expr, idx: Expr, meta: &HybridBTreeMeta<'_>) -> Expr {
    match meta.v_repr {
        HybridValRepr::Zst { .. } => jsast::undefined(),
        HybridValRepr::Direct | HybridValRepr::Indirect => {
            if meta.preserve_key {
                jsast::index(jsast::index(jsast::member(node, "v"), idx), jsast::num(0))
            } else {
                jsast::index(jsast::member(node, "v"), idx)
            }
        }
    }
}

fn hybrid_removed_val(meta: &HybridBTreeMeta<'_>) -> Expr {
    match meta.v_repr {
        HybridValRepr::Zst { .. } => jsast::undefined(),
        HybridValRepr::Direct | HybridValRepr::Indirect => {
            if meta.preserve_key {
                jsast::index(bt_rt_res(2), jsast::num(0))
            } else {
                bt_rt_res(2)
            }
        }
    }
}

fn hybrid_removed_key(meta: &HybridBTreeMeta<'_>) -> Result<Expr, String> {
    if meta.k_kind == HybridKeyKind::OwnedString && !meta.preserve_key {
        return Err(
            "legality.unsupported-btree-key OwnedString remove_entry requires preserve_key"
                .to_owned(),
        );
    }
    if meta.preserve_key {
        Ok(jsast::index(bt_rt_res(2), jsast::num(1)))
    } else {
        Ok(bt_rt_res(3))
    }
}

fn hybrid_drop_cb(glue: &JsName, meta: &HybridBTreeMeta<'_>) -> Expr {
    let arg = match meta.v_repr {
        HybridValRepr::Zst { align } => crate::ptr::slot(jsast::null(), jsast::num(align as f64)),
        HybridValRepr::Direct => {
            if meta.preserve_key {
                crate::ptr::slot(jsast::id("$dv"), jsast::num(0))
            } else {
                crate::ptr::slot(jsast::array(vec![jsast::id("$dv")]), jsast::num(0))
            }
        }
        HybridValRepr::Indirect => {
            if meta.preserve_key {
                jsast::index(jsast::id("$dv"), jsast::num(0))
            } else {
                jsast::id("$dv")
            }
        }
    };
    jsast::arrow(
        vec!["$dv".to_owned()],
        jsast::call(jsast::id(glue.as_str()), vec![arg]),
    )
}

fn hybrid_string_extract(lcx: &LowerCx<'_>, k_id: TypeId, expr: Expr) -> Result<Expr, String> {
    if lcx.native_string_enabled {
        Ok(jsast::member(expr, "s"))
    } else if lcx.native_vec_enabled {
        let vec_field = map::native_vec_string_field(lcx.table, lcx.interns, k_id)
            .ok_or_else(|| "legality.unknown-layout missing NativeVec String field".to_owned())?;
        let vec_expr = jsast::member(expr, vec_field);
        Ok(bt_rt_call(
            ShimHelper::BstrOf,
            vec![
                jsast::member(vec_expr.clone(), "buf"),
                jsast::num(0),
                jsast::member(vec_expr, "len"),
            ],
        ))
    } else {
        let layout = map::BaselineStringLayout::of(lcx.table, lcx.interns, k_id)
            .ok_or_else(|| "legality.unknown-layout missing baseline String layout".to_owned())?;
        let ptr_expr = layout.member(expr.clone(), &layout.ptr);
        let len_expr = layout.member(expr, &layout.len);
        Ok(bt_rt_call(
            ShimHelper::BstrOf,
            vec![
                crate::ptr::slot_buf(ptr_expr.clone()),
                crate::ptr::slot_off(ptr_expr),
                len_expr,
            ],
        ))
    }
}

fn hybrid_key_from_owned(
    cx: &HybridBTreeCx<'_>,
    arg_ty: TypeId,
    expr: Expr,
) -> Result<Expr, String> {
    if cx.lcx.table.peeled(arg_ty) != cx.meta.k_desc.id {
        return Err("legality.unsupported-btree-key owned key arg mismatch".to_owned());
    }
    match cx.meta.k_kind {
        HybridKeyKind::Primitive | HybridKeyKind::StrRef => Ok(expr),
        HybridKeyKind::OwnedString => hybrid_string_extract(cx.lcx, cx.meta.k_desc.id, expr),
    }
}

fn hybrid_key_from_lookup(
    cx: &HybridBTreeCx<'_>,
    arg_ty: TypeId,
    expr: Expr,
) -> Result<Expr, String> {
    let types = cx.lcx.table;
    let arg_desc = types
        .get(types.peeled(arg_ty))
        .ok_or_else(|| "legality.missing-type missing lookup key arg".to_owned())?;
    let TypeKind::Reference {
        pointee,
        mutable: false,
    } = arg_desc.kind
    else {
        return Err("legality.unsupported-btree-key lookup arg not &Q".to_owned());
    };
    let q_ty = types.peeled(pointee);
    let q_desc = types
        .get(q_ty)
        .ok_or_else(|| "legality.missing-type missing lookup pointee".to_owned())?;
    match cx.meta.k_kind {
        HybridKeyKind::Primitive => {
            if q_ty != cx.meta.k_desc.id {
                return Err("legality.unsupported-btree-key primitive lookup mismatch".to_owned());
            }
            Ok(crate::ptr::slot_element(expr))
        }
        HybridKeyKind::StrRef => {
            if q_desc.kind == TypeKind::Str {
                Ok(expr)
            } else if hybrid_is_str_ref(types, q_desc) {
                Ok(crate::ptr::slot_element(expr))
            } else {
                Err("legality.unsupported-btree-key &str lookup mismatch".to_owned())
            }
        }
        HybridKeyKind::OwnedString => {
            if q_desc.kind == TypeKind::Str {
                Ok(expr)
            } else if q_ty == cx.meta.k_desc.id {
                hybrid_string_extract(cx.lcx, cx.meta.k_desc.id, expr)
            } else {
                Err("legality.unsupported-btree-key String lookup mismatch".to_owned())
            }
        }
    }
}

fn hybrid_bound_key_expr(
    cx: &HybridBTreeCx<'_>,
    bound_ty: TypeId,
    expr: Expr,
) -> Result<Expr, String> {
    let types = cx.lcx.table;
    let b_ty = types.peeled(bound_ty);
    let b_desc = types
        .get(b_ty)
        .ok_or_else(|| "legality.missing-type missing range bound type".to_owned())?;
    match cx.meta.k_kind {
        HybridKeyKind::Primitive => {
            if b_ty == cx.meta.k_desc.id {
                Ok(expr)
            } else if let TypeKind::Reference {
                pointee,
                mutable: false,
            } = b_desc.kind
            {
                if types.peeled(pointee) == cx.meta.k_desc.id {
                    Ok(crate::ptr::slot_element(expr))
                } else {
                    Err("legality.unsupported-range primitive ref bound mismatch".to_owned())
                }
            } else {
                Err("legality.unsupported-range primitive bound mismatch".to_owned())
            }
        }
        HybridKeyKind::StrRef => {
            if hybrid_is_str_ref(types, b_desc) {
                Ok(expr)
            } else if let TypeKind::Reference {
                pointee,
                mutable: false,
            } = b_desc.kind
            {
                if types
                    .get(types.peeled(pointee))
                    .is_some_and(|d| hybrid_is_str_ref(types, d))
                {
                    Ok(crate::ptr::slot_element(expr))
                } else {
                    Err("legality.unsupported-range &str ref bound mismatch".to_owned())
                }
            } else {
                Err("legality.unsupported-range &str bound mismatch".to_owned())
            }
        }
        HybridKeyKind::OwnedString => {
            if hybrid_is_str_ref(types, b_desc) {
                Ok(expr)
            } else if b_ty == cx.meta.k_desc.id {
                hybrid_string_extract(cx.lcx, cx.meta.k_desc.id, expr)
            } else if let TypeKind::Reference {
                pointee,
                mutable: false,
            } = b_desc.kind
            {
                if types.peeled(pointee) == cx.meta.k_desc.id {
                    hybrid_string_extract(cx.lcx, cx.meta.k_desc.id, expr)
                } else {
                    Err("legality.unsupported-range String ref bound mismatch".to_owned())
                }
            } else {
                Err("legality.unsupported-range String bound mismatch".to_owned())
            }
        }
    }
}

fn hybrid_check_usize_ty(types: &TypeTable, ty: TypeId) -> Result<(), String> {
    let desc = types
        .get(types.peeled(ty))
        .ok_or_else(|| "legality.missing-type missing usize return".to_owned())?;
    match desc.kind {
        TypeKind::Integer {
            signed: false,
            width,
        } if width.bits() <= 32 => Ok(()),
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::Slice(_)
        | TypeKind::Array { .. }
        | TypeKind::Tuple(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Adt { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Pattern(_)
        | TypeKind::Opaque => Err("legality.unsupported-btree return not usize".to_owned()),
    }
}

fn hybrid_check_kv_struct(
    types: &TypeTable,
    ty: TypeId,
    k_id: TypeId,
    v_id: TypeId,
) -> Result<(), String> {
    let desc = types
        .get(types.peeled(ty))
        .ok_or_else(|| "legality.missing-type missing iter/entry struct".to_owned())?;
    if !desc.layout.is_sized() || desc.layout.is_zst() {
        return Err("legality.unsupported-btree invalid iter/entry layout".to_owned());
    }
    let TypeKind::Adt {
        args,
        kind: AdtKind::Struct { .. },
        ..
    } = &desc.kind
    else {
        return Err("legality.unsupported-btree iter/entry not struct".to_owned());
    };
    if args.len() < 2 || types.peeled(args[0]) != k_id || types.peeled(args[1]) != v_id {
        return Err("legality.unsupported-btree iter/entry K/V mismatch".to_owned());
    }
    Ok(())
}

fn hybrid_field_key_name(interns: &Interns, key: FieldKey) -> Result<String, String> {
    match key {
        FieldKey::Name(id) => interns
            .str(id)
            .map(str::to_owned)
            .ok_or_else(|| "legality.missing-type missing field name".to_owned()),
        FieldKey::Index(i) => Ok(format!("_{i}")),
        FieldKey::Transparent => {
            Err("legality.unsupported-btree transparent enum field".to_owned())
        }
    }
}

fn hybrid_option_layout(
    lcx: &LowerCx<'_>,
    opt_ty: TypeId,
    expected: HybridOptionPayload,
) -> Result<(u32, u32, String), String> {
    let types = lcx.table;
    let desc = types
        .get(types.peeled(opt_ty))
        .ok_or_else(|| "legality.missing-type missing Option desc".to_owned())?;
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return Err("legality.unsupported-btree return not Option".to_owned());
    };
    if variants.len() != 2 || types.enum_repr(desc.id).is_none() {
        return Err("legality.unsupported-btree invalid Option variants".to_owned());
    }
    let mut none_idx = None;
    let mut some_info = None;
    for (idx, v) in variants.iter().enumerate() {
        match v.fields.as_slice() {
            [] if none_idx.is_none() => none_idx = Some(idx as u32),
            [field] if some_info.is_none() => {
                let field_ty = types.peeled(field.ty);
                let ok = match expected {
                    HybridOptionPayload::Value(v_id) => field_ty == v_id,
                    HybridOptionPayload::Ref { pointee, mutable } => {
                        is_ref_to_ty(types, field.ty, pointee, mutable)
                    }
                    HybridOptionPayload::RefPair { first, second } => {
                        types.get(field_ty).is_some_and(|d| {
                            if let TypeKind::Tuple(elems) = &d.kind {
                                elems.len() == 2
                                    && is_ref_to_ty(types, elems[0], first, false)
                                    && is_ref_to_ty(types, elems[1], second, false)
                            } else {
                                false
                            }
                        })
                    }
                    HybridOptionPayload::RefMutPair { first, second } => {
                        types.get(field_ty).is_some_and(|d| {
                            if let TypeKind::Tuple(elems) = &d.kind {
                                elems.len() == 2
                                    && is_ref_to_ty(types, elems[0], first, false)
                                    && is_ref_to_ty(types, elems[1], second, true)
                            } else {
                                false
                            }
                        })
                    }
                    HybridOptionPayload::ValuePair { first, second } => {
                        types.get(field_ty).is_some_and(|d| {
                            if let TypeKind::Tuple(elems) = &d.kind {
                                elems.len() == 2
                                    && types.peeled(elems[0]) == first
                                    && types.peeled(elems[1]) == second
                            } else {
                                false
                            }
                        })
                    }
                    HybridOptionPayload::KvStruct { k_id, v_id } => {
                        hybrid_check_kv_struct(types, field.ty, k_id, v_id).is_ok()
                    }
                };
                if !ok {
                    return Err("legality.unsupported-btree Option payload mismatch".to_owned());
                }
                let fname = hybrid_field_key_name(lcx.interns, field.key)?;
                some_info = Some((idx as u32, fname));
            }
            _ => return Err("legality.unsupported-btree invalid Option shape".to_owned()),
        }
    }
    let (Some(none_idx), Some((some_idx, some_field))) = (none_idx, some_info) else {
        return Err("legality.unsupported-btree incomplete Option variants".to_owned());
    };
    Ok((none_idx, some_idx, some_field))
}

fn hybrid_none_expr(lcx: &LowerCx<'_>, opt_ty: TypeId, none_idx: u32) -> Result<Expr, String> {
    crate::lower::js::value::enum_value(lcx.table, lcx.interns, opt_ty, none_idx, vec![])
        .ok_or_else(|| "legality.unsupported-btree Option::None enum_value failed".to_owned())
}

fn hybrid_some_expr(
    lcx: &LowerCx<'_>,
    opt_ty: TypeId,
    some_idx: u32,
    some_field: String,
    payload: Expr,
) -> Result<Expr, String> {
    crate::lower::js::value::enum_value(
        lcx.table,
        lcx.interns,
        opt_ty,
        some_idx,
        vec![(some_field, payload)],
    )
    .ok_or_else(|| "legality.unsupported-btree Option::Some enum_value failed".to_owned())
}

fn hybrid_entry_enum_layout(
    lcx: &LowerCx<'_>,
    entry_ty: TypeId,
) -> Result<(u32, String, u32, String), String> {
    let types = lcx.table;
    let desc = types
        .get(types.peeled(entry_ty))
        .ok_or_else(|| "legality.missing-type missing Entry desc".to_owned())?;
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return Err("legality.unsupported-btree return not Entry enum".to_owned());
    };
    if variants.len() != 2 || types.enum_repr(desc.id).is_none() {
        return Err("legality.unsupported-btree invalid Entry enum".to_owned());
    }
    let (mut occ, mut vac) = (None, None);
    for (idx, v) in variants.iter().enumerate() {
        let [field] = v.fields.as_slice() else {
            return Err("legality.unsupported-btree Entry variant arity".to_owned());
        };
        let fname = hybrid_field_key_name(lcx.interns, field.key)?;
        match lcx.interns.str(v.name) {
            Some("Occupied") => occ = Some((idx as u32, fname)),
            Some("Vacant") => vac = Some((idx as u32, fname)),
            Some(_) | None => {
                return Err("legality.unsupported-btree Entry variant name".to_owned())
            }
        }
    }
    let (Some((oi, of)), Some((vi, vf))) = (occ, vac) else {
        return Err("legality.unsupported-btree incomplete Entry enum".to_owned());
    };
    Ok((oi, of, vi, vf))
}

fn hybrid_size_hint_layout(lcx: &LowerCx<'_>) -> Result<(TypeId, u32, u32, String), String> {
    let types = lcx.table;
    let ret = types
        .get(types.peeled(lcx.sig.result))
        .ok_or_else(|| "legality.missing-type missing size_hint return".to_owned())?;
    let TypeKind::Tuple(elems) = &ret.kind else {
        return Err("legality.unsupported-btree size_hint not tuple".to_owned());
    };
    if elems.len() != 2 {
        return Err("legality.unsupported-btree size_hint tuple len".to_owned());
    }
    let lo_ty = types.peeled(elems[0]);
    hybrid_check_usize_ty(types, lo_ty)?;
    let hi_ty = types.peeled(elems[1]);
    let (none_idx, some_idx, some_field) =
        hybrid_option_layout(lcx, hi_ty, HybridOptionPayload::Value(lo_ty))?;
    Ok((hi_ty, none_idx, some_idx, some_field))
}

fn hybrid_decode_bound_enum(
    cx: &HybridBTreeCx<'_>,
    bound_ty: TypeId,
    var_id: &str,
    kind_var: &str,
    val_var: &str,
) -> Result<Vec<Stmt>, String> {
    let types = cx.lcx.table;
    let interns = cx.lcx.interns;
    let desc = types
        .get(types.peeled(bound_ty))
        .ok_or_else(|| "legality.missing-type missing Bound desc".to_owned())?;
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || !desc.js.is_indirect
        || desc.tag_key().is_some()
    {
        return Err("legality.unsupported-range invalid Bound layout".to_owned());
    }
    let is_int_tag = match types.enum_repr(desc.id) {
        Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })) => false,
        Some(EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false })) => true,
        Some(
            EnumRepr::Wire(
                WireEnumRepr::Number { .. }
                | WireEnumRepr::Tag { fieldless: true }
                | WireEnumRepr::State,
            )
            | EnumRepr::Specialized(
                SpecializedEnumRepr::NullNiche { .. }
                | SpecializedEnumRepr::ZeroNicheU32 { .. }
                | SpecializedEnumRepr::IntTag { fieldless: true }
                | SpecializedEnumRepr::SentinelNiche { .. }
                | SpecializedEnumRepr::ErrBox { .. }
                | SpecializedEnumRepr::TypeofUnion(_)
                | SpecializedEnumRepr::TaggedInt(_),
            ),
        )
        | None => return Err("legality.unsupported-range unsupported Bound repr".to_owned()),
    };
    let TypeKind::Adt {
        def,
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return Err("legality.unsupported-range Bound not enum".to_owned());
    };
    let bound_name_ok = desc
        .name
        .and_then(|n| interns.str(n))
        .is_some_and(|n| n == "Bound" || n.ends_with("::Bound"));
    if cx.core_crate_id.is_some_and(|cid| def.crate_id != cid)
        || !bound_name_ok
        || variants.len() != 3
    {
        return Err("legality.unsupported-range unauthenticated Bound enum".to_owned());
    }
    let (mut inc, mut exc, mut saw_unb) = (None, None, false);
    for (idx, v) in variants.iter().enumerate() {
        let Some(vname) = interns.str(v.name) else {
            return Err("legality.unsupported-range missing Bound variant name".to_owned());
        };
        match (vname, v.fields.as_slice()) {
            ("Included", [f]) => {
                inc = Some((idx as u32, f.ty, hybrid_field_key_name(interns, f.key)?));
            }
            ("Excluded", [f]) => {
                exc = Some((idx as u32, f.ty, hybrid_field_key_name(interns, f.key)?));
            }
            ("Unbounded", []) => saw_unb = true,
            _ => return Err("legality.unsupported-range unexpected Bound variant".to_owned()),
        }
    }
    let (Some((inc_idx, inc_ty, inc_f)), Some((exc_idx, exc_ty, exc_f))) = (inc, exc) else {
        return Err("legality.unsupported-range incomplete Bound variants".to_owned());
    };
    if !saw_unb || types.peeled(inc_ty) != types.peeled(exc_ty) {
        return Err("legality.unsupported-range Bound payload mismatch".to_owned());
    }
    let tag_expr = jsast::member(jsast::id(var_id), "TAG");
    let inc_tag = if is_int_tag {
        jsast::num(f64::from(inc_idx))
    } else {
        jsast::string("Included")
    };
    let exc_tag = if is_int_tag {
        jsast::num(f64::from(exc_idx))
    } else {
        jsast::string("Excluded")
    };
    let kind_expr = jsast::cond(
        jsast::binary(BinOp::StrictEq, tag_expr.clone(), inc_tag),
        jsast::num(1),
        jsast::cond(
            jsast::binary(BinOp::StrictEq, tag_expr, exc_tag),
            jsast::num(2),
            jsast::num(0),
        ),
    );
    let raw_payload = if inc_f == exc_f {
        jsast::member(jsast::id(var_id), inc_f)
    } else {
        jsast::cond(
            jsast::binary(BinOp::StrictEq, jsast::id(kind_var), jsast::num(1)),
            jsast::member(jsast::id(var_id), inc_f),
            jsast::member(jsast::id(var_id), exc_f),
        )
    };
    let conv_payload = hybrid_bound_key_expr(cx, inc_ty, raw_payload)?;
    let val_expr = jsast::cond(
        jsast::binary(BinOp::StrictEq, jsast::id(kind_var), jsast::num(0)),
        jsast::undefined(),
        conv_payload,
    );
    Ok(vec![
        jsast::const_(kind_var, kind_expr),
        jsast::const_(val_var, val_expr),
    ])
}

fn hybrid_range_bounds(
    cx: &HybridBTreeCx<'_>,
    range_ty: TypeId,
    range_expr: Expr,
) -> Result<(Vec<Stmt>, Expr, Expr, Expr, Expr), String> {
    let types = cx.lcx.table;
    let interns = cx.lcx.interns;
    let empty_rcfree = BTreeSet::new();
    if !crate::lower::semantic_ops::drop::element_drop_is_trivially_nonthrowing_with_rcfree(
        types,
        interns,
        range_ty,
        &empty_rcfree,
    ) {
        return Err("legality.unsupported-range range argument has throwing drop".to_owned());
    }
    // Inspect UNPEELED `range_ty` so single-field transparent structs (`RangeFrom`, `RangeTo`,
    // `RangeToInclusive`) keep their distinct identity instead of peeling to `T`.
    let r_desc = types
        .get(range_ty)
        .ok_or_else(|| "legality.missing-type missing range arg desc".to_owned())?;
    match &r_desc.kind {
        TypeKind::Tuple(elems) if elems.len() == 2 => {
            let mut stmts = vec![
                jsast::const_("$nb0", jsast::index(range_expr.clone(), jsast::num(0))),
                jsast::const_("$nb1", jsast::index(range_expr, jsast::num(1))),
            ];
            stmts.extend(hybrid_decode_bound_enum(
                cx, elems[0], "$nb0", "$nlk", "$nlv",
            )?);
            stmts.extend(hybrid_decode_bound_enum(
                cx, elems[1], "$nb1", "$nhk", "$nhv",
            )?);
            Ok((
                stmts,
                jsast::id("$nlv"),
                jsast::id("$nlk"),
                jsast::id("$nhv"),
                jsast::id("$nhk"),
            ))
        }
        TypeKind::Adt {
            def,
            kind: AdtKind::Struct { name, fields, .. },
            ..
        } => {
            if cx.core_crate_id.is_some_and(|cid| def.crate_id != cid) {
                return Err("legality.unsupported-range custom non-core RangeBounds".to_owned());
            }
            let real_fields: Vec<(String, TypeId)> = fields
                .iter()
                .filter(|f| !types.is_zst(f.ty))
                .map(|f| Ok((hybrid_field_key_name(interns, f.key)?, f.ty)))
                .collect::<Result<Vec<_>, String>>()?;
            let single_field_expr = |fname: &str| {
                if r_desc.js.transparent.is_some() || !r_desc.js.is_indirect {
                    range_expr.clone()
                } else {
                    jsast::member(range_expr.clone(), fname)
                }
            };
            match interns.str(*name) {
                Some("RangeFull") if real_fields.is_empty() => Ok((
                    Vec::new(),
                    jsast::undefined(),
                    jsast::num(0),
                    jsast::undefined(),
                    jsast::num(0),
                )),
                Some("Range") if real_fields.len() == 2 => {
                    let s_ty = real_fields
                        .iter()
                        .find(|(n, _)| n == "start")
                        .map(|(_, t)| *t)
                        .ok_or_else(|| {
                            "legality.unsupported-range Range missing start".to_owned()
                        })?;
                    let e_ty = real_fields
                        .iter()
                        .find(|(n, _)| n == "end")
                        .map(|(_, t)| *t)
                        .ok_or_else(|| "legality.unsupported-range Range missing end".to_owned())?;
                    let lo = hybrid_bound_key_expr(
                        cx,
                        s_ty,
                        jsast::member(range_expr.clone(), "start"),
                    )?;
                    let hi = hybrid_bound_key_expr(cx, e_ty, jsast::member(range_expr, "end"))?;
                    Ok((Vec::new(), lo, jsast::num(1), hi, jsast::num(2)))
                }
                Some("RangeFrom") if real_fields.len() == 1 && real_fields[0].0 == "start" => {
                    let lo =
                        hybrid_bound_key_expr(cx, real_fields[0].1, single_field_expr("start"))?;
                    Ok((
                        Vec::new(),
                        lo,
                        jsast::num(1),
                        jsast::undefined(),
                        jsast::num(0),
                    ))
                }
                Some("RangeTo") if real_fields.len() == 1 && real_fields[0].0 == "end" => {
                    let hi = hybrid_bound_key_expr(cx, real_fields[0].1, single_field_expr("end"))?;
                    Ok((
                        Vec::new(),
                        jsast::undefined(),
                        jsast::num(0),
                        hi,
                        jsast::num(2),
                    ))
                }
                Some("RangeToInclusive") if real_fields.len() == 1 && real_fields[0].0 == "end" => {
                    let hi = hybrid_bound_key_expr(cx, real_fields[0].1, single_field_expr("end"))?;
                    Ok((
                        Vec::new(),
                        jsast::undefined(),
                        jsast::num(0),
                        hi,
                        jsast::num(1),
                    ))
                }
                Some("RangeInclusive") if real_fields.len() == 3 => {
                    let s_ty = real_fields
                        .iter()
                        .find(|(n, _)| n == "start")
                        .map(|(_, t)| *t)
                        .ok_or_else(|| {
                            "legality.unsupported-range RangeInclusive start".to_owned()
                        })?;
                    let e_ty = real_fields
                        .iter()
                        .find(|(n, _)| n == "end")
                        .map(|(_, t)| *t)
                        .ok_or_else(|| {
                            "legality.unsupported-range RangeInclusive end".to_owned()
                        })?;
                    let ex_ty = real_fields
                        .iter()
                        .find(|(n, _)| n == "exhausted")
                        .map(|(_, t)| *t)
                        .ok_or_else(|| {
                            "legality.unsupported-range RangeInclusive exhausted".to_owned()
                        })?;
                    if types.get(types.peeled(ex_ty)).map(|d| &d.kind) != Some(&TypeKind::Bool) {
                        return Err(
                            "legality.unsupported-range RangeInclusive exhausted not bool"
                                .to_owned(),
                        );
                    }
                    let lo_expr = hybrid_bound_key_expr(
                        cx,
                        s_ty,
                        jsast::member(range_expr.clone(), "start"),
                    )?;
                    let hi_expr =
                        hybrid_bound_key_expr(cx, e_ty, jsast::member(range_expr.clone(), "end"))?;
                    let ex_expr = jsast::member(range_expr, "exhausted");
                    let stmts = vec![
                        jsast::const_("$nlo", lo_expr),
                        jsast::const_("$nex", ex_expr),
                    ];
                    let hi = jsast::cond(jsast::id("$nex"), jsast::id("$nlo"), hi_expr);
                    let hi_kind = jsast::cond(jsast::id("$nex"), jsast::num(2), jsast::num(1));
                    Ok((stmts, jsast::id("$nlo"), jsast::num(1), hi, hi_kind))
                }
                Some(_) | None => {
                    Err("legality.unsupported-range unsupported core range struct".to_owned())
                }
            }
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::Slice(_)
        | TypeKind::Array { .. }
        | TypeKind::Tuple(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Adt { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Pattern(_)
        | TypeKind::Opaque => Err("legality.unsupported-range unsupported range type".to_owned()),
    }
}

fn hybrid_classify_clone_val(cx: &HybridBTreeCx<'_>) -> Option<HybridCloneValKind> {
    // Classify against UNPEELED `raw_v_desc` so transparent wrappers (`#[repr(transparent)] struct
    // Probe(u32)`) and user ZST structs (`struct Probe;`) with custom `impl Clone` never silently
    // skip their `Clone::clone` implementation.
    let v = cx.meta.raw_v_desc;
    if matches!(&v.kind, TypeKind::Tuple(elems) if elems.is_empty()) {
        return Some(HybridCloneValKind::Zst);
    }
    if !v.js.is_indirect {
        let is_prim = matches!(
            v.kind,
            TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Float(_)
        );
        let is_str = !cx.lcx.str_repr.is_fat() && hybrid_is_str_ref(cx.lcx.table, v);
        if is_prim || is_str {
            return Some(HybridCloneValKind::DirectCopy);
        }
    }
    if v.js.is_indirect
        && v.candidate() == RepresentationCandidate::String
        && v.allocator() == AllocatorIdentity::Global
        && !v.layout.has_own_drop()
        && cx.lcx.native_string_enabled
        && cx.meta.str_repr.is_bytes()
        && !cx.lcx.str_repr.is_fat()
    {
        return Some(HybridCloneValKind::NativeString);
    }
    None
}

fn emit_hybrid_iter_next(
    cx: &HybridBTreeCx<'_>,
    family: HybridIterFamily,
    reverse: bool,
) -> Result<NativeBody, String> {
    let lcx = cx.lcx;
    let meta = &cx.meta;
    hybrid_check_sig(lcx.sig, 1)?;
    if family.yields_key() && meta.k_kind == HybridKeyKind::OwnedString && !meta.preserve_key {
        return Err("legality.unsupported-btree iter yields unpreserved String key".to_owned());
    }
    let expected = match family {
        HybridIterFamily::Iter | HybridIterFamily::Range => HybridOptionPayload::RefPair {
            first: meta.k_desc.id,
            second: meta.v_desc.id,
        },
        HybridIterFamily::IterMut | HybridIterFamily::RangeMut => HybridOptionPayload::RefMutPair {
            first: meta.k_desc.id,
            second: meta.v_desc.id,
        },
        HybridIterFamily::Keys => HybridOptionPayload::Ref {
            pointee: meta.k_desc.id,
            mutable: false,
        },
        HybridIterFamily::Values => HybridOptionPayload::Ref {
            pointee: meta.v_desc.id,
            mutable: false,
        },
        HybridIterFamily::ValuesMut => HybridOptionPayload::Ref {
            pointee: meta.v_desc.id,
            mutable: true,
        },
        HybridIterFamily::IntoIter => HybridOptionPayload::ValuePair {
            first: meta.k_desc.id,
            second: meta.v_desc.id,
        },
        HybridIterFamily::IntoKeys => HybridOptionPayload::Value(meta.k_desc.id),
        HybridIterFamily::IntoValues => HybridOptionPayload::Value(meta.v_desc.id),
    };
    let (none_idx, some_idx, some_field) = hybrid_option_layout(lcx, lcx.sig.result, expected)?;
    let step_helper = if reverse {
        ShimHelper::BtNextBack
    } else {
        ShimHelper::BtNext
    };
    let mut stmts = vec![
        jsast::if_(
            jsast::unary(
                jsast::UnOp::Not,
                bt_rt_call(step_helper, vec![jsast::id("$native0")]),
            ),
            vec![jsast::ret(hybrid_none_expr(lcx, lcx.sig.result, none_idx)?)],
        ),
        jsast::const_("$nn", bt_rt_res(0)),
        jsast::const_("$ni", bt_rt_res(1)),
    ];
    let nn = jsast::id("$nn");
    let ni = jsast::id("$ni");
    let payload = match family {
        HybridIterFamily::Iter
        | HybridIterFamily::IterMut
        | HybridIterFamily::Range
        | HybridIterFamily::RangeMut => jsast::array(vec![
            hybrid_key_ref(nn.clone(), ni.clone(), meta)?,
            hybrid_val_ref(nn, ni, meta),
        ]),
        HybridIterFamily::Keys => hybrid_key_ref(nn, ni, meta)?,
        HybridIterFamily::Values
            if meta.reuse_values_slot && meta.v_repr == HybridValRepr::Direct =>
        {
            // Reuse the iterator's pre-allocated own-property `$s` slot record (proven
            // immediate-deref-only, non-escaping, and unaliased by `plan::native_types::audit`).
            let (buf_expr, off_expr) = if meta.preserve_key {
                (jsast::index(jsast::member(nn, "v"), ni), jsast::num(0))
            } else {
                (jsast::member(nn, "v"), ni)
            };
            stmts.push(jsast::const_(
                "$ns",
                jsast::member(jsast::id("$native0"), "$s"),
            ));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member(jsast::id("$ns"), crate::ptr::BUF),
                buf_expr,
            ));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member(jsast::id("$ns"), crate::ptr::OFF),
                off_expr,
            ));
            jsast::id("$ns")
        }
        HybridIterFamily::Values | HybridIterFamily::ValuesMut => hybrid_val_ref(nn, ni, meta),
        HybridIterFamily::IntoIter => jsast::array(vec![
            hybrid_owned_key_from_node(nn.clone(), ni.clone(), meta)?,
            hybrid_owned_val_from_node(nn, ni, meta),
        ]),
        HybridIterFamily::IntoKeys => {
            let owned_k = hybrid_owned_key_from_node(nn.clone(), ni.clone(), meta)?;
            if let Some(glue) = lcx.element_glue {
                stmts.push(jsast::const_("$nk", owned_k));
                let v_drop_arg = hybrid_val_ref(nn, ni, meta);
                stmts.push(jsast::expr_stmt(jsast::call(
                    jsast::id(glue.as_str()),
                    vec![v_drop_arg],
                )));
                jsast::id("$nk")
            } else {
                owned_k
            }
        }
        HybridIterFamily::IntoValues => hybrid_owned_val_from_node(nn, ni, meta),
    };
    stmts.push(jsast::ret(hybrid_some_expr(
        lcx,
        lcx.sig.result,
        some_idx,
        some_field,
        payload,
    )?));
    Ok(NativeBody {
        parameters: hybrid_params(1),
        statements: stmts,
    })
}

fn emit_hybrid_iter_size_hint(
    cx: &HybridBTreeCx<'_>,
    family: HybridIterFamily,
) -> Result<NativeBody, String> {
    let lcx = cx.lcx;
    hybrid_check_sig(lcx.sig, 1)?;
    let (hi_ty, none_idx, some_idx, some_field) = hybrid_size_hint_layout(lcx)?;
    let hi_some = hybrid_some_expr(lcx, hi_ty, some_idx, some_field, jsast::id("$nl"))?;
    let ret_expr = if family.is_range() {
        let hi_none = hybrid_none_expr(lcx, hi_ty, none_idx)?;
        jsast::cond(
            jsast::binary(BinOp::Ge, jsast::id("$nl"), jsast::num(0)),
            jsast::array(vec![jsast::id("$nl"), hi_some]),
            jsast::array(vec![jsast::num(0), hi_none]),
        )
    } else {
        jsast::array(vec![jsast::id("$nl"), hi_some])
    };
    Ok(NativeBody {
        parameters: hybrid_params(1),
        statements: vec![
            jsast::const_("$nl", jsast::member(jsast::id("$native0"), "rem")),
            jsast::ret(ret_expr),
        ],
    })
}

fn emit_hybrid_iter_drop(cx: &HybridBTreeCx<'_>) -> Result<NativeBody, String> {
    let lcx = cx.lcx;
    hybrid_check_sig(lcx.sig, 1)?;
    if !lcx.table.is_zst(lcx.sig.result) {
        return Err("legality.unsupported-btree iter drop return not unit".to_owned());
    }
    let stmts = if let Some(glue) = lcx.element_glue {
        vec![
            jsast::expr_stmt(bt_rt_call(
                ShimHelper::BtIterDrop,
                vec![
                    jsast::id("$native0"),
                    jsast::null(),
                    hybrid_drop_cb(glue, &cx.meta),
                ],
            )),
            jsast::ret_void(),
        ]
    } else {
        vec![jsast::ret_void()]
    };
    Ok(NativeBody {
        parameters: hybrid_params(1),
        statements: stmts,
    })
}

fn emit_hybrid_btree_basic(cx: &HybridBTreeCx<'_>, map_op: MapOp) -> Result<NativeBody, String> {
    let lcx = cx.lcx;
    let meta = &cx.meta;
    let v_zst = matches!(meta.v_repr, HybridValRepr::Zst { .. });
    let cmp = hybrid_cmp(meta);
    match map_op {
        MapOp::New => {
            hybrid_check_sig(lcx.sig, 0)?;
            if lcx.table.peeled(lcx.sig.result) != meta.map_desc.id {
                return Err("legality.unsupported-btree new return mismatch".to_owned());
            }
            Ok(NativeBody {
                parameters: Vec::new(),
                statements: vec![jsast::ret(bt_rt_call(
                    ShimHelper::BtNew,
                    vec![jsast::boolean(v_zst && !meta.preserve_key)],
                ))],
            })
        }
        MapOp::Len => {
            hybrid_check_sig(lcx.sig, 1)?;
            hybrid_check_usize_ty(lcx.table, lcx.sig.result)?;
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![jsast::ret(jsast::member(hybrid_recv(meta), "size"))],
            })
        }
        MapOp::IsEmpty => {
            hybrid_check_sig(lcx.sig, 1)?;
            if lcx
                .table
                .get(lcx.table.peeled(lcx.sig.result))
                .map(|d| &d.kind)
                != Some(&TypeKind::Bool)
            {
                return Err("legality.unsupported-btree is_empty not bool".to_owned());
            }
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![jsast::ret(jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(hybrid_recv(meta), "size"),
                    jsast::num(0),
                ))],
            })
        }
        MapOp::Drop => {
            hybrid_check_sig(lcx.sig, 1)?;
            if !lcx.table.is_zst(lcx.sig.result) {
                return Err("legality.unsupported-btree drop return not unit".to_owned());
            }
            let stmts = if let Some(glue) = lcx.element_glue {
                vec![
                    jsast::expr_stmt(bt_rt_call(
                        ShimHelper::BtClear,
                        vec![hybrid_recv(meta), jsast::null(), hybrid_drop_cb(glue, meta)],
                    )),
                    jsast::ret_void(),
                ]
            } else {
                vec![jsast::ret_void()]
            };
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: stmts,
            })
        }
        MapOp::Clear => {
            hybrid_check_sig(lcx.sig, 1)?;
            if !lcx.table.is_zst(lcx.sig.result) {
                return Err("legality.unsupported-btree clear return not unit".to_owned());
            }
            let dv = lcx
                .element_glue
                .map_or_else(jsast::null, |g| hybrid_drop_cb(g, meta));
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![
                    jsast::expr_stmt(bt_rt_call(
                        ShimHelper::BtClear,
                        vec![hybrid_recv(meta), jsast::null(), dv],
                    )),
                    jsast::ret_void(),
                ],
            })
        }
        MapOp::ContainsKey => {
            hybrid_check_sig(lcx.sig, 2)?;
            if lcx
                .table
                .get(lcx.table.peeled(lcx.sig.result))
                .map(|d| &d.kind)
                != Some(&TypeKind::Bool)
            {
                return Err("legality.unsupported-btree contains_key not bool".to_owned());
            }
            let key = hybrid_key_from_lookup(cx, lcx.sig.arguments[1], jsast::id("$native1"))?;
            Ok(NativeBody {
                parameters: hybrid_params(2),
                statements: vec![jsast::ret(bt_rt_call(
                    ShimHelper::BtHas,
                    vec![hybrid_recv(meta), key, cmp],
                ))],
            })
        }
        MapOp::Get | MapOp::GetMut => {
            hybrid_check_sig(lcx.sig, 2)?;
            let (none_idx, some_idx, some_field) = hybrid_option_layout(
                lcx,
                lcx.sig.result,
                HybridOptionPayload::Ref {
                    pointee: meta.v_desc.id,
                    mutable: map_op == MapOp::GetMut,
                },
            )?;
            let key = hybrid_key_from_lookup(cx, lcx.sig.arguments[1], jsast::id("$native1"))?;
            let val_ref = hybrid_val_ref(bt_rt_res(0), bt_rt_res(1), meta);
            Ok(NativeBody {
                parameters: hybrid_params(2),
                statements: vec![
                    jsast::if_(
                        jsast::unary(
                            jsast::UnOp::Not,
                            bt_rt_call(ShimHelper::BtFind, vec![hybrid_recv(meta), key, cmp]),
                        ),
                        vec![jsast::ret(hybrid_none_expr(lcx, lcx.sig.result, none_idx)?)],
                    ),
                    jsast::ret(hybrid_some_expr(
                        lcx,
                        lcx.sig.result,
                        some_idx,
                        some_field,
                        val_ref,
                    )?),
                ],
            })
        }
        MapOp::GetKeyValue => {
            hybrid_check_sig(lcx.sig, 2)?;
            let (none_idx, some_idx, some_field) = hybrid_option_layout(
                lcx,
                lcx.sig.result,
                HybridOptionPayload::RefPair {
                    first: meta.k_desc.id,
                    second: meta.v_desc.id,
                },
            )?;
            let key = hybrid_key_from_lookup(cx, lcx.sig.arguments[1], jsast::id("$native1"))?;
            let nn = jsast::id("$nn");
            let ni = jsast::id("$ni");
            let pair = jsast::array(vec![
                hybrid_key_ref(nn.clone(), ni.clone(), meta)?,
                hybrid_val_ref(nn, ni, meta),
            ]);
            Ok(NativeBody {
                parameters: hybrid_params(2),
                statements: vec![
                    jsast::if_(
                        jsast::unary(
                            jsast::UnOp::Not,
                            bt_rt_call(ShimHelper::BtFind, vec![hybrid_recv(meta), key, cmp]),
                        ),
                        vec![jsast::ret(hybrid_none_expr(lcx, lcx.sig.result, none_idx)?)],
                    ),
                    jsast::const_("$nn", bt_rt_res(0)),
                    jsast::const_("$ni", bt_rt_res(1)),
                    jsast::ret(hybrid_some_expr(
                        lcx,
                        lcx.sig.result,
                        some_idx,
                        some_field,
                        pair,
                    )?),
                ],
            })
        }
        MapOp::Insert | MapOp::Remove | MapOp::RemoveEntry | MapOp::Entry => {
            emit_hybrid_btree_mutation(cx, map_op)
        }
        MapOp::WithCapacity
        | MapOp::WithHasher
        | MapOp::WithCapacityAndHasher
        | MapOp::FromIter
        | MapOp::Clone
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
        | MapOp::ShrinkTo => Err("legality.unsupported-btree unexpected basic MapOp".to_owned()),
    }
}

fn emit_hybrid_btree_mutation(cx: &HybridBTreeCx<'_>, map_op: MapOp) -> Result<NativeBody, String> {
    let lcx = cx.lcx;
    let meta = &cx.meta;
    let v_zst = matches!(meta.v_repr, HybridValRepr::Zst { .. });
    let cmp = hybrid_cmp(meta);
    match map_op {
        MapOp::Insert => {
            hybrid_check_sig(lcx.sig, 3)?;
            if lcx.table.peeled(lcx.sig.arguments[2]) != meta.v_desc.id {
                return Err("legality.unsupported-btree insert val arg mismatch".to_owned());
            }
            let (none_idx, some_idx, some_field) = hybrid_option_layout(
                lcx,
                lcx.sig.result,
                HybridOptionPayload::Value(meta.v_desc.id),
            )?;
            let key = hybrid_key_from_owned(cx, lcx.sig.arguments[1], jsast::id("$native1"))?;
            let val_arg = if v_zst {
                jsast::num(0)
            } else {
                jsast::id("$native2")
            };
            let mut set_args = vec![hybrid_recv(meta), key, val_arg, cmp];
            if meta.preserve_key {
                set_args.push(jsast::id("$native1"));
            }
            let mut stmts = vec![jsast::const_(
                "$nh",
                bt_rt_call(ShimHelper::BtSet, set_args),
            )];
            if lcx.element_glue.is_none() {
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::member(jsast::id("arguments"), "length"),
                        jsast::num(3),
                    ),
                    vec![jsast::ret_void()],
                ));
            }
            let old_val = if v_zst {
                jsast::undefined()
            } else {
                bt_rt_res(2)
            };
            stmts.push(jsast::ret(jsast::cond(
                jsast::id("$nh"),
                hybrid_some_expr(lcx, lcx.sig.result, some_idx, some_field, old_val)?,
                hybrid_none_expr(lcx, lcx.sig.result, none_idx)?,
            )));
            Ok(NativeBody {
                parameters: hybrid_params(3),
                statements: stmts,
            })
        }
        MapOp::Remove => {
            hybrid_check_sig(lcx.sig, 2)?;
            let (none_idx, some_idx, some_field) = hybrid_option_layout(
                lcx,
                lcx.sig.result,
                HybridOptionPayload::Value(meta.v_desc.id),
            )?;
            let key = hybrid_key_from_lookup(cx, lcx.sig.arguments[1], jsast::id("$native1"))?;
            let mut stmts = vec![jsast::if_(
                jsast::unary(
                    jsast::UnOp::Not,
                    bt_rt_call(ShimHelper::BtDel, vec![hybrid_recv(meta), key, cmp]),
                ),
                vec![jsast::ret(hybrid_none_expr(lcx, lcx.sig.result, none_idx)?)],
            )];
            if lcx.element_glue.is_none() {
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::member(jsast::id("arguments"), "length"),
                        jsast::num(2),
                    ),
                    vec![jsast::ret_void()],
                ));
            }
            stmts.push(jsast::ret(hybrid_some_expr(
                lcx,
                lcx.sig.result,
                some_idx,
                some_field,
                hybrid_removed_val(meta),
            )?));
            Ok(NativeBody {
                parameters: hybrid_params(2),
                statements: stmts,
            })
        }
        MapOp::RemoveEntry => {
            hybrid_check_sig(lcx.sig, 2)?;
            let (none_idx, some_idx, some_field) = hybrid_option_layout(
                lcx,
                lcx.sig.result,
                HybridOptionPayload::ValuePair {
                    first: meta.k_desc.id,
                    second: meta.v_desc.id,
                },
            )?;
            let key = hybrid_key_from_lookup(cx, lcx.sig.arguments[1], jsast::id("$native1"))?;
            let pair = jsast::array(vec![hybrid_removed_key(meta)?, hybrid_removed_val(meta)]);
            Ok(NativeBody {
                parameters: hybrid_params(2),
                statements: vec![
                    jsast::if_(
                        jsast::unary(
                            jsast::UnOp::Not,
                            bt_rt_call(ShimHelper::BtDel, vec![hybrid_recv(meta), key, cmp]),
                        ),
                        vec![jsast::ret(hybrid_none_expr(lcx, lcx.sig.result, none_idx)?)],
                    ),
                    jsast::ret(hybrid_some_expr(
                        lcx,
                        lcx.sig.result,
                        some_idx,
                        some_field,
                        pair,
                    )?),
                ],
            })
        }
        MapOp::Entry => {
            hybrid_check_sig(lcx.sig, 2)?;
            let (occ_idx, occ_field, vac_idx, vac_field) =
                hybrid_entry_enum_layout(lcx, lcx.sig.result)?;
            let key = hybrid_key_from_owned(cx, lcx.sig.arguments[1], jsast::id("$native1"))?;
            let occ_obj = jsast::object_of(vec![
                ("m", jsast::id("$nm")),
                ("n", bt_rt_res(0)),
                ("i", bt_rt_res(1)),
                ("k", jsast::id("$nmk")),
            ]);
            let vac_obj = jsast::object_of(vec![
                ("m", jsast::id("$nm")),
                ("k", jsast::id("$nmk")),
                ("rk", jsast::id("$native1")),
            ]);
            let occ_enum = crate::lower::js::value::enum_value(
                lcx.table,
                lcx.interns,
                lcx.sig.result,
                occ_idx,
                vec![(occ_field, occ_obj)],
            )
            .ok_or_else(|| {
                "legality.unsupported-btree Entry::Occupied enum_value failed".to_owned()
            })?;
            let vac_enum = crate::lower::js::value::enum_value(
                lcx.table,
                lcx.interns,
                lcx.sig.result,
                vac_idx,
                vec![(vac_field, vac_obj)],
            )
            .ok_or_else(|| {
                "legality.unsupported-btree Entry::Vacant enum_value failed".to_owned()
            })?;
            Ok(NativeBody {
                parameters: hybrid_params(2),
                statements: vec![
                    jsast::const_("$nm", hybrid_recv(meta)),
                    jsast::const_("$nmk", key),
                    jsast::if_(
                        bt_rt_call(
                            ShimHelper::BtFind,
                            vec![jsast::id("$nm"), jsast::id("$nmk"), cmp],
                        ),
                        vec![jsast::ret(occ_enum)],
                    ),
                    jsast::ret(vac_enum),
                ],
            })
        }
        MapOp::New
        | MapOp::Len
        | MapOp::IsEmpty
        | MapOp::Drop
        | MapOp::Clear
        | MapOp::ContainsKey
        | MapOp::Get
        | MapOp::GetMut
        | MapOp::GetKeyValue
        | MapOp::WithCapacity
        | MapOp::WithHasher
        | MapOp::WithCapacityAndHasher
        | MapOp::FromIter
        | MapOp::Clone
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
        | MapOp::ShrinkTo => Err("legality.unsupported-btree unexpected mutation MapOp".to_owned()),
    }
}

fn emit_hybrid_btree_clone(cx: &HybridBTreeCx<'_>) -> Result<NativeBody, String> {
    let lcx = cx.lcx;
    let meta = &cx.meta;
    hybrid_check_sig(lcx.sig, 1)?;
    if lcx.table.peeled(lcx.sig.result) != meta.map_desc.id {
        return Err("legality.unsupported-btree clone return mismatch".to_owned());
    }
    if meta.preserve_key && !(lcx.native_string_enabled && meta.str_repr.is_bytes()) {
        return Err("legality.unsupported-btree clone requires native String".to_owned());
    }
    let val_kind = hybrid_classify_clone_val(cx)
        .ok_or_else(|| "legality.unsupported-btree non-trivially-cloneable value".to_owned())?;
    let clone_nstr = |e: Expr| {
        let s = jsast::member(e, "s");
        jsast::object_of(vec![("s", s.clone()), ("cap", jsast::member(s, "length"))])
    };
    let cv = if meta.preserve_key {
        let cloned_k = clone_nstr(jsast::index(jsast::id("$nv"), jsast::num(1)));
        let cloned_v = match val_kind {
            HybridCloneValKind::Zst => jsast::num(0),
            HybridCloneValKind::DirectCopy => jsast::index(jsast::id("$nv"), jsast::num(0)),
            HybridCloneValKind::NativeString => {
                clone_nstr(jsast::index(jsast::id("$nv"), jsast::num(0)))
            }
        };
        jsast::arrow(
            vec!["$nv".to_owned()],
            jsast::array(vec![cloned_v, cloned_k]),
        )
    } else {
        match val_kind {
            HybridCloneValKind::Zst | HybridCloneValKind::DirectCopy => jsast::null(),
            HybridCloneValKind::NativeString => {
                jsast::arrow(vec!["$nv".to_owned()], clone_nstr(jsast::id("$nv")))
            }
        }
    };
    Ok(NativeBody {
        parameters: hybrid_params(1),
        statements: vec![jsast::ret(bt_rt_call(
            ShimHelper::BtClone,
            vec![hybrid_recv(meta), jsast::null(), cv],
        ))],
    })
}

#[derive(Clone, Copy)]
enum HybridOrderedOp {
    Clone,
    Produce(HybridIterFamily),
    Next(HybridIterFamily),
    NextBack(HybridIterFamily),
    SizeHint(HybridIterFamily),
    Len,
    IterClone,
    IterDefault,
    IntoIterDrop,
}

const HYBRID_ORDERED_OPS: &[(StandardOperation, HybridOrderedOp)] = &[
    (StandardOperation::BTreeMapClone, HybridOrderedOp::Clone),
    (
        StandardOperation::BTreeMapIter,
        HybridOrderedOp::Produce(HybridIterFamily::Iter),
    ),
    (
        StandardOperation::BTreeMapIterNext,
        HybridOrderedOp::Next(HybridIterFamily::Iter),
    ),
    (
        StandardOperation::BTreeMapIterNextBack,
        HybridOrderedOp::NextBack(HybridIterFamily::Iter),
    ),
    (
        StandardOperation::BTreeMapIterSizeHint,
        HybridOrderedOp::SizeHint(HybridIterFamily::Iter),
    ),
    (StandardOperation::BTreeMapIterLen, HybridOrderedOp::Len),
    (
        StandardOperation::BTreeMapIterClone,
        HybridOrderedOp::IterClone,
    ),
    (
        StandardOperation::BTreeMapIterDefault,
        HybridOrderedOp::IterDefault,
    ),
    (
        StandardOperation::BTreeMapKeys,
        HybridOrderedOp::Produce(HybridIterFamily::Keys),
    ),
    (
        StandardOperation::BTreeMapKeysNext,
        HybridOrderedOp::Next(HybridIterFamily::Keys),
    ),
    (
        StandardOperation::BTreeMapKeysNextBack,
        HybridOrderedOp::NextBack(HybridIterFamily::Keys),
    ),
    (
        StandardOperation::BTreeMapKeysSizeHint,
        HybridOrderedOp::SizeHint(HybridIterFamily::Keys),
    ),
    (StandardOperation::BTreeMapKeysLen, HybridOrderedOp::Len),
    (
        StandardOperation::BTreeMapKeysClone,
        HybridOrderedOp::IterClone,
    ),
    (
        StandardOperation::BTreeMapKeysDefault,
        HybridOrderedOp::IterDefault,
    ),
    (
        StandardOperation::BTreeMapValues,
        HybridOrderedOp::Produce(HybridIterFamily::Values),
    ),
    (
        StandardOperation::BTreeMapValuesNext,
        HybridOrderedOp::Next(HybridIterFamily::Values),
    ),
    (
        StandardOperation::BTreeMapValuesNextBack,
        HybridOrderedOp::NextBack(HybridIterFamily::Values),
    ),
    (
        StandardOperation::BTreeMapValuesSizeHint,
        HybridOrderedOp::SizeHint(HybridIterFamily::Values),
    ),
    (StandardOperation::BTreeMapValuesLen, HybridOrderedOp::Len),
    (
        StandardOperation::BTreeMapValuesClone,
        HybridOrderedOp::IterClone,
    ),
    (
        StandardOperation::BTreeMapValuesDefault,
        HybridOrderedOp::IterDefault,
    ),
    (
        StandardOperation::BTreeMapIntoIter,
        HybridOrderedOp::Produce(HybridIterFamily::IntoIter),
    ),
    (
        StandardOperation::BTreeMapIntoIterNext,
        HybridOrderedOp::Next(HybridIterFamily::IntoIter),
    ),
    (
        StandardOperation::BTreeMapIntoIterNextBack,
        HybridOrderedOp::NextBack(HybridIterFamily::IntoIter),
    ),
    (
        StandardOperation::BTreeMapIntoIterSizeHint,
        HybridOrderedOp::SizeHint(HybridIterFamily::IntoIter),
    ),
    (StandardOperation::BTreeMapIntoIterLen, HybridOrderedOp::Len),
    (
        StandardOperation::BTreeMapIntoIterDefault,
        HybridOrderedOp::IterDefault,
    ),
    (
        StandardOperation::BTreeMapIntoIterDrop,
        HybridOrderedOp::IntoIterDrop,
    ),
];

fn emit_hybrid_btree_ordered(
    cx: &HybridBTreeCx<'_>,
    std_op: StandardOperation,
) -> Result<NativeBody, String> {
    let lcx = cx.lcx;
    let meta = &cx.meta;
    let ordered = HYBRID_ORDERED_OPS
        .iter()
        .find(|&&(k, _)| k == std_op)
        .map(|&(_, v)| v)
        .ok_or_else(|| "legality.unsupported-btree non-ordered StandardOperation".to_owned())?;
    match ordered {
        HybridOrderedOp::Clone => emit_hybrid_btree_clone(cx),
        HybridOrderedOp::Produce(family) => {
            hybrid_check_sig(lcx.sig, 1)?;
            if family.yields_key()
                && meta.k_kind == HybridKeyKind::OwnedString
                && !meta.preserve_key
            {
                return Err("legality.unsupported-btree iter requires preserve_key".to_owned());
            }
            hybrid_check_kv_struct(lcx.table, lcx.sig.result, meta.k_desc.id, meta.v_desc.id)?;
            let iter_expr = bt_rt_call(ShimHelper::BtIter, vec![hybrid_recv(meta)]);
            let statements = if family == HybridIterFamily::Values
                && meta.reuse_values_slot
                && meta.v_repr == HybridValRepr::Direct
            {
                vec![
                    jsast::const_("$nit", iter_expr),
                    jsast::assign_stmt(
                        jsast::AssignTarget::member(jsast::id("$nit"), "$s"),
                        crate::ptr::slot(jsast::null(), jsast::num(0)),
                    ),
                    jsast::ret(jsast::id("$nit")),
                ]
            } else {
                vec![jsast::ret(iter_expr)]
            };
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements,
            })
        }
        HybridOrderedOp::Next(family) => emit_hybrid_iter_next(cx, family, false),
        HybridOrderedOp::NextBack(family) => emit_hybrid_iter_next(cx, family, true),
        HybridOrderedOp::SizeHint(family) => emit_hybrid_iter_size_hint(cx, family),
        HybridOrderedOp::Len => {
            hybrid_check_sig(lcx.sig, 1)?;
            hybrid_check_usize_ty(lcx.table, lcx.sig.result)?;
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![jsast::ret(jsast::member(jsast::id("$native0"), "rem"))],
            })
        }
        HybridOrderedOp::IterClone => {
            hybrid_check_sig(lcx.sig, 1)?;
            hybrid_check_kv_struct(lcx.table, lcx.sig.result, meta.k_desc.id, meta.v_desc.id)?;
            let clone_expr = bt_rt_call(ShimHelper::BtIterClone, vec![jsast::id("$native0")]);
            let statements = if std_op == StandardOperation::BTreeMapValuesClone
                && meta.reuse_values_slot
                && meta.v_repr == HybridValRepr::Direct
            {
                vec![
                    jsast::const_("$nit", clone_expr),
                    jsast::assign_stmt(
                        jsast::AssignTarget::member(jsast::id("$nit"), "$s"),
                        crate::ptr::slot(jsast::null(), jsast::num(0)),
                    ),
                    jsast::ret(jsast::id("$nit")),
                ]
            } else {
                vec![jsast::ret(clone_expr)]
            };
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements,
            })
        }
        HybridOrderedOp::IterDefault => {
            hybrid_check_sig(lcx.sig, 0)?;
            hybrid_check_kv_struct(lcx.table, lcx.sig.result, meta.k_desc.id, meta.v_desc.id)?;
            let empty_expr = bt_rt_call(ShimHelper::BtIterEmpty, vec![]);
            let statements = if std_op == StandardOperation::BTreeMapValuesDefault
                && meta.reuse_values_slot
                && meta.v_repr == HybridValRepr::Direct
            {
                vec![
                    jsast::const_("$nit", empty_expr),
                    jsast::assign_stmt(
                        jsast::AssignTarget::member(jsast::id("$nit"), "$s"),
                        crate::ptr::slot(jsast::null(), jsast::num(0)),
                    ),
                    jsast::ret(jsast::id("$nit")),
                ]
            } else {
                vec![jsast::ret(empty_expr)]
            };
            Ok(NativeBody {
                parameters: Vec::new(),
                statements,
            })
        }
        HybridOrderedOp::IntoIterDrop => emit_hybrid_iter_drop(cx),
    }
}

fn emit_hybrid_btree_endpoints(
    cx: &HybridBTreeCx<'_>,
    ext_op: BTreeExtOp,
) -> Result<NativeBody, String> {
    let lcx = cx.lcx;
    let meta = &cx.meta;
    match ext_op {
        BTreeExtOp::FirstKeyValue | BTreeExtOp::LastKeyValue => {
            hybrid_check_sig(lcx.sig, 1)?;
            let (none_idx, some_idx, some_field) = hybrid_option_layout(
                lcx,
                lcx.sig.result,
                HybridOptionPayload::RefPair {
                    first: meta.k_desc.id,
                    second: meta.v_desc.id,
                },
            )?;
            let helper = if ext_op == BTreeExtOp::FirstKeyValue {
                ShimHelper::BtFirst
            } else {
                ShimHelper::BtLast
            };
            let nn = jsast::id("$nn");
            let ni = jsast::id("$ni");
            let pair = jsast::array(vec![
                hybrid_key_ref(nn.clone(), ni.clone(), meta)?,
                hybrid_val_ref(nn, ni, meta),
            ]);
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![
                    jsast::if_(
                        jsast::unary(
                            jsast::UnOp::Not,
                            bt_rt_call(helper, vec![hybrid_recv(meta)]),
                        ),
                        vec![jsast::ret(hybrid_none_expr(lcx, lcx.sig.result, none_idx)?)],
                    ),
                    jsast::const_("$nn", bt_rt_res(0)),
                    jsast::const_("$ni", bt_rt_res(1)),
                    jsast::ret(hybrid_some_expr(
                        lcx,
                        lcx.sig.result,
                        some_idx,
                        some_field,
                        pair,
                    )?),
                ],
            })
        }
        BTreeExtOp::PopFirst | BTreeExtOp::PopLast => {
            hybrid_check_sig(lcx.sig, 1)?;
            let (none_idx, some_idx, some_field) = hybrid_option_layout(
                lcx,
                lcx.sig.result,
                HybridOptionPayload::ValuePair {
                    first: meta.k_desc.id,
                    second: meta.v_desc.id,
                },
            )?;
            let helper = if ext_op == BTreeExtOp::PopFirst {
                ShimHelper::BtPopFirst
            } else {
                ShimHelper::BtPopLast
            };
            let pair = jsast::array(vec![hybrid_removed_key(meta)?, hybrid_removed_val(meta)]);
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![
                    jsast::if_(
                        jsast::unary(
                            jsast::UnOp::Not,
                            bt_rt_call(helper, vec![hybrid_recv(meta)]),
                        ),
                        vec![jsast::ret(hybrid_none_expr(lcx, lcx.sig.result, none_idx)?)],
                    ),
                    jsast::ret(hybrid_some_expr(
                        lcx,
                        lcx.sig.result,
                        some_idx,
                        some_field,
                        pair,
                    )?),
                ],
            })
        }
        BTreeExtOp::FirstEntry | BTreeExtOp::LastEntry => {
            hybrid_check_sig(lcx.sig, 1)?;
            let (none_idx, some_idx, some_field) = hybrid_option_layout(
                lcx,
                lcx.sig.result,
                HybridOptionPayload::KvStruct {
                    k_id: meta.k_desc.id,
                    v_id: meta.v_desc.id,
                },
            )?;
            let helper = if ext_op == BTreeExtOp::FirstEntry {
                ShimHelper::BtFirst
            } else {
                ShimHelper::BtLast
            };
            let occ_obj = jsast::object_of(vec![
                ("m", jsast::id("$nm")),
                ("n", jsast::id("$nn")),
                ("i", jsast::id("$ni")),
                (
                    "k",
                    jsast::index(jsast::member(jsast::id("$nn"), "k"), jsast::id("$ni")),
                ),
            ]);
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![
                    jsast::const_("$nm", hybrid_recv(meta)),
                    jsast::if_(
                        jsast::unary(jsast::UnOp::Not, bt_rt_call(helper, vec![jsast::id("$nm")])),
                        vec![jsast::ret(hybrid_none_expr(lcx, lcx.sig.result, none_idx)?)],
                    ),
                    jsast::const_("$nn", bt_rt_res(0)),
                    jsast::const_("$ni", bt_rt_res(1)),
                    jsast::ret(hybrid_some_expr(
                        lcx,
                        lcx.sig.result,
                        some_idx,
                        some_field,
                        occ_obj,
                    )?),
                ],
            })
        }
        BTreeExtOp::IterMut
        | BTreeExtOp::ValuesMut
        | BTreeExtOp::IntoKeys
        | BTreeExtOp::IntoValues
        | BTreeExtOp::Range
        | BTreeExtOp::RangeMut
        | BTreeExtOp::IterNext(_)
        | BTreeExtOp::IterNextBack(_)
        | BTreeExtOp::IterSizeHint(_)
        | BTreeExtOp::IterLen(_)
        | BTreeExtOp::IterClone(_)
        | BTreeExtOp::IterDefault(_)
        | BTreeExtOp::IterDrop(_) => {
            Err("legality.unsupported-btree unexpected endpoint op".to_owned())
        }
    }
}

fn emit_hybrid_btree_ext(cx: &HybridBTreeCx<'_>, ext_op: BTreeExtOp) -> Result<NativeBody, String> {
    let lcx = cx.lcx;
    let meta = &cx.meta;
    match ext_op {
        BTreeExtOp::FirstKeyValue
        | BTreeExtOp::LastKeyValue
        | BTreeExtOp::PopFirst
        | BTreeExtOp::PopLast
        | BTreeExtOp::FirstEntry
        | BTreeExtOp::LastEntry => emit_hybrid_btree_endpoints(cx, ext_op),
        BTreeExtOp::IterMut
        | BTreeExtOp::ValuesMut
        | BTreeExtOp::IntoKeys
        | BTreeExtOp::IntoValues => {
            hybrid_check_sig(lcx.sig, 1)?;
            if matches!(ext_op, BTreeExtOp::IterMut | BTreeExtOp::IntoKeys)
                && meta.k_kind == HybridKeyKind::OwnedString
                && !meta.preserve_key
            {
                return Err("legality.unsupported-btree ext iter requires preserve_key".to_owned());
            }
            hybrid_check_kv_struct(lcx.table, lcx.sig.result, meta.k_desc.id, meta.v_desc.id)?;
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![jsast::ret(bt_rt_call(
                    ShimHelper::BtIter,
                    vec![hybrid_recv(meta)],
                ))],
            })
        }
        BTreeExtOp::Range | BTreeExtOp::RangeMut => {
            hybrid_check_sig(lcx.sig, 2)?;
            if meta.k_kind == HybridKeyKind::OwnedString && !meta.preserve_key {
                return Err("legality.unsupported-btree range requires preserve_key".to_owned());
            }
            hybrid_check_kv_struct(lcx.table, lcx.sig.result, meta.k_desc.id, meta.v_desc.id)?;
            let (mut stmts, lo, lo_kind, hi, hi_kind) =
                hybrid_range_bounds(cx, lcx.sig.arguments[1], jsast::id("$native1"))?;
            stmts.push(jsast::ret(bt_rt_call(
                ShimHelper::BtRange,
                vec![
                    hybrid_recv(meta),
                    lo,
                    lo_kind,
                    hi,
                    hi_kind,
                    hybrid_cmp(meta),
                ],
            )));
            Ok(NativeBody {
                parameters: hybrid_params(2),
                statements: stmts,
            })
        }
        BTreeExtOp::IterNext(fam) => {
            emit_hybrid_iter_next(cx, HybridIterFamily::from_ext(fam), false)
        }
        BTreeExtOp::IterNextBack(fam) => {
            emit_hybrid_iter_next(cx, HybridIterFamily::from_ext(fam), true)
        }
        BTreeExtOp::IterSizeHint(fam) => {
            emit_hybrid_iter_size_hint(cx, HybridIterFamily::from_ext(fam))
        }
        BTreeExtOp::IterLen(fam) => {
            if matches!(
                fam,
                BTreeExtIterFamily::Range | BTreeExtIterFamily::RangeMut
            ) {
                return Err("legality.unsupported-btree range has no ExactSizeIterator".to_owned());
            }
            hybrid_check_sig(lcx.sig, 1)?;
            hybrid_check_usize_ty(lcx.table, lcx.sig.result)?;
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![jsast::ret(jsast::member(jsast::id("$native0"), "rem"))],
            })
        }
        BTreeExtOp::IterClone(fam) => {
            if fam != BTreeExtIterFamily::Range {
                return Err("legality.unsupported-btree non-cloneable ext iter".to_owned());
            }
            hybrid_check_sig(lcx.sig, 1)?;
            hybrid_check_kv_struct(lcx.table, lcx.sig.result, meta.k_desc.id, meta.v_desc.id)?;
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![jsast::ret(bt_rt_call(
                    ShimHelper::BtIterClone,
                    vec![jsast::id("$native0")],
                ))],
            })
        }
        BTreeExtOp::IterDefault(_) => {
            hybrid_check_sig(lcx.sig, 0)?;
            hybrid_check_kv_struct(lcx.table, lcx.sig.result, meta.k_desc.id, meta.v_desc.id)?;
            Ok(NativeBody {
                parameters: Vec::new(),
                statements: vec![jsast::ret(bt_rt_call(ShimHelper::BtIterEmpty, vec![]))],
            })
        }
        BTreeExtOp::IterDrop(fam) => {
            if !matches!(
                fam,
                BTreeExtIterFamily::IntoKeys | BTreeExtIterFamily::IntoValues
            ) {
                return Err("legality.unsupported-btree non-owning ext iter drop".to_owned());
            }
            emit_hybrid_iter_drop(cx)
        }
    }
}

fn emit_hybrid_btree_entry_aux(
    cx: &HybridBTreeCx<'_>,
    aux_op: HashAuxOp,
) -> Result<NativeBody, String> {
    let lcx = cx.lcx;
    let meta = &cx.meta;
    let v_zst = matches!(meta.v_repr, HybridValRepr::Zst { .. });
    let cmp = hybrid_cmp(meta);
    let e = jsast::id("$native0");
    match aux_op {
        HashAuxOp::OccupiedKey => {
            hybrid_check_sig(lcx.sig, 1)?;
            let k_ref = hybrid_key_ref(jsast::member(e.clone(), "n"), jsast::member(e, "i"), meta)?;
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![jsast::ret(k_ref)],
            })
        }
        HashAuxOp::OccupiedGet | HashAuxOp::OccupiedGetMut | HashAuxOp::OccupiedIntoMut => {
            hybrid_check_sig(lcx.sig, 1)?;
            let v_ref = hybrid_val_ref(jsast::member(e.clone(), "n"), jsast::member(e, "i"), meta);
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![jsast::ret(v_ref)],
            })
        }
        HashAuxOp::OccupiedInsert => {
            hybrid_check_sig(lcx.sig, 2)?;
            if v_zst {
                return Ok(NativeBody {
                    parameters: hybrid_params(2),
                    statements: vec![jsast::ret(jsast::undefined())],
                });
            }
            let stmts = if meta.preserve_key {
                vec![
                    jsast::const_(
                        "$np",
                        jsast::index(
                            jsast::member(jsast::member(e.clone(), "n"), "v"),
                            jsast::member(e, "i"),
                        ),
                    ),
                    jsast::const_("$no", jsast::index(jsast::id("$np"), jsast::num(0))),
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(jsast::id("$np"), jsast::num(0)),
                        jsast::id("$native1"),
                    ),
                    jsast::ret(jsast::id("$no")),
                ]
            } else {
                vec![
                    jsast::const_("$nv", jsast::member(jsast::member(e.clone(), "n"), "v")),
                    jsast::const_("$ni", jsast::member(e, "i")),
                    jsast::const_("$no", jsast::index(jsast::id("$nv"), jsast::id("$ni"))),
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(jsast::id("$nv"), jsast::id("$ni")),
                        jsast::id("$native1"),
                    ),
                    jsast::ret(jsast::id("$no")),
                ]
            };
            Ok(NativeBody {
                parameters: hybrid_params(2),
                statements: stmts,
            })
        }
        HashAuxOp::OccupiedRemove => {
            hybrid_check_sig(lcx.sig, 1)?;
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![
                    jsast::expr_stmt(bt_rt_call(
                        ShimHelper::BtDel,
                        vec![jsast::member(e.clone(), "m"), jsast::member(e, "k"), cmp],
                    )),
                    jsast::ret(hybrid_removed_val(meta)),
                ],
            })
        }
        HashAuxOp::OccupiedRemoveEntry => {
            hybrid_check_sig(lcx.sig, 1)?;
            let pair = jsast::array(vec![hybrid_removed_key(meta)?, hybrid_removed_val(meta)]);
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![
                    jsast::expr_stmt(bt_rt_call(
                        ShimHelper::BtDel,
                        vec![jsast::member(e.clone(), "m"), jsast::member(e, "k"), cmp],
                    )),
                    jsast::ret(pair),
                ],
            })
        }
        HashAuxOp::VacantKey => {
            hybrid_check_sig(lcx.sig, 1)?;
            if meta.k_kind == HybridKeyKind::OwnedString && !meta.preserve_key {
                return Err(
                    "legality.unsupported-btree VacantEntry::key requires preserve_key".to_owned(),
                );
            }
            let k_ref = if meta.k_desc.js.is_indirect {
                jsast::member(e, "rk")
            } else {
                crate::ptr::slot(jsast::array(vec![jsast::member(e, "rk")]), jsast::num(0))
            };
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![jsast::ret(k_ref)],
            })
        }
        HashAuxOp::VacantIntoKey => {
            hybrid_check_sig(lcx.sig, 1)?;
            if meta.k_kind == HybridKeyKind::OwnedString && !meta.preserve_key {
                return Err(
                    "legality.unsupported-btree VacantEntry::into_key requires preserve_key"
                        .to_owned(),
                );
            }
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![jsast::ret(jsast::member(e, "rk"))],
            })
        }
        HashAuxOp::VacantInsert | HashAuxOp::VacantInsertEntry => {
            hybrid_check_sig(lcx.sig, 2)?;
            let val_arg = if v_zst {
                jsast::num(0)
            } else {
                jsast::id("$native1")
            };
            let mut set_args = vec![
                jsast::member(e.clone(), "m"),
                jsast::member(e.clone(), "k"),
                val_arg,
                cmp,
            ];
            if meta.preserve_key {
                set_args.push(jsast::member(e.clone(), "rk"));
            }
            let ret_expr = if aux_op == HashAuxOp::VacantInsertEntry {
                jsast::object_of(vec![
                    ("m", jsast::member(e.clone(), "m")),
                    ("n", bt_rt_res(0)),
                    ("i", bt_rt_res(1)),
                    ("k", jsast::member(e, "k")),
                ])
            } else {
                hybrid_val_ref(bt_rt_res(0), bt_rt_res(1), meta)
            };
            Ok(NativeBody {
                parameters: hybrid_params(2),
                statements: vec![
                    jsast::expr_stmt(bt_rt_call(ShimHelper::BtSet, set_args)),
                    jsast::ret(ret_expr),
                ],
            })
        }
        HashAuxOp::VacantDrop => {
            hybrid_check_sig(lcx.sig, 1)?;
            Ok(NativeBody {
                parameters: hybrid_params(1),
                statements: vec![jsast::ret_void()],
            })
        }
        HashAuxOp::IterNext(_)
        | HashAuxOp::IterSizeHint(_)
        | HashAuxOp::IterLen(_)
        | HashAuxOp::IterClone(_)
        | HashAuxOp::IterDefault(_)
        | HashAuxOp::IterDrop(_) => {
            Err("legality.unsupported-btree unexpected HashAux iter op".to_owned())
        }
    }
}

fn emit_hybrid_btree_item(
    lcx: &LowerCx<'_>,
    map_ty: TypeId,
    op: CollectionItemOp,
    preserve_key: bool,
    use_utf8_cmp: bool,
    reuse_values_slot: bool,
    core_crate_id: Option<u64>,
) -> Result<NativeBody, String> {
    let meta = hybrid_btree_meta(lcx, map_ty, preserve_key, use_utf8_cmp, reuse_values_slot)?;
    let cx = HybridBTreeCx {
        lcx,
        meta,
        core_crate_id,
    };
    match op {
        CollectionItemOp::Basic(map_op) => emit_hybrid_btree_basic(&cx, map_op),
        CollectionItemOp::BTreeOrdered(std_op) => emit_hybrid_btree_ordered(&cx, std_op),
        CollectionItemOp::BTreeExt(ext_op) => emit_hybrid_btree_ext(&cx, ext_op),
        CollectionItemOp::HashAux(aux_op) => emit_hybrid_btree_entry_aux(&cx, aux_op),
        CollectionItemOp::Retain => {
            Err("legality.unsupported-btree retain not supported on BTreeMap".to_owned())
        }
    }
}

fn select_btree_backend(
    kind: NativeCollectionKind,
    group: &BTreeSet<TypeId>,
    items_for_group: &[JsName],
    index: &CollectionIndex,
    element_glue: Option<&JsName>,
    locked_hybrid_btrees: Option<&BTreeSet<TypeId>>,
    str_repr: StrWireRepr,
) -> Result<BTreeBackend, String> {
    if kind != NativeCollectionKind::BTreeMap {
        return Ok(BTreeBackend::JsMap);
    }
    let locked_hybrid =
        locked_hybrid_btrees.is_some_and(|set| group.iter().any(|m| set.contains(m)));
    if locked_hybrid
        && locked_hybrid_btrees.is_some_and(|set| group.iter().any(|m| !set.contains(m)))
    {
        return Err(
            "legality.post-o-btree-backend-conflict group mixes Hybrid and JsMap BTreeMaps"
                .to_owned(),
        );
    }
    let has_ordered_or_ext = items_for_group.iter().any(|name| {
        index.into_iter_drop_glues.contains(name)
            || index.supported_map_items.get(name).is_some_and(|info| {
                matches!(
                    info.op,
                    CollectionItemOp::BTreeOrdered(_) | CollectionItemOp::BTreeExt(_)
                )
            })
    });
    if !locked_hybrid && !has_ordered_or_ext && element_glue.is_none() {
        return Ok(BTreeBackend::JsMap);
    }
    let has_non_exempt_op = has_ordered_or_ext
        || items_for_group.iter().any(|name| {
            index.supported_map_items.get(name).is_some_and(|info| {
                matches!(
                    info.op,
                    CollectionItemOp::Basic(MapOp::Entry | MapOp::GetKeyValue | MapOp::RemoveEntry)
                        | CollectionItemOp::HashAux(_)
                )
            })
        });
    let use_utf8_cmp = !str_repr.is_bytes() || !has_non_exempt_op;
    Ok(BTreeBackend::Hybrid { use_utf8_cmp })
}

fn normalize_btree_item_semantic(
    kind: NativeCollectionKind,
    op: CollectionItemOp,
    is_into_iter_drop: bool,
    fn_semantic: BodySemantic,
) -> BodySemantic {
    if is_into_iter_drop {
        return BodySemantic::Standard(StandardOperation::BTreeMapIntoIterDrop);
    }
    if kind != NativeCollectionKind::BTreeMap || fn_semantic != BodySemantic::Ordinary {
        return fn_semantic;
    }
    match op {
        CollectionItemOp::Basic(MapOp::New) => {
            BodySemantic::Standard(StandardOperation::BTreeMapNew)
        }
        CollectionItemOp::Basic(MapOp::Len) => {
            BodySemantic::Standard(StandardOperation::BTreeMapLen)
        }
        CollectionItemOp::Basic(MapOp::IsEmpty) => {
            BodySemantic::Standard(StandardOperation::BTreeMapIsEmpty)
        }
        CollectionItemOp::Basic(MapOp::Clear) => {
            BodySemantic::Standard(StandardOperation::BTreeMapClear)
        }
        CollectionItemOp::Basic(MapOp::ContainsKey) => {
            BodySemantic::Standard(StandardOperation::BTreeMapContainsKey)
        }
        CollectionItemOp::Basic(MapOp::Get) => {
            BodySemantic::Standard(StandardOperation::BTreeMapGet)
        }
        CollectionItemOp::Basic(MapOp::GetMut) => {
            BodySemantic::Standard(StandardOperation::BTreeMapGetMut)
        }
        CollectionItemOp::Basic(MapOp::Insert) => {
            BodySemantic::Standard(StandardOperation::BTreeMapInsert)
        }
        CollectionItemOp::Basic(MapOp::Remove) => {
            BodySemantic::Standard(StandardOperation::BTreeMapRemove)
        }
        CollectionItemOp::Basic(MapOp::Drop) => {
            BodySemantic::Standard(StandardOperation::BTreeMapDrop)
        }
        CollectionItemOp::BTreeOrdered(std_op) => BodySemantic::Standard(std_op),
        CollectionItemOp::Basic(
            MapOp::WithCapacity
            | MapOp::WithHasher
            | MapOp::WithCapacityAndHasher
            | MapOp::FromIter
            | MapOp::Clone
            | MapOp::GetKeyValue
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
        | CollectionItemOp::BTreeExt(_)
        | CollectionItemOp::HashAux(_)
        | CollectionItemOp::Retain => fn_semantic,
    }
}

fn rewrite_hybrid_btree_group_item(
    name: &JsName,
    lcx: &LowerCx<'_>,
    item_map_ty: TypeId,
    op: CollectionItemOp,
    use_utf8_cmp: bool,
    params: &GroupRewriteParams<'_>,
    out: &mut ValidatedMapRewrites,
) -> Result<(), String> {
    let reuse_values_slot = params
        .map_proofs
        .get(&item_map_ty)
        .is_some_and(|p| p.btree_values_reuse_slot);
    let body = emit_hybrid_btree_item(
        lcx,
        item_map_ty,
        op,
        params.map_cfg.preserve_key,
        use_utf8_cmp,
        reuse_values_slot,
        params.core_crate_id,
    )?;
    let is_noop_drop = params.element_glue.is_none()
        && params.key_drop_glue.is_none()
        && matches!(
            op,
            CollectionItemOp::Basic(MapOp::Drop)
                | CollectionItemOp::BTreeOrdered(StandardOperation::BTreeMapIntoIterDrop)
                | CollectionItemOp::BTreeExt(BTreeExtOp::IterDrop(
                    BTreeExtIterFamily::IntoKeys | BTreeExtIterFamily::IntoValues
                ))
                | CollectionItemOp::HashAux(HashAuxOp::VacantDrop)
        );
    if is_noop_drop {
        out.noop_drops.push(name.clone());
    }
    out.bodies.push((name.clone(), body));
    Ok(())
}

fn is_entry_inline_aux_op(aux_op: HashAuxOp) -> bool {
    matches!(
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
    )
}

/// Classifies a committed Tier-1 `Keys::next` / `Set::Iter::next` / `Values::next` method for
/// zero-allocation non-escaping scalarization in Phase C (`lower/js/map_entry.rs`).
///
/// Only admits direct scalar keys/values whose raw Tier-1 array element (`m.k[i]` / `m.v[i]`)
/// decodes directly without allocating a tuple/newtype wrapper or calling a helper.
fn classify_tier1_iter_next_inline_meta(
    types: &TypeTable,
    kind: NativeCollectionKind,
    item_map_ty: TypeId,
    canon_map_ty: TypeId,
    family: HashIterFamily,
    layout: Tier1Layout,
    proofs: &MapProofs,
) -> Option<Tier1IterNextMeta> {
    let desc = types.get(item_map_ty)?;
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    match family {
        HashIterFamily::MapKeys | HashIterFamily::SetIter => {
            if proofs.newtype_key.is_some() {
                return None;
            }
            let &raw_k = args.first()?;
            let k_desc = types.get(types.peeled(raw_k))?;
            if k_desc.js.is_indirect
                || k_desc.layout.is_zst()
                || k_desc.layout.has_own_drop()
                || !matches!(
                    k_desc.kind,
                    TypeKind::Bool
                        | TypeKind::Char
                        | TypeKind::Integer {
                            width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                            ..
                        }
                )
            {
                return None;
            }
            Some(Tier1IterNextMeta {
                map_ty: canon_map_ty,
                family,
                layout,
            })
        }
        HashIterFamily::MapValues => {
            if kind != NativeCollectionKind::StdHashMap {
                return None;
            }
            let &raw_v = args.get(1)?;
            let v_desc = types.get(types.peeled(raw_v))?;
            if v_desc.js.is_indirect
                || v_desc.layout.is_zst()
                || v_desc.layout.has_own_drop()
                || !matches!(
                    v_desc.kind,
                    TypeKind::Bool
                        | TypeKind::Char
                        | TypeKind::Integer {
                            width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                            ..
                        }
                        | TypeKind::Float(_)
                )
            {
                return None;
            }
            Some(Tier1IterNextMeta {
                map_ty: canon_map_ty,
                family,
                layout,
            })
        }
        HashIterFamily::MapIter
        | HashIterFamily::MapIterMut
        | HashIterFamily::MapValuesMut
        | HashIterFamily::MapIntoIter
        | HashIterFamily::MapIntoKeys
        | HashIterFamily::MapIntoValues
        | HashIterFamily::SetIntoIter
        | HashIterFamily::HostIter
        | HashIterFamily::HostIterMut
        | HashIterFamily::HostKeys => None,
    }
}

/// Returns `(field_idx, inner_ty)` when `ty` is a direct single-non-ZST-field transparent struct
/// (not crossing a transparent union) whose JS value is identically its single field.
fn transparent_struct_single_field(types: &TypeTable, ty: TypeId) -> Option<(u32, TypeId)> {
    let desc = types.get(ty)?;
    if desc.js.is_indirect
        || desc.js.crosses_transparent_union
        || desc.layout.is_zst()
        || matches!(
            desc.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        )
    {
        return None;
    }
    let tr = desc.js.transparent?;
    if tr.ty == ty {
        return None;
    }
    if !matches!(
        desc.kind,
        TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        }
    ) {
        return None;
    }
    Some((tr.field.0, tr.ty))
}

fn callee_is_rc_or_arc_clone(
    call: &Call,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    inner_ty: TypeId,
) -> bool {
    if matches!(
        call.semantic,
        CallSemantic::Standard(StandardOperation::RcClone)
    ) {
        return call.arguments.len() == 1
            && matches!(
                interns.types.get(interns.types.peeled(call.arguments[0].ty)).map(|d| &d.kind),
                Some(TypeKind::Reference { pointee, mutable: false })
                    if *pointee == inner_ty
                        || interns.types.peeled(*pointee) == interns.types.peeled(inner_ty)
            );
    }
    let Callee::Direct(direct) = &call.callee else {
        return false;
    };
    let Some(sym) = interns.str(direct.link_name) else {
        return false;
    };
    // Check unpeeled `inner_ty` first: `types.peeled(Rc<T>)` may strip `Rc<T>` down to
    // `NonNull<RcInner<T>>` / `*const RcInner<T>` whose `candidate()` is `None`.
    let Some(inner_desc) = interns.types.get(inner_ty) else {
        return false;
    };
    if !matches!(
        inner_desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) {
        return false;
    }
    let arg_matches = call.arguments.len() == 1
        && matches!(
            interns.types.get(interns.types.peeled(call.arguments[0].ty)).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, mutable: false })
                if *pointee == inner_ty
                    || interns.types.peeled(*pointee) == interns.types.peeled(inner_ty)
        );
    if !arg_matches {
        return false;
    }
    let path = table.get(sym).and_then(|it| {
        it.jir
            .interns()
            .map(|ci| semantic_ops::item_origin_info(it, ci).1)
    });
    path.is_some_and(|p| (p.contains("Rc<") || p.contains("Arc<")) && p.contains("Clone>::clone"))
}

/// Verifies a standalone `<Outer as Clone>::clone(&self) -> Outer` MIR body strictly clones or
/// copies `(*self).field_idx` with zero side effects, zero mutations, and zero extra calls.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass MIR abstract interpreter verifying pure transparent Clone bodies and recording exact_body_deps"
)]
fn verify_pure_transparent_clone_body(
    body: &FnBody,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    shape: (TypeId, u32, TypeId),
    depth: u8,
    exact_body_deps: &mut BTreeSet<JsName>,
) -> bool {
    let (outer_ty, field_idx, inner_ty) = shape;
    if depth == 0 || body.blocks.len() > 16 || body.signature.arguments.len() != 1 {
        return false;
    }
    let types = &interns.types;
    let inner_peeled = types.peeled(inner_ty);
    let inner_is_copy_prim =
        crate::analysis::heap::is_trivial_copy_primitive_vec_elem(types, interns, inner_ty);

    #[derive(Clone, Copy, Eq, PartialEq)]
    enum CloneVal {
        SelfRef,
        FieldRef,
        InnerCloned,
        OuterCloned,
    }

    let mut env: BTreeMap<LocalId, CloneVal> = BTreeMap::new();
    env.insert(LocalId(1), CloneVal::SelfRef);

    let mut cur = BlockId(0);
    let mut visited = BTreeSet::new();
    let mut rc_clone_calls = 0u8;
    while visited.insert(cur) {
        let Some(block) = body.blocks.get(cur) else {
            return false;
        };
        if block.cleanup {
            return false;
        }
        for stmt in &block.statements {
            match &stmt.kind {
                StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::Nop => {}
                StatementKind::Assign { destination, value } => {
                    if !destination.projection.is_empty() {
                        return false;
                    }
                    let next = match value {
                        Rvalue::Use(op) => match &op.kind {
                            OperandKind::Copy(place) | OperandKind::Move(place) => {
                                match (env.get(&place.local).copied(), place.projection.as_slice())
                                {
                                    (Some(v), []) => Some(v),
                                    (Some(CloneVal::SelfRef), [Projection::Deref])
                                        if inner_is_copy_prim =>
                                    {
                                        Some(CloneVal::OuterCloned)
                                    }
                                    (
                                        Some(CloneVal::SelfRef),
                                        [Projection::Deref, Projection::Field { field, .. }],
                                    ) if inner_is_copy_prim && field.0 == field_idx => {
                                        Some(CloneVal::InnerCloned)
                                    }
                                    (Some(CloneVal::FieldRef), [Projection::Deref])
                                        if inner_is_copy_prim =>
                                    {
                                        Some(CloneVal::InnerCloned)
                                    }
                                    _ => None,
                                }
                            }
                            OperandKind::Constant(_) | OperandKind::RuntimeCheck(_) => None,
                        },
                        Rvalue::CopyForDeref(place) => {
                            if place.projection.is_empty() {
                                env.get(&place.local).copied()
                            } else {
                                None
                            }
                        }
                        Rvalue::Reference {
                            kind:
                                BorrowKind::Shared | BorrowKind::FakeShallow | BorrowKind::FakeDeep,
                            place,
                        } => match (env.get(&place.local).copied(), place.projection.as_slice()) {
                            (
                                Some(CloneVal::SelfRef),
                                [Projection::Deref, Projection::Field { field, .. }],
                            ) if field.0 == field_idx => Some(CloneVal::FieldRef),
                            (Some(CloneVal::SelfRef), [Projection::Deref]) => {
                                Some(CloneVal::SelfRef)
                            }
                            (Some(CloneVal::FieldRef), [Projection::Deref]) => {
                                Some(CloneVal::FieldRef)
                            }
                            _ => None,
                        },
                        Rvalue::Aggregate {
                            kind: AggregateKind::Adt { .. },
                            operands,
                            ..
                        } => {
                            let dest_ty = body.locals.get(destination.local).map(|l| l.ty);
                            if dest_ty != Some(outer_ty) {
                                return false;
                            }
                            let mut saw_inner = false;
                            for (idx, op) in operands.iter().enumerate() {
                                if idx as u32 == field_idx {
                                    let is_cloned = matches!(
                                        &op.kind,
                                        OperandKind::Copy(p) | OperandKind::Move(p)
                                            if p.projection.is_empty()
                                                && env.get(&p.local) == Some(&CloneVal::InnerCloned)
                                    );
                                    if !is_cloned {
                                        return false;
                                    }
                                    saw_inner = true;
                                } else if !types.is_zst(op.ty) {
                                    return false;
                                }
                            }
                            saw_inner.then_some(CloneVal::OuterCloned)
                        }
                        Rvalue::Reborrow {
                            mutable: false,
                            place,
                        } => match (env.get(&place.local).copied(), place.projection.as_slice()) {
                            (
                                Some(CloneVal::SelfRef),
                                [Projection::Deref, Projection::Field { field, .. }],
                            ) if field.0 == field_idx => Some(CloneVal::FieldRef),
                            (Some(CloneVal::SelfRef), [Projection::Deref]) => {
                                Some(CloneVal::SelfRef)
                            }
                            (Some(CloneVal::FieldRef), [Projection::Deref]) => {
                                Some(CloneVal::FieldRef)
                            }
                            _ => None,
                        },
                        Rvalue::Reference {
                            kind:
                                BorrowKind::Mutable | BorrowKind::TwoPhase | BorrowKind::ClosureCapture,
                            ..
                        }
                        | Rvalue::Reborrow { mutable: true, .. }
                        | Rvalue::RawPointer { .. }
                        | Rvalue::Cast { .. }
                        | Rvalue::Binary { .. }
                        | Rvalue::Unary { .. }
                        | Rvalue::Discriminant(_)
                        | Rvalue::Repeat { .. }
                        | Rvalue::Aggregate {
                            kind:
                                AggregateKind::Array(_)
                                | AggregateKind::Tuple
                                | AggregateKind::Closure(_)
                                | AggregateKind::Coroutine(_)
                                | AggregateKind::CoroutineClosure(_)
                                | AggregateKind::RawPointer { .. },
                            ..
                        }
                        | Rvalue::WrapUnsafeBinder(_) => None,
                    };
                    let Some(v) = next else {
                        return false;
                    };
                    env.insert(destination.local, v);
                }
                StatementKind::SetDiscriminant { .. }
                | StatementKind::Assume(_)
                | StatementKind::CopyNonOverlapping { .. } => return false,
            }
        }
        match &block.terminator {
            Terminator::Goto(next) => cur = *next,
            Terminator::Return => {
                return env.get(&LocalId(0)) == Some(&CloneVal::OuterCloned)
                    && (inner_is_copy_prim || rc_clone_calls == 1);
            }
            Terminator::Drop {
                glue: DropGlue::None,
                target,
                ..
            } => cur = *target,
            Terminator::Call(call) => {
                let Some(next) = call.target else {
                    return false;
                };
                let dest = &call.destination;
                if !dest.projection.is_empty() || call.arguments.len() != 1 {
                    return false;
                }
                let arg_is_field_ref = matches!(
                    &call.arguments[0].kind,
                    OperandKind::Copy(p) | OperandKind::Move(p)
                        if p.projection.is_empty()
                            && matches!(
                                env.get(&p.local),
                                Some(CloneVal::FieldRef | CloneVal::SelfRef)
                            )
                );
                if !arg_is_field_ref || types.peeled(dest.ty) != inner_peeled {
                    return false;
                }
                let pure_inner_call = if callee_is_rc_or_arc_clone(call, interns, table, inner_ty) {
                    true
                } else if let Some((inner_f, next_inner)) =
                    transparent_struct_single_field(types, inner_ty)
                {
                    if let Callee::Direct(direct) = &call.callee {
                        interns
                            .str(direct.link_name)
                            .and_then(|sym| table.get(sym))
                            .is_some_and(|ci| {
                                let (Some(c_body), Some(c_interns)) =
                                    (ci.jir.body().and_then(Body::as_fn), ci.jir.interns())
                                else {
                                    return false;
                                };
                                let ok = verify_pure_transparent_clone_body(
                                    c_body,
                                    c_interns,
                                    table,
                                    (inner_ty, inner_f, next_inner),
                                    depth - 1,
                                    exact_body_deps,
                                );
                                if ok {
                                    exact_body_deps.insert(ci.name.clone());
                                }
                                ok
                            })
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !pure_inner_call {
                    return false;
                }
                rc_clone_calls = rc_clone_calls.saturating_add(1);
                if rc_clone_calls > 1 {
                    return false;
                }
                env.insert(dest.local, CloneVal::InnerCloned);
                cur = next;
            }
            Terminator::Drop {
                glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                ..
            }
            | Terminator::Switch { .. }
            | Terminator::Assert { .. }
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_)
            | Terminator::Unreachable
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. } => return false,
        }
    }
    false
}

/// Verifies a `to_vec_global(&[Outer]) -> Vec<Outer>` MIR body where rustc inlined
/// `<Outer as Clone>::clone` directly into the `for b in s { vec.push(b.clone()); }` loop.
///
/// Succeeds ONLY when `Outer` peels transparently to a direct `Rc`/`Arc` inner type `Inner`,
/// the body performs ZERO side effects/statics/asserts/pointee-derefs, and every non-cleanup
/// call is strictly `VecWithCapacity`/`VecPush`/slice-iter plumbing plus **exactly one**
/// `RcClone` on `&Inner`.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass fail-closed MIR verification of inlined transparent Rc clone inside to_vec_global"
)]
fn verify_inlined_to_vec_transparent_rc_clone(
    body: &FnBody,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    outer_ty: TypeId,
    inner_ty: TypeId,
) -> bool {
    let types = &interns.types;
    // Check unpeeled `inner_ty`: `types.peeled(Rc<T>)` may strip `Rc<T>` down to
    // `NonNull<RcInner<T>>` / `*const RcInner<T>` whose `candidate()` is `None`.
    let Some(inner_desc) = types.get(inner_ty) else {
        return false;
    };
    if !matches!(
        inner_desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) {
        return false;
    }
    if body.blocks.len() > 32 {
        return false;
    }
    let outer_peeled = types.peeled(outer_ty);
    let inner_peeled = types.peeled(inner_ty);
    let rc_pointee = match &inner_desc.kind {
        TypeKind::Adt { args, .. } => args.first().copied().map(|t| types.peeled(t)),
        TypeKind::Bool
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
        | TypeKind::Foreign(_) => None,
    };

    let mut rc_clone_count = 0u32;
    let mut saw_vec_push = false;
    let mut saw_vec_with_cap = false;
    let mut non_cleanup_switches = 0u32;

    let place_is_safe = |place: &Place, is_write: bool| -> bool {
        let Some(local_decl) = body.locals.get(place.local) else {
            return false;
        };
        let mut cur_ty = local_decl.ty;
        let mut saw_deref = false;
        for proj in &place.projection {
            match proj {
                Projection::Deref => {
                    saw_deref = true;
                    let peeled = types.peeled(cur_ty);
                    let pt = match types.get(peeled).map(|d| &d.kind) {
                        Some(
                            TypeKind::Reference { pointee, .. }
                            | TypeKind::RawPointer { pointee, .. },
                        ) => *pointee,
                        _ => return false,
                    };
                    let pt_peeled = types.peeled(pt);
                    // Never allow dereferencing into the `Rc`/`Arc` pointee `NodeData`!
                    if Some(pt_peeled) == rc_pointee {
                        return false;
                    }
                    cur_ty = pt;
                }
                Projection::Field { ty, .. } => {
                    cur_ty = *ty;
                }
                Projection::Index(_) | Projection::ConstantIndex { .. } => {
                    cur_ty = match types.get(types.peeled(cur_ty)).map(|d| &d.kind) {
                        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                        _ => return false,
                    };
                }
                Projection::Downcast { .. } => {}
                Projection::Subslice { .. }
                | Projection::OpaqueCast(_)
                | Projection::UnwrapUnsafeBinder(_) => return false,
            }
        }
        if is_write && saw_deref {
            // Only allow writes through local `&mut Vec` / `&mut slice::Iter` references.
            let base_pt = match types.get(types.peeled(local_decl.ty)).map(|d| &d.kind) {
                Some(TypeKind::Reference {
                    pointee,
                    mutable: true,
                }) => types.peeled(*pointee),
                _ => return false,
            };
            let is_vec_or_iter = types.get(base_pt).is_some_and(|d| {
                d.candidate() == RepresentationCandidate::Vec
                    || d.iterator() != IteratorIdentity::None
            });
            if !is_vec_or_iter {
                return false;
            }
        }
        true
    };

    let operand_is_safe = |op: &Operand| -> bool {
        match &op.kind {
            OperandKind::Copy(p) | OperandKind::Move(p) => place_is_safe(p, false),
            OperandKind::Constant(c) => matches!(
                c,
                Constant::Scalar { .. }
                    | Constant::ZeroSized
                    | Constant::Memory(ConstTree::Scalar { .. } | ConstTree::Unit)
            ),
            OperandKind::RuntimeCheck(_) => true,
        }
    };

    for block in &body.blocks {
        if block.cleanup {
            continue;
        }
        for stmt in &block.statements {
            match &stmt.kind {
                StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::Nop => {}
                StatementKind::Assign { destination, value } => {
                    if !place_is_safe(destination, true) {
                        return false;
                    }
                    let rhs_ok = match value {
                        Rvalue::Use(op) => operand_is_safe(op),
                        Rvalue::CopyForDeref(p) => place_is_safe(p, false),
                        Rvalue::Reference { place, .. }
                        | Rvalue::Reborrow { place, .. }
                        | Rvalue::RawPointer { place, .. } => place_is_safe(place, false),
                        Rvalue::Cast {
                            kind:
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::IntToInt,
                            value: op,
                            ..
                        } => operand_is_safe(op),
                        Rvalue::Cast {
                            kind: CastKind::Transmute,
                            value: op,
                            result: dst_ty,
                        } => {
                            let ptr_pointee = |ty: TypeId| -> Option<TypeId> {
                                let peeled = types.peeled(ty);
                                match types.get(peeled).map(|d| &d.kind) {
                                    Some(
                                        TypeKind::Reference { pointee, .. }
                                        | TypeKind::RawPointer { pointee, .. },
                                    ) => Some(types.peeled(*pointee)),
                                    _ => None,
                                }
                            };
                            operand_is_safe(op)
                                && match (ptr_pointee(op.ty), ptr_pointee(*dst_ty)) {
                                    (Some(src_pt), Some(dst_pt)) => {
                                        src_pt == dst_pt && Some(src_pt) != rc_pointee
                                    }
                                    (None, _) | (_, None) => false,
                                }
                        }
                        Rvalue::Binary {
                            op:
                                BinaryOp::Eq
                                | BinaryOp::Ne
                                | BinaryOp::Lt
                                | BinaryOp::Le
                                | BinaryOp::Gt
                                | BinaryOp::Ge
                                | BinaryOp::Offset
                                | BinaryOp::Add
                                | BinaryOp::AddUnchecked
                                | BinaryOp::Sub
                                | BinaryOp::SubUnchecked,
                            left,
                            right,
                        } => operand_is_safe(left) && operand_is_safe(right),
                        Rvalue::Unary {
                            op: UnaryOp::PtrMetadata | UnaryOp::Not,
                            value: op,
                        } => operand_is_safe(op),
                        Rvalue::Discriminant(p) => place_is_safe(p, false),
                        Rvalue::Aggregate { operands, .. } => operands.iter().all(&operand_is_safe),
                        Rvalue::Cast { .. }
                        | Rvalue::Binary { .. }
                        | Rvalue::Unary { .. }
                        | Rvalue::Repeat { .. }
                        | Rvalue::WrapUnsafeBinder(_) => false,
                    };
                    if !rhs_ok {
                        return false;
                    }
                }
                StatementKind::SetDiscriminant { place, .. } => {
                    if !place_is_safe(place, true) {
                        return false;
                    }
                }
                StatementKind::Assume(_) | StatementKind::CopyNonOverlapping { .. } => {
                    return false;
                }
            }
        }
        match &block.terminator {
            Terminator::Goto(_) | Terminator::Return | Terminator::Unreachable => {}
            Terminator::Switch { discriminant, .. } => {
                if !operand_is_safe(discriminant) {
                    return false;
                }
                non_cleanup_switches += 1;
                // Only allow the slice-iter loop termination + Option::Some dispatch switches.
                if non_cleanup_switches > 2 {
                    return false;
                }
            }
            Terminator::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            Terminator::Call(call) => {
                if !call.arguments.iter().all(&operand_is_safe) {
                    return false;
                }
                if callee_is_rc_or_arc_clone(call, interns, table, inner_ty) {
                    rc_clone_count += 1;
                    if rc_clone_count > 1 {
                        return false;
                    }
                } else {
                    let allowed_std = matches!(
                        call.semantic,
                        CallSemantic::Standard(
                            StandardOperation::NativeVecWithCapacity
                                | StandardOperation::VecWithCapacity
                                | StandardOperation::NativeVecPush
                                | StandardOperation::VecPush
                                | StandardOperation::NativeVecPushMut
                                | StandardOperation::VecPushMut
                        )
                    );
                    if matches!(
                        call.semantic,
                        CallSemantic::Standard(
                            StandardOperation::NativeVecWithCapacity
                                | StandardOperation::VecWithCapacity
                        )
                    ) {
                        saw_vec_with_cap = true;
                    }
                    if matches!(
                        call.semantic,
                        CallSemantic::Standard(
                            StandardOperation::NativeVecPush
                                | StandardOperation::VecPush
                                | StandardOperation::NativeVecPushMut
                                | StandardOperation::VecPushMut
                        )
                    ) {
                        saw_vec_push = true;
                    }
                    let allowed_iter_plumbing = if allowed_std {
                        true
                    } else if let Callee::Direct(direct) = &call.callee {
                        interns
                            .str(direct.link_name)
                            .and_then(|sym| table.get(sym))
                            .and_then(|it| {
                                it.jir
                                    .interns()
                                    .map(|ci| semantic_ops::item_origin_info(it, ci))
                            })
                            .is_some_and(|(_, path)| {
                                (path.starts_with("core::")
                                    || path.starts_with("alloc::")
                                    || path.starts_with("std::"))
                                    && (path.contains("slice::iter::Iter")
                                        || path.contains("IntoIterator>::into_iter")
                                        || path.contains("Vec::<") && path.contains("::push")
                                        || path.contains("Vec::<")
                                            && path.contains("::with_capacity"))
                            })
                    } else {
                        false
                    };
                    if !allowed_iter_plumbing {
                        return false;
                    }
                }
            }
            Terminator::Assert { .. }
            | Terminator::Drop {
                glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                ..
            }
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_)
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. } => return false,
        }
    }

    // Confirm signature is `(&[Outer]) -> Vec<Outer>` and we saw exact `with_capacity` + `RcClone` + `push`.
    let sig_ok = body.signature.arguments.len() == 1
        && matches!(
            types.get(types.peeled(body.signature.arguments[0])).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, mutable: false })
                if matches!(
                    types.get(types.peeled(*pointee)).map(|d| &d.kind),
                    Some(TypeKind::Slice(elem)) if *elem == outer_ty || types.peeled(*elem) == outer_peeled
                )
        )
        && matches!(
            types
                .get(body.signature.result)
                .or_else(|| types.get(types.peeled(body.signature.result))),
            Some(d) if d.candidate() == RepresentationCandidate::Vec
                && matches!(
                    &d.kind,
                    TypeKind::Adt { args, .. }
                        if args.first().is_some_and(|&e| e == outer_ty || types.peeled(e) == outer_peeled)
                )
        )
        && inner_ty != outer_ty
        && inner_peeled == outer_peeled;
    sig_ok && rc_clone_count == 1 && saw_vec_with_cap && saw_vec_push
}

/// Discovers transparent single-non-ZST-field structs (`#[repr(transparent)] struct Node(Rc<T>)`)
/// whose `Clone::clone` is a proven pure fieldwise clone with zero side effects, registering
/// [`MapInlineOp::PureTransparentClone`] entries for Phase C `<[T]>::to_vec` / `Vec<T>::clone`.
#[cfg(test)]
fn collect_pure_transparent_clones(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    prev_inline_ops: Option<&BTreeMap<JsName, MapInlineOp>>,
    out: &mut BTreeMap<JsName, MapInlineOp>,
) {
    let mut ignored_deps = BTreeSet::new();
    collect_pure_transparent_clones_with_deps(table, live, prev_inline_ops, out, &mut ignored_deps);
}

fn collect_pure_transparent_clones_with_deps(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    prev_inline_ops: Option<&BTreeMap<JsName, MapInlineOp>>,
    out: &mut BTreeMap<JsName, MapInlineOp>,
    exact_body_deps: &mut BTreeSet<JsName>,
) {
    let mut proven_outers: BTreeSet<TypeId> = BTreeSet::new();

    // Preserve pure-transparent-clone proofs from pre-Phase-O planning (trait coherence guarantees
    // `impl Clone for Outer` is unique program-wide even if Phase O inlined/pruned the item).
    if let Some(prev) = prev_inline_ops {
        for (name, &op) in prev {
            if let MapInlineOp::PureTransparentClone { outer_ty, .. } = op {
                if !out.contains_key(name) {
                    out.insert(name.clone(), op);
                    proven_outers.insert(outer_ty);
                }
            }
        }
    }

    // Path A: standalone `<Outer as Clone>::clone(&self) -> Outer` items.
    for name in live {
        if out.contains_key(name) {
            continue;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(body), Some(interns)) =
            (item.jir.body().and_then(Body::as_fn), item.jir.interns())
        else {
            continue;
        };
        if body.signature.arguments.len() != 1 {
            continue;
        }
        let (_, path) = semantic_ops::item_origin_info(item, interns);
        if !path.contains("Clone>::clone") {
            continue;
        }
        let types = &interns.types;
        let outer_ty = body.signature.result;
        if proven_outers.contains(&outer_ty) {
            continue;
        }
        let arg_matches = matches!(
            types.get(types.peeled(body.signature.arguments[0])).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, mutable: false })
                if *pointee == outer_ty || types.peeled(*pointee) == types.peeled(outer_ty)
        );
        if !arg_matches {
            continue;
        }
        let Some((field_idx, inner_ty)) = transparent_struct_single_field(types, outer_ty) else {
            continue;
        };
        let mut clone_deps = BTreeSet::new();
        if verify_pure_transparent_clone_body(
            body,
            interns,
            table,
            (outer_ty, field_idx, inner_ty),
            8,
            &mut clone_deps,
        ) {
            exact_body_deps.insert(name.clone());
            exact_body_deps.extend(clone_deps);
            out.insert(
                name.clone(),
                MapInlineOp::PureTransparentClone { outer_ty, inner_ty },
            );
            proven_outers.insert(outer_ty);
        }
    }

    // Path B: `alloc::slice::<impl [Outer]>::to_vec` / `to_vec_global` when rustc inlined
    // `<Outer as Clone>::clone` directly into the `for b in s { vec.push(b.clone()); }` loop.
    for name in live {
        if out.contains_key(name) {
            continue;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(body), Some(interns)) =
            (item.jir.body().and_then(Body::as_fn), item.jir.interns())
        else {
            continue;
        };
        if body.signature.arguments.len() != 1 {
            continue;
        }
        let (_, path) = semantic_ops::item_origin_info(item, interns);
        if !(path.contains("alloc::slice::") || path.contains("std::slice::"))
            || !(path.contains("to_vec_global") || path.ends_with("::to_vec"))
        {
            continue;
        }
        let types = &interns.types;
        let Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) = types
            .get(types.peeled(body.signature.arguments[0]))
            .map(|d| &d.kind)
        else {
            continue;
        };
        let Some(TypeKind::Slice(outer_ty)) = types.get(types.peeled(*pointee)).map(|d| &d.kind)
        else {
            continue;
        };
        let outer_ty = *outer_ty;
        if proven_outers.contains(&outer_ty) {
            continue;
        }
        let Some((_, inner_ty)) = transparent_struct_single_field(types, outer_ty) else {
            continue;
        };
        if verify_inlined_to_vec_transparent_rc_clone(body, interns, table, outer_ty, inner_ty) {
            exact_body_deps.insert(name.clone());
            out.insert(
                name.clone(),
                MapInlineOp::PureTransparentClone { outer_ty, inner_ty },
            );
            proven_outers.insert(outer_ty);
        }
    }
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
    let semantic =
        normalize_btree_item_semantic(params.kind, info.op, is_into_iter_drop, fn_semantic);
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
    if let BTreeBackend::Hybrid { use_utf8_cmp } = params.btree_backend {
        let effective_op = if is_into_iter_drop {
            CollectionItemOp::BTreeOrdered(StandardOperation::BTreeMapIntoIterDrop)
        } else {
            info.op
        };
        return rewrite_hybrid_btree_group_item(
            name,
            &lcx,
            item_map_ty,
            effective_op,
            use_utf8_cmp,
            params,
            out,
        );
    }
    let record_basic_meta = |map_op: MapOp, out: &mut ValidatedMapRewrites| {
        if map_op == MapOp::WithHasher {
            out.discarding_hasher_callees.push((name.clone(), 0));
        } else if map_op == MapOp::WithCapacityAndHasher {
            out.discarding_hasher_callees.push((name.clone(), 1));
        }
        if map_op == MapOp::Drop && params.element_glue.is_none() && params.key_drop_glue.is_none()
        {
            out.noop_drops.push(name.clone());
        }
    };
    if let Some(k_glue) = params.key_drop_glue {
        if let Some(override_body) = try_emit_key_drop_override_body(
            &lcx,
            params.kind,
            info.op,
            item_map_ty,
            params.storage,
            params.map_cfg,
            params.element_glue,
            k_glue,
        )? {
            out.bodies.push((name.clone(), override_body));
            return Ok(());
        }
    }
    let native_body = match info.op {
        CollectionItemOp::Retain => {
            let default_proofs = MapProofs::default();
            let proofs = params
                .map_proofs
                .get(&item_map_ty)
                .unwrap_or(&default_proofs);
            emit_retain_native_body(
                item,
                params.table,
                interns,
                params.kind,
                item_map_ty,
                params.element_glue,
                params.key_drop_glue,
                params.storage,
                params.map_cfg,
                proofs,
                params.cx,
                params.assumed_rcfree,
                &mut out.exact_body_deps,
            )?
        }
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
                params.assumed_rcfree,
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
                    params.assumed_rcfree,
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
                    params.assumed_rcfree,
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
                params.assumed_rcfree,
                proofs,
            )
            .map_err(decline_label)?;
            if is_entry_inline_aux_op(aux_op) {
                out.inline_ops.push((
                    name.clone(),
                    MapInlineOp::EntryAux {
                        map_ty: params.canon_map_ty,
                        op: aux_op,
                    },
                ));
            } else if let (HashAuxOp::IterNext(family), Some(layout)) =
                (aux_op, params.storage.tier1_layout())
            {
                if let Some(meta) = classify_tier1_iter_next_inline_meta(
                    &interns.types,
                    params.kind,
                    item_map_ty,
                    params.canon_map_ty,
                    family,
                    layout,
                    proofs,
                ) {
                    out.inline_ops
                        .push((name.clone(), MapInlineOp::Tier1IterNext(meta)));
                }
            }
            NativeBody {
                parameters: rewrite.parameters,
                statements: rewrite.statements,
            }
        }
        CollectionItemOp::BTreeOrdered(_) | CollectionItemOp::BTreeExt(_) => {
            return Err(decline_label(SemanticDecline::WrongNativeType(
                semantic_ops::SignatureSlot::Argument(0),
            )));
        }
    };
    out.bodies.push((name.clone(), native_body));
    Ok(())
}

fn apply_locked_map_constraints(
    group: &BTreeSet<TypeId>,
    locked: LockedMapState<'_>,
    is_hybrid_btree: bool,
    iter_mode: JsMapIterMode,
    storage: &mut MapStorage,
    map_cfg: &mut MapLowerConfig,
) -> Result<(), String> {
    let mut group_locked: Option<(MapStorage, MapLowerConfig)> = None;
    for &m in group {
        if let Some(&prev) = locked.configs.get(&m) {
            if !locked.hybrid_btrees.contains(&m) && is_hybrid_btree {
                return Err(
                    "legality.post-o-btree-backend-drift JsMap BTreeMap drifted to Hybrid"
                        .to_owned(),
                );
            }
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
    let Some((prev_storage, prev_cfg)) = group_locked else {
        return Ok(());
    };
    let storage_drifted = match (prev_storage, *storage) {
        (MapStorage::Tier1(prev_t1), MapStorage::Tier1(cur_t1)) => prev_t1 != cur_t1,
        (
            MapStorage::Tier1(_),
            MapStorage::JsMap { .. }
            | MapStorage::AdaptiveStrMap { .. }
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
            | MapStorage::AdaptiveStrMap { .. }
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
                || cur_iter.requires_more_snapshots_than(prev_iter)
        }
        (
            MapStorage::JsMap {
                values: prev_vals,
                iter: prev_iter,
            },
            MapStorage::Tier1(_) | MapStorage::Tier1I64 { .. },
        ) => prev_vals.is_unboxed() || iter_mode.requires_more_snapshots_than(prev_iter),
        (
            MapStorage::JsMap { .. },
            MapStorage::AdaptiveStrMap { .. } | MapStorage::NestedStrMap { .. },
        ) => true,
        (
            MapStorage::AdaptiveStrMap {
                values: prev_vals,
                iter: prev_iter,
            },
            MapStorage::AdaptiveStrMap {
                values: cur_vals,
                iter: cur_iter,
            },
        ) => {
            (prev_vals.is_unboxed() && !cur_vals.is_unboxed())
                || cur_iter.requires_more_snapshots_than(prev_iter)
        }
        (
            MapStorage::AdaptiveStrMap { .. },
            MapStorage::JsMap { .. }
            | MapStorage::Tier1(_)
            | MapStorage::Tier1I64 { .. }
            | MapStorage::NestedStrMap { .. },
        ) => true,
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
                || cur_iter.requires_more_snapshots_than(prev_iter)
        }
        (
            MapStorage::NestedStrMap { .. },
            MapStorage::JsMap { .. }
            | MapStorage::AdaptiveStrMap { .. }
            | MapStorage::Tier1(_)
            | MapStorage::Tier1I64 { .. },
        ) => true,
    };
    if storage_drifted
        || (!prev_cfg.preserve_key && map_cfg.preserve_key)
        || prev_cfg.str_repr != map_cfg.str_repr
    {
        return Err(
            "legality.post-o-map-config-drift post-O audit stricter than prior config".to_owned(),
        );
    }
    *storage = prev_storage;
    *map_cfg = prev_cfg;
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
    locked_state: Option<LockedMapState<'_>>,
    core_crate_id: Option<u64>,
    assumed_rcfree: &BTreeSet<TypeId>,
) -> Result<ValidatedMapRewrites, String> {
    let canon_map_ty = *group.iter().next().expect("non-empty map group");
    let canon_entry = &index.maps[&canon_map_ty];
    let kind = canon_entry.kind;
    let element_glue = canon_entry.active_drop_glue();
    let key_drop_glue = canon_entry.active_key_drop_glue();
    let (mut storage, mut map_cfg, iter_mode) = compute_group_storage(
        table,
        kind,
        group,
        items_for_group,
        index,
        audit,
        map_proofs,
        cx,
        assumed_rcfree,
    );
    let btree_backend = select_btree_backend(
        kind,
        group,
        items_for_group,
        index,
        element_glue,
        locked_state.map(|s| s.hybrid_btrees),
        map_cfg.str_repr,
    )?;
    let is_hybrid_btree = matches!(btree_backend, BTreeBackend::Hybrid { .. });
    if is_hybrid_btree {
        storage = MapStorage::JsMap {
            values: JsMapValueMode::BoxedSlot,
            iter: JsMapIterMode::Live,
        };
    }

    // Pin to any previously committed post-Phase-O config so un-inlined methods and `NativeBody`
    // rewrites cannot diverge from `OpKind::NativeMap` ops already inlined into callers.
    if let Some(locked) = locked_state {
        apply_locked_map_constraints(
            group,
            locked,
            is_hybrid_btree,
            iter_mode,
            &mut storage,
            &mut map_cfg,
        )?;
    }

    // Defense in depth: even without `locked_state`, honor any `OpKind::NativeMap` metadata
    // already baked into live caller functions and fail closed on conflicting metas.
    for &m in group {
        if let Some(baked_slot) = audit.baked_native_map_meta.get(&m) {
            if is_hybrid_btree {
                return Err(
                    "legality.post-o-btree-baked-conflict Hybrid BTreeMap conflicts with baked NativeMap"
                        .to_owned(),
                );
            }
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
                    let baked_adaptive = items_for_group
                        .iter()
                        .filter_map(|name| table.get(name)?.jir.interns())
                        .find(|interns| interns.types.get(m).is_some())
                        .is_some_and(|interns| {
                            map::is_adaptive_str_map_meta(&interns.types, interns, *baked)
                        });
                    if baked_adaptive {
                        if !matches!(storage, MapStorage::AdaptiveStrMap { .. }) {
                            return Err(
                                "legality.post-o-baked-meta-drift baked AdaptiveStrMap conflicts with audit"
                                    .to_owned(),
                            );
                        }
                        storage = MapStorage::AdaptiveStrMap {
                            values,
                            iter: iter_mode,
                        };
                    } else {
                        if matches!(storage, MapStorage::AdaptiveStrMap { .. }) {
                            return Err(
                                "legality.post-o-baked-meta-drift baked JsMap conflicts with AdaptiveStrMap audit"
                                    .to_owned(),
                            );
                        }
                        storage = MapStorage::JsMap {
                            values,
                            iter: iter_mode,
                        };
                    }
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
        table,
        kind,
        canon_map_ty,
        group,
        element_glue,
        key_drop_glue,
        storage,
        map_cfg,
        btree_backend,
        core_crate_id,
        map_proofs,
        cx,
        assumed_rcfree,
    };
    let mut out = ValidatedMapRewrites {
        bodies: Vec::with_capacity(items_for_group.len()),
        ssa_bodies: Vec::new(),
        noop_drops: Vec::new(),
        inline_ops: Vec::new(),
        storage,
        cfg: map_cfg,
        hybrid_btree: is_hybrid_btree,
        discarding_hasher_callees: Vec::new(),
        exact_body_deps: BTreeSet::new(),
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
    let mut group_meta: BTreeMap<TypeId, (MapStorage, MapLowerConfig, bool, bool)> =
        BTreeMap::new();
    for (&canon, validated) in &validated_rewrites {
        let is_tier1 = matches!(
            validated.storage,
            MapStorage::Tier1(_) | MapStorage::Tier1I64 { .. }
        );
        group_meta.insert(
            canon,
            (
                validated.storage,
                validated.cfg,
                is_tier1,
                validated.hybrid_btree,
            ),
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
                if let Some(&(opts, cfg, is_tier1, is_hybrid)) = group_meta.get(&canon) {
                    let native_label = if is_hybrid {
                        "native-btree"
                    } else {
                        match (kind, is_tier1) {
                            (NativeCollectionKind::StdHashSet, true) => "native-set-tier1",
                            (_, true) => "native-map-tier1",
                            _ => base_native_label,
                        }
                    };
                    let alternatives = ReprChoice::alternatives(native_label);
                    outcome.block.legal += 1;
                    outcome.block.planned += 1;
                    outcome.block.cost_positive += 1;
                    outcome.block.committed += 1;
                    outcome.committed_collections.insert(map_ty, kind);
                    if is_hybrid {
                        outcome.committed_hybrid_btrees.insert(map_ty);
                    }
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
                        outcome.exact_body_deps.extend(validated.exact_body_deps);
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

fn rc_cell_clone_plan_for_val(
    outcome: &ReprOutcome,
    table: &BTreeMap<JsName, LinkItem>,
    sample_types: &TypeTable,
    v_ty: TypeId,
) -> Option<ValueClonePlan> {
    if !crate::analysis::heap::is_global_rc_or_arc_ty(sample_types, v_ty) {
        return None;
    }
    for (op_name, inline) in &outcome.rc_cell_ops {
        let Some(payload) = &inline.rc_payload else {
            continue;
        };
        let Some(item) = table.get(op_name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let target_ty = match item.jir.semantic() {
            Some(BodySemantic::DropGlue { ty, .. }) => Some(ty),
            _ => item.jir.fn_signature().and_then(|sig| {
                let pointee_of = |arg_ty: TypeId| match interns
                    .types
                    .get(interns.types.peeled(arg_ty))
                    .map(|d| &d.kind)
                {
                    Some(
                        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                    ) => Some(*pointee),
                    _ => None,
                };
                if matches!(
                    inline.op,
                    StandardOperation::RcNew
                        | StandardOperation::RcClone
                        | StandardOperation::RcFromVec
                        | StandardOperation::RcFromSliceCopy
                        | StandardOperation::RcFromBox
                        | StandardOperation::RcFromStr
                        | StandardOperation::RcFromString
                ) {
                    Some(sig.result)
                } else if inline.op == StandardOperation::RcTryUnwrap {
                    sig.arguments.first().copied()
                } else if matches!(
                    inline.op,
                    StandardOperation::RcDeref
                        | StandardOperation::RcDrop
                        | StandardOperation::RcSameAlloc
                        | StandardOperation::RcPtrEq
                        | StandardOperation::RcStrongCount
                        | StandardOperation::RcGetMut
                        | StandardOperation::RcMakeMut
                ) {
                    sig.arguments.first().copied().and_then(pointee_of)
                } else {
                    None
                }
            }),
        };
        if target_ty == Some(v_ty) {
            if payload.is_rcfree() {
                return Some(ValueClonePlan::RcFree {
                    rc_direct: inline.rc_direct,
                });
            }
            if matches!(payload, crate::plan::rc_cell::RcPayloadKind::Counted { .. }) {
                return Some(ValueClonePlan::RcCounted {
                    rc_direct: inline.rc_direct,
                });
            }
        }
    }
    if outcome.committed_rcfree_types.contains(&v_ty) {
        return Some(ValueClonePlan::RcFree {
            rc_direct: !sample_types.is_indirect(v_ty),
        });
    }
    None
}

/// Refines committed collection `Drop` / `Clear` / `IterDrop` items whose element drop glue is
/// now provably a no-op because its `Rc`/`Arc` payload committed to `rcfree`, and updates
/// committed `MapOp::Clone` bodies whose `Rc`/`Arc` value committed to `rcfree`/`rc_counted`.
#[expect(
    clippy::too_many_arguments,
    reason = "refines collection drop/clear/iter-drop/clone bodies after rc_cell using full repr context"
)]
#[expect(
    clippy::too_many_lines,
    reason = "refines value/key drop glue and Rc/Arc clone plans across all committed native collection operations"
)]
fn refine_drops_after_rcfree(
    table: &BTreeMap<JsName, LinkItem>,
    index: &CollectionIndex,
    final_map_items: &BTreeMap<TypeId, Vec<JsName>>,
    committed_map_configs: &BTreeMap<TypeId, (MapStorage, MapLowerConfig)>,
    map_proofs: &BTreeMap<TypeId, MapProofs>,
    cx: &ReprCx<'_>,
    core_crate_id: Option<u64>,
    outcome: &mut ReprOutcome,
) -> bool {
    let default_proofs = MapProofs::default();
    let maps = &index.maps;
    let iter_to_maps = &index.iter_to_maps;
    let supported_map_items = &index.supported_map_items;
    if (outcome.committed_rcfree_types.is_empty() && outcome.rc_cell_ops.is_empty())
        || committed_map_configs.is_empty()
    {
        return false;
    }
    let committed_rcfree = outcome.committed_rcfree_types.clone();
    let mut refined_items: BTreeSet<JsName> = BTreeSet::new();
    for (&map_ty, &(storage, map_cfg)) in committed_map_configs {
        let Some(entry) = maps.get(&map_ty) else {
            continue;
        };
        let orig_v_glue = entry.active_drop_glue();
        let orig_k_glue = entry.active_key_drop_glue();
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
        let v_now_noop = orig_v_glue.is_some()
            && matches!(
                required_collection_value_drop_ty(
                    &sample_interns.types,
                    sample_interns,
                    entry.kind,
                    map_ty,
                    &committed_rcfree,
                ),
                Ok(None)
            );
        let k_now_noop = orig_k_glue.is_some()
            && sample_interns.types.get(map_ty).is_some_and(|d| {
                matches!(&d.kind, TypeKind::Adt { args, .. } if args.first().is_some_and(|&kt| {
                    committed_rcfree.contains(&kt)
                        || committed_rcfree.contains(&sample_interns.types.peeled(kt))
                }))
            });
        let has_clone_item = entry.kind != NativeCollectionKind::BTreeMap
            && items_for_map.iter().any(|name| {
                supported_map_items
                    .get(name)
                    .is_some_and(|info| info.op == CollectionItemOp::Basic(MapOp::Clone))
            });
        let rc_clone_plan = if has_clone_item {
            map::collection_value_ty(&sample_interns.types, entry.kind, map_ty).and_then(|v_ty| {
                rc_cell_clone_plan_for_val(outcome, table, &sample_interns.types, v_ty)
            })
        } else {
            None
        };
        if !v_now_noop && !k_now_noop && rc_clone_plan.is_none() {
            continue;
        }
        let next_v_glue = if v_now_noop { None } else { orig_v_glue };
        let next_k_glue = if k_now_noop { None } else { orig_k_glue };
        let is_hybrid_btree = outcome.committed_hybrid_btrees.contains(&map_ty);
        let hybrid_use_utf8_cmp = is_hybrid_btree
            && (!map_cfg.str_repr.is_bytes()
                || !items_for_map.iter().any(|name| {
                    index.into_iter_drop_glues.contains(name)
                        || supported_map_items.get(name).is_some_and(|info| {
                            matches!(
                                info.op,
                                CollectionItemOp::BTreeOrdered(_)
                                    | CollectionItemOp::BTreeExt(_)
                                    | CollectionItemOp::Basic(
                                        MapOp::Entry | MapOp::GetKeyValue | MapOp::RemoveEntry
                                    )
                                    | CollectionItemOp::HashAux(_)
                            )
                        })
                }));

        for name in items_for_map {
            let Some(info) = supported_map_items.get(name) else {
                continue;
            };
            if info.aux_ty.is_none() && info.map_ty != map_ty {
                continue;
            }
            let is_clone_refine =
                info.op == CollectionItemOp::Basic(MapOp::Clone) && rc_clone_plan.is_some();
            if !v_now_noop && !k_now_noop && !is_clone_refine {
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
                element_glue: next_v_glue,
                native_string_enabled: cx.heap.native_string_enabled(),
                native_vec_enabled: cx.heap.native_vec_enabled(),
                str_repr: StrWireRepr::from_fat(cx.heap.fat_str()),
                utf16_str_enabled: cx.heap.utf16_str_enabled(),
            };
            if is_clone_refine && !is_hybrid_btree && entry.kind != NativeCollectionKind::BTreeMap {
                let mut refined_proofs = map_proofs.get(&map_ty).unwrap_or(&default_proofs).clone();
                refined_proofs.value_clone = rc_clone_plan.clone();
                if let Ok(rewrite) = map::rewrite_collection_with_proofs(
                    &lcx,
                    entry.kind,
                    MapOp::Clone,
                    storage,
                    map_cfg,
                    &committed_rcfree,
                    &refined_proofs,
                ) {
                    outcome.bodies.insert(
                        name.clone(),
                        NativeBody {
                            parameters: rewrite.parameters,
                            statements: rewrite.statements,
                        },
                    );
                }
                continue;
            }
            if !v_now_noop && !k_now_noop {
                continue;
            }
            if is_hybrid_btree {
                let effective_op = if index.into_iter_drop_glues.contains(name) {
                    CollectionItemOp::BTreeOrdered(StandardOperation::BTreeMapIntoIterDrop)
                } else {
                    info.op
                };
                let needs_refine = matches!(
                    effective_op,
                    CollectionItemOp::Basic(
                        MapOp::Drop | MapOp::Clear | MapOp::Insert | MapOp::Remove
                    ) | CollectionItemOp::BTreeOrdered(StandardOperation::BTreeMapIntoIterDrop)
                        | CollectionItemOp::BTreeExt(
                            BTreeExtOp::IterDrop(
                                BTreeExtIterFamily::IntoKeys | BTreeExtIterFamily::IntoValues
                            ) | BTreeExtOp::IterNext(BTreeExtIterFamily::IntoKeys)
                                | BTreeExtOp::IterNextBack(BTreeExtIterFamily::IntoKeys)
                        )
                );
                if needs_refine {
                    let target_map_ty = info
                        .aux_ty
                        .and_then(|aux| iter_to_maps.get(&aux))
                        .and_then(|owners| {
                            owners
                                .iter()
                                .copied()
                                .find(|&m| interns.types.get(m).is_some())
                        })
                        .unwrap_or(map_ty);
                    let reuse_values_slot = map_proofs
                        .get(&target_map_ty)
                        .is_some_and(|p| p.btree_values_reuse_slot);
                    if let Ok(body) = emit_hybrid_btree_item(
                        &lcx,
                        target_map_ty,
                        effective_op,
                        map_cfg.preserve_key,
                        hybrid_use_utf8_cmp,
                        reuse_values_slot,
                        core_crate_id,
                    ) {
                        outcome.bodies.insert(name.clone(), body);
                        let now_noop_drop = next_v_glue.is_none()
                            && next_k_glue.is_none()
                            && matches!(
                                effective_op,
                                CollectionItemOp::Basic(MapOp::Drop)
                                    | CollectionItemOp::BTreeOrdered(
                                        StandardOperation::BTreeMapIntoIterDrop
                                    )
                                    | CollectionItemOp::BTreeExt(BTreeExtOp::IterDrop(
                                        BTreeExtIterFamily::IntoKeys
                                            | BTreeExtIterFamily::IntoValues
                                    ))
                            );
                        if now_noop_drop {
                            outcome.noop_drop_glues.insert(name.clone());
                        }
                    }
                }
                continue;
            }
            let proofs = map_proofs.get(&map_ty).unwrap_or(&default_proofs);
            if let Some(k_glue) = next_k_glue {
                if let Ok(Some(override_body)) = try_emit_key_drop_override_body(
                    &lcx,
                    entry.kind,
                    info.op,
                    map_ty,
                    storage,
                    map_cfg,
                    next_v_glue,
                    k_glue,
                ) {
                    outcome.bodies.insert(name.clone(), override_body);
                    continue;
                }
            }
            match info.op {
                CollectionItemOp::Retain => {
                    if let Ok(body) = emit_retain_native_body(
                        item,
                        table,
                        interns,
                        entry.kind,
                        map_ty,
                        next_v_glue,
                        next_k_glue,
                        storage,
                        map_cfg,
                        proofs,
                        cx,
                        &committed_rcfree,
                        &mut outcome.exact_body_deps,
                    ) {
                        outcome.bodies.insert(name.clone(), body);
                    }
                }
                CollectionItemOp::Basic(
                    map_op @ (MapOp::Drop
                    | MapOp::Clear
                    | MapOp::IntoKeys
                    | MapOp::Insert
                    | MapOp::Remove),
                ) if matches!(map_op, MapOp::Drop | MapOp::Clear | MapOp::IntoKeys)
                    || k_now_noop =>
                {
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
                        if map_op == MapOp::Drop && next_v_glue.is_none() && next_k_glue.is_none() {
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
                            if map_op == MapOp::Drop
                                && next_v_glue.is_none()
                                && next_k_glue.is_none()
                            {
                                outcome.noop_drop_glues.insert(name.clone());
                            }
                        }
                    }
                }
                CollectionItemOp::HashAux(
                    aux_op @ (HashAuxOp::IterDrop(_)
                    | HashAuxOp::IterNext(HashIterFamily::MapIntoKeys)
                    | HashAuxOp::OccupiedRemove),
                ) if matches!(
                    aux_op,
                    HashAuxOp::IterDrop(_) | HashAuxOp::IterNext(HashIterFamily::MapIntoKeys)
                ) || k_now_noop =>
                {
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
                        if matches!(aux_op, HashAuxOp::IterDrop(_))
                            && next_v_glue.is_none()
                            && next_k_glue.is_none()
                        {
                            outcome.noop_drop_glues.insert(name.clone());
                        }
                    }
                }
                CollectionItemOp::Basic(
                    MapOp::New
                    | MapOp::WithCapacity
                    | MapOp::WithHasher
                    | MapOp::WithCapacityAndHasher
                    | MapOp::FromIter
                    | MapOp::Clear
                    | MapOp::Drop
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
                    | HashAuxOp::IterDrop(_)
                    | HashAuxOp::IterNext(_)
                    | HashAuxOp::IterSizeHint(_)
                    | HashAuxOp::IterLen(_)
                    | HashAuxOp::IterClone(_)
                    | HashAuxOp::IterDefault(_),
                )
                | CollectionItemOp::BTreeOrdered(_)
                | CollectionItemOp::BTreeExt(_) => {}
            }
        }
    }
    !refined_items.is_empty()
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
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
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
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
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
                            Some(_) => false,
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

#[cfg(test)]
mod pure_transparent_peeled_rc_tests {
    use super::*;
    use crate::item::{AllocatorProvider, ItemKind, LinkJir, Linkage, OptimizationInfo};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::{CallerLocation, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, AggregateKind, BasicBlock, BlockId, Body, BodySemantic, BorrowKind, Call,
        CallSemantic, Callee, Constant, DirectItemRef, FnBody, Local, LocalId, LocalRole, Operand,
        OperandKind, Place, Projection, Rvalue, Signature, StandardOperation, Statement,
        StatementKind, Terminator, Unwind,
    };
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntWidth, JsFacts,
        LayoutFacts, NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TransparentField,
        TypeDescriptor, TypeKind, VariantIdx,
    };
    use mires_object::jir::{DefinitionId, ItemId, StrId, TypeId};
    use mires_object::object::ItemMap;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies Path A (callee_is_rc_or_arc_clone) and Path B (verify_inlined_to_vec_transparent_rc_clone) when Rc<NodeData> peels to raw ptr"
    )]
    fn pure_transparent_clone_handles_peeled_rc_and_fails_closed() {
        let mut interns = Interns::new();
        let alloc_crate = 2u64;
        let user_crate = 9u64;
        let s_node_data = interns.intern_str("NodeData");
        let s_rc = interns.intern_str("Rc");
        let s_node = interns.intern_str("Node");
        let s_vec = interns.intern_str("Vec");
        let s_union_wrap = interns.intern_str("UnionWrap");
        let p_node_clone = interns.intern_str("<user::Node as core::clone::Clone>::clone");
        let p_rc_clone =
            interns.intern_str("<alloc::rc::Rc<NodeData> as core::clone::Clone>::clone");
        let p_to_vec = interns.intern_str("alloc::slice::<impl [Node2]>::to_vec::to_vec_global");
        let p_vcap = interns.intern_str("alloc::vec::Vec::with_capacity");
        let p_vpush = interns.intern_str("alloc::vec::Vec::push");

        let unit_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let node_data = TypeId(3);
        let raw_rc_inner = TypeId(4);
        let rc_ty = TypeId(5);
        let ref_rc = TypeId(6);
        let node_a = TypeId(7);
        let ref_node_a = TypeId(8);
        let node_b = TypeId(9);
        let slice_node_b = TypeId(10);
        let ref_slice_node_b = TypeId(11);
        let vec_node_b = TypeId(12);
        let mut_vec_node_b = TypeId(13);
        let union_wrap = TypeId(14);
        let ref_union_wrap = TypeId(15);

        let mk_desc = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool| {
            let mut js = JsFacts::plain(id);
            js.is_indirect = is_indirect;
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, NonZeroU64::MIN),
                js,
            }
        };
        let mk_ref = |interns: &mut Interns, id: TypeId, pointee: TypeId, mutable: bool| {
            interns.types.insert(mk_desc(
                id,
                TypeKind::Reference { pointee, mutable },
                4,
                false,
            ));
        };

        interns
            .types
            .insert(mk_desc(unit_ty, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            usize_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            node_data,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node_data,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
        // Raw pointer that `Rc<NodeData>` peels down to in real compiled programs (`candidate() == None`).
        interns.types.insert(mk_desc(
            raw_rc_inner,
            TypeKind::RawPointer {
                pointee: node_data,
                mutable: false,
            },
            4,
            false,
        ));
        // `Rc<NodeData>` with `js.peeled = raw_rc_inner` (stripping `RepresentationCandidate::Rc` on `peeled()`).
        let mut rc_desc = mk_desc(
            rc_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 2,
                },
                args: vec![node_data],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: raw_rc_inner,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            4,
            false,
        );
        rc_desc.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: raw_rc_inner,
        });
        rc_desc.js.peeled = raw_rc_inner;
        interns.types.insert(rc_desc);
        mk_ref(&mut interns, ref_rc, rc_ty, false);

        for (id, hash, crosses_union) in [
            (node_a, 10u64, false),
            (node_b, 11u64, false),
            (union_wrap, 12u64, true),
        ] {
            let mut d = mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: user_crate,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: if crosses_union { s_union_wrap } else { s_node },
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: rc_ty,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                4,
                false,
            );
            d.js.transparent = Some(TransparentField {
                field: FieldIdx(0),
                ty: rc_ty,
            });
            d.js.peeled = raw_rc_inner;
            d.js.crosses_transparent_union = crosses_union;
            interns.types.insert(d);
        }
        mk_ref(&mut interns, ref_node_a, node_a, false);
        mk_ref(&mut interns, ref_union_wrap, union_wrap, false);
        interns
            .types
            .insert(mk_desc(slice_node_b, TypeKind::Slice(node_b), 0, false));
        mk_ref(&mut interns, ref_slice_node_b, slice_node_b, false);
        interns.types.insert(mk_desc(
            vec_node_b,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 20,
                },
                args: vec![node_b],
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
            12,
            true,
        ));
        mk_ref(&mut interns, mut_vec_node_b, vec_node_b, true);

        let sym_rc_clone = interns.intern_str("rc_clone_ordinary");
        let sym_vcap = interns.intern_str("vec_cap");
        let sym_vpush = interns.intern_str("vec_push");
        let r_rc_clone = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 100,
                },
                instantiation: 0,
            },
            link_name: sym_rc_clone,
        };
        let r_vcap = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 101,
                },
                instantiation: 0,
            },
            link_name: sym_vcap,
        };
        let r_vpush = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 102,
                },
                instantiation: 0,
            },
            link_name: sym_vpush,
        };

        let mk_l = |role, ty| Local { role, ty };
        let mk_p = |l: u32, projection: Vec<Projection>, ty: TypeId| Place {
            local: LocalId(l),
            projection,
            ty,
        };
        let mk_sig = |arguments: Vec<TypeId>, result: TypeId| Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                ..AbiSignature::default()
            },
            arguments,
            result,
        };

        // Path A: standalone `<Node as Clone>::clone` calling `Rc::clone` with `CallSemantic::Ordinary`
        // (exercises the unpeeled `inner_ty` lookup in `callee_is_rc_or_arc_clone`).
        let mk_clone_body = |hash: u64, adt_hash: u64, outer: TypeId, ref_outer: TypeId| FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: user_crate,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            signature: mk_sig(vec![ref_outer], outer),
            semantic: BodySemantic::Ordinary,
            locals: IndexVec::from(vec![
                mk_l(LocalRole::Return, outer),
                mk_l(LocalRole::Argument, ref_outer),
                mk_l(LocalRole::Temporary, ref_rc),
                mk_l(LocalRole::Temporary, rc_ty),
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: mk_p(2, vec![], ref_rc),
                            value: Rvalue::Reference {
                                kind: BorrowKind::Shared,
                                place: mk_p(
                                    1,
                                    vec![
                                        Projection::Deref,
                                        Projection::Field {
                                            field: FieldIdx(0),
                                            ty: rc_ty,
                                        },
                                    ],
                                    rc_ty,
                                ),
                            },
                        },
                    }],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(r_rc_clone),
                        arguments: vec![Operand {
                            kind: OperandKind::Move(mk_p(2, vec![], ref_rc)),
                            ty: ref_rc,
                        }],
                        destination: mk_p(3, vec![], rc_ty),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::NotTracked,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: mk_p(0, vec![], outer),
                            value: Rvalue::Aggregate {
                                kind: AggregateKind::Adt {
                                    definition: DefinitionId {
                                        crate_id: user_crate,
                                        local_hash: adt_hash,
                                    },
                                    variant: VariantIdx(0),
                                    active_field: None,
                                },
                                result: outer,
                                operands: vec![Operand {
                                    kind: OperandKind::Move(mk_p(3, vec![], rc_ty)),
                                    ty: rc_ty,
                                }],
                            },
                        },
                    }],
                    terminator: Terminator::Return,
                },
            ]),
        };
        let node_a_body = mk_clone_body(200, 10, node_a, ref_node_a);
        let union_body = mk_clone_body(201, 12, union_wrap, ref_union_wrap);

        // Path B: `to_vec_global(&[Node2]) -> Vec<Node2>` with inlined `Rc::clone`.
        let to_vec_body = FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 202,
                },
                instantiation: 0,
            },
            signature: mk_sig(vec![ref_slice_node_b], vec_node_b),
            semantic: BodySemantic::Ordinary,
            locals: IndexVec::from(vec![
                mk_l(LocalRole::Return, vec_node_b),
                mk_l(LocalRole::Argument, ref_slice_node_b),
                mk_l(LocalRole::Temporary, usize_ty),
                mk_l(LocalRole::Temporary, mut_vec_node_b),
                mk_l(LocalRole::Temporary, ref_rc),
                mk_l(LocalRole::Temporary, rc_ty),
                mk_l(LocalRole::Temporary, node_b),
                mk_l(LocalRole::Temporary, unit_ty),
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: mk_p(2, vec![], usize_ty),
                            value: Rvalue::Unary {
                                op: UnaryOp::PtrMetadata,
                                value: Operand {
                                    kind: OperandKind::Copy(mk_p(1, vec![], ref_slice_node_b)),
                                    ty: ref_slice_node_b,
                                },
                            },
                        },
                    }],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(r_vcap),
                        arguments: vec![Operand {
                            kind: OperandKind::Copy(mk_p(2, vec![], usize_ty)),
                            ty: usize_ty,
                        }],
                        destination: mk_p(0, vec![], vec_node_b),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
                        track_caller: CallerLocation::NotTracked,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: mk_p(4, vec![], ref_rc),
                            value: Rvalue::Reference {
                                kind: BorrowKind::Shared,
                                place: mk_p(
                                    1,
                                    vec![
                                        Projection::Deref,
                                        Projection::ConstantIndex {
                                            offset: 0,
                                            min_length: 1,
                                            from_end: false,
                                        },
                                        Projection::Field {
                                            field: FieldIdx(0),
                                            ty: rc_ty,
                                        },
                                    ],
                                    rc_ty,
                                ),
                            },
                        },
                    }],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(r_rc_clone),
                        arguments: vec![Operand {
                            kind: OperandKind::Move(mk_p(4, vec![], ref_rc)),
                            ty: ref_rc,
                        }],
                        destination: mk_p(5, vec![], rc_ty),
                        target: Some(BlockId(2)),
                        unwind: Unwind::Continue,
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::NotTracked,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: mk_p(6, vec![], node_b),
                                value: Rvalue::Aggregate {
                                    kind: AggregateKind::Adt {
                                        definition: DefinitionId {
                                            crate_id: user_crate,
                                            local_hash: 11,
                                        },
                                        variant: VariantIdx(0),
                                        active_field: None,
                                    },
                                    result: node_b,
                                    operands: vec![Operand {
                                        kind: OperandKind::Move(mk_p(5, vec![], rc_ty)),
                                        ty: rc_ty,
                                    }],
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: mk_p(3, vec![], mut_vec_node_b),
                                value: Rvalue::Reference {
                                    kind: BorrowKind::Mutable,
                                    place: mk_p(0, vec![], vec_node_b),
                                },
                            },
                        },
                    ],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(r_vpush),
                        arguments: vec![
                            Operand {
                                kind: OperandKind::Move(mk_p(3, vec![], mut_vec_node_b)),
                                ty: mut_vec_node_b,
                            },
                            Operand {
                                kind: OperandKind::Move(mk_p(6, vec![], node_b)),
                                ty: node_b,
                            },
                        ],
                        destination: mk_p(7, vec![], unit_ty),
                        target: Some(BlockId(3)),
                        unwind: Unwind::Continue,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                        track_caller: CallerLocation::NotTracked,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ]),
        };

        let interns_arc = Arc::new(interns);
        let mk_item = |name: &str, path_id: StrId, body: FnBody| -> LinkItem {
            let summary = mires_object::item::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(body.item),
            );
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: name.to_owned(),
                crate_name: "test".to_owned(),
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Default,
                synthesized: None,
                jir: LinkJir::from_decoded(
                    summary,
                    Body::Function(body),
                    OriginTable::empty(path_id),
                    Arc::clone(&interns_arc),
                ),
            }
        };
        let stub_body = |id: ItemId, sig: Signature, sem: BodySemantic| FnBody {
            item: id,
            signature: sig,
            semantic: sem,
            locals: IndexVec::from(vec![mk_l(LocalRole::Return, unit_ty)]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: mk_p(0, vec![], unit_ty),
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Constant(Constant::ZeroSized),
                            ty: unit_ty,
                        }),
                    },
                }],
                terminator: Terminator::Return,
            }]),
        };

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for it in [
            mk_item("node_a_clone", p_node_clone, node_a_body),
            mk_item("union_wrap_clone", p_node_clone, union_body),
            mk_item("node_b_to_vec_global", p_to_vec, to_vec_body),
            mk_item(
                "rc_clone_ordinary",
                p_rc_clone,
                stub_body(
                    r_rc_clone.item,
                    mk_sig(vec![ref_rc], rc_ty),
                    BodySemantic::Ordinary,
                ),
            ),
            mk_item(
                "vec_cap",
                p_vcap,
                stub_body(
                    r_vcap.item,
                    mk_sig(vec![usize_ty], vec_node_b),
                    BodySemantic::Standard(StandardOperation::NativeVecWithCapacity),
                ),
            ),
            mk_item(
                "vec_push",
                p_vpush,
                stub_body(
                    r_vpush.item,
                    mk_sig(vec![mut_vec_node_b, node_b], unit_ty),
                    BodySemantic::Standard(StandardOperation::NativeVecPush),
                ),
            ),
        ] {
            live.insert(it.name.clone());
            table.insert(it.name.clone(), it);
        }

        // Verify `verify_inlined_to_vec_transparent_rc_clone` directly on peeled `Rc<NodeData>`.
        let to_vec_item = table.get("node_b_to_vec_global").unwrap();
        assert!(
            verify_inlined_to_vec_transparent_rc_clone(
                to_vec_item.jir.body().and_then(Body::as_fn).unwrap(),
                to_vec_item.jir.interns().unwrap(),
                &table,
                node_b,
                rc_ty,
            ),
            "verify_inlined_to_vec_transparent_rc_clone must succeed when Rc<NodeData>.js.peeled is a raw pointer"
        );

        let mut out = BTreeMap::new();
        collect_pure_transparent_clones(&table, &live, None, &mut out);
        assert_eq!(
            out.get("node_a_clone"),
            Some(&MapInlineOp::PureTransparentClone {
                outer_ty: node_a,
                inner_ty: rc_ty,
            }),
            "Path A must prove Node(Rc<NodeData>) even when Rc peels to raw ptr"
        );
        assert_eq!(
            out.get("node_b_to_vec_global"),
            Some(&MapInlineOp::PureTransparentClone {
                outer_ty: node_b,
                inner_ty: rc_ty,
            }),
            "Path B must prove inlined to_vec_global for Node(Rc<NodeData>) when Rc peels to raw ptr"
        );
        assert!(
            !out.contains_key("union_wrap_clone"),
            "wrapper crossing transparent union MUST fail closed"
        );
    }
}
