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

use rcgjs_object::item::AllocatorProvider;
use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::repr::{Carrier, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use rcgjs_object::jir::semantic::{
    BodyKind, BodySemantic, CallSemantic, Callee, ConstTree, DefinitionId, DropGlue,
    GlobalReference, HostPayload, StandardOperation, VtableEntry,
};
use rcgjs_object::jir::types::{
    AllocatorIdentity, FieldKey, NominalAbi, NominalForm, PinnedBoundary, RepresentationCandidate,
    TypeId, TypeKind, TypeTable, TypeWalk,
};
use rcgjs_object::jsast;

use crate::item::{JsName, LinkItem};
use crate::link::lane::{ReprBlock, ReprDecision};
use crate::lower::semantic_ops::map::{self, MapOp, MapRewriteOpts, NativeCollectionKind};
use crate::lower::semantic_ops::ordered_hash_map::{
    self, IndexMapOp, IndexSetOp, LinkedMapOp, OrderedIterKind, OrderedIterOp, OrderedMapHelpers,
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
    /// Synthesized module-level `const` bindings (e.g. `const $ym0 = Symbol();` for
    /// `StructuralEqEnum` fieldless key variants) referenced by committed `NativeBody`s.
    pub synth_consts: BTreeMap<JsName, jsast::Expr>,
    /// True when at least one `BTreeMap`, `LinkedHashMap`, `IndexMap`, or `IndexSet` type
    /// committed to native JS lowering, so nested struct copies in `value::clone_expr_with` and
    /// `ptr::try_inline_overwrite` guard against native map carriers.
    pub has_native_map: bool,
    /// Every collection and iterator `TypeId` whose runtime representation was committed to a
    /// native JS carrier (e.g. `Map`, `Set`, `{ m, a }`, `{ a, i, e }`), so Phase B2 `abi_flat`
    /// never expands their baseline Rust struct fields.
    pub committed_native_types: BTreeSet<TypeId>,
}

impl ReprOutcome {
    /// What a lane retry falls back to: accounting kept, commit disowned.
    pub fn emptied(&self) -> ReprOutcome {
        let mut block = self.block.clone();
        block.committed = 0;
        block.adapters = 0;
        block.versions = 0;
        block.helper_bytes = 0;
        block.applied = 0;
        block.emits = true;
        block.bytes_after = block.bytes_before;
        block.score_after = block.score_before;
        for decision in &mut block.decisions {
            if decision.decline.is_none() && decision.chosen != "baseline" {
                decision.chosen = "baseline".to_owned();
                decision.decline = Some(
                    "version.carrier-commit-rollback a phase-C decline emptied the plan".to_owned(),
                );
            }
        }
        for export in &mut block.exports {
            export.chosen = "baseline".to_owned();
        }
        ReprOutcome {
            block,
            touched: BTreeSet::new(),
            bodies: BTreeMap::new(),
            synth_consts: BTreeMap::new(),
            has_native_map: false,
            committed_native_types: BTreeSet::new(),
        }
    }
}

/// Makes the non-emitting table placeholder for a private clone (used by `plan/abi_flat.rs`).
pub(crate) fn clone_link_item(mut source: LinkItem, name: &JsName) -> LinkItem {
    source.name = name.clone();
    source.linkage = crate::item::Linkage::internal();
    source.order = None;
    source.dts = None;
    source.debug_path = format!("{} [native version]", source.debug_path);
    source
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CollectionItemOp {
    /// Collection method lowered via `map::rewrite_collection` (`BTreeMap` basic ops, `StdHashMap`,
    /// `StdHashSet`, `HostHashMap`).
    Basic(MapOp),
    /// Ordered `BTreeMap` method, `BTreeMapClone`, iterator method, or `DropGlue(IntoIter)`.
    BTreeOrdered(StandardOperation),
    /// Method or `DropGlue` on `hashlink::linked_hash_map::LinkedHashMap`.
    LinkedMap(LinkedMapOp),
    /// Method or `DropGlue` on `indexmap::map::IndexMap`.
    IndexMap(IndexMapOp),
    /// Method or `DropGlue` on `indexmap::set::IndexSet`.
    IndexSet(IndexSetOp),
    /// Method or `DropGlue(IntoIter)` on an iterator owned by `LinkedHashMap`, `IndexMap`, or
    /// `IndexSet`.
    OrderedIter(OrderedIterKind, OrderedIterOp),
}

impl CollectionItemOp {
    fn is_ordered_clone(self) -> bool {
        matches!(
            self,
            Self::LinkedMap(LinkedMapOp::Clone)
                | Self::IndexMap(IndexMapOp::Clone)
                | Self::IndexSet(IndexSetOp::Clone)
        )
    }

    fn may_call_ordered_key_eq(self) -> bool {
        matches!(
            self,
            Self::LinkedMap(
                LinkedMapOp::Insert
                    | LinkedMapOp::Replace
                    | LinkedMapOp::Get
                    | LinkedMapOp::GetMut
                    | LinkedMapOp::GetKeyValue
                    | LinkedMapOp::ContainsKey
                    | LinkedMapOp::Remove
                    | LinkedMapOp::RemoveEntry
                    | LinkedMapOp::PopFront
                    | LinkedMapOp::PopBack
                    | LinkedMapOp::ToBack
                    | LinkedMapOp::Clone
            ) | Self::IndexMap(
                IndexMapOp::Insert
                    | IndexMapOp::InsertFull
                    | IndexMapOp::Get
                    | IndexMapOp::GetMut
                    | IndexMapOp::GetKeyValue
                    | IndexMapOp::GetKeyValueMut
                    | IndexMapOp::GetFull
                    | IndexMapOp::GetFullMut
                    | IndexMapOp::GetIndexOf
                    | IndexMapOp::ContainsKey
                    | IndexMapOp::SwapRemove
                    | IndexMapOp::SwapRemoveEntry
                    | IndexMapOp::SwapRemoveFull
                    | IndexMapOp::SwapRemoveIndex
                    | IndexMapOp::ShiftRemove
                    | IndexMapOp::ShiftRemoveEntry
                    | IndexMapOp::ShiftRemoveFull
                    | IndexMapOp::ShiftRemoveIndex
                    | IndexMapOp::Pop
                    | IndexMapOp::Clone
            ) | Self::IndexSet(
                IndexSetOp::Insert
                    | IndexSetOp::InsertFull
                    | IndexSetOp::Contains
                    | IndexSetOp::Get
                    | IndexSetOp::GetFull
                    | IndexSetOp::GetIndexOf
                    | IndexSetOp::SwapRemove
                    | IndexSetOp::SwapRemoveFull
                    | IndexSetOp::SwapRemoveIndex
                    | IndexSetOp::ShiftRemove
                    | IndexSetOp::ShiftRemoveFull
                    | IndexSetOp::ShiftRemoveIndex
                    | IndexSetOp::SwapTake
                    | IndexSetOp::ShiftTake
                    | IndexSetOp::Pop
                    | IndexSetOp::Clone
            )
        )
    }

    fn is_ordered_drop_or_overwrite(self) -> bool {
        matches!(
            self,
            Self::LinkedMap(
                LinkedMapOp::Clear
                    | LinkedMapOp::Insert
                    | LinkedMapOp::Replace
                    | LinkedMapOp::Remove
                    | LinkedMapOp::Clone
                    | LinkedMapOp::Drop
            ) | Self::IndexMap(
                IndexMapOp::Clear
                    | IndexMapOp::Insert
                    | IndexMapOp::InsertFull
                    | IndexMapOp::SwapRemove
                    | IndexMapOp::ShiftRemove
                    | IndexMapOp::Clone
                    | IndexMapOp::Drop
            ) | Self::IndexSet(
                IndexSetOp::Clear
                    | IndexSetOp::Insert
                    | IndexSetOp::InsertFull
                    | IndexSetOp::SwapRemove
                    | IndexSetOp::SwapRemoveFull
                    | IndexSetOp::SwapRemoveIndex
                    | IndexSetOp::ShiftRemove
                    | IndexSetOp::ShiftRemoveFull
                    | IndexSetOp::ShiftRemoveIndex
                    | IndexSetOp::Clone
                    | IndexSetOp::Drop
            ) | Self::OrderedIter(
                OrderedIterKind::MapIntoIter | OrderedIterKind::SetIntoIter,
                OrderedIterOp::Drop
                    | OrderedIterOp::Count
                    | OrderedIterOp::Nth
                    | OrderedIterOp::NthBack
            )
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SupportedMapItem {
    kind: NativeCollectionKind,
    map_ty: TypeId,
    op: CollectionItemOp,
}

/// Indexed collection and iterator items discovered across `live`.
struct CollectionIndex {
    /// Every supported collection method, `DropGlue(collection)`, iterator method, and
    /// `DropGlue(IntoIter)` item mapped to its owning collection `TypeId` and op kind.
    supported_map_items: BTreeMap<JsName, SupportedMapItem>,
    /// Every candidate collection `TypeId` observed across `live`.
    all_seen_maps: BTreeMap<TypeId, NativeCollectionKind>,
    /// Iterator `TypeId` (`Iter`, `Keys`, `Values`, `IntoIter`) mapped to its unique owning
    /// collection `TypeId`.
    iter_to_map: BTreeMap<TypeId, TypeId>,
    /// `DropGlue(IntoIter)` items for `BTreeMap` whose body lowers as `BTreeMapIntoIterDrop`.
    into_iter_drop_glues: BTreeSet<JsName>,
    /// Collection `TypeId`s disqualified up-front due to ambiguous iterator type ownership.
    conflicting_maps: BTreeSet<TypeId>,
}

fn ordered_iter_producer_kind(op: CollectionItemOp) -> Option<(OrderedIterKind, bool)> {
    match op {
        CollectionItemOp::LinkedMap(LinkedMapOp::Iter)
        | CollectionItemOp::IndexMap(IndexMapOp::Iter) => Some((OrderedIterKind::MapIter, false)),
        CollectionItemOp::LinkedMap(LinkedMapOp::Keys)
        | CollectionItemOp::IndexMap(IndexMapOp::Keys) => Some((OrderedIterKind::MapKeys, false)),
        CollectionItemOp::LinkedMap(LinkedMapOp::Values)
        | CollectionItemOp::IndexMap(IndexMapOp::Values) => {
            Some((OrderedIterKind::MapValues, false))
        }
        CollectionItemOp::LinkedMap(LinkedMapOp::IntoIter)
        | CollectionItemOp::IndexMap(IndexMapOp::IntoIter) => {
            Some((OrderedIterKind::MapIntoIter, true))
        }
        CollectionItemOp::IndexSet(IndexSetOp::Iter) => Some((OrderedIterKind::SetIter, false)),
        CollectionItemOp::IndexSet(IndexSetOp::IntoIter) => {
            Some((OrderedIterKind::SetIntoIter, true))
        }
        _ => None,
    }
}

fn index_collection_items(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> CollectionIndex {
    let mut supported_map_items: BTreeMap<JsName, SupportedMapItem> = BTreeMap::new();
    let mut all_seen_maps: BTreeMap<TypeId, NativeCollectionKind> = BTreeMap::new();
    let mut iter_owners: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut btree_into_iter_tys: BTreeSet<TypeId> = BTreeSet::new();
    let mut ordered_iter_kinds: BTreeMap<TypeId, (NativeCollectionKind, OrderedIterKind)> =
        BTreeMap::new();
    let mut ordered_into_iter_tys: BTreeSet<TypeId> = BTreeSet::new();
    let mut conflicting_maps: BTreeSet<TypeId> = BTreeSet::new();

    // Pass 1: index direct collection methods and `DropGlue(collection)` items, and record
    // iterator types produced by `BTreeMap`, `LinkedHashMap`, `IndexMap`, and `IndexSet` on
    // `Global` / default-hasher maps.
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(body), Some(interns)) = (&item.jir.body, item.jir.interns()) else {
            continue;
        };
        if let Some(info) = classify_collection_item(item, interns, body) {
            all_seen_maps.entry(info.map_ty).or_insert(info.kind);
            supported_map_items.insert(name.clone(), info);
            if info.kind == NativeCollectionKind::BTreeMap {
                if let BodySemantic::Standard(op) = body.semantic {
                    if op.is_btree_map_iter_producer()
                        && interns
                            .types
                            .get(info.map_ty)
                            .is_some_and(|d| d.meta.allocator == AllocatorIdentity::Global)
                    {
                        let iter_ty = interns.types.peeled(body.signature.result);
                        iter_owners.entry(iter_ty).or_default().insert(info.map_ty);
                        if op == StandardOperation::BTreeMapIntoIter {
                            btree_into_iter_tys.insert(iter_ty);
                        }
                    }
                }
            } else if let Some((iter_kind, is_into)) = ordered_iter_producer_kind(info.op) {
                let iter_ty = interns.types.peeled(body.signature.result);
                let valid_owner = interns
                    .types
                    .get(info.map_ty)
                    .is_some_and(|d| d.meta.allocator == AllocatorIdentity::Global);
                let valid_iter = interns
                    .types
                    .get(iter_ty)
                    .is_some_and(|d| d.meta.candidate == RepresentationCandidate::MapIter);
                if valid_owner && valid_iter {
                    iter_owners.entry(iter_ty).or_default().insert(info.map_ty);
                    if let Some(&prev) = ordered_iter_kinds.get(&iter_ty) {
                        if prev != (info.kind, iter_kind) {
                            conflicting_maps.insert(info.map_ty);
                        }
                    } else {
                        ordered_iter_kinds.insert(iter_ty, (info.kind, iter_kind));
                    }
                    if is_into {
                        ordered_into_iter_tys.insert(iter_ty);
                    }
                }
            }
        }
    }

    let mut iter_to_map: BTreeMap<TypeId, TypeId> = BTreeMap::new();
    for (iter_ty, owners) in iter_owners {
        if owners.len() == 1 {
            iter_to_map.insert(iter_ty, *owners.iter().next().expect("non-empty"));
        } else {
            conflicting_maps.extend(owners);
        }
    }

    // Pass 2: attach `btree_map::{Iter, Keys, Values, IntoIter}` and
    // `hashlink`/`indexmap` `{Iter, Keys, Values, IntoIter}` method items and `DropGlue(IntoIter)`
    // items to their unique owning collection.
    let mut into_iter_drop_glues: BTreeSet<JsName> = BTreeSet::new();
    for name in live {
        if supported_map_items.contains_key(name) {
            continue;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(body), Some(interns)) = (&item.jir.body, item.jir.interns()) else {
            continue;
        };
        match body.semantic {
            BodySemantic::Standard(op) if op.is_btree_map_iter_method() => {
                if let Some(iter_ty) =
                    btree_map_iter_ty_of_semantic(&interns.types, op, &body.signature)
                {
                    if let Some(&map_ty) = iter_to_map.get(&iter_ty) {
                        if !ordered_iter_kinds.contains_key(&iter_ty) {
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
            BodySemantic::DropGlue(dropped) => {
                let iter_ty = interns.types.peeled(dropped);
                if btree_into_iter_tys.contains(&iter_ty) {
                    if let Some(&map_ty) = iter_to_map.get(&iter_ty) {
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
                } else if ordered_into_iter_tys.contains(&iter_ty) {
                    if let (Some(&map_ty), Some(&(owner_kind, iter_kind))) =
                        (iter_to_map.get(&iter_ty), ordered_iter_kinds.get(&iter_ty))
                    {
                        supported_map_items.insert(
                            name.clone(),
                            SupportedMapItem {
                                kind: owner_kind,
                                map_ty,
                                op: CollectionItemOp::OrderedIter(iter_kind, OrderedIterOp::Drop),
                            },
                        );
                    }
                }
            }
            BodySemantic::Ordinary => {
                if let Some((iter_ty, iter_op)) =
                    classify_ordered_iter_item(item, interns, body, &ordered_iter_kinds)
                {
                    if let (Some(&map_ty), Some(&(owner_kind, iter_kind))) =
                        (iter_to_map.get(&iter_ty), ordered_iter_kinds.get(&iter_ty))
                    {
                        supported_map_items.insert(
                            name.clone(),
                            SupportedMapItem {
                                kind: owner_kind,
                                map_ty,
                                op: CollectionItemOp::OrderedIter(iter_kind, iter_op),
                            },
                        );
                    }
                }
            }
            _ => {}
        }
    }

    CollectionIndex {
        supported_map_items,
        all_seen_maps,
        iter_to_map,
        into_iter_drop_glues,
        conflicting_maps,
    }
}

/// Single-pass `O(|live|)` index of monomorphic `<T as PartialEq>::eq` and `<T as Clone>::clone`
/// items across `live`, built only when at least one `LinkedHashMap` / `IndexMap` / `IndexSet`
/// candidate is present.
fn index_eq_and_clone_fns(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> (BTreeMap<TypeId, JsName>, BTreeMap<TypeId, JsName>) {
    let mut eq_fns: BTreeMap<TypeId, Option<JsName>> = BTreeMap::new();
    let mut clone_fns: BTreeMap<TypeId, Option<JsName>> = BTreeMap::new();

    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(body), Some(interns)) = (&item.jir.body, item.jir.interns()) else {
            continue;
        };
        if body.semantic != BodySemantic::Ordinary
            || !matches!(body.kind, BodyKind::Function { .. })
        {
            continue;
        }
        let sig = &body.signature;
        if sig.abi.spread.is_some() || sig.abi.caller_location {
            continue;
        }
        let (_, path) = semantic_ops::item_origin_info(item, interns);
        let types = &interns.types;

        if sig.arguments.len() == 2
            && sig.abi.parameters == 2
            && (path.ends_with(" as core::cmp::PartialEq>::eq")
                || path.ends_with(" as std::cmp::PartialEq>::eq"))
            && types
                .get(types.peeled(sig.result))
                .is_some_and(|d| d.kind == TypeKind::Bool)
        {
            let p0 = match types.get(types.peeled(sig.arguments[0])).map(|d| &d.kind) {
                Some(TypeKind::Reference {
                    pointee,
                    mutable: false,
                }) => Some(types.peeled(*pointee)),
                _ => None,
            };
            let p1 = match types.get(types.peeled(sig.arguments[1])).map(|d| &d.kind) {
                Some(TypeKind::Reference {
                    pointee,
                    mutable: false,
                }) => Some(types.peeled(*pointee)),
                _ => None,
            };
            if let (Some(t0), Some(t1)) = (p0, p1) {
                if t0 == t1 {
                    let crate_matches = match types.get(t0).map(|d| &d.kind) {
                        Some(TypeKind::Adt { def, .. }) => {
                            def.crate_id == body.item.definition.crate_id
                        }
                        _ => true,
                    };
                    if crate_matches {
                        eq_fns
                            .entry(t0)
                            .and_modify(|slot| {
                                if slot.as_ref() != Some(name) {
                                    *slot = None;
                                }
                            })
                            .or_insert_with(|| Some(name.clone()));
                    }
                }
            }
        } else if sig.arguments.len() == 1
            && sig.abi.parameters == 1
            && (path.ends_with(" as core::clone::Clone>::clone")
                || path.ends_with(" as std::clone::Clone>::clone"))
        {
            let p0 = match types.get(types.peeled(sig.arguments[0])).map(|d| &d.kind) {
                Some(TypeKind::Reference {
                    pointee,
                    mutable: false,
                }) => Some(types.peeled(*pointee)),
                _ => None,
            };
            let res_ty = types.peeled(sig.result);
            if p0 == Some(res_ty) {
                let crate_matches = match types.get(res_ty).map(|d| &d.kind) {
                    Some(TypeKind::Adt { def, .. }) => {
                        def.crate_id == body.item.definition.crate_id
                    }
                    _ => true,
                };
                if crate_matches {
                    clone_fns
                        .entry(res_ty)
                        .and_modify(|slot| {
                            if slot.as_ref() != Some(name) {
                                *slot = None;
                            }
                        })
                        .or_insert_with(|| Some(name.clone()));
                }
            }
        }
    }

    (
        eq_fns
            .into_iter()
            .filter_map(|(k, v)| v.map(|name| (k, name)))
            .collect(),
        clone_fns
            .into_iter()
            .filter_map(|(k, v)| v.map(|name| (k, name)))
            .collect(),
    )
}

fn allocate_symbol_const_names(
    table: &BTreeMap<JsName, LinkItem>,
    next_id: &mut usize,
    count: usize,
) -> Vec<JsName> {
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let candidate = JsName::new(format!("$ym{}", *next_id));
        *next_id += 1;
        if !table.contains_key(&candidate) {
            out.push(candidate);
        }
    }
    out
}

fn repr_debug() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RCGJS_REPR_DEBUG").is_some())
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
#[allow(
    clippy::too_many_lines,
    reason = "top-level whole-type native container planner coordinating helper resolution, fixpoint, and commit"
)]
pub(crate) fn plan_and_commit(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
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
    outcome.block.families = 2;

    // 1. Index every reachable supported collection method, `BTreeMap` iterator, and `DropGlue`.
    let index = index_collection_items(table, live);

    // 1b. Resolve required element drop glues (for `StdHashMap`, `HostHashMap`, `LinkedHashMap`,
    //     `IndexMap`, `IndexSet`), ordered key/clone/eq helpers, and default-allocator /
    //     iterator-conflict constraints before the fixpoint.
    let mut active_maps: BTreeSet<TypeId> = BTreeSet::new();
    let mut decline_reasons: BTreeMap<TypeId, String> = BTreeMap::new();
    let mut collection_drop_glues: BTreeMap<TypeId, JsName> = BTreeMap::new();
    let mut ordered_helpers: BTreeMap<TypeId, OrderedMapHelpers> = BTreeMap::new();
    let has_ordered_hash_candidates = index.all_seen_maps.values().any(|&k| {
        matches!(
            k,
            NativeCollectionKind::LinkedHashMap
                | NativeCollectionKind::IndexMap
                | NativeCollectionKind::IndexSet
        )
    });
    let (eq_fns, clone_fns) = if has_ordered_hash_candidates {
        index_eq_and_clone_fns(table, live)
    } else {
        (BTreeMap::new(), BTreeMap::new())
    };
    let mut next_symbol_id = 0usize;

    for (&map_ty, &kind) in &index.all_seen_maps {
        if !default_allocator && kind != NativeCollectionKind::HostHashMap {
            decline_reasons.insert(
                map_ty,
                "legality.custom-allocator non-default global allocator".to_owned(),
            );
            continue;
        }
        if index.conflicting_maps.contains(&map_ty) {
            decline_reasons.insert(
                map_ty,
                "legality.order-or-escape collection iterator shared by multiple map types"
                    .to_owned(),
            );
            continue;
        }
        let sample_interns = index
            .supported_map_items
            .iter()
            .filter(|(_, info)| info.map_ty == map_ty)
            .filter_map(|(name, _)| table.get(name)?.jir.interns())
            .find(|interns| interns.types.get(map_ty).is_some());
        let Some(interns) = sample_interns else {
            decline_reasons.insert(
                map_ty,
                "legality.missing-jir missing JIR interns".to_owned(),
            );
            continue;
        };

        if matches!(
            kind,
            NativeCollectionKind::LinkedHashMap
                | NativeCollectionKind::IndexMap
                | NativeCollectionKind::IndexSet
        ) {
            let Some(map_desc) = interns.types.get(map_ty) else {
                decline_reasons.insert(
                    map_ty,
                    "legality.missing-jir missing collection descriptor".to_owned(),
                );
                continue;
            };
            if map_desc.meta.allocator != AllocatorIdentity::Global {
                decline_reasons.insert(
                    map_ty,
                    "legality.custom-hasher non-default collection hasher".to_owned(),
                );
                continue;
            }
            let Some(raw_k_ty) = map::collection_key_ty(&interns.types, map_ty) else {
                decline_reasons
                    .insert(map_ty, decline_label(SemanticDecline::WrongArgumentType(1)));
                continue;
            };
            let key_req = match ordered_hash_map::analyze_ordered_key(
                &interns.types,
                interns,
                raw_k_ty,
                cx.heap.native_string_enabled,
                cx.heap.native_vec_enabled,
                cx.heap.fat_str,
            ) {
                Ok(req) => req,
                Err(decline) => {
                    decline_reasons.insert(map_ty, decline_label(decline));
                    continue;
                }
            };
            let key_drop = match map::required_key_drop_ty(&interns.types, interns, map_ty) {
                None => None,
                Some(drop_k_ty) => {
                    let peeled_k = interns.types.peeled(drop_k_ty);
                    let glue = cx
                        .drop_glue
                        .get(&drop_k_ty)
                        .or_else(|| cx.drop_glue.get(&peeled_k))
                        .and_then(|g| live.get(g.as_str()).cloned());
                    let Some(glue_name) = glue else {
                        decline_reasons
                            .insert(map_ty, decline_label(SemanticDecline::ElementDropRequired));
                        continue;
                    };
                    Some(glue_name)
                }
            };
            let val_drop = match map::required_value_drop_ty(&interns.types, interns, kind, map_ty)
            {
                Ok(None) => None,
                Ok(Some(drop_v_ty)) => {
                    let peeled_v = interns.types.peeled(drop_v_ty);
                    let glue = cx
                        .drop_glue
                        .get(&drop_v_ty)
                        .or_else(|| cx.drop_glue.get(&peeled_v))
                        .and_then(|g| live.get(g.as_str()).cloned());
                    let Some(glue_name) = glue else {
                        decline_reasons
                            .insert(map_ty, decline_label(SemanticDecline::ElementDropRequired));
                        continue;
                    };
                    Some(glue_name)
                }
                Err(decline) => {
                    decline_reasons.insert(map_ty, decline_label(decline));
                    continue;
                }
            };
            let peeled_k_ty = interns.types.peeled(raw_k_ty);
            let key_eq = if key_req.needs_key_eq {
                eq_fns.get(&peeled_k_ty).cloned()
            } else {
                None
            };
            let key_clone = if ordered_hash_map::needs_monomorphic_clone_fn(
                &interns.types,
                raw_k_ty,
                cx.heap.native_string_enabled,
                cx.heap.fat_str,
            ) {
                clone_fns.get(&peeled_k_ty).cloned()
            } else {
                None
            };
            let val_clone =
                map::collection_value_ty(&interns.types, kind, map_ty).and_then(|raw_v_ty| {
                    if interns.types.is_zst(raw_v_ty)
                        || !ordered_hash_map::needs_monomorphic_clone_fn(
                            &interns.types,
                            raw_v_ty,
                            cx.heap.native_string_enabled,
                            cx.heap.fat_str,
                        )
                    {
                        None
                    } else {
                        clone_fns.get(&interns.types.peeled(raw_v_ty)).cloned()
                    }
                });
            let symbol_names =
                allocate_symbol_const_names(table, &mut next_symbol_id, key_req.symbol_count);
            let side_symbols =
                allocate_symbol_const_names(table, &mut next_symbol_id, key_req.side_symbol_count);
            let complex_symbol = if key_req.needs_complex_symbol {
                allocate_symbol_const_names(table, &mut next_symbol_id, 1)
                    .into_iter()
                    .next()
            } else {
                None
            };
            ordered_helpers.insert(
                map_ty,
                OrderedMapHelpers {
                    key_eq,
                    key_clone,
                    val_clone,
                    key_drop,
                    val_drop,
                    symbol_names,
                    side_symbols,
                    complex_symbol,
                },
            );
            active_maps.insert(map_ty);
            continue;
        }

        match map::required_value_drop_ty(&interns.types, interns, kind, map_ty) {
            Ok(None) => {
                active_maps.insert(map_ty);
            }
            Ok(Some(raw_v_ty)) => {
                let peeled_v_ty = interns.types.peeled(raw_v_ty);
                let glue = cx
                    .drop_glue
                    .get(&raw_v_ty)
                    .or_else(|| cx.drop_glue.get(&peeled_v_ty))
                    .and_then(|g| live.get(g.as_str()).cloned());
                if let Some(glue_name) = glue {
                    collection_drop_glues.insert(map_ty, glue_name);
                    active_maps.insert(map_ty);
                } else {
                    decline_reasons
                        .insert(map_ty, decline_label(SemanticDecline::ElementDropRequired));
                }
            }
            Err(decline) => {
                decline_reasons.insert(map_ty, decline_label(decline));
            }
        }
    }

    // 2. Fixpoint: compute the items reachable from program roots WITHOUT descending into the
    //    bodies of still-candidate collection / iterator items (whose internal `btree::*`,
    //    `hash_map::*`, `hashbrown::*`, `LazyLeafRange`, or `MapEntry` helpers become dead once
    //    replaced with JS `Map`/`Set` bodies), while still enqueuing any resolved element
    //    `DropGlue`, `K::eq`, or `Clone` helpers that replaced bodies call. If any candidate
    //    collection `TypeId` is disqualified by user code or fails legality, demote it and re-run
    //    so its unreplaced bodies' callees are also audited.
    let (final_audit, final_map_items, validated_rewrites) = loop {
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
            &active_maps,
            &collection_drop_glues,
            &ordered_helpers,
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
        let mut next_rewrites: BTreeMap<TypeId, Vec<(JsName, NativeBody)>> = BTreeMap::new();
        let candidates: Vec<TypeId> = active_maps.iter().copied().collect();
        for map_ty in candidates {
            let kind = index.all_seen_maps[&map_ty];
            if audit.disqualified_maps.contains(&map_ty) {
                active_maps.remove(&map_ty);
                decline_reasons.insert(
                    map_ty,
                    "legality.order-or-escape collection observed by unsupported operation or escape"
                        .to_owned(),
                );
                demoted = true;
                continue;
            }
            let Some(items_for_map) = map_items.get(&map_ty) else {
                active_maps.remove(&map_ty);
                demoted = true;
                continue;
            };
            match validate_collection_items(
                table,
                kind,
                map_ty,
                items_for_map,
                &index.supported_map_items,
                &index.into_iter_drop_glues,
                &audit,
                collection_drop_glues.get(&map_ty),
                ordered_helpers.get(&map_ty),
                cx,
            ) {
                Ok(rewrites) => {
                    next_rewrites.insert(map_ty, rewrites);
                }
                Err(reason) => {
                    active_maps.remove(&map_ty);
                    decline_reasons.insert(map_ty, reason);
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
        &index.all_seen_maps,
        &index.iter_to_map,
        &final_map_items,
        &index.supported_map_items,
        &active_maps,
        &decline_reasons,
        &ordered_helpers,
        validated_rewrites,
        &mut outcome,
    );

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
    /// Map TypeIds whose `get_mut` operation is reachable (must keep `[v]` boxed slots for direct `V`).
    maps_with_get_mut: BTreeSet<TypeId>,
    /// Map TypeIds whose `get` result (`Option<&V>`) may have its reference identity observed
    /// (must keep `[v]` boxed slots for direct `V`).
    maps_with_get_identity: BTreeSet<TypeId>,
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
    if desc.meta.candidate != RepresentationCandidate::None {
        Some((desc.meta.candidate, peeled))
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
/// transitively reachable from it via `TypeWalk::WithAdtArgs`) has been visited for a given
/// disqualification predicate in a given `TypeTable`, re-visiting it cannot discover any new type.
#[derive(Default)]
struct AuditTypeMemo {
    all_maps: HashMap<usize, HashSet<TypeId>>,
    all_boxes: HashMap<usize, HashSet<TypeId>>,
}

/// Visits `ty` and every non-ZST type transitively reachable via `TypeWalk::WithAdtArgs`, skipping
/// any `TypeId` already recorded in `visited`. Because `visited` is updated only when a node and
/// all of its children are scheduled onto `stack`, skipping an already-visited node is exact
/// whenever `f` populates a monotone set.
fn visit_types_with_memo(
    table: &TypeTable,
    ty: TypeId,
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
        // Zero-sized marker types (`PhantomData<BTreeMap<K, V>>`, `serde`'s `MapVisitor`, etc.)
        // carry no runtime value of their type arguments and must not disqualify `BTreeMap`/`Box`.
        if descriptor.layout.zst {
            continue;
        }
        let mut push = |child: TypeId| {
            if visited.insert(child) {
                stack.push(child);
            }
        };
        match &descriptor.kind {
            TypeKind::Tuple(elements) => {
                for &elem in elements.iter().rev() {
                    push(elem);
                }
            }
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => push(*element),
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                push(*pointee);
            }
            TypeKind::Adt { args, variants, .. } => {
                for variant in variants.iter().rev() {
                    for field in variant.fields.iter().rev() {
                        push(field.ty);
                    }
                }
                for &arg in args.iter().rev() {
                    push(arg);
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for &upvar in upvars.iter().rev() {
                    push(upvar);
                }
            }
            TypeKind::Coroutine {
                upvars,
                saved_locals,
                variants,
                ..
            } => {
                for variant in variants.iter().rev() {
                    for field in variant.fields.iter().rev() {
                        push(field.ty);
                    }
                }
                for &(_, saved) in saved_locals.iter().rev() {
                    push(saved);
                }
                for &upvar in upvars.iter().rev() {
                    push(upvar);
                }
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float { .. }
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

impl AuditTypeMemo {
    fn collect_boxes(&mut self, table: &TypeTable, ty: TypeId, out: &mut BTreeSet<TypeId>) {
        let visited = self
            .all_boxes
            .entry(std::ptr::from_ref(table) as usize)
            .or_default();
        visit_types_with_memo(table, ty, visited, &mut |current| {
            let peeled = table.peeled(current);
            if table
                .get(peeled)
                .is_some_and(|desc| desc.meta.candidate == RepresentationCandidate::Box)
            {
                out.insert(peeled);
            }
        });
    }

    fn collect_collections(&mut self, table: &TypeTable, ty: TypeId, out: &mut BTreeSet<TypeId>) {
        let visited = self
            .all_maps
            .entry(std::ptr::from_ref(table) as usize)
            .or_default();
        visit_types_with_memo(table, ty, visited, &mut |current| {
            if let Some((_, id)) = map::collection_kind_of(table, current) {
                out.insert(id);
            }
        });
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
    if matches!(
        item.jir.body.as_ref().map(|b| b.semantic),
        Some(BodySemantic::DropGlue(_))
    ) {
        return true;
    }
    let (crate_name, path) = semantic_ops::item_origin_info(item, interns);
    (crate_name == "alloc" || path.starts_with("alloc::"))
        && (path.contains("boxed::Box::new")
            || path.contains("boxed::Box::try_new")
            || path.contains("boxed::Box::pin"))
}

#[allow(
    clippy::too_many_lines,
    reason = "single dispatch table classifying methods across BTreeMap, LinkedHashMap, IndexMap, IndexSet, and HashMap/HashSet"
)]
fn classify_collection_item(
    item: &LinkItem,
    interns: &Interns,
    body: &rcgjs_object::jir::semantic::Body,
) -> Option<SupportedMapItem> {
    let table = &interns.types;
    let sig = &body.signature;
    match body.semantic {
        BodySemantic::DropGlue(dropped) => {
            let (kind, map_ty) = map::collection_kind_of(table, dropped)?;
            let op = match kind {
                NativeCollectionKind::LinkedHashMap => {
                    CollectionItemOp::LinkedMap(LinkedMapOp::Drop)
                }
                NativeCollectionKind::IndexMap => CollectionItemOp::IndexMap(IndexMapOp::Drop),
                NativeCollectionKind::IndexSet => CollectionItemOp::IndexSet(IndexSetOp::Drop),
                _ => CollectionItemOp::Basic(MapOp::Drop),
            };
            return Some(SupportedMapItem { kind, map_ty, op });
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
        || owner_path.contains("::IndexedEntry")
        || owner_path.contains("::Iter")
        || owner_path.contains("::IntoIter")
        || owner_path.contains("::IntoKeys")
        || owner_path.contains("::IntoValues")
        || owner_path.contains("::Keys")
        || owner_path.contains("::Values")
        || owner_path.contains("::Drain")
        || owner_path.contains("::Splice")
        || owner_path.contains("::ExtractIf")
        || owner_path.contains("::Slice")
        || owner_path.contains("::Cursor")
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
    if def.crate_id != body.item.definition.crate_id {
        return None;
    }

    let into_iter_is_shared_ref = || -> Option<bool> {
        let arg0 = table.get(table.peeled(*args.first()?))?;
        match arg0.kind {
            TypeKind::Reference { mutable: false, .. } => Some(true),
            TypeKind::Reference { mutable: true, .. } | TypeKind::RawPointer { .. } => None,
            _ => Some(false),
        }
    };

    match kind {
        NativeCollectionKind::LinkedHashMap => {
            if !owner_path.contains("LinkedHashMap") {
                return None;
            }
            let op = match method {
                "new" if args.is_empty() => LinkedMapOp::New,
                "default" if args.is_empty() && path.contains("Default>::default") => {
                    LinkedMapOp::New
                }
                "with_capacity" if args.len() == 1 => LinkedMapOp::WithCapacity,
                "len" if args.len() == 1 => LinkedMapOp::Len,
                "is_empty" if args.len() == 1 => LinkedMapOp::IsEmpty,
                "clear" if args.len() == 1 => LinkedMapOp::Clear,
                "insert" if args.len() == 3 => LinkedMapOp::Insert,
                "replace" if args.len() == 3 => LinkedMapOp::Replace,
                "get" if args.len() == 2 => LinkedMapOp::Get,
                "get_mut" if args.len() == 2 => LinkedMapOp::GetMut,
                "get_key_value" if args.len() == 2 => LinkedMapOp::GetKeyValue,
                "contains_key" if args.len() == 2 => LinkedMapOp::ContainsKey,
                "remove" if args.len() == 2 => LinkedMapOp::Remove,
                "remove_entry" if args.len() == 2 => LinkedMapOp::RemoveEntry,
                "front" if args.len() == 1 => LinkedMapOp::Front,
                "back" if args.len() == 1 => LinkedMapOp::Back,
                "pop_front" if args.len() == 1 => LinkedMapOp::PopFront,
                "pop_back" if args.len() == 1 => LinkedMapOp::PopBack,
                "to_back" if args.len() == 2 => LinkedMapOp::ToBack,
                "reserve" if args.len() == 2 => LinkedMapOp::Reserve,
                "shrink_to_fit" if args.len() == 1 => LinkedMapOp::ShrinkToFit,
                "iter" if args.len() == 1 => LinkedMapOp::Iter,
                "keys" if args.len() == 1 => LinkedMapOp::Keys,
                "values" if args.len() == 1 => LinkedMapOp::Values,
                "into_iter" if args.len() == 1 && path.contains("IntoIterator>::into_iter") => {
                    if into_iter_is_shared_ref()? {
                        LinkedMapOp::Iter
                    } else {
                        LinkedMapOp::IntoIter
                    }
                }
                "clone" if args.len() == 1 && path.contains("Clone>::clone") => LinkedMapOp::Clone,
                "drop" if args.len() == 1 && path.contains("Drop>::drop") => LinkedMapOp::Drop,
                _ => return None,
            };
            Some(SupportedMapItem {
                kind,
                map_ty,
                op: CollectionItemOp::LinkedMap(op),
            })
        }
        NativeCollectionKind::IndexMap => {
            if !owner_path.contains("IndexMap") {
                return None;
            }
            let op = match method {
                "new" if args.is_empty() => IndexMapOp::New,
                "default" if args.is_empty() && path.contains("Default>::default") => {
                    IndexMapOp::New
                }
                "with_capacity" if args.len() == 1 => IndexMapOp::WithCapacity,
                "len" if args.len() == 1 => IndexMapOp::Len,
                "is_empty" if args.len() == 1 => IndexMapOp::IsEmpty,
                "clear" if args.len() == 1 => IndexMapOp::Clear,
                "insert" if args.len() == 3 => IndexMapOp::Insert,
                "insert_full" if args.len() == 3 => IndexMapOp::InsertFull,
                "get" if args.len() == 2 => IndexMapOp::Get,
                "get_mut" if args.len() == 2 => IndexMapOp::GetMut,
                "get_key_value" if args.len() == 2 => IndexMapOp::GetKeyValue,
                "get_key_value_mut" if args.len() == 2 => IndexMapOp::GetKeyValueMut,
                "get_full" if args.len() == 2 => IndexMapOp::GetFull,
                "get_full_mut" if args.len() == 2 => IndexMapOp::GetFullMut,
                "get_index" if args.len() == 2 => IndexMapOp::GetIndex,
                "get_index_mut" if args.len() == 2 => IndexMapOp::GetIndexMut,
                "get_index_of" if args.len() == 2 => IndexMapOp::GetIndexOf,
                "contains_key" if args.len() == 2 => IndexMapOp::ContainsKey,
                "remove" | "swap_remove" if args.len() == 2 => IndexMapOp::SwapRemove,
                "remove_entry" | "swap_remove_entry" if args.len() == 2 => {
                    IndexMapOp::SwapRemoveEntry
                }
                "swap_remove_full" if args.len() == 2 => IndexMapOp::SwapRemoveFull,
                "swap_remove_index" if args.len() == 2 => IndexMapOp::SwapRemoveIndex,
                "shift_remove" if args.len() == 2 => IndexMapOp::ShiftRemove,
                "shift_remove_entry" if args.len() == 2 => IndexMapOp::ShiftRemoveEntry,
                "shift_remove_full" if args.len() == 2 => IndexMapOp::ShiftRemoveFull,
                "shift_remove_index" if args.len() == 2 => IndexMapOp::ShiftRemoveIndex,
                "pop" if args.len() == 1 => IndexMapOp::Pop,
                "first" if args.len() == 1 => IndexMapOp::First,
                "first_mut" if args.len() == 1 => IndexMapOp::FirstMut,
                "last" if args.len() == 1 => IndexMapOp::Last,
                "last_mut" if args.len() == 1 => IndexMapOp::LastMut,
                "reserve" | "reserve_exact" if args.len() == 2 => IndexMapOp::Reserve,
                "shrink_to_fit" if args.len() == 1 => IndexMapOp::ShrinkToFit,
                "shrink_to" if args.len() == 2 => IndexMapOp::ShrinkTo,
                "iter" if args.len() == 1 => IndexMapOp::Iter,
                "keys" if args.len() == 1 => IndexMapOp::Keys,
                "values" if args.len() == 1 => IndexMapOp::Values,
                "into_iter" if args.len() == 1 && path.contains("IntoIterator>::into_iter") => {
                    if into_iter_is_shared_ref()? {
                        IndexMapOp::Iter
                    } else {
                        IndexMapOp::IntoIter
                    }
                }
                "clone" if args.len() == 1 && path.contains("Clone>::clone") => IndexMapOp::Clone,
                "drop" if args.len() == 1 && path.contains("Drop>::drop") => IndexMapOp::Drop,
                _ => return None,
            };
            Some(SupportedMapItem {
                kind,
                map_ty,
                op: CollectionItemOp::IndexMap(op),
            })
        }
        NativeCollectionKind::IndexSet => {
            if !owner_path.contains("IndexSet") {
                return None;
            }
            let op = match method {
                "new" if args.is_empty() => IndexSetOp::New,
                "default" if args.is_empty() && path.contains("Default>::default") => {
                    IndexSetOp::New
                }
                "with_capacity" if args.len() == 1 => IndexSetOp::WithCapacity,
                "len" if args.len() == 1 => IndexSetOp::Len,
                "is_empty" if args.len() == 1 => IndexSetOp::IsEmpty,
                "clear" if args.len() == 1 => IndexSetOp::Clear,
                "insert" if args.len() == 2 => IndexSetOp::Insert,
                "insert_full" if args.len() == 2 => IndexSetOp::InsertFull,
                "contains" if args.len() == 2 => IndexSetOp::Contains,
                "get" if args.len() == 2 => IndexSetOp::Get,
                "get_full" if args.len() == 2 => IndexSetOp::GetFull,
                "get_index" if args.len() == 2 => IndexSetOp::GetIndex,
                "get_index_of" if args.len() == 2 => IndexSetOp::GetIndexOf,
                "remove" | "swap_remove" if args.len() == 2 => IndexSetOp::SwapRemove,
                "swap_remove_full" if args.len() == 2 => IndexSetOp::SwapRemoveFull,
                "swap_remove_index" if args.len() == 2 => IndexSetOp::SwapRemoveIndex,
                "shift_remove" if args.len() == 2 => IndexSetOp::ShiftRemove,
                "shift_remove_full" if args.len() == 2 => IndexSetOp::ShiftRemoveFull,
                "shift_remove_index" if args.len() == 2 => IndexSetOp::ShiftRemoveIndex,
                "take" | "swap_take" if args.len() == 2 => IndexSetOp::SwapTake,
                "shift_take" if args.len() == 2 => IndexSetOp::ShiftTake,
                "pop" if args.len() == 1 => IndexSetOp::Pop,
                "first" if args.len() == 1 => IndexSetOp::First,
                "last" if args.len() == 1 => IndexSetOp::Last,
                "reserve" | "reserve_exact" if args.len() == 2 => IndexSetOp::Reserve,
                "shrink_to_fit" if args.len() == 1 => IndexSetOp::ShrinkToFit,
                "shrink_to" if args.len() == 2 => IndexSetOp::ShrinkTo,
                "iter" if args.len() == 1 => IndexSetOp::Iter,
                "into_iter" if args.len() == 1 && path.contains("IntoIterator>::into_iter") => {
                    if into_iter_is_shared_ref()? {
                        IndexSetOp::Iter
                    } else {
                        IndexSetOp::IntoIter
                    }
                }
                "clone" if args.len() == 1 && path.contains("Clone>::clone") => IndexSetOp::Clone,
                "drop" if args.len() == 1 && path.contains("Drop>::drop") => IndexSetOp::Drop,
                _ => return None,
            };
            Some(SupportedMapItem {
                kind,
                map_ty,
                op: CollectionItemOp::IndexSet(op),
            })
        }
        NativeCollectionKind::StdHashMap
        | NativeCollectionKind::StdHashSet
        | NativeCollectionKind::HostHashMap => {
            let op = match method {
                "new" if args.is_empty() => MapOp::New,
                "default" if args.is_empty() && path.contains("Default>::default") => MapOp::New,
                "with_capacity" if args.len() == 1 => MapOp::WithCapacity,
                "len" if args.len() == 1 => MapOp::Len,
                "is_empty" if args.len() == 1 => MapOp::IsEmpty,
                "clear" if args.len() == 1 => MapOp::Clear,
                "contains_key" if args.len() == 2 => MapOp::ContainsKey,
                "contains" if args.len() == 2 => MapOp::ContainsKey,
                "get" if args.len() == 2 => MapOp::Get,
                "get_mut" if args.len() == 2 => MapOp::GetMut,
                "insert" if args.len() == 2 || args.len() == 3 => MapOp::Insert,
                "remove" if args.len() == 2 => MapOp::Remove,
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
                        && !matches!(op, MapOp::Get | MapOp::GetMut)
                        && match op {
                            MapOp::ContainsKey => method == "contains",
                            MapOp::Insert => args.len() == 2,
                            _ => true,
                        }
                }
                NativeCollectionKind::HostHashMap => {
                    owner_path.contains("HashMap")
                        && !matches!(
                            op,
                            MapOp::WithCapacity
                                | MapOp::Reserve
                                | MapOp::ShrinkToFit
                                | MapOp::ShrinkTo
                        )
                        && match op {
                            MapOp::ContainsKey => method == "contains_key",
                            MapOp::Insert => args.len() == 3,
                            _ => true,
                        }
                }
                _ => false,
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

fn classify_ordered_iter_item(
    item: &LinkItem,
    interns: &Interns,
    body: &rcgjs_object::jir::semantic::Body,
    ordered_iter_kinds: &BTreeMap<TypeId, (NativeCollectionKind, OrderedIterKind)>,
) -> Option<(TypeId, OrderedIterOp)> {
    let table = &interns.types;
    let sig = &body.signature;
    let (_, path) = semantic_ops::item_origin_info(item, interns);
    if path.is_empty() {
        return None;
    }
    let method = path.rsplit("::").next()?;
    let args = &sig.arguments;
    let (op, raw_ty) = match method {
        "next" if args.len() == 1 && path.contains("Iterator>::next") => {
            (OrderedIterOp::Next, args[0])
        }
        "next_back" if args.len() == 1 && path.contains("DoubleEndedIterator>::next_back") => {
            (OrderedIterOp::NextBack, args[0])
        }
        "size_hint" if args.len() == 1 && path.contains("Iterator>::size_hint") => {
            (OrderedIterOp::SizeHint, args[0])
        }
        "len"
            if args.len() == 1
                && (path.contains("ExactSizeIterator>::len") || !path.contains(" as ")) =>
        {
            (OrderedIterOp::Len, args[0])
        }
        "count" if args.len() == 1 && path.contains("Iterator>::count") => {
            (OrderedIterOp::Count, args[0])
        }
        "nth" if args.len() == 2 && path.contains("Iterator>::nth") => {
            (OrderedIterOp::Nth, args[0])
        }
        "nth_back" if args.len() == 2 && path.contains("DoubleEndedIterator>::nth_back") => {
            (OrderedIterOp::NthBack, args[0])
        }
        "clone" if args.len() == 1 && path.contains("Clone>::clone") => {
            (OrderedIterOp::Clone, args[0])
        }
        "default" if args.is_empty() && path.contains("Default>::default") => {
            (OrderedIterOp::Default, sig.result)
        }
        "drop" if args.len() == 1 && path.contains("Drop>::drop") => (OrderedIterOp::Drop, args[0]),
        _ => return None,
    };
    let peeled = table.peeled(raw_ty);
    let iter_ty = match table.get(peeled)?.kind {
        TypeKind::Reference { pointee, .. } => table.peeled(pointee),
        _ => peeled,
    };
    if !ordered_iter_kinds.contains_key(&iter_ty) {
        return None;
    }
    let TypeKind::Adt { def, .. } = &table.get(iter_ty)?.kind else {
        return None;
    };
    if def.crate_id != body.item.definition.crate_id {
        return None;
    }
    Some((iter_ty, op))
}

fn btree_map_iter_ty_of_semantic(
    table: &TypeTable,
    op: StandardOperation,
    sig: &rcgjs_object::jir::semantic::Signature,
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

fn collect_uncloned_iter_maps(
    table: &TypeTable,
    ty: TypeId,
    walk: TypeWalk,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
    out: &mut BTreeSet<TypeId>,
) {
    if active_iter_types.is_empty() {
        return;
    }
    table.visit_types(ty, walk, &mut |current| {
        let peeled = table.peeled(current);
        if let Some(&map_ty) = active_iter_types.get(&peeled) {
            // `RepresentationCandidate::MapIter` iterators (`hashlink`/`indexmap`) are guarded in
            // `value::clone_expr_with` under `nested_clone.map` (`v.a !== undefined ? {a,i,e} : ...`).
            let guarded = table
                .get(peeled)
                .is_some_and(|d| d.meta.candidate == RepresentationCandidate::MapIter);
            if !guarded {
                out.insert(map_ty);
            }
        }
    });
}

/// Proves that `tree` (evaluated at `ty`) carries zero runtime values of any native collection or
/// active iterator (e.g. `static BAD_VALUE: Yaml = Yaml::BadValue;`, `&BAD_VALUE`,
/// `Option::<LinkedHashMap>::None`, empty `&[Yaml]`). Fails closed (`false`) on anything else.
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
                form: NominalForm::Enum,
                variants,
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
                    form: NominalForm::Struct,
                    variants,
                    ..
                }) => {
                    let Some(vdesc) = variants.first() else {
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
            target: GlobalReference::Function { .. },
            offset: 0,
        } => true,
        ConstTree::Global {
            target: GlobalReference::Static { link_name, .. },
            offset: 0,
        } => {
            let Some(static_str) = interns.str(*link_name) else {
                return false;
            };
            let Some(static_item) = table.get(static_str) else {
                return false;
            };
            let (Some(static_body), Some(static_interns)) =
                (&static_item.jir.body, static_item.jir.interns())
            else {
                return false;
            };
            let BodyKind::Static {
                init,
                mutable: false,
            } = &static_body.kind
            else {
                return false;
            };
            const_tree_is_map_free(
                init,
                &static_interns.types,
                static_interns,
                static_body.signature.result,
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
        ConstTree::Global {
            target:
                GlobalReference::Function { link_name, .. } | GlobalReference::Static { link_name, .. },
            ..
        }
        | ConstTree::StaticField {
            target:
                GlobalReference::Function { link_name, .. } | GlobalReference::Static { link_name, .. },
            ..
        } => {
            if let Some(s) = interns.str(*link_name) {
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
        | ConstTree::Slice(fields) => {
            for f in fields {
                collect_const_tree_links(f, interns, out);
            }
        }
        _ => {}
    }
}

fn collect_contained_iter_maps(
    table: &TypeTable,
    ty: TypeId,
    walk: TypeWalk,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
    out: &mut BTreeSet<TypeId>,
) {
    if active_iter_types.is_empty() {
        return;
    }
    table.visit_types(ty, walk, &mut |current| {
        let peeled = table.peeled(current);
        if let Some(&map_ty) = active_iter_types.get(&peeled) {
            out.insert(map_ty);
        }
    });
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
#[allow(
    clippy::too_many_arguments,
    reason = "BFS reachability checks candidate map items, drop glues, and ordered helper links"
)]
fn user_reachable_excluding_maps(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    collection_drop_glues: &BTreeMap<TypeId, JsName>,
    ordered_helpers: &BTreeMap<TypeId, OrderedMapHelpers>,
) -> BTreeSet<JsName> {
    let extra_roots = &cx.opts.roots;
    let heap = cx.heap;
    let drop_glue = cx.drop_glue;
    let mut queue: VecDeque<JsName> = live
        .iter()
        .filter(|name| {
            table.get(*name).is_some_and(|item| {
                item.linkage.root || extra_roots.iter().any(|root| root == name.as_str())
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
                        .is_some_and(|info| active_maps.contains(&info.map_ty))
                })
                .cloned(),
        );
        if queue.is_empty() {
            queue.extend(live.iter().cloned());
        }
    }

    let mut seen: BTreeSet<JsName> = queue.iter().cloned().collect();
    let enqueue_if_live =
        |target: &JsName, queue: &mut VecDeque<JsName>, seen: &mut BTreeSet<JsName>| {
            if live.contains(target) && seen.insert(target.clone()) {
                queue.push_back(target.clone());
            }
        };
    while let Some(name) = queue.pop_front() {
        // Replaced collection bodies do not execute their Rust internals, but still invoke any
        // resolved custom element `DropGlue`, `<K as PartialEq>::eq`, or `Clone::clone` helpers.
        if let Some(info) = supported_map_items.get(&name) {
            if active_maps.contains(&info.map_ty) {
                if let Some(glue) = collection_drop_glues.get(&info.map_ty) {
                    enqueue_if_live(glue, &mut queue, &mut seen);
                }
                if let Some(helpers) = ordered_helpers.get(&info.map_ty) {
                    if info.op.may_call_ordered_key_eq() {
                        if let Some(eq) = &helpers.key_eq {
                            enqueue_if_live(eq, &mut queue, &mut seen);
                        }
                    }
                    if info.op.is_ordered_clone() {
                        if let Some(kc) = &helpers.key_clone {
                            enqueue_if_live(kc, &mut queue, &mut seen);
                        }
                        if let Some(vc) = &helpers.val_clone {
                            enqueue_if_live(vc, &mut queue, &mut seen);
                        }
                    }
                    if info.op.is_ordered_drop_or_overwrite() {
                        if let Some(kd) = &helpers.key_drop {
                            enqueue_if_live(kd, &mut queue, &mut seen);
                        }
                        if let Some(vd) = &helpers.val_drop {
                            enqueue_if_live(vd, &mut queue, &mut seen);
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
        if let (Some(body), Some(interns)) = (&item.jir.body, item.jir.interns()) {
            if let BodyKind::Vtable { entries, .. } = &body.kind {
                for entry in entries {
                    let link = match entry {
                        VtableEntry::Drop(Some(r)) | VtableEntry::Method(r) => {
                            interns.str(r.link_name)
                        }
                        VtableEntry::TraitVPtr(s) => interns.str(*s),
                        VtableEntry::Drop(None)
                        | VtableEntry::Size(_)
                        | VtableEntry::Align(_)
                        | VtableEntry::Vacant => None,
                    };
                    if let Some(target_str) = link {
                        if let Some(target) = live.get(target_str) {
                            if seen.insert(target.clone()) {
                                queue.push_back(target.clone());
                            }
                        }
                    }
                }
            }
        }
        // Collect dead `typed_swap_nonoverlapping` intrinsic fallbacks (`core::ptr::swap_nonoverlapping`)
        // that `lower/js/intrinsics.rs` unconditionally lowers inline via `self.typed_swap()?` and
        // never calls, unless `func` also references the same symbol directly.
        let mut dead_inline_intrinsic_fallbacks: BTreeSet<&str> = BTreeSet::new();
        if let (Some(Ok(func)), Some(interns)) = (funcs.get(&name), item.jir.interns()) {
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
                            callee: Callee::Direct { link_name, .. },
                            ..
                        }
                        | OpKind::Drop {
                            glue: DropGlue::Direct { link_name, .. },
                            ..
                        } => {
                            if let Some(s) = interns.str(*link_name) {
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
            for block in &func.blocks {
                for op in block.all_ops() {
                    let direct_name = match &op.kind {
                        OpKind::Call {
                            callee: Callee::Direct { link_name, .. },
                            ..
                        }
                        | OpKind::Drop {
                            glue: DropGlue::Direct { link_name, .. },
                            ..
                        } => interns.str(*link_name),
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

#[allow(
    clippy::too_many_arguments,
    reason = "vtable audit checks reachable items, funcs, heap hooks, and active maps"
)]
fn item_is_audited_callable(
    target_str: &str,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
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

#[allow(
    clippy::too_many_arguments,
    reason = "recursive vtable verification walks supertrait vtables within reachable items"
)]
fn vtable_is_audited(
    vtable_name: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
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
    let (Some(body), Some(interns)) = (&item.jir.body, item.jir.interns()) else {
        return false;
    };
    let BodyKind::Vtable {
        concrete, entries, ..
    } = &body.kind
    else {
        return false;
    };
    let types = &interns.types;
    let peeled = types.peeled(*concrete);
    if active_iter_types.contains_key(&peeled) {
        return false;
    }
    for entry in entries {
        match entry {
            VtableEntry::Size(_)
            | VtableEntry::Align(_)
            | VtableEntry::Vacant
            | VtableEntry::Drop(None) => {}
            VtableEntry::Drop(Some(r)) | VtableEntry::Method(r) => {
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
            VtableEntry::TraitVPtr(super_s) => {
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

fn audit_reachable_items(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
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

    // Pass 0: audit every reachable vtable. A vtable passes only when its concrete type is
    // indirect (not an active iterator) and every method, drop glue, and supertrait vtable in its
    // entries is reachable and either an active native map op or an `Ok(Func)` audited below.
    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(body), Some(interns)) = (&item.jir.body, item.jir.interns()) else {
            continue;
        };
        if let BodyKind::Vtable {
            concrete,
            trait_ref,
            ..
        } = body.kind
        {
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
                audited_vtables.insert((concrete, trait_ref));
                audited_vtables.insert((interns.types.peeled(concrete), trait_ref));
            }
        }
    }

    let core_crate_id = table.values().find_map(|item| {
        let body = item.jir.body.as_ref()?;
        let interns = item.jir.interns()?;
        let (crate_name, _) = semantic_ops::item_origin_info(item, interns);
        (crate_name == "core").then_some(body.item.definition.crate_id)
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
        if item.linkage.exported || item.linkage.root {
            if let Some(body) = &item.jir.body {
                for &ty in body
                    .signature
                    .arguments
                    .iter()
                    .chain(std::iter::once(&body.signature.result))
                {
                    memo.collect_collections(types, ty, &mut audit.disqualified_maps);
                    collect_contained_iter_maps(
                        types,
                        ty,
                        TypeWalk::WithAdtArgs,
                        active_iter_types,
                        &mut audit.disqualified_maps,
                    );
                }
            }
        }

        // `Box::into_raw` / `Box::from_raw` / `Box::leak` disqualifies that `Box<T>`.
        if is_box_raw_provenance_item(item, interns) {
            if let Some(body) = &item.jir.body {
                for &ty in body
                    .signature
                    .arguments
                    .iter()
                    .chain(std::iter::once(&body.signature.result))
                {
                    memo.collect_boxes(types, ty, &mut audit.disqualified_boxes);
                }
            }
        }

        // Active collection / iterator / `DropGlue` bodies and intercepted `NativeVec` drop bodies
        // will be replaced wholesale.
        if let Some(info) = supported_map_items.get(name) {
            if active_maps.contains(&info.map_ty) {
                if info.op == CollectionItemOp::Basic(MapOp::GetMut) {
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
        // runtime map/iter values (e.g. `static BAD_VALUE: Yaml = Yaml::BadValue`).
        let func = match funcs.get(name) {
            Some(Ok(func)) => func,
            _ => {
                if let Some(body) = &item.jir.body {
                    if let BodyKind::Static {
                        init,
                        mutable: false,
                    } = &body.kind
                    {
                        if const_tree_is_map_free(
                            init,
                            types,
                            interns,
                            body.signature.result,
                            table,
                            active_iter_types,
                            0,
                        ) {
                            continue;
                        }
                    }
                    let before = if repr_debug() {
                        audit.disqualified_maps.clone()
                    } else {
                        BTreeSet::new()
                    };
                    for &ty in body
                        .signature
                        .arguments
                        .iter()
                        .chain(std::iter::once(&body.signature.result))
                        .chain(body.function_locals().iter().map(|l| &l.ty))
                    {
                        memo.collect_collections(types, ty, &mut audit.disqualified_maps);
                        collect_contained_iter_maps(
                            types,
                            ty,
                            TypeWalk::WithAdtArgs,
                            active_iter_types,
                            &mut audit.disqualified_maps,
                        );
                    }
                    if let BodyKind::Vtable { concrete, .. } = body.kind {
                        memo.collect_collections(types, concrete, &mut audit.disqualified_maps);
                        collect_contained_iter_maps(
                            types,
                            concrete,
                            TypeWalk::WithAdtArgs,
                            active_iter_types,
                            &mut audit.disqualified_maps,
                        );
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
            supported_map_items,
            active_maps,
            &audited_vtables,
            &is_audited_fn,
            &mut memo,
            active_iter_types,
            &mut audit,
        );
    }

    audit
}

fn rcgjs_map_marker<'a>(op: &Op, interns: &'a Interns) -> Option<&'a str> {
    let OpKind::Call { callee, host, .. } = &op.kind else {
        return None;
    };
    match host {
        Some(HostPayload::Map { marker }) => interns.str(*marker),
        None => match callee {
            Callee::Direct { link_name, .. } => interns.str(*link_name)?.strip_prefix("rcgjs.map."),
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
}

/// True when `raw_val` (the `RawMap` extracted from a `HostHashMap`) ONLY flows into
/// `rcgjs.map.len` or `rcgjs.map.has` (which are representation-identical on unboxed JS `Map`).
fn raw_map_field_only_feeds_len_or_has(
    func: &Func,
    interns: &Interns,
    uses: &FuncUses<'_>,
    root_val: ValueId,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack = vec![root_val];
    visited.insert(root_val);
    while let Some(v) = stack.pop() {
        for &b_id in uses.term_uses.get(v.0 as usize).into_iter().flatten() {
            let term = &func.blocks[b_id].term;
            match term {
                RTerm::Goto(_, _) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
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
        for &op in uses.op_uses.get(v.0 as usize).into_iter().flatten() {
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Drop {
                    root: Root::Value(r),
                    glue: DropGlue::None,
                    ..
                } if *r == v => {}
                OpKind::Call { args, .. } => {
                    if !matches!(rcgjs_map_marker(op, interns), Some("len" | "has"))
                        || args.first() != Some(&v)
                        || args.iter().skip(1).any(|&a| a == v)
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
                RTerm::Goto(_, _) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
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
        form: NominalForm::Enum,
        variants,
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

#[allow(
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
                let (Some(fmt_body), Some(fmt_interns)) =
                    (&fmt_item.jir.body, fmt_item.jir.interns())
                else {
                    return false;
                };
                let sig = &fmt_body.signature;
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
                    rcgjs_object::jir::semantic::CastKind::PointerCoercion
                    | rcgjs_object::jir::semantic::CastKind::Transmute
                    | rcgjs_object::jir::semantic::CastKind::Subtype,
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
/// concrete formatter `FnDef` (e.g. `format!("{yaml:?}")`), never escaping or being dereferenced.
#[allow(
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
    let mut visited = BTreeSet::new();
    let mut stack = vec![root_val];
    let mut saw_placeholder = false;
    visited.insert(root_val);

    while let Some(v) = stack.pop() {
        for &b_id in uses.term_uses.get(v.0 as usize).into_iter().flatten() {
            let term = &func.blocks[b_id].term;
            match term {
                RTerm::Goto(_, _) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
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
        for &op in uses.op_uses.get(v.0 as usize).into_iter().flatten() {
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
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Cast {
                    kind:
                        rcgjs_object::jir::semantic::CastKind::PtrToPtr
                        | rcgjs_object::jir::semantic::CastKind::PointerCoercion
                        | rcgjs_object::jir::semantic::CastKind::Subtype
                        | rcgjs_object::jir::semantic::CastKind::Transmute,
                    v: src,
                    ..
                } if *src == v => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if !val_ty(res).is_some_and(|t| is_raw_ptr_or_non_null(types, t)) {
                        return false;
                    }
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Field { base, .. }
                    if *base == v
                        && val_ty(*base).is_some_and(|t| is_raw_ptr_or_non_null(types, t)) =>
                {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Aggregate { ty, .. } if is_raw_ptr_or_non_null(types, *ty) => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    fields,
                    ..
                } if is_fmt_argument_type(types, interns, *ty, core_crate_id)
                    && fields.len() == 3
                    && fields[0] == v
                    && fields[1] != v
                    && fields[2] != v =>
                {
                    if !formatter_is_audited_fn(
                        table,
                        func,
                        types,
                        interns,
                        core_crate_id,
                        expected_pointee,
                        def_map,
                        fields[1],
                        is_audited_fn,
                    ) {
                        return false;
                    }
                    saw_placeholder = true;
                }
                _ => return false,
            }
        }
    }
    saw_placeholder
}

/// True when `root_val` (a raw pointer to a non-map/non-iter container `T`, e.g. `*mut Yaml`)
/// ONLY flows into `typed_swap_nonoverlapping::<T>` (from `core::mem::swap` / `core::mem::replace`),
/// where `nested_clone.map` preserves any nested native collections safely.
fn raw_ptr_only_feeds_safe_typed_swap(
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    uses: &FuncUses<'_>,
    root_val: ValueId,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
) -> bool {
    let val_ty = |v: ValueId| func.values.get(v).map(|d| d.ty);
    let mut visited = BTreeSet::new();
    let mut stack = vec![root_val];
    let mut saw_swap = false;
    visited.insert(root_val);

    while let Some(v) = stack.pop() {
        for &b_id in uses.term_uses.get(v.0 as usize).into_iter().flatten() {
            let term = &func.blocks[b_id].term;
            match term {
                RTerm::Goto(_, _) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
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
        for &op in uses.op_uses.get(v.0 as usize).into_iter().flatten() {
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
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Cast {
                    kind:
                        rcgjs_object::jir::semantic::CastKind::PtrToPtr
                        | rcgjs_object::jir::semantic::CastKind::PointerCoercion
                        | rcgjs_object::jir::semantic::CastKind::Subtype,
                    v: src,
                    ..
                } if *src == v => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if !val_ty(*src).zip(val_ty(res)).is_some_and(|(s, d)| {
                        is_harmless_container_ptr_cast(types, s, d, active_iter_types)
                    }) {
                        return false;
                    }
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Intrinsic {
                    name, types: targs, ..
                } if interns.str(*name) == Some("typed_swap_nonoverlapping")
                    && targs
                        .first()
                        .is_some_and(|&t| !is_direct_map_or_iter(types, t, active_iter_types)) =>
                {
                    saw_swap = true;
                }
                _ => return false,
            }
        }
    }
    saw_swap
}

#[allow(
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
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    audited_vtables: &BTreeSet<(TypeId, Option<DefinitionId>)>,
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
            collect_contained_iter_maps(
                types,
                cell_def.ty,
                TypeWalk::ByValue,
                active_iter_types,
                &mut audit.disqualified_maps,
            );
        }
        log_disqualify("cell", item_name, &before, audit, active_maps);
    }

    let mut lazy_uses: Option<FuncUses<'_>> = None;
    let disqualify_all_maps = |ty: TypeId, memo: &mut AuditTypeMemo, audit: &mut TypeAudit| {
        memo.collect_collections(types, ty, &mut audit.disqualified_maps);
        collect_contained_iter_maps(
            types,
            ty,
            TypeWalk::WithAdtArgs,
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
                    // A fieldless enum variant (e.g. `Option::<BTreeMap<K, V>>::None`,
                    // `Yaml::BadValue`), zero-field aggregate, or immutable static carrying no
                    // runtime collection or iterator values (`&BAD_VALUE`) is map-free.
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
                    // `value::clone_expr_with` guards all native collection carriers and
                    // `RepresentationCandidate::MapIter` via `nested_clone.map`, but NOT unguarded
                    // `BTreeMap` iterator structs (`{ a, i, e }`): cloning one by baseline fields
                    // would read `.range` / `.length`.
                    if let Some(ty) = val_ty(*src) {
                        if matches!(op.kind, OpKind::Copy(_)) {
                            collect_uncloned_iter_maps(
                                types,
                                ty,
                                TypeWalk::ByValue,
                                active_iter_types,
                                &mut audit.disqualified_maps,
                            );
                        }
                    }
                    if let Some(ty) = res_ty {
                        collect_uncloned_iter_maps(
                            types,
                            ty,
                            TypeWalk::ByValue,
                            active_iter_types,
                            &mut audit.disqualified_maps,
                        );
                    }
                }
                OpKind::Repeat { v, .. } => {
                    if let Some(ty) = val_ty(*v) {
                        collect_uncloned_iter_maps(
                            types,
                            ty,
                            TypeWalk::ByValue,
                            active_iter_types,
                            &mut audit.disqualified_maps,
                        );
                    }
                    if let Some(ty) = res_ty {
                        collect_uncloned_iter_maps(
                            types,
                            ty,
                            TypeWalk::ByValue,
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
                                    let Some(OpKind::Call { callee, host, .. }) =
                                        def_map.get(f.0 as usize).copied().flatten()
                                    else {
                                        return false;
                                    };
                                    match host {
                                        Some(HostPayload::Map { marker }) => {
                                            interns.str(*marker) == Some("new")
                                        }
                                        None => matches!(
                                            callee,
                                            Callee::Direct { link_name, .. }
                                                if interns.str(*link_name) == Some("rcgjs.map.new")
                                        ),
                                        _ => false,
                                    }
                                });
                            if !safe_inlined_host_new {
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
                        let is_transparent_unwrap = res_ty
                            .is_some_and(|r| is_transparent_unwrap_step(types, unpeeled_base, r));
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
                                if !safe_host_raw_read {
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
                            || contains_iter_map(types, v_ty, active_iter_types);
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
                            collect_contained_iter_maps(
                                types,
                                v_ty,
                                TypeWalk::ByValue,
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
                        rcgjs_object::jir::semantic::CastKind::PtrToPtr
                            | rcgjs_object::jir::semantic::CastKind::PointerCoercion
                            | rcgjs_object::jir::semantic::CastKind::Subtype
                            | rcgjs_object::jir::semantic::CastKind::Transmute
                    ) && val_ty(*v).zip(res_ty).is_some_and(
                        |(s, d)| is_harmless_container_ptr_cast(types, s, d, active_iter_types),
                    );
                    let is_dyn_coercion =
                        matches!(kind, rcgjs_object::jir::semantic::CastKind::PointerCoercion)
                            && val_ty(*v).zip(res_ty).is_some_and(|(s, d)| {
                                is_audited_dyn_coercion(types, s, d, audited_vtables)
                            });
                    let is_fmt_placeholder_cast = matches!(
                        kind,
                        rcgjs_object::jir::semantic::CastKind::PtrToPtr
                            | rcgjs_object::jir::semantic::CastKind::PointerCoercion
                            | rcgjs_object::jir::semantic::CastKind::Subtype
                            | rcgjs_object::jir::semantic::CastKind::Transmute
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
                    let skip_map_disqualify =
                        is_same_elem_ptr_cast || is_dyn_coercion || is_fmt_placeholder_cast;
                    if let Some(s_ty) = val_ty(*v) {
                        if !skip_map_disqualify {
                            disqualify_all_maps(s_ty, memo, audit);
                        }
                        if !box_internal
                            && !matches!(
                                kind,
                                rcgjs_object::jir::semantic::CastKind::PointerCoercion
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
                OpKind::Host { args, .. } => {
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
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    host,
                    ..
                } => {
                    if host.is_some() {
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
                        continue;
                    }
                    match callee {
                        Callee::Direct { link_name, .. } => {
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
                                if op_kind == CollectionItemOp::Basic(MapOp::GetMut) {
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
                        Callee::Nop => {}
                        Callee::Indirect { .. }
                        | Callee::Virtual { .. }
                        | Callee::Intrinsic { .. }
                        | Callee::Runtime { .. }
                        | Callee::Foreign { .. } => {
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

/// True if `from` -> `to` is a non-type-punning pointer/ref cast between `T` and `T` or between
/// `[T]`/`[T; N]` and `T`, where `T` is NOT directly a native collection or active iterator.
fn is_harmless_container_ptr_cast(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
) -> bool {
    let pointee = |ty: TypeId| -> Option<TypeId> {
        let p = types.peeled(ty);
        match types.get(p).map(|d| &d.kind)? {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                Some(types.peeled(*pointee))
            }
            _ => None,
        }
    };
    let (Some(a), Some(b)) = (pointee(from), pointee(to)) else {
        return false;
    };
    let unwrap_seq = |ty: TypeId| -> TypeId {
        match types.get(ty).map(|d| &d.kind) {
            Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => types.peeled(*e),
            _ => ty,
        }
    };
    let ea = unwrap_seq(a);
    let eb = unwrap_seq(b);
    ea == eb && !is_direct_map_or_iter(types, ea, active_iter_types)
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
    block: &rcgjs_object::jir::repr::RBlock,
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
                        if desc.meta.candidate == RepresentationCandidate::Box =>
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
                    form: NominalForm::Struct,
                    ..
                } => true,
                TypeKind::Adt {
                    form: NominalForm::Enum,
                    ..
                } => !matches!(
                    desc.js.enum_repr,
                    Some(
                        rcgjs_object::jir::types::EnumRepr::NullNiche { .. }
                            | rcgjs_object::jir::types::EnumRepr::SentinelNiche { .. }
                            | rcgjs_object::jir::types::EnumRepr::Number { .. }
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

fn contains_iter_map(
    table: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, TypeId>,
) -> bool {
    if active_iter_types.is_empty() {
        return false;
    }
    let mut found = BTreeSet::new();
    collect_contained_iter_maps(table, ty, TypeWalk::ByValue, active_iter_types, &mut found);
    !found.is_empty()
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
            if is_transparent_unwrap_step(types, ty, *field_ty) {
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
                    if desc.meta.candidate == RepresentationCandidate::Box =>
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
        let (Some(body), Some(interns)) = (&item.jir.body, item.jir.interns()) else {
            continue;
        };
        let BodySemantic::DropGlue(dropped) = body.semantic else {
            continue;
        };
        let Some(desc) = interns.types.get(dropped) else {
            continue;
        };
        if desc.meta.candidate != RepresentationCandidate::Box {
            continue;
        }
        outcome.block.candidates += 1;
        let subject = format!("{}/box-drop", name.as_str());
        let alternatives = vec!["baseline".to_owned(), "native-box".to_owned()];
        let items = BTreeSet::from([name.clone()]);

        if !default_allocator {
            outcome.block.decisions.push(ReprDecision {
                subject,
                family: "box".to_owned(),
                chosen: "baseline".to_owned(),
                alternatives,
                decline: Some("legality.custom-allocator non-default global allocator".to_owned()),
                items,
            });
            continue;
        }
        if audit
            .disqualified_boxes
            .contains(&interns.types.peeled(dropped))
        {
            outcome.block.decisions.push(ReprDecision {
                subject,
                family: "box".to_owned(),
                chosen: "baseline".to_owned(),
                alternatives,
                decline: Some(
                    "legality.raw-provenance Box observed via raw pointer or host boundary"
                        .to_owned(),
                ),
                items,
            });
            continue;
        }

        let probe_cx = LowerCx {
            semantic: body.semantic,
            sig: &body.signature,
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
                outcome.block.decisions.push(ReprDecision {
                    subject,
                    family: "box".to_owned(),
                    chosen: "baseline".to_owned(),
                    alternatives,
                    decline: Some(decline_label(decline)),
                    items,
                });
                continue;
            }
        };
        let element_glue: Option<JsName> = match pointee_drop {
            Some(ty) => match cx.drop_glue.get(&ty) {
                Some(glue) => Some(JsName::new(glue.clone())),
                None => {
                    outcome.block.decisions.push(ReprDecision {
                        subject,
                        family: "box".to_owned(),
                        chosen: "baseline".to_owned(),
                        alternatives,
                        decline: Some(decline_label(SemanticDecline::ElementDropRequired)),
                        items,
                    });
                    continue;
                }
            },
            None => None,
        };

        let lcx = LowerCx {
            semantic: body.semantic,
            sig: &body.signature,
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
                outcome.block.decisions.push(ReprDecision {
                    subject,
                    family: "box".to_owned(),
                    chosen: "baseline".to_owned(),
                    alternatives,
                    decline: Some(decline_label(decline)),
                    items,
                });
                continue;
            }
        };

        outcome.block.legal += 1;
        outcome.block.planned += 1;
        outcome.block.cost_positive += 1;
        outcome.block.committed += 1;
        outcome.block.decisions.push(ReprDecision {
            subject,
            family: "box".to_owned(),
            chosen: "native-box".to_owned(),
            alternatives,
            decline: None,
            items,
        });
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

fn map_has_owned_string_key(
    table: &BTreeMap<JsName, LinkItem>,
    map_ty: TypeId,
    items_for_map: &[JsName],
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
                            k.meta.candidate == RepresentationCandidate::String
                                && k.meta.allocator == AllocatorIdentity::Global
                                && !k.layout.has_own_drop
                        });
                }
            }
        }
    }
    false
}

#[allow(
    clippy::too_many_arguments,
    reason = "collection validation reads linker tables, iterator drop glues, audit flags, helpers, and repr context"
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
    ord_helpers: Option<&OrderedMapHelpers>,
    cx: &ReprCx<'_>,
) -> Result<Vec<(JsName, NativeBody)>, String> {
    let bstr = crate::lower::bstr::enabled_for(cx.opts);
    let needs_key = kind == NativeCollectionKind::BTreeMap
        && items_for_map.iter().any(|name| {
            into_iter_drop_glues.contains(name)
                || supported_map_items.get(name).is_some_and(|info| {
                    matches!(info.op, CollectionItemOp::BTreeOrdered(op) if op_needs_preserved_key(op))
                })
        });
    let preserve_key = needs_key && map_has_owned_string_key(table, map_ty, items_for_map);
    let map_cfg = MapLowerConfig { bstr, preserve_key };

    let has_value_ref_iter = kind == NativeCollectionKind::BTreeMap
        && items_for_map.iter().any(|name| {
            supported_map_items.get(name).is_some_and(|info| {
                matches!(info.op, CollectionItemOp::BTreeOrdered(op) if op_yields_value_ref(op))
            })
        });
    let has_get_mut = audit.maps_with_get_mut.contains(&map_ty)
        || items_for_map.iter().any(|name| {
            supported_map_items
                .get(name)
                .is_some_and(|info| info.op == CollectionItemOp::Basic(MapOp::GetMut))
        });
    let get_identity = audit.maps_with_get_identity.contains(&map_ty);
    let sample_interns = items_for_map
        .iter()
        .filter_map(|name| table.get(name)?.jir.interns())
        .find(|interns| interns.types.get(map_ty).is_some());
    let unboxed_values = !preserve_key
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
    let opts = MapRewriteOpts { unboxed_values };

    let mut rewrites: Vec<(JsName, NativeBody)> = Vec::with_capacity(items_for_map.len());
    for name in items_for_map {
        let Some(item) = table.get(name) else {
            return Err("legality.missing-item missing collection item".to_owned());
        };
        let (Some(body), Some(interns)) = (&item.jir.body, item.jir.interns()) else {
            return Err("legality.missing-jir missing JIR body".to_owned());
        };
        let Some(info) = supported_map_items.get(name) else {
            return Err("legality.missing-item unclassified collection item".to_owned());
        };
        if let Some(desc) = interns.types.get(map_ty) {
            if desc.meta.abi != NominalAbi::Rust
                || (matches!(
                    kind,
                    NativeCollectionKind::BTreeMap
                        | NativeCollectionKind::LinkedHashMap
                        | NativeCollectionKind::IndexMap
                        | NativeCollectionKind::IndexSet
                ) && desc.meta.allocator != AllocatorIdentity::Global)
                || desc.meta.boundary != PinnedBoundary::None
                || !desc.layout.sized
                || desc.layout.zst
            {
                return Err(decline_label(SemanticDecline::WrongNativeType(
                    semantic_ops::SignatureSlot::Argument(0),
                )));
            }
        }
        let semantic = if into_iter_drop_glues.contains(name) {
            BodySemantic::Standard(StandardOperation::BTreeMapIntoIterDrop)
        } else {
            body.semantic
        };
        let lcx = LowerCx {
            semantic,
            sig: &body.signature,
            table: &interns.types,
            interns,
            element_glue,
            native_string_enabled: cx.heap.native_string_enabled,
            native_vec_enabled: cx.heap.native_vec_enabled,
            fat_str: cx.heap.fat_str,
        };
        let native_body = match info.op {
            CollectionItemOp::Basic(_) | CollectionItemOp::BTreeOrdered(_)
                if kind == NativeCollectionKind::BTreeMap =>
            {
                match semantic_ops::rewrite_map_with_opts(&lcx, map_cfg, opts.unboxed_values) {
                    Ok(rewrite) => NativeBody {
                        parameters: rewrite.parameters,
                        statements: rewrite.statements,
                    },
                    Err(decline) => return Err(decline_label(decline)),
                }
            }
            CollectionItemOp::Basic(map_op) => {
                match map::rewrite_collection(&lcx, kind, map_op, opts) {
                    Ok(rewrite) => NativeBody {
                        parameters: rewrite.parameters,
                        statements: rewrite.statements,
                    },
                    Err(decline) => return Err(decline_label(decline)),
                }
            }
            CollectionItemOp::LinkedMap(op) => {
                let helpers = ord_helpers.ok_or_else(|| {
                    "legality.missing-helpers missing LinkedHashMap helpers".to_owned()
                })?;
                match ordered_hash_map::rewrite_linked_map(&lcx, op, helpers) {
                    Ok(rewrite) => NativeBody {
                        parameters: rewrite.parameters,
                        statements: rewrite.statements,
                    },
                    Err(decline) => return Err(decline_label(decline)),
                }
            }
            CollectionItemOp::IndexMap(op) => {
                let helpers = ord_helpers.ok_or_else(|| {
                    "legality.missing-helpers missing IndexMap helpers".to_owned()
                })?;
                match ordered_hash_map::rewrite_index_map(&lcx, op, helpers) {
                    Ok(rewrite) => NativeBody {
                        parameters: rewrite.parameters,
                        statements: rewrite.statements,
                    },
                    Err(decline) => return Err(decline_label(decline)),
                }
            }
            CollectionItemOp::IndexSet(op) => {
                let helpers = ord_helpers.ok_or_else(|| {
                    "legality.missing-helpers missing IndexSet helpers".to_owned()
                })?;
                match ordered_hash_map::rewrite_index_set(&lcx, op, helpers) {
                    Ok(rewrite) => NativeBody {
                        parameters: rewrite.parameters,
                        statements: rewrite.statements,
                    },
                    Err(decline) => return Err(decline_label(decline)),
                }
            }
            CollectionItemOp::OrderedIter(iter_kind, iter_op) => {
                let helpers = ord_helpers.ok_or_else(|| {
                    "legality.missing-helpers missing ordered iterator helpers".to_owned()
                })?;
                match ordered_hash_map::rewrite_ordered_iter(
                    &lcx, iter_kind, iter_op, map_ty, helpers,
                ) {
                    Ok(rewrite) => NativeBody {
                        parameters: rewrite.parameters,
                        statements: rewrite.statements,
                    },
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
    Ok(rewrites)
}

#[allow(
    clippy::too_many_arguments,
    reason = "commits validated native bodies, symbol consts, and decision accounting"
)]
fn commit_collections(
    all_seen_maps: &BTreeMap<TypeId, NativeCollectionKind>,
    iter_to_map: &BTreeMap<TypeId, TypeId>,
    final_map_items: &BTreeMap<TypeId, Vec<JsName>>,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    decline_reasons: &BTreeMap<TypeId, String>,
    ordered_helpers: &BTreeMap<TypeId, OrderedMapHelpers>,
    mut validated_rewrites: BTreeMap<TypeId, Vec<(JsName, NativeBody)>>,
    outcome: &mut ReprOutcome,
) {
    for (&map_ty, &kind) in all_seen_maps {
        outcome.block.candidates += 1;
        let (prefix, native_label) = match kind {
            NativeCollectionKind::BTreeMap => ("btreemap", "native-map"),
            NativeCollectionKind::StdHashMap => ("hashmap", "native-map"),
            NativeCollectionKind::StdHashSet => ("hashset", "native-set"),
            NativeCollectionKind::HostHashMap => ("hostmap", "native-map"),
            NativeCollectionKind::LinkedHashMap => ("linkedhashmap", "native-map"),
            NativeCollectionKind::IndexMap => ("indexmap", "native-map"),
            NativeCollectionKind::IndexSet => ("indexset", "native-set"),
        };
        let subject = format!("{prefix}:{:032x}", map_ty.0);
        let alternatives = vec!["baseline".to_owned(), native_label.to_owned()];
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

        if active_maps.contains(&map_ty) {
            if let Some(rewrites) = validated_rewrites.remove(&map_ty) {
                outcome.block.legal += 1;
                outcome.block.planned += 1;
                outcome.block.cost_positive += 1;
                outcome.block.committed += 1;
                if matches!(
                    kind,
                    NativeCollectionKind::BTreeMap
                        | NativeCollectionKind::StdHashMap
                        | NativeCollectionKind::StdHashSet
                        | NativeCollectionKind::LinkedHashMap
                        | NativeCollectionKind::IndexMap
                        | NativeCollectionKind::IndexSet
                ) {
                    outcome.has_native_map = true;
                }
                outcome.committed_native_types.insert(map_ty);
                for (&iter_ty, &owner) in iter_to_map {
                    if owner == map_ty {
                        outcome.committed_native_types.insert(iter_ty);
                    }
                }
                if let Some(helpers) = ordered_helpers.get(&map_ty) {
                    for sym_name in helpers
                        .symbol_names
                        .iter()
                        .chain(helpers.side_symbols.iter())
                        .chain(helpers.complex_symbol.iter())
                    {
                        outcome.synth_consts.insert(
                            sym_name.clone(),
                            jsast::call(jsast::id("Symbol"), Vec::new()),
                        );
                    }
                }
                outcome.block.decisions.push(ReprDecision {
                    subject,
                    family: "map".to_owned(),
                    chosen: native_label.to_owned(),
                    alternatives,
                    decline: None,
                    items: item_set,
                });
                for (name, body) in rewrites {
                    outcome.touched.insert(name.clone());
                    outcome.bodies.insert(name, body);
                }
                continue;
            }
        }

        let reason = decline_reasons
            .get(&map_ty)
            .cloned()
            .unwrap_or_else(|| "legality.unreachable-map no reachable collection ops".to_owned());
        outcome.block.decisions.push(ReprDecision {
            subject,
            family: "map".to_owned(),
            chosen: "baseline".to_owned(),
            alternatives,
            decline: Some(reason),
            items: item_set,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::heap::HeapPlan;
    use crate::item::Linkage as ItemLinkage;
    use crate::lower::js::host::DropGlueIndex;
    use crate::opts::{Opts, StrRepr};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::jir::origin::{CallerLocation, OriginId};
    use rcgjs_object::jir::repr::{FuncBuilder, RTerm, Root};
    use rcgjs_object::jir::semantic::{
        AbiSignature, Body, DefinitionId, InlineHint, ItemId, Signature,
    };
    use rcgjs_object::jir::types::{
        EnumRepr, FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts, NominalForm,
        PointerForm, TypeDescriptor, TypeMeta, VariantDescriptor,
    };
    use rcgjs_object::object::ItemKind;

    const O: OriginId = OriginId(0);

    fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, bits } => Some(IntFacts {
                signed,
                bits,
                repr: if bits > 32 {
                    IntRepr::BigInt
                } else {
                    IntRepr::Number
                },
            }),
            _ => None,
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts {
                size: Some(size),
                align: Some(size.max(1)),
                sized: true,
                zst: size == 0,
                ..LayoutFacts::default()
            },
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: is_indirect,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                is_primitive_enum: false,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
            meta: TypeMeta::default(),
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
                form: NominalForm::Enum,
                args: vec![payload],
                variants: vec![
                    VariantDescriptor {
                        name: none_name,
                        fields: Vec::new(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: some_name,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty: payload,
                            offset: 0,
                        }],
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            8,
            true,
        );
        opt.js.enum_repr = Some(EnumRepr::NullNiche {
            none_variant: 0,
            some_variant: 1,
        });
        interns.types.insert(opt);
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
        let mut item = LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: refs
                .into_iter()
                .map(|r| JsName::new(r.to_owned()))
                .collect(),
            zombies: Vec::new(),
            linkage: if root {
                let mut l = ItemLinkage::internal();
                l.root = true;
                l
            } else {
                ItemLinkage::internal()
            },
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            order: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: Default::default(),
        };
        item.jir.use_interns(interns.clone());
        item.jir.body = Some(Body {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: id_hash,
                },
                instantiation: u128::from(id_hash),
            },
            kind: BodyKind::Function {
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
            },
            semantic,
            signature: sig,
        });
        item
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
                bits: 32,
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
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: Vec::new(),
                niche: None,
            },
            12,
            true,
        );
        s_desc.meta.candidate = RepresentationCandidate::String;
        s_desc.meta.allocator = AllocatorIdentity::Global;
        s_desc.layout.needs_drop = true;
        interns.types.insert(s_desc);
        interns.types.insert(mk_desc(
            11,
            TypeKind::Integer {
                signed: false,
                bits: 64,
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
                form: NominalForm::Struct,
                args: vec![str_ty, u64_ty],
                variants: Vec::new(),
                niche: None,
            },
            24,
            true,
        );
        map_desc.meta.candidate = RepresentationCandidate::BTreeMap;
        map_desc.meta.allocator = AllocatorIdentity::Global;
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
                form: NominalForm::Struct,
                args: vec![str_ty, u64_ty],
                variants: Vec::new(),
                niche: None,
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
                BodySemantic::DropGlue(f.map_ty),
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
        let opts_bstr = Opts {
            str_repr: StrRepr::Bytes,
            ..Opts::default()
        };
        let cx_ok = ReprCx {
            opts: &opts_bstr,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let out_ok = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx_ok);
        assert!(
            out_ok.has_native_map,
            "ordered BTreeMap<String, u64> must commit under bstr"
        );
        for name in [
            "m_new",
            "m_insert",
            "m_iter",
            "it_next",
            "it_size_hint",
            "it_len",
            "m_clone",
            "m_drop",
        ] {
            assert!(
                out_ok.bodies.contains_key(&JsName::new(name.to_owned())),
                "expected native body for {name}"
            );
        }
        let insert_body = &out_ok.bodies[&JsName::new("m_insert".to_owned())];
        let insert_js = jsast::stmt_to_string(&jsast::function(
            "m_insert",
            insert_body.parameters.clone(),
            insert_body.statements.clone(),
        ));
        assert!(
            insert_js.contains("[$native2, $native1]"),
            "ordered OwnedString map must preserve original key in [v, k]:\n{insert_js}"
        );

        // 2. Under UTF-16 mode: declines cleanly (0 rewritten bodies)!
        let opts_utf16 = Opts {
            str_repr: StrRepr::Utf16,
            ..Opts::default()
        };
        let cx_utf16 = ReprCx {
            opts: &opts_utf16,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let out_utf16 = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx_utf16);
        assert!(!out_utf16.has_native_map);
        assert!(out_utf16.bodies.is_empty());

        // 3. Under fat_str = true: declines cleanly!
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
        assert!(!out_fat.has_native_map);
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
        let opts = Opts {
            str_repr: StrRepr::Bytes,
            ..Opts::default()
        };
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
            let mut b = FuncBuilder::new(bad_item.jir.body.as_ref().unwrap().item, bad_sig);
            build_bad(&mut b);
            prog.live.insert(bad_item.name.clone());
            prog.table.insert(bad_item.name.clone(), bad_item);
            prog.funcs
                .insert(JsName::new("bad_iter_user".to_owned()), Ok(b.finish()));

            let out = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx);
            assert!(
                !out.has_native_map && out.bodies.is_empty(),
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
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: Callee::Indirect {
                        signature: f.iter_ref,
                    },
                    function: None,
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        });
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test fixture helper setting link item origin path and crate id"
    )]
    fn mk_item_with_path(
        name: &str,
        id_hash: u64,
        crate_id: u64,
        item_path: &str,
        interns: &Interns,
        semantic: BodySemantic,
        sig: Signature,
        refs: Vec<&str>,
        root: bool,
    ) -> LinkItem {
        let mut item_interns = interns.clone();
        let path_id = item_interns.intern_str(item_path);
        let mut item = mk_item(name, id_hash, &item_interns, semantic, sig, refs, root);
        if let Some(body) = item.jir.body.as_mut() {
            body.item.definition.crate_id = crate_id;
        }
        item.jir.origins = Some(rcgjs_object::jir::origin::OriginTable {
            item_path: path_id,
            root: None,
            origins: Vec::new(),
            statements: Vec::new(),
            terminators: Vec::new(),
            locals: Vec::new(),
        });
        item
    }

    struct OrderedMapPlanFixture {
        interns: Interns,
        unit: TypeId,
        bool_ty: TypeId,
        u32_ty: TypeId,
        key_ty: TypeId,
        key_ref: TypeId,
        map_ty: TypeId,
        map_ref: TypeId,
        map_mut_ref: TypeId,
        iter_ty: TypeId,
        iter_mut_ref: TypeId,
        opt_u32: TypeId,
        opt_kv_ref: TypeId,
        dyn_debug_ref: TypeId,
        debug_trait_def: DefinitionId,
    }

    fn build_ordered_map_plan_fixture(allocator: AllocatorIdentity) -> OrderedMapPlanFixture {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let u32_ty = TypeId(3);
        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(2, TypeKind::Bool, 1, false));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        let mut vec_desc = mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 4,
                },
                form: NominalForm::Struct,
                args: vec![u32_ty],
                variants: Vec::new(),
                niche: None,
            },
            12,
            true,
        );
        vec_desc.meta.candidate = RepresentationCandidate::Vec;
        vec_desc.meta.allocator = AllocatorIdentity::Global;
        interns.types.insert(vec_desc);
        let vec_ty = TypeId(4);

        let f0 = interns.intern_str("_0");
        let v_int = interns.intern_str("Int");
        let v_arr = interns.intern_str("Arr");
        let v_null = interns.intern_str("Null");
        let v_bad = interns.intern_str("Bad");
        let key_ty = TypeId(10);
        let mut key_desc = mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 10,
                },
                form: NominalForm::Enum,
                args: Vec::new(),
                variants: vec![
                    VariantDescriptor {
                        name: v_int,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty: u32_ty,
                            offset: 0,
                        }],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: v_arr,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty: vec_ty,
                            offset: 0,
                        }],
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: v_null,
                        fields: Vec::new(),
                        logical_discr: 2,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: v_bad,
                        fields: Vec::new(),
                        logical_discr: 3,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            16,
            true,
        );
        key_desc.meta.candidate = RepresentationCandidate::StructuralEqEnum;
        key_desc.js.enum_repr = Some(EnumRepr::Tag { fieldless: false });
        interns.types.insert(key_desc);
        let key_ref = mk_ref(&mut interns, 11, key_ty, false);
        let u32_ref = mk_ref(&mut interns, 12, u32_ty, false);

        let map_ty = TypeId(15);
        let mut map_desc = mk_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 15,
                },
                form: NominalForm::Struct,
                args: vec![key_ty, u32_ty, unit],
                variants: Vec::new(),
                niche: None,
            },
            24,
            true,
        );
        map_desc.meta.candidate = RepresentationCandidate::LinkedHashMap;
        map_desc.meta.allocator = allocator;
        interns.types.insert(map_desc);
        let map_ref = mk_ref(&mut interns, 16, map_ty, false);
        let map_mut_ref = mk_ref(&mut interns, 17, map_ty, true);

        let iter_ty = TypeId(20);
        let mut iter_desc = mk_desc(
            20,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 20,
                },
                form: NominalForm::Struct,
                args: vec![key_ty, u32_ty],
                variants: Vec::new(),
                niche: None,
            },
            16,
            true,
        );
        iter_desc.meta.candidate = RepresentationCandidate::MapIter;
        interns.types.insert(iter_desc);
        let iter_mut_ref = mk_ref(&mut interns, 21, iter_ty, true);

        let kv_ref = TypeId(25);
        interns.types.insert(mk_desc(
            25,
            TypeKind::Tuple(vec![key_ref, u32_ref]),
            8,
            true,
        ));
        let opt_u32 = mk_option(&mut interns, 30, u32_ty);
        let opt_kv_ref = mk_option(&mut interns, 31, kv_ref);

        let debug_trait_def = DefinitionId {
            crate_id: 1,
            local_hash: 900,
        };
        let dyn_debug = TypeId(40);
        let mut dyn_desc = mk_desc(
            40,
            TypeKind::Dynamic {
                principal: Some(debug_trait_def),
                auto: Vec::new(),
            },
            0,
            false,
        );
        dyn_desc.layout.sized = false;
        interns.types.insert(dyn_desc);
        let dyn_debug_ref = mk_ref(&mut interns, 41, dyn_debug, false);

        OrderedMapPlanFixture {
            interns,
            unit,
            bool_ty,
            u32_ty,
            key_ty,
            key_ref,
            map_ty,
            map_ref,
            map_mut_ref,
            iter_ty,
            iter_mut_ref,
            opt_u32,
            opt_kv_ref,
            dyn_debug_ref,
            debug_trait_def,
        }
    }

    fn build_ordered_map_program(
        f: &OrderedMapPlanFixture,
        extra_root_ref: Option<&str>,
    ) -> TestProgram {
        let mut root_refs = vec![
            "lm_new",
            "lm_insert",
            "lm_iter",
            "lm_it_next",
            "lm_drop",
            "key_eq",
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

        let eq_sig = mk_sig(vec![f.key_ref, f.key_ref], f.bool_ty);
        let mut eq_b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 50,
                },
                instantiation: 50,
            },
            eq_sig.clone(),
        );
        let _ = eq_b.param(f.key_ref, O);
        let _ = eq_b.param(f.key_ref, O);
        let eq_res = eq_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
            f.bool_ty,
            O,
        );
        eq_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(eq_res)));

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
            mk_item_with_path(
                "lm_new",
                2,
                3,
                "hashlink::linked_hash_map::LinkedHashMap::<K, V>::new",
                &f.interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], f.map_ty),
                vec![],
                false,
            ),
            mk_item_with_path(
                "lm_insert",
                3,
                3,
                "hashlink::linked_hash_map::LinkedHashMap::<K, V, S>::insert",
                &f.interns,
                BodySemantic::Ordinary,
                mk_sig(vec![f.map_mut_ref, f.key_ty, f.u32_ty], f.opt_u32),
                vec!["key_eq"],
                false,
            ),
            mk_item_with_path(
                "lm_iter",
                4,
                3,
                "hashlink::linked_hash_map::LinkedHashMap::<K, V, S>::iter",
                &f.interns,
                BodySemantic::Ordinary,
                mk_sig(vec![f.map_ref], f.iter_ty),
                vec![],
                false,
            ),
            mk_item_with_path(
                "lm_it_next",
                5,
                3,
                "<hashlink::linked_hash_map::Iter<'_, K, V> as core::iter::traits::iterator::Iterator>::next",
                &f.interns,
                BodySemantic::Ordinary,
                mk_sig(vec![f.iter_mut_ref], f.opt_kv_ref),
                vec![],
                false,
            ),
            mk_item(
                "lm_drop",
                6,
                &f.interns,
                BodySemantic::DropGlue(f.map_ty),
                mk_sig(vec![f.map_mut_ref], f.unit),
                vec![],
                false,
            ),
            mk_item_with_path(
                "key_eq",
                50,
                2,
                "<test::Key as core::cmp::PartialEq>::eq",
                &f.interns,
                BodySemantic::Ordinary,
                eq_sig,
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
        funcs.insert(JsName::new("key_eq".to_owned()), Ok(eq_b.finish()));
        TestProgram { table, funcs, live }
    }

    #[test]
    fn linked_hash_map_with_structural_enum_commits_with_symbols_and_audited_vtable() {
        let f = build_ordered_map_plan_fixture(AllocatorIdentity::Global);
        let mut prog = build_ordered_map_program(&f, Some("coerce_user"));

        // Add an audited Debug::fmt method, a vtable referencing lm_drop + debug_fmt, and a user
        // function coercing `&LinkedHashMap -> &dyn Debug`.
        let fmt_sig = mk_sig(vec![f.map_ref], f.unit);
        let mut fmt_b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 60,
                },
                instantiation: 60,
            },
            fmt_sig.clone(),
        );
        let _ = fmt_b.param(f.map_ref, O);
        fmt_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let fmt_item = mk_item(
            "lm_debug_fmt",
            60,
            &f.interns,
            BodySemantic::Ordinary,
            fmt_sig,
            vec![],
            false,
        );

        let mut vt_interns = f.interns.clone();
        let drop_s = vt_interns.intern_str("lm_drop");
        let fmt_s = vt_interns.intern_str("lm_debug_fmt");
        let mut vt_item = mk_item(
            "vtable_lm_debug",
            61,
            &vt_interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], f.unit),
            vec!["lm_drop", "lm_debug_fmt"],
            false,
        );
        vt_item.jir.body.as_mut().unwrap().kind = BodyKind::Vtable {
            concrete: f.map_ty,
            trait_ref: Some(f.debug_trait_def),
            entries: vec![
                VtableEntry::Drop(Some(rcgjs_object::jir::semantic::DirectItemRef {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 6,
                        },
                        instantiation: 6,
                    },
                    link_name: drop_s,
                })),
                VtableEntry::Size(24),
                VtableEntry::Align(4),
                VtableEntry::Method(rcgjs_object::jir::semantic::DirectItemRef {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 60,
                        },
                        instantiation: 60,
                    },
                    link_name: fmt_s,
                }),
            ],
        };

        let coerce_sig = mk_sig(vec![f.map_ref], f.unit);
        let mut coerce_b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 62,
                },
                instantiation: 62,
            },
            coerce_sig.clone(),
        );
        let mp = coerce_b.param(f.map_ref, O);
        let _ = coerce_b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: rcgjs_object::jir::semantic::CastKind::PointerCoercion,
                v: mp,
                from: f.map_ref,
                to: f.dyn_debug_ref,
            },
            f.dyn_debug_ref,
            O,
        );
        coerce_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let coerce_item = mk_item(
            "coerce_user",
            62,
            &f.interns,
            BodySemantic::Ordinary,
            coerce_sig,
            vec!["vtable_lm_debug"],
            false,
        );

        for item in [fmt_item, vt_item, coerce_item] {
            prog.live.insert(item.name.clone());
            prog.table.insert(item.name.clone(), item);
        }
        prog.funcs
            .insert(JsName::new("lm_debug_fmt".to_owned()), Ok(fmt_b.finish()));
        prog.funcs
            .insert(JsName::new("coerce_user".to_owned()), Ok(coerce_b.finish()));

        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan {
            native_string_enabled: true,
            native_vec_enabled: true,
            fat_str: false,
            ..HeapPlan::default()
        };
        let opts = Opts {
            str_repr: StrRepr::Bytes,
            ..Opts::default()
        };
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let out = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx);
        assert!(out.has_native_map, "LinkedHashMap<Key, u32> must commit");
        assert_eq!(
            out.synth_consts.len(),
            2,
            "second fieldless variant `Bad` and complex-key bucket must synthesize two Symbol() consts"
        );
        assert!(
            out.committed_native_types.contains(&f.map_ty)
                && out.committed_native_types.contains(&f.iter_ty),
            "committed_native_types must record both the native map and its iterator"
        );
        for name in ["lm_new", "lm_insert", "lm_iter", "lm_it_next", "lm_drop"] {
            assert!(
                out.bodies.contains_key(&JsName::new(name.to_owned())),
                "expected native body for {name}"
            );
        }
    }

    #[test]
    fn ordered_maps_fail_closed_on_custom_hasher_unaudited_vtable_store_through_and_multistore_cell(
    ) {
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan {
            native_string_enabled: true,
            native_vec_enabled: true,
            fat_str: false,
            ..HeapPlan::default()
        };
        let opts = Opts {
            str_repr: StrRepr::Bytes,
            ..Opts::default()
        };
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };

        // 1. Custom hasher (`AllocatorIdentity::Custom`) must decline cleanly with 0 synth_consts!
        {
            let f_custom = build_ordered_map_plan_fixture(AllocatorIdentity::Custom);
            let prog = build_ordered_map_program(&f_custom, None);
            let out = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx);
            assert!(
                !out.has_native_map && out.bodies.is_empty() && out.synth_consts.is_empty(),
                "custom hasher LinkedHashMap must fail closed"
            );
        }

        let f = build_ordered_map_plan_fixture(AllocatorIdentity::Global);

        // 2. Unaudited/opaque vtable (method missing from funcs) must disqualify map!
        {
            let mut prog = build_ordered_map_program(&f, Some("bad_vtable"));
            let mut vt_interns = f.interns.clone();
            let missing_s = vt_interns.intern_str("declined_method");
            let mut vt_item = mk_item(
                "bad_vtable",
                70,
                &vt_interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], f.unit),
                vec!["declined_method"],
                false,
            );
            vt_item.jir.body.as_mut().unwrap().kind = BodyKind::Vtable {
                concrete: f.map_ty,
                trait_ref: Some(f.debug_trait_def),
                entries: vec![VtableEntry::Method(
                    rcgjs_object::jir::semantic::DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 3,
                                local_hash: 71,
                            },
                            instantiation: 71,
                        },
                        link_name: missing_s,
                    },
                )],
            };
            prog.live.insert(vt_item.name.clone());
            prog.table.insert(vt_item.name.clone(), vt_item);
            let out = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx);
            assert!(
                !out.has_native_map && out.bodies.is_empty() && out.synth_consts.is_empty(),
                "unaudited vtable must fail closed"
            );
        }

        // 3. Direct non-member StoreThrough on &mut LinkedHashMap must disqualify!
        {
            let mut prog = build_ordered_map_program(&f, Some("bad_store"));
            let sig = mk_sig(vec![f.map_mut_ref, f.map_ty], f.unit);
            let bad = mk_item(
                "bad_store",
                72,
                &f.interns,
                BodySemantic::Ordinary,
                sig.clone(),
                vec![],
                false,
            );
            let mut b = FuncBuilder::new(bad.jir.body.as_ref().unwrap().item, sig);
            let ptr = b.param(f.map_mut_ref, O);
            let v = b.param(f.map_ty, O);
            b.effect(FuncBuilder::ENTRY, OpKind::StoreThrough { ptr, v }, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            prog.live.insert(bad.name.clone());
            prog.table.insert(bad.name.clone(), bad);
            prog.funcs
                .insert(JsName::new("bad_store".to_owned()), Ok(b.finish()));
            let out = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx);
            assert!(
                !out.has_native_map && out.bodies.is_empty() && out.synth_consts.is_empty(),
                "direct non-member StoreThrough on LinkedHashMap must fail closed"
            );
        }

        // 4. Multi-store Cell<LinkedHashMap> (count > 1) must disqualify!
        {
            let mut prog = build_ordered_map_program(&f, Some("bad_cell"));
            let sig = mk_sig(vec![f.map_ty, f.map_ty], f.unit);
            let bad = mk_item(
                "bad_cell",
                73,
                &f.interns,
                BodySemantic::Ordinary,
                sig.clone(),
                vec![],
                false,
            );
            let mut b = FuncBuilder::new(bad.jir.body.as_ref().unwrap().item, sig);
            let m0 = b.param(f.map_ty, O);
            let m1 = b.param(f.map_ty, O);
            let cell = b.cell(f.map_ty, false, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: m0 }, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: m1 }, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            prog.live.insert(bad.name.clone());
            prog.table.insert(bad.name.clone(), bad);
            prog.funcs
                .insert(JsName::new("bad_cell".to_owned()), Ok(b.finish()));
            let out = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx);
            assert!(
                !out.has_native_map && out.bodies.is_empty() && out.synth_consts.is_empty(),
                "multi-store Cell<LinkedHashMap> must fail closed"
            );
        }

        // 5. Direct field read into LinkedHashMap (e.g. raw_entry_mut / table) must disqualify!
        {
            let mut prog = build_ordered_map_program(&f, Some("bad_field"));
            let sig = mk_sig(vec![f.map_ref], f.unit);
            let bad = mk_item(
                "bad_field",
                74,
                &f.interns,
                BodySemantic::Ordinary,
                sig.clone(),
                vec![],
                false,
            );
            let mut b = FuncBuilder::new(bad.jir.body.as_ref().unwrap().item, sig);
            let mp = b.param(f.map_ref, O);
            let _ = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: mp,
                    variant: None,
                    field: 0,
                },
                f.u32_ty,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            prog.live.insert(bad.name.clone());
            prog.table.insert(bad.name.clone(), bad);
            prog.funcs
                .insert(JsName::new("bad_field".to_owned()), Ok(b.finish()));
            let out = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx);
            assert!(
                !out.has_native_map && out.bodies.is_empty() && out.synth_consts.is_empty(),
                "direct field read on LinkedHashMap must fail closed"
            );
        }
    }
}
