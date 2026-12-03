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
    BodyKind, BodySemantic, CallSemantic, Callee, ConstTree, DropGlue, HostPayload,
    StandardOperation,
};
use rcgjs_object::jir::types::{
    AllocatorIdentity, NominalAbi, PinnedBoundary, RepresentationCandidate, TypeId, TypeKind,
    TypeTable, TypeWalk,
};
use rcgjs_object::jsast;

use crate::item::{JsName, LinkItem};
use crate::link::lane::{ReprBlock, ReprDecision};
use crate::lower::semantic_ops::map::{self, MapOp, MapRewriteOpts, NativeCollectionKind};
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
    /// True when at least one `BTreeMap<K, V>` type committed to JS `Map`, so nested struct
    /// copies in `value::clone_expr_with` and `ptr::try_inline_overwrite` guard against JS `Map`.
    pub has_native_map: bool,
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
            has_native_map: false,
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
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SupportedMapItem {
    kind: NativeCollectionKind,
    map_ty: TypeId,
    op: CollectionItemOp,
}

/// Indexed collection and `BTreeMap` iterator items discovered across `live`.
struct CollectionIndex {
    /// Every supported collection method, `DropGlue(collection)`, `BTreeMap` iterator method, and
    /// `DropGlue(IntoIter)` item mapped to its owning collection `TypeId` and op kind.
    supported_map_items: BTreeMap<JsName, SupportedMapItem>,
    /// Every candidate collection `TypeId` observed across `live`.
    all_seen_maps: BTreeMap<TypeId, NativeCollectionKind>,
    /// Iterator `TypeId` (`Iter`, `Keys`, `Values`, `IntoIter`) mapped to its unique owning
    /// `BTreeMap<K, V, Global>` `TypeId`.
    iter_to_map: BTreeMap<TypeId, TypeId>,
    /// `DropGlue(IntoIter)` items whose body lowers as `BTreeMapIntoIterDrop`.
    into_iter_drop_glues: BTreeSet<JsName>,
    /// `BTreeMap` `TypeId`s disqualified up-front due to ambiguous iterator type ownership.
    conflicting_maps: BTreeSet<TypeId>,
}

fn index_collection_items(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> CollectionIndex {
    let mut supported_map_items: BTreeMap<JsName, SupportedMapItem> = BTreeMap::new();
    let mut all_seen_maps: BTreeMap<TypeId, NativeCollectionKind> = BTreeMap::new();
    let mut iter_owners: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut into_iter_tys: BTreeSet<TypeId> = BTreeSet::new();

    // Pass 1: index direct collection methods and `DropGlue(collection)` items, and record
    // iterator types produced by `BTreeMap::{iter, keys, values, into_iter}` on `Global` maps.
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
                            into_iter_tys.insert(iter_ty);
                        }
                    }
                }
            }
        }
    }

    let mut iter_to_map: BTreeMap<TypeId, TypeId> = BTreeMap::new();
    let mut conflicting_maps: BTreeSet<TypeId> = BTreeSet::new();
    for (iter_ty, owners) in iter_owners {
        if owners.len() == 1 {
            iter_to_map.insert(iter_ty, *owners.iter().next().expect("non-empty"));
        } else {
            conflicting_maps.extend(owners);
        }
    }

    // Pass 2: attach `btree_map::{Iter, Keys, Values, IntoIter}` method items and
    // `DropGlue(IntoIter)` items to their unique owning `BTreeMap<K, V, Global>`.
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
            BodySemantic::DropGlue(dropped) => {
                let iter_ty = interns.types.peeled(dropped);
                if into_iter_tys.contains(&iter_ty) {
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

/// Whole-type planner entry point for `Box<T, Global>` drop elision and native JS `Map` / `Set`
/// lowering (`BTreeMap` with ordered iterators, `StdHashMap`, `StdHashSet`, `HostHashMap`).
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

    // 1b. Resolve required element drop glues (for `StdHashMap` / `HostHashMap` with custom `Drop`
    //     values) and check default-allocator / iterator-conflict constraints before the fixpoint.
    let mut active_maps: BTreeSet<TypeId> = BTreeSet::new();
    let mut decline_reasons: BTreeMap<TypeId, String> = BTreeMap::new();
    let mut collection_drop_glues: BTreeMap<TypeId, JsName> = BTreeMap::new();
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
                "legality.order-or-escape BTreeMap iterator shared by multiple map types"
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
    //    `hash_map::*`, `LazyLeafRange`, or `MapEntry` helpers become dead once replaced with JS
    //    `Map`/`Set` bodies), while still enqueuing any resolved element `DropGlue(V)` that
    //    replaced `clear`/`drop` bodies call. If any candidate collection `TypeId` is disqualified
    //    by user code or fails `map.rs` legality, demote it and re-run so its unreplaced bodies'
    //    callees are also audited.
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
        &final_map_items,
        &index.supported_map_items,
        &active_maps,
        &decline_reasons,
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
    std_hash: HashMap<usize, HashSet<TypeId>>,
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

    fn collect_std_hash(&mut self, table: &TypeTable, ty: TypeId, out: &mut BTreeSet<TypeId>) {
        let visited = self
            .std_hash
            .entry(std::ptr::from_ref(table) as usize)
            .or_default();
        visit_types_with_memo(table, ty, visited, &mut |current| {
            if let Some((NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet, id)) =
                map::collection_kind_of(table, current)
            {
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
    if path.is_empty()
        || path.contains("::Entry")
        || path.contains("::OccupiedEntry")
        || path.contains("::VacantEntry")
        || path.contains("::Iter")
        || path.contains("::IntoIter")
        || path.contains("::Keys")
        || path.contains("::Values")
        || path.contains("::Drain")
        || path.contains("::RawEntry")
    {
        return None;
    }
    let method = path.rsplit("::").next()?;
    let args = &sig.arguments;
    let (op, raw_ty) = match method {
        "new" if args.is_empty() => (MapOp::New, sig.result),
        "default" if args.is_empty() && path.contains("Default>::default") => {
            (MapOp::New, sig.result)
        }
        "with_capacity" if args.len() == 1 => (MapOp::WithCapacity, sig.result),
        "len" if args.len() == 1 => (MapOp::Len, args[0]),
        "is_empty" if args.len() == 1 => (MapOp::IsEmpty, args[0]),
        "clear" if args.len() == 1 => (MapOp::Clear, args[0]),
        "contains_key" if args.len() == 2 => (MapOp::ContainsKey, args[0]),
        "contains" if args.len() == 2 => (MapOp::ContainsKey, args[0]),
        "get" if args.len() == 2 => (MapOp::Get, args[0]),
        "get_mut" if args.len() == 2 => (MapOp::GetMut, args[0]),
        "insert" if args.len() == 2 || args.len() == 3 => (MapOp::Insert, args[0]),
        "remove" if args.len() == 2 => (MapOp::Remove, args[0]),
        "reserve" if args.len() == 2 => (MapOp::Reserve, args[0]),
        "shrink_to_fit" if args.len() == 1 => (MapOp::ShrinkToFit, args[0]),
        "shrink_to" if args.len() == 2 => (MapOp::ShrinkTo, args[0]),
        "drop" if args.len() == 1 && path.contains("Drop>::drop") => (MapOp::Drop, args[0]),
        _ => return None,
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

    let valid_for_kind = match kind {
        NativeCollectionKind::StdHashMap => {
            path.contains("HashMap")
                && match op {
                    MapOp::ContainsKey => method == "contains_key",
                    MapOp::Insert => args.len() == 3,
                    _ => true,
                }
        }
        NativeCollectionKind::StdHashSet => {
            path.contains("HashSet")
                && !matches!(op, MapOp::Get | MapOp::GetMut)
                && match op {
                    MapOp::ContainsKey => method == "contains",
                    MapOp::Insert => args.len() == 2,
                    _ => true,
                }
        }
        NativeCollectionKind::HostHashMap => {
            path.contains("HashMap")
                && !matches!(
                    op,
                    MapOp::WithCapacity | MapOp::Reserve | MapOp::ShrinkToFit | MapOp::ShrinkTo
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
fn user_reachable_excluding_maps(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    collection_drop_glues: &BTreeMap<TypeId, JsName>,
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
    while let Some(name) = queue.pop_front() {
        // Replaced collection bodies do not execute their Rust internals, but `clear`/`drop` still
        // invoke any resolved custom element `DropGlue(V)`.
        if let Some(info) = supported_map_items.get(&name) {
            if active_maps.contains(&info.map_ty) {
                if let Some(glue) = collection_drop_glues.get(&info.map_ty) {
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
        for referenced in &item.refs {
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

        // Unlowered/declined functions, statics, and vtables disqualify any collection / iterator
        // they touch.
        let func = match funcs.get(name) {
            Some(Ok(func)) => func,
            _ => {
                if let Some(body) = &item.jir.body {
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
                }
                continue;
            }
        };

        let box_internal = is_box_constructor_or_drop(item, interns);
        audit_func(
            func,
            types,
            interns,
            box_internal,
            supported_map_items,
            active_maps,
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

/// Computes for every block whether it lies on any directed CFG cycle (O(V + E) iterative Tarjan).
fn blocks_in_cycles(func: &Func) -> Vec<bool> {
    let n = func.blocks.len();
    let mut in_cycle = vec![false; n];
    let mut index = vec![0u32; n];
    let mut lowlink = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut dfs_stack: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    let mut next_index = 1u32;

    for root in 0..n {
        if index[root] != 0 {
            continue;
        }
        let succs: Vec<usize> = func.blocks[RBlockId(root as u32)]
            .term
            .successors()
            .into_iter()
            .map(|b| b.0 as usize)
            .filter(|&s| s < n)
            .collect();
        index[root] = next_index;
        lowlink[root] = next_index;
        next_index += 1;
        on_stack[root] = true;
        tarjan_stack.push(root);
        dfs_stack.push((root, 0, succs));

        while let Some((v, pos, succs)) = dfs_stack.last_mut() {
            let v = *v;
            if *pos < succs.len() {
                let w = succs[*pos];
                *pos += 1;
                if w == v {
                    in_cycle[v] = true;
                }
                if index[w] == 0 {
                    let w_succs: Vec<usize> = func.blocks[RBlockId(w as u32)]
                        .term
                        .successors()
                        .into_iter()
                        .map(|b| b.0 as usize)
                        .filter(|&s| s < n)
                        .collect();
                    index[w] = next_index;
                    lowlink[w] = next_index;
                    next_index += 1;
                    on_stack[w] = true;
                    tarjan_stack.push(w);
                    dfs_stack.push((w, 0, w_succs));
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(index[w]);
                }
            } else {
                if lowlink[v] == index[v] {
                    let start = tarjan_stack
                        .iter()
                        .rposition(|&x| x == v)
                        .unwrap_or(tarjan_stack.len());
                    let scc_len = tarjan_stack.len() - start;
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        if scc_len > 1 {
                            in_cycle[w] = true;
                        }
                        if w == v {
                            break;
                        }
                    }
                }
                let finished_low = lowlink[v];
                dfs_stack.pop();
                if let Some((parent, _, _)) = dfs_stack.last() {
                    lowlink[*parent] = lowlink[*parent].min(finished_low);
                }
            }
        }
    }
    in_cycle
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

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single whole-function audit pass checking every op/terminator use of candidate collections"
)]
fn audit_func(
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    box_internal: bool,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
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

    // Disqualify any `StdHashMap` / `StdHashSet` stored into a `Cell` that may be overwritten
    // (multiple `CellStore`s or a single `CellStore` inside a CFG cycle), and any active
    // `BTreeMap` iterator stored into a multi-store `Cell` (`emit.rs::cell_preserves_identity`
    // only triggers on `stores > 1`, where `overwrite_indirect` would copy baseline fields).
    let mut lazy_in_cycle: Option<Vec<bool>> = None;
    for (ci, cell_def) in func.cells.iter().enumerate() {
        let (count, first_bb) = cell_store_counts[ci];
        let unsafe_cell = count > 1
            || (count == 1
                && first_bb.is_some_and(|b| {
                    let flags = lazy_in_cycle.get_or_insert_with(|| blocks_in_cycles(func));
                    flags.get(b.0 as usize).copied().unwrap_or(false)
                }));
        if unsafe_cell {
            memo.collect_std_hash(types, cell_def.ty, &mut audit.disqualified_maps);
        }
        if count > 1 {
            collect_contained_iter_maps(
                types,
                cell_def.ty,
                TypeWalk::ByValue,
                active_iter_types,
                &mut audit.disqualified_maps,
            );
        }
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
        for op in block.all_ops() {
            let res_ty = op.result.and_then(val_ty);
            match &op.kind {
                OpKind::Const(tree) => {
                    // A fieldless enum variant (e.g. `Option::<&mut Service>::None`,
                    // `Option::<BTreeMap<K, V>>::None`) or zero-field aggregate carries no
                    // collection or iterator value at runtime.
                    let is_empty_const = matches!(
                        tree,
                        ConstTree::Variant { fields, .. } | ConstTree::Aggregate(fields)
                            if fields.is_empty()
                    );
                    if !is_empty_const {
                        if let Some(ty) = res_ty {
                            disqualify_all_maps(ty, memo, audit);
                        }
                    }
                }
                OpKind::Copy(src) | OpKind::Deref(src) => {
                    // `value::clone_expr_with` only guards `RepresentationCandidate::BTreeMap` via
                    // `nested_clone.map`, not `StdHashMap` / `StdHashSet` or native iterator
                    // structs (`{ a, i, e }`): cloning an iterator by baseline fields would read
                    // `.range` / `.length`.
                    if let Some(ty) = val_ty(*src) {
                        memo.collect_std_hash(types, ty, &mut audit.disqualified_maps);
                        if matches!(op.kind, OpKind::Copy(_)) {
                            collect_contained_iter_maps(
                                types,
                                ty,
                                TypeWalk::ByValue,
                                active_iter_types,
                                &mut audit.disqualified_maps,
                            );
                        }
                    }
                    if let Some(ty) = res_ty {
                        memo.collect_std_hash(types, ty, &mut audit.disqualified_maps);
                        collect_contained_iter_maps(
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
                        memo.collect_std_hash(types, ty, &mut audit.disqualified_maps);
                        collect_contained_iter_maps(
                            types,
                            ty,
                            TypeWalk::ByValue,
                            active_iter_types,
                            &mut audit.disqualified_maps,
                        );
                    }
                    if let Some(ty) = res_ty {
                        memo.collect_std_hash(types, ty, &mut audit.disqualified_maps);
                        collect_contained_iter_maps(
                            types,
                            ty,
                            TypeWalk::ByValue,
                            active_iter_types,
                            &mut audit.disqualified_maps,
                        );
                    }
                }
                OpKind::Aggregate { ty, fields, .. } => {
                    // Directly constructing a collection or iterator struct literal (not enclosing it).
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
                    if let Some(&map_ty) = active_iter_types.get(&types.peeled(*ty)) {
                        audit.disqualified_maps.insert(map_ty);
                    }
                }
                OpKind::Field { base, .. } => {
                    if let Some(ty) = val_ty(*base) {
                        if let Some((kind, map_ty)) = map::deref_collection_kind(types, ty) {
                            let safe_host_raw_read = kind == NativeCollectionKind::HostHashMap
                                && op.result.is_some_and(|res| {
                                    let uses =
                                        lazy_uses.get_or_insert_with(|| FuncUses::build(func));
                                    raw_map_field_only_feeds_len_or_has(func, interns, uses, res)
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
                    // `{ range, length }` fields. For `StdHashMap` / `StdHashSet`, fail closed on
                    // any `StoreThrough` containing them; for `BTreeMap` and active iterators,
                    // storing into a struct field or array slot (`s.map = m`, `arr[i] = m`) is
                    // safe because it assigns the property/index directly.
                    if let Some(v_ty) = val_ty(*v) {
                        memo.collect_std_hash(types, v_ty, &mut audit.disqualified_maps);
                        let is_member_store = matches!(
                            def_map.get(ptr.0 as usize).copied().flatten(),
                            Some(OpKind::BorrowView { path, .. })
                                if matches!(
                                    path.last(),
                                    Some(Proj::Field { .. } | Proj::Index(_) | Proj::ConstantIndex { .. })
                                )
                        );
                        if !is_member_store {
                            if let Some((RepresentationCandidate::BTreeMap, map_ty)) =
                                candidate_of(types, v_ty)
                            {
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
                OpKind::RawView { root, path, .. } => {
                    let is_slice_ptr_raw_view = res_ty.is_some_and(|ty| {
                        is_slice_or_elem_non_map_ptr(types, ty, active_iter_types)
                    }) && func.root_ty(*root).is_some_and(|r_ty| {
                        is_slice_or_elem_non_map_ptr(types, r_ty, active_iter_types)
                    });
                    if !is_slice_ptr_raw_view {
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
                    if let Some(s_ty) = val_ty(*v) {
                        if !is_same_elem_ptr_cast {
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
                        if !is_same_elem_ptr_cast {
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
                    if !is_const_meta && !is_container_ptr_offset {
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

/// Checks if a projection path steps `Proj::Field` directly into a native collection or active
/// iterator struct.
fn check_path_field_into_map(
    types: &TypeTable,
    mut ty: TypeId,
    path: &[Proj],
    active_iter_types: &BTreeMap<TypeId, TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    for step in path {
        if let Some((_, map_ty)) = map::collection_kind_of(types, ty) {
            if matches!(step, Proj::Field { .. }) {
                disqualified.insert(map_ty);
                return;
            }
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
            Proj::Field { ty: field_ty, .. } => {
                if let Some((_, map_ty)) = map::collection_kind_of(types, ty) {
                    disqualified.insert(map_ty);
                    return;
                }
                if let Some(&map_ty) = active_iter_types.get(&ty) {
                    disqualified.insert(map_ty);
                    return;
                }
                ty = *field_ty;
            }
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
    reason = "collection validation reads linker tables, iterator drop glues, audit flags, drop glue, and repr context"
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
                || (kind == NativeCollectionKind::BTreeMap
                    && desc.meta.allocator != AllocatorIdentity::Global)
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
        let native_body = if kind == NativeCollectionKind::BTreeMap {
            match semantic_ops::rewrite_map_with_opts(&lcx, map_cfg, opts.unboxed_values) {
                Ok(rewrite) => NativeBody {
                    parameters: rewrite.parameters,
                    statements: rewrite.statements,
                },
                Err(decline) => return Err(decline_label(decline)),
            }
        } else {
            let CollectionItemOp::Basic(map_op) = info.op else {
                return Err(decline_label(SemanticDecline::WrongNativeType(
                    semantic_ops::SignatureSlot::Argument(0),
                )));
            };
            match map::rewrite_collection(&lcx, kind, map_op, opts) {
                Ok(rewrite) => NativeBody {
                    parameters: rewrite.parameters,
                    statements: rewrite.statements,
                },
                Err(decline) => return Err(decline_label(decline)),
            }
        };
        rewrites.push((name.clone(), native_body));
    }
    Ok(rewrites)
}

fn commit_collections(
    all_seen_maps: &BTreeMap<TypeId, NativeCollectionKind>,
    final_map_items: &BTreeMap<TypeId, Vec<JsName>>,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    decline_reasons: &BTreeMap<TypeId, String>,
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
                if kind == NativeCollectionKind::BTreeMap {
                    outcome.has_native_map = true;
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
}
