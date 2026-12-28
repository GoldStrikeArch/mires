//! Internal enum `TAG` dense integer encoding and JIR boundary type walking.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use mires_object::jir::hash::{Hash128, Hasher128};

use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::interns::SigId;
use crate::jir::semantic::{CallSemantic, Callee, Terminator};
use crate::jir::types::{
    AdtKind, FieldDescriptor, FieldKey, NominalAbi, PinnedBoundary, TypeId, TypeKind,
};
use crate::jir::{DefinitionId, Interns, ItemId};
use crate::jsast::{self, BinOp, Expr, Stmt, VisitMut};
use crate::link::compile::phase_c_cache::{
    CachedBoundaryGroupWalk, CachedHoistRewrite, CachedRetainedAst, PhaseCAnalysesMemCache,
};
use crate::ptr_key::{InternsKey, TypeTableKey};

use super::exclusions::ProgramExclusions;
use super::{par_chunks, par_for_each_indexed_mut, HoistRow};

struct BoundaryWalkCtx<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    items_by_id: LookupMap<ItemId, &'a LinkItem>,
    items_by_def: Option<LookupMap<DefinitionId, Vec<&'a LinkItem>>>,
    /// Per-`TypeTable` sorted `TypeId` slices already walked during intra-CGU group walks,
    /// checked via binary search before inserting into `visited_types` to avoid eagerly copying
    /// tens of thousands of pre-visited `(TypeTableKey, TypeId)` pairs.
    pre_visited: LookupMap<TypeTableKey<'a>, &'a [TypeId]>,
    visited_types: LookupSet<(TypeTableKey<'a>, TypeId)>,
    visited_items: LookupSet<&'a str>,
    fields: LookupSet<&'a str>,
    variants: LookupSet<&'a str>,
}

impl<'a> BoundaryWalkCtx<'a> {
    fn items_by_def(&mut self) -> &LookupMap<DefinitionId, Vec<&'a LinkItem>> {
        if self.items_by_def.is_none() {
            let mut map: LookupMap<DefinitionId, Vec<&'a LinkItem>> =
                LookupMap::with_capacity(self.table.len());
            for item in self.table.values() {
                if let Some(id) = item
                    .jir
                    .summary()
                    .and_then(|s| s.key.item)
                    .or_else(|| item.jir.body_item_id())
                {
                    map.entry(id.definition).or_default().push(item);
                }
            }
            self.items_by_def = Some(map);
        }
        self.items_by_def
            .as_ref()
            .expect("invariant: items_by_def initialized above")
    }

    fn walk_item_signature(&mut self, item: &'a LinkItem) {
        if !self.visited_items.insert(item.name.as_str()) {
            return;
        }
        let (Some(interns), Some(body_ref)) = (item.jir.interns(), item.jir.body_ref()) else {
            return;
        };
        if let Some(sig) = body_ref.fn_signature() {
            for &arg_ty in &sig.arguments {
                self.walk_type(arg_ty, interns);
            }
            self.walk_type(sig.result, interns);
        } else if let Some(static_body) = body_ref.as_static() {
            self.walk_type(static_body.ty, interns);
        } else if let Some(vtable) = body_ref.as_vtable() {
            self.walk_type(vtable.concrete, interns);
        }
    }

    fn walk_item_id(&mut self, id: ItemId) {
        if let Some(item) = self.items_by_id.get(&id).copied() {
            self.walk_item_signature(item);
        }
    }

    fn record_field_names(&mut self, fields: &[FieldDescriptor], interns: &'a Interns) {
        for f in fields {
            if let FieldKey::Name(id) = f.key {
                if let Some(name) = interns.str(id) {
                    self.fields.insert(name);
                }
            }
        }
    }

    fn enqueue_sig(&self, sig: SigId, interns: &'a Interns, pending: &mut Vec<TypeId>) {
        if let Some(sig_desc) = interns.sigs.get(sig) {
            pending.extend(sig_desc.inputs.iter().copied());
            pending.push(sig_desc.output);
        }
    }

    fn walk_type(&mut self, root_ty: TypeId, interns: &'a Interns) {
        let table_key = TypeTableKey::of(&interns.types);
        let pre_sorted = self.pre_visited.get(&table_key).copied();
        let mut pending_types = vec![root_ty];
        let mut pending_items: Vec<&'a LinkItem> = Vec::new();
        // Direct iterative worklist matching `TypeWalk::WithAdtArgs` while checking
        // `pre_visited` + `self.visited_types` BEFORE expanding children, avoiding quadratic
        // re-walks of shared stdlib subgraphs (`String`, `Vec`, `Option`, `Result`).
        while let Some(cur) = pending_types.pop() {
            if pre_sorted.is_some_and(|s| s.binary_search(&cur).is_ok())
                || !self.visited_types.insert((table_key, cur))
            {
                continue;
            }
            let Some(desc) = interns.types.get(cur) else {
                continue;
            };
            match &desc.kind {
                TypeKind::Tuple(elements) => {
                    for &elem in elements.iter().rev() {
                        pending_types.push(elem);
                    }
                }
                TypeKind::Array { element, .. }
                | TypeKind::Slice(element)
                | TypeKind::Pattern(element)
                | TypeKind::Reference {
                    pointee: element, ..
                }
                | TypeKind::RawPointer {
                    pointee: element, ..
                } => {
                    pending_types.push(*element);
                }
                TypeKind::Adt { args, kind, .. } => {
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            self.record_field_names(fields.as_slice(), interns);
                            for field in fields.iter().rev() {
                                pending_types.push(field.ty);
                            }
                        }
                        AdtKind::Enum { variants, .. } => {
                            for v in variants {
                                if let Some(name) = interns.str(v.name) {
                                    self.variants.insert(name);
                                }
                                self.record_field_names(v.fields.as_slice(), interns);
                            }
                            for variant in variants.iter().rev() {
                                for field in variant.fields.iter().rev() {
                                    pending_types.push(field.ty);
                                }
                            }
                        }
                        AdtKind::Opaque => {}
                    }
                    for &arg in args.iter().rev() {
                        pending_types.push(arg);
                    }
                }
                TypeKind::Coroutine(coro) => {
                    for saved in coro.saved_locals.iter() {
                        if let Some(name) = interns.str(saved.key) {
                            self.fields.insert(name);
                        }
                    }
                    for saved in coro.saved_locals.iter().rev() {
                        pending_types.push(saved.ty);
                    }
                    for &upvar in coro.upvars.iter().rev() {
                        pending_types.push(upvar);
                    }
                }
                TypeKind::FnPtr { sig } => {
                    self.enqueue_sig(*sig, interns, &mut pending_types);
                }
                TypeKind::FnDef { sig, instance, .. } => {
                    self.enqueue_sig(*sig, interns, &mut pending_types);
                    if let Some(direct) = instance {
                        if let Some(item) = self.items_by_id.get(&direct.item).copied() {
                            pending_items.push(item);
                        }
                    }
                }
                TypeKind::Closure {
                    def,
                    upvars,
                    fn_pointer_shim,
                } => {
                    for &upvar in upvars.iter().rev() {
                        pending_types.push(upvar);
                    }
                    if let Some(shim) = fn_pointer_shim {
                        if let Some(item) = self.items_by_id.get(&shim.item).copied() {
                            pending_items.push(item);
                        }
                    }
                    let exact = ItemId {
                        definition: *def,
                        instantiation: cur.0,
                    };
                    if let Some(item) = self.items_by_id.get(&exact).copied() {
                        pending_items.push(item);
                    } else if let Some(defs) = self.items_by_def().get(def) {
                        pending_items.extend(defs.iter().copied());
                    }
                }
                TypeKind::CoroutineClosure { def, upvars } => {
                    for &upvar in upvars.iter().rev() {
                        pending_types.push(upvar);
                    }
                    if let Some(defs) = self.items_by_def().get(def) {
                        pending_items.extend(defs.iter().copied());
                    }
                }
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::Opaque
                | TypeKind::Dynamic { .. }
                | TypeKind::Foreign(_) => {}
            }
        }
        for item in pending_items {
            self.walk_item_signature(item);
        }
    }
}

/// Walks JIR boundary types (exports, imports, `.d.ts` items, non-lowered items, host/foreign/raw
/// calls, and pinned/C-ABI types) and returns `(boundary_fields, boundary_variants)`.
#[cfg(test)]
pub(super) fn collect_boundary_exclusions(
    table: &BTreeMap<JsName, LinkItem>,
    lowered_ok: &LookupSet<&str>,
    lowered_dts: &LookupSet<&str>,
    live: &BTreeSet<JsName>,
) -> (BTreeSet<String>, BTreeSet<String>) {
    collect_boundary_exclusions_cached(table, lowered_ok, lowered_dts, live, None)
}

/// Cached variant of [`collect_boundary_exclusions`] that reuses per-`Interns` intra-CGU boundary
/// type-walk summaries from [`PhaseCAnalysesMemCache`] (ABA-safely verified via strong
/// `InternsSnapshot` + `std::ptr::eq`) while preserving bit-exact results.
#[expect(
    clippy::too_many_lines,
    reason = "parallel per-Interns boundary type walk with ABA-safe RAM caching and cross-CGU worklist completion"
)]
pub(super) fn collect_boundary_exclusions_cached<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    lowered_ok: &LookupSet<&str>,
    lowered_dts: &LookupSet<&str>,
    live: &BTreeSet<JsName>,
    phase_c_cache: Option<&PhaseCAnalysesMemCache>,
) -> (BTreeSet<String>, BTreeSet<String>) {
    // Group live items by unique `Interns` so each CGU's `TypeTable` scan and intra-Interns
    // transitive type walk run in parallel across cores (and cache cleanly per unchanged CGU).
    let mut group_idx_by_interns: LookupMap<InternsKey<'a>, usize> = LookupMap::new();
    let mut groups: Vec<(&'a Interns, Vec<&'a LinkItem>)> = Vec::new();
    let mut any_decoded = false;
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if matches!(
            item.jir.body_ref(),
            Some(crate::item::BodyRef::Decoded(body)) if !body.function_blocks().is_empty()
        ) {
            any_decoded = true;
        }
        let key = InternsKey::of(interns);
        if let Some(&idx) = group_idx_by_interns.get(&key) {
            groups[idx].1.push(item);
        } else {
            let idx = groups.len();
            group_idx_by_interns.insert(key, idx);
            groups.push((interns, vec![item]));
        }
    }
    if groups.is_empty() {
        return (BTreeSet::new(), BTreeSet::new());
    }

    let decoded_items_by_id: Option<LookupMap<ItemId, &LinkItem>> = any_decoded.then(|| {
        let mut map = LookupMap::with_capacity(table.len());
        for item in table.values() {
            if let Some(id) = item
                .jir
                .summary()
                .and_then(|s| s.key.item)
                .or_else(|| item.jir.body_item_id())
            {
                map.entry(id).or_insert(item);
            }
        }
        map
    });

    struct GroupSeeds<'a> {
        interns: &'a Interns,
        table_key: TypeTableKey<'a>,
        snapshot: Option<mires_object::item::InternsSnapshot>,
        seed_types: Vec<TypeId>,
        seeds_digest: Hash128,
        visited_items: Vec<&'a str>,
        seed_item_ids: Vec<ItemId>,
    }

    let collect_seeds =
        |&(interns, ref live_items): &(&'a Interns, Vec<&'a LinkItem>)| -> GroupSeeds<'a> {
            let mut visited_items: LookupSet<&str> = LookupSet::new();
            let mut seed_types: Vec<TypeId> = Vec::new();
            let mut seed_item_ids: Vec<ItemId> = Vec::new();

            for &item in live_items {
                let Some(body_ref) = item.jir.body_ref() else {
                    continue;
                };
                if (item.linkage.is_exported()
                    || item.kind == ItemKind::Import
                    || item.dts.is_some()
                    || lowered_dts.contains(item.name.as_str())
                    || !lowered_ok.contains(item.name.as_str()))
                    && visited_items.insert(item.name.as_str())
                {
                    if let Some(sig) = body_ref.fn_signature() {
                        seed_types.extend(sig.arguments.iter().copied());
                        seed_types.push(sig.result);
                    } else if let Some(static_body) = body_ref.as_static() {
                        seed_types.push(static_body.ty);
                    } else if let Some(vtable) = body_ref.as_vtable() {
                        seed_types.push(vtable.concrete);
                    }
                }
                match body_ref {
                    crate::item::BodyRef::EvictedFn(header) => {
                        seed_types.extend(header.boundary_call_tys.iter().copied());
                        seed_item_ids.extend(header.boundary_host_helpers.iter().copied());
                    }
                    crate::item::BodyRef::Decoded(body) if !body.function_blocks().is_empty() => {
                        let items_by_id = decoded_items_by_id
                            .as_ref()
                            .expect("invariant: items_by_id built when any_decoded");
                        for block in body.function_blocks() {
                            let Terminator::Call(call) = &block.terminator else {
                                continue;
                            };
                            let is_boundary_call = matches!(
                                call.semantic,
                                CallSemantic::Host(_) | CallSemantic::RawParts
                            ) || (matches!(
                                call.callee,
                                Callee::Foreign { .. } | Callee::Runtime { .. }
                            )
                                && !crate::plan::enum_repr::is_representation_opaque_runtime(
                                    &call.callee,
                                    interns,
                                ))
                                || match &call.callee {
                                    Callee::Direct(target) => {
                                        let target_name = items_by_id
                                            .get(&target.item)
                                            .map(|it| it.name.as_str())
                                            .or_else(|| interns.str(target.link_name));
                                        !target_name.is_some_and(|n| lowered_ok.contains(n))
                                    }
                                    _ => false,
                                };
                            if !is_boundary_call {
                                continue;
                            }
                            for arg in &call.arguments {
                                seed_types.push(arg.ty);
                            }
                            seed_types.push(call.destination.ty);
                            if let Some(host) = call.semantic.host_payload() {
                                for (_, helper) in host.helpers() {
                                    seed_item_ids.push(helper.item);
                                }
                            }
                        }
                    }
                    crate::item::BodyRef::Decoded(_) => {}
                }
            }

            seed_types.sort_unstable();
            seed_types.dedup();
            seed_item_ids.sort_unstable();
            seed_item_ids.dedup();
            let mut h = Hasher128::new();
            h.write(b"mires.hoist.boundary_group.v1\0");
            h.write(&(seed_types.len() as u64).to_le_bytes());
            for ty in &seed_types {
                h.write(&ty.0.to_le_bytes());
            }
            let seeds_digest = h.finish();
            let snapshot = phase_c_cache.and_then(|_| {
                live_items
                    .iter()
                    .find_map(|item| item.jir.snapshot_interns())
            });

            GroupSeeds {
                interns,
                table_key: TypeTableKey::of(&interns.types),
                snapshot,
                seed_types,
                seeds_digest,
                visited_items: visited_items.into_sorted_vec(),
                seed_item_ids,
            }
        };

    let group_seeds: Vec<GroupSeeds<'_>> = if groups.len() > 1 && crate::par::num_threads() > 1 {
        crate::par::map(&groups, collect_seeds)
    } else {
        groups.iter().map(collect_seeds).collect()
    };

    let mut cached_walks: Vec<Option<std::sync::Arc<CachedBoundaryGroupWalk>>> =
        if let Some(cache) = phase_c_cache {
            let queries: Vec<(&Interns, Hash128)> = group_seeds
                .iter()
                .map(|g| (g.interns, g.seeds_digest))
                .collect();
            cache.get_boundary_exclusions_batch(&queries)
        } else {
            vec![None; group_seeds.len()]
        };

    let miss_indices: Vec<usize> = cached_walks
        .iter()
        .enumerate()
        .filter_map(|(i, slot)| slot.is_none().then_some(i))
        .collect();

    if !miss_indices.is_empty() {
        let walk_miss = |&idx: &usize| -> (usize, std::sync::Arc<CachedBoundaryGroupWalk>) {
            let g = &group_seeds[idx];
            let interns = g.interns;
            let mut visited_types: LookupSet<TypeId> = LookupSet::new();
            let mut fields: LookupSet<&str> = LookupSet::new();
            let mut variants: LookupSet<&str> = LookupSet::new();
            let mut pending_types: Vec<TypeId> = g.seed_types.clone();
            let mut pending_item_ids: Vec<ItemId> = Vec::new();
            let mut pending_closure_exact: Vec<(DefinitionId, u128)> = Vec::new();
            let mut pending_defs: Vec<DefinitionId> = Vec::new();

            for desc in interns.types.iter() {
                if desc.boundary() != PinnedBoundary::None || desc.abi() == NominalAbi::C {
                    pending_types.push(desc.id);
                }
            }

            while let Some(cur) = pending_types.pop() {
                if !visited_types.insert(cur) {
                    continue;
                }
                let Some(desc) = interns.types.get(cur) else {
                    continue;
                };
                match &desc.kind {
                    TypeKind::Tuple(elements) => {
                        for &elem in elements.iter().rev() {
                            pending_types.push(elem);
                        }
                    }
                    TypeKind::Array { element, .. }
                    | TypeKind::Slice(element)
                    | TypeKind::Pattern(element)
                    | TypeKind::Reference {
                        pointee: element, ..
                    }
                    | TypeKind::RawPointer {
                        pointee: element, ..
                    } => {
                        pending_types.push(*element);
                    }
                    TypeKind::Adt { args, kind, .. } => {
                        match kind {
                            AdtKind::Struct { fields: fds, .. }
                            | AdtKind::Union { fields: fds, .. } => {
                                for f in fds.as_slice() {
                                    if let FieldKey::Name(id) = f.key {
                                        if let Some(name) = interns.str(id) {
                                            fields.insert(name);
                                        }
                                    }
                                }
                                for field in fds.iter().rev() {
                                    pending_types.push(field.ty);
                                }
                            }
                            AdtKind::Enum { variants: vars, .. } => {
                                for v in vars {
                                    if let Some(name) = interns.str(v.name) {
                                        variants.insert(name);
                                    }
                                    for f in v.fields.as_slice() {
                                        if let FieldKey::Name(id) = f.key {
                                            if let Some(name) = interns.str(id) {
                                                fields.insert(name);
                                            }
                                        }
                                    }
                                }
                                for variant in vars.iter().rev() {
                                    for field in variant.fields.iter().rev() {
                                        pending_types.push(field.ty);
                                    }
                                }
                            }
                            AdtKind::Opaque => {}
                        }
                        for &arg in args.iter().rev() {
                            pending_types.push(arg);
                        }
                    }
                    TypeKind::Coroutine(coro) => {
                        for saved in coro.saved_locals.iter() {
                            if let Some(name) = interns.str(saved.key) {
                                fields.insert(name);
                            }
                        }
                        for saved in coro.saved_locals.iter().rev() {
                            pending_types.push(saved.ty);
                        }
                        for &upvar in coro.upvars.iter().rev() {
                            pending_types.push(upvar);
                        }
                    }
                    TypeKind::FnPtr { sig } => {
                        if let Some(sig_desc) = interns.sigs.get(*sig) {
                            pending_types.extend(sig_desc.inputs.iter().copied());
                            pending_types.push(sig_desc.output);
                        }
                    }
                    TypeKind::FnDef { sig, instance, .. } => {
                        if let Some(sig_desc) = interns.sigs.get(*sig) {
                            pending_types.extend(sig_desc.inputs.iter().copied());
                            pending_types.push(sig_desc.output);
                        }
                        if let Some(direct) = instance {
                            pending_item_ids.push(direct.item);
                        }
                    }
                    TypeKind::Closure {
                        def,
                        upvars,
                        fn_pointer_shim,
                    } => {
                        for &upvar in upvars.iter().rev() {
                            pending_types.push(upvar);
                        }
                        if let Some(shim) = fn_pointer_shim {
                            pending_item_ids.push(shim.item);
                        }
                        pending_closure_exact.push((*def, cur.0));
                    }
                    TypeKind::CoroutineClosure { def, upvars } => {
                        for &upvar in upvars.iter().rev() {
                            pending_types.push(upvar);
                        }
                        pending_defs.push(*def);
                    }
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Str
                    | TypeKind::Never
                    | TypeKind::Opaque
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Foreign(_) => {}
                }
            }

            pending_item_ids.sort_unstable();
            pending_item_ids.dedup();
            pending_closure_exact.sort_unstable();
            pending_closure_exact.dedup();
            pending_defs.sort_unstable();
            pending_defs.dedup();

            (
                idx,
                std::sync::Arc::new(CachedBoundaryGroupWalk {
                    visited_types: visited_types.into_sorted_vec(),
                    fields: fields
                        .into_sorted_vec()
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                    variants: variants
                        .into_sorted_vec()
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                    pending_item_ids,
                    pending_closure_exact,
                    pending_defs,
                }),
            )
        };

        let computed: Vec<(usize, std::sync::Arc<CachedBoundaryGroupWalk>)> =
            if miss_indices.len() > 1 && crate::par::num_threads() > 1 {
                crate::par::map(&miss_indices, walk_miss)
            } else {
                miss_indices.iter().map(walk_miss).collect()
            };

        let mut to_insert = Vec::new();
        for (idx, walk) in computed {
            if let Some(ref snapshot) = group_seeds[idx].snapshot {
                let addr = std::ptr::from_ref(group_seeds[idx].interns) as usize;
                to_insert.push((
                    addr,
                    group_seeds[idx].seeds_digest,
                    snapshot.clone(),
                    std::sync::Arc::clone(&walk),
                ));
            }
            cached_walks[idx] = Some(walk);
        }
        if let (Some(cache), false) = (phase_c_cache, to_insert.is_empty()) {
            cache.insert_boundary_exclusions_batch(to_insert);
        }
    }

    let resolved_walks: Vec<std::sync::Arc<CachedBoundaryGroupWalk>> = cached_walks
        .into_iter()
        .map(|slot| slot.expect("invariant: every Interns group walk cached or computed"))
        .collect();

    let has_cross_edges = group_seeds.iter().zip(resolved_walks.iter()).any(|(g, w)| {
        !g.seed_item_ids.is_empty()
            || !w.pending_item_ids.is_empty()
            || !w.pending_closure_exact.is_empty()
            || !w.pending_defs.is_empty()
    });

    let mut fields = BTreeSet::new();
    let mut variants = BTreeSet::new();
    for w in &resolved_walks {
        for f in &w.fields {
            if !fields.contains(f) {
                fields.insert(f.clone());
            }
        }
        for v in &w.variants {
            if !variants.contains(v) {
                variants.insert(v.clone());
            }
        }
    }
    if !has_cross_edges {
        return (fields, variants);
    }

    let items_by_id = decoded_items_by_id.unwrap_or_else(|| {
        let mut map = LookupMap::with_capacity(table.len());
        for item in table.values() {
            if let Some(id) = item
                .jir
                .summary()
                .and_then(|s| s.key.item)
                .or_else(|| item.jir.body_item_id())
            {
                map.entry(id).or_insert(item);
            }
        }
        map
    });
    let total_visited_items: usize = group_seeds.iter().map(|g| g.visited_items.len()).sum();
    let mut pre_visited: LookupMap<TypeTableKey<'_>, &[TypeId]> =
        LookupMap::with_capacity(group_seeds.len());
    let mut visited_items: LookupSet<&str> = LookupSet::with_capacity(total_visited_items);
    let mut pending_item_ids: Vec<ItemId> = Vec::new();
    let mut pending_closure_exact: Vec<(DefinitionId, u128)> = Vec::new();
    let mut pending_defs: Vec<DefinitionId> = Vec::new();
    for (g, w) in group_seeds.into_iter().zip(resolved_walks.iter()) {
        pre_visited.insert(g.table_key, w.visited_types.as_slice());
        for name in g.visited_items {
            visited_items.insert(name);
        }
        pending_item_ids.extend(g.seed_item_ids);
        pending_item_ids.extend(w.pending_item_ids.iter().copied());
        pending_closure_exact.extend(w.pending_closure_exact.iter().copied());
        pending_defs.extend(w.pending_defs.iter().copied());
    }
    let mut ctx = BoundaryWalkCtx {
        table,
        items_by_id,
        items_by_def: None,
        pre_visited,
        visited_types: LookupSet::new(),
        visited_items,
        fields: LookupSet::new(),
        variants: LookupSet::new(),
    };
    pending_item_ids.sort_unstable();
    pending_item_ids.dedup();
    pending_closure_exact.sort_unstable();
    pending_closure_exact.dedup();
    pending_defs.sort_unstable();
    pending_defs.dedup();

    for id in pending_item_ids {
        ctx.walk_item_id(id);
    }
    for (def, inst) in pending_closure_exact {
        let exact = ItemId {
            definition: def,
            instantiation: inst,
        };
        if let Some(item) = ctx.items_by_id.get(&exact).copied() {
            ctx.walk_item_signature(item);
        } else if let Some(defs) = ctx.items_by_def().get(&def).cloned() {
            for item in defs {
                ctx.walk_item_signature(item);
            }
        }
    }
    for def in pending_defs {
        if let Some(defs) = ctx.items_by_def().get(&def).cloned() {
            for item in defs {
                ctx.walk_item_signature(item);
            }
        }
    }

    for f in ctx.fields.into_sorted_vec() {
        if !fields.contains(f) {
            fields.insert(f.to_owned());
        }
    }
    for v in ctx.variants.into_sorted_vec() {
        if !variants.contains(v) {
            variants.insert(v.to_owned());
        }
    }
    (fields, variants)
}

struct TagScanner<'a> {
    candidates: LookupSet<&'a str>,
    bad: LookupSet<&'a str>,
    item_has_candidate: bool,
}

impl<'a> TagScanner<'a> {
    fn scan_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::Switch(Expr::Member(obj, prop), cases) if prop == "TAG" => {
                self.scan_expr(obj);
                for c in cases {
                    for t in c.tests() {
                        if let Expr::Str(s) = t {
                            self.candidates.insert(s.as_str());
                            self.item_has_candidate = true;
                        } else {
                            self.scan_expr(t);
                        }
                    }
                    for s in c.body() {
                        self.scan_stmt(s);
                    }
                }
            }
            Stmt::ExprStmt(e) | Stmt::Const(_, e) | Stmt::Throw(e) => self.scan_expr(e),
            Stmt::Let(_, Some(e)) | Stmt::Return(Some(e)) => self.scan_expr(e),
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(e) = init {
                        self.scan_expr(e);
                    }
                }
            }
            Stmt::If(c, tb, eb) => {
                self.scan_expr(c);
                for s in tb {
                    self.scan_stmt(s);
                }
                if let Some(eb) = eb {
                    for s in eb {
                        self.scan_stmt(s);
                    }
                }
            }
            Stmt::Switch(d, cases) => {
                self.scan_expr(d);
                for c in cases {
                    for t in c.tests() {
                        self.scan_expr(t);
                    }
                    for s in c.body() {
                        self.scan_stmt(s);
                    }
                }
            }
            Stmt::Labeled(_, inner) => self.scan_stmt(inner),
            Stmt::LoopForever(b) | Stmt::Block(b) | Stmt::FunctionDecl { body: b, .. } => {
                for s in b {
                    self.scan_stmt(s);
                }
            }
            Stmt::While(c, b) => {
                self.scan_expr(c);
                for s in b {
                    self.scan_stmt(s);
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                for s in body {
                    self.scan_stmt(s);
                }
                for s in handler {
                    self.scan_stmt(s);
                }
            }
            Stmt::Let(_, None)
            | Stmt::Return(None)
            | Stmt::Continue(_)
            | Stmt::Break(_)
            | Stmt::Comment(_)
            | Stmt::Loc(_)
            | Stmt::Import { .. } => {}
        }
    }

    fn scan_assign_target(&mut self, target: &'a jsast::AssignTarget) {
        match target {
            jsast::AssignTarget::Ident(_) => {}
            jsast::AssignTarget::Member { object, .. } => self.scan_expr(object),
            jsast::AssignTarget::Index(obj, idx) => {
                self.scan_expr(obj);
                self.scan_expr(idx);
            }
        }
    }

    fn scan_arg_or_elem(&mut self, item: &'a jsast::ArgOrElem) {
        match item {
            jsast::ArgOrElem::Value(e) | jsast::ArgOrElem::Spread(e) => self.scan_expr(e),
        }
    }

    fn scan_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Str(s) => {
                self.bad.insert(s.as_str());
            }
            Expr::Object(entries) => {
                for (k, val) in entries {
                    if k == "TAG" {
                        if let Expr::Str(s) = val {
                            self.candidates.insert(s.as_str());
                            self.item_has_candidate = true;
                            continue;
                        }
                    }
                    self.scan_expr(val);
                }
            }
            Expr::Assign(lhs, rhs) => {
                if let (
                    jsast::AssignTarget::Member {
                        object: obj,
                        prop: k,
                    },
                    Expr::Str(s),
                ) = (lhs, rhs.as_ref())
                {
                    if k == "TAG" {
                        self.candidates.insert(s.as_str());
                        self.item_has_candidate = true;
                        self.scan_expr(obj);
                        return;
                    }
                }
                self.scan_assign_target(lhs);
                self.scan_expr(rhs);
            }
            Expr::Binary(BinOp::StrictEq | BinOp::StrictNe, l, r) => {
                if let Some((obj, tag)) = match_tag_eq(l, r) {
                    self.candidates.insert(tag);
                    self.item_has_candidate = true;
                    self.scan_expr(obj);
                    return;
                }
                self.scan_expr(l);
                self.scan_expr(r);
            }
            Expr::Member(obj, _) | Expr::Unary(_, obj) => self.scan_expr(obj),
            Expr::Index(a, b) | Expr::Binary(_, a, b) => {
                self.scan_expr(a);
                self.scan_expr(b);
            }
            Expr::Call(c, args) | Expr::New(c, args) => {
                self.scan_expr(c);
                for a in args {
                    self.scan_arg_or_elem(a);
                }
            }
            Expr::CompoundAssign(_, lhs, rhs) => {
                self.scan_assign_target(lhs);
                self.scan_expr(rhs);
            }
            Expr::Cond(c, t, f) => {
                self.scan_expr(c);
                self.scan_expr(t);
                self.scan_expr(f);
            }
            Expr::Array(elems) => {
                for e in elems {
                    self.scan_arg_or_elem(e);
                }
            }
            Expr::Arrow(_, jsast::ArrowBody::Expr(e)) => self.scan_expr(e),
            Expr::Arrow(_, jsast::ArrowBody::Block(stmts)) => {
                for s in stmts {
                    self.scan_stmt(s);
                }
            }
            Expr::Seq(es) => {
                for e in es {
                    self.scan_expr(e);
                }
            }
            Expr::Ident(_)
            | Expr::Num(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined
            | Expr::BigInt(_)
            | Expr::Raw(_) => {}
        }
    }
}

struct TagRewriter<'a> {
    tag_map: &'a LookupMap<String, usize>,
    changed: bool,
}

impl TagRewriter<'_> {
    fn rewrite_str_if_mapped(&mut self, expr: &mut Expr) {
        if let Expr::Str(s) = expr {
            if let Some(&id) = self.tag_map.get(s.as_str()) {
                *expr = Expr::Num(id as f64);
                self.changed = true;
            }
        }
    }
}

impl VisitMut for TagRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if let Stmt::Switch(Expr::Member(obj, prop), cases) = stmt {
            if prop == "TAG" {
                self.visit_expr_mut(obj);
                for c in cases {
                    for t in c.tests_mut() {
                        if matches!(t, Expr::Str(_)) {
                            self.rewrite_str_if_mapped(t);
                        } else {
                            self.visit_expr_mut(t);
                        }
                    }
                    self.visit_stmts_mut(c.body_mut());
                }
                return;
            }
        }
        jsast::walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Object(entries) => {
                for (k, val) in entries {
                    if k == "TAG" && matches!(val, Expr::Str(_)) {
                        self.rewrite_str_if_mapped(val);
                    } else {
                        self.visit_expr_mut(val);
                    }
                }
            }
            Expr::Assign(lhs, rhs) => {
                if let jsast::AssignTarget::Member {
                    object: obj,
                    prop: k,
                } = lhs
                {
                    if k == "TAG" && matches!(rhs.as_ref(), Expr::Str(_)) {
                        self.rewrite_str_if_mapped(rhs);
                        self.visit_expr_mut(obj);
                        return;
                    }
                }
                self.visit_assign_target_mut(lhs);
                self.visit_expr_mut(rhs);
            }
            Expr::Binary(BinOp::StrictEq | BinOp::StrictNe, l, r) => {
                if let Some((obj, tag_expr)) = match_tag_eq_mut(l, r) {
                    self.rewrite_str_if_mapped(tag_expr);
                    self.visit_expr_mut(obj);
                    return;
                }
                self.visit_expr_mut(l);
                self.visit_expr_mut(r);
            }
            _ => jsast::walk_expr_mut(self, expr),
        }
    }
}

fn match_tag_eq<'a>(l: &'a Expr, r: &'a Expr) -> Option<(&'a Expr, &'a str)> {
    match (l, r) {
        (Expr::Member(obj, k), Expr::Str(s)) | (Expr::Str(s), Expr::Member(obj, k))
            if k == "TAG" =>
        {
            Some((obj.as_ref(), s.as_str()))
        }
        _ => None,
    }
}

fn match_tag_eq_mut<'a>(l: &'a mut Expr, r: &'a mut Expr) -> Option<(&'a mut Expr, &'a mut Expr)> {
    if matches!(l, Expr::Member(_, k) if k == "TAG") && matches!(r, Expr::Str(_)) {
        if let Expr::Member(obj, _) = l {
            return Some((obj.as_mut(), r));
        }
    }
    if matches!(r, Expr::Member(_, k) if k == "TAG") && matches!(l, Expr::Str(_)) {
        if let Expr::Member(obj, _) = r {
            return Some((obj.as_mut(), l));
        }
    }
    None
}

pub(super) fn scan_tags_for_cache(stmt: &Stmt) -> (Vec<String>, Vec<String>) {
    let mut scanner = TagScanner {
        candidates: LookupSet::new(),
        bad: LookupSet::new(),
        item_has_candidate: false,
    };
    scanner.scan_stmt(stmt);
    (
        scanner
            .candidates
            .into_sorted_vec()
            .into_iter()
            .map(str::to_owned)
            .collect(),
        scanner
            .bad
            .into_sorted_vec()
            .into_iter()
            .map(str::to_owned)
            .collect(),
    )
}

pub(super) fn encode_internal_tags<R: HoistRow>(
    lowered: &mut [R],
    exclusions: &ProgramExclusions,
    allow_bigint: bool,
    phase_c_cache: Option<&PhaseCAnalysesMemCache>,
) -> Vec<usize> {
    let chunks = par_chunks(lowered.len());
    let partials: Vec<(Vec<String>, Vec<String>, Vec<usize>)> = crate::par::map(&chunks, |range| {
        let mut scanner = TagScanner {
            candidates: LookupSet::new(),
            bad: LookupSet::new(),
            item_has_candidate: false,
        };
        let mut candidate_indices = Vec::new();
        for idx in range.clone() {
            if let Some(item) = lowered[idx].entry().item() {
                if let Some(scan) = item.cached_scan() {
                    if !scan.tag_candidates.is_empty() {
                        candidate_indices.push(idx);
                        for c in &scan.tag_candidates {
                            scanner.candidates.insert(c.as_str());
                        }
                    }
                    for b in &scan.tag_bad {
                        scanner.bad.insert(b.as_str());
                    }
                } else {
                    scanner.item_has_candidate = false;
                    scanner.scan_stmt(item.decl);
                    if scanner.item_has_candidate {
                        candidate_indices.push(idx);
                    }
                }
            }
        }
        (
            scanner
                .candidates
                .into_sorted_vec()
                .into_iter()
                .map(str::to_owned)
                .collect(),
            scanner
                .bad
                .into_sorted_vec()
                .into_iter()
                .map(str::to_owned)
                .collect(),
            candidate_indices,
        )
    });

    let mut candidates: BTreeSet<String> = BTreeSet::new();
    let mut bad: LookupSet<String> = LookupSet::with_capacity(
        exclusions.raw_tokens.len()
            + exclusions.raw_strings.len()
            + exclusions.boundary_variants.len()
            + 64,
    );
    for s in ["Ok", "Err", "Ready", "Pending", ""] {
        bad.insert(s.to_owned());
    }
    for s in &exclusions.raw_tokens {
        bad.insert(s.clone());
    }
    for s in &exclusions.raw_strings {
        bad.insert(s.clone());
    }
    for s in &exclusions.boundary_variants {
        bad.insert(s.clone());
    }
    let mut candidate_indices: Vec<usize> = Vec::new();
    for (part_cands, part_bad, part_idxs) in partials {
        candidates.extend(part_cands);
        for s in part_bad {
            bad.insert(s);
        }
        candidate_indices.extend(part_idxs);
    }

    let mut tag_map: LookupMap<String, usize> = LookupMap::new();
    let mut next_id = 0usize;
    for s in candidates {
        if !bad.contains(s.as_str()) {
            tag_map.insert(s, next_id);
            next_id += 1;
        }
    }
    if tag_map.is_empty() {
        return Vec::new();
    }

    let task_rows: Vec<usize> = candidate_indices
        .into_iter()
        .filter(|&i| {
            lowered[i].entry().item().is_some_and(|item| {
                item.cached_scan().is_none_or(|c| {
                    c.tag_candidates
                        .iter()
                        .any(|cand| tag_map.contains_key(cand.as_str()))
                })
            })
        })
        .collect();
    if task_rows.is_empty() {
        return Vec::new();
    }

    // Batch-probe per-row rewrite cache (`hoist_rewrites`) keyed by `(pre_stmt_hash, active
    // tag_map entries for this row's tag_candidates)` to skip cloning & walking unchanged ASTs.
    let cache_keys: Vec<Option<Hash128>> = if phase_c_cache.is_some() {
        task_rows
            .iter()
            .map(|&row_idx| {
                let item = lowered[row_idx].entry().item()?;
                let pre_hash = item.cached_stmt_hash()?;
                let scan = item.cached_scan()?;
                let mut h = Hasher128::new();
                h.write(b"mires.hoist.tag_encode.v1\0");
                h.write(&[u8::from(allow_bigint)]);
                h.write(&pre_hash.to_bytes());
                h.write(&(scan.tag_candidates.len() as u64).to_le_bytes());
                for cand in &scan.tag_candidates {
                    h.write(&(cand.len() as u64).to_le_bytes());
                    h.write(cand.as_bytes());
                    match tag_map.get(cand.as_str()) {
                        Some(&id) => {
                            h.write(&[1]);
                            h.write(&(id as u64).to_le_bytes());
                        }
                        None => h.write(&[0]),
                    }
                }
                Some(h.finish())
            })
            .collect()
    } else {
        vec![None; task_rows.len()]
    };

    let mut cached_hits: Vec<Option<Arc<CachedHoistRewrite>>> = if let Some(cache) = phase_c_cache {
        let present: Vec<Hash128> = cache_keys.iter().copied().flatten().collect();
        let mut iter = cache.get_hoist_rewrites_batch(&present).into_iter();
        cache_keys
            .iter()
            .map(|k| k.and_then(|_| iter.next().flatten()))
            .collect()
    } else {
        vec![None; task_rows.len()]
    };

    let mut changed_rows: Vec<usize> = Vec::new();
    let mut miss_tasks: Vec<(usize, (usize, Option<Hash128>))> = Vec::new();
    for (task_pos, &row_idx) in task_rows.iter().enumerate() {
        if let Some(hit) = cached_hits[task_pos].take() {
            if let Some((_, mut item)) = lowered[row_idx].entry_mut() {
                item.decl
                    .replace_with_cached_arc(Arc::clone(&hit.ast), true);
                changed_rows.push(row_idx);
                continue;
            }
        }
        miss_tasks.push((row_idx, (task_pos, cache_keys[task_pos])));
    }

    if !miss_tasks.is_empty() {
        let miss_rows: Vec<usize> = miss_tasks.iter().map(|&(row_idx, _)| row_idx).collect();
        let miss_changed: Vec<AtomicBool> = (0..miss_tasks.len())
            .map(|_| AtomicBool::new(false))
            .collect();
        type PendingHoistInsert = std::sync::Mutex<Option<(Hash128, Arc<CachedHoistRewrite>)>>;
        let pending_inserts: Vec<PendingHoistInsert> = (0..miss_tasks.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        let miss_tasks_with_pos: Vec<(usize, (usize, Option<Hash128>))> = miss_tasks
            .into_iter()
            .enumerate()
            .map(|(miss_pos, (row_idx, (_, key_opt)))| (row_idx, (miss_pos, key_opt)))
            .collect();
        par_for_each_indexed_mut(
            lowered,
            miss_tasks_with_pos,
            |_item_name, mut item, (miss_pos, key_opt)| {
                // `TagRewriter` only replaces `Expr::Str` literals with `Expr::Num` tag IDs; it
                // never introduces, removes, or renames any identifier, so `item.refs` is
                // strictly invariant.
                let changed = item.decl.edit_if_changed(|decl| {
                    let mut rewriter = TagRewriter {
                        tag_map: &tag_map,
                        changed: false,
                    };
                    rewriter.visit_stmt_mut(decl);
                    rewriter.changed
                });
                if changed {
                    miss_changed[miss_pos].store(true, Ordering::Relaxed);
                    if let (Some(key), Some(stmt_arc)) = (key_opt, item.decl.as_stmt_arc().cloned())
                    {
                        let ast = Arc::new(CachedRetainedAst::build(
                            stmt_arc,
                            allow_bigint,
                            false,
                            false,
                        ));
                        item.decl.attach_cached_ast(Arc::clone(&ast));
                        *pending_inserts[miss_pos]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) =
                            Some((key, Arc::new(CachedHoistRewrite { ast, refs: None })));
                    }
                }
            },
        );
        let mut to_cache: Vec<(Hash128, Arc<CachedHoistRewrite>)> = Vec::new();
        for (miss_pos, row_idx) in miss_rows.into_iter().enumerate() {
            if miss_changed[miss_pos].load(Ordering::Relaxed) {
                changed_rows.push(row_idx);
            }
            if let Some(ins) = pending_inserts[miss_pos]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                to_cache.push(ins);
            }
        }
        if let (Some(cache), false) = (phase_c_cache, to_cache.is_empty()) {
            cache.insert_hoist_rewrites_batch(to_cache);
        }
        changed_rows.sort_unstable();
    }
    changed_rows
}
