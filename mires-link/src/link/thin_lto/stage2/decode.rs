//! Targeted S3/S5 JIR body decoding for ThinLTO miss partitions, inline imports,
//! and CHA vtable/method targets.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{Body, BodySemantic, StandardOperation, VtableMethod};
use mires_object::jir::summary::ItemClass;
use mires_object::object::ItemKind;

use crate::daemon::{CachedPreAbiFn, PreAbiFuncMemCache};
use crate::diag::Sink;
use crate::item::{JsName, LinkItem, LinkJir};
use crate::link::partition::{self, decode_name_set, is_offered_item, PartIdx};
use crate::opts::Opts;

use super::super::stage1::ThinLtoPlan;
use super::{compute_pre_abi_fn_key, ObjectEnumReprHashCache, PartitionWork};

pub(super) struct MissDecodeSet {
    pub(super) miss_offered: Vec<JsName>,
    pub(super) import_names: BTreeSet<JsName>,
    pub(super) cha_vtable_names: BTreeSet<JsName>,
    pub(super) cha_target_methods: BTreeSet<JsName>,
    pub(super) pre_abi_hits: BTreeMap<JsName, Arc<CachedPreAbiFn>>,
}

// -------------------------------------------------------------------------------------------
// Step 3a: Minimal decode for miss partitions
// -------------------------------------------------------------------------------------------

pub(super) fn item_needs_decode(item: &LinkItem, load_origins: bool) -> bool {
    match &item.jir {
        LinkJir::Encoded { summary, .. } => summary.has_body(),
        LinkJir::Decoded { origins, .. } => load_origins && origins.is_none(),
        LinkJir::Synthesized | LinkJir::SummaryOnly { .. } | LinkJir::EvictedFn { .. } => false,
    }
}

/// Scans decoded JIR bodies in `names` for semantic link dependencies not yet in `live`, running
/// in parallel across chunks for large waves while preserving exact deterministic output order.
pub(super) fn collect_new_jir_link_deps(
    table: &BTreeMap<JsName, LinkItem>,
    names: &[JsName],
    live: &BTreeSet<JsName>,
    pre_abi_hits: &BTreeMap<JsName, Arc<CachedPreAbiFn>>,
) -> Vec<JsName> {
    if names.is_empty() {
        return Vec::new();
    }
    let scan_slice = |slice: &[JsName]| -> Vec<JsName> {
        let mut found: Vec<JsName> = Vec::new();
        for name in slice {
            if let Some(cached) = pre_abi_hits.get(name) {
                for dep in &cached.jir_link_deps {
                    if !live.contains(dep) && table.contains_key(dep) {
                        found.push(dep.clone());
                    }
                }
                continue;
            }
            let Some(item) = table.get(name) else {
                continue;
            };
            for dep in crate::link::collect_jir_link_dependencies(&item.jir) {
                if !live.contains(&dep) && table.contains_key(&dep) {
                    found.push(dep);
                }
            }
        }
        found
    };
    let n_threads = crate::par::num_threads();
    if names.len() > 256 && n_threads > 1 {
        let n_chunks = (n_threads * 4).clamp(1, names.len());
        let chunk_size = names.len().div_ceil(n_chunks).max(1);
        let chunks: Vec<&[JsName]> = names.chunks(chunk_size).collect();
        let per_chunk = crate::par::map(&chunks, |chunk| scan_slice(chunk));
        let total: usize = per_chunk.iter().map(Vec::len).sum();
        let mut flat = Vec::with_capacity(total);
        for mut local in per_chunk {
            flat.append(&mut local);
        }
        flat
    } else {
        scan_slice(names)
    }
}

pub(super) struct MissDecodeCtx<'a> {
    pub(super) dcx: &'a Sink,
    pub(super) partitions: &'a IndexVec<PartIdx, PartitionWork>,
    pub(super) miss_indices: &'a [PartIdx],
    pub(super) plan: &'a ThinLtoPlan,
    pub(super) opts: &'a Opts,
    pub(super) run_whole_program_b1: bool,
    pub(super) pre_abi_cache: Option<&'a PreAbiFuncMemCache>,
    pub(super) allow_skip_s3_decode: bool,
}

fn is_vec_oob_assert_semantic(semantic: BodySemantic) -> bool {
    matches!(
        semantic,
        BodySemantic::Standard(
            StandardOperation::VecRemove
                | StandardOperation::VecSwapRemove
                | StandardOperation::VecInsert
                | StandardOperation::VecSplitOff
        )
    )
}

/// Attempts to satisfy `Encoded` function items in `names` directly from `pre_abi_cache`,
/// transitioning hits into `LinkJir::EvictedFn` with their matching `Arc<Interns>` and optional
/// `OriginTable` so S3 body decoding is skipped completely.
fn filter_pre_abi_cache_hits(
    table: &mut BTreeMap<JsName, LinkItem>,
    names: Vec<JsName>,
    opts: &Opts,
    pre_abi_cache: Option<&PreAbiFuncMemCache>,
    allow_skip_s3_decode: bool,
    enum_hash_cache: &mut ObjectEnumReprHashCache<'_>,
    pre_abi_hits: &mut BTreeMap<JsName, Arc<CachedPreAbiFn>>,
) -> Vec<JsName> {
    let Some(cache) = pre_abi_cache.filter(|_| allow_skip_s3_decode) else {
        return names;
    };
    let mut still_to_decode = Vec::with_capacity(names.len());
    for name in names {
        let Some(item) = table.get(&name) else {
            continue;
        };
        if !matches!(item.jir, LinkJir::Encoded { .. }) {
            still_to_decode.push(name);
            continue;
        }
        let Some(key) = compute_pre_abi_fn_key(item, opts, enum_hash_cache) else {
            still_to_decode.push(name);
            continue;
        };
        let Some(cached) = cache.get(key) else {
            still_to_decode.push(name);
            continue;
        };
        if key.requires_origins() && cached.origins.is_none() {
            still_to_decode.push(name);
            continue;
        }
        if is_vec_oob_assert_semantic(cached.base_header.semantic) {
            still_to_decode.push(name);
            continue;
        }
        let item = table
            .get_mut(&name)
            .expect("invariant: item present after immutable lookup");
        let prev = std::mem::take(&mut item.jir);
        let LinkJir::Encoded {
            summary, object, ..
        } = prev
        else {
            unreachable!("checked LinkJir::Encoded above");
        };
        item.jir = LinkJir::EvictedFn {
            summary,
            object,
            linked_interns: Some(Arc::clone(&cached.interns)),
            header: Box::new(cached.base_header.clone()),
            origins: cached.origins.as_ref().map(|o| Box::new((**o).clone())),
        };
        pre_abi_hits.insert(name, cached);
    }
    still_to_decode
}

fn ensure_core_and_location_decoded_preserving_evicted(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
) {
    let load_origins = partition::needs_origins(opts);
    let mut saw_core = reachable.iter().any(|name| {
        table
            .get(name)
            .is_some_and(|item| item.crate_name == "core" && item.jir.has_body_or_header())
    });
    let mut needed: Vec<JsName> = Vec::new();
    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        if !item.jir.has_body() || matches!(item.jir, LinkJir::EvictedFn { .. }) {
            continue;
        }
        if !item_needs_decode(item, load_origins) {
            continue;
        }
        if item.crate_name == "core" && !saw_core {
            saw_core = true;
            needed.push(name.clone());
        } else if item.debug_path.contains("Location::caller") || item.linkage.is_exported() {
            needed.push(name.clone());
        }
    }
    if !needed.is_empty() {
        decode_name_set(dcx, table, &needed, opts);
    }
}

struct ExtraMissDecodeTargets {
    import_names: BTreeSet<JsName>,
    cha_vtable_names: BTreeSet<JsName>,
    cha_target_methods: BTreeSet<JsName>,
    extra_to_decode: BTreeSet<JsName>,
}

fn collect_miss_partition_extra_decode_targets(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    miss_offered: &[JsName],
    miss_set: &BTreeSet<JsName>,
    extra_miss_offered: &[JsName],
    ctx: &MissDecodeCtx<'_>,
    load_origins: bool,
) -> ExtraMissDecodeTargets {
    let mut import_names: BTreeSet<JsName> = BTreeSet::new();
    let mut cha_vtable_names: BTreeSet<JsName> = BTreeSet::new();
    let mut extra_to_decode: BTreeSet<JsName> = BTreeSet::new();
    let mut queue_if_undecoded = |name: &JsName, item: &LinkItem| {
        if item_needs_decode(item, load_origins) && !miss_set.contains(name) {
            extra_to_decode.insert(name.clone());
        }
    };

    for &idx in ctx.miss_indices {
        let slice = &ctx.partitions[idx].slice;
        for imp in &slice.inline_imports {
            if let Some(imp_item) = table.get(imp) {
                import_names.insert(imp.clone());
                queue_if_undecoded(imp, imp_item);
                for dep in &imp_item.refs {
                    if let Some(dep_item) = table.get(dep) {
                        queue_if_undecoded(dep, dep_item);
                    }
                }
            }
        }
        for dep in &slice.external_deps {
            if let Some(dep_item) = table.get(dep) {
                queue_if_undecoded(dep, dep_item);
                // Decode `Vec::{remove,swap_remove,insert,split_off}` cold `assert_failed`
                // helpers (and `insert_mut` for `VecInsert`) so `VecOobAssertIndex` stays
                // identical across ThinLTO partitions and monolithic links.
                if let Some(BodySemantic::Standard(op)) = dep_item.jir.semantic() {
                    if matches!(
                        op,
                        StandardOperation::VecRemove
                            | StandardOperation::VecSwapRemove
                            | StandardOperation::VecInsert
                            | StandardOperation::VecSplitOff
                    ) {
                        for hop in &dep_item.refs {
                            if let Some(hop_item) = table.get(hop) {
                                queue_if_undecoded(hop, hop_item);
                                if op == StandardOperation::VecInsert {
                                    for hop2 in &hop_item.refs {
                                        if let Some(hop2_item) = table.get(hop2) {
                                            queue_if_undecoded(hop2, hop2_item);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for target in slice.relevant_cha.values() {
            let Some((vtables, _)) = target.vtables() else {
                continue;
            };
            for vtable_name in vtables {
                if let Some(vt_item) = table.get(vtable_name) {
                    cha_vtable_names.insert(vtable_name.clone());
                    queue_if_undecoded(vtable_name, vt_item);
                }
            }
        }
    }
    for name in extra_miss_offered {
        if let Some(item) = table.get(name) {
            for dep in &item.refs {
                if let Some(dep_item) = table.get(dep) {
                    queue_if_undecoded(dep, dep_item);
                }
            }
        }
    }

    // Collect CHA method targets from S2 `ThinVtableFact` without waiting for vtable decoding,
    // plus their direct `refs` so `ItemEntry::standard` stays populated for `fmt_kernel` even
    // after CHA devirtualization.
    let mut cha_target_methods: BTreeSet<JsName> = BTreeSet::new();
    for vtable_name in &cha_vtable_names {
        if let Some(vtable_item) = table.get(vtable_name) {
            if let Some(vfact) = vtable_item
                .jir
                .summary()
                .and_then(|s| s.thin())
                .and_then(|t| t.as_vtable())
            {
                for method in vfact.methods.iter().flatten() {
                    if let Some(method_item) = table.get(method) {
                        cha_target_methods.insert(method.clone());
                        queue_if_undecoded(method, method_item);
                        for dep in &method_item.refs {
                            if let Some(dep_item) = table.get(dep) {
                                queue_if_undecoded(dep, dep_item);
                            }
                        }
                    }
                }
                if let Some(dg_name) = ctx.plan.drop_glue_from_summary.get(&vfact.concrete) {
                    if let Some(dg_item) = table.get(dg_name) {
                        cha_target_methods.insert(dg_name.clone());
                        queue_if_undecoded(dg_name, dg_item);
                        for dep in &dg_item.refs {
                            if let Some(dep_item) = table.get(dep) {
                                queue_if_undecoded(dep, dep_item);
                            }
                        }
                    }
                }
            }
        }
    }

    if ctx.opts.is_optimized() && !ctx.plan.hook_install_reachable && ctx.run_whole_program_b1 {
        for hook in &ctx.plan.unused_custom_panic_hook_names {
            if let Some(hook_item) = table.get(hook) {
                queue_if_undecoded(hook, hook_item);
            }
        }
    }

    // Under partition-only `native_string` optimization (`release-fast`), `fmt_kernel::dyn_write`
    // checks `vtable.interns` for `<&mut W as fmt::Write>::write_fmt` vtables to prove `W` is
    // `String` or `dyn fmt::Write`. Decode those 0–2 vtables so cold and warm builds agree 100%.
    if !ctx.run_whole_program_b1
        && ctx.opts.is_optimized()
        && ctx.plan.heap.native_string_enabled()
        && !ctx.plan.fat_str()
    {
        for name in reachable {
            let Some(item) = table.get(name) else {
                continue;
            };
            if item.kind != ItemKind::Vtable {
                continue;
            }
            let Some(vfact) = item
                .jir
                .summary()
                .and_then(|s| s.thin())
                .filter(|t| t.is_current_format())
                .and_then(|t| t.as_vtable())
            else {
                continue;
            };
            let has_mut_ref_write_fmt = vfact.methods.iter().flatten().any(|m| {
                table.get(m).is_some_and(|m_item| {
                    matches!(
                        m_item.debug_path.as_str(),
                        "<&mut W as core::fmt::Write>::write_fmt"
                            | "<&mut W as std::fmt::Write>::write_fmt"
                            | "<&mut W as fmt::Write>::write_fmt"
                    )
                })
            });
            if has_mut_ref_write_fmt {
                queue_if_undecoded(name, item);
            }
        }
    }

    // Bounded whole-program B1 passes (`native_types`, `FatStrRegion`, `SoaPlan`) inspect all
    // reachable vtables, statics, and drop-glues alongside offered functions.
    if ctx.run_whole_program_b1 {
        for name in reachable {
            if let Some(item) = table.get(name) {
                if matches!(item.jir, LinkJir::Encoded { .. }) {
                    queue_if_undecoded(name, item);
                }
            }
        }
    }

    // Fallback when any reachable item lacked a valid `ThinSummary`: decode reachable vtables and
    // host drop glues so `VtableIndex` / `DropGlueIndex` remain complete.
    if ctx.plan.any_missing_summary() {
        let any_miss_host = miss_offered.iter().any(|name| {
            table.get(name).is_some_and(|item| {
                item.jir
                    .summary()
                    .is_some_and(|s| s.class().contains(ItemClass::HOST))
            })
        });
        for name in reachable {
            let Some(item) = table.get(name) else {
                continue;
            };
            if item.kind == ItemKind::Vtable
                || (any_miss_host && item.debug_path.contains("drop_in_place"))
            {
                queue_if_undecoded(name, item);
            }
        }
    }

    ExtraMissDecodeTargets {
        import_names,
        cha_vtable_names,
        cha_target_methods,
        extra_to_decode,
    }
}

pub(super) fn decode_for_miss_partitions(
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &mut Vec<JsName>,
    live: &mut BTreeSet<JsName>,
    extra_miss_offered: &mut Vec<JsName>,
    ctx: &MissDecodeCtx<'_>,
) -> MissDecodeSet {
    let MissDecodeCtx {
        dcx,
        partitions,
        miss_indices,
        plan,
        opts,
        pre_abi_cache,
        allow_skip_s3_decode,
        ..
    } = *ctx;
    let load_origins = partition::needs_origins(opts);
    let mut enum_hash_cache = ObjectEnumReprHashCache::new(&plan.enum_repr);
    let mut pre_abi_hits: BTreeMap<JsName, Arc<CachedPreAbiFn>> = BTreeMap::new();
    let mut miss_offered: Vec<JsName> = Vec::new();
    let mut miss_set: BTreeSet<JsName> = BTreeSet::new();
    for &idx in miss_indices {
        for name in &partitions[idx].offered_items {
            if miss_set.insert(name.clone()) {
                miss_offered.push(name.clone());
            }
        }
    }
    for name in extra_miss_offered.iter() {
        if miss_set.insert(name.clone()) {
            miss_offered.push(name.clone());
        }
    }

    // 1. Decode `miss_offered` to fixpoint so semantic JIR link dependencies enter `reachable`.
    let mut cursor = 0usize;
    while cursor < miss_offered.len() {
        let wave_end = miss_offered.len();
        let wave_to_decode: Vec<JsName> = miss_offered[cursor..wave_end]
            .iter()
            .filter(|name| {
                table
                    .get(*name)
                    .is_some_and(|item| item_needs_decode(item, load_origins))
            })
            .cloned()
            .collect();
        let wave_to_decode = filter_pre_abi_cache_hits(
            table,
            wave_to_decode,
            opts,
            pre_abi_cache,
            allow_skip_s3_decode,
            &mut enum_hash_cache,
            &mut pre_abi_hits,
        );
        if !wave_to_decode.is_empty() {
            decode_name_set(dcx, table, &wave_to_decode, opts);
        }
        let new_deps =
            collect_new_jir_link_deps(table, &miss_offered[cursor..wave_end], live, &pre_abi_hits);
        let mut s2_queue: VecDeque<JsName> = VecDeque::new();
        for dep in new_deps {
            if live.insert(dep.clone()) {
                reachable.push(dep.clone());
                s2_queue.push_back(dep);
            }
        }
        while let Some(dep) = s2_queue.pop_front() {
            if let Some(item) = table.get(&dep) {
                if is_offered_item(item, opts) && miss_set.insert(dep.clone()) {
                    miss_offered.push(dep.clone());
                    extra_miss_offered.push(dep.clone());
                }
                for next in &item.refs {
                    if table.contains_key(next) && live.insert(next.clone()) {
                        reachable.push(next.clone());
                        s2_queue.push_back(next.clone());
                    }
                }
            }
        }
        cursor = wave_end;
    }

    // 2. Collect inline imports, external deps, direct refs of inline imports, and relevant CHA
    //    vtables + their target methods, queueing only undecoded items into `extra_to_decode`.
    let ExtraMissDecodeTargets {
        import_names,
        cha_vtable_names,
        mut cha_target_methods,
        extra_to_decode,
    } = collect_miss_partition_extra_decode_targets(
        table,
        reachable,
        &miss_offered,
        &miss_set,
        extra_miss_offered,
        ctx,
        load_origins,
    );

    let extra_vec: Vec<JsName> = extra_to_decode.into_iter().collect();
    let extra_vec = filter_pre_abi_cache_hits(
        table,
        extra_vec,
        opts,
        pre_abi_cache,
        allow_skip_s3_decode,
        &mut enum_hash_cache,
        &mut pre_abi_hits,
    );
    if !extra_vec.is_empty() {
        decode_name_set(dcx, table, &extra_vec, opts);
    }

    // Wave 2a: Now that `external_deps` and `inline_imports` have been decoded (including warm
    // `PartitionOnly` builds where `alloc` hit cache and `dep_item` started as `LinkJir::Encoded`
    // with `semantic() == None`), queue `Vec::{remove,swap_remove,insert,split_off}` cold
    // `assert_failed` / `insert_mut` helper hops so `VecOobAssertIndex` stays identical between
    // warm and cold builds.
    decode_vec_oob_assert_hops(
        dcx,
        table,
        partitions,
        miss_indices,
        extra_miss_offered,
        opts,
        load_origins,
    );

    // Now that `cha_vtable_names` are decoded, ensure every `VtableMethod::Method` and
    // `drop_in_place` target actually named in each decoded `Body::Vtable` is in
    // `cha_target_methods` and decoded (including targets not matched by `drop_glue_from_summary`
    // or vtables lacking `ThinVtableFact`) so `built_funcs` is 100% identical across cold vs.
    // warm `PartitionOnly` builds.
    let mut extra_cha_to_decode: BTreeSet<JsName> = BTreeSet::new();
    for vtable_name in &cha_vtable_names {
        let Some(vt_item) = table.get(vtable_name) else {
            continue;
        };
        let (Some(vt_body), Some(vt_interns)) = (
            vt_item.jir.body().and_then(Body::as_vtable),
            vt_item.jir.interns(),
        ) else {
            continue;
        };
        let mut queue_cha_target = |sym_id| {
            let Some(sym) = vt_interns.str(sym_id) else {
                return;
            };
            let Some(target_item) = table.get(sym) else {
                return;
            };
            let target_name = target_item.name.clone();
            if cha_target_methods.insert(target_name.clone()) {
                if item_needs_decode(target_item, load_origins) && !miss_set.contains(&target_name)
                {
                    extra_cha_to_decode.insert(target_name);
                }
                for dep in &target_item.refs {
                    if let Some(dep_item) = table.get(dep) {
                        if item_needs_decode(dep_item, load_origins) && !miss_set.contains(dep) {
                            extra_cha_to_decode.insert(dep.clone());
                        }
                    }
                }
            }
        };
        for method in &vt_body.methods {
            if let VtableMethod::Method(target) = method {
                queue_cha_target(target.link_name);
            }
        }
        if let Some(drop_ref) = vt_body.drop_in_place {
            queue_cha_target(drop_ref.link_name);
        }
    }
    if !extra_cha_to_decode.is_empty() {
        let cha_extra_vec: Vec<JsName> = extra_cha_to_decode.into_iter().collect();
        let cha_extra_vec = filter_pre_abi_cache_hits(
            table,
            cha_extra_vec,
            opts,
            pre_abi_cache,
            allow_skip_s3_decode,
            &mut enum_hash_cache,
            &mut pre_abi_hits,
        );
        if !cha_extra_vec.is_empty() {
            decode_name_set(dcx, table, &cha_extra_vec, opts);
        }
    }

    // Collect any semantic link dependencies revealed by decoded `inline_imports` not already
    // scanned as part of `miss_set`.
    let unscanned_imports: Vec<JsName> = import_names
        .iter()
        .filter(|imp| !miss_set.contains(*imp))
        .cloned()
        .collect();
    let imp_new_deps = collect_new_jir_link_deps(table, &unscanned_imports, live, &pre_abi_hits);
    let mut imp_deps_queue: VecDeque<JsName> = VecDeque::new();
    for dep in imp_new_deps {
        if live.insert(dep.clone()) {
            reachable.push(dep.clone());
            imp_deps_queue.push_back(dep);
        }
    }
    let mut newly_added_offered: Vec<JsName> = Vec::new();
    while let Some(dep) = imp_deps_queue.pop_front() {
        if let Some(item) = table.get(&dep) {
            if is_offered_item(item, opts) && miss_set.insert(dep.clone()) {
                miss_offered.push(dep.clone());
                extra_miss_offered.push(dep.clone());
                newly_added_offered.push(dep.clone());
            }
            for next in &item.refs {
                if table.contains_key(next) && live.insert(next.clone()) {
                    reachable.push(next.clone());
                    imp_deps_queue.push_back(next.clone());
                }
            }
        }
    }
    let newly_added_offered = filter_pre_abi_cache_hits(
        table,
        newly_added_offered,
        opts,
        pre_abi_cache,
        allow_skip_s3_decode,
        &mut enum_hash_cache,
        &mut pre_abi_hits,
    );
    if !newly_added_offered.is_empty() {
        decode_name_set(dcx, table, &newly_added_offered, opts);
    }

    ensure_core_and_location_decoded_preserving_evicted(dcx, table, reachable, opts);

    miss_offered.sort();
    miss_offered.dedup();
    extra_miss_offered.sort();
    extra_miss_offered.dedup();
    MissDecodeSet {
        miss_offered,
        import_names,
        cha_vtable_names,
        cha_target_methods,
        pre_abi_hits,
    }
}

fn decode_vec_oob_assert_hops(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    partitions: &IndexVec<PartIdx, PartitionWork>,
    miss_indices: &[PartIdx],
    extra_miss_offered: &[JsName],
    opts: &Opts,
    load_origins: bool,
) {
    let mut vec_oob_to_decode: BTreeSet<JsName> = BTreeSet::new();
    let mut queue_vec_oob_hops = |dep: &JsName| {
        let Some(dep_item) = table.get(dep) else {
            return;
        };
        let Some(BodySemantic::Standard(op)) = dep_item.jir.semantic() else {
            return;
        };
        if !is_vec_oob_assert_semantic(BodySemantic::Standard(op)) {
            return;
        }
        for hop in &dep_item.refs {
            if let Some(hop_item) = table.get(hop) {
                // Only decode still-`Encoded`/needs-origins hops here; any `LinkJir::EvictedFn`
                // hop is undone cleanly by `undo_evicted_vec_oob_helpers` right after (which
                // clears stale `linked_interns`/`specialized_items`/`prebuilt_funcs` before decode).
                if item_needs_decode(hop_item, load_origins) {
                    vec_oob_to_decode.insert(hop.clone());
                }
                if op == StandardOperation::VecInsert {
                    for hop2 in &hop_item.refs {
                        if let Some(hop2_item) = table.get(hop2) {
                            if item_needs_decode(hop2_item, load_origins) {
                                vec_oob_to_decode.insert(hop2.clone());
                            }
                        }
                    }
                }
            }
        }
    };
    for &idx in miss_indices {
        let slice = &partitions[idx].slice;
        for dep in slice
            .external_deps
            .iter()
            .chain(slice.inline_imports.iter())
        {
            queue_vec_oob_hops(dep);
        }
    }
    for name in extra_miss_offered {
        if let Some(item) = table.get(name) {
            for dep in &item.refs {
                queue_vec_oob_hops(dep);
            }
        }
    }
    if !vec_oob_to_decode.is_empty() {
        let vec_oob_vec: Vec<JsName> = vec_oob_to_decode.into_iter().collect();
        decode_name_set(dcx, table, &vec_oob_vec, opts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;

    use mires_object::index_vec::{Idx, IndexVec};
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::hash::Hash128;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, DefinitionId, FnBody, InlineHint, ItemId,
        Local, LocalRole, Signature, StandardOperation, Terminator, TypeId,
    };
    use mires_object::jir::types::{IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
    use mires_object::object::{ItemKind, Linkage};
    use mires_object::opts::Profile;

    use crate::item::read_object;
    use crate::link::partition::cache::FullKey;
    use crate::link::partition::PartitionId;
    use crate::link::thin_lto::stage1::{
        GlobalDecisionFlags, ThinLtoB1Plan, ThinLtoPartitionSlice, ThinLtoPlan,
    };

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end warm-Encoded PartitionOnly decode test constructs 6-item JIR object fixture"
    )]
    fn warm_encoded_vec_dep_decodes_assert_failed_and_insert_mut() {
        const USIZE_TY: TypeId = TypeId(1);
        const NEVER_TY: TypeId = TypeId(2);
        const UNIT_TY: TypeId = TypeId(3);

        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: USIZE_TY,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(USIZE_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: NEVER_TY,
            name: None,
            kind: TypeKind::Never,
            layout: LayoutFacts::sized(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(NEVER_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: UNIT_TY,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(UNIT_TY),
        });

        let mk_fn_item = |ins: &mut Interns,
                          name: &str,
                          crate_name: &str,
                          hash: u64,
                          semantic: BodySemantic,
                          args: Vec<TypeId>,
                          result: TypeId,
                          refs: &[&str]|
         -> JsItem {
            let debug_path = format!("{crate_name}::{name}");
            let path = ins.intern_str(&debug_path);
            let id = ItemId {
                definition: DefinitionId {
                    crate_id: if crate_name == "alloc" { 2 } else { 10 },
                    local_hash: hash,
                },
                instantiation: 0,
            };
            let mut locals = IndexVec::new();
            locals.push(Local {
                role: LocalRole::Return,
                ty: result,
            });
            for &arg_ty in &args {
                locals.push(Local {
                    role: LocalRole::Argument,
                    ty: arg_ty,
                });
            }
            let local_origins: IndexVec<_, _> = (0..locals.len()).map(|_| OriginId(0)).collect();
            let body = Body::Function(FnBody {
                item: id,
                signature: Signature {
                    arguments: args.clone(),
                    result,
                    abi: AbiSignature {
                        parameters: args.len() as u16,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
                semantic,
                locals,
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
            });
            let origins = OriginTable {
                origins: IndexVec::from(vec![Origin {
                    kind: OriginKind::Terminator,
                    source: None,
                    local_name: None,
                    inline_stack: Vec::new(),
                }]),
                statements: Vec::new(),
                terminators: IndexVec::from(vec![OriginId(0)]),
                locals: local_origins,
                item_path: path,
                root: None,
            };
            JsItem::new_jir(
                JsName::new(name.to_owned()),
                ItemKind::Fn,
                refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
                Vec::new(),
                Linkage::internal(),
                debug_path,
                JsItemPayload::encoded(JirItem { body, origins }),
            )
        };

        let items = vec![
            mk_fn_item(
                &mut interns,
                "assert_failed_remove$h1",
                "alloc",
                1,
                BodySemantic::Ordinary,
                vec![USIZE_TY, USIZE_TY],
                NEVER_TY,
                &[],
            ),
            mk_fn_item(
                &mut interns,
                "vec_remove$h1",
                "alloc",
                2,
                BodySemantic::Standard(StandardOperation::VecRemove),
                vec![USIZE_TY],
                UNIT_TY,
                &["assert_failed_remove$h1"],
            ),
            mk_fn_item(
                &mut interns,
                "assert_failed_insert$h1",
                "alloc",
                3,
                BodySemantic::Ordinary,
                vec![USIZE_TY, USIZE_TY],
                NEVER_TY,
                &[],
            ),
            mk_fn_item(
                &mut interns,
                "vec_insert_mut$h1",
                "alloc",
                4,
                BodySemantic::Ordinary,
                vec![USIZE_TY],
                UNIT_TY,
                &["assert_failed_insert$h1"],
            ),
            mk_fn_item(
                &mut interns,
                "vec_insert$h1",
                "alloc",
                5,
                BodySemantic::Standard(StandardOperation::VecInsert),
                vec![USIZE_TY],
                UNIT_TY,
                &["vec_insert_mut$h1"],
            ),
            mk_fn_item(
                &mut interns,
                "user_caller$h1",
                "app",
                6,
                BodySemantic::Ordinary,
                vec![USIZE_TY],
                UNIT_TY,
                &["vec_remove$h1", "vec_insert$h1"],
            ),
        ];

        let bytes = write_object(
            &items,
            "test_vec_oob",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );

        let decoded = read_object(&bytes)
            .expect("read test object")
            .expect("valid test object");
        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for item in decoded.items {
            table.insert(item.name.clone(), item);
        }

        // Every item starts `LinkJir::Encoded` (simulating a warm `PartitionOnly` build where
        // `alloc` hit its partition cache and was never decoded in Stage 1).
        assert!(
            table
                .values()
                .all(|it| matches!(it.jir, LinkJir::Encoded { .. })),
            "all items must start Encoded before decode_for_miss_partitions"
        );
        assert!(table["vec_remove$h1"].jir.semantic().is_none());
        assert!(table["vec_insert$h1"].jir.semantic().is_none());

        let user_name = JsName::new("user_caller$h1".to_owned());
        let vec_remove_name = JsName::new("vec_remove$h1".to_owned());
        let vec_insert_name = JsName::new("vec_insert$h1".to_owned());
        let mut partitions = IndexVec::new();
        partitions.push(PartitionWork {
            slice: ThinLtoPartitionSlice {
                partition: PartitionId {
                    crate_name: "app".to_owned(),
                    bucket: 0,
                },
                items: vec![user_name.clone()],
                inline_imports: BTreeSet::new(),
                imported_sole_callers: BTreeMap::new(),
                external_deps: BTreeSet::from([vec_remove_name, vec_insert_name]),
                relevant_cha: BTreeMap::new(),
                local_only_callees: BTreeSet::new(),
                narrow_key: FullKey::from_hash(Hash128::of(b"narrow")),
                full_key: FullKey::from_hash(Hash128::of(b"full")),
            },
            offered_items: vec![user_name],
        });

        let plan = ThinLtoPlan {
            partitions: BTreeMap::new(),
            slices: BTreeMap::new(),
            str_prov: crate::link::compile::StrProvState::Primitive,
            global_flags: GlobalDecisionFlags::default(),
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            heap: crate::analysis::heap::HeapPlan::default(),
            enum_repr: crate::plan::enum_repr::EnumReprPlan::default(),
            pod_flat: crate::plan::pod_flat::PodFlatPlan::default(),
            erased_cast_facts: None,
            had_disqualified_erased_adt_candidate: false,
            hook_install_reachable: false,
            unused_custom_panic_hook_names: BTreeSet::new(),
            allocator_provider: Default::default(),
            part_heap_facts: None,
            heap_iso_override: None,
            prebuilt_funcs: BTreeMap::new(),
            specialized_items: BTreeSet::new(),
            stage1_pre_abi_hits: BTreeMap::new(),
            b1_plan: ThinLtoB1Plan::PartitionOnly,
            host_str_mode: crate::link::compile::LaneHostStrMode::Off,
            cha_targets: BTreeMap::new(),
            vtables_from_summary: BTreeMap::new(),
            drop_glue_from_summary: BTreeMap::new(),
            sole_callers: BTreeMap::new(),
            spill_prefix: "$s".to_owned(),
            sentinel_err: JsName::new("$err".to_owned()),
        };

        let opts = Opts::for_profile(Profile::ReleaseFast);
        let dcx = Sink::new();
        let mut reachable: Vec<JsName> = table.keys().cloned().collect();
        let mut live: BTreeSet<JsName> = reachable.iter().cloned().collect();
        let mut extra_miss_offered: Vec<JsName> = Vec::new();
        let miss_indices = [PartIdx::new(0)];

        decode_for_miss_partitions(
            &mut table,
            &mut reachable,
            &mut live,
            &mut extra_miss_offered,
            &MissDecodeCtx {
                dcx: &dcx,
                partitions: &partitions,
                miss_indices: &miss_indices,
                plan: &plan,
                opts: &opts,
                run_whole_program_b1: false,
                pre_abi_cache: None,
                allow_skip_s3_decode: false,
            },
        );

        assert!(
            matches!(table["vec_remove$h1"].jir, LinkJir::Decoded { .. }),
            "vec_remove must be decoded"
        );
        assert!(
            matches!(
                table["assert_failed_remove$h1"].jir,
                LinkJir::Decoded { .. }
            ),
            "warm Encoded Vec::remove dep must decode its 1-hop assert_failed helper"
        );
        assert!(
            matches!(table["vec_insert$h1"].jir, LinkJir::Decoded { .. }),
            "vec_insert must be decoded"
        );
        assert!(
            matches!(table["vec_insert_mut$h1"].jir, LinkJir::Decoded { .. }),
            "warm Encoded Vec::insert dep must decode its 1-hop insert_mut helper"
        );
        assert!(
            matches!(
                table["assert_failed_insert$h1"].jir,
                LinkJir::Decoded { .. }
            ),
            "warm Encoded Vec::insert dep must decode its 2-hop assert_failed helper"
        );
    }
}
