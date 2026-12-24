//! Targeted S3/S5 JIR body decoding for ThinLTO miss partitions, inline imports,
//! and CHA vtable/method targets.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_object::index_vec::IndexVec;
use mires_object::jir::summary::ItemClass;
use mires_object::object::ItemKind;

use crate::diag::Sink;
use crate::item::{JsName, LinkItem, LinkJir};
use crate::link::partition::{
    self, decode_name_set, ensure_core_and_location_decoded, is_offered_item, PartIdx,
};
use crate::opts::Opts;

use super::super::stage1::ThinLtoPlan;
use super::PartitionWork;

pub(super) struct MissDecodeSet {
    pub(super) miss_offered: Vec<JsName>,
    pub(super) import_names: BTreeSet<JsName>,
    pub(super) cha_vtable_names: BTreeSet<JsName>,
    pub(super) cha_target_methods: BTreeSet<JsName>,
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
) -> Vec<JsName> {
    if names.is_empty() {
        return Vec::new();
    }
    let scan_slice = |slice: &[JsName]| -> Vec<JsName> {
        let mut found: Vec<JsName> = Vec::new();
        for name in slice {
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
        run_whole_program_b1,
    } = *ctx;
    let load_origins = partition::needs_origins(opts);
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
        if !wave_to_decode.is_empty() {
            decode_name_set(dcx, table, &wave_to_decode, opts);
        }
        let new_deps = collect_new_jir_link_deps(table, &miss_offered[cursor..wave_end], live);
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
    let mut import_names: BTreeSet<JsName> = BTreeSet::new();
    let mut cha_vtable_names: BTreeSet<JsName> = BTreeSet::new();
    let mut extra_to_decode: BTreeSet<JsName> = BTreeSet::new();
    let mut queue_if_undecoded = |name: &JsName, item: &LinkItem| {
        if item_needs_decode(item, load_origins) && !miss_set.contains(name) {
            extra_to_decode.insert(name.clone());
        }
    };

    for &idx in miss_indices {
        let slice = &partitions[idx].slice;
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
                if let Some(mires_object::jir::semantic::BodySemantic::Standard(op)) =
                    dep_item.jir.semantic()
                {
                    if matches!(
                        op,
                        mires_object::jir::semantic::StandardOperation::VecRemove
                            | mires_object::jir::semantic::StandardOperation::VecSwapRemove
                            | mires_object::jir::semantic::StandardOperation::VecInsert
                            | mires_object::jir::semantic::StandardOperation::VecSplitOff
                    ) {
                        for hop in &dep_item.refs {
                            if let Some(hop_item) = table.get(hop) {
                                queue_if_undecoded(hop, hop_item);
                                if op == mires_object::jir::semantic::StandardOperation::VecInsert {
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
    for name in extra_miss_offered.iter() {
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
                if let Some(dg_name) = plan.drop_glue_from_summary.get(&vfact.concrete) {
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

    if opts.is_optimized() && !plan.hook_install_reachable && run_whole_program_b1 {
        for hook in &plan.unused_custom_panic_hook_names {
            if let Some(hook_item) = table.get(hook) {
                queue_if_undecoded(hook, hook_item);
            }
        }
    }

    // Bounded whole-program B1 passes (`native_types`, `FatStrRegion`, `SoaPlan`) inspect all
    // reachable vtables, statics, and drop-glues alongside offered functions.
    if run_whole_program_b1 {
        for name in reachable.iter() {
            if let Some(item) = table.get(name) {
                if matches!(item.jir, LinkJir::Encoded { .. }) {
                    queue_if_undecoded(name, item);
                }
            }
        }
    }

    // Fallback when any reachable item lacked a valid `ThinSummary`: decode reachable vtables and
    // host drop glues so `VtableIndex` / `DropGlueIndex` remain complete.
    if plan.any_missing_summary() {
        let any_miss_host = miss_offered.iter().any(|name| {
            table.get(name).is_some_and(|item| {
                item.jir
                    .summary()
                    .is_some_and(|s| s.class().contains(ItemClass::HOST))
            })
        });
        for name in reachable.iter() {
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

    let extra_vec: Vec<JsName> = extra_to_decode.into_iter().collect();
    if !extra_vec.is_empty() {
        decode_name_set(dcx, table, &extra_vec, opts);
    }

    // Collect any semantic link dependencies revealed by decoded `inline_imports` not already
    // scanned as part of `miss_set`.
    let unscanned_imports: Vec<JsName> = import_names
        .iter()
        .filter(|imp| !miss_set.contains(*imp))
        .cloned()
        .collect();
    let imp_new_deps = collect_new_jir_link_deps(table, &unscanned_imports, live);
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
    if !newly_added_offered.is_empty() {
        decode_name_set(dcx, table, &newly_added_offered, opts);
    }

    ensure_core_and_location_decoded(dcx, table, reachable, opts);

    miss_offered.sort();
    miss_offered.dedup();
    extra_miss_offered.sort();
    extra_miss_offered.dedup();
    MissDecodeSet {
        miss_offered,
        import_names,
        cha_vtable_names,
        cha_target_methods,
    }
}
