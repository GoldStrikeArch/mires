//! Stage 1c per-partition heap facts, erased-cast facts, and Tier A isolation probing/caching.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{PreAbi, VerifiedFunc};
use mires_object::item::AllocatorProvider;
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::semantic::ItemId;
use mires_object::object::{ItemKind, SectionId};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::partition_facts::{
    self as heap_partition_facts, PartitionHeapFacts, PARTITION_HEAP_FACTS_SCHEMA,
};
use crate::diag::Sink;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::summary::{ItemSummary, ThinFlags};
use crate::link::compile::StrProvState;
use crate::link::partition;
use crate::link::partition::cache::{
    exe_fingerprint, ErasedCastFactsKey, HeapFactsKey, HeapIsoKey, PartitionCache,
};
use crate::lower::js::ptr::cast_partition_facts::{
    self as ecast_partition_facts, PartitionErasedCastFacts, PARTITION_ERASED_CAST_FACTS_SCHEMA,
};
use crate::opt::pass_config::PassConfig;
use crate::opts::Opts;
use crate::plan::enum_repr::partition_facts::{self, PartitionReprFacts};
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::pod_flat::PodFlatPlan;

use super::keys::{
    backing_object, hash_item_kind, hash_linkage, hash_opt_abi, hash_opt_hash,
    hash_opt_synthesized, hash_opt_type_id, hash_semantic_key, hash_str, section_checksum,
};
use super::repr_probe::{
    build_stage1_funcs_into, hash_allocator_provider, specialize_enum_subset_once,
};
use super::slices::is_offered_item;
use super::summary::{valid_thin, SummaryScan};
use super::{Stage1PrebuiltState, Stage1ProgramView};

// -------------------------------------------------------------------------------------------
// Stage 1c: Cached & parallel `PartitionHeapFacts` + exact `ByteViewPlan` / `HeapPlan`
// -------------------------------------------------------------------------------------------

/// Bitset of per-partition Stage 1c miss requirements and cacheability facts.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct HeapMissFlags(u8);

impl HeapMissFlags {
    pub(super) const EMPTY: Self = Self(0);
    pub(super) const NEED_HEAP: Self = Self(1 << 0);
    pub(super) const NEED_ECAST: Self = Self(1 << 1);
    pub(super) const CACHEABLE: Self = Self(1 << 2);
    pub(super) const MENTIONS_TYPE_ID: Self = Self(1 << 3);
    pub(super) const MENTIONS_PANIC_HOOK: Self = Self(1 << 4);

    #[inline]
    pub(super) const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    #[inline]
    pub(super) fn set(&mut self, flag: Self, enabled: bool) {
        if enabled {
            self.0 |= flag.0;
        } else {
            self.0 &= !flag.0;
        }
    }
}

pub(super) struct HeapMissPartition {
    pub(super) part_idx: usize,
    pub(super) heap_key: HeapFactsKey,
    pub(super) ecast_key: ErasedCastFactsKey,
    pub(super) flags: HeapMissFlags,
    pub(super) item_names: Vec<JsName>,
}

impl HeapMissPartition {
    #[inline]
    pub(super) const fn need_heap(&self) -> bool {
        self.flags.contains(HeapMissFlags::NEED_HEAP)
    }

    #[inline]
    pub(super) const fn need_ecast(&self) -> bool {
        self.flags.contains(HeapMissFlags::NEED_ECAST)
    }

    #[inline]
    pub(super) const fn cacheable(&self) -> bool {
        self.flags.contains(HeapMissFlags::CACHEABLE)
    }

    #[inline]
    pub(super) const fn mentions_type_id(&self) -> bool {
        self.flags.contains(HeapMissFlags::MENTIONS_TYPE_ID)
    }

    #[inline]
    pub(super) const fn mentions_panic_hook(&self) -> bool {
        self.flags.contains(HeapMissFlags::MENTIONS_PANIC_HOOK)
    }
}

pub(super) struct PartitionHeapProbe {
    pub(super) hits: Vec<Option<PartitionHeapFacts>>,
    pub(super) ecast_hits: Vec<Option<PartitionErasedCastFacts>>,
    pub(super) part_keys: Vec<HeapFactsKey>,
    pub(super) miss_parts: Vec<HeapMissPartition>,
    pub(super) miss_decode_names: Vec<JsName>,
}

pub(super) fn compute_ecast_facts_key(heap_key: HeapFactsKey) -> ErasedCastFactsKey {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.ecast_facts.v1\0");
    hasher.write(&PARTITION_ERASED_CAST_FACTS_SCHEMA.to_le_bytes());
    hasher.write(&heap_key.to_bytes());
    ErasedCastFactsKey::from_hash(hasher.finish())
}

pub(super) fn heap_facts_opts_digest(opts: &Opts, std_crate_ids: &BTreeSet<u64>) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.heap_opts.v1\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&PARTITION_HEAP_FACTS_SCHEMA.to_le_bytes());
    let passes = PassConfig::from_opts(opts);
    hasher.write(&[
        u8::from(passes.is_optimized()),
        u8::from(passes.ast_dce()),
        u8::from(!passes.pod_flat()),
        u8::from(!passes.enum_repr()),
    ]);
    hasher.write(&(std_crate_ids.len() as u64).to_le_bytes());
    for &cid in std_crate_ids {
        hasher.write(&cid.to_le_bytes());
    }
    hasher.finish()
}

pub(super) struct HeapFactsProbeCtx<'a> {
    pub(super) scan: &'a SummaryScan,
    pub(super) all_custom_panic_hook_names: &'a BTreeSet<JsName>,
    pub(super) part_repr_facts: Option<&'a [PartitionReprFacts]>,
    pub(super) enum_repr: &'a EnumReprPlan,
    pub(super) pod_flat: &'a PodFlatPlan,
}

pub(super) struct HeapMissCtx<'a> {
    pub(super) dcx: &'a Sink,
    pub(super) std_crate_ids: &'a BTreeSet<u64>,
    pub(super) scan: &'a SummaryScan,
    pub(super) all_custom_panic_hook_names: &'a BTreeSet<JsName>,
    pub(super) enum_repr: &'a EnumReprPlan,
    pub(super) pod_flat: &'a PodFlatPlan,
    pub(super) opts: &'a Opts,
    pub(super) cache: Option<&'a PartitionCache>,
}

pub(super) struct TierAIsoInput<'a> {
    pub(super) reachable: &'a [JsName],
    pub(super) reachable_jir: &'a BTreeSet<JsName>,
    pub(super) byte_views: ByteViewPlan,
    pub(super) str_prov: StrProvState,
}

pub(super) fn compute_heap_facts_key(
    view: &Stage1ProgramView<'_>,
    part_idx: u32,
    heap_opts_digest: Hash128,
    ctx: &HeapFactsProbeCtx<'_>,
) -> (HeapFactsKey, bool, bool, bool, bool) {
    let table = view.table;
    let entries = view.entries;
    let reach_index = view.reach_index;
    let item_part = view.item_part;
    let pid = &view.part_ids[part_idx as usize];
    let part_items = &view.part_items[part_idx as usize];
    let opts = view.opts;
    let scan = ctx.scan;
    let all_custom_panic_hook_names = ctx.all_custom_panic_hook_names;
    let part_repr_facts = ctx.part_repr_facts.map(|all| &all[part_idx as usize]);
    let enum_repr = ctx.enum_repr;
    let pod_flat = ctx.pod_flat;
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.heap_facts.v1\0");
    hasher.write(&heap_opts_digest.to_bytes());
    hash_str(&mut hasher, &pid.crate_name);
    hasher.write(&pid.bucket.to_le_bytes());

    match part_repr_facts {
        Some(rf) => {
            hasher.write(&[1]);
            partition_facts::hash_partition_repr_slice(&mut hasher, rf, enum_repr, pod_flat);
        }
        None => hasher.write(&[0]),
    }

    let mut has_any_body = false;
    let mut all_bodies_pinned = true;
    let mut mentions_type_id = false;
    let mut mentions_panic_hook = false;
    let mut tid_seeds: Vec<JsName> = Vec::new();
    let mut ext_reach: Vec<u32> = Vec::new();
    let mut ext_non_reach: Vec<&JsName> = Vec::new();

    hasher.write(&(part_items.len() as u64).to_le_bytes());
    for &idx in part_items {
        let (name, item) = entries[idx as usize];
        let offered = is_offered_item(item, opts);
        let has_body = item.jir.has_body();
        has_any_body |= has_body;

        if all_custom_panic_hook_names.contains(name) {
            mentions_panic_hook = true;
        }
        if valid_thin(item).is_some_and(|t| t.flags.contains(ThinFlags::HAS_TYPE_ID)) {
            mentions_type_id = true;
            tid_seeds.push(name.clone());
        }

        hash_str(&mut hasher, name.as_str());
        hash_item_kind(&mut hasher, item.kind);
        hash_str(&mut hasher, &item.crate_name);
        hash_str(&mut hasher, &item.debug_path);
        hash_linkage(&mut hasher, &item.linkage);
        hash_allocator_provider(&mut hasher, item.allocator_provider);
        hasher.write(&[
            u8::from(item.dts.is_some()),
            u8::from(offered),
            u8::from(has_body),
        ]);
        match item.jir.summary() {
            Some(summary) => {
                hasher.write(&[1]);
                hash_semantic_key(&mut hasher, &summary.key);
                let sem_hash = summary.semantic_hash();
                hash_opt_hash(&mut hasher, sem_hash);
                hash_opt_abi(&mut hasher, summary.abi());
                hasher.write(&summary.class().0.to_le_bytes());
                hash_opt_type_id(&mut hasher, summary.thin().and_then(|t| t.drop_glue_ty()));
                if has_body && sem_hash.is_none() {
                    all_bodies_pinned = false;
                }
            }
            None => {
                hasher.write(&[0]);
                if has_body {
                    all_bodies_pinned = false;
                }
            }
        }
        if has_body {
            let interns_hash =
                backing_object(&item.jir).and_then(|o| section_checksum(o, SectionId::Interns));
            hash_opt_hash(&mut hasher, interns_hash);
            if interns_hash.is_none() {
                all_bodies_pinned = false;
            }
        } else {
            hash_str(&mut hasher, &item.js);
            hash_opt_synthesized(&mut hasher, item.synthesized.as_ref());
        }

        hasher.write(&(item.refs.len() as u64).to_le_bytes());
        for dep in &item.refs {
            hash_str(&mut hasher, dep.as_str());
            if all_custom_panic_hook_names.contains(dep) {
                mentions_panic_hook = true;
            }
            if let Some(&dep_idx) = reach_index.get(dep.as_str()) {
                if item_part[dep_idx as usize] != part_idx {
                    ext_reach.push(dep_idx);
                }
            } else if table.contains_key(dep) {
                ext_non_reach.push(dep);
            }
        }
    }

    // Direct external deps' identity (`crate_id`, `crate_name`, `debug_path` — NEVER `semantic_hash`)
    // so body-only edits in external crates never invalidate this partition's cached heap facts.
    ext_reach.sort_unstable();
    ext_reach.dedup();
    ext_non_reach.sort_unstable();
    ext_non_reach.dedup();
    let hash_ext_dep_meta = |hasher: &mut Hasher128, dep_name: &JsName, dep: &LinkItem| {
        hash_str(hasher, dep_name.as_str());
        hash_str(hasher, &dep.crate_name);
        hash_str(hasher, &dep.debug_path);
        match dep
            .jir
            .summary()
            .and_then(|s| s.key.item)
            .map(|id| id.definition.crate_id)
        {
            Some(cid) => {
                hasher.write(&[1]);
                hasher.write(&cid.to_le_bytes());
            }
            None => hasher.write(&[0]),
        }
    };
    hasher.write(&((ext_reach.len() + ext_non_reach.len()) as u64).to_le_bytes());
    let mut r_pos = 0usize;
    let mut nr_pos = 0usize;
    while r_pos < ext_reach.len() || nr_pos < ext_non_reach.len() {
        let take_reach = match (ext_reach.get(r_pos), ext_non_reach.get(nr_pos)) {
            (Some(&r_idx), Some(&nr_name)) => entries[r_idx as usize].0 <= nr_name,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        if take_reach {
            let (dep_name, dep) = entries[ext_reach[r_pos] as usize];
            hash_ext_dep_meta(&mut hasher, dep_name, dep);
            r_pos += 1;
        } else {
            let dep_name = ext_non_reach[nr_pos];
            if let Some(dep) = table.get(dep_name) {
                hash_ext_dep_meta(&mut hasher, dep_name, dep);
            } else {
                hash_str(&mut hasher, dep_name.as_str());
                hasher.write(&[0]);
            }
            nr_pos += 1;
        }
    }

    // TypeId folding dependencies (only hashed when this partition mentions `TypeId`).
    if mentions_type_id {
        hasher.write(&[1, u8::from(scan.flags.any_type_id())]);
        let mut zero_arg = partition::collect_zero_arg_callees(table, &tid_seeds);
        zero_arg.sort();
        zero_arg.dedup();
        hasher.write(&(zero_arg.len() as u64).to_le_bytes());
        for callee in &zero_arg {
            hash_str(&mut hasher, callee.as_str());
            if let Some(dep) = table.get(callee) {
                hash_opt_hash(
                    &mut hasher,
                    dep.jir.summary().and_then(ItemSummary::semantic_hash),
                );
                let interns_hash =
                    backing_object(&dep.jir).and_then(|o| section_checksum(o, SectionId::Interns));
                hash_opt_hash(&mut hasher, interns_hash);
            } else {
                hasher.write(&[0]);
            }
        }
    } else {
        hasher.write(&[0]);
    }

    // Unused custom panic-hook folding flag (only hashed when this partition mentions it).
    if mentions_panic_hook {
        hasher.write(&[1, u8::from(scan.flags.hook_install_reachable())]);
    } else {
        hasher.write(&[0]);
    }

    let cacheable = has_any_body && all_bodies_pinned;
    (
        HeapFactsKey::from_hash(hasher.finish()),
        has_any_body,
        cacheable,
        mentions_type_id,
        mentions_panic_hook,
    )
}

pub(super) fn probe_partition_heap_facts_s2(
    view: &Stage1ProgramView<'_>,
    std_crate_ids: &BTreeSet<u64>,
    ctx: &HeapFactsProbeCtx<'_>,
    cache: Option<&PartitionCache>,
) -> PartitionHeapProbe {
    let entries = view.entries;
    let part_ids = view.part_ids;
    let part_items = view.part_items;
    let opts = view.opts;
    let heap_opts_digest = heap_facts_opts_digest(opts, std_crate_ids);
    let part_indices: Vec<usize> = (0..part_ids.len()).collect();
    let probe_one = |p_idx: usize| {
        let (heap_key, has_any_body, cacheable, mentions_type_id, mentions_panic_hook) =
            compute_heap_facts_key(view, p_idx as u32, heap_opts_digest, ctx);
        let ecast_key = compute_ecast_facts_key(heap_key);
        let cached_heap = if cacheable {
            cache
                .and_then(|c| c.read_heap_facts(heap_key))
                .and_then(|bytes| PartitionHeapFacts::from_wire_bytes(&bytes))
        } else {
            None
        };
        let cached_ecast = if cacheable {
            cache
                .and_then(|c| c.read_erased_cast_facts(ecast_key))
                .and_then(|bytes| PartitionErasedCastFacts::from_wire_bytes(&bytes))
        } else {
            None
        };
        (
            heap_key,
            ecast_key,
            has_any_body,
            cacheable,
            mentions_type_id,
            mentions_panic_hook,
            cached_heap,
            cached_ecast,
        )
    };

    let probed = if part_indices.len() > 4 && crate::par::num_threads() > 1 {
        crate::par::map(&part_indices, |&p_idx| probe_one(p_idx))
    } else {
        part_indices.into_iter().map(probe_one).collect()
    };

    let mut hits: Vec<Option<PartitionHeapFacts>> = Vec::with_capacity(part_ids.len());
    let mut ecast_hits: Vec<Option<PartitionErasedCastFacts>> = Vec::with_capacity(part_ids.len());
    let mut part_keys: Vec<HeapFactsKey> = Vec::with_capacity(part_ids.len());
    let mut miss_parts: Vec<HeapMissPartition> = Vec::new();
    let mut miss_decode_names: Vec<JsName> = Vec::new();

    for (
        p_idx,
        (
            heap_key,
            ecast_key,
            has_any_body,
            cacheable,
            mentions_type_id,
            mentions_panic_hook,
            cached_heap,
            cached_ecast,
        ),
    ) in probed.into_iter().enumerate()
    {
        part_keys.push(heap_key);
        let need_heap = cached_heap.is_none();
        let need_ecast = cached_ecast.is_none();
        hits.push(cached_heap);
        ecast_hits.push(cached_ecast);
        if need_heap || need_ecast {
            let item_names: Vec<JsName> = part_items[p_idx]
                .iter()
                .map(|&idx| entries[idx as usize].0.clone())
                .collect();
            if has_any_body {
                for &idx in &part_items[p_idx] {
                    let (name, item) = entries[idx as usize];
                    if item.jir.has_body() && item.jir.body().is_none() {
                        miss_decode_names.push(name.clone());
                    }
                }
            }
            let mut miss_flags = HeapMissFlags::EMPTY;
            miss_flags.set(HeapMissFlags::NEED_HEAP, need_heap);
            miss_flags.set(HeapMissFlags::NEED_ECAST, need_ecast);
            miss_flags.set(HeapMissFlags::CACHEABLE, cacheable);
            miss_flags.set(HeapMissFlags::MENTIONS_TYPE_ID, mentions_type_id);
            miss_flags.set(HeapMissFlags::MENTIONS_PANIC_HOOK, mentions_panic_hook);
            miss_parts.push(HeapMissPartition {
                part_idx: p_idx,
                heap_key,
                ecast_key,
                flags: miss_flags,
                item_names,
            });
        }
    }

    PartitionHeapProbe {
        hits,
        ecast_hits,
        part_keys,
        miss_parts,
        miss_decode_names,
    }
}

pub(super) fn finish_heap_facts_with_misses(
    table: &mut BTreeMap<JsName, LinkItem>,
    mut probe: PartitionHeapProbe,
    ctx: &HeapMissCtx<'_>,
    prebuilt: &mut Stage1PrebuiltState,
) -> Option<(Vec<PartitionHeapFacts>, Vec<PartitionErasedCastFacts>)> {
    let HeapMissCtx {
        dcx,
        std_crate_ids,
        scan,
        all_custom_panic_hook_names,
        enum_repr,
        pod_flat,
        opts,
        cache,
    } = *ctx;
    let specialized_items = &mut prebuilt.specialized_items;
    let prebuilt_funcs = &mut prebuilt.prebuilt_funcs;
    let any_miss_tid = scan.flags.any_type_id()
        && probe
            .miss_parts
            .iter()
            .any(HeapMissPartition::mentions_type_id);
    let any_miss_panic_hook = !scan.flags.hook_install_reachable()
        && !all_custom_panic_hook_names.is_empty()
        && probe
            .miss_parts
            .iter()
            .any(HeapMissPartition::mentions_panic_hook);

    let tid_helpers: Vec<JsName> = crate::profile::time("thin_lto.stage1_heap.decode", || {
        let mut tid_helpers: Vec<JsName> = Vec::new();
        if any_miss_tid {
            let tid_seeds: Vec<JsName> = probe
                .miss_parts
                .iter()
                .filter(|m| m.mentions_type_id())
                .flat_map(|m| m.item_names.iter().cloned())
                .collect();
            tid_helpers = partition::collect_zero_arg_callees(table, &tid_seeds);
        }

        let mut decode_set: BTreeSet<JsName> = probe.miss_decode_names.iter().cloned().collect();
        for helper in &tid_helpers {
            if table
                .get(helper)
                .is_some_and(|it| it.jir.has_body() && it.jir.body().is_none())
            {
                decode_set.insert(helper.clone());
            }
        }
        if any_miss_panic_hook {
            for hook in all_custom_panic_hook_names {
                if table
                    .get(hook)
                    .is_some_and(|it| it.jir.has_body() && it.jir.body().is_none())
                {
                    decode_set.insert(hook.clone());
                }
            }
        }
        if !decode_set.is_empty() {
            let decode_vec: Vec<JsName> = decode_set.into_iter().collect();
            partition::decode_name_set(dcx, table, &decode_vec, opts);
        }
        tid_helpers
    });

    // Fail closed if any miss body-bearing item failed to decode.
    let decode_failed = probe.miss_parts.iter().any(|miss| {
        miss.item_names.iter().any(|name| {
            table.get(name).is_some_and(|it| {
                it.jir.has_body() && (it.jir.body().is_none() || it.jir.interns().is_none())
            })
        })
    });
    if decode_failed {
        return None;
    }

    let mut all_needed_names: Vec<JsName> = Vec::new();
    for miss in &probe.miss_parts {
        all_needed_names.extend(miss.item_names.iter().cloned());
    }
    all_needed_names.extend(tid_helpers.iter().cloned());
    if any_miss_panic_hook {
        all_needed_names.extend(all_custom_panic_hook_names.iter().cloned());
    }

    // Specialize enum repr ONCE (skipping items already specialized in Stage 1b), then build ONLY
    // missing `VerifiedFunc<PreAbi>` entries into `prebuilt_funcs` (reused by Stage 2).
    crate::profile::time("thin_lto.stage1_heap.enum_spec", || {
        specialize_enum_subset_once(table, enum_repr, &all_needed_names, specialized_items);
    });
    crate::profile::time("thin_lto.stage1_heap.build_funcs", || {
        build_stage1_funcs_into(table, &all_needed_names, opts, prebuilt_funcs);
    });

    let scanned = crate::profile::time("thin_lto.stage1_heap.scan", || {
        if any_miss_tid {
            let fold_scope: BTreeSet<JsName> = probe
                .miss_parts
                .iter()
                .filter(|m| m.mentions_type_id())
                .flat_map(|m| m.item_names.iter().cloned())
                .chain(tid_helpers.iter().cloned())
                .collect();
            crate::opt::type_id_fold::fold_const_type_id_branches(
                table,
                &fold_scope,
                prebuilt_funcs,
            );
        }

        let mut saved_hook_refs: Vec<(JsName, BTreeSet<JsName>)> = Vec::new();
        if any_miss_panic_hook {
            let folded_hooks = crate::link::compile::fold_unused_custom_panic_hook_in_funcs_for(
                table,
                all_custom_panic_hook_names,
                prebuilt_funcs,
            );
            for hook in folded_hooks {
                if let Some(item) = table.get_mut(&hook) {
                    if !item.refs.is_empty() {
                        let prev = std::mem::take(&mut item.refs);
                        saved_hook_refs.push((hook, prev));
                    }
                }
            }
        }

        let scan_one = |m_idx: usize| {
            let miss = &probe.miss_parts[m_idx];
            let heap_facts = miss.need_heap().then(|| {
                heap_partition_facts::scan_partition_heap_facts(
                    table,
                    prebuilt_funcs,
                    &miss.item_names,
                    std_crate_ids,
                    Some(pod_flat),
                )
            });
            let ecast_facts = miss.need_ecast().then(|| {
                ecast_partition_facts::scan_partition_erased_cast_facts(
                    table,
                    prebuilt_funcs,
                    &miss.item_names,
                )
            });
            (m_idx, heap_facts, ecast_facts)
        };
        let mut miss_order: Vec<usize> = (0..probe.miss_parts.len()).collect();
        let scanned = if miss_order.len() > 2 && crate::par::num_threads() > 1 {
            miss_order.sort_unstable_by_key(|&i| {
                (std::cmp::Reverse(probe.miss_parts[i].item_names.len()), i)
            });
            crate::par::map(&miss_order, |&m_idx| scan_one(m_idx))
        } else {
            miss_order.into_iter().map(scan_one).collect()
        };

        // Restore `has_custom_hook` `item.refs` so `table` S2 hashes remain invariant between
        // cold & warm.
        for (hook, prev) in saved_hook_refs {
            if let Some(item) = table.get_mut(&hook) {
                item.refs = prev;
            }
        }
        scanned
    });

    let mut to_persist_heap: Vec<(HeapFactsKey, usize)> = Vec::new();
    let mut to_persist_ecast: Vec<(ErasedCastFactsKey, usize)> = Vec::new();
    for (m_idx, heap_opt, ecast_opt) in scanned {
        let miss = &probe.miss_parts[m_idx];
        if let Some(facts) = heap_opt {
            if miss.cacheable() && cache.is_some() {
                to_persist_heap.push((miss.heap_key, miss.part_idx));
            }
            probe.hits[miss.part_idx] = Some(facts);
        }
        if let Some(facts) = ecast_opt {
            if miss.cacheable() && cache.is_some() {
                to_persist_ecast.push((miss.ecast_key, miss.part_idx));
            }
            probe.ecast_hits[miss.part_idx] = Some(facts);
        }
    }

    let all_heap_facts: Vec<PartitionHeapFacts> = probe
        .hits
        .into_iter()
        .map(|slot| slot.expect("invariant: every partition has PartitionHeapFacts"))
        .collect();
    let all_ecast_facts: Vec<PartitionErasedCastFacts> = probe
        .ecast_hits
        .into_iter()
        .map(|slot| slot.expect("invariant: every partition has PartitionErasedCastFacts"))
        .collect();

    if let Some(cache) = cache {
        persist_stage1c_facts(
            cache,
            &all_heap_facts,
            &all_ecast_facts,
            &to_persist_heap,
            &to_persist_ecast,
        );
    }

    Some((all_heap_facts, all_ecast_facts))
}

pub(super) fn persist_stage1c_facts(
    cache: &PartitionCache,
    all_heap_facts: &[PartitionHeapFacts],
    all_ecast_facts: &[PartitionErasedCastFacts],
    to_persist_heap: &[(HeapFactsKey, usize)],
    to_persist_ecast: &[(ErasedCastFactsKey, usize)],
) {
    if !to_persist_heap.is_empty() {
        crate::profile::time("thin_lto.stage1_heap.write", || {
            if to_persist_heap.len() > 2 && crate::par::num_threads() > 1 {
                let _written = crate::par::map(to_persist_heap, |&(heap_key, part_idx)| {
                    let bytes = all_heap_facts[part_idx].to_wire_bytes();
                    cache.write_heap_facts(heap_key, &bytes).is_ok()
                });
            } else {
                for &(heap_key, part_idx) in to_persist_heap {
                    let bytes = all_heap_facts[part_idx].to_wire_bytes();
                    if cache.write_heap_facts(heap_key, &bytes).is_err() {
                        // Non-fatal cache write error; next link recomputes cleanly.
                    }
                }
            }
        });
    }
    if !to_persist_ecast.is_empty() {
        crate::profile::time("thin_lto.stage1_ecast.write", || {
            if to_persist_ecast.len() > 2 && crate::par::num_threads() > 1 {
                let _written = crate::par::map(to_persist_ecast, |&(ecast_key, part_idx)| {
                    let bytes = all_ecast_facts[part_idx].to_wire_bytes();
                    cache.write_erased_cast_facts(ecast_key, &bytes).is_ok()
                });
            } else {
                for &(ecast_key, part_idx) in to_persist_ecast {
                    let bytes = all_ecast_facts[part_idx].to_wire_bytes();
                    if cache.write_erased_cast_facts(ecast_key, &bytes).is_err() {
                        // Non-fatal cache write error; next link recomputes cleanly.
                    }
                }
            }
        });
    }
}

pub(super) fn build_stage1_item_id_map(
    entries: &[(&JsName, &LinkItem)],
    prebuilt_funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> BTreeMap<ItemId, Option<JsName>> {
    let mut map: BTreeMap<ItemId, Option<JsName>> = BTreeMap::new();
    for &(name, item) in entries {
        if item.kind != ItemKind::Fn {
            continue;
        }
        if let Some(id) = item.jir.summary().and_then(|s| s.key.item) {
            map.entry(id)
                .and_modify(|slot| *slot = None)
                .or_insert_with(|| Some(name.clone()));
        }
    }
    for (name, res) in prebuilt_funcs {
        if let Ok(vf) = res {
            map.entry(vf.item)
                .and_modify(|slot| {
                    if slot.as_ref() != Some(name) {
                        *slot = None;
                    }
                })
                .or_insert_with(|| Some(name.clone()));
        }
    }
    map
}

pub(super) fn solve_stage1_erased_cast_facts_with_table(
    table: &mut BTreeMap<JsName, LinkItem>,
    all_ecast_facts: &[PartitionErasedCastFacts],
    item_id_to_name: &BTreeMap<ItemId, Option<JsName>>,
    ctx: &HeapMissCtx<'_>,
    prebuilt: &mut Stage1PrebuiltState,
) -> Option<ecast_partition_facts::ErasedCastSolveResult> {
    let HeapMissCtx {
        dcx,
        scan,
        enum_repr,
        opts,
        ..
    } = *ctx;
    let specialized_items = &mut prebuilt.specialized_items;
    let prebuilt_funcs = &mut prebuilt.prebuilt_funcs;
    let refs: Vec<&PartitionErasedCastFacts> = all_ecast_facts.iter().collect();
    ecast_partition_facts::solve_erased_cast_facts_with_loader(
        &refs,
        opts.is_optimized(),
        |id, visit| {
            let Some(Some(name)) = item_id_to_name.get(&id) else {
                return;
            };
            if !prebuilt_funcs.contains_key(name) {
                let needs_decode = table
                    .get(name)
                    .is_some_and(|it| it.jir.has_body() && it.jir.body().is_none());
                if needs_decode {
                    partition::decode_name_set(dcx, table, std::slice::from_ref(name), opts);
                }
                let ready = table
                    .get(name)
                    .is_some_and(|it| it.jir.body().is_some() && it.jir.interns().is_some());
                if !ready {
                    return;
                }
                specialize_enum_subset_once(
                    table,
                    enum_repr,
                    std::slice::from_ref(name),
                    specialized_items,
                );
                build_stage1_funcs_into(table, std::slice::from_ref(name), opts, prebuilt_funcs);
                if scan.flags.any_type_id()
                    && table.get(name).is_some_and(|it| {
                        valid_thin(it).is_some_and(|t| t.flags.contains(ThinFlags::HAS_TYPE_ID))
                    })
                {
                    let zero_arg =
                        partition::collect_zero_arg_callees(table, std::slice::from_ref(name));
                    let to_decode: Vec<JsName> = zero_arg
                        .iter()
                        .filter(|c| {
                            table
                                .get(*c)
                                .is_some_and(|it| it.jir.has_body() && it.jir.body().is_none())
                        })
                        .cloned()
                        .collect();
                    if !to_decode.is_empty() {
                        partition::decode_name_set(dcx, table, &to_decode, opts);
                    }
                    if !zero_arg.is_empty() {
                        specialize_enum_subset_once(table, enum_repr, &zero_arg, specialized_items);
                        build_stage1_funcs_into(table, &zero_arg, opts, prebuilt_funcs);
                    }
                    let mut scope: BTreeSet<JsName> = zero_arg.into_iter().collect();
                    scope.insert(name.clone());
                    crate::opt::type_id_fold::fold_const_type_id_branches(
                        table,
                        &scope,
                        prebuilt_funcs,
                    );
                }
            }
            if let (Some(Ok(vf)), Some(interns)) = (
                prebuilt_funcs.get(name),
                table.get(name).and_then(|it| it.jir.interns()),
            ) {
                visit(vf.as_func(), interns);
            }
        },
    )
}

pub(super) fn compute_heap_iso_key(
    str_prov: StrProvState,
    allocator_provider: AllocatorProvider,
    roots: &[String],
    heap_keys: &[HeapFactsKey],
) -> HeapIsoKey {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.heap_iso.v1\0");
    hasher.write(&exe_fingerprint().to_bytes());
    let str_tag = match str_prov {
        StrProvState::Primitive => 0u8,
        StrProvState::FatDecoupled => 1u8,
        StrProvState::FatObserved => 2u8,
    };
    hasher.write(&[str_tag]);
    hash_allocator_provider(&mut hasher, allocator_provider);
    let mut sorted_roots: Vec<&str> = roots.iter().map(String::as_str).collect();
    sorted_roots.sort_unstable();
    hasher.write(&(sorted_roots.len() as u64).to_le_bytes());
    for root in sorted_roots {
        hash_str(&mut hasher, root);
    }
    hasher.write(&(heap_keys.len() as u64).to_le_bytes());
    for key in heap_keys {
        hasher.write(&key.to_bytes());
    }
    HeapIsoKey::from_hash(hasher.finish())
}

pub(super) fn run_stage1_tier_a_isolation(
    table: &mut BTreeMap<JsName, LinkItem>,
    iso: TierAIsoInput<'_>,
    ctx: &HeapMissCtx<'_>,
    prebuilt: &mut Stage1PrebuiltState,
) -> Option<(bool, bool)> {
    let TierAIsoInput {
        reachable,
        reachable_jir,
        byte_views,
        str_prov,
    } = iso;
    let HeapMissCtx {
        dcx,
        scan,
        all_custom_panic_hook_names,
        enum_repr,
        pod_flat,
        opts,
        ..
    } = *ctx;
    let specialized_items = &mut prebuilt.specialized_items;
    let prebuilt_funcs = &mut prebuilt.prebuilt_funcs;
    let mut needed: BTreeSet<JsName> = reachable_jir.clone();
    for name in reachable {
        if table.get(name).is_some_and(|it| is_offered_item(it, opts)) {
            needed.insert(name.clone());
        }
    }
    if scan.flags.any_type_id() {
        let seeds: Vec<JsName> = needed.iter().cloned().collect();
        needed.extend(partition::collect_zero_arg_callees(table, &seeds));
    }
    if !scan.flags.hook_install_reachable() {
        needed.extend(all_custom_panic_hook_names.iter().cloned());
    }

    let to_decode: Vec<JsName> = needed
        .iter()
        .filter(|name| {
            table
                .get(*name)
                .is_some_and(|it| it.jir.has_body() && it.jir.body().is_none())
        })
        .cloned()
        .collect();
    if !to_decode.is_empty() {
        partition::decode_name_set(dcx, table, &to_decode, opts);
    }

    let needed_vec: Vec<JsName> = needed.iter().cloned().collect();
    specialize_enum_subset_once(table, enum_repr, &needed_vec, specialized_items);
    build_stage1_funcs_into(table, &needed_vec, opts, prebuilt_funcs);

    if scan.flags.any_type_id() {
        crate::opt::type_id_fold::fold_const_type_id_branches(table, &needed, prebuilt_funcs);
    }

    let mut saved_hook_refs: Vec<(JsName, BTreeSet<JsName>)> = Vec::new();
    if !scan.flags.hook_install_reachable() && !all_custom_panic_hook_names.is_empty() {
        let folded_hooks = crate::link::compile::fold_unused_custom_panic_hook_in_funcs_for(
            table,
            all_custom_panic_hook_names,
            prebuilt_funcs,
        );
        for hook in folded_hooks {
            if let Some(item) = table.get_mut(&hook) {
                if !item.refs.is_empty() {
                    let prev = std::mem::take(&mut item.refs);
                    saved_hook_refs.push((hook, prev));
                }
            }
        }
    }

    let empty_native_bodies = BTreeMap::new();
    let result = crate::analysis::heap::run_exact_tier_a_isolation(
        crate::analysis::heap::HeapAnalysisInput {
            table,
            funcs: prebuilt_funcs,
            native_bodies: &empty_native_bodies,
            opts,
            byte_views,
            fat_str: str_prov.is_fat(),
            string_provenance_observed: str_prov.string_observed(),
            pod_flat: Some(pod_flat),
        },
    );

    for (hook, prev) in saved_hook_refs {
        if let Some(item) = table.get_mut(&hook) {
            item.refs = prev;
        }
    }

    Some(result)
}
