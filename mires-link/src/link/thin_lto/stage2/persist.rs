//! Atomic persistence of clean ThinLTO miss partitions into the content-addressed disk cache.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_object::index_vec::IndexVec;

use crate::item::{JsName, LinkItem};
use crate::link::partition::cache::{
    CachedItem, CachedPartition, CachedSynthesizedItem, PartitionCache, PARTITION_CACHE_SCHEMA,
};
use crate::link::partition::PartIdx;

use super::{PartitionWork, ThinLtoLowerBatchOutput};

// -------------------------------------------------------------------------------------------
// Step 3d: Atomic disk cache write for clean miss partitions
// -------------------------------------------------------------------------------------------

pub(super) mod persist_gate {
    use super::super::MissMode;
    use crate::analysis::byte_views::ByteViewMode;
    use crate::analysis::heap::HeapPlan;

    /// Proof token witnessing that a ThinLTO miss batch is sound to persist to disk:
    /// Stage 1's [`HeapPlan::cache_observable`] matches post-Phase-O (ignoring `HeapPlanExt` only
    /// under all-or-nothing [`MissMode::WholeProgramB1`]), zero post-Phase-O witnesses failed,
    /// speculative string regions did not mutate global vtables/adapters, and `byte_views` /
    /// `plain_box_only` / `has_int_to_ptr` / `erased_cast` did not drift.
    #[derive(Debug)]
    pub(in super::super) struct PersistableBatch {
        _private: (),
    }

    #[derive(Clone, Copy)]
    pub(in super::super) struct PersistAnalysisSnapshot<'a> {
        pub(in super::super) heap: &'a HeapPlan,
        pub(in super::super) byte_views: ByteViewMode,
        pub(in super::super) plain_box_only: bool,
        pub(in super::super) has_int_to_ptr: bool,
    }

    pub(in super::super) struct PersistCheckInput<'a> {
        pub(in super::super) stage1: PersistAnalysisSnapshot<'a>,
        pub(in super::super) post_o: PersistAnalysisSnapshot<'a>,
        pub(in super::super) miss_mode: MissMode,
        pub(in super::super) erased_cast_changed: bool,
        pub(in super::super) str_region_speculative: bool,
        pub(in super::super) witnesses_failed: u32,
    }

    impl PersistableBatch {
        pub(in super::super) fn try_new(input: PersistCheckInput<'_>) -> Option<Self> {
            if input.str_region_speculative
                || input.witnesses_failed > 0
                || input.erased_cast_changed
                || input.stage1.byte_views != input.post_o.byte_views
                || input.stage1.plain_box_only != input.post_o.plain_box_only
                || input.stage1.has_int_to_ptr != input.post_o.has_int_to_ptr
            {
                return None;
            }
            let stage1_key = input.stage1.heap.cache_observable();
            let post_o_key = input.post_o.heap.cache_observable();
            let heap_matches = match input.miss_mode {
                MissMode::WholeProgramB1(_) => stage1_key.without_ext() == post_o_key.without_ext(),
                MissMode::Incremental => stage1_key == post_o_key,
            };
            heap_matches.then_some(Self { _private: () })
        }
    }
}

pub(super) struct PersistMissCtx<'a> {
    pub(super) cache: &'a PartitionCache,
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) partitions: &'a IndexVec<PartIdx, PartitionWork>,
    pub(super) miss_indices: &'a [PartIdx],
    pub(super) miss_out: &'a ThinLtoLowerBatchOutput,
    pub(super) part_o_witnesses: &'a BTreeMap<PartIdx, (u32, u32)>,
    pub(super) all_known_synth: &'a BTreeSet<JsName>,
}

pub(super) fn persist_clean_miss_partitions(
    _batch: persist_gate::PersistableBatch,
    ctx: &PersistMissCtx<'_>,
) {
    let PersistMissCtx {
        cache,
        table,
        partitions,
        miss_indices,
        miss_out,
        part_o_witnesses,
        all_known_synth,
    } = *ctx;
    let mut to_write: Vec<CachedPartition> = Vec::new();
    for &idx in miss_indices {
        let work = &partitions[idx];
        if work.offered_items.is_empty() {
            continue;
        }
        let abi_summary = miss_out.part_abi_summary.get(&idx);
        let abi_clones = abi_summary.map_or(&[][..], |s| s.abi_clones.as_slice());
        let declined_any = work.offered_items.iter().any(|name| {
            miss_out.declined_items.contains(name) || !miss_out.cached_items.contains_key(name)
        }) || abi_clones
            .iter()
            .any(|clone| miss_out.declined_items.contains(clone));
        if declined_any {
            continue;
        }

        let (o_rec, o_fail) = part_o_witnesses.get(&idx).copied().unwrap_or((0, 0));
        let mut part_witnesses_recorded = o_rec;
        let mut part_witnesses_failed = o_fail;
        for name in work.offered_items.iter().chain(abi_clones.iter()) {
            if let Some(&(rec, fail)) = miss_out.item_witnesses.get(name) {
                part_witnesses_recorded = part_witnesses_recorded.saturating_add(rec);
                part_witnesses_failed = part_witnesses_failed.saturating_add(fail);
            }
        }
        // Fail closed: never persist a partition with any witness failure.
        if part_witnesses_failed > 0 {
            continue;
        }

        let mut part_items: Vec<CachedItem> = Vec::with_capacity(work.offered_items.len());
        let mut synth_seeds: VecDeque<JsName> = VecDeque::new();
        let mut seen_synth: BTreeSet<JsName> = BTreeSet::new();
        for name in &work.offered_items {
            if let Some(cached_item) = miss_out.cached_items.get(name) {
                for r in &cached_item.refs {
                    if all_known_synth.contains(r) && seen_synth.insert(r.clone()) {
                        synth_seeds.push_back(r.clone());
                    }
                }
                part_items.push(cached_item.clone());
            }
            if let Some(consts) = miss_out.hoisted_consts_by_item.get(name) {
                for c in consts {
                    if seen_synth.insert(c.clone()) {
                        synth_seeds.push_back(c.clone());
                    }
                }
            }
        }

        let mut part_synth: BTreeMap<JsName, CachedSynthesizedItem> = BTreeMap::new();
        while let Some(synth_name) = synth_seeds.pop_front() {
            let Some(synth_item) = table.get(&synth_name) else {
                continue;
            };
            for r in &synth_item.refs {
                if all_known_synth.contains(r) && seen_synth.insert(r.clone()) {
                    synth_seeds.push_back(r.clone());
                }
            }
            part_synth.insert(
                synth_name.clone(),
                CachedSynthesizedItem {
                    name: synth_name,
                    kind: synth_item.kind,
                    js: synth_item.js.clone(),
                    refs: synth_item.refs.iter().cloned().collect(),
                    map: synth_item.map.clone(),
                    debug_path: synth_item.debug_path.clone(),
                },
            );
        }

        to_write.push(CachedPartition {
            schema: PARTITION_CACHE_SCHEMA,
            key: work.slice.full_key,
            items: part_items,
            uses_js_panic_error: false,
            has_non_std_str_prov_sink: false,
            direct_str_prov_demand: false,
            hoisted_consts: part_synth.into_values().collect(),
            declined_any: false,
            witnesses_recorded: part_witnesses_recorded,
            witnesses_failed: 0,
            spills_used: abi_summary.map_or(0, |s| s.spills_used),
            uses_sentinel_err: abi_summary.is_some_and(|s| s.uses_sentinel_err),
        });
    }

    if !to_write.is_empty() {
        crate::profile::time("thin_lto.cache_write", || {
            let _results = crate::par::map(&to_write, |part| cache.write_partition(part).is_ok());
        });
    }
}
