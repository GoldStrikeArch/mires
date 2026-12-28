//! Atomic persistence of clean ThinLTO miss partitions into the content-addressed disk cache.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_object::index_vec::IndexVec;

use crate::item::{JsName, LinkItem};
use crate::link::compile::InstalledStrRegion;
use crate::link::partition::cache::{
    CachedHostStrMode, CachedItem, CachedPartition, CachedSynthesizedItem, ItemLexFacts,
    PartitionCache, ProgramB1Key, ProgramB1Meta, PARTITION_CACHE_SCHEMA,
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
    /// - Zero post-Phase-O witnesses failed (required in all modes).
    /// - Under all-or-nothing [`MissMode::WholeProgramB1`], every `.part` is keyed on
    ///   `(program_b1_key, b1_state_digest)` and gated atomically by `ProgramB1Meta`, which
    ///   persists and restores the finalized post-O `host_str_mode`, `byte_views`, and
    ///   [`crate::analysis::heap::HeapB1FacadeSnapshot`].
    /// - Under [`MissMode::Incremental`], Stage 1's [`HeapPlan::cache_observable`] matches
    ///   post-Phase-O, no speculative string region is active, and `byte_views` /
    ///   `plain_box_only` / `has_int_to_ptr` / `erased_cast` did not drift.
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
            if input.witnesses_failed > 0 {
                return None;
            }
            // Under all-or-nothing `WholeProgramB1`, every `.part` is keyed on
            // `(program_b1_key, b1_state_digest)` and gated atomically by `ProgramB1Meta` (which
            // persists and restores the complete post-O `host_str_mode`, `byte_views`, and
            // `HeapB1FacadeSnapshot`), so deterministic post-O B1 upgrades (`utf16_str`,
            // `str_region`, `post_o_heap`, `erased_cast`, `byte_views`) are sound to persist.
            if input.miss_mode.is_whole_program() {
                return Some(Self { _private: () });
            }
            if input.str_region_speculative
                || input.erased_cast_changed
                || input.stage1.byte_views != input.post_o.byte_views
                || input.stage1.plain_box_only != input.post_o.plain_box_only
                || input.stage1.has_int_to_ptr != input.post_o.has_int_to_ptr
            {
                return None;
            }
            let stage1_key = input.stage1.heap.cache_observable();
            let post_o_key = input.post_o.heap.cache_observable();
            (stage1_key == post_o_key).then_some(Self { _private: () })
        }
    }
}

pub(super) struct PersistB1Plan<'a> {
    pub(super) key: ProgramB1Key,
    pub(super) str_region: &'a InstalledStrRegion,
    pub(super) final_heap: &'a crate::analysis::heap::HeapPlan,
    pub(super) byte_views: crate::analysis::byte_views::ByteViewPlan,
    pub(super) react_report: Option<&'a mires_jsast::artifact::ReactArtifactReport>,
    pub(super) plain_box_only: bool,
    pub(super) has_int_to_ptr: bool,
    pub(super) erased_cast_changed: bool,
    pub(super) extra_miss_offered: &'a [JsName],
    pub(super) total_witnesses_recorded: u64,
    pub(super) all_bigints: &'a BTreeSet<String>,
}

impl PersistB1Plan<'_> {
    fn resolved_state_digest(
        &self,
        heap_facade: &crate::analysis::heap::HeapB1FacadeSnapshot,
    ) -> mires_object::jir::hash::Hash128 {
        use crate::analysis::byte_views::ByteViewPlan;
        let mut h = mires_object::jir::hash::Hasher128::new();
        h.write(b"mires.thin_lto.b1_state.v1\0");
        h.write(&self.str_region.digest().to_bytes());
        let bv_tag = match self.byte_views {
            ByteViewPlan::ProxyFreeElideScalar => 0u8,
            ByteViewPlan::DirectInline => 1u8,
            ByteViewPlan::RawByteInitialized => 2u8,
            ByteViewPlan::RawByteDerefs => 3u8,
        };
        h.write(&[
            bv_tag,
            u8::from(self.plain_box_only),
            u8::from(self.has_int_to_ptr),
            u8::from(self.erased_cast_changed),
        ]);
        heap_facade.hash_into(&mut h);
        h.finish()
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
    pub(super) b1: Option<PersistB1Plan<'a>>,
}

fn build_program_b1_meta(
    b1_plan: &PersistB1Plan<'_>,
    str_region_digest: mires_object::jir::hash::Hash128,
    heap_facade: crate::analysis::heap::HeapB1FacadeSnapshot,
    ctx: &PersistMissCtx<'_>,
    to_write: &[CachedPartition],
) -> Option<ProgramB1Meta> {
    let total_non_empty_parts = ctx
        .partitions
        .iter()
        .filter(|work| !work.offered_items.is_empty())
        .count();
    if to_write.len() != total_non_empty_parts {
        return None;
    }

    let mut extra_offered: BTreeSet<&JsName> = b1_plan.extra_miss_offered.iter().collect();
    extra_offered.extend(b1_plan.str_region.added_items());

    let mut extra_map: BTreeMap<JsName, CachedSynthesizedItem> = BTreeMap::new();
    let mut synth_seeds: VecDeque<JsName> = VecDeque::new();
    let mut seen_synth: BTreeSet<JsName> = BTreeSet::new();
    let mut extra_needs_box_sym_non_enum = false;

    for name in extra_offered {
        if ctx.miss_out.declined_items.contains(name)
            || ctx
                .miss_out
                .item_witnesses
                .get(name)
                .is_some_and(|&(_, fail)| fail > 0)
        {
            return None;
        }
        let cached_item = ctx.miss_out.cached_items.get(name)?;
        let table_item = ctx.table.get(name)?;
        if cached_item.dts.is_some() || !cached_item.zombies.is_empty() {
            return None;
        }
        extra_needs_box_sym_non_enum |= cached_item.needs_box_sym_non_enum;
        for dep in &cached_item.refs {
            if ctx.all_known_synth.contains(dep) && seen_synth.insert(dep.clone()) {
                synth_seeds.push_back(dep.clone());
            }
        }
        if let Some(consts) = ctx.miss_out.hoisted_consts_by_item.get(name) {
            for c in consts {
                if seen_synth.insert(c.clone()) {
                    synth_seeds.push_back(c.clone());
                }
            }
        }
        extra_map.insert(
            name.clone(),
            CachedSynthesizedItem {
                name: name.clone(),
                kind: table_item.kind,
                js: cached_item.js.clone(),
                refs: cached_item.refs.clone(),
                map: cached_item.map.clone(),
                debug_path: table_item.debug_path.clone(),
                root_item_id: table_item.jir.summary().and_then(|s| s.key.item),
                lex_facts: cached_item.lex_facts.clone(),
            },
        );
    }

    while let Some(synth_name) = synth_seeds.pop_front() {
        if extra_map.contains_key(&synth_name) {
            continue;
        }
        let synth_item = ctx.table.get(&synth_name)?;
        for dep in &synth_item.refs {
            if ctx.all_known_synth.contains(dep) && seen_synth.insert(dep.clone()) {
                synth_seeds.push_back(dep.clone());
            }
        }
        let lex_facts =
            ItemLexFacts::compute(synth_name.as_str(), &synth_item.js, &synth_item.refs);
        extra_map.insert(
            synth_name.clone(),
            CachedSynthesizedItem {
                name: synth_name,
                kind: synth_item.kind,
                js: synth_item.js.clone(),
                refs: synth_item.refs.iter().cloned().collect(),
                map: synth_item.map.clone(),
                debug_path: synth_item.debug_path.clone(),
                root_item_id: synth_item.jir.summary().and_then(|s| s.key.item),
                lex_facts,
            },
        );
    }

    let mut covered_bigints: BTreeSet<&str> = BTreeSet::new();
    let mut sum_part_witnesses: u64 = 0;
    for part in to_write {
        sum_part_witnesses = sum_part_witnesses.saturating_add(u64::from(part.witnesses_recorded));
        for item in &part.items {
            for bi in &item.bigints {
                covered_bigints.insert(bi.as_str());
            }
        }
    }
    let extra_bigints: Vec<String> = b1_plan
        .all_bigints
        .iter()
        .filter(|bi| !covered_bigints.contains(bi.as_str()))
        .cloned()
        .collect();
    let extra_witnesses_recorded = u32::try_from(
        b1_plan
            .total_witnesses_recorded
            .saturating_sub(sum_part_witnesses),
    )
    .unwrap_or(u32::MAX);

    Some(ProgramB1Meta {
        schema: PARTITION_CACHE_SCHEMA,
        key: b1_plan.key,
        str_region_digest,
        host_str_mode: CachedHostStrMode::from_lane_mode(&b1_plan.str_region.host_str_mode()),
        byte_views: b1_plan.byte_views,
        heap_facade,
        react_report: b1_plan.react_report.cloned(),
        extra_needs_box_sym_non_enum,
        extra_items: extra_map.into_values().collect(),
        extra_bigints,
        extra_witnesses_recorded,
    })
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
        b1,
    } = ctx;
    let b1_state = b1.as_ref().map(|plan| {
        let heap_facade = plan.final_heap.b1_facade_snapshot();
        let digest = plan.resolved_state_digest(&heap_facade);
        (digest, heap_facade)
    });
    let str_region_digest = b1_state.as_ref().map(|(digest, _)| *digest);
    let mut to_write: Vec<CachedPartition> = Vec::new();
    for &idx in *miss_indices {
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
            let lex_facts =
                ItemLexFacts::compute(synth_name.as_str(), &synth_item.js, &synth_item.refs);
            part_synth.insert(
                synth_name.clone(),
                CachedSynthesizedItem {
                    name: synth_name,
                    kind: synth_item.kind,
                    js: synth_item.js.clone(),
                    refs: synth_item.refs.iter().cloned().collect(),
                    map: synth_item.map.clone(),
                    debug_path: synth_item.debug_path.clone(),
                    root_item_id: synth_item.jir.summary().and_then(|s| s.key.item),
                    lex_facts,
                },
            );
        }

        let key = match str_region_digest {
            Some(digest) => work.slice.full_key.with_str_region_digest(digest),
            None => work.slice.full_key,
        };
        to_write.push(CachedPartition {
            schema: PARTITION_CACHE_SCHEMA,
            key,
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

    // Under `WholeProgramB1`, validate all-or-nothing completeness (every offered partition clean
    // and every `extra_miss_offered` / region item clean) before writing any `.part` files, and
    // commit `ProgramB1Meta` strictly after every `.part` write returns `Ok(())`.
    let b1_meta = if let (Some(b1_plan), Some((digest, heap_facade))) = (b1.as_ref(), b1_state) {
        let Some(meta) = build_program_b1_meta(b1_plan, digest, heap_facade, ctx, &to_write) else {
            return;
        };
        Some(meta)
    } else {
        None
    };

    let all_parts_ok = if !to_write.is_empty() {
        crate::profile::time("thin_lto.cache_write", || {
            crate::par::map(&to_write, |part| cache.write_partition(part).is_ok())
                .into_iter()
                .all(|ok| ok)
        })
    } else {
        true
    };

    if all_parts_ok {
        if let Some(meta) = b1_meta {
            if cache.write_b1_meta(&meta).is_err() {
                // Non-fatal cache write error; next link recomputes cleanly without corrupt state.
            }
        }
    }
}
