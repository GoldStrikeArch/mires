//! Stage 1c per-partition heap facts, erased-cast facts, and Tier A isolation probing/caching.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;
use std::sync::Arc;

use mires_jir_ssa::repr::{OpKind, PreAbi, RCallee, VerifiedFunc};
use mires_object::item::AllocatorProvider;
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::semantic::{BodySemantic, CallSemantic, CastKind, GlobalReference, ItemId};
use mires_object::jir::types::TypeKind;
use mires_object::object::{ItemKind, SectionId};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::partition_facts::{
    self as heap_partition_facts, ItemHeapCacheLookup, PartitionHeapFacts,
    PARTITION_HEAP_FACTS_SCHEMA,
};
use crate::analysis::std_index::{visit_const_tree_refs, ConstTreeRef};
use crate::daemon::{ItemHeapFactKey, LinkCaches};
use crate::diag::Sink;
use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::summary::{ItemSummary, ThinFlags};
use crate::link::compile::phase_c_cache::PhaseCAnalysesMemCache;
use crate::link::compile::StrProvState;
use crate::link::partition;
use crate::link::partition::cache::{
    exe_fingerprint, ErasedCastFactsKey, HeapFactsKey, HeapIsoKey, PartitionCache,
};
use crate::link::partition::PartitionId;
use crate::lower::js::ptr::cast_partition_facts::{
    self as ecast_partition_facts, PartitionErasedCastFacts, PARTITION_ERASED_CAST_FACTS_SCHEMA,
};
use crate::opt::pass_config::PassConfig;
use crate::opts::Opts;
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::pod_flat::PodFlatPlan;

use super::super::stage2::object_section_checksum;
use super::keys::{
    backing_object, hash_item_kind, hash_linkage, hash_opt_abi, hash_opt_hash,
    hash_opt_synthesized, hash_opt_type_id, hash_semantic_key, hash_str, hash_type_id,
    section_checksum,
};
use super::repr_probe::{
    build_stage1_funcs_into, hash_allocator_provider, hydrate_stage1_pre_abi_hits,
    populate_stage1_pre_abi_cache, resolve_object_enum_repr_hashes, specialize_enum_subset_once,
    ObjSectionKey,
};
use super::slices::is_offered_item;
use super::summary::{valid_physical, valid_thin, SummaryScan};
use super::{Stage1PrebuiltState, Stage1ProgramView};

/// Fixed edit-stable micro-shard count for per-partition `PartitionErasedCastFacts` RAM caching.
const ECAST_MICRO_SHARDS: usize = 64;

/// Minimum partition item count before enabling `ecast` micro-shard splitting.
const ECAST_MICRO_SHARD_MIN_ITEMS: usize = 8;

#[inline]
fn ecast_micro_shard_bucket(name: &str) -> usize {
    (Hash128::of(name.as_bytes()).lo as usize) & (ECAST_MICRO_SHARDS - 1)
}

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
    pub(super) hits: Vec<Option<Arc<PartitionHeapFacts>>>,
    pub(super) ecast_hits: Vec<Option<Arc<PartitionErasedCastFacts>>>,
    pub(super) heap_content_hashes: Vec<Option<Hash128>>,
    pub(super) ecast_content_hashes: Vec<Option<Hash128>>,
    pub(super) part_keys: Vec<HeapFactsKey>,
    pub(super) ecast_keys: Vec<ErasedCastFactsKey>,
    pub(super) part_cacheable: Vec<bool>,
    pub(super) heap_opts_digest: Hash128,
    pub(super) miss_parts: Vec<HeapMissPartition>,
}

pub(super) fn resolve_heap_content_hashes(
    part_ids: &[PartitionId],
    part_keys: &[HeapFactsKey],
    part_cacheable: &[bool],
    mut content_hashes: Vec<Option<Hash128>>,
    all_facts: &[Arc<PartitionHeapFacts>],
    phase_c: &PhaseCAnalysesMemCache,
) -> Vec<Hash128> {
    let missing_idx: Vec<usize> = content_hashes
        .iter()
        .enumerate()
        .filter_map(|(i, h)| (h.is_none() && part_cacheable[i]).then_some(i))
        .collect();
    if !missing_idx.is_empty() {
        let query_keys: Vec<HeapFactsKey> = missing_idx.iter().map(|&i| part_keys[i]).collect();
        let hits = phase_c.get_heap_content_hashes_batch(&query_keys);
        for (i, h_opt) in missing_idx.into_iter().zip(hits) {
            if let Some(h) = h_opt {
                content_hashes[i] = Some(h);
            }
        }
    }
    let still_missing: Vec<usize> = content_hashes
        .iter()
        .enumerate()
        .filter_map(|(i, h)| h.is_none().then_some(i))
        .collect();
    if !still_missing.is_empty() {
        let computed: Vec<(usize, Hash128)> =
            if still_missing.len() > 4 && crate::par::num_threads() > 1 {
                crate::par::map(&still_missing, |&i| {
                    let bytes = all_facts[i].to_wire_bytes();
                    (i, Hash128::of(&bytes))
                })
            } else {
                still_missing
                    .iter()
                    .map(|&i| {
                        let bytes = all_facts[i].to_wire_bytes();
                        (i, Hash128::of(&bytes))
                    })
                    .collect()
            };
        let mut to_memo: Vec<(HeapFactsKey, Hash128)> = Vec::new();
        for (i, h) in computed {
            content_hashes[i] = Some(h);
            if part_cacheable[i] {
                to_memo.push((part_keys[i], h));
            }
        }
        if !to_memo.is_empty() {
            phase_c.insert_heap_content_hashes_batch(to_memo);
        }
    }
    let resolved: Vec<Hash128> = content_hashes
        .into_iter()
        .map(|h| h.expect("invariant: every heap partition has a resolved content hash"))
        .collect();
    // Seed `stage1_prev_heap_facts` for all partitions (including disk/RAM hits) so the very
    // first warm edit in any partition can verify `*new_facts == *prev_facts` without calling
    // `to_wire_bytes()` on the critical path.
    let mut prev_updates: Vec<(PartitionId, Arc<PartitionHeapFacts>, Hash128)> = Vec::new();
    for (i, &h) in resolved.iter().enumerate() {
        let already_same = phase_c
            .get_stage1_prev_heap_facts(&part_ids[i])
            .is_some_and(|(prev_arc, prev_h)| prev_h == h && Arc::ptr_eq(&prev_arc, &all_facts[i]));
        if !already_same {
            prev_updates.push((part_ids[i].clone(), Arc::clone(&all_facts[i]), h));
        }
    }
    if !prev_updates.is_empty() {
        phase_c.insert_stage1_prev_heap_facts_batch(prev_updates);
    }
    resolved
}

pub(super) fn resolve_ecast_content_hashes(
    ecast_keys: &[ErasedCastFactsKey],
    part_cacheable: &[bool],
    mut content_hashes: Vec<Option<Hash128>>,
    all_facts: &[Arc<PartitionErasedCastFacts>],
    phase_c: &PhaseCAnalysesMemCache,
) -> Vec<Hash128> {
    let missing_idx: Vec<usize> = content_hashes
        .iter()
        .enumerate()
        .filter_map(|(i, h)| (h.is_none() && part_cacheable[i]).then_some(i))
        .collect();
    if !missing_idx.is_empty() {
        let query_keys: Vec<ErasedCastFactsKey> =
            missing_idx.iter().map(|&i| ecast_keys[i]).collect();
        let hits = phase_c.get_ecast_content_hashes_batch(&query_keys);
        for (i, h_opt) in missing_idx.into_iter().zip(hits) {
            if let Some(h) = h_opt {
                content_hashes[i] = Some(h);
            }
        }
    }
    let still_missing: Vec<usize> = content_hashes
        .iter()
        .enumerate()
        .filter_map(|(i, h)| h.is_none().then_some(i))
        .collect();
    if !still_missing.is_empty() {
        let computed: Vec<(usize, Hash128)> =
            if still_missing.len() > 4 && crate::par::num_threads() > 1 {
                crate::par::map(&still_missing, |&i| {
                    let bytes = all_facts[i].to_wire_bytes();
                    (i, Hash128::of(&bytes))
                })
            } else {
                still_missing
                    .iter()
                    .map(|&i| {
                        let bytes = all_facts[i].to_wire_bytes();
                        (i, Hash128::of(&bytes))
                    })
                    .collect()
            };
        let mut to_memo: Vec<(ErasedCastFactsKey, Hash128)> = Vec::new();
        for (i, h) in computed {
            content_hashes[i] = Some(h);
            if part_cacheable[i] {
                to_memo.push((ecast_keys[i], h));
            }
        }
        if !to_memo.is_empty() {
            phase_c.insert_ecast_content_hashes_batch(to_memo);
        }
    }
    content_hashes
        .into_iter()
        .map(|h| h.expect("invariant: every ecast partition has a resolved content hash"))
        .collect()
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
    pub(super) part_repr_slice_hashes: Option<&'a [Hash128]>,
}

pub(super) struct HeapMissCtx<'a> {
    pub(super) dcx: &'a Sink,
    pub(super) part_ids: &'a [PartitionId],
    pub(super) std_crate_ids: &'a BTreeSet<u64>,
    pub(super) scan: &'a SummaryScan,
    pub(super) all_custom_panic_hook_names: &'a BTreeSet<JsName>,
    pub(super) enum_repr: &'a EnumReprPlan,
    pub(super) enum_repr_digest: Hash128,
    pub(super) pod_flat: &'a PodFlatPlan,
    pub(super) opts: &'a Opts,
    pub(super) opts_digest: Hash128,
    pub(super) cache: Option<&'a PartitionCache>,
    pub(super) ram_caches: Option<&'a LinkCaches>,
}

/// Deferred Stage 1c disk cache writes flushed concurrently with `finalize_stage1_plan`.
#[derive(Default)]
pub(super) struct PendingStage1cDiskWrites {
    pub(super) heap: Vec<(HeapFactsKey, Vec<u8>)>,
    /// Content-invariant heap partitions whose `to_wire_bytes()` + disk write is deferred to the
    /// background I/O thread overlapping `finalize_stage1_plan` after O(1) `==` parity verification.
    pub(super) heap_facts: Vec<(HeapFactsKey, Arc<PartitionHeapFacts>)>,
    pub(super) ecast: Vec<(ErasedCastFactsKey, Vec<u8>)>,
}

impl PendingStage1cDiskWrites {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.heap.is_empty() && self.heap_facts.is_empty() && self.ecast.is_empty()
    }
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
    let part_repr_slice_hash = ctx
        .part_repr_slice_hashes
        .map(|hashes| hashes[part_idx as usize]);
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.heap_facts.v4\0");
    hasher.write(&heap_opts_digest.to_bytes());
    hash_str(&mut hasher, &pid.crate_name);
    hasher.write(&pid.bucket.to_le_bytes());

    match part_repr_slice_hash {
        Some(slice_hash) => {
            hasher.write(&[1]);
            hasher.write(&slice_hash.to_bytes());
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
            if let Some(thin) = item
                .jir
                .summary()
                .and_then(ItemSummary::thin)
                .filter(|t| t.has_canonical_hashes())
            {
                hasher.write(&[1]);
                hasher.write(&thin.types_hash.to_bytes());
            } else {
                hasher.write(&[0]);
                let interns_hash =
                    backing_object(&item.jir).and_then(|o| section_checksum(o, SectionId::Interns));
                hash_opt_hash(&mut hasher, interns_hash);
                if interns_hash.is_none() {
                    all_bodies_pinned = false;
                }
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

    // Direct external deps' identity & interface signature (`crate_id`, `crate_name`,
    // `debug_path`, plus `PhysicalSummary` param/result types — NEVER `semantic_hash`) so
    // body-only edits in external crates never invalidate this partition's cached heap facts,
    // while signature changes on external coerced/const function pointers do invalidate cleanly.
    ext_reach.sort_unstable();
    ext_reach.dedup();
    ext_non_reach.sort_unstable();
    ext_non_reach.dedup();
    let hash_ext_dep_meta = |hasher: &mut Hasher128, dep_name: &JsName, dep: &LinkItem| {
        hash_str(hasher, dep_name.as_str());
        hash_str(hasher, &dep.crate_name);
        hash_str(hasher, &dep.debug_path);
        match dep.jir.summary() {
            Some(summary) => {
                match summary.key.item.map(|id| id.definition.crate_id) {
                    Some(cid) => {
                        hasher.write(&[1]);
                        hasher.write(&cid.to_le_bytes());
                    }
                    None => hasher.write(&[0]),
                }
                if let Some(phys) = valid_physical(summary) {
                    hasher.write(&[1]);
                    hash_type_id(hasher, phys.result.ty);
                    hasher.write(&(phys.parameters.len() as u64).to_le_bytes());
                    for param in &phys.parameters {
                        hash_type_id(hasher, param.ty);
                    }
                } else {
                    hasher.write(&[0]);
                }
            }
            None => hasher.write(&[0, 0]),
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
                if let Some(thin) = dep
                    .jir
                    .summary()
                    .and_then(ItemSummary::thin)
                    .filter(|t| t.has_canonical_hashes())
                {
                    hasher.write(&[1]);
                    hasher.write(&thin.types_hash.to_bytes());
                } else {
                    hasher.write(&[0]);
                    let interns_hash = backing_object(&dep.jir)
                        .and_then(|o| section_checksum(o, SectionId::Interns));
                    hash_opt_hash(&mut hasher, interns_hash);
                }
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
    ram_caches: Option<&LinkCaches>,
) -> PartitionHeapProbe {
    let entries = view.entries;
    let part_ids = view.part_ids;
    let part_items = view.part_items;
    let opts = view.opts;
    let heap_opts_digest = heap_facts_opts_digest(opts, std_crate_ids);
    let ram_enabled = ram_caches.filter(|_| crate::daemon::ram_ir_cache_enabled(opts));
    let stage1_ram = ram_enabled.map(|c| &c.stage1_facts);
    let phase_c_ram = ram_enabled.map(|c| &c.phase_c_analyses);
    let mut part_indices: Vec<usize> = (0..part_ids.len()).collect();
    let probe_one = |p_idx: usize| {
        let (heap_key, has_any_body, cacheable, mentions_type_id, mentions_panic_hook) =
            compute_heap_facts_key(view, p_idx as u32, heap_opts_digest, ctx);
        let ecast_key = compute_ecast_facts_key(heap_key);
        let mut disk_heap_hash = None;
        let cached_heap = if cacheable {
            if let Some(hit) = stage1_ram.and_then(|ram| ram.get_heap(heap_key)) {
                Some(hit)
            } else if let Some(bytes) = cache.and_then(|c| c.read_heap_facts(heap_key)) {
                let parsed = PartitionHeapFacts::from_wire_bytes(&bytes).map(Arc::new);
                if let Some(ref arc) = parsed {
                    disk_heap_hash = Some(Hash128::of(&bytes));
                    if let Some(ram) = stage1_ram {
                        ram.insert_heap(heap_key, Arc::clone(arc));
                    }
                }
                parsed
            } else {
                None
            }
        } else {
            None
        };
        let mut disk_ecast_hash = None;
        let cached_ecast = if cacheable {
            if let Some(hit) = stage1_ram.and_then(|ram| ram.get_ecast(ecast_key)) {
                Some(hit)
            } else if let Some(bytes) = cache.and_then(|c| c.read_erased_cast_facts(ecast_key)) {
                let wire_len = bytes.len();
                let parsed = PartitionErasedCastFacts::from_wire_bytes(&bytes).map(Arc::new);
                if let Some(ref arc) = parsed {
                    disk_ecast_hash = Some(Hash128::of(&bytes));
                    if let Some(ram) = stage1_ram {
                        ram.insert_ecast(ecast_key, Arc::clone(arc), wire_len.saturating_mul(2));
                    }
                }
                parsed
            } else {
                None
            }
        } else {
            None
        };
        (
            p_idx,
            heap_key,
            ecast_key,
            has_any_body,
            cacheable,
            mentions_type_id,
            mentions_panic_hook,
            cached_heap,
            cached_ecast,
            disk_heap_hash,
            disk_ecast_hash,
        )
    };

    let probed = if part_indices.len() > 1 && crate::par::num_threads() > 1 {
        part_indices.sort_unstable_by_key(|&p| (std::cmp::Reverse(part_items[p].len()), p));
        let mut out = crate::par::map(&part_indices, |&p_idx| probe_one(p_idx));
        out.sort_unstable_by_key(|entry| entry.0);
        out
    } else {
        part_indices.into_iter().map(probe_one).collect()
    };

    let mut hits: Vec<Option<Arc<PartitionHeapFacts>>> = Vec::with_capacity(part_ids.len());
    let mut ecast_hits: Vec<Option<Arc<PartitionErasedCastFacts>>> =
        Vec::with_capacity(part_ids.len());
    let mut heap_content_hashes: Vec<Option<Hash128>> = Vec::with_capacity(part_ids.len());
    let mut ecast_content_hashes: Vec<Option<Hash128>> = Vec::with_capacity(part_ids.len());
    let mut part_keys: Vec<HeapFactsKey> = Vec::with_capacity(part_ids.len());
    let mut ecast_keys: Vec<ErasedCastFactsKey> = Vec::with_capacity(part_ids.len());
    let mut part_cacheable: Vec<bool> = Vec::with_capacity(part_ids.len());
    let mut miss_parts: Vec<HeapMissPartition> = Vec::new();
    let mut disk_memo_heap: Vec<(HeapFactsKey, Hash128)> = Vec::new();
    let mut disk_memo_ecast: Vec<(ErasedCastFactsKey, Hash128)> = Vec::new();

    for (
        p_idx,
        heap_key,
        ecast_key,
        _has_any_body,
        cacheable,
        mentions_type_id,
        mentions_panic_hook,
        cached_heap,
        cached_ecast,
        disk_heap_hash,
        disk_ecast_hash,
    ) in probed
    {
        part_keys.push(heap_key);
        ecast_keys.push(ecast_key);
        part_cacheable.push(cacheable);
        if let Some(h) = disk_heap_hash {
            if cacheable {
                disk_memo_heap.push((heap_key, h));
            }
        }
        if let Some(h) = disk_ecast_hash {
            if cacheable {
                disk_memo_ecast.push((ecast_key, h));
            }
        }
        heap_content_hashes.push(disk_heap_hash);
        ecast_content_hashes.push(disk_ecast_hash);
        let need_heap = cached_heap.is_none();
        let need_ecast = cached_ecast.is_none();
        hits.push(cached_heap);
        ecast_hits.push(cached_ecast);
        if need_heap || need_ecast {
            let item_names: Vec<JsName> = part_items[p_idx]
                .iter()
                .map(|&idx| entries[idx as usize].0.clone())
                .collect();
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

    if let Some(phase_c) = phase_c_ram {
        if !disk_memo_heap.is_empty() {
            phase_c.insert_heap_content_hashes_batch(disk_memo_heap);
        }
        if !disk_memo_ecast.is_empty() {
            phase_c.insert_ecast_content_hashes_batch(disk_memo_ecast);
        }
    }

    PartitionHeapProbe {
        hits,
        ecast_hits,
        heap_content_hashes,
        ecast_content_hashes,
        part_keys,
        ecast_keys,
        part_cacheable,
        heap_opts_digest,
        miss_parts,
    }
}

pub(super) struct PartitionHeapAndEcastFacts {
    pub(super) heap_facts: Vec<Arc<PartitionHeapFacts>>,
    pub(super) ecast_facts: Vec<Arc<PartitionErasedCastFacts>>,
    pub(super) heap_content_hashes: Vec<Option<Hash128>>,
    pub(super) ecast_content_hashes: Vec<Option<Hash128>>,
    /// Pre-resolved flattened content hashes aligned 1:1 with `ecast_facts` when any missed
    /// partition used `ecast_micro_shards` (allowing `stage1_ecast_solve` to cache cleanly).
    pub(super) ecast_sharded_hashes: Option<Vec<Hash128>>,
}

struct EcastMicroShardEntry {
    key: Hash128,
    item_names: Vec<JsName>,
    hit: Option<(Arc<PartitionErasedCastFacts>, Hash128)>,
}

fn compute_ecast_micro_shard_key(
    table: &BTreeMap<JsName, LinkItem>,
    item_names: &[JsName],
    opts: &Opts,
    opts_digest: Hash128,
    object_enum_hashes: &LookupMap<ObjSectionKey, Hash128>,
) -> Option<Hash128> {
    let mut h = Hasher128::new();
    h.write(b"mires.thin_lto.ecast_micro_shard.v1\0");
    h.write(&exe_fingerprint().to_bytes());
    h.write(&PARTITION_ERASED_CAST_FACTS_SCHEMA.to_le_bytes());
    h.write(&opts_digest.to_bytes());
    let need_orig = partition::needs_origins(opts);
    h.write(&(item_names.len() as u64).to_le_bytes());
    for name in item_names {
        let item = table.get(name)?;
        if item.kind != ItemKind::Fn {
            continue;
        }
        hash_str(&mut h, name.as_str());
        let has_body = item.jir.has_body();
        h.write(&[u8::from(has_body)]);
        if has_body {
            let summary = item.jir.summary()?;
            let sem_hash = summary.semantic_hash()?;
            let obj = backing_object(&item.jir)?;
            let obj_key = (
                object_section_checksum(obj, SectionId::Interns),
                object_section_checksum(obj, SectionId::Summaries),
            );
            let &enum_repr_hash = object_enum_hashes.get(&obj_key)?;
            h.write(&enum_repr_hash.to_bytes());
            hash_semantic_key(&mut h, &summary.key);
            h.write(&sem_hash.to_bytes());
            hash_opt_abi(&mut h, summary.abi());
            h.write(&summary.class().0.to_le_bytes());
            hash_opt_type_id(&mut h, summary.thin().and_then(|t| t.drop_glue_ty()));
            if let Some(thin) = summary.thin().filter(|t| t.has_canonical_hashes()) {
                h.write(&[1]);
                h.write(&thin.types_hash.to_bytes());
            } else {
                h.write(&[0]);
                let interns_hash = section_checksum(obj, SectionId::Interns)?;
                h.write(&interns_hash.to_bytes());
            }
            let may_read_spans = summary
                .thin()
                .is_none_or(|t| t.flags.contains(ThinFlags::MAY_READ_ORIGIN_SPANS));
            if need_orig || may_read_spans {
                if let Some(thin) = summary.thin().filter(|t| t.has_canonical_hashes()) {
                    h.write(&[1]);
                    h.write(&thin.origin_full_hash.to_bytes());
                } else {
                    h.write(&[2]);
                    let orig_hash = section_checksum(obj, SectionId::Origins)?;
                    h.write(&orig_hash.to_bytes());
                }
            } else {
                h.write(&[0]);
            }
        } else {
            hash_str(&mut h, &item.js);
        }
    }
    Some(h.finish())
}

#[expect(
    clippy::too_many_lines,
    reason = "orchestrates S2-pure item_heap_facts and ecast_micro_shards pre-probing, partial miss decoding, TypeId/panic-hook folding, and parallel heap/ecast fact scanning"
)]
pub(super) fn finish_heap_facts_with_misses(
    table: &mut BTreeMap<JsName, LinkItem>,
    mut probe: PartitionHeapProbe,
    ctx: &HeapMissCtx<'_>,
    prebuilt: &mut Stage1PrebuiltState,
    pending_disk_writes: Option<&mut PendingStage1cDiskWrites>,
) -> Option<PartitionHeapAndEcastFacts> {
    let HeapMissCtx {
        dcx,
        part_ids: _,
        std_crate_ids,
        scan,
        all_custom_panic_hook_names,
        enum_repr,
        enum_repr_digest,
        pod_flat,
        opts,
        opts_digest,
        cache,
        ram_caches,
    } = *ctx;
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

    let ram_enabled = ram_caches.filter(|_| crate::daemon::ram_ir_cache_enabled(opts));
    let stage1_ram = ram_enabled.map(|c| &c.stage1_facts);
    let phase_c_ram = ram_enabled.map(|c| &c.phase_c_analyses);
    let item_heap_cache = ram_enabled.map(|c| &c.item_heap_facts);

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

    let tid_fold_scope: BTreeSet<JsName> = if any_miss_tid {
        probe
            .miss_parts
            .iter()
            .filter(|m| m.mentions_type_id())
            .flat_map(|m| m.item_names.iter().cloned())
            .chain(tid_helpers.iter().cloned())
            .collect()
    } else {
        BTreeSet::new()
    };

    // Step 1: Pre-hydrate RAM-cached stdlib deps (`may_have_std_op`, zero disk I/O) and build
    // `ItemHeapKeyEnv` purely from S2 metadata + cached `object_enum_repr_hashes`, then pre-probe
    // BOTH `item_heap_facts` AND `ecast_micro_shards` BEFORE decoding/hydrating any items.
    struct Stage1cPreProbeOut<'a> {
        item_key_env: Option<ItemHeapKeyEnv<'a>>,
        all_computed_keys: LookupMap<JsName, Option<ItemHeapFactKey>>,
        pre_hit_names: LookupSet<JsName>,
        part_heap_miss_counts: Vec<usize>,
        ecast_sharded_by_miss: Vec<Option<Vec<EcastMicroShardEntry>>>,
    }
    let Stage1cPreProbeOut {
        item_key_env,
        all_computed_keys,
        pre_hit_names,
        part_heap_miss_counts,
        mut ecast_sharded_by_miss,
    } = if item_heap_cache.is_some() || phase_c_ram.is_some() {
        crate::profile::time("thin_lto.stage1_heap.pre_probe", || {
            if item_heap_cache.is_some() {
                let mut std_dep_candidates: BTreeSet<JsName> = BTreeSet::new();
                for miss in &probe.miss_parts {
                    if !miss.need_heap() {
                        continue;
                    }
                    for name in &miss.item_names {
                        let Some(item) = table.get(name) else {
                            continue;
                        };
                        for dep_name in &item.refs {
                            if let Some((key, dep)) = table.get_key_value(dep_name) {
                                if dep.jir.has_body() && !dep.jir.has_body_or_header() {
                                    let may_have_std_op =
                                        partition::is_core_or_alloc_item(dep, std_crate_ids)
                                            || matches!(
                                                dep.crate_name.as_str(),
                                                "std" | "mires_std"
                                            )
                                            || dep.debug_path.contains("mires_typed_");
                                    if may_have_std_op {
                                        std_dep_candidates.insert(key.clone());
                                    }
                                }
                            }
                        }
                    }
                }
                if !std_dep_candidates.is_empty() {
                    let candidates: Vec<JsName> = std_dep_candidates.into_iter().collect();
                    drop(hydrate_stage1_pre_abi_hits(
                        table,
                        &candidates,
                        enum_repr,
                        opts,
                        ram_caches,
                        prebuilt,
                    ));
                }
            }

            let env = build_item_heap_key_env_cached(
                table,
                &probe.miss_parts,
                std_crate_ids,
                enum_repr,
                enum_repr_digest,
                pod_flat,
                opts,
                opts_digest,
                &tid_fold_scope,
                if any_miss_panic_hook {
                    Some(all_custom_panic_hook_names)
                } else {
                    None
                },
                phase_c_ram,
            );

            // Pre-probe `item_heap_facts` purely from S2.
            let mut all_keys: LookupMap<JsName, Option<ItemHeapFactKey>> = LookupMap::new();
            let mut hits: LookupSet<JsName> = LookupSet::new();
            let mut part_miss_counts = vec![0usize; probe.miss_parts.len()];
            if let Some(icache) = item_heap_cache {
                let probe_items: Vec<(usize, &JsName)> = probe
                    .miss_parts
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.need_heap())
                    .flat_map(|(m_idx, m)| m.item_names.iter().map(move |n| (m_idx, n)))
                    .collect();
                let computed_keys: Vec<(usize, &JsName, Option<ItemHeapFactKey>)> =
                    if probe_items.len() > 64 && crate::par::num_threads() > 1 {
                        let n_chunks = (crate::par::num_threads() * 4).clamp(1, probe_items.len());
                        let chunk_size = probe_items.len().div_ceil(n_chunks).max(1);
                        let chunks: Vec<&[(usize, &JsName)]> =
                            probe_items.chunks(chunk_size).collect();
                        crate::par::map(&chunks, |chunk| {
                            let mut out = Vec::with_capacity(chunk.len());
                            for &(m_idx, name) in *chunk {
                                let key = table.get(name).and_then(|item| {
                                    compute_item_heap_fact_key_s2(name, item, table, &env)
                                });
                                out.push((m_idx, name, key));
                            }
                            out
                        })
                        .into_iter()
                        .flatten()
                        .collect()
                    } else {
                        probe_items
                            .iter()
                            .map(|&(m_idx, name)| {
                                let key = table.get(name).and_then(|item| {
                                    compute_item_heap_fact_key_s2(name, item, table, &env)
                                });
                                (m_idx, name, key)
                            })
                            .collect()
                    };
                all_keys = LookupMap::with_capacity(computed_keys.len());
                hits = LookupSet::with_capacity(computed_keys.len());
                let mut total_misses = 0usize;
                for (m_idx, name, key_opt) in computed_keys {
                    if let Some(key) = key_opt {
                        if icache.get(key).is_some() {
                            all_keys.insert(name.clone(), Some(key));
                            hits.insert(name.clone());
                            continue;
                        }
                    }
                    part_miss_counts[m_idx] += 1;
                    total_misses += 1;
                }
                // Fail closed against tiny-budget LRU eviction: only skip decoding / external sig
                // scanning for pre-probed hits when the miss count is small enough that scanning
                // misses cannot thrash MRU hits out of `item_heap_facts`.
                if total_misses > 64 {
                    all_keys.clear();
                    hits.clear();
                    for (m_idx, miss) in probe.miss_parts.iter().enumerate() {
                        if miss.need_heap() {
                            part_miss_counts[m_idx] = miss.item_names.len();
                        }
                    }
                }
            } else {
                for (m_idx, miss) in probe.miss_parts.iter().enumerate() {
                    if miss.need_heap() {
                        part_miss_counts[m_idx] = miss.item_names.len();
                    }
                }
            }

            // Pre-probe `ecast_micro_shards` purely from S2 for cacheable non-TypeId/non-hook
            // partitions >= ECAST_MICRO_SHARD_MIN_ITEMS.
            let mut ecast_sharded: Vec<Option<Vec<EcastMicroShardEntry>>> =
                (0..probe.miss_parts.len()).map(|_| None).collect();
            if let Some(pc) = phase_c_ram {
                for (m_idx, miss) in probe.miss_parts.iter().enumerate() {
                    if !miss.need_ecast()
                        || !miss.cacheable()
                        || miss.mentions_type_id()
                        || miss.mentions_panic_hook()
                        || miss.item_names.len() < ECAST_MICRO_SHARD_MIN_ITEMS
                    {
                        continue;
                    }
                    let mut buckets: [Vec<JsName>; ECAST_MICRO_SHARDS] =
                        std::array::from_fn(|_| Vec::new());
                    for name in &miss.item_names {
                        buckets[ecast_micro_shard_bucket(name.as_str())].push(name.clone());
                    }
                    let non_empty: Vec<Vec<JsName>> = buckets
                        .into_iter()
                        .filter(|items| !items.is_empty())
                        .collect();
                    let shard_keys_opt: Vec<Option<Hash128>> =
                        if non_empty.len() > 8 && crate::par::num_threads() > 1 {
                            crate::par::map(&non_empty, |items| {
                                compute_ecast_micro_shard_key(
                                    table,
                                    items,
                                    opts,
                                    opts_digest,
                                    &env.object_enum_hashes,
                                )
                            })
                        } else {
                            non_empty
                                .iter()
                                .map(|items| {
                                    compute_ecast_micro_shard_key(
                                        table,
                                        items,
                                        opts,
                                        opts_digest,
                                        &env.object_enum_hashes,
                                    )
                                })
                                .collect()
                        };
                    if let Some(shard_keys) =
                        shard_keys_opt.into_iter().collect::<Option<Vec<Hash128>>>()
                    {
                        let shard_hits = pc.get_ecast_micro_shards_batch(&shard_keys);
                        let entries: Vec<EcastMicroShardEntry> = non_empty
                            .into_iter()
                            .zip(shard_keys)
                            .zip(shard_hits)
                            .map(|((items, key), hit)| EcastMicroShardEntry {
                                key,
                                item_names: if hit.is_none() { items } else { Vec::new() },
                                hit,
                            })
                            .collect();
                        ecast_sharded[m_idx] = Some(entries);
                    }
                }
            }

            Stage1cPreProbeOut {
                item_key_env: Some(env),
                all_computed_keys: all_keys,
                pre_hit_names: hits,
                part_heap_miss_counts: part_miss_counts,
                ecast_sharded_by_miss: ecast_sharded,
            }
        })
    } else {
        let part_miss_counts = probe
            .miss_parts
            .iter()
            .map(|m| if m.need_heap() { m.item_names.len() } else { 0 })
            .collect();
        let ecast_sharded = (0..probe.miss_parts.len()).map(|_| None).collect();
        Stage1cPreProbeOut {
            item_key_env: None,
            all_computed_keys: LookupMap::new(),
            pre_hit_names: LookupSet::new(),
            part_heap_miss_counts: part_miss_counts,
            ecast_sharded_by_miss: ecast_sharded,
        }
    };

    // Step 2: Build the minimal set of items that actually need decoding/hydrating/building:
    // ONLY `item_heap_facts` misses + missed `ecast` micro-shards (or unsharded `ecast` misses)
    // + `tid_helpers` + `all_custom_panic_hook_names`.
    let mut needed_item_set: BTreeSet<JsName> = BTreeSet::new();
    for (m_idx, miss) in probe.miss_parts.iter().enumerate() {
        if miss.need_heap() {
            for name in &miss.item_names {
                if !pre_hit_names.contains(name) {
                    needed_item_set.insert(name.clone());
                }
            }
        }
        if miss.need_ecast() {
            match &ecast_sharded_by_miss[m_idx] {
                Some(shards) => {
                    for shard in shards {
                        if shard.hit.is_none() {
                            for name in &shard.item_names {
                                needed_item_set.insert(name.clone());
                            }
                        }
                    }
                }
                None => {
                    for name in &miss.item_names {
                        needed_item_set.insert(name.clone());
                    }
                }
            }
        }
    }
    needed_item_set.extend(tid_helpers.iter().cloned());
    if any_miss_panic_hook {
        needed_item_set.extend(all_custom_panic_hook_names.iter().cloned());
    }
    let all_needed_names: Vec<JsName> = needed_item_set.into_iter().collect();

    crate::profile::time("thin_lto.stage1_heap.decode", || {
        let decode_candidates: Vec<JsName> = all_needed_names
            .iter()
            .filter(|name| {
                table
                    .get(*name)
                    .is_some_and(|it| it.jir.has_body() && !it.jir.has_body_or_header())
            })
            .cloned()
            .collect();
        if !decode_candidates.is_empty() {
            let decode_vec = hydrate_stage1_pre_abi_hits(
                table,
                &decode_candidates,
                enum_repr,
                opts,
                ram_caches,
                prebuilt,
            );
            if !decode_vec.is_empty() {
                partition::decode_name_set(dcx, table, &decode_vec, opts);
            }
        }
    });

    // Fail closed if any needed body-bearing item failed to decode (accepting `EvictedFn` hits).
    let decode_failed = all_needed_names.iter().any(|name| {
        table.get(name).is_some_and(|it| {
            it.jir.has_body() && (!it.jir.has_body_or_header() || it.jir.interns().is_none())
        })
    });
    if decode_failed {
        return None;
    }

    // Specialize enum repr ONCE (skipping items already specialized in Stage 1b or hydrated from
    // `PreAbiFuncMemCache`), then build ONLY missing `VerifiedFunc<PreAbi>` entries into
    // `prebuilt_funcs` (reused by Stage 2) and populate `PreAbiFuncMemCache` BEFORE any
    // `type_id_fold` or `fold_unused_custom_panic_hook` mutations run.
    let newly_built_names: Vec<JsName> = all_needed_names
        .iter()
        .filter(|name| !prebuilt.prebuilt_funcs.contains_key(*name))
        .cloned()
        .collect();
    // Specialize enum repr ONCE across all needed items PLUS any already-decoded miss-partition
    // items (e.g., items decoded during Stage 1b before `enum_repr` existed that hit
    // `item_heap_facts` and stayed out of `all_needed_names`), so `collect_partition_referenced_types`
    // always sees enum-specialized `Interns` bit-identical to cold builds.
    let mut spec_names: Vec<JsName> = all_needed_names.clone();
    for miss in &probe.miss_parts {
        if !miss.need_heap() && !miss.need_ecast() {
            continue;
        }
        for name in &miss.item_names {
            if !prebuilt.specialized_items.contains(name)
                && table.get(name).is_some_and(|it| it.jir.interns().is_some())
            {
                spec_names.push(name.clone());
            }
        }
    }
    spec_names.sort();
    spec_names.dedup();
    crate::profile::time("thin_lto.stage1_heap.enum_spec", || {
        specialize_enum_subset_once(
            table,
            enum_repr,
            &spec_names,
            &mut prebuilt.specialized_items,
        );
    });
    crate::profile::time("thin_lto.stage1_heap.build_funcs", || {
        build_stage1_funcs_into(table, &all_needed_names, opts, &mut prebuilt.prebuilt_funcs);
    });
    if !newly_built_names.is_empty() {
        populate_stage1_pre_abi_cache(
            table,
            &newly_built_names,
            &prebuilt.prebuilt_funcs,
            enum_repr,
            opts,
            ram_caches,
            all_custom_panic_hook_names,
        );
    }

    // Ensure every unique backing `Object` touched by EACH `need_heap` miss partition has at least
    // one item in THAT partition with enum-specialized `linked_interns` loaded so
    // `collect_partition_referenced_types` sees the exact same `TypeTable` set even when all items
    // from that CGU hit `item_heap_facts` and stayed `LinkJir::Encoded`. Temporary `linked_interns`
    // are cleared right after scanning.
    let mut temp_interns_items: Vec<JsName> = Vec::new();
    {
        let mut uncovered_reps: Vec<(JsName, Arc<mires_object::object::Object>)> = Vec::new();
        for miss in &probe.miss_parts {
            if !miss.need_heap() {
                continue;
            }
            let mut covered_objs: LookupSet<ObjSectionKey> = LookupSet::new();
            for name in &miss.item_names {
                if let Some(item) = table.get(name) {
                    if item.jir.interns().is_some() {
                        if let Some(obj) = backing_object(&item.jir) {
                            covered_objs.insert((
                                object_section_checksum(obj, SectionId::Interns),
                                object_section_checksum(obj, SectionId::Summaries),
                            ));
                        }
                    }
                }
            }
            for name in &miss.item_names {
                let Some(item) = table.get(name) else {
                    continue;
                };
                if item.jir.interns().is_some() || !item.jir.has_body() {
                    continue;
                }
                if let crate::item::LinkJir::Encoded {
                    object,
                    linked_interns: None,
                    ..
                } = &item.jir
                {
                    let key = (
                        object_section_checksum(object, SectionId::Interns),
                        object_section_checksum(object, SectionId::Summaries),
                    );
                    if covered_objs.insert(key) {
                        uncovered_reps.push((name.clone(), Arc::clone(object)));
                    }
                }
            }
        }
        for (name, object) in uncovered_reps {
            let Ok(ins) = object.interns() else {
                for prev in temp_interns_items {
                    if let Some(item) = table.get_mut(&prev) {
                        if let crate::item::LinkJir::Encoded { linked_interns, .. } = &mut item.jir
                        {
                            *linked_interns = None;
                        }
                    }
                }
                return None;
            };
            if let Some(item) = table.get_mut(&name) {
                if let crate::item::LinkJir::Encoded { linked_interns, .. } = &mut item.jir {
                    *linked_interns = Some(Arc::new(ins.clone()));
                    temp_interns_items.push(name);
                }
            }
        }
        if !temp_interns_items.is_empty()
            && (!enum_repr.decisions.is_empty()
                || !enum_repr.newtype_erasures.is_empty()
                || !enum_repr.immutable_int_tag_enums.is_empty())
        {
            crate::plan::enum_repr::partition_facts::apply_enum_plan_to_subset(
                table,
                &temp_interns_items,
                enum_repr,
            );
        }
    }

    // Ensure every external item queried by `PtrItemLookup` (`fn_sig_by_name`, `fn_sig_by_id`,
    // `standard_op`) and `byte_views::effects` (`target.jir.semantic()`) during
    // `scan_partition_heap_facts` has its header/signature/interns loaded (`Decoded` or
    // `EvictedFn`) so warm incremental scans produce bit-identical `PartitionHeapFacts` to cold
    // scans where all sibling partitions were already decoded.
    crate::profile::time("thin_lto.stage1_heap.decode_ext_sigs", || {
        decode_ptr_world_external_sig_targets(
            dcx,
            table,
            &probe.miss_parts,
            &pre_hit_names,
            enum_repr,
            std_crate_ids,
            opts,
            ram_caches,
            prebuilt,
        );
    });

    enum EcastScanTask {
        WholePart { m_idx: usize },
        MicroShard { m_idx: usize, s_idx: usize },
    }
    let mut ecast_tasks: Vec<(usize, EcastScanTask)> = Vec::new();
    for (m_idx, miss) in probe.miss_parts.iter().enumerate() {
        if !miss.need_ecast() {
            continue;
        }
        match &ecast_sharded_by_miss[m_idx] {
            Some(shards) => {
                for (s_idx, shard) in shards.iter().enumerate() {
                    if shard.hit.is_none() {
                        ecast_tasks.push((
                            shard.item_names.len(),
                            EcastScanTask::MicroShard { m_idx, s_idx },
                        ));
                    }
                }
            }
            None => {
                ecast_tasks.push((miss.item_names.len(), EcastScanTask::WholePart { m_idx }));
            }
        }
    }

    let prebuilt_funcs = &mut prebuilt.prebuilt_funcs;
    let (heap_scanned, ecast_scanned) = crate::profile::time("thin_lto.stage1_heap.scan", || {
        if any_miss_tid {
            crate::opt::type_id_fold::fold_const_type_id_branches(
                table,
                &tid_fold_scope,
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

        let heap_miss_indices: Vec<usize> = probe
            .miss_parts
            .iter()
            .enumerate()
            .filter_map(|(m_idx, m)| m.need_heap().then_some(m_idx))
            .collect();
        let outer_par = heap_miss_indices.len() > 2 && crate::par::num_threads() > 1;
        let table_ref: &BTreeMap<JsName, LinkItem> = table;
        let prebuilt_ref: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = prebuilt_funcs;
        let miss_parts_ref = &probe.miss_parts;
        let ecast_sharded_ref = &ecast_sharded_by_miss;

        let scan_heap_one = |m_idx: usize| {
            let miss = &miss_parts_ref[m_idx];
            // Avoid 8-core Mutex contention inside `scan_partition_heap_facts_with_cache`'s
            // per-item probe loop when < 32 items actually missed `item_heap_facts`.
            let allow_inner_par = !outer_par && part_heap_miss_counts[m_idx] >= 32;
            let heap_facts =
                if let (Some(icache), Some(ref key_env)) = (item_heap_cache, &item_key_env) {
                    let key_fn = |name: &JsName, item: &LinkItem| {
                        if let Some(&cached_opt) = all_computed_keys.get(name) {
                            return cached_opt;
                        }
                        compute_item_heap_fact_key_s2(name, item, table_ref, key_env)
                    };
                    heap_partition_facts::scan_partition_heap_facts_with_cache(
                        table_ref,
                        prebuilt_ref,
                        &miss.item_names,
                        std_crate_ids,
                        Some(pod_flat),
                        allow_inner_par,
                        Some(ItemHeapCacheLookup {
                            cache: icache,
                            key_fn: &key_fn,
                        }),
                    )
                } else {
                    heap_partition_facts::scan_partition_heap_facts_with_cache(
                        table_ref,
                        prebuilt_ref,
                        &miss.item_names,
                        std_crate_ids,
                        Some(pod_flat),
                        allow_inner_par,
                        None,
                    )
                };
            (m_idx, heap_facts)
        };

        let scan_ecast_one = |task: EcastScanTask| {
            let names: &[JsName] = match task {
                EcastScanTask::WholePart { m_idx } => &miss_parts_ref[m_idx].item_names,
                EcastScanTask::MicroShard { m_idx, s_idx } => {
                    &ecast_sharded_ref[m_idx]
                        .as_ref()
                        .expect("invariant: sharded ecast partition")[s_idx]
                        .item_names
                }
            };
            let facts = ecast_partition_facts::scan_partition_erased_cast_facts(
                table_ref,
                prebuilt_ref,
                names,
            );
            (task, Arc::new(facts))
        };

        let run_heap = || {
            let mut order = heap_miss_indices;
            if outer_par {
                order.sort_unstable_by_key(|&i| {
                    (std::cmp::Reverse(miss_parts_ref[i].item_names.len()), i)
                });
                crate::par::map(&order, |&m_idx| scan_heap_one(m_idx))
            } else {
                order.into_iter().map(scan_heap_one).collect()
            }
        };
        let has_ecast_tasks = !ecast_tasks.is_empty();
        let run_ecast = || {
            if ecast_tasks.is_empty() {
                return Vec::new();
            }
            if ecast_tasks.len() > 2 && crate::par::num_threads() > 1 {
                ecast_tasks.sort_unstable_by_key(|(len, _)| std::cmp::Reverse(*len));
                let ordered: Vec<EcastScanTask> = ecast_tasks.into_iter().map(|(_, t)| t).collect();
                crate::par::map_owned(ordered, scan_ecast_one)
            } else {
                ecast_tasks
                    .into_iter()
                    .map(|(_, t)| scan_ecast_one(t))
                    .collect()
            }
        };

        let (heap_res, ecast_res) =
            if !outer_par && has_ecast_tasks && crate::par::num_threads() > 1 {
                std::thread::scope(|s| {
                    let ecast_h = s.spawn(run_ecast);
                    let heap_r = run_heap();
                    let ecast_r = ecast_h.join().expect("stage1_heap ecast worker panicked");
                    (heap_r, ecast_r)
                })
            } else {
                (run_heap(), run_ecast())
            };

        // Restore temporary `linked_interns` on untouched `LinkJir::Encoded` items and restore
        // `has_custom_hook` `item.refs` so `table` stays clean and S2 hashes stay invariant.
        for name in temp_interns_items {
            if let Some(item) = table.get_mut(&name) {
                if let crate::item::LinkJir::Encoded { linked_interns, .. } = &mut item.jir {
                    *linked_interns = None;
                }
            }
        }
        for (hook, prev) in saved_hook_refs {
            if let Some(item) = table.get_mut(&hook) {
                item.refs = prev;
            }
        }
        (heap_res, ecast_res)
    });

    let mut to_serialize_heap: Vec<(HeapFactsKey, usize, bool)> = Vec::new();
    let mut to_serialize_ecast: Vec<(ErasedCastFactsKey, usize, bool)> = Vec::new();
    for (m_idx, facts) in heap_scanned {
        let miss = &probe.miss_parts[m_idx];
        let arc = Arc::new(facts);
        if miss.cacheable() {
            if let Some(ram) = stage1_ram {
                ram.insert_heap(miss.heap_key, Arc::clone(&arc));
            }
        }
        if (cache.is_some() && miss.cacheable()) || phase_c_ram.is_some() {
            to_serialize_heap.push((miss.heap_key, miss.part_idx, miss.cacheable()));
        }
        probe.hits[miss.part_idx] = Some(arc);
    }

    let mut new_ecast_shards_to_cache: Vec<(
        Hash128,
        Arc<PartitionErasedCastFacts>,
        Hash128,
        usize,
    )> = Vec::new();
    for (task, arc) in ecast_scanned {
        match task {
            EcastScanTask::WholePart { m_idx } => {
                let miss = &probe.miss_parts[m_idx];
                if miss.cacheable() {
                    if let Some(ram) = stage1_ram {
                        let est = std::mem::size_of::<PartitionErasedCastFacts>()
                            .saturating_add(miss.item_names.len().saturating_mul(128));
                        ram.insert_ecast(miss.ecast_key, Arc::clone(&arc), est);
                    }
                }
                if (cache.is_some() && miss.cacheable()) || phase_c_ram.is_some() {
                    to_serialize_ecast.push((miss.ecast_key, miss.part_idx, miss.cacheable()));
                }
                probe.ecast_hits[miss.part_idx] = Some(arc);
            }
            EcastScanTask::MicroShard { m_idx, s_idx } => {
                let bytes = arc.to_wire_bytes();
                let content_hash = Hash128::of(&bytes);
                let est = bytes.len().saturating_mul(2).max(128);
                let shard = &mut ecast_sharded_by_miss[m_idx]
                    .as_mut()
                    .expect("invariant: sharded ecast partition")[s_idx];
                new_ecast_shards_to_cache.push((shard.key, Arc::clone(&arc), content_hash, est));
                shard.hit = Some((arc, content_hash));
            }
        }
    }
    if let Some(pc) = phase_c_ram {
        if !new_ecast_shards_to_cache.is_empty() {
            pc.insert_ecast_micro_shards_batch(new_ecast_shards_to_cache);
        }
    }

    let all_heap_facts: Vec<Arc<PartitionHeapFacts>> = probe
        .hits
        .into_iter()
        .map(|slot| slot.expect("invariant: every partition has PartitionHeapFacts"))
        .collect();

    let any_sharded_ecast = ecast_sharded_by_miss.iter().any(Option::is_some);
    let (all_ecast_facts, ecast_sharded_hashes) = if !any_sharded_ecast {
        let whole_ecast: Vec<Arc<PartitionErasedCastFacts>> = probe
            .ecast_hits
            .into_iter()
            .map(|slot| slot.expect("invariant: every partition has PartitionErasedCastFacts"))
            .collect();
        serialize_and_persist_stage1c_facts(
            cache,
            phase_c_ram,
            ctx.part_ids,
            &all_heap_facts,
            &whole_ecast,
            &to_serialize_heap,
            &to_serialize_ecast,
            &mut probe.heap_content_hashes,
            &mut probe.ecast_content_hashes,
            pending_disk_writes,
        );
        (whole_ecast, None)
    } else {
        // Serialize missed whole heap partitions (and any unsharded ecast partitions) first.
        let mut whole_ecast_placeholders: Vec<Option<Arc<PartitionErasedCastFacts>>> =
            probe.ecast_hits;
        if !to_serialize_heap.is_empty() || !to_serialize_ecast.is_empty() {
            serialize_and_persist_stage1c_facts_opt_ecast(
                cache,
                phase_c_ram,
                ctx.part_ids,
                &all_heap_facts,
                &whole_ecast_placeholders,
                &to_serialize_heap,
                &to_serialize_ecast,
                &mut probe.heap_content_hashes,
                &mut probe.ecast_content_hashes,
                pending_disk_writes,
            );
        }
        // Build flattened deterministic `all_ecast_facts` and optional `ecast_sharded_hashes`
        // aligned 1:1 in partition order (with sharded partitions expanded in bucket order).
        type ResolvedEcastShard = (Arc<PartitionErasedCastFacts>, Hash128);
        let mut part_to_shards: Vec<Option<Vec<ResolvedEcastShard>>> =
            (0..whole_ecast_placeholders.len()).map(|_| None).collect();
        for (miss, sharded_opt) in probe.miss_parts.iter().zip(ecast_sharded_by_miss) {
            if let Some(shards) = sharded_opt {
                let resolved: Vec<ResolvedEcastShard> = shards
                    .into_iter()
                    .map(|s| s.hit.expect("invariant: every ecast shard hit or scanned"))
                    .collect();
                part_to_shards[miss.part_idx] = Some(resolved);
            }
        }
        let mut flat_ecast: Vec<Arc<PartitionErasedCastFacts>> = Vec::new();
        let mut flat_hashes: Option<Vec<Hash128>> = phase_c_ram.map(|_| Vec::new());
        // Pre-resolve content hashes for any whole-partition ecast hits that lack one yet.
        let whole_missing_idx: Vec<usize> = if phase_c_ram.is_some() {
            whole_ecast_placeholders
                .iter()
                .enumerate()
                .filter_map(|(i, slot)| {
                    (slot.is_some()
                        && part_to_shards[i].is_none()
                        && probe.ecast_content_hashes[i].is_none())
                    .then_some(i)
                })
                .collect()
        } else {
            Vec::new()
        };
        if let (Some(pc), false) = (phase_c_ram, whole_missing_idx.is_empty()) {
            let query_keys: Vec<ErasedCastFactsKey> = whole_missing_idx
                .iter()
                .filter(|&&i| probe.part_cacheable[i])
                .map(|&i| probe.ecast_keys[i])
                .collect();
            let mut hits = pc.get_ecast_content_hashes_batch(&query_keys).into_iter();
            let mut to_memo = Vec::new();
            for i in whole_missing_idx {
                let cached = if probe.part_cacheable[i] {
                    hits.next().flatten()
                } else {
                    None
                };
                let h = cached.unwrap_or_else(|| {
                    let bytes = whole_ecast_placeholders[i]
                        .as_ref()
                        .expect("checked is_some")
                        .to_wire_bytes();
                    let h = Hash128::of(&bytes);
                    if probe.part_cacheable[i] {
                        to_memo.push((probe.ecast_keys[i], h));
                    }
                    h
                });
                probe.ecast_content_hashes[i] = Some(h);
            }
            if !to_memo.is_empty() {
                pc.insert_ecast_content_hashes_batch(to_memo);
            }
        }
        for (p_idx, (whole_slot, shards_opt)) in whole_ecast_placeholders
            .iter_mut()
            .zip(part_to_shards)
            .enumerate()
        {
            if let Some(shards) = shards_opt {
                for (arc, h) in shards {
                    flat_ecast.push(arc);
                    if let Some(ref mut hs) = flat_hashes {
                        hs.push(h);
                    }
                }
            } else {
                let arc = whole_slot
                    .take()
                    .expect("invariant: unsharded partition has whole PartitionErasedCastFacts");
                flat_ecast.push(arc);
                if let Some(ref mut hs) = flat_hashes {
                    hs.push(
                        probe.ecast_content_hashes[p_idx]
                            .expect("invariant: whole ecast content hash resolved above"),
                    );
                }
            }
        }
        (flat_ecast, flat_hashes)
    };

    Some(PartitionHeapAndEcastFacts {
        heap_facts: all_heap_facts,
        ecast_facts: all_ecast_facts,
        heap_content_hashes: probe.heap_content_hashes,
        ecast_content_hashes: probe.ecast_content_hashes,
        ecast_sharded_hashes,
    })
}

/// Decodes (into `table`, preserving any already-decoded or `EvictedFn` items) the exact external
/// sibling items whose signature/semantic metadata is queried by `extract_single_item_ptr_world`
/// (`PtrItemLookup::fn_sig_by_name`, `fn_sig_by_id`, `standard_op`) and `byte_views::effects`
/// (`target.jir.semantic()`) while scanning `miss_parts`.
///
/// Without this, warm incremental links (where sibling partitions stay `LinkJir::Encoded`) drop
/// cross-partition `FnParam`/`FnRet <-> IndirectSig` edges and `StandardOperation` classifications
/// that cold builds (where sibling partitions were decoded) include, causing both a cold/warm
/// `PtrWorldPlan` divergence and cascading Stage 2 cache misses across all sibling partitions
/// importing from the missed partition.
pub(super) struct ItemHeapKeyEnv<'a> {
    base_digest: Hash128,
    need_origins: bool,
    object_enum_hashes: LookupMap<ObjSectionKey, Hash128>,
    tid_fold_scope: &'a BTreeSet<JsName>,
    panic_hooks: Option<&'a BTreeSet<JsName>>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper assembling Stage 1c per-item heap & ecast key environment"
)]
pub(super) fn build_item_heap_key_env_cached<'a>(
    table: &BTreeMap<JsName, LinkItem>,
    miss_parts: &[HeapMissPartition],
    std_crate_ids: &BTreeSet<u64>,
    enum_repr: &EnumReprPlan,
    enum_repr_digest: Hash128,
    pod_flat: &PodFlatPlan,
    opts: &Opts,
    opts_digest: Hash128,
    tid_fold_scope: &'a BTreeSet<JsName>,
    panic_hooks: Option<&'a BTreeSet<JsName>>,
    phase_c: Option<&PhaseCAnalysesMemCache>,
) -> ItemHeapKeyEnv<'a> {
    let mut base = Hasher128::new();
    base.write(b"mires.daemon.item_heap_fact.v2\0");
    base.write(&exe_fingerprint().to_bytes());
    base.write(&PARTITION_HEAP_FACTS_SCHEMA.to_le_bytes());
    base.write(&opts_digest.to_bytes());
    base.write(&(std_crate_ids.len() as u64).to_le_bytes());
    for &cid in std_crate_ids {
        base.write(&cid.to_le_bytes());
    }
    let pod_types: Vec<mires_object::jir::types::TypeId> = pod_flat.types().collect();
    base.write(&(pod_types.len() as u64).to_le_bytes());
    for ty in pod_types {
        hash_type_id(&mut base, ty);
    }
    let base_digest = base.finish();

    let mut seen_objs: LookupSet<ObjSectionKey> = LookupSet::new();
    let mut unique_objs: Vec<(ObjSectionKey, &mires_object::object::Object)> = Vec::new();
    for miss in miss_parts {
        if !miss.need_heap() && !miss.need_ecast() {
            continue;
        }
        for name in &miss.item_names {
            let Some(item) = table.get(name) else {
                continue;
            };
            let Some(obj) = backing_object(&item.jir) else {
                continue;
            };
            let obj_key = (
                object_section_checksum(obj, SectionId::Interns),
                object_section_checksum(obj, SectionId::Summaries),
            );
            if seen_objs.insert(obj_key) {
                unique_objs.push((obj_key, obj));
            }
        }
    }
    let object_enum_hashes =
        resolve_object_enum_repr_hashes(&unique_objs, enum_repr, enum_repr_digest, phase_c);

    ItemHeapKeyEnv {
        base_digest,
        need_origins: partition::needs_origins(opts),
        object_enum_hashes,
        tid_fold_scope,
        panic_hooks,
    }
}

#[cfg(test)]
pub(super) fn build_item_heap_key_env<'a>(
    table: &BTreeMap<JsName, LinkItem>,
    miss_parts: &[HeapMissPartition],
    std_crate_ids: &BTreeSet<u64>,
    enum_repr: &EnumReprPlan,
    pod_flat: &PodFlatPlan,
    tid_fold_scope: &'a BTreeSet<JsName>,
    panic_hooks: Option<&'a BTreeSet<JsName>>,
) -> ItemHeapKeyEnv<'a> {
    let default_opts = Opts::default();
    let opts_digest = super::thin_lto_opts_hash(&default_opts);
    let enum_repr_digest = super::repr_probe::compute_enum_repr_plan_digest(enum_repr);
    build_item_heap_key_env_cached(
        table,
        miss_parts,
        std_crate_ids,
        enum_repr,
        enum_repr_digest,
        pod_flat,
        &default_opts,
        opts_digest,
        tid_fold_scope,
        panic_hooks,
        None,
    )
}

/// Pure S2 per-item cache key for `ItemHeapFactsMemCache` (usable BEFORE decoding/building).
///
/// Covers both JIR `Fn` items AND non-Fn items (`Static`, `Vtable`, `Const`, `Alloc`, `Import`)
/// as well as JS-only fallback functions, failing closed (`None`) for items touched by
/// `type_id_fold` / `fold_unused_custom_panic_hook` or body-bearing items without a backing object.
pub(super) fn compute_item_heap_fact_key_s2(
    name: &JsName,
    item: &LinkItem,
    table: &BTreeMap<JsName, LinkItem>,
    env: &ItemHeapKeyEnv<'_>,
) -> Option<ItemHeapFactKey> {
    if env.tid_fold_scope.contains(name)
        || env.panic_hooks.is_some_and(|hooks| hooks.contains(name))
    {
        return None;
    }

    let has_body = item.jir.has_body();
    let mut hasher = Hasher128::new();
    hasher.write(&env.base_digest.to_bytes());
    hash_str(&mut hasher, name.as_str());
    hash_item_kind(&mut hasher, item.kind);
    hash_str(&mut hasher, &item.crate_name);
    hash_str(&mut hasher, &item.debug_path);
    hash_linkage(&mut hasher, &item.linkage);
    hash_allocator_provider(&mut hasher, item.allocator_provider);
    hasher.write(&[
        u8::from(item.dts.is_some()),
        u8::from(has_body),
        u8::from(item.synthesized.is_some()),
        u8::from(!item.zombies.is_empty()),
    ]);
    if item.js.is_empty() {
        hasher.write(&[0]);
    } else {
        hasher.write(&[1]);
        hasher.write(&Hash128::of(item.js.as_bytes()).to_bytes());
    }

    if has_body {
        if !matches!(
            item.kind,
            ItemKind::Fn | ItemKind::Static | ItemKind::Vtable
        ) {
            return None;
        }
        let summary = item.jir.summary()?;
        let sem_hash = summary.semantic_hash()?;
        let obj = backing_object(&item.jir)?;
        let obj_key = (
            object_section_checksum(obj, SectionId::Interns),
            object_section_checksum(obj, SectionId::Summaries),
        );
        let &enum_repr_hash = env.object_enum_hashes.get(&obj_key)?;
        hasher.write(&enum_repr_hash.to_bytes());
        hash_semantic_key(&mut hasher, &summary.key);
        hasher.write(&sem_hash.to_bytes());
        hash_opt_abi(&mut hasher, summary.abi());
        hasher.write(&summary.class().0.to_le_bytes());
        hash_opt_type_id(&mut hasher, summary.thin().and_then(|t| t.drop_glue_ty()));
        if let Some(thin) = summary.thin().filter(|t| t.has_canonical_hashes()) {
            hasher.write(&[1]);
            hasher.write(&thin.types_hash.to_bytes());
            if item.kind == ItemKind::Fn
                && (env.need_origins || thin.flags.contains(ThinFlags::MAY_READ_ORIGIN_SPANS))
            {
                hasher.write(&[1]);
                hasher.write(&thin.origin_full_hash.to_bytes());
            } else {
                hasher.write(&[0]);
            }
        } else {
            hasher.write(&[0]);
            let interns_hash = section_checksum(obj, SectionId::Interns)?;
            hasher.write(&interns_hash.to_bytes());
            if item.kind == ItemKind::Fn && env.need_origins {
                hash_opt_hash(
                    &mut hasher,
                    object_section_checksum(obj, SectionId::Origins),
                );
            }
        }
    } else if let Some(summary) = item.jir.summary() {
        hasher.write(&[1]);
        hash_semantic_key(&mut hasher, &summary.key);
        hash_opt_hash(&mut hasher, summary.semantic_hash());
        hash_opt_abi(&mut hasher, summary.abi());
    } else {
        hasher.write(&[0]);
    }

    hasher.write(&(item.refs.len() as u64).to_le_bytes());
    if item.kind == ItemKind::Fn {
        for dep_name in &item.refs {
            hash_str(&mut hasher, dep_name.as_str());
            if let Some(dep) = table.get(dep_name) {
                hasher.write(&[1]);
                hash_str(&mut hasher, &dep.crate_name);
                hash_str(&mut hasher, &dep.debug_path);
                if let Some(dep_sum) = dep.jir.summary() {
                    match dep_sum.key.item.map(|id| id.definition.crate_id) {
                        Some(cid) => {
                            hasher.write(&[1]);
                            hasher.write(&cid.to_le_bytes());
                        }
                        None => hasher.write(&[0]),
                    }
                    if let Some(phys) = valid_physical(dep_sum) {
                        hasher.write(&[1]);
                        hash_type_id(&mut hasher, phys.result.ty);
                        hasher.write(&(phys.parameters.len() as u64).to_le_bytes());
                        for param in &phys.parameters {
                            hash_type_id(&mut hasher, param.ty);
                        }
                    } else {
                        hasher.write(&[2]);
                        hash_opt_hash(&mut hasher, dep_sum.semantic_hash());
                    }
                } else {
                    hasher.write(&[0]);
                }
                // Normalize `None` (Encoded warm dep) and `Some(BodySemantic::Ordinary)` (Decoded
                // cold dep) identically, and synthesize `DropGlue` from `ThinSummary::drop_glue_ty()`
                // when `dep` is still `Encoded`, so cold and warm builds derive identical
                // `ItemHeapFactKey`s.
                match dep.jir.semantic() {
                    Some(BodySemantic::Ordinary) | None => {
                        if let Some(drop_ty) = dep
                            .jir
                            .summary()
                            .and_then(ItemSummary::thin)
                            .and_then(|t| t.drop_glue_ty())
                        {
                            hasher.write(&[2]);
                            hash_type_id(&mut hasher, drop_ty);
                        } else {
                            hasher.write(&[0]);
                        }
                    }
                    Some(BodySemantic::DropGlue { ty, .. }) => {
                        hasher.write(&[2]);
                        hash_type_id(&mut hasher, ty);
                    }
                    Some(sem) => {
                        let mut stack_buf = [0u8; 32];
                        let bytes = match postcard::to_slice(&sem, &mut stack_buf) {
                            Ok(slice) => std::borrow::Cow::Borrowed(&*slice),
                            Err(_) => std::borrow::Cow::Owned(
                                postcard::to_allocvec(&sem)
                                    .expect("BodySemantic serialization is infallible"),
                            ),
                        };
                        hasher.write(&[1]);
                        hasher.write(&(bytes.len() as u64).to_le_bytes());
                        hasher.write(&bytes);
                    }
                }
            } else {
                hasher.write(&[0]);
            }
        }
    } else {
        for dep_name in &item.refs {
            hash_str(&mut hasher, dep_name.as_str());
        }
    }

    Some(ItemHeapFactKey::from_hash(hasher.finish()))
}

#[cfg(test)]
pub(super) fn compute_item_heap_fact_key(
    name: &JsName,
    item: &LinkItem,
    table: &BTreeMap<JsName, LinkItem>,
    _prebuilt_funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    env: &ItemHeapKeyEnv<'_>,
) -> Option<ItemHeapFactKey> {
    compute_item_heap_fact_key_s2(name, item, table, env)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper coordinating external PtrItemLookup target hydration/decoding before scan"
)]
fn decode_ptr_world_external_sig_targets(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    miss_parts: &[HeapMissPartition],
    skip_cached_items: &LookupSet<JsName>,
    enum_repr: &EnumReprPlan,
    std_crate_ids: &BTreeSet<u64>,
    opts: &Opts,
    ram_caches: Option<&LinkCaches>,
    prebuilt: &mut Stage1PrebuiltState,
) {
    let mut to_decode: BTreeSet<JsName> = BTreeSet::new();
    let mut unresolved_item_ids: BTreeSet<ItemId> = BTreeSet::new();
    let prebuilt_funcs = &prebuilt.prebuilt_funcs;

    for miss in miss_parts {
        if !miss.need_heap() {
            continue;
        }
        for name in &miss.item_names {
            if skip_cached_items.contains(name) {
                continue;
            }
            let Some(Ok(vf)) = prebuilt_funcs.get(name) else {
                continue;
            };
            let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
                continue;
            };
            let func = vf.as_func();
            let ty_table = &interns.types;
            for block in &func.blocks {
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Const(tree) => {
                            let _ = visit_const_tree_refs(tree, &mut |cref| {
                                if let ConstTreeRef::Global(GlobalReference::Function(fref)) = cref
                                {
                                    if let Some(fname) = interns.str(fref.link_name) {
                                        if let Some((key, dep)) = table.get_key_value(fname) {
                                            if dep.jir.has_body() && !dep.jir.has_body_or_header() {
                                                to_decode.insert(key.clone());
                                            }
                                        }
                                    }
                                }
                                ControlFlow::<()>::Continue(())
                            });
                        }
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            from,
                            ..
                        } => match ty_table.get(ty_table.peeled(*from)).map(|d| &d.kind) {
                            Some(TypeKind::FnDef {
                                instance: Some(inst),
                                ..
                            })
                            | Some(TypeKind::Closure {
                                fn_pointer_shim: Some(inst),
                                ..
                            }) => {
                                if let Some(fname) = interns.str(inst.link_name) {
                                    if let Some((key, dep)) = table.get_key_value(fname) {
                                        if dep.jir.has_body() && !dep.jir.has_body_or_header() {
                                            to_decode.insert(key.clone());
                                        }
                                    } else {
                                        unresolved_item_ids.insert(inst.item);
                                    }
                                } else {
                                    unresolved_item_ids.insert(inst.item);
                                }
                            }
                            _ => {}
                        },
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            semantic:
                                CallSemantic::Ordinary
                                | CallSemantic::GlobalAllocator
                                | CallSemantic::RawParts,
                            ..
                        } => {
                            if let Some(cname) = interns.str(*link_name) {
                                if let Some((key, dep)) = table.get_key_value(cname) {
                                    if dep.jir.has_body() && !dep.jir.has_body_or_header() {
                                        let may_have_std_op =
                                            partition::is_core_or_alloc_item(dep, std_crate_ids)
                                                || matches!(
                                                    dep.crate_name.as_str(),
                                                    "std" | "mires_std"
                                                )
                                                || dep.debug_path.contains("mires_typed_");
                                        if may_have_std_op {
                                            to_decode.insert(key.clone());
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    if !unresolved_item_ids.is_empty() {
        for (name, dep) in table.iter() {
            if dep.kind == ItemKind::Fn
                && dep.jir.has_body()
                && !dep.jir.has_body_or_header()
                && dep
                    .jir
                    .summary()
                    .and_then(|s| s.key.item)
                    .is_some_and(|id| unresolved_item_ids.contains(&id))
            {
                to_decode.insert(name.clone());
            }
        }
    }

    if !to_decode.is_empty() {
        let candidates: Vec<JsName> = to_decode.into_iter().collect();
        let decode_vec =
            hydrate_stage1_pre_abi_hits(table, &candidates, enum_repr, opts, ram_caches, prebuilt);
        if !decode_vec.is_empty() {
            partition::decode_name_set(dcx, table, &decode_vec, opts);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-pass Stage 1c wire serialization computing content hashes and queueing or writing disk caches together"
)]
fn serialize_and_persist_stage1c_facts(
    cache: Option<&PartitionCache>,
    phase_c: Option<&PhaseCAnalysesMemCache>,
    part_ids: &[PartitionId],
    all_heap_facts: &[Arc<PartitionHeapFacts>],
    all_ecast_facts: &[Arc<PartitionErasedCastFacts>],
    to_serialize_heap: &[(HeapFactsKey, usize, bool)],
    to_serialize_ecast: &[(ErasedCastFactsKey, usize, bool)],
    heap_content_hashes: &mut [Option<Hash128>],
    ecast_content_hashes: &mut [Option<Hash128>],
    pending_disk_writes: Option<&mut PendingStage1cDiskWrites>,
) {
    let ecast_refs: Vec<Option<Arc<PartitionErasedCastFacts>>> = all_ecast_facts
        .iter()
        .map(|a| Some(Arc::clone(a)))
        .collect();
    serialize_and_persist_stage1c_facts_opt_ecast(
        cache,
        phase_c,
        part_ids,
        all_heap_facts,
        &ecast_refs,
        to_serialize_heap,
        to_serialize_ecast,
        heap_content_hashes,
        ecast_content_hashes,
        pending_disk_writes,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-pass Stage 1c wire serialization supporting sharded ecast placeholders and deferred disk writes"
)]
fn serialize_and_persist_stage1c_facts_opt_ecast(
    cache: Option<&PartitionCache>,
    phase_c: Option<&PhaseCAnalysesMemCache>,
    part_ids: &[PartitionId],
    all_heap_facts: &[Arc<PartitionHeapFacts>],
    all_ecast_facts: &[Option<Arc<PartitionErasedCastFacts>>],
    to_serialize_heap: &[(HeapFactsKey, usize, bool)],
    to_serialize_ecast: &[(ErasedCastFactsKey, usize, bool)],
    heap_content_hashes: &mut [Option<Hash128>],
    ecast_content_hashes: &mut [Option<Hash128>],
    mut pending_disk_writes: Option<&mut PendingStage1cDiskWrites>,
) {
    struct SerializedPartFact<K> {
        key: K,
        part_idx: usize,
        cacheable: bool,
        content_hash: Hash128,
        deferred: Option<Vec<u8>>,
        deferred_heap_fact: Option<Arc<PartitionHeapFacts>>,
    }
    let defer_disk = pending_disk_writes.is_some();
    if !to_serialize_heap.is_empty() {
        let hashes: Vec<SerializedPartFact<HeapFactsKey>> =
            crate::profile::time("thin_lto.stage1_heap.write", || {
                let work = |&(key, part_idx, cacheable): &(HeapFactsKey, usize, bool)| {
                    // Fast path: if the freshly built `PartitionHeapFacts` equals the previous
                    // link's cached `PartitionHeapFacts` for this partition (`==`), reuse its
                    // exact wire `content_hash` immediately and defer `to_wire_bytes()` + disk
                    // write to the background I/O thread overlapping `finalize_stage1_plan`.
                    if defer_disk {
                        if let Some((prev_arc, prev_hash)) = phase_c
                            .and_then(|pc| pc.get_stage1_prev_heap_facts(&part_ids[part_idx]))
                        {
                            if *prev_arc == *all_heap_facts[part_idx] {
                                return SerializedPartFact {
                                    key,
                                    part_idx,
                                    cacheable,
                                    content_hash: prev_hash,
                                    deferred: None,
                                    deferred_heap_fact: (cacheable && cache.is_some())
                                        .then(|| Arc::clone(&all_heap_facts[part_idx])),
                                };
                            }
                        }
                    }
                    let bytes = all_heap_facts[part_idx].to_wire_bytes();
                    let content_hash = Hash128::of(&bytes);
                    let deferred = if cacheable && cache.is_some() {
                        if defer_disk {
                            Some(bytes)
                        } else {
                            if let Some(c) = cache {
                                if c.write_heap_facts(key, &bytes).is_err() {
                                    // Non-fatal cache write error; next link recomputes cleanly.
                                }
                            }
                            None
                        }
                    } else {
                        None
                    };
                    SerializedPartFact {
                        key,
                        part_idx,
                        cacheable,
                        content_hash,
                        deferred,
                        deferred_heap_fact: None,
                    }
                };
                if to_serialize_heap.len() > 1 && crate::par::num_threads() > 1 {
                    crate::par::map(to_serialize_heap, work)
                } else {
                    to_serialize_heap.iter().map(work).collect()
                }
            });
        let mut to_memo: Vec<(HeapFactsKey, Hash128)> = Vec::new();
        let mut prev_updates: Vec<(PartitionId, Arc<PartitionHeapFacts>, Hash128)> = Vec::new();
        for item in hashes {
            heap_content_hashes[item.part_idx] = Some(item.content_hash);
            if item.cacheable {
                to_memo.push((item.key, item.content_hash));
            }
            if item.deferred_heap_fact.is_none() {
                prev_updates.push((
                    part_ids[item.part_idx].clone(),
                    Arc::clone(&all_heap_facts[item.part_idx]),
                    item.content_hash,
                ));
            }
            if let Some(pending) = pending_disk_writes.as_deref_mut() {
                if let Some(bytes) = item.deferred {
                    pending.heap.push((item.key, bytes));
                } else if let Some(facts_arc) = item.deferred_heap_fact {
                    pending.heap_facts.push((item.key, facts_arc));
                }
            }
        }
        if let Some(pc) = phase_c {
            if !to_memo.is_empty() {
                pc.insert_heap_content_hashes_batch(to_memo);
            }
            if !prev_updates.is_empty() {
                pc.insert_stage1_prev_heap_facts_batch(prev_updates);
            }
        }
    }
    if !to_serialize_ecast.is_empty() {
        let hashes: Vec<SerializedPartFact<ErasedCastFactsKey>> =
            crate::profile::time("thin_lto.stage1_ecast.write", || {
                let work = |&(key, part_idx, cacheable): &(ErasedCastFactsKey, usize, bool)| {
                    let bytes = all_ecast_facts[part_idx]
                        .as_ref()
                        .expect("invariant: unsharded ecast entry present for serialization")
                        .to_wire_bytes();
                    let content_hash = Hash128::of(&bytes);
                    let deferred = if cacheable && cache.is_some() {
                        if defer_disk {
                            Some(bytes)
                        } else {
                            if let Some(c) = cache {
                                if c.write_erased_cast_facts(key, &bytes).is_err() {
                                    // Non-fatal cache write error; next link recomputes cleanly.
                                }
                            }
                            None
                        }
                    } else {
                        None
                    };
                    SerializedPartFact {
                        key,
                        part_idx,
                        cacheable,
                        content_hash,
                        deferred,
                        deferred_heap_fact: None,
                    }
                };
                if to_serialize_ecast.len() > 1 && crate::par::num_threads() > 1 {
                    crate::par::map(to_serialize_ecast, work)
                } else {
                    to_serialize_ecast.iter().map(work).collect()
                }
            });
        let mut to_memo: Vec<(ErasedCastFactsKey, Hash128)> = Vec::new();
        for item in hashes {
            ecast_content_hashes[item.part_idx] = Some(item.content_hash);
            if item.cacheable {
                to_memo.push((item.key, item.content_hash));
            }
            if let (Some(pending), Some(bytes)) =
                (pending_disk_writes.as_deref_mut(), item.deferred)
            {
                pending.ecast.push((item.key, bytes));
            }
        }
        if let Some(pc) = phase_c {
            if !to_memo.is_empty() {
                pc.insert_ecast_content_hashes_batch(to_memo);
            }
        }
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
    all_ecast_facts: &[Arc<PartitionErasedCastFacts>],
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
    let refs: Vec<&PartitionErasedCastFacts> = all_ecast_facts.iter().map(Arc::as_ref).collect();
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
                    .is_some_and(|it| it.jir.has_body() && !it.jir.has_body_or_header());
                if needs_decode {
                    partition::decode_name_set(dcx, table, std::slice::from_ref(name), opts);
                }
                let ready = table
                    .get(name)
                    .is_some_and(|it| it.jir.has_body_or_header() && it.jir.interns().is_some());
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
                .is_some_and(|it| it.jir.has_body() && !it.jir.has_body_or_header())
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
