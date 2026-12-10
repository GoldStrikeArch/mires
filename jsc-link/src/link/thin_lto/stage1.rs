//! Stage 1 ThinLTO whole-program summary solver.
//!
//! Solves global lowering flags, closed-world CHA, summary-backed vtable/drop-glue indexes,
//! whole-program sole-caller / partition-local callee sets, cross-partition inline import lists,
//! and narrow per-partition cache keys solely from S2 [`ItemSummary`] + [`ThinSummary`] metadata
//! in `O(|reachable| + |edges|)` with **zero** S3 body decoding or S1 `Interns` inflation.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{BuildHasher, Hasher};

use rcgjs_object::artifact::EntryRole;
use rcgjs_object::item::{AllocShimBody, AllocatorProvider, SynthesizedItem, ZombieKind};
use rcgjs_object::jir::hash::{Hash128, Hasher128};
use rcgjs_object::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId};
use rcgjs_object::jir::types::TypeId;
use rcgjs_object::object::{BlobRef, ItemKind, Linkage, Object, SectionId};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::{HeapPlan, TypedHeapMode};
use crate::analysis::str_provenance::{self, StrProvenanceMode};
use crate::item::{JsName, LinkItem, LinkJir};
use crate::jir::summary::{
    ItemSummary, PhysicalSummary, SemanticKey, ThinFlags, ThinSummary, PHYSICAL_SUMMARY_FORMAT,
    THIN_SUMMARY_FORMAT,
};
use crate::link::partition::{
    self, cache::exe_fingerprint, needs_origins, partition_id_for_with_cgu, CguPartitionMap,
    PartitionId,
};
use crate::opts::Opts;

/// Domain-separation tag for Stage 2 ThinLTO partition cache keys.
pub(crate) const THIN_LTO_CACHE_TAG: &[u8] = b"mires.thin_lto.slice.v3\0";

/// Upper bound on cross-partition callee bodies imported read-only into any single partition.
const MAX_IMPORTS_PER_PARTITION: usize = 256;

const IMPORT_ALWAYS_MAX_BYTES: u64 = 640;
const IMPORT_PURE_LEAF_MAX_BYTES: u64 = 320;
const IMPORT_IN_LOOP_MAX_BYTES: u64 = 512;
const IMPORT_CONST_ARG_MAX_BYTES: u64 = 384;
const IMPORT_SOLE_CALLER_MAX_BYTES: u64 = 1_024;
const IMPORT_GENERAL_MAX_BYTES: u64 = 192;
const IMPORT_CLEANUP_SMALL_MAX_BYTES: u64 = 128;

/// Per-partition narrow slice of [`ThinLtoPlan`] whose `full_key` keys the Stage 2 disk cache.
///
/// Contains ONLY facts relevant to `partition` (its items, its selected cross-partition inline
/// imports, its external deps, its relevant CHA unique vtables, and compact global flags) so edits
/// to unrelated crates/partitions never invalidate this partition's cached optimized JS.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ThinLtoPartitionSlice {
    pub(crate) partition: PartitionId,
    pub(crate) items: Vec<JsName>,
    /// Cross-partition callee names selected by Stage 1 for read-only import & inlining into this
    /// partition.
    pub(crate) inline_imports: BTreeSet<JsName>,
    /// Direct external dependency names referenced by items in this partition (excluding `items`
    /// itself).
    pub(crate) external_deps: BTreeSet<JsName>,
    /// Subset of Stage 1 CHA unique vtables relevant when this partition has virtual calls.
    pub(crate) relevant_cha: BTreeMap<DefinitionId, JsName>,
    /// Partition-local private callees whose EVERY live referrer lies inside `partition`
    /// (eligible for zero-retry partition-local sole-caller inlining / private ABI).
    pub(crate) local_only_callees: BTreeSet<JsName>,
    /// Deterministic narrow cache key covering
    /// `(exe_fp, opts_hash, global_flags, items, inline_imports, external_deps, relevant_cha)`.
    pub(crate) full_key: Hash128,
}

/// Whole-program Stage 1 ThinLTO plan solved solely over S2 summaries (zero body decoding).
#[derive(Clone, Debug)]
pub(crate) struct ThinLtoPlan {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "whole-program partition map retained for Stage 1 diagnostics and tests"
        )
    )]
    pub(crate) partitions: BTreeMap<PartitionId, Vec<JsName>>,
    pub(crate) slices: BTreeMap<PartitionId, ThinLtoPartitionSlice>,
    pub(crate) fat_str: bool,
    pub(crate) track_panic_unwind: bool,
    pub(crate) byte_views: ByteViewPlan,
    pub(crate) heap: HeapPlan,
    /// Unique live vtable per principal trait (empty if open-world / disqualified).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "global CHA map retained for Stage 1 diagnostics and tests; Stage 2 reads per-partition slices"
        )
    )]
    pub(crate) cha_unique_vtables: BTreeMap<DefinitionId, JsName>,
    /// `(concrete_ty, principal_trait) -> vtable JsName` built directly from S2 `ThinVtableFact`.
    pub(crate) vtables_from_summary: BTreeMap<(TypeId, Option<DefinitionId>), JsName>,
    /// `dropped_ty -> drop_glue JsName` built directly from S2 `ThinSummary::drop_glue_ty`.
    pub(crate) drop_glue_from_summary: BTreeMap<TypeId, JsName>,
    /// Callees with exactly one live caller across the whole program (`callee -> sole_caller`).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "global sole-caller map retained for Stage 1 diagnostics and tests"
        )
    )]
    pub(crate) sole_callers: BTreeMap<JsName, JsName>,
    /// Whether any reachable item lacked a valid `ThinSummary` (forces conservative fallbacks).
    pub(crate) any_missing_summary: bool,
}

/// Stage 1 entry point: solves [`ThinLtoPlan`] solely from S2 summaries in
/// `O(|reachable| + |edges|)` using fallback partitioning (without CGU provenance).
#[cfg(test)]
pub(crate) fn solve_stage1(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    bigint_prefix: Option<&str>,
) -> ThinLtoPlan {
    solve_stage1_with_cgu(
        table,
        reachable,
        opts,
        bigint_prefix,
        &CguPartitionMap::default(),
    )
}

/// Stage 1 entry point using CGU-aligned partitioning from `cgu_map`.
pub(crate) fn solve_stage1_with_cgu(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    bigint_prefix: Option<&str>,
    cgu_map: &CguPartitionMap,
) -> ThinLtoPlan {
    solve_stage1_with_str_prov_mode_and_cgu(
        table,
        reachable,
        opts,
        bigint_prefix,
        str_provenance::env_mode(),
        cgu_map,
    )
}

/// Deterministic Stage 1 entry point with an explicit [`StrProvenanceMode`].
#[cfg(test)]
pub(crate) fn solve_stage1_with_str_prov_mode(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    bigint_prefix: Option<&str>,
    str_prov_mode: StrProvenanceMode,
) -> ThinLtoPlan {
    solve_stage1_with_str_prov_mode_and_cgu(
        table,
        reachable,
        opts,
        bigint_prefix,
        str_prov_mode,
        &CguPartitionMap::default(),
    )
}

/// Deterministic Stage 1 entry point with an explicit [`StrProvenanceMode`] and CGU partition map.
pub(crate) fn solve_stage1_with_str_prov_mode_and_cgu(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    bigint_prefix: Option<&str>,
    str_prov_mode: StrProvenanceMode,
    cgu_map: &CguPartitionMap,
) -> ThinLtoPlan {
    let _scope = crate::profile::scope("thin_lto.stage1");

    let (entries, reach_index, has_missing_table_item) = build_reachable_index(table, reachable);
    let (part_ids, part_items, item_part) = partition_dense_entries(&entries, cgu_map);
    let core_and_alloc_ids = partition::discover_core_and_alloc_crate_ids(table);

    let scan = scan_summaries_dense(
        table,
        &entries,
        &reach_index,
        &item_part,
        &core_and_alloc_ids,
        has_missing_table_item,
    );
    let globals = solve_globals(table, &entries, opts, &scan, str_prov_mode);
    let extra_roots: BTreeSet<&str> = opts.link.roots.iter().map(String::as_str).collect();
    let sole_caller_of = if has_missing_table_item {
        vec![NO_SOLE_CALLER; entries.len()]
    } else {
        compute_sole_callers_dense(&entries, &extra_roots, &scan)
    };

    let opts_digest = thin_lto_opts_hash(opts);
    let cha_digest = compute_cha_digest(&globals.cha_unique_vtables, &entries, &reach_index, table);
    let load_origins = needs_origins(opts);
    let slice_ctx = SliceBuildCtx {
        table,
        entries: &entries,
        reach_index: &reach_index,
        opts,
        opts_digest,
        bigint_prefix,
        extra_roots: &extra_roots,
        core_and_alloc_ids: &core_and_alloc_ids,
        item_part: &item_part,
        callee_refs: &scan.callee_refs,
        self_recursive: &scan.self_recursive,
        sole_caller_of: &sole_caller_of,
        has_missing_table_item,
        globals: &globals,
        cha_digest,
        load_origins,
    };

    let mut part_order: Vec<usize> = (0..part_ids.len()).collect();
    let built_slices: Vec<(PartitionId, ThinLtoPartitionSlice)> =
        if part_order.len() > 4 && crate::par::num_threads() > 1 {
            // Schedule largest partitions first (LPT) so multi-thousand-item buckets never create
            // tail-straggler stalls while preserving exact deterministic BTreeMap collection.
            part_order.sort_unstable_by_key(|&p| (std::cmp::Reverse(part_items[p].len()), p));
            crate::par::map(&part_order, |&p_idx| {
                let pid = &part_ids[p_idx];
                (
                    pid.clone(),
                    build_partition_slice(&slice_ctx, p_idx as u32, pid, &part_items[p_idx]),
                )
            })
        } else {
            part_order
                .into_iter()
                .map(|p_idx| {
                    let pid = &part_ids[p_idx];
                    (
                        pid.clone(),
                        build_partition_slice(&slice_ctx, p_idx as u32, pid, &part_items[p_idx]),
                    )
                })
                .collect()
        };
    let slices: BTreeMap<PartitionId, ThinLtoPartitionSlice> = built_slices.into_iter().collect();

    #[cfg(test)]
    let partitions: BTreeMap<PartitionId, Vec<JsName>> = part_ids
        .into_iter()
        .zip(part_items)
        .map(|(pid, idxs)| {
            let names = idxs
                .into_iter()
                .map(|idx| entries[idx as usize].0.clone())
                .collect();
            (pid, names)
        })
        .collect();
    #[cfg(not(test))]
    let partitions: BTreeMap<PartitionId, Vec<JsName>> = BTreeMap::new();

    #[cfg(test)]
    let sole_callers = build_sole_callers_map(&entries, &sole_caller_of);
    #[cfg(not(test))]
    let sole_callers = BTreeMap::new();

    ThinLtoPlan {
        partitions,
        slices,
        fat_str: globals.fat_str,
        track_panic_unwind: globals.track_panic_unwind,
        byte_views: globals.byte_views,
        heap: globals.heap,
        cha_unique_vtables: globals.cha_unique_vtables,
        vtables_from_summary: scan.vtables_from_summary,
        drop_glue_from_summary: scan.drop_glue_from_summary,
        sole_callers,
        any_missing_summary: globals.any_missing_summary,
    }
}

/// Deterministic digest of all link/optimizer options that affect Stage 2 ThinLTO lowering.
pub(crate) fn thin_lto_opts_hash(opts: &Opts) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.opts.v2\0");
    hasher.write(&partition::compute_opts_hash(opts).to_bytes());
    let opt_tuple = (opts.link.flat_abi, opts.link.thin_lto);
    let opt_bytes = postcard::to_allocvec(&opt_tuple)
        .expect("postcard serialization of ThinLTO opts is infallible");
    hash_bytes(&mut hasher, &opt_bytes);
    hasher.finish()
}

// -------------------------------------------------------------------------------------------
// Dense indexing & fast lookup-only string index (never iterated)
// -------------------------------------------------------------------------------------------

const FAST_HASH_K: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Clone, Copy, Default)]
struct FastStrBuildHasher;

struct FastStrHasher(u64);

impl BuildHasher for FastStrBuildHasher {
    type Hasher = FastStrHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastStrHasher(0)
    }
}

impl Hasher for FastStrHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            let word = u64::from_le_bytes(chunk);
            h = (h.rotate_left(5) ^ word).wrapping_mul(FAST_HASH_K);
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            h = (h.rotate_left(5) ^ tail).wrapping_mul(FAST_HASH_K);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(FAST_HASH_K);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(FAST_HASH_K);
    }
}

/// Lookup-only deterministic string hash map (never iterated, so hash layout cannot affect output).
type FastStrMap<'a, V> = HashMap<&'a str, V, FastStrBuildHasher>;

type ReachEntries<'a> = Vec<(&'a JsName, &'a LinkItem)>;

fn build_reachable_index<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
) -> (ReachEntries<'a>, FastStrMap<'a, u32>, bool) {
    let n_threads = crate::par::num_threads();
    let (mut entries, has_missing_table_item) = if reachable.len() >= 1024 && n_threads > 1 {
        let n_chunks = (n_threads * 4).clamp(1, reachable.len());
        let chunk_size = reachable.len().div_ceil(n_chunks).max(1);
        let chunks: Vec<&[JsName]> = reachable.chunks(chunk_size).collect();
        let resolved: Vec<(ReachEntries<'a>, bool)> = crate::par::map(&chunks, |chunk| {
            let mut local = Vec::with_capacity(chunk.len());
            let mut missing = false;
            for name in *chunk {
                match table.get_key_value(name) {
                    Some(pair) => local.push(pair),
                    None => missing = true,
                }
            }
            (local, missing)
        });
        let total: usize = resolved.iter().map(|(v, _)| v.len()).sum();
        let mut flat = Vec::with_capacity(total);
        let mut missing = false;
        for (mut local, m) in resolved {
            missing |= m;
            flat.append(&mut local);
        }
        (flat, missing)
    } else {
        let mut flat = Vec::with_capacity(reachable.len());
        let mut missing = false;
        for name in reachable {
            match table.get_key_value(name) {
                Some(pair) => flat.push(pair),
                None => missing = true,
            }
        }
        (flat, missing)
    };

    entries.sort_unstable_by_key(|&(name, _)| name);
    entries.dedup_by(|a, b| a.0 == b.0);
    assert!(
        entries.len() < (u32::MAX - 1) as usize,
        "invariant: reachable item count fits in dense u32 index"
    );

    let mut reach_index = FastStrMap::with_capacity_and_hasher(entries.len(), FastStrBuildHasher);
    for (idx, &(name, _)) in entries.iter().enumerate() {
        reach_index.insert(name.as_str(), idx as u32);
    }
    (entries, reach_index, has_missing_table_item)
}

fn partition_dense_entries(
    entries: &[(&JsName, &LinkItem)],
    cgu_map: &CguPartitionMap,
) -> (Vec<PartitionId>, Vec<Vec<u32>>, Vec<u32>) {
    let n = entries.len();
    let n_threads = crate::par::num_threads();
    let grouped: BTreeMap<PartitionId, Vec<u32>> = if n >= 1024 && n_threads > 1 {
        let n_chunks = (n_threads * 4).clamp(1, n);
        let chunk_size = n.div_ceil(n_chunks).max(1);
        let ranges: Vec<std::ops::Range<usize>> = (0..n)
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(n))
            .collect();
        let locals: Vec<BTreeMap<PartitionId, Vec<u32>>> = crate::par::map(&ranges, |range| {
            let mut local: BTreeMap<PartitionId, Vec<u32>> = BTreeMap::new();
            for (offset, &(_, item)) in entries[range.clone()].iter().enumerate() {
                let pid = partition_id_for_with_cgu(item, cgu_map);
                local
                    .entry(pid)
                    .or_default()
                    .push((range.start + offset) as u32);
            }
            local
        });
        let mut combined: BTreeMap<PartitionId, Vec<u32>> = BTreeMap::new();
        for local in locals {
            for (pid, mut idxs) in local {
                match combined.entry(pid) {
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        slot.insert(idxs);
                    }
                    std::collections::btree_map::Entry::Occupied(mut slot) => {
                        slot.get_mut().append(&mut idxs);
                    }
                }
            }
        }
        combined
    } else {
        let mut combined: BTreeMap<PartitionId, Vec<u32>> = BTreeMap::new();
        for (idx, &(_, item)) in entries.iter().enumerate() {
            let pid = partition_id_for_with_cgu(item, cgu_map);
            combined.entry(pid).or_default().push(idx as u32);
        }
        combined
    };

    let mut part_ids = Vec::with_capacity(grouped.len());
    let mut part_items = Vec::with_capacity(grouped.len());
    let mut item_part = vec![0u32; n];
    for (pid, idxs) in grouped {
        let part_idx = part_ids.len() as u32;
        for &item_idx in &idxs {
            item_part[item_idx as usize] = part_idx;
        }
        part_ids.push(pid);
        part_items.push(idxs);
    }
    (part_ids, part_items, item_part)
}

// -------------------------------------------------------------------------------------------
// Summary-only whole-program scan
// -------------------------------------------------------------------------------------------

const NO_REFERRER: u32 = 0;
const MULTI_REFERRER: u32 = u32::MAX;
const NO_SOLE_CALLER: u32 = 0;

/// Compact per-callee referrer summary replacing whole-program `referrers` and
/// `direct_callees_by_caller` string maps with 8 bytes per reachable item.
#[derive(Clone, Copy, Debug, Default)]
struct CalleeRefInfo {
    /// `NO_REFERRER` = none, `1..=n` = unique live referrer `(idx + 1)`, `MULTI_REFERRER` = 2+.
    unique_referrer: u32,
    /// Whether `unique_referrer` is an `ItemKind::Fn` with a direct `call_count > 0` edge.
    unique_is_direct_fn: bool,
    /// Whether any live referrer belongs to a partition other than this callee's partition.
    has_external_referrer: bool,
}

impl CalleeRefInfo {
    #[inline]
    fn record(&mut self, caller_idx: u32, same_partition: bool, is_direct_fn: bool) {
        if !same_partition {
            self.has_external_referrer = true;
        }
        let encoded = caller_idx + 1;
        if self.unique_referrer == NO_REFERRER {
            self.unique_referrer = encoded;
            self.unique_is_direct_fn = is_direct_fn;
        } else if self.unique_referrer == encoded {
            self.unique_is_direct_fn |= is_direct_fn;
        } else {
            self.unique_referrer = MULTI_REFERRER;
            self.unique_is_direct_fn = false;
        }
    }

    #[inline]
    fn all_referrers_local(self) -> bool {
        self.unique_referrer != NO_REFERRER && !self.has_external_referrer
    }

    #[inline]
    fn sole_direct_fn_caller(self) -> Option<u32> {
        if self.unique_referrer != NO_REFERRER
            && self.unique_referrer != MULTI_REFERRER
            && self.unique_is_direct_fn
        {
            Some(self.unique_referrer - 1)
        } else {
            None
        }
    }
}

enum ChaSlot {
    Unique(u32),
    Disqualified,
}

#[derive(Default)]
struct SummaryScan {
    any_missing_summary: bool,
    any_uses_js_panic_error: bool,
    any_non_std_str_prov_sink: bool,
    any_raw_byte_deref: bool,
    any_host_or_zombie: bool,
    any_global_alloc: bool,
    any_non_rc_alloc: bool,
    any_box_or_unsize: bool,
    any_int_to_ptr: bool,
    any_touches_vec_internals: bool,
    any_touches_string_internals: bool,
    any_js_boundary_export: bool,
    any_vtable_missing_fact: bool,
    vtables_from_summary: BTreeMap<(TypeId, Option<DefinitionId>), JsName>,
    drop_glue_from_summary: BTreeMap<TypeId, JsName>,
    cha_slots: BTreeMap<DefinitionId, ChaSlot>,
    disqualified_traits: BTreeSet<DefinitionId>,
    callee_refs: Vec<CalleeRefInfo>,
    self_recursive: Vec<bool>,
}

#[derive(Default)]
struct ChunkScan {
    any_missing_summary: bool,
    any_uses_js_panic_error: bool,
    any_non_std_str_prov_sink: bool,
    any_raw_byte_deref: bool,
    any_host_or_zombie: bool,
    any_global_alloc: bool,
    any_non_rc_alloc: bool,
    any_box_or_unsize: bool,
    any_int_to_ptr: bool,
    any_touches_vec_internals: bool,
    any_touches_string_internals: bool,
    any_js_boundary_export: bool,
    any_vtable_missing_fact: bool,
    self_rec: Vec<u32>,
    ref_edges: Vec<(u32, u32, bool)>,
    vtables: Vec<((TypeId, Option<DefinitionId>), u32)>,
    drop_glues: Vec<(TypeId, u32)>,
    cha_vtables: Vec<(DefinitionId, u32)>,
    disqualified_traits: Vec<DefinitionId>,
}

struct GlobalDecisions {
    fat_str: bool,
    track_panic_unwind: bool,
    byte_views: ByteViewPlan,
    heap: HeapPlan,
    cha_unique_vtables: BTreeMap<DefinitionId, JsName>,
    any_missing_summary: bool,
}

fn valid_thin(item: &LinkItem) -> Option<&ThinSummary> {
    item.jir
        .summary()
        .and_then(ItemSummary::thin)
        .filter(|thin| thin.format == THIN_SUMMARY_FORMAT)
}

fn valid_physical(summary: &ItemSummary) -> Option<&PhysicalSummary> {
    summary.physical().filter(|phys| {
        phys.format == PHYSICAL_SUMMARY_FORMAT
            && Some(phys.semantic_hash) == summary.semantic_hash()
    })
}

fn item_has_virtual_call(item: &LinkItem) -> bool {
    let Some(summary) = item.jir.summary() else {
        return false;
    };
    if let Some(phys) = valid_physical(summary) {
        return phys.boundary.virtual_call;
    }
    valid_thin(item)
        .is_some_and(|thin| thin.flags.contains(ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL))
}

fn requires_thin_summary(item: &LinkItem) -> bool {
    item.jir.has_body()
        || matches!(
            item.kind,
            ItemKind::Fn | ItemKind::Static | ItemKind::Vtable
        )
}

fn scan_summary_chunk(
    table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    core_and_alloc_ids: &BTreeSet<u64>,
    range: std::ops::Range<usize>,
    str_prov_debug: bool,
) -> ChunkScan {
    let mut chunk = ChunkScan::default();
    let mut str_prov_debug_shown = 0usize;

    let start = range.start;
    for (offset, &(name, item)) in entries[range].iter().enumerate() {
        let idx_u32 = (start + offset) as u32;

        if item.kind == ItemKind::Import && item.name.as_str() != crate::link::SHIM_NAMESPACE {
            chunk.any_host_or_zombie = true;
        }
        if !item.zombies.is_empty() {
            chunk.any_host_or_zombie = true;
        }
        if (item.linkage.is_exported() && item.dts.is_some())
            || (item.kind == ItemKind::Static
                && (item.linkage.is_exported() || item.linkage.is_root() || item.dts.is_some()))
        {
            chunk.any_js_boundary_export = true;
        }

        let mut is_self_rec = false;
        for dep in &item.refs {
            if dep == name {
                is_self_rec = true;
            } else if let Some(&dep_idx) = reach_index.get(dep.as_str()) {
                chunk.ref_edges.push((dep_idx, idx_u32, false));
            }
        }

        let thin = valid_thin(item);
        if requires_thin_summary(item) && thin.is_none() {
            chunk.any_missing_summary = true;
        }
        let Some(thin) = thin else {
            if is_self_rec {
                chunk.self_rec.push(idx_u32);
            }
            continue;
        };

        let flags = thin.flags;
        chunk.any_uses_js_panic_error |= flags.contains(ThinFlags::USES_JS_PANIC_ERROR);
        if !partition::is_core_or_alloc_item(item, core_and_alloc_ids) {
            let sink = flags.contains(ThinFlags::HAS_STR_PROV_SINK);
            if sink && str_prov_debug && str_prov_debug_shown < 25 {
                str_prov_debug_shown += 1;
                let cid = item
                    .jir
                    .summary()
                    .and_then(|s| s.key.item)
                    .map(|id| id.definition.crate_id);
                eprintln!(
                    "[thin-str-prov] sink #{str_prov_debug_shown}: crate={} cid={cid:?} name={} path={}",
                    item.crate_name,
                    name.as_str(),
                    item.debug_path
                );
            }
            chunk.any_non_std_str_prov_sink |= sink;
        }
        chunk.any_raw_byte_deref |= flags.contains(ThinFlags::HAS_RAW_BYTE_DEREF);
        chunk.any_host_or_zombie |= flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE);
        chunk.any_global_alloc |= flags.contains(ThinFlags::HAS_GLOBAL_ALLOC);
        chunk.any_non_rc_alloc |= flags.contains(ThinFlags::HAS_NON_RC_ALLOC);
        chunk.any_box_or_unsize |= flags.contains(ThinFlags::HAS_BOX_OR_UNSIZE);
        chunk.any_int_to_ptr |= flags.contains(ThinFlags::HAS_INT_TO_PTR);
        chunk.any_touches_vec_internals |= flags.contains(ThinFlags::TOUCHES_VEC_INTERNALS);
        chunk.any_touches_string_internals |= flags.contains(ThinFlags::TOUCHES_STRING_INTERNALS);

        let caller_is_fn = item.kind == ItemKind::Fn;
        for edge in &thin.call_edges {
            if &edge.callee == name {
                is_self_rec = true;
            } else if let Some(&callee_idx) = reach_index.get(edge.callee.as_str()) {
                chunk
                    .ref_edges
                    .push((callee_idx, idx_u32, caller_is_fn && edge.call_count > 0));
            }
        }

        if let Some(dropped_ty) = thin.drop_glue_ty {
            chunk.drop_glues.push((dropped_ty, idx_u32));
        }

        chunk
            .disqualified_traits
            .extend(thin.dyn_disqualified_traits.iter().copied());

        if let Some(vtable) = &thin.vtable_fact {
            chunk
                .vtables
                .push(((vtable.concrete, vtable.trait_ref), idx_u32));
            if let Some(principal) = vtable.trait_ref {
                chunk.cha_vtables.push((principal, idx_u32));
            }
            for method in vtable.methods.iter().flatten() {
                if method == name {
                    continue;
                }
                if let Some(&method_idx) = reach_index.get(method.as_str()) {
                    chunk.ref_edges.push((method_idx, idx_u32, false));
                }
            }
            // A `VtableMethod::TraitVPtr` supertrait upcast entry is recorded in `item.refs`
            // pointing at the supertrait vtable; disqualify that supertrait principal so CHA never
            // devirtualizes an upcast trait object to one subtrait implementor.
            for dep in &item.refs {
                if dep == name {
                    continue;
                }
                let dep_item = reach_index
                    .get(dep.as_str())
                    .map(|&dep_idx| entries[dep_idx as usize].1)
                    .or_else(|| table.get(dep));
                if let Some(sup_def) = dep_item
                    .filter(|dep_item| dep_item.kind == ItemKind::Vtable)
                    .and_then(valid_thin)
                    .and_then(|dep_thin| dep_thin.vtable_fact.as_ref())
                    .and_then(|vf| vf.trait_ref)
                {
                    chunk.disqualified_traits.push(sup_def);
                }
            }
        } else if item.kind == ItemKind::Vtable {
            chunk.any_vtable_missing_fact = true;
        }

        if is_self_rec {
            chunk.self_rec.push(idx_u32);
        }
    }

    chunk
}

fn scan_summaries_dense(
    table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    item_part: &[u32],
    core_and_alloc_ids: &BTreeSet<u64>,
    has_missing_table_item: bool,
) -> SummaryScan {
    let str_prov_debug =
        std::env::var_os("RCGJS_STR_PROV_DEBUG").is_some_and(|v| !v.is_empty() && v != "0");
    if str_prov_debug {
        eprintln!(
            "[thin-str-prov] stage1 core_and_alloc_ids={core_and_alloc_ids:?} reachable={}",
            entries.len()
        );
    }

    let n = entries.len();
    let n_threads = crate::par::num_threads();
    let chunks: Vec<ChunkScan> = if n >= 1024 && n_threads > 1 && !str_prov_debug {
        let n_chunks = (n_threads * 4).clamp(1, n);
        let chunk_size = n.div_ceil(n_chunks).max(1);
        let ranges: Vec<std::ops::Range<usize>> = (0..n)
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(n))
            .collect();
        crate::par::map(&ranges, |range| {
            scan_summary_chunk(
                table,
                entries,
                reach_index,
                core_and_alloc_ids,
                range.clone(),
                false,
            )
        })
    } else {
        vec![scan_summary_chunk(
            table,
            entries,
            reach_index,
            core_and_alloc_ids,
            0..n,
            str_prov_debug,
        )]
    };

    let mut scan = SummaryScan {
        any_missing_summary: has_missing_table_item,
        callee_refs: vec![CalleeRefInfo::default(); n],
        self_recursive: vec![false; n],
        ..SummaryScan::default()
    };

    for chunk in chunks {
        scan.any_missing_summary |= chunk.any_missing_summary;
        scan.any_uses_js_panic_error |= chunk.any_uses_js_panic_error;
        scan.any_non_std_str_prov_sink |= chunk.any_non_std_str_prov_sink;
        scan.any_raw_byte_deref |= chunk.any_raw_byte_deref;
        scan.any_host_or_zombie |= chunk.any_host_or_zombie;
        scan.any_global_alloc |= chunk.any_global_alloc;
        scan.any_non_rc_alloc |= chunk.any_non_rc_alloc;
        scan.any_box_or_unsize |= chunk.any_box_or_unsize;
        scan.any_int_to_ptr |= chunk.any_int_to_ptr;
        scan.any_touches_vec_internals |= chunk.any_touches_vec_internals;
        scan.any_touches_string_internals |= chunk.any_touches_string_internals;
        scan.any_js_boundary_export |= chunk.any_js_boundary_export;
        scan.any_vtable_missing_fact |= chunk.any_vtable_missing_fact;

        for idx in chunk.self_rec {
            scan.self_recursive[idx as usize] = true;
        }
        for (callee_idx, caller_idx, is_direct_fn) in chunk.ref_edges {
            let same_partition = item_part[callee_idx as usize] == item_part[caller_idx as usize];
            scan.callee_refs[callee_idx as usize].record(caller_idx, same_partition, is_direct_fn);
        }
        for (key, idx) in chunk.vtables {
            scan.vtables_from_summary
                .entry(key)
                .or_insert_with(|| entries[idx as usize].0.clone());
        }
        for (ty, idx) in chunk.drop_glues {
            scan.drop_glue_from_summary
                .entry(ty)
                .or_insert_with(|| entries[idx as usize].0.clone());
        }
        for (principal, idx) in chunk.cha_vtables {
            scan.cha_slots
                .entry(principal)
                .and_modify(|slot| *slot = ChaSlot::Disqualified)
                .or_insert(ChaSlot::Unique(idx));
        }
        scan.disqualified_traits.extend(chunk.disqualified_traits);
    }

    scan
}

fn solve_globals(
    table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    opts: &Opts,
    scan: &SummaryScan,
    str_prov_mode: StrProvenanceMode,
) -> GlobalDecisions {
    let missing = scan.any_missing_summary;

    let track_panic_unwind = missing || scan.any_uses_js_panic_error;
    let fat_str = match str_prov_mode {
        StrProvenanceMode::Fat => true,
        StrProvenanceMode::Off => false,
        StrProvenanceMode::Auto => missing || scan.any_non_std_str_prov_sink,
    };
    let byte_views = if missing || scan.any_raw_byte_deref || scan.any_host_or_zombie {
        ByteViewPlan::RawByteDerefs
    } else {
        ByteViewPlan::DirectInline
    };

    let allocator_provider = table
        .values()
        .fold(AllocatorProvider::Unknown, |acc, item| {
            acc.merge(item.allocator_provider)
        });
    let default_opt = opts.is_optimized() && allocator_provider == AllocatorProvider::Default;

    let non_rc_raw_alloc_reachable = missing || scan.any_non_rc_alloc;
    let raw_alloc_reachable = missing || scan.any_global_alloc || non_rc_raw_alloc_reachable;
    let any_boxed = missing || scan.any_box_or_unsize || scan.any_host_or_zombie;

    let typed_heap_enabled = default_opt
        && !missing
        && !scan.any_raw_byte_deref
        && !scan.any_host_or_zombie
        && !scan.any_int_to_ptr
        && !non_rc_raw_alloc_reachable;
    let native_vec_enabled = typed_heap_enabled && !scan.any_touches_vec_internals;
    let native_string_enabled =
        typed_heap_enabled && !fat_str && !scan.any_touches_string_internals;

    let heap = HeapPlan {
        typed_heap_enabled,
        typed_heap_mode: if typed_heap_enabled {
            TypedHeapMode::Unregistered
        } else {
            TypedHeapMode::Off
        },
        native_vec_enabled,
        native_string_enabled,
        raw_alloc_reachable,
        non_rc_raw_alloc_reachable,
        any_boxed,
        all_adts_boxed: any_boxed,
        all_non_adt_boxed: any_boxed,
        fat_str,
        ..HeapPlan::default()
    };

    let cha_unique_vtables = if missing
        || scan.any_host_or_zombie
        || scan.any_js_boundary_export
        || scan.any_vtable_missing_fact
    {
        BTreeMap::new()
    } else {
        scan.cha_slots
            .iter()
            .filter_map(|(&def, slot)| match slot {
                ChaSlot::Unique(idx) if !scan.disqualified_traits.contains(&def) => {
                    Some((def, entries[*idx as usize].0.clone()))
                }
                _ => None,
            })
            .collect()
    };

    GlobalDecisions {
        fat_str,
        track_panic_unwind,
        byte_views,
        heap,
        cha_unique_vtables,
        any_missing_summary: missing,
    }
}

fn is_externally_pinned(name: &JsName, item: &LinkItem, extra_roots: &BTreeSet<&str>) -> bool {
    !item.linkage.is_internal() || item.dts.is_some() || extra_roots.contains(name.as_str())
}

fn compute_sole_callers_dense(
    entries: &[(&JsName, &LinkItem)],
    extra_roots: &BTreeSet<&str>,
    scan: &SummaryScan,
) -> Vec<u32> {
    let mut sole_caller_of = vec![NO_SOLE_CALLER; entries.len()];
    for (idx, &(callee, callee_item)) in entries.iter().enumerate() {
        if callee_item.kind != ItemKind::Fn
            || is_externally_pinned(callee, callee_item, extra_roots)
            || scan.self_recursive[idx]
        {
            continue;
        }
        if let Some(caller_idx) = scan.callee_refs[idx].sole_direct_fn_caller() {
            sole_caller_of[idx] = caller_idx + 1;
        }
    }
    sole_caller_of
}

#[cfg(test)]
fn build_sole_callers_map(
    entries: &[(&JsName, &LinkItem)],
    sole_caller_of: &[u32],
) -> BTreeMap<JsName, JsName> {
    let mut out = BTreeMap::new();
    for (callee_idx, &encoded) in sole_caller_of.iter().enumerate() {
        if encoded != NO_SOLE_CALLER {
            let caller_idx = (encoded - 1) as usize;
            out.insert(entries[callee_idx].0.clone(), entries[caller_idx].0.clone());
        }
    }
    out
}

fn compute_cha_digest(
    cha_unique_vtables: &BTreeMap<DefinitionId, JsName>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    table: &BTreeMap<JsName, LinkItem>,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(&(cha_unique_vtables.len() as u64).to_le_bytes());
    for (def_id, vtable_name) in cha_unique_vtables {
        hasher.write(&def_id.crate_id.to_le_bytes());
        hasher.write(&def_id.local_hash.to_le_bytes());
        hash_str(&mut hasher, vtable_name.as_str());
        let item = reach_index
            .get(vtable_name.as_str())
            .map(|&idx| entries[idx as usize].1)
            .or_else(|| table.get(vtable_name));
        let vtable_sem_hash = item
            .and_then(|it| it.jir.summary())
            .and_then(ItemSummary::semantic_hash);
        hash_opt_hash(&mut hasher, vtable_sem_hash);
    }
    hasher.finish()
}

// -------------------------------------------------------------------------------------------
// Per-partition slice, cross-partition inline import selection, and narrow cache keying
// -------------------------------------------------------------------------------------------

struct SliceBuildCtx<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    entries: &'a [(&'a JsName, &'a LinkItem)],
    reach_index: &'a FastStrMap<'a, u32>,
    opts: &'a Opts,
    opts_digest: Hash128,
    bigint_prefix: Option<&'a str>,
    extra_roots: &'a BTreeSet<&'a str>,
    core_and_alloc_ids: &'a BTreeSet<u64>,
    item_part: &'a [u32],
    callee_refs: &'a [CalleeRefInfo],
    self_recursive: &'a [bool],
    sole_caller_of: &'a [u32],
    has_missing_table_item: bool,
    globals: &'a GlobalDecisions,
    cha_digest: Hash128,
    load_origins: bool,
}

#[derive(Clone, Copy)]
struct ImportCandidateIdx {
    callee_idx: u32,
    in_loop: bool,
    inline_always: bool,
    est_bytes: u64,
}

struct SliceKeyParts<'a> {
    part_idx: u32,
    pid: &'a PartitionId,
    part_items: &'a [u32],
    import_indices: &'a [u32],
    ext_reach: &'a [u32],
    ext_non_reach: &'a [&'a JsName],
    has_relevant_cha: bool,
    local_only_indices: &'a [u32],
}

fn is_offered_item(item: &LinkItem, _opts: &Opts) -> bool {
    item.jir.summary().is_some_and(|s| s.has_body())
}

fn build_partition_slice(
    ctx: &SliceBuildCtx<'_>,
    part_idx: u32,
    pid: &PartitionId,
    part_items: &[u32],
) -> ThinLtoPartitionSlice {
    let mut ext_reach: Vec<u32> = Vec::new();
    let mut ext_non_reach: Vec<&JsName> = Vec::new();
    let mut local_only_indices: Vec<u32> = Vec::new();
    let mut import_candidates: Vec<ImportCandidateIdx> = Vec::new();

    for &idx_u32 in part_items {
        let idx = idx_u32 as usize;
        let (name, item) = ctx.entries[idx];

        for dep in &item.refs {
            if let Some(&dep_idx) = ctx.reach_index.get(dep.as_str()) {
                if ctx.item_part[dep_idx as usize] != part_idx {
                    ext_reach.push(dep_idx);
                }
            } else if ctx.table.contains_key(dep) {
                ext_non_reach.push(dep);
            }
        }

        if !ctx.has_missing_table_item
            && item.kind == ItemKind::Fn
            && is_offered_item(item, ctx.opts)
            && !is_externally_pinned(name, item, ctx.extra_roots)
            && ctx.callee_refs[idx].all_referrers_local()
        {
            local_only_indices.push(idx_u32);
        }

        let Some(thin) = valid_thin(item) else {
            continue;
        };

        if let Some(vtable) = &thin.vtable_fact {
            for method in vtable.methods.iter().flatten() {
                if let Some(&m_idx) = ctx.reach_index.get(method.as_str()) {
                    if ctx.item_part[m_idx as usize] != part_idx {
                        ext_reach.push(m_idx);
                    }
                } else if ctx.table.contains_key(method) {
                    ext_non_reach.push(method);
                }
            }
        }

        for edge in &thin.call_edges {
            if let Some(&callee_idx) = ctx.reach_index.get(edge.callee.as_str()) {
                if ctx.item_part[callee_idx as usize] != part_idx {
                    ext_reach.push(callee_idx);
                    consider_import_edge(ctx, idx_u32, callee_idx, edge, &mut import_candidates);
                }
            } else if ctx.table.contains_key(&edge.callee) {
                ext_non_reach.push(&edge.callee);
            }
        }
    }

    ext_reach.sort_unstable();
    ext_reach.dedup();
    if !ext_non_reach.is_empty() {
        ext_non_reach.sort_unstable();
        ext_non_reach.dedup();
    }

    let import_indices = cap_inline_imports(import_candidates);

    let has_virtual_calls = !ctx.globals.cha_unique_vtables.is_empty()
        && (part_items
            .iter()
            .any(|&idx| item_has_virtual_call(ctx.entries[idx as usize].1))
            || import_indices
                .iter()
                .any(|&idx| item_has_virtual_call(ctx.entries[idx as usize].1)));
    let relevant_cha = if has_virtual_calls {
        ctx.globals.cha_unique_vtables.clone()
    } else {
        BTreeMap::new()
    };

    let full_key = compute_slice_full_key(
        ctx,
        &SliceKeyParts {
            part_idx,
            pid,
            part_items,
            import_indices: &import_indices,
            ext_reach: &ext_reach,
            ext_non_reach: &ext_non_reach,
            has_relevant_cha: has_virtual_calls,
            local_only_indices: &local_only_indices,
        },
    );

    let items: Vec<JsName> = part_items
        .iter()
        .map(|&idx| ctx.entries[idx as usize].0.clone())
        .collect();
    let inline_imports: BTreeSet<JsName> = import_indices
        .iter()
        .map(|&idx| ctx.entries[idx as usize].0.clone())
        .collect();
    let external_deps: BTreeSet<JsName> = ext_reach
        .iter()
        .map(|&idx| ctx.entries[idx as usize].0.clone())
        .chain(ext_non_reach.iter().copied().cloned())
        .collect();
    let local_only_callees: BTreeSet<JsName> = local_only_indices
        .iter()
        .map(|&idx| ctx.entries[idx as usize].0.clone())
        .collect();

    ThinLtoPartitionSlice {
        partition: pid.clone(),
        items,
        inline_imports,
        external_deps,
        relevant_cha,
        local_only_callees,
        full_key,
    }
}

fn consider_import_edge(
    ctx: &SliceBuildCtx<'_>,
    caller_idx: u32,
    callee_idx: u32,
    edge: &crate::jir::summary::ThinCallEdge,
    candidates: &mut Vec<ImportCandidateIdx>,
) {
    let callee_pos = callee_idx as usize;
    if ctx.self_recursive[callee_pos] {
        return;
    }
    let callee_item = ctx.entries[callee_pos].1;
    if callee_item.kind != ItemKind::Fn
        || !is_offered_item(callee_item, ctx.opts)
        || !callee_item.zombies.is_empty()
    {
        return;
    }
    let Some(callee_thin) = valid_thin(callee_item) else {
        return;
    };
    if callee_thin.inline_hint.is_never()
        || callee_item
            .jir
            .summary()
            .and_then(ItemSummary::abi)
            .is_some_and(|abi| abi.inline.is_never())
    {
        return;
    }
    let flags = callee_thin.flags;
    let est_bytes = u64::from(callee_thin.est_bytes);
    if flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE) || flags.contains(ThinFlags::IS_DIVERGING) {
        return;
    }
    if flags.contains(ThinFlags::HAS_CLEANUP) && est_bytes > IMPORT_CLEANUP_SMALL_MAX_BYTES {
        return;
    }

    let inline_always = callee_thin.inline_hint.is_always();
    let is_sole_caller = ctx.sole_caller_of[callee_pos] == caller_idx + 1;
    let qualifies = (inline_always && est_bytes <= IMPORT_ALWAYS_MAX_BYTES)
        || (flags.contains(ThinFlags::IS_PURE_LEAF) && est_bytes <= IMPORT_PURE_LEAF_MAX_BYTES)
        || (edge.in_loop && est_bytes <= IMPORT_IN_LOOP_MAX_BYTES)
        || (edge.const_arg_mask != 0 && est_bytes <= IMPORT_CONST_ARG_MAX_BYTES)
        || (is_sole_caller && est_bytes <= IMPORT_SOLE_CALLER_MAX_BYTES)
        || est_bytes <= IMPORT_GENERAL_MAX_BYTES;

    if !qualifies {
        return;
    }

    candidates.push(ImportCandidateIdx {
        callee_idx,
        in_loop: edge.in_loop,
        inline_always,
        est_bytes,
    });
}

fn cap_inline_imports(mut candidates: Vec<ImportCandidateIdx>) -> Vec<u32> {
    if candidates.is_empty() {
        return Vec::new();
    }
    candidates.sort_unstable_by_key(|c| c.callee_idx);
    let mut write = 0usize;
    for read in 0..candidates.len() {
        let cand = candidates[read];
        if write > 0 && candidates[write - 1].callee_idx == cand.callee_idx {
            candidates[write - 1].in_loop |= cand.in_loop;
        } else {
            candidates[write] = cand;
            write += 1;
        }
    }
    candidates.truncate(write);

    if candidates.len() <= MAX_IMPORTS_PER_PARTITION {
        return candidates.into_iter().map(|c| c.callee_idx).collect();
    }
    candidates.sort_unstable_by(|a, b| {
        b.in_loop
            .cmp(&a.in_loop)
            .then_with(|| b.inline_always.cmp(&a.inline_always))
            .then_with(|| a.est_bytes.cmp(&b.est_bytes))
            .then_with(|| a.callee_idx.cmp(&b.callee_idx))
    });
    candidates.truncate(MAX_IMPORTS_PER_PARTITION);
    candidates.sort_unstable_by_key(|c| c.callee_idx);
    candidates.into_iter().map(|c| c.callee_idx).collect()
}

// -------------------------------------------------------------------------------------------
// Narrow per-partition cache key hashing (zero body decoding / zero S1 inflation)
// -------------------------------------------------------------------------------------------

fn compute_slice_full_key(ctx: &SliceBuildCtx<'_>, parts: &SliceKeyParts<'_>) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(THIN_LTO_CACHE_TAG);
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&ctx.opts_digest.to_bytes());

    match ctx.bigint_prefix {
        Some(prefix) => {
            hasher.write(&[1]);
            hash_str(&mut hasher, prefix);
        }
        None => hasher.write(&[0]),
    }

    hash_global_flags(&mut hasher, ctx.globals);

    hash_str(&mut hasher, &parts.pid.crate_name);
    hasher.write(&parts.pid.bucket.to_le_bytes());

    // 1. Partition's own items (already sorted by `JsName`).
    hasher.write(&(parts.part_items.len() as u64).to_le_bytes());
    for &idx in parts.part_items {
        hash_own_item(
            &mut hasher,
            ctx.entries[idx as usize].1,
            ctx.opts,
            ctx.load_origins,
        );
    }

    // 2. Cross-partition inline imports (bodies decoded read-only into this partition).
    let mut dep_sig_reach: Vec<u32> = Vec::with_capacity(parts.ext_reach.len());
    for &dep_idx in parts.ext_reach {
        if parts.import_indices.binary_search(&dep_idx).is_err() {
            dep_sig_reach.push(dep_idx);
        }
    }
    let mut dep_sig_non_reach: Vec<&JsName> = parts.ext_non_reach.to_vec();

    hasher.write(&(parts.import_indices.len() as u64).to_le_bytes());
    for &callee_idx in parts.import_indices {
        let (callee_name, callee) = ctx.entries[callee_idx as usize];
        hash_str(&mut hasher, callee_name.as_str());
        hash_inline_import_item(&mut hasher, callee);
        for dep in &callee.refs {
            if let Some(&dep_idx) = ctx.reach_index.get(dep.as_str()) {
                if ctx.item_part[dep_idx as usize] != parts.part_idx
                    && parts.import_indices.binary_search(&dep_idx).is_err()
                {
                    dep_sig_reach.push(dep_idx);
                }
            } else if ctx.table.contains_key(dep) {
                dep_sig_non_reach.push(dep);
            }
        }
    }

    // 3. Direct external deps (and direct refs of inline imports) excluding own items & imports.
    dep_sig_reach.sort_unstable();
    dep_sig_reach.dedup();
    if dep_sig_non_reach.is_empty() {
        hasher.write(&(dep_sig_reach.len() as u64).to_le_bytes());
        for &dep_idx in &dep_sig_reach {
            let (dep_name, dep) = ctx.entries[dep_idx as usize];
            hash_str(&mut hasher, dep_name.as_str());
            hash_external_dep_item(&mut hasher, dep, ctx.core_and_alloc_ids);
        }
    } else {
        dep_sig_non_reach.sort_unstable();
        dep_sig_non_reach.dedup();
        let total = dep_sig_reach.len() + dep_sig_non_reach.len();
        hasher.write(&(total as u64).to_le_bytes());
        let mut r_pos = 0usize;
        let mut nr_pos = 0usize;
        while r_pos < dep_sig_reach.len() || nr_pos < dep_sig_non_reach.len() {
            let take_reach = match (dep_sig_reach.get(r_pos), dep_sig_non_reach.get(nr_pos)) {
                (Some(&r_idx), Some(&nr_name)) => ctx.entries[r_idx as usize].0 <= nr_name,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            if take_reach {
                let (dep_name, dep) = ctx.entries[dep_sig_reach[r_pos] as usize];
                hash_str(&mut hasher, dep_name.as_str());
                hash_external_dep_item(&mut hasher, dep, ctx.core_and_alloc_ids);
                r_pos += 1;
            } else {
                let dep_name = dep_sig_non_reach[nr_pos];
                hash_str(&mut hasher, dep_name.as_str());
                if let Some(dep) = ctx.table.get(dep_name) {
                    hash_external_dep_item(&mut hasher, dep, ctx.core_and_alloc_ids);
                } else {
                    hasher.write(&[0]);
                }
                nr_pos += 1;
            }
        }
    }

    // 4. Relevant CHA unique vtables (only populated when partition has `Callee::Virtual`).
    if parts.has_relevant_cha {
        hasher.write(&[1]);
        hasher.write(&ctx.cha_digest.to_bytes());
    } else {
        hasher.write(&[0]);
    }

    // 5. Partition-local private callees.
    hasher.write(&(parts.local_only_indices.len() as u64).to_le_bytes());
    for &idx in parts.local_only_indices {
        hash_str(&mut hasher, ctx.entries[idx as usize].0.as_str());
    }

    hasher.finish()
}

fn hash_global_flags(hasher: &mut Hasher128, globals: &GlobalDecisions) {
    let bv_tag = match globals.byte_views {
        ByteViewPlan::ProxyFreeElideScalar => 0u8,
        ByteViewPlan::DirectInline => 1u8,
        ByteViewPlan::RawByteDerefs => 2u8,
    };
    let heap = &globals.heap;
    let typed_mode_tag = match heap.typed_heap_mode {
        TypedHeapMode::Off => 0u8,
        TypedHeapMode::BlkRegistered => 1u8,
        TypedHeapMode::Unregistered => 2u8,
    };
    hasher.write(&[
        u8::from(globals.fat_str),
        u8::from(globals.track_panic_unwind),
        bv_tag,
        typed_mode_tag,
        u8::from(heap.typed_heap_enabled),
        u8::from(heap.native_vec_enabled),
        u8::from(heap.native_string_enabled),
        u8::from(heap.raw_alloc_reachable),
        u8::from(heap.non_rc_raw_alloc_reachable),
        u8::from(heap.any_boxed),
        u8::from(heap.all_adts_boxed),
        u8::from(heap.all_non_adt_boxed),
        u8::from(heap.all_zst_fields_observed),
        u8::from(heap.fat_str),
    ]);
}

fn hash_own_item(hasher: &mut Hasher128, item: &LinkItem, opts: &Opts, load_origins: bool) {
    hash_str(hasher, item.name.as_str());
    hash_item_kind(hasher, item.kind);
    hash_str(hasher, &item.crate_name);
    hash_str(hasher, &item.debug_path);
    hash_linkage(hasher, &item.linkage);
    match &item.dts {
        Some(dts) => {
            hasher.write(&[1]);
            let dts_bytes = postcard::to_allocvec(dts).expect("Dts serialization is infallible");
            hash_bytes(hasher, &dts_bytes);
        }
        None => hasher.write(&[0]),
    }

    hasher.write(&(item.refs.len() as u64).to_le_bytes());
    for r in &item.refs {
        hash_str(hasher, r.as_str());
    }

    hasher.write(&(item.zombies.len() as u64).to_le_bytes());
    for z in &item.zombies {
        hash_str(hasher, &z.loc);
        hash_str(hasher, &z.message);
        hash_zombie_kind(hasher, z.kind);
    }

    let offered = is_offered_item(item, opts);
    let has_body = item.jir.has_body();
    hasher.write(&[u8::from(offered)]);
    match item.jir.summary() {
        Some(summary) => {
            hasher.write(&[1]);
            hash_semantic_key(hasher, &summary.key);
            hash_opt_hash(hasher, summary.semantic_hash());
            hash_opt_abi(hasher, summary.abi());
            hasher.write(&summary.class().0.to_le_bytes());
            match summary.decline() {
                Some(decline) => {
                    hasher.write(&[1]);
                    let decline_bytes = postcard::to_allocvec(decline)
                        .expect("Decline serialization is infallible");
                    hash_bytes(hasher, &decline_bytes);
                }
                None => hasher.write(&[0]),
            }
            if load_origins && offered && has_body {
                hash_opt_blob_ref(hasher, summary.origin_blob());
            }
            hash_opt_type_id(hasher, summary.thin().and_then(|thin| thin.drop_glue_ty));
        }
        None => hasher.write(&[0]),
    }

    // Non-offered items (`!has_body`, e.g. synthesized shims, consts, imports) are never decoded
    // from JIR in Stage 2, so pin CGU S1/S5 checksums ONLY for offered JIR-body items.
    if offered && has_body {
        let obj = backing_object(&item.jir);
        hash_opt_hash(
            hasher,
            obj.and_then(|o| section_checksum(o, SectionId::Interns)),
        );
        if load_origins {
            hash_opt_hash(
                hasher,
                obj.and_then(|o| section_checksum(o, SectionId::Origins)),
            );
        }
    } else {
        hash_str(hasher, &item.js);
        hash_opt_synthesized(hasher, item.synthesized.as_ref());
    }
}

fn hash_inline_import_item(hasher: &mut Hasher128, callee: &LinkItem) {
    hasher.write(&[1]);
    hash_item_kind(hasher, callee.kind);
    hash_linkage(hasher, &callee.linkage);
    match callee.jir.summary() {
        Some(summary) => {
            hasher.write(&[1]);
            hash_semantic_key(hasher, &summary.key);
            hash_opt_hash(hasher, summary.semantic_hash());
            hash_opt_abi(hasher, summary.abi());
            hash_opt_type_id(hasher, summary.thin().and_then(|thin| thin.drop_glue_ty));
        }
        None => hasher.write(&[0]),
    }
    let obj = backing_object(&callee.jir);
    hash_opt_hash(
        hasher,
        obj.and_then(|o| section_checksum(o, SectionId::Interns)),
    );
}

fn hash_external_dep_item(
    hasher: &mut Hasher128,
    dep: &LinkItem,
    core_and_alloc_ids: &BTreeSet<u64>,
) {
    hasher.write(&[1]);
    hash_item_kind(hasher, dep.kind);
    hash_str(hasher, &dep.crate_name);
    hash_linkage(hasher, &dep.linkage);
    match dep.jir.summary() {
        Some(summary) => {
            hasher.write(&[1]);
            hash_semantic_key(hasher, &summary.key);
            let has_body = summary.has_body();
            hasher.write(&[u8::from(has_body)]);
            hash_opt_abi(hasher, summary.abi());
            hash_opt_type_id(hasher, summary.thin().and_then(|thin| thin.drop_glue_ty));

            // For non-inlined, non-stdlib, non-`#[track_caller]`, non-closure functions carrying a
            // matching `PhysicalSummary`, Stage 2 callers observe ONLY interface facts (`key`,
            // `abi`, `arguments`, `result`, `drop_glue_ty`, `crate_name`), never the callee's
            // body. Omitting `semantic_hash` stops body-only edits from cascading misses to
            // non-inlining callers. Statics, vtables, stdlib items (`BodySemantic::Standard`),
            // `#[track_caller]` (`caller_location_def`), closures (`is_zst_closure_receiver`), and
            // items lacking a matching `PhysicalSummary` fail closed via `semantic_hash`.
            let is_stdlib = matches!(dep.crate_name.as_str(), "std" | "mires_std")
                || partition::is_core_or_alloc_item(dep, core_and_alloc_ids);
            let is_plain_fn = dep.kind == ItemKind::Fn
                && has_body
                && !is_stdlib
                && summary.abi().is_some_and(|abi| !abi.caller_location)
                && !dep.debug_path.contains("{{closure}}");
            if is_plain_fn {
                if let Some(phys) = valid_physical(summary) {
                    hasher.write(&[1]);
                    hash_type_id(hasher, phys.result.ty);
                    hasher.write(&(phys.parameters.len() as u64).to_le_bytes());
                    for param in &phys.parameters {
                        hash_type_id(hasher, param.ty);
                    }
                } else {
                    hasher.write(&[2]);
                    hash_opt_hash(hasher, summary.semantic_hash());
                }
            } else {
                hasher.write(&[2]);
                hash_opt_hash(hasher, summary.semantic_hash());
            }
        }
        None => hasher.write(&[0]),
    }
    if dep.kind == ItemKind::Const || !dep.jir.has_body() {
        hash_str(hasher, &dep.js);
        hash_opt_synthesized(hasher, dep.synthesized.as_ref());
    }
}

fn section_checksum(object: &Object, section: SectionId) -> Option<Hash128> {
    let target_id = section as u16;
    object
        .sections
        .iter()
        .find(|entry| entry.id == target_id)
        .map(|entry| entry.checksum)
}

fn backing_object(jir: &LinkJir) -> Option<&Object> {
    match jir {
        LinkJir::Encoded { object, .. } | LinkJir::EvictedFn { object, .. } => {
            Some(object.as_ref())
        }
        LinkJir::Decoded {
            object: Some(object),
            ..
        } => Some(object.as_ref()),
        LinkJir::Synthesized
        | LinkJir::SummaryOnly { .. }
        | LinkJir::Decoded { object: None, .. } => None,
    }
}

fn hash_item_kind(hasher: &mut Hasher128, kind: ItemKind) {
    let tag: u8 = match kind {
        ItemKind::Fn => 0,
        ItemKind::Static => 1,
        ItemKind::Vtable => 2,
        ItemKind::Alloc => 3,
        ItemKind::Const => 4,
        ItemKind::Import => 5,
    };
    hasher.write(&[tag]);
}

fn hash_entry_role(hasher: &mut Hasher128, role: EntryRole) {
    let tag: u8 = match role {
        EntryRole::Main => 0,
        EntryRole::Worker => 1,
        EntryRole::Island => 2,
        EntryRole::Procedure => 3,
        EntryRole::Shared => 4,
    };
    hasher.write(&[tag]);
}

fn hash_linkage(hasher: &mut Hasher128, linkage: &Linkage) {
    match linkage {
        Linkage::Internal => hasher.write(&[0]),
        Linkage::Fixed { name } => {
            hasher.write(&[1]);
            hash_str(hasher, name.as_str());
        }
        Linkage::Rooted { name } => {
            hasher.write(&[2]);
            hash_str(hasher, name.as_str());
        }
        Linkage::Exported { name, chunk } => {
            hasher.write(&[3]);
            hash_str(hasher, name.as_str());
            match chunk {
                Some(target) => {
                    hasher.write(&[1]);
                    hash_str(hasher, &target.name);
                    hash_entry_role(hasher, target.role);
                }
                None => hasher.write(&[0]),
            }
        }
    }
}

fn hash_zombie_kind(hasher: &mut Hasher128, kind: ZombieKind) {
    let tag: u8 = match kind {
        ZombieKind::Unsupported => 0,
        ZombieKind::Constant => 1,
        ZombieKind::Internal => 2,
    };
    hasher.write(&[tag]);
}

fn hash_item_id(hasher: &mut Hasher128, id: ItemId) {
    hasher.write(&id.definition.crate_id.to_le_bytes());
    hasher.write(&id.definition.local_hash.to_le_bytes());
    hasher.write(&id.instantiation.to_le_bytes());
}

fn hash_semantic_key(hasher: &mut Hasher128, key: &SemanticKey) {
    hash_str(hasher, key.link_name.as_str());
    match key.item {
        Some(id) => {
            hasher.write(&[1]);
            hash_item_id(hasher, id);
        }
        None => hasher.write(&[0]),
    }
}

fn hash_inline_hint(hasher: &mut Hasher128, hint: InlineHint) {
    let tag: u8 = match hint {
        InlineHint::None => 0,
        InlineHint::Never => 1,
        InlineHint::Hint => 2,
        InlineHint::Always => 3,
    };
    hasher.write(&[tag]);
}

fn hash_opt_abi(hasher: &mut Hasher128, abi: Option<AbiSignature>) {
    match abi {
        Some(abi) => {
            hasher.write(&[1]);
            hasher.write(&abi.parameters.to_le_bytes());
            match abi.spread {
                Some(spread) => {
                    hasher.write(&[1]);
                    hasher.write(&spread.local.0.to_le_bytes());
                    hasher.write(&spread.arity.to_le_bytes());
                }
                None => hasher.write(&[0]),
            }
            hasher.write(&[u8::from(abi.caller_location)]);
            hash_inline_hint(hasher, abi.inline);
        }
        None => hasher.write(&[0]),
    }
}

fn hash_opt_blob_ref(hasher: &mut Hasher128, blob: Option<BlobRef>) {
    match blob {
        Some(b) => {
            hasher.write(&[1]);
            hasher.write(&b.offset.to_le_bytes());
            hasher.write(&b.clen.to_le_bytes());
            hasher.write(&b.ulen.to_le_bytes());
        }
        None => hasher.write(&[0]),
    }
}

fn hash_type_id(hasher: &mut Hasher128, id: TypeId) {
    hasher.write(&id.0.to_le_bytes());
}

fn hash_bytes(hasher: &mut Hasher128, bytes: &[u8]) {
    hasher.write(&(bytes.len() as u64).to_le_bytes());
    hasher.write(bytes);
}

fn hash_str(hasher: &mut Hasher128, s: &str) {
    hash_bytes(hasher, s.as_bytes());
}

fn hash_opt_hash(hasher: &mut Hasher128, digest: Option<Hash128>) {
    match digest {
        Some(h) => {
            hasher.write(&[1]);
            hasher.write(&h.to_bytes());
        }
        None => hasher.write(&[0]),
    }
}

fn hash_opt_type_id(hasher: &mut Hasher128, ty: Option<TypeId>) {
    match ty {
        Some(id) => {
            hasher.write(&[1]);
            hash_type_id(hasher, id);
        }
        None => hasher.write(&[0]),
    }
}

fn hash_opt_synthesized(hasher: &mut Hasher128, synth: Option<&SynthesizedItem>) {
    match synth {
        Some(SynthesizedItem::AllocShim { params, body }) => {
            hasher.write(&[1]);
            hasher.write(&(params.len() as u64).to_le_bytes());
            for param in params {
                hash_str(hasher, param);
            }
            match body {
                AllocShimBody::Empty => hasher.write(&[0]),
                AllocShimBody::Runtime { member, returns } => {
                    hasher.write(&[1]);
                    hash_str(hasher, member);
                    hasher.write(&[u8::from(*returns)]);
                }
                AllocShimBody::Forward { callee, returns } => {
                    hasher.write(&[2]);
                    hash_str(hasher, callee.as_str());
                    hasher.write(&[u8::from(*returns)]);
                }
            }
        }
        Some(SynthesizedItem::ExternImport {
            exported_name,
            module,
        }) => {
            hasher.write(&[2]);
            hash_str(hasher, exported_name);
            hash_str(hasher, module);
        }
        Some(SynthesizedItem::GlobalAsmPoison { message }) => {
            hasher.write(&[3]);
            hash_str(hasher, message);
        }
        None => hasher.write(&[0]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::item::{read_object, ItemMap, Linkage};
    use crate::jir::interns::Interns;
    use crate::jir::origin::OriginTable;
    use crate::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, FnBody, InlineHint, ItemId, Local, LocalRole,
        Signature, Terminator,
    };
    use crate::jir::summary::{ItemClass, ThinCallEdge, ThinVtableFact};
    use crate::link::partition::partition_id_for;
    use crate::opts::{OptimizerConfig, Profile, ThinLtoMode};

    fn base_thin(est_bytes: u32) -> ThinSummary {
        ThinSummary {
            format: THIN_SUMMARY_FORMAT,
            flags: ThinFlags::empty(),
            inline_hint: InlineHint::None,
            block_count: 1,
            op_count: 4,
            est_bytes,
            param_count: 1,
            call_edges: Vec::new(),
            dyn_disqualified_traits: Vec::new(),
            vtable_fact: None,
            enum_escape_types: Vec::new(),
            drop_glue_ty: None,
        }
    }

    fn fn_item(
        name: &str,
        crate_name: &str,
        debug_path: &str,
        refs: &[&str],
        sem_tag: &[u8],
        thin: Option<ThinSummary>,
    ) -> LinkItem {
        let js_name = JsName::new(name.to_owned());
        let h = Hash128::of(sem_tag);
        let inline_hint = thin.as_ref().map_or(InlineHint::None, |t| t.inline_hint);
        let abi = AbiSignature {
            parameters: thin.as_ref().map_or(0, |t| u16::from(t.param_count)),
            spread: None,
            caller_location: false,
            inline: inline_hint,
        };
        let summary = ItemSummary::synthetic_available(js_name.clone(), None)
            .with_hashes(h, h)
            .with_abi(Some(abi))
            .with_class(ItemClass::SCALAR_LEAF)
            .with_thin(thin);
        LinkItem {
            name: js_name,
            kind: ItemKind::Fn,
            js: String::new(),
            refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: debug_path.to_owned(),
            crate_name: crate_name.to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Unknown,
            jir: LinkJir::from_summary(summary),
        }
    }

    fn vtable_item(
        name: &str,
        crate_name: &str,
        debug_path: &str,
        concrete: TypeId,
        trait_ref: Option<DefinitionId>,
        methods: &[&str],
        extra_refs: &[&str],
    ) -> LinkItem {
        let js_name = JsName::new(name.to_owned());
        let h = Hash128::of(name.as_bytes());
        let mut thin = base_thin(32);
        thin.flags = ThinFlags::HAS_BOX_OR_UNSIZE;
        thin.vtable_fact = Some(ThinVtableFact {
            concrete,
            trait_ref,
            methods: methods
                .iter()
                .map(|m| Some(JsName::new((*m).to_owned())))
                .collect(),
        });
        let summary = ItemSummary::synthetic_available(js_name.clone(), None)
            .with_kind(ItemKind::Vtable)
            .with_hashes(h, h)
            .with_class(ItemClass::VTABLE)
            .with_thin(Some(thin));
        let mut refs: BTreeSet<JsName> = methods
            .iter()
            .chain(extra_refs.iter())
            .map(|r| JsName::new((*r).to_owned()))
            .collect();
        refs.remove(&js_name);
        LinkItem {
            name: js_name,
            kind: ItemKind::Vtable,
            js: String::new(),
            refs,
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: debug_path.to_owned(),
            crate_name: crate_name.to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Unknown,
            jir: LinkJir::from_summary(summary),
        }
    }

    fn distinct_module_in_crate(crate_name: &str, existing_mod: &str) -> String {
        let probe = fn_item(
            "probe_a",
            crate_name,
            &format!("{existing_mod}::f"),
            &[],
            b"a",
            Some(base_thin(32)),
        );
        let existing_pid = partition_id_for(&probe);
        (0..64)
            .map(|i| format!("{crate_name}::other_mod_{i}"))
            .find(|cand| {
                let other = fn_item(
                    "probe_b",
                    crate_name,
                    &format!("{cand}::g"),
                    &[],
                    b"b",
                    Some(base_thin(32)),
                );
                partition_id_for(&other) != existing_pid
            })
            .expect("distinct bucket exists within 64 candidates")
    }

    #[test]
    fn stage1_solves_without_decoding_any_jir_body() {
        // Build a real encoded JIR-S object so items start in `LinkJir::Encoded`.
        let mut interns = Interns::default();
        let unit_ty = TypeId(1);
        let main_path = interns.strings.intern("app::main".to_owned());
        let helper_path = interns.strings.intern("app::helper".to_owned());
        interns
            .types
            .insert(rcgjs_object::jir::types::TypeDescriptor {
                id: unit_ty,
                name: None,
                kind: rcgjs_object::jir::types::TypeKind::Tuple(Vec::new()),
                layout: rcgjs_object::jir::types::LayoutFacts::zst(),
                js: rcgjs_object::jir::types::JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: unit_ty,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
        let make_fn_body = |local_hash: u64| {
            let mut locals = rcgjs_object::index_vec::IndexVec::new();
            locals.push(Local {
                ty: unit_ty,
                role: LocalRole::Return,
            });
            let mut blocks = rcgjs_object::index_vec::IndexVec::new();
            blocks.push(BasicBlock {
                statements: Vec::new(),
                terminator: Terminator::Return,
                cleanup: false,
            });
            Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash,
                    },
                    instantiation: u128::from(local_hash),
                },
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: unit_ty,
                    abi: AbiSignature::default(),
                },
                locals,
                blocks,
            })
        };

        let main_name = JsName::new("main".to_owned());
        let helper_name = JsName::new("helper$h1".to_owned());
        let js_main = rcgjs_object::item::JsItem::new_jir(
            main_name.clone(),
            ItemKind::Fn,
            BTreeSet::from([helper_name.clone()]),
            Vec::new(),
            Linkage::exported(main_name),
            "app::main".to_owned(),
            rcgjs_object::item::JsItemPayload::encoded(rcgjs_object::item::JirItem {
                body: make_fn_body(1),
                origins: OriginTable::empty(main_path),
            }),
        );
        let js_helper = rcgjs_object::item::JsItem::new_jir(
            helper_name,
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "app::helper".to_owned(),
            rcgjs_object::item::JsItemPayload::encoded(rcgjs_object::item::JirItem {
                body: make_fn_body(2),
                origins: OriginTable::empty(helper_path),
            }),
        );
        let identity = rcgjs_object::item::ObjectIdentity::default();
        let bytes = rcgjs_object::item::write_object(
            &[js_main, js_helper],
            "app",
            &identity,
            interns,
            &BTreeMap::new(),
        );
        let read = read_object(&bytes)
            .expect("valid object")
            .expect("contains rcgjs object");

        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for item in read.items {
            assert!(
                matches!(item.jir, LinkJir::Encoded { .. }),
                "fixture item must start in LinkJir::Encoded"
            );
            assert!(item.jir.body().is_none());
            table.insert(item.name.clone(), item);
        }
        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let opts = Opts::for_profile(Profile::ReleaseFast);

        let plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );

        assert!(!plan.any_missing_summary);
        assert_eq!(plan.partitions.len(), plan.slices.len());
        assert!(!plan.fat_str);
        assert!(!plan.track_panic_unwind);
        assert_eq!(plan.byte_views, ByteViewPlan::DirectInline);
        assert!(!plan.heap.any_boxed);
        assert!(!plan.heap.all_adts_boxed);
        assert!(!plan.heap.all_non_adt_boxed);

        // Also exercise the top-level `solve_stage1` entry point and confirm zero body decoding.
        let plan_env = solve_stage1(&table, &reachable, &opts, None);
        assert!(!plan_env.any_missing_summary);
        assert_eq!(plan_env.partitions, plan.partitions);

        for item in table.values() {
            assert!(
                item.jir.body().is_none(),
                "Stage 1 must NEVER decode S3 body for `{}`",
                item.name.as_str()
            );
        }
    }

    #[test]
    fn cross_partition_inline_import_selection_criteria_skips_and_cap() {
        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();

        // Caller in crate_a with edges to a matrix of callees in crate_b.
        let mut caller_thin = base_thin(200);
        let mut caller_refs: Vec<&str> = Vec::new();

        let add_edge = |thin: &mut ThinSummary,
                        refs: &mut Vec<&'static str>,
                        callee: &'static str,
                        in_loop: bool,
                        const_arg_mask: u16| {
            refs.push(callee);
            thin.call_edges.push(ThinCallEdge {
                callee: JsName::new(callee.to_owned()),
                in_loop,
                const_arg_mask,
                call_count: 1,
            });
        };

        // 1. Always-inline <= 640 (imported) vs > 640 (skipped).
        add_edge(&mut caller_thin, &mut caller_refs, "always_ok", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "always_big", false, 0);
        // 2. Pure leaf <= 320 (imported) vs > 320 (skipped).
        add_edge(&mut caller_thin, &mut caller_refs, "leaf_ok", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "leaf_big", false, 0);
        // 3. In-loop <= 512 (imported) vs > 512 (skipped).
        add_edge(&mut caller_thin, &mut caller_refs, "loop_ok", true, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "loop_big", true, 0);
        // 4. Const-arg <= 384 (imported) vs > 384 (skipped).
        add_edge(&mut caller_thin, &mut caller_refs, "const_ok", false, 0b10);
        add_edge(&mut caller_thin, &mut caller_refs, "const_big", false, 0b01);
        // 5. Sole-caller <= 1024 (imported) vs > 1024 (skipped).
        add_edge(&mut caller_thin, &mut caller_refs, "sole_ok", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "sole_big", false, 0);
        // 6. Small general helper <= 192 (imported) vs > 192 (skipped).
        add_edge(&mut caller_thin, &mut caller_refs, "small_ok", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "medium_skip", false, 0);
        // 7. Skips: Never, Host, Cleanup (>128), Diverging, Self-recursive, Same-partition.
        add_edge(&mut caller_thin, &mut caller_refs, "never_tiny", true, 1);
        add_edge(&mut caller_thin, &mut caller_refs, "host_tiny", true, 1);
        add_edge(&mut caller_thin, &mut caller_refs, "cleanup_big", true, 1);
        add_edge(
            &mut caller_thin,
            &mut caller_refs,
            "diverging_tiny",
            false,
            0,
        );
        add_edge(
            &mut caller_thin,
            &mut caller_refs,
            "self_rec_tiny",
            false,
            0,
        );
        add_edge(&mut caller_thin, &mut caller_refs, "same_part_fn", false, 0);

        let mut caller = fn_item(
            "caller_a",
            "crate_a",
            "crate_a::entry::run",
            &caller_refs,
            b"caller_a",
            Some(caller_thin),
        );
        caller.linkage = Linkage::exported(caller.name.clone());
        let pid_a = partition_id_for(&caller);
        table.insert(caller.name.clone(), caller);

        // Second caller in crate_c so non-sole callees have 2 referrers.
        let shared_names = [
            "always_ok",
            "always_big",
            "leaf_ok",
            "leaf_big",
            "loop_ok",
            "loop_big",
            "const_ok",
            "const_big",
            "small_ok",
            "medium_skip",
        ];
        let mut other_caller_thin = base_thin(200);
        for &n in &shared_names {
            other_caller_thin.call_edges.push(ThinCallEdge {
                callee: JsName::new(n.to_owned()),
                in_loop: false,
                const_arg_mask: 0,
                call_count: 1,
            });
        }
        let mut other_caller = fn_item(
            "caller_c",
            "crate_c",
            "crate_c::other::run",
            &shared_names,
            b"caller_c",
            Some(other_caller_thin),
        );
        other_caller.linkage = Linkage::exported(other_caller.name.clone());
        table.insert(other_caller.name.clone(), other_caller);

        // Install crate_b callees.
        let mut insert_b = |name: &str, mut thin: ThinSummary, extra_refs: &[&str]| {
            if name == "self_rec_tiny" {
                thin.call_edges.push(ThinCallEdge {
                    callee: JsName::new(name.to_owned()),
                    in_loop: false,
                    const_arg_mask: 0,
                    call_count: 1,
                });
            }
            let item = fn_item(
                name,
                "crate_b",
                &format!("crate_b::lib::{name}"),
                extra_refs,
                name.as_bytes(),
                Some(thin),
            );
            table.insert(item.name.clone(), item);
        };

        let mut t = base_thin(640);
        t.inline_hint = InlineHint::Always;
        insert_b("always_ok", t, &[]);

        let mut t = base_thin(641);
        t.inline_hint = InlineHint::Always;
        insert_b("always_big", t, &[]);

        let mut t = base_thin(320);
        t.flags = ThinFlags::IS_PURE_LEAF;
        insert_b("leaf_ok", t, &[]);

        let mut t = base_thin(321);
        t.flags = ThinFlags::IS_PURE_LEAF;
        insert_b("leaf_big", t, &[]);

        insert_b("loop_ok", base_thin(512), &[]);
        insert_b("loop_big", base_thin(513), &[]);
        insert_b("const_ok", base_thin(384), &[]);
        insert_b("const_big", base_thin(385), &[]);
        insert_b("sole_ok", base_thin(1_024), &[]);
        insert_b("sole_big", base_thin(1_025), &[]);
        insert_b("small_ok", base_thin(192), &[]);
        insert_b("medium_skip", base_thin(250), &[]);

        let mut t = base_thin(40);
        t.inline_hint = InlineHint::Never;
        insert_b("never_tiny", t, &[]);

        let mut t = base_thin(40);
        t.flags = ThinFlags::HAS_HOST_OR_ZOMBIE;
        insert_b("host_tiny", t, &[]);

        let mut t = base_thin(200);
        t.flags = ThinFlags::HAS_CLEANUP;
        insert_b("cleanup_big", t, &[]);

        let mut t = base_thin(40);
        t.flags = ThinFlags::IS_DIVERGING;
        insert_b("diverging_tiny", t, &[]);

        insert_b("self_rec_tiny", base_thin(40), &[]);

        // Same-partition callee in crate_a::entry.
        let local_fn = fn_item(
            "same_part_fn",
            "crate_a",
            "crate_a::entry::helper",
            &[],
            b"same_part_fn",
            Some(base_thin(40)),
        );
        assert_eq!(partition_id_for(&local_fn), pid_a);
        table.insert(local_fn.name.clone(), local_fn);

        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let opts = Opts::for_profile(Profile::ReleaseFast);
        let plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );

        let slice_a = &plan.slices[&pid_a];
        let expected_imports: BTreeSet<JsName> = [
            "always_ok",
            "leaf_ok",
            "loop_ok",
            "const_ok",
            "sole_ok",
            "small_ok",
        ]
        .into_iter()
        .map(|s| JsName::new(s.to_owned()))
        .collect();
        assert_eq!(slice_a.inline_imports, expected_imports);
        assert!(slice_a
            .local_only_callees
            .contains(&JsName::new("same_part_fn".to_owned())));
        assert_eq!(
            plan.sole_callers.get(&JsName::new("sole_ok".to_owned())),
            Some(&JsName::new("caller_a".to_owned()))
        );
        assert!(!plan
            .sole_callers
            .contains_key(&JsName::new("small_ok".to_owned())));
        assert!(!plan
            .sole_callers
            .contains_key(&JsName::new("self_rec_tiny".to_owned())));
    }

    #[test]
    fn cross_partition_inline_imports_respects_cap_and_priority() {
        let opts = Opts::for_profile(Profile::ReleaseFast);
        let mut cap_table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut cap_caller_thin = base_thin(200);
        let mut cap_refs = BTreeSet::new();
        for i in 0..300u32 {
            let callee_name = JsName::new(format!("h_{i:03}"));
            cap_refs.insert(callee_name.clone());
            let in_loop = i == 299;
            cap_caller_thin.call_edges.push(ThinCallEdge {
                callee: callee_name.clone(),
                in_loop,
                const_arg_mask: 0,
                call_count: 1,
            });
            let mut c_thin = base_thin(100 + (i % 50));
            if i == 298 {
                c_thin.inline_hint = InlineHint::Always;
            }
            let item = fn_item(
                callee_name.as_str(),
                "crate_b",
                &format!("crate_b::m::h_{i:03}"),
                &[],
                callee_name.as_str().as_bytes(),
                Some(c_thin),
            );
            cap_table.insert(callee_name, item);
        }
        let mut cap_caller = fn_item(
            "cap_root",
            "crate_a",
            "crate_a::m::root",
            &[],
            b"cap_root",
            Some(cap_caller_thin),
        );
        cap_caller.refs = cap_refs;
        cap_caller.linkage = Linkage::exported(cap_caller.name.clone());
        let cap_pid = partition_id_for(&cap_caller);
        cap_table.insert(cap_caller.name.clone(), cap_caller);

        let cap_reach: Vec<JsName> = cap_table.keys().cloned().collect();
        let cap_plan = solve_stage1_with_str_prov_mode(
            &cap_table,
            &cap_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        let cap_imports = &cap_plan.slices[&cap_pid].inline_imports;
        assert_eq!(cap_imports.len(), MAX_IMPORTS_PER_PARTITION);
        assert!(
            cap_imports.contains(&JsName::new("h_299".to_owned())),
            "in_loop callee must outrank non-loop callees under cap"
        );
        assert!(
            cap_imports.contains(&JsName::new("h_298".to_owned())),
            "inline(always) callee must outrank plain callees under cap"
        );
    }

    #[test]
    fn narrow_cache_key_ignores_unrelated_partitions_and_invalidates_on_relevant_edits() {
        let mod_p = "app::alpha";
        let mod_q = distinct_module_in_crate("app", mod_p);

        let mut p_thin = base_thin(120);
        p_thin.call_edges.push(ThinCallEdge {
            callee: JsName::new("shared_big".to_owned()),
            in_loop: false,
            const_arg_mask: 0,
            call_count: 1,
        });
        let mut p_item = fn_item(
            "p_entry",
            "app",
            &format!("{mod_p}::run"),
            &["shared_big"],
            b"p-v1",
            Some(p_thin),
        );
        p_item.linkage = Linkage::exported(p_item.name.clone());

        let mut q_item = fn_item(
            "q_entry",
            "app",
            &format!("{mod_q}::run"),
            &["shared_big"],
            b"q-v1",
            Some(base_thin(120)),
        );
        q_item.linkage = Linkage::exported(q_item.name.clone());

        // Large external dependency (> 192 bytes, 2 callers -> not imported, only external_dep).
        let dep_item = fn_item(
            "shared_big",
            "lib_dep",
            "lib_dep::util::big",
            &[],
            b"dep-v1",
            Some(base_thin(900)),
        );

        let pid_p = partition_id_for(&p_item);
        let pid_q = partition_id_for(&q_item);
        assert_ne!(pid_p, pid_q);

        let mut table_before = BTreeMap::new();
        for it in [p_item, q_item, dep_item] {
            table_before.insert(it.name.clone(), it);
        }
        let reach_before: Vec<JsName> = table_before.keys().cloned().collect();
        let opts = Opts::for_profile(Profile::ReleaseFast);

        let plan_before = solve_stage1_with_str_prov_mode(
            &table_before,
            &reach_before,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        let key_p_before = plan_before.slices[&pid_p].full_key;
        let key_q_before = plan_before.slices[&pid_q].full_key;

        // 1. Edit unrelated partition Q AND add a brand-new item in Q: P's full_key MUST NOT move!
        let mut table_edit_q = table_before.clone();
        let mut q_edited = fn_item(
            "q_entry",
            "app",
            &format!("{mod_q}::run"),
            &["shared_big", "q_extra"],
            b"q-v2-edited",
            Some(base_thin(340)),
        );
        q_edited.linkage = Linkage::exported(q_edited.name.clone());
        let q_extra = fn_item(
            "q_extra",
            "app",
            &format!("{mod_q}::extra"),
            &[],
            b"q-extra",
            Some(base_thin(80)),
        );
        table_edit_q.insert(q_edited.name.clone(), q_edited);
        table_edit_q.insert(q_extra.name.clone(), q_extra);
        let reach_edit_q: Vec<JsName> = table_edit_q.keys().cloned().collect();
        let plan_edit_q = solve_stage1_with_str_prov_mode(
            &table_edit_q,
            &reach_edit_q,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert_eq!(
            plan_edit_q.slices[&pid_p].full_key, key_p_before,
            "editing unrelated partition Q must leave partition P's full_key unchanged"
        );
        assert_ne!(
            plan_edit_q.slices[&pid_q].full_key, key_q_before,
            "editing partition Q must invalidate Q's own full_key"
        );

        // 2. Editing P's external_dep (`shared_big`) MUST invalidate P's full_key.
        let mut table_edit_dep = table_before.clone();
        table_edit_dep.insert(
            JsName::new("shared_big".to_owned()),
            fn_item(
                "shared_big",
                "lib_dep",
                "lib_dep::util::big",
                &[],
                b"dep-v2",
                Some(base_thin(900)),
            ),
        );
        let plan_edit_dep = solve_stage1_with_str_prov_mode(
            &table_edit_dep,
            &reach_before,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert_ne!(plan_edit_dep.slices[&pid_p].full_key, key_p_before);

        // 3. Changing ThinLtoMode or global flags invalidates P's full_key.
        let mut opts_explicit = opts.clone();
        opts_explicit.link.thin_lto = ThinLtoMode::On;
        let plan_opts = solve_stage1_with_str_prov_mode(
            &table_before,
            &reach_before,
            &opts_explicit,
            None,
            StrProvenanceMode::Auto,
        );
        assert_ne!(plan_opts.slices[&pid_p].full_key, key_p_before);

        let plan_fat = solve_stage1_with_str_prov_mode(
            &table_before,
            &reach_before,
            &opts,
            None,
            StrProvenanceMode::Fat,
        );
        assert_ne!(plan_fat.slices[&pid_p].full_key, key_p_before);
    }

    #[test]
    fn fail_closed_when_any_reachable_item_lacks_valid_thin_summary() {
        let trait_def = DefinitionId {
            crate_id: 1,
            local_hash: 42,
        };
        let mut root_thin = base_thin(100);
        root_thin.flags = ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL;
        let mut root = fn_item(
            "root",
            "app",
            "app::main",
            &["vt_1", "missing_fn"],
            b"root",
            Some(root_thin),
        );
        root.linkage = Linkage::exported(root.name.clone());
        root.allocator_provider = AllocatorProvider::Default;

        let vt = vtable_item(
            "vt_1",
            "app",
            "app::vt_1",
            TypeId(99),
            Some(trait_def),
            &[],
            &[],
        );

        // Missing ThinSummary on a reachable JIR-body Fn.
        let missing = fn_item("missing_fn", "dep", "dep::missing", &[], b"missing", None);

        let mut table = BTreeMap::new();
        for it in [root, vt, missing] {
            table.insert(it.name.clone(), it);
        }
        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let mut opts = Opts::for_profile(Profile::ReleaseFast);
        opts.link.optimizer = OptimizerConfig::on();

        let plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert!(plan.any_missing_summary);
        assert!(plan.fat_str);
        assert!(plan.track_panic_unwind);
        assert_eq!(plan.byte_views, ByteViewPlan::RawByteDerefs);
        assert!(!plan.heap.typed_heap_enabled);
        assert_eq!(plan.heap.typed_heap_mode, TypedHeapMode::Off);
        assert!(!plan.heap.native_vec_enabled);
        assert!(!plan.heap.native_string_enabled);
        assert!(plan.heap.raw_alloc_reachable);
        assert!(plan.heap.non_rc_raw_alloc_reachable);
        assert!(plan.heap.any_boxed);
        assert!(plan.heap.all_adts_boxed);
        assert!(plan.heap.all_non_adt_boxed);
        assert!(plan.heap.all_zst_fields_observed);
        assert!(plan.cha_unique_vtables.is_empty());

        // Explicit `StrProvenanceMode::Off` still wins for `fat_str` while everything else stays fail-closed.
        let plan_off = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Off,
        );
        assert!(plan_off.any_missing_summary);
        assert!(!plan_off.fat_str);
        assert!(plan_off.track_panic_unwind);
        assert_eq!(plan_off.byte_views, ByteViewPlan::RawByteDerefs);

        // Stale format version also triggers fail-closed fallback.
        let mut bad_format_thin = base_thin(50);
        bad_format_thin.format = THIN_SUMMARY_FORMAT.wrapping_add(1);
        table.insert(
            JsName::new("missing_fn".to_owned()),
            fn_item(
                "missing_fn",
                "dep",
                "dep::missing",
                &[],
                b"missing-bad-fmt",
                Some(bad_format_thin),
            ),
        );
        let plan_bad_fmt = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert!(plan_bad_fmt.any_missing_summary);
        assert_eq!(plan_bad_fmt.byte_views, ByteViewPlan::RawByteDerefs);
        assert!(plan_bad_fmt.cha_unique_vtables.is_empty());
    }

    #[test]
    fn cha_relevant_slice_vtable_and_drop_glue_indexes_and_heap_fast_paths() {
        let trait_unique = DefinitionId {
            crate_id: 2,
            local_hash: 10,
        };
        let trait_multi = DefinitionId {
            crate_id: 2,
            local_hash: 20,
        };
        let trait_super = DefinitionId {
            crate_id: 2,
            local_hash: 30,
        };
        let trait_disq = DefinitionId {
            crate_id: 2,
            local_hash: 40,
        };

        let mut virtual_caller_thin = base_thin(80);
        virtual_caller_thin.flags = ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL;
        virtual_caller_thin.dyn_disqualified_traits.push(trait_disq);
        let mut virtual_caller = fn_item(
            "virt_caller",
            "crate_v",
            "crate_v::dispatch::call",
            &[
                "vt_unique",
                "vt_multi_1",
                "vt_multi_2",
                "vt_super",
                "vt_disq",
                "dg_foo",
            ],
            b"virt_caller",
            Some(virtual_caller_thin),
        );
        virtual_caller.linkage = Linkage::exported(virtual_caller.name.clone());
        virtual_caller.allocator_provider = AllocatorProvider::Default;
        let pid_v = partition_id_for(&virtual_caller);

        let mut plain_caller = fn_item(
            "plain_caller",
            "crate_p",
            "crate_p::plain::run",
            &[],
            b"plain_caller",
            Some(base_thin(80)),
        );
        plain_caller.linkage = Linkage::exported(plain_caller.name.clone());
        let pid_p = partition_id_for(&plain_caller);

        let vt_unique = vtable_item(
            "vt_unique",
            "crate_t",
            "crate_t::vt_unique",
            TypeId(101),
            Some(trait_unique),
            &[],
            &["vt_super"],
        );
        let vt_multi_1 = vtable_item(
            "vt_multi_1",
            "crate_t",
            "crate_t::vt_multi_1",
            TypeId(102),
            Some(trait_multi),
            &[],
            &[],
        );
        let vt_multi_2 = vtable_item(
            "vt_multi_2",
            "crate_t",
            "crate_t::vt_multi_2",
            TypeId(103),
            Some(trait_multi),
            &[],
            &[],
        );
        let vt_super = vtable_item(
            "vt_super",
            "crate_t",
            "crate_t::vt_super",
            TypeId(101),
            Some(trait_super),
            &[],
            &[],
        );
        let vt_disq = vtable_item(
            "vt_disq",
            "crate_t",
            "crate_t::vt_disq",
            TypeId(104),
            Some(trait_disq),
            &[],
            &[],
        );

        let mut dg_thin = base_thin(40);
        dg_thin.drop_glue_ty = Some(TypeId(555));
        let dg_item = fn_item(
            "dg_foo",
            "crate_t",
            "core::ptr::drop_in_place::<Foo>",
            &[],
            b"dg_foo",
            Some(dg_thin),
        );

        let mut table = BTreeMap::new();
        for it in [
            virtual_caller,
            plain_caller,
            vt_unique,
            vt_multi_1,
            vt_multi_2,
            vt_super,
            vt_disq,
            dg_item,
        ] {
            table.insert(it.name.clone(), it);
        }
        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let opts = Opts::for_profile(Profile::ReleaseFast);

        let plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );

        assert!(!plan.any_missing_summary);
        // Only `trait_unique` survives CHA; multi-impl, supertrait upcast, and disqualified are excluded.
        assert_eq!(plan.cha_unique_vtables.len(), 1);
        assert_eq!(
            plan.cha_unique_vtables.get(&trait_unique),
            Some(&JsName::new("vt_unique".to_owned()))
        );
        // Virtual partition gets `relevant_cha`, plain partition gets empty `relevant_cha`.
        assert_eq!(plan.slices[&pid_v].relevant_cha, plan.cha_unique_vtables);
        assert!(plan.slices[&pid_p].relevant_cha.is_empty());

        // Summary indexes populated directly from S2.
        assert_eq!(
            plan.vtables_from_summary
                .get(&(TypeId(101), Some(trait_unique))),
            Some(&JsName::new("vt_unique".to_owned()))
        );
        assert_eq!(
            plan.drop_glue_from_summary.get(&TypeId(555)),
            Some(&JsName::new("dg_foo".to_owned()))
        );

        // Default allocator + optimized + clean summaries enables Tier-A / native Vec / native String.
        assert!(plan.heap.typed_heap_enabled);
        assert_eq!(plan.heap.typed_heap_mode, TypedHeapMode::Unregistered);
        assert!(plan.heap.native_vec_enabled);
        assert!(plan.heap.native_string_enabled);
        assert!(plan.heap.any_boxed, "vtables set HAS_BOX_OR_UNSIZE");
    }

    #[test]
    fn defining_crate_id_ignores_core_alloc_monomorphizations_emitted_in_downstream_crates() {
        const CORE_CRATE_ID: u64 = 0x1111_2222_3333_4444;
        const ALLOC_CRATE_ID: u64 = 0x5555_6666_7777_8888;
        const SQLPARSER_CRATE_ID: u64 = 0x9999_aaaa_bbbb_cccc;

        let fn_with_crate_id = |name: &str,
                                emitting_crate: &str,
                                defining_crate_id: u64,
                                local_hash: u64,
                                debug_path: &str,
                                refs: &[&str],
                                flags: ThinFlags| {
            let mut item = fn_item(name, emitting_crate, debug_path, refs, name.as_bytes(), {
                let mut t = base_thin(80);
                t.flags = flags;
                Some(t)
            });
            let mut summary = item.jir.summary().expect("summary").clone();
            summary.key.item = Some(ItemId {
                definition: DefinitionId {
                    crate_id: defining_crate_id,
                    local_hash,
                },
                instantiation: u128::from(local_hash),
            });
            item.jir = LinkJir::from_summary(summary);
            item
        };

        let opts = Opts::for_profile(Profile::ReleaseFast);

        // 1. `core::str` & `alloc::string` monomorphizations (and a blanket impl) emitted inside
        // `libsqlparser.rlib` carry `HAS_STR_PROV_SINK`, while `sqlparser::parse` itself is clean.
        let mut table = BTreeMap::new();
        let core_anchor = fn_with_crate_id(
            "core_anchor",
            "core",
            CORE_CRATE_ID,
            1,
            "core::panicking::panic",
            &[],
            ThinFlags::EMPTY,
        );
        let alloc_anchor = fn_with_crate_id(
            "alloc_anchor",
            "alloc",
            ALLOC_CRATE_ID,
            2,
            "alloc::raw_vec::capacity_overflow",
            &[],
            ThinFlags::EMPTY,
        );
        let core_mono_in_sqlparser = fn_with_crate_id(
            "core_str_mono",
            "sqlparser",
            CORE_CRATE_ID,
            3,
            "core::str::<impl str>::as_ptr",
            &[],
            ThinFlags::HAS_STR_PROV_SINK,
        );
        let alloc_blanket_in_sqlparser = fn_with_crate_id(
            "alloc_to_string_mono",
            "sqlparser",
            ALLOC_CRATE_ID,
            4,
            "<T as alloc::string::ToString>::to_string",
            &[],
            ThinFlags::HAS_STR_PROV_SINK,
        );
        let mut sqlparser_user = fn_with_crate_id(
            "sqlparser_parse",
            "sqlparser",
            SQLPARSER_CRATE_ID,
            5,
            "sqlparser::parser::Parser::parse_sql",
            &["core_str_mono", "alloc_to_string_mono"],
            ThinFlags::EMPTY,
        );
        sqlparser_user.linkage = Linkage::exported(sqlparser_user.name.clone());

        for it in [
            core_anchor,
            alloc_anchor,
            core_mono_in_sqlparser,
            alloc_blanket_in_sqlparser,
            sqlparser_user,
        ] {
            table.insert(it.name.clone(), it);
        }
        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let clean_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert!(
            !clean_plan.fat_str,
            "core/alloc monomorphizations emitted in sqlparser must NOT trigger fat_str"
        );

        // 2. A genuine non-stdlib user function with `HAS_STR_PROV_SINK` MUST trigger `fat_str`.
        let user_sink = fn_with_crate_id(
            "sqlparser_user_sink",
            "sqlparser",
            SQLPARSER_CRATE_ID,
            6,
            "sqlparser::tokenizer::span_offset",
            &[],
            ThinFlags::HAS_STR_PROV_SINK,
        );
        table.insert(user_sink.name.clone(), user_sink);
        let reachable_sink: Vec<JsName> = table.keys().cloned().collect();
        let sink_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable_sink,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert!(
            sink_plan.fat_str,
            "non-stdlib user function with HAS_STR_PROV_SINK must trigger fat_str"
        );

        // 3. Synthetic tests where `core` and `app` share a colliding fake `crate_id` must still
        // fail closed and treat `app` as non-stdlib.
        let mut colliding_table = BTreeMap::new();
        let fake_core = fn_with_crate_id(
            "fake_core",
            "core",
            1,
            10,
            "core::str::len",
            &[],
            ThinFlags::EMPTY,
        );
        let mut fake_app = fn_with_crate_id(
            "fake_app",
            "app",
            1,
            11,
            "app::main",
            &["fake_core"],
            ThinFlags::HAS_STR_PROV_SINK,
        );
        fake_app.linkage = Linkage::exported(fake_app.name.clone());
        colliding_table.insert(fake_core.name.clone(), fake_core);
        colliding_table.insert(fake_app.name.clone(), fake_app);
        let colliding_reach: Vec<JsName> = colliding_table.keys().cloned().collect();
        let colliding_plan = solve_stage1_with_str_prov_mode(
            &colliding_table,
            &colliding_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert!(
            colliding_plan.fat_str,
            "colliding fake crate_id must not misclassify non-stdlib app as core/alloc"
        );
    }

    fn test_type_unit(id: TypeId) -> rcgjs_object::jir::types::TypeDescriptor {
        rcgjs_object::jir::types::TypeDescriptor {
            id,
            name: None,
            kind: rcgjs_object::jir::types::TypeKind::Tuple(Vec::new()),
            layout: rcgjs_object::jir::types::LayoutFacts::zst(),
            js: rcgjs_object::jir::types::JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn test_type_int32(id: TypeId, signed: bool) -> rcgjs_object::jir::types::TypeDescriptor {
        use rcgjs_object::jir::types::{IntFacts, IntWidth, JsFacts, LayoutFacts, TypeKind};
        let align = std::num::NonZeroU64::new(4).expect("non-zero");
        rcgjs_object::jir::types::TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align),
            js: JsFacts {
                int: Some(IntFacts {
                    signed,
                    width: IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn encode_crate_items(
        crate_name: &str,
        items: &[rcgjs_object::item::JsItem],
        interns: Interns,
    ) -> Vec<LinkItem> {
        let identity = rcgjs_object::item::ObjectIdentity::default();
        let bytes = rcgjs_object::item::write_object(
            items,
            crate_name,
            &identity,
            interns,
            &BTreeMap::new(),
        );
        read_object(&bytes)
            .expect("valid object")
            .expect("contains rcgjs object")
            .items
    }

    fn encode_direct_caller_item(caller_id: ItemId, helper_id: ItemId, u32_ty: TypeId) -> LinkItem {
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::item::{JirItem, JsItem, JsItemPayload};
        use rcgjs_object::jir::origin::CallerLocation;
        use rcgjs_object::jir::semantic::{
            BlockId, Call, CallSemantic, Callee, Constant, DirectItemRef, LocalId, Operand,
            OperandKind, Place, Unwind,
        };

        let mut interns = Interns::default();
        interns.types.insert(test_type_int32(u32_ty, false));
        let caller_path = interns.strings.intern("crate_a::entry::run".to_owned());
        let helper_sym = interns.strings.intern("helper_b".to_owned());

        let mut locals = IndexVec::new();
        locals.push(Local {
            ty: u32_ty,
            role: LocalRole::Return,
        });
        let mut blocks = IndexVec::new();
        blocks.push(BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Call(Call {
                callee: Callee::Direct(DirectItemRef {
                    item: helper_id,
                    link_name: helper_sym,
                }),
                semantic: CallSemantic::Ordinary,
                arguments: vec![Operand {
                    ty: u32_ty,
                    kind: OperandKind::Constant(Constant::Scalar { bits: 7, bytes: 4 }),
                }],
                destination: Place {
                    local: LocalId(0),
                    projection: Vec::new(),
                    ty: u32_ty,
                },
                target: Some(BlockId(1)),
                unwind: Unwind::Continue,
                track_caller: CallerLocation::None,
            }),
        });
        blocks.push(BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        });

        let caller_name = JsName::new("caller_a".to_owned());
        let js_caller = JsItem::new_jir(
            caller_name.clone(),
            ItemKind::Fn,
            BTreeSet::from([JsName::new("helper_b".to_owned())]),
            Vec::new(),
            Linkage::exported(caller_name),
            "crate_a::entry::run".to_owned(),
            JsItemPayload::encoded(JirItem {
                body: Body::Function(FnBody {
                    item: caller_id,
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: Vec::new(),
                        result: u32_ty,
                        abi: AbiSignature::default(),
                    },
                    locals,
                    blocks,
                }),
                origins: OriginTable::empty(caller_path),
            }),
        );
        encode_crate_items("crate_a", &[js_caller], interns)
            .into_iter()
            .next()
            .expect("caller item")
    }

    fn encode_helper_fn_item(
        helper_id: ItemId,
        body_const: u128,
        arg_ty: TypeId,
        res_ty: TypeId,
        caller_loc: bool,
        inline: InlineHint,
    ) -> LinkItem {
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::item::{JirItem, JsItem, JsItemPayload};
        use rcgjs_object::jir::semantic::{
            Constant, LocalId, Operand, OperandKind, Place, Rvalue, Statement, StatementKind,
        };

        let mut interns = Interns::default();
        interns.types.insert(test_type_int32(TypeId(1), false));
        interns.types.insert(test_type_int32(TypeId(2), true));
        let helper_path = interns.strings.intern("crate_b::lib::helper_b".to_owned());

        let mut locals = IndexVec::new();
        locals.push(Local {
            ty: res_ty,
            role: LocalRole::Return,
        });
        locals.push(Local {
            ty: arg_ty,
            role: LocalRole::Argument,
        });
        let mut blocks = IndexVec::new();
        blocks.push(BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: res_ty,
                    },
                    value: Rvalue::Use(Operand {
                        ty: res_ty,
                        kind: OperandKind::Constant(Constant::Scalar {
                            bits: body_const,
                            bytes: 4,
                        }),
                    }),
                },
            }],
            terminator: Terminator::Return,
        });

        let js_helper = JsItem::new_jir(
            JsName::new("helper_b".to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate_b::lib::helper_b".to_owned(),
            JsItemPayload::encoded(JirItem {
                body: Body::Function(FnBody {
                    item: helper_id,
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: vec![arg_ty],
                        result: res_ty,
                        abi: AbiSignature {
                            parameters: 1 + u16::from(caller_loc),
                            spread: None,
                            caller_location: caller_loc,
                            inline,
                        },
                    },
                    locals,
                    blocks,
                }),
                origins: OriginTable::empty(helper_path),
            }),
        );
        encode_crate_items("crate_b", &[js_helper], interns)
            .into_iter()
            .next()
            .expect("helper item")
    }

    fn encode_indirect_caller_item() -> LinkItem {
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::item::{JirItem, JsItem, JsItemPayload};
        use rcgjs_object::jir::origin::CallerLocation;
        use rcgjs_object::jir::semantic::{
            BlockId, Call, CallSemantic, Callee, LocalId, Operand, OperandKind, Place, Unwind,
        };
        use rcgjs_object::jir::types::{
            JsFacts, LayoutFacts, SigAbi, SigDescriptor, TypeDescriptor, TypeKind,
        };

        const UNIT_TY: TypeId = TypeId(1);
        const FN_PTR_TY: TypeId = TypeId(3);

        let mut interns = Interns::default();
        interns.types.insert(test_type_unit(UNIT_TY));
        let sig = interns.intern_sig(SigDescriptor {
            inputs: Vec::new(),
            output: UNIT_TY,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: true,
        });
        let align = std::num::NonZeroU64::new(4).expect("non-zero");
        interns.types.insert(TypeDescriptor {
            id: FN_PTR_TY,
            name: None,
            kind: TypeKind::FnPtr { sig },
            layout: LayoutFacts::sized(4, align),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: FN_PTR_TY,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let path = interns.strings.intern("crate_ind::fp::call".to_owned());
        let mut locals = IndexVec::new();
        locals.push(Local {
            ty: UNIT_TY,
            role: LocalRole::Return,
        });
        locals.push(Local {
            ty: FN_PTR_TY,
            role: LocalRole::Argument,
        });
        let mut blocks = IndexVec::new();
        blocks.push(BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Call(Call {
                callee: Callee::Indirect {
                    function: Box::new(Operand {
                        ty: FN_PTR_TY,
                        kind: OperandKind::Copy(Place {
                            local: LocalId(1),
                            projection: Vec::new(),
                            ty: FN_PTR_TY,
                        }),
                    }),
                    signature: FN_PTR_TY,
                },
                semantic: CallSemantic::Ordinary,
                arguments: Vec::new(),
                destination: Place {
                    local: LocalId(0),
                    projection: Vec::new(),
                    ty: UNIT_TY,
                },
                target: Some(BlockId(1)),
                unwind: Unwind::Continue,
                track_caller: CallerLocation::None,
            }),
        });
        blocks.push(BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        });
        let name = JsName::new("ind_caller".to_owned());
        let js_item = JsItem::new_jir(
            name.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(name),
            "crate_ind::fp::call".to_owned(),
            JsItemPayload::encoded(JirItem {
                body: Body::Function(FnBody {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 1,
                        },
                        instantiation: 1,
                    },
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: vec![FN_PTR_TY],
                        result: UNIT_TY,
                        abi: AbiSignature {
                            parameters: 1,
                            spread: None,
                            caller_location: false,
                            inline: InlineHint::None,
                        },
                    },
                    locals,
                    blocks,
                }),
                origins: OriginTable::empty(path),
            }),
        );
        encode_crate_items("crate_ind", &[js_item], interns)
            .into_iter()
            .next()
            .expect("ind_caller")
    }

    fn encode_virtual_caller_item(trait_def: DefinitionId) -> LinkItem {
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::item::{JirItem, JsItem, JsItemPayload};
        use rcgjs_object::jir::origin::CallerLocation;
        use rcgjs_object::jir::semantic::{
            BlockId, Call, CallSemantic, Callee, LocalId, Place, Unwind,
        };
        use rcgjs_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeKind};

        const UNIT_TY: TypeId = TypeId(1);
        const DYN_TY: TypeId = TypeId(4);

        let mut interns = Interns::default();
        interns.types.insert(test_type_unit(UNIT_TY));
        interns.types.insert(TypeDescriptor {
            id: DYN_TY,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(trait_def),
                auto: Vec::new(),
            },
            layout: LayoutFacts::zst(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: DYN_TY,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let path = interns.strings.intern("crate_virt::dyn::call".to_owned());
        let mut locals = IndexVec::new();
        locals.push(Local {
            ty: UNIT_TY,
            role: LocalRole::Return,
        });
        let mut blocks = IndexVec::new();
        blocks.push(BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Call(Call {
                callee: Callee::Virtual {
                    slot: 3,
                    receiver: DYN_TY,
                },
                semantic: CallSemantic::Ordinary,
                arguments: Vec::new(),
                destination: Place {
                    local: LocalId(0),
                    projection: Vec::new(),
                    ty: UNIT_TY,
                },
                target: Some(BlockId(1)),
                unwind: Unwind::Continue,
                track_caller: CallerLocation::None,
            }),
        });
        blocks.push(BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        });
        let name = JsName::new("virt_caller".to_owned());
        let js_item = JsItem::new_jir(
            name.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(name),
            "crate_virt::dyn::call".to_owned(),
            JsItemPayload::encoded(JirItem {
                body: Body::Function(FnBody {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 2,
                        },
                        instantiation: 2,
                    },
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: Vec::new(),
                        result: UNIT_TY,
                        abi: AbiSignature::default(),
                    },
                    locals,
                    blocks,
                }),
                origins: OriginTable::empty(path),
            }),
        );
        encode_crate_items("crate_virt", &[js_item], interns)
            .into_iter()
            .next()
            .expect("virt_caller")
    }

    fn encode_vtable_item(
        name: &str,
        crate_name: &str,
        trait_def: DefinitionId,
        local_hash: u64,
    ) -> LinkItem {
        use rcgjs_object::item::{JirItem, JsItem, JsItemPayload};
        use rcgjs_object::jir::semantic::VtableBody;

        const U32_TY: TypeId = TypeId(2);
        let mut interns = Interns::default();
        interns.types.insert(test_type_int32(U32_TY, false));
        let path = interns.strings.intern(format!("{crate_name}::{name}"));
        let align = std::num::NonZeroU64::new(4).expect("non-zero");
        let js_item = JsItem::new_jir(
            JsName::new(name.to_owned()),
            ItemKind::Vtable,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            format!("{crate_name}::{name}"),
            JsItemPayload::encoded(JirItem {
                body: Body::Vtable(VtableBody {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: trait_def.crate_id,
                            local_hash,
                        },
                        instantiation: u128::from(local_hash),
                    },
                    concrete: U32_TY,
                    trait_ref: Some(trait_def),
                    drop_in_place: None,
                    size: 4,
                    align,
                    methods: Vec::new(),
                }),
                origins: OriginTable::empty(path),
            }),
        );
        encode_crate_items(crate_name, &[js_item], interns)
            .into_iter()
            .next()
            .expect("vtable")
    }

    #[test]
    fn non_inlined_external_fn_body_edit_preserves_caller_key_and_abi_edit_invalidates() {
        const U32_TY: TypeId = TypeId(1);
        const I32_TY: TypeId = TypeId(2);
        let helper_id = ItemId {
            definition: DefinitionId {
                crate_id: 20,
                local_hash: 100,
            },
            instantiation: 100,
        };
        let caller_id = ItemId {
            definition: DefinitionId {
                crate_id: 10,
                local_hash: 1,
            },
            instantiation: 1,
        };

        let opts = Opts::for_profile(Profile::ReleaseFast);
        let solve = |caller: &LinkItem, helper: &LinkItem| {
            let mut table = BTreeMap::new();
            table.insert(caller.name.clone(), caller.clone());
            table.insert(helper.name.clone(), helper.clone());
            let reachable: Vec<JsName> = table.keys().cloned().collect();
            solve_stage1_with_str_prov_mode(
                &table,
                &reachable,
                &opts,
                None,
                StrProvenanceMode::Auto,
            )
        };

        let caller = encode_direct_caller_item(caller_id, helper_id, U32_TY);
        let pid_a = partition_id_for(&caller);

        let helper_v1 =
            encode_helper_fn_item(helper_id, 11, U32_TY, U32_TY, false, InlineHint::Never);
        let pid_b = partition_id_for(&helper_v1);
        assert_ne!(pid_a, pid_b);
        assert!(
            valid_physical(helper_v1.jir.summary().expect("summary")).is_some(),
            "encoded helper must carry a valid matching PhysicalSummary"
        );
        let plan_v1 = solve(&caller, &helper_v1);
        let slice_a_v1 = &plan_v1.slices[&pid_a];
        assert!(!slice_a_v1.inline_imports.contains(&helper_v1.name));
        assert!(slice_a_v1.external_deps.contains(&helper_v1.name));
        let key_a_v1 = slice_a_v1.full_key;
        let key_b_v1 = plan_v1.slices[&pid_b].full_key;

        // 1. Body-only edit inside non-inlined external Fn changes helper's own semantic_hash and
        //    partition key, but MUST leave caller's partition key bit-identical.
        let helper_v2 =
            encode_helper_fn_item(helper_id, 42, U32_TY, U32_TY, false, InlineHint::Never);
        assert_ne!(
            helper_v1.jir.summary().and_then(ItemSummary::semantic_hash),
            helper_v2.jir.summary().and_then(ItemSummary::semantic_hash)
        );
        let plan_v2 = solve(&caller, &helper_v2);
        assert_ne!(plan_v2.slices[&pid_b].full_key, key_b_v1);
        assert_eq!(
            plan_v2.slices[&pid_a].full_key, key_a_v1,
            "body-only edit to non-inlined external Fn must not invalidate caller partition"
        );

        // 2. ABI edit (`caller_location`) MUST invalidate caller's partition key, and subsequent
        //    body edits to a `#[track_caller]` external dep fail closed.
        let helper_loc_v1 =
            encode_helper_fn_item(helper_id, 11, U32_TY, U32_TY, true, InlineHint::Never);
        let key_loc_v1 = solve(&caller, &helper_loc_v1).slices[&pid_a].full_key;
        assert_ne!(key_loc_v1, key_a_v1);
        let helper_loc_v2 =
            encode_helper_fn_item(helper_id, 42, U32_TY, U32_TY, true, InlineHint::Never);
        assert_ne!(
            solve(&caller, &helper_loc_v2).slices[&pid_a].full_key,
            key_loc_v1,
            "#[track_caller] external dep must fail closed on body edits"
        );

        // 2b. Closure external dep fails closed on body edits.
        let mut closure_v1 =
            encode_helper_fn_item(helper_id, 11, U32_TY, U32_TY, false, InlineHint::Never);
        closure_v1.debug_path = "crate_b::lib::make::{{closure}}".to_owned();
        let mut closure_v2 =
            encode_helper_fn_item(helper_id, 42, U32_TY, U32_TY, false, InlineHint::Never);
        closure_v2.debug_path = "crate_b::lib::make::{{closure}}".to_owned();
        assert_ne!(
            solve(&caller, &closure_v1).slices[&pid_a].full_key,
            solve(&caller, &closure_v2).slices[&pid_a].full_key,
            "closure external dep must fail closed on body edits"
        );

        // 3. Result type edit (`u32 -> i32`) MUST invalidate caller's partition key.
        let helper_res_ty =
            encode_helper_fn_item(helper_id, 11, U32_TY, I32_TY, false, InlineHint::Never);
        assert_ne!(
            solve(&caller, &helper_res_ty).slices[&pid_a].full_key,
            key_a_v1
        );

        // 4. Parameter type edit (`u32 -> i32`) MUST invalidate caller's partition key.
        let helper_arg_ty =
            encode_helper_fn_item(helper_id, 11, I32_TY, U32_TY, false, InlineHint::Never);
        assert_ne!(
            solve(&caller, &helper_arg_ty).slices[&pid_a].full_key,
            key_a_v1
        );

        // 5. Promoting helper to `InlineHint::Always` imports its body into caller's partition,
        //    so both the promotion and subsequent body edits MUST invalidate caller's key.
        let helper_always_v1 =
            encode_helper_fn_item(helper_id, 11, U32_TY, U32_TY, false, InlineHint::Always);
        let plan_always_v1 = solve(&caller, &helper_always_v1);
        assert!(plan_always_v1.slices[&pid_a]
            .inline_imports
            .contains(&helper_always_v1.name));
        let key_a_always_v1 = plan_always_v1.slices[&pid_a].full_key;
        assert_ne!(key_a_always_v1, key_a_v1);

        let helper_always_v2 =
            encode_helper_fn_item(helper_id, 42, U32_TY, U32_TY, false, InlineHint::Always);
        let plan_always_v2 = solve(&caller, &helper_always_v2);
        assert_ne!(
            plan_always_v2.slices[&pid_a].full_key, key_a_always_v1,
            "body edit to an inline-imported callee must invalidate caller partition"
        );
    }

    #[test]
    fn indirect_only_partition_skips_relevant_cha_while_virtual_partition_keeps_it() {
        let trait_a = DefinitionId {
            crate_id: 30,
            local_hash: 10,
        };
        let trait_b = DefinitionId {
            crate_id: 31,
            local_hash: 20,
        };

        let ind_caller = encode_indirect_caller_item();
        let virt_caller = encode_virtual_caller_item(trait_a);

        // Confirm `ind_caller` sets `HAS_INDIRECT_OR_VIRTUAL_CALL` in `ThinSummary` while its
        // `PhysicalSummary` distinguishes `indirect == true && virtual_call == false`.
        assert!(valid_thin(&ind_caller)
            .expect("thin")
            .flags
            .contains(ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL));
        let ind_phys = valid_physical(ind_caller.jir.summary().expect("summary")).expect("phys");
        assert!(ind_phys.boundary.indirect);
        assert!(!ind_phys.boundary.virtual_call);
        let virt_phys = valid_physical(virt_caller.jir.summary().expect("summary")).expect("phys");
        assert!(virt_phys.boundary.virtual_call);

        let vt_a = encode_vtable_item("vt_a", "crate_vt", trait_a, 100);
        let pid_ind = partition_id_for(&ind_caller);
        let pid_virt = partition_id_for(&virt_caller);

        let mut table = BTreeMap::new();
        for it in [ind_caller, virt_caller, vt_a] {
            table.insert(it.name.clone(), it);
        }
        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let opts = Opts::for_profile(Profile::ReleaseFast);

        let plan1 = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert_eq!(plan1.cha_unique_vtables.len(), 1);
        assert!(
            plan1.slices[&pid_ind].relevant_cha.is_empty(),
            "indirect-only partition must not pull global CHA unique vtables"
        );
        assert_eq!(
            plan1.slices[&pid_virt].relevant_cha,
            plan1.cha_unique_vtables
        );
        let key_ind_1 = plan1.slices[&pid_ind].full_key;
        let key_virt_1 = plan1.slices[&pid_virt].full_key;

        // Adding an unrelated unique trait vtable MUST NOT invalidate the indirect-only partition,
        // while the virtual-call partition updates its CHA slice and key.
        let vt_b = encode_vtable_item("vt_b", "crate_vt2", trait_b, 200);
        table.insert(vt_b.name.clone(), vt_b);
        let reachable2: Vec<JsName> = table.keys().cloned().collect();
        let plan2 = solve_stage1_with_str_prov_mode(
            &table,
            &reachable2,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert_eq!(plan2.cha_unique_vtables.len(), 2);
        assert_eq!(plan2.slices[&pid_ind].full_key, key_ind_1);
        assert_ne!(plan2.slices[&pid_virt].full_key, key_virt_1);
        assert_eq!(plan2.slices[&pid_virt].relevant_cha.len(), 2);
    }

    #[test]
    fn non_offered_item_ignores_unrelated_cgu_interns_and_origins_churn() {
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::item::{JirItem, JsItem, JsItemPayload};

        const UNIT_TY: TypeId = TypeId(1);
        let mod_alloc = "crate_x::alloc_mod";
        let mod_fn = distinct_module_in_crate("crate_x", mod_alloc);

        let build_cgu = |extra_intern: &str, alloc_body: AllocShimBody| {
            let mut interns = Interns::default();
            interns.types.insert(test_type_unit(UNIT_TY));
            let fn_path = interns.strings.intern(format!("{mod_fn}::sibling_fn"));
            let _ = interns.strings.intern(extra_intern.to_owned());

            let mut locals = IndexVec::new();
            locals.push(Local {
                ty: UNIT_TY,
                role: LocalRole::Return,
            });
            let mut blocks = IndexVec::new();
            blocks.push(BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            });
            let sibling_name = JsName::new("sibling_fn".to_owned());
            let js_fn = JsItem::new_jir(
                sibling_name.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::exported(sibling_name),
                format!("{mod_fn}::sibling_fn"),
                JsItemPayload::encoded(JirItem {
                    body: Body::Function(FnBody {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 50,
                                local_hash: 1,
                            },
                            instantiation: 1,
                        },
                        semantic: BodySemantic::Ordinary,
                        signature: Signature {
                            arguments: Vec::new(),
                            result: UNIT_TY,
                            abi: AbiSignature::default(),
                        },
                        locals,
                        blocks,
                    }),
                    origins: OriginTable::empty(fn_path),
                }),
            );
            let alloc_name = JsName::new("alloc_shim".to_owned());
            let js_alloc = JsItem::new_synthesized(
                alloc_name.clone(),
                ItemKind::Alloc,
                SynthesizedItem::AllocShim {
                    params: Vec::new(),
                    body: alloc_body,
                },
                BTreeSet::new(),
                Vec::new(),
                Linkage::fixed(alloc_name),
                format!("{mod_alloc}::alloc_shim"),
            );
            let items = encode_crate_items("crate_x", &[js_fn, js_alloc], interns);
            let mut table = BTreeMap::new();
            for item in items {
                table.insert(item.name.clone(), item);
            }
            table
        };

        let opts = Opts::for_profile(Profile::ReleaseFast);
        let table_v1 = build_cgu("cgu_intern_v1", AllocShimBody::Empty);
        let table_v2 = build_cgu("cgu_intern_v2_unrelated_string_edit", AllocShimBody::Empty);
        let alloc_name = JsName::new("alloc_shim".to_owned());
        let fn_name = JsName::new("sibling_fn".to_owned());

        let alloc_v1 = &table_v1[&alloc_name];
        let alloc_v2 = &table_v2[&alloc_name];
        assert!(!alloc_v1.jir.has_body());
        assert_ne!(
            backing_object(&alloc_v1.jir).and_then(|o| section_checksum(o, SectionId::Interns)),
            backing_object(&alloc_v2.jir).and_then(|o| section_checksum(o, SectionId::Interns)),
            "fixture must mutate CGU SectionId::Interns checksum"
        );

        let pid_alloc = partition_id_for(alloc_v1);
        let pid_fn = partition_id_for(&table_v1[&fn_name]);
        assert_ne!(pid_alloc, pid_fn);

        let reach: Vec<JsName> = table_v1.keys().cloned().collect();
        let plan_v1 = solve_stage1_with_str_prov_mode(
            &table_v1,
            &reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        let plan_v2 = solve_stage1_with_str_prov_mode(
            &table_v2,
            &reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert!(!plan_v1.any_missing_summary);
        assert_eq!(
            plan_v1.slices[&pid_alloc].full_key, plan_v2.slices[&pid_alloc].full_key,
            "non-offered synthesized item must ignore unrelated CGU S1/S5 checksum churn"
        );
        assert_ne!(
            plan_v1.slices[&pid_fn].full_key, plan_v2.slices[&pid_fn].full_key,
            "offered JIR-body item must still track CGU S1 Interns checksum"
        );

        // Mutating the synthesized descriptor itself MUST invalidate its partition key even before
        // `item.js` is rendered.
        let table_v3 = build_cgu(
            "cgu_intern_v1",
            AllocShimBody::Runtime {
                member: "alloc".to_owned(),
                returns: true,
            },
        );
        let plan_v3 = solve_stage1_with_str_prov_mode(
            &table_v3,
            &reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert_ne!(
            plan_v3.slices[&pid_alloc].full_key,
            plan_v1.slices[&pid_alloc].full_key
        );
    }
}
