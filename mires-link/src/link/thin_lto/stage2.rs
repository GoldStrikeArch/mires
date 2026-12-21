//! Stage 2 ThinLTO partition runner, isolated per-partition Phase O, disk cache integration,
//! and Stage 3 splice.
//!
//! Each cache-miss partition executes its interprocedural Phase O passes (`type_id_fold`,
//! `prune_drops`, `prune_invoke`, `devirtualize`, `inline`, `projection`) strictly against its own
//! items, Stage 1 `inline_imports`, `relevant_cha`, and `local_only_callees` without observing
//! mutations from any sibling partition. This guarantees 100% bit-identical JS across cold vs.
//! warm incremental builds and across `MIRES_THREADS=1` vs. `N`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::ops::Bound;
use std::sync::Arc;

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{AbiRewritten, Func, OpKind, PreAbi, RBlockId, RCallee, VerifiedFunc};
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::item::AllocatorProvider;
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::OriginTable;
use mires_object::jir::semantic::{
    AbiSignature, Body, BodySemantic, DefinitionId, FnBody, ItemId, Signature,
};
use mires_object::jir::summary::{ItemClass, ItemSummary};
use mires_object::jir::types::TypeId;
use mires_object::object::ItemKind;

use crate::analysis::byte_views::{ByteViewMode, ByteViewPlan};
use crate::analysis::callgraph;
use crate::analysis::heap::partition_facts as heap_partition_facts;
use crate::analysis::heap::HeapPlan;
use crate::analysis::type_escape::InternsKey;
use crate::diag::Sink;
use crate::item::{ItemMap, JsName, LinkItem, LinkJir, Linkage, Zombie};
use crate::link::compile::fat_region::{FatRegionEnv, InstalledFatRegion};
use crate::link::partition::cache::{
    CachedItem, CachedPartition, CachedSynthesizedItem, PartitionCache, PARTITION_CACHE_SCHEMA,
};
use crate::link::partition::{
    self, active_cache_dir_for_thin_lto, decode_name_set, ensure_core_and_location_decoded,
    is_offered_item,
};
use crate::lower::bigint::BigIntNames;
use crate::lower::bstr::FatStrOptCtx;
use crate::lower::js::host::{DropGlueIndex, ItemIndex};
use crate::lower::js::ptr::ErasedCastFacts;
use crate::lower::js::unsize::VtableIndex;
use crate::opt::devirtualize::{DevirtConfig, DevirtStats, WorldClosure};
use crate::opt::inline::{InlineConfig, InlineStats, Metadata};
use crate::opt::pass_config::{PassConfig, PassGroup};
use crate::opt::OptStats;
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::flat_i64_array::{compute_post_o_ir_live_set, FlatI64ArrayPlan};
use crate::plan::ir_cost::estimate_inline_cost;
use crate::plan::native_types::ReprOutcome;
use crate::plan::pod_flat::PodFlatPlan;
use crate::plan::soa_vec::SoaPlan;
use crate::rt_helper::ShimHelper;

use super::stage1::{ThinLtoPartitionSlice, ThinLtoPlan};

/// Per-item lane outcome returned by [`run_thin_lto_with_cgu`] to `lane/driver.rs` for `LaneRun` assembly.
#[derive(Clone, Debug)]
pub(crate) enum ThinLtoItemOutcome {
    Applied {
        class: ItemClass,
        bytes_jir: usize,
        bytes_min: usize,
        refs_changed: bool,
        stats: OptStats,
        alloc_json: Option<String>,
        js_alloc_json: Option<String>,
    },
    Declined {
        class: ItemClass,
        decline: Decline,
        refs_equal: bool,
    },
}

/// Final Stage 3 result installed into `table` and converted to `LaneRun` by `lane/driver.rs`.
#[derive(Clone, Debug)]
pub(crate) struct ThinLtoRunResult {
    pub(crate) outcomes: BTreeMap<JsName, ThinLtoItemOutcome>,
    pub(crate) inline_stats: InlineStats,
    pub(crate) devirt_stats: DevirtStats,
    pub(crate) dce_items: BTreeSet<JsName>,
    pub(crate) range_asserts: u64,
    pub(crate) range_comparisons: u64,
    pub(crate) witnesses_recorded: u64,
    pub(crate) witnesses_failed: u64,
    pub(crate) abi_json: Option<String>,
    pub(crate) added_items: bool,
    pub(crate) byte_views: ByteViewPlan,
    pub(crate) heap: HeapPlan,
    pub(crate) needs_box_sym_non_enum: bool,
    pub(crate) host_str_mode: crate::link::compile::LaneHostStrMode,
    pub(crate) react_report: Option<mires_jsast::artifact::ReactArtifactReport>,
}

/// Read-only lowering parameters shared across `build_funcs` and Phase C in [`ThinLtoLowerer`].
pub(crate) struct ThinLtoLowerEnv<'a> {
    pub(crate) opts: &'a Opts,
    pub(crate) items: &'a ItemIndex,
    pub(crate) drop_glue: &'a DropGlueIndex,
    pub(crate) vtables: &'a VtableIndex,
    pub(crate) byte_views: ByteViewPlan,
    pub(crate) heap: &'a HeapPlan,
    pub(crate) pod_flat: &'a PodFlatPlan,
    pub(crate) flat_i64_array: &'a FlatI64ArrayPlan,
    pub(crate) erased_cast_facts: Option<&'a ErasedCastFacts>,
    pub(crate) enum_repr: &'a EnumReprPlan,
    pub(crate) fat_str: bool,
    pub(crate) track_panic_unwind: bool,
}

/// Inputs to [`ThinLtoLowerer::probe_stage1_fat_str`] for fast Stage 1 `fat_str = true` proving
/// without whole-program SSA construction.
pub(crate) struct ThinLtoStrProvProbeInput<'a> {
    pub(crate) table: &'a BTreeMap<JsName, LinkItem>,
    pub(crate) probe_names: &'a [JsName],
    pub(crate) complete_candidates: &'a BTreeSet<JsName>,
    pub(crate) s2_core_and_alloc_ids: &'a BTreeSet<u64>,
    pub(crate) need_type_id_fold: bool,
    pub(crate) total_thin_type_id_fns: usize,
    pub(crate) probe_thin_type_id_fns: usize,
    pub(crate) fold_unused_panic_hook: bool,
    pub(crate) opts: &'a Opts,
}

/// Output of [`ThinLtoLowerer::analyze_stage1_fat_str`] for exact whole-program `fat_str`
/// resolution on small/medium programs.
pub(crate) struct ThinLtoStrProvAnalysis {
    pub(crate) fat_str: bool,
    pub(crate) string_provenance_observed: bool,
    pub(crate) witnesses: Vec<BTreeSet<JsName>>,
}

/// One disjoint miss partition (or the uncached extra-miss group) handed to Phase C lowering,
/// partition-scoped constant hoisting, and fail-closed flat-ABI fallback.
pub(crate) struct ThinLtoMissGroup {
    /// Original partition index in `partitions`, or `None` for the `extra_miss_offered` group.
    pub(crate) part_idx: Option<usize>,
    /// Offered items owned by this group.
    pub(crate) offered_items: Vec<JsName>,
    /// Partition-private ABI clone names (`<callee>$n1*`) installed for `abi_plan`.
    pub(crate) abi_clones: Vec<JsName>,
    /// Finalized and screened partition-local flat ABI plan (`AbiPlan::default()` when empty).
    pub(crate) abi_plan: AbiPlan,
    /// Pre-ABI backup of ONLY the owned items rewritten by `abi_plan`, enabling fail-closed
    /// fallback to `AbiPlan::default()` if any item in this partition declines or fails
    /// verification during Phase C / Stage 7.
    pub(crate) pre_abi_touched: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    /// Per-partition identity-free array parameter bitmasks (used in incremental mode so sibling
    /// miss partitions never observe each other's array-parameter proofs).
    pub(crate) id_free_array_params: BTreeMap<JsName, u64>,
    /// Per-partition windowed chunk-slice parameter bitmasks (post-ABI when `abi_plan` is active).
    pub(crate) windowed_chunk_slice_params: BTreeMap<JsName, u64>,
    /// Pre-ABI windowed chunk-slice bitmasks restored if `abi_plan` rolls back in Phase C / Stage 7.
    pub(crate) pre_abi_windowed_chunk_slice_params: BTreeMap<JsName, u64>,
    /// Untouched baseline functions in this partition whose lowering depended on a post-ABI
    /// windowed chunk-slice mask that differs from `pre_abi_windowed_chunk_slice_params`.
    pub(crate) windowed_fallback_touched:
        BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
}

/// Final surviving partition-local flat-ABI facts for one miss partition (after any fallback).
#[derive(Clone, Debug, Default)]
pub(crate) struct PartitionAbiSummary {
    pub(crate) spills_used: u32,
    pub(crate) uses_sentinel_err: bool,
    pub(crate) abi_clones: Vec<JsName>,
}

/// Inputs passed to [`ThinLtoLowerer::lower_miss_batch`] for all cache-miss offered items.
pub(crate) struct ThinLtoLowerBatchInput<'a> {
    pub(crate) dcx: &'a Sink,
    pub(crate) table: &'a mut BTreeMap<JsName, LinkItem>,
    pub(crate) defined: &'a mut BTreeSet<JsName>,
    pub(crate) live: &'a mut BTreeSet<JsName>,
    pub(crate) miss_offered: &'a [JsName],
    /// Disjoint miss partition groups with their partition-local `AbiPlan`, private ABI clones,
    /// and fail-closed PreAbi backups.
    pub(crate) miss_groups: Vec<ThinLtoMissGroup>,
    pub(crate) funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    pub(crate) env: ThinLtoLowerEnv<'a>,
    pub(crate) repr: &'a ReprOutcome,
    pub(crate) soa: &'a SoaPlan,
    pub(crate) fat_region: &'a InstalledFatRegion,
    pub(crate) fat_str_opt: &'a FatStrOptCtx,
    pub(crate) windowed_chunk_slice_params: &'a BTreeMap<JsName, u64>,
    /// Pre-ABI whole-program windowed chunk-slice bitmasks restored on ABI fallback in bounded B1 mode.
    pub(crate) pre_abi_windowed_chunk_slice_params: &'a BTreeMap<JsName, u64>,
    /// Functions whose lowering depends on a post-ABI whole-program windowed chunk-slice mask that
    /// differs from `pre_abi_windowed_chunk_slice_params`, re-lowered on ABI rollback.
    pub(crate) windowed_fallback_funcs:
        BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    pub(crate) plain_box_only: bool,
    pub(crate) spill_prefix: &'a str,
    pub(crate) sentinel_err: &'a JsName,
    /// Partition-hoisted `$ht_h*`/`$hc_h*`/`$fn_h*`/`$hu_h*` names newly spliced from cache-hit
    /// partitions so miss partitions exclude them from `reserved_names` and deduplicate
    /// identically across cold and warm builds.
    pub(crate) hit_hoist_synth_names: &'a BTreeSet<JsName>,
    pub(crate) has_int_to_ptr: bool,
    pub(crate) bigint_names: Option<&'a BigIntNames>,
    pub(crate) all_bigints: &'a mut BTreeSet<String>,
    /// Whether bounded whole-program B1 mode is active (all partitions decoded), enabling
    /// whole-program `hoist_consts::run` (slice pooling, internal tag encoding, const compaction).
    pub(crate) whole_program_b1_active: bool,
    /// Whether clean miss partitions will be persisted to the disk cache after Phase C commit.
    /// When `false`, skips cloning `CachedItem` payloads and scanning `needs_box_sym_non_enum`.
    pub(crate) cache_enabled: bool,
}

/// Output of [`ThinLtoLowerer::lower_miss_batch`] installed into `table` and persisted per clean
/// partition.
pub(crate) struct ThinLtoLowerBatchOutput {
    pub(crate) cached_items: BTreeMap<JsName, CachedItem>,
    pub(crate) outcomes: BTreeMap<JsName, ThinLtoItemOutcome>,
    pub(crate) declined_items: BTreeSet<JsName>,
    pub(crate) synthesized_names: BTreeSet<JsName>,
    pub(crate) hoisted_consts_by_item: BTreeMap<JsName, Vec<JsName>>,
    pub(crate) item_witnesses: BTreeMap<JsName, (u32, u32)>,
    pub(crate) part_abi_summary: BTreeMap<usize, PartitionAbiSummary>,
    pub(crate) abi_json: Option<String>,
    pub(crate) added_items: bool,
    pub(crate) any_needs_box_sym_non_enum: bool,
}

/// Inputs passed to [`ThinLtoLowerer::build_indexes`] so the driver can build scoped or
/// parallel `ItemIndex` / `DropGlueIndex` / `VtableIndex` tables without scanning untouched
/// cache-hit items.
pub(crate) struct ThinLtoIndexInput<'a> {
    pub(crate) table: &'a BTreeMap<JsName, LinkItem>,
    pub(crate) work_names: &'a [JsName],
    pub(crate) cha_vtable_names: &'a BTreeSet<JsName>,
    pub(crate) summary_vtables: &'a BTreeMap<(TypeId, Option<DefinitionId>), JsName>,
    pub(crate) summary_drop_glues: &'a BTreeMap<TypeId, JsName>,
    pub(crate) any_missing_summary: bool,
}

/// Callback boundary implemented by `link/compile/driver.rs` so Stage 2 reuses the driver's exact
/// index builders, `build_funcs`, `prepare_opt_func`, `lower_one_item`, and `prepare_apply`
/// without duplicating driver lowering logic.
pub(crate) trait ThinLtoLowerer: Sync {
    fn probe_stage1_fat_str(
        &self,
        input: ThinLtoStrProvProbeInput<'_>,
    ) -> Option<Vec<BTreeSet<JsName>>>;

    fn analyze_stage1_fat_str(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        live: &BTreeSet<JsName>,
        offered_names: &[JsName],
        fold_unused_panic_hook: bool,
        opts: &Opts,
        prebuilt_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ) -> ThinLtoStrProvAnalysis;

    fn build_indexes(
        &self,
        input: ThinLtoIndexInput<'_>,
    ) -> (ItemIndex, DropGlueIndex, VtableIndex);

    fn build_funcs(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        names: &[JsName],
        env: &ThinLtoLowerEnv<'_>,
    ) -> BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>;

    fn screen_partition_abi(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        env: &ThinLtoLowerEnv<'_>,
        candidate: &AbiPlan,
    ) -> AbiPlan;

    fn lower_miss_batch(&self, input: ThinLtoLowerBatchInput<'_>) -> ThinLtoLowerBatchOutput;
}

struct MissDecodeSet {
    miss_offered: Vec<JsName>,
    import_names: BTreeSet<JsName>,
    cha_vtable_names: BTreeSet<JsName>,
    cha_target_methods: BTreeSet<JsName>,
}

struct PartitionWork {
    slice: ThinLtoPartitionSlice,
    offered_items: Vec<JsName>,
}

struct PreparedCachedItem {
    name: JsName,
    js: String,
    refs: BTreeSet<JsName>,
    map: ItemMap,
    dts: Option<crate::dts::Dts>,
    zombies: Vec<Zombie>,
    refs_changed: bool,
    needs_box_sym_non_enum: bool,
}

struct PreparedCachedSynth {
    name: JsName,
    kind: ItemKind,
    js: String,
    refs: BTreeSet<JsName>,
    map: ItemMap,
    debug_path: String,
}

struct PreparedCachedPartition {
    items: Vec<Option<PreparedCachedItem>>,
    hoisted_consts: Vec<PreparedCachedSynth>,
    bigints: BTreeSet<String>,
    witnesses_recorded: u32,
    spills_used: u32,
    uses_sentinel_err: bool,
}

fn str_range_from(prefix: &str) -> (Bound<&str>, Bound<&str>) {
    (Bound::Included(prefix), Bound::Unbounded)
}

fn is_partition_hoist_name(name: &str) -> bool {
    name.starts_with("$ht_h")
        || name.starts_with("$hc_h")
        || name.starts_with("$fn_h")
        || name.starts_with("$hu_h")
}

struct HitSpliceState {
    outcomes: BTreeMap<JsName, ThinLtoItemOutcome>,
    all_bigints: BTreeSet<String>,
    hit_synth_names: BTreeSet<JsName>,
    hit_hoist_synth_names: BTreeSet<JsName>,
    hit_extra_refs: Vec<JsName>,
    miss_indices: Vec<usize>,
    witnesses_recorded: u64,
    max_spills: u32,
    any_sentinel_err: bool,
    added_items: bool,
    any_needs_box_sym_non_enum: bool,
}

type PreAbiFuncMap = BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>;
type AbiRewrittenFuncMap = BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>;
type ArrayParamMaps = (BTreeMap<JsName, u64>, BTreeMap<JsName, u64>);

struct PartitionPreAbi {
    part_idx: usize,
    funcs: PreAbiFuncMap,
}

struct PartitionPhaseOOutput {
    part_idx: usize,
    funcs: PreAbiFuncMap,
    interns: BTreeMap<JsName, Arc<Interns>>,
    origins: BTreeMap<JsName, OriginTable>,
    summaries: BTreeMap<JsName, ItemSummary>,
    inline_stats: InlineStats,
    devirt_stats: DevirtStats,
    dce_items: BTreeSet<JsName>,
    fmt_touched: BTreeSet<JsName>,
    witnesses_recorded: u32,
    witnesses_failed: u32,
}

/// Stage 1 -> Stage 2 -> Stage 3 ThinLTO entry point using CGU-aligned partition provenance.
pub(crate) fn run_thin_lto_with_cgu(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    cgu_map: &partition::CguPartitionMap,
    runner: &dyn ThinLtoLowerer,
) -> ThinLtoRunResult {
    let _total_scope = crate::profile::scope("thin_lto.total");

    // Step 1: Stage 1 summary + cached PartitionReprFacts + precise `fat_str` solve.
    let cache = active_cache_dir_for_thin_lto(opts).map(PartitionCache::new);
    let bigint_names = crate::profile::time("thin_lto.bigint_alloc", || {
        if !opts.ecma_target.supports_bigint_literals() {
            BigIntNames::allocate(table, &[])
        } else {
            None
        }
    });
    let bigint_prefix = bigint_names.as_ref().map(BigIntNames::ok);
    let global_plan =
        partition::GlobalPlan::ThinLto(Box::new(super::stage1::solve_stage1_with_cgu(
            dcx,
            table,
            reachable,
            opts,
            bigint_prefix.as_deref(),
            cgu_map,
            cache.as_ref(),
            runner,
        )));
    let partition::GlobalPlan::ThinLto(mut plan) = global_plan else {
        unreachable!("invariant: ThinLTO Stage 1 always constructs GlobalPlan::ThinLto");
    };

    let mut partitions = crate::profile::time("thin_lto.prep_partitions", || {
        prepare_partitions(std::mem::take(&mut plan.slices), table, opts)
    });

    let (initial_live, mut extra_live) = crate::profile::time("thin_lto.defined_live", || {
        let initial: HashSet<&str> = reachable.iter().map(JsName::as_str).collect();
        (initial, HashSet::<JsName>::new())
    });

    // Step 2: Parallel disk cache probe + hit splicing.
    let mut part_lookups = match &cache {
        Some(cache) => lookup_cached_partitions(cache, &partitions),
        None => (0..partitions.len()).map(|_| None).collect(),
    };
    // Bounded whole-program B1 passes (`native_types`, `FatStrRegion`, `SoaPlan`) require either
    // 100% cache hits or 100% decoded misses; enforce all-or-nothing splicing even after partial
    // cache writes.
    if plan.whole_program_b1_active {
        let any_offered_miss = partitions
            .iter()
            .zip(part_lookups.iter())
            .any(|(work, hit)| !work.offered_items.is_empty() && hit.is_none());
        if any_offered_miss {
            for slot in &mut part_lookups {
                *slot = None;
            }
        }
    }
    let mut spliced = crate::profile::time("thin_lto.hit_splice", || {
        splice_hit_partitions(
            table,
            &initial_live,
            &mut extra_live,
            &partitions,
            part_lookups,
        )
    });
    if plan.any_missing_summary {
        spliced.any_needs_box_sym_non_enum = true;
    }
    let mut extra_reachable: Vec<JsName> = Vec::new();
    let extra_miss_offered = crate::profile::time("thin_lto.hit_extra", || {
        collect_extra_hit_misses(
            table,
            &initial_live,
            &mut extra_live,
            &mut extra_reachable,
            &spliced.outcomes,
            std::mem::take(&mut spliced.hit_extra_refs),
            opts,
        )
    });

    let mut stats = ThinLtoAccumulatedStats {
        witnesses_recorded: spliced.witnesses_recorded,
        ..ThinLtoAccumulatedStats::default()
    };

    if crate::env::knob_enabled(crate::env::EnvKnob::ThinLtoDebug) {
        let mut misses: Vec<(usize, &str, u32, usize)> = spliced
            .miss_indices
            .iter()
            .map(|&i| {
                let p = &partitions[i];
                (
                    p.offered_items.len(),
                    p.slice.partition.crate_name.as_str(),
                    p.slice.partition.bucket,
                    p.slice.inline_imports.len(),
                )
            })
            .collect();
        misses.sort_by_key(|a| std::cmp::Reverse(a.0));
        let miss_items: usize = misses.iter().map(|m| m.0).sum();
        eprintln!(
            "[thin-lto] parts={} misses={} miss_offered={} extra_miss={}",
            partitions.len(),
            misses.len(),
            miss_items,
            extra_miss_offered.len()
        );
        for (cnt, krate, bucket, imps) in misses.into_iter().take(20) {
            eprintln!("  miss: crate={krate} bucket={bucket:#010x} offered={cnt} imports={imps}");
        }
    }

    let had_misses = !spliced.miss_indices.is_empty() || !extra_miss_offered.is_empty();
    let miss_reachable = had_misses.then(|| {
        run_thin_lto_misses(
            ThinLtoMissCtx {
                dcx,
                table,
                reachable,
                extra_reachable: &extra_reachable,
                extra_live: &extra_live,
                partitions: &partitions,
                plan: &mut plan,
                opts,
                runner,
                cache: cache.as_ref(),
                bigint_names: bigint_names.as_ref(),
            },
            extra_miss_offered,
            &mut spliced,
            &mut stats,
        )
    });

    // Step 4: Stage 3 splice (global ES2018 BigInts on 100%-hit runs, `i64_pair`, and
    // minimal `core` / `Location::caller` decode for export facades).
    crate::profile::time("thin_lto.splice", || {
        let combined_reachable: Cow<'_, [JsName]> = match &miss_reachable {
            Some(list) => Cow::Borrowed(list.as_slice()),
            None if extra_reachable.is_empty() => Cow::Borrowed(reachable),
            None => {
                let mut combined = Vec::with_capacity(reachable.len() + extra_reachable.len());
                combined.extend(reachable.iter().cloned());
                combined.extend(extra_reachable.iter().cloned());
                Cow::Owned(combined)
            }
        };
        splice_stage3(
            dcx,
            table,
            &combined_reachable,
            opts,
            had_misses,
            &plan.enum_repr,
            &plan.spill_prefix,
            &plan.sentinel_err,
            spliced.max_spills,
            spliced.any_sentinel_err,
            bigint_names.as_ref(),
            &spliced.all_bigints,
            &mut spliced.added_items,
        );
    });

    crate::profile::time("thin_lto.finish", || {
        if partitions.len() > 32 && crate::par::num_threads() > 1 {
            crate::par::for_each_mut(&mut partitions, |work| {
                work.offered_items.clear();
                work.slice.items.clear();
                work.slice.inline_imports.clear();
                work.slice.imported_sole_callers.clear();
                work.slice.external_deps.clear();
                work.slice.relevant_cha.clear();
                work.slice.local_only_callees.clear();
            });
        }
        drop(partitions);
        drop(initial_live);
        drop(extra_live);
        drop(extra_reachable);
        drop(miss_reachable);
        let byte_views = plan.byte_views;
        let heap = std::mem::take(&mut plan.heap);
        let host_str_mode = std::mem::take(&mut plan.host_str_mode);
        drop(plan);
        ThinLtoRunResult {
            outcomes: spliced.outcomes,
            inline_stats: stats.inline_stats,
            devirt_stats: stats.devirt_stats,
            dce_items: stats.dce_items,
            range_asserts: stats.range_asserts,
            range_comparisons: stats.range_comparisons,
            witnesses_recorded: stats.witnesses_recorded,
            witnesses_failed: stats.witnesses_failed,
            abi_json: stats.abi_json,
            added_items: spliced.added_items,
            byte_views,
            heap,
            needs_box_sym_non_enum: spliced.any_needs_box_sym_non_enum,
            host_str_mode,
            react_report: stats.react_report,
        }
    })
}

#[derive(Default)]
struct ThinLtoAccumulatedStats {
    inline_stats: InlineStats,
    devirt_stats: DevirtStats,
    dce_items: BTreeSet<JsName>,
    range_asserts: u64,
    range_comparisons: u64,
    witnesses_recorded: u64,
    witnesses_failed: u64,
    abi_json: Option<String>,
    react_report: Option<mires_jsast::artifact::ReactArtifactReport>,
}

struct ThinLtoMissCtx<'a> {
    dcx: &'a Sink,
    table: &'a mut BTreeMap<JsName, LinkItem>,
    reachable: &'a [JsName],
    extra_reachable: &'a [JsName],
    extra_live: &'a HashSet<JsName>,
    partitions: &'a [PartitionWork],
    plan: &'a mut ThinLtoPlan,
    opts: &'a Opts,
    runner: &'a dyn ThinLtoLowerer,
    cache: Option<&'a PartitionCache>,
    bigint_names: Option<&'a BigIntNames>,
}

struct EffectiveHeapState {
    byte_views: ByteViewPlan,
    heap: HeapPlan,
    plain_box_only: bool,
    has_int_to_ptr: bool,
    locked_native_modes: (bool, bool),
}

impl EffectiveHeapState {
    fn from_plan(plan: &ThinLtoPlan) -> Self {
        let locked_native_modes = (
            plan.heap.native_string_enabled,
            plan.heap.native_vec_enabled,
        );
        Self {
            byte_views: plan.byte_views,
            heap: plan.heap.clone(),
            plain_box_only: plan.plain_box_only,
            has_int_to_ptr: plan.has_int_to_ptr,
            locked_native_modes,
        }
    }

    fn modes_upgraded_by(&self, heap: &HeapPlan) -> bool {
        (heap.native_string_enabled && !self.locked_native_modes.0)
            || (heap.native_vec_enabled && !self.locked_native_modes.1)
    }

    fn refresh_from_partition_facts<F: std::borrow::Borrow<Func>>(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        plan: &ThinLtoPlan,
        repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
        opts: &Opts,
    ) {
        let Some(ref facts) = plan.part_heap_facts else {
            return;
        };
        let fact_refs: Vec<&heap_partition_facts::PartitionHeapFacts> = facts.iter().collect();
        let iso_override = if repr_bodies.is_empty() {
            plan.heap_iso_override
        } else {
            None
        };
        let solved =
            heap_partition_facts::solve_heap_and_byte_views_from_partition_facts_with_allocator(
                &fact_refs,
                plan.allocator_provider,
                opts,
                plan.str_prov.is_fat(),
                plan.str_prov.string_observed(),
                repr_bodies,
                iso_override,
            );
        self.byte_views = solved.byte_views;
        self.heap = solved.analysis.plan;
        if !repr_bodies.is_empty() {
            self.heap.native_string_enabled &= self.locked_native_modes.0;
            self.heap.native_vec_enabled &= self.locked_native_modes.1;
        }
        let raw_bv = self.byte_views.mode() == ByteViewMode::RawByteDerefs;
        self.heap.smi_u32_fields = if plan.enum_repr.smi_u32_fields.is_empty() {
            BTreeSet::new()
        } else {
            let filtered = crate::analysis::heap::filter_ptr_world_escaped_fields(
                table,
                self.heap.ptr_world(),
                raw_bv,
                &plan.enum_repr.smi_u32_fields,
            );
            crate::analysis::heap::filter_smi_u32_fields_post_ssa(table, funcs, &filtered)
        };
        self.heap.split_i64_fields = if plan.enum_repr.split_i64_fields.is_empty() {
            BTreeSet::new()
        } else {
            let filtered = crate::analysis::heap::filter_ptr_world_escaped_fields(
                table,
                self.heap.ptr_world(),
                raw_bv,
                &plan.enum_repr.split_i64_fields,
            );
            crate::analysis::heap::filter_split_i64_fields_post_ssa(table, funcs, &filtered)
        };
        self.plain_box_only = solved.analysis.plain_box_only;
        self.has_int_to_ptr = solved.analysis.has_int_to_ptr;
    }

    fn compute_from_funcs<F: std::borrow::Borrow<Func> + Sync>(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
        plan: &ThinLtoPlan,
        opts: &Opts,
    ) -> (ByteViewPlan, crate::analysis::heap::HeapAnalysis) {
        let byte_views = crate::analysis::byte_views::analyze_reachable(
            table,
            funcs,
            repr_bodies,
            &opts.roots,
            Some(&plan.pod_flat),
        );
        let analysis = crate::analysis::heap::analyze_reachable_with_str_prov_and_pod_flat_ex(
            table,
            funcs,
            repr_bodies,
            opts,
            byte_views,
            plan.str_prov.is_fat(),
            plan.str_prov.string_observed(),
            Some(&plan.pod_flat),
        );
        (byte_views, analysis)
    }

    fn install_from_funcs<F: std::borrow::Borrow<Func> + Sync>(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
        plan: &ThinLtoPlan,
        byte_views: ByteViewPlan,
        analysis: crate::analysis::heap::HeapAnalysis,
    ) {
        self.byte_views = byte_views;
        self.heap = analysis.plan;
        // Stage 1's pre-O `AddrFreeRefParams` is a sound whole-program greatest fixpoint over all
        // reachable JIR items (including `repr.bodies` callees excluded from `compute_from_funcs`)
        // and matches Section 9 of each partition's Stage 1 cache key. Copy ONLY the addr-free maps
        // so `self.heap`'s fresh `HeapPlanExt` (`ptr_world`, per-type `Vec`/`Rc` sets) stays intact.
        self.heap.copy_addr_free_maps_from(&plan.heap);
        if !repr_bodies.is_empty() {
            self.heap.native_string_enabled &= self.locked_native_modes.0;
            self.heap.native_vec_enabled &= self.locked_native_modes.1;
        }
        let raw_bv = self.byte_views.mode() == ByteViewMode::RawByteDerefs;
        self.heap.smi_u32_fields = if plan.enum_repr.smi_u32_fields.is_empty() {
            BTreeSet::new()
        } else {
            let filtered = crate::analysis::heap::filter_ptr_world_escaped_fields(
                table,
                self.heap.ptr_world(),
                raw_bv,
                &plan.enum_repr.smi_u32_fields,
            );
            crate::analysis::heap::filter_smi_u32_fields_post_ssa(table, funcs, &filtered)
        };
        self.heap.split_i64_fields = if plan.enum_repr.split_i64_fields.is_empty() {
            BTreeSet::new()
        } else {
            let filtered = crate::analysis::heap::filter_ptr_world_escaped_fields(
                table,
                self.heap.ptr_world(),
                raw_bv,
                &plan.enum_repr.split_i64_fields,
            );
            crate::analysis::heap::filter_split_i64_fields_post_ssa(table, funcs, &filtered)
        };
        self.plain_box_only = analysis.plain_box_only;
        self.has_int_to_ptr = analysis.has_int_to_ptr;
    }

    fn refresh_from_funcs<F: std::borrow::Borrow<Func> + Sync>(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
        plan: &ThinLtoPlan,
        opts: &Opts,
    ) {
        let (byte_views, analysis) =
            Self::compute_from_funcs(table, funcs, repr_bodies, plan, opts);
        self.install_from_funcs(table, funcs, repr_bodies, plan, byte_views, analysis);
    }

    fn fast_direct_bytes(&self) -> bool {
        self.heap.typed_heap_enabled
            && !self.heap.non_rc_raw_alloc_reachable()
            && self.byte_views.mode() != ByteViewMode::RawByteDerefs
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "orchestrates ThinLTO miss decode, Stage 1 prebuilt reuse, Phase O, bounded whole-program B1 passes, ABI flat, Phase C, and cache persistence"
)]
fn run_thin_lto_misses(
    ctx: ThinLtoMissCtx<'_>,
    mut extra_miss_offered: Vec<JsName>,
    spliced: &mut HitSpliceState,
    stats: &mut ThinLtoAccumulatedStats,
) -> Vec<JsName> {
    let ThinLtoMissCtx {
        dcx,
        table,
        reachable,
        extra_reachable,
        extra_live,
        partitions,
        plan,
        opts,
        runner,
        cache,
        bigint_names,
    } = ctx;

    let run_whole_program_b1 = plan.whole_program_b1_active && spliced.outcomes.is_empty();

    let mut reachable_mut: Vec<JsName> =
        Vec::with_capacity(reachable.len() + extra_reachable.len());
    reachable_mut.extend(reachable.iter().cloned());
    reachable_mut.extend(extra_reachable.iter().cloned());

    let (mut defined, mut live) = crate::profile::time("thin_lto.defined_live", || {
        materialize_defined_and_live(table, &reachable_mut, extra_live)
    });

    // Step 3a: Minimal decode set for miss partitions + their imports/deps/CHA targets.
    let MissDecodeSet {
        mut miss_offered,
        import_names,
        cha_vtable_names,
        cha_target_methods,
    } = crate::profile::time("thin_lto.decode_miss", || {
        decode_for_miss_partitions(
            dcx,
            table,
            &mut reachable_mut,
            &mut live,
            partitions,
            &spliced.miss_indices,
            &mut extra_miss_offered,
            plan,
            opts,
            run_whole_program_b1,
        )
    });

    // Build `VerifiedFunc<PreAbi>` for miss items + inline imports + CHA devirt targets.
    let mut build_names: BTreeSet<JsName> = miss_offered.iter().cloned().collect();
    build_names.extend(import_names.iter().cloned());
    build_names.extend(cha_target_methods.iter().cloned());
    if opts.is_optimized() && !plan.hook_install_reachable {
        for hook in &plan.unused_custom_panic_hook_names {
            if table.get(hook).is_some_and(|it| it.jir.body().is_some()) {
                build_names.insert(hook.clone());
            }
        }
    }
    let build_list: Vec<JsName> = build_names.into_iter().collect();

    // Specialize `TypeTable`s and `ConstTree`s for every miss item, inline import, CHA target,
    // CHA vtable, and miss external dep BEFORE `build_indexes`, `build_funcs`, and Phase O,
    // skipping items already specialized in Stage 1.
    specialize_miss_enum_repr(
        table,
        &plan.enum_repr,
        &mut plan.specialized_items,
        &build_list,
        &miss_offered,
        &import_names,
        &cha_vtable_names,
        &cha_target_methods,
        partitions,
        &spliced.miss_indices,
        run_whole_program_b1.then_some(reachable_mut.as_slice()),
    );

    let (mut item_index, drop_glue_index, vtable_index) =
        crate::profile::time("thin_lto.build_indexes", || {
            runner.build_indexes(ThinLtoIndexInput {
                table,
                work_names: &build_list,
                cha_vtable_names: &cha_vtable_names,
                summary_vtables: &plan.vtables_from_summary,
                summary_drop_glues: &plan.drop_glue_from_summary,
                any_missing_summary: plan.any_missing_summary,
            })
        });

    let empty_flat_i64_array = FlatI64ArrayPlan::default();
    let mut built_funcs = std::mem::take(&mut plan.prebuilt_funcs);
    let missing_build_list: Vec<JsName> = build_list
        .iter()
        .filter(|name| !built_funcs.contains_key(*name))
        .cloned()
        .collect();
    if !missing_build_list.is_empty() {
        let build_env = ThinLtoLowerEnv {
            opts,
            items: &item_index,
            drop_glue: &drop_glue_index,
            vtables: &vtable_index,
            byte_views: plan.byte_views,
            heap: &plan.heap,
            pod_flat: &plan.pod_flat,
            flat_i64_array: &empty_flat_i64_array,
            erased_cast_facts: plan.erased_cast_facts.as_ref(),
            enum_repr: &plan.enum_repr,
            fat_str: plan.fat_str,
            track_panic_unwind: plan.track_panic_unwind,
        };
        let newly_built = crate::profile::time("thin_lto.build_funcs", || {
            runner.build_funcs(table, &missing_build_list, &build_env)
        });
        built_funcs.extend(newly_built);
        if run_whole_program_b1 {
            let any_new_tid = missing_build_list.iter().any(|name| {
                let thin_tid = table
                    .get(name)
                    .and_then(|it| it.jir.summary())
                    .and_then(|s| s.thin())
                    .is_some_and(|t| {
                        t.flags
                            .contains(crate::jir::summary::ThinFlags::HAS_TYPE_ID)
                    });
                thin_tid
                    || built_funcs
                        .get(name)
                        .and_then(|r| r.as_ref().ok())
                        .zip(table.get(name).and_then(|it| it.jir.interns()))
                        .is_some_and(|(func, interns)| partition::func_uses_type_id(func, interns))
            });
            if any_new_tid {
                crate::opt::type_id_fold::fold_const_type_id_branches(
                    table,
                    &live,
                    &mut built_funcs,
                );
            }
        }
    }

    if opts.is_optimized()
        && !plan.hook_install_reachable
        && !plan.unused_custom_panic_hook_names.is_empty()
    {
        let folded_hooks = crate::link::compile::fold_unused_custom_panic_hook_in_funcs_for(
            table,
            &plan.unused_custom_panic_hook_names,
            &mut built_funcs,
        );
        for name in folded_hooks {
            if let Some(item) = table.get_mut(&name) {
                item.refs.clear();
            }
        }
    }

    let mut eff_heap = EffectiveHeapState::from_plan(plan);
    let init_raw_bv = eff_heap.byte_views.mode() == ByteViewMode::RawByteDerefs;
    if !plan.enum_repr.smi_u32_fields.is_empty() && !built_funcs.is_empty() {
        let filtered = crate::analysis::heap::filter_ptr_world_escaped_fields(
            table,
            eff_heap.heap.ptr_world(),
            init_raw_bv,
            &plan.enum_repr.smi_u32_fields,
        );
        eff_heap.heap.smi_u32_fields =
            crate::analysis::heap::filter_smi_u32_fields_post_ssa(table, &built_funcs, &filtered);
    }
    if !plan.enum_repr.split_i64_fields.is_empty() && !built_funcs.is_empty() {
        let filtered = crate::analysis::heap::filter_ptr_world_escaped_fields(
            table,
            eff_heap.heap.ptr_world(),
            init_raw_bv,
            &plan.enum_repr.split_i64_fields,
        );
        eff_heap.heap.split_i64_fields =
            crate::analysis::heap::filter_split_i64_fields_post_ssa(table, &built_funcs, &filtered);
    }

    // Whole-program B1 #1: `plan::native_types` (`Box`/`BTreeMap`/`HashMap`) before Phase O so
    // committed `repr.bodies` are excluded from Phase O inlining and refresh `HeapPlan` before
    // `prune_drops`.
    let mut repr = if run_whole_program_b1 && plan.may_run_native_types {
        let repr_live = crate::analysis::heap::filter_live_for_repr(
            table,
            &built_funcs,
            &live,
            opts,
            &eff_heap.heap,
        );
        let repr_cx = crate::plan::native_types::ReprCx {
            opts,
            drop_glue: &drop_glue_index,
            heap: &eff_heap.heap,
        };
        let outcome = crate::profile::time("thin_lto.b1_native_types", || {
            crate::plan::native_types::plan_and_commit(table, &built_funcs, &repr_live, &repr_cx)
        });
        for (name, ssa_func) in &outcome.ssa_bodies {
            built_funcs.insert(name.clone(), Ok(ssa_func.clone()));
        }
        if !outcome.authenticated_random_state_ctors.is_empty() {
            crate::profile::time("thin_lto.b1_random_state_dce", || {
                crate::plan::native_types::eliminate_dead_random_state_calls(
                    table,
                    &mut built_funcs,
                    &outcome.authenticated_random_state_ctors,
                    &outcome.discarding_hasher_callees,
                )
            });
        }
        if !outcome.bodies.is_empty() || !outcome.ssa_bodies.is_empty() {
            if outcome.ssa_bodies.is_empty() {
                eff_heap.refresh_from_partition_facts(
                    table,
                    &built_funcs,
                    plan,
                    &outcome.bodies,
                    opts,
                );
            } else {
                let mut excluded_for_facts = outcome.bodies.clone();
                for name in outcome.ssa_bodies.keys() {
                    excluded_for_facts.entry(name.clone()).or_insert_with(|| {
                        crate::plan::native_types::NativeBody {
                            parameters: Vec::new(),
                            statements: Vec::new(),
                        }
                    });
                }
                eff_heap.refresh_from_partition_facts(
                    table,
                    &built_funcs,
                    plan,
                    &excluded_for_facts,
                    opts,
                );
            }
        }
        outcome
    } else {
        ReprOutcome::default()
    };

    let has_custom_allocator = table.values().any(|item| {
        matches!(
            item.allocator_provider,
            AllocatorProvider::Custom | AllocatorProvider::Conflict
        )
    });

    // Step 3b: Partition-independent Phase O across miss partitions.
    let repr_body_names: BTreeSet<JsName> = repr.bodies.keys().cloned().collect();
    let run_partition_fmt_kernel = opts.is_optimized()
        && eff_heap.heap.native_string_enabled
        && !plan.fat_str
        && !(run_whole_program_b1 && plan.may_run_fat_region);
    let phase_o_results = {
        let phase_o_env = ThinLtoLowerEnv {
            opts,
            items: &item_index,
            drop_glue: &drop_glue_index,
            vtables: &vtable_index,
            byte_views: eff_heap.byte_views,
            heap: &eff_heap.heap,
            pod_flat: &plan.pod_flat,
            flat_i64_array: &empty_flat_i64_array,
            erased_cast_facts: plan.erased_cast_facts.as_ref(),
            enum_repr: &plan.enum_repr,
            fat_str: plan.fat_str,
            track_panic_unwind: plan.track_panic_unwind,
        };
        crate::profile::time("thin_lto.phase_o", || {
            run_miss_partitions_phase_o(
                table,
                &built_funcs,
                partitions,
                &spliced.miss_indices,
                plan,
                &phase_o_env,
                has_custom_allocator,
                &repr_body_names,
                run_partition_fmt_kernel,
            )
        })
    };

    // Apply each miss partition's Phase O metadata updates strictly to its own disjoint items
    // before post-O B1 passes and parallel partition-local ABI planning.
    let mut part_pre_abi: Vec<PartitionPreAbi> = Vec::with_capacity(phase_o_results.len());
    let mut owned_in_miss_parts: BTreeSet<JsName> = BTreeSet::new();
    let mut part_o_witnesses: BTreeMap<usize, (u32, u32)> = BTreeMap::new();
    let mut all_fmt_touched: BTreeSet<JsName> = BTreeSet::new();
    for res in phase_o_results {
        part_o_witnesses.insert(res.part_idx, (res.witnesses_recorded, res.witnesses_failed));
        stats.witnesses_recorded += u64::from(res.witnesses_recorded);
        stats.witnesses_failed += u64::from(res.witnesses_failed);
        stats.inline_stats.merge(res.inline_stats);
        stats.devirt_stats.applied += res.devirt_stats.applied;
        stats.devirt_stats.items.extend(res.devirt_stats.items);
        stats.dce_items.extend(res.dce_items);
        all_fmt_touched.extend(res.fmt_touched);

        for (name, arc) in res.interns {
            if let Some(item) = table.get_mut(&name) {
                item.jir.use_shared_interns(arc);
            }
        }
        for (name, origins) in res.origins {
            if let Some(item) = table.get_mut(&name) {
                let _ = item.jir.replace_origins(origins);
            }
        }
        for (name, summary) in res.summaries {
            if let Some(item) = table.get_mut(&name) {
                let _ = item.jir.replace_summary(summary);
            }
        }
        owned_in_miss_parts.extend(res.funcs.keys().cloned());
        part_pre_abi.push(PartitionPreAbi {
            part_idx: res.part_idx,
            funcs: res.funcs,
        });
    }
    if run_whole_program_b1 && !all_fmt_touched.is_empty() {
        repr.touched.extend(all_fmt_touched.iter().cloned());
    }

    // Collect any uncached extra miss items (not owned by a regular miss partition).
    let mut extra_pre_abi: PreAbiFuncMap = BTreeMap::new();
    for name in &extra_miss_offered {
        if !owned_in_miss_parts.contains(name) {
            if let Some(built) = built_funcs.get(name) {
                extra_pre_abi.insert(name.clone(), built.clone());
            }
        }
    }
    drop(built_funcs);

    // Whole-program B1 post-Phase-O refresh: recompute exact `str_prov` string observation,
    // `ByteViewPlan`, `HeapPlan` (clamped to pre-`native_types` locked modes), and post-SSA
    // `smi_u32_fields` over post-O functions, then run whole-program coinductive `prune_drops`
    // (and `prune_invoke` when drops were pruned) BEFORE `FatStrRegion` / `abi_flat` / Phase C.
    let post_o_witnesses_failed = if run_whole_program_b1 {
        run_whole_program_post_o_refresh(
            table,
            &live,
            &item_index,
            &drop_glue_index,
            &mut part_pre_abi,
            &mut extra_pre_abi,
            &mut repr,
            &mut eff_heap,
            plan,
            opts,
            stats,
        )
    } else {
        0
    };

    // Whole-program B1 #1b: Lossless UTF-16 JS-string container representation (`Utf16StrPlan`).
    if run_whole_program_b1 && !plan.fat_str {
        crate::profile::time("thin_lto.b1_utf16_str_plan", || {
            let all_refs = collect_all_pre_abi_refs(&part_pre_abi, &extra_pre_abi);
            let utf16_plan = crate::analysis::utf16_str::compute_utf16_str_plan(
                table,
                &all_refs,
                &repr,
                &live,
                &eff_heap.heap,
                plan.fat_str,
                opts,
            );
            if utf16_plan.enabled {
                eff_heap.heap.utf16_str_enabled = true;
                if PassConfig::from_opts(opts).native_representations() {
                    let repr_live = crate::analysis::heap::filter_live_for_repr(
                        table,
                        &all_refs,
                        &live,
                        opts,
                        &eff_heap.heap,
                    );
                    let repr_cx = crate::plan::native_types::ReprCx {
                        opts,
                        drop_glue: &drop_glue_index,
                        heap: &eff_heap.heap,
                    };
                    let new_repr = crate::plan::native_types::plan_and_commit_post_o(
                        table, &all_refs, &repr_live, &repr_cx, &repr,
                    );
                    if !repr.is_compatible_post_o_upgrade(&new_repr) {
                        eff_heap.heap.utf16_str_enabled = false;
                    } else {
                        let new_ssa: Vec<(JsName, VerifiedFunc<PreAbi>)> = new_repr
                            .ssa_bodies
                            .iter()
                            .filter(|(name, _)| !repr.ssa_bodies.contains_key(*name))
                            .map(|(name, f)| (name.clone(), f.clone()))
                            .collect();
                        let mut merged_touched = std::mem::take(&mut repr.touched);
                        merged_touched.extend(new_repr.touched.iter().cloned());
                        repr = new_repr;
                        repr.touched = merged_touched;
                        drop(all_refs);
                        for (name, ssa_func) in new_ssa {
                            let mut inserted = false;
                            for entry in part_pre_abi.iter_mut() {
                                if entry.funcs.contains_key(&name) {
                                    entry.funcs.insert(name.clone(), Ok(ssa_func.clone()));
                                    inserted = true;
                                }
                            }
                            if !inserted && extra_pre_abi.contains_key(&name) {
                                extra_pre_abi.insert(name, Ok(ssa_func));
                            }
                        }
                    }
                }
                if eff_heap.heap.utf16_str_enabled {
                    let all_refs_stub = collect_all_pre_abi_refs(&part_pre_abi, &extra_pre_abi);
                    crate::analysis::utf16_str::install_utf16_str_stub_bodies(
                        &utf16_plan,
                        &all_refs_stub,
                        &live,
                        &mut repr,
                    );
                }
            }
        });
    }

    // Whole-program B1 #2: `FatStrRegion` + post-O `fmt_kernel` + fast-str/nstr bridge bodies,
    // or `HostUtf16` string region when `fat_str` is off.
    let (fat_region, fat_str_opt) = if run_whole_program_b1 && plan.may_run_fat_region {
        run_whole_program_fat_region(
            table,
            &mut defined,
            &mut live,
            &mut miss_offered,
            &mut extra_miss_offered,
            &mut item_index,
            &vtable_index,
            &mut part_pre_abi,
            &mut extra_pre_abi,
            &mut repr,
            &mut eff_heap,
            plan,
            opts,
            spliced,
            stats,
        )
    } else if run_whole_program_b1 && !plan.fat_str && plan.may_run_host_str_region {
        (
            run_whole_program_host_str_region(
                table,
                &mut defined,
                &mut live,
                &mut miss_offered,
                &mut extra_miss_offered,
                &mut item_index,
                &drop_glue_index,
                &vtable_index,
                &part_pre_abi,
                &extra_pre_abi,
                &mut repr,
                &mut eff_heap,
                plan,
                opts,
                spliced,
            ),
            FatStrOptCtx::default(),
        )
    } else {
        (InstalledFatRegion::default(), FatStrOptCtx::default())
    };

    // Whole-program recursive `Box<T>` drop-glue loopification (covering cross-partition cycles
    // and `NativeBox` `repr.bodies` replacements) and self-tail-call elimination.
    if run_whole_program_b1 {
        crate::profile::time("thin_lto.b1_tail_call", || {
            run_whole_program_tail_call_opt(
                table,
                &mut part_pre_abi,
                &mut extra_pre_abi,
                &mut repr,
                has_custom_allocator,
            );
        });
    } else if !extra_pre_abi.is_empty() {
        let _ = crate::opt::tail_call::run_self_tail_calls(table, &mut extra_pre_abi, None, None);
    }

    // Step 3b-1b: Identity-free array parameters, windowed chunk-slice parameters, and post-SSA
    // SMI `u32` field filtering.
    let mut global_windowed: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut part_array_params: Vec<ArrayParamMaps> = Vec::new();
    if opts.is_optimized() && !eff_heap.byte_views.raw_byte_derefs() {
        if run_whole_program_b1 {
            let all_refs = collect_all_pre_abi_refs(&part_pre_abi, &extra_pre_abi);
            let scope: BTreeSet<JsName> = all_refs
                .keys()
                .filter(|name| !repr.bodies.contains_key(*name))
                .cloned()
                .collect();
            let (id_free, windowed) =
                crate::analysis::heap::array_identity::compute_partition_array_params(
                    table,
                    &all_refs,
                    &scope,
                    Some(&plan.pod_flat),
                );
            eff_heap.heap.identity_free_array_params = id_free;
            global_windowed = windowed;
            let raw_bv = eff_heap.byte_views.mode() == ByteViewMode::RawByteDerefs;
            if fat_region.has_added_items() && !plan.enum_repr.smi_u32_fields.is_empty() {
                let filtered = crate::analysis::heap::filter_ptr_world_escaped_fields(
                    table,
                    eff_heap.heap.ptr_world(),
                    raw_bv,
                    &plan.enum_repr.smi_u32_fields,
                );
                eff_heap.heap.smi_u32_fields =
                    crate::analysis::heap::filter_smi_u32_fields_post_ssa(
                        table, &all_refs, &filtered,
                    );
            }
            if fat_region.has_added_items() && !plan.enum_repr.split_i64_fields.is_empty() {
                let filtered = crate::analysis::heap::filter_ptr_world_escaped_fields(
                    table,
                    eff_heap.heap.ptr_world(),
                    raw_bv,
                    &plan.enum_repr.split_i64_fields,
                );
                eff_heap.heap.split_i64_fields =
                    crate::analysis::heap::filter_split_i64_fields_post_ssa(
                        table, &all_refs, &filtered,
                    );
            }
        } else if !part_pre_abi.is_empty() {
            let compute_one = |entry: &PartitionPreAbi| {
                let scope: BTreeSet<JsName> = entry.funcs.keys().cloned().collect();
                crate::analysis::heap::array_identity::compute_partition_array_params(
                    table,
                    &entry.funcs,
                    &scope,
                    Some(&plan.pod_flat),
                )
            };
            part_array_params = if part_pre_abi.len() > 1 && crate::par::num_threads() > 1 {
                crate::par::map(&part_pre_abi, compute_one)
            } else {
                part_pre_abi.iter().map(compute_one).collect()
            };
        }
    }
    if !run_whole_program_b1
        && (!plan.enum_repr.smi_u32_fields.is_empty()
            || !plan.enum_repr.split_i64_fields.is_empty())
        && (!part_pre_abi.is_empty() || !extra_pre_abi.is_empty())
    {
        let raw_bv = eff_heap.byte_views.mode() == ByteViewMode::RawByteDerefs;
        let all_refs = collect_all_pre_abi_refs(&part_pre_abi, &extra_pre_abi);
        if !plan.enum_repr.smi_u32_fields.is_empty() {
            let filtered = crate::analysis::heap::filter_ptr_world_escaped_fields(
                table,
                eff_heap.heap.ptr_world(),
                raw_bv,
                &plan.enum_repr.smi_u32_fields,
            );
            eff_heap.heap.smi_u32_fields =
                crate::analysis::heap::filter_smi_u32_fields_post_ssa(table, &all_refs, &filtered);
        }
        if !plan.enum_repr.split_i64_fields.is_empty() {
            let filtered = crate::analysis::heap::filter_ptr_world_escaped_fields(
                table,
                eff_heap.heap.ptr_world(),
                raw_bv,
                &plan.enum_repr.split_i64_fields,
            );
            eff_heap.heap.split_i64_fields =
                crate::analysis::heap::filter_split_i64_fields_post_ssa(
                    table, &all_refs, &filtered,
                );
        }
    }

    let passes = PassConfig::from_opts(opts);
    // Whole-program B1 #2b: `FlatI64ArrayPlan` over post-O functions before `abi_flat` so
    // committed flat `i64`/`u64` arrays stay opaque to flat-ABI splitting. Matches monolithic
    // `driver.rs`: `FlatI64ArrayPlan::analyze` performs its own per-type raw-pointer, cast,
    // `RawView`, `Slot`, and memory-intrinsic audit, so unrelated `byte_views.raw_byte_derefs()`
    // elsewhere in the program cannot alias a committed flat `i64`/`u64` array.
    let flat_i64_array = if run_whole_program_b1
        && passes.is_optimized()
        && passes.group_enabled(PassGroup::I64Pair)
    {
        crate::profile::time("thin_lto.b1_flat_i64_array", || {
            let all_refs = collect_all_pre_abi_refs(&part_pre_abi, &extra_pre_abi);
            let post_o_live =
                compute_post_o_ir_live_set(table, &all_refs, &repr.bodies, &live, opts);
            FlatI64ArrayPlan::analyze(table, &all_refs, &repr.bodies, &post_o_live, opts)
        })
    } else {
        FlatI64ArrayPlan::default()
    };

    // Step 3b-2: Parallel partition-local `AbiPlan` + `LocalAbiScreener` over immutable `table`.
    let run_abi_flat = passes.flat_abi() && !crate::link::is_chunked(opts, table);
    let part_abis: Vec<AbiPlan> = if run_abi_flat && !part_pre_abi.is_empty() {
        let base_abi_excluded = collect_base_abi_excluded(
            &part_pre_abi,
            &extra_pre_abi,
            &repr,
            &fat_region,
            &global_windowed,
        );
        let phase_b2_env = ThinLtoLowerEnv {
            opts,
            items: &item_index,
            drop_glue: &drop_glue_index,
            vtables: &vtable_index,
            byte_views: eff_heap.byte_views,
            heap: &eff_heap.heap,
            pod_flat: &plan.pod_flat,
            flat_i64_array: &flat_i64_array,
            erased_cast_facts: plan.erased_cast_facts.as_ref(),
            enum_repr: &plan.enum_repr,
            fat_str: plan.fat_str,
            track_panic_unwind: plan.track_panic_unwind,
        };
        crate::profile::time("thin_lto.abi_flat", || {
            plan_and_screen_miss_partitions(
                table,
                &live,
                partitions,
                &part_pre_abi,
                plan,
                &phase_b2_env,
                runner,
                has_custom_allocator,
                &base_abi_excluded,
                &repr.committed_native_types,
                &part_array_params,
                fat_region.host_str_mask(),
            )
        })
    } else {
        (0..part_pre_abi.len())
            .map(|_| AbiPlan::default())
            .collect()
    };

    let post_abi_win_cfg = PostAbiWindowedCfg {
        run_whole_program_b1,
        opts,
        raw_byte_derefs: eff_heap.byte_views.raw_byte_derefs(),
        pod_flat: &plan.pod_flat,
    };
    let (rewritten_funcs, miss_groups) = install_and_rewrite_partition_abis(
        table,
        &mut defined,
        &mut live,
        partitions,
        part_pre_abi,
        part_abis,
        part_array_params,
        extra_miss_offered,
        extra_pre_abi,
        post_abi_win_cfg,
    );

    // Post-ABI whole-program windowed chunk-slice parameters in bounded B1 mode (keeping pre-ABI
    // `pre_abi_global_windowed` and `windowed_fallback_funcs` for fail-closed ABI rollback).
    let pre_abi_global_windowed = global_windowed.clone();
    let mut windowed_fallback_funcs: AbiRewrittenFuncMap = BTreeMap::new();
    if run_whole_program_b1
        && opts.is_optimized()
        && !eff_heap.byte_views.raw_byte_derefs()
        && miss_groups.iter().any(|g| !g.abi_plan.is_empty())
    {
        let (post_abi_windowed, fallback) =
            crate::profile::time("thin_lto.b1_windowed_post_abi", || {
                compute_whole_program_post_abi_windowed(
                    table,
                    &rewritten_funcs,
                    &miss_groups,
                    &live,
                    &repr.bodies,
                    &plan.pod_flat,
                    &fat_region,
                    plan.fat_str,
                    &pre_abi_global_windowed,
                )
            });
        global_windowed = post_abi_windowed;
        windowed_fallback_funcs = fallback;
    }

    // Whole-program B1 post-ABI `ErasedCastFacts` refresh when Stage 1c failed closed or
    // disqualified an ADT candidate that post-O inlining / `repr.bodies` may have cleared.
    let refreshed_erased_cast = if run_whole_program_b1
        && opts.is_optimized()
        && (plan.erased_cast_facts.is_none() || plan.had_disqualified_erased_adt_candidate)
    {
        Some(crate::profile::time("thin_lto.b1_post_abi_ecast", || {
            compute_post_abi_erased_cast_facts(table, &rewritten_funcs, &repr.bodies, &live, opts)
        }))
    } else {
        None
    };
    let erased_cast_changed = refreshed_erased_cast
        .as_ref()
        .is_some_and(|fresh| fresh != &plan.erased_cast_facts);
    let effective_erased_cast_facts = match &refreshed_erased_cast {
        Some(fresh) => fresh.as_ref(),
        None => plan.erased_cast_facts.as_ref(),
    };

    // Whole-program B1 #3: `SoaPlan` over `AbiRewritten` functions.
    let soa_plan = if run_whole_program_b1
        && plan.may_run_soa
        && eff_heap.heap.native_vec_enabled
        && passes.soa_vec()
    {
        let planned = crate::profile::time("thin_lto.b1_soa_plan", || {
            crate::plan::soa_vec::plan_with_pod_flat(
                table,
                &rewritten_funcs,
                &repr.bodies,
                &live,
                opts,
                &eff_heap.heap,
                Some(&plan.pod_flat),
            )
        });
        for helper in planned.all_helper_names() {
            defined.insert(helper.clone());
            live.insert(helper);
        }
        planned
    } else {
        SoaPlan::default()
    };

    // Skip disk persistence whenever region-scoped `fat_str` mutates global vtables/adapters,
    // post-O `prune_invoke` saw a witness failure, or post-O `byte_views`/`HeapPlan`/`ErasedCastFacts`
    // diverged on link-facade-observable flags from Stage 1's warm-hit plan.
    let post_o_facade_changed = eff_heap.byte_views.mode() != plan.byte_views.mode()
        || eff_heap.heap.typed_heap_mode != plan.heap.typed_heap_mode
        || eff_heap.heap.world2_mode != plan.heap.world2_mode
        || eff_heap.heap.native_vec_enabled != plan.heap.native_vec_enabled
        || eff_heap.heap.utf16_str_enabled != plan.heap.utf16_str_enabled
        || eff_heap.heap.native_string_enabled != plan.heap.native_string_enabled
        || eff_heap.heap.string_capacity_observed != plan.heap.string_capacity_observed
        || eff_heap.heap.rc_retype_reachable != plan.heap.rc_retype_reachable
        || eff_heap.heap.fat_str != plan.heap.fat_str
        || eff_heap.heap.any_boxed != plan.heap.any_boxed
        || eff_heap.heap.all_adts_boxed != plan.heap.all_adts_boxed
        || eff_heap.heap.all_non_adt_boxed != plan.heap.all_non_adt_boxed
        || eff_heap.heap.boxed_defs != plan.heap.boxed_defs
        || eff_heap.heap.boxed_non_adt_keys != plan.heap.boxed_non_adt_keys
        || eff_heap.heap.packed_arr_vec_types != plan.heap.packed_arr_vec_types
        || eff_heap.heap.smi_u32_fields != plan.heap.smi_u32_fields
        || eff_heap.heap.split_i64_fields != plan.heap.split_i64_fields
        || eff_heap.heap.addr_free_ref_params.no_addr_no_ret
            != plan.heap.addr_free_ref_params.no_addr_no_ret
        || eff_heap.heap.addr_free_ref_params.no_addr_may_ret
            != plan.heap.addr_free_ref_params.no_addr_may_ret
        // `HeapPlanExt` (`ptr_world`, per-type `Vec`/`Rc` sets) is only populated during Stage 2
        // whole-program B1 analysis and is not read by link-time facades; under all-or-nothing
        // `whole_program_b1_active` caching (`program_b1_key`), it must not inhibit `.part` writes.
        || (!plan.whole_program_b1_active
            && eff_heap.heap.addr_free_ref_params.ext != plan.heap.addr_free_ref_params.ext)
        || eff_heap.plain_box_only != plan.plain_box_only
        || eff_heap.has_int_to_ptr != plan.has_int_to_ptr
        || erased_cast_changed;
    let skip_disk_persist =
        fat_region.is_enabled() || post_o_witnesses_failed > 0 || post_o_facade_changed;
    let cache_enabled = cache.is_some() && !skip_disk_persist;

    // Step 3c: Partition-independent Phase C (LPT-sorted across all cores) + Stage 6/7 commit.
    let miss_out = crate::profile::time("thin_lto.phase_c", || {
        runner.lower_miss_batch(ThinLtoLowerBatchInput {
            dcx,
            table,
            defined: &mut defined,
            live: &mut live,
            miss_offered: &miss_offered,
            miss_groups,
            funcs: rewritten_funcs,
            env: ThinLtoLowerEnv {
                opts,
                items: &item_index,
                drop_glue: &drop_glue_index,
                vtables: &vtable_index,
                byte_views: eff_heap.byte_views,
                heap: &eff_heap.heap,
                pod_flat: &plan.pod_flat,
                flat_i64_array: &flat_i64_array,
                erased_cast_facts: effective_erased_cast_facts,
                enum_repr: &plan.enum_repr,
                fat_str: plan.fat_str,
                track_panic_unwind: plan.track_panic_unwind,
            },
            repr: &repr,
            soa: &soa_plan,
            fat_region: &fat_region,
            fat_str_opt: &fat_str_opt,
            windowed_chunk_slice_params: &global_windowed,
            pre_abi_windowed_chunk_slice_params: &pre_abi_global_windowed,
            windowed_fallback_funcs,
            plain_box_only: eff_heap.plain_box_only,
            spill_prefix: &plan.spill_prefix,
            sentinel_err: &plan.sentinel_err,
            hit_hoist_synth_names: &spliced.hit_hoist_synth_names,
            has_int_to_ptr: eff_heap.has_int_to_ptr,
            bigint_names,
            all_bigints: &mut spliced.all_bigints,
            whole_program_b1_active: run_whole_program_b1,
            cache_enabled,
        })
    });

    for abi_summary in miss_out.part_abi_summary.values() {
        spliced.max_spills = spliced.max_spills.max(abi_summary.spills_used);
        spliced.any_sentinel_err |= abi_summary.uses_sentinel_err;
    }
    stats.abi_json = miss_out.abi_json.clone();

    for outcome in miss_out.outcomes.values() {
        if let ThinLtoItemOutcome::Applied {
            stats: item_stats, ..
        } = outcome
        {
            stats.range_asserts += u64::from(item_stats.asserts_removed);
            stats.range_comparisons += u64::from(item_stats.range_comparisons_folded);
        }
    }
    for &(rec, fail) in miss_out.item_witnesses.values() {
        stats.witnesses_recorded += u64::from(rec);
        stats.witnesses_failed += u64::from(fail);
    }

    // Step 3d: Persist clean miss partitions atomically to disk cache.
    if let Some(cache) = cache {
        if !skip_disk_persist {
            let mut all_known_synth = std::mem::take(&mut spliced.hit_synth_names);
            all_known_synth.extend(miss_out.synthesized_names.iter().cloned());
            persist_clean_miss_partitions(
                cache,
                table,
                partitions,
                &spliced.miss_indices,
                &miss_out,
                &part_o_witnesses,
                &all_known_synth,
            );
        }
    }

    if fat_region.is_fat_partition() {
        eff_heap.heap.fat_str = false;
    }
    plan.host_str_mode = fat_region.host_str_mode();
    plan.byte_views = eff_heap.byte_views;
    plan.heap = eff_heap.heap;

    spliced.added_items |= miss_out.added_items;
    spliced.any_needs_box_sym_non_enum |= miss_out.any_needs_box_sym_non_enum;
    spliced.outcomes.extend(miss_out.outcomes);
    reachable_mut
}

fn collect_all_pre_abi_refs<'a>(
    part_pre_abi: &'a [PartitionPreAbi],
    extra_pre_abi: &'a PreAbiFuncMap,
) -> BTreeMap<JsName, Result<&'a Func, Decline>> {
    let mut out = BTreeMap::new();
    for entry in part_pre_abi {
        for (name, res) in &entry.funcs {
            out.insert(
                name.clone(),
                match res {
                    Ok(vf) => Ok(vf.as_func()),
                    Err(d) => Err(d.clone()),
                },
            );
        }
    }
    for (name, res) in extra_pre_abi {
        out.insert(
            name.clone(),
            match res {
                Ok(vf) => Ok(vf.as_func()),
                Err(d) => Err(d.clone()),
            },
        );
    }
    out
}

fn collect_base_abi_excluded(
    part_pre_abi: &[PartitionPreAbi],
    extra_pre_abi: &PreAbiFuncMap,
    repr: &ReprOutcome,
    fat_region: &InstalledFatRegion,
    global_windowed: &BTreeMap<JsName, u64>,
) -> BTreeSet<ItemId> {
    let mut abi_excluded: BTreeSet<ItemId> = fat_region.abi_excluded_ids().collect();
    if repr.bodies.is_empty() && global_windowed.is_empty() {
        return abi_excluded;
    }
    let mut name_to_id: BTreeMap<&str, ItemId> = BTreeMap::new();
    for entry in part_pre_abi {
        for (name, res) in &entry.funcs {
            if let Ok(func) = res {
                name_to_id.insert(name.as_str(), func.item);
            }
        }
    }
    for (name, res) in extra_pre_abi {
        if let Ok(func) = res {
            name_to_id.insert(name.as_str(), func.item);
        }
    }
    for source in repr.bodies.keys() {
        if let Some(&id) = name_to_id.get(source.as_str()) {
            abi_excluded.insert(id);
        }
    }
    for body in repr.bodies.values() {
        for stmt in &body.statements {
            crate::jsast::visit_idents(stmt, &mut |ident| {
                if let Some(&id) = name_to_id.get(ident) {
                    abi_excluded.insert(id);
                }
            });
        }
    }
    for name in global_windowed.keys() {
        if let Some(&id) = name_to_id.get(name.as_str()) {
            abi_excluded.insert(id);
        }
    }
    abi_excluded
}

#[expect(
    clippy::too_many_arguments,
    reason = "refreshes post-Phase-O str_prov, byte_views, HeapPlan, dead_static_once, prune_drops, and react_memo in bounded B1 mode"
)]
fn run_whole_program_post_o_refresh(
    table: &mut BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    item_index: &ItemIndex,
    drop_glue_index: &DropGlueIndex,
    part_pre_abi: &mut [PartitionPreAbi],
    extra_pre_abi: &mut PreAbiFuncMap,
    repr: &mut ReprOutcome,
    eff_heap: &mut EffectiveHeapState,
    plan: &mut ThinLtoPlan,
    opts: &Opts,
    stats: &mut ThinLtoAccumulatedStats,
) -> u32 {
    if opts.is_optimized() {
        let mut owner_part_pos: BTreeMap<JsName, usize> = BTreeMap::new();
        let mut all_funcs: PreAbiFuncMap = BTreeMap::new();
        for (pos, entry) in part_pre_abi.iter_mut().enumerate() {
            for (name, res) in std::mem::take(&mut entry.funcs) {
                owner_part_pos.insert(name.clone(), pos);
                all_funcs.insert(name, res);
            }
        }
        for (name, res) in std::mem::take(extra_pre_abi) {
            all_funcs.insert(name, res);
        }
        let mut dso_touched = crate::profile::time("thin_lto.b1_dead_static_once", || {
            crate::opt::dead_static_once::run(table, &mut all_funcs, live, opts, item_index)
        });
        let sym_touched = crate::profile::time("thin_lto.b1_promote_symbol_once", || {
            crate::opt::dead_static_once::promote_pure_symbol_once(
                table,
                &mut all_funcs,
                live,
                opts,
                item_index,
            )
        });
        dso_touched.extend(sym_touched);
        if !dso_touched.is_empty() {
            stats.dce_items.extend(dso_touched.iter().cloned());
            repr.touched.extend(dso_touched);
        }
        for (name, res) in all_funcs {
            if let Some(&pos) = owner_part_pos.get(&name) {
                part_pre_abi[pos].funcs.insert(name, res);
            } else {
                extra_pre_abi.insert(name, res);
            }
        }
    }

    let mut new_post_o_ssa: Vec<(JsName, VerifiedFunc<PreAbi>)> = Vec::new();
    crate::profile::time("thin_lto.b1_post_o_heap", || {
        let all_refs = collect_all_pre_abi_refs(part_pre_abi, extra_pre_abi);
        if plan.str_prov.is_fat_decoupled() {
            let post_prov = crate::analysis::str_provenance::analyze_plan(
                table,
                &all_refs,
                &repr.bodies,
                &opts.roots,
            );
            plan.str_prov
                .observe_string_provenance(post_prov.string_provenance_observed());
        }
        let (byte_views, analysis) =
            EffectiveHeapState::compute_from_funcs(table, &all_refs, &repr.bodies, plan, opts);
        // Mirror monolithic `driver.rs`: when Phase O + `repr.bodies` eliminate raw-allocator
        // fallbacks (e.g. `hashbrown` or `from_iter_in_place` -> `shrink_impl_runtime`) and unlock
        // `native_string_enabled` / `native_vec_enabled`, re-emit `repr.bodies` against the
        // upgraded `HeapPlan` instead of clamping the upgrade back down to stale pre-repr modes.
        if (!repr.bodies.is_empty() || !repr.ssa_bodies.is_empty())
            && eff_heap.modes_upgraded_by(&analysis.plan)
        {
            let repr_live = crate::analysis::heap::filter_live_for_repr(
                table,
                &all_refs,
                live,
                opts,
                &analysis.plan,
            );
            let repr_cx = crate::plan::native_types::ReprCx {
                opts,
                drop_glue: drop_glue_index,
                heap: &analysis.plan,
            };
            let new_repr = crate::profile::time("thin_lto.b1_native_types.post_o", || {
                crate::plan::native_types::plan_and_commit_post_o(
                    table, &all_refs, &repr_live, &repr_cx, repr,
                )
            });
            let (verify_bv, verify_analysis) = EffectiveHeapState::compute_from_funcs(
                table,
                &all_refs,
                &new_repr.bodies,
                plan,
                opts,
            );
            let upgraded_modes = (
                analysis.plan.native_string_enabled,
                analysis.plan.native_vec_enabled,
            );
            if (
                verify_analysis.plan.native_string_enabled,
                verify_analysis.plan.native_vec_enabled,
            ) == upgraded_modes
                && repr.is_compatible_post_o_upgrade(&new_repr)
            {
                new_post_o_ssa = new_repr
                    .ssa_bodies
                    .iter()
                    .filter(|(name, _)| !repr.ssa_bodies.contains_key(*name))
                    .map(|(name, f)| (name.clone(), f.clone()))
                    .collect();
                let mut merged_touched = std::mem::take(&mut repr.touched);
                merged_touched.extend(new_repr.touched.iter().cloned());
                *repr = new_repr;
                repr.touched = merged_touched;
                eff_heap.locked_native_modes = upgraded_modes;
                eff_heap.install_from_funcs(
                    table,
                    &all_refs,
                    &repr.bodies,
                    plan,
                    verify_bv,
                    verify_analysis,
                );
                return;
            }
        }
        eff_heap.install_from_funcs(table, &all_refs, &repr.bodies, plan, byte_views, analysis);
    });
    if !new_post_o_ssa.is_empty() {
        for (name, ssa_func) in new_post_o_ssa {
            let mut inserted = false;
            for entry in part_pre_abi.iter_mut() {
                if entry.funcs.contains_key(&name) {
                    entry.funcs.insert(name.clone(), Ok(ssa_func.clone()));
                    inserted = true;
                }
            }
            if !inserted && extra_pre_abi.contains_key(&name) {
                extra_pre_abi.insert(name, Ok(ssa_func));
            }
        }
    }

    let passes = PassConfig::from_opts(opts);
    if !passes.o_group() {
        return 0;
    }

    let mut owner_part_pos: BTreeMap<JsName, usize> = BTreeMap::new();
    let mut all_funcs: PreAbiFuncMap = BTreeMap::new();
    let mut excluded_repr: PreAbiFuncMap = BTreeMap::new();
    for (pos, entry) in part_pre_abi.iter_mut().enumerate() {
        for (name, res) in std::mem::take(&mut entry.funcs) {
            owner_part_pos.insert(name.clone(), pos);
            if repr.bodies.contains_key(&name) {
                excluded_repr.insert(name, res);
            } else {
                all_funcs.insert(name, res);
            }
        }
    }
    for (name, res) in std::mem::take(extra_pre_abi) {
        if repr.bodies.contains_key(&name) {
            excluded_repr.insert(name, res);
        } else {
            all_funcs.insert(name, res);
        }
    }

    if !repr.authenticated_random_state_ctors.is_empty() {
        let rs_dirty = crate::profile::time("thin_lto.b1_post_random_state_dce", || {
            crate::plan::native_types::eliminate_dead_random_state_calls(
                table,
                &mut all_funcs,
                &repr.authenticated_random_state_ctors,
                &repr.discarding_hasher_callees,
            )
        });
        if !rs_dirty.is_empty() {
            stats.dce_items.extend(rs_dirty);
        }
    }

    let post_pruned_drops = crate::profile::time("thin_lto.b1_post_prune_drops", || {
        let noop_dyn_drops =
            crate::opt::devirtualize::WorldClosure::from_cha_targets(plan.cha_targets.clone())
                .noop_dyn_drop_traits(table);
        crate::opt::prune_drops::run_with_extra_noops_rcfree_and_dyn_noops(
            table,
            &mut all_funcs,
            &eff_heap.heap,
            &repr.noop_drop_glues,
            &repr.committed_rcfree_types,
            &noop_dyn_drops,
        )
    });
    let mut witnesses_failed = 0u32;
    if !post_pruned_drops.is_empty() {
        stats.dce_items.extend(post_pruned_drops);
        if passes.ssa_dce() {
            let pruned = crate::profile::time("thin_lto.b1_post_prune_invoke", || {
                crate::opt::prune_invoke::run_checked(table, &mut all_funcs, live, &opts.roots)
            });
            stats.witnesses_recorded += u64::from(pruned.witnesses_recorded);
            stats.witnesses_failed += u64::from(pruned.witnesses_failed);
            witnesses_failed = pruned.witnesses_failed;
        }
    }

    if opts.is_optimized() {
        let memo_out = crate::profile::time("thin_lto.b1_react_memo", || {
            crate::opt::react_memo::run(table, &mut all_funcs, live, item_index, &eff_heap.heap)
        });
        stats.react_report = memo_out.report;
        if !memo_out.touched.is_empty() {
            repr.touched.extend(memo_out.touched);
        }
    }

    all_funcs.extend(excluded_repr);
    for (name, res) in all_funcs {
        if let Some(&pos) = owner_part_pos.get(&name) {
            part_pre_abi[pos].funcs.insert(name, res);
        } else {
            extra_pre_abi.insert(name, res);
        }
    }
    witnesses_failed
}

#[expect(
    clippy::too_many_arguments,
    reason = "installs bounded whole-program FatStrRegion, post-O fmt_kernel, and byte-string consts"
)]
fn run_whole_program_fat_region(
    table: &mut BTreeMap<JsName, LinkItem>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    miss_offered: &mut Vec<JsName>,
    extra_miss_offered: &mut Vec<JsName>,
    item_index: &mut ItemIndex,
    vtable_index: &VtableIndex,
    part_pre_abi: &mut [PartitionPreAbi],
    extra_pre_abi: &mut PreAbiFuncMap,
    repr: &mut ReprOutcome,
    eff_heap: &mut EffectiveHeapState,
    plan: &ThinLtoPlan,
    opts: &Opts,
    spliced: &mut HitSpliceState,
    stats: &mut ThinLtoAccumulatedStats,
) -> (InstalledFatRegion, FatStrOptCtx) {
    let mut owner_part_pos: BTreeMap<JsName, usize> = BTreeMap::new();
    let mut all_funcs: PreAbiFuncMap = BTreeMap::new();
    for (pos, entry) in part_pre_abi.iter_mut().enumerate() {
        for (name, res) in std::mem::take(&mut entry.funcs) {
            owner_part_pos.insert(name.clone(), pos);
            all_funcs.insert(name, res);
        }
    }
    for (name, res) in std::mem::take(extra_pre_abi) {
        all_funcs.insert(name, res);
    }

    let fast_direct_bytes = eff_heap.fast_direct_bytes();
    let region_plan = crate::profile::time("thin_lto.b1_fat_region_plan", || {
        crate::analysis::str_provenance::compute_fat_region(
            table,
            &all_funcs,
            &repr.bodies,
            vtable_index,
            &opts.roots,
            eff_heap.heap.native_string_enabled,
            fast_direct_bytes,
        )
    });

    if let crate::analysis::str_provenance::FatStrRegion::Active(active) = &region_plan {
        if eff_heap.heap.native_string_enabled {
            let mut skip_bodies: BTreeSet<JsName> = repr.bodies.keys().cloned().collect();
            skip_bodies.extend(active.fat_only.iter().cloned());
            skip_bodies.extend(active.shared_clones.iter().cloned());
            let fmt_touched = crate::profile::time("thin_lto.b1_fmt_kernel", || {
                crate::lower::semantic_ops::fmt_kernel::commit_universal_native_string_sites(
                    table,
                    &mut all_funcs,
                    live,
                    &skip_bodies,
                    item_index,
                )
            });
            if !fmt_touched.is_empty() {
                if PassConfig::from_opts(opts).ssa_dce() {
                    let mut excluded = PreAbiFuncMap::new();
                    for name in repr.bodies.keys() {
                        if let Some(entry) = all_funcs.remove(name) {
                            excluded.insert(name.clone(), entry);
                        }
                    }
                    let pruned = crate::opt::prune_invoke::run_checked(
                        table,
                        &mut all_funcs,
                        live,
                        &opts.roots,
                    );
                    stats.witnesses_recorded += u64::from(pruned.witnesses_recorded);
                    stats.witnesses_failed += u64::from(pruned.witnesses_failed);
                    all_funcs.extend(excluded);
                }
                eff_heap.refresh_from_funcs(table, &all_funcs, &repr.bodies, plan, opts);
                repr.touched.extend(fmt_touched);
            }
        }
    }

    let mut fat_env = FatRegionEnv {
        table,
        defined,
        live,
        names: miss_offered,
        items: item_index,
        vtables: vtable_index,
        byte_views: eff_heap.byte_views,
        heap: &mut eff_heap.heap,
        fat_str: plan.fat_str,
        opts,
    };
    let (fat_region, fat_str_opt) = crate::profile::time("thin_lto.b1_install_fat_region", || {
        crate::link::compile::fat_region::install_fat_region_and_bodies_no_undo(
            &mut fat_env,
            &mut all_funcs,
            &mut repr.bodies,
            &region_plan,
        )
    });

    if fat_region.has_added_items() {
        spliced.added_items = true;
        extra_miss_offered.extend(fat_region.added_items().cloned());
        extra_miss_offered.sort();
        extra_miss_offered.dedup();
    }

    for (name, res) in all_funcs {
        if let Some(&pos) = owner_part_pos.get(&name) {
            part_pre_abi[pos].funcs.insert(name, res);
        } else {
            extra_pre_abi.insert(name, res);
        }
    }

    (fat_region, fat_str_opt)
}

#[expect(
    clippy::too_many_arguments,
    reason = "installs bounded whole-program HostUtf16 string region and $h2b boundary adapters"
)]
fn run_whole_program_host_str_region(
    table: &mut BTreeMap<JsName, LinkItem>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    miss_offered: &mut Vec<JsName>,
    extra_miss_offered: &mut Vec<JsName>,
    item_index: &mut ItemIndex,
    drop_glue_index: &DropGlueIndex,
    vtable_index: &VtableIndex,
    part_pre_abi: &[PartitionPreAbi],
    extra_pre_abi: &PreAbiFuncMap,
    repr: &mut ReprOutcome,
    eff_heap: &mut EffectiveHeapState,
    plan: &ThinLtoPlan,
    opts: &Opts,
    spliced: &mut HitSpliceState,
) -> InstalledFatRegion {
    let host_plan = crate::profile::time("thin_lto.b1_host_str_region_plan", || {
        let all_refs = collect_all_pre_abi_refs(part_pre_abi, extra_pre_abi);
        crate::analysis::host_str_region::compute_host_str_region(
            table,
            &all_refs,
            &repr.bodies,
            item_index,
            drop_glue_index,
            vtable_index,
            &opts.roots,
            eff_heap.heap.native_string_enabled,
            eff_heap.heap.native_vec_enabled,
            eff_heap.heap.string_capacity_observed,
        )
    });
    let mut fat_env = FatRegionEnv {
        table,
        defined,
        live,
        names: miss_offered,
        items: item_index,
        vtables: vtable_index,
        byte_views: eff_heap.byte_views,
        heap: &mut eff_heap.heap,
        fat_str: plan.fat_str,
        opts,
    };
    let installed = crate::profile::time("thin_lto.b1_install_host_str_region", || {
        crate::link::compile::fat_region::install_host_region_and_bodies(
            &mut fat_env,
            &mut repr.bodies,
            &host_plan,
        )
    });
    if installed.has_added_items() {
        spliced.added_items = true;
        extra_miss_offered.extend(installed.added_items().cloned());
        extra_miss_offered.sort();
        extra_miss_offered.dedup();
    }
    installed
}

fn run_whole_program_tail_call_opt(
    table: &mut BTreeMap<JsName, LinkItem>,
    part_pre_abi: &mut [PartitionPreAbi],
    extra_pre_abi: &mut PreAbiFuncMap,
    repr: &mut ReprOutcome,
    has_custom_allocator: bool,
) {
    let mut owner_part_pos: BTreeMap<JsName, usize> = BTreeMap::new();
    let mut all_funcs: PreAbiFuncMap = BTreeMap::new();
    for (pos, entry) in part_pre_abi.iter_mut().enumerate() {
        for (name, res) in std::mem::take(&mut entry.funcs) {
            owner_part_pos.insert(name.clone(), pos);
            all_funcs.insert(name, res);
        }
    }
    for (name, res) in std::mem::take(extra_pre_abi) {
        all_funcs.insert(name, res);
    }

    let drop_stats = crate::opt::tail_call::eliminate_recursive_drop_glue(
        table,
        &mut all_funcs,
        &mut repr.bodies,
        None,
        crate::opt::tail_call::DropGlueTcoOptions {
            has_custom_allocator,
            allow_cross_universe: true,
        },
    );
    if !drop_stats.repr_bodies_replaced.is_empty() {
        repr.touched.extend(drop_stats.repr_bodies_replaced);
    }

    let mut excluded_repr: PreAbiFuncMap = BTreeMap::new();
    for name in repr.bodies.keys() {
        if let Some(entry) = all_funcs.remove(name) {
            excluded_repr.insert(name.clone(), entry);
        }
    }
    let _ = crate::opt::tail_call::run_self_tail_calls(table, &mut all_funcs, None, None);
    all_funcs.extend(excluded_repr);

    for (name, res) in all_funcs {
        if let Some(&pos) = owner_part_pos.get(&name) {
            part_pre_abi[pos].funcs.insert(name, res);
        } else {
            extra_pre_abi.insert(name, res);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "specializes TypeTables and ConstTrees for the minimal miss closure before Phase O without re-specializing Stage 1 items"
)]
fn specialize_miss_enum_repr(
    table: &mut BTreeMap<JsName, LinkItem>,
    enum_repr: &EnumReprPlan,
    specialized_items: &mut BTreeSet<JsName>,
    build_list: &[JsName],
    miss_offered: &[JsName],
    import_names: &BTreeSet<JsName>,
    cha_vtable_names: &BTreeSet<JsName>,
    cha_target_methods: &BTreeSet<JsName>,
    partitions: &[PartitionWork],
    miss_indices: &[usize],
    whole_program_reachable: Option<&[JsName]>,
) {
    if enum_repr.decisions.is_empty()
        && enum_repr.newtype_erasures.is_empty()
        && enum_repr.immutable_int_tag_enums.is_empty()
    {
        return;
    }
    crate::profile::time("thin_lto.apply_enum", || {
        let mut specialize_names: BTreeSet<JsName> = build_list.iter().cloned().collect();
        specialize_names.extend(cha_vtable_names.iter().cloned());
        for name in miss_offered
            .iter()
            .chain(import_names.iter())
            .chain(cha_target_methods.iter())
        {
            if let Some(item) = table.get(name) {
                for dep in &item.refs {
                    if table.get(dep).is_some_and(|it| it.jir.interns().is_some()) {
                        specialize_names.insert(dep.clone());
                    }
                }
            }
        }
        for &idx in miss_indices {
            for dep in &partitions[idx].slice.external_deps {
                if table.get(dep).is_some_and(|it| it.jir.interns().is_some()) {
                    specialize_names.insert(dep.clone());
                }
            }
        }
        if let Some(all_reach) = whole_program_reachable {
            for name in all_reach {
                if table.get(name).is_some_and(|it| it.jir.interns().is_some()) {
                    specialize_names.insert(name.clone());
                }
            }
        }
        let specialize_list: Vec<JsName> = specialize_names.into_iter().collect();
        super::stage1::specialize_enum_subset_once(
            table,
            enum_repr,
            &specialize_list,
            specialized_items,
        );
    });
}

fn prepare_partitions(
    slices_map: BTreeMap<partition::PartitionId, ThinLtoPartitionSlice>,
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
) -> Vec<PartitionWork> {
    let slices: Vec<ThinLtoPartitionSlice> = slices_map.into_values().collect();
    let build_work = |slice: ThinLtoPartitionSlice| {
        let offered_items: Vec<JsName> = slice
            .items
            .iter()
            .filter(|name| {
                table
                    .get(*name)
                    .is_some_and(|item| is_offered_item(item, opts))
            })
            .cloned()
            .collect();
        PartitionWork {
            slice,
            offered_items,
        }
    };
    if slices.len() > 4 && crate::par::num_threads() > 1 {
        crate::par::map_owned(slices, build_work)
    } else {
        slices.into_iter().map(build_work).collect()
    }
}

fn materialize_defined_and_live(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    extra_live: &HashSet<JsName>,
) -> (BTreeSet<JsName>, BTreeSet<JsName>) {
    let defined: BTreeSet<JsName> = table.keys().cloned().collect();
    let mut live_refs: Vec<&JsName> = Vec::with_capacity(reachable.len() + extra_live.len());
    live_refs.extend(reachable.iter());
    live_refs.extend(extra_live.iter());
    live_refs.sort_unstable();
    live_refs.dedup();
    let live: BTreeSet<JsName> = live_refs.into_iter().cloned().collect();
    (defined, live)
}

// -------------------------------------------------------------------------------------------
// Step 2: Parallel cache lookup & HIT splicing
// -------------------------------------------------------------------------------------------

fn lookup_cached_partitions(
    cache: &PartitionCache,
    partitions: &[PartitionWork],
) -> Vec<Option<PreparedCachedPartition>> {
    crate::profile::time("thin_lto.cache_read", || {
        crate::par::map(partitions, |work| {
            if work.offered_items.is_empty() {
                return None;
            }
            let cached = cache.read_partition(work.slice.full_key)?;
            if cached.declined_any
                || cached.witnesses_failed > 0
                || cached.items.len() != work.offered_items.len()
            {
                return None;
            }
            let names_match = cached
                .items
                .iter()
                .zip(&work.offered_items)
                .all(|(c, expected)| &c.name == expected);
            if !names_match {
                return None;
            }
            let mut bigints: BTreeSet<String> = BTreeSet::new();
            let items: Vec<Option<PreparedCachedItem>> = cached
                .items
                .into_iter()
                .map(|item_cache| {
                    bigints.extend(item_cache.bigints);
                    Some(PreparedCachedItem {
                        name: item_cache.name,
                        js: item_cache.js,
                        refs: item_cache.refs.into_iter().collect(),
                        map: item_cache.map,
                        dts: item_cache.dts,
                        zombies: item_cache.zombies.into_iter().map(Into::into).collect(),
                        refs_changed: item_cache.refs_changed,
                        needs_box_sym_non_enum: item_cache.needs_box_sym_non_enum,
                    })
                })
                .collect();
            let hoisted_consts: Vec<PreparedCachedSynth> = cached
                .hoisted_consts
                .into_iter()
                .map(|synth| PreparedCachedSynth {
                    name: synth.name,
                    kind: synth.kind,
                    js: synth.js,
                    refs: synth.refs.into_iter().collect(),
                    map: synth.map,
                    debug_path: synth.debug_path,
                })
                .collect();
            Some(PreparedCachedPartition {
                items,
                hoisted_consts,
                bigints,
                witnesses_recorded: cached.witnesses_recorded,
                spills_used: cached.spills_used,
                uses_sentinel_err: cached.uses_sentinel_err,
            })
        })
    })
}

fn splice_hit_partitions(
    table: &mut BTreeMap<JsName, LinkItem>,
    initial_live: &HashSet<&str>,
    extra_live: &mut HashSet<JsName>,
    partitions: &[PartitionWork],
    mut part_lookups: Vec<Option<PreparedCachedPartition>>,
) -> HitSpliceState {
    let mut state = HitSpliceState {
        outcomes: BTreeMap::new(),
        all_bigints: BTreeSet::new(),
        hit_synth_names: BTreeSet::new(),
        hit_hoist_synth_names: BTreeSet::new(),
        hit_extra_refs: Vec::new(),
        miss_indices: Vec::new(),
        witnesses_recorded: 0,
        max_spills: 0,
        any_sentinel_err: false,
        added_items: false,
        any_needs_box_sym_non_enum: false,
    };

    let total_hits: usize = part_lookups
        .iter()
        .flatten()
        .map(|part| part.items.len())
        .sum();
    let mut sorted_hits: Vec<(u32, u32)> = Vec::with_capacity(total_hits);

    for (idx, (work, cached_opt)) in partitions.iter().zip(part_lookups.iter_mut()).enumerate() {
        if work.offered_items.is_empty() {
            continue;
        }
        match cached_opt {
            Some(cached) => {
                state.witnesses_recorded += u64::from(cached.witnesses_recorded);
                state.max_spills = state.max_spills.max(cached.spills_used);
                state.any_sentinel_err |= cached.uses_sentinel_err;
                state
                    .all_bigints
                    .extend(std::mem::take(&mut cached.bigints));
                let part_u32 = u32::try_from(idx).expect("invariant: partition count fits in u32");
                for item_idx in 0..cached.items.len() {
                    let item_u32 =
                        u32::try_from(item_idx).expect("invariant: partition items fit in u32");
                    sorted_hits.push((part_u32, item_u32));
                }
            }
            None => state.miss_indices.push(idx),
        }
    }

    if !sorted_hits.is_empty() {
        sorted_hits.sort_by(|&(pa, ia), &(pb, ib)| {
            let a = &part_lookups[pa as usize]
                .as_ref()
                .expect("invariant: hit partition present")
                .items[ia as usize]
                .as_ref()
                .expect("invariant: hit item populated")
                .name;
            let b = &part_lookups[pb as usize]
                .as_ref()
                .expect("invariant: hit partition present")
                .items[ib as usize]
                .as_ref()
                .expect("invariant: hit item populated")
                .name;
            a.cmp(b)
        });

        let mut seen_non_live: HashSet<JsName> = HashSet::new();
        let mut old_refs_to_drop: Vec<BTreeSet<JsName>> = Vec::with_capacity(sorted_hits.len());
        let mut outcomes_vec: Vec<(JsName, ThinLtoItemOutcome)> =
            Vec::with_capacity(sorted_hits.len());
        let mut hit_cursor = 0usize;

        for (table_key, item) in table.iter_mut() {
            while hit_cursor < sorted_hits.len() {
                let (p_idx, i_idx) = sorted_hits[hit_cursor];
                let slot = &mut part_lookups[p_idx as usize]
                    .as_mut()
                    .expect("invariant: hit partition present")
                    .items[i_idx as usize];
                let hit_name = &slot.as_ref().expect("invariant: hit item populated").name;
                match hit_name.cmp(table_key) {
                    std::cmp::Ordering::Less => {
                        hit_cursor += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        let item_cache = slot.take().expect("invariant: hit item populated");
                        state.any_needs_box_sym_non_enum |= item_cache.needs_box_sym_non_enum;
                        let class = item.jir.summary().map(|s| s.class()).unwrap_or_default();
                        let bytes_jir = item_cache.js.len();
                        for r in &item_cache.refs {
                            if !initial_live.contains(r.as_str())
                                && !extra_live.contains(r)
                                && !seen_non_live.contains(r)
                            {
                                seen_non_live.insert(r.clone());
                                state.hit_extra_refs.push(r.clone());
                            }
                        }
                        item.js = item_cache.js;
                        let old_refs = std::mem::replace(&mut item.refs, item_cache.refs);
                        if !old_refs.is_empty() {
                            old_refs_to_drop.push(old_refs);
                        }
                        item.map = item_cache.map;
                        if item_cache.dts.is_some() {
                            item.dts = item_cache.dts;
                        }
                        item.zombies = item_cache.zombies;
                        outcomes_vec.push((
                            item_cache.name,
                            ThinLtoItemOutcome::Applied {
                                class,
                                bytes_jir,
                                bytes_min: 0,
                                refs_changed: item_cache.refs_changed,
                                stats: OptStats::default(),
                                alloc_json: None,
                                js_alloc_json: None,
                            },
                        ));
                        hit_cursor += 1;
                        break;
                    }
                    std::cmp::Ordering::Greater => break,
                }
            }
            if hit_cursor >= sorted_hits.len() {
                break;
            }
        }
        state.outcomes = outcomes_vec.into_iter().collect();

        if old_refs_to_drop.len() > 256 && crate::par::num_threads() > 1 {
            crate::par::for_each_mut(&mut old_refs_to_drop, BTreeSet::clear);
        }
    }

    let mut seen_synth_extra: HashSet<JsName> = HashSet::new();
    for cached in part_lookups.into_iter().flatten() {
        for synth in cached.hoisted_consts {
            state.hit_synth_names.insert(synth.name.clone());
            extra_live.insert(synth.name.clone());
            if !table.contains_key(&synth.name) {
                if is_partition_hoist_name(synth.name.as_str()) {
                    state.hit_hoist_synth_names.insert(synth.name.clone());
                }
                for r in &synth.refs {
                    if !initial_live.contains(r.as_str())
                        && !extra_live.contains(r)
                        && !seen_synth_extra.contains(r)
                    {
                        seen_synth_extra.insert(r.clone());
                        state.hit_extra_refs.push(r.clone());
                    }
                }
                table.insert(
                    synth.name.clone(),
                    LinkItem {
                        name: synth.name,
                        kind: synth.kind,
                        js: synth.js,
                        refs: synth.refs,
                        zombies: Vec::new(),
                        linkage: Linkage::internal(),
                        debug_path: synth.debug_path,
                        crate_name: "generated".to_owned(),
                        synthesized: None,
                        map: synth.map,
                        dts: None,
                        optimization: Default::default(),
                        allocator_provider: Default::default(),
                        jir: Default::default(),
                    },
                );
                state.added_items = true;
            }
        }
    }
    state
}

fn collect_extra_hit_misses(
    table: &BTreeMap<JsName, LinkItem>,
    initial_live: &HashSet<&str>,
    extra_live: &mut HashSet<JsName>,
    extra_reachable: &mut Vec<JsName>,
    outcomes: &BTreeMap<JsName, ThinLtoItemOutcome>,
    hit_extra_refs: Vec<JsName>,
    opts: &Opts,
) -> Vec<JsName> {
    let mut extra_miss_offered: Vec<JsName> = Vec::new();
    let mut extra_queue: VecDeque<JsName> = hit_extra_refs
        .into_iter()
        .filter(|r| {
            !initial_live.contains(r.as_str())
                && !extra_live.contains(r)
                && table.contains_key(r)
                && extra_live.insert(r.clone())
        })
        .collect();
    while let Some(name) = extra_queue.pop_front() {
        extra_reachable.push(name.clone());
        if let Some(item) = table.get(&name) {
            if is_offered_item(item, opts) && !outcomes.contains_key(&name) {
                extra_miss_offered.push(name.clone());
            }
            for dep in &item.refs {
                if !initial_live.contains(dep.as_str())
                    && !extra_live.contains(dep)
                    && table.contains_key(dep)
                    && extra_live.insert(dep.clone())
                {
                    extra_queue.push_back(dep.clone());
                }
            }
        }
    }
    extra_miss_offered.sort();
    extra_miss_offered.dedup();
    extra_miss_offered
}

// -------------------------------------------------------------------------------------------
// Step 3a: Minimal decode for miss partitions
// -------------------------------------------------------------------------------------------

fn item_needs_decode(item: &LinkItem, load_origins: bool) -> bool {
    match &item.jir {
        LinkJir::Encoded { summary, .. } => summary.has_body(),
        LinkJir::Decoded { origins, .. } => load_origins && origins.is_none(),
        LinkJir::Synthesized | LinkJir::SummaryOnly { .. } | LinkJir::EvictedFn { .. } => false,
    }
}

/// Scans decoded JIR bodies in `names` for semantic link dependencies not yet in `live`, running
/// in parallel across chunks for large waves while preserving exact deterministic output order.
fn collect_new_jir_link_deps(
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

#[expect(
    clippy::too_many_arguments,
    reason = "decodes the exact minimal closure for cache-miss partitions while keeping hit partitions untouched"
)]
fn decode_for_miss_partitions(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &mut Vec<JsName>,
    live: &mut BTreeSet<JsName>,
    partitions: &[PartitionWork],
    miss_indices: &[usize],
    extra_miss_offered: &mut Vec<JsName>,
    plan: &ThinLtoPlan,
    opts: &Opts,
    run_whole_program_b1: bool,
) -> MissDecodeSet {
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
                .and_then(|t| t.vtable_fact.as_ref())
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
    if plan.any_missing_summary {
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

// -------------------------------------------------------------------------------------------
// Step 3b: Partition-independent parallel Phase O
// -------------------------------------------------------------------------------------------

#[expect(
    clippy::too_many_arguments,
    reason = "dispatches partition-independent Phase O across miss partitions with optional repr-body exclusions and partition-local fmt_kernel"
)]
fn run_miss_partitions_phase_o(
    table: &BTreeMap<JsName, LinkItem>,
    built_funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    partitions: &[PartitionWork],
    miss_indices: &[usize],
    plan: &ThinLtoPlan,
    env: &ThinLtoLowerEnv<'_>,
    has_custom_allocator: bool,
    skip_repr_bodies: &BTreeSet<JsName>,
    run_partition_fmt_kernel: bool,
) -> Vec<PartitionPhaseOOutput> {
    if miss_indices.is_empty() {
        return Vec::new();
    }
    // Single-miss warm edit: run directly on the caller thread so `opt::inline`'s internal DAG
    // worker pool can saturate all cores inside that single partition.
    if miss_indices.len() == 1 || crate::par::num_threads() <= 1 {
        return miss_indices
            .iter()
            .map(|&part_idx| {
                run_one_partition_phase_o(
                    part_idx,
                    &partitions[part_idx],
                    table,
                    built_funcs,
                    plan,
                    env,
                    has_custom_allocator,
                    skip_repr_bodies,
                    run_partition_fmt_kernel,
                )
            })
            .collect();
    }

    // Multi-partition cold/broad rebuild: sort heaviest-first (LPT) across partitions so
    // work-stealing avoids tail-straggler stalls while preserving exact deterministic output.
    let mut ordered: Vec<(usize, usize)> = miss_indices
        .iter()
        .map(|&part_idx| {
            let weight: usize = partitions[part_idx]
                .offered_items
                .iter()
                .map(|name| {
                    built_funcs
                        .get(name)
                        .and_then(|res| res.as_ref().ok())
                        .map_or(1, |f| f.blocks.len())
                })
                .sum();
            (part_idx, weight)
        })
        .collect();
    ordered.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut results = crate::par::map(&ordered, |&(part_idx, _)| {
        run_one_partition_phase_o(
            part_idx,
            &partitions[part_idx],
            table,
            built_funcs,
            plan,
            env,
            has_custom_allocator,
            skip_repr_bodies,
            run_partition_fmt_kernel,
        )
    });
    results.sort_by_key(|r| r.part_idx);
    results
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "runs isolated per-partition Phase O with repr-body exclusions and optional partition-local fmt_kernel"
)]
fn run_one_partition_phase_o(
    part_idx: usize,
    work: &PartitionWork,
    table: &BTreeMap<JsName, LinkItem>,
    built_funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    plan: &ThinLtoPlan,
    env: &ThinLtoLowerEnv<'_>,
    has_custom_allocator: bool,
    skip_repr_bodies: &BTreeSet<JsName>,
    run_partition_fmt_kernel: bool,
) -> PartitionPhaseOOutput {
    let slice = &work.slice;
    let mut own_fn_set: BTreeSet<JsName> = BTreeSet::new();
    let mut part_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut excluded_repr_funcs: PreAbiFuncMap = BTreeMap::new();
    for name in &work.offered_items {
        if let Some(res) = built_funcs.get(name) {
            if skip_repr_bodies.contains(name) {
                excluded_repr_funcs.insert(name.clone(), res.clone());
                continue;
            }
            if res.is_ok() {
                own_fn_set.insert(name.clone());
            }
            part_funcs.insert(name.clone(), res.clone());
        }
    }
    if own_fn_set.is_empty() {
        part_funcs.extend(excluded_repr_funcs);
        return PartitionPhaseOOutput {
            part_idx,
            funcs: part_funcs,
            interns: BTreeMap::new(),
            origins: BTreeMap::new(),
            summaries: BTreeMap::new(),
            inline_stats: InlineStats::default(),
            devirt_stats: DevirtStats::default(),
            dce_items: BTreeSet::new(),
            fmt_touched: BTreeSet::new(),
            witnesses_recorded: 0,
            witnesses_failed: 0,
        };
    }

    let mut import_fn_set: BTreeSet<JsName> = BTreeSet::new();
    for imp in &slice.inline_imports {
        if own_fn_set.contains(imp) || skip_repr_bodies.contains(imp) {
            continue;
        }
        if let Some(Ok(func)) = built_funcs.get(imp) {
            import_fn_set.insert(imp.clone());
            part_funcs.insert(imp.clone(), Ok(func.clone()));
        }
    }

    let mut part_scope: BTreeSet<JsName> = own_fn_set.clone();
    part_scope.extend(import_fn_set.iter().cloned());

    let mut part_interns: BTreeMap<JsName, Arc<Interns>> = BTreeMap::new();
    let mut part_origins: BTreeMap<JsName, OriginTable> = BTreeMap::new();
    let mut part_summaries: BTreeMap<JsName, ItemSummary> = BTreeMap::new();
    let mut inline_stats = InlineStats::default();
    let mut devirt_stats = DevirtStats::default();
    let mut dce_items = BTreeSet::new();
    let mut fmt_touched = BTreeSet::new();
    let mut witnesses_recorded = 0u32;
    let mut witnesses_failed = 0u32;

    // 1. Partition-local `type_id_fold` (always-on soundness floor, scoped strictly to `part_scope`).
    let any_type_id = part_scope.iter().any(|name| {
        let thin_has_tid = table
            .get(name)
            .and_then(|it| it.jir.summary())
            .and_then(|s| s.thin())
            .is_some_and(|t| {
                t.flags
                    .contains(crate::jir::summary::ThinFlags::HAS_TYPE_ID)
            });
        thin_has_tid
            || part_funcs
                .get(name)
                .and_then(|r| r.as_ref().ok())
                .zip(table.get(name).and_then(|it| it.jir.interns()))
                .is_some_and(|(func, interns)| partition::func_uses_type_id(func, interns))
    });
    if any_type_id {
        crate::opt::type_id_fold::fold_const_type_id_branches(table, &part_scope, &mut part_funcs);
    }

    let passes = PassConfig::from_opts(env.opts);
    let run_inline = passes.inline();
    let run_devirt = passes.devirt();
    let run_dce = passes.ssa_dce();

    // 2. Partition-local no-op drop-glue pruning under active `native_string` / `native_vec` /
    //    `typed_heap` flags (depends strictly on `part_funcs` and `env.heap`).
    //    When Stage 1 needed exact Tier-A isolation (`plan.heap_iso_override.is_some()`), Stage 1
    //    facts do not record per-type `vec_from_raw_disqualified_types`; fail closed here and let
    //    whole-program `run_whole_program_post_o_refresh` prune with the exact post-O `HeapPlan`.
    if run_dce {
        let prune_heap = if plan.heap_iso_override.is_some()
            && (env.heap.native_vec_enabled || env.heap.has_typed_heap())
        {
            let mut cloned = env.heap.clone();
            cloned.native_vec_enabled = false;
            cloned.typed_heap_enabled = false;
            cloned.typed_heap_mode = crate::analysis::heap::TypedHeapMode::Off;
            Cow::Owned(cloned)
        } else {
            Cow::Borrowed(env.heap)
        };
        let noop_dyn_drops =
            crate::opt::devirtualize::WorldClosure::from_cha_targets(slice.relevant_cha.clone())
                .noop_dyn_drop_traits(table);
        let pruned_drops = crate::opt::prune_drops::run_with_extra_noops_rcfree_and_dyn_noops(
            table,
            &mut part_funcs,
            prune_heap.as_ref(),
            &BTreeSet::new(),
            &BTreeSet::new(),
            &noop_dyn_drops,
        );
        for name in pruned_drops {
            if own_fn_set.contains(&name) {
                dce_items.insert(name);
            }
        }
    }

    // 3. Pre-inline `prune_invoke` and single-threaded atomic `Ordering` switch collapse on
    //    `part_scope` (matching monolithic `o_group.rs` so imported `Arc`/`Weak` helpers shrink
    //    before inlining into `own_fn_set`).
    if run_dce {
        if own_fn_set.iter().any(|n| {
            part_funcs
                .get(n)
                .and_then(|r| r.as_ref().ok())
                .is_some_and(|f| f.has_invoke())
        }) {
            let pruned = run_partition_prune_invoke(
                table,
                &part_scope,
                &part_interns,
                &mut part_funcs,
                plan.track_panic_unwind,
                has_custom_allocator,
                &env.opts.roots,
            );
            witnesses_recorded += pruned.witnesses_recorded;
            witnesses_failed += pruned.witnesses_failed;
        }
        if env.opts.is_optimized() {
            let (atomic_modified, rec, fail) = run_partition_pre_atomic_switch_collapse(
                &part_scope,
                table,
                &part_interns,
                &mut part_funcs,
            );
            witnesses_recorded += rec;
            witnesses_failed += fail;
            for name in atomic_modified {
                if own_fn_set.contains(&name) {
                    dce_items.insert(name);
                }
            }
        }
    }

    let devirt_config = DevirtConfig {
        ssa_pic: matches!(env.opts.profile, Some(crate::opts::Profile::ReleaseSpeed)),
    };
    let speed_profile = matches!(env.opts.profile, Some(crate::opts::Profile::ReleaseSpeed));

    // 4. Pre-inline `devirtualize::run_with_world_and_config` using Stage 1 `slice.relevant_cha`,
    //    followed by pre-inline `drop_inline` (matching monolithic `o_group.rs`).
    if run_devirt {
        let pre_devirt = run_partition_devirt(
            slice,
            &own_fn_set,
            &part_scope,
            table,
            built_funcs,
            env.vtables,
            devirt_config,
            &mut part_funcs,
            &mut part_interns,
        );
        devirt_stats.applied += pre_devirt.applied;
        devirt_stats.items.extend(pre_devirt.items);
        witnesses_recorded += pre_devirt.witnesses_recorded;
        witnesses_failed += pre_devirt.witnesses_failed;
    }
    if run_inline && env.opts.is_optimized() {
        let drop_inlined = crate::opt::drop_inline::run_with_interns(
            table,
            &mut part_interns,
            &mut part_funcs,
            Some(&own_fn_set),
            speed_profile,
        );
        dce_items.extend(drop_inlined);
    }

    // 5–7. Multi-round partition-local cost-guided inlining + post-inline `prune_invoke` +
    //      post-inline `devirtualize` + post-inline `drop_inline` + `projection` (matching
    //      monolithic `o_group.rs`'s 2-round speed loop).
    let max_rounds = if env.opts.is_optimized() && run_inline {
        2
    } else {
        1
    };
    let inline_fat_str = if plan.str_prov.is_fat_decoupled() && env.opts.is_optimized() {
        false
    } else {
        env.fat_str
    };
    for round in 0..max_rounds {
        let round_inline_applied = if run_inline {
            let round_inline = run_partition_inline(
                slice,
                &own_fn_set,
                &part_scope,
                table,
                env,
                inline_fat_str,
                &mut part_funcs,
                &mut part_interns,
                &mut part_origins,
                &mut part_summaries,
            );
            witnesses_recorded += round_inline.witnesses_recorded;
            witnesses_failed += round_inline.witnesses_failed;
            let applied = round_inline.applied;
            inline_stats.merge(round_inline);
            applied
        } else {
            0
        };

        let mut pruned_post_inline = false;
        if run_dce
            && (round_inline_applied > 0 || (round == 0 && devirt_stats.applied > 0))
            && own_fn_set.iter().any(|n| {
                part_funcs
                    .get(n)
                    .and_then(|r| r.as_ref().ok())
                    .is_some_and(|f| f.has_invoke())
            })
        {
            let pruned = run_partition_prune_invoke(
                table,
                &part_scope,
                &part_interns,
                &mut part_funcs,
                plan.track_panic_unwind,
                has_custom_allocator,
                &env.opts.roots,
            );
            witnesses_recorded += pruned.witnesses_recorded;
            witnesses_failed += pruned.witnesses_failed;
            pruned_post_inline = pruned.modified > 0;
        }

        let mut round_devirt_applied = 0u32;
        if run_devirt && round_inline_applied > 0 {
            let post_devirt = run_partition_devirt(
                slice,
                &own_fn_set,
                &part_scope,
                table,
                built_funcs,
                env.vtables,
                devirt_config,
                &mut part_funcs,
                &mut part_interns,
            );
            round_devirt_applied = post_devirt.applied;
            devirt_stats.applied += post_devirt.applied;
            devirt_stats.items.extend(post_devirt.items);
            witnesses_recorded += post_devirt.witnesses_recorded;
            witnesses_failed += post_devirt.witnesses_failed;
        }

        let mut post_drop_inlined = false;
        if run_inline
            && env.opts.is_optimized()
            && (round_inline_applied > 0 || round_devirt_applied > 0)
        {
            let drop_inlined = crate::opt::drop_inline::run_with_interns(
                table,
                &mut part_interns,
                &mut part_funcs,
                Some(&own_fn_set),
                speed_profile,
            );
            if !drop_inlined.is_empty() {
                post_drop_inlined = true;
                dce_items.extend(drop_inlined);
            }
        }

        if run_dce {
            let interns_map = build_part_interns_map(&part_scope, table, &part_interns);
            let projection = crate::opt::projection::run(&mut part_funcs, &interns_map);
            for name in projection.items {
                if own_fn_set.contains(&name) {
                    dce_items.insert(name);
                }
            }
        }

        if round + 1 < max_rounds
            && (round_inline_applied > 0
                || round_devirt_applied > 0
                || pruned_post_inline
                || post_drop_inlined)
        {
            continue;
        }
        break;
    }

    // 8. Partition-local `fmt_kernel` (under `native_string_enabled && !fat_str`; when
    //    whole-program `FatStrRegion` is active, `fmt_kernel` runs after `compute_fat_region` so
    //    only `!R` items are committed).
    if run_partition_fmt_kernel {
        fmt_touched = crate::lower::semantic_ops::fmt_kernel::commit_universal_native_string_sites_with_interns(
            table,
            &mut part_funcs,
            &own_fn_set,
            skip_repr_bodies,
            env.items,
            &part_interns,
        );
        if !fmt_touched.is_empty() && run_dce {
            let pruned = run_partition_prune_invoke(
                table,
                &part_scope,
                &part_interns,
                &mut part_funcs,
                plan.track_panic_unwind,
                has_custom_allocator,
                &env.opts.roots,
            );
            witnesses_recorded += pruned.witnesses_recorded;
            witnesses_failed += pruned.witnesses_failed;
        }
    }

    // 9. Partition-local recursive `Box<T>` drop-glue loopification and self-tail-call elimination.
    {
        let mut empty_repr = BTreeMap::new();
        let _ = crate::opt::tail_call::eliminate_recursive_drop_glue_with_overrides(
            table,
            &mut part_funcs,
            &mut empty_repr,
            &mut part_interns,
            Some(&own_fn_set),
            crate::opt::tail_call::DropGlueTcoOptions {
                has_custom_allocator,
                allow_cross_universe: true,
            },
        );
        let _ = crate::opt::tail_call::run_self_tail_calls(
            table,
            &mut part_funcs,
            Some(&part_interns),
            Some(&own_fn_set),
        );
    }

    // Discard read-only `inline_imports` clones: retain ONLY this partition's own offered items,
    // restoring any excluded `repr.bodies` entries so ownership stays complete.
    let offered_set: BTreeSet<&JsName> = work.offered_items.iter().collect();
    part_funcs.retain(|name, _| offered_set.contains(name));
    part_funcs.extend(excluded_repr_funcs);
    part_interns.retain(|name, _| offered_set.contains(name));
    part_origins.retain(|name, _| offered_set.contains(name));
    part_summaries.retain(|name, _| offered_set.contains(name));

    PartitionPhaseOOutput {
        part_idx,
        funcs: part_funcs,
        interns: part_interns,
        origins: part_origins,
        summaries: part_summaries,
        inline_stats,
        devirt_stats,
        dce_items,
        fmt_touched,
        witnesses_recorded,
        witnesses_failed,
    }
}

fn build_part_interns_map<'a>(
    scope: &BTreeSet<JsName>,
    table: &'a BTreeMap<JsName, LinkItem>,
    part_interns: &'a BTreeMap<JsName, Arc<Interns>>,
) -> BTreeMap<JsName, &'a Interns> {
    scope
        .iter()
        .filter_map(|name| {
            let interns = part_interns
                .get(name)
                .map(Arc::as_ref)
                .or_else(|| table.get(name)?.jir.interns())?;
            Some((name.clone(), interns))
        })
        .collect()
}

fn light_interns_shell(item: &LinkItem, override_interns: Option<&Arc<Interns>>) -> LinkItem {
    let jir = match (override_interns, &item.jir) {
        (
            Some(arc),
            LinkJir::Decoded { summary, .. }
            | LinkJir::EvictedFn { summary, .. }
            | LinkJir::Encoded { summary, .. }
            | LinkJir::SummaryOnly { summary, .. },
        ) => LinkJir::SummaryOnly {
            summary: summary.clone(),
            linked_interns: Some(Arc::clone(arc)),
        },
        (
            None,
            LinkJir::Decoded {
                summary,
                object: Some(obj),
                linked_interns,
                ..
            }
            | LinkJir::EvictedFn {
                summary,
                object: obj,
                linked_interns,
                ..
            },
        ) => LinkJir::Encoded {
            summary: summary.clone(),
            object: Arc::clone(obj),
            linked_interns: linked_interns.clone(),
        },
        (
            None,
            LinkJir::Decoded {
                summary,
                object: None,
                linked_interns,
                ..
            },
        ) => LinkJir::SummaryOnly {
            summary: summary.clone(),
            linked_interns: linked_interns.clone(),
        },
        (
            None,
            LinkJir::Encoded {
                summary,
                object,
                linked_interns,
            },
        ) => LinkJir::Encoded {
            summary: summary.clone(),
            object: Arc::clone(object),
            linked_interns: linked_interns.clone(),
        },
        (
            None,
            LinkJir::SummaryOnly {
                summary,
                linked_interns,
            },
        ) => LinkJir::SummaryOnly {
            summary: summary.clone(),
            linked_interns: linked_interns.clone(),
        },
        (_, LinkJir::Synthesized) => LinkJir::Synthesized,
    };
    LinkItem {
        name: item.name.clone(),
        kind: item.kind,
        js: String::new(),
        refs: item.refs.clone(),
        zombies: item.zombies.clone(),
        linkage: item.linkage.clone(),
        debug_path: item.debug_path.clone(),
        crate_name: item.crate_name.clone(),
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: item.allocator_provider,
        synthesized: item.synthesized.clone(),
        jir,
    }
}

fn fresh_sentinel_name(base: &str, avoid: &BTreeMap<JsName, LinkItem>) -> JsName {
    let mut candidate = JsName::new(base.to_owned());
    let mut seq = 0u32;
    while avoid.contains_key(&candidate) {
        seq += 1;
        candidate = JsName::new(format!("{base}_{seq}"));
    }
    candidate
}

/// Runs `opt::prune_invoke::run_checked` strictly over one partition's `part_funcs`, injecting
/// conservative open-world sentinels so indirect calls, virtual calls, dynamic drops, custom
/// allocators, and whole-program unwinding panics stay 100% sound and partition-independent.
fn run_partition_prune_invoke(
    table: &BTreeMap<JsName, LinkItem>,
    part_scope: &BTreeSet<JsName>,
    part_interns: &BTreeMap<JsName, Arc<Interns>>,
    part_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    track_panic_unwind: bool,
    has_custom_allocator: bool,
    roots: &[String],
) -> crate::opt::prune_invoke::PruneInvokeStats {
    let mut prune_table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut prune_live: BTreeSet<JsName> = BTreeSet::new();

    for name in part_scope {
        let Some(item) = table.get(name) else {
            continue;
        };
        let is_panic_impl = item.kind == ItemKind::Fn
            && item.jir.body().and_then(|b| b.semantic()) == Some(BodySemantic::PanicImpl);
        let entry = if is_panic_impl {
            let mut cloned = item.clone();
            if let Some(arc) = part_interns.get(name) {
                cloned.jir.use_shared_interns(Arc::clone(arc));
            }
            cloned
        } else {
            light_interns_shell(item, part_interns.get(name))
        };
        prune_table.insert(name.clone(), entry);
        prune_live.insert(name.clone());
    }

    // Open-world sentinels force `IndirectScope::Unbounded` and `VtableScope::Unknown`, making
    // `prune_invoke` unconditionally independent of sibling partitions.
    let open_fn = fresh_sentinel_name("$__thin_lto_open_fn", &prune_table);
    prune_table.insert(
        open_fn.clone(),
        LinkItem {
            name: open_fn.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "thin_lto open fn sentinel".to_owned(),
            crate_name: "generated".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: if has_custom_allocator {
                AllocatorProvider::Custom
            } else {
                AllocatorProvider::Unknown
            },
            jir: LinkJir::Synthesized,
        },
    );
    prune_live.insert(open_fn);

    let open_vtable = fresh_sentinel_name("$__thin_lto_open_vtable", &prune_table);
    prune_table.insert(
        open_vtable.clone(),
        LinkItem {
            name: open_vtable.clone(),
            kind: ItemKind::Vtable,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "thin_lto open vtable sentinel".to_owned(),
            crate_name: "generated".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Unknown,
            jir: LinkJir::Synthesized,
        },
    );
    prune_live.insert(open_vtable);

    if track_panic_unwind {
        let panic_name = fresh_sentinel_name("$__thin_lto_unwinding_panic", &prune_table);
        let summary = ItemSummary::synthetic_available(panic_name.clone(), None);
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: u64::MAX - 3,
                    local_hash: 0,
                },
                instantiation: 0,
            },
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::PanicImpl,
            signature: Signature {
                arguments: Vec::new(),
                result: TypeId(0),
                abi: AbiSignature::default(),
            },
        });
        prune_table.insert(
            panic_name.clone(),
            LinkItem {
                name: panic_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::from([JsName::new(ShimHelper::JsPanicError.js_name().to_owned())]),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "thin_lto unwinding panic sentinel".to_owned(),
                crate_name: "generated".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Unknown,
                jir: LinkJir::Decoded {
                    summary: Box::new(summary),
                    object: None,
                    linked_interns: None,
                    body: Box::new(body),
                    origins: None,
                },
            },
        );
        prune_live.insert(panic_name);
    }

    crate::opt::prune_invoke::run_checked(&prune_table, part_funcs, &prune_live, roots)
}

/// Collapses single-threaded atomic `Ordering` switches across `part_scope` before inlining
/// (matching monolithic `o_group.rs::run_pre_inline_atomic_switch_collapse`).
fn run_partition_pre_atomic_switch_collapse(
    part_scope: &BTreeSet<JsName>,
    table: &BTreeMap<JsName, LinkItem>,
    part_interns: &BTreeMap<JsName, Arc<Interns>>,
    part_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> (BTreeSet<JsName>, u32, u32) {
    let check_witnesses = crate::opt::witness::enabled();
    let mut modified = BTreeSet::new();
    let mut witnesses_recorded = 0u32;
    let mut witnesses_failed = 0u32;
    for name in part_scope {
        let Some(Ok(func)) = part_funcs.get(name) else {
            continue;
        };
        let Some(interns) = part_interns
            .get(name)
            .map(Arc::as_ref)
            .or_else(|| table.get(name).and_then(|it| it.jir.interns()))
        else {
            continue;
        };
        if !crate::opt::dce::func_has_switch_and_atomic_intrinsic(func.as_func(), interns) {
            continue;
        }
        let mut rewritten = func.as_func().clone();
        let mut witnesses = Vec::new();
        if !crate::opt::dce::pre_inline_collapse_atomic_switches(
            &mut rewritten,
            &interns.types,
            interns,
            &mut witnesses,
        ) {
            continue;
        }
        witnesses_recorded += witnesses.len() as u32;
        let carriers = crate::opt::observed_carriers(&rewritten);
        let Ok(verified) = rewritten.into_verified_carriers::<PreAbi>(&interns.types, carriers)
        else {
            continue;
        };
        if check_witnesses && !witnesses.is_empty() {
            if let Err(err) = crate::opt::witness::check_closed(&witnesses, &interns.types) {
                if crate::opt::witness::strict_zero_failures() {
                    eprintln!("[witness] failure ({}): {err:?}", name.as_str());
                }
                witnesses_failed += 1;
                continue;
            }
        }
        modified.insert(name.clone());
        part_funcs.insert(name.clone(), Ok(verified));
    }
    (modified, witnesses_recorded, witnesses_failed)
}

/// Runs `devirtualize::run_with_world_and_config` strictly on `own_fn_set` using
/// `slice.relevant_cha`, temporarily exposing CHA/PIC target method and drop-glue signatures and
/// removing non-scope targets immediately afterwards so downstream inlining never touches targets
/// outside `slice.inline_imports`.
#[expect(
    clippy::too_many_arguments,
    reason = "isolates partition devirtualization state without mutating global table"
)]
fn run_partition_devirt(
    slice: &ThinLtoPartitionSlice,
    own_fn_set: &BTreeSet<JsName>,
    part_scope: &BTreeSet<JsName>,
    table: &BTreeMap<JsName, LinkItem>,
    built_funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    vtables: &VtableIndex,
    config: DevirtConfig,
    part_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    part_interns: &mut BTreeMap<JsName, Arc<Interns>>,
) -> DevirtStats {
    let mut devirt_items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    for name in part_scope {
        if let Some(item) = table.get(name) {
            devirt_items.insert(
                name.clone(),
                light_interns_shell(item, part_interns.get(name)),
            );
        }
    }

    let relevant_vtables = || {
        slice
            .relevant_cha
            .values()
            .filter_map(|t| t.vtables().map(|(vts, _)| vts))
            .flatten()
    };

    // Include decoded vtables from `slice.items`, `slice.external_deps`, direct refs of
    // `slice.inline_imports` (post-inline devirt), and `slice.relevant_cha`.
    for vname in slice
        .items
        .iter()
        .chain(slice.external_deps.iter())
        .chain(relevant_vtables())
    {
        if devirt_items.contains_key(vname) {
            continue;
        }
        if let Some(item) = table.get(vname) {
            if item.kind == ItemKind::Vtable {
                devirt_items.insert(vname.clone(), item.clone());
            }
        }
    }
    for imp in &slice.inline_imports {
        let Some(imp_item) = table.get(imp) else {
            continue;
        };
        for dep in &imp_item.refs {
            if devirt_items.contains_key(dep) {
                continue;
            }
            if let Some(item) = table.get(dep) {
                if item.kind == ItemKind::Vtable {
                    devirt_items.insert(dep.clone(), item.clone());
                }
            }
        }
    }

    // Temporarily expose CHA/PIC vtable method and drop-glue `Func`s (for signature alignment
    // checks only) and record which ones are outside `part_scope` so we remove them immediately
    // after devirt.
    let mut temp_cha_targets: Vec<JsName> = Vec::new();
    for vtable_name in relevant_vtables() {
        let Some(vtable_item) = devirt_items.get(vtable_name) else {
            continue;
        };
        let Some(vtable_body) = vtable_item.jir.body().and_then(Body::as_vtable) else {
            continue;
        };
        let Some(vtable_interns) = vtable_item.jir.interns() else {
            continue;
        };
        let mut target_names: Vec<JsName> = Vec::new();
        for method in &vtable_body.methods {
            if let mires_object::jir::semantic::VtableMethod::Method(target) = method {
                if let Some(sym) = vtable_interns.str(target.link_name) {
                    target_names.push(JsName::new(sym.to_owned()));
                }
            }
        }
        if let Some(drop_ref) = vtable_body.drop_in_place {
            if let Some(sym) = vtable_interns.str(drop_ref.link_name) {
                target_names.push(JsName::new(sym.to_owned()));
            }
        }
        for target_name in target_names {
            if !devirt_items.contains_key(&target_name) {
                if let Some(item) = table.get(&target_name) {
                    devirt_items.insert(
                        target_name.clone(),
                        light_interns_shell(item, part_interns.get(&target_name)),
                    );
                }
            }
            if !part_funcs.contains_key(&target_name) {
                if let Some(Ok(func)) = built_funcs.get(&target_name) {
                    part_funcs.insert(target_name.clone(), Ok(func.clone()));
                    temp_cha_targets.push(target_name);
                }
            }
        }
    }

    let world = WorldClosure::from_cha_targets(slice.relevant_cha.clone());
    let stats = crate::opt::devirtualize::run_with_world_and_config(
        part_funcs,
        &mut devirt_items,
        vtables,
        &world,
        Some(own_fn_set),
        config,
    );

    // Strip temporary CHA targets immediately so they can never be inlined if not in `inline_imports`.
    for temp in temp_cha_targets {
        part_funcs.remove(&temp);
    }

    // Capture any updated `Arc<Interns>` for modified own functions.
    for name in &stats.items {
        if !own_fn_set.contains(name) {
            continue;
        }
        if let Some(item) = devirt_items.get(name) {
            match &item.jir {
                LinkJir::SummaryOnly {
                    linked_interns: Some(arc),
                    ..
                }
                | LinkJir::Encoded {
                    linked_interns: Some(arc),
                    ..
                }
                | LinkJir::Decoded {
                    linked_interns: Some(arc),
                    ..
                }
                | LinkJir::EvictedFn {
                    linked_interns: Some(arc),
                    ..
                } => {
                    part_interns.insert(name.clone(), Arc::clone(arc));
                }
                _ => {}
            }
        }
    }

    stats
}

fn compute_live_partition_items(
    slice: &ThinLtoPartitionSlice,
    own_refs: &BTreeMap<JsName, BTreeSet<JsName>>,
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeSet<JsName> {
    if slice.local_only_callees.is_empty() {
        return slice.items.iter().cloned().collect();
    }
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut queue: VecDeque<JsName> = VecDeque::new();
    for item_name in &slice.items {
        if !slice.local_only_callees.contains(item_name) && live.insert(item_name.clone()) {
            queue.push_back(item_name.clone());
        }
    }
    while let Some(cur) = queue.pop_front() {
        let refs_iter: Box<dyn Iterator<Item = &JsName>> = if let Some(refs) = own_refs.get(&cur) {
            Box::new(refs.iter())
        } else if let Some(item) = table.get(&cur) {
            Box::new(item.refs.iter())
        } else {
            continue;
        };
        for target in refs_iter {
            if slice.local_only_callees.contains(target) && live.insert(target.clone()) {
                queue.push_back(target.clone());
            }
        }
    }
    live
}

fn compute_partition_sole_maps(
    slice: &ThinLtoPartitionSlice,
    own_refs: &BTreeMap<JsName, BTreeSet<JsName>>,
    table: &BTreeMap<JsName, LinkItem>,
    live_items: Option<&BTreeSet<JsName>>,
) -> (BTreeMap<JsName, Option<JsName>>, BTreeMap<JsName, JsName>) {
    let mut local_referrers: BTreeMap<JsName, Option<JsName>> = BTreeMap::new();
    let mut live_imp_refs: BTreeMap<JsName, Option<JsName>> = BTreeMap::new();
    let track_local = !slice.local_only_callees.is_empty();
    let track_imported = live_items.is_some() && !slice.imported_sole_callers.is_empty();

    if track_local || track_imported {
        for item_name in &slice.items {
            if live_items.is_some_and(|live| !live.contains(item_name)) {
                continue;
            }
            let refs_iter: Box<dyn Iterator<Item = &JsName>> =
                if let Some(refs) = own_refs.get(item_name) {
                    Box::new(refs.iter())
                } else if let Some(item) = table.get(item_name) {
                    Box::new(item.refs.iter())
                } else {
                    continue;
                };
            for target in refs_iter {
                if target == item_name {
                    continue;
                }
                if track_local && slice.local_only_callees.contains(target) {
                    match local_referrers.entry(target.clone()) {
                        std::collections::btree_map::Entry::Vacant(slot) => {
                            slot.insert(Some(item_name.clone()));
                        }
                        std::collections::btree_map::Entry::Occupied(mut slot) => {
                            if slot.get().as_ref() != Some(item_name) {
                                *slot.get_mut() = None;
                            }
                        }
                    }
                }
                if track_imported && slice.imported_sole_callers.contains_key(target) {
                    match live_imp_refs.entry(target.clone()) {
                        std::collections::btree_map::Entry::Vacant(slot) => {
                            slot.insert(Some(item_name.clone()));
                        }
                        std::collections::btree_map::Entry::Occupied(mut slot) => {
                            if slot.get().as_ref() != Some(item_name) {
                                *slot.get_mut() = None;
                            }
                        }
                    }
                }
            }
        }
    }

    let imported_sole = match live_items {
        None => slice.imported_sole_callers.clone(),
        Some(live) => {
            let mut eff = BTreeMap::new();
            for (callee, orig_owner) in &slice.imported_sole_callers {
                if live.contains(orig_owner) {
                    match live_imp_refs.get(callee) {
                        None => {
                            eff.insert(callee.clone(), orig_owner.clone());
                        }
                        Some(Some(only)) if only == orig_owner => {
                            eff.insert(callee.clone(), orig_owner.clone());
                        }
                        _ => {}
                    }
                } else if let Some(Some(only)) = live_imp_refs.get(callee) {
                    eff.insert(callee.clone(), only.clone());
                }
            }
            eff
        }
    };

    (local_referrers, imported_sole)
}

fn direct_import_calls(
    func: &Func,
    interns: &Interns,
    inline_imports: &BTreeSet<JsName>,
    own_fn_set: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut calls = BTreeSet::new();
    if func.blocks.is_empty() || inline_imports.is_empty() {
        return calls;
    }
    let mut visited = vec![false; func.blocks.len()];
    let mut stack = vec![RBlockId(0)];
    visited[0] = true;
    while let Some(block_id) = stack.pop() {
        let block = &func.blocks[block_id];
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                ..
            } = &op.kind
            {
                if let Some(callee) = interns.str(*link_name) {
                    if inline_imports.contains(callee) && !own_fn_set.contains(callee) {
                        calls.insert(JsName::new(callee.to_owned()));
                    }
                }
            }
        }
        block.term.for_each_succ(|succ| {
            let idx = succ.index();
            if idx < visited.len() && !visited[idx] {
                visited[idx] = true;
                stack.push(succ);
            }
        });
    }
    calls
}

#[expect(
    clippy::too_many_arguments,
    reason = "runs isolated partition inlining with cross-partition sole-caller ownership, bounded multi-round follow-up for transitive imports, and analytical sizing"
)]
fn run_partition_inline(
    slice: &ThinLtoPartitionSlice,
    own_fn_set: &BTreeSet<JsName>,
    part_scope: &BTreeSet<JsName>,
    table: &BTreeMap<JsName, LinkItem>,
    env: &ThinLtoLowerEnv<'_>,
    inline_fat_str: bool,
    part_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    part_interns: &mut BTreeMap<JsName, Arc<Interns>>,
    part_origins: &mut BTreeMap<JsName, OriginTable>,
    part_summaries: &mut BTreeMap<JsName, ItemSummary>,
) -> InlineStats {
    const MAX_INLINE_ROUNDS: usize = 3;

    let empty_renames: BTreeMap<String, String> = BTreeMap::new();
    let opts = env.opts;
    let has_inline_imports = !slice.inline_imports.is_empty();

    let (mut graph, mut sizes, mut own_refs, mut seen_import_calls) = {
        let interns_map = build_part_interns_map(part_scope, table, part_interns);
        let graph = callgraph::build(part_funcs, &interns_map);
        let mut sizes: BTreeMap<JsName, u64> = BTreeMap::new();
        let mut own_refs: BTreeMap<JsName, BTreeSet<JsName>> = BTreeMap::new();
        let mut seen_import_calls: BTreeMap<JsName, BTreeSet<JsName>> = BTreeMap::new();
        for (name, res) in part_funcs.iter() {
            let (Ok(func), Some(&interns)) = (res, interns_map.get(name)) else {
                continue;
            };
            let (bytes, refs) = estimate_inline_cost(func.as_func(), interns, &empty_renames, opts);
            sizes.insert(name.clone(), bytes);
            if own_fn_set.contains(name) {
                own_refs.insert(name.clone(), refs);
                if has_inline_imports {
                    let calls = direct_import_calls(
                        func.as_func(),
                        interns,
                        &slice.inline_imports,
                        own_fn_set,
                    );
                    if !calls.is_empty() {
                        seen_import_calls.insert(name.clone(), calls);
                    }
                }
            }
        }
        (graph, sizes, own_refs, seen_import_calls)
    };

    // Partition-local byte budget denominator: strictly independent of sibling partitions.
    let part_bytes: u64 = own_fn_set
        .iter()
        .map(|name| {
            sizes
                .get(name)
                .copied()
                .unwrap_or_else(|| table.get(name).map_or(0, |it| it.js.len() as u64))
        })
        .sum();

    let (mut local_referrers, mut imported_sole) =
        compute_partition_sole_maps(slice, &own_refs, table, None);
    let zombie_free = |name: &JsName| table.get(name).is_some_and(|item| item.zombies.is_empty());

    let mut eligible = own_fn_set.clone();
    let mut total_stats = InlineStats::default();

    for round in 0..MAX_INLINE_ROUNDS {
        let (mut round_stats, scope_universe_keys, shared_interns, owned_origins, owned_summaries) = {
            let sole = |callee: &JsName, caller: &JsName| -> bool {
                (slice.local_only_callees.contains(callee)
                    && local_referrers.get(callee).and_then(Option::as_ref) == Some(caller))
                    || imported_sole.get(callee) == Some(caller)
            };
            let mut metadata: BTreeMap<JsName, Metadata<'_>> = BTreeMap::new();
            let mut scope_universe_keys: Vec<(JsName, usize)> =
                Vec::with_capacity(part_scope.len());
            for name in part_scope {
                let Some(item) = table.get(name) else {
                    continue;
                };
                let Some(interns) = part_interns
                    .get(name)
                    .map(Arc::as_ref)
                    .or_else(|| item.jir.interns())
                else {
                    continue;
                };
                scope_universe_keys.push((name.clone(), InternsKey::of(interns).as_usize()));
                let origins = part_origins
                    .get(name)
                    .or_else(|| item.jir.origins())
                    .map(Cow::Borrowed);
                let summary = part_summaries
                    .get(name)
                    .or_else(|| item.jir.summary())
                    .map(Cow::Borrowed);
                metadata.insert(
                    name.clone(),
                    Metadata {
                        universe: interns,
                        interns: Cow::Borrowed(interns),
                        origins,
                        header: item.jir.header(),
                        summary,
                    },
                );
            }

            let measure_imported =
                |name: &JsName, func: &VerifiedFunc<PreAbi>, meta: &Metadata<'_>| {
                    let item = table.get(name)?;
                    item.jir.summary()?;
                    item.jir.body()?;
                    Some(estimate_inline_cost(
                        func.as_func(),
                        &meta.interns,
                        &empty_renames,
                        opts,
                    ))
                };

            let (stats, shared_interns) = crate::opt::inline::run_with_shared_interns_filtered(
                part_funcs,
                &mut metadata,
                InlineConfig {
                    graph: &graph,
                    items: env.items,
                    measure: &measure_imported,
                    sole_referrer: &sole,
                    zombie_free: &zombie_free,
                    program_bytes: part_bytes,
                    sizes: &sizes,
                    allow_std_post_repr: true,
                    profile: opts.profile,
                    call_retargets: None,
                    fat_str: inline_fat_str,
                },
                Some(std::mem::take(&mut eligible)),
            );

            let mut owned_origins: Vec<(JsName, OriginTable)> = Vec::new();
            let mut owned_summaries: Vec<(JsName, ItemSummary)> = Vec::new();
            for (name, meta) in metadata {
                if let Some(Cow::Owned(origins)) = meta.origins {
                    owned_origins.push((name.clone(), origins));
                }
                if let Some(Cow::Owned(summary)) = meta.summary {
                    owned_summaries.push((name, summary));
                }
            }
            (
                stats,
                scope_universe_keys,
                shared_interns,
                owned_origins,
                owned_summaries,
            )
        };

        let new_interns: Vec<(JsName, Arc<Interns>)> = scope_universe_keys
            .into_iter()
            .filter_map(|(name, uk)| {
                shared_interns
                    .get(&uk)
                    .map(|shared| (name, Arc::clone(shared)))
            })
            .collect();
        for (name, shared) in new_interns {
            part_interns.insert(name, shared);
        }
        for (name, origins) in owned_origins {
            part_origins.insert(name, origins);
        }
        for (name, summary) in owned_summaries {
            part_summaries.insert(name, summary);
        }

        let applied = round_stats.applied;
        let recheck = std::mem::take(&mut round_stats.recheck_next_round);
        let mut measurements = std::mem::take(&mut round_stats.measurements);
        let can_continue = round + 1 < MAX_INLINE_ROUNDS
            && applied > 0
            && !recheck.is_empty()
            && has_inline_imports;
        let changed_items = if can_continue {
            round_stats.items.clone()
        } else {
            BTreeSet::new()
        };
        total_stats.merge(round_stats);

        if !can_continue {
            break;
        }

        // Only re-run owned callers that actually changed in the previous round AND exposed a
        // brand-new direct call edge to an imported callee (`slice.inline_imports \ own_fn_set`,
        // e.g. 2- or 3-hop transitive cross-partition chains `A -> B -> C`). Round 0's bottom-up
        // Tarjan DAG already converges local-to-local chains within `own_fn_set`.
        let any_changed_recheck = recheck
            .iter()
            .any(|caller| own_fn_set.contains(caller) && changed_items.contains(caller));
        if !any_changed_recheck {
            break;
        }

        let interns_map = build_part_interns_map(part_scope, table, part_interns);
        let mut next_candidates: Vec<JsName> = Vec::new();
        for caller in &recheck {
            if !own_fn_set.contains(caller) || !changed_items.contains(caller) {
                continue;
            }
            let (Some(Ok(func)), Some(&interns)) =
                (part_funcs.get(caller), interns_map.get(caller))
            else {
                continue;
            };
            let new_calls =
                direct_import_calls(func.as_func(), interns, &slice.inline_imports, own_fn_set);
            if new_calls.is_empty() {
                continue;
            }
            let prev = seen_import_calls.get(caller);
            let exposed_new_import_call = new_calls
                .iter()
                .any(|target| prev.is_none_or(|old| !old.contains(target)));
            if exposed_new_import_call {
                seen_import_calls
                    .entry(caller.clone())
                    .or_default()
                    .extend(new_calls);
                next_candidates.push(caller.clone());
            }
        }

        if next_candidates.is_empty() {
            break;
        }

        // Fill in any modified caller missing from `measurements` before updating `own_refs` and
        // recomputing partition liveness / sole-caller ownership for the follow-up round.
        for name in &changed_items {
            if measurements.contains_key(name) {
                continue;
            }
            if let (Some(Ok(func)), Some(&interns)) = (part_funcs.get(name), interns_map.get(name))
            {
                measurements.insert(
                    name.clone(),
                    estimate_inline_cost(func.as_func(), interns, &empty_renames, opts),
                );
            }
        }

        for (name, (bytes, refs)) in measurements {
            sizes.insert(name.clone(), bytes);
            if own_fn_set.contains(&name) {
                own_refs.insert(name, refs);
            }
        }

        let live_items = compute_live_partition_items(slice, &own_refs, table);
        eligible = next_candidates
            .into_iter()
            .filter(|name| live_items.contains(name))
            .collect();
        if eligible.is_empty() {
            break;
        }

        graph = callgraph::build(part_funcs, &interns_map);
        let (next_local, next_imported) =
            compute_partition_sole_maps(slice, &own_refs, table, Some(&live_items));
        local_referrers = next_local;
        imported_sole = next_imported;
    }

    total_stats
}

// -------------------------------------------------------------------------------------------
// Step 3b-2: Partition-local flat ABI planning + screening
// -------------------------------------------------------------------------------------------

#[expect(
    clippy::too_many_arguments,
    reason = "plans and screens partition-local flat ABIs with opaque types and per-partition windowed-slice exclusions"
)]
fn plan_and_screen_miss_partitions(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    partitions: &[PartitionWork],
    part_pre_abi: &[PartitionPreAbi],
    plan: &ThinLtoPlan,
    env: &ThinLtoLowerEnv<'_>,
    runner: &dyn ThinLtoLowerer,
    has_custom_allocator: bool,
    base_abi_excluded: &BTreeSet<ItemId>,
    committed_native_types: &BTreeSet<TypeId>,
    part_array_params: &[ArrayParamMaps],
    host_str: crate::plan::bstr_abi::HostStrMask<'_>,
) -> Vec<AbiPlan> {
    let op_policy = crate::analysis::reach::InterceptedOpPolicy::from_heap(env.heap, env.fat_str);
    let opaque_types: Option<BTreeSet<TypeId>> = if committed_native_types.is_empty()
        && plan.pod_flat.is_empty()
        && env.flat_i64_array.is_empty()
        && env.heap.split_i64_fields.is_empty()
        && !env.heap.utf16_str_enabled
    {
        None
    } else {
        let mut set = committed_native_types.clone();
        set.extend(plan.pod_flat.types());
        set.extend(env.flat_i64_array.types());
        set.extend(env.heap.split_i64_fields.iter().map(|&(ty, _)| ty));
        if env.heap.utf16_str_enabled {
            crate::analysis::utf16_str::collect_abi_opaque_types(
                live.iter().filter_map(|name| table.get(name)),
                &mut set,
            );
        }
        Some(set)
    };

    let run_one = |pos: usize, entry: &PartitionPreAbi| {
        let part_funcs = &entry.funcs;
        if !part_funcs.values().any(Result::is_ok) {
            return AbiPlan::default();
        }
        let work = &partitions[entry.part_idx];
        let part_owned: BTreeSet<JsName> = work.slice.items.iter().cloned().collect();
        let interns: BTreeMap<JsName, &Interns> = part_funcs
            .keys()
            .filter_map(|name| {
                table
                    .get(name)
                    .and_then(|item| item.jir.interns())
                    .map(|interns| (name.clone(), interns))
            })
            .collect();
        let graph = callgraph::build(part_funcs, &interns);
        let part_effects = crate::analysis::effects::compute_with_options(
            part_funcs,
            &interns,
            &graph,
            crate::analysis::effects::EffectsOptions {
                has_custom_allocator,
                has_unwinding_panic: plan.track_panic_unwind,
            },
        );
        let part_windowed = part_array_params.get(pos).map(|(_, w)| w);
        let local_excluded_owned: Option<BTreeSet<ItemId>> =
            part_windowed.filter(|w| !w.is_empty()).map(|w| {
                let mut set = base_abi_excluded.clone();
                for name in w.keys() {
                    if let Some(Ok(func)) = part_funcs.get(name) {
                        set.insert(func.item);
                    }
                }
                set
            });
        let abi_excluded = local_excluded_owned.as_ref().unwrap_or(base_abi_excluded);
        let candidate = AbiPlan::plan_partition_local(
            table,
            part_funcs,
            &part_owned,
            &work.slice.local_only_callees,
            &plan.spill_prefix,
            &plan.sentinel_err,
            env.opts,
            abi_excluded,
            op_policy,
            opaque_types.as_ref(),
            Some(&part_effects),
            host_str,
        );
        if candidate.is_empty() {
            candidate
        } else {
            runner.screen_partition_abi(table, part_funcs, env, &candidate)
        }
    };

    if part_pre_abi.len() == 1 || crate::par::num_threads() <= 1 {
        return part_pre_abi
            .iter()
            .enumerate()
            .map(|(pos, entry)| run_one(pos, entry))
            .collect();
    }

    let mut ordered: Vec<(usize, usize)> = part_pre_abi
        .iter()
        .enumerate()
        .map(|(pos, entry)| {
            let weight: usize = entry
                .funcs
                .values()
                .map(|res| res.as_ref().map_or(1, |f| f.blocks.len()))
                .sum();
            (pos, weight)
        })
        .collect();
    ordered.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let planned: Vec<(usize, AbiPlan)> = crate::par::map(&ordered, |&(pos, _)| {
        (pos, run_one(pos, &part_pre_abi[pos]))
    });
    let mut slots: Vec<Option<AbiPlan>> = (0..part_pre_abi.len()).map(|_| None).collect();
    for (pos, abi) in planned {
        slots[pos] = Some(abi);
    }
    slots
        .into_iter()
        .map(|slot| slot.expect("invariant: every miss partition ABI slot populated"))
        .collect()
}

struct PostAbiWindowedCfg<'a> {
    run_whole_program_b1: bool,
    opts: &'a Opts,
    raw_byte_derefs: bool,
    pod_flat: &'a PodFlatPlan,
}

fn collect_changed_windowed_targets(
    pre_abi: &BTreeMap<JsName, u64>,
    post_abi: &BTreeMap<JsName, u64>,
) -> BTreeSet<JsName> {
    let mut changed = BTreeSet::new();
    for (name, &mask) in post_abi {
        if pre_abi.get(name).copied() != Some(mask) {
            changed.insert(name.clone());
        }
    }
    for (name, &mask) in pre_abi {
        if post_abi.get(name).copied() != Some(mask) {
            changed.insert(name.clone());
        }
    }
    changed
}

fn func_calls_any_target(
    func: &Func,
    interns: &Interns,
    retargets: &crate::lower::CallRetargets,
    targets: &BTreeSet<JsName>,
) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                ..
            } = &op.kind
            {
                if let Some(retargeted) = retargets.get(item) {
                    if targets.contains(retargeted) {
                        return true;
                    }
                }
                if let Some(sym) = interns.str(*link_name) {
                    if targets.contains(sym) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn collect_windowed_fallback_funcs<'a, S, R>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &AbiRewrittenFuncMap,
    changed: &BTreeSet<JsName>,
    skip_name: S,
    retargets_for: R,
) -> AbiRewrittenFuncMap
where
    S: Fn(&JsName) -> bool,
    R: Fn(&JsName) -> Cow<'a, crate::lower::CallRetargets>,
{
    if changed.is_empty() {
        return BTreeMap::new();
    }
    let mut out: AbiRewrittenFuncMap = BTreeMap::new();
    for (name, res) in funcs {
        if skip_name(name) {
            continue;
        }
        let affected = if changed.contains(name) {
            true
        } else if let (Ok(vf), Some(interns)) =
            (res, table.get(name).and_then(|it| it.jir.interns()))
        {
            let retargets = retargets_for(name);
            func_calls_any_target(vf.as_func(), interns, &retargets, changed)
        } else {
            false
        };
        if affected {
            out.insert(name.clone(), res.clone());
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes whole-program post-ABI windowed chunk-slice params across disjoint partition AbiPlans and backs up callers for rollback"
)]
fn compute_whole_program_post_abi_windowed(
    table: &BTreeMap<JsName, LinkItem>,
    rewritten_funcs: &AbiRewrittenFuncMap,
    miss_groups: &[ThinLtoMissGroup],
    live: &BTreeSet<JsName>,
    repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
    pod_flat: &PodFlatPlan,
    fat_region: &InstalledFatRegion,
    fat_str: bool,
    pre_abi_windowed: &BTreeMap<JsName, u64>,
) -> (BTreeMap<JsName, u64>, AbiRewrittenFuncMap) {
    let mut item_to_group: BTreeMap<&JsName, usize> = BTreeMap::new();
    for (g_idx, group) in miss_groups.iter().enumerate() {
        for name in group.offered_items.iter().chain(group.abi_clones.iter()) {
            item_to_group.insert(name, g_idx);
        }
    }
    let post_abi_live: BTreeSet<JsName> = live
        .iter()
        .filter(|name| !repr_bodies.contains_key(*name))
        .cloned()
        .collect();
    let retargets_for = |caller: &JsName| -> Cow<'_, crate::lower::CallRetargets> {
        let abi_plan = item_to_group.get(caller).map(|&g| &miss_groups[g].abi_plan);
        let str_repr = fat_region.str_repr_for(caller, fat_str, abi_plan);
        let plan_retargets = abi_plan.map_or(crate::lower::EMPTY_CALL_RETARGETS, |abi| {
            abi.call_retargets(caller)
        });
        match fat_region.merged_retargets_for(str_repr, plan_retargets) {
            Some(merged) => Cow::Owned(merged),
            None => Cow::Borrowed(plan_retargets),
        }
    };
    let post_abi_windowed =
        crate::analysis::heap::compute_windowed_chunk_slice_params_post_abi_with(
            table,
            rewritten_funcs,
            &post_abi_live,
            Some(pod_flat),
            |name, item| {
                let &g_idx = item_to_group.get(name)?;
                miss_groups[g_idx].abi_plan.target_signature(name, item)
            },
            retargets_for,
        );
    let changed = collect_changed_windowed_targets(pre_abi_windowed, &post_abi_windowed);
    let fallback = collect_windowed_fallback_funcs(
        table,
        rewritten_funcs,
        &changed,
        |name| repr_bodies.contains_key(name),
        retargets_for,
    );
    (post_abi_windowed, fallback)
}

fn compute_post_abi_erased_cast_facts(
    table: &BTreeMap<JsName, LinkItem>,
    rewritten_funcs: &AbiRewrittenFuncMap,
    repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
) -> Option<ErasedCastFacts> {
    if !opts.is_optimized() {
        return None;
    }
    let mut all_funcs: Vec<(&Func, &Interns)> = Vec::new();
    let mut allow_non_arith_zst = true;
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Fn || repr_bodies.contains_key(name) {
            continue;
        }
        if let Some(Ok(func)) = rewritten_funcs.get(name) {
            let interns = item.jir.interns()?;
            all_funcs.push((func.as_func(), interns));
        } else if item.js.is_empty() || item.js.contains("__rt.thin(") {
            return None;
        } else {
            allow_non_arith_zst = false;
        }
    }
    Some(crate::lower::js::ptr::compute_erased_cast_facts(
        &all_funcs,
        allow_non_arith_zst,
    ))
}

/// Installs disjoint per-partition ABI clones on the main thread, saves PreAbi backups of
/// rewritten items for fail-closed fallback, and advances `PreAbi -> AbiRewritten`.
#[expect(
    clippy::too_many_arguments,
    reason = "installs per-partition ABI clones, updates defined/live, computes Mode B post-ABI windowed params, and rewrites PreAbi funcs into ThinLtoMissGroups"
)]
fn install_and_rewrite_partition_abis(
    table: &mut BTreeMap<JsName, LinkItem>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    partitions: &[PartitionWork],
    part_pre_abi: Vec<PartitionPreAbi>,
    part_abis: Vec<AbiPlan>,
    mut part_array_params: Vec<ArrayParamMaps>,
    extra_miss_offered: Vec<JsName>,
    extra_pre_abi: PreAbiFuncMap,
    win_cfg: PostAbiWindowedCfg<'_>,
) -> (AbiRewrittenFuncMap, Vec<ThinLtoMissGroup>) {
    let mut rewritten_funcs: AbiRewrittenFuncMap = BTreeMap::new();
    let mut miss_groups: Vec<ThinLtoMissGroup> =
        Vec::with_capacity(part_pre_abi.len() + usize::from(!extra_miss_offered.is_empty()));
    let mut array_params_iter = part_array_params.drain(..);
    for (
        PartitionPreAbi {
            part_idx,
            funcs: mut part_funcs,
        },
        mut part_abi,
    ) in part_pre_abi.into_iter().zip(part_abis)
    {
        let (id_free_array_params, mut windowed_chunk_slice_params) =
            array_params_iter.next().unwrap_or_default();
        let work = &partitions[part_idx];
        if !part_abi.is_empty() {
            let mut pre_abi_touched: PreAbiFuncMap = BTreeMap::new();
            for (name, res) in &part_funcs {
                let needs_backup = part_abi.touches(name)
                    || part_abi.target_names().any(|t| t == name)
                    || part_abi.site_retargeted_callers().any(|c| c == name);
                if needs_backup {
                    pre_abi_touched.insert(name.clone(), res.clone());
                }
            }
            let mut abi_clones = part_abi.clone_items(table);
            part_abi.install_clones(table, &mut part_funcs);
            let ok_before: Vec<JsName> = part_funcs
                .iter()
                .filter(|(_, res)| res.is_ok())
                .map(|(name, _)| name.clone())
                .collect();
            let mut part_rewritten = part_abi.rewrite_verified(part_funcs, table);
            let rewrite_failed = ok_before
                .iter()
                .any(|name| part_rewritten.get(name).is_some_and(Result::is_err));
            let mut pre_abi_windowed_chunk_slice_params = BTreeMap::new();
            let mut windowed_fallback_touched = BTreeMap::new();
            if rewrite_failed {
                // Fail closed immediately: undo clones and restore untouched baseline IR for P.
                for clone in &abi_clones {
                    table.remove(clone);
                    part_rewritten.remove(clone);
                }
                for (name, pre_res) in std::mem::take(&mut pre_abi_touched) {
                    part_rewritten.insert(
                        name,
                        pre_res.map(VerifiedFunc::into_abi_rewritten_unchanged),
                    );
                }
                part_abi = AbiPlan::default();
                abi_clones.clear();
            } else {
                for clone in &abi_clones {
                    defined.insert(clone.clone());
                    live.insert(clone.clone());
                }
                for spill in part_abi.spill_names() {
                    defined.insert(spill.clone());
                    live.insert(spill.clone());
                }
                if let Some(se) = part_abi.sentinel_err_name() {
                    defined.insert(se.clone());
                    live.insert(se.clone());
                }
                if !win_cfg.run_whole_program_b1
                    && win_cfg.opts.is_optimized()
                    && !win_cfg.raw_byte_derefs
                {
                    let part_scope: BTreeSet<JsName> = part_rewritten.keys().cloned().collect();
                    let post_abi_windowed =
                        crate::analysis::heap::compute_windowed_chunk_slice_params_post_abi(
                            table,
                            &part_rewritten,
                            &part_scope,
                            Some(win_cfg.pod_flat),
                            &part_abi,
                            |caller| Cow::Borrowed(part_abi.call_retargets(caller)),
                        );
                    let changed = collect_changed_windowed_targets(
                        &windowed_chunk_slice_params,
                        &post_abi_windowed,
                    );
                    if !changed.is_empty() {
                        let clone_set: BTreeSet<&JsName> = abi_clones.iter().collect();
                        windowed_fallback_touched = collect_windowed_fallback_funcs(
                            table,
                            &part_rewritten,
                            &changed,
                            |name| pre_abi_touched.contains_key(name) || clone_set.contains(name),
                            |caller| Cow::Borrowed(part_abi.call_retargets(caller)),
                        );
                    }
                    pre_abi_windowed_chunk_slice_params = windowed_chunk_slice_params;
                    windowed_chunk_slice_params = post_abi_windowed;
                }
            }
            rewritten_funcs.extend(part_rewritten);
            miss_groups.push(ThinLtoMissGroup {
                part_idx: Some(part_idx),
                offered_items: work.offered_items.clone(),
                abi_clones,
                abi_plan: part_abi,
                pre_abi_touched,
                id_free_array_params,
                windowed_chunk_slice_params,
                pre_abi_windowed_chunk_slice_params,
                windowed_fallback_touched,
            });
        } else {
            rewritten_funcs.extend(AbiPlan::default().rewrite_verified(part_funcs, table));
            miss_groups.push(ThinLtoMissGroup {
                part_idx: Some(part_idx),
                offered_items: work.offered_items.clone(),
                abi_clones: Vec::new(),
                abi_plan: AbiPlan::default(),
                pre_abi_touched: BTreeMap::new(),
                id_free_array_params,
                windowed_chunk_slice_params,
                pre_abi_windowed_chunk_slice_params: BTreeMap::new(),
                windowed_fallback_touched: BTreeMap::new(),
            });
        }
    }
    if !extra_miss_offered.is_empty() {
        rewritten_funcs.extend(AbiPlan::default().rewrite_verified(extra_pre_abi, table));
        miss_groups.push(ThinLtoMissGroup {
            part_idx: None,
            offered_items: extra_miss_offered,
            abi_clones: Vec::new(),
            abi_plan: AbiPlan::default(),
            pre_abi_touched: BTreeMap::new(),
            id_free_array_params: BTreeMap::new(),
            windowed_chunk_slice_params: BTreeMap::new(),
            pre_abi_windowed_chunk_slice_params: BTreeMap::new(),
            windowed_fallback_touched: BTreeMap::new(),
        });
    }
    (rewritten_funcs, miss_groups)
}

// -------------------------------------------------------------------------------------------
// Step 3d: Atomic disk cache write for clean miss partitions
// -------------------------------------------------------------------------------------------

fn persist_clean_miss_partitions(
    cache: &PartitionCache,
    table: &BTreeMap<JsName, LinkItem>,
    partitions: &[PartitionWork],
    miss_indices: &[usize],
    miss_out: &ThinLtoLowerBatchOutput,
    part_o_witnesses: &BTreeMap<usize, (u32, u32)>,
    all_known_synth: &BTreeSet<JsName>,
) {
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

// -------------------------------------------------------------------------------------------
// Step 4: Stage 3 splice
// -------------------------------------------------------------------------------------------

#[expect(
    clippy::too_many_arguments,
    reason = "installs global enum sentinel, ABI spills/sentinel, BigInt, bstr, and i64_pair helpers and decodes facade metadata"
)]
fn splice_stage3(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    had_misses: bool,
    enum_repr: &EnumReprPlan,
    spill_prefix: &str,
    sentinel_err: &JsName,
    max_spills: u32,
    any_sentinel_err: bool,
    bigint_names: Option<&BigIntNames>,
    all_bigints: &BTreeSet<String>,
    added_items: &mut bool,
) {
    if enum_repr.has_synthesized_items() {
        for sentinel in enum_repr.synthesized_items() {
            if let std::collections::btree_map::Entry::Vacant(slot) =
                table.entry(sentinel.name.clone())
            {
                slot.insert(sentinel);
                *added_items = true;
            }
        }
    }

    if max_spills > 0 || any_sentinel_err {
        for spill_or_sentinel in AbiPlan::synthesize_global_spills_and_sentinel(
            spill_prefix,
            max_spills,
            any_sentinel_err.then_some(sentinel_err),
        ) {
            if let std::collections::btree_map::Entry::Vacant(slot) =
                table.entry(spill_or_sentinel.name.clone())
            {
                slot.insert(spill_or_sentinel);
                *added_items = true;
            }
        }
    }

    if !had_misses {
        if let Some(names) = bigint_names {
            if !all_bigints.is_empty() {
                for constant in names.support(opts).into_iter().chain(
                    all_bigints
                        .iter()
                        .filter_map(|digits| names.item(digits, opts)),
                ) {
                    match table.entry(constant.name.clone()) {
                        std::collections::btree_map::Entry::Vacant(slot) => {
                            slot.insert(constant);
                            *added_items = true;
                        }
                        std::collections::btree_map::Entry::Occupied(slot) => {
                            dcx.err(format!(
                                "mires: the BigInt constant hoist allocated the \
                                 name `{}`, which the program already defines; this is a \
                                 compiler bug, please report it",
                                slot.key().as_str()
                            ));
                        }
                    }
                }
            }
        }
    }

    const I64_HELPER_PREFIX: &str = "$__mires_";
    debug_assert!(crate::lower::js::i64_pair::HELPER_NAMES
        .iter()
        .all(|name| name.starts_with(I64_HELPER_PREFIX)));
    let helper_count = crate::lower::js::i64_pair::HELPER_NAMES.len();
    let mut referenced: BTreeSet<JsName> = BTreeSet::new();
    for item in table.values() {
        if item.refs.is_empty() {
            continue;
        }
        for r in item
            .refs
            .range::<str, _>(str_range_from(I64_HELPER_PREFIX))
            .take_while(|r| r.as_str().starts_with(I64_HELPER_PREFIX))
        {
            if !referenced.contains(r)
                && crate::lower::js::i64_pair::HELPER_NAMES.contains(&r.as_str())
            {
                referenced.insert(r.clone());
            }
        }
        if referenced.len() == helper_count {
            break;
        }
    }
    if !referenced.is_empty() {
        let existing: BTreeSet<JsName> = crate::lower::js::i64_pair::HELPER_NAMES
            .iter()
            .filter(|&&name| table.contains_key(name))
            .map(|&name| JsName::new(name.to_owned()))
            .collect();
        let helper_items = crate::lower::js::i64_pair::needed_helper_items(&referenced, &existing);
        if !helper_items.is_empty() {
            *added_items = true;
            for helper in helper_items {
                if let std::collections::btree_map::Entry::Vacant(slot) =
                    table.entry(helper.name.clone())
                {
                    slot.insert(helper);
                }
            }
        }
    }

    if !had_misses {
        ensure_core_and_location_decoded(dcx, table, reachable, opts);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::num::NonZeroU64;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use mires_object::index_vec::IndexVec;
    use mires_object::item::{
        read_object, write_object, ItemKind, JirItem, JsName, LinkItem, Linkage, ObjectIdentity,
    };
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, Origin, OriginId, OriginKind, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, BinaryOp, BlockId, Body, BodySemantic, Call, CallSemantic,
        Callee, Constant, DefinitionId, DirectItemRef, FnBody, InlineHint, ItemId, Local, LocalId,
        LocalRole, Operand, OperandKind, Place, Rvalue, Signature, Statement, StatementKind,
        Terminator, Unwind,
    };
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
    };
    use mires_object::opts::{Opts, Profile, RawOpts};

    use crate::diag::Sink;
    use crate::manifest::{Manifest, MANIFEST_VERSION};

    const U32: TypeId = TypeId(10);

    fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mires-thin-lto-s2-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).expect("clean stale temp dir");
        }
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn u32_desc() -> TypeDescriptor {
        TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: U32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn make_origins(item_path: mires_object::jir::interns::StrId, body: &Body) -> OriginTable {
        let stmt_count: usize = body
            .function_blocks()
            .iter()
            .map(|b| b.statements.len())
            .sum();
        let mk = |kind| Origin {
            kind,
            source: None,
            local_name: None,
            inline_stack: Vec::new(),
        };
        OriginTable {
            origins: IndexVec::from(vec![
                mk(OriginKind::Statement),
                mk(OriginKind::Terminator),
                mk(OriginKind::Local),
            ]),
            statements: vec![OriginId(0); stmt_count],
            terminators: IndexVec::from(vec![OriginId(1); body.function_blocks().len()]),
            locals: IndexVec::from(vec![OriginId(2); body.function_locals().len()]),
            item_path,
            root: None,
        }
    }

    fn fn_item_id(crate_id: u64, local_hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash,
            },
            instantiation: u128::from(local_hash),
        }
    }

    fn copy_local(local: u32) -> Operand {
        Operand {
            kind: OperandKind::Copy(Place {
                local: LocalId(local),
                projection: Vec::new(),
                ty: U32,
            }),
            ty: U32,
        }
    }

    fn const_u32(val: u32) -> Operand {
        Operand {
            kind: OperandKind::Constant(Constant::Scalar {
                bits: u128::from(val),
                bytes: 4,
            }),
            ty: U32,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "test fixture builder creates distinct crate objects with configurable linkage and inline hint"
    )]
    fn make_add_const_obj(
        crate_name: &str,
        crate_id: u64,
        local_hash: u64,
        sym: &str,
        debug_path: &str,
        addend: u32,
        inline: InlineHint,
        linkage: Linkage,
    ) -> Vec<u8> {
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        let path_id = interns.intern_str(debug_path);
        let body = Body::Function(FnBody {
            item: fn_item_id(crate_id, local_hash),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: copy_local(1),
                            right: const_u32(addend),
                        },
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline,
                },
            },
        });
        let origins = make_origins(path_id, &body);
        let js_item = mires_object::item::JsItem::new_jir(
            JsName::new(sym.to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            linkage,
            debug_path.to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            crate_name,
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    }

    fn make_app_obj(math_sym: &str, util_sym: &str) -> Vec<u8> {
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        let entry_path = interns.intern_str("crate_app::main::entry");
        let math_link = interns.intern_str(math_sym);
        let util_link = interns.intern_str(util_sym);

        let body = Body::Function(FnBody {
            item: fn_item_id(1, 1),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_item_id(2, 1),
                            link_name: math_link,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![copy_local(1)],
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_item_id(3, 1),
                            link_name: util_link,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![copy_local(2)],
                        destination: Place {
                            local: LocalId(3),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        target: Some(BlockId(2)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(2),
                                right: copy_local(3),
                            },
                        },
                    }],
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let origins = make_origins(entry_path, &body);
        let js_item = mires_object::item::JsItem::new_jir(
            JsName::new("app_entry".to_owned()),
            ItemKind::Fn,
            BTreeSet::from([
                JsName::new(math_sym.to_owned()),
                JsName::new(util_sym.to_owned()),
            ]),
            Vec::new(),
            Linkage::exported(JsName::new("app_entry".to_owned())),
            "crate_app::main::entry".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            "crate_app",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "test fixture builder constructs an exported wrapper calling a single callee"
    )]
    fn make_caller_obj(
        crate_name: &str,
        crate_id: u64,
        local_hash: u64,
        sym: &str,
        debug_path: &str,
        callee_crate_id: u64,
        callee_local_hash: u64,
        callee_sym: &str,
    ) -> Vec<u8> {
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        let entry_path = interns.intern_str(debug_path);
        let callee_link = interns.intern_str(callee_sym);

        let body = Body::Function(FnBody {
            item: fn_item_id(crate_id, local_hash),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_item_id(callee_crate_id, callee_local_hash),
                            link_name: callee_link,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![copy_local(1)],
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let origins = make_origins(entry_path, &body);
        let js_item = mires_object::item::JsItem::new_jir(
            JsName::new(sym.to_owned()),
            ItemKind::Fn,
            BTreeSet::from([JsName::new(callee_sym.to_owned())]),
            Vec::new(),
            Linkage::exported(JsName::new(sym.to_owned())),
            debug_path.to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            crate_name,
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    }

    fn release_fast_opts(cache_dir: Option<PathBuf>) -> Opts {
        let mut raw = RawOpts::default();
        raw.apply_profile(Profile::ReleaseFast);
        raw.runtime = mires_object::opts::RuntimeMode::None;
        raw.cache_dir = cache_dir;
        let opts = raw.validate().expect("valid ReleaseFast opts");
        assert!(opts.use_thin_lto());
        opts
    }

    fn read_items_table(objs: &[&[u8]]) -> (BTreeMap<JsName, LinkItem>, Vec<JsName>) {
        let mut table = BTreeMap::new();
        let mut reachable = Vec::new();
        for bytes in objs {
            let read = read_object(bytes)
                .expect("read object")
                .expect("mires object");
            for item in read.items {
                reachable.push(item.name.clone());
                table.insert(item.name.clone(), item);
            }
        }
        (table, reachable)
    }

    #[test]
    fn thin_lto_cold_vs_warm_bit_identical_lazy_decode_and_selective_invalidation() {
        let dir = temp_dir("e2e");
        let cache_dir = dir.join("cache");

        // 5-crate graph:
        // - `crate_app::app_entry` (exported) calls `crate_math::math_add$h2` (`InlineHint::Always`)
        //   and `crate_util::util_bump$h3` (`InlineHint::Never`).
        // - `crate_other::other_entry` (exported) calls `crate_leaf::leaf_bump$h5` (`InlineHint::Never`),
        //   completely independent of `crate_util`.
        let app_bytes = make_app_obj("math_add$h2", "util_bump$h3");
        let math_bytes = make_add_const_obj(
            "crate_math",
            2,
            1,
            "math_add$h2",
            "crate_math::ops::add",
            7,
            InlineHint::Always,
            Linkage::internal(),
        );
        let util_v1_bytes = make_add_const_obj(
            "crate_util",
            3,
            1,
            "util_bump$h3",
            "crate_util::misc::bump",
            11,
            InlineHint::Never,
            Linkage::internal(),
        );
        let util_v2_bytes = make_add_const_obj(
            "crate_util",
            3,
            1,
            "util_bump$h3",
            "crate_util::misc::bump",
            42,
            InlineHint::Never,
            Linkage::internal(),
        );
        let leaf_bytes = make_add_const_obj(
            "crate_leaf",
            5,
            1,
            "leaf_bump$h5",
            "crate_leaf::ops::bump",
            99,
            InlineHint::Never,
            Linkage::internal(),
        );
        let other_bytes = make_caller_obj(
            "crate_other",
            4,
            1,
            "other_entry",
            "crate_other::api::entry",
            5,
            1,
            "leaf_bump$h5",
        );

        let app_o = dir.join("app.o");
        let math_o = dir.join("math.o");
        let util_o = dir.join("util.o");
        let other_o = dir.join("other.o");
        let leaf_o = dir.join("leaf.o");
        fs::write(&app_o, &app_bytes).expect("write app.o");
        fs::write(&math_o, &math_bytes).expect("write math.o");
        fs::write(&util_o, &util_v1_bytes).expect("write util.o");
        fs::write(&other_o, &other_bytes).expect("write other.o");
        fs::write(&leaf_o, &leaf_bytes).expect("write leaf.o");

        let link_to = |out_name: &str, cdir: Option<PathBuf>| -> String {
            let out_js = dir.join(out_name);
            let manifest = Manifest {
                version: MANIFEST_VERSION,
                crate_name: "crate_app".to_owned(),
                objects: vec![
                    app_o.clone(),
                    math_o.clone(),
                    util_o.clone(),
                    other_o.clone(),
                    leaf_o.clone(),
                ],
                sources: Vec::new(),
                crate_type: "cdylib".to_owned(),
                output: Some(out_js.clone()),
                rlibs: Vec::new(),
                opts: release_fast_opts(cdir),
            };
            assert_eq!(crate::link::run(&manifest), 0);
            fs::read_to_string(&out_js).expect("read linked js")
        };

        // 1. Cold build vs uncached build vs warm build must be 100% bit-identical.
        let uncached_js = link_to("uncached.js", None);
        let cold_js = link_to("cold.js", Some(cache_dir.clone()));
        let warm_js = link_to("warm.js", Some(cache_dir.clone()));
        assert_eq!(
            uncached_js, cold_js,
            "uncached ThinLTO != cold cached ThinLTO"
        );
        assert_eq!(cold_js, warm_js, "cold ThinLTO != warm cached ThinLTO");
        // Verify cross-crate inlining of `math_add$h2` fired (inlined `+ 7` into `app_entry`).
        assert!(
            !cold_js.contains("math_add$h2("),
            "expected math_add$h2 to be inlined into app_entry:\n{cold_js}"
        );
        assert!(
            cold_js.contains("util_bump$h3("),
            "expected InlineHint::Never util_bump$h3 to remain a direct call:\n{cold_js}"
        );

        // 2. On warm hit via `lane::run`, ALL untouched internal partitions stay UNDECODED!
        let dcx = Sink::new();
        let (mut warm_table, warm_reach) = read_items_table(&[
            &app_bytes,
            &math_bytes,
            &util_v1_bytes,
            &other_bytes,
            &leaf_bytes,
        ]);
        let warm_opts = release_fast_opts(Some(cache_dir.clone()));
        let warm_run = crate::link::compile::run(&dcx, &mut warm_table, &warm_reach, &warm_opts);
        assert_eq!(dcx.errors(), 0);
        assert_eq!(warm_run.witnesses_failed(), 0);
        for sym in ["math_add$h2", "util_bump$h3", "leaf_bump$h5"] {
            assert!(
                warm_table[&JsName::new(sym.to_owned())]
                    .jir
                    .body()
                    .is_none(),
                "warm HIT internal item `{sym}` must stay undecoded"
            );
        }

        // 3. Edit ONLY `crate_util` (11 -> 42):
        //    - `crate_util` misses and decodes;
        //    - `crate_leaf` (unrelated internal crate) stays a cache HIT and remains UNDECODED;
        //    - Final linked JS is 100% bit-identical to a fresh cold build of v2!
        let dcx2 = Sink::new();
        let (mut edit_table, edit_reach) = read_items_table(&[
            &app_bytes,
            &math_bytes,
            &util_v2_bytes,
            &other_bytes,
            &leaf_bytes,
        ]);
        let edit_run = crate::link::compile::run(&dcx2, &mut edit_table, &edit_reach, &warm_opts);
        assert_eq!(dcx2.errors(), 0);
        assert_eq!(edit_run.witnesses_failed(), 0);
        assert!(
            edit_table[&JsName::new("util_bump$h3".to_owned())]
                .jir
                .body()
                .is_some(),
            "edited crate_util must miss and decode"
        );
        assert!(
            edit_table[&JsName::new("leaf_bump$h5".to_owned())]
                .jir
                .body()
                .is_none(),
            "unrelated crate_leaf must stay a cache HIT and remain undecoded"
        );

        fs::write(&util_o, &util_v2_bytes).expect("write util v2");
        let warm_v2_js = link_to("warm_v2.js", Some(cache_dir));
        let fresh_v2_cache = dir.join("fresh_v2_cache");
        let cold_v2_js = link_to("cold_v2.js", Some(fresh_v2_cache));
        assert_eq!(
            warm_v2_js, cold_v2_js,
            "warm incremental v2 JS must be bit-identical to cold v2 JS"
        );
        assert_ne!(
            warm_v2_js, cold_js,
            "edited util constant must update output JS"
        );

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    #[test]
    fn thin_lto_es2018_bigint_hoisting_cold_equals_warm() {
        let dir = temp_dir("es2018_bigint");
        let cache_dir = dir.join("cache");

        let u128_ty = TypeId(1);
        let u128_desc = TypeDescriptor {
            id: u128_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W128,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(16).expect("non-zero")),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: IntWidth::W128,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: u128_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        };
        let mut interns = Interns::new();
        interns.intern_type(u128_desc);
        let path_id = interns.intern_str("crate_big::math::add_big");
        let body = Body::Function(FnBody {
            item: fn_item_id(10, 1),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: u128_ty,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: u128_ty,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: u128_ty,
                        },
                        value: Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: Operand {
                                kind: OperandKind::Copy(Place {
                                    local: LocalId(1),
                                    projection: Vec::new(),
                                    ty: u128_ty,
                                }),
                                ty: u128_ty,
                            },
                            right: Operand {
                                kind: OperandKind::Constant(Constant::Scalar {
                                    bits: 1_000_000_000_000_000_000_000_007u128,
                                    bytes: 16,
                                }),
                                ty: u128_ty,
                            },
                        },
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![u128_ty],
                result: u128_ty,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let origins = make_origins(path_id, &body);
        let js_item = mires_object::item::JsItem::new_jir(
            JsName::new("big_entry".to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(JsName::new("big_entry".to_owned())),
            "crate_big::math::add_big".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        );
        let big_bytes = write_object(
            &[js_item],
            "crate_big",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        let sibling_v1 = make_add_const_obj(
            "crate_sib",
            11,
            1,
            "sib_entry",
            "crate_sib::api::bump",
            3,
            InlineHint::Never,
            Linkage::exported(JsName::new("sib_entry".to_owned())),
        );
        let sibling_v2 = make_add_const_obj(
            "crate_sib",
            11,
            1,
            "sib_entry",
            "crate_sib::api::bump",
            9,
            InlineHint::Never,
            Linkage::exported(JsName::new("sib_entry".to_owned())),
        );

        let big_o = dir.join("big.o");
        let sib_o = dir.join("sib.o");
        fs::write(&big_o, &big_bytes).expect("write big.o");
        fs::write(&sib_o, &sibling_v1).expect("write sib.o");

        let link_to =
            |out_name: &str, cdir: Option<PathBuf>, target: crate::opts::EcmaTarget| -> String {
                let out_js = dir.join(out_name);
                let mut opts = release_fast_opts(cdir);
                opts.ecma_target = target;
                let manifest = Manifest {
                    version: MANIFEST_VERSION,
                    crate_name: "crate_big".to_owned(),
                    objects: vec![big_o.clone(), sib_o.clone()],
                    sources: Vec::new(),
                    crate_type: "cdylib".to_owned(),
                    output: Some(out_js.clone()),
                    rlibs: Vec::new(),
                    opts,
                };
                assert_eq!(crate::link::run(&manifest), 0);
                fs::read_to_string(&out_js).expect("read linked js")
            };

        // Default `release-fast` targets ES2020 and emits native BigInt literals directly.
        let default_es2020_js = link_to("default_es2020.js", None, crate::opts::EcmaTarget::Es2020);
        assert!(
            default_es2020_js.contains("1000000000000000000000007n"),
            "ES2020 output should emit native BigInt literal:\n{default_es2020_js}"
        );

        let uncached_js = link_to("uncached.js", None, crate::opts::EcmaTarget::Es2018);
        let cold_js = link_to(
            "cold.js",
            Some(cache_dir.clone()),
            crate::opts::EcmaTarget::Es2018,
        );
        let warm_js = link_to(
            "warm.js",
            Some(cache_dir.clone()),
            crate::opts::EcmaTarget::Es2018,
        );
        assert_eq!(uncached_js, cold_js, "ES2018 BigInt uncached != cold");
        assert_eq!(cold_js, warm_js, "ES2018 BigInt cold != warm");
        assert!(
            cold_js.contains("BigInt("),
            "expected ES2018 hoisted BigInt binding:\n{cold_js}"
        );
        assert!(
            !cold_js.contains("1000000000000000000000007n"),
            "ES2018 output must not contain raw BigInt literal:\n{cold_js}"
        );

        // Edit sibling crate so `crate_big` is a cache HIT while `crate_sib` is a cache MISS;
        // `crate_big`'s hoisted ES2018 BigInt constants must still splice cleanly!
        fs::write(&sib_o, &sibling_v2).expect("write sib v2");
        let warm_v2_js = link_to(
            "warm_v2.js",
            Some(cache_dir),
            crate::opts::EcmaTarget::Es2018,
        );
        let cold_v2_js = link_to(
            "cold_v2.js",
            Some(dir.join("fresh_v2")),
            crate::opts::EcmaTarget::Es2018,
        );
        assert_eq!(
            warm_v2_js, cold_v2_js,
            "ES2018 BigInt warm HIT + sibling MISS != fresh cold v2"
        );

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end ThinLTO test covering NullNiche, SentinelNiche, IntTag, Newtype, and PodFlat across cold/warm/edit builds"
    )]
    fn thin_lto_enum_repr_and_pod_flat_end_to_end_cold_warm_and_unrelated_edit() {
        use mires_object::jir::semantic::{AggregateKind, Projection};
        use mires_object::jir::types::{
            AdtKind, AdtMeta, BoundaryKind, EnumTagLayout, FieldDescriptor, FieldKey,
            VariantDescriptor, WireEnumRepr,
        };

        const U8: TypeId = TypeId(11);
        const OPT_U32: TypeId = TypeId(20);
        const OPT_OPT_U32: TypeId = TypeId(21);
        const TWO_ENUM: TypeId = TypeId(22);
        const NEWTYPE_U32: TypeId = TypeId(23);
        const POD_BYTES8: TypeId = TypeId(24);

        let dir = temp_dir("enum_pod_e2e");
        let cache_dir = dir.join("cache");

        // Build `crate_repr`:
        // - Exported `repr_entry(x: u32) -> u32` calls internal `repr_work$h1(x)`.
        // - `repr_work$h1(x: u32) -> u32` exercises `Newtype`, `NullNiche`, `SentinelNiche`,
        //   `IntTag`, and `PodFlat` in real JIR-S statements/terminators so specialization,
        //   `PodFlatPlan` lowering (`Uint8Array`), and Stage 3 `$sn` sentinel emission all run.
        let repr_bytes = {
            let mut interns = Interns::new();
            interns.intern_type(u32_desc());
            interns.intern_type(TypeDescriptor {
                id: U8,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                layout: LayoutFacts::sized(1, NonZeroU64::new(1).expect("non-zero")),
                js: JsFacts {
                    int: Some(IntFacts {
                        signed: false,
                        width: IntWidth::W8,
                    }),
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: U8,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            });

            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let s_a = interns.intern_str("A");
            let s_b = interns.intern_str("B");
            let s_f0 = interns.intern_str("0");
            let s_wrap = interns.intern_str("Wrap");
            let s_b8 = interns.intern_str("Bytes8");

            let mk_opt = |id: TypeId, def_hash: u64, payload: TypeId| TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 21,
                        local_hash: def_hash,
                    },
                    args: vec![payload],
                    kind: AdtKind::Enum {
                        variants: vec![
                            VariantDescriptor {
                                name: s_none,
                                fields: Vec::new(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: s_some,
                                fields: vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: payload,
                                    offset: 4,
                                }],
                                logical_discr: 1,
                            },
                        ],
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                    },
                    meta: AdtMeta {
                        boundary_kind: BoundaryKind::None,
                        ..AdtMeta::default()
                    },
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: true,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: Some(WireEnumRepr::Tag { fieldless: false }),
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            };
            interns.intern_type(mk_opt(OPT_U32, 200, U32));
            interns.intern_type(mk_opt(OPT_OPT_U32, 201, OPT_U32));
            interns.intern_type(TypeDescriptor {
                id: TWO_ENUM,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 21,
                        local_hash: 202,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Enum {
                        variants: vec![
                            VariantDescriptor {
                                name: s_a,
                                fields: vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: U32,
                                    offset: 4,
                                }],
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: s_b,
                                fields: vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: U32,
                                    offset: 4,
                                }],
                                logical_discr: 1,
                            },
                        ],
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: true,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: TWO_ENUM,
                    unsized_tail: None,
                    enum_repr: Some(WireEnumRepr::Tag { fieldless: false }),
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            });

            let wrap_fields = vec![FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: U32,
                offset: 0,
            }];
            interns.intern_type(TypeDescriptor {
                id: NEWTYPE_U32,
                name: Some(s_wrap),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 21,
                        local_hash: 203,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: s_wrap,
                        fields: wrap_fields.clone(),
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: NEWTYPE_U32,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: wrap_fields,
                },
            });

            let mut b8_fields = Vec::with_capacity(8);
            for i in 0..8u64 {
                let fname = interns.intern_str(&format!("b{i}"));
                b8_fields.push(FieldDescriptor {
                    key: FieldKey::Name(fname),
                    ty: U8,
                    offset: i,
                });
            }
            interns.intern_type(TypeDescriptor {
                id: POD_BYTES8,
                name: Some(s_b8),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 21,
                        local_hash: 204,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: s_b8,
                        fields: b8_fields.clone(),
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(1).expect("non-zero")),
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: POD_BYTES8,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: b8_fields,
                },
            });

            // Helper `repr_work$h1(x: u32) -> u32`:
            // - Builds `Wrap(x)`, extracts `w.0`.
            // - Builds `opt = Some(w.0)` (NullNiche), reads payload.
            // - Builds `outer = None` or `Some(opt)` depending on `x` (SentinelNiche -> `$sn`),
            //   switches on `Discriminant(outer)` so `$sn` is live and retained!
            // - Builds `two = A(x)` (IntTag) and `pod = Bytes8 { 0..7 }` (PodFlat -> `Uint8Array`),
            //   reads `pod.b3` + `two.0`.
            let work_path = interns.intern_str("crate_repr::ops::repr_work");
            let work_body = Body::Function(FnBody {
                item: fn_item_id(21, 2),
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    }, // 0
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    }, // 1: x
                    Local {
                        role: LocalRole::Temporary,
                        ty: NEWTYPE_U32,
                    }, // 2: wrap
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    }, // 3: unwrapped
                    Local {
                        role: LocalRole::Temporary,
                        ty: OPT_U32,
                    }, // 4: opt
                    Local {
                        role: LocalRole::Temporary,
                        ty: OPT_OPT_U32,
                    }, // 5: outer (SentinelNiche)
                    Local {
                        role: LocalRole::Temporary,
                        ty: U8,
                    }, // 6: discr
                    Local {
                        role: LocalRole::Temporary,
                        ty: TWO_ENUM,
                    }, // 7: two (IntTag)
                    Local {
                        role: LocalRole::Temporary,
                        ty: POD_BYTES8,
                    }, // 8: pod (PodFlat)
                    Local {
                        role: LocalRole::Temporary,
                        ty: U8,
                    }, // 9: byte
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    }, // 10: byte_u32
                ]),
                blocks: IndexVec::from(vec![
                    // bb0: switch on x: 0 -> bb1 (outer = None -> $sn), otherwise -> bb2 (outer = Some(Some(x)))
                    BasicBlock {
                        cleanup: false,
                        statements: vec![
                            Statement {
                                kind: StatementKind::Assign {
                                    destination: Place {
                                        local: LocalId(2),
                                        projection: Vec::new(),
                                        ty: NEWTYPE_U32,
                                    },
                                    value: Rvalue::Aggregate {
                                        kind: AggregateKind::Adt {
                                            definition: DefinitionId {
                                                crate_id: 21,
                                                local_hash: 203,
                                            },
                                            variant: 0,
                                            active_field: None,
                                        },
                                        result: NEWTYPE_U32,
                                        operands: vec![copy_local(1)],
                                    },
                                },
                            },
                            Statement {
                                kind: StatementKind::Assign {
                                    destination: Place {
                                        local: LocalId(3),
                                        projection: Vec::new(),
                                        ty: U32,
                                    },
                                    value: Rvalue::Use(Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(2),
                                            projection: vec![Projection::Field {
                                                field: 0,
                                                ty: U32,
                                            }],
                                            ty: U32,
                                        }),
                                        ty: U32,
                                    }),
                                },
                            },
                            Statement {
                                kind: StatementKind::Assign {
                                    destination: Place {
                                        local: LocalId(4),
                                        projection: Vec::new(),
                                        ty: OPT_U32,
                                    },
                                    value: Rvalue::Aggregate {
                                        kind: AggregateKind::Adt {
                                            definition: DefinitionId {
                                                crate_id: 21,
                                                local_hash: 200,
                                            },
                                            variant: 1,
                                            active_field: None,
                                        },
                                        result: OPT_U32,
                                        operands: vec![copy_local(3)],
                                    },
                                },
                            },
                        ],
                        terminator: Terminator::Switch {
                            discriminant: copy_local(1),
                            targets: vec![(0, BlockId(1))],
                            otherwise: BlockId(2),
                        },
                    },
                    // bb1: outer = None ($sn)
                    BasicBlock {
                        cleanup: false,
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(5),
                                    projection: Vec::new(),
                                    ty: OPT_OPT_U32,
                                },
                                value: Rvalue::Aggregate {
                                    kind: AggregateKind::Adt {
                                        definition: DefinitionId {
                                            crate_id: 21,
                                            local_hash: 201,
                                        },
                                        variant: 0,
                                        active_field: None,
                                    },
                                    result: OPT_OPT_U32,
                                    operands: Vec::new(),
                                },
                            },
                        }],
                        terminator: Terminator::Goto(BlockId(3)),
                    },
                    // bb2: outer = Some(opt)
                    BasicBlock {
                        cleanup: false,
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(5),
                                    projection: Vec::new(),
                                    ty: OPT_OPT_U32,
                                },
                                value: Rvalue::Aggregate {
                                    kind: AggregateKind::Adt {
                                        definition: DefinitionId {
                                            crate_id: 21,
                                            local_hash: 201,
                                        },
                                        variant: 1,
                                        active_field: None,
                                    },
                                    result: OPT_OPT_U32,
                                    operands: vec![Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(4),
                                            projection: Vec::new(),
                                            ty: OPT_U32,
                                        }),
                                        ty: OPT_U32,
                                    }],
                                },
                            },
                        }],
                        terminator: Terminator::Goto(BlockId(3)),
                    },
                    // bb3: check Discriminant(outer) and also construct IntTag + PodFlat
                    BasicBlock {
                        cleanup: false,
                        statements: vec![
                            Statement {
                                kind: StatementKind::Assign {
                                    destination: Place {
                                        local: LocalId(6),
                                        projection: Vec::new(),
                                        ty: U8,
                                    },
                                    value: Rvalue::Discriminant(Place {
                                        local: LocalId(5),
                                        projection: Vec::new(),
                                        ty: OPT_OPT_U32,
                                    }),
                                },
                            },
                            Statement {
                                kind: StatementKind::Assign {
                                    destination: Place {
                                        local: LocalId(7),
                                        projection: Vec::new(),
                                        ty: TWO_ENUM,
                                    },
                                    value: Rvalue::Aggregate {
                                        kind: AggregateKind::Adt {
                                            definition: DefinitionId {
                                                crate_id: 21,
                                                local_hash: 202,
                                            },
                                            variant: 0,
                                            active_field: None,
                                        },
                                        result: TWO_ENUM,
                                        operands: vec![copy_local(1)],
                                    },
                                },
                            },
                            Statement {
                                kind: StatementKind::Assign {
                                    destination: Place {
                                        local: LocalId(8),
                                        projection: Vec::new(),
                                        ty: POD_BYTES8,
                                    },
                                    value: Rvalue::Aggregate {
                                        kind: AggregateKind::Adt {
                                            definition: DefinitionId {
                                                crate_id: 21,
                                                local_hash: 204,
                                            },
                                            variant: 0,
                                            active_field: None,
                                        },
                                        result: POD_BYTES8,
                                        operands: (0..8u128)
                                            .map(|i| Operand {
                                                kind: OperandKind::Constant(Constant::Scalar {
                                                    bits: i + 1,
                                                    bytes: 1,
                                                }),
                                                ty: U8,
                                            })
                                            .collect(),
                                    },
                                },
                            },
                            Statement {
                                kind: StatementKind::Assign {
                                    destination: Place {
                                        local: LocalId(9),
                                        projection: Vec::new(),
                                        ty: U8,
                                    },
                                    value: Rvalue::Use(Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(8),
                                            projection: vec![Projection::Field {
                                                field: 3,
                                                ty: U8,
                                            }],
                                            ty: U8,
                                        }),
                                        ty: U8,
                                    }),
                                },
                            },
                            Statement {
                                kind: StatementKind::Assign {
                                    destination: Place {
                                        local: LocalId(10),
                                        projection: Vec::new(),
                                        ty: U32,
                                    },
                                    value: Rvalue::Cast {
                                        kind: mires_object::jir::semantic::CastKind::IntToInt,
                                        value: Operand {
                                            kind: OperandKind::Copy(Place {
                                                local: LocalId(9),
                                                projection: Vec::new(),
                                                ty: U8,
                                            }),
                                            ty: U8,
                                        },
                                        result: U32,
                                    },
                                },
                            },
                        ],
                        terminator: Terminator::Switch {
                            discriminant: Operand {
                                kind: OperandKind::Copy(Place {
                                    local: LocalId(6),
                                    projection: Vec::new(),
                                    ty: U8,
                                }),
                                ty: U8,
                            },
                            targets: vec![(0, BlockId(4))],
                            otherwise: BlockId(5),
                        },
                    },
                    // bb4: None branch -> return byte_u32
                    BasicBlock {
                        cleanup: false,
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Use(copy_local(10)),
                            },
                        }],
                        terminator: Terminator::Return,
                    },
                    // bb5: Some branch -> return two.0 + byte_u32
                    BasicBlock {
                        cleanup: false,
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(7),
                                            projection: vec![
                                                Projection::Downcast { variant: 0 },
                                                Projection::Field { field: 0, ty: U32 },
                                            ],
                                            ty: U32,
                                        }),
                                        ty: U32,
                                    },
                                    right: copy_local(10),
                                },
                            },
                        }],
                        terminator: Terminator::Return,
                    },
                ]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Never,
                    },
                },
            });
            let work_origins = make_origins(work_path, &work_body);

            let entry_path = interns.intern_str("crate_repr::ops::repr_entry");
            let work_link = interns.intern_str("repr_work$h1");
            let entry_body = Body::Function(FnBody {
                item: fn_item_id(21, 1),
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                ]),
                blocks: IndexVec::from(vec![
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(DirectItemRef {
                                item: fn_item_id(21, 2),
                                link_name: work_link,
                            }),
                            semantic: CallSemantic::Ordinary,
                            arguments: vec![copy_local(1)],
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            target: Some(BlockId(1)),
                            unwind: Unwind::Unreachable,
                            track_caller: CallerLocation::None,
                        }),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Return,
                    },
                ]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Never,
                    },
                },
            });
            let entry_origins = make_origins(entry_path, &entry_body);

            let work_item = mires_object::item::JsItem::new_jir(
                JsName::new("repr_work$h1".to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::internal(),
                "crate_repr::ops::repr_work".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem {
                    body: work_body,
                    origins: work_origins,
                }),
            );
            let entry_item = mires_object::item::JsItem::new_jir(
                JsName::new("repr_entry".to_owned()),
                ItemKind::Fn,
                BTreeSet::from([JsName::new("repr_work$h1".to_owned())]),
                Vec::new(),
                Linkage::exported(JsName::new("repr_entry".to_owned())),
                "crate_repr::ops::repr_entry".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem {
                    body: entry_body,
                    origins: entry_origins,
                }),
            );
            write_object(
                &[entry_item, work_item],
                "crate_repr",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let other_v1 = make_add_const_obj(
            "crate_other",
            22,
            1,
            "other_entry",
            "crate_other::api::bump",
            3,
            InlineHint::Never,
            Linkage::exported(JsName::new("other_entry".to_owned())),
        );
        let other_v2 = make_add_const_obj(
            "crate_other",
            22,
            1,
            "other_entry",
            "crate_other::api::bump",
            17,
            InlineHint::Never,
            Linkage::exported(JsName::new("other_entry".to_owned())),
        );

        let repr_o = dir.join("repr.o");
        let other_o = dir.join("other.o");
        fs::write(&repr_o, &repr_bytes).expect("write repr.o");
        fs::write(&other_o, &other_v1).expect("write other.o");

        let link_to = |out_name: &str, cdir: Option<PathBuf>| -> String {
            let out_js = dir.join(out_name);
            let manifest = Manifest {
                version: MANIFEST_VERSION,
                crate_name: "crate_repr".to_owned(),
                objects: vec![repr_o.clone(), other_o.clone()],
                sources: Vec::new(),
                crate_type: "cdylib".to_owned(),
                output: Some(out_js.clone()),
                rlibs: Vec::new(),
                opts: release_fast_opts(cdir),
            };
            assert_eq!(crate::link::run(&manifest), 0);
            fs::read_to_string(&out_js).expect("read linked js")
        };

        let uncached_js = link_to("uncached.js", None);
        let cold_js = link_to("cold.js", Some(cache_dir.clone()));
        let warm_js = link_to("warm.js", Some(cache_dir.clone()));
        assert_eq!(uncached_js, cold_js, "enum/pod uncached != cold");
        assert_eq!(cold_js, warm_js, "enum/pod cold != warm");
        assert!(
            cold_js.contains("$sn"),
            "expected SentinelNiche `$sn` sentinel in emitted JS:\n{cold_js}"
        );

        // Verify via `lane::run` that warm build hits BOTH `repr/` and `parts/` caches with ZERO decoding.
        let dcx_warm = Sink::new();
        let (mut warm_table, warm_reach) = read_items_table(&[&repr_bytes, &other_v1]);
        let warm_run = crate::link::compile::run(
            &dcx_warm,
            &mut warm_table,
            &warm_reach,
            &release_fast_opts(Some(cache_dir.clone())),
        );
        assert_eq!(dcx_warm.errors(), 0);
        assert_eq!(warm_run.witnesses_failed(), 0);
        assert_eq!(warm_run.declined_count(), 0);
        assert!(
            warm_table.contains_key("$sn"),
            "Stage 3 splice must install `$sn` sentinel item even on 100%-warm hit"
        );
        assert!(
            warm_table["repr_work$h1"].jir.body().is_none(),
            "warm ThinLTO hit must keep internal item `repr_work$h1` undecoded (both repr/ and parts/ cached)"
        );

        // Edit unrelated `crate_other` -> v2: `crate_repr` MUST stay undecoded (repr/ + parts/ hit!)
        // and final JS MUST match fresh cold v2 bit-for-bit!
        fs::write(&other_o, &other_v2).expect("write other v2");
        let dcx_v2 = Sink::new();
        let (mut v2_table, v2_reach) = read_items_table(&[&repr_bytes, &other_v2]);
        let v2_run = crate::link::compile::run(
            &dcx_v2,
            &mut v2_table,
            &v2_reach,
            &release_fast_opts(Some(cache_dir.clone())),
        );
        assert_eq!(dcx_v2.errors(), 0);
        assert_eq!(v2_run.witnesses_failed(), 0);
        assert_eq!(v2_run.declined_count(), 0);
        assert!(
            v2_table["repr_work$h1"].jir.body().is_none(),
            "unrelated edit must hit both repr/ and parts/ caches for untouched internal `repr_work$h1`"
        );
        assert!(
            v2_table.contains_key("$sn"),
            "Stage 3 splice must retain `$sn` sentinel item when `crate_repr` is a cache HIT"
        );
        assert!(
            v2_table["other_entry"].jir.body().is_some(),
            "edited crate_other must be decoded and re-lowered"
        );

        let warm_v2_js = link_to("warm_v2.js", Some(cache_dir));
        let cold_v2_js = link_to("cold_v2.js", Some(dir.join("fresh_v2")));
        assert_eq!(
            warm_v2_js, cold_v2_js,
            "enum/pod warm HIT + unrelated sibling MISS != fresh cold v2"
        );

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds a two-crate JIR-S fixture to test end-to-end Stage 1 precise fat_str and warm caching"
    )]
    fn thin_lto_stage1_precise_fat_str_end_to_end() {
        use mires_object::jir::semantic::{CastKind, RawPointerKind};
        use mires_object::jir::types::PointerForm;

        const U8: TypeId = TypeId(11);
        const USIZE: TypeId = TypeId(12);
        const PTR_U8: TypeId = TypeId(13);

        let dir = temp_dir("precise_fat_str");
        let cache_dir = dir.join("cache");

        // Non-std internal function `byte_ptr_addr$h1` with syntactic `HAS_STR_PROV_SINK`
        // (`&raw const local_u8 as usize`) that never observes `&str` provenance, called by
        // exported root `user_entry`.
        let sink_bytes = {
            let mut interns = Interns::new();
            interns.intern_type(TypeDescriptor {
                id: U8,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                layout: LayoutFacts::sized(1, NonZeroU64::new(1).expect("non-zero")),
                js: JsFacts {
                    int: Some(IntFacts {
                        signed: false,
                        width: IntWidth::W8,
                    }),
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: U8,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
            interns.intern_type(TypeDescriptor {
                id: USIZE,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    int: Some(IntFacts {
                        signed: false,
                        width: IntWidth::W32,
                    }),
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: USIZE,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
            interns.intern_type(TypeDescriptor {
                id: PTR_U8,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: U8,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: PTR_U8,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: Some(PointerForm::Slot),
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
            let path = interns.intern_str("crate_user::ops::byte_ptr_addr");
            let body = Body::Function(FnBody {
                item: fn_item_id(31, 1),
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: USIZE,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: U8,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: PTR_U8,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(1),
                                    projection: Vec::new(),
                                    ty: U8,
                                },
                                value: Rvalue::Use(Operand {
                                    kind: OperandKind::Constant(Constant::Scalar {
                                        bits: 5,
                                        bytes: 1,
                                    }),
                                    ty: U8,
                                }),
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(2),
                                    projection: Vec::new(),
                                    ty: PTR_U8,
                                },
                                value: Rvalue::RawPointer {
                                    kind: RawPointerKind::Const,
                                    place: Place {
                                        local: LocalId(1),
                                        projection: Vec::new(),
                                        ty: U8,
                                    },
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: USIZE,
                                },
                                value: Rvalue::Cast {
                                    kind: CastKind::PointerExposeProvenance,
                                    value: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(2),
                                            projection: Vec::new(),
                                            ty: PTR_U8,
                                        }),
                                        ty: PTR_U8,
                                    },
                                    result: USIZE,
                                },
                            },
                        },
                    ],
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: USIZE,
                    abi: AbiSignature {
                        parameters: 0,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Never,
                    },
                },
            });
            let origins = make_origins(path, &body);
            let item = mires_object::item::JsItem::new_jir(
                JsName::new("byte_ptr_addr$h1".to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::internal(),
                "crate_user::ops::byte_ptr_addr".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[item],
                "crate_user",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };
        let entry_bytes = {
            let mut interns = Interns::new();
            interns.intern_type(TypeDescriptor {
                id: USIZE,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    int: Some(IntFacts {
                        signed: false,
                        width: IntWidth::W32,
                    }),
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: USIZE,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
            let path = interns.intern_str("crate_entry::api::user_entry");
            let sink_link = interns.intern_str("byte_ptr_addr$h1");
            let body = Body::Function(FnBody {
                item: fn_item_id(32, 1),
                locals: IndexVec::from(vec![Local {
                    role: LocalRole::Return,
                    ty: USIZE,
                }]),
                blocks: IndexVec::from(vec![
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(DirectItemRef {
                                item: fn_item_id(31, 1),
                                link_name: sink_link,
                            }),
                            semantic: CallSemantic::Ordinary,
                            arguments: Vec::new(),
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: USIZE,
                            },
                            target: Some(BlockId(1)),
                            unwind: Unwind::Unreachable,
                            track_caller: CallerLocation::None,
                        }),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Return,
                    },
                ]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: USIZE,
                    abi: AbiSignature::default(),
                },
            });
            let origins = make_origins(path, &body);
            let sym = JsName::new("user_entry".to_owned());
            let item = mires_object::item::JsItem::new_jir(
                sym.clone(),
                ItemKind::Fn,
                BTreeSet::from([JsName::new("byte_ptr_addr$h1".to_owned())]),
                Vec::new(),
                Linkage::exported(sym),
                "crate_entry::api::user_entry".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[item],
                "crate_entry",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let opts = release_fast_opts(Some(cache_dir));

        let dcx_cold = Sink::new();
        let (mut cold_table, reach) = read_items_table(&[&entry_bytes, &sink_bytes]);
        let cold_run = crate::link::compile::run(&dcx_cold, &mut cold_table, &reach, &opts);
        assert_eq!(dcx_cold.errors(), 0);
        assert_eq!(cold_run.witnesses_failed(), 0);
        assert!(
            !cold_run.fat_str(),
            "ThinLTO Stage 1 must prove fat_str=false on non-&str syntactic sink"
        );

        let dcx_warm = Sink::new();
        let (mut warm_table, warm_reach) = read_items_table(&[&entry_bytes, &sink_bytes]);
        let warm_run = crate::link::compile::run(&dcx_warm, &mut warm_table, &warm_reach, &opts);
        assert_eq!(dcx_warm.errors(), 0);
        assert!(!warm_run.fat_str());
        assert!(
            warm_table["byte_ptr_addr$h1"].jir.body().is_none(),
            "warm ThinLTO build must hit strprov hint, repr/, and parts/ without decoding internal sink"
        );

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    const ABI_BOOL: TypeId = TypeId(40);
    const ABI_PAIR: TypeId = TypeId(41);
    const ABI_RES: TypeId = TypeId(42);
    const ABI_RES_DEF: DefinitionId = DefinitionId {
        crate_id: 41,
        local_hash: 900,
    };

    fn make_abi_test_interns() -> Interns {
        use mires_object::jir::types::{
            AdtKind, AdtMeta, DropKind, EnumTagLayout, FieldDescriptor, FieldKey,
            VariantDescriptor, WireEnumRepr,
        };
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        interns.intern_type(TypeDescriptor {
            id: ABI_BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).expect("non-zero")),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ABI_BOOL,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.intern_type(TypeDescriptor {
            id: ABI_PAIR,
            name: None,
            kind: TypeKind::Tuple(vec![U32, U32]),
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ABI_PAIR,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U32,
                        offset: 4,
                    },
                ],
            },
        });
        let ok_name = interns.intern_str("Ok");
        let err_name = interns.intern_str("Err");
        let f0_name = interns.intern_str("0");
        interns.intern_type(TypeDescriptor {
            id: ABI_RES,
            name: None,
            kind: TypeKind::Adt {
                def: ABI_RES_DEF,
                args: vec![U32, U32],
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: ok_name,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: U32,
                                offset: 4,
                            }],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: err_name,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: U32,
                                offset: 4,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: Some(0),
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero"))
                .with_drop(DropKind::Structural),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ABI_RES,
                unsized_tail: None,
                enum_repr: Some(WireEnumRepr::Tag { fieldless: false }),
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns
    }

    fn make_pair_swap_fn_body(item: ItemId, addend: u32) -> Body {
        use mires_object::jir::semantic::{AggregateKind, Projection};
        let field = |local: u32, idx: u32| Operand {
            kind: OperandKind::Copy(Place {
                local: LocalId(local),
                projection: vec![Projection::Field {
                    field: idx,
                    ty: U32,
                }],
                ty: U32,
            }),
            ty: U32,
        };
        Body::Function(FnBody {
            item,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: ABI_PAIR,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: ABI_PAIR,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: field(1, 1),
                                right: const_u32(addend),
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(3),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: field(1, 0),
                                right: const_u32(1),
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: ABI_PAIR,
                            },
                            value: Rvalue::Aggregate {
                                kind: AggregateKind::Tuple,
                                result: ABI_PAIR,
                                operands: vec![copy_local(2), copy_local(3)],
                            },
                        },
                    },
                ],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![ABI_PAIR],
                result: ABI_PAIR,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        })
    }

    fn make_sentinel_try_fn_body(item: ItemId) -> Body {
        use mires_object::jir::semantic::AggregateKind;
        Body::Function(FnBody {
            item,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: ABI_RES,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: ABI_BOOL,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: ABI_BOOL,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Lt,
                                left: copy_local(1),
                                right: const_u32(100),
                            },
                        },
                    }],
                    terminator: Terminator::Switch {
                        discriminant: Operand {
                            kind: OperandKind::Copy(Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: ABI_BOOL,
                            }),
                            ty: ABI_BOOL,
                        },
                        targets: vec![(0, BlockId(2))],
                        otherwise: BlockId(1),
                    },
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(3),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy_local(1),
                                    right: const_u32(5),
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: ABI_RES,
                                },
                                value: Rvalue::Aggregate {
                                    kind: AggregateKind::Adt {
                                        definition: ABI_RES_DEF,
                                        variant: 0,
                                        active_field: None,
                                    },
                                    result: ABI_RES,
                                    operands: vec![copy_local(3)],
                                },
                            },
                        },
                    ],
                    terminator: Terminator::Return,
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: ABI_RES,
                            },
                            value: Rvalue::Aggregate {
                                kind: AggregateKind::Adt {
                                    definition: ABI_RES_DEF,
                                    variant: 1,
                                    active_field: None,
                                },
                                result: ABI_RES,
                                operands: vec![copy_local(1)],
                            },
                        },
                    }],
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: ABI_RES,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "builds a multi-function JIR fixture for partition-local ABI flat end-to-end testing"
    )]
    fn make_abi_crate_a_obj() -> Vec<u8> {
        use mires_object::jir::semantic::{AggregateKind, Projection};
        let mut interns = make_abi_test_interns();
        let local_path = interns.intern_str("crate_abi_a::ops::local_pair_swap");
        let shared_path = interns.intern_str("crate_abi_a::ops::shared_pair_swap");
        let try_path = interns.intern_str("crate_abi_a::ops::local_try");
        let entry_path = interns.intern_str("crate_abi_a::ops::entry_a");
        let local_link = interns.intern_str("local_pair_swap$h1");
        let shared_link = interns.intern_str("shared_pair_swap$h1");
        let try_link = interns.intern_str("local_try$h1");

        let local_id = fn_item_id(41, 1);
        let shared_id = fn_item_id(41, 2);
        let try_id = fn_item_id(41, 3);
        let entry_id = fn_item_id(41, 4);

        let local_body = make_pair_swap_fn_body(local_id, 2);
        let shared_body = make_pair_swap_fn_body(shared_id, 3);
        let try_body = make_sentinel_try_fn_body(try_id);

        // `entry_a(n: u32, a: u32, b: u32) -> u32`: loops `i = 0..n` calling `local_pair_swap$h1`,
        // `shared_pair_swap$h1`, and `local_try$h1` and reading their fields so all three are hot
        // and pass `LocalAbiScreener`.
        let field = |local: u32, idx: u32| Operand {
            kind: OperandKind::Copy(Place {
                local: LocalId(local),
                projection: vec![Projection::Field {
                    field: idx,
                    ty: U32,
                }],
                ty: U32,
            }),
            ty: U32,
        };
        let variant_field = |local: u32, variant: u32| Operand {
            kind: OperandKind::Copy(Place {
                local: LocalId(local),
                projection: vec![
                    Projection::Downcast { variant },
                    Projection::Field { field: 0, ty: U32 },
                ],
                ty: U32,
            }),
            ty: U32,
        };
        let entry_body = Body::Function(FnBody {
            item: entry_id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                }, // 0: return
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                }, // 1: n
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                }, // 2: a
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                }, // 3: b
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                }, // 4: i
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                }, // 5: acc
                Local {
                    role: LocalRole::Temporary,
                    ty: ABI_BOOL,
                }, // 6: cond
                Local {
                    role: LocalRole::Temporary,
                    ty: ABI_PAIR,
                }, // 7: pair_in
                Local {
                    role: LocalRole::Temporary,
                    ty: ABI_PAIR,
                }, // 8: pair_local
                Local {
                    role: LocalRole::Temporary,
                    ty: ABI_PAIR,
                }, // 9: pair_shared
                Local {
                    role: LocalRole::Temporary,
                    ty: ABI_RES,
                }, // 10: res
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                }, // 11: discr
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                }, // 12: val
            ]),
            blocks: IndexVec::from(vec![
                // bb0: i = 0; acc = 0; goto bb1
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(4),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Use(const_u32(0)),
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(5),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Use(const_u32(0)),
                            },
                        },
                    ],
                    terminator: Terminator::Goto(BlockId(1)),
                },
                // bb1: cond = i < n; switch cond -> bb2 / bb8
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(6),
                                projection: Vec::new(),
                                ty: ABI_BOOL,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Lt,
                                left: copy_local(4),
                                right: copy_local(1),
                            },
                        },
                    }],
                    terminator: Terminator::Switch {
                        discriminant: Operand {
                            kind: OperandKind::Copy(Place {
                                local: LocalId(6),
                                projection: Vec::new(),
                                ty: ABI_BOOL,
                            }),
                            ty: ABI_BOOL,
                        },
                        targets: vec![(0, BlockId(8))],
                        otherwise: BlockId(2),
                    },
                },
                // bb2: pair_in = (a, b); pair_local = local_pair_swap(pair_in) -> bb3
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(7),
                                projection: Vec::new(),
                                ty: ABI_PAIR,
                            },
                            value: Rvalue::Aggregate {
                                kind: AggregateKind::Tuple,
                                result: ABI_PAIR,
                                operands: vec![copy_local(2), copy_local(3)],
                            },
                        },
                    }],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: local_id,
                            link_name: local_link,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![Operand {
                            kind: OperandKind::Move(Place {
                                local: LocalId(7),
                                projection: Vec::new(),
                                ty: ABI_PAIR,
                            }),
                            ty: ABI_PAIR,
                        }],
                        destination: Place {
                            local: LocalId(8),
                            projection: Vec::new(),
                            ty: ABI_PAIR,
                        },
                        target: Some(BlockId(3)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                // bb3: pair_shared = shared_pair_swap(pair_local) -> bb4
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: shared_id,
                            link_name: shared_link,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![Operand {
                            kind: OperandKind::Move(Place {
                                local: LocalId(8),
                                projection: Vec::new(),
                                ty: ABI_PAIR,
                            }),
                            ty: ABI_PAIR,
                        }],
                        destination: Place {
                            local: LocalId(9),
                            projection: Vec::new(),
                            ty: ABI_PAIR,
                        },
                        target: Some(BlockId(4)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                // bb4: a = pair_shared.0; b = pair_shared.1; res = local_try(a) -> bb5
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(2),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Use(field(9, 0)),
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(3),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Use(field(9, 1)),
                            },
                        },
                    ],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: try_id,
                            link_name: try_link,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![copy_local(2)],
                        destination: Place {
                            local: LocalId(10),
                            projection: Vec::new(),
                            ty: ABI_RES,
                        },
                        target: Some(BlockId(5)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                // bb5: discr = discriminant(res); switch discr -> 0: bb6, otherwise: bb7
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(11),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Discriminant(Place {
                                local: LocalId(10),
                                projection: Vec::new(),
                                ty: ABI_RES,
                            }),
                        },
                    }],
                    terminator: Terminator::Switch {
                        discriminant: copy_local(11),
                        targets: vec![(0, BlockId(6))],
                        otherwise: BlockId(7),
                    },
                },
                // bb6: Ok(v): acc += v + b; i += 1; goto bb1
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(12),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: variant_field(10, 0),
                                    right: copy_local(3),
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(5),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy_local(5),
                                    right: copy_local(12),
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(4),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy_local(4),
                                    right: const_u32(1),
                                },
                            },
                        },
                    ],
                    terminator: Terminator::Goto(BlockId(1)),
                },
                // bb7: Err(e): acc += e; i += 1; goto bb1
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(5),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy_local(5),
                                    right: variant_field(10, 1),
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(4),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy_local(4),
                                    right: const_u32(1),
                                },
                            },
                        },
                    ],
                    terminator: Terminator::Goto(BlockId(1)),
                },
                // bb8: return acc
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(copy_local(5)),
                        },
                    }],
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32, U32, U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 3,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });

        let local_origins = make_origins(local_path, &local_body);
        let shared_origins = make_origins(shared_path, &shared_body);
        let try_origins = make_origins(try_path, &try_body);
        let entry_origins = make_origins(entry_path, &entry_body);

        let local_item = mires_object::item::JsItem::new_jir(
            JsName::new("local_pair_swap$h1".to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate_abi_a::ops::local_pair_swap".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: local_body,
                origins: local_origins,
            }),
        );
        let shared_item = mires_object::item::JsItem::new_jir(
            JsName::new("shared_pair_swap$h1".to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate_abi_a::ops::shared_pair_swap".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: shared_body,
                origins: shared_origins,
            }),
        );
        let try_item = mires_object::item::JsItem::new_jir(
            JsName::new("local_try$h1".to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate_abi_a::ops::local_try".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: try_body,
                origins: try_origins,
            }),
        );
        let entry_sym = JsName::new("entry_a".to_owned());
        let entry_item = mires_object::item::JsItem::new_jir(
            entry_sym.clone(),
            ItemKind::Fn,
            BTreeSet::from([
                JsName::new("local_pair_swap$h1".to_owned()),
                JsName::new("shared_pair_swap$h1".to_owned()),
                JsName::new("local_try$h1".to_owned()),
            ]),
            Vec::new(),
            Linkage::exported(entry_sym),
            "crate_abi_a::ops::entry_a".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: entry_body,
                origins: entry_origins,
            }),
        );

        write_object(
            &[local_item, shared_item, try_item, entry_item],
            "crate_abi_a",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    }

    fn make_abi_crate_b_obj(extra_addend: u32) -> Vec<u8> {
        use mires_object::jir::semantic::{AggregateKind, Projection};
        let mut interns = make_abi_test_interns();
        let path = interns.intern_str("crate_abi_b::api::caller_b");
        let shared_link = interns.intern_str("shared_pair_swap$h1");
        let shared_id = fn_item_id(41, 2);

        let field = |local: u32, idx: u32| Operand {
            kind: OperandKind::Copy(Place {
                local: LocalId(local),
                projection: vec![Projection::Field {
                    field: idx,
                    ty: U32,
                }],
                ty: U32,
            }),
            ty: U32,
        };
        let body = Body::Function(FnBody {
            item: fn_item_id(42, 1),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: ABI_PAIR,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: ABI_PAIR,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(3),
                                projection: Vec::new(),
                                ty: ABI_PAIR,
                            },
                            value: Rvalue::Aggregate {
                                kind: AggregateKind::Tuple,
                                result: ABI_PAIR,
                                operands: vec![copy_local(1), copy_local(2)],
                            },
                        },
                    }],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: shared_id,
                            link_name: shared_link,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![Operand {
                            kind: OperandKind::Move(Place {
                                local: LocalId(3),
                                projection: Vec::new(),
                                ty: ABI_PAIR,
                            }),
                            ty: ABI_PAIR,
                        }],
                        destination: Place {
                            local: LocalId(4),
                            projection: Vec::new(),
                            ty: ABI_PAIR,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(5),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: field(4, 0),
                                    right: field(4, 1),
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy_local(5),
                                    right: const_u32(extra_addend),
                                },
                            },
                        },
                    ],
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32, U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let origins = make_origins(path, &body);
        let sym = JsName::new("caller_b".to_owned());
        let item = mires_object::item::JsItem::new_jir(
            sym.clone(),
            ItemKind::Fn,
            BTreeSet::from([JsName::new("shared_pair_swap$h1".to_owned())]),
            Vec::new(),
            Linkage::exported(sym),
            "crate_abi_b::api::caller_b".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[item],
            "crate_abi_b",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    }

    #[test]
    fn thin_lto_partition_local_abi_flat_spills_sentinel_clones_and_warm_cache() {
        let dir = temp_dir("abi_flat");
        let cache_dir = dir.join("cache");
        let crate_a_bytes = make_abi_crate_a_obj();
        let crate_b_v1_bytes = make_abi_crate_b_obj(10);
        let crate_b_v2_bytes = make_abi_crate_b_obj(77);
        let opts = release_fast_opts(Some(cache_dir));

        // 1. Cold build.
        let dcx_cold = Sink::new();
        let (mut cold_table, cold_reach) = read_items_table(&[&crate_a_bytes, &crate_b_v1_bytes]);
        let cold_run = crate::link::compile::run(&dcx_cold, &mut cold_table, &cold_reach, &opts);
        assert_eq!(dcx_cold.errors(), 0);
        assert_eq!(cold_run.witnesses_failed(), 0);
        assert!(cold_run.added_items());

        // Local-only `local_pair_swap$h1` is flattened in-place (uses `$r1`, no `$n1` clone).
        assert!(
            !cold_table.contains_key("local_pair_swap$h1$n1"),
            "local-only callee should be flattened in-place without a clone"
        );
        assert!(
            cold_table["local_pair_swap$h1"].refs.contains("$r1"),
            "local-only pair callee should write spill register $r1: {}",
            cold_table["local_pair_swap$h1"].js
        );

        // Cross-partition `shared_pair_swap$h1` keeps its canonical body for `caller_b` AND
        // gets a partition-private flat clone `shared_pair_swap$h1$n1` called by `entry_a`.
        assert!(
            !cold_table["shared_pair_swap$h1"].refs.contains("$r1"),
            "shared callee canonical body must stay baseline for cross-partition callers: {}",
            cold_table["shared_pair_swap$h1"].js
        );
        assert!(
            cold_table.contains_key("shared_pair_swap$h1$n1"),
            "shared callee should get a partition-private flat clone for in-partition callers"
        );
        assert!(
            cold_table["shared_pair_swap$h1$n1"].refs.contains("$r1"),
            "shared callee flat clone should write spill register $r1: {}",
            cold_table["shared_pair_swap$h1$n1"].js
        );
        assert!(
            cold_table["entry_a"]
                .refs
                .contains("shared_pair_swap$h1$n1"),
            "in-partition caller should retarget to private flat clone"
        );
        assert!(
            cold_table["caller_b"].refs.contains("shared_pair_swap$h1")
                && !cold_table["caller_b"]
                    .refs
                    .contains("shared_pair_swap$h1$n1"),
            "cross-partition caller must call canonical baseline body"
        );

        // Local-only sentinel callee uses `$se`, and Stage 3 synthesized global `$r1` and `$se`.
        assert!(
            cold_table["local_try$h1"].refs.contains("$se"),
            "local sentinel callee should emit sentinel error token $se: {}",
            cold_table["local_try$h1"].js
        );
        assert!(
            cold_table.contains_key("$r1"),
            "Stage 3 must synthesize global spill register $r1"
        );
        assert!(
            cold_table.contains_key("$se"),
            "Stage 3 must synthesize global sentinel error token $se"
        );

        // 2. 100%-warm cache hit build: zero decoding, bit-identical JS, `$r1`/`$se`/`$n1` restored.
        let dcx_warm = Sink::new();
        let (mut warm_table, warm_reach) = read_items_table(&[&crate_a_bytes, &crate_b_v1_bytes]);
        let warm_run = crate::link::compile::run(&dcx_warm, &mut warm_table, &warm_reach, &opts);
        assert_eq!(dcx_warm.errors(), 0);
        assert_eq!(warm_run.witnesses_failed(), 0);
        assert!(warm_run.added_items());
        for name in ["local_pair_swap$h1", "shared_pair_swap$h1", "local_try$h1"] {
            assert!(
                warm_table[name].jir.body().is_none(),
                "100%-warm hit must not decode internal item `{name}`"
            );
        }
        assert_eq!(
            cold_table.keys().collect::<Vec<_>>(),
            warm_table.keys().collect::<Vec<_>>(),
            "warm build must restore exact same item set including $r1, $se, and private ABI clones"
        );
        for (name, cold_item) in &cold_table {
            assert_eq!(
                cold_item.js,
                warm_table[name].js,
                "cold vs warm JS must be bit-identical for `{}`",
                name.as_str()
            );
            assert_eq!(
                cold_item.refs,
                warm_table[name].refs,
                "cold vs warm refs must match for `{}`",
                name.as_str()
            );
        }

        // 3. Partial-warm build (edit `crate_b` only): `crate_a` hits cache and global `$r1`/`$se`
        //    plus private clone remain intact.
        let dcx_partial = Sink::new();
        let (mut partial_table, partial_reach) =
            read_items_table(&[&crate_a_bytes, &crate_b_v2_bytes]);
        let partial_run =
            crate::link::compile::run(&dcx_partial, &mut partial_table, &partial_reach, &opts);
        assert_eq!(dcx_partial.errors(), 0);
        assert_eq!(partial_run.witnesses_failed(), 0);
        assert!(
            partial_table["local_pair_swap$h1"].jir.body().is_none(),
            "editing crate_b must not invalidate crate_a's flat-ABI cached partition"
        );
        assert!(partial_table.contains_key("$r1"));
        assert!(partial_table.contains_key("$se"));
        assert!(partial_table.contains_key("shared_pair_swap$h1$n1"));
        assert_eq!(
            partial_table["entry_a"].js, cold_table["entry_a"].js,
            "cached crate_a entry must remain bit-identical across unrelated crate_b edit"
        );

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    const HOIST_USIZE: TypeId = TypeId(50);
    const HOIST_ARR4: TypeId = TypeId(51);

    fn make_hoist_lut_obj(
        crate_name: &str,
        crate_id: u64,
        sym: &str,
        debug_path: &str,
        lut1: [u32; 4],
        lut2: Option<[u32; 4]>,
        addend: u32,
    ) -> Vec<u8> {
        use mires_object::jir::semantic::{AggregateKind, Projection};
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        interns.intern_type(TypeDescriptor {
            id: HOIST_USIZE,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: HOIST_USIZE,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.intern_type(TypeDescriptor {
            id: HOIST_ARR4,
            name: None,
            kind: TypeKind::Array {
                element: U32,
                length: 4,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: HOIST_ARR4,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let path_id = interns.intern_str(debug_path);

        let mut locals = vec![
            Local {
                role: LocalRole::Return,
                ty: U32,
            }, // 0
            Local {
                role: LocalRole::Argument,
                ty: HOIST_USIZE,
            }, // 1: idx
            Local {
                role: LocalRole::Temporary,
                ty: HOIST_ARR4,
            }, // 2: arr1
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            }, // 3: v1
        ];
        let mut stmts = vec![
            Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(2),
                        projection: Vec::new(),
                        ty: HOIST_ARR4,
                    },
                    value: Rvalue::Aggregate {
                        kind: AggregateKind::Array(U32),
                        result: HOIST_ARR4,
                        operands: lut1.into_iter().map(const_u32).collect(),
                    },
                },
            },
            Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(3),
                        projection: Vec::new(),
                        ty: U32,
                    },
                    value: Rvalue::Use(Operand {
                        kind: OperandKind::Copy(Place {
                            local: LocalId(2),
                            projection: vec![Projection::Index(LocalId(1))],
                            ty: U32,
                        }),
                        ty: U32,
                    }),
                },
            },
        ];

        let acc_local = if let Some(lut2) = lut2 {
            locals.push(Local {
                role: LocalRole::Temporary,
                ty: HOIST_ARR4,
            }); // 4: arr2
            locals.push(Local {
                role: LocalRole::Temporary,
                ty: U32,
            }); // 5: v2
            locals.push(Local {
                role: LocalRole::Temporary,
                ty: U32,
            }); // 6: sum
            stmts.push(Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(4),
                        projection: Vec::new(),
                        ty: HOIST_ARR4,
                    },
                    value: Rvalue::Aggregate {
                        kind: AggregateKind::Array(U32),
                        result: HOIST_ARR4,
                        operands: lut2.into_iter().map(const_u32).collect(),
                    },
                },
            });
            stmts.push(Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(5),
                        projection: Vec::new(),
                        ty: U32,
                    },
                    value: Rvalue::Use(Operand {
                        kind: OperandKind::Copy(Place {
                            local: LocalId(4),
                            projection: vec![Projection::Index(LocalId(1))],
                            ty: U32,
                        }),
                        ty: U32,
                    }),
                },
            });
            stmts.push(Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(6),
                        projection: Vec::new(),
                        ty: U32,
                    },
                    value: Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: copy_local(3),
                        right: copy_local(5),
                    },
                },
            });
            6
        } else {
            3
        };

        stmts.push(Statement {
            kind: StatementKind::Assign {
                destination: Place {
                    local: LocalId(0),
                    projection: Vec::new(),
                    ty: U32,
                },
                value: Rvalue::Binary {
                    op: BinaryOp::Add,
                    left: copy_local(acc_local),
                    right: const_u32(addend),
                },
            },
        });

        let body = Body::Function(FnBody {
            item: fn_item_id(crate_id, 1),
            locals: IndexVec::from(locals),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: stmts,
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![HOIST_USIZE],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let origins = make_origins(path_id, &body);
        let js_sym = JsName::new(sym.to_owned());
        let item = mires_object::item::JsItem::new_jir(
            js_sym.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::rooted(js_sym),
            debug_path.to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[item],
            crate_name,
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    }

    #[test]
    fn thin_lto_partition_scoped_hoist_consts_dedup_warm_and_partial_hit() {
        let dir = temp_dir("hoist_consts");
        let cache_dir = dir.join("cache");
        let cold_v2_cache = dir.join("cache_v2_cold");

        let shared_lut = [10, 20, 30, 40];
        let unique_lut = [50, 60, 70, 80];
        let p1_bytes = make_hoist_lut_obj(
            "crate_hp1",
            51,
            "p1_lookup",
            "crate_hp1::lut::p1_lookup",
            shared_lut,
            Some(unique_lut),
            1,
        );
        let p2_v1_bytes = make_hoist_lut_obj(
            "crate_hp2",
            52,
            "p2_lookup",
            "crate_hp2::lut::p2_lookup",
            shared_lut,
            None,
            2,
        );
        let p2_v2_bytes = make_hoist_lut_obj(
            "crate_hp2",
            52,
            "p2_lookup",
            "crate_hp2::lut::p2_lookup",
            shared_lut,
            None,
            99,
        );

        let opts = release_fast_opts(Some(cache_dir));

        // 1. Cold build: both partitions hoist `shared_lut` to the exact same content-hashed
        //    `$ht_h*`/`$hc_h*` binding, deduplicated to ONE table item, plus `unique_lut` for p1.
        let dcx_cold = Sink::new();
        let (mut cold_table, cold_reach) = read_items_table(&[&p1_bytes, &p2_v1_bytes]);
        let cold_run = crate::link::compile::run(&dcx_cold, &mut cold_table, &cold_reach, &opts);
        assert_eq!(dcx_cold.errors(), 0);
        assert_eq!(cold_run.witnesses_failed(), 0);
        assert!(cold_run.added_items());

        let hoisted_names: Vec<JsName> = cold_table
            .keys()
            .filter(|k| super::is_partition_hoist_name(k.as_str()))
            .cloned()
            .collect();
        assert_eq!(
            hoisted_names.len(),
            2,
            "expected exactly 2 deduplicated partition-hoisted constants (shared + unique), got {hoisted_names:?}"
        );
        let shared_ref = cold_table["p2_lookup"]
            .refs
            .iter()
            .find(|r| super::is_partition_hoist_name(r.as_str()))
            .expect("p2_lookup must reference content-hashed shared LUT")
            .clone();
        assert!(
            cold_table["p1_lookup"].refs.contains(&shared_ref),
            "p1_lookup and p2_lookup must deduplicate identical LUT onto `{}`",
            shared_ref.as_str()
        );

        // 2. 100%-warm cache hit build: zero decoding and all hoisted constants restored cleanly.
        let dcx_warm = Sink::new();
        let (mut warm_table, warm_reach) = read_items_table(&[&p1_bytes, &p2_v1_bytes]);
        let warm_run = crate::link::compile::run(&dcx_warm, &mut warm_table, &warm_reach, &opts);
        assert_eq!(dcx_warm.errors(), 0);
        assert_eq!(warm_run.witnesses_failed(), 0);
        assert!(warm_run.added_items());
        assert!(warm_table["p1_lookup"].jir.body().is_none());
        assert!(warm_table["p2_lookup"].jir.body().is_none());
        assert_eq!(
            cold_table.keys().collect::<Vec<_>>(),
            warm_table.keys().collect::<Vec<_>>(),
            "100%-warm hit must restore every hoisted constant item into table"
        );
        for (name, cold_item) in &cold_table {
            assert_eq!(
                cold_item.js,
                warm_table[name].js,
                "cold vs warm JS must be bit-identical for `{}`",
                name.as_str()
            );
        }

        // 3. Partial-warm build (p1 hits cache, p2 misses after addend edit): p2 must STILL hash
        //    `shared_lut` to the exact same `shared_ref` name (no `_1` collision!) and match a
        //    fresh cold build bit-for-bit.
        let dcx_partial = Sink::new();
        let (mut partial_table, partial_reach) = read_items_table(&[&p1_bytes, &p2_v2_bytes]);
        let partial_run =
            crate::link::compile::run(&dcx_partial, &mut partial_table, &partial_reach, &opts);
        assert_eq!(dcx_partial.errors(), 0);
        assert_eq!(partial_run.witnesses_failed(), 0);
        assert!(
            partial_table["p1_lookup"].jir.body().is_none(),
            "p1_lookup must stay a warm cache hit when only p2_lookup changes"
        );
        assert!(
            partial_table["p2_lookup"].refs.contains(&shared_ref),
            "edited miss partition must reuse `{}` without shifting to `_1`",
            shared_ref.as_str()
        );
        let partial_hoisted: Vec<JsName> = partial_table
            .keys()
            .filter(|k| super::is_partition_hoist_name(k.as_str()))
            .cloned()
            .collect();
        assert_eq!(partial_hoisted, hoisted_names);

        let opts_cold_v2 = release_fast_opts(Some(cold_v2_cache));
        let dcx_cold_v2 = Sink::new();
        let (mut cold_v2_table, cold_v2_reach) = read_items_table(&[&p1_bytes, &p2_v2_bytes]);
        let cold_v2_run = crate::link::compile::run(
            &dcx_cold_v2,
            &mut cold_v2_table,
            &cold_v2_reach,
            &opts_cold_v2,
        );
        assert_eq!(dcx_cold_v2.errors(), 0);
        assert_eq!(cold_v2_run.witnesses_failed(), 0);
        assert_eq!(
            partial_table.keys().collect::<Vec<_>>(),
            cold_v2_table.keys().collect::<Vec<_>>()
        );
        for (name, item) in &cold_v2_table {
            assert_eq!(
                item.js,
                partial_table[name].js,
                "partial-warm vs fresh-cold JS must be bit-identical for `{}`",
                name.as_str()
            );
        }

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    fn make_sole_chain_node(
        crate_name: &str,
        crate_id: u64,
        sym: &str,
        debug_path: &str,
        seed: u32,
        callee: Option<(u64, &str)>,
        linkage: Linkage,
    ) -> Vec<u8> {
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        let path_id = interns.intern_str(debug_path);

        let rounds = 10u32;
        let mut locals = vec![
            Local {
                role: LocalRole::Return,
                ty: U32,
            },
            Local {
                role: LocalRole::Argument,
                ty: U32,
            },
        ];
        for _ in 0..rounds {
            locals.push(Local {
                role: LocalRole::Temporary,
                ty: U32,
            });
        }
        let call_res_local = LocalId(2 + rounds);
        if callee.is_some() {
            locals.push(Local {
                role: LocalRole::Temporary,
                ty: U32,
            });
        }

        let mut stmts = Vec::new();
        let mut cur = 1u32;
        for step in 0..rounds {
            let dst = 2 + step;
            let op = match step % 3 {
                0 => BinaryOp::BitXor,
                1 => BinaryOp::Mul,
                _ => BinaryOp::Add,
            };
            stmts.push(Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(dst),
                        projection: Vec::new(),
                        ty: U32,
                    },
                    value: Rvalue::Binary {
                        op,
                        left: copy_local(cur),
                        right: const_u32(seed.wrapping_add(step * 17 + 3)),
                    },
                },
            });
            cur = dst;
        }

        let mut refs = BTreeSet::new();
        let blocks = if let Some((callee_crate, callee_sym)) = callee {
            refs.insert(JsName::new(callee_sym.to_owned()));
            let callee_link = interns.intern_str(callee_sym);
            IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: stmts,
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_item_id(callee_crate, 1),
                            link_name: callee_link,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![copy_local(cur)],
                        destination: Place {
                            local: call_res_local,
                            projection: Vec::new(),
                            ty: U32,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::BitXor,
                                left: copy_local(call_res_local.0),
                                right: const_u32(seed ^ 0x55),
                            },
                        },
                    }],
                    terminator: Terminator::Return,
                },
            ])
        } else {
            stmts.push(Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: U32,
                    },
                    value: Rvalue::Binary {
                        op: BinaryOp::BitXor,
                        left: copy_local(cur),
                        right: const_u32(seed ^ 0xaa),
                    },
                },
            });
            IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: stmts,
                terminator: Terminator::Return,
            }])
        };

        let body = Body::Function(FnBody {
            item: fn_item_id(crate_id, 1),
            locals: IndexVec::from(locals),
            blocks,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let origins = make_origins(path_id, &body);
        let js_item = mires_object::item::JsItem::new_jir(
            JsName::new(sym.to_owned()),
            ItemKind::Fn,
            refs,
            Vec::new(),
            linkage,
            debug_path.to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            crate_name,
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    }

    #[test]
    fn thin_lto_cross_partition_two_hop_sole_caller_inlines_and_revokes_on_second_caller() {
        let dir = temp_dir("two_hop_sole");
        let cache_dir = dir.join("cache");

        // Build medium-sized (~300B+) u32 mixer functions that exceed `general_max_bytes` (160B),
        // `pure_leaf_max_bytes` (256B), and `SHARED_CALLEE_FOOTPRINT` (96B) so they only qualify
        // for cross-partition import and `ReleaseSize` inlining via global sole-caller credit.
        let app_bytes = make_sole_chain_node(
            "crate_app",
            101,
            "app_entry",
            "crate_app::api::entry",
            11,
            Some((102, "mid_step$h2")),
            Linkage::exported(JsName::new("app_entry".to_owned())),
        );
        let mid_bytes = make_sole_chain_node(
            "crate_mid",
            102,
            "mid_step$h2",
            "crate_mid::pipe::step",
            23,
            Some((103, "leaf_step$h3")),
            Linkage::internal(),
        );
        let leaf_bytes = make_sole_chain_node(
            "crate_leaf",
            103,
            "leaf_step$h3",
            "crate_leaf::core::leaf",
            37,
            None,
            Linkage::internal(),
        );
        let other_bytes = make_sole_chain_node(
            "crate_other",
            104,
            "other_entry",
            "crate_other::api::other",
            59,
            Some((103, "leaf_step$h3")),
            Linkage::exported(JsName::new("other_entry".to_owned())),
        );

        let app_o = dir.join("app.o");
        let mid_o = dir.join("mid.o");
        let leaf_o = dir.join("leaf.o");
        let other_o = dir.join("other.o");
        fs::write(&app_o, &app_bytes).expect("write app.o");
        fs::write(&mid_o, &mid_bytes).expect("write mid.o");
        fs::write(&leaf_o, &leaf_bytes).expect("write leaf.o");
        fs::write(&other_o, &other_bytes).expect("write other.o");

        let size_thin_opts = |cdir: Option<PathBuf>| -> Opts {
            let mut raw = RawOpts::default();
            raw.apply_profile(Profile::ReleaseSize);
            raw.thin_lto = mires_object::opts::ThinLtoMode::On;
            raw.runtime = mires_object::opts::RuntimeMode::None;
            raw.minify = mires_object::opts::MinifyMode::Off;
            raw.cache_dir = cdir;
            let opts = raw.validate().expect("valid ReleaseSize ThinLTO opts");
            assert!(opts.use_thin_lto());
            opts
        };

        let link_js = |out_name: &str, objects: Vec<PathBuf>, cdir: Option<PathBuf>| -> String {
            let out_js = dir.join(out_name);
            let manifest = Manifest {
                version: MANIFEST_VERSION,
                crate_name: "crate_app".to_owned(),
                objects,
                sources: Vec::new(),
                crate_type: "cdylib".to_owned(),
                output: Some(out_js.clone()),
                rlibs: Vec::new(),
                opts: size_thin_opts(cdir),
            };
            assert_eq!(crate::link::run(&manifest), 0);
            fs::read_to_string(&out_js).expect("read linked js")
        };

        // 1. Unique 2-hop chain `app_entry -> mid_step$h2 -> leaf_step$h3`: BOTH cross-partition
        //    callees must inline into `app_entry` in `ReleaseSize` and match cold == warm.
        let cold_js = link_js(
            "chain_cold.js",
            vec![app_o.clone(), mid_o.clone(), leaf_o.clone()],
            Some(cache_dir.clone()),
        );
        let warm_js = link_js(
            "chain_warm.js",
            vec![app_o.clone(), mid_o.clone(), leaf_o.clone()],
            Some(cache_dir.clone()),
        );
        assert_eq!(
            cold_js, warm_js,
            "cold vs warm 2-hop sole-caller JS must match"
        );
        assert!(
            !cold_js.contains("mid_step$h2("),
            "expected cross-partition sole-caller mid_step$h2 to inline into app_entry:\n{cold_js}"
        );
        assert!(
            !cold_js.contains("leaf_step$h3("),
            "expected 2-hop transitive sole-caller leaf_step$h3 to inline into app_entry:\n{cold_js}"
        );

        // 2. Adding a second exported caller to `leaf_step$h3` revokes its sole-caller credit:
        //    `mid_step$h2` still inlines into `app_entry`, while shared `leaf_step$h3` stays a call!
        let shared_js = link_js(
            "chain_shared.js",
            vec![app_o, mid_o, leaf_o, other_o],
            Some(cache_dir),
        );
        assert!(
            !shared_js.contains("mid_step$h2("),
            "mid_step$h2 remains sole-caller of app_entry and must still inline:\n{shared_js}"
        );
        assert!(
            shared_js.contains("leaf_step$h3("),
            "shared leaf_step$h3 must NOT get sole-caller credit in ReleaseSize:\n{shared_js}"
        );

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    #[test]
    fn direct_import_calls_excludes_local_and_unreachable_edges() {
        use mires_jir_ssa::repr::{
            BlockTarget, FuncBuilder, OpKind, RCallee, RTerm, ThrowingOpKind,
        };
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{CallSemantic, Signature};

        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        let imp_direct = interns.intern_str("imp_direct$h1");
        let imp_invoke = interns.intern_str("imp_invoke$h2");
        let local_callee = interns.intern_str("local_fn$h3");
        let ext_unimported = interns.intern_str("ext_other$h4");
        let imp_dead = interns.intern_str("imp_dead$h5");

        let sig = Signature {
            arguments: vec![U32],
            result: U32,
            abi: AbiSignature::default(),
        };
        let mut b = FuncBuilder::new(fn_item_id(10, 1), sig);
        let p0 = b.param(U32, OriginId(0));
        let cont = b.block();
        let unwind = b.block();
        let dead = b.block();

        let r1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: fn_item_id(11, 1),
                    link_name: imp_direct,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            OriginId(0),
        );
        let r2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: fn_item_id(12, 1),
                    link_name: local_callee,
                },
                args: vec![r1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            OriginId(0),
        );
        let r3 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: fn_item_id(13, 1),
                    link_name: ext_unimported,
                },
                args: vec![r2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            OriginId(0),
        );
        let inv_res = b.invoke_op(
            FuncBuilder::ENTRY,
            ThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: fn_item_id(14, 1),
                    link_name: imp_invoke,
                },
                args: vec![r3],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            OriginId(0),
            BlockTarget {
                block: cont,
                args: Vec::new(),
            },
            BlockTarget {
                block: unwind,
                args: Vec::new(),
            },
        );
        b.terminate(cont, RTerm::Return(Some(inv_res)));
        b.terminate(unwind, RTerm::Unreachable);

        let dead_res = b.op(
            dead,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: fn_item_id(15, 1),
                    link_name: imp_dead,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            OriginId(0),
        );
        b.terminate(dead, RTerm::Return(Some(dead_res)));

        let func = b.finish();
        let own_fn_set: BTreeSet<JsName> = [JsName::new("local_fn$h3".to_owned())].into();
        let inline_imports: BTreeSet<JsName> = [
            JsName::new("imp_direct$h1".to_owned()),
            JsName::new("imp_invoke$h2".to_owned()),
            JsName::new("local_fn$h3".to_owned()),
            JsName::new("imp_dead$h5".to_owned()),
        ]
        .into();

        let got = super::direct_import_calls(&func, &interns, &inline_imports, &own_fn_set);
        let expected: BTreeSet<JsName> = [
            JsName::new("imp_direct$h1".to_owned()),
            JsName::new("imp_invoke$h2".to_owned()),
        ]
        .into();
        assert_eq!(got, expected);
    }

    #[test]
    fn post_abi_windowed_fallback_captures_changed_callees_and_callers() {
        use std::borrow::Cow;
        use std::sync::Arc;

        use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RCallee, RTerm};
        use mires_object::jir::summary::ItemSummary;

        use crate::item::{ItemMap, LinkJir};

        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        let sym_callee = interns.intern_str("callee");
        let sym_canonical = interns.intern_str("canonical");
        let sym_other = interns.intern_str("other");
        let shared_interns = Arc::new(interns);

        let mk_fn = |item_hash: u64, target_item: ItemId, target_sym| {
            let sig = Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(fn_item_id(item_hash, 1), sig);
            let p0 = b.param(U32, OriginId(0));
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: target_item,
                        link_name: target_sym,
                    },
                    args: vec![p0],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            b.finish()
                .into_verified_with_interns::<PreAbi>(&shared_interns)
                .expect("valid test func")
                .into_abi_rewritten_unchanged()
        };

        let mk_leaf = |item_hash: u64| {
            let sig = Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(fn_item_id(item_hash, 1), sig);
            let p0 = b.param(U32, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p0)));
            b.finish()
                .into_verified_with_interns::<PreAbi>(&shared_interns)
                .expect("valid leaf func")
                .into_abi_rewritten_unchanged()
        };

        let mk_table_item = |name: &str| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            synthesized: None,
            jir: LinkJir::SummaryOnly {
                summary: Box::new(ItemSummary::synthetic_available(
                    JsName::new(name.to_owned()),
                    None,
                )),
                linked_interns: Some(Arc::clone(&shared_interns)),
            },
        };

        let n_callee = JsName::new("callee".to_owned());
        let n_clone = JsName::new("canonical$n1".to_owned());
        let n_caller_direct = JsName::new("caller_direct".to_owned());
        let n_caller_retarget = JsName::new("caller_retarget".to_owned());
        let n_unrelated = JsName::new("unrelated".to_owned());
        let canonical_id = fn_item_id(50, 1);

        let mut table = BTreeMap::new();
        for name in [
            "callee",
            "canonical$n1",
            "caller_direct",
            "caller_retarget",
            "unrelated",
        ] {
            table.insert(JsName::new(name.to_owned()), mk_table_item(name));
        }

        let mut funcs: super::AbiRewrittenFuncMap = BTreeMap::new();
        funcs.insert(n_callee.clone(), Ok(mk_leaf(1)));
        funcs.insert(n_clone.clone(), Ok(mk_leaf(2)));
        funcs.insert(
            n_caller_direct.clone(),
            Ok(mk_fn(3, fn_item_id(1, 1), sym_callee)),
        );
        funcs.insert(
            n_caller_retarget.clone(),
            Ok(mk_fn(4, canonical_id, sym_canonical)),
        );
        funcs.insert(
            n_unrelated.clone(),
            Ok(mk_fn(5, fn_item_id(99, 1), sym_other)),
        );

        let pre_abi: BTreeMap<JsName, u64> = [(n_callee.clone(), 0b01)].into();
        let post_abi: BTreeMap<JsName, u64> =
            [(n_callee.clone(), 0b10), (n_clone.clone(), 0b01)].into();
        let changed = super::collect_changed_windowed_targets(&pre_abi, &post_abi);
        assert!(changed.contains(&n_callee));
        assert!(changed.contains(&n_clone));

        let mut retarget_map: crate::lower::CallRetargets = BTreeMap::new();
        retarget_map.insert(canonical_id, n_clone.clone());

        let fallback = super::collect_windowed_fallback_funcs(
            &table,
            &funcs,
            &changed,
            |_| false,
            |caller| {
                if caller == &n_caller_retarget {
                    Cow::Borrowed(&retarget_map)
                } else {
                    Cow::Borrowed(crate::lower::EMPTY_CALL_RETARGETS)
                }
            },
        );
        assert!(fallback.contains_key(&n_callee));
        assert!(fallback.contains_key(&n_clone));
        assert!(fallback.contains_key(&n_caller_direct));
        assert!(fallback.contains_key(&n_caller_retarget));
        assert!(!fallback.contains_key(&n_unrelated));
    }
}
