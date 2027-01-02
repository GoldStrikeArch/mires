//! Stage 2 ThinLTO partition runner, isolated per-partition Phase O, disk cache integration,
//! and Stage 3 splice.
//!
//! Each cache-miss partition executes its interprocedural Phase O passes (`type_id_fold`,
//! `prune_drops`, `prune_invoke`, `devirtualize`, `inline`, `projection`) strictly against its own
//! items, Stage 1 `inline_imports`, `relevant_cha`, and `local_only_callees` without observing
//! mutations from any sibling partition. This guarantees 100% bit-identical JS across cold vs.
//! warm incremental builds and across `MIRES_THREADS=1` vs. `N`.

mod abi;
mod decode;
mod misses;
mod persist;
mod phase_o;
pub(crate) mod post_o_cache;
#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use mires_jir_ssa::repr::{AbiRewritten, PreAbi, VerifiedFunc};
use mires_object::index_vec::IndexVec;
use mires_object::jir::summary::ItemClass;
use mires_object::jir::types::TypeId;

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::HeapPlan;
use crate::diag::Sink;
use crate::item::{JsName, LinkItem, Linkage};
use crate::jir::decline::Decline;
use crate::link::compile::{InstalledStrRegion, LaneStrategy};
use crate::link::partition::cache::{
    CachedItem, FullKey, ItemLexFacts, PartitionCache, ProgramB1Key, ProgramB1Meta,
};
use crate::link::partition::lane::{
    collect_extra_hit_misses, hit_batch_has_extra_offered_miss, install_global_bigints_on_all_hit,
    install_needed_i64_pair_helpers, is_partition_hoist_name, lookup_cached_partitions,
    lookup_cached_partitions_with_str_region_digest, splice_hit_partitions, HitLiveTracker,
    HitSpliceState, PartitionLane, PreparedCachedPartition,
};
use crate::link::partition::{
    self, ensure_core_and_location_decoded, is_offered_item, GroupIdx, PartIdx,
};
use crate::lower::bigint::BigIntNames;
use crate::lower::bstr::FatStrOptCtx;
use crate::lower::js::host::{DropGlueIndex, ItemIndex, VecOobAssertIndex};
use crate::lower::js::ptr::ErasedCastFacts;
use crate::lower::js::unsize::VtableIndex;
use crate::opt::devirtualize::DevirtStats;
use crate::opt::inline::InlineStats;
use crate::opt::OptStats;
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::flat_fields::FlatFieldsPlan;
use crate::plan::flat_i64_array::FlatI64ArrayPlan;
use crate::plan::native_types::ReprOutcome;
use crate::plan::pod_flat::PodFlatPlan;
use crate::plan::soa_vec::SoaPlan;

use super::stage1::{ThinLtoPartitionSlice, ThinLtoPlan, WholeProgramB1Passes};

#[cfg(test)]
use self::abi::{collect_changed_windowed_targets, collect_windowed_fallback_funcs};
use self::misses::{run_thin_lto_misses, ThinLtoAccumulatedStats, ThinLtoMissCtx};
#[cfg(test)]
use self::persist::persist_gate;
#[cfg(test)]
use self::phase_o::direct_import_calls;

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
    pub(crate) lex_facts: BTreeMap<JsName, ItemLexFacts>,
    pub(crate) root_item_ids: BTreeMap<JsName, crate::jir::ItemId>,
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
    pub(crate) devirt_policy: crate::link::DevirtWorldPolicy,
    pub(crate) items: &'a ItemIndex,
    pub(crate) drop_glue: &'a DropGlueIndex,
    pub(crate) vec_oob_asserts: &'a VecOobAssertIndex,
    pub(crate) vtables: &'a VtableIndex,
    pub(crate) byte_views: ByteViewPlan,
    pub(crate) heap: &'a HeapPlan,
    pub(crate) pod_flat: &'a PodFlatPlan,
    pub(crate) flat_i64_array: &'a FlatI64ArrayPlan,
    pub(crate) flat_fields: &'a FlatFieldsPlan,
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

/// Execution mode for Stage 2 ThinLTO cache misses.
///
/// Derived once from [`super::stage1::ThinLtoB1Plan`] and whether any cache hits were spliced:
/// bounded whole-program B1 runs iff Stage 1 armed [`super::stage1::ThinLtoB1Plan::WholeProgram`]
/// and zero cached partitions were spliced.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MissMode {
    Incremental,
    WholeProgramB1(WholeProgramB1Passes),
}

impl MissMode {
    pub(crate) fn from_plan(plan: &ThinLtoPlan, no_hits_spliced: bool) -> Self {
        if no_hits_spliced {
            if let Some(passes) = plan.b1_plan.passes() {
                return Self::WholeProgramB1(passes);
            }
        }
        Self::Incremental
    }

    #[inline]
    pub(crate) const fn is_whole_program(self) -> bool {
        matches!(self, Self::WholeProgramB1(_))
    }

    #[inline]
    pub(crate) const fn passes(self) -> Option<WholeProgramB1Passes> {
        match self {
            Self::Incremental => None,
            Self::WholeProgramB1(passes) => Some(passes),
        }
    }

    #[inline]
    pub(crate) const fn strategy(self) -> LaneStrategy {
        match self {
            Self::Incremental => LaneStrategy::ThinLtoIncremental,
            Self::WholeProgramB1(_) => LaneStrategy::ThinLtoWholeProgramB1,
        }
    }
}

/// Ownership kind for a [`ThinLtoMissGroup`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MissGroupKind {
    /// Regular Stage 1 partition indexed by [`PartIdx`].
    CachedPartition(PartIdx),
    /// Uncached extra-miss items (e.g. hit-closure follow-ups or synthesized region items).
    ExtraUncached,
}

impl MissGroupKind {
    #[inline]
    pub(crate) const fn part_idx(self) -> Option<PartIdx> {
        match self {
            Self::CachedPartition(idx) => Some(idx),
            Self::ExtraUncached => None,
        }
    }
}

/// Speculative partition-local flat-ABI plan and fail-closed rollback backup for a
/// [`ThinLtoMissGroup`].
pub(crate) struct SpeculativeGroupAbi {
    /// Finalized and screened partition-local flat ABI plan (non-empty).
    pub(crate) plan: AbiPlan,
    /// Partition-private ABI clone names (`<callee>$n1*`) installed for `plan`.
    pub(crate) clones: Vec<JsName>,
    /// Pre-ABI backup of ONLY the owned items rewritten by `plan`, enabling fail-closed
    /// fallback to `AbiPlan::default()` if any item in this partition declines or fails
    /// verification during Phase C / Stage 7.
    pub(crate) pre_abi_touched: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    /// Pre-ABI windowed chunk-slice bitmasks restored if `plan` rolls back in Phase C / Stage 7.
    pub(crate) pre_abi_windowed_chunk_slice_params: BTreeMap<JsName, u64>,
    /// Untouched baseline functions in this partition whose lowering depended on a post-ABI
    /// windowed chunk-slice mask that differs from `pre_abi_windowed_chunk_slice_params`.
    pub(crate) windowed_fallback_touched:
        BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    /// True when `plan` was planned across all partitions under `WholeProgramB1` (so any
    /// Phase C / Stage 7 rollback must atomically revert all cross-partition speculative groups).
    pub(crate) cross_partition: bool,
}

/// Flat-ABI state for one [`ThinLtoMissGroup`].
///
/// Ties the partition-local `AbiPlan`, its private clones, and its fail-closed rollback state
/// together so baseline groups cannot carry partial or stale rollback backups.
pub(crate) enum GroupAbi {
    Baseline,
    Speculative(Box<SpeculativeGroupAbi>),
}

impl GroupAbi {
    #[inline]
    pub(crate) const fn is_speculative(&self) -> bool {
        matches!(self, Self::Speculative(_))
    }

    #[inline]
    pub(crate) fn is_cross_partition(&self) -> bool {
        matches!(self, Self::Speculative(spec) if spec.cross_partition)
    }

    #[inline]
    pub(crate) fn plan(&self) -> Option<&AbiPlan> {
        match self {
            Self::Baseline => None,
            Self::Speculative(spec) => Some(&spec.plan),
        }
    }

    #[inline]
    pub(crate) fn clones(&self) -> &[JsName] {
        match self {
            Self::Baseline => &[],
            Self::Speculative(spec) => &spec.clones,
        }
    }
}

/// One disjoint miss partition (or the uncached extra-miss group) handed to Phase C lowering,
/// partition-scoped constant hoisting, and fail-closed flat-ABI fallback.
pub(crate) struct ThinLtoMissGroup {
    /// Ownership kind (`CachedPartition(PartIdx)` vs `ExtraUncached`).
    pub(crate) kind: MissGroupKind,
    /// Offered items owned by this group.
    pub(crate) offered_items: Vec<JsName>,
    /// Partition-local flat-ABI state (`Baseline` vs `Speculative`).
    pub(crate) abi: GroupAbi,
    /// Per-partition identity-free array parameter bitmasks (used in incremental mode so sibling
    /// miss partitions never observe each other's array-parameter proofs).
    pub(crate) id_free_array_params: BTreeMap<JsName, u64>,
    /// Per-partition windowed chunk-slice parameter bitmasks (post-ABI when `abi` is speculative).
    pub(crate) windowed_chunk_slice_params: BTreeMap<JsName, u64>,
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
    /// Disjoint miss partition groups with their partition-local `GroupAbi` state.
    pub(crate) miss_groups: IndexVec<GroupIdx, ThinLtoMissGroup>,
    pub(crate) funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    pub(crate) env: ThinLtoLowerEnv<'a>,
    pub(crate) repr: &'a ReprOutcome,
    pub(crate) soa: &'a SoaPlan,
    pub(crate) str_region: &'a InstalledStrRegion,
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
    pub(crate) miss_mode: MissMode,
    /// Whether clean miss partitions will be persisted to the disk cache after Phase C commit.
    /// When `false`, skips cloning `CachedItem` payloads and scanning `needs_box_sym_non_enum`.
    pub(crate) cache_enabled: bool,
}

/// Output of [`ThinLtoLowerer::lower_miss_batch`] installed into `table` and persisted per clean
/// partition.
pub(crate) struct ThinLtoLowerBatchOutput {
    pub(crate) cached_items: BTreeMap<JsName, CachedItem>,
    pub(crate) lex_facts: BTreeMap<JsName, ItemLexFacts>,
    pub(crate) outcomes: BTreeMap<JsName, ThinLtoItemOutcome>,
    pub(crate) declined_items: BTreeSet<JsName>,
    pub(crate) synthesized_names: BTreeSet<JsName>,
    pub(crate) hoisted_consts_by_item: BTreeMap<JsName, Vec<JsName>>,
    pub(crate) item_witnesses: BTreeMap<JsName, (u32, u32)>,
    pub(crate) part_abi_summary: BTreeMap<PartIdx, PartitionAbiSummary>,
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
    pub(crate) summary_vtables: &'a BTreeMap<(TypeId, Option<crate::jir::TraitRefKey>), JsName>,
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
    ) -> (ItemIndex, DropGlueIndex, VtableIndex, VecOobAssertIndex);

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

pub(super) struct PartitionWork {
    pub(super) slice: ThinLtoPartitionSlice,
    pub(super) offered_items: Vec<JsName>,
}

pub(super) type ThinLtoHitSpliceState = HitSpliceState<ThinLtoItemOutcome>;
pub(super) type PreAbiFuncMap = BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>;
pub(super) type AbiRewrittenFuncMap = BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>;
pub(super) type ArrayParamMaps = (BTreeMap<JsName, u64>, BTreeMap<JsName, u64>);

struct ThinLtoPartitionLane;

impl PartitionLane for ThinLtoPartitionLane {
    type Partition = PartitionWork;
    type ItemOutcome = ThinLtoItemOutcome;

    fn full_key(part: &Self::Partition) -> FullKey {
        part.slice.full_key
    }

    fn offered_items(part: &Self::Partition) -> &[JsName] {
        &part.offered_items
    }

    fn read_profile_label() -> &'static str {
        "thin_lto.part_read"
    }

    fn make_applied_outcome(
        class: ItemClass,
        bytes_jir: usize,
        refs_changed: bool,
    ) -> Self::ItemOutcome {
        ThinLtoItemOutcome::Applied {
            class,
            bytes_jir,
            bytes_min: 0,
            refs_changed,
            stats: OptStats::default(),
            alloc_json: None,
            js_alloc_json: None,
        }
    }
}

/// Input parameters for [`run_thin_lto_with_cgu`].
pub(crate) struct ThinLtoRunInput<'a> {
    pub(crate) dcx: &'a Sink,
    pub(crate) reachable: &'a [JsName],
    pub(crate) opts: &'a Opts,
    pub(crate) devirt_policy: crate::link::DevirtWorldPolicy,
    pub(crate) cache_dir: Option<&'a std::path::Path>,
    pub(crate) cgu_map: &'a partition::CguPartitionMap,
    pub(crate) caches: Option<&'a crate::daemon::LinkCaches>,
}

/// Stage 1 -> Stage 2 -> Stage 3 ThinLTO entry point using CGU-aligned partition provenance.
pub(crate) fn run_thin_lto_with_cgu(
    table: &mut BTreeMap<JsName, LinkItem>,
    input: ThinLtoRunInput<'_>,
    runner: &dyn ThinLtoLowerer,
) -> ThinLtoRunResult {
    let ThinLtoRunInput {
        dcx,
        reachable,
        opts,
        devirt_policy,
        cache_dir,
        cgu_map,
        caches,
    } = input;
    let _total_scope = crate::profile::scope("thin_lto.total");

    // Step 1: Stage 1 summary + cached PartitionReprFacts + precise `fat_str` solve.
    let cache = cache_dir.map(|dir| {
        PartitionCache::with_mem_cache(
            dir.to_path_buf(),
            caches.map(crate::daemon::LinkCaches::partitions_arc),
        )
    });
    let bigint_names = crate::profile::time("thin_lto.bigint_alloc", || {
        if !opts.ecma_target().supports_bigint_literals() {
            BigIntNames::allocate(table, &[])
        } else {
            None
        }
    });
    let bigint_prefix = bigint_names.as_ref().map(BigIntNames::ok);
    let global_plan =
        partition::GlobalPlan::ThinLto(Box::new(super::stage1::solve_stage1_with_cgu(
            table,
            super::stage1::Stage1RunInput {
                dcx,
                reachable,
                opts,
                devirt_policy,
                bigint_prefix: bigint_prefix.as_deref(),
                cgu_map,
                cache: cache.as_ref(),
                ram_caches: caches,
            },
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
    // Bounded whole-program B1 passes (`native_types`, `FatStrRegion`, `HostStrRegion`, `SoaPlan`)
    // are gated atomically by `ProgramB1Meta` (`b1/<b1_key>.b1`) and require 100% cache hits keyed
    // on `(full_key, str_region_digest)`; any miss falls back cleanly to 100% decoded misses.
    let mut applied_b1_meta: Option<ProgramB1Meta> = None;
    let part_lookups: IndexVec<PartIdx, Option<PreparedCachedPartition>> = match &cache {
        Some(cache) if plan.b1_plan.is_whole_program() => {
            let b1_key = plan
                .b1_plan
                .program_key()
                .expect("invariant: ThinLtoB1Plan::WholeProgram carries program key");
            if let Some(meta) = cache.read_b1_meta(ProgramB1Key::from_hash(b1_key)) {
                let mut lookups = lookup_cached_partitions_with_str_region_digest::<
                    ThinLtoPartitionLane,
                >(cache, &partitions, meta.str_region_digest);
                let any_offered_miss = partitions
                    .iter()
                    .zip(lookups.iter())
                    .any(|(work, hit)| !work.offered_items.is_empty() && hit.is_none());
                if any_offered_miss
                    || hit_batch_has_extra_offered_miss(
                        table,
                        &initial_live,
                        &lookups,
                        &meta.extra_items,
                        opts,
                    )
                {
                    for slot in lookups.iter_mut() {
                        *slot = None;
                    }
                } else {
                    applied_b1_meta = Some(meta);
                }
                lookups
            } else {
                IndexVec::from_fn(partitions.len(), |_| None)
            }
        }
        Some(cache) => lookup_cached_partitions::<ThinLtoPartitionLane>(cache, &partitions),
        None => IndexVec::from_fn(partitions.len(), |_| None),
    };
    let mut spliced = crate::profile::time("thin_lto.hit_splice", || {
        splice_hit_partitions::<ThinLtoPartitionLane>(
            table,
            &initial_live,
            &mut extra_live,
            &partitions,
            part_lookups,
        )
    });
    if plan.any_missing_summary() {
        spliced.any_needs_box_sym_non_enum = true;
    }
    let mut extra_reachable: Vec<JsName> = Vec::new();
    let mut restored_react_report: Option<mires_jsast::artifact::ReactArtifactReport> = None;
    let b1_meta_applied = applied_b1_meta.is_some();
    let extra_miss_offered = {
        let mut tracker = HitLiveTracker {
            initial_live: &initial_live,
            extra_live: &mut extra_live,
            extra_reachable: &mut extra_reachable,
        };
        if let Some(meta) = applied_b1_meta {
            restored_react_report =
                apply_b1_meta_hit(table, &mut plan, &mut tracker, &mut spliced, meta);
        }
        crate::profile::time("thin_lto.hit_extra", || {
            collect_extra_hit_misses(
                table,
                &mut tracker,
                &spliced.outcomes,
                std::mem::take(&mut spliced.hit_extra_refs),
                opts,
            )
        })
    };
    debug_assert!(
        !b1_meta_applied || extra_miss_offered.is_empty(),
        "invariant: hit_batch_has_extra_offered_miss guarantees zero extra misses on B1 hit"
    );

    let mut stats = ThinLtoAccumulatedStats {
        witnesses_recorded: spliced.witnesses_recorded,
        react_report: restored_react_report,
        ..ThinLtoAccumulatedStats::default()
    };

    if crate::env::knob_enabled(crate::env::EnvKnob::ThinLtoDebug) {
        dump_thin_lto_miss_debug(&partitions, &spliced.miss_indices, extra_miss_offered.len());
    }

    let had_misses = !spliced.miss_indices.is_empty() || !extra_miss_offered.is_empty();
    let ram_caches = caches.filter(|_| crate::daemon::ram_ir_cache_enabled(opts));
    let hit_pre_splice_refs = std::mem::take(&mut spliced.hit_pre_splice_refs);
    let miss_reachable = if had_misses {
        let hit_refs_guard = PreSpliceHitRefsGuard::enter(table, hit_pre_splice_refs);
        let ctx = ThinLtoMissCtx {
            dcx,
            table: hit_refs_guard.table,
            reachable,
            extra_reachable: &extra_reachable,
            extra_live: &extra_live,
            partitions: &partitions,
            plan: &mut plan,
            opts,
            devirt_policy,
            runner,
            cache: cache.as_ref(),
            ram_caches,
            bigint_names: bigint_names.as_ref(),
        };
        Some(run_thin_lto_misses(
            ctx,
            extra_miss_offered,
            &mut spliced,
            &mut stats,
        ))
    } else {
        PreSpliceHitRefsGuard::discard(hit_pre_splice_refs);
        None
    };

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
            table,
            Stage3SpliceInput {
                dcx,
                reachable: &combined_reachable,
                opts,
                had_misses,
                enum_repr: &plan.enum_repr,
                specialized_items: &mut plan.specialized_items,
                spill_prefix: &plan.spill_prefix,
                sentinel_err: &plan.sentinel_err,
                max_spills: spliced.max_spills,
                any_sentinel_err: spliced.any_sentinel_err,
                bigint_names: bigint_names.as_ref(),
                all_bigints: &spliced.all_bigints,
            },
            &mut spliced.added_items,
        );
    });

    crate::profile::time("thin_lto.finish", || {
        if partitions.len() > 32 && crate::par::num_threads() > 1 {
            crate::par::for_each_mut(partitions.as_mut_slice(), |work| {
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
            lex_facts: spliced.lex_facts,
            root_item_ids: spliced.root_item_ids,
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

fn dump_thin_lto_miss_debug(
    partitions: &IndexVec<PartIdx, PartitionWork>,
    miss_indices: &[PartIdx],
    extra_miss_count: usize,
) {
    let mut misses: Vec<(usize, &str, u32, usize)> = miss_indices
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
        extra_miss_count
    );
    for (cnt, krate, bucket, imps) in misses.into_iter().take(20) {
        eprintln!("  miss: crate={krate} bucket={bucket:#010x} offered={cnt} imports={imps}");
    }
}

/// RAII guard restoring pre-splice S2 `LinkItem::refs` on cache-hit items for the duration of
/// `run_thin_lto_misses`, then swapping post-lowering cached JS `refs` back into `table` on drop.
struct PreSpliceHitRefsGuard<'a> {
    table: &'a mut BTreeMap<JsName, LinkItem>,
    swapped: Vec<(JsName, BTreeSet<JsName>)>,
}

impl<'a> PreSpliceHitRefsGuard<'a> {
    fn enter(
        table: &'a mut BTreeMap<JsName, LinkItem>,
        mut saved: Vec<(JsName, BTreeSet<JsName>)>,
    ) -> Self {
        for (name, refs) in &mut saved {
            if let Some(item) = table.get_mut(name) {
                std::mem::swap(&mut item.refs, refs);
            }
        }
        Self {
            table,
            swapped: saved,
        }
    }

    fn discard(mut saved: Vec<(JsName, BTreeSet<JsName>)>) {
        if saved.len() > 256 && crate::par::num_threads() > 1 {
            crate::par::for_each_mut(&mut saved, |(_, refs)| refs.clear());
        }
    }
}

impl Drop for PreSpliceHitRefsGuard<'_> {
    fn drop(&mut self) {
        for (name, refs) in &mut self.swapped {
            if let Some(item) = self.table.get_mut(name) {
                std::mem::swap(&mut item.refs, refs);
            }
        }
        if self.swapped.len() > 256 && crate::par::num_threads() > 1 {
            crate::par::for_each_mut(&mut self.swapped, |(_, refs)| refs.clear());
        }
    }
}

pub(super) fn prepare_partitions(
    slices_map: BTreeMap<partition::PartitionId, ThinLtoPartitionSlice>,
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
) -> IndexVec<PartIdx, PartitionWork> {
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
    let raw = if slices.len() > 4 && crate::par::num_threads() > 1 {
        crate::par::map_owned(slices, build_work)
    } else {
        slices.into_iter().map(build_work).collect()
    };
    IndexVec::from(raw)
}

pub(super) fn materialize_defined_and_live(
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

struct Stage3SpliceInput<'a> {
    dcx: &'a Sink,
    reachable: &'a [JsName],
    opts: &'a Opts,
    had_misses: bool,
    enum_repr: &'a EnumReprPlan,
    specialized_items: &'a mut BTreeSet<JsName>,
    spill_prefix: &'a str,
    sentinel_err: &'a JsName,
    max_spills: u32,
    any_sentinel_err: bool,
    bigint_names: Option<&'a BigIntNames>,
    all_bigints: &'a BTreeSet<String>,
}

fn splice_stage3(
    table: &mut BTreeMap<JsName, LinkItem>,
    input: Stage3SpliceInput<'_>,
    added_items: &mut bool,
) {
    if input.enum_repr.has_synthesized_items() {
        for sentinel in input.enum_repr.synthesized_items() {
            if let std::collections::btree_map::Entry::Vacant(slot) =
                table.entry(sentinel.name.clone())
            {
                slot.insert(sentinel);
                *added_items = true;
            }
        }
    }

    if input.max_spills > 0 || input.any_sentinel_err {
        for spill_or_sentinel in AbiPlan::synthesize_global_spills_and_sentinel(
            input.spill_prefix,
            input.max_spills,
            input.any_sentinel_err.then_some(input.sentinel_err),
        ) {
            if let std::collections::btree_map::Entry::Vacant(slot) =
                table.entry(spill_or_sentinel.name.clone())
            {
                slot.insert(spill_or_sentinel);
                *added_items = true;
            }
        }
    }

    if !input.had_misses {
        install_global_bigints_on_all_hit(
            input.dcx,
            table,
            input.opts,
            input.bigint_names,
            input.all_bigints,
            added_items,
        );
    }

    install_needed_i64_pair_helpers(table, added_items);

    if !input.had_misses {
        ensure_core_and_location_decoded(input.dcx, table, input.reachable, input.opts);
    }

    // Export facades inspect `item.jir.interns().types` for every `#[js_export]` item. On both
    // full-hit and partial-hit ThinLTO runs, cache-hit exported items decoded here (or in
    // `ensure_core_and_location_decoded_preserving_evicted`) still carry raw unspecialized
    // `.mires` interns; apply `enum_repr` once so generated facades match the cached bodies'
    // `NullNiche`/`IntTag`/newtype layouts.
    let exported_to_specialize: Vec<JsName> = input
        .reachable
        .iter()
        .filter(|name| {
            table.get(*name).is_some_and(|it| {
                it.linkage.is_exported()
                    && it.jir.has_body_or_header()
                    && it.jir.interns().is_some()
            })
        })
        .cloned()
        .collect();
    if !exported_to_specialize.is_empty() {
        super::stage1::specialize_enum_subset_once(
            table,
            input.enum_repr,
            &exported_to_specialize,
            input.specialized_items,
        );
    }
}

fn apply_b1_meta_hit(
    table: &mut BTreeMap<JsName, LinkItem>,
    plan: &mut ThinLtoPlan,
    live_tracker: &mut HitLiveTracker<'_>,
    spliced: &mut ThinLtoHitSpliceState,
    meta: ProgramB1Meta,
) -> Option<mires_jsast::artifact::ReactArtifactReport> {
    plan.host_str_mode = meta.host_str_mode.into_lane_mode();
    plan.byte_views = meta.byte_views;
    plan.heap.apply_b1_facade_snapshot(meta.heap_facade);
    let react_report = meta.react_report;
    spliced.witnesses_recorded = spliced
        .witnesses_recorded
        .saturating_add(u64::from(meta.extra_witnesses_recorded));
    spliced.any_needs_box_sym_non_enum |= meta.extra_needs_box_sym_non_enum;
    spliced.all_bigints.extend(meta.extra_bigints);

    let mut seen_extra_refs: HashSet<JsName> = HashSet::new();
    for synth in meta.extra_items {
        if spliced.hit_synth_names.contains(&synth.name) {
            continue;
        }
        spliced.hit_synth_names.insert(synth.name.clone());
        if is_partition_hoist_name(synth.name.as_str()) {
            spliced.hit_hoist_synth_names.insert(synth.name.clone());
        }
        let added_to_live = !live_tracker.initial_live.contains(synth.name.as_str())
            && live_tracker.extra_live.insert(synth.name.clone());
        if added_to_live {
            live_tracker.extra_reachable.push(synth.name.clone());
        }
        let synth_refs: BTreeSet<JsName> = synth.refs.into_iter().collect();
        for dep in &synth_refs {
            if !live_tracker.initial_live.contains(dep.as_str())
                && !live_tracker.extra_live.contains(dep)
                && seen_extra_refs.insert(dep.clone())
            {
                spliced.hit_extra_refs.push(dep.clone());
            }
        }
        spliced
            .lex_facts
            .insert(synth.name.clone(), synth.lex_facts);
        if let Some(root_item_id) = synth.root_item_id {
            spliced
                .root_item_ids
                .insert(synth.name.clone(), root_item_id);
        }
        if let Some(existing) = table.get_mut(&synth.name) {
            let class = existing
                .jir
                .summary()
                .map(|s| s.class())
                .unwrap_or_default();
            let bytes_jir = synth.js.len();
            let refs_changed = existing.refs != synth_refs;
            existing.js = synth.js;
            existing.refs = synth_refs;
            existing.zombies.clear();
            existing.map = synth.map;
            spliced.outcomes.entry(synth.name).or_insert_with(|| {
                ThinLtoPartitionLane::make_applied_outcome(class, bytes_jir, refs_changed)
            });
            if added_to_live {
                spliced.added_items = true;
            }
        } else {
            table.insert(
                synth.name.clone(),
                LinkItem {
                    name: synth.name,
                    kind: synth.kind,
                    js: synth.js,
                    refs: synth_refs,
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
            spliced.added_items = true;
        }
    }
    react_report
}

// -------------------------------------------------------------------------------------------
// Shared deterministic hashing & evicted-header helpers for Daemon-RAM Stage-2 IR caches
// -------------------------------------------------------------------------------------------

use std::collections::VecDeque;

use mires_jir_ssa::repr::{BlockTarget, Func, Op, OpKind, Proj, RCallee, RTerm, Root};
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::interns::{BytesId, Interns, SigId, StrId};
use mires_object::jir::semantic::{
    AssertMessage, CallSemantic, Callee, ConstTree, DirectItemRef, DropGlue, FnBody,
    GlobalReference, HostPayload, ItemId, StaticStep, Terminator,
};
use mires_object::jir::summary::ThinFlags;
use mires_object::jir::types::{
    AdtKind, FieldDescriptor, FieldKey, IntWidth, JsShape, SigAbi, SpecializedEnumRepr, TypeKind,
    TypeTable,
};
use mires_object::object::{ItemKind, Object, SectionId};

pub(super) const ZERO_HASH: Hash128 = Hash128 { lo: 0, hi: 0 };

fn hash_specialized_enum_repr(hasher: &mut Hasher128, spec: SpecializedEnumRepr) {
    match spec {
        SpecializedEnumRepr::NullNiche {
            none_variant,
            some_variant,
        } => {
            hasher.write(&[1]);
            hasher.write(&none_variant.as_u32().to_le_bytes());
            hasher.write(&some_variant.as_u32().to_le_bytes());
        }
        SpecializedEnumRepr::IntTag { fieldless } => {
            hasher.write(&[2, u8::from(fieldless)]);
        }
        SpecializedEnumRepr::SentinelNiche {
            none_variant,
            some_variant,
            some_field,
        } => {
            hasher.write(&[3]);
            hasher.write(&none_variant.as_u32().to_le_bytes());
            hasher.write(&some_variant.as_u32().to_le_bytes());
            hasher.write(&some_field.as_u32().to_le_bytes());
        }
        SpecializedEnumRepr::ErrBox {
            ok_variant,
            ok_field,
            err_variant,
            err_field,
        } => {
            hasher.write(&[4]);
            hasher.write(&ok_variant.as_u32().to_le_bytes());
            hasher.write(&ok_field.as_u32().to_le_bytes());
            hasher.write(&err_variant.as_u32().to_le_bytes());
            hasher.write(&err_field.as_u32().to_le_bytes());
        }
        SpecializedEnumRepr::TypeofUnion(tu) => {
            hasher.write(&[5, tu.len() as u8]);
            for tv in tu.variants() {
                hasher.write(&[tv.tag.to_u8()]);
                hasher.write(&tv.raw_field().to_le_bytes());
            }
        }
        SpecializedEnumRepr::ZeroNicheU32 {
            none_variant,
            some_variant,
            some_field,
        } => {
            hasher.write(&[6]);
            hasher.write(&none_variant.as_u32().to_le_bytes());
            hasher.write(&some_variant.as_u32().to_le_bytes());
            hasher.write(&some_field.as_u32().to_le_bytes());
        }
        SpecializedEnumRepr::TaggedInt(ti) => {
            hasher.write(&[7, ti.len() as u8, u8::from(ti.is_wide32())]);
            for tv in ti.variants() {
                hasher.write(&[tv.kind.to_u8()]);
                hasher.write(&tv.raw_field().to_le_bytes());
            }
        }
    }
}

use crate::daemon::{DirectCallBoundaryTys, PreAbiFnKey};
use crate::item::FnBodyHeader;
use crate::link::partition::cache::exe_fingerprint;
use crate::opt::pass_config::PassConfig;

#[inline]
pub(super) fn hash_str_lp(hasher: &mut Hasher128, s: &str) {
    let bytes = s.as_bytes();
    hasher.write(&(bytes.len() as u64).to_le_bytes());
    hasher.write(bytes);
}

#[inline]
pub(super) fn hash_bytes_lp(hasher: &mut Hasher128, bytes: &[u8]) {
    hasher.write(&(bytes.len() as u64).to_le_bytes());
    hasher.write(bytes);
}

#[inline]
pub(super) fn hash_opt_hash(hasher: &mut Hasher128, digest: Option<Hash128>) {
    match digest {
        Some(h) => {
            hasher.write(&[1]);
            hasher.write(&h.to_bytes());
        }
        None => hasher.write(&[0]),
    }
}

pub(super) fn object_section_checksum(object: &Object, section: SectionId) -> Option<Hash128> {
    let target_id = section as u16;
    object
        .sections
        .iter()
        .find(|entry| entry.id == target_id)
        .map(|entry| entry.checksum)
}

/// Deterministic content key for a backing `Object` (zero pointer keys — ABA safe).
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct ObjectContentKey {
    interns_checksum: Option<Hash128>,
    summaries_checksum: Option<Hash128>,
    bodies_checksum: Option<Hash128>,
}

impl ObjectContentKey {
    fn of(object: &Object) -> Self {
        Self {
            interns_checksum: object_section_checksum(object, SectionId::Interns),
            summaries_checksum: object_section_checksum(object, SectionId::Summaries),
            bodies_checksum: object_section_checksum(object, SectionId::Bodies),
        }
    }
}

/// Per-CGU `Object` cache of the `EnumReprPlan` slice intersecting that CGU's `TypeTable`.
///
/// Keyed strictly by deterministic section checksums (zero pointer keys) so untouched dependency
/// crates never get invalidated when an edited crate introduces an unrelated enum.
pub(super) struct ObjectEnumReprHashCache<'a> {
    enum_repr: &'a EnumReprPlan,
    empty_plan: bool,
    by_object: BTreeMap<ObjectContentKey, Hash128>,
}

impl<'a> ObjectEnumReprHashCache<'a> {
    pub(super) fn new(enum_repr: &'a EnumReprPlan) -> Self {
        let empty_plan = enum_repr.decisions.is_empty()
            && enum_repr.newtype_erasures.is_empty()
            && enum_repr.immutable_int_tag_enums.is_empty()
            && enum_repr.immutable_structs.is_empty()
            && enum_repr.sentinel_none.is_none()
            && enum_repr.err_box_ctor.is_none();
        Self {
            enum_repr,
            empty_plan,
            by_object: BTreeMap::new(),
        }
    }

    pub(super) fn hash_for_object(&mut self, object: &Object) -> Option<Hash128> {
        if self.empty_plan {
            return Some(ZERO_HASH);
        }
        let obj_key = ObjectContentKey::of(object);
        if let Some(&cached) = self.by_object.get(&obj_key) {
            return Some(cached);
        }
        let types = &object.interns().ok()?.types;
        let digest = hash_enum_repr_slice_for_types(self.enum_repr, types);
        self.by_object.insert(obj_key, digest);
        Some(digest)
    }

    pub(super) fn get_cached(&self, object: &Object) -> Option<Hash128> {
        if self.empty_plan {
            return Some(ZERO_HASH);
        }
        self.by_object.get(&ObjectContentKey::of(object)).copied()
    }
}

/// Owned, ABA-safe handle to a freshly decoded [`Interns`] universe in the current link.
enum FreshInternsSource {
    Arc(Arc<Interns>),
    Object(Arc<Object>),
}

impl FreshInternsSource {
    #[inline]
    fn as_interns(&self) -> Option<&Interns> {
        match self {
            Self::Arc(arc) => Some(arc.as_ref()),
            Self::Object(obj) => obj.interns().ok(),
        }
    }
}

/// Index of all [`TypeDescriptor`]s (plus `SpecializedEnumRepr` and `ExportSchema` entries) from
/// freshly decoded (`LinkJir::Decoded`) items in the current link.
///
/// Guards daemon-RAM IR caches (`PreAbiFuncMemCache` and `PhaseOMemCache`) against serving stale
/// CGU `Arc<Interns>` universes whose nominal `TypeId`s carry outdated `TypeDescriptor`s after a
/// type-definition or `impl Drop` edit (which otherwise trigger cross-universe
/// `InlineDecline::TypeConflict` or stale layout facts when mixed with freshly decoded items).
#[derive(Default)]
pub(super) struct FreshTypeIndex {
    universes: Vec<FreshInternsSource>,
    by_type_id: BTreeMap<TypeId, usize>,
}

impl FreshTypeIndex {
    pub(super) fn from_decoded_table(
        table: &BTreeMap<JsName, LinkItem>,
        specialized_items: &BTreeSet<JsName>,
        has_enum_plan: bool,
    ) -> Self {
        let mut index = Self::default();
        for (name, item) in table {
            if matches!(item.jir, crate::item::LinkJir::Decoded { .. })
                && (!has_enum_plan || specialized_items.contains(name))
            {
                index.ingest_item(item);
            }
        }
        index
    }

    pub(super) fn ingest_item(&mut self, item: &LinkItem) {
        let src = match &item.jir {
            crate::item::LinkJir::Decoded {
                linked_interns: Some(arc),
                ..
            } => FreshInternsSource::Arc(Arc::clone(arc)),
            crate::item::LinkJir::Decoded {
                object: Some(obj),
                linked_interns: None,
                ..
            } => FreshInternsSource::Object(Arc::clone(obj)),
            _ => return,
        };
        let Some(ins) = src.as_interns() else {
            return;
        };
        if self
            .universes
            .iter()
            .any(|existing| existing.as_interns().is_some_and(|e| std::ptr::eq(e, ins)))
        {
            return;
        }
        let idx = self.universes.len();
        for desc in ins.types.iter() {
            match self.by_type_id.entry(desc.id) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(idx);
                }
                std::collections::btree_map::Entry::Occupied(mut slot) => {
                    if ins.export_schema(desc.id).is_some()
                        && self.universes[*slot.get()]
                            .as_interns()
                            .is_some_and(|prev| prev.export_schema(desc.id).is_none())
                    {
                        slot.insert(idx);
                    }
                }
            }
        }
        self.universes.push(src);
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.by_type_id.is_empty()
    }

    /// Returns `true` if `cached` disagrees with any freshly decoded [`Interns`] universe in this
    /// link on a shared [`TypeId`]'s [`TypeDescriptor`], [`SpecializedEnumRepr`],
    /// `sentinel_none` / `err_box_ctor`, or [`ExportSchema`].
    pub(super) fn conflicts_with(&self, cached: &Interns) -> bool {
        if self.by_type_id.is_empty() {
            return false;
        }
        if self
            .universes
            .iter()
            .any(|u| u.as_interns().is_some_and(|ins| std::ptr::eq(ins, cached)))
        {
            return false;
        }
        for u in &self.universes {
            let Some(fresh) = u.as_interns() else {
                continue;
            };
            if matches!(
                (cached.types.sentinel_none(), fresh.types.sentinel_none()),
                (Some(a), Some(b)) if a != b
            ) || matches!(
                (cached.types.err_box_ctor(), fresh.types.err_box_ctor()),
                (Some(a), Some(b)) if a != b
            ) {
                return true;
            }
        }
        let check_pair = |tid: TypeId,
                          cached_desc: &mires_object::jir::types::TypeDescriptor,
                          fresh: &Interns|
         -> bool {
            let Some(fresh_desc) = fresh.types.get(tid) else {
                return false;
            };
            if cached.types.specialized_enum_repr(tid) != fresh.types.specialized_enum_repr(tid) {
                return true;
            }
            if !type_descriptors_semantically_equal(cached, cached_desc, fresh, fresh_desc) {
                return true;
            }
            if let (Some(sa), Some(sb)) = (cached.export_schema(tid), fresh.export_schema(tid)) {
                if !export_schemas_semantically_equal(cached, sa, fresh, sb) {
                    return true;
                }
            }
            false
        };
        if self.by_type_id.len() <= cached.types.len() {
            for (&tid, &u_idx) in &self.by_type_id {
                let Some(cached_desc) = cached.types.get(tid) else {
                    continue;
                };
                let Some(fresh) = self.universes[u_idx].as_interns() else {
                    continue;
                };
                if check_pair(tid, cached_desc, fresh) {
                    return true;
                }
            }
        } else {
            for cached_desc in cached.types.iter() {
                let Some(&u_idx) = self.by_type_id.get(&cached_desc.id) else {
                    continue;
                };
                let Some(fresh) = self.universes[u_idx].as_interns() else {
                    continue;
                };
                if check_pair(cached_desc.id, cached_desc, fresh) {
                    return true;
                }
            }
        }
        false
    }
}

#[inline]
fn interns_strs_equal(
    a_ins: &Interns,
    b_ins: &Interns,
    a: mires_object::jir::interns::StrId,
    b: mires_object::jir::interns::StrId,
) -> bool {
    matches!((a_ins.str(a), b_ins.str(b)), (Some(sa), Some(sb)) if sa == sb)
}

#[inline]
fn interns_opt_strs_equal(
    a_ins: &Interns,
    b_ins: &Interns,
    a: Option<mires_object::jir::interns::StrId>,
    b: Option<mires_object::jir::interns::StrId>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(sa), Some(sb)) => interns_strs_equal(a_ins, b_ins, sa, sb),
        _ => false,
    }
}

#[inline]
fn interns_direct_refs_equal(
    a_ins: &Interns,
    b_ins: &Interns,
    a: &mires_object::jir::semantic::DirectItemRef,
    b: &mires_object::jir::semantic::DirectItemRef,
) -> bool {
    a.item == b.item && interns_strs_equal(a_ins, b_ins, a.link_name, b.link_name)
}

#[inline]
fn interns_opt_direct_refs_equal(
    a_ins: &Interns,
    b_ins: &Interns,
    a: Option<&mires_object::jir::semantic::DirectItemRef>,
    b: Option<&mires_object::jir::semantic::DirectItemRef>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(da), Some(db)) => interns_direct_refs_equal(a_ins, b_ins, da, db),
        _ => false,
    }
}

fn fields_semantically_equal(
    a_ins: &Interns,
    b_ins: &Interns,
    a: &[mires_object::jir::types::FieldDescriptor],
    b: &[mires_object::jir::types::FieldDescriptor],
) -> bool {
    use mires_object::jir::types::{FieldDescriptor, FieldKey};
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(fa, fb)| {
            let FieldDescriptor { key, ty, offset } = fa;
            *ty == fb.ty
                && *offset == fb.offset
                && match (*key, fb.key) {
                    (FieldKey::Name(na), FieldKey::Name(nb)) => {
                        interns_strs_equal(a_ins, b_ins, na, nb)
                    }
                    (FieldKey::Index(ia), FieldKey::Index(ib)) => ia == ib,
                    (FieldKey::Transparent, FieldKey::Transparent) => true,
                    _ => false,
                }
        })
}

fn variants_semantically_equal(
    a_ins: &Interns,
    b_ins: &Interns,
    a: &[mires_object::jir::types::VariantDescriptor],
    b: &[mires_object::jir::types::VariantDescriptor],
) -> bool {
    use mires_object::jir::types::VariantDescriptor;
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(va, vb)| {
            let VariantDescriptor {
                name,
                fields,
                logical_discr,
            } = va;
            *logical_discr == vb.logical_discr
                && interns_strs_equal(a_ins, b_ins, *name, vb.name)
                && fields_semantically_equal(a_ins, b_ins, fields.as_slice(), vb.fields.as_slice())
        })
}

fn sigs_semantically_equal(
    a_ins: &Interns,
    b_ins: &Interns,
    a: mires_object::jir::interns::SigId,
    b: mires_object::jir::interns::SigId,
) -> bool {
    use mires_object::jir::types::{SigAbi, SigDescriptor};
    let (Some(sa), Some(sb)) = (a_ins.sigs.get(a), b_ins.sigs.get(b)) else {
        return false;
    };
    let SigDescriptor {
        inputs,
        output,
        abi,
        track_caller,
        unwind,
    } = sa;
    inputs == &sb.inputs
        && *output == sb.output
        && *track_caller == sb.track_caller
        && *unwind == sb.unwind
        && match (*abi, sb.abi) {
            (SigAbi::Rust, SigAbi::Rust) | (SigAbi::C, SigAbi::C) => true,
            (SigAbi::RustCall { spread_arity: x }, SigAbi::RustCall { spread_arity: y }) => x == y,
            (SigAbi::Other(x), SigAbi::Other(y)) => interns_strs_equal(a_ins, b_ins, x, y),
            _ => false,
        }
}

fn coroutines_semantically_equal(
    a_ins: &Interns,
    b_ins: &Interns,
    a: &mires_object::jir::types::CoroutineDesc,
    b: &mires_object::jir::types::CoroutineDesc,
) -> bool {
    use mires_object::jir::types::CoroutineDesc;
    let CoroutineDesc {
        def,
        upvars,
        saved_locals,
        states,
    } = a;
    *def == b.def
        && upvars == &b.upvars
        && states == &b.states
        && saved_locals.len() == b.saved_locals.len()
        && saved_locals
            .iter()
            .zip(b.saved_locals.iter())
            .all(|(sa, sb)| sa.ty == sb.ty && interns_strs_equal(a_ins, b_ins, sa.key, sb.key))
}

fn adt_kinds_semantically_equal(
    a_ins: &Interns,
    b_ins: &Interns,
    a: &mires_object::jir::types::AdtKind,
    b: &mires_object::jir::types::AdtKind,
) -> bool {
    use mires_object::jir::types::AdtKind;
    match (a, b) {
        (
            AdtKind::Struct {
                name: na,
                fields: fa,
                meta: ma,
            },
            AdtKind::Struct {
                name: nb,
                fields: fb,
                meta: mb,
            },
        ) => {
            ma == mb
                && interns_strs_equal(a_ins, b_ins, *na, *nb)
                && fields_semantically_equal(a_ins, b_ins, fa.as_slice(), fb.as_slice())
        }
        (
            AdtKind::Union {
                name: na,
                fields: fa,
                opaque: oa,
            },
            AdtKind::Union {
                name: nb,
                fields: fb,
                opaque: ob,
            },
        ) => {
            oa == ob
                && interns_strs_equal(a_ins, b_ins, *na, *nb)
                && fields_semantically_equal(a_ins, b_ins, fa.as_slice(), fb.as_slice())
        }
        (
            AdtKind::Enum {
                variants: va,
                tag_layout: ta,
                result_ok_variant: ra,
                tag_key: ka,
                meta: ma,
            },
            AdtKind::Enum {
                variants: vb,
                tag_layout: tb,
                result_ok_variant: rb,
                tag_key: kb,
                meta: mb,
            },
        ) => {
            ta == tb
                && ra == rb
                && ma == mb
                && interns_opt_strs_equal(a_ins, b_ins, *ka, *kb)
                && variants_semantically_equal(a_ins, b_ins, va.as_slice(), vb.as_slice())
        }
        (AdtKind::Opaque, AdtKind::Opaque) => true,
        _ => false,
    }
}

fn type_kinds_semantically_equal(
    a_ins: &Interns,
    b_ins: &Interns,
    a: &mires_object::jir::types::TypeKind,
    b: &mires_object::jir::types::TypeKind,
) -> bool {
    use mires_object::jir::types::TypeKind;
    match (a, b) {
        (TypeKind::Bool, TypeKind::Bool)
        | (TypeKind::Char, TypeKind::Char)
        | (TypeKind::Str, TypeKind::Str)
        | (TypeKind::Never, TypeKind::Never) => true,
        (
            TypeKind::Integer {
                signed: s1,
                width: w1,
            },
            TypeKind::Integer {
                signed: s2,
                width: w2,
            },
        ) => s1 == s2 && w1 == w2,
        (TypeKind::Float(f1), TypeKind::Float(f2)) => f1 == f2,
        (TypeKind::Tuple(t1), TypeKind::Tuple(t2)) => t1 == t2,
        (
            TypeKind::Array {
                element: e1,
                length: l1,
            },
            TypeKind::Array {
                element: e2,
                length: l2,
            },
        ) => e1 == e2 && l1 == l2,
        (TypeKind::Slice(e1), TypeKind::Slice(e2))
        | (TypeKind::Pattern(e1), TypeKind::Pattern(e2)) => e1 == e2,
        (
            TypeKind::Reference {
                pointee: p1,
                mutable: m1,
            },
            TypeKind::Reference {
                pointee: p2,
                mutable: m2,
            },
        )
        | (
            TypeKind::RawPointer {
                pointee: p1,
                mutable: m1,
            },
            TypeKind::RawPointer {
                pointee: p2,
                mutable: m2,
            },
        ) => p1 == p2 && m1 == m2,
        (
            TypeKind::Adt {
                def: d1,
                args: a1,
                abi: abi1,
                boundary: b1,
                kind: k1,
            },
            TypeKind::Adt {
                def: d2,
                args: a2,
                abi: abi2,
                boundary: b2,
                kind: k2,
            },
        ) => {
            d1 == d2
                && a1 == a2
                && abi1 == abi2
                && b1 == b2
                && adt_kinds_semantically_equal(a_ins, b_ins, k1, k2)
        }
        (TypeKind::Opaque, _) => false,
        (
            TypeKind::FnDef {
                def: d1,
                sig: s1,
                instance: i1,
            },
            TypeKind::FnDef {
                def: d2,
                sig: s2,
                instance: i2,
            },
        ) => {
            d1 == d2
                && sigs_semantically_equal(a_ins, b_ins, *s1, *s2)
                && interns_opt_direct_refs_equal(a_ins, b_ins, i1.as_ref(), i2.as_ref())
        }
        (TypeKind::FnPtr { sig: s1 }, TypeKind::FnPtr { sig: s2 }) => {
            sigs_semantically_equal(a_ins, b_ins, *s1, *s2)
        }
        (
            TypeKind::Dynamic {
                principal: p1,
                auto: a1,
            },
            TypeKind::Dynamic {
                principal: p2,
                auto: a2,
            },
        ) => p1 == p2 && a1 == a2,
        (
            TypeKind::Closure {
                def: d1,
                upvars: u1,
                fn_pointer_shim: f1,
            },
            TypeKind::Closure {
                def: d2,
                upvars: u2,
                fn_pointer_shim: f2,
            },
        ) => {
            d1 == d2
                && u1 == u2
                && interns_opt_direct_refs_equal(a_ins, b_ins, f1.as_ref(), f2.as_ref())
        }
        (TypeKind::Coroutine(c1), TypeKind::Coroutine(c2)) => {
            coroutines_semantically_equal(a_ins, b_ins, c1, c2)
        }
        (
            TypeKind::CoroutineClosure {
                def: d1,
                upvars: u1,
            },
            TypeKind::CoroutineClosure {
                def: d2,
                upvars: u2,
            },
        ) => d1 == d2 && u1 == u2,
        (TypeKind::Foreign(d1), TypeKind::Foreign(d2)) => d1 == d2,
        _ => false,
    }
}

fn js_facts_semantically_equal(
    a_ins: &Interns,
    b_ins: &Interns,
    a: &mires_object::jir::types::JsFacts,
    b: &mires_object::jir::types::JsFacts,
) -> bool {
    use mires_object::jir::types::{JsFacts, JsShape};
    let JsFacts {
        is_indirect,
        needs_clone,
        crosses_transparent_union,
        transparent,
        peeled,
        byte_element,
        shape,
        is_freeze,
    } = a;
    *is_indirect == b.is_indirect
        && *needs_clone == b.needs_clone
        && *crosses_transparent_union == b.crosses_transparent_union
        && *transparent == b.transparent
        && *peeled == b.peeled
        && *byte_element == b.byte_element
        && *is_freeze == b.is_freeze
        && match (shape, &b.shape) {
            (JsShape::Plain, JsShape::Plain) => true,
            (JsShape::Int(ia), JsShape::Int(ib)) => ia == ib,
            (JsShape::Pointer(pa), JsShape::Pointer(pb)) => pa == pb,
            (JsShape::Enum(ea), JsShape::Enum(eb)) => ea == eb,
            (JsShape::UnsizedTail(ta), JsShape::UnsizedTail(tb)) => ta == tb,
            (JsShape::PositionalFields(fa), JsShape::PositionalFields(fb))
            | (JsShape::Coroutine { upvar_fields: fa }, JsShape::Coroutine { upvar_fields: fb }) => {
                fields_semantically_equal(a_ins, b_ins, fa.as_slice(), fb.as_slice())
            }
            _ => false,
        }
}

fn type_descriptors_semantically_equal(
    a_ins: &Interns,
    a: &mires_object::jir::types::TypeDescriptor,
    b_ins: &Interns,
    b: &mires_object::jir::types::TypeDescriptor,
) -> bool {
    use mires_object::jir::types::TypeDescriptor;
    let TypeDescriptor {
        id,
        name,
        kind,
        layout,
        js,
    } = a;
    *id == b.id
        && *layout == b.layout
        && name.is_none_or(|s| a_ins.str(s).is_some())
        && b.name.is_none_or(|s| b_ins.str(s).is_some())
        && js_facts_semantically_equal(a_ins, b_ins, js, &b.js)
        && type_kinds_semantically_equal(a_ins, b_ins, kind, &b.kind)
}

fn export_schemas_semantically_equal(
    a_ins: &Interns,
    a: &mires_object::jir::types::ExportSchema,
    b_ins: &Interns,
    b: &mires_object::jir::types::ExportSchema,
) -> bool {
    use mires_object::jir::types::{ExportFieldDefault, ExportFieldPolicy};
    a.variant_names().len() == b.variant_names().len()
        && a.variant_names()
            .iter()
            .zip(b.variant_names().iter())
            .all(|(&(va, na), &(vb, nb))| va == vb && interns_strs_equal(a_ins, b_ins, na, nb))
        && a.fields().len() == b.fields().len()
        && a.fields()
            .iter()
            .zip(b.fields().iter())
            .all(|(&(va, fa, pa), &(vb, fb, pb))| {
                va == vb
                    && fa == fb
                    && match (pa, pb) {
                        (
                            ExportFieldPolicy::Omit { default_fn: da },
                            ExportFieldPolicy::Omit { default_fn: db },
                        ) => interns_opt_direct_refs_equal(a_ins, b_ins, da.as_ref(), db.as_ref()),
                        (
                            ExportFieldPolicy::Wire {
                                rename: ra,
                                default: da,
                                skip_if_none: sa,
                            },
                            ExportFieldPolicy::Wire {
                                rename: rb,
                                default: db,
                                skip_if_none: sb,
                            },
                        ) => {
                            sa == sb
                                && interns_opt_strs_equal(a_ins, b_ins, ra, rb)
                                && match (da, db) {
                                    (
                                        ExportFieldDefault::Required,
                                        ExportFieldDefault::Required,
                                    ) => true,
                                    (
                                        ExportFieldDefault::Default(fa),
                                        ExportFieldDefault::Default(fb),
                                    ) => interns_opt_direct_refs_equal(
                                        a_ins,
                                        b_ins,
                                        fa.as_ref(),
                                        fb.as_ref(),
                                    ),
                                    _ => false,
                                }
                        }
                        _ => false,
                    }
            })
}

pub(super) fn hash_enum_repr_slice_for_types(
    enum_repr: &EnumReprPlan,
    types: &TypeTable,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.enum_repr_slice.v1\0");
    match &enum_repr.sentinel_none {
        Some(s) => {
            hasher.write(&[1]);
            hash_str_lp(&mut hasher, s.as_str());
        }
        None => hasher.write(&[0]),
    }
    match &enum_repr.err_box_ctor {
        Some(s) => {
            hasher.write(&[1]);
            hash_str_lp(&mut hasher, s.as_str());
        }
        None => hasher.write(&[0]),
    }
    hasher.write(&[1]);
    for (&ty, tf) in &enum_repr.newtype_erasures {
        if types.get(ty).is_some() {
            hasher.write(&ty.0.to_le_bytes());
            hasher.write(&tf.field.as_u32().to_le_bytes());
            hasher.write(&tf.ty.0.to_le_bytes());
        }
    }
    hasher.write(&[2]);
    for (&ty, &spec) in &enum_repr.decisions {
        if types.get(ty).is_some() {
            hasher.write(&ty.0.to_le_bytes());
            hash_specialized_enum_repr(&mut hasher, spec);
        }
    }
    hasher.write(&[3]);
    for &ty in &enum_repr.immutable_int_tag_enums {
        if types.get(ty).is_some() {
            hasher.write(&ty.0.to_le_bytes());
        }
    }
    hasher.write(&[4]);
    for &ty in &enum_repr.immutable_structs {
        if types.get(ty).is_some() {
            hasher.write(&ty.0.to_le_bytes());
        }
    }
    hasher.finish()
}

/// Computes the deterministic [`PreAbiFnKey`] for `item`, or returns `None` (fail-closed) if the
/// item lacks canonical `ThinSummary` hashes, a backing `Object`, or is ineligible for caching.
pub(super) fn compute_pre_abi_fn_key(
    item: &LinkItem,
    opts: &Opts,
    enum_cache: &mut ObjectEnumReprHashCache<'_>,
) -> Option<PreAbiFnKey> {
    if item.kind != ItemKind::Fn {
        return None;
    }
    let summary = item.jir.summary()?;
    if !summary.has_body() || summary.decline().is_some() {
        return None;
    }
    let semantic_hash = summary.semantic_hash()?;
    let thin = summary.thin().filter(|thin| thin.has_canonical_hashes())?;
    let object = partition::backing_object(&item.jir)?;
    let enum_repr_hash = enum_cache.hash_for_object(object)?;
    let load_origins = partition::needs_origins(opts);
    let fold_runtime_checks = PassConfig::from_opts(opts).fold_runtime_checks();

    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.pre_abi_fn.v2\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hash_str_lp(&mut hasher, item.name.as_str());
    let key_bytes =
        postcard::to_allocvec(&summary.key).expect("SemanticKey serialization is infallible");
    hash_bytes_lp(&mut hasher, &key_bytes);
    hasher.write(&semantic_hash.to_bytes());
    hasher.write(&thin.types_hash.to_bytes());
    hasher.write(&enum_repr_hash.to_bytes());
    hasher.write(&[u8::from(fold_runtime_checks)]);
    let mut requires_origins = false;
    if load_origins {
        hasher.write(&[
            1,
            u8::from(opts.source_map()),
            u8::from(opts.minify().is_enabled()),
        ]);
        hasher.write(&thin.origin_full_hash.to_bytes());
        requires_origins = summary.origin_blob().is_some();
    } else if thin.flags.contains(ThinFlags::MAY_READ_ORIGIN_SPANS) {
        // `thin.origin_full_hash` canonically pins every resolved origin span/inline-stack entry;
        // `CachedPreAbiFn.origins` carries this item's own CGU-matched `OriginTable` so CGU-wide
        // `Interns`/`Origins` checksum churn from unrelated edits never invalidates untouched fns.
        hasher.write(&[2]);
        hasher.write(&thin.origin_full_hash.to_bytes());
        requires_origins = summary.origin_blob().is_some();
    } else {
        hasher.write(&[0]);
    }
    Some(PreAbiFnKey::from_hash_with_origins_required(
        hasher.finish(),
        requires_origins,
    ))
}

/// Builds a reusable `FnBodyHeader` plus per-direct-call boundary types so `LinkJir::EvictedFn`
/// hits reconstruct exact link-specific `boundary_call_tys` without re-decoding S3.
pub(super) fn build_cached_evicted_fn_header(
    fn_body: &FnBody,
    interns: Option<&Interns>,
) -> (FnBodyHeader, Vec<DirectCallBoundaryTys>) {
    let mut caller_location_tys = Vec::new();
    let mut has_host_block_or_extern = false;
    let mut boundary_call_tys = Vec::new();
    let mut boundary_host_helpers = Vec::new();
    let mut std_call_crates = Vec::new();
    let mut direct_call_boundary_tys = Vec::new();
    for block in &fn_body.blocks {
        let Terminator::Call(call) = &block.terminator else {
            continue;
        };
        if let CallSemantic::Standard(op) = call.semantic {
            if let Callee::Direct(callee_ref) = &call.callee {
                let entry = (op, callee_ref.item.definition.crate_id);
                if !std_call_crates.contains(&entry) {
                    std_call_crates.push(entry);
                }
            }
        }
        if crate::link::emit::host_call_may_expose_box_sym(interns, call) {
            has_host_block_or_extern = true;
        }
        if let Some(interns) = interns {
            let types = &interns.types;
            if let Callee::Intrinsic { name, .. } = &call.callee {
                if interns.str(*name) == Some("caller_location") {
                    let loc_ty = crate::lower::js::value::pointee_of(types, call.destination.ty)
                        .unwrap_or(call.destination.ty);
                    caller_location_tys.push(types.peeled(loc_ty));
                }
            }
            let non_direct_boundary =
                matches!(
                    call.semantic,
                    CallSemantic::Host(_) | CallSemantic::RawParts
                ) || (matches!(call.callee, Callee::Foreign { .. } | Callee::Runtime { .. })
                    && !crate::plan::enum_repr::is_representation_opaque_runtime(
                        &call.callee,
                        interns,
                    ));
            if non_direct_boundary {
                for arg in &call.arguments {
                    boundary_call_tys.push(arg.ty);
                }
                boundary_call_tys.push(call.destination.ty);
                if let Some(host) = call.semantic.host_payload() {
                    for (_, helper) in host.helpers() {
                        boundary_host_helpers.push(helper.item);
                    }
                }
            } else if let Callee::Direct(target) = &call.callee {
                let mut tys = Vec::with_capacity(call.arguments.len() + 1);
                for arg in &call.arguments {
                    tys.push(arg.ty);
                }
                tys.push(call.destination.ty);
                let link_name = interns
                    .str(target.link_name)
                    .map(|s| JsName::new(s.to_owned()));
                direct_call_boundary_tys.push(DirectCallBoundaryTys {
                    item: target.item,
                    link_name,
                    tys,
                });
            }
        }
    }
    let base_header = FnBodyHeader {
        item: fn_body.item,
        semantic: fn_body.semantic,
        signature: fn_body.signature.clone(),
        caller_location_tys,
        has_host_block_or_extern,
        boundary_call_tys,
        boundary_host_helpers,
        std_call_crates,
    };
    (base_header, direct_call_boundary_tys)
}

/// Appends direct-call boundary types whose callee is NOT lowered in the current link onto a
/// cached `FnBodyHeader` (matching `phase_c::build_evicted_fn_header` identically).
pub(super) fn finalize_evicted_fn_header(
    base: &FnBodyHeader,
    direct_calls: &[DirectCallBoundaryTys],
    live_jir_fn_ids: &HashSet<ItemId>,
    live_jir_fn_names: &HashSet<&str>,
) -> FnBodyHeader {
    let mut header = base.clone();
    for call in direct_calls {
        let lowered = live_jir_fn_ids.contains(&call.item)
            || call
                .link_name
                .as_ref()
                .is_some_and(|n| live_jir_fn_names.contains(n.as_str()));
        if !lowered {
            header.boundary_call_tys.extend(call.tys.iter().copied());
        }
    }
    header
}

/// Zero-clone in-place variant of [`finalize_evicted_fn_header`] for an `EvictedFn` header
/// already initialized from `base`: skips cloning completely when every direct call is lowered.
pub(super) fn finalize_evicted_fn_header_in_place(
    header: &mut FnBodyHeader,
    base: &FnBodyHeader,
    direct_calls: &[DirectCallBoundaryTys],
    live_jir_fn_ids: &HashSet<ItemId>,
    live_jir_fn_names: &HashSet<&str>,
) {
    let any_unlowered = direct_calls.iter().any(|call| {
        !(live_jir_fn_ids.contains(&call.item)
            || call
                .link_name
                .as_ref()
                .is_some_and(|n| live_jir_fn_names.contains(n.as_str())))
    });
    if !any_unlowered {
        if header.boundary_call_tys.len() != base.boundary_call_tys.len() {
            header.boundary_call_tys.clone_from(&base.boundary_call_tys);
        }
        return;
    }
    if header.boundary_call_tys.len() >= base.boundary_call_tys.len() {
        header
            .boundary_call_tys
            .truncate(base.boundary_call_tys.len());
    } else {
        header.boundary_call_tys.clone_from(&base.boundary_call_tys);
    }
    for call in direct_calls {
        let lowered = live_jir_fn_ids.contains(&call.item)
            || call
                .link_name
                .as_ref()
                .is_some_and(|n| live_jir_fn_names.contains(n.as_str()));
        if !lowered {
            header.boundary_call_tys.extend(call.tys.iter().copied());
        }
    }
}

// -------------------------------------------------------------------------------------------
// Canonical structural hashing for `Func` and `TypeTable` closures
// -------------------------------------------------------------------------------------------

struct StdHasher128<'a>(&'a mut Hasher128);

impl std::hash::Hasher for StdHasher128<'_> {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.0.write(bytes);
    }

    #[inline]
    fn finish(&self) -> u64 {
        0
    }
}

fn hash_std<T: std::hash::Hash>(hasher: &mut Hasher128, value: &T) {
    let mut adapter = StdHasher128(hasher);
    value.hash(&mut adapter);
}

#[inline]
fn hash_postcard_small<T: serde::Serialize>(hasher: &mut Hasher128, value: &T) {
    let mut buf = [0u8; 64];
    match postcard::to_slice(value, &mut buf) {
        Ok(slice) => hash_bytes_lp(hasher, slice),
        Err(_) => {
            let bytes = postcard::to_allocvec(value).expect("postcard serialization is infallible");
            hash_bytes_lp(hasher, &bytes);
        }
    }
}

#[derive(Clone, Copy)]
enum InternsHashMode<'a> {
    Canonical(&'a Interns),
    Raw,
}

trait TypeCollector {
    fn record(&mut self, ty: TypeId);
}

impl TypeCollector for BTreeSet<TypeId> {
    #[inline]
    fn record(&mut self, ty: TypeId) {
        self.insert(ty);
    }
}

impl TypeCollector for Vec<TypeId> {
    #[inline]
    fn record(&mut self, ty: TypeId) {
        self.push(ty);
    }
}

struct NoopTypeCollector;

impl TypeCollector for NoopTypeCollector {
    #[inline]
    fn record(&mut self, _ty: TypeId) {}
}

fn hash_resolved_str(hasher: &mut Hasher128, id: StrId, interns: &Interns) {
    match interns.str(id) {
        Some(s) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, s);
        }
        None => {
            hasher.write(&[0]);
            hasher.write(&id.0.to_le_bytes());
        }
    }
}

#[inline]
fn hash_resolved_str_mode(hasher: &mut Hasher128, id: StrId, mode: InternsHashMode<'_>) {
    match mode {
        InternsHashMode::Canonical(interns) => hash_resolved_str(hasher, id, interns),
        InternsHashMode::Raw => hasher.write(&id.0.to_le_bytes()),
    }
}

#[inline]
fn hash_resolved_bytes_mode(hasher: &mut Hasher128, id: BytesId, mode: InternsHashMode<'_>) {
    match mode {
        InternsHashMode::Canonical(interns) => match interns.bytes(id) {
            Some(b) => {
                hasher.write(&[1]);
                hash_bytes_lp(hasher, b);
            }
            None => {
                hasher.write(&[0]);
                hasher.write(&id.0.to_le_bytes());
            }
        },
        InternsHashMode::Raw => hasher.write(&id.0.to_le_bytes()),
    }
}

fn hash_direct_item_ref(hasher: &mut Hasher128, target: DirectItemRef, interns: &Interns) {
    hash_std(hasher, &target.item);
    hash_resolved_str(hasher, target.link_name, interns);
}

#[inline]
fn hash_direct_item_ref_mode(
    hasher: &mut Hasher128,
    target: DirectItemRef,
    mode: InternsHashMode<'_>,
) {
    hash_std(hasher, &target.item);
    hash_resolved_str_mode(hasher, target.link_name, mode);
}

fn hash_caller_location_mode(
    hasher: &mut Hasher128,
    loc: mires_object::jir::origin::CallerLocation,
    mode: InternsHashMode<'_>,
) {
    match loc {
        mires_object::jir::origin::CallerLocation::None => hasher.write(&[0]),
        mires_object::jir::origin::CallerLocation::Forward => hasher.write(&[1]),
        mires_object::jir::origin::CallerLocation::Site(fact_id) => {
            hasher.write(&[2]);
            match mode {
                InternsHashMode::Canonical(interns) => match interns.source_fact(fact_id) {
                    Some(fact) => {
                        hasher.write(&[1]);
                        hash_resolved_str(hasher, fact.file, interns);
                        hasher.write(&fact.line.to_le_bytes());
                        hasher.write(&fact.col.to_le_bytes());
                    }
                    None => {
                        hasher.write(&[0]);
                        hasher.write(&fact_id.0.to_le_bytes());
                    }
                },
                InternsHashMode::Raw => hasher.write(&fact_id.0.to_le_bytes()),
            }
        }
        mires_object::jir::origin::CallerLocation::NotTracked => hasher.write(&[3]),
    }
}

fn hash_const_tree<T: TypeCollector>(
    hasher: &mut Hasher128,
    tree: &ConstTree,
    mode: InternsHashMode<'_>,
    tys: &mut T,
) {
    match tree {
        ConstTree::Unit => hasher.write(&[0]),
        ConstTree::Scalar { bits, width } => {
            hasher.write(&[1]);
            hasher.write(&bits.to_le_bytes());
            hash_std(hasher, width);
        }
        ConstTree::Str(id) => {
            hasher.write(&[2]);
            hash_resolved_str_mode(hasher, *id, mode);
        }
        ConstTree::Aggregate(fields) => {
            hasher.write(&[3]);
            hasher.write(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                hash_const_tree(hasher, f, mode, tys);
            }
        }
        ConstTree::Variant { variant, fields } => {
            hasher.write(&[4]);
            hasher.write(&variant.0.to_le_bytes());
            hasher.write(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                hash_const_tree(hasher, f, mode, tys);
            }
        }
        ConstTree::Reference(inner) => {
            hasher.write(&[5]);
            hash_const_tree(hasher, inner, mode, tys);
        }
        ConstTree::Slice(elems) => {
            hasher.write(&[6]);
            hasher.write(&(elems.len() as u64).to_le_bytes());
            for e in elems {
                hash_const_tree(hasher, e, mode, tys);
            }
        }
        ConstTree::Global { target, offset } => {
            hasher.write(&[7]);
            match *target {
                GlobalReference::Function(dir) => {
                    hasher.write(&[0]);
                    hash_direct_item_ref_mode(hasher, dir, mode);
                }
                GlobalReference::Static(sref) => {
                    hasher.write(&[1]);
                    hash_std(hasher, &sref.definition);
                    hash_resolved_str_mode(hasher, sref.link_name, mode);
                }
                GlobalReference::Type(ty) => {
                    hasher.write(&[2]);
                    hasher.write(&ty.0.to_le_bytes());
                    tys.record(ty);
                }
            }
            hasher.write(&offset.to_le_bytes());
        }
        ConstTree::Address(addr) => {
            hasher.write(&[8]);
            hasher.write(&addr.to_le_bytes());
        }
        ConstTree::Dyn {
            data,
            concrete,
            vtable,
        } => {
            hasher.write(&[9]);
            hash_const_tree(hasher, data, mode, tys);
            hasher.write(&concrete.0.to_le_bytes());
            tys.record(*concrete);
            hash_resolved_str_mode(hasher, *vtable, mode);
        }
        ConstTree::SliceAddress { address, length } => {
            hasher.write(&[10]);
            hasher.write(&address.to_le_bytes());
            hasher.write(&length.to_le_bytes());
        }
        ConstTree::StaticField { target, path } => {
            hasher.write(&[11]);
            hash_std(hasher, &target.definition);
            hash_resolved_str_mode(hasher, target.link_name, mode);
            hasher.write(&(path.len() as u64).to_le_bytes());
            for step in path {
                match *step {
                    StaticStep::Field(s) => {
                        hasher.write(&[0]);
                        hash_resolved_str_mode(hasher, s, mode);
                    }
                    StaticStep::Index(i) => {
                        hasher.write(&[1]);
                        hasher.write(&i.to_le_bytes());
                    }
                }
            }
        }
        ConstTree::StaticSlice {
            target,
            path,
            start,
            length,
        } => {
            hasher.write(&[12]);
            hash_std(hasher, &target.definition);
            hash_resolved_str_mode(hasher, target.link_name, mode);
            hasher.write(&(path.len() as u64).to_le_bytes());
            for step in path {
                match *step {
                    StaticStep::Field(s) => {
                        hasher.write(&[0]);
                        hash_resolved_str_mode(hasher, s, mode);
                    }
                    StaticStep::Index(i) => {
                        hasher.write(&[1]);
                        hasher.write(&i.to_le_bytes());
                    }
                }
            }
            hasher.write(&start.to_le_bytes());
            hasher.write(&length.to_le_bytes());
        }
        ConstTree::ConstSlot { index, elements } => {
            hasher.write(&[13]);
            hasher.write(&index.to_le_bytes());
            hasher.write(&(elements.len() as u64).to_le_bytes());
            for e in elements {
                hash_const_tree(hasher, e, mode, tys);
            }
        }
    }
}

fn hash_host_payload(hasher: &mut Hasher128, payload: &HostPayload, mode: InternsHashMode<'_>) {
    match payload {
        HostPayload::Extern(id) => {
            hasher.write(&[0]);
            hash_resolved_bytes_mode(hasher, *id, mode);
        }
        HostPayload::Block(id) => {
            hasher.write(&[1]);
            hash_resolved_bytes_mode(hasher, *id, mode);
        }
        HostPayload::Marker {
            section,
            def,
            helpers,
        } => {
            hasher.write(&[2]);
            hash_resolved_str_mode(hasher, *section, mode);
            hash_std(hasher, def);
            hasher.write(&(helpers.len() as u64).to_le_bytes());
            for &(key, helper) in helpers {
                hash_resolved_str_mode(hasher, key, mode);
                hash_direct_item_ref_mode(hasher, helper, mode);
            }
        }
        HostPayload::Map { marker } => {
            hasher.write(&[3]);
            hash_resolved_str_mode(hasher, *marker, mode);
        }
    }
}

fn hash_root_and_path<T: TypeCollector>(
    hasher: &mut Hasher128,
    root: Root,
    path: &[Proj],
    tys: &mut T,
) {
    match root {
        Root::Value(v) => {
            hasher.write(&[0]);
            hasher.write(&v.0.to_le_bytes());
        }
        Root::Cell(c) => {
            hasher.write(&[1]);
            hasher.write(&c.0.to_le_bytes());
        }
    }
    hasher.write(&(path.len() as u64).to_le_bytes());
    for proj in path {
        match *proj {
            Proj::Deref => hasher.write(&[0]),
            Proj::Field { field, ty } => {
                hasher.write(&[1]);
                hasher.write(&field.to_le_bytes());
                hasher.write(&ty.0.to_le_bytes());
                tys.record(ty);
            }
            Proj::Index(v) => {
                hasher.write(&[2]);
                hasher.write(&v.0.to_le_bytes());
            }
            Proj::ConstantIndex {
                offset,
                min_length,
                from_end,
            } => {
                hasher.write(&[3]);
                hasher.write(&offset.to_le_bytes());
                hasher.write(&min_length.to_le_bytes());
                hasher.write(&[u8::from(from_end)]);
            }
            Proj::Subslice { from, to, from_end } => {
                hasher.write(&[4]);
                hasher.write(&from.to_le_bytes());
                hasher.write(&to.to_le_bytes());
                hasher.write(&[u8::from(from_end)]);
            }
            Proj::Downcast { variant } => {
                hasher.write(&[5]);
                hasher.write(&variant.to_le_bytes());
            }
        }
    }
}

fn hash_block_target(hasher: &mut Hasher128, target: &BlockTarget) {
    hasher.write(&target.block.0.to_le_bytes());
    hasher.write(&(target.args.len() as u64).to_le_bytes());
    for v in &target.args {
        hasher.write(&v.0.to_le_bytes());
    }
}

fn hash_call_op<T: TypeCollector>(
    hasher: &mut Hasher128,
    callee: RCallee,
    args: &[mires_jir_ssa::repr::ValueId],
    track_caller: mires_object::jir::CallerLocation,
    semantic: &CallSemantic,
    mode: InternsHashMode<'_>,
    tys: &mut T,
) {
    match callee {
        RCallee::Direct { item, link_name } => {
            hasher.write(&[0]);
            hash_std(hasher, &item);
            hash_resolved_str_mode(hasher, link_name, mode);
        }
        RCallee::Foreign { definition, symbol } => {
            hasher.write(&[1]);
            hash_std(hasher, &definition);
            hash_resolved_str_mode(hasher, symbol, mode);
        }
        RCallee::Indirect {
            function,
            signature,
        } => {
            hasher.write(&[2]);
            hasher.write(&function.0.to_le_bytes());
            hasher.write(&signature.0.to_le_bytes());
            tys.record(signature);
        }
        RCallee::Virtual { slot, receiver } => {
            hasher.write(&[3]);
            hasher.write(&slot.to_le_bytes());
            hasher.write(&receiver.0.to_le_bytes());
            tys.record(receiver);
        }
        RCallee::Runtime { member, sysroot } => {
            hasher.write(&[4, u8::from(sysroot)]);
            hash_resolved_str_mode(hasher, member, mode);
        }
        RCallee::Nop => hasher.write(&[5]),
    }
    hasher.write(&(args.len() as u64).to_le_bytes());
    for a in args {
        hasher.write(&a.0.to_le_bytes());
    }
    hash_caller_location_mode(hasher, track_caller, mode);
    match semantic {
        CallSemantic::Ordinary => hasher.write(&[0]),
        CallSemantic::Standard(op) => {
            hasher.write(&[1]);
            hash_std(hasher, op);
        }
        CallSemantic::Host(payload) => {
            hasher.write(&[2]);
            hash_host_payload(hasher, payload, mode);
        }
        CallSemantic::RawParts => hasher.write(&[3]),
        CallSemantic::GlobalAllocator => hasher.write(&[4]),
    }
}

fn hash_assert_msg(hasher: &mut Hasher128, msg: &AssertMessage<mires_jir_ssa::repr::ValueId>) {
    match msg {
        AssertMessage::BoundsCheck { length, index } => {
            hasher.write(&[0]);
            hasher.write(&length.0.to_le_bytes());
            hasher.write(&index.0.to_le_bytes());
        }
        AssertMessage::Overflow { op, left, right } => {
            hasher.write(&[1]);
            hash_postcard_small(hasher, op);
            hasher.write(&left.0.to_le_bytes());
            hasher.write(&right.0.to_le_bytes());
        }
        AssertMessage::OverflowNeg(v) => {
            hasher.write(&[2]);
            hasher.write(&v.0.to_le_bytes());
        }
        AssertMessage::DivisionByZero(v) => {
            hasher.write(&[3]);
            hasher.write(&v.0.to_le_bytes());
        }
        AssertMessage::RemainderByZero(v) => {
            hasher.write(&[4]);
            hasher.write(&v.0.to_le_bytes());
        }
        AssertMessage::ResumedAfterReturn(k) => {
            hasher.write(&[5]);
            hash_postcard_small(hasher, k);
        }
        AssertMessage::ResumedAfterPanic(k) => {
            hasher.write(&[6]);
            hash_postcard_small(hasher, k);
        }
        AssertMessage::ResumedAfterDrop(k) => {
            hasher.write(&[7]);
            hash_postcard_small(hasher, k);
        }
        AssertMessage::MisalignedPointer { required, found } => {
            hasher.write(&[8]);
            hasher.write(&required.0.to_le_bytes());
            hasher.write(&found.0.to_le_bytes());
        }
        AssertMessage::NullPointer => hasher.write(&[9]),
        AssertMessage::NullReference => hasher.write(&[10]),
        AssertMessage::InvalidEnum(v) => {
            hasher.write(&[11]);
            hasher.write(&v.0.to_le_bytes());
        }
    }
}

#[inline]
fn hash_opt_u32(hasher: &mut Hasher128, val: Option<u32>) {
    match val {
        Some(v) => {
            hasher.write(&[1]);
            hasher.write(&v.to_le_bytes());
        }
        None => hasher.write(&[0]),
    }
}

fn hash_op<T: TypeCollector>(
    hasher: &mut Hasher128,
    op: &Op,
    mode: InternsHashMode<'_>,
    hash_origins: bool,
    tys: &mut T,
) {
    hash_opt_u32(hasher, op.result.map(|v| v.0));
    if hash_origins {
        hasher.write(&op.origin.0.to_le_bytes());
    }
    match &op.kind {
        OpKind::Const(tree) => {
            hasher.write(&[0]);
            hash_const_tree(hasher, tree, mode, tys);
        }
        OpKind::Copy(v) => {
            hasher.write(&[1]);
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::Move(v) => {
            hasher.write(&[2]);
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::Aggregate {
            ty,
            variant,
            active_field,
            fields,
        } => {
            hasher.write(&[3]);
            hasher.write(&ty.0.to_le_bytes());
            tys.record(*ty);
            hasher.write(&variant.to_le_bytes());
            hash_opt_u32(hasher, *active_field);
            hasher.write(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                hasher.write(&f.0.to_le_bytes());
            }
        }
        OpKind::Repeat { v, count } => {
            hasher.write(&[4]);
            hasher.write(&v.0.to_le_bytes());
            hasher.write(&count.to_le_bytes());
        }
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            hasher.write(&[5]);
            hasher.write(&base.0.to_le_bytes());
            hash_opt_u32(hasher, *variant);
            hasher.write(&field.to_le_bytes());
        }
        OpKind::SetField {
            base,
            variant,
            field,
            v,
        } => {
            hasher.write(&[6]);
            hasher.write(&base.0.to_le_bytes());
            hash_opt_u32(hasher, *variant);
            hasher.write(&field.to_le_bytes());
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::Discriminant(v) => {
            hasher.write(&[7]);
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::SetDiscriminant { base, variant } => {
            hasher.write(&[8]);
            hasher.write(&base.0.to_le_bytes());
            hasher.write(&variant.to_le_bytes());
        }
        OpKind::CellAlloc(c) => {
            hasher.write(&[9]);
            hasher.write(&c.0.to_le_bytes());
        }
        OpKind::CellLoad(c) => {
            hasher.write(&[10]);
            hasher.write(&c.0.to_le_bytes());
        }
        OpKind::CellStore { cell, v } => {
            hasher.write(&[11]);
            hasher.write(&cell.0.to_le_bytes());
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::BorrowView {
            root,
            path,
            mutable,
        } => {
            hasher.write(&[12, u8::from(*mutable)]);
            hash_root_and_path(hasher, *root, path, tys);
        }
        OpKind::RawView {
            root,
            path,
            mutable,
        } => {
            hasher.write(&[13, u8::from(*mutable)]);
            hash_root_and_path(hasher, *root, path, tys);
        }
        OpKind::SliceView { ptr, len } => {
            hasher.write(&[14]);
            hasher.write(&ptr.0.to_le_bytes());
            hasher.write(&len.0.to_le_bytes());
        }
        OpKind::Deref(v) => {
            hasher.write(&[15]);
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::StoreThrough { ptr, v } => {
            hasher.write(&[16]);
            hasher.write(&ptr.0.to_le_bytes());
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::Binary { op, l, r, ty } => {
            hasher.write(&[17]);
            hash_postcard_small(hasher, op);
            hasher.write(&l.0.to_le_bytes());
            hasher.write(&r.0.to_le_bytes());
            hasher.write(&ty.0.to_le_bytes());
            tys.record(*ty);
        }
        OpKind::Unary { op, v, ty } => {
            hasher.write(&[18]);
            hash_postcard_small(hasher, op);
            hasher.write(&v.0.to_le_bytes());
            hasher.write(&ty.0.to_le_bytes());
            tys.record(*ty);
        }
        OpKind::Cast { kind, v, from, to } => {
            hasher.write(&[19]);
            hash_postcard_small(hasher, kind);
            hasher.write(&v.0.to_le_bytes());
            hasher.write(&from.0.to_le_bytes());
            hasher.write(&to.0.to_le_bytes());
            tys.record(*from);
            tys.record(*to);
        }
        OpKind::Call {
            callee,
            args,
            track_caller,
            semantic,
        } => {
            hasher.write(&[20]);
            hash_call_op(hasher, *callee, args, *track_caller, semantic, mode, tys);
        }
        OpKind::Intrinsic {
            name,
            types,
            fallback,
            args,
            track_caller,
        } => {
            hasher.write(&[21]);
            hash_resolved_str_mode(hasher, *name, mode);
            hasher.write(&(types.len() as u64).to_le_bytes());
            for &ty in types {
                hasher.write(&ty.0.to_le_bytes());
                tys.record(ty);
            }
            match fallback {
                Some(dir) => {
                    hasher.write(&[1]);
                    hash_direct_item_ref_mode(hasher, *dir, mode);
                }
                None => hasher.write(&[0]),
            }
            hasher.write(&(args.len() as u64).to_le_bytes());
            for a in args {
                hasher.write(&a.0.to_le_bytes());
            }
            hash_caller_location_mode(hasher, *track_caller, mode);
        }
        OpKind::Host { payload, args } => {
            hasher.write(&[22]);
            hash_host_payload(hasher, payload, mode);
            hasher.write(&(args.len() as u64).to_le_bytes());
            for a in args {
                hasher.write(&a.0.to_le_bytes());
            }
        }
        OpKind::Drop { root, path, glue } => {
            hasher.write(&[23]);
            hash_root_and_path(hasher, *root, path, tys);
            match *glue {
                DropGlue::None => hasher.write(&[0]),
                DropGlue::Direct(dir) => {
                    hasher.write(&[1]);
                    hash_direct_item_ref_mode(hasher, dir, mode);
                }
                DropGlue::Dynamic => hasher.write(&[2]),
            }
        }
        OpKind::Assert {
            cond,
            expected,
            msg,
            track_caller,
        } => {
            hasher.write(&[24, u8::from(*expected)]);
            hasher.write(&cond.0.to_le_bytes());
            hash_assert_msg(hasher, msg);
            hash_caller_location_mode(hasher, *track_caller, mode);
        }
        OpKind::SpillRead(slot) => {
            hasher.write(&[25]);
            hasher.write(&slot.get().to_le_bytes());
        }
        OpKind::SpillWrite { index, v } => {
            hasher.write(&[26]);
            hasher.write(&index.get().to_le_bytes());
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::NativeMap(op) => {
            hasher.write(&[27]);
            hash_std(hasher, op.as_ref());
            tys.record(op.meta.map_ty);
            tys.record(op.meta.key_ty);
            if let Some(vty) = op.meta.val_ty() {
                tys.record(vty);
            }
        }
        OpKind::VtableEq { fat, vtable } => {
            hasher.write(&[28]);
            hasher.write(&fat.0.to_le_bytes());
            hash_resolved_str_mode(hasher, *vtable, mode);
        }
        OpKind::NativeRc(op) => {
            hasher.write(&[29]);
            hash_std(hasher, op.as_ref());
            op.for_each_type(|ty| tys.record(ty));
        }
        OpKind::NativeVec(op) => {
            hasher.write(&[30]);
            hash_std(hasher, op.as_ref());
            op.for_each_type(|ty| tys.record(ty));
        }
        OpKind::SoaVec(op) => {
            hasher.write(&[31]);
            hash_std(hasher, op.as_ref());
            op.for_each_type(|ty| tys.record(ty));
        }
    }
}

fn hash_func_impl<T: TypeCollector>(
    hasher: &mut Hasher128,
    func: &Func,
    mode: InternsHashMode<'_>,
    hash_origins: bool,
    collected_tys: &mut T,
) {
    hash_std(hasher, &func.item);
    hash_postcard_small(hasher, &func.sig.abi);
    hasher.write(&(func.sig.arguments.len() as u64).to_le_bytes());
    for &arg_ty in &func.sig.arguments {
        hasher.write(&arg_ty.0.to_le_bytes());
        collected_tys.record(arg_ty);
    }
    hasher.write(&func.sig.result.0.to_le_bytes());
    collected_tys.record(func.sig.result);

    hasher.write(&(func.values.len() as u64).to_le_bytes());
    for vdef in &func.values {
        hasher.write(&vdef.ty.0.to_le_bytes());
        hasher.write(&[vdef.carrier as u8]);
        if hash_origins {
            hasher.write(&vdef.origin.0.to_le_bytes());
        }
        collected_tys.record(vdef.ty);
    }

    hasher.write(&(func.cells.len() as u64).to_le_bytes());
    for cdef in &func.cells {
        hasher.write(&cdef.ty.0.to_le_bytes());
        hasher.write(&[u8::from(cdef.boxed), u8::from(cdef.preserve_identity)]);
        if hash_origins {
            hasher.write(&cdef.origin.0.to_le_bytes());
        }
        collected_tys.record(cdef.ty);
    }

    hasher.write(&(func.blocks.len() as u64).to_le_bytes());
    for block in &func.blocks {
        hasher.write(&(block.params.len() as u64).to_le_bytes());
        for p in &block.params {
            hasher.write(&p.0.to_le_bytes());
        }
        hasher.write(&(block.plain_ops.len() as u64).to_le_bytes());
        for op in &block.plain_ops {
            hash_op(hasher, op, mode, hash_origins, collected_tys);
        }
        match &block.term {
            RTerm::Goto(target) => {
                hasher.write(&[0]);
                hash_block_target(hasher, target);
            }
            RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } => {
                hasher.write(&[1]);
                hasher.write(&scrut.0.to_le_bytes());
                hasher.write(&scrut_ty.0.to_le_bytes());
                collected_tys.record(*scrut_ty);
                hasher.write(&(cases.len() as u64).to_le_bytes());
                for case in cases {
                    hasher.write(&case.value.to_le_bytes());
                    hash_block_target(hasher, &case.target);
                }
                hash_block_target(hasher, default);
            }
            RTerm::Return(val) => {
                hasher.write(&[2]);
                match val {
                    Some(v) => {
                        hasher.write(&[1]);
                        hasher.write(&v.0.to_le_bytes());
                    }
                    None => hasher.write(&[0]),
                }
            }
            RTerm::Unreachable => hasher.write(&[3]),
            RTerm::Throw(val) => {
                hasher.write(&[4]);
                match val {
                    Some(v) => {
                        hasher.write(&[1]);
                        hasher.write(&v.0.to_le_bytes());
                    }
                    None => hasher.write(&[0]),
                }
            }
            RTerm::Invoke { op, normal, unwind } => {
                hasher.write(&[5]);
                hash_op(hasher, op, mode, hash_origins, collected_tys);
                hash_block_target(hasher, normal);
                hash_block_target(hasher, unwind);
            }
        }
    }
}

/// Exhaustively hashes `func`'s structure into `hasher`, resolving every `StrId` / `BytesId` /
/// `SourceFactId` through `interns` so CGU-local index renumbering cannot trigger false misses,
/// while recording all referenced `TypeId`s into `collected_tys`.
pub(super) fn hash_func_canonical(
    hasher: &mut Hasher128,
    func: &Func,
    interns: &Interns,
    hash_origins: bool,
    collected_tys: &mut BTreeSet<TypeId>,
) {
    hash_func_impl(
        hasher,
        func,
        InternsHashMode::Canonical(interns),
        hash_origins,
        collected_tys,
    );
}

/// Like [`hash_func_canonical`], appending referenced `TypeId`s into a reusable `Vec<TypeId>`
/// (caller sorts + dedups once per function to avoid per-op `BTreeSet` allocations).
pub(super) fn hash_func_canonical_vec(
    hasher: &mut Hasher128,
    func: &Func,
    interns: &Interns,
    hash_origins: bool,
    collected_tys: &mut Vec<TypeId>,
) {
    hash_func_impl(
        hasher,
        func,
        InternsHashMode::Canonical(interns),
        hash_origins,
        collected_tys,
    );
}

/// Exhaustively hashes `func`'s raw structure using raw `StrId` / `BytesId` / `SourceFactId` /
/// `TypeId` indices without resolving through `Interns` or collecting types. Valid ONLY when the
/// caller independently proves identical immutable `Interns` via ABA-free `Arc::ptr_eq`.
pub(super) fn hash_func_raw(hasher: &mut Hasher128, func: &Func) {
    let mut noop = NoopTypeCollector;
    hash_func_impl(hasher, func, InternsHashMode::Raw, false, &mut noop);
}

fn hash_sig_id(
    hasher: &mut Hasher128,
    sig_id: SigId,
    interns: &Interns,
    queue: &mut VecDeque<TypeId>,
    visited: &mut BTreeSet<TypeId>,
) {
    match interns.sigs.get(sig_id) {
        Some(sig) => {
            hasher.write(&[1]);
            hasher.write(&(sig.inputs.len() as u64).to_le_bytes());
            for &ty in &sig.inputs {
                hasher.write(&ty.0.to_le_bytes());
                if visited.insert(ty) {
                    queue.push_back(ty);
                }
            }
            hasher.write(&sig.output.0.to_le_bytes());
            if visited.insert(sig.output) {
                queue.push_back(sig.output);
            }
            match sig.abi {
                SigAbi::Rust => hasher.write(&[0]),
                SigAbi::RustCall { spread_arity } => {
                    hasher.write(&[1]);
                    match spread_arity {
                        Some(a) => {
                            hasher.write(&[1]);
                            hasher.write(&a.to_le_bytes());
                        }
                        None => hasher.write(&[0]),
                    }
                }
                SigAbi::C => hasher.write(&[2]),
                SigAbi::Other(s) => {
                    hasher.write(&[3]);
                    hash_resolved_str(hasher, s, interns);
                }
            }
            hasher.write(&[u8::from(sig.track_caller), u8::from(sig.unwind)]);
        }
        None => hasher.write(&[0]),
    }
}

fn hash_field_descriptors(
    hasher: &mut Hasher128,
    fields: &[FieldDescriptor],
    interns: &Interns,
    queue: &mut VecDeque<TypeId>,
    visited: &mut BTreeSet<TypeId>,
) {
    hasher.write(&(fields.len() as u64).to_le_bytes());
    for field in fields {
        match field.key {
            FieldKey::Name(s) => {
                hasher.write(&[0]);
                hash_resolved_str(hasher, s, interns);
            }
            FieldKey::Index(i) => {
                hasher.write(&[1]);
                hasher.write(&i.to_le_bytes());
            }
            FieldKey::Transparent => hasher.write(&[2]),
        }
        hasher.write(&field.ty.0.to_le_bytes());
        hasher.write(&field.offset.to_le_bytes());
        if visited.insert(field.ty) {
            queue.push_back(field.ty);
        }
    }
}

fn hash_js_shape(
    hasher: &mut Hasher128,
    shape: &JsShape,
    interns: &Interns,
    queue: &mut VecDeque<TypeId>,
    visited: &mut BTreeSet<TypeId>,
) {
    match shape {
        JsShape::Plain => hasher.write(&[0]),
        JsShape::Int(int) => {
            hasher.write(&[1, u8::from(int.signed)]);
            hash_std(hasher, &int.width);
        }
        JsShape::Pointer(form) => {
            hasher.write(&[2]);
            let b = postcard::to_allocvec(form).expect("PointerForm serialization is infallible");
            hash_bytes_lp(hasher, &b);
        }
        JsShape::Enum(repr) => {
            hasher.write(&[3]);
            let b = postcard::to_allocvec(repr).expect("WireEnumRepr serialization is infallible");
            hash_bytes_lp(hasher, &b);
        }
        JsShape::UnsizedTail(tf) => {
            hasher.write(&[4]);
            hasher.write(&tf.field.as_u32().to_le_bytes());
            hasher.write(&tf.ty.0.to_le_bytes());
            if visited.insert(tf.ty) {
                queue.push_back(tf.ty);
            }
        }
        JsShape::PositionalFields(fields) => {
            hasher.write(&[5]);
            hash_field_descriptors(hasher, fields.as_slice(), interns, queue, visited);
        }
        JsShape::Coroutine { upvar_fields } => {
            hasher.write(&[6]);
            hash_field_descriptors(hasher, upvar_fields.as_slice(), interns, queue, visited);
        }
    }
}

fn hash_type_kind(
    hasher: &mut Hasher128,
    kind: &TypeKind,
    interns: &Interns,
    queue: &mut VecDeque<TypeId>,
    visited: &mut BTreeSet<TypeId>,
) {
    match kind {
        TypeKind::Bool => hasher.write(&[0]),
        TypeKind::Char => hasher.write(&[1]),
        TypeKind::Integer { signed, width } => {
            hasher.write(&[2, u8::from(*signed)]);
            hash_std(hasher, width);
        }
        TypeKind::Float(w) => {
            hasher.write(&[3]);
            hash_std(hasher, w);
        }
        TypeKind::Str => hasher.write(&[4]),
        TypeKind::Never => hasher.write(&[5]),
        TypeKind::Tuple(elems) => {
            hasher.write(&[6]);
            hasher.write(&(elems.len() as u64).to_le_bytes());
            for &el in elems {
                hasher.write(&el.0.to_le_bytes());
                if visited.insert(el) {
                    queue.push_back(el);
                }
            }
        }
        TypeKind::Array { element, length } => {
            hasher.write(&[7]);
            hasher.write(&element.0.to_le_bytes());
            hasher.write(&length.to_le_bytes());
            if visited.insert(*element) {
                queue.push_back(*element);
            }
        }
        TypeKind::Slice(element) => {
            hasher.write(&[8]);
            hasher.write(&element.0.to_le_bytes());
            if visited.insert(*element) {
                queue.push_back(*element);
            }
        }
        TypeKind::Reference { pointee, mutable } => {
            hasher.write(&[9, u8::from(*mutable)]);
            hasher.write(&pointee.0.to_le_bytes());
            if visited.insert(*pointee) {
                queue.push_back(*pointee);
            }
        }
        TypeKind::RawPointer { pointee, mutable } => {
            hasher.write(&[10, u8::from(*mutable)]);
            hasher.write(&pointee.0.to_le_bytes());
            if visited.insert(*pointee) {
                queue.push_back(*pointee);
            }
        }
        TypeKind::Adt {
            def,
            args,
            abi,
            boundary,
            kind,
        } => {
            hasher.write(&[11]);
            hash_std(hasher, def);
            hasher.write(&(args.len() as u64).to_le_bytes());
            for &arg in args {
                hasher.write(&arg.0.to_le_bytes());
                if visited.insert(arg) {
                    queue.push_back(arg);
                }
            }
            let abi_b =
                postcard::to_allocvec(&(abi, boundary)).expect("ADT abi/boundary serializes");
            hash_bytes_lp(hasher, &abi_b);
            match kind {
                AdtKind::Struct { name, fields, meta } => {
                    hasher.write(&[0]);
                    hash_resolved_str(hasher, *name, interns);
                    hash_field_descriptors(hasher, fields.as_slice(), interns, queue, visited);
                    let meta_b = postcard::to_allocvec(meta)
                        .expect("StructMeta serialization is infallible");
                    hash_bytes_lp(hasher, &meta_b);
                }
                AdtKind::Union {
                    name,
                    fields,
                    opaque,
                } => {
                    hasher.write(&[1, u8::from(*opaque)]);
                    hash_resolved_str(hasher, *name, interns);
                    hash_field_descriptors(hasher, fields.as_slice(), interns, queue, visited);
                }
                AdtKind::Enum {
                    variants,
                    tag_layout,
                    result_ok_variant,
                    tag_key,
                    meta,
                } => {
                    hasher.write(&[2]);
                    hasher.write(&(variants.len() as u64).to_le_bytes());
                    for var in variants {
                        hash_resolved_str(hasher, var.name, interns);
                        hasher.write(&var.logical_discr.to_le_bytes());
                        hash_field_descriptors(
                            hasher,
                            var.fields.as_slice(),
                            interns,
                            queue,
                            visited,
                        );
                    }
                    let tl_b = postcard::to_allocvec(&(tag_layout, result_ok_variant, meta))
                        .expect("Enum metadata serialization is infallible");
                    hash_bytes_lp(hasher, &tl_b);
                    match tag_key {
                        Some(k) => {
                            hasher.write(&[1]);
                            hash_resolved_str(hasher, *k, interns);
                        }
                        None => hasher.write(&[0]),
                    }
                }
                AdtKind::Opaque => hasher.write(&[3]),
            }
        }
        TypeKind::Pattern(inner) => {
            hasher.write(&[12]);
            hasher.write(&inner.0.to_le_bytes());
            if visited.insert(*inner) {
                queue.push_back(*inner);
            }
        }
        TypeKind::Opaque => hasher.write(&[13]),
        TypeKind::FnDef { def, sig, instance } => {
            hasher.write(&[14]);
            hash_std(hasher, def);
            hash_sig_id(hasher, *sig, interns, queue, visited);
            match instance {
                Some(dir) => {
                    hasher.write(&[1]);
                    hash_direct_item_ref(hasher, *dir, interns);
                }
                None => hasher.write(&[0]),
            }
        }
        TypeKind::FnPtr { sig } => {
            hasher.write(&[15]);
            hash_sig_id(hasher, *sig, interns, queue, visited);
        }
        TypeKind::Dynamic { principal, auto } => {
            hasher.write(&[16]);
            hash_std(hasher, principal);
            hasher.write(&(auto.len() as u64).to_le_bytes());
            for a in auto {
                hash_std(hasher, a);
            }
        }
        TypeKind::Closure {
            def,
            upvars,
            fn_pointer_shim,
        } => {
            hasher.write(&[17]);
            hash_std(hasher, def);
            hasher.write(&(upvars.len() as u64).to_le_bytes());
            for &u in upvars {
                hasher.write(&u.0.to_le_bytes());
                if visited.insert(u) {
                    queue.push_back(u);
                }
            }
            match fn_pointer_shim {
                Some(dir) => {
                    hasher.write(&[1]);
                    hash_direct_item_ref(hasher, *dir, interns);
                }
                None => hasher.write(&[0]),
            }
        }
        TypeKind::Coroutine(coro) => {
            hasher.write(&[18]);
            hash_std(hasher, &coro.def);
            hasher.write(&(coro.upvars.len() as u64).to_le_bytes());
            for &u in &coro.upvars {
                hasher.write(&u.0.to_le_bytes());
                if visited.insert(u) {
                    queue.push_back(u);
                }
            }
            hasher.write(&(coro.saved_locals.len() as u64).to_le_bytes());
            for sl in &coro.saved_locals {
                hash_resolved_str(hasher, sl.key, interns);
                hasher.write(&sl.ty.0.to_le_bytes());
                if visited.insert(sl.ty) {
                    queue.push_back(sl.ty);
                }
            }
            hasher.write(&(coro.states.len() as u64).to_le_bytes());
            for st in &coro.states {
                hasher.write(&(st.len() as u64).to_le_bytes());
                for id in st {
                    hasher.write(&id.0.to_le_bytes());
                }
            }
        }
        TypeKind::CoroutineClosure { def, upvars } => {
            hasher.write(&[19]);
            hash_std(hasher, def);
            hasher.write(&(upvars.len() as u64).to_le_bytes());
            for &u in upvars {
                hasher.write(&u.0.to_le_bytes());
                if visited.insert(u) {
                    queue.push_back(u);
                }
            }
        }
        TypeKind::Foreign(def) => {
            hasher.write(&[20]);
            hash_std(hasher, def);
        }
    }
}

/// Hashes the transitive `TypeTable` closure of `roots` (resolving all `StrId`/`SigId` indices
/// through `interns`, including link-time `specialized_enum_repr` overlays and `opaque_types`
/// membership) into `hasher`.
pub(super) fn hash_type_closure(
    hasher: &mut Hasher128,
    roots: &BTreeSet<TypeId>,
    interns: &Interns,
    opaque_types: Option<&BTreeSet<TypeId>>,
) {
    let types = &interns.types;
    match types.sentinel_none() {
        Some(s) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, s);
        }
        None => hasher.write(&[0]),
    }
    match types.err_box_ctor() {
        Some(s) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, s);
        }
        None => hasher.write(&[0]),
    }
    // `abi_flat` and `bstr_abi` look up canonical `u32` (`usize`) in `TypeTable`.
    let u32_ty = types.iter().find_map(|d| {
        matches!(
            d.kind,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            }
        )
        .then_some(d.id)
    });
    match u32_ty {
        Some(ty) => {
            hasher.write(&[1]);
            hasher.write(&ty.0.to_le_bytes());
        }
        None => hasher.write(&[0]),
    }

    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut queue: VecDeque<TypeId> = VecDeque::new();
    for &root in roots {
        if visited.insert(root) {
            queue.push_back(root);
        }
    }
    while let Some(ty) = queue.pop_front() {
        hasher.write(&ty.0.to_le_bytes());
        hasher.write(&[u8::from(opaque_types.is_some_and(|set| set.contains(&ty)))]);
        match types.specialized_enum_repr(ty) {
            Some(spec) => {
                hasher.write(&[1]);
                hash_specialized_enum_repr(hasher, spec);
            }
            None => hasher.write(&[0]),
        }
        let Some(desc) = types.get(ty) else {
            hasher.write(&[0]);
            continue;
        };
        hasher.write(&[1]);
        match desc.name {
            Some(n) => {
                hasher.write(&[1]);
                hash_resolved_str(hasher, n, interns);
            }
            None => hasher.write(&[0]),
        }
        let layout_bytes =
            postcard::to_allocvec(&desc.layout).expect("LayoutFacts serialization is infallible");
        hash_bytes_lp(hasher, &layout_bytes);
        let mires_object::jir::types::JsFacts {
            is_indirect,
            needs_clone,
            crosses_transparent_union,
            transparent,
            peeled,
            byte_element,
            shape,
            is_freeze,
        } = &desc.js;
        hasher.write(&[
            u8::from(*is_indirect),
            u8::from(*needs_clone),
            u8::from(*crosses_transparent_union),
            u8::from(*byte_element),
            u8::from(*is_freeze),
        ]);
        hasher.write(&peeled.0.to_le_bytes());
        if visited.insert(*peeled) {
            queue.push_back(*peeled);
        }
        if let Some(tf) = transparent {
            hasher.write(&[1]);
            hasher.write(&tf.field.as_u32().to_le_bytes());
            hasher.write(&tf.ty.0.to_le_bytes());
            if visited.insert(tf.ty) {
                queue.push_back(tf.ty);
            }
        } else {
            hasher.write(&[0]);
        }
        hash_js_shape(hasher, shape, interns, &mut queue, &mut visited);
        hash_type_kind(hasher, &desc.kind, interns, &mut queue, &mut visited);
    }
}
