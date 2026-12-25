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
#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};

use mires_jir_ssa::repr::{AbiRewritten, PreAbi, VerifiedFunc};
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::DefinitionId;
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
                bigint_prefix: bigint_prefix.as_deref(),
                cgu_map,
                cache: cache.as_ref(),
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
            table,
            Stage3SpliceInput {
                dcx,
                reachable: &combined_reachable,
                opts,
                had_misses,
                enum_repr: &plan.enum_repr,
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
