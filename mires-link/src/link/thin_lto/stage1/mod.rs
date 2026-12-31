//! Stage 1 ThinLTO whole-program summary, representation-facts, and `&str` provenance solver.
//!
//! Solves global lowering flags, closed-world CHA, summary-backed vtable/drop-glue indexes,
//! cached/parallel `EnumReprPlan` + `PodFlatPlan` + `SmiFields` via [`PartitionReprFacts`],
//! exact/cached `fat_str` provenance, whole-program sole-caller / partition-local callee sets,
//! cross-partition inline import lists, and narrow per-partition cache keys. On warm incremental
//! builds, unchanged partitions hit both `repr/` and `strprov/` caches with **zero** S1/S3
//! decoding.

mod buckets;
mod heap_probe;
mod keys;
mod repr_probe;
mod slices;
mod str_prov;
mod summary;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{PreAbi, VerifiedFunc};
use mires_object::item::AllocatorProvider;
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::semantic::DefinitionId;
use mires_object::jir::types::TypeId;

use crate::analysis::byte_views::{ByteViewMode, ByteViewPlan};
use crate::analysis::heap::partition_facts::{self as heap_partition_facts, PartitionHeapFacts};
use crate::analysis::heap::HeapPlan;
use crate::analysis::str_provenance::{self, StrProvenanceMode};
use crate::diag::Sink;
use crate::fast_hash::LookupMap;
use crate::item::{JsName, LinkItem};
use crate::link::compile::StrProvState;
use crate::link::partition::cache::{ContentKey, FullKey, PartitionCache, ReprFactsKey};
use crate::link::partition::{self, CguPartitionMap, PartitionId};
use crate::lower::js::ptr::cast_partition_facts::{
    self as ecast_partition_facts, PartitionErasedCastFacts,
};
use crate::lower::js::ptr::ErasedCastFacts;
use crate::opt::devirtualize::ChaTargets;
use crate::opt::pass_config::PassConfig;
use crate::opts::{EcmaTarget, Opts};
use crate::plan::abi_flat::AbiPlan;
use crate::plan::enum_repr::partition_facts::{self as repr_partition_facts, PartitionReprFacts};
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::pod_flat::PodFlatPlan;

use super::stage2::ThinLtoLowerer;

use self::buckets::{
    build_reach_index_from_sorted, build_sorted_reachable_names, collect_entries_from_sorted,
    is_react_import_item, partition_dense_entries_with_limit,
};
#[cfg(test)]
use self::buckets::{build_reachable_index, partition_dense_entries};
use self::heap_probe::{
    build_stage1_item_id_map, compute_heap_iso_key, finish_heap_facts_with_misses,
    probe_partition_heap_facts_s2, resolve_ecast_content_hashes, resolve_heap_content_hashes,
    run_stage1_tier_a_isolation, solve_stage1_erased_cast_facts_with_table, HeapFactsProbeCtx,
    HeapMissCtx, PartitionHeapAndEcastFacts, PendingStage1cDiskWrites, TierAIsoInput,
};
use self::keys::hash_bytes;
use self::repr_probe::{
    compute_enum_repr_plan_digest, finish_repr_plans_with_misses, hash_allocator_provider,
    is_panic_has_custom_hook, probe_partition_repr_facts_s2, solve_repr_plans_from_all_hits,
};
use self::slices::{
    collect_partition_pre_slice, compute_externally_exposed_by_inline, finish_partition_slice,
    PartitionPreSlice, SliceBuildCtx,
};
use self::str_prov::{
    compute_all_part_strprov_keys, compute_program_b1_key, finish_stage1_strprov_on_miss,
    probe_stage1_strprov_s2, Stage1StrProvMissInput,
};
#[cfg(test)]
use self::summary::build_sole_callers_map;
use self::summary::{
    compute_all_cha_digests, compute_sole_callers_dense, scan_summaries_dense, solve_globals,
    ChaDigestInput, GlobalDecisions, SummaryScan, NO_SOLE_CALLER,
};

pub(crate) use self::buckets::{FastStrBuildHasher, FastStrMap};
pub(crate) use self::repr_probe::specialize_enum_subset_once;
pub(crate) use self::summary::GlobalDecisionFlags;

/// Domain-separation tag for Stage 2 ThinLTO partition cache keys.
pub(crate) const THIN_LTO_CACHE_TAG: &[u8] = b"mires.thin_lto.slice.v31\0";

/// Soft item cap per partition before oversized crate partitions are deterministically sub-split
/// into balanced module-aligned sub-partitions for multi-core scaling.
pub(super) const MAX_PARTITION_ITEMS: usize = 4_096;

/// Maximum reachable item count eligible for exact whole-program Stage 1 `str_provenance`,
/// exact Tier-A isolation, and bounded whole-program B1 passes (`native_types`, `FatStrRegion`,
/// `SoaPlan`).
pub(super) const MAX_FULL_STRPROV_ITEMS: usize = 25_000;

/// Mutually exclusive whole-program string-region pass eligible under [`ThinLtoB1Plan::WholeProgram`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum B1StrRegionPlan {
    #[default]
    None,
    FatRegion,
    HostStrRegion,
}

/// Whole-program B1 passes eligible when [`ThinLtoB1Plan::WholeProgram`] is active.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct WholeProgramB1Passes {
    pub(crate) native_types: bool,
    pub(crate) str_region: B1StrRegionPlan,
    pub(crate) soa: bool,
}

impl WholeProgramB1Passes {
    #[inline]
    pub(crate) const fn may_run_fat_region(self) -> bool {
        matches!(self.str_region, B1StrRegionPlan::FatRegion)
    }
}

/// Whether Stage 2 runs partition-only incremental lowering or bounded whole-program B1.
///
/// Replaces the five correlated B1 booleans and `program_b1_key: Option` with one algebraic state:
/// `key` and `passes` exist iff whole-program B1 is active.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum ThinLtoB1Plan {
    #[default]
    PartitionOnly,
    WholeProgram {
        key: Hash128,
        passes: WholeProgramB1Passes,
    },
}

impl ThinLtoB1Plan {
    #[inline]
    pub(crate) const fn is_whole_program(self) -> bool {
        matches!(self, Self::WholeProgram { .. })
    }

    #[inline]
    pub(crate) const fn program_key(self) -> Option<Hash128> {
        match self {
            Self::PartitionOnly => None,
            Self::WholeProgram { key, .. } => Some(key),
        }
    }

    #[inline]
    pub(crate) const fn passes(self) -> Option<WholeProgramB1Passes> {
        match self {
            Self::PartitionOnly => None,
            Self::WholeProgram { passes, .. } => Some(passes),
        }
    }

    #[inline]
    pub(crate) const fn may_run_native_types(self) -> bool {
        matches!(self, Self::WholeProgram { passes, .. } if passes.native_types)
    }

    #[inline]
    pub(crate) const fn may_run_fat_region(self) -> bool {
        matches!(self, Self::WholeProgram { passes, .. } if passes.may_run_fat_region())
    }

    #[inline]
    pub(crate) const fn may_run_soa(self) -> bool {
        matches!(self, Self::WholeProgram { passes, .. } if passes.soa)
    }
}

/// Maximum number of partitions recorded in a single monotonic `fat_str = true` witness.
pub(super) const MAX_WITNESS_PARTITIONS: usize = 32;

/// Profile-aware cross-partition inline import thresholds and per-partition cap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ImportThresholds {
    pub(super) always_max_bytes: u64,
    pub(super) inline_hint_max_bytes: u64,
    pub(super) pure_leaf_max_bytes: u64,
    pub(super) in_loop_max_bytes: u64,
    pub(super) const_arg_max_bytes: u64,
    pub(super) sole_caller_max_bytes: u64,
    pub(super) general_max_bytes: u64,
    pub(super) cleanup_always_max_bytes: u64,
    pub(super) cleanup_in_loop_max_bytes: u64,
    pub(super) cleanup_sole_caller_max_bytes: u64,
    pub(super) cleanup_general_max_bytes: u64,
    pub(super) drop_glue_max_bytes: u64,
    pub(super) deep_hop_small_max_bytes: u64,
    pub(super) deep_hop_sole_caller_max_bytes: u64,
    pub(super) max_imports_per_partition: usize,
    pub(super) max_deep_hop_imports_per_partition: usize,
}

impl ImportThresholds {
    const SPEED: Self = Self {
        always_max_bytes: 2_048,
        inline_hint_max_bytes: 768,
        pure_leaf_max_bytes: 512,
        in_loop_max_bytes: 2_048,
        const_arg_max_bytes: 768,
        sole_caller_max_bytes: 4_096,
        general_max_bytes: 256,
        cleanup_always_max_bytes: 2_048,
        cleanup_in_loop_max_bytes: 2_048,
        cleanup_sole_caller_max_bytes: 2_048,
        cleanup_general_max_bytes: 256,
        drop_glue_max_bytes: 768,
        deep_hop_small_max_bytes: 512,
        deep_hop_sole_caller_max_bytes: 2_048,
        max_imports_per_partition: 2_048,
        max_deep_hop_imports_per_partition: 512,
    };

    const COMPACT: Self = Self {
        always_max_bytes: 512,
        inline_hint_max_bytes: 256,
        pure_leaf_max_bytes: 256,
        in_loop_max_bytes: 384,
        const_arg_max_bytes: 256,
        sole_caller_max_bytes: 2_048,
        general_max_bytes: 160,
        cleanup_always_max_bytes: IMPORT_CLEANUP_SMALL_MAX_BYTES,
        cleanup_in_loop_max_bytes: IMPORT_CLEANUP_SMALL_MAX_BYTES,
        cleanup_sole_caller_max_bytes: IMPORT_CLEANUP_SMALL_MAX_BYTES,
        cleanup_general_max_bytes: IMPORT_CLEANUP_SMALL_MAX_BYTES,
        drop_glue_max_bytes: IMPORT_CLEANUP_SMALL_MAX_BYTES,
        deep_hop_small_max_bytes: 256,
        deep_hop_sole_caller_max_bytes: 384,
        max_imports_per_partition: 256,
        max_deep_hop_imports_per_partition: 64,
    };

    const FAST: Self = Self {
        max_imports_per_partition: 1_024,
        ..Self::COMPACT
    };

    const SIZE: Self = Self {
        always_max_bytes: 768,
        inline_hint_max_bytes: 768,
        const_arg_max_bytes: 768,
        sole_caller_max_bytes: 4_096,
        cleanup_always_max_bytes: 512,
        cleanup_sole_caller_max_bytes: 2_048,
        drop_glue_max_bytes: 512,
        deep_hop_sole_caller_max_bytes: 2_048,
        max_imports_per_partition: 512,
        max_deep_hop_imports_per_partition: 128,
        ..Self::COMPACT
    };

    const fn for_profile(profile: Option<crate::opts::Profile>) -> Self {
        match profile {
            Some(crate::opts::Profile::ReleaseSpeed) => Self::SPEED,
            Some(crate::opts::Profile::ReleaseFast) => Self::FAST,
            Some(crate::opts::Profile::ReleaseSize) => Self::SIZE,
            _ => Self::COMPACT,
        }
    }

    /// Scales the per-partition import cap for large sub-split partitions (`> 1_024` items) so
    /// coalesced crates in `ReleaseSize` do not starve cross-sub-partition inlining at 192 slots.
    #[inline]
    pub(super) const fn effective_max_imports(self, part_items_len: usize) -> usize {
        if self.max_imports_per_partition < 384 && part_items_len > 1_024 {
            384
        } else {
            self.max_imports_per_partition
        }
    }
}

pub(super) const IMPORT_CLEANUP_SMALL_MAX_BYTES: u64 = 128;
/// Initial BFS hops using full cross-partition import thresholds (`hop` in `0..BASE_IMPORT_HOPS`).
pub(super) const BASE_IMPORT_HOPS: u8 = 3;
/// Total BFS import hops (`hop` in `0..MAX_IMPORT_HOPS`), extending hops `3..6` for compact,
/// `#[inline]`, sole-caller, and loop-nested callees (e.g. multi-layer iterator adapters and
/// leaf predicate closures) under a dedicated deep-hop budget cap.
pub(super) const MAX_IMPORT_HOPS: u8 = 6;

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
    /// Global cross-partition sole-caller ownership for selected `inline_imports`
    /// (`imported_callee -> owning_caller_in_this_partition`), including transitive unique
    /// sole-caller chains (`C -> B -> A` with `A` in `items` and every hop globally unique).
    pub(crate) imported_sole_callers: BTreeMap<JsName, JsName>,
    /// Direct external dependency names referenced by items in this partition (excluding `items`
    /// itself).
    pub(crate) external_deps: BTreeSet<JsName>,
    /// Subset of Stage 1 CHA / SSA-PIC vtable targets relevant when this partition has virtual
    /// calls or dynamic drops.
    pub(crate) relevant_cha: BTreeMap<DefinitionId, ChaTargets>,
    /// Partition-local private callees whose EVERY live referrer lies inside `partition`
    /// (eligible for zero-retry partition-local sole-caller inlining / private ABI).
    pub(crate) local_only_callees: BTreeSet<JsName>,
    /// Narrow per-partition cache key covering sections 1..=7c and 9 WITHOUT `program_b1_key`
    /// (for Phase-O in-memory reuse across unrelated-crate edits in `WholeProgram` B1 builds).
    pub(crate) narrow_key: FullKey,
    /// Deterministic narrow cache key covering
    /// `(narrow_key, program_b1_key)`.
    pub(crate) full_key: FullKey,
}

/// Shared `Arc`-backed collection of per-partition [`PartitionHeapFacts`] avoiding deep clones
/// across daemon RAM cache hits while exposing `&PartitionHeapFacts` references via `.iter()`.
#[derive(Clone, Debug, Default)]
pub(crate) struct PartHeapFactsVec(Vec<Arc<PartitionHeapFacts>>);

impl PartHeapFactsVec {
    pub(crate) fn new(inner: Vec<Arc<PartitionHeapFacts>>) -> Self {
        Self(inner)
    }

    pub(crate) fn iter(&self) -> impl ExactSizeIterator<Item = &PartitionHeapFacts> {
        self.0.iter().map(Arc::as_ref)
    }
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
    pub(crate) str_prov: StrProvState,
    pub(crate) global_flags: GlobalDecisionFlags,
    pub(crate) byte_views: ByteViewPlan,
    pub(crate) heap: HeapPlan,
    pub(crate) enum_repr: EnumReprPlan,
    pub(crate) pod_flat: PodFlatPlan,
    pub(crate) erased_cast_facts: Option<ErasedCastFacts>,
    pub(crate) had_disqualified_erased_adt_candidate: bool,
    pub(crate) hook_install_reachable: bool,
    pub(crate) unused_custom_panic_hook_names: BTreeSet<JsName>,
    pub(crate) allocator_provider: AllocatorProvider,
    pub(crate) part_heap_facts: Option<PartHeapFactsVec>,
    pub(crate) heap_iso_override: Option<(bool, bool)>,
    /// Stage 1 enum-specialized `VerifiedFunc<PreAbi>` bodies cached for direct Stage 2 reuse
    /// (zero duplicate `build_funcs` across Stage 1b/1c and Stage 2).
    pub(crate) prebuilt_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    /// Items already specialized by `apply_enum_plan_to_subset` in Stage 1 so Stage 2 never
    /// double-specializes `TypeTable`s or `ConstTree`s.
    pub(crate) specialized_items: BTreeSet<JsName>,
    /// Stage 1 `PreAbiFuncMemCache` hits installed as `LinkJir::EvictedFn` on `table` so Stage 2
    /// finalizes their `boundary_call_tys` headers and honors `vec_oob_skip_set` / scoped decode.
    pub(crate) stage1_pre_abi_hits: BTreeMap<JsName, Arc<crate::daemon::CachedPreAbiFn>>,
    /// Whole-program B1 eligibility, cache key, and pass set (`PartitionOnly` vs `WholeProgram`).
    pub(crate) b1_plan: ThinLtoB1Plan,
    pub(crate) host_str_mode: crate::link::compile::LaneHostStrMode,
    /// Live CHA / SSA-PIC vtable targets per principal trait (empty if summary facts are missing).
    pub(crate) cha_targets: BTreeMap<DefinitionId, ChaTargets>,
    /// `(concrete_ty, principal_trait) -> vtable JsName` built directly from S2 `ThinVtableFact`.
    pub(crate) vtables_from_summary: BTreeMap<(TypeId, Option<crate::jir::TraitRefKey>), JsName>,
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
    /// Globally allocated collision-free flat-ABI spill register prefix (`$r` or `$r0_...`).
    pub(crate) spill_prefix: String,
    /// Globally allocated collision-free flat-ABI error-sentinel binding (`$se` or `$se$...`).
    pub(crate) sentinel_err: JsName,
}

impl ThinLtoPlan {
    #[inline]
    pub(crate) const fn fat_str(&self) -> bool {
        self.str_prov.is_fat()
    }

    #[inline]
    pub(crate) const fn track_panic_unwind(&self) -> bool {
        self.global_flags.track_panic_unwind()
    }

    #[inline]
    pub(crate) const fn plain_box_only(&self) -> bool {
        self.global_flags.plain_box_only()
    }

    #[inline]
    pub(crate) const fn has_int_to_ptr(&self) -> bool {
        self.global_flags.has_int_to_ptr()
    }

    /// Whether any reachable item lacked a valid `ThinSummary` (forces conservative fallbacks).
    #[inline]
    pub(crate) const fn any_missing_summary(&self) -> bool {
        self.global_flags.any_missing_summary()
    }
}

/// Stage 1 entry point (test-only summary-only mode): solves [`ThinLtoPlan`] solely from S2
/// summaries in `O(|reachable| + |edges|)` without decoding any bodies.
#[cfg(test)]
pub(crate) fn solve_stage1(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    bigint_prefix: Option<&str>,
) -> ThinLtoPlan {
    solve_stage1_summary_only_with_str_prov_mode_and_cgu(
        table,
        reachable,
        opts,
        bigint_prefix,
        str_provenance::env_mode(),
        &CguPartitionMap::default(),
    )
}

/// Inputs to [`solve_stage1_with_cgu`].
pub(crate) struct Stage1RunInput<'a> {
    pub(crate) dcx: &'a Sink,
    pub(crate) reachable: &'a [JsName],
    pub(crate) opts: &'a Opts,
    pub(crate) devirt_policy: crate::link::DevirtWorldPolicy,
    pub(crate) bigint_prefix: Option<&'a str>,
    pub(crate) cgu_map: &'a CguPartitionMap,
    pub(crate) cache: Option<&'a PartitionCache>,
    pub(crate) ram_caches: Option<&'a crate::daemon::LinkCaches>,
}

/// Shared read-only Stage 1 program partition index borrowed across S2 key/probe helpers.
pub(super) struct Stage1ProgramView<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) entries: &'a [(&'a JsName, &'a LinkItem)],
    pub(super) reach_index: &'a FastStrMap<'a, u32>,
    pub(super) part_ids: &'a [PartitionId],
    pub(super) part_items: &'a [Vec<u32>],
    pub(super) item_part: &'a [u32],
    pub(super) opts: &'a Opts,
}

/// Shared mutable Stage 1 decode/specialization/prebuild state reused across Stage 1b, 1c, and 2.
pub(super) struct Stage1PrebuiltState {
    pub(super) specialized_items: BTreeSet<JsName>,
    pub(super) prebuilt_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    pub(super) stage1_pre_abi_hits: BTreeMap<JsName, Arc<crate::daemon::CachedPreAbiFn>>,
}

/// Full Stage 1 entry point using CGU-aligned partitioning, disk-cached/parallel
/// [`PartitionReprFacts`] (`EnumReprPlan` + `PodFlatPlan` + `SmiFields`), and exact/cached
/// `fat_str` resolution.
pub(crate) fn solve_stage1_with_cgu(
    table: &mut BTreeMap<JsName, LinkItem>,
    input: Stage1RunInput<'_>,
    runner: &dyn ThinLtoLowerer,
) -> ThinLtoPlan {
    solve_stage1_full_with_mode(
        table,
        input,
        str_provenance::env_mode(),
        runner,
        MAX_FULL_STRPROV_ITEMS,
    )
}

/// Deterministic test entry point exercising the full Stage 1 repr-facts + precise `fat_str` +
/// cached `PartitionHeapFacts` pipeline with an explicit [`StrProvenanceMode`].
#[cfg(test)]
pub(crate) fn solve_stage1_full_for_test(
    table: &mut BTreeMap<JsName, LinkItem>,
    input: Stage1RunInput<'_>,
    str_prov_mode: StrProvenanceMode,
    runner: &dyn ThinLtoLowerer,
) -> ThinLtoPlan {
    solve_stage1_full_with_mode(table, input, str_prov_mode, runner, MAX_FULL_STRPROV_ITEMS)
}

/// Deterministic test entry point with an explicit `max_full_strprov_items` cutoff so tests can
/// exercise large-program (>25k items) probe & monotonic witness paths with tiny fixtures.
#[cfg(test)]
pub(crate) fn solve_stage1_full_with_limit_for_test(
    table: &mut BTreeMap<JsName, LinkItem>,
    input: Stage1RunInput<'_>,
    str_prov_mode: StrProvenanceMode,
    runner: &dyn ThinLtoLowerer,
    max_full_strprov_items: usize,
) -> ThinLtoPlan {
    solve_stage1_full_with_mode(table, input, str_prov_mode, runner, max_full_strprov_items)
}

/// Deterministic test-only Stage 1 summary-only entry point with an explicit [`StrProvenanceMode`].
#[cfg(test)]
pub(crate) fn solve_stage1_with_str_prov_mode(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    bigint_prefix: Option<&str>,
    str_prov_mode: StrProvenanceMode,
) -> ThinLtoPlan {
    solve_stage1_summary_only_with_str_prov_mode_and_cgu(
        table,
        reachable,
        opts,
        bigint_prefix,
        str_prov_mode,
        &CguPartitionMap::default(),
    )
}

#[cfg(test)]
pub(super) fn solve_stage1_summary_only_with_str_prov_mode_and_cgu(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    bigint_prefix: Option<&str>,
    str_prov_mode: StrProvenanceMode,
    cgu_map: &CguPartitionMap,
) -> ThinLtoPlan {
    let _scope = crate::profile::scope("thin_lto.stage1");

    let (entries, reach_index, has_missing_table_item) = build_reachable_index(table, reachable);
    let (part_ids, part_items, item_part) = partition_dense_entries(&entries, opts, cgu_map);
    let core_and_alloc_ids = partition::discover_core_and_alloc_crate_ids(table);
    let scan = scan_summaries_dense(
        table,
        &entries,
        &reach_index,
        &item_part,
        &core_and_alloc_ids,
        has_missing_table_item,
    );
    let allocator_provider = table
        .values()
        .fold(AllocatorProvider::Unknown, |acc, item| {
            acc.merge(item.allocator_provider)
        });
    let globals = solve_globals(
        table,
        &entries,
        opts,
        &scan,
        str_prov_mode,
        None,
        allocator_provider,
    );
    finalize_stage1_plan(Stage1FinalizeInput {
        table,
        entries: &entries,
        reach_index: &reach_index,
        part_ids,
        part_items,
        item_part: &item_part,
        core_and_alloc_ids: &core_and_alloc_ids,
        scan,
        globals,
        enum_repr: EnumReprPlan::default(),
        pod_flat: PodFlatPlan::default(),
        erased_cast_facts: None,
        had_disqualified_erased_adt_candidate: false,
        part_facts: None,
        part_repr_slice_hashes: None,
        part_heap_facts: None,
        heap_iso_override: None,
        allocator_provider,
        prebuilt_funcs: BTreeMap::new(),
        specialized_items: BTreeSet::new(),
        stage1_pre_abi_hits: BTreeMap::new(),
        all_custom_panic_hook_names: BTreeSet::new(),
        b1_plan: ThinLtoB1Plan::PartitionOnly,
        has_missing_table_item,
        opts,
        devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
        bigint_prefix,
    })
}

struct Stage1PartitionLayout {
    part_ids: Vec<PartitionId>,
    part_items: Vec<Vec<u32>>,
    item_part: Vec<u32>,
    entries_len: usize,
    has_missing_table_item: bool,
}

struct Stage1cHeapOutcome {
    part_heap_facts: Option<Vec<Arc<PartitionHeapFacts>>>,
    heap_iso_override: Option<(bool, bool)>,
    erased_cast_facts: Option<ErasedCastFacts>,
    had_disqualified_erased_adt_candidate: bool,
}

fn precompute_part_repr_slice_hashes(
    part_facts: &[Arc<PartitionReprFacts>],
    enum_repr: &EnumReprPlan,
    pod_flat: &PodFlatPlan,
) -> Vec<Hash128> {
    let hash_one = |rf: &Arc<PartitionReprFacts>| {
        let mut h = Hasher128::new();
        repr_partition_facts::hash_partition_repr_slice(&mut h, rf, enum_repr, pod_flat);
        h.finish()
    };
    if part_facts.len() > 1 && crate::par::num_threads() > 1 {
        crate::par::map(part_facts, hash_one)
    } else {
        part_facts.iter().map(hash_one).collect()
    }
}

fn precompute_part_ecast_slice_hashes(
    part_facts: &[Arc<PartitionReprFacts>],
    erased_cast_facts: Option<&ErasedCastFacts>,
) -> Vec<Hash128> {
    let hash_one = |rf: &Arc<PartitionReprFacts>| {
        let mut h = Hasher128::new();
        ecast_partition_facts::hash_partition_erased_cast_slice(&mut h, rf, erased_cast_facts);
        h.finish()
    };
    if part_facts.len() > 1 && crate::par::num_threads() > 1 {
        crate::par::map(part_facts, hash_one)
    } else {
        part_facts.iter().map(hash_one).collect()
    }
}

fn precompute_part_heap_slice_hashes(
    part_heap_facts: &[Arc<PartitionHeapFacts>],
    globals: &GlobalDecisions,
) -> Vec<Hash128> {
    let plain_box_only = globals.plain_box_only();
    let has_int_to_ptr = globals.has_int_to_ptr();
    let hash_one = |hf: &Arc<PartitionHeapFacts>| {
        let mut h = Hasher128::new();
        heap_partition_facts::hash_partition_heap_slice(
            &mut h,
            hf,
            &globals.heap,
            globals.byte_views,
            plain_box_only,
            has_int_to_ptr,
        );
        h.finish()
    };
    if part_heap_facts.len() > 1 && crate::par::num_threads() > 1 {
        crate::par::map(part_heap_facts, hash_one)
    } else {
        part_heap_facts.iter().map(hash_one).collect()
    }
}

fn compute_stage1_heap_solve_key(
    heap_opts_digest: Hash128,
    opts_digest: Hash128,
    allocator_provider: AllocatorProvider,
    str_prov: StrProvState,
    heap_content_hashes: &[Hash128],
    iso_override: Option<(bool, bool)>,
) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.thin_lto.stage1_heap_solve.v2\0");
    h.write(&heap_opts_digest.to_bytes());
    h.write(&opts_digest.to_bytes());
    hash_allocator_provider(&mut h, allocator_provider);
    let str_tag = match str_prov {
        StrProvState::Primitive => 0u8,
        StrProvState::FatDecoupled => 1u8,
        StrProvState::FatObserved => 2u8,
    };
    h.write(&[str_tag]);
    match iso_override {
        Some((non_rc, retype)) => h.write(&[1, u8::from(non_rc), u8::from(retype)]),
        None => h.write(&[0]),
    }
    h.write(&(heap_content_hashes.len() as u64).to_le_bytes());
    for hash in heap_content_hashes {
        h.write(&hash.to_bytes());
    }
    h.finish()
}

fn compute_stage1_ecast_solve_key(ecast_content_hashes: &[Hash128], optimized: bool) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.thin_lto.stage1_ecast_solve.v2\0");
    h.write(&[u8::from(optimized)]);
    h.write(&(ecast_content_hashes.len() as u64).to_le_bytes());
    for hash in ecast_content_hashes {
        h.write(&hash.to_bytes());
    }
    h.finish()
}

fn solve_stage1a_repr(
    table: &mut BTreeMap<JsName, LinkItem>,
    sorted_names: &[JsName],
    reach_index: &FastStrMap<'_, u32>,
    input: &Stage1RunInput<'_>,
    layout: &Stage1PartitionLayout,
    need_repr: bool,
    pending_disk_writes: Option<&mut Vec<(ReprFactsKey, Vec<u8>)>>,
) -> (
    EnumReprPlan,
    PodFlatPlan,
    Option<Vec<Arc<PartitionReprFacts>>>,
) {
    if !need_repr {
        return (EnumReprPlan::default(), PodFlatPlan::default(), None);
    }
    let probe = crate::profile::time("thin_lto.stage1_repr", || {
        let entries = collect_entries_from_sorted(table, sorted_names);
        let view = Stage1ProgramView {
            table,
            entries: &entries,
            reach_index,
            part_ids: &layout.part_ids,
            part_items: &layout.part_items,
            item_part: &layout.item_part,
            opts: input.opts,
        };
        probe_partition_repr_facts_s2(&view, input.cache, input.ram_caches)
    });
    if !probe.miss_parts.is_empty() {
        crate::profile::time("thin_lto.stage1_repr", || {
            finish_repr_plans_with_misses(
                input.dcx,
                table,
                input.reachable,
                probe,
                input.opts,
                input.cache,
                input.ram_caches,
                pending_disk_writes,
            )
        })
    } else {
        crate::profile::time("thin_lto.stage1_repr", || {
            solve_repr_plans_from_all_hits(probe, input.opts, input.ram_caches)
        })
    }
}

struct Stage1bStrProvCtx<'a> {
    input: &'a Stage1RunInput<'a>,
    layout: &'a Stage1PartitionLayout,
    core_and_alloc_ids: &'a BTreeSet<u64>,
    scan: &'a SummaryScan,
    enum_repr: &'a EnumReprPlan,
    enum_repr_digest: Hash128,
    str_prov_mode: StrProvenanceMode,
    max_full_strprov_items: usize,
}

fn solve_stage1b_strprov(
    table: &mut BTreeMap<JsName, LinkItem>,
    sorted_names: &[JsName],
    reach_index: &FastStrMap<'_, u32>,
    ctx: &Stage1bStrProvCtx<'_>,
    prebuilt: &mut Stage1PrebuiltState,
    runner: &dyn ThinLtoLowerer,
) -> (Option<StrProvState>, bool, Option<Vec<ContentKey>>) {
    let need_precise = ctx.str_prov_mode == StrProvenanceMode::Auto
        && !ctx.scan.flags.any_missing_summary()
        && ctx.scan.flags.any_non_std_str_prov_sink();
    if !need_precise {
        return (None, false, None);
    }
    let probe = crate::profile::time("thin_lto.stage1_strprov", || {
        let entries = collect_entries_from_sorted(table, sorted_names);
        let view = Stage1ProgramView {
            table,
            entries: &entries,
            reach_index,
            part_ids: &ctx.layout.part_ids,
            part_items: &ctx.layout.part_items,
            item_part: &ctx.layout.item_part,
            opts: ctx.input.opts,
        };
        probe_stage1_strprov_s2(
            &view,
            ctx.core_and_alloc_ids,
            ctx.scan,
            ctx.input.cache,
            ctx.max_full_strprov_items,
        )
    });
    let cached_part_keys = Some(probe.part_keys.clone());
    if let Some(resolved) = probe.resolved_str_prov {
        return (Some(resolved), false, cached_part_keys);
    }
    let (resolved, exact_ran) = crate::profile::time("thin_lto.stage1_strprov", || {
        finish_stage1_strprov_on_miss(
            table,
            Stage1StrProvMissInput {
                dcx: ctx.input.dcx,
                reachable: ctx.input.reachable,
                sorted_names,
                entries_len: ctx.layout.entries_len,
                max_full_strprov_items: ctx.max_full_strprov_items,
                probe,
                part_ids: &ctx.layout.part_ids,
                item_part: &ctx.layout.item_part,
                core_and_alloc_ids: ctx.core_and_alloc_ids,
                scan: ctx.scan,
                enum_repr: ctx.enum_repr,
                enum_repr_digest: ctx.enum_repr_digest,
                opts: ctx.input.opts,
                cache: ctx.input.cache,
                ram_caches: ctx.input.ram_caches,
            },
            prebuilt,
            runner,
        )
    });
    (Some(resolved), exact_ran, cached_part_keys)
}

struct Stage1cHeapCtx<'a> {
    input: &'a Stage1RunInput<'a>,
    layout: &'a Stage1PartitionLayout,
    core_and_alloc_ids: &'a BTreeSet<u64>,
    scan: &'a SummaryScan,
    all_custom_panic_hook_names: &'a BTreeSet<JsName>,
    part_repr_slice_hashes: Option<&'a [Hash128]>,
    enum_repr: &'a EnumReprPlan,
    enum_repr_digest: Hash128,
    pod_flat: &'a PodFlatPlan,
    allocator_provider: AllocatorProvider,
    max_full_strprov_items: usize,
    opts_digest: Hash128,
}

#[expect(
    clippy::too_many_lines,
    reason = "Stage 1c heap and erased-cast solver coordinating S2 probes, Tier-A isolation, and RAM solve caches"
)]
fn solve_stage1c_heap_and_ecast(
    table: &mut BTreeMap<JsName, LinkItem>,
    sorted_names: &[JsName],
    reach_index: &FastStrMap<'_, u32>,
    ctx: &Stage1cHeapCtx<'_>,
    globals: &mut GlobalDecisions,
    prebuilt: &mut Stage1PrebuiltState,
    pending_disk_writes: Option<&mut PendingStage1cDiskWrites>,
) -> Stage1cHeapOutcome {
    let mut outcome = Stage1cHeapOutcome {
        part_heap_facts: None,
        heap_iso_override: None,
        erased_cast_facts: None,
        had_disqualified_erased_adt_candidate: false,
    };
    let need_heap = ctx.input.opts.is_optimized()
        && !ctx.layout.has_missing_table_item
        && !ctx.scan.flags.any_missing_summary();
    if !need_heap {
        return outcome;
    }

    let heap_probe = crate::profile::time("thin_lto.stage1_heap", || {
        let entries = collect_entries_from_sorted(table, sorted_names);
        let view = Stage1ProgramView {
            table,
            entries: &entries,
            reach_index,
            part_ids: &ctx.layout.part_ids,
            part_items: &ctx.layout.part_items,
            item_part: &ctx.layout.item_part,
            opts: ctx.input.opts,
        };
        let probe_ctx = HeapFactsProbeCtx {
            scan: ctx.scan,
            all_custom_panic_hook_names: ctx.all_custom_panic_hook_names,
            part_repr_slice_hashes: ctx.part_repr_slice_hashes,
        };
        probe_partition_heap_facts_s2(
            &view,
            ctx.core_and_alloc_ids,
            &probe_ctx,
            ctx.input.cache,
            ctx.input.ram_caches,
        )
    });
    let heap_keys = heap_probe.part_keys.clone();
    let ecast_keys = heap_probe.ecast_keys.clone();
    let part_cacheable = heap_probe.part_cacheable.clone();
    let heap_opts_digest = heap_probe.heap_opts_digest;
    let heap_miss_count = heap_probe.miss_parts.len();
    let heap_hit_count = ctx.layout.part_ids.len().saturating_sub(heap_miss_count);
    let miss_ctx = HeapMissCtx {
        dcx: ctx.input.dcx,
        part_ids: &ctx.layout.part_ids,
        std_crate_ids: ctx.core_and_alloc_ids,
        scan: ctx.scan,
        all_custom_panic_hook_names: ctx.all_custom_panic_hook_names,
        enum_repr: ctx.enum_repr,
        enum_repr_digest: ctx.enum_repr_digest,
        pod_flat: ctx.pod_flat,
        opts: ctx.input.opts,
        opts_digest: ctx.opts_digest,
        cache: ctx.input.cache,
        ram_caches: ctx.input.ram_caches,
    };
    let built_stage1c = if !heap_probe.miss_parts.is_empty() {
        crate::profile::time("thin_lto.stage1_heap", || {
            finish_heap_facts_with_misses(
                table,
                heap_probe,
                &miss_ctx,
                prebuilt,
                pending_disk_writes,
            )
        })
    } else {
        let all_heap = heap_probe
            .hits
            .into_iter()
            .map(|slot| slot.expect("invariant: all heap partitions hit cache"))
            .collect::<Vec<Arc<PartitionHeapFacts>>>();
        let all_ecast = heap_probe
            .ecast_hits
            .into_iter()
            .map(|slot| slot.expect("invariant: all ecast partitions hit cache"))
            .collect::<Vec<Arc<PartitionErasedCastFacts>>>();
        Some(PartitionHeapAndEcastFacts {
            heap_facts: all_heap,
            ecast_facts: all_ecast,
            heap_content_hashes: heap_probe.heap_content_hashes,
            ecast_content_hashes: heap_probe.ecast_content_hashes,
            ecast_sharded_hashes: None,
        })
    };

    let Some(PartitionHeapAndEcastFacts {
        heap_facts: all_heap_facts,
        ecast_facts: all_ecast_facts,
        heap_content_hashes: raw_heap_content_hashes,
        ecast_content_hashes: raw_ecast_content_hashes,
        ecast_sharded_hashes,
    }) = built_stage1c
    else {
        return outcome;
    };

    let solve_cache = ctx
        .input
        .ram_caches
        .filter(|_| crate::daemon::ram_ir_cache_enabled(ctx.input.opts))
        .map(|c| &c.phase_c_analyses);

    let resolved_heap_content_hashes = solve_cache.map(|cache| {
        resolve_heap_content_hashes(
            &ctx.layout.part_ids,
            &heap_keys,
            &part_cacheable,
            raw_heap_content_hashes,
            &all_heap_facts,
            cache,
        )
    });

    let empty_native_bodies = BTreeMap::new();
    let solve_heap_cached = |iso_override: Option<(bool, bool)>| {
        let solve_key = resolved_heap_content_hashes.as_deref().map(|hashes| {
            compute_stage1_heap_solve_key(
                heap_opts_digest,
                ctx.opts_digest,
                ctx.allocator_provider,
                globals.str_prov,
                hashes,
                iso_override,
            )
        });
        if let (Some(cache), Some(key)) = (solve_cache, solve_key) {
            if let Some(hit) = cache.get_stage1_heap_solve(key) {
                return (*hit).clone();
            }
        }
        let heap_fact_refs: Vec<&PartitionHeapFacts> =
            all_heap_facts.iter().map(Arc::as_ref).collect();
        let res = crate::profile::time("thin_lto.stage1_heap", || {
            heap_partition_facts::solve_heap_and_byte_views_from_partition_facts_with_allocator(
                &heap_fact_refs,
                ctx.allocator_provider,
                ctx.input.opts,
                globals.str_prov.is_fat(),
                globals.str_prov.string_observed(),
                &empty_native_bodies,
                iso_override,
            )
        });
        if let (Some(cache), Some(key)) = (solve_cache, solve_key) {
            cache.insert_stage1_heap_solve(key, Arc::new(res.clone()));
        }
        res
    };

    let mut heap_res = solve_heap_cached(None);

    if heap_res.needs_tier_a_isolation {
        let iso_key = compute_heap_iso_key(
            globals.str_prov,
            ctx.allocator_provider,
            ctx.input.opts.roots(),
            &heap_keys,
        );
        let mut iso_val = ctx.input.cache.and_then(|c| c.read_heap_isolation(iso_key));
        if iso_val.is_none() && ctx.layout.entries_len <= ctx.max_full_strprov_items {
            let computed = crate::profile::time("thin_lto.stage1_heap_iso", || {
                run_stage1_tier_a_isolation(
                    table,
                    TierAIsoInput {
                        reachable: ctx.input.reachable,
                        reachable_jir: &heap_res.reachable_jir,
                        byte_views: heap_res.byte_views,
                        str_prov: globals.str_prov,
                    },
                    &miss_ctx,
                    prebuilt,
                )
            });
            if let Some((eff_non_rc, byte_retype)) = computed {
                if let Some(c) = ctx.input.cache {
                    if c.write_heap_isolation(iso_key, eff_non_rc, byte_retype)
                        .is_err()
                    {
                        // Non-fatal cache write error; next link recomputes cleanly.
                    }
                }
                iso_val = Some((eff_non_rc, byte_retype));
            }
        }
        if let Some(iso) = iso_val {
            outcome.heap_iso_override = Some(iso);
            heap_res = solve_heap_cached(Some(iso));
        }
    }

    globals.byte_views = heap_res.byte_views;
    globals.heap = heap_res.analysis.plan;
    globals.set_plain_box_only(heap_res.analysis.plain_box_only);
    globals.set_has_int_to_ptr(heap_res.analysis.has_int_to_ptr);
    if crate::env::knob_enabled(crate::env::EnvKnob::HeapDebug) {
        eprintln!(
            "[thin-lto.heap] hits={heap_hit_count} misses={heap_miss_count} iso={:?} mode={:?} nvec={} nstr={} boxed_defs={} packed_arr={} plain_box_only={} int_to_ptr={}",
            outcome.heap_iso_override,
            globals.heap.typed_heap_mode(),
            globals.heap.native_vec_enabled(),
            globals.heap.native_string_enabled(),
            globals.heap.boxed_defs().exact_len(),
            globals.heap.packed_arr_vec_types().len(),
            globals.plain_box_only(),
            globals.has_int_to_ptr(),
        );
    }
    outcome.part_heap_facts = Some(all_heap_facts);

    let any_recorded_callees = all_ecast_facts.iter().any(|f| f.has_recorded_callees());
    let ecast_solved = if any_recorded_callees {
        let item_id_to_name = {
            let entries = collect_entries_from_sorted(table, sorted_names);
            build_stage1_item_id_map(&entries, &prebuilt.prebuilt_funcs)
        };
        crate::profile::time("thin_lto.stage1_ecast", || {
            solve_stage1_erased_cast_facts_with_table(
                table,
                &all_ecast_facts,
                &item_id_to_name,
                &miss_ctx,
                prebuilt,
            )
        })
    } else {
        let ecast_solve_key = solve_cache.map(|cache| {
            let ecast_hashes = ecast_sharded_hashes.unwrap_or_else(|| {
                resolve_ecast_content_hashes(
                    &ecast_keys,
                    &part_cacheable,
                    raw_ecast_content_hashes,
                    &all_ecast_facts,
                    cache,
                )
            });
            compute_stage1_ecast_solve_key(&ecast_hashes, ctx.input.opts.is_optimized())
        });
        if let (Some(cache), Some(key)) = (solve_cache, ecast_solve_key) {
            if let Some(hit) = cache.get_stage1_ecast_solve(key) {
                (*hit).clone()
            } else {
                let computed = crate::profile::time("thin_lto.stage1_ecast", || {
                    let refs: Vec<&PartitionErasedCastFacts> =
                        all_ecast_facts.iter().map(Arc::as_ref).collect();
                    ecast_partition_facts::solve_erased_cast_facts_with_loader(
                        &refs,
                        ctx.input.opts.is_optimized(),
                        |_, _| {},
                    )
                });
                cache.insert_stage1_ecast_solve(key, Arc::new(computed.clone()));
                computed
            }
        } else {
            crate::profile::time("thin_lto.stage1_ecast", || {
                let refs: Vec<&PartitionErasedCastFacts> =
                    all_ecast_facts.iter().map(Arc::as_ref).collect();
                ecast_partition_facts::solve_erased_cast_facts_with_loader(
                    &refs,
                    ctx.input.opts.is_optimized(),
                    |_, _| {},
                )
            })
        }
    };
    if let Some(solved) = ecast_solved {
        outcome.erased_cast_facts = Some(solved.facts);
        outcome.had_disqualified_erased_adt_candidate = solved.had_disqualified_adt_candidate;
    }
    outcome
}

fn select_stage1_b1_plan(
    entries: &[(&JsName, &LinkItem)],
    layout: &Stage1PartitionLayout,
    globals: &GlobalDecisions,
    part_heap_facts: Option<&[Arc<PartitionHeapFacts>]>,
    cached_part_strprov_keys: Option<Vec<ContentKey>>,
    input: &Stage1RunInput<'_>,
    b1_eligible: bool,
) -> ThinLtoB1Plan {
    let opts = input.opts;
    let has_react_imports = entries.iter().any(|&(_, item)| is_react_import_item(item));
    let passes = PassConfig::from_opts(opts);
    let may_run_native_types = passes.native_representations()
        && part_heap_facts.is_some_and(|facts| facts.iter().any(|f| f.has_native_type_candidate));
    let str_region = if globals.fat_str() && passes.bstr_opt() {
        B1StrRegionPlan::FatRegion
    } else if !globals.fat_str()
        && passes.bstr_opt()
        && crate::analysis::host_str_region::env_enabled()
    {
        B1StrRegionPlan::HostStrRegion
    } else {
        B1StrRegionPlan::None
    };
    let may_run_soa = globals.heap.native_vec_enabled()
        && passes.soa_vec()
        && part_heap_facts
            .is_some_and(|facts| facts.iter().any(|f| !f.referenced_arr_vec_types.is_empty()));
    let b1_passes = WholeProgramB1Passes {
        native_types: may_run_native_types,
        str_region,
        soa: may_run_soa,
    };
    let full_release_profile = matches!(
        opts.profile(),
        Some(crate::opts::Profile::ReleaseSize | crate::opts::Profile::ReleaseSpeed)
    );
    let whole_program_b1_active = b1_eligible
        && (b1_passes.native_types
            || b1_passes.may_run_fat_region()
            || b1_passes.soa
            || full_release_profile
            || has_react_imports);
    if whole_program_b1_active {
        let part_keys = cached_part_strprov_keys.unwrap_or_else(|| {
            compute_all_part_strprov_keys(entries, &layout.part_ids, &layout.part_items, opts)
        });
        ThinLtoB1Plan::WholeProgram {
            key: compute_program_b1_key(&layout.part_ids, &part_keys, opts, input.devirt_policy),
            passes: b1_passes,
        }
    } else {
        ThinLtoB1Plan::PartitionOnly
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Stage 1 top-level driver sequencing partition layout, repr/heap/ecast probes, str_prov, and finalize"
)]
pub(super) fn solve_stage1_full_with_mode(
    table: &mut BTreeMap<JsName, LinkItem>,
    input: Stage1RunInput<'_>,
    str_prov_mode: StrProvenanceMode,
    runner: &dyn ThinLtoLowerer,
    max_full_strprov_items: usize,
) -> ThinLtoPlan {
    let _scope = crate::profile::scope("thin_lto.stage1");

    let (core_and_alloc_ids, allocator_provider, sorted_names, has_missing_table_item, opts_digest) =
        crate::profile::time("thin_lto.stage1.setup", || {
            let core_and_alloc_ids = partition::discover_core_and_alloc_crate_ids(table);
            let allocator_provider = table
                .values()
                .fold(AllocatorProvider::Unknown, |acc, item| {
                    acc.merge(item.allocator_provider)
                });
            let (sorted_names, has_missing_table_item) =
                build_sorted_reachable_names(table, input.reachable);
            let opts_digest = thin_lto_opts_hash_for_policy(input.opts, input.devirt_policy);
            (
                core_and_alloc_ids,
                allocator_provider,
                sorted_names,
                has_missing_table_item,
                opts_digest,
            )
        });
    let reach_index = crate::profile::time("thin_lto.stage1.setup", || {
        build_reach_index_from_sorted(&sorted_names)
    });

    let (layout, scan, all_custom_panic_hook_names) = {
        let (entries, part_ids, part_items, item_part) =
            crate::profile::time("thin_lto.stage1.buckets", || {
                let entries = collect_entries_from_sorted(table, &sorted_names);
                let (part_ids, part_items, item_part) = partition_dense_entries_with_limit(
                    &entries,
                    input.opts,
                    input.cgu_map,
                    max_full_strprov_items,
                );
                (entries, part_ids, part_items, item_part)
            });
        let entries_len = entries.len();
        let (scan, all_custom_panic_hook_names) =
            crate::profile::time("thin_lto.stage1.scan", || {
                let scan = scan_summaries_dense(
                    table,
                    &entries,
                    &reach_index,
                    &item_part,
                    &core_and_alloc_ids,
                    has_missing_table_item,
                );
                let all_custom_panic_hook_names: BTreeSet<JsName> = entries
                    .iter()
                    .filter(|&&(_, item)| is_panic_has_custom_hook(item))
                    .map(|&(name, _)| name.clone())
                    .collect();
                (scan, all_custom_panic_hook_names)
            });
        (
            Stage1PartitionLayout {
                part_ids,
                part_items,
                item_part,
                entries_len,
                has_missing_table_item,
            },
            scan,
            all_custom_panic_hook_names,
        )
    };

    let passes = PassConfig::from_opts(input.opts);
    let need_repr =
        passes.enum_repr() && !layout.has_missing_table_item && !scan.flags.any_missing_summary();
    let mut pending_repr_writes: Vec<(ReprFactsKey, Vec<u8>)> = Vec::new();
    let (enum_repr, pod_flat, part_facts) = solve_stage1a_repr(
        table,
        &sorted_names,
        &reach_index,
        &input,
        &layout,
        need_repr,
        input.cache.is_some().then_some(&mut pending_repr_writes),
    );
    let enum_repr_digest = compute_enum_repr_plan_digest(&enum_repr);
    let part_repr_slice_hashes = part_facts.as_deref().map(|facts| {
        crate::profile::time("thin_lto.stage1.repr_slices", || {
            precompute_part_repr_slice_hashes(facts, &enum_repr, &pod_flat)
        })
    });

    let mut prebuilt = Stage1PrebuiltState {
        specialized_items: BTreeSet::new(),
        prebuilt_funcs: BTreeMap::new(),
        stage1_pre_abi_hits: BTreeMap::new(),
    };
    let (resolved_str_prov, exact_strprov_ran, cached_part_strprov_keys) = solve_stage1b_strprov(
        table,
        &sorted_names,
        &reach_index,
        &Stage1bStrProvCtx {
            input: &input,
            layout: &layout,
            core_and_alloc_ids: &core_and_alloc_ids,
            scan: &scan,
            enum_repr: &enum_repr,
            enum_repr_digest,
            str_prov_mode,
            max_full_strprov_items,
        },
        &mut prebuilt,
        runner,
    );

    let b1_eligible = layout.entries_len <= max_full_strprov_items
        && input.opts.is_optimized()
        && !layout.has_missing_table_item
        && !scan.flags.any_missing_summary();

    // Fail closed: `StrProvState::FatDecoupled` allows `NativeString` (`{ s, cap }`) to coexist
    // with `fat_str = true` ONLY when Stage 2 runs whole-program `FatRegion` to separate fat-str
    // callers from primitive-str `String` items and bridge boundaries. Whenever Stage 2 cannot
    // run `FatRegion` (e.g., `!b1_eligible` above `max_full_strprov_items`, unoptimized builds,
    // or `MIRES_DISABLE_PASSES=bstr_opt`), promote `FatDecoupled -> FatObserved` BEFORE
    // `solve_globals` and Stage 1c `HeapPlan` so `NativeString` is cleanly disabled instead of
    // pairing `NativeString` with uniform `fat_str = true`.
    let resolved_str_prov = resolved_str_prov.map(|state| {
        if state.is_fat_decoupled() && !(b1_eligible && passes.bstr_opt()) {
            StrProvState::FatObserved
        } else {
            state
        }
    });

    let mut globals = crate::profile::time("thin_lto.stage1.globals", || {
        let entries = collect_entries_from_sorted(table, &sorted_names);
        assert_eq!(
            entries.len(),
            layout.entries_len,
            "invariant: Stage 1a/1b decoding must not alter reachable table key set"
        );
        solve_globals(
            table,
            &entries,
            input.opts,
            &scan,
            str_prov_mode,
            resolved_str_prov,
            allocator_provider,
        )
    });
    if !exact_strprov_ran && crate::env::knob_enabled(crate::env::EnvKnob::StrProvDebug) {
        eprintln!(
            "[str-prov] result: fat_str={} string_prov={} triggers=0/0",
            globals.str_prov.is_fat(),
            globals.str_prov.string_observed(),
        );
    }

    let mut pending_stage1c_writes = PendingStage1cDiskWrites::default();
    let heap_out = solve_stage1c_heap_and_ecast(
        table,
        &sorted_names,
        &reach_index,
        &Stage1cHeapCtx {
            input: &input,
            layout: &layout,
            core_and_alloc_ids: &core_and_alloc_ids,
            scan: &scan,
            all_custom_panic_hook_names: &all_custom_panic_hook_names,
            part_repr_slice_hashes: part_repr_slice_hashes.as_deref(),
            enum_repr: &enum_repr,
            enum_repr_digest,
            pod_flat: &pod_flat,
            allocator_provider,
            max_full_strprov_items,
            opts_digest,
        },
        &mut globals,
        &mut prebuilt,
        input.cache.is_some().then_some(&mut pending_stage1c_writes),
    );

    if globals.byte_views.mode() != ByteViewMode::RawByteDerefs {
        globals
            .heap
            .set_smi_u32_fields(enum_repr.smi_u32_fields.clone());
        globals
            .heap
            .set_split_i64_fields(enum_repr.split_i64_fields.clone());
    }

    let (entries, b1_plan) = crate::profile::time("thin_lto.stage1.b1_plan", || {
        let entries = collect_entries_from_sorted(table, &sorted_names);
        assert_eq!(
            entries.len(),
            layout.entries_len,
            "invariant: Stage 1c decoding must not alter reachable table key set"
        );
        let b1_plan = select_stage1_b1_plan(
            &entries,
            &layout,
            &globals,
            heap_out.part_heap_facts.as_deref(),
            cached_part_strprov_keys,
            &input,
            b1_eligible,
        );
        (entries, b1_plan)
    });
    if !b1_plan.may_run_fat_region() && globals.str_prov.is_fat_decoupled() {
        globals.str_prov = StrProvState::FatObserved;
        globals.heap.disable_native_string();
    }
    debug_assert!(
        !globals.str_prov.is_fat_decoupled() || b1_plan.may_run_fat_region(),
        "invariant: StrProvState::FatDecoupled requires WholeProgram FatRegion in Stage 2"
    );

    let finalize_input = Stage1FinalizeInput {
        table,
        entries: &entries,
        reach_index: &reach_index,
        part_ids: layout.part_ids,
        part_items: layout.part_items,
        item_part: &layout.item_part,
        core_and_alloc_ids: &core_and_alloc_ids,
        scan,
        globals,
        enum_repr,
        pod_flat,
        erased_cast_facts: heap_out.erased_cast_facts,
        had_disqualified_erased_adt_candidate: heap_out.had_disqualified_erased_adt_candidate,
        part_facts,
        part_repr_slice_hashes,
        part_heap_facts: heap_out.part_heap_facts,
        heap_iso_override: heap_out.heap_iso_override,
        allocator_provider,
        prebuilt_funcs: prebuilt.prebuilt_funcs,
        specialized_items: prebuilt.specialized_items,
        stage1_pre_abi_hits: prebuilt.stage1_pre_abi_hits,
        all_custom_panic_hook_names,
        b1_plan,
        has_missing_table_item: layout.has_missing_table_item,
        opts: input.opts,
        devirt_policy: input.devirt_policy,
        bigint_prefix: input.bigint_prefix,
    };

    let has_pending_disk_writes =
        !pending_repr_writes.is_empty() || !pending_stage1c_writes.is_empty();
    if let (Some(cache), true) = (input.cache, has_pending_disk_writes) {
        if crate::par::num_threads() > 1 {
            std::thread::scope(|s| {
                let io_h = s.spawn(move || {
                    for (key, bytes) in pending_repr_writes {
                        if cache.write_repr_facts(key, &bytes).is_err() {
                            // Non-fatal cache write error; next link recomputes cleanly.
                        }
                    }
                    for (key, bytes) in pending_stage1c_writes.heap {
                        if cache.write_heap_facts(key, &bytes).is_err() {
                            // Non-fatal cache write error; next link recomputes cleanly.
                        }
                    }
                    for (key, facts) in pending_stage1c_writes.heap_facts {
                        let bytes = facts.to_wire_bytes();
                        if cache.write_heap_facts(key, &bytes).is_err() {
                            // Non-fatal cache write error; next link recomputes cleanly.
                        }
                    }
                    for (key, bytes) in pending_stage1c_writes.ecast {
                        if cache.write_erased_cast_facts(key, &bytes).is_err() {
                            // Non-fatal cache write error; next link recomputes cleanly.
                        }
                    }
                });
                let plan = finalize_stage1_plan(finalize_input);
                io_h.join().expect("stage1 disk cache writer panicked");
                plan
            })
        } else {
            for (key, bytes) in pending_repr_writes {
                if cache.write_repr_facts(key, &bytes).is_err() {
                    // Non-fatal cache write error; next link recomputes cleanly.
                }
            }
            for (key, bytes) in pending_stage1c_writes.heap {
                if cache.write_heap_facts(key, &bytes).is_err() {
                    // Non-fatal cache write error; next link recomputes cleanly.
                }
            }
            for (key, facts) in pending_stage1c_writes.heap_facts {
                let bytes = facts.to_wire_bytes();
                if cache.write_heap_facts(key, &bytes).is_err() {
                    // Non-fatal cache write error; next link recomputes cleanly.
                }
            }
            for (key, bytes) in pending_stage1c_writes.ecast {
                if cache.write_erased_cast_facts(key, &bytes).is_err() {
                    // Non-fatal cache write error; next link recomputes cleanly.
                }
            }
            finalize_stage1_plan(finalize_input)
        }
    } else {
        finalize_stage1_plan(finalize_input)
    }
}

struct Stage1FinalizeInput<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    entries: &'a [(&'a JsName, &'a LinkItem)],
    reach_index: &'a FastStrMap<'a, u32>,
    part_ids: Vec<PartitionId>,
    part_items: Vec<Vec<u32>>,
    item_part: &'a [u32],
    core_and_alloc_ids: &'a BTreeSet<u64>,
    scan: SummaryScan,
    globals: GlobalDecisions,
    enum_repr: EnumReprPlan,
    pod_flat: PodFlatPlan,
    erased_cast_facts: Option<ErasedCastFacts>,
    had_disqualified_erased_adt_candidate: bool,
    part_facts: Option<Vec<Arc<PartitionReprFacts>>>,
    part_repr_slice_hashes: Option<Vec<Hash128>>,
    part_heap_facts: Option<Vec<Arc<PartitionHeapFacts>>>,
    heap_iso_override: Option<(bool, bool)>,
    allocator_provider: AllocatorProvider,
    prebuilt_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    specialized_items: BTreeSet<JsName>,
    stage1_pre_abi_hits: BTreeMap<JsName, Arc<crate::daemon::CachedPreAbiFn>>,
    all_custom_panic_hook_names: BTreeSet<JsName>,
    b1_plan: ThinLtoB1Plan,
    has_missing_table_item: bool,
    opts: &'a Opts,
    devirt_policy: crate::link::DevirtWorldPolicy,
    bigint_prefix: Option<&'a str>,
}

#[expect(
    clippy::too_many_lines,
    reason = "Stage 1 finalization orchestrating parallel per-partition slice hash precomputation, pre-slicing, and narrow key assembly"
)]
fn finalize_stage1_plan(input: Stage1FinalizeInput<'_>) -> ThinLtoPlan {
    let _scope = crate::profile::scope("thin_lto.stage1.finalize");
    let Stage1FinalizeInput {
        table,
        entries,
        reach_index,
        part_ids,
        part_items,
        item_part,
        core_and_alloc_ids,
        scan,
        globals,
        enum_repr,
        pod_flat,
        erased_cast_facts,
        had_disqualified_erased_adt_candidate,
        part_facts,
        part_repr_slice_hashes,
        part_heap_facts,
        heap_iso_override,
        allocator_provider,
        prebuilt_funcs,
        specialized_items,
        stage1_pre_abi_hits,
        all_custom_panic_hook_names,
        b1_plan,
        has_missing_table_item,
        opts,
        devirt_policy,
        bigint_prefix,
    } = input;

    let extra_roots: BTreeSet<&str> = opts.roots().iter().map(String::as_str).collect();
    // Overlap serial `sole` (`compute_sole_callers_dense` + spill/sentinel allocation) with
    // per-partition `slice_hashes` (repr, erased-cast, and heap slice digests).
    let (
        (sole_caller_of, spill_prefix, sentinel_err, opts_digest),
        (part_repr_slice_hashes, part_ecast_slice_hashes, part_heap_slice_hashes),
    ) = if crate::par::num_threads() > 1 {
        std::thread::scope(|s| {
            let sole_h = s.spawn(|| {
                crate::profile::time("thin_lto.stage1.sole", || {
                    let sole_caller_of = if has_missing_table_item {
                        vec![NO_SOLE_CALLER; entries.len()]
                    } else {
                        compute_sole_callers_dense(entries, &extra_roots, &scan)
                    };
                    let (spill_prefix, sentinel_err) =
                        AbiPlan::allocate_global_spill_and_sentinel(table);
                    let opts_digest = thin_lto_opts_hash_for_policy(opts, devirt_policy);
                    (sole_caller_of, spill_prefix, sentinel_err, opts_digest)
                })
            });
            let hashes = crate::profile::time("thin_lto.stage1.slice_hashes", || {
                let part_repr_slice_hashes = part_repr_slice_hashes.or_else(|| {
                    part_facts.as_deref().map(|facts| {
                        precompute_part_repr_slice_hashes(facts, &enum_repr, &pod_flat)
                    })
                });
                let (part_ecast_slice_hashes, part_heap_slice_hashes) = std::thread::scope(|s2| {
                    let ecast_h = s2.spawn(|| {
                        part_facts.as_deref().map(|facts| {
                            precompute_part_ecast_slice_hashes(facts, erased_cast_facts.as_ref())
                        })
                    });
                    let heap_h = part_heap_facts
                        .as_deref()
                        .map(|facts| precompute_part_heap_slice_hashes(facts, &globals));
                    (
                        ecast_h
                            .join()
                            .expect("stage1 ecast slice hashes worker panicked"),
                        heap_h,
                    )
                });
                (
                    part_repr_slice_hashes,
                    part_ecast_slice_hashes,
                    part_heap_slice_hashes,
                )
            });
            (
                sole_h.join().expect("stage1 sole callers worker panicked"),
                hashes,
            )
        })
    } else {
        let sole = crate::profile::time("thin_lto.stage1.sole", || {
            let sole_caller_of = if has_missing_table_item {
                vec![NO_SOLE_CALLER; entries.len()]
            } else {
                compute_sole_callers_dense(entries, &extra_roots, &scan)
            };
            let (spill_prefix, sentinel_err) = AbiPlan::allocate_global_spill_and_sentinel(table);
            let opts_digest = thin_lto_opts_hash_for_policy(opts, devirt_policy);
            (sole_caller_of, spill_prefix, sentinel_err, opts_digest)
        });
        let hashes = crate::profile::time("thin_lto.stage1.slice_hashes", || {
            let part_repr_slice_hashes = part_repr_slice_hashes.or_else(|| {
                part_facts
                    .as_deref()
                    .map(|facts| precompute_part_repr_slice_hashes(facts, &enum_repr, &pod_flat))
            });
            let part_ecast_slice_hashes = part_facts
                .as_deref()
                .map(|facts| precompute_part_ecast_slice_hashes(facts, erased_cast_facts.as_ref()));
            let part_heap_slice_hashes = part_heap_facts
                .as_deref()
                .map(|facts| precompute_part_heap_slice_hashes(facts, &globals));
            (
                part_repr_slice_hashes,
                part_ecast_slice_hashes,
                part_heap_slice_hashes,
            )
        });
        (sole, hashes)
    };

    let (cha_digest, cha_repr_digest, cha_heap_digest, cha_erased_cast_digest) =
        crate::profile::time("thin_lto.stage1.cha", || {
            compute_all_cha_digests(ChaDigestInput {
                table,
                entries,
                reach_index,
                item_part,
                globals: &globals,
                drop_glue_from_summary: &scan.drop_glue_from_summary,
                part_repr_slice_hashes: part_repr_slice_hashes.as_deref(),
                part_ecast_slice_hashes: part_ecast_slice_hashes.as_deref(),
                part_heap_facts: part_heap_facts.as_deref(),
            })
        });
    let mut slice_ctx = SliceBuildCtx {
        table,
        entries,
        reach_index,
        opts,
        opts_digest,
        bigint_prefix,
        spill_prefix: &spill_prefix,
        sentinel_err: &sentinel_err,
        extra_roots: &extra_roots,
        core_and_alloc_ids,
        item_part,
        callee_refs: &scan.callee_refs,
        self_recursive: &scan.self_recursive,
        sole_caller_of: &sole_caller_of,
        has_missing_table_item,
        globals: &globals,
        drop_glue_from_summary: &scan.drop_glue_from_summary,
        erased_cast_facts: erased_cast_facts.as_ref(),
        part_repr_slice_hashes: part_repr_slice_hashes.as_deref(),
        part_ecast_slice_hashes: part_ecast_slice_hashes.as_deref(),
        part_heap_slice_hashes: part_heap_slice_hashes.as_deref(),
        filtered_heap_slice_hashes: None,
        cha_digest,
        cha_repr_digest,
        cha_heap_digest,
        cha_erased_cast_digest,
        program_b1_key: b1_plan.program_key(),
        all_custom_panic_hook_names: &all_custom_panic_hook_names,
        hook_install_reachable: scan.flags.hook_install_reachable(),
    };

    let mut part_order: Vec<usize> = (0..part_ids.len()).collect();
    let use_par = part_order.len() > 1 && crate::par::num_threads() > 1;
    if use_par {
        // Schedule largest partitions first (LPT) so multi-thousand-item buckets never create
        // tail-straggler stalls while preserving exact deterministic BTreeMap collection.
        part_order.sort_unstable_by_key(|&p| (std::cmp::Reverse(part_items[p].len()), p));
    }

    // Step 1 + 2: Collect cross-partition external deps, inline imports, CHA need, and
    // externally-exposed callees.
    let (pre_slices, exposed_by_inline) =
        crate::profile::time("thin_lto.stage1.pre_slices", || {
            let pre_slices_ordered: Vec<(usize, PartitionPreSlice<'_>)> = if use_par {
                crate::par::map(&part_order, |&p_idx| {
                    (
                        p_idx,
                        collect_partition_pre_slice(&slice_ctx, p_idx as u32, &part_items[p_idx]),
                    )
                })
            } else {
                part_order
                    .iter()
                    .map(|&p_idx| {
                        (
                            p_idx,
                            collect_partition_pre_slice(
                                &slice_ctx,
                                p_idx as u32,
                                &part_items[p_idx],
                            ),
                        )
                    })
                    .collect()
            };
            let mut pre_slices: Vec<Option<PartitionPreSlice<'_>>> =
                (0..part_ids.len()).map(|_| None).collect();
            for (p_idx, pre) in pre_slices_ordered {
                pre_slices[p_idx] = Some(pre);
            }
            // Any callee referenced by a function imported (or CHA-devirtualized) into another
            // partition `B` can gain a post-inline cross-partition caller in `B` expecting baseline
            // ABI, so it MUST NOT be classified as `local_only` in its home partition `A`.
            let exposed_by_inline = compute_externally_exposed_by_inline(&slice_ctx, &pre_slices);
            (pre_slices, exposed_by_inline)
        });

    // Step 2b: Deduplicate unique `(imp_part, imp_item_indices)` filtered heap-slice queries
    // across all partitions and precompute their digests once in parallel.
    let filtered_heap_slice_hashes: Option<LookupMap<(u32, Vec<u32>), Hash128>> =
        crate::profile::time("thin_lto.stage1.filtered_heap", || {
            part_heap_facts.as_deref().map(|all_heap_facts| {
                let mut unique_pairs: BTreeSet<(u32, Vec<u32>)> = BTreeSet::new();
                for (p_idx, pre_opt) in pre_slices.iter().enumerate() {
                    let Some(pre) = pre_opt.as_ref() else {
                        continue;
                    };
                    let mut by_part: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
                    for &callee_idx in &pre.import_indices {
                        let imp_part = item_part[callee_idx as usize];
                        if imp_part != p_idx as u32 {
                            by_part.entry(imp_part).or_default().push(callee_idx);
                        }
                    }
                    for pair in by_part {
                        unique_pairs.insert(pair);
                    }
                }
                let pairs_vec: Vec<(u32, Vec<u32>)> = unique_pairs.into_iter().collect();
                let plain_box_only = globals.plain_box_only();
                let has_int_to_ptr = globals.has_int_to_ptr();
                let hash_pair = |(imp_part, imp_idxs): (u32, Vec<u32>)| {
                    let imp_names: BTreeSet<&str> = imp_idxs
                        .iter()
                        .map(|&idx| entries[idx as usize].0.as_str())
                        .collect();
                    let mut h = Hasher128::new();
                    heap_partition_facts::hash_partition_heap_slice_filtered(
                        &mut h,
                        &all_heap_facts[imp_part as usize],
                        Some(&imp_names),
                        &globals.heap,
                        globals.byte_views,
                        plain_box_only,
                        has_int_to_ptr,
                    );
                    ((imp_part, imp_idxs), h.finish())
                };
                let hashed = if pairs_vec.len() > 2 && crate::par::num_threads() > 1 {
                    crate::par::map_owned(pairs_vec, hash_pair)
                } else {
                    pairs_vec.into_iter().map(hash_pair).collect()
                };
                hashed.into_iter().collect()
            })
        });
    slice_ctx.filtered_heap_slice_hashes = filtered_heap_slice_hashes.as_ref();

    // Step 3: Build final slices & narrow cache keys with post-inline-sound `local_only_callees`.
    let slices: BTreeMap<PartitionId, ThinLtoPartitionSlice> =
        crate::profile::time("thin_lto.stage1.keys", || {
            let built_slices: Vec<(PartitionId, ThinLtoPartitionSlice)> = if use_par {
                crate::par::map(&part_order, |&p_idx| {
                    let pid = &part_ids[p_idx];
                    let pre = pre_slices[p_idx]
                        .as_ref()
                        .expect("invariant: pre-slice built for every partition");
                    (
                        pid.clone(),
                        finish_partition_slice(
                            &slice_ctx,
                            p_idx as u32,
                            pid,
                            &part_items[p_idx],
                            pre,
                            &exposed_by_inline,
                        ),
                    )
                })
            } else {
                part_order
                    .into_iter()
                    .map(|p_idx| {
                        let pid = &part_ids[p_idx];
                        let pre = pre_slices[p_idx]
                            .as_ref()
                            .expect("invariant: pre-slice built for every partition");
                        (
                            pid.clone(),
                            finish_partition_slice(
                                &slice_ctx,
                                p_idx as u32,
                                pid,
                                &part_items[p_idx],
                                pre,
                                &exposed_by_inline,
                            ),
                        )
                    })
                    .collect()
            };
            built_slices.into_iter().collect()
        });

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
    let sole_callers = build_sole_callers_map(entries, &sole_caller_of);
    #[cfg(not(test))]
    let sole_callers = BTreeMap::new();

    let unused_custom_panic_hook_names = if !scan.flags.hook_install_reachable() {
        all_custom_panic_hook_names
    } else {
        BTreeSet::new()
    };

    if crate::env::knob_enabled(crate::env::EnvKnob::ExplainRepr) {
        eprintln!(
            "[repr] thin-lto: typed_mode={:?} nvec={} nstr={} w2={:?} boxed_defs={} packed_vecs={} smi_u32={} split_i64={} fat_str={} pod_flat={} may_native={} may_soa={} cha_targets={} null_niche={} sentinel_niche={} typeof_union={} zero_niche_u32={} tagged_int={}",
            globals.heap.typed_heap_mode(),
            globals.heap.native_vec_enabled(),
            globals.heap.native_string_enabled(),
            globals.heap.world2_mode(),
            globals.heap.boxed_defs().exact_len(),
            globals.heap.packed_arr_vec_types().len(),
            globals.heap.smi_u32_fields().len(),
            globals.heap.split_i64_fields().len(),
            globals.fat_str(),
            !pod_flat.is_empty(),
            b1_plan.may_run_native_types(),
            b1_plan.may_run_soa(),
            globals.cha_targets.len(),
            enum_repr.null_niche_count(),
            enum_repr.sentinel_niche_count(),
            enum_repr.typeof_union_count(),
            enum_repr.zero_niche_u32_count(),
            enum_repr.tagged_int_count(),
        );
    }

    ThinLtoPlan {
        partitions,
        slices,
        str_prov: globals.str_prov,
        global_flags: globals.flags,
        byte_views: globals.byte_views,
        heap: globals.heap,
        enum_repr,
        pod_flat,
        erased_cast_facts,
        had_disqualified_erased_adt_candidate,
        hook_install_reachable: scan.flags.hook_install_reachable(),
        unused_custom_panic_hook_names,
        allocator_provider,
        part_heap_facts: part_heap_facts.map(PartHeapFactsVec::new),
        heap_iso_override,
        prebuilt_funcs,
        specialized_items,
        stage1_pre_abi_hits,
        b1_plan,
        host_str_mode: crate::link::compile::LaneHostStrMode::Off,
        cha_targets: globals.cha_targets,
        vtables_from_summary: scan.vtables_from_summary,
        drop_glue_from_summary: scan.drop_glue_from_summary,
        sole_callers,
        spill_prefix,
        sentinel_err,
    }
}

/// Deterministic digest of all link/optimizer options and codegen env knobs that affect Stage 2
/// ThinLTO lowering.
#[cfg(test)]
pub(crate) fn thin_lto_opts_hash(opts: &Opts) -> Hash128 {
    thin_lto_opts_hash_for_policy(opts, crate::link::DevirtWorldPolicy::WholeProgram)
}

/// Deterministic digest parameterized by [`crate::link::DevirtWorldPolicy`].
pub(crate) fn thin_lto_opts_hash_for_policy(
    opts: &Opts,
    devirt_policy: crate::link::DevirtWorldPolicy,
) -> Hash128 {
    thin_lto_opts_hash_with_env_and_policy(opts, &crate::env::LinkEnv::capture(), devirt_policy)
}

/// Deterministic [`thin_lto_opts_hash`] parameterized by an explicit [`crate::env::LinkEnv`]
/// snapshot.
#[cfg(test)]
pub(crate) fn thin_lto_opts_hash_with_env(opts: &Opts, env: &crate::env::LinkEnv) -> Hash128 {
    thin_lto_opts_hash_with_env_and_policy(opts, env, crate::link::DevirtWorldPolicy::WholeProgram)
}

/// Deterministic [`thin_lto_opts_hash`] parameterized by explicit [`crate::env::LinkEnv`] and
/// [`crate::link::DevirtWorldPolicy`].
pub(crate) fn thin_lto_opts_hash_with_env_and_policy(
    opts: &Opts,
    env: &crate::env::LinkEnv,
    devirt_policy: crate::link::DevirtWorldPolicy,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.opts.v9\0");
    hasher.write(&partition::opts_hash_with_env(opts, env).to_bytes());
    let ecma_tag = match opts.ecma_target() {
        EcmaTarget::Es2018 => 0u8,
        EcmaTarget::Es2020 => 1u8,
        EcmaTarget::Latest => 2u8,
    };
    hasher.write(&[
        ecma_tag,
        u8::from(opts.chunks().is_empty()),
        devirt_policy.cache_tag(),
    ]);
    let opt_tuple = (opts.flat_abi(), opts.thin_lto());
    let opt_bytes = postcard::to_allocvec(&opt_tuple)
        .expect("postcard serialization of ThinLTO opts is infallible");
    hash_bytes(&mut hasher, &opt_bytes);
    hasher.finish()
}
