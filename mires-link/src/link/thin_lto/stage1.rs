//! Stage 1 ThinLTO whole-program summary, representation-facts, and `&str` provenance solver.
//!
//! Solves global lowering flags, closed-world CHA, summary-backed vtable/drop-glue indexes,
//! cached/parallel `EnumReprPlan` + `PodFlatPlan` + `SmiFields` via [`PartitionReprFacts`],
//! exact/cached `fat_str` provenance, whole-program sole-caller / partition-local callee sets,
//! cross-partition inline import lists, and narrow per-partition cache keys. On warm incremental
//! builds, unchanged partitions hit both `repr/` and `strprov/` caches with **zero** S1/S3
//! decoding.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::fast_hash::LookupMap;

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{PreAbi, VerifiedFunc};
use mires_object::item::{AllocShimBody, AllocatorProvider, SynthesizedItem};
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::semantic::{
    AbiSignature, BodySemantic, CallSemantic, DefinitionId, HostPayload, InlineHint, ItemId,
    Terminator,
};
use mires_object::jir::types::TypeId;
use mires_object::object::{BlobRef, ItemKind, Linkage, Object, SectionId};
use mires_object::opts::DiscoverChunks;

use crate::analysis::byte_views::{ByteViewMode, ByteViewPlan};
use crate::analysis::heap::partition_facts::{
    self as heap_partition_facts, PartitionHeapFacts, PARTITION_HEAP_FACTS_SCHEMA,
};
use crate::analysis::heap::{HeapPlan, TypedHeapMode};
use crate::analysis::str_provenance::{self, StrProvenanceMode};
use crate::diag::Sink;
use crate::item::{JsName, LinkItem, LinkJir};
use crate::jir::summary::{
    ItemClass, ItemSummary, PhysicalSummary, SemanticKey, ThinFlags, ThinSummary,
    PHYSICAL_SUMMARY_FORMAT, THIN_SUMMARY_FORMAT,
};
use crate::link::partition::cache::{exe_fingerprint, PartitionCache};
use crate::link::partition::{
    self, needs_origins, partition_id_for_with_cgu, CguPartitionMap, PartitionId,
};
use crate::lower::js::ptr::cast_partition_facts::{
    self as ecast_partition_facts, PartitionErasedCastFacts, PARTITION_ERASED_CAST_FACTS_SCHEMA,
};
use crate::lower::js::ptr::ErasedCastFacts;
use crate::opt::devirtualize::{ChaTargets, MAX_CHA_COLLECT_VTABLES, MAX_PIC_TARGETS};
use crate::opt::pass_config::PassConfig;
use crate::opts::{EcmaTarget, Opts, Profile};
use crate::plan::abi_flat::AbiPlan;
use crate::plan::enum_repr::partition_facts::{
    self, PartitionReprFacts, PARTITION_REPR_FACTS_SCHEMA,
};
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::pod_flat::PodFlatPlan;

use super::stage2::{ThinLtoLowerer, ThinLtoStrProvProbeInput};

/// Domain-separation tag for Stage 2 ThinLTO partition cache keys.
pub(crate) const THIN_LTO_CACHE_TAG: &[u8] = b"mires.thin_lto.slice.v22\0";

/// Soft item cap per partition before oversized CGU partitions are deterministically sub-split
/// into balanced module-aligned sub-partitions for multi-core scaling.
const MAX_PARTITION_ITEMS: usize = 2_048;

/// Maximum reachable item count eligible for exact whole-program Stage 1 `str_provenance`,
/// exact Tier-A isolation, and bounded whole-program B1 passes (`native_types`, `FatStrRegion`,
/// `SoaPlan`).
const MAX_FULL_STRPROV_ITEMS: usize = 25_000;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum ThinStrProv {
    /// No reachable non-stdlib function observes `&str` provenance; primitive JS strings stay active.
    #[default]
    Primitive,
    /// Fat-slice `&str` (`{ $b, $o, $l }`) is required while owned `String` provenance is unobserved,
    /// keeping universal native `{ s, cap }` `String` and decoupled Phase O inlining active.
    FatDecoupled,
    /// Fat-slice `&str` is required AND owned `String` provenance was observed (or conservatively
    /// assumed / forced), disabling universal native `{ s, cap }` `String`.
    FatObserved,
}

impl ThinStrProv {
    #[inline]
    pub(crate) const fn is_fat(self) -> bool {
        !matches!(self, Self::Primitive)
    }

    #[inline]
    pub(crate) const fn string_observed(self) -> bool {
        matches!(self, Self::FatObserved)
    }

    #[inline]
    pub(crate) const fn is_fat_decoupled(self) -> bool {
        matches!(self, Self::FatDecoupled)
    }

    #[inline]
    pub(crate) fn observe_string_provenance(&mut self, observed: bool) {
        if observed && matches!(self, Self::FatDecoupled) {
            *self = Self::FatObserved;
        }
    }

    #[inline]
    pub(crate) const fn from_flags(fat_str: bool, string_prov_obs: bool) -> Self {
        if !fat_str {
            Self::Primitive
        } else if string_prov_obs {
            Self::FatObserved
        } else {
            Self::FatDecoupled
        }
    }
}

/// Maximum number of partitions recorded in a single monotonic `fat_str = true` witness.
const MAX_WITNESS_PARTITIONS: usize = 32;

/// Profile-aware cross-partition inline import thresholds and per-partition cap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ImportThresholds {
    always_max_bytes: u64,
    inline_hint_max_bytes: u64,
    pure_leaf_max_bytes: u64,
    in_loop_max_bytes: u64,
    const_arg_max_bytes: u64,
    sole_caller_max_bytes: u64,
    general_max_bytes: u64,
    cleanup_always_max_bytes: u64,
    cleanup_in_loop_max_bytes: u64,
    cleanup_sole_caller_max_bytes: u64,
    cleanup_general_max_bytes: u64,
    drop_glue_max_bytes: u64,
    max_imports_per_partition: usize,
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
        max_imports_per_partition: 1_024,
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
        max_imports_per_partition: 256,
    };

    const SIZE: Self = Self {
        max_imports_per_partition: 192,
        ..Self::COMPACT
    };

    const fn for_profile(profile: Option<crate::opts::Profile>) -> Self {
        match profile {
            Some(crate::opts::Profile::ReleaseSpeed) => Self::SPEED,
            Some(crate::opts::Profile::ReleaseSize) => Self::SIZE,
            _ => Self::COMPACT,
        }
    }
}

const IMPORT_CLEANUP_SMALL_MAX_BYTES: u64 = 128;
const MAX_IMPORT_HOPS: u8 = 3;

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
    /// Deterministic narrow cache key covering
    /// `(exe_fp, opts_hash, global_flags, items, inline_imports, imported_sole_callers, external_deps, relevant_cha, local_only_callees)`.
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
    pub(crate) str_prov: ThinStrProv,
    pub(crate) fat_str: bool,
    pub(crate) track_panic_unwind: bool,
    pub(crate) byte_views: ByteViewPlan,
    pub(crate) heap: HeapPlan,
    pub(crate) plain_box_only: bool,
    pub(crate) has_int_to_ptr: bool,
    pub(crate) enum_repr: EnumReprPlan,
    pub(crate) pod_flat: PodFlatPlan,
    pub(crate) erased_cast_facts: Option<ErasedCastFacts>,
    pub(crate) had_disqualified_erased_adt_candidate: bool,
    pub(crate) hook_install_reachable: bool,
    pub(crate) unused_custom_panic_hook_names: BTreeSet<JsName>,
    pub(crate) allocator_provider: AllocatorProvider,
    pub(crate) part_heap_facts: Option<Vec<PartitionHeapFacts>>,
    pub(crate) heap_iso_override: Option<(bool, bool)>,
    /// Stage 1 enum-specialized `VerifiedFunc<PreAbi>` bodies cached for direct Stage 2 reuse
    /// (zero duplicate `build_funcs` across Stage 1b/1c and Stage 2).
    pub(crate) prebuilt_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    /// Items already specialized by `apply_enum_plan_to_subset` in Stage 1 so Stage 2 never
    /// double-specializes `TypeTable`s or `ConstTree`s.
    pub(crate) specialized_items: BTreeSet<JsName>,
    /// Whether bounded whole-program B1 passes (`native_types`, `FatStrRegion`, `SoaPlan`) are
    /// eligible for this program (`<= MAX_FULL_STRPROV_ITEMS` and at least one B1 pass applies).
    pub(crate) whole_program_b1_active: bool,
    pub(crate) may_run_native_types: bool,
    pub(crate) may_run_fat_region: bool,
    pub(crate) may_run_host_str_region: bool,
    pub(crate) may_run_soa: bool,
    pub(crate) host_str_mode: crate::link::compile::LaneHostStrMode,
    /// Live CHA / SSA-PIC vtable targets per principal trait (empty if summary facts are missing).
    pub(crate) cha_targets: BTreeMap<DefinitionId, ChaTargets>,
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
    /// Globally allocated collision-free flat-ABI spill register prefix (`$r` or `$r0_...`).
    pub(crate) spill_prefix: String,
    /// Globally allocated collision-free flat-ABI error-sentinel binding (`$se` or `$se$...`).
    pub(crate) sentinel_err: JsName,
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

/// Full Stage 1 entry point using CGU-aligned partitioning, disk-cached/parallel
/// [`PartitionReprFacts`] (`EnumReprPlan` + `PodFlatPlan` + `SmiFields`), and exact/cached
/// `fat_str` resolution.
#[expect(
    clippy::too_many_arguments,
    reason = "Stage 1 coordinates S2 summaries, cached PartitionReprFacts, and precise fat_str resolution"
)]
pub(crate) fn solve_stage1_with_cgu(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    bigint_prefix: Option<&str>,
    cgu_map: &CguPartitionMap,
    cache: Option<&PartitionCache>,
    runner: &dyn ThinLtoLowerer,
) -> ThinLtoPlan {
    solve_stage1_full_with_mode(
        dcx,
        table,
        reachable,
        opts,
        bigint_prefix,
        str_provenance::env_mode(),
        cgu_map,
        cache,
        runner,
        MAX_FULL_STRPROV_ITEMS,
    )
}

/// Deterministic test entry point exercising the full Stage 1 repr-facts + precise `fat_str` +
/// cached `PartitionHeapFacts` pipeline with an explicit [`StrProvenanceMode`].
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "deterministic Stage 1 test entry point with explicit mode, cache, and runner"
)]
pub(crate) fn solve_stage1_full_for_test(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    bigint_prefix: Option<&str>,
    str_prov_mode: StrProvenanceMode,
    cgu_map: &CguPartitionMap,
    cache: Option<&PartitionCache>,
    runner: &dyn ThinLtoLowerer,
) -> ThinLtoPlan {
    solve_stage1_full_with_mode(
        dcx,
        table,
        reachable,
        opts,
        bigint_prefix,
        str_prov_mode,
        cgu_map,
        cache,
        runner,
        MAX_FULL_STRPROV_ITEMS,
    )
}

/// Deterministic test entry point with an explicit `max_full_strprov_items` cutoff so tests can
/// exercise large-program (>25k items) probe & monotonic witness paths with tiny fixtures.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "deterministic Stage 1 test entry point with explicit cutoff, mode, cache, and runner"
)]
pub(crate) fn solve_stage1_full_with_limit_for_test(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    bigint_prefix: Option<&str>,
    str_prov_mode: StrProvenanceMode,
    cgu_map: &CguPartitionMap,
    cache: Option<&PartitionCache>,
    runner: &dyn ThinLtoLowerer,
    max_full_strprov_items: usize,
) -> ThinLtoPlan {
    solve_stage1_full_with_mode(
        dcx,
        table,
        reachable,
        opts,
        bigint_prefix,
        str_prov_mode,
        cgu_map,
        cache,
        runner,
        max_full_strprov_items,
    )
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
fn solve_stage1_summary_only_with_str_prov_mode_and_cgu(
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
        part_heap_facts: None,
        heap_iso_override: None,
        allocator_provider,
        prebuilt_funcs: BTreeMap::new(),
        specialized_items: BTreeSet::new(),
        all_custom_panic_hook_names: BTreeSet::new(),
        whole_program_b1_active: false,
        may_run_native_types: false,
        may_run_fat_region: false,
        may_run_host_str_region: false,
        may_run_soa: false,
        program_b1_key: None,
        has_missing_table_item,
        opts,
        bigint_prefix,
    })
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "coordinates Stage 1 S2 scan, cached PartitionReprFacts, exact ThinStrProv, cached PartitionHeapFacts + Tier-A isolation, and slice building"
)]
fn solve_stage1_full_with_mode(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    bigint_prefix: Option<&str>,
    str_prov_mode: StrProvenanceMode,
    cgu_map: &CguPartitionMap,
    cache: Option<&PartitionCache>,
    runner: &dyn ThinLtoLowerer,
    max_full_strprov_items: usize,
) -> ThinLtoPlan {
    let _scope = crate::profile::scope("thin_lto.stage1");

    let (mut entries, mut reach_index, has_missing_table_item) =
        build_reachable_index(table, reachable);
    let entries_len = entries.len();
    let (part_ids, part_items, item_part) = partition_dense_entries(&entries, cgu_map);
    let core_and_alloc_ids = partition::discover_core_and_alloc_crate_ids(table);
    let allocator_provider = table
        .values()
        .fold(AllocatorProvider::Unknown, |acc, item| {
            acc.merge(item.allocator_provider)
        });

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
        .filter(|&&(_, item)| is_std_panicking_has_custom_hook(item))
        .map(|&(name, _)| name.clone())
        .collect();

    let passes = PassConfig::from_opts(opts);
    // 1a. Cached & parallel `PartitionReprFacts` (`EnumReprPlan` + `PodFlatPlan` + `SmiFields`).
    let need_repr = passes.enum_repr() && !has_missing_table_item && !scan.any_missing_summary;
    let repr_probe = if need_repr {
        crate::profile::time("thin_lto.stage1_repr", || {
            Some(probe_partition_repr_facts_s2(
                table,
                &entries,
                &reach_index,
                &part_ids,
                &part_items,
                &item_part,
                opts,
                cache,
            ))
        })
    } else {
        None
    };

    let (enum_repr, pod_flat, part_facts) = match repr_probe {
        Some(probe) if !probe.miss_parts.is_empty() => {
            drop(entries);
            drop(reach_index);
            let res = crate::profile::time("thin_lto.stage1_repr", || {
                finish_repr_plans_with_misses(dcx, table, reachable, probe, opts, cache)
            });
            let (new_entries, new_reach_index, _) = build_reachable_index(table, reachable);
            assert_eq!(
                new_entries.len(),
                entries_len,
                "invariant: Stage 1a decoding must not alter reachable table key set"
            );
            entries = new_entries;
            reach_index = new_reach_index;
            res
        }
        Some(probe) => crate::profile::time("thin_lto.stage1_repr", || {
            solve_repr_plans_from_all_hits(probe, opts)
        }),
        None => (EnumReprPlan::default(), PodFlatPlan::default(), None),
    };

    let mut prebuilt_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> =
        BTreeMap::new();
    let mut specialized_items: BTreeSet<JsName> = BTreeSet::new();

    // 1b. Exact 3-state `&str` provenance (`Primitive | FatDecoupled | FatObserved`).
    let need_precise_strprov = str_prov_mode == StrProvenanceMode::Auto
        && !scan.any_missing_summary
        && scan.any_non_std_str_prov_sink;
    let strprov_probe = if need_precise_strprov {
        crate::profile::time("thin_lto.stage1_strprov", || {
            Some(probe_stage1_strprov_s2(
                table,
                &entries,
                &reach_index,
                &part_ids,
                &part_items,
                &item_part,
                &core_and_alloc_ids,
                &scan,
                opts,
                cache,
                max_full_strprov_items,
            ))
        })
    } else {
        None
    };

    let mut cached_part_strprov_keys: Option<Vec<Hash128>> =
        strprov_probe.as_ref().map(|p| p.part_keys.clone());
    let (resolved_str_prov, exact_strprov_ran) = match strprov_probe {
        Some(probe) if probe.resolved_str_prov.is_none() => {
            drop(entries);
            drop(reach_index);
            let (resolved, exact_ran) = crate::profile::time("thin_lto.stage1_strprov", || {
                finish_stage1_strprov_on_miss(
                    dcx,
                    table,
                    reachable,
                    entries_len,
                    max_full_strprov_items,
                    probe,
                    &part_ids,
                    &item_part,
                    &core_and_alloc_ids,
                    &scan,
                    &enum_repr,
                    &mut specialized_items,
                    &mut prebuilt_funcs,
                    opts,
                    cache,
                    runner,
                )
            });
            let (new_entries, new_reach_index, _) = build_reachable_index(table, reachable);
            assert_eq!(
                new_entries.len(),
                entries_len,
                "invariant: Stage 1b decoding must not alter reachable table key set"
            );
            entries = new_entries;
            reach_index = new_reach_index;
            (Some(resolved), exact_ran)
        }
        Some(probe) => (probe.resolved_str_prov, false),
        None => (None, false),
    };

    let mut globals = solve_globals(
        table,
        &entries,
        opts,
        &scan,
        str_prov_mode,
        resolved_str_prov,
        allocator_provider,
    );
    if !exact_strprov_ran && crate::env::knob_enabled(crate::env::EnvKnob::StrProvDebug) {
        eprintln!(
            "[str-prov] result: fat_str={} string_prov={} triggers=0/0",
            globals.str_prov.is_fat(),
            globals.str_prov.string_observed(),
        );
    }

    // 1c. Cached & parallel `PartitionHeapFacts` + `PartitionErasedCastFacts` -> exact
    //     `ByteViewPlan`, `HeapPlan` (+ Tier-A isolation on demand), and `ErasedCastFacts`.
    let need_heap = opts.is_optimized() && !has_missing_table_item && !scan.any_missing_summary;
    let mut part_heap_facts: Option<Vec<PartitionHeapFacts>> = None;
    let mut heap_iso_override: Option<(bool, bool)> = None;
    let mut erased_cast_facts: Option<ErasedCastFacts> = None;
    let mut had_disqualified_erased_adt_candidate = false;
    if need_heap {
        let heap_probe = crate::profile::time("thin_lto.stage1_heap", || {
            probe_partition_heap_facts_s2(
                table,
                &entries,
                &reach_index,
                &part_ids,
                &part_items,
                &item_part,
                &core_and_alloc_ids,
                &scan,
                &all_custom_panic_hook_names,
                part_facts.as_deref(),
                &enum_repr,
                &pod_flat,
                opts,
                cache,
            )
        });
        let heap_keys = heap_probe.part_keys.clone();
        let heap_miss_count = heap_probe.miss_parts.len();
        let heap_hit_count = part_ids.len().saturating_sub(heap_miss_count);
        let built_stage1c = if !heap_probe.miss_parts.is_empty() {
            drop(entries);
            drop(reach_index);
            let res = crate::profile::time("thin_lto.stage1_heap", || {
                finish_heap_facts_with_misses(
                    dcx,
                    table,
                    heap_probe,
                    &core_and_alloc_ids,
                    &scan,
                    &all_custom_panic_hook_names,
                    &enum_repr,
                    &pod_flat,
                    &mut specialized_items,
                    &mut prebuilt_funcs,
                    opts,
                    cache,
                )
            });
            let (new_entries, new_reach_index, _) = build_reachable_index(table, reachable);
            assert_eq!(
                new_entries.len(),
                entries_len,
                "invariant: Stage 1c decoding must not alter reachable table key set"
            );
            entries = new_entries;
            reach_index = new_reach_index;
            res
        } else {
            let all_heap = heap_probe
                .hits
                .into_iter()
                .map(|slot| slot.expect("invariant: all heap partitions hit cache"))
                .collect::<Vec<PartitionHeapFacts>>();
            let all_ecast = heap_probe
                .ecast_hits
                .into_iter()
                .map(|slot| slot.expect("invariant: all ecast partitions hit cache"))
                .collect::<Vec<PartitionErasedCastFacts>>();
            Some((all_heap, all_ecast))
        };

        if let Some((all_heap_facts, all_ecast_facts)) = built_stage1c {
            let empty_native_bodies = BTreeMap::new();
            let heap_fact_refs: Vec<&PartitionHeapFacts> = all_heap_facts.iter().collect();
            let mut heap_res = crate::profile::time("thin_lto.stage1_heap", || {
                heap_partition_facts::solve_heap_and_byte_views_from_partition_facts_with_allocator(
                    &heap_fact_refs,
                    allocator_provider,
                    opts,
                    globals.str_prov.is_fat(),
                    globals.str_prov.string_observed(),
                    &empty_native_bodies,
                    None,
                )
            });

            if heap_res.needs_tier_a_isolation {
                let iso_key = compute_heap_iso_key(
                    globals.str_prov,
                    allocator_provider,
                    &opts.roots,
                    &heap_keys,
                );
                let mut iso_val = cache.and_then(|c| c.read_heap_isolation(iso_key));
                if iso_val.is_none() && entries_len <= max_full_strprov_items {
                    drop(entries);
                    drop(reach_index);
                    let computed = crate::profile::time("thin_lto.stage1_heap_iso", || {
                        run_stage1_tier_a_isolation(
                            dcx,
                            table,
                            reachable,
                            &heap_res.reachable_jir,
                            heap_res.byte_views,
                            globals.str_prov,
                            &scan,
                            &all_custom_panic_hook_names,
                            &enum_repr,
                            &pod_flat,
                            &mut specialized_items,
                            &mut prebuilt_funcs,
                            opts,
                        )
                    });
                    if let Some((eff_non_rc, byte_retype)) = computed {
                        if let Some(c) = cache {
                            if c.write_heap_isolation(iso_key, eff_non_rc, byte_retype)
                                .is_err()
                            {
                                // Non-fatal cache write error; next link recomputes cleanly.
                            }
                        }
                        iso_val = Some((eff_non_rc, byte_retype));
                    }
                    let (new_entries, new_reach_index, _) = build_reachable_index(table, reachable);
                    assert_eq!(
                        new_entries.len(),
                        entries_len,
                        "invariant: Stage 1c isolation decoding must not alter reachable table key set"
                    );
                    entries = new_entries;
                    reach_index = new_reach_index;
                }
                if let Some(iso) = iso_val {
                    heap_iso_override = Some(iso);
                    let fact_refs_again: Vec<&PartitionHeapFacts> = all_heap_facts.iter().collect();
                    heap_res = crate::profile::time("thin_lto.stage1_heap", || {
                        heap_partition_facts::solve_heap_and_byte_views_from_partition_facts_with_allocator(
                            &fact_refs_again,
                            allocator_provider,
                            opts,
                            globals.str_prov.is_fat(),
                            globals.str_prov.string_observed(),
                            &empty_native_bodies,
                            Some(iso),
                        )
                    });
                }
            }

            globals.byte_views = heap_res.byte_views;
            globals.heap = heap_res.analysis.plan;
            globals.plain_box_only = heap_res.analysis.plain_box_only;
            globals.has_int_to_ptr = heap_res.analysis.has_int_to_ptr;
            if crate::env::knob_enabled(crate::env::EnvKnob::HeapDebug) {
                eprintln!(
                    "[thin-lto.heap] hits={heap_hit_count} misses={heap_miss_count} iso={heap_iso_override:?} mode={:?} nvec={} nstr={} boxed_defs={} packed_arr={} plain_box_only={} int_to_ptr={}",
                    globals.heap.typed_heap_mode(),
                    globals.heap.native_vec_enabled,
                    globals.heap.native_string_enabled,
                    globals.heap.boxed_defs.len(),
                    globals.heap.packed_arr_vec_types.len(),
                    globals.plain_box_only,
                    globals.has_int_to_ptr,
                );
            }
            part_heap_facts = Some(all_heap_facts);

            let any_recorded_callees = all_ecast_facts
                .iter()
                .any(PartitionErasedCastFacts::has_recorded_callees);
            let ecast_solved = if any_recorded_callees {
                let item_id_to_name = build_stage1_item_id_map(&entries, &prebuilt_funcs);
                drop(entries);
                drop(reach_index);
                let res = crate::profile::time("thin_lto.stage1_ecast", || {
                    solve_stage1_erased_cast_facts_with_table(
                        dcx,
                        table,
                        &all_ecast_facts,
                        &item_id_to_name,
                        &scan,
                        &enum_repr,
                        &mut specialized_items,
                        &mut prebuilt_funcs,
                        opts,
                    )
                });
                let (new_entries, new_reach_index, _) = build_reachable_index(table, reachable);
                assert_eq!(
                    new_entries.len(),
                    entries_len,
                    "invariant: Stage 1c erased-cast callee decoding must not alter reachable table key set"
                );
                entries = new_entries;
                reach_index = new_reach_index;
                res
            } else {
                crate::profile::time("thin_lto.stage1_ecast", || {
                    let refs: Vec<&PartitionErasedCastFacts> = all_ecast_facts.iter().collect();
                    ecast_partition_facts::solve_erased_cast_facts_with_loader(
                        &refs,
                        opts.is_optimized(),
                        |_, _| {},
                    )
                })
            };
            if let Some(solved) = ecast_solved {
                erased_cast_facts = Some(solved.facts);
                had_disqualified_erased_adt_candidate = solved.had_disqualified_adt_candidate;
            }
        }
    }

    if globals.byte_views.mode() != ByteViewMode::RawByteDerefs {
        globals.heap.smi_u32_fields = enum_repr.smi_u32_fields.clone();
        globals.heap.split_i64_fields = enum_repr.split_i64_fields.clone();
    }

    // Bounded whole-program B1 eligibility (`native_types`, `FatStrRegion`, `SoaPlan`).
    let may_run_native_types = passes.native_representations()
        && part_heap_facts
            .as_deref()
            .is_some_and(|facts| facts.iter().any(|f| f.has_native_type_candidate));
    let may_run_fat_region = globals.fat_str && passes.bstr_opt();
    let may_run_host_str_region =
        !globals.fat_str && passes.bstr_opt() && crate::analysis::host_str_region::env_enabled();
    let may_run_soa = globals.heap.native_vec_enabled
        && passes.soa_vec()
        && part_heap_facts
            .as_deref()
            .is_some_and(|facts| facts.iter().any(|f| !f.referenced_arr_vec_types.is_empty()));
    let full_release_profile = matches!(
        opts.profile,
        Some(crate::opts::Profile::ReleaseSize | crate::opts::Profile::ReleaseSpeed)
    );
    let whole_program_b1_active = entries_len <= max_full_strprov_items
        && opts.is_optimized()
        && !has_missing_table_item
        && !scan.any_missing_summary
        && (may_run_native_types || may_run_fat_region || may_run_soa || full_release_profile);
    let program_b1_key = if whole_program_b1_active {
        let part_keys = cached_part_strprov_keys.take().unwrap_or_else(|| {
            compute_all_part_strprov_keys(&entries, &part_ids, &part_items, opts)
        });
        Some(compute_program_b1_key(&part_ids, &part_keys, opts))
    } else {
        None
    };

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
        enum_repr,
        pod_flat,
        erased_cast_facts,
        had_disqualified_erased_adt_candidate,
        part_facts,
        part_heap_facts,
        heap_iso_override,
        allocator_provider,
        prebuilt_funcs,
        specialized_items,
        all_custom_panic_hook_names,
        whole_program_b1_active,
        may_run_native_types,
        may_run_fat_region,
        may_run_host_str_region,
        may_run_soa,
        program_b1_key,
        has_missing_table_item,
        opts,
        bigint_prefix,
    })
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
    part_facts: Option<Vec<PartitionReprFacts>>,
    part_heap_facts: Option<Vec<PartitionHeapFacts>>,
    heap_iso_override: Option<(bool, bool)>,
    allocator_provider: AllocatorProvider,
    prebuilt_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    specialized_items: BTreeSet<JsName>,
    all_custom_panic_hook_names: BTreeSet<JsName>,
    whole_program_b1_active: bool,
    may_run_native_types: bool,
    may_run_fat_region: bool,
    may_run_host_str_region: bool,
    may_run_soa: bool,
    program_b1_key: Option<Hash128>,
    has_missing_table_item: bool,
    opts: &'a Opts,
    bigint_prefix: Option<&'a str>,
}

fn finalize_stage1_plan(input: Stage1FinalizeInput<'_>) -> ThinLtoPlan {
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
        part_heap_facts,
        heap_iso_override,
        allocator_provider,
        prebuilt_funcs,
        specialized_items,
        all_custom_panic_hook_names,
        whole_program_b1_active,
        may_run_native_types,
        may_run_fat_region,
        may_run_host_str_region,
        may_run_soa,
        program_b1_key,
        has_missing_table_item,
        opts,
        bigint_prefix,
    } = input;

    let extra_roots: BTreeSet<&str> = opts.roots.iter().map(String::as_str).collect();
    let sole_caller_of = if has_missing_table_item {
        vec![NO_SOLE_CALLER; entries.len()]
    } else {
        compute_sole_callers_dense(entries, &extra_roots, &scan)
    };

    let (spill_prefix, sentinel_err) = AbiPlan::allocate_global_spill_and_sentinel(table);
    let opts_digest = thin_lto_opts_hash(opts);
    let (cha_digest, cha_repr_digest, cha_heap_digest, cha_erased_cast_digest) =
        compute_all_cha_digests(
            table,
            entries,
            reach_index,
            item_part,
            &globals,
            &scan.drop_glue_from_summary,
            &enum_repr,
            &pod_flat,
            erased_cast_facts.as_ref(),
            part_facts.as_deref(),
            part_heap_facts.as_deref(),
        );
    let load_origins = needs_origins(opts);
    let slice_ctx = SliceBuildCtx {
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
        enum_repr: &enum_repr,
        pod_flat: &pod_flat,
        erased_cast_facts: erased_cast_facts.as_ref(),
        part_facts: part_facts.as_deref(),
        part_heap_facts: part_heap_facts.as_deref(),
        cha_digest,
        cha_repr_digest,
        cha_heap_digest,
        cha_erased_cast_digest,
        program_b1_key,
        all_custom_panic_hook_names: &all_custom_panic_hook_names,
        hook_install_reachable: scan.hook_install_reachable,
        load_origins,
    };

    let mut part_order: Vec<usize> = (0..part_ids.len()).collect();
    let use_par = part_order.len() > 4 && crate::par::num_threads() > 1;
    if use_par {
        // Schedule largest partitions first (LPT) so multi-thousand-item buckets never create
        // tail-straggler stalls while preserving exact deterministic BTreeMap collection.
        part_order.sort_unstable_by_key(|&p| (std::cmp::Reverse(part_items[p].len()), p));
    }

    // Step 1: Collect cross-partition external deps, inline imports, and CHA need per partition.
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
                    collect_partition_pre_slice(&slice_ctx, p_idx as u32, &part_items[p_idx]),
                )
            })
            .collect()
    };
    let mut pre_slices: Vec<Option<PartitionPreSlice<'_>>> =
        (0..part_ids.len()).map(|_| None).collect();
    for (p_idx, pre) in pre_slices_ordered {
        pre_slices[p_idx] = Some(pre);
    }

    // Step 2: Any callee referenced by a function imported (or CHA-devirtualized) into another
    // partition `B` can gain a post-inline cross-partition caller in `B` expecting baseline ABI,
    // so it MUST NOT be classified as `local_only` in its home partition `A`.
    let exposed_by_inline = compute_externally_exposed_by_inline(&slice_ctx, &pre_slices);

    // Step 3: Build final slices & narrow cache keys with post-inline-sound `local_only_callees`.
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
    let sole_callers = build_sole_callers_map(entries, &sole_caller_of);
    #[cfg(not(test))]
    let sole_callers = BTreeMap::new();

    let unused_custom_panic_hook_names = if !scan.hook_install_reachable {
        all_custom_panic_hook_names
    } else {
        BTreeSet::new()
    };

    if crate::env::knob_enabled(crate::env::EnvKnob::ExplainRepr) {
        eprintln!(
            "[repr] thin-lto: typed_mode={:?} nvec={} nstr={} w2={:?} boxed_defs={} packed_vecs={} smi_u32={} split_i64={} fat_str={} pod_flat={} may_native={} may_soa={} cha_targets={}",
            globals.heap.typed_heap_mode(),
            globals.heap.native_vec_enabled,
            globals.heap.native_string_enabled,
            globals.heap.world2_mode,
            globals.heap.boxed_defs.len(),
            globals.heap.packed_arr_vec_types.len(),
            globals.heap.smi_u32_fields.len(),
            globals.heap.split_i64_fields.len(),
            globals.fat_str,
            !pod_flat.is_empty(),
            may_run_native_types,
            may_run_soa,
            globals.cha_targets.len(),
        );
    }

    ThinLtoPlan {
        partitions,
        slices,
        str_prov: globals.str_prov,
        fat_str: globals.fat_str,
        track_panic_unwind: globals.track_panic_unwind,
        byte_views: globals.byte_views,
        heap: globals.heap,
        plain_box_only: globals.plain_box_only,
        has_int_to_ptr: globals.has_int_to_ptr,
        enum_repr,
        pod_flat,
        erased_cast_facts,
        had_disqualified_erased_adt_candidate,
        hook_install_reachable: scan.hook_install_reachable,
        unused_custom_panic_hook_names,
        allocator_provider,
        part_heap_facts,
        heap_iso_override,
        prebuilt_funcs,
        specialized_items,
        whole_program_b1_active,
        may_run_native_types,
        may_run_fat_region,
        may_run_host_str_region,
        may_run_soa,
        host_str_mode: crate::link::compile::LaneHostStrMode::Off,
        cha_targets: globals.cha_targets,
        vtables_from_summary: scan.vtables_from_summary,
        drop_glue_from_summary: scan.drop_glue_from_summary,
        sole_callers,
        any_missing_summary: globals.any_missing_summary,
        spill_prefix,
        sentinel_err,
    }
}

/// Deterministic digest of all link/optimizer options and codegen env knobs that affect Stage 2
/// ThinLTO lowering.
pub(crate) fn thin_lto_opts_hash(opts: &Opts) -> Hash128 {
    thin_lto_opts_hash_with_env(opts, &crate::env::LinkEnv::capture())
}

/// Deterministic [`thin_lto_opts_hash`] parameterized by an explicit [`crate::env::LinkEnv`]
/// snapshot.
pub(crate) fn thin_lto_opts_hash_with_env(opts: &Opts, env: &crate::env::LinkEnv) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.opts.v5\0");
    hasher.write(&partition::opts_hash_with_env(opts, env).to_bytes());
    let ecma_tag = match opts.ecma_target {
        EcmaTarget::Es2018 => 0u8,
        EcmaTarget::Es2020 => 1u8,
        EcmaTarget::Latest => 2u8,
    };
    hasher.write(&[ecma_tag]);
    let opt_tuple = (opts.flat_abi, opts.thin_lto);
    let opt_bytes = postcard::to_allocvec(&opt_tuple)
        .expect("postcard serialization of ThinLTO opts is infallible");
    hash_bytes(&mut hasher, &opt_bytes);
    hasher.finish()
}

// -------------------------------------------------------------------------------------------
// Dense indexing & fast lookup-only string index (never iterated)
// -------------------------------------------------------------------------------------------

/// Deterministic fixed-key build hasher alias for Stage 1 string lookup tables.
pub(crate) use crate::fast_hash::FastBuildHasher as FastStrBuildHasher;

/// Lookup-only deterministic string hash map (never iterated, so hash layout cannot affect output).
pub(crate) type FastStrMap<'a, V> = LookupMap<&'a str, V>;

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

    let mut reach_index = FastStrMap::with_capacity(entries.len());
    for (idx, &(name, _)) in entries.iter().enumerate() {
        reach_index.insert(name.as_str(), idx as u32);
    }
    (entries, reach_index, has_missing_table_item)
}

/// Extracts up to the first two `::`-separated path segments of `debug_path`, stripping generic
/// `<...>` brackets. For `<Self as Trait>::method` impl paths, extracts the `Self` prefix before
/// `" as "` so trait impls distribute across their owning modules instead of collapsing together.
fn module_prefix_of(debug_path: &str) -> String {
    let source = if let Some(rest) = debug_path.strip_prefix('<') {
        if let Some(as_pos) = rest.find(" as ") {
            &rest[..as_pos]
        } else {
            rest
        }
    } else {
        debug_path
    };

    let bytes = source.as_bytes();
    let mut stripped = String::with_capacity(source.len().min(64));
    let mut depth = 0u32;
    for (i, ch) in source.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' if i == 0 || bytes[i - 1] != b'-' => {
                depth = depth.saturating_sub(1);
            }
            _ if depth == 0 => stripped.push(ch),
            _ => {}
        }
    }

    let mut out = String::new();
    let mut segs = 0usize;
    for seg in stripped.split("::") {
        let trimmed = seg.trim();
        if trimmed.is_empty() {
            continue;
        }
        if segs > 0 {
            out.push_str("::");
        }
        out.push_str(trimmed);
        segs += 1;
        if segs == 2 {
            break;
        }
    }
    if out.is_empty() {
        stripped
    } else {
        out
    }
}

/// Allocates a collision-free sub-partition ID with bit 30 set and bit 31 clear
/// (`0x4000_0000..=0x7fff_ffff`), strictly disjoint from both fallback buckets (`0..64`) and
/// CGU buckets (`0x8000_0000..`).
fn alloc_sub_partition_id(
    existing: &BTreeMap<PartitionId, Vec<u32>>,
    crate_name: &str,
    orig_bucket: u32,
    tag_kind: u8,
    slot: u32,
    fine_slot: u32,
) -> PartitionId {
    let mut salt = 0u32;
    loop {
        let mut hasher = Hasher128::new();
        hasher.write(b"mires.thin_lto.sub_part.v1\0");
        hasher.write(&orig_bucket.to_le_bytes());
        hasher.write(&[tag_kind]);
        hasher.write(&slot.to_le_bytes());
        hasher.write(&fine_slot.to_le_bytes());
        if salt > 0 {
            hasher.write(&salt.to_le_bytes());
        }
        let digest = hasher.finish();
        let bucket = 0x4000_0000u32 | ((digest.lo as u32) & 0x3fff_ffff);
        let candidate = PartitionId {
            crate_name: crate_name.to_owned(),
            bucket,
        };
        if !existing.contains_key(&candidate) {
            return candidate;
        }
        salt = salt.wrapping_add(1);
    }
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

    // Deterministically sub-split oversized CGU/fallback partitions (> MAX_PARTITION_ITEMS) by
    // module prefix (and by item name hash if any module bucket still exceeds 2x the cap) so
    // giant monolithic CGUs scale cleanly across all cores without altering small partitions.
    let any_oversized = grouped
        .values()
        .any(|idxs| idxs.len() > MAX_PARTITION_ITEMS);
    let final_grouped: BTreeMap<PartitionId, Vec<u32>> = if any_oversized {
        let mut split_map: BTreeMap<PartitionId, Vec<u32>> = BTreeMap::new();
        for (pid, idxs) in grouped {
            if idxs.len() <= MAX_PARTITION_ITEMS {
                split_map.insert(pid, idxs);
                continue;
            }
            let num_sub = idxs.len().div_ceil(MAX_PARTITION_ITEMS).clamp(2, 64);
            let mut sub_buckets: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
            for idx in idxs {
                let prefix = module_prefix_of(&entries[idx as usize].1.debug_path);
                let mut hasher = Hasher128::new();
                hasher.write(b"mires.thin_lto.sub_mod.v1\0");
                hasher.write(&pid.bucket.to_le_bytes());
                hash_str(&mut hasher, &prefix);
                let slot = (hasher.finish().lo % (num_sub as u64)) as u32;
                sub_buckets.entry(slot).or_default().push(idx);
            }
            for (slot, sub_idxs) in sub_buckets {
                if sub_idxs.len() > MAX_PARTITION_ITEMS * 2 {
                    let k = sub_idxs.len().div_ceil(MAX_PARTITION_ITEMS).clamp(2, 64);
                    let mut fine_buckets: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
                    for idx in sub_idxs {
                        let name = entries[idx as usize].0;
                        let fine_slot =
                            (Hash128::of(name.as_str().as_bytes()).lo % (k as u64)) as u32;
                        fine_buckets.entry(fine_slot).or_default().push(idx);
                    }
                    for (fine_slot, fine_idxs) in fine_buckets {
                        let sub_pid = alloc_sub_partition_id(
                            &split_map,
                            &pid.crate_name,
                            pid.bucket,
                            1,
                            slot,
                            fine_slot,
                        );
                        split_map.insert(sub_pid, fine_idxs);
                    }
                } else {
                    let sub_pid =
                        alloc_sub_partition_id(&split_map, &pid.crate_name, pid.bucket, 0, slot, 0);
                    split_map.insert(sub_pid, sub_idxs);
                }
            }
        }
        split_map
    } else {
        grouped
    };

    let mut part_ids = Vec::with_capacity(final_grouped.len());
    let mut part_items = Vec::with_capacity(final_grouped.len());
    let mut item_part = vec![0u32; n];
    for (pid, idxs) in final_grouped {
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

enum ChaVtableAccum {
    Small(Vec<u32>),
    Overflow,
}

#[derive(Default)]
struct SummaryScan {
    any_missing_summary: bool,
    all_have_abi: bool,
    any_uses_js_panic_error: bool,
    any_non_std_str_prov_sink: bool,
    any_type_id: bool,
    total_type_id_fns: usize,
    hook_install_reachable: bool,
    any_raw_byte_deref: bool,
    any_host_or_zombie: bool,
    any_cha_global_incomplete: bool,
    any_global_alloc: bool,
    any_non_rc_alloc: bool,
    any_box_or_unsize: bool,
    any_int_to_ptr: bool,
    any_touches_vec_internals: bool,
    any_touches_string_internals: bool,
    any_vtable_missing_fact: bool,
    str_prov_sink_candidates: Vec<u32>,
    vtables_from_summary: BTreeMap<(TypeId, Option<DefinitionId>), JsName>,
    drop_glue_from_summary: BTreeMap<TypeId, JsName>,
    cha_slots: BTreeMap<DefinitionId, ChaVtableAccum>,
    disqualified_traits: BTreeSet<DefinitionId>,
    callee_refs: Vec<CalleeRefInfo>,
    self_recursive: Vec<bool>,
}

struct ChunkScan {
    any_missing_summary: bool,
    all_have_abi: bool,
    any_uses_js_panic_error: bool,
    any_non_std_str_prov_sink: bool,
    any_type_id: bool,
    total_type_id_fns: usize,
    hook_install_reachable: bool,
    any_raw_byte_deref: bool,
    any_host_or_zombie: bool,
    any_cha_global_incomplete: bool,
    any_global_alloc: bool,
    any_non_rc_alloc: bool,
    any_box_or_unsize: bool,
    any_int_to_ptr: bool,
    any_touches_vec_internals: bool,
    any_touches_string_internals: bool,
    any_vtable_missing_fact: bool,
    str_prov_sink_candidates: Vec<u32>,
    self_rec: Vec<u32>,
    ref_edges: Vec<(u32, u32, bool)>,
    vtables: Vec<((TypeId, Option<DefinitionId>), u32)>,
    drop_glues: Vec<(TypeId, u32)>,
    cha_vtables: Vec<(DefinitionId, u32)>,
    disqualified_traits: Vec<DefinitionId>,
}

impl Default for ChunkScan {
    fn default() -> Self {
        Self {
            any_missing_summary: false,
            all_have_abi: true,
            any_uses_js_panic_error: false,
            any_non_std_str_prov_sink: false,
            any_type_id: false,
            total_type_id_fns: 0,
            hook_install_reachable: false,
            any_raw_byte_deref: false,
            any_host_or_zombie: false,
            any_cha_global_incomplete: false,
            any_global_alloc: false,
            any_non_rc_alloc: false,
            any_box_or_unsize: false,
            any_int_to_ptr: false,
            any_touches_vec_internals: false,
            any_touches_string_internals: false,
            any_vtable_missing_fact: false,
            str_prov_sink_candidates: Vec::new(),
            self_rec: Vec::new(),
            ref_edges: Vec::new(),
            vtables: Vec::new(),
            drop_glues: Vec::new(),
            cha_vtables: Vec::new(),
            disqualified_traits: Vec::new(),
        }
    }
}

struct GlobalDecisions {
    str_prov: ThinStrProv,
    fat_str: bool,
    track_panic_unwind: bool,
    byte_views: ByteViewPlan,
    heap: HeapPlan,
    plain_box_only: bool,
    has_int_to_ptr: bool,
    cha_targets: BTreeMap<DefinitionId, ChaTargets>,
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

/// Three-state inspection result for whether a function item contains an opaque `js!{}` host
/// block or unresolved host marker section.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HostBlockCheck {
    /// Decoded function body contains an opaque host block or unresolved host marker section.
    DecodedHasHostBlock,
    /// Decoded function body was inspected and contains no opaque host block.
    DecodedNoHostBlock,
    /// Body is undecoded or not a function body; callers must fail closed.
    UndecodedOrNotFn,
}

impl HostBlockCheck {
    const fn may_have_host_block(self) -> bool {
        match self {
            Self::DecodedHasHostBlock | Self::UndecodedOrNotFn => true,
            Self::DecodedNoHostBlock => false,
        }
    }
}

fn decoded_fn_has_host_block(item: &LinkItem) -> HostBlockCheck {
    let Some(fb) = item.jir.body().and_then(|body| body.as_fn()) else {
        return HostBlockCheck::UndecodedOrNotFn;
    };
    let interns = item.jir.interns();
    for block in &fb.blocks {
        if let Terminator::Call(call) = &block.terminator {
            if let CallSemantic::Host(payload) = &call.semantic {
                match payload {
                    HostPayload::Block(_) => return HostBlockCheck::DecodedHasHostBlock,
                    HostPayload::Marker { section, .. }
                        if interns.and_then(|i| i.str(*section)).is_none() =>
                    {
                        return HostBlockCheck::DecodedHasHostBlock;
                    }
                    _ => {}
                }
            }
        }
    }
    HostBlockCheck::DecodedNoHostBlock
}

fn is_js_boundary_semantic(semantic: BodySemantic) -> bool {
    matches!(
        semantic,
        BodySemantic::JsExport
            | BodySemantic::JsExportUnchecked
            | BodySemantic::JsExportOut
            | BodySemantic::JsMarshalToJs
            | BodySemantic::JsMarshalFromJs
            | BodySemantic::JsCodecToJs
            | BodySemantic::JsCodecFromJs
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
            // Retain conservative `any_host_or_zombie` for byte_views/heap, but do NOT mark
            // `any_cha_global_incomplete`: an ESM import binding cannot synthesize Rust vtables.
            chunk.any_host_or_zombie = true;
        }
        if !item.zombies.is_empty() {
            chunk.any_host_or_zombie = true;
            chunk.any_cha_global_incomplete = true;
        }
        if item.kind == ItemKind::Fn && !item.jir.has_body() {
            chunk.any_cha_global_incomplete = true;
        }
        if item.kind == ItemKind::Static
            && (item.linkage.is_exported() || item.linkage.is_root() || item.dts.is_some())
        {
            chunk.any_cha_global_incomplete = true;
        }
        if item.kind == ItemKind::Fn
            && item.linkage.is_exported()
            && item.dts.is_some()
            && !item.jir.semantic().is_some_and(is_js_boundary_semantic)
        {
            chunk.any_cha_global_incomplete = true;
        }
        if item.crate_name == "std"
            && (item.debug_path.ends_with("::set_hook")
                || item.debug_path.ends_with("::update_hook"))
        {
            chunk.hook_install_reachable = true;
        }
        if item.kind == ItemKind::Fn
            && item.jir.has_body()
            && item.jir.summary().and_then(ItemSummary::abi).is_none()
        {
            chunk.all_have_abi = false;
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
            if sink {
                if str_prov_debug && str_prov_debug_shown < 25 {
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
                if item.kind == ItemKind::Fn {
                    chunk.str_prov_sink_candidates.push(idx_u32);
                }
            }
            chunk.any_non_std_str_prov_sink |= sink;
        }
        if flags.contains(ThinFlags::HAS_TYPE_ID) {
            chunk.any_type_id = true;
            if item.kind == ItemKind::Fn {
                chunk.total_type_id_fns += 1;
            }
        }
        chunk.any_raw_byte_deref |= flags.contains(ThinFlags::HAS_RAW_BYTE_DEREF);
        chunk.any_host_or_zombie |= flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE);
        if item.kind == ItemKind::Fn
            && flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE)
            && decoded_fn_has_host_block(item).may_have_host_block()
        {
            chunk.any_cha_global_incomplete = true;
        }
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
    let str_prov_debug = crate::env::knob_enabled(crate::env::EnvKnob::StrProvDebug);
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
        all_have_abi: !has_missing_table_item,
        callee_refs: vec![CalleeRefInfo::default(); n],
        self_recursive: vec![false; n],
        ..SummaryScan::default()
    };

    for chunk in chunks {
        scan.any_missing_summary |= chunk.any_missing_summary;
        scan.all_have_abi &= chunk.all_have_abi;
        scan.any_uses_js_panic_error |= chunk.any_uses_js_panic_error;
        scan.any_non_std_str_prov_sink |= chunk.any_non_std_str_prov_sink;
        scan.any_type_id |= chunk.any_type_id;
        scan.total_type_id_fns += chunk.total_type_id_fns;
        scan.hook_install_reachable |= chunk.hook_install_reachable;
        scan.any_raw_byte_deref |= chunk.any_raw_byte_deref;
        scan.any_host_or_zombie |= chunk.any_host_or_zombie;
        scan.any_cha_global_incomplete |= chunk.any_cha_global_incomplete;
        scan.any_global_alloc |= chunk.any_global_alloc;
        scan.any_non_rc_alloc |= chunk.any_non_rc_alloc;
        scan.any_box_or_unsize |= chunk.any_box_or_unsize;
        scan.any_int_to_ptr |= chunk.any_int_to_ptr;
        scan.any_touches_vec_internals |= chunk.any_touches_vec_internals;
        scan.any_touches_string_internals |= chunk.any_touches_string_internals;
        scan.any_vtable_missing_fact |= chunk.any_vtable_missing_fact;
        scan.str_prov_sink_candidates
            .extend(chunk.str_prov_sink_candidates);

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
            match scan.cha_slots.get_mut(&principal) {
                None => {
                    scan.cha_slots
                        .insert(principal, ChaVtableAccum::Small(vec![idx]));
                }
                Some(ChaVtableAccum::Small(indices)) => {
                    if !indices.contains(&idx) {
                        indices.push(idx);
                        if indices.len() > MAX_CHA_COLLECT_VTABLES {
                            scan.cha_slots.insert(principal, ChaVtableAccum::Overflow);
                        }
                    }
                }
                Some(ChaVtableAccum::Overflow) => {}
            }
        }
        scan.disqualified_traits.extend(chunk.disqualified_traits);
    }

    scan
}

fn solve_globals(
    _table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    opts: &Opts,
    scan: &SummaryScan,
    str_prov_mode: StrProvenanceMode,
    resolved_str_prov: Option<ThinStrProv>,
    allocator_provider: AllocatorProvider,
) -> GlobalDecisions {
    let missing = scan.any_missing_summary;

    let track_panic_unwind = missing || scan.any_uses_js_panic_error;
    let str_prov = match str_prov_mode {
        StrProvenanceMode::Fat => ThinStrProv::FatObserved,
        StrProvenanceMode::Off => ThinStrProv::Primitive,
        StrProvenanceMode::Auto => {
            resolved_str_prov.unwrap_or(if missing || scan.any_non_std_str_prov_sink {
                ThinStrProv::FatObserved
            } else {
                ThinStrProv::Primitive
            })
        }
    };
    let fat_str = str_prov.is_fat();
    let byte_views = if missing || scan.any_raw_byte_deref || scan.any_host_or_zombie {
        ByteViewPlan::RawByteDerefs
    } else {
        ByteViewPlan::DirectInline
    };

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
    let native_string_enabled = default_opt
        && !missing
        && (!fat_str || !str_prov.string_observed())
        && !scan.any_touches_string_internals
        && (typed_heap_enabled || !scan.any_host_or_zombie);
    let has_int_to_ptr = missing || scan.any_int_to_ptr || !typed_heap_enabled;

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

    let ssa_pic = matches!(opts.profile, Some(Profile::ReleaseSpeed));
    let cha_targets = if missing || scan.any_vtable_missing_fact {
        BTreeMap::new()
    } else {
        scan.cha_slots
            .iter()
            .filter_map(|(&def, slot)| {
                let ChaVtableAccum::Small(indices) = slot else {
                    return None;
                };
                if indices.is_empty() {
                    return None;
                }
                let complete =
                    !scan.any_cha_global_incomplete && !scan.disqualified_traits.contains(&def);
                if !ssa_pic && !(complete && indices.len() == 1) {
                    return None;
                }
                let mut vtables: Vec<JsName> = indices
                    .iter()
                    .map(|&idx| entries[idx as usize].0.clone())
                    .collect();
                vtables.sort();
                vtables.dedup();
                Some((def, ChaTargets::Small { vtables, complete }))
            })
            .collect()
    };

    GlobalDecisions {
        str_prov,
        fat_str,
        track_panic_unwind,
        byte_views,
        heap,
        plain_box_only: false,
        has_int_to_ptr,
        cha_targets,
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

fn collect_cha_parts(
    cha_targets: &BTreeMap<DefinitionId, ChaTargets>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    item_part: &[u32],
    drop_glue_from_summary: &BTreeMap<TypeId, JsName>,
) -> BTreeSet<u32> {
    let mut cha_parts: BTreeSet<u32> = BTreeSet::new();
    for target in cha_targets.values() {
        let Some((vtables, _)) = target.vtables() else {
            continue;
        };
        for vtable_name in vtables {
            let Some(&vt_idx) = reach_index.get(vtable_name.as_str()) else {
                continue;
            };
            cha_parts.insert(item_part[vt_idx as usize]);
            if let Some(vfact) =
                valid_thin(entries[vt_idx as usize].1).and_then(|thin| thin.vtable_fact.as_ref())
            {
                for method in vfact.methods.iter().flatten() {
                    if let Some(&m_idx) = reach_index.get(method.as_str()) {
                        cha_parts.insert(item_part[m_idx as usize]);
                    }
                }
                if let Some(dg) = drop_glue_from_summary.get(&vfact.concrete) {
                    if let Some(&dg_idx) = reach_index.get(dg.as_str()) {
                        cha_parts.insert(item_part[dg_idx as usize]);
                    }
                }
            }
        }
    }
    cha_parts
}

fn compute_cha_digest(
    cha_targets: &BTreeMap<DefinitionId, ChaTargets>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    table: &BTreeMap<JsName, LinkItem>,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(&(cha_targets.len() as u64).to_le_bytes());
    for (def_id, target) in cha_targets {
        hasher.write(&def_id.crate_id.to_le_bytes());
        hasher.write(&def_id.local_hash.to_le_bytes());
        match target {
            ChaTargets::Overflow => hasher.write(&[0]),
            ChaTargets::Small { vtables, complete } => {
                hasher.write(&[1, u8::from(*complete)]);
                hasher.write(&(vtables.len() as u64).to_le_bytes());
                for vtable_name in vtables {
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
            }
        }
    }
    hasher.finish()
}

fn compute_cha_repr_digest(
    cha_parts: &BTreeSet<u32>,
    part_facts: &[PartitionReprFacts],
    enum_repr: &EnumReprPlan,
    pod_flat: &PodFlatPlan,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.cha_repr.v1\0");
    hasher.write(&(cha_parts.len() as u64).to_le_bytes());
    for &part_idx in cha_parts {
        partition_facts::hash_partition_repr_slice(
            &mut hasher,
            &part_facts[part_idx as usize],
            enum_repr,
            pod_flat,
        );
    }
    hasher.finish()
}

fn compute_cha_heap_digest(
    cha_parts: &BTreeSet<u32>,
    part_heap_facts: &[PartitionHeapFacts],
    globals: &GlobalDecisions,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.cha_heap.v1\0");
    hasher.write(&(cha_parts.len() as u64).to_le_bytes());
    for &part_idx in cha_parts {
        heap_partition_facts::hash_partition_heap_slice(
            &mut hasher,
            &part_heap_facts[part_idx as usize],
            &globals.heap,
            globals.byte_views,
            globals.plain_box_only,
            globals.has_int_to_ptr,
        );
    }
    hasher.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "bundles the four CHA digests computed from Stage 1 partition facts"
)]
fn compute_all_cha_digests(
    table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    item_part: &[u32],
    globals: &GlobalDecisions,
    drop_glue_from_summary: &BTreeMap<TypeId, JsName>,
    enum_repr: &EnumReprPlan,
    pod_flat: &PodFlatPlan,
    erased_cast_facts: Option<&ErasedCastFacts>,
    part_facts: Option<&[PartitionReprFacts]>,
    part_heap_facts: Option<&[PartitionHeapFacts]>,
) -> (Hash128, Hash128, Hash128, Hash128) {
    let cha_digest = compute_cha_digest(&globals.cha_targets, entries, reach_index, table);
    let cha_parts = collect_cha_parts(
        &globals.cha_targets,
        entries,
        reach_index,
        item_part,
        drop_glue_from_summary,
    );
    let cha_repr_digest = part_facts
        .map(|facts| compute_cha_repr_digest(&cha_parts, facts, enum_repr, pod_flat))
        .unwrap_or_else(|| Hash128::of(b"mires.thin_lto.cha_repr.empty\0"));
    let cha_heap_digest = part_heap_facts
        .map(|facts| compute_cha_heap_digest(&cha_parts, facts, globals))
        .unwrap_or_else(|| Hash128::of(b"mires.thin_lto.cha_heap.empty\0"));
    let cha_erased_cast_digest = part_facts
        .map(|facts| compute_cha_erased_cast_digest(&cha_parts, facts, erased_cast_facts))
        .unwrap_or_else(|| Hash128::of(b"mires.thin_lto.cha_ecast.empty\0"));
    (
        cha_digest,
        cha_repr_digest,
        cha_heap_digest,
        cha_erased_cast_digest,
    )
}

fn compute_cha_erased_cast_digest(
    cha_parts: &BTreeSet<u32>,
    part_facts: &[PartitionReprFacts],
    erased_cast_facts: Option<&ErasedCastFacts>,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.cha_ecast.v1\0");
    hasher.write(&(cha_parts.len() as u64).to_le_bytes());
    for &part_idx in cha_parts {
        ecast_partition_facts::hash_partition_erased_cast_slice(
            &mut hasher,
            &part_facts[part_idx as usize],
            erased_cast_facts,
        );
    }
    hasher.finish()
}

fn hash_full_erased_cast_facts(hasher: &mut Hasher128, facts: Option<&ErasedCastFacts>) {
    let Some(facts) = facts else {
        hasher.write(&[0]);
        return;
    };
    hasher.write(&[1]);
    hasher.write(&(facts.erased_cast_targets.len() as u64).to_le_bytes());
    for ty in &facts.erased_cast_targets {
        hasher.write(&ty.0.to_le_bytes());
    }
    hasher.write(&(facts.non_arith_zst_erasers.len() as u64).to_le_bytes());
    for ty in &facts.non_arith_zst_erasers {
        hasher.write(&ty.0.to_le_bytes());
    }
    hasher.write(&(facts.safe_erased_adt_fields.len() as u64).to_le_bytes());
    for &(adt_ty, variant, ptr_fidx) in &facts.safe_erased_adt_fields {
        hasher.write(&adt_ty.0.to_le_bytes());
        hasher.write(&variant.to_le_bytes());
        hasher.write(&ptr_fidx.to_le_bytes());
    }
    hasher.write(&(facts.safe_erased_adt_callees.len() as u64).to_le_bytes());
    for &((adt_ty, variant, ptr_fidx), item) in &facts.safe_erased_adt_callees {
        hasher.write(&adt_ty.0.to_le_bytes());
        hasher.write(&variant.to_le_bytes());
        hasher.write(&ptr_fidx.to_le_bytes());
        hasher.write(&item.definition.crate_id.to_le_bytes());
        hasher.write(&item.definition.local_hash.to_le_bytes());
        hasher.write(&item.instantiation.to_le_bytes());
    }
    hasher.write(&(facts.adt_key_fn_fidx.len() as u64).to_le_bytes());
    for (&(adt_ty, variant, ptr_fidx), &fn_fidx) in &facts.adt_key_fn_fidx {
        hasher.write(&adt_ty.0.to_le_bytes());
        hasher.write(&variant.to_le_bytes());
        hasher.write(&ptr_fidx.to_le_bytes());
        hasher.write(&fn_fidx.to_le_bytes());
    }
}

fn hash_slice_erased_cast_facts(
    hasher: &mut Hasher128,
    ctx: &SliceBuildCtx<'_>,
    part_idx: u32,
    imp_parts: &[u32],
    has_relevant_cha: bool,
) {
    match ctx.part_facts {
        Some(all_facts) => {
            hasher.write(&[1]);
            ecast_partition_facts::hash_partition_erased_cast_slice(
                hasher,
                &all_facts[part_idx as usize],
                ctx.erased_cast_facts,
            );
            hasher.write(&(imp_parts.len() as u64).to_le_bytes());
            for &imp_part in imp_parts {
                ecast_partition_facts::hash_partition_erased_cast_slice(
                    hasher,
                    &all_facts[imp_part as usize],
                    ctx.erased_cast_facts,
                );
            }
            if has_relevant_cha {
                hasher.write(&[1]);
                hasher.write(&ctx.cha_erased_cast_digest.to_bytes());
            } else {
                hasher.write(&[0]);
            }
        }
        None => {
            hasher.write(&[0]);
            hash_full_erased_cast_facts(hasher, ctx.erased_cast_facts);
        }
    }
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
    spill_prefix: &'a str,
    sentinel_err: &'a JsName,
    extra_roots: &'a BTreeSet<&'a str>,
    core_and_alloc_ids: &'a BTreeSet<u64>,
    item_part: &'a [u32],
    callee_refs: &'a [CalleeRefInfo],
    self_recursive: &'a [bool],
    sole_caller_of: &'a [u32],
    has_missing_table_item: bool,
    globals: &'a GlobalDecisions,
    drop_glue_from_summary: &'a BTreeMap<TypeId, JsName>,
    enum_repr: &'a EnumReprPlan,
    pod_flat: &'a PodFlatPlan,
    erased_cast_facts: Option<&'a ErasedCastFacts>,
    part_facts: Option<&'a [PartitionReprFacts]>,
    part_heap_facts: Option<&'a [PartitionHeapFacts]>,
    cha_digest: Hash128,
    cha_repr_digest: Hash128,
    cha_heap_digest: Hash128,
    cha_erased_cast_digest: Hash128,
    program_b1_key: Option<Hash128>,
    all_custom_panic_hook_names: &'a BTreeSet<JsName>,
    hook_install_reachable: bool,
    load_origins: bool,
}

#[derive(Clone, Copy)]
struct ImportCandidateIdx {
    callee_idx: u32,
    in_loop: bool,
    inline_always: bool,
    est_bytes: u64,
    /// `owner_idx + 1` when reached via a globally unique sole-caller chain from a single item in
    /// `part_items`; `NO_SOLE_CALLER` (`0`) otherwise.
    sole_root: u32,
}

#[derive(Clone, Copy)]
struct ImportEdgeQuery {
    callee_idx: u32,
    in_loop: bool,
    has_const_arg: bool,
    sole_root: u32,
}

struct SliceKeyParts<'a> {
    part_idx: u32,
    pid: &'a PartitionId,
    part_items: &'a [u32],
    import_indices: &'a [u32],
    imported_sole_callers: &'a [(u32, u32)],
    ext_reach: &'a [u32],
    ext_non_reach: &'a [&'a JsName],
    has_relevant_cha: bool,
    local_only_indices: &'a [u32],
}

fn is_offered_item(item: &LinkItem, _opts: &Opts) -> bool {
    item.jir.summary().is_some_and(|s| s.has_body())
}

struct PartitionPreSlice<'a> {
    ext_reach: Vec<u32>,
    ext_non_reach: Vec<&'a JsName>,
    import_indices: Vec<u32>,
    imported_sole_callers: Vec<(u32, u32)>,
    has_virtual_calls: bool,
}

fn collect_partition_pre_slice<'a>(
    ctx: &SliceBuildCtx<'a>,
    part_idx: u32,
    part_items: &[u32],
) -> PartitionPreSlice<'a> {
    let thresholds = ImportThresholds::for_profile(ctx.opts.profile);
    let mut ext_reach: Vec<u32> = Vec::new();
    let mut ext_non_reach: Vec<&'a JsName> = Vec::new();
    let mut hop0_candidates: Vec<ImportCandidateIdx> = Vec::new();

    for &idx_u32 in part_items {
        let idx = idx_u32 as usize;
        let (_name, item) = ctx.entries[idx];

        for dep in &item.refs {
            if let Some(&dep_idx) = ctx.reach_index.get(dep.as_str()) {
                if ctx.item_part[dep_idx as usize] != part_idx {
                    ext_reach.push(dep_idx);
                    if item.kind == ItemKind::Fn {
                        consider_drop_glue_ref_import(
                            ctx,
                            thresholds,
                            dep_idx,
                            &mut hop0_candidates,
                        );
                    }
                }
            } else if ctx.table.contains_key(dep) {
                ext_non_reach.push(dep);
            }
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
                    let sole_root = if ctx.sole_caller_of[callee_idx as usize] == idx_u32 + 1 {
                        idx_u32 + 1
                    } else {
                        NO_SOLE_CALLER
                    };
                    consider_import_edge(
                        ctx,
                        thresholds,
                        ImportEdgeQuery {
                            callee_idx,
                            in_loop: edge.in_loop,
                            has_const_arg: edge.const_arg_mask != 0,
                            sole_root,
                        },
                        &mut hop0_candidates,
                    );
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

    let mut accepted: BTreeMap<u32, ImportCandidateIdx> = BTreeMap::new();
    let mut frontier: Vec<ImportCandidateIdx> =
        cap_hop_candidates(hop0_candidates, thresholds.max_imports_per_partition);
    for &cand in &frontier {
        accepted.insert(cand.callee_idx, cand);
    }

    for _hop in 1..MAX_IMPORT_HOPS {
        let remaining = thresholds
            .max_imports_per_partition
            .saturating_sub(accepted.len());
        if frontier.is_empty() || remaining == 0 {
            break;
        }
        let mut next_candidates: Vec<ImportCandidateIdx> = Vec::new();
        for parent in &frontier {
            let caller_idx = parent.callee_idx;
            let (_, caller_item) = ctx.entries[caller_idx as usize];
            let Some(thin) = valid_thin(caller_item) else {
                continue;
            };
            for edge in &thin.call_edges {
                let Some(&callee_idx) = ctx.reach_index.get(edge.callee.as_str()) else {
                    continue;
                };
                if ctx.item_part[callee_idx as usize] == part_idx
                    || accepted.contains_key(&callee_idx)
                {
                    continue;
                }
                let sole_root = if parent.sole_root != NO_SOLE_CALLER
                    && ctx.sole_caller_of[callee_idx as usize] == caller_idx + 1
                {
                    parent.sole_root
                } else {
                    NO_SOLE_CALLER
                };
                consider_import_edge(
                    ctx,
                    thresholds,
                    ImportEdgeQuery {
                        callee_idx,
                        in_loop: parent.in_loop || edge.in_loop,
                        has_const_arg: edge.const_arg_mask != 0,
                        sole_root,
                    },
                    &mut next_candidates,
                );
            }
            for dep in &caller_item.refs {
                let Some(&callee_idx) = ctx.reach_index.get(dep.as_str()) else {
                    continue;
                };
                if ctx.item_part[callee_idx as usize] != part_idx
                    && !accepted.contains_key(&callee_idx)
                {
                    consider_drop_glue_ref_import(
                        ctx,
                        thresholds,
                        callee_idx,
                        &mut next_candidates,
                    );
                }
            }
        }
        frontier = cap_hop_candidates(next_candidates, remaining);
        for &cand in &frontier {
            accepted.insert(cand.callee_idx, cand);
        }
    }

    let ssa_pic = matches!(ctx.opts.profile, Some(Profile::ReleaseSpeed));
    let item_needs_cha = |item: &LinkItem| {
        item_has_virtual_call(item)
            || (ssa_pic && valid_thin(item).is_some_and(|t| t.drop_glue_ty.is_some()))
    };
    let has_virtual_calls = !ctx.globals.cha_targets.is_empty()
        && (part_items
            .iter()
            .any(|&idx| item_needs_cha(ctx.entries[idx as usize].1))
            || accepted
                .keys()
                .any(|&idx| item_needs_cha(ctx.entries[idx as usize].1)));

    // Under `ReleaseSpeed`, import small CHA/PIC target methods and concrete drop glues across
    // partitions so Stage 2 can inline them directly into SSA PIC arms.
    if has_virtual_calls && ssa_pic {
        let remaining = thresholds
            .max_imports_per_partition
            .saturating_sub(accepted.len());
        if remaining > 0 {
            let mut pic_candidates: Vec<ImportCandidateIdx> = Vec::new();
            for target in ctx.globals.cha_targets.values() {
                let Some((vtables, _)) = target.vtables() else {
                    continue;
                };
                // Never blindly import methods/drop-glues from wide traits (> MAX_PIC_TARGETS);
                // signature-filtered devirtualization still runs in Stage 2 via `relevant_cha`.
                if vtables.len() > MAX_PIC_TARGETS {
                    continue;
                }
                for vtable_name in vtables {
                    let Some(&vt_idx) = ctx.reach_index.get(vtable_name.as_str()) else {
                        continue;
                    };
                    let Some(vfact) = valid_thin(ctx.entries[vt_idx as usize].1)
                        .and_then(|t| t.vtable_fact.as_ref())
                    else {
                        continue;
                    };
                    for method in vfact.methods.iter().flatten() {
                        if let Some(&m_idx) = ctx.reach_index.get(method.as_str()) {
                            if ctx.item_part[m_idx as usize] != part_idx
                                && !accepted.contains_key(&m_idx)
                            {
                                consider_import_edge(
                                    ctx,
                                    thresholds,
                                    ImportEdgeQuery {
                                        callee_idx: m_idx,
                                        in_loop: false,
                                        has_const_arg: false,
                                        sole_root: NO_SOLE_CALLER,
                                    },
                                    &mut pic_candidates,
                                );
                            }
                        }
                    }
                    if let Some(dg) = ctx.drop_glue_from_summary.get(&vfact.concrete) {
                        if let Some(&dg_idx) = ctx.reach_index.get(dg.as_str()) {
                            if ctx.item_part[dg_idx as usize] != part_idx
                                && !accepted.contains_key(&dg_idx)
                            {
                                consider_import_edge(
                                    ctx,
                                    thresholds,
                                    ImportEdgeQuery {
                                        callee_idx: dg_idx,
                                        in_loop: false,
                                        has_const_arg: false,
                                        sole_root: NO_SOLE_CALLER,
                                    },
                                    &mut pic_candidates,
                                );
                            }
                        }
                    }
                }
            }
            for cand in cap_hop_candidates(pic_candidates, remaining) {
                accepted.insert(cand.callee_idx, cand);
            }
        }
    }

    let mut import_indices: Vec<u32> = Vec::with_capacity(accepted.len());
    let mut imported_sole_callers: Vec<(u32, u32)> = Vec::new();
    for (callee_idx, cand) in accepted {
        import_indices.push(callee_idx);
        if cand.sole_root != NO_SOLE_CALLER {
            imported_sole_callers.push((callee_idx, cand.sole_root - 1));
        }
    }

    PartitionPreSlice {
        ext_reach,
        ext_non_reach,
        import_indices,
        imported_sole_callers,
        has_virtual_calls,
    }
}

fn mark_imported_refs_externally_exposed(
    ctx: &SliceBuildCtx<'_>,
    src_idx: u32,
    importing_part: u32,
    exposed: &mut [bool],
) {
    if ctx.item_part[src_idx as usize] != importing_part {
        exposed[src_idx as usize] = true;
    }
    let (_, src_item) = ctx.entries[src_idx as usize];
    for dep in &src_item.refs {
        if let Some(&dep_idx) = ctx.reach_index.get(dep.as_str()) {
            if ctx.item_part[dep_idx as usize] != importing_part {
                exposed[dep_idx as usize] = true;
            }
            let (_, dep_item) = ctx.entries[dep_idx as usize];
            if dep_item.kind == ItemKind::Vtable {
                if let Some(vtable) = valid_thin(dep_item).and_then(|t| t.vtable_fact.as_ref()) {
                    for method in vtable.methods.iter().flatten() {
                        if let Some(&m_idx) = ctx.reach_index.get(method.as_str()) {
                            if ctx.item_part[m_idx as usize] != importing_part {
                                exposed[m_idx as usize] = true;
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(thin) = valid_thin(src_item) {
        for edge in &thin.call_edges {
            if let Some(&c_idx) = ctx.reach_index.get(edge.callee.as_str()) {
                if ctx.item_part[c_idx as usize] != importing_part {
                    exposed[c_idx as usize] = true;
                }
            }
        }
    }
}

fn compute_externally_exposed_by_inline(
    ctx: &SliceBuildCtx<'_>,
    pre_slices: &[Option<PartitionPreSlice<'_>>],
) -> Vec<bool> {
    let mut exposed = vec![false; ctx.entries.len()];
    let mut cha_method_indices: Vec<u32> = Vec::new();
    for target in ctx.globals.cha_targets.values() {
        let Some((vtables, _)) = target.vtables() else {
            continue;
        };
        for vtable_name in vtables {
            let Some(&vt_idx) = ctx.reach_index.get(vtable_name.as_str()) else {
                continue;
            };
            if let Some(vtable) =
                valid_thin(ctx.entries[vt_idx as usize].1).and_then(|t| t.vtable_fact.as_ref())
            {
                for method in vtable.methods.iter().flatten() {
                    if let Some(&m_idx) = ctx.reach_index.get(method.as_str()) {
                        cha_method_indices.push(m_idx);
                    }
                }
                if let Some(dg) = ctx.drop_glue_from_summary.get(&vtable.concrete) {
                    if let Some(&dg_idx) = ctx.reach_index.get(dg.as_str()) {
                        cha_method_indices.push(dg_idx);
                    }
                }
            }
        }
    }
    cha_method_indices.sort_unstable();
    cha_method_indices.dedup();

    for (p_idx, pre_opt) in pre_slices.iter().enumerate() {
        let Some(pre) = pre_opt.as_ref() else {
            continue;
        };
        let importing_part = p_idx as u32;
        for &imp_idx in &pre.import_indices {
            mark_imported_refs_externally_exposed(ctx, imp_idx, importing_part, &mut exposed);
        }
        if pre.has_virtual_calls {
            for &m_idx in &cha_method_indices {
                mark_imported_refs_externally_exposed(ctx, m_idx, importing_part, &mut exposed);
            }
        }
    }
    exposed
}

fn finish_partition_slice(
    ctx: &SliceBuildCtx<'_>,
    part_idx: u32,
    pid: &PartitionId,
    part_items: &[u32],
    pre: &PartitionPreSlice<'_>,
    exposed_by_inline: &[bool],
) -> ThinLtoPartitionSlice {
    let mut local_only_indices: Vec<u32> = Vec::new();
    for &idx_u32 in part_items {
        let idx = idx_u32 as usize;
        let (name, item) = ctx.entries[idx];
        if !ctx.has_missing_table_item
            && item.kind == ItemKind::Fn
            && is_offered_item(item, ctx.opts)
            && !is_externally_pinned(name, item, ctx.extra_roots)
            && ctx.callee_refs[idx].all_referrers_local()
            && !exposed_by_inline[idx]
        {
            local_only_indices.push(idx_u32);
        }
    }

    let relevant_cha = if pre.has_virtual_calls {
        ctx.globals.cha_targets.clone()
    } else {
        BTreeMap::new()
    };

    let full_key = compute_slice_full_key(
        ctx,
        &SliceKeyParts {
            part_idx,
            pid,
            part_items,
            import_indices: &pre.import_indices,
            imported_sole_callers: &pre.imported_sole_callers,
            ext_reach: &pre.ext_reach,
            ext_non_reach: &pre.ext_non_reach,
            has_relevant_cha: pre.has_virtual_calls,
            local_only_indices: &local_only_indices,
        },
    );

    let items: Vec<JsName> = part_items
        .iter()
        .map(|&idx| ctx.entries[idx as usize].0.clone())
        .collect();
    let inline_imports: BTreeSet<JsName> = pre
        .import_indices
        .iter()
        .map(|&idx| ctx.entries[idx as usize].0.clone())
        .collect();
    let imported_sole_callers: BTreeMap<JsName, JsName> = pre
        .imported_sole_callers
        .iter()
        .map(|&(callee_idx, caller_idx)| {
            (
                ctx.entries[callee_idx as usize].0.clone(),
                ctx.entries[caller_idx as usize].0.clone(),
            )
        })
        .collect();
    let external_deps: BTreeSet<JsName> = pre
        .ext_reach
        .iter()
        .map(|&idx| ctx.entries[idx as usize].0.clone())
        .chain(pre.ext_non_reach.iter().copied().cloned())
        .collect();
    let local_only_callees: BTreeSet<JsName> = local_only_indices
        .iter()
        .map(|&idx| ctx.entries[idx as usize].0.clone())
        .collect();

    ThinLtoPartitionSlice {
        partition: pid.clone(),
        items,
        inline_imports,
        imported_sole_callers,
        external_deps,
        relevant_cha,
        local_only_callees,
        full_key,
    }
}

/// Considers a cross-partition `drop_glue` target referenced via `item.refs`
/// (`ThinSummary::call_edges` omits `Terminator::Drop { glue: DropGlue::Direct }`).
fn consider_drop_glue_ref_import(
    ctx: &SliceBuildCtx<'_>,
    thresholds: ImportThresholds,
    callee_idx: u32,
    candidates: &mut Vec<ImportCandidateIdx>,
) {
    if valid_thin(ctx.entries[callee_idx as usize].1).is_some_and(|t| t.drop_glue_ty.is_some()) {
        consider_import_edge(
            ctx,
            thresholds,
            ImportEdgeQuery {
                callee_idx,
                in_loop: false,
                has_const_arg: false,
                sole_root: NO_SOLE_CALLER,
            },
            candidates,
        );
    }
}

fn consider_import_edge(
    ctx: &SliceBuildCtx<'_>,
    thresholds: ImportThresholds,
    query: ImportEdgeQuery,
    candidates: &mut Vec<ImportCandidateIdx>,
) {
    let callee_pos = query.callee_idx as usize;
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

    let inline_always = callee_thin.inline_hint.is_always();
    let inline_hint = callee_thin.inline_hint.is_hint();
    let is_sole_caller = query.sole_root != NO_SOLE_CALLER;
    let is_small_drop_glue =
        callee_thin.drop_glue_ty.is_some() && est_bytes <= thresholds.drop_glue_max_bytes;
    let qualifies = is_small_drop_glue
        || if flags.contains(ThinFlags::HAS_CLEANUP) {
            (inline_always && est_bytes <= thresholds.cleanup_always_max_bytes)
                || (query.in_loop && est_bytes <= thresholds.cleanup_in_loop_max_bytes)
                || (is_sole_caller && est_bytes <= thresholds.cleanup_sole_caller_max_bytes)
                || est_bytes <= thresholds.cleanup_general_max_bytes
        } else {
            (inline_always && est_bytes <= thresholds.always_max_bytes)
                || (inline_hint && est_bytes <= thresholds.inline_hint_max_bytes)
                || (flags.contains(ThinFlags::IS_PURE_LEAF)
                    && est_bytes <= thresholds.pure_leaf_max_bytes)
                || (query.in_loop && est_bytes <= thresholds.in_loop_max_bytes)
                || (query.has_const_arg && est_bytes <= thresholds.const_arg_max_bytes)
                || (is_sole_caller && est_bytes <= thresholds.sole_caller_max_bytes)
                || est_bytes <= thresholds.general_max_bytes
        };

    if !qualifies {
        return;
    }

    candidates.push(ImportCandidateIdx {
        callee_idx: query.callee_idx,
        in_loop: query.in_loop,
        inline_always,
        est_bytes,
        sole_root: query.sole_root,
    });
}

fn cap_hop_candidates(
    mut candidates: Vec<ImportCandidateIdx>,
    max_imports: usize,
) -> Vec<ImportCandidateIdx> {
    if candidates.is_empty() || max_imports == 0 {
        return Vec::new();
    }
    candidates.sort_unstable_by_key(|c| c.callee_idx);
    let mut write = 0usize;
    for read in 0..candidates.len() {
        let cand = candidates[read];
        if write > 0 && candidates[write - 1].callee_idx == cand.callee_idx {
            candidates[write - 1].in_loop |= cand.in_loop;
            candidates[write - 1].inline_always |= cand.inline_always;
            if candidates[write - 1].sole_root == NO_SOLE_CALLER {
                candidates[write - 1].sole_root = cand.sole_root;
            }
        } else {
            candidates[write] = cand;
            write += 1;
        }
    }
    candidates.truncate(write);

    if candidates.len() <= max_imports {
        return candidates;
    }
    candidates.sort_unstable_by(|a, b| {
        b.in_loop
            .cmp(&a.in_loop)
            .then_with(|| b.inline_always.cmp(&a.inline_always))
            .then_with(|| (b.sole_root != NO_SOLE_CALLER).cmp(&(a.sole_root != NO_SOLE_CALLER)))
            .then_with(|| a.est_bytes.cmp(&b.est_bytes))
            .then_with(|| a.callee_idx.cmp(&b.callee_idx))
    });
    candidates.truncate(max_imports);
    candidates.sort_unstable_by_key(|c| c.callee_idx);
    candidates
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

    hash_str(&mut hasher, ctx.spill_prefix);
    hash_str(&mut hasher, ctx.sentinel_err.as_str());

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

    // 5b. Cross-partition sole-caller ownership (`imported_callee -> owning_caller`).
    hasher.write(&(parts.imported_sole_callers.len() as u64).to_le_bytes());
    for &(callee_idx, caller_idx) in parts.imported_sole_callers {
        hash_str(&mut hasher, ctx.entries[callee_idx as usize].0.as_str());
        hash_str(&mut hasher, ctx.entries[caller_idx as usize].0.as_str());
    }

    // 6. Narrow per-partition `EnumReprPlan` + `PodFlatPlan` + `SmiFields` slice (own partition,
    //    imported callee partitions, and relevant CHA partitions when virtual calls exist).
    let mut imp_parts: Vec<u32> = Vec::new();
    for &callee_idx in parts.import_indices {
        let imp_part = ctx.item_part[callee_idx as usize];
        if imp_part != parts.part_idx {
            imp_parts.push(imp_part);
        }
    }
    imp_parts.sort_unstable();
    imp_parts.dedup();

    match ctx.part_facts {
        Some(all_facts) => {
            hasher.write(&[1]);
            partition_facts::hash_partition_repr_slice(
                &mut hasher,
                &all_facts[parts.part_idx as usize],
                ctx.enum_repr,
                ctx.pod_flat,
            );
            hasher.write(&(imp_parts.len() as u64).to_le_bytes());
            for &imp_part in &imp_parts {
                partition_facts::hash_partition_repr_slice(
                    &mut hasher,
                    &all_facts[imp_part as usize],
                    ctx.enum_repr,
                    ctx.pod_flat,
                );
            }
            if parts.has_relevant_cha {
                hasher.write(&[1]);
                hasher.write(&ctx.cha_repr_digest.to_bytes());
            } else {
                hasher.write(&[0]);
            }
        }
        None => hasher.write(&[0]),
    }

    // 7. Narrow per-partition `HeapPlan` slice (own partition, imported callee partitions, and
    //    relevant CHA partitions) so unrelated crates' boxed types never bust this partition.
    match ctx.part_heap_facts {
        Some(all_heap_facts) => {
            hasher.write(&[1]);
            heap_partition_facts::hash_partition_heap_slice(
                &mut hasher,
                &all_heap_facts[parts.part_idx as usize],
                &ctx.globals.heap,
                ctx.globals.byte_views,
                ctx.globals.plain_box_only,
                ctx.globals.has_int_to_ptr,
            );
            hasher.write(&(imp_parts.len() as u64).to_le_bytes());
            for &imp_part in &imp_parts {
                heap_partition_facts::hash_partition_heap_slice(
                    &mut hasher,
                    &all_heap_facts[imp_part as usize],
                    &ctx.globals.heap,
                    ctx.globals.byte_views,
                    ctx.globals.plain_box_only,
                    ctx.globals.has_int_to_ptr,
                );
            }
            if parts.has_relevant_cha {
                hasher.write(&[1]);
                hasher.write(&ctx.cha_heap_digest.to_bytes());
            } else {
                hasher.write(&[0]);
            }
        }
        None => hasher.write(&[0]),
    }

    // 7c. Narrow per-partition `ErasedCastFacts` slice (own partition, imported callee
    //     partitions, and relevant CHA partitions) via `PartitionReprFacts::referenced_types`.
    hash_slice_erased_cast_facts(
        &mut hasher,
        ctx,
        parts.part_idx,
        &imp_parts,
        parts.has_relevant_cha,
    );

    // 8. Whole-program B1 program key (only active for small/medium programs with native_types /
    //    FatStrRegion / SoaPlan candidates; never set on > MAX_FULL_STRPROV_ITEMS builds).
    match ctx.program_b1_key {
        Some(b1_key) => {
            hasher.write(&[1]);
            hasher.write(&b1_key.to_bytes());
        }
        None => hasher.write(&[0]),
    }

    // 9. Unused custom panic-hook folding flag (only when this partition or its imports mention
    //    `std::panicking::has_custom_hook`).
    if !ctx.all_custom_panic_hook_names.is_empty() {
        let mentions_hook = parts
            .part_items
            .iter()
            .chain(parts.import_indices.iter())
            .any(|&idx| {
                let (name, item) = ctx.entries[idx as usize];
                ctx.all_custom_panic_hook_names.contains(name)
                    || item
                        .refs
                        .iter()
                        .any(|r| ctx.all_custom_panic_hook_names.contains(r))
            });
        if mentions_hook {
            hasher.write(&[1, u8::from(ctx.hook_install_reachable)]);
        } else {
            hasher.write(&[0]);
        }
    } else {
        hasher.write(&[0]);
    }

    hasher.finish()
}

fn hash_global_flags(hasher: &mut Hasher128, globals: &GlobalDecisions) {
    let str_prov_tag = match globals.str_prov {
        ThinStrProv::Primitive => 0u8,
        ThinStrProv::FatDecoupled => 1u8,
        ThinStrProv::FatObserved => 2u8,
    };
    let bv_tag = match globals.byte_views {
        ByteViewPlan::ProxyFreeElideScalar => 0u8,
        ByteViewPlan::DirectInline => 1u8,
        ByteViewPlan::RawByteDerefs => 2u8,
        ByteViewPlan::RawByteInitialized => 3u8,
    };
    let heap = &globals.heap;
    let typed_mode_tag = match heap.typed_heap_mode() {
        TypedHeapMode::Off => 0u8,
        TypedHeapMode::BlkRegistered => 1u8,
        TypedHeapMode::Unregistered => 2u8,
    };
    hasher.write(&[
        str_prov_tag,
        u8::from(globals.fat_str),
        u8::from(globals.track_panic_unwind),
        bv_tag,
        typed_mode_tag,
        heap.world2_mode.tag(),
        u8::from(heap.typed_heap_enabled),
        u8::from(heap.native_vec_enabled),
        u8::from(heap.native_string_enabled),
        u8::from(heap.string_capacity_observed),
        u8::from(heap.rc_retype_reachable),
        u8::from(heap.raw_alloc_reachable),
        u8::from(heap.non_rc_raw_alloc_reachable),
        u8::from(heap.any_boxed),
        u8::from(heap.all_adts_boxed),
        u8::from(heap.all_non_adt_boxed),
        u8::from(heap.all_zst_fields_observed),
        u8::from(heap.fat_str),
        u8::from(globals.plain_box_only),
        u8::from(globals.has_int_to_ptr),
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
                Some(chunk_name) => {
                    hasher.write(&[1]);
                    hash_str(hasher, chunk_name);
                }
                None => hasher.write(&[0]),
            }
        }
    }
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

// -------------------------------------------------------------------------------------------
// Cached & parallel `PartitionReprFacts` (`EnumReprPlan` + `PodFlatPlan` + `SmiFields`)
// -------------------------------------------------------------------------------------------

struct ReprMissPartition {
    part_idx: usize,
    repr_key: Hash128,
    cacheable: bool,
    item_names: Vec<JsName>,
}

struct PartitionReprProbe {
    hits: Vec<Option<PartitionReprFacts>>,
    miss_parts: Vec<ReprMissPartition>,
    miss_decode_names: Vec<JsName>,
}

fn repr_facts_opts_digest(opts: &Opts) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.repr_opts.v1\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&PARTITION_REPR_FACTS_SCHEMA.to_le_bytes());
    let discover_tag: u8 = match opts.module.discover_chunks {
        DiscoverChunks::Off => 1,
        DiscoverChunks::Auto => 2,
        DiscoverChunks::On => 3,
    };
    let passes = PassConfig::from_opts(opts);
    hasher.write(&[
        u8::from(passes.is_optimized()),
        u8::from(passes.ast_dce()),
        u8::from(passes.native_representations()),
        u8::from(opts.chunks().is_empty()),
        discover_tag,
        u8::from(!passes.pod_flat()),
        u8::from(!passes.enum_repr()),
    ]);
    hasher.finish()
}

fn item_has_host_boundary_marker(item: &LinkItem) -> bool {
    item.jir
        .summary()
        .is_some_and(|s| s.class().contains(ItemClass::HOST))
        || valid_thin(item).is_some_and(|t| t.flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE))
}

fn hash_repr_dep_interface(
    hasher: &mut Hasher128,
    table: &BTreeMap<JsName, LinkItem>,
    dep: &LinkItem,
    opts: &Opts,
    part_has_host: bool,
) {
    hasher.write(&[1]);
    hash_item_kind(hasher, dep.kind);
    hasher.write(&[
        u8::from(dep.linkage.is_exported()),
        u8::from(dep.dts.is_some()),
        u8::from(is_offered_item(dep, opts)),
    ]);
    if dep.kind == ItemKind::Vtable {
        hasher.write(&(dep.refs.len() as u64).to_le_bytes());
        for r in &dep.refs {
            hash_str(hasher, r.as_str());
            match table.get(r) {
                Some(ref_item) => {
                    let ref_offered = is_offered_item(ref_item, opts);
                    hasher.write(&[1]);
                    hash_item_kind(hasher, ref_item.kind);
                    hasher.write(&[u8::from(ref_offered)]);
                    if !ref_offered {
                        hash_opt_hash(
                            hasher,
                            ref_item.jir.summary().and_then(ItemSummary::semantic_hash),
                        );
                    }
                }
                None => hasher.write(&[0]),
            }
        }
    }
    if part_has_host {
        match dep.jir.summary() {
            Some(summary) => {
                hasher.write(&[1]);
                hash_opt_type_id(hasher, summary.thin().and_then(|t| t.drop_glue_ty));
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
            }
            None => hasher.write(&[0]),
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes content-only S2 PartitionReprFacts key without decoding sibling bodies"
)]
fn compute_repr_facts_key(
    table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    item_part: &[u32],
    part_idx: u32,
    pid: &PartitionId,
    part_items: &[u32],
    opts: &Opts,
    repr_opts_digest: Hash128,
    extra_roots: &BTreeSet<&str>,
    any_non_offered_drop_glue: bool,
) -> (Hash128, bool, bool) {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.repr_facts.v1\0");
    hasher.write(&repr_opts_digest.to_bytes());
    hash_str(&mut hasher, &pid.crate_name);
    hasher.write(&pid.bucket.to_le_bytes());

    let mut has_any_body = false;
    let mut all_bodies_pinned = true;
    let mut part_has_host = false;
    let mut ext_reach: Vec<u32> = Vec::new();
    let mut ext_non_reach: Vec<&JsName> = Vec::new();

    hasher.write(&(part_items.len() as u64).to_le_bytes());
    for &idx in part_items {
        let (name, item) = entries[idx as usize];
        let offered = is_offered_item(item, opts);
        let has_body = item.jir.has_body();
        has_any_body |= has_body;
        part_has_host |= item_has_host_boundary_marker(item);

        hash_str(&mut hasher, name.as_str());
        hash_item_kind(&mut hasher, item.kind);
        hash_linkage(&mut hasher, &item.linkage);
        hasher.write(&[
            u8::from(item.dts.is_some()),
            u8::from(extra_roots.contains(name.as_str())),
            u8::from(offered),
            u8::from(has_body),
        ]);
        match item.jir.summary() {
            Some(summary) => {
                hasher.write(&[1]);
                hash_semantic_key(&mut hasher, &summary.key);
                let sem_hash = summary.semantic_hash();
                hash_opt_hash(&mut hasher, sem_hash);
                hasher.write(&summary.class().0.to_le_bytes());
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
        }
        hasher.write(&(item.refs.len() as u64).to_le_bytes());
        for dep in &item.refs {
            hash_str(&mut hasher, dep.as_str());
            if let Some(&dep_idx) = reach_index.get(dep.as_str()) {
                if item_part[dep_idx as usize] != part_idx {
                    ext_reach.push(dep_idx);
                }
            } else if table.contains_key(dep) {
                ext_non_reach.push(dep);
            }
        }
    }

    hasher.write(&[u8::from(part_has_host)]);
    if part_has_host {
        hasher.write(&[u8::from(any_non_offered_drop_glue)]);
    }

    ext_reach.sort_unstable();
    ext_reach.dedup();
    ext_non_reach.sort_unstable();
    ext_non_reach.dedup();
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
            hash_str(&mut hasher, dep_name.as_str());
            hash_repr_dep_interface(&mut hasher, table, dep, opts, part_has_host);
            r_pos += 1;
        } else {
            let dep_name = ext_non_reach[nr_pos];
            hash_str(&mut hasher, dep_name.as_str());
            match table.get(dep_name) {
                Some(dep) => hash_repr_dep_interface(&mut hasher, table, dep, opts, part_has_host),
                None => hasher.write(&[0]),
            }
            nr_pos += 1;
        }
    }

    let cacheable = has_any_body && all_bodies_pinned;
    (hasher.finish(), has_any_body, cacheable)
}

#[expect(
    clippy::too_many_arguments,
    reason = "probes cached PartitionReprFacts in parallel purely from S2 summaries"
)]
fn probe_partition_repr_facts_s2(
    table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    part_ids: &[PartitionId],
    part_items: &[Vec<u32>],
    item_part: &[u32],
    opts: &Opts,
    cache: Option<&PartitionCache>,
) -> PartitionReprProbe {
    let repr_opts_digest = repr_facts_opts_digest(opts);
    let extra_roots: BTreeSet<&str> = opts.roots.iter().map(String::as_str).collect();
    let any_non_offered_drop_glue = entries.iter().any(|&(_, item)| {
        item.jir
            .summary()
            .and_then(ItemSummary::thin)
            .and_then(|t| t.drop_glue_ty)
            .is_some()
            && !is_offered_item(item, opts)
    });

    let part_indices: Vec<usize> = (0..part_ids.len()).collect();
    let probe_one = |p_idx: usize| -> (Hash128, bool, bool, Option<PartitionReprFacts>) {
        let (repr_key, has_any_body, cacheable) = compute_repr_facts_key(
            table,
            entries,
            reach_index,
            item_part,
            p_idx as u32,
            &part_ids[p_idx],
            &part_items[p_idx],
            opts,
            repr_opts_digest,
            &extra_roots,
            any_non_offered_drop_glue,
        );
        let cached = if cacheable {
            cache
                .and_then(|c| c.read_repr_facts(repr_key))
                .and_then(|bytes| PartitionReprFacts::from_wire_bytes(&bytes))
        } else {
            None
        };
        (repr_key, has_any_body, cacheable, cached)
    };

    let probed: Vec<(Hash128, bool, bool, Option<PartitionReprFacts>)> =
        if part_indices.len() > 4 && crate::par::num_threads() > 1 {
            crate::par::map(&part_indices, |&p_idx| probe_one(p_idx))
        } else {
            part_indices.into_iter().map(probe_one).collect()
        };

    let mut hits: Vec<Option<PartitionReprFacts>> = Vec::with_capacity(part_ids.len());
    let mut miss_parts: Vec<ReprMissPartition> = Vec::new();
    let mut miss_decode_names: Vec<JsName> = Vec::new();

    for (p_idx, (repr_key, has_any_body, cacheable, cached)) in probed.into_iter().enumerate() {
        match cached {
            Some(facts) => hits.push(Some(facts)),
            None => {
                hits.push(None);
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
                miss_parts.push(ReprMissPartition {
                    part_idx: p_idx,
                    repr_key,
                    cacheable,
                    item_names,
                });
            }
        }
    }

    PartitionReprProbe {
        hits,
        miss_parts,
        miss_decode_names,
    }
}

fn solve_repr_plans_from_all_hits(
    probe: PartitionReprProbe,
    opts: &Opts,
) -> (EnumReprPlan, PodFlatPlan, Option<Vec<PartitionReprFacts>>) {
    let all_facts: Vec<PartitionReprFacts> = probe
        .hits
        .into_iter()
        .map(|slot| slot.expect("invariant: all repr partitions hit cache"))
        .collect();
    let fact_refs: Vec<&PartitionReprFacts> = all_facts.iter().collect();
    let (enum_repr, pod_flat) =
        partition_facts::solve_repr_plans_from_partition_facts(&fact_refs, &BTreeSet::new(), opts);
    (enum_repr, pod_flat, Some(all_facts))
}

fn finish_repr_plans_with_misses(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    mut probe: PartitionReprProbe,
    opts: &Opts,
    cache: Option<&PartitionCache>,
) -> (EnumReprPlan, PodFlatPlan, Option<Vec<PartitionReprFacts>>) {
    if !probe.miss_decode_names.is_empty() {
        crate::profile::time("thin_lto.stage1_repr.decode", || {
            partition::decode_name_set(dcx, table, &probe.miss_decode_names, opts);
        });
    }

    // Fail closed if any miss body-bearing item failed to decode.
    let decode_failed = probe.miss_parts.iter().any(|miss| {
        miss.item_names.iter().any(|name| {
            table.get(name).is_some_and(|it| {
                it.jir.has_body() && (it.jir.body().is_none() || it.jir.interns().is_none())
            })
        })
    });
    if decode_failed {
        return (EnumReprPlan::default(), PodFlatPlan::default(), None);
    }

    let scanned: Vec<(usize, PartitionReprFacts)> =
        crate::profile::time("thin_lto.stage1_repr.scan", || {
            let offered_set: BTreeSet<&str> = reachable
                .iter()
                .filter_map(|name| {
                    let item = table.get(name)?;
                    is_offered_item(item, opts).then_some(name.as_str())
                })
                .collect();
            let items_by_id = partition_facts::build_items_by_id(table);
            let drop_glue_by_ty = partition_facts::build_drop_glue_by_ty(table);

            let mut miss_order: Vec<usize> = (0..probe.miss_parts.len()).collect();
            if miss_order.len() > 2 && crate::par::num_threads() > 1 {
                miss_order.sort_unstable_by_key(|&i| {
                    (std::cmp::Reverse(probe.miss_parts[i].item_names.len()), i)
                });
                crate::par::map(&miss_order, |&m_idx| {
                    let miss = &probe.miss_parts[m_idx];
                    let facts = partition_facts::scan_partition_repr_facts(
                        table,
                        &miss.item_names,
                        &offered_set,
                        &items_by_id,
                        &drop_glue_by_ty,
                        opts,
                    );
                    (m_idx, facts)
                })
            } else {
                miss_order
                    .into_iter()
                    .map(|m_idx| {
                        let miss = &probe.miss_parts[m_idx];
                        let facts = partition_facts::scan_partition_repr_facts(
                            table,
                            &miss.item_names,
                            &offered_set,
                            &items_by_id,
                            &drop_glue_by_ty,
                            opts,
                        );
                        (m_idx, facts)
                    })
                    .collect()
            }
        });

    let mut to_persist: Vec<(Hash128, usize)> = Vec::new();
    for (m_idx, facts) in scanned {
        let miss = &probe.miss_parts[m_idx];
        if miss.cacheable && cache.is_some() {
            to_persist.push((miss.repr_key, miss.part_idx));
        }
        probe.hits[miss.part_idx] = Some(facts);
    }

    let all_facts: Vec<PartitionReprFacts> = probe
        .hits
        .into_iter()
        .map(|slot| slot.expect("invariant: every partition has PartitionReprFacts"))
        .collect();

    if let Some(cache) = cache {
        if !to_persist.is_empty() {
            crate::profile::time("thin_lto.stage1_repr.write", || {
                if to_persist.len() > 2 && crate::par::num_threads() > 1 {
                    let _written = crate::par::map(&to_persist, |&(repr_key, part_idx)| {
                        let bytes = all_facts[part_idx].to_wire_bytes();
                        cache.write_repr_facts(repr_key, &bytes).is_ok()
                    });
                } else {
                    for &(repr_key, part_idx) in &to_persist {
                        let bytes = all_facts[part_idx].to_wire_bytes();
                        if cache.write_repr_facts(repr_key, &bytes).is_err() {
                            // Non-fatal cache write error; next link recomputes cleanly.
                        }
                    }
                }
            });
        }
    }

    let fact_refs: Vec<&PartitionReprFacts> = all_facts.iter().collect();
    let (enum_repr, pod_flat) =
        partition_facts::solve_repr_plans_from_partition_facts(&fact_refs, &BTreeSet::new(), opts);
    (enum_repr, pod_flat, Some(all_facts))
}

// -------------------------------------------------------------------------------------------
// Stage 1 helpers: enum specialization, prebuilt VerifiedFunc<PreAbi>, panic-hook detection
// -------------------------------------------------------------------------------------------

fn is_std_panicking_has_custom_hook(item: &LinkItem) -> bool {
    item.crate_name == "std"
        && (item.debug_path == "panicking::has_custom_hook"
            || item
                .debug_path
                .strip_prefix("std::")
                .is_some_and(|rest| rest == "panicking::has_custom_hook"))
}

pub(crate) fn specialize_enum_subset_once(
    table: &mut BTreeMap<JsName, LinkItem>,
    enum_repr: &EnumReprPlan,
    candidates: &[JsName],
    specialized_items: &mut BTreeSet<JsName>,
) {
    if enum_repr.decisions.is_empty()
        && enum_repr.newtype_erasures.is_empty()
        && enum_repr.immutable_int_tag_enums.is_empty()
    {
        return;
    }
    let mut seen: BTreeSet<&JsName> = BTreeSet::new();
    let todo: Vec<JsName> = candidates
        .iter()
        .filter(|name| {
            seen.insert(*name)
                && !specialized_items.contains(*name)
                && table
                    .get(*name)
                    .is_some_and(|it| it.jir.interns().is_some())
        })
        .cloned()
        .collect();
    if todo.is_empty() {
        return;
    }
    partition_facts::apply_enum_plan_to_subset(table, &todo, enum_repr);
    specialized_items.extend(todo);
}

fn build_stage1_funcs_into(
    table: &BTreeMap<JsName, LinkItem>,
    names: &[JsName],
    opts: &Opts,
    out: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) {
    let mut seen: BTreeSet<&JsName> = BTreeSet::new();
    let mut eligible: Vec<(&JsName, &LinkItem)> = names
        .iter()
        .filter_map(|name| {
            if !seen.insert(name) || out.contains_key(name) {
                return None;
            }
            let item = table.get(name)?;
            let body = item.jir.body()?;
            if item.jir.summary().is_none() || item.jir.interns().is_none() || !body.is_function() {
                return None;
            }
            Some((name, item))
        })
        .collect();
    if eligible.is_empty() {
        return;
    }
    eligible.sort_by(|(a_name, a_item), (b_name, b_item)| {
        let blocks = |item: &LinkItem| {
            item.jir
                .body()
                .and_then(mires_object::jir::semantic::Body::as_fn)
                .map_or(0, |fn_body| fn_body.blocks.len())
        };
        blocks(b_item)
            .cmp(&blocks(a_item))
            .then_with(|| a_name.cmp(b_name))
    });
    let items = crate::lower::js::host::ItemIndex::new();
    let drop_glue = crate::lower::js::host::DropGlueIndex::new();
    let vtables = crate::lower::js::unsize::VtableIndex::new();
    let default_heap = HeapPlan::default();
    let empty_retargets = BTreeMap::new();
    let built = crate::par::map(&eligible, |&(name, item)| {
        let summary = item.jir.summary().expect("eligible item has summary");
        let body = item.jir.body().expect("eligible item has body");
        let interns = item.jir.interns().expect("eligible item has interns");
        let input = crate::lower::LowerInput {
            name,
            summary,
            body: mires_object::item::BodyRef::Decoded(body),
            interns,
            table: &interns.types,
            origins: item.jir.origins(),
            items: &items,
            drop_glue: &drop_glue,
            vtables: &vtables,
            opts,
            call_retargets: &empty_retargets,
            byte_views: ByteViewPlan::default(),
            heap: Some(&default_heap),
            nested_clone: crate::lower::NestedClone::default(),
            str_repr: crate::lower::StrWireRepr::from_fat(false),
            track_panic_unwind: false,
            phase: crate::lower::LoweringPhase::BuildOnly,
        };
        crate::lower::build_func(&input)
    });
    for ((name, _), res) in eligible.into_iter().zip(built) {
        out.insert(name.clone(), res);
    }
}

fn hash_allocator_provider(hasher: &mut Hasher128, prov: AllocatorProvider) {
    let tag: u8 = match prov {
        AllocatorProvider::Unknown => 0,
        AllocatorProvider::Default => 1,
        AllocatorProvider::Custom => 2,
        AllocatorProvider::Conflict => 3,
    };
    hasher.write(&[tag]);
}

// -------------------------------------------------------------------------------------------
// Stage 1b: Exact 3-state `&str` provenance (`ThinStrProv`) hint / witness / probe / exact
// -------------------------------------------------------------------------------------------

struct ThinLtoProbePlan {
    probe_names: Vec<JsName>,
    complete_candidates: BTreeSet<JsName>,
}

struct Stage1StrProvProbe {
    resolved_str_prov: Option<ThinStrProv>,
    program_key: Hash128,
    witness_context_key: Hash128,
    part_keys: Vec<Hash128>,
    part_key_map: BTreeMap<(String, u32), Hash128>,
    probe_plan: Option<ThinLtoProbePlan>,
}

fn compute_all_part_strprov_keys(
    entries: &[(&JsName, &LinkItem)],
    part_ids: &[PartitionId],
    part_items: &[Vec<u32>],
    opts: &Opts,
) -> Vec<Hash128> {
    let part_indices: Vec<usize> = (0..part_ids.len()).collect();
    if part_indices.len() > 4 && crate::par::num_threads() > 1 {
        crate::par::map(&part_indices, |&p_idx| {
            compute_part_strprov_key(entries, &part_ids[p_idx], &part_items[p_idx], opts)
        })
    } else {
        part_indices
            .into_iter()
            .map(|p_idx| {
                compute_part_strprov_key(entries, &part_ids[p_idx], &part_items[p_idx], opts)
            })
            .collect()
    }
}

fn compute_program_b1_key(part_ids: &[PartitionId], part_keys: &[Hash128], opts: &Opts) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.b1_prog.v1\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&thin_lto_opts_hash(opts).to_bytes());
    hasher.write(&(part_ids.len() as u64).to_le_bytes());
    for (pid, key) in part_ids.iter().zip(part_keys) {
        hash_str(&mut hasher, &pid.crate_name);
        hasher.write(&pid.bucket.to_le_bytes());
        hasher.write(&key.to_bytes());
    }
    hasher.finish()
}

fn compute_part_strprov_key(
    entries: &[(&JsName, &LinkItem)],
    pid: &PartitionId,
    part_items: &[u32],
    opts: &Opts,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.strprov.part.v1\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hash_str(&mut hasher, &pid.crate_name);
    hasher.write(&pid.bucket.to_le_bytes());
    hasher.write(&(part_items.len() as u64).to_le_bytes());
    for &idx in part_items {
        let (name, item) = entries[idx as usize];
        let offered = is_offered_item(item, opts);
        hash_str(&mut hasher, name.as_str());
        hash_item_kind(&mut hasher, item.kind);
        hash_str(&mut hasher, &item.crate_name);
        hash_str(&mut hasher, &item.debug_path);
        hash_linkage(&mut hasher, &item.linkage);
        hasher.write(&[u8::from(item.dts.is_some()), u8::from(offered)]);
        hasher.write(&(item.refs.len() as u64).to_le_bytes());
        for r in &item.refs {
            hash_str(&mut hasher, r.as_str());
        }
        match item.jir.summary() {
            Some(summary) => {
                hasher.write(&[1]);
                hash_semantic_key(&mut hasher, &summary.key);
                hash_opt_hash(&mut hasher, summary.semantic_hash());
                hash_opt_abi(&mut hasher, summary.abi());
                hasher.write(&summary.class().0.to_le_bytes());
                hash_opt_type_id(&mut hasher, summary.thin().and_then(|t| t.drop_glue_ty));
            }
            None => hasher.write(&[0]),
        }
        if offered && item.jir.has_body() {
            let interns_hash =
                backing_object(&item.jir).and_then(|o| section_checksum(o, SectionId::Interns));
            hash_opt_hash(&mut hasher, interns_hash);
        } else {
            hash_str(&mut hasher, &item.js);
        }
    }
    hasher.finish()
}

fn compute_thin_program_strprov_key(
    part_ids: &[PartitionId],
    part_keys: &[Hash128],
    core_and_alloc_ids: &BTreeSet<u64>,
    opts: &Opts,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.strprov.prog.v1\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&[u8::from(opts.is_optimized())]);
    let mut roots: Vec<&str> = opts.roots.iter().map(String::as_str).collect();
    roots.sort_unstable();
    hasher.write(&(roots.len() as u64).to_le_bytes());
    for root in roots {
        hash_str(&mut hasher, root);
    }
    hasher.write(&(core_and_alloc_ids.len() as u64).to_le_bytes());
    for &cid in core_and_alloc_ids {
        hasher.write(&cid.to_le_bytes());
    }
    hasher.write(&(part_ids.len() as u64).to_le_bytes());
    for (pid, key) in part_ids.iter().zip(part_keys) {
        hash_str(&mut hasher, &pid.crate_name);
        hasher.write(&pid.bucket.to_le_bytes());
        hasher.write(&key.to_bytes());
    }
    hasher.finish()
}

fn compute_thin_strprov_witness_context_key(
    opts: &Opts,
    core_and_alloc_ids: &BTreeSet<u64>,
    has_type_id: bool,
    hook_install_reachable: bool,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.strprov.witness_ctx.v1\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&[
        u8::from(opts.is_optimized()),
        u8::from(has_type_id),
        u8::from(hook_install_reachable),
    ]);
    let mut roots: Vec<&str> = opts.roots.iter().map(String::as_str).collect();
    roots.sort_unstable();
    hasher.write(&(roots.len() as u64).to_le_bytes());
    for root in roots {
        hash_str(&mut hasher, root);
    }
    hasher.write(&(core_and_alloc_ids.len() as u64).to_le_bytes());
    for &cid in core_and_alloc_ids {
        hasher.write(&cid.to_le_bytes());
    }
    hasher.finish()
}

fn match_thin_strprov_witness(
    cache: &PartitionCache,
    context_key: Hash128,
    part_key_map: &BTreeMap<(String, u32), Hash128>,
) -> bool {
    let Some(set) = cache.read_strprov_witnesses(context_key) else {
        return false;
    };
    set.entries.iter().any(|entry| {
        !entry.is_empty()
            && entry.iter().all(|(crate_name, bucket, expected_key)| {
                part_key_map
                    .get(&(crate_name.clone(), *bucket))
                    .is_some_and(|k| k == expected_key)
            })
    })
}

/// Resolves each witness function to its actual (possibly sub-split) `(crate_name, bucket)` via
/// `reach_index` + `item_part` + `part_ids` rather than recomputing `partition_id_for_with_cgu`.
fn witness_funcs_to_thin_partitions(
    witness_funcs: &BTreeSet<JsName>,
    table: &BTreeMap<JsName, LinkItem>,
    reach_index: &FastStrMap<'_, u32>,
    part_ids: &[PartitionId],
    item_part: &[u32],
    part_key_map: &BTreeMap<(String, u32), Hash128>,
    has_type_id: bool,
) -> Option<Vec<(String, u32, Hash128)>> {
    if witness_funcs.is_empty() {
        return None;
    }
    let mut expanded = witness_funcs.clone();
    if has_type_id {
        let seeds: Vec<JsName> = witness_funcs.iter().cloned().collect();
        expanded.extend(partition::collect_zero_arg_callees(table, &seeds));
    }
    let mut parts: BTreeMap<(String, u32), Hash128> = BTreeMap::new();
    for name in &expanded {
        let &item_idx = reach_index.get(name.as_str())?;
        let pid = part_ids.get(item_part[item_idx as usize] as usize)?;
        let &key = part_key_map.get(&(pid.crate_name.clone(), pid.bucket))?;
        parts.insert((pid.crate_name.clone(), pid.bucket), key);
    }
    if parts.is_empty() || parts.len() > MAX_WITNESS_PARTITIONS {
        return None;
    }
    Some(
        parts
            .into_iter()
            .map(|((crate_name, bucket), key)| (crate_name, bucket, key))
            .collect(),
    )
}

fn write_thin_strprov_state_hint(
    cache: &PartitionCache,
    key: Hash128,
    fat_str: bool,
    string_prov_obs: bool,
) {
    if cache
        .write_strprov_state_hint(key, fat_str, string_prov_obs)
        .is_err()
    {
        // Non-fatal cache write error; next link recomputes cleanly.
    }
}

fn write_thin_strprov_witnesses(
    cache: &PartitionCache,
    context_key: Hash128,
    entries: Vec<Vec<(String, u32, Hash128)>>,
) {
    if entries.is_empty() {
        return;
    }
    if cache
        .record_strprov_witnesses(context_key, entries)
        .is_err()
    {
        // Non-fatal cache write error; next link recomputes cleanly.
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks S2 str_prov 3-state hint and monotonic witnesses before any body decoding"
)]
fn probe_stage1_strprov_s2(
    table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    part_ids: &[PartitionId],
    part_items: &[Vec<u32>],
    item_part: &[u32],
    core_and_alloc_ids: &BTreeSet<u64>,
    scan: &SummaryScan,
    opts: &Opts,
    cache: Option<&PartitionCache>,
    max_full_strprov_items: usize,
) -> Stage1StrProvProbe {
    let part_keys = compute_all_part_strprov_keys(entries, part_ids, part_items, opts);

    let program_key =
        compute_thin_program_strprov_key(part_ids, &part_keys, core_and_alloc_ids, opts);
    let witness_context_key = compute_thin_strprov_witness_context_key(
        opts,
        core_and_alloc_ids,
        scan.any_type_id,
        scan.hook_install_reachable,
    );

    let part_key_map: BTreeMap<(String, u32), Hash128> = part_ids
        .iter()
        .zip(part_keys.iter())
        .map(|(pid, &key)| ((pid.crate_name.clone(), pid.bucket), key))
        .collect();

    let allow_imprecise_witness = entries.len() > max_full_strprov_items || !opts.is_optimized();

    if let Some(cache) = cache {
        if let Some((fat_str, string_prov_obs)) = cache.read_strprov_state_hint(program_key) {
            return Stage1StrProvProbe {
                resolved_str_prov: Some(ThinStrProv::from_flags(fat_str, string_prov_obs)),
                program_key,
                witness_context_key,
                part_keys,
                part_key_map,
                probe_plan: None,
            };
        }
        // Only short-circuit to `FatObserved` via monotonic witnesses on huge (> threshold) or
        // unoptimized builds so small/medium optimized crates still prove exact `FatDecoupled`.
        if allow_imprecise_witness
            && (!scan.any_type_id || scan.all_have_abi)
            && match_thin_strprov_witness(cache, witness_context_key, &part_key_map)
        {
            write_thin_strprov_state_hint(cache, program_key, true, true);
            return Stage1StrProvProbe {
                resolved_str_prov: Some(ThinStrProv::FatObserved),
                program_key,
                witness_context_key,
                part_keys,
                part_key_map,
                probe_plan: None,
            };
        }
    }

    let probe_plan = if allow_imprecise_witness
        && scan.all_have_abi
        && !scan.str_prov_sink_candidates.is_empty()
    {
        plan_thin_lto_strprov_probe(
            table,
            entries,
            reach_index,
            item_part,
            core_and_alloc_ids,
            scan,
            &opts.roots,
        )
    } else {
        None
    };

    Stage1StrProvProbe {
        resolved_str_prov: None,
        program_key,
        witness_context_key,
        part_keys,
        part_key_map,
        probe_plan,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "resolves exact ThinStrProv on Stage 1 cache miss via small witness probe or bounded full analysis"
)]
fn finish_stage1_strprov_on_miss(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    entries_len: usize,
    max_full_strprov_items: usize,
    probe: Stage1StrProvProbe,
    part_ids: &[PartitionId],
    item_part: &[u32],
    core_and_alloc_ids: &BTreeSet<u64>,
    scan: &SummaryScan,
    enum_repr: &EnumReprPlan,
    specialized_items: &mut BTreeSet<JsName>,
    prebuilt_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    opts: &Opts,
    cache: Option<&PartitionCache>,
    runner: &dyn ThinLtoLowerer,
) -> (ThinStrProv, bool) {
    if let Some(resolved) = probe.resolved_str_prov {
        return (resolved, false);
    }

    let fold_unused_panic_hook = opts.is_optimized() && !scan.hook_install_reachable;
    let run_exact_directly = entries_len <= max_full_strprov_items && opts.is_optimized();

    // 1. Fast cold probe (huge > threshold or unoptimized builds): prove `fat_str = true` from a
    //    small subset of sink candidates without decoding or building SSA for the whole program.
    if !run_exact_directly {
        if let Some(plan) = probe.probe_plan {
            partition::decode_name_set(dcx, table, &plan.probe_names, opts);
            let probe_thin_type_id_fns = plan
                .probe_names
                .iter()
                .filter(|name| {
                    table
                        .get(*name)
                        .and_then(valid_thin)
                        .is_some_and(|t| t.flags.contains(ThinFlags::HAS_TYPE_ID))
                })
                .count();
            if let Some(witness_sets) = runner.probe_stage1_fat_str(ThinLtoStrProvProbeInput {
                table,
                probe_names: &plan.probe_names,
                complete_candidates: &plan.complete_candidates,
                s2_core_and_alloc_ids: core_and_alloc_ids,
                need_type_id_fold: scan.any_type_id,
                total_thin_type_id_fns: scan.total_type_id_fns,
                probe_thin_type_id_fns,
                fold_unused_panic_hook,
                opts,
            }) {
                if !witness_sets.is_empty() {
                    if let Some(cache) = cache {
                        let (_, reach_index, _) = build_reachable_index(table, reachable);
                        let entries_vec: Vec<Vec<(String, u32, Hash128)>> = witness_sets
                            .iter()
                            .filter_map(|w| {
                                witness_funcs_to_thin_partitions(
                                    w,
                                    table,
                                    &reach_index,
                                    part_ids,
                                    item_part,
                                    &probe.part_key_map,
                                    scan.any_type_id,
                                )
                            })
                            .collect();
                        write_thin_strprov_witnesses(cache, probe.witness_context_key, entries_vec);
                        write_thin_strprov_state_hint(cache, probe.program_key, true, true);
                    }
                    return (ThinStrProv::FatObserved, false);
                }
            }
        }
    }

    // 2. Small / medium programs: decode offered items, specialize `enum_repr` ONCE so Stage 1b,
    //    Stage 1c, and Stage 2 all share identical `VerifiedFunc<PreAbi>`s, and run exact
    //    `analyze_plan_with_witnesses` so crates like `toml` prove `ThinStrProv::FatDecoupled`.
    if entries_len <= max_full_strprov_items {
        let mut live: BTreeSet<JsName> = reachable.iter().cloned().collect();
        let mut offered_set: BTreeSet<JsName> = BTreeSet::new();
        let mut offered_queue: Vec<JsName> = Vec::new();
        for name in reachable {
            if table.get(name).is_some_and(|it| is_offered_item(it, opts))
                && offered_set.insert(name.clone())
            {
                offered_queue.push(name.clone());
            }
        }
        let mut cursor = 0usize;
        while cursor < offered_queue.len() {
            let wave_end = offered_queue.len();
            let wave: Vec<JsName> = offered_queue[cursor..wave_end].to_vec();
            partition::decode_name_set(dcx, table, &wave, opts);
            let mut dep_queue: VecDeque<JsName> = VecDeque::new();
            for name in &wave {
                let Some(item) = table.get(name) else {
                    continue;
                };
                for dep in crate::link::collect_jir_link_dependencies(&item.jir) {
                    if table.contains_key(&dep) && live.insert(dep.clone()) {
                        dep_queue.push_back(dep);
                    }
                }
            }
            while let Some(dep) = dep_queue.pop_front() {
                if let Some(item) = table.get(&dep) {
                    if is_offered_item(item, opts) && offered_set.insert(dep.clone()) {
                        offered_queue.push(dep.clone());
                    }
                    for next in &item.refs {
                        if table.contains_key(next) && live.insert(next.clone()) {
                            dep_queue.push_back(next.clone());
                        }
                    }
                }
            }
            cursor = wave_end;
        }
        offered_queue.sort();
        offered_queue.dedup();

        // Specialize enum repr BEFORE building funcs so prebuilt funcs are valid for Stage 1c + 2.
        let spec_candidates: Vec<JsName> = live.iter().cloned().collect();
        specialize_enum_subset_once(table, enum_repr, &spec_candidates, specialized_items);

        let analysis = runner.analyze_stage1_fat_str(
            table,
            &live,
            &offered_queue,
            fold_unused_panic_hook,
            opts,
            prebuilt_funcs,
        );
        let state = ThinStrProv::from_flags(analysis.fat_str, analysis.string_provenance_observed);
        if let Some(cache) = cache {
            write_thin_strprov_state_hint(
                cache,
                probe.program_key,
                analysis.fat_str,
                analysis.string_provenance_observed,
            );
            if analysis.fat_str
                && !analysis.witnesses.is_empty()
                && (!scan.any_type_id || scan.all_have_abi)
            {
                let (_, reach_index, _) = build_reachable_index(table, reachable);
                let entries_vec: Vec<Vec<(String, u32, Hash128)>> = analysis
                    .witnesses
                    .iter()
                    .filter_map(|w| {
                        witness_funcs_to_thin_partitions(
                            w,
                            table,
                            &reach_index,
                            part_ids,
                            item_part,
                            &probe.part_key_map,
                            scan.any_type_id,
                        )
                    })
                    .collect();
                write_thin_strprov_witnesses(cache, probe.witness_context_key, entries_vec);
            }
        }
        return (state, true);
    }

    // 3. Huge programs (> max_full_strprov_items) without cached witness/hint or probe match:
    //    fail closed to conservative `ThinStrProv::FatObserved`.
    (ThinStrProv::FatObserved, false)
}

// -------------------------------------------------------------------------------------------
// Stage 1c: Cached & parallel `PartitionHeapFacts` + exact `ByteViewPlan` / `HeapPlan`
// -------------------------------------------------------------------------------------------

struct HeapMissPartition {
    part_idx: usize,
    heap_key: Hash128,
    ecast_key: Hash128,
    need_heap: bool,
    need_ecast: bool,
    cacheable: bool,
    mentions_type_id: bool,
    mentions_panic_hook: bool,
    item_names: Vec<JsName>,
}

struct PartitionHeapProbe {
    hits: Vec<Option<PartitionHeapFacts>>,
    ecast_hits: Vec<Option<PartitionErasedCastFacts>>,
    part_keys: Vec<Hash128>,
    miss_parts: Vec<HeapMissPartition>,
    miss_decode_names: Vec<JsName>,
}

fn compute_ecast_facts_key(heap_key: Hash128) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.ecast_facts.v1\0");
    hasher.write(&PARTITION_ERASED_CAST_FACTS_SCHEMA.to_le_bytes());
    hasher.write(&heap_key.to_bytes());
    hasher.finish()
}

fn heap_facts_opts_digest(opts: &Opts, std_crate_ids: &BTreeSet<u64>) -> Hash128 {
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

#[expect(
    clippy::too_many_arguments,
    reason = "computes content-only S2 PartitionHeapFacts key without decoding sibling bodies"
)]
fn compute_heap_facts_key(
    table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    item_part: &[u32],
    part_idx: u32,
    pid: &PartitionId,
    part_items: &[u32],
    opts: &Opts,
    heap_opts_digest: Hash128,
    scan: &SummaryScan,
    all_custom_panic_hook_names: &BTreeSet<JsName>,
    part_repr_facts: Option<&PartitionReprFacts>,
    enum_repr: &EnumReprPlan,
    pod_flat: &PodFlatPlan,
) -> (Hash128, bool, bool, bool, bool) {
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
                hash_opt_type_id(&mut hasher, summary.thin().and_then(|t| t.drop_glue_ty));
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
        hasher.write(&[1, u8::from(scan.any_type_id)]);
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
        hasher.write(&[1, u8::from(scan.hook_install_reachable)]);
    } else {
        hasher.write(&[0]);
    }

    let cacheable = has_any_body && all_bodies_pinned;
    (
        hasher.finish(),
        has_any_body,
        cacheable,
        mentions_type_id,
        mentions_panic_hook,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "probes cached PartitionHeapFacts in parallel purely from S2 summaries and PartitionReprFacts"
)]
fn probe_partition_heap_facts_s2(
    table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    part_ids: &[PartitionId],
    part_items: &[Vec<u32>],
    item_part: &[u32],
    std_crate_ids: &BTreeSet<u64>,
    scan: &SummaryScan,
    all_custom_panic_hook_names: &BTreeSet<JsName>,
    part_repr_facts: Option<&[PartitionReprFacts]>,
    enum_repr: &EnumReprPlan,
    pod_flat: &PodFlatPlan,
    opts: &Opts,
    cache: Option<&PartitionCache>,
) -> PartitionHeapProbe {
    let heap_opts_digest = heap_facts_opts_digest(opts, std_crate_ids);
    let part_indices: Vec<usize> = (0..part_ids.len()).collect();
    let probe_one = |p_idx: usize| {
        let (heap_key, has_any_body, cacheable, mentions_type_id, mentions_panic_hook) =
            compute_heap_facts_key(
                table,
                entries,
                reach_index,
                item_part,
                p_idx as u32,
                &part_ids[p_idx],
                &part_items[p_idx],
                opts,
                heap_opts_digest,
                scan,
                all_custom_panic_hook_names,
                part_repr_facts.map(|all| &all[p_idx]),
                enum_repr,
                pod_flat,
            );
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
    let mut part_keys: Vec<Hash128> = Vec::with_capacity(part_ids.len());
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
            miss_parts.push(HeapMissPartition {
                part_idx: p_idx,
                heap_key,
                ecast_key,
                need_heap,
                need_ecast,
                cacheable,
                mentions_type_id,
                mentions_panic_hook,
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

#[expect(
    clippy::too_many_arguments,
    reason = "decodes/specializes/builds only Stage 1c miss partitions once, scans heap and erased-cast facts in parallel, and persists clean entries"
)]
fn finish_heap_facts_with_misses(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    mut probe: PartitionHeapProbe,
    std_crate_ids: &BTreeSet<u64>,
    scan: &SummaryScan,
    all_custom_panic_hook_names: &BTreeSet<JsName>,
    enum_repr: &EnumReprPlan,
    pod_flat: &PodFlatPlan,
    specialized_items: &mut BTreeSet<JsName>,
    prebuilt_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    opts: &Opts,
    cache: Option<&PartitionCache>,
) -> Option<(Vec<PartitionHeapFacts>, Vec<PartitionErasedCastFacts>)> {
    let any_miss_tid = scan.any_type_id && probe.miss_parts.iter().any(|m| m.mentions_type_id);
    let any_miss_panic_hook = !scan.hook_install_reachable
        && !all_custom_panic_hook_names.is_empty()
        && probe.miss_parts.iter().any(|m| m.mentions_panic_hook);

    let tid_helpers: Vec<JsName> = crate::profile::time("thin_lto.stage1_heap.decode", || {
        let mut tid_helpers: Vec<JsName> = Vec::new();
        if any_miss_tid {
            let tid_seeds: Vec<JsName> = probe
                .miss_parts
                .iter()
                .filter(|m| m.mentions_type_id)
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
                .filter(|m| m.mentions_type_id)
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
            let heap_facts = miss.need_heap.then(|| {
                heap_partition_facts::scan_partition_heap_facts(
                    table,
                    prebuilt_funcs,
                    &miss.item_names,
                    std_crate_ids,
                    Some(pod_flat),
                )
            });
            let ecast_facts = miss.need_ecast.then(|| {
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

    let mut to_persist_heap: Vec<(Hash128, usize)> = Vec::new();
    let mut to_persist_ecast: Vec<(Hash128, usize)> = Vec::new();
    for (m_idx, heap_opt, ecast_opt) in scanned {
        let miss = &probe.miss_parts[m_idx];
        if let Some(facts) = heap_opt {
            if miss.cacheable && cache.is_some() {
                to_persist_heap.push((miss.heap_key, miss.part_idx));
            }
            probe.hits[miss.part_idx] = Some(facts);
        }
        if let Some(facts) = ecast_opt {
            if miss.cacheable && cache.is_some() {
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

fn persist_stage1c_facts(
    cache: &PartitionCache,
    all_heap_facts: &[PartitionHeapFacts],
    all_ecast_facts: &[PartitionErasedCastFacts],
    to_persist_heap: &[(Hash128, usize)],
    to_persist_ecast: &[(Hash128, usize)],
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

fn build_stage1_item_id_map(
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

#[expect(
    clippy::too_many_arguments,
    reason = "solves Stage 1c ErasedCastFacts while lazily decoding only referenced Stage 3 callees on warm hits"
)]
fn solve_stage1_erased_cast_facts_with_table(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    all_ecast_facts: &[PartitionErasedCastFacts],
    item_id_to_name: &BTreeMap<ItemId, Option<JsName>>,
    scan: &SummaryScan,
    enum_repr: &EnumReprPlan,
    specialized_items: &mut BTreeSet<JsName>,
    prebuilt_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    opts: &Opts,
) -> Option<ecast_partition_facts::ErasedCastSolveResult> {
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
                if scan.any_type_id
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

fn compute_heap_iso_key(
    str_prov: ThinStrProv,
    allocator_provider: AllocatorProvider,
    roots: &[String],
    heap_keys: &[Hash128],
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.heap_iso.v1\0");
    hasher.write(&exe_fingerprint().to_bytes());
    let str_tag = match str_prov {
        ThinStrProv::Primitive => 0u8,
        ThinStrProv::FatDecoupled => 1u8,
        ThinStrProv::FatObserved => 2u8,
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
    hasher.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "runs exact Tier-A isolation on demand for bounded programs while reusing prebuilt Stage 1 funcs"
)]
fn run_stage1_tier_a_isolation(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    reachable_jir: &BTreeSet<JsName>,
    byte_views: ByteViewPlan,
    str_prov: ThinStrProv,
    scan: &SummaryScan,
    all_custom_panic_hook_names: &BTreeSet<JsName>,
    enum_repr: &EnumReprPlan,
    pod_flat: &PodFlatPlan,
    specialized_items: &mut BTreeSet<JsName>,
    prebuilt_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    opts: &Opts,
) -> Option<(bool, bool)> {
    let mut needed: BTreeSet<JsName> = reachable_jir.clone();
    for name in reachable {
        if table.get(name).is_some_and(|it| is_offered_item(it, opts)) {
            needed.insert(name.clone());
        }
    }
    if scan.any_type_id {
        let seeds: Vec<JsName> = needed.iter().cloned().collect();
        needed.extend(partition::collect_zero_arg_callees(table, &seeds));
    }
    if !scan.hook_install_reachable {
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

    if scan.any_type_id {
        crate::opt::type_id_fold::fold_const_type_id_branches(table, &needed, prebuilt_funcs);
    }

    let mut saved_hook_refs: Vec<(JsName, BTreeSet<JsName>)> = Vec::new();
    if !scan.hook_install_reachable && !all_custom_panic_hook_names.is_empty() {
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
        table,
        prebuilt_funcs,
        &empty_native_bodies,
        opts,
        byte_views,
        str_prov.is_fat(),
        str_prov.string_observed(),
        Some(pod_flat),
    );

    for (hook, prev) in saved_hook_refs {
        if let Some(item) = table.get_mut(&hook) {
            item.refs = prev;
        }
    }

    Some(result)
}

#[expect(
    clippy::too_many_lines,
    reason = "compact S2 BFS and diverse sink/caller probe target planner for cold fat_str proving"
)]
fn plan_thin_lto_strprov_probe(
    table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    item_part: &[u32],
    core_and_alloc_ids: &BTreeSet<u64>,
    scan: &SummaryScan,
    extra_roots: &[String],
) -> Option<ThinLtoProbePlan> {
    const MAX_PROBE_CANDIDATES: usize = 64;
    const MAX_PROBE_CALLEE_CLOSURE: usize = 48;
    const MAX_CALLER_OWN_CLOSURE: usize = 24;
    const MAX_CALLER_TINY_CLOSURE: usize = 12;
    const MAX_CALLERS_PER_SINK: usize = 6;
    const MAX_TINY_CALLEES_PER_CALLER: usize = 12;
    const MAX_PROBE_SINK_BUDGET: usize = 1024;
    const MAX_PROBE_TOTAL_NAMES: usize = 1800;
    const MAX_PROBE_TYPE_ID_ANCHORS: usize = 16;
    const HARD_PROBE_CAP: usize = 3072;
    const UNREACHED: u32 = u32::MAX;
    const ROOT_PARENT: u32 = u32::MAX;
    const NO_SLOT: u32 = u32::MAX;

    let n = entries.len();
    if n == 0 || scan.str_prov_sink_candidates.is_empty() {
        return None;
    }

    let mut is_fn_body = Vec::with_capacity(n);
    let mut is_diverging = Vec::with_capacity(n);
    let mut is_non_std_fn = Vec::with_capacity(n);
    let mut op_count = Vec::with_capacity(n);
    for &(_, item) in entries {
        let fn_body = item.kind == ItemKind::Fn && item.jir.has_body();
        let thin = valid_thin(item);
        is_fn_body.push(fn_body);
        is_diverging
            .push(fn_body && thin.is_some_and(|t| t.flags.contains(ThinFlags::IS_DIVERGING)));
        is_non_std_fn.push(fn_body && !partition::is_core_or_alloc_item(item, core_and_alloc_ids));
        op_count.push(thin.map_or(u16::MAX, |t| t.op_count));
    }

    let mut sink_slot_of = vec![NO_SLOT; n];
    let mut sink_indices: Vec<u32> = Vec::new();
    for &idx in &scan.str_prov_sink_candidates {
        let u = idx as usize;
        if is_fn_body[u] && sink_slot_of[u] == NO_SLOT {
            sink_slot_of[u] = sink_indices.len() as u32;
            sink_indices.push(idx);
        }
    }
    if sink_indices.is_empty() {
        return None;
    }

    let extra_root_set: BTreeSet<&str> = extra_roots.iter().map(String::as_str).collect();
    let mut dist = vec![UNREACHED; n];
    let mut parent = vec![ROOT_PARENT; n];
    let mut queue: VecDeque<u32> = VecDeque::new();
    for (idx, &(name, item)) in entries.iter().enumerate() {
        if item.linkage.is_root() || extra_root_set.contains(name.as_str()) {
            dist[idx] = 0;
            queue.push_back(idx as u32);
        }
    }
    if queue.is_empty() {
        return None;
    }

    let mut callers_by_sink: Vec<Vec<u32>> = vec![Vec::new(); sink_indices.len()];
    while let Some(cur) = queue.pop_front() {
        let cur_u = cur as usize;
        let cur_dist = dist[cur_u];
        let cur_non_std = is_non_std_fn[cur_u];
        let (_, item) = entries[cur_u];
        for dep in &item.refs {
            let Some(&dep_idx) = reach_index.get(dep.as_str()) else {
                continue;
            };
            let dep_u = dep_idx as usize;
            if cur_non_std {
                let slot = sink_slot_of[dep_u];
                if slot != NO_SLOT && cur != dep_idx {
                    callers_by_sink[slot as usize].push(cur);
                }
            }
            if dist[dep_u] == UNREACHED {
                dist[dep_u] = cur_dist.saturating_add(1);
                parent[dep_u] = cur;
                queue.push_back(dep_idx);
            }
        }
    }

    let mut stamp = vec![0u32; n];
    let mut stamp_gen = 0u32;
    let mut bfs_q: VecDeque<u32> = VecDeque::new();
    let mut expand_closure = |seed: u32, limit: usize| -> Option<Vec<u32>> {
        stamp_gen = stamp_gen.wrapping_add(1);
        if stamp_gen == 0 {
            stamp.fill(0);
            stamp_gen = 1;
        }
        let g = stamp_gen;
        bfs_q.clear();
        let mut visited = Vec::with_capacity(limit.min(16));
        stamp[seed as usize] = g;
        visited.push(seed);
        if visited.len() > limit {
            return None;
        }
        bfs_q.push_back(seed);
        while let Some(cur) = bfs_q.pop_front() {
            let (_, item) = entries[cur as usize];
            for dep in &item.refs {
                if let Some(&dep_idx) = reach_index.get(dep.as_str()) {
                    let dep_u = dep_idx as usize;
                    if !is_fn_body[dep_u] || is_diverging[dep_u] {
                        continue;
                    }
                    if stamp[dep_u] != g {
                        stamp[dep_u] = g;
                        visited.push(dep_idx);
                        if visited.len() > limit {
                            return None;
                        }
                        bfs_q.push_back(dep_idx);
                    }
                } else if table
                    .get(dep)
                    .is_some_and(|it| it.kind == ItemKind::Fn && it.jir.has_body())
                {
                    return None;
                }
            }
        }
        Some(visited)
    };

    type ProbeSinkKey = (bool, usize, u16, u32, u32);
    type ProbeSinkEntry = (bool, usize, u16, u32, u32, usize);

    // Round-robin diverse sink selection across partitions ordered by smallest closure & ops.
    let mut by_part: BTreeMap<u32, Vec<ProbeSinkEntry>> = BTreeMap::new();
    for (slot, &sink_idx) in sink_indices.iter().enumerate() {
        let u = sink_idx as usize;
        if dist[u] == UNREACHED {
            continue;
        }
        let closure_len = expand_closure(sink_idx, MAX_PROBE_CALLEE_CLOSURE).map(|c| c.len());
        by_part.entry(item_part[u]).or_default().push((
            closure_len.is_none(),
            closure_len.unwrap_or(usize::MAX),
            op_count[u],
            dist[u],
            sink_idx,
            slot,
        ));
    }
    let mut part_queues: Vec<(ProbeSinkKey, VecDeque<ProbeSinkEntry>)> =
        Vec::with_capacity(by_part.len());
    for mut list in by_part.into_values() {
        list.sort_unstable();
        let best = (list[0].0, list[0].1, list[0].2, list[0].3, list[0].4);
        part_queues.push((best, VecDeque::from(list)));
    }
    part_queues.sort_unstable_by_key(|(best, _)| *best);

    let mut selected_sinks = Vec::with_capacity(MAX_PROBE_CANDIDATES);
    loop {
        let mut any = false;
        for (_, pq) in &mut part_queues {
            if let Some(sink) = pq.pop_front() {
                selected_sinks.push(sink);
                any = true;
                if selected_sinks.len() >= MAX_PROBE_CANDIDATES {
                    break;
                }
            }
        }
        if !any || selected_sinks.len() >= MAX_PROBE_CANDIDATES {
            break;
        }
    }
    if selected_sinks.is_empty() {
        return None;
    }

    struct ProbeCommitState {
        probe_in: Vec<bool>,
        probe_list: Vec<u32>,
        complete_in: Vec<bool>,
        complete_list: Vec<u32>,
    }

    impl ProbeCommitState {
        fn try_commit(&mut self, probe_add: &[u32], complete_add: &[u32], budget: usize) -> bool {
            let mut marginal = 0usize;
            let mut seen_local: BTreeSet<u32> = BTreeSet::new();
            for &idx in probe_add.iter().chain(complete_add.iter()) {
                if !self.probe_in[idx as usize] && seen_local.insert(idx) {
                    marginal += 1;
                }
            }
            if self.probe_list.len() + marginal > budget {
                return false;
            }
            for &idx in probe_add {
                let u = idx as usize;
                if !self.probe_in[u] {
                    self.probe_in[u] = true;
                    self.probe_list.push(idx);
                }
            }
            for &idx in complete_add {
                let u = idx as usize;
                if !self.probe_in[u] {
                    self.probe_in[u] = true;
                    self.probe_list.push(idx);
                }
                if !self.complete_in[u] {
                    self.complete_in[u] = true;
                    self.complete_list.push(idx);
                }
            }
            true
        }
    }

    let mut commit = ProbeCommitState {
        probe_in: vec![false; n],
        probe_list: Vec::new(),
        complete_in: vec![false; n],
        complete_list: Vec::new(),
    };

    let root_chain = |start: u32| -> Vec<u32> {
        let mut chain = Vec::new();
        let mut cur = start;
        while cur != ROOT_PARENT {
            let u = cur as usize;
            if is_fn_body[u] {
                chain.push(cur);
            }
            cur = parent[u];
        }
        chain
    };

    let any_small = selected_sinks.iter().any(|s| !s.0);
    let sink_budget = if any_small {
        MAX_PROBE_SINK_BUDGET
    } else {
        MAX_PROBE_TOTAL_NAMES
    };

    let mut committed_small_sinks: Vec<(u32, Vec<u32>)> = Vec::new();
    for (no_small, _, _, _, sink_idx, slot) in selected_sinks {
        let chain = root_chain(sink_idx);
        if !no_small {
            let Some(closure) = expand_closure(sink_idx, MAX_PROBE_CALLEE_CLOSURE) else {
                continue;
            };
            if commit.try_commit(&chain, &closure, sink_budget) {
                let mut callers = callers_by_sink[slot].clone();
                callers.sort_unstable_by_key(|&c| (op_count[c as usize], dist[c as usize], c));
                callers.dedup();
                callers.truncate(MAX_CALLERS_PER_SINK);
                if !callers.is_empty() {
                    committed_small_sinks.push((sink_idx, callers));
                }
            }
        } else {
            let _committed = commit.try_commit(&chain, &[], sink_budget);
        }
    }

    for round in 0..MAX_CALLERS_PER_SINK {
        for (_, callers) in &committed_small_sinks {
            let Some(&caller_idx) = callers.get(round) else {
                continue;
            };
            let chain = root_chain(caller_idx);
            let committed_own = expand_closure(caller_idx, MAX_CALLER_OWN_CLOSURE)
                .is_some_and(|c| commit.try_commit(&chain, &c, MAX_PROBE_TOTAL_NAMES));
            if !committed_own && commit.try_commit(&chain, &[], MAX_PROBE_TOTAL_NAMES) {
                let (_, item) = entries[caller_idx as usize];
                let mut tiny: Vec<(usize, u16, u32, Vec<u32>)> = Vec::new();
                for dep in &item.refs {
                    let Some(&dep_idx) = reach_index.get(dep.as_str()) else {
                        continue;
                    };
                    let dep_u = dep_idx as usize;
                    if !is_fn_body[dep_u] || commit.complete_in[dep_u] {
                        continue;
                    }
                    if let Some(c) = expand_closure(dep_idx, MAX_CALLER_TINY_CLOSURE) {
                        tiny.push((c.len(), op_count[dep_u], dep_idx, c));
                    }
                }
                tiny.sort_unstable_by_key(|&(len, ops, idx, _)| (len, ops, idx));
                let mut added = 0usize;
                for (_, _, _, c) in tiny {
                    if added >= MAX_TINY_CALLEES_PER_CALLER {
                        break;
                    }
                    if commit.try_commit(&[], &c, MAX_PROBE_TOTAL_NAMES) {
                        added += 1;
                    }
                }
            }
        }
    }

    if scan.any_type_id {
        let mut tid_fns: Vec<(u16, u32, u32)> = entries
            .iter()
            .enumerate()
            .filter_map(|(idx, &(_, item))| {
                (is_fn_body[idx]
                    && dist[idx] != UNREACHED
                    && valid_thin(item).is_some_and(|t| t.flags.contains(ThinFlags::HAS_TYPE_ID)))
                .then_some((op_count[idx], dist[idx], idx as u32))
            })
            .collect();
        tid_fns.sort_unstable();
        for (_, _, idx) in tid_fns.into_iter().take(MAX_PROBE_TYPE_ID_ANCHORS) {
            for r_idx in root_chain(idx) {
                let u = r_idx as usize;
                if !commit.probe_in[u] {
                    commit.probe_in[u] = true;
                    commit.probe_list.push(r_idx);
                }
            }
        }
    }

    let mut probe_names: Vec<JsName> = commit
        .probe_list
        .into_iter()
        .map(|idx| entries[idx as usize].0.clone())
        .collect();
    if !scan.hook_install_reachable {
        for &(name, item) in entries {
            if item.crate_name == "std"
                && (item.debug_path == "panicking::has_custom_hook"
                    || item
                        .debug_path
                        .strip_prefix("std::")
                        .is_some_and(|rest| rest == "panicking::has_custom_hook"))
            {
                probe_names.push(name.clone());
            }
        }
    }
    if scan.any_type_id {
        let zero_arg = partition::collect_zero_arg_callees(table, &probe_names);
        probe_names.extend(zero_arg);
    }
    probe_names.sort();
    probe_names.dedup();
    if probe_names.is_empty() || probe_names.len() > HARD_PROBE_CAP {
        return None;
    }

    let complete_candidates: BTreeSet<JsName> = commit
        .complete_list
        .into_iter()
        .map(|idx| entries[idx as usize].0.clone())
        .collect();
    Some(ThinLtoProbePlan {
        probe_names,
        complete_candidates,
    })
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
            .insert(mires_object::jir::types::TypeDescriptor {
                id: unit_ty,
                name: None,
                kind: mires_object::jir::types::TypeKind::Tuple(Vec::new()),
                layout: mires_object::jir::types::LayoutFacts::zst(),
                js: mires_object::jir::types::JsFacts {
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
            let mut locals = mires_object::index_vec::IndexVec::new();
            locals.push(Local {
                ty: unit_ty,
                role: LocalRole::Return,
            });
            let mut blocks = mires_object::index_vec::IndexVec::new();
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
        let js_main = mires_object::item::JsItem::new_jir(
            main_name.clone(),
            ItemKind::Fn,
            BTreeSet::from([helper_name.clone()]),
            Vec::new(),
            Linkage::exported(main_name),
            "app::main".to_owned(),
            mires_object::item::JsItemPayload::encoded(mires_object::item::JirItem {
                body: make_fn_body(1),
                origins: OriginTable::empty(main_path),
            }),
        );
        let js_helper = mires_object::item::JsItem::new_jir(
            helper_name,
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "app::helper".to_owned(),
            mires_object::item::JsItemPayload::encoded(mires_object::item::JirItem {
                body: make_fn_body(2),
                origins: OriginTable::empty(helper_path),
            }),
        );
        let identity = mires_object::item::ObjectIdentity::default();
        let bytes = mires_object::item::write_object(
            &[js_main, js_helper],
            "app",
            &identity,
            interns,
            &BTreeMap::new(),
        );
        let read = read_object(&bytes)
            .expect("valid object")
            .expect("contains mires object");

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

        // 1. Always-inline <= 512 (compact) / <= 2048 (speed).
        add_edge(&mut caller_thin, &mut caller_refs, "always_ok", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "always_big", false, 0);
        // 1b. Inline-hint (`#[inline]`) <= 256 (compact) / <= 768 (speed).
        add_edge(&mut caller_thin, &mut caller_refs, "hint_ok", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "hint_big", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "hint_huge", false, 0);
        // 2. Pure leaf <= 256 (compact) / <= 512 (speed).
        add_edge(&mut caller_thin, &mut caller_refs, "leaf_ok", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "leaf_big", false, 0);
        // 3. In-loop <= 384 (compact) / <= 2048 (speed).
        add_edge(&mut caller_thin, &mut caller_refs, "loop_ok", true, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "loop_big", true, 0);
        // 4. Const-arg <= 256 (compact) / <= 768 (speed).
        add_edge(&mut caller_thin, &mut caller_refs, "const_ok", false, 0b10);
        add_edge(&mut caller_thin, &mut caller_refs, "const_big", false, 0b01);
        // 5. Sole-caller <= 2048 (compact) / <= 4096 (speed).
        add_edge(&mut caller_thin, &mut caller_refs, "sole_ok", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "sole_big", false, 0);
        // 6. Small general helper <= 160 (compact) / <= 256 (speed).
        add_edge(&mut caller_thin, &mut caller_refs, "small_ok", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "medium_skip", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "medium_big", false, 0);
        // 7. Skips: Never, Host, Cleanup (>128 compact), Diverging, Self-recursive, Same-partition.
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
            "hint_ok",
            "hint_big",
            "hint_huge",
            "leaf_ok",
            "leaf_big",
            "loop_ok",
            "loop_big",
            "const_ok",
            "const_big",
            "small_ok",
            "medium_skip",
            "medium_big",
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

        let mut t = base_thin(512);
        t.inline_hint = InlineHint::Always;
        insert_b("always_ok", t, &[]);

        let mut t = base_thin(513);
        t.inline_hint = InlineHint::Always;
        insert_b("always_big", t, &[]);

        let mut t = base_thin(256);
        t.inline_hint = InlineHint::Hint;
        insert_b("hint_ok", t, &[]);

        let mut t = base_thin(500);
        t.inline_hint = InlineHint::Hint;
        insert_b("hint_big", t, &[]);

        let mut t = base_thin(769);
        t.inline_hint = InlineHint::Hint;
        insert_b("hint_huge", t, &[]);

        let mut t = base_thin(256);
        t.flags = ThinFlags::IS_PURE_LEAF;
        insert_b("leaf_ok", t, &[]);

        let mut t = base_thin(257);
        t.flags = ThinFlags::IS_PURE_LEAF;
        insert_b("leaf_big", t, &[]);

        insert_b("loop_ok", base_thin(384), &[]);
        insert_b("loop_big", base_thin(385), &[]);
        insert_b("const_ok", base_thin(256), &[]);
        insert_b("const_big", base_thin(257), &[]);
        insert_b("sole_ok", base_thin(2_048), &[]);
        insert_b("sole_big", base_thin(2_049), &[]);
        insert_b("small_ok", base_thin(160), &[]);
        insert_b("medium_skip", base_thin(250), &[]);
        insert_b("medium_big", base_thin(257), &[]);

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
            "hint_ok",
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

        // ReleaseSpeed lifts import budgets so the `*_big`, `medium_skip`, and in-loop/sole-caller
        // `cleanup_big` callees qualify, while never/host/cold-cleanup/diverging/self-recursive/
        // same-partition callees stay excluded.
        let speed_opts = Opts::for_profile(Profile::ReleaseSpeed);
        let size_opts = Opts::for_profile(Profile::ReleaseSize);
        assert_ne!(
            thin_lto_opts_hash(&speed_opts),
            thin_lto_opts_hash(&size_opts),
            "thin_lto_opts_hash must distinguish ReleaseSpeed vs ReleaseSize"
        );
        let speed_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &speed_opts,
            None,
            StrProvenanceMode::Auto,
        );
        let expected_speed_imports: BTreeSet<JsName> = [
            "always_ok",
            "always_big",
            "hint_ok",
            "hint_big",
            "leaf_ok",
            "leaf_big",
            "loop_ok",
            "loop_big",
            "const_ok",
            "const_big",
            "sole_ok",
            "sole_big",
            "small_ok",
            "medium_skip",
            "cleanup_big",
        ]
        .into_iter()
        .map(|s| JsName::new(s.to_owned()))
        .collect();
        assert_eq!(
            speed_plan.slices[&pid_a].inline_imports,
            expected_speed_imports
        );
    }

    #[test]
    fn cross_partition_cleanup_import_policy_by_profile() {
        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut caller_thin = base_thin(200);
        let mut caller_refs: Vec<&str> = Vec::new();
        let mut add_edge = |callee: &'static str, in_loop: bool| {
            caller_refs.push(callee);
            caller_thin.call_edges.push(ThinCallEdge {
                callee: JsName::new(callee.to_owned()),
                in_loop,
                const_arg_mask: 0,
                call_count: 1,
            });
        };

        add_edge("cleanup_tiny", false);
        add_edge("cleanup_cold_200", false);
        add_edge("cleanup_cold_300", false);
        add_edge("cleanup_loop_500", true);
        add_edge("cleanup_always_500", false);
        add_edge("cleanup_sole_1500", false);
        add_edge("cleanup_sole_2500", false);

        let mut caller_a = fn_item(
            "caller_a",
            "crate_a",
            "crate_a::entry::run",
            &caller_refs,
            b"caller_a",
            Some(caller_thin),
        );
        caller_a.linkage = Linkage::exported(caller_a.name.clone());
        let pid_a = partition_id_for(&caller_a);
        table.insert(caller_a.name.clone(), caller_a);

        // Second caller in crate_c so non-sole cleanup callees have 2 referrers.
        let shared = [
            "cleanup_tiny",
            "cleanup_cold_200",
            "cleanup_cold_300",
            "cleanup_loop_500",
            "cleanup_always_500",
        ];
        let mut other_thin = base_thin(200);
        for &name in &shared {
            other_thin.call_edges.push(ThinCallEdge {
                callee: JsName::new(name.to_owned()),
                in_loop: false,
                const_arg_mask: 0,
                call_count: 1,
            });
        }
        let mut caller_c = fn_item(
            "caller_c",
            "crate_c",
            "crate_c::other::run",
            &shared,
            b"caller_c",
            Some(other_thin),
        );
        caller_c.linkage = Linkage::exported(caller_c.name.clone());
        table.insert(caller_c.name.clone(), caller_c);

        let mut insert_cleanup = |name: &str, est_bytes: u32, hint: InlineHint| {
            let mut thin = base_thin(est_bytes);
            thin.flags = ThinFlags::HAS_CLEANUP;
            thin.inline_hint = hint;
            let item = fn_item(
                name,
                "crate_b",
                &format!("crate_b::lib::{name}"),
                &[],
                name.as_bytes(),
                Some(thin),
            );
            table.insert(item.name.clone(), item);
        };
        insert_cleanup("cleanup_tiny", 100, InlineHint::None);
        insert_cleanup("cleanup_cold_200", 200, InlineHint::None);
        insert_cleanup("cleanup_cold_300", 300, InlineHint::None);
        insert_cleanup("cleanup_loop_500", 500, InlineHint::None);
        insert_cleanup("cleanup_always_500", 500, InlineHint::Always);
        insert_cleanup("cleanup_sole_1500", 1_500, InlineHint::None);
        insert_cleanup("cleanup_sole_2500", 2_500, InlineHint::None);

        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let imports_for = |profile: Profile| {
            let opts = Opts::for_profile(profile);
            solve_stage1_with_str_prov_mode(
                &table,
                &reachable,
                &opts,
                None,
                StrProvenanceMode::Auto,
            )
            .slices[&pid_a]
                .inline_imports
                .clone()
        };
        let to_set = |names: &[&str]| -> BTreeSet<JsName> {
            names.iter().map(|s| JsName::new((*s).to_owned())).collect()
        };

        // ReleaseSize and ReleaseFast strictly enforce IMPORT_CLEANUP_SMALL_MAX_BYTES = 128.
        assert_eq!(imports_for(Profile::ReleaseSize), to_set(&["cleanup_tiny"]));
        assert_eq!(imports_for(Profile::ReleaseFast), to_set(&["cleanup_tiny"]));

        // ReleaseSpeed admits in_loop / inline(always) / sole-caller (<= 2048 B) and small
        // general (<= 256 B) cleanup callees while rejecting >256 B cold shared and >2048 B sole.
        assert_eq!(
            imports_for(Profile::ReleaseSpeed),
            to_set(&[
                "cleanup_tiny",
                "cleanup_cold_200",
                "cleanup_loop_500",
                "cleanup_always_500",
                "cleanup_sole_1500",
            ])
        );
    }

    #[test]
    fn cross_partition_inline_imports_respects_cap_and_priority() {
        let size_opts = Opts::for_profile(Profile::ReleaseSize);
        let fast_opts = Opts::for_profile(Profile::ReleaseFast);
        let speed_opts = Opts::for_profile(Profile::ReleaseSpeed);
        let mut cap_table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut cap_caller_thin = base_thin(200);
        let mut cap_refs = BTreeSet::new();
        for i in 0..1_200u32 {
            let callee_name = JsName::new(format!("h_{i:04}"));
            cap_refs.insert(callee_name.clone());
            let in_loop = i == 1_199;
            cap_caller_thin.call_edges.push(ThinCallEdge {
                callee: callee_name.clone(),
                in_loop,
                const_arg_mask: 0,
                call_count: 1,
            });
            let mut c_thin = base_thin(100 + (i % 50));
            if i == 1_198 {
                c_thin.inline_hint = InlineHint::Always;
            }
            let item = fn_item(
                callee_name.as_str(),
                "crate_b",
                &format!("crate_b::m::h_{i:04}"),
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
        for (opts, expected_cap, label) in [
            (
                &size_opts,
                ImportThresholds::SIZE.max_imports_per_partition,
                "size",
            ),
            (
                &fast_opts,
                ImportThresholds::COMPACT.max_imports_per_partition,
                "fast",
            ),
            (
                &speed_opts,
                ImportThresholds::SPEED.max_imports_per_partition,
                "speed",
            ),
        ] {
            let plan = solve_stage1_with_str_prov_mode(
                &cap_table,
                &cap_reach,
                opts,
                None,
                StrProvenanceMode::Auto,
            );
            let imports = &plan.slices[&cap_pid].inline_imports;
            assert_eq!(imports.len(), expected_cap, "{label} profile cap mismatch");
            assert!(
                imports.contains(&JsName::new("h_1199".to_owned())),
                "in_loop callee must outrank non-loop callees under {label} cap"
            );
            assert!(
                imports.contains(&JsName::new("h_1198".to_owned())),
                "inline(always) callee must outrank plain callees under {label} cap"
            );
        }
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
        opts_explicit.thin_lto = ThinLtoMode::On;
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
        opts.optimizer = OptimizerConfig::on();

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
        assert!(plan.cha_targets.is_empty());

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
        assert!(plan_bad_fmt.cha_targets.is_empty());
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
        // Under ReleaseFast, only `trait_unique` survives CHA; multi-impl, supertrait upcast, and disqualified are excluded.
        assert_eq!(plan.cha_targets.len(), 1);
        assert_eq!(
            plan.cha_targets.get(&trait_unique),
            Some(&ChaTargets::Small {
                vtables: vec![JsName::new("vt_unique".to_owned())],
                complete: true,
            })
        );
        // Virtual partition gets `relevant_cha`, plain partition gets empty `relevant_cha`.
        assert_eq!(plan.slices[&pid_v].relevant_cha, plan.cha_targets);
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

    fn test_type_unit(id: TypeId) -> mires_object::jir::types::TypeDescriptor {
        mires_object::jir::types::TypeDescriptor {
            id,
            name: None,
            kind: mires_object::jir::types::TypeKind::Tuple(Vec::new()),
            layout: mires_object::jir::types::LayoutFacts::zst(),
            js: mires_object::jir::types::JsFacts {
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

    fn test_type_int32(id: TypeId, signed: bool) -> mires_object::jir::types::TypeDescriptor {
        use mires_object::jir::types::{IntFacts, IntWidth, JsFacts, LayoutFacts, TypeKind};
        let align = std::num::NonZeroU64::new(4).expect("non-zero");
        mires_object::jir::types::TypeDescriptor {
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
        items: &[mires_object::item::JsItem],
        interns: Interns,
    ) -> Vec<LinkItem> {
        let identity = mires_object::item::ObjectIdentity::default();
        let bytes = mires_object::item::write_object(
            items,
            crate_name,
            &identity,
            interns,
            &BTreeMap::new(),
        );
        read_object(&bytes)
            .expect("valid object")
            .expect("contains mires object")
            .items
    }

    fn encode_direct_caller_item(caller_id: ItemId, helper_id: ItemId, u32_ty: TypeId) -> LinkItem {
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{JirItem, JsItem, JsItemPayload};
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::{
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
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{JirItem, JsItem, JsItemPayload};
        use mires_object::jir::semantic::{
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
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{JirItem, JsItem, JsItemPayload};
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::{
            BlockId, Call, CallSemantic, Callee, LocalId, Operand, OperandKind, Place, Unwind,
        };
        use mires_object::jir::types::{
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
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{JirItem, JsItem, JsItemPayload};
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::{
            BlockId, Call, CallSemantic, Callee, LocalId, Place, Unwind,
        };
        use mires_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeKind};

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
        use mires_object::item::{JirItem, JsItem, JsItemPayload};
        use mires_object::jir::semantic::VtableBody;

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
        assert_eq!(plan1.cha_targets.len(), 1);
        assert!(
            plan1.slices[&pid_ind].relevant_cha.is_empty(),
            "indirect-only partition must not pull global CHA unique vtables"
        );
        assert_eq!(plan1.slices[&pid_virt].relevant_cha, plan1.cha_targets);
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
        assert_eq!(plan2.cha_targets.len(), 2);
        assert_eq!(plan2.slices[&pid_ind].full_key, key_ind_1);
        assert_ne!(plan2.slices[&pid_virt].full_key, key_virt_1);
        assert_eq!(plan2.slices[&pid_virt].relevant_cha.len(), 2);
    }

    #[test]
    fn non_offered_item_ignores_unrelated_cgu_interns_and_origins_churn() {
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{JirItem, JsItem, JsItemPayload};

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

    #[test]
    fn thin_lto_opts_hash_distinguishes_all_ecma_targets() {
        let o2018 = Opts {
            ecma_target: EcmaTarget::Es2018,
            ..Opts::default()
        };
        let o2020 = Opts {
            ecma_target: EcmaTarget::Es2020,
            ..Opts::default()
        };
        let olatest = Opts {
            ecma_target: EcmaTarget::Latest,
            ..Opts::default()
        };

        let h2018 = thin_lto_opts_hash(&o2018);
        let h2020 = thin_lto_opts_hash(&o2020);
        let hlatest = thin_lto_opts_hash(&olatest);
        assert_ne!(h2018, h2020);
        assert_ne!(h2018, hlatest);
        assert_ne!(h2020, hlatest);

        let base = thin_lto_opts_hash_with_env(&olatest, &crate::env::LinkEnv::default());
        for knob in [
            crate::env::EnvKnob::ThinLto,
            crate::env::EnvKnob::StrProvenance,
            crate::env::EnvKnob::FatStrRegion,
            crate::env::EnvKnob::World2Raw,
            crate::env::EnvKnob::Utf16Str,
            crate::env::EnvKnob::HostStr,
            crate::env::EnvKnob::DisableRcCell,
            crate::env::EnvKnob::WitnessCheck,
        ] {
            let mut map = BTreeMap::new();
            map.insert(knob, "0".to_owned());
            let env = crate::env::LinkEnv::from_map(map);
            assert_ne!(
                thin_lto_opts_hash_with_env(&olatest, &env),
                base,
                "ThinLTO opts hash must distinguish codegen knob {knob}"
            );
        }

        // `HostBlockCheck` fails closed on undecoded/non-fn bodies and distinguishes decoded
        // host blocks from host-free decoded functions.
        assert!(HostBlockCheck::DecodedHasHostBlock.may_have_host_block());
        assert!(HostBlockCheck::UndecodedOrNotFn.may_have_host_block());
        assert!(!HostBlockCheck::DecodedNoHostBlock.may_have_host_block());
    }

    struct CountingStrProvLowerer {
        probe_calls: std::sync::atomic::AtomicUsize,
        analyze_calls: std::sync::atomic::AtomicUsize,
    }

    impl CountingStrProvLowerer {
        fn new() -> Self {
            Self {
                probe_calls: std::sync::atomic::AtomicUsize::new(0),
                analyze_calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn counts(&self) -> (usize, usize) {
            (
                self.probe_calls.load(std::sync::atomic::Ordering::SeqCst),
                self.analyze_calls.load(std::sync::atomic::Ordering::SeqCst),
            )
        }

        fn build_test_funcs(
            table: &BTreeMap<JsName, LinkItem>,
            names: &[JsName],
            opts: &Opts,
        ) -> BTreeMap<
            JsName,
            Result<
                mires_jir_ssa::repr::VerifiedFunc<mires_jir_ssa::repr::PreAbi>,
                crate::jir::decline::Decline,
            >,
        > {
            let items = crate::lower::js::host::ItemIndex::new();
            let drop_glue = crate::lower::js::host::DropGlueIndex::new();
            let vtables = crate::lower::js::unsize::VtableIndex::new();
            let default_heap = HeapPlan::default();
            let default_byte_views = ByteViewPlan::default();
            let mut out = BTreeMap::new();
            for name in names {
                let Some(item) = table.get(name) else {
                    continue;
                };
                let (Some(body), Some(interns), Some(summary)) =
                    (item.jir.body(), item.jir.interns(), item.jir.summary())
                else {
                    continue;
                };
                if !body.is_function() {
                    continue;
                }
                let input = crate::lower::LowerInput {
                    name,
                    summary,
                    body: mires_object::item::BodyRef::Decoded(body),
                    interns,
                    table: &interns.types,
                    origins: item.jir.origins(),
                    items: &items,
                    drop_glue: &drop_glue,
                    vtables: &vtables,
                    opts,
                    call_retargets: &BTreeMap::new(),
                    byte_views: default_byte_views,
                    heap: Some(&default_heap),
                    nested_clone: crate::lower::NestedClone::default(),
                    str_repr: crate::lower::StrWireRepr::from_fat(false),
                    track_panic_unwind: false,
                    phase: crate::lower::LoweringPhase::BuildOnly,
                };
                let res = crate::lower::build_func(&input);
                out.insert(name.clone(), res);
            }
            out
        }
    }

    impl ThinLtoLowerer for CountingStrProvLowerer {
        fn probe_stage1_fat_str(
            &self,
            input: super::super::stage2::ThinLtoStrProvProbeInput<'_>,
        ) -> Option<Vec<BTreeSet<JsName>>> {
            self.probe_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let funcs = Self::build_test_funcs(input.table, input.probe_names, input.opts);
            crate::analysis::str_provenance::probe_fat_str_witness(
                input.table,
                &funcs,
                input.complete_candidates,
                &input.opts.roots,
                input.s2_core_and_alloc_ids,
            )
        }

        fn analyze_stage1_fat_str(
            &self,
            table: &BTreeMap<JsName, LinkItem>,
            _live: &BTreeSet<JsName>,
            offered_names: &[JsName],
            _fold_unused_panic_hook: bool,
            opts: &Opts,
            prebuilt_funcs: &mut BTreeMap<
                JsName,
                Result<
                    mires_jir_ssa::repr::VerifiedFunc<mires_jir_ssa::repr::PreAbi>,
                    crate::jir::decline::Decline,
                >,
            >,
        ) -> super::super::stage2::ThinLtoStrProvAnalysis {
            self.analyze_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let missing: Vec<JsName> = offered_names
                .iter()
                .filter(|name| !prebuilt_funcs.contains_key(*name))
                .cloned()
                .collect();
            if !missing.is_empty() {
                prebuilt_funcs.extend(Self::build_test_funcs(table, &missing, opts));
            }
            let empty_native_bodies = BTreeMap::new();
            if crate::analysis::str_provenance::env_mode() == StrProvenanceMode::Auto {
                let res = crate::analysis::str_provenance::analyze_plan_with_witnesses(
                    table,
                    prebuilt_funcs,
                    &empty_native_bodies,
                    &opts.roots,
                );
                super::super::stage2::ThinLtoStrProvAnalysis {
                    fat_str: !matches!(
                        res.plan,
                        crate::analysis::str_provenance::StrProvenancePlan::Primitive
                    ),
                    string_provenance_observed: res.plan.string_provenance_observed(),
                    witnesses: res.witnesses,
                }
            } else {
                let plan = crate::analysis::str_provenance::analyze_plan_with_mode(
                    table,
                    prebuilt_funcs,
                    &empty_native_bodies,
                    &opts.roots,
                    StrProvenanceMode::Auto,
                );
                super::super::stage2::ThinLtoStrProvAnalysis {
                    fat_str: !matches!(
                        plan,
                        crate::analysis::str_provenance::StrProvenancePlan::Primitive
                    ),
                    string_provenance_observed: plan.string_provenance_observed(),
                    witnesses: Vec::new(),
                }
            }
        }

        fn build_indexes(
            &self,
            _input: super::super::stage2::ThinLtoIndexInput<'_>,
        ) -> (
            crate::lower::js::host::ItemIndex,
            crate::lower::js::host::DropGlueIndex,
            crate::lower::js::unsize::VtableIndex,
        ) {
            unreachable!("stage1 unit test does not invoke build_indexes")
        }

        fn build_funcs(
            &self,
            _table: &BTreeMap<JsName, LinkItem>,
            _names: &[JsName],
            _env: &super::super::stage2::ThinLtoLowerEnv<'_>,
        ) -> BTreeMap<
            JsName,
            Result<
                mires_jir_ssa::repr::VerifiedFunc<mires_jir_ssa::repr::PreAbi>,
                crate::jir::decline::Decline,
            >,
        > {
            unreachable!("stage1 unit test does not invoke build_funcs")
        }

        fn screen_partition_abi(
            &self,
            _table: &BTreeMap<JsName, LinkItem>,
            _funcs: &BTreeMap<
                JsName,
                Result<
                    mires_jir_ssa::repr::VerifiedFunc<mires_jir_ssa::repr::PreAbi>,
                    crate::jir::decline::Decline,
                >,
            >,
            _env: &super::super::stage2::ThinLtoLowerEnv<'_>,
            _candidate: &AbiPlan,
        ) -> AbiPlan {
            unreachable!("stage1 unit test does not invoke screen_partition_abi")
        }

        fn lower_miss_batch(
            &self,
            _input: super::super::stage2::ThinLtoLowerBatchInput<'_>,
        ) -> super::super::stage2::ThinLtoLowerBatchOutput {
            unreachable!("stage1 unit test does not invoke lower_miss_batch")
        }
    }

    fn temp_cache_dir(tag: &str) -> std::path::PathBuf {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mires-thin-lto-s1-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clean stale temp dir");
        }
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn make_stage1_origins(
        item_path: mires_object::jir::interns::StrId,
        body: &Body,
    ) -> OriginTable {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{Origin, OriginId, OriginKind};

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

    fn stage1_int_desc(
        id: TypeId,
        signed: bool,
        width: mires_object::jir::types::IntWidth,
    ) -> mires_object::jir::types::TypeDescriptor {
        use mires_object::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
        let bytes = u64::from(width.bits() / 8);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(bytes, std::num::NonZeroU64::new(bytes).expect("non-zero")),
            js: JsFacts {
                int: Some(IntFacts { signed, width }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: !signed && width == mires_object::jir::types::IntWidth::W8,
                fields: Vec::new(),
            },
        }
    }

    fn stage1_raw_ptr_desc(
        id: TypeId,
        pointee: TypeId,
        form: mires_object::jir::types::PointerForm,
    ) -> mires_object::jir::types::TypeDescriptor {
        use mires_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: Some(form),
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn load_lazy_table(objects: &[&[u8]]) -> (BTreeMap<JsName, LinkItem>, Vec<JsName>) {
        let mut table = BTreeMap::new();
        let mut reachable = Vec::new();
        for bytes in objects {
            let read = read_object(bytes)
                .expect("read test object")
                .expect("valid mires object");
            for item in read.items {
                assert!(
                    item.jir.body().is_none(),
                    "freshly loaded test item must stay lazily undecoded"
                );
                reachable.push(item.name.clone());
                table.insert(item.name.clone(), item);
            }
        }
        (table, reachable)
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises both non-str false-positive sink and real &str provenance witness caching in Stage 1"
    )]
    fn stage1_precise_fat_str_proves_false_on_non_str_sink_and_caches_hint() {
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
        use mires_object::jir::semantic::{
            CastKind, Constant, LocalId, Operand, OperandKind, Place, RawPointerKind, Rvalue,
            Statement, StatementKind,
        };
        use mires_object::jir::types::{
            IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
        };

        const U8: TypeId = TypeId(1);
        const USIZE: TypeId = TypeId(2);
        const PTR_U8: TypeId = TypeId(3);
        const STR: TypeId = TypeId(4);
        const REF_STR: TypeId = TypeId(5);

        // Object 1: non-std exported fn exposing a raw pointer to a local `u8` (never `&str`).
        // This MUST set `ThinFlags::HAS_STR_PROV_SINK` in S2, yet exact `str_provenance` MUST
        // prove `fat_str = false`.
        let non_str_sink_bytes = {
            let mut interns = Interns::new();
            interns.intern_type(stage1_int_desc(U8, false, IntWidth::W8));
            interns.intern_type(stage1_int_desc(USIZE, false, IntWidth::W32));
            interns.intern_type(stage1_raw_ptr_desc(PTR_U8, U8, PointerForm::Slot));
            let path = interns.intern_str("crate_user::ops::local_byte_addr");
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 41,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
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
                                        bits: 7,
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
                    abi: AbiSignature::default(),
                },
            });
            let origins = make_stage1_origins(path, &body);
            let sym = JsName::new("local_byte_addr".to_owned());
            let js_item = JsItem::new_jir(
                sym.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::exported(sym),
                "crate_user::ops::local_byte_addr".to_owned(),
                JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[js_item],
                "crate_user",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let cache_dir = temp_cache_dir("strprov");
        let cache = PartitionCache::new(cache_dir.clone());
        let opts = Opts::for_profile(Profile::ReleaseFast);
        let cgu = CguPartitionMap::default();
        let dcx = Sink::new();

        // Cold run: S2 sees `HAS_STR_PROV_SINK`, Stage 1 runs exact analysis and proves `fat_str = false`.
        let (mut cold_table, reach) = load_lazy_table(&[&non_str_sink_bytes]);
        for item in cold_table.values_mut() {
            item.allocator_provider = AllocatorProvider::Default;
        }
        assert!(
            cold_table["local_byte_addr"]
                .jir
                .summary()
                .and_then(ItemSummary::thin)
                .is_some_and(|t| t.flags.contains(ThinFlags::HAS_STR_PROV_SINK)),
            "fixture must carry syntactic HAS_STR_PROV_SINK in S2 summary"
        );
        let cold_runner = CountingStrProvLowerer::new();
        let cold_plan = solve_stage1_full_for_test(
            &dcx,
            &mut cold_table,
            &reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
            Some(&cache),
            &cold_runner,
        );
        assert!(
            !cold_plan.fat_str,
            "non-&str pointer cast must resolve to fat_str=false in Stage 1"
        );
        assert!(!cold_plan.heap.fat_str);
        assert!(cold_plan.heap.native_string_enabled);
        assert_eq!(
            cold_runner.counts().1,
            1,
            "cold non-str sink must run exact Stage 1 str_provenance once"
        );

        // Warm run on fresh lazy table: BOTH `repr/` cache and `strprov` hint hit with ZERO decoding!
        let (mut warm_table, warm_reach) = load_lazy_table(&[&non_str_sink_bytes]);
        for item in warm_table.values_mut() {
            item.allocator_provider = AllocatorProvider::Default;
        }
        let warm_runner = CountingStrProvLowerer::new();
        let warm_plan = solve_stage1_full_for_test(
            &dcx,
            &mut warm_table,
            &warm_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
            Some(&cache),
            &warm_runner,
        );
        assert!(!warm_plan.fat_str);
        assert!(!warm_plan.heap.fat_str);
        assert!(warm_plan.heap.native_string_enabled);
        assert_eq!(
            warm_runner.counts(),
            (0, 0),
            "warm build must hit cached strprov hint without probe or exact analysis"
        );
        assert!(
            warm_table.values().all(|it| it.jir.body().is_none()),
            "warm Stage 1 must decode ZERO bodies when repr and strprov caches hit"
        );

        // Positive case: real `&str` provenance leak proves `fat_str = true` and records a witness
        // that short-circuits on an unrelated sibling partition edit with zero decoding of the witness!
        let str_leak_bytes = {
            let mut interns = Interns::new();
            interns.intern_type(stage1_int_desc(U8, false, IntWidth::W8));
            interns.intern_type(stage1_int_desc(USIZE, false, IntWidth::W32));
            interns.intern_type(stage1_raw_ptr_desc(PTR_U8, U8, PointerForm::Slot));
            interns.intern_type(TypeDescriptor {
                id: STR,
                name: None,
                kind: TypeKind::Str,
                layout: LayoutFacts::unsized_layout(
                    0,
                    std::num::NonZeroU64::new(1).expect("non-zero"),
                ),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: STR,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: true,
                    fields: Vec::new(),
                },
            });
            interns.intern_type(TypeDescriptor {
                id: REF_STR,
                name: None,
                kind: TypeKind::Reference {
                    pointee: STR,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: REF_STR,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: Some(PointerForm::Str),
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
            let path = interns.intern_str("crate_leak::ops::leak_str_addr");
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 42,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: USIZE,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: REF_STR,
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
                                    local: LocalId(2),
                                    projection: Vec::new(),
                                    ty: PTR_U8,
                                },
                                value: Rvalue::Cast {
                                    kind: CastKind::PtrToPtr,
                                    value: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(1),
                                            projection: Vec::new(),
                                            ty: REF_STR,
                                        }),
                                        ty: REF_STR,
                                    },
                                    result: PTR_U8,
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
                    arguments: vec![REF_STR],
                    result: USIZE,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
            });
            let origins = make_stage1_origins(path, &body);
            let sym = JsName::new("leak_str_addr".to_owned());
            let js_item = JsItem::new_jir(
                sym.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::exported(sym),
                "crate_leak::ops::leak_str_addr".to_owned(),
                JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[js_item],
                "crate_leak",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let make_unrelated = |ret_val: u128| {
            let mut interns = Interns::new();
            interns.intern_type(stage1_int_desc(USIZE, false, IntWidth::W32));
            let path = interns.intern_str("crate_other::ops::const_val");
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 43,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                locals: IndexVec::from(vec![Local {
                    role: LocalRole::Return,
                    ty: USIZE,
                }]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: USIZE,
                            },
                            value: Rvalue::Use(Operand {
                                kind: OperandKind::Constant(Constant::Scalar {
                                    bits: ret_val,
                                    bytes: 4,
                                }),
                                ty: USIZE,
                            }),
                        },
                    }],
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: USIZE,
                    abi: AbiSignature::default(),
                },
            });
            let origins = make_stage1_origins(path, &body);
            let sym = JsName::new("other_const".to_owned());
            let js_item = JsItem::new_jir(
                sym.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::exported(sym),
                "crate_other::ops::const_val".to_owned(),
                JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[js_item],
                "crate_other",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let other_v1 = make_unrelated(11);
        let other_v2 = make_unrelated(99);
        let (mut leak_v1, leak_reach) = load_lazy_table(&[&str_leak_bytes, &other_v1]);
        for item in leak_v1.values_mut() {
            item.allocator_provider = AllocatorProvider::Default;
        }
        let leak_runner_v1 = CountingStrProvLowerer::new();
        let leak_plan_v1 = solve_stage1_full_for_test(
            &dcx,
            &mut leak_v1,
            &leak_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
            Some(&cache),
            &leak_runner_v1,
        );
        assert!(
            leak_plan_v1.fat_str,
            "genuine &str provenance exposure must resolve to fat_str=true"
        );
        assert_eq!(
            leak_plan_v1.str_prov,
            ThinStrProv::FatObserved,
            "absolute &str address exposure (PointerExposeProvenance) must resolve to FatObserved"
        );
        assert!(leak_plan_v1.heap.fat_str);
        assert!(!leak_plan_v1.heap.native_string_enabled);

        // Warm unchanged run hits cached `strprov/*.state` hint with zero decode!
        let (mut leak_v1_warm, leak_reach_warm) = load_lazy_table(&[&str_leak_bytes, &other_v1]);
        for item in leak_v1_warm.values_mut() {
            item.allocator_provider = AllocatorProvider::Default;
        }
        let leak_runner_warm = CountingStrProvLowerer::new();
        let leak_plan_warm = solve_stage1_full_for_test(
            &dcx,
            &mut leak_v1_warm,
            &leak_reach_warm,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
            Some(&cache),
            &leak_runner_warm,
        );
        assert_eq!(leak_plan_warm.str_prov, ThinStrProv::FatObserved);
        assert!(!leak_plan_warm.heap.native_string_enabled);
        assert_eq!(
            leak_runner_warm.counts(),
            (0, 0),
            "warm rebuild must hit exact strprov state hint without probe or exact analysis"
        );
        assert!(
            leak_v1_warm.values().all(|it| it.jir.body().is_none()),
            "warm rebuild must decode zero items when repr, strprov state, and heap caches hit"
        );

        // Large-program (> cutoff) unrelated crate edit: cached monotonic witness matches without
        // probing or decoding `leak_str_addr`!
        let (mut leak_v2, leak_reach_v2) = load_lazy_table(&[&str_leak_bytes, &other_v2]);
        for item in leak_v2.values_mut() {
            item.allocator_provider = AllocatorProvider::Default;
        }
        let leak_runner_v2 = CountingStrProvLowerer::new();
        let leak_plan_v2 = solve_stage1_full_with_limit_for_test(
            &dcx,
            &mut leak_v2,
            &leak_reach_v2,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
            Some(&cache),
            &leak_runner_v2,
            1,
        );
        assert!(leak_plan_v2.fat_str);
        assert_eq!(leak_plan_v2.str_prov, ThinStrProv::FatObserved);
        assert!(!leak_plan_v2.heap.native_string_enabled);
        assert_eq!(
            leak_runner_v2.counts(),
            (0, 0),
            "unrelated edit above cutoff must hit cached monotonic strprov witness"
        );
        assert!(
            leak_v2["leak_str_addr"].jir.body().is_none(),
            "witness partition must stay undecoded on unrelated edit"
        );

        std::fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds a multi-partition JIR-S fixture covering NullNiche, SentinelNiche, IntTag, Newtype, and PodFlat caching"
    )]
    fn stage1_repr_facts_cache_hits_without_decode_and_isolates_unrelated_partition_edit() {
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
        use mires_object::jir::semantic::{
            Constant, LocalId, Operand, OperandKind, Place, Rvalue, Statement, StatementKind,
        };
        use mires_object::jir::types::{
            AdtKind, AdtMeta, BoundaryKind, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth,
            JsFacts, LayoutFacts, SpecializedEnumRepr, TypeDescriptor, TypeKind, VariantDescriptor,
            WireEnumRepr,
        };

        const UNIT: TypeId = TypeId(1);
        const U8: TypeId = TypeId(2);
        const U32: TypeId = TypeId(3);
        const OPT_U32: TypeId = TypeId(10);
        const OPT_OPT_U32: TypeId = TypeId(11);
        const TWO_ENUM: TypeId = TypeId(12);
        const NEWTYPE_U32: TypeId = TypeId(13);
        const POD_BYTES8: TypeId = TypeId(14);

        let repr_bytes = {
            let mut interns = Interns::new();
            interns.intern_type(test_type_unit(UNIT));
            interns.intern_type(stage1_int_desc(U8, false, IntWidth::W8));
            interns.intern_type(stage1_int_desc(U32, false, IntWidth::W32));

            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let s_v0 = interns.intern_str("A");
            let s_v1 = interns.intern_str("B");
            let s_f0 = interns.intern_str("0");
            let s_wrap = interns.intern_str("Wrap");
            let s_b8 = interns.intern_str("Bytes8");

            let mk_opt = |id: TypeId, def_hash: u64, payload: TypeId| {
                let mut js = JsFacts {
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
                };
                js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
                TypeDescriptor {
                    id,
                    name: None,
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 51,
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
                    layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
                    js,
                }
            };
            interns.intern_type(mk_opt(OPT_U32, 100, U32));
            interns.intern_type(mk_opt(OPT_OPT_U32, 101, OPT_U32));
            interns.intern_type(TypeDescriptor {
                id: TWO_ENUM,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 51,
                        local_hash: 102,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Enum {
                        variants: vec![
                            VariantDescriptor {
                                name: s_v0,
                                fields: vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: U32,
                                    offset: 4,
                                }],
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: s_v1,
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
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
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
                        crate_id: 51,
                        local_hash: 103,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: s_wrap,
                        fields: wrap_fields.clone(),
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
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
                        crate_id: 51,
                        local_hash: 104,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: s_b8,
                        fields: b8_fields.clone(),
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(1).expect("non-zero")),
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

            let path = interns.intern_str("crate_repr::ops::repr_worker");
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 51,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: UNIT,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: OPT_U32,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: OPT_OPT_U32,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: TWO_ENUM,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: NEWTYPE_U32,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: POD_BYTES8,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: UNIT,
                    abi: AbiSignature::default(),
                },
            });
            let origins = make_stage1_origins(path, &body);
            let sym = JsName::new("repr_worker$h1".to_owned());
            let js_item = JsItem::new_jir(
                sym,
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::internal(),
                "crate_repr::ops::repr_worker".to_owned(),
                JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[js_item],
                "crate_repr",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let make_other = |val: u128| {
            let mut interns = Interns::new();
            interns.intern_type(stage1_int_desc(U32, false, IntWidth::W32));
            let path = interns.intern_str("crate_other::api::other_fn");
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 52,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                locals: IndexVec::from(vec![Local {
                    role: LocalRole::Return,
                    ty: U32,
                }]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(Operand {
                                kind: OperandKind::Constant(Constant::Scalar {
                                    bits: val,
                                    bytes: 4,
                                }),
                                ty: U32,
                            }),
                        },
                    }],
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: U32,
                    abi: AbiSignature::default(),
                },
            });
            let origins = make_stage1_origins(path, &body);
            let sym = JsName::new("other_fn".to_owned());
            let js_item = JsItem::new_jir(
                sym.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::exported(sym),
                "crate_other::api::other_fn".to_owned(),
                JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[js_item],
                "crate_other",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let other_v1 = make_other(7);
        let other_v2 = make_other(42);
        let cache_dir = temp_cache_dir("repr_cache");
        let cache = PartitionCache::new(cache_dir.clone());
        let opts = Opts::for_profile(Profile::ReleaseFast);
        let cgu = CguPartitionMap::default();
        let dcx = Sink::new();
        let runner = CountingStrProvLowerer::new();

        // Cold Stage 1: decodes both partitions, populates `repr/` cache, solves all 5 repr kinds.
        let (mut cold_table, reach) = load_lazy_table(&[&repr_bytes, &other_v1]);
        let pid_repr = partition_id_for(&cold_table["repr_worker$h1"]);
        let pid_other = partition_id_for(&cold_table["other_fn"]);
        let cold_plan = solve_stage1_full_for_test(
            &dcx,
            &mut cold_table,
            &reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
            Some(&cache),
            &runner,
        );
        assert!(matches!(
            cold_plan.enum_repr.decisions.get(&OPT_U32),
            Some(SpecializedEnumRepr::NullNiche { .. })
        ));
        assert!(matches!(
            cold_plan.enum_repr.decisions.get(&OPT_OPT_U32),
            Some(SpecializedEnumRepr::SentinelNiche { .. })
        ));
        assert!(matches!(
            cold_plan.enum_repr.decisions.get(&TWO_ENUM),
            Some(SpecializedEnumRepr::IntTag { .. })
        ));
        assert!(cold_plan.enum_repr.sentinel_none.is_some());
        assert!(cold_plan
            .enum_repr
            .newtype_erasures
            .contains_key(&NEWTYPE_U32));
        assert!(cold_plan.pod_flat.layouts().contains_key(&POD_BYTES8));

        // Warm Stage 1 on fresh lazy table: ZERO items decoded, identical repr plans & full_keys!
        let (mut warm_table, warm_reach) = load_lazy_table(&[&repr_bytes, &other_v1]);
        let warm_plan = solve_stage1_full_for_test(
            &dcx,
            &mut warm_table,
            &warm_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
            Some(&cache),
            &runner,
        );
        assert!(
            warm_table.values().all(|it| it.jir.body().is_none()),
            "warm Stage 1 must hit repr/ cache with zero JIR body decodes"
        );
        assert_eq!(warm_plan.enum_repr.decisions, cold_plan.enum_repr.decisions);
        assert_eq!(
            warm_plan.enum_repr.newtype_erasures,
            cold_plan.enum_repr.newtype_erasures
        );
        assert_eq!(
            warm_plan.enum_repr.sentinel_none,
            cold_plan.enum_repr.sentinel_none
        );
        assert_eq!(warm_plan.pod_flat, cold_plan.pod_flat);
        assert_eq!(
            warm_plan.slices[&pid_repr].full_key,
            cold_plan.slices[&pid_repr].full_key
        );
        assert_eq!(
            warm_plan.slices[&pid_other].full_key,
            cold_plan.slices[&pid_other].full_key
        );

        // Edit unrelated `crate_other` (v2): `crate_repr` stays UNDECODED & keeps its full_key!
        let (mut v2_table, v2_reach) = load_lazy_table(&[&repr_bytes, &other_v2]);
        let v2_plan = solve_stage1_full_for_test(
            &dcx,
            &mut v2_table,
            &v2_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
            Some(&cache),
            &runner,
        );
        assert!(
            v2_table["repr_worker$h1"].jir.body().is_none(),
            "unrelated edit must hit repr/ cache for untouched crate_repr"
        );
        assert!(
            v2_table["other_fn"].jir.body().is_some(),
            "edited crate_other must be decoded to refresh its repr facts"
        );
        assert_eq!(
            v2_plan.slices[&pid_repr].full_key, cold_plan.slices[&pid_repr].full_key,
            "untouched partition full_key must stay identical across unrelated edit"
        );
        assert_ne!(
            v2_plan.slices[&pid_other].full_key,
            cold_plan.slices[&pid_other].full_key
        );

        std::fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
    }

    #[test]
    fn inline_import_exposes_transitive_callees_out_of_local_only() {
        // Partition A owns `wrapper_a` (small, imported into Partition B) and `inner_a` (only
        // referenced by `wrapper_a` pre-inline) plus `private_a` (only referenced by `inner_a`).
        // Inlining `wrapper_a` into `caller_b` (Partition B) materializes a cross-partition call
        // `caller_b -> inner_a`, so `inner_a` MUST be excluded from Partition A's
        // `local_only_callees` (preventing unsound in-place flat-ABI rewrite), while `private_a`
        // (unreachable from `wrapper_a` directly when `inner_a` is not imported) stays local-only.
        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();

        let private_a = fn_item(
            "private_a",
            "crate_a",
            "crate_a::m::private_a",
            &[],
            b"private_a",
            Some(base_thin(500)),
        );
        let mut inner_thin = base_thin(3_000);
        inner_thin.call_edges.push(ThinCallEdge {
            callee: JsName::new("private_a".to_owned()),
            in_loop: false,
            const_arg_mask: 0,
            call_count: 1,
        });
        let inner_a = fn_item(
            "inner_a",
            "crate_a",
            "crate_a::m::inner_a",
            &["private_a"],
            b"inner_a",
            Some(inner_thin),
        );

        let mut wrapper_thin = base_thin(80);
        wrapper_thin.inline_hint = InlineHint::Always;
        wrapper_thin.call_edges.push(ThinCallEdge {
            callee: JsName::new("inner_a".to_owned()),
            in_loop: false,
            const_arg_mask: 0,
            call_count: 1,
        });
        let wrapper_a = fn_item(
            "wrapper_a",
            "crate_a",
            "crate_a::m::wrapper_a",
            &["inner_a"],
            b"wrapper_a",
            Some(wrapper_thin),
        );

        let mut caller_thin = base_thin(200);
        caller_thin.call_edges.push(ThinCallEdge {
            callee: JsName::new("wrapper_a".to_owned()),
            in_loop: false,
            const_arg_mask: 0,
            call_count: 1,
        });
        let mut caller_b = fn_item(
            "caller_b",
            "crate_b",
            "crate_b::m::caller_b",
            &["wrapper_a"],
            b"caller_b",
            Some(caller_thin),
        );
        caller_b.linkage = Linkage::Exported {
            name: JsName::new("caller_b".to_owned()),
            chunk: None,
        };

        let pid_a = partition::partition_id_for(&wrapper_a);
        let pid_b = partition::partition_id_for(&caller_b);
        assert_ne!(pid_a, pid_b);

        for item in [private_a, inner_a, wrapper_a, caller_b] {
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

        assert!(
            plan.slices[&pid_b]
                .inline_imports
                .contains(&JsName::new("wrapper_a".to_owned())),
            "Partition B must import `wrapper_a`"
        );
        assert!(
            !plan.slices[&pid_a]
                .local_only_callees
                .contains(&JsName::new("inner_a".to_owned())),
            "`inner_a` is exposed to Partition B via imported `wrapper_a` and must NOT be local_only"
        );
        assert!(
            plan.slices[&pid_a]
                .local_only_callees
                .contains(&JsName::new("private_a".to_owned())),
            "`private_a` is only called by non-imported `inner_a` and remains local_only"
        );
    }

    #[test]
    fn stage1_oversized_partition_sub_splits_deterministically_and_preserves_small_partitions() {
        use std::sync::Arc;

        let make_dummy_object = |crate_name: &str| -> Arc<Object> {
            let mut interns = Interns::new();
            interns.intern_str(crate_name);
            let bytes = mires_object::item::write_object(
                &[],
                crate_name,
                &mires_object::item::ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            );
            Arc::new(
                mires_object::object::read(&bytes)
                    .expect("read dummy object")
                    .expect("valid dummy object")
                    .object,
            )
        };

        let obj_small = make_dummy_object("crate_small");
        let obj_big = make_dummy_object("crate_big");
        let obj_mono = make_dummy_object("crate_mono");

        let mut cgu = CguPartitionMap::default();
        cgu.register_object("crate_small-aaaa.crate_small.1-cgu.00.rcgu.o", &obj_small);
        cgu.register_object("crate_big-bbbb.crate_big.1-cgu.00.rcgu.o", &obj_big);
        cgu.register_object("crate_mono-cccc.crate_mono.1-cgu.00.rcgu.o", &obj_mono);

        let attach_obj = |item: &mut LinkItem, obj: &Arc<Object>| {
            if let LinkJir::SummaryOnly { summary, .. } = &item.jir {
                item.jir = LinkJir::Encoded {
                    summary: summary.clone(),
                    object: Arc::clone(obj),
                    linked_interns: None,
                };
            }
        };

        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut reachable: Vec<JsName> = Vec::new();

        // 1. Small CGU partition (10 items <= MAX_PARTITION_ITEMS): must remain untouched.
        for i in 0..10usize {
            let name = format!("small_fn_{i}");
            let path = format!("crate_small::m::fn_{i}");
            let mut item = fn_item(
                &name,
                "crate_small",
                &path,
                &[],
                name.as_bytes(),
                Some(base_thin(64)),
            );
            attach_obj(&mut item, &obj_small);
            reachable.push(JsName::new(name.clone()));
            table.insert(JsName::new(name), item);
        }

        // 2. Oversized CGU partition across 4 modules (> MAX_PARTITION_ITEMS): must sub-split
        //    into bit-30 (`0x4000_0000..`) buckets disjoint from fallback and CGU buckets.
        let mods = ["mod_a", "mod_b", "mod_c", "mod_d"];
        let big_count = MAX_PARTITION_ITEMS + 200;
        for i in 0..big_count {
            let name = format!("big_fn_{i:04}");
            let m = mods[i % mods.len()];
            let path = format!("crate_big::{m}::Type<u32>::fn_{i}");
            let mut item = fn_item(
                &name,
                "crate_big",
                &path,
                &[],
                name.as_bytes(),
                Some(base_thin(64)),
            );
            attach_obj(&mut item, &obj_big);
            reachable.push(JsName::new(name.clone()));
            table.insert(JsName::new(name), item);
        }

        // 3. Single super-hot module (> 2 * MAX_PARTITION_ITEMS all in one 2-segment prefix):
        //    triggers second-level name-hash sub-splitting so no partition exceeds 2 * cap.
        let mono_count = MAX_PARTITION_ITEMS * 2 + 60;
        for i in 0..mono_count {
            let name = format!("mono_fn_{i:04}");
            let path = format!("crate_mono::huge::fn_{i}");
            let mut item = fn_item(
                &name,
                "crate_mono",
                &path,
                &[],
                name.as_bytes(),
                Some(base_thin(64)),
            );
            attach_obj(&mut item, &obj_mono);
            reachable.push(JsName::new(name.clone()));
            table.insert(JsName::new(name), item);
        }

        let opts = Opts::for_profile(Profile::ReleaseFast);
        let plan_a = solve_stage1_summary_only_with_str_prov_mode_and_cgu(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
        );
        let plan_b = solve_stage1_summary_only_with_str_prov_mode_and_cgu(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
        );
        assert_eq!(
            plan_a.partitions, plan_b.partitions,
            "oversized sub-splitting must be 100% deterministic"
        );

        let small_parts: Vec<(&PartitionId, &Vec<JsName>)> = plan_a
            .partitions
            .iter()
            .filter(|(pid, _)| pid.crate_name == "crate_small")
            .collect();
        assert_eq!(
            small_parts.len(),
            1,
            "small CGU partition must not be split"
        );
        assert_eq!(small_parts[0].1.len(), 10);
        assert_ne!(
            small_parts[0].0.bucket & 0x8000_0000,
            0,
            "small CGU partition must keep its original CGU bucket bit 31"
        );

        let big_parts: Vec<(&PartitionId, &Vec<JsName>)> = plan_a
            .partitions
            .iter()
            .filter(|(pid, _)| pid.crate_name == "crate_big")
            .collect();
        assert!(
            big_parts.len() >= 2,
            "oversized CGU partition must sub-split into multiple partitions"
        );
        let big_total: usize = big_parts.iter().map(|(_, items)| items.len()).sum();
        assert_eq!(big_total, big_count);
        for (pid, _) in &big_parts {
            assert_eq!(
                pid.bucket & 0xc000_0000,
                0x4000_0000,
                "sub-split bucket {:#010x} must have bit 30 set and bit 31 clear",
                pid.bucket
            );
        }

        let mono_parts: Vec<(&PartitionId, &Vec<JsName>)> = plan_a
            .partitions
            .iter()
            .filter(|(pid, _)| pid.crate_name == "crate_mono")
            .collect();
        assert!(
            mono_parts.len() >= 3,
            "single hot module > 2*MAX_PARTITION_ITEMS must trigger second-level name-hash split"
        );
        let mono_total: usize = mono_parts.iter().map(|(_, items)| items.len()).sum();
        assert_eq!(mono_total, mono_count);
        for (pid, items) in &mono_parts {
            assert_eq!(pid.bucket & 0xc000_0000, 0x4000_0000);
            assert!(
                items.len() <= MAX_PARTITION_ITEMS * 2,
                "second-level split must keep every sub-partition bounded (got {})",
                items.len()
            );
        }

        // Verify `witness_funcs_to_thin_partitions` resolves items in sub-split partitions via
        // actual `part_ids` + `item_part` + `reach_index` (not pre-split `partition_id_for_with_cgu`).
        let (entries, reach_index, _) = build_reachable_index(&table, &reachable);
        let (part_ids, part_items, item_part) = partition_dense_entries(&entries, &cgu);
        let part_keys = compute_all_part_strprov_keys(&entries, &part_ids, &part_items, &opts);
        let part_key_map: BTreeMap<(String, u32), Hash128> = part_ids
            .iter()
            .zip(part_keys.iter())
            .map(|(pid, &key)| ((pid.crate_name.clone(), pid.bucket), key))
            .collect();
        let witness_fn = JsName::new("big_fn_0007".to_owned());
        let expected_pid = part_ids
            [item_part[*reach_index.get(witness_fn.as_str()).unwrap() as usize] as usize]
            .clone();
        assert_eq!(expected_pid.bucket & 0xc000_0000, 0x4000_0000);
        let expected_key = part_key_map[&(expected_pid.crate_name.clone(), expected_pid.bucket)];
        let witness_set = BTreeSet::from([witness_fn]);
        let thin_witness = witness_funcs_to_thin_partitions(
            &witness_set,
            &table,
            &reach_index,
            &part_ids,
            &item_part,
            &part_key_map,
            false,
        )
        .expect("witness inside sub-split partition must resolve via item_part");
        assert_eq!(
            thin_witness,
            vec![(expected_pid.crate_name, expected_pid.bucket, expected_key)]
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds two lazy crate objects exercising PartitionHeapFacts Stage 1 solve, warm zero-decode cache hit, and narrow heap-slice isolation across unrelated boxed_defs"
    )]
    fn stage1_heap_facts_solves_exact_heap_plan_caches_warm_and_isolates_unrelated_boxed_defs() {
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
        use mires_object::jir::semantic::{
            CastKind, Constant, LocalId, Operand, OperandKind, Place, RawPointerKind, Rvalue,
            Statement, StatementKind,
        };
        use mires_object::jir::types::{
            AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts,
            PointerForm, TypeDescriptor, TypeKind,
        };

        const U32: TypeId = TypeId(1);
        const FOO_TY: TypeId = TypeId(2);
        const PTR_FOO: TypeId = TypeId(3);
        const BAR_TY: TypeId = TypeId(4);
        const PTR_BAR: TypeId = TypeId(5);
        const UNIT_TY: TypeId = TypeId(6);
        const PTR_UNIT: TypeId = TypeId(7);
        const FOO_DEF: DefinitionId = DefinitionId {
            crate_id: 71,
            local_hash: 10,
        };
        const BAR_DEF: DefinitionId = DefinitionId {
            crate_id: 72,
            local_hash: 20,
        };

        let make_struct_desc =
            |interns: &mut Interns, id: TypeId, def: DefinitionId, name: &str| {
                let s_name = interns.intern_str(name);
                let f0 = interns.intern_str("a");
                let f1 = interns.intern_str("b");
                let fields = vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f1),
                        ty: U32,
                        offset: 4,
                    },
                ];
                TypeDescriptor {
                    id,
                    name: Some(s_name),
                    kind: TypeKind::Adt {
                        def,
                        args: Vec::new(),
                        kind: AdtKind::Struct {
                            name: s_name,
                            fields: fields.clone(),
                        },
                        meta: AdtMeta::default(),
                    },
                    layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
                    js: JsFacts {
                        int: None,
                        is_indirect: true,
                        needs_clone: false,
                        crosses_transparent_union: false,
                        transparent: None,
                        peeled: id,
                        unsized_tail: None,
                        enum_repr: None,
                        pointer_form: None,
                        byte_element: false,
                        fields,
                    },
                }
            };

        // Crate 1 (`crate_clean`): simple scalar function that never mentions `Foo` or `Bar`.
        let clean_bytes = {
            let mut interns = Interns::new();
            interns.intern_type(stage1_int_desc(U32, false, IntWidth::W32));
            let path = interns.intern_str("crate_clean::ops::clean_fn");
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 70,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                locals: IndexVec::from(vec![Local {
                    role: LocalRole::Return,
                    ty: U32,
                }]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(Operand {
                                kind: OperandKind::Constant(Constant::Scalar { bits: 5, bytes: 4 }),
                                ty: U32,
                            }),
                        },
                    }],
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: U32,
                    abi: AbiSignature::default(),
                },
            });
            let origins = make_stage1_origins(path, &body);
            let sym = JsName::new("clean_fn".to_owned());
            let js_item = JsItem::new_jir(
                sym.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::exported(sym),
                "crate_clean::ops::clean_fn".to_owned(),
                JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[js_item],
                "crate_clean",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        // Crate 2 (`crate_boxed`): takes `&raw const foo` so `FOO_DEF` enters `heap.boxed_defs`
        // (and on v2 also takes `&raw const bar` so `BAR_DEF` enters `heap.boxed_defs`).
        let make_boxed_crate = |crate_name: &str,
                                crate_id: u64,
                                sym_str: &str,
                                struct_ty: TypeId,
                                ptr_ty: TypeId,
                                def: DefinitionId,
                                struct_name: &str,
                                take_raw: bool| {
            let mut interns = Interns::new();
            interns.intern_type(stage1_int_desc(U32, false, IntWidth::W32));
            interns.intern_type(test_type_unit(UNIT_TY));
            let sdesc = make_struct_desc(&mut interns, struct_ty, def, struct_name);
            interns.intern_type(sdesc);
            interns.intern_type(stage1_raw_ptr_desc(ptr_ty, struct_ty, PointerForm::Slot));
            interns.intern_type(stage1_raw_ptr_desc(PTR_UNIT, UNIT_TY, PointerForm::Slot));
            let debug_path = format!("{crate_name}::ops::{sym_str}");
            let path = interns.intern_str(&debug_path);
            let (locals, stmts, ret_ty) = if take_raw {
                (
                    vec![
                        Local {
                            role: LocalRole::Return,
                            ty: PTR_UNIT,
                        },
                        Local {
                            role: LocalRole::Argument,
                            ty: struct_ty,
                        },
                        Local {
                            role: LocalRole::Temporary,
                            ty: ptr_ty,
                        },
                    ],
                    vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(2),
                                    projection: Vec::new(),
                                    ty: ptr_ty,
                                },
                                value: Rvalue::RawPointer {
                                    kind: RawPointerKind::Const,
                                    place: Place {
                                        local: LocalId(1),
                                        projection: Vec::new(),
                                        ty: struct_ty,
                                    },
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: PTR_UNIT,
                                },
                                value: Rvalue::Cast {
                                    kind: CastKind::PtrToPtr,
                                    value: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(2),
                                            projection: Vec::new(),
                                            ty: ptr_ty,
                                        }),
                                        ty: ptr_ty,
                                    },
                                    result: PTR_UNIT,
                                },
                            },
                        },
                    ],
                    PTR_UNIT,
                )
            } else {
                (
                    vec![
                        Local {
                            role: LocalRole::Return,
                            ty: U32,
                        },
                        Local {
                            role: LocalRole::Argument,
                            ty: struct_ty,
                        },
                    ],
                    vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(Operand {
                                kind: OperandKind::Constant(Constant::Scalar { bits: 0, bytes: 4 }),
                                ty: U32,
                            }),
                        },
                    }],
                    U32,
                )
            };
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                locals: IndexVec::from(locals),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: stmts,
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![struct_ty],
                    result: ret_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
            });
            let origins = make_stage1_origins(path, &body);
            let sym = JsName::new(sym_str.to_owned());
            let js_item = JsItem::new_jir(
                sym.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::exported(sym),
                debug_path,
                JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[js_item],
                crate_name,
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let boxed_foo = make_boxed_crate(
            "crate_boxed",
            71,
            "box_foo",
            FOO_TY,
            PTR_FOO,
            FOO_DEF,
            "Foo",
            true,
        );
        let other_v1 = make_boxed_crate(
            "crate_other",
            72,
            "other_bar",
            BAR_TY,
            PTR_BAR,
            BAR_DEF,
            "Bar",
            false,
        );
        let other_v2 = make_boxed_crate(
            "crate_other",
            72,
            "other_bar",
            BAR_TY,
            PTR_BAR,
            BAR_DEF,
            "Bar",
            true,
        );

        let cache_dir = temp_cache_dir("heap_facts");
        let cache = PartitionCache::new(cache_dir.clone());
        let opts = Opts::for_profile(Profile::ReleaseFast);
        let cgu = CguPartitionMap::default();
        let dcx = Sink::new();
        let runner = CountingStrProvLowerer::new();

        // Cold build: solves exact `HeapPlan` (`boxed_defs` contains `FOO_DEF`, not `BAR_DEF`)
        // and populates both `heap/` cache and `plan.prebuilt_funcs`.
        let (mut cold_table, cold_reach) = load_lazy_table(&[&clean_bytes, &boxed_foo, &other_v1]);
        for item in cold_table.values_mut() {
            item.allocator_provider = AllocatorProvider::Default;
        }
        let pid_clean = partition_id_for(&cold_table["clean_fn"]);
        let pid_other = partition_id_for(&cold_table["other_bar"]);
        let cold_plan = solve_stage1_full_for_test(
            &dcx,
            &mut cold_table,
            &cold_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
            Some(&cache),
            &runner,
        );
        assert!(cold_plan.heap.typed_heap_enabled);
        assert!(cold_plan.heap.native_vec_enabled);
        assert!(cold_plan.heap.native_string_enabled);
        assert!(
            cold_plan.heap.boxed_defs.contains(&FOO_DEF),
            "raw pointer to Foo must record FOO_DEF in boxed_defs"
        );
        assert!(!cold_plan.heap.boxed_defs.contains(&BAR_DEF));
        assert!(
            !cold_plan.prebuilt_funcs.is_empty(),
            "cold Stage 1c must populate prebuilt_funcs for zero-duplicate Stage 2 reuse"
        );
        assert!(
            !cold_plan.whole_program_b1_active,
            "plain structs without native_types/fat_str/Vec<Struct> must stay in incremental mode"
        );

        // Warm build on fresh lazy table: ZERO bodies decoded, identical HeapPlan and full_keys!
        let (mut warm_table, warm_reach) = load_lazy_table(&[&clean_bytes, &boxed_foo, &other_v1]);
        for item in warm_table.values_mut() {
            item.allocator_provider = AllocatorProvider::Default;
        }
        let warm_plan = solve_stage1_full_for_test(
            &dcx,
            &mut warm_table,
            &warm_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
            Some(&cache),
            &runner,
        );
        assert!(
            warm_table.values().all(|it| it.jir.body().is_none()),
            "warm Stage 1 must hit repr/ and heap/ caches with ZERO JIR body decodes"
        );
        assert_eq!(warm_plan.heap.boxed_defs, cold_plan.heap.boxed_defs);
        assert_eq!(warm_plan.plain_box_only, cold_plan.plain_box_only);
        assert_eq!(warm_plan.has_int_to_ptr, cold_plan.has_int_to_ptr);
        assert_eq!(
            warm_plan.slices[&pid_clean].full_key,
            cold_plan.slices[&pid_clean].full_key
        );

        // Unrelated edit in `crate_other` (v1 -> v2) introduces a NEW `boxed_defs` entry `BAR_DEF`.
        // `crate_clean` must stay UNDECODED AND keep the exact same narrow `full_key`!
        let (mut v2_table, v2_reach) = load_lazy_table(&[&clean_bytes, &boxed_foo, &other_v2]);
        for item in v2_table.values_mut() {
            item.allocator_provider = AllocatorProvider::Default;
        }
        let v2_plan = solve_stage1_full_for_test(
            &dcx,
            &mut v2_table,
            &v2_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
            Some(&cache),
            &runner,
        );
        assert!(
            v2_plan.heap.boxed_defs.contains(&BAR_DEF),
            "edited crate_other v2 must add BAR_DEF to global boxed_defs"
        );
        assert!(
            v2_table["clean_fn"].jir.body().is_none(),
            "untouched crate_clean must hit heap/ cache without decoding"
        );
        assert!(
            v2_table["box_foo"].jir.body().is_none(),
            "untouched crate_boxed must hit heap/ cache without decoding"
        );
        assert!(
            v2_table["other_bar"].jir.body().is_some(),
            "edited crate_other must be decoded to refresh its PartitionHeapFacts"
        );
        assert_eq!(
            v2_plan.slices[&pid_clean].full_key,
            cold_plan.slices[&pid_clean].full_key,
            "narrow heap-slice hashing must keep crate_clean's full_key unchanged when an unrelated crate adds a boxed_def"
        );
        assert_ne!(
            v2_plan.slices[&pid_other].full_key,
            cold_plan.slices[&pid_other].full_key
        );

        std::fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs a winnow-style relative &str offset fixture verifying FatDecoupled detection, native_string retention, and zero-decode state-hint caching"
    )]
    fn stage1_fat_decoupled_relative_str_offset_caches_state_hint_and_keeps_native_string() {
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
        use mires_object::jir::semantic::{
            BinaryOp, CastKind, LocalId, Operand, OperandKind, Place, Rvalue, Statement,
            StatementKind,
        };
        use mires_object::jir::types::{
            IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
        };

        const U8: TypeId = TypeId(1);
        const USIZE: TypeId = TypeId(2);
        const PTR_U8: TypeId = TypeId(3);
        const STR: TypeId = TypeId(4);
        const REF_STR: TypeId = TypeId(5);
        const SLICE_U8: TypeId = TypeId(6);
        const REF_SLICE_U8: TypeId = TypeId(7);

        let relative_offset_bytes = {
            let mut interns = Interns::new();
            interns.intern_type(stage1_int_desc(U8, false, IntWidth::W8));
            interns.intern_type(stage1_int_desc(USIZE, false, IntWidth::W32));
            interns.intern_type(stage1_raw_ptr_desc(PTR_U8, U8, PointerForm::Slot));
            interns.intern_type(TypeDescriptor {
                id: STR,
                name: None,
                kind: TypeKind::Str,
                layout: LayoutFacts::unsized_layout(
                    0,
                    std::num::NonZeroU64::new(1).expect("non-zero"),
                ),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: STR,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: true,
                    fields: Vec::new(),
                },
            });
            interns.intern_type(TypeDescriptor {
                id: REF_STR,
                name: None,
                kind: TypeKind::Reference {
                    pointee: STR,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: REF_STR,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: Some(PointerForm::Str),
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
            interns.intern_type(TypeDescriptor {
                id: SLICE_U8,
                name: None,
                kind: TypeKind::Slice(U8),
                layout: LayoutFacts::unsized_layout(
                    0,
                    std::num::NonZeroU64::new(1).expect("non-zero"),
                ),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: SLICE_U8,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: true,
                    fields: Vec::new(),
                },
            });
            interns.intern_type(TypeDescriptor {
                id: REF_SLICE_U8,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SLICE_U8,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: REF_SLICE_U8,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: Some(PointerForm::FatSlice),
                    byte_element: false,
                    fields: Vec::new(),
                },
            });

            let path = interns.intern_str("crate_winnow::span::subslice_offset");
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 81,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: USIZE,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: REF_STR,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: REF_STR,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: REF_SLICE_U8,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: REF_SLICE_U8,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: PTR_U8,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: PTR_U8,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: USIZE,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: USIZE,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(3),
                                    projection: Vec::new(),
                                    ty: REF_SLICE_U8,
                                },
                                value: Rvalue::Cast {
                                    kind: CastKind::Transmute,
                                    value: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(1),
                                            projection: Vec::new(),
                                            ty: REF_STR,
                                        }),
                                        ty: REF_STR,
                                    },
                                    result: REF_SLICE_U8,
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(4),
                                    projection: Vec::new(),
                                    ty: REF_SLICE_U8,
                                },
                                value: Rvalue::Cast {
                                    kind: CastKind::Transmute,
                                    value: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(2),
                                            projection: Vec::new(),
                                            ty: REF_STR,
                                        }),
                                        ty: REF_STR,
                                    },
                                    result: REF_SLICE_U8,
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(5),
                                    projection: Vec::new(),
                                    ty: PTR_U8,
                                },
                                value: Rvalue::Cast {
                                    kind: CastKind::PtrToPtr,
                                    value: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(3),
                                            projection: Vec::new(),
                                            ty: REF_SLICE_U8,
                                        }),
                                        ty: REF_SLICE_U8,
                                    },
                                    result: PTR_U8,
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(6),
                                    projection: Vec::new(),
                                    ty: PTR_U8,
                                },
                                value: Rvalue::Cast {
                                    kind: CastKind::PtrToPtr,
                                    value: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(4),
                                            projection: Vec::new(),
                                            ty: REF_SLICE_U8,
                                        }),
                                        ty: REF_SLICE_U8,
                                    },
                                    result: PTR_U8,
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(7),
                                    projection: Vec::new(),
                                    ty: USIZE,
                                },
                                value: Rvalue::Cast {
                                    kind: CastKind::PointerExposeProvenance,
                                    value: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(5),
                                            projection: Vec::new(),
                                            ty: PTR_U8,
                                        }),
                                        ty: PTR_U8,
                                    },
                                    result: USIZE,
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(8),
                                    projection: Vec::new(),
                                    ty: USIZE,
                                },
                                value: Rvalue::Cast {
                                    kind: CastKind::PointerExposeProvenance,
                                    value: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(6),
                                            projection: Vec::new(),
                                            ty: PTR_U8,
                                        }),
                                        ty: PTR_U8,
                                    },
                                    result: USIZE,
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
                                value: Rvalue::Binary {
                                    op: BinaryOp::Sub,
                                    left: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(8),
                                            projection: Vec::new(),
                                            ty: USIZE,
                                        }),
                                        ty: USIZE,
                                    },
                                    right: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(7),
                                            projection: Vec::new(),
                                            ty: USIZE,
                                        }),
                                        ty: USIZE,
                                    },
                                },
                            },
                        },
                    ],
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![REF_STR, REF_STR],
                    result: USIZE,
                    abi: AbiSignature {
                        parameters: 2,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
            });
            let origins = make_stage1_origins(path, &body);
            let sym = JsName::new("subslice_offset".to_owned());
            let js_item = JsItem::new_jir(
                sym.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::exported(sym),
                "crate_winnow::span::subslice_offset".to_owned(),
                JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[js_item],
                "crate_winnow",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let cache_dir = temp_cache_dir("fat_decoupled");
        let cache = PartitionCache::new(cache_dir.clone());
        let opts = Opts::for_profile(Profile::ReleaseFast);
        let cgu = CguPartitionMap::default();
        let dcx = Sink::new();

        // Cold build: exact Stage 1 str_provenance proves `ThinStrProv::FatDecoupled`, keeping
        // `native_string_enabled = true` and activating `may_run_fat_region`.
        let (mut cold_table, cold_reach) = load_lazy_table(&[&relative_offset_bytes]);
        for item in cold_table.values_mut() {
            item.allocator_provider = AllocatorProvider::Default;
        }
        let cold_runner = CountingStrProvLowerer::new();
        let cold_plan = solve_stage1_full_for_test(
            &dcx,
            &mut cold_table,
            &cold_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
            Some(&cache),
            &cold_runner,
        );
        assert_eq!(cold_plan.str_prov, ThinStrProv::FatDecoupled);
        assert!(cold_plan.fat_str);
        assert!(cold_plan.heap.fat_str);
        assert!(
            cold_plan.heap.native_string_enabled,
            "FatDecoupled must preserve native_string_enabled=true"
        );
        assert!(cold_plan.may_run_fat_region);
        assert!(cold_plan.whole_program_b1_active);
        assert_eq!(
            cold_runner.counts(),
            (0, 1),
            "<=25k optimized build must run exact analyze_stage1_fat_str directly without imprecise probe"
        );

        // Warm build on fresh lazy table: hits cached `strprov/*.state` + `repr/` + `heap/`
        // with ZERO runner calls and ZERO body decodes, preserving `ThinStrProv::FatDecoupled`!
        let (mut warm_table, warm_reach) = load_lazy_table(&[&relative_offset_bytes]);
        for item in warm_table.values_mut() {
            item.allocator_provider = AllocatorProvider::Default;
        }
        let warm_runner = CountingStrProvLowerer::new();
        let warm_plan = solve_stage1_full_for_test(
            &dcx,
            &mut warm_table,
            &warm_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
            &cgu,
            Some(&cache),
            &warm_runner,
        );
        assert_eq!(warm_plan.str_prov, ThinStrProv::FatDecoupled);
        assert!(warm_plan.heap.native_string_enabled);
        assert_eq!(warm_runner.counts(), (0, 0));
        assert!(
            warm_table.values().all(|it| it.jir.body().is_none()),
            "warm FatDecoupled build must decode zero JIR bodies"
        );

        std::fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
    }

    #[test]
    fn transitive_cross_partition_sole_caller_chain_imports_and_hashes_full_key() {
        let edge = |callee: &str| ThinCallEdge {
            callee: JsName::new(callee.to_owned()),
            in_loop: false,
            const_arg_mask: 0,
            call_count: 1,
        };

        // 4-crate chain `fn_a -> fn_b -> fn_c -> fn_d` where each callee is 900 bytes (> general
        // 160B and pure_leaf 256B, <= compact sole_caller 2048B) so every hop qualifies ONLY as a
        // globally unique sole-caller chain!
        let mut a_thin = base_thin(200);
        a_thin.call_edges.push(edge("fn_b"));
        let mut a = fn_item(
            "fn_a",
            "crate_a",
            "crate_a::m::a",
            &["fn_b"],
            b"a",
            Some(a_thin),
        );
        a.linkage = Linkage::exported(a.name.clone());
        let pid_a = partition_id_for(&a);

        let mut b_thin = base_thin(900);
        b_thin.call_edges.push(edge("fn_c"));
        let b = fn_item(
            "fn_b",
            "crate_b",
            "crate_b::m::b",
            &["fn_c"],
            b"b",
            Some(b_thin),
        );

        let mut c_thin = base_thin(900);
        c_thin.call_edges.push(edge("fn_d"));
        let c = fn_item(
            "fn_c",
            "crate_c",
            "crate_c::m::c",
            &["fn_d"],
            b"c",
            Some(c_thin),
        );

        let d = fn_item(
            "fn_d",
            "crate_d",
            "crate_d::m::d",
            &[],
            b"d",
            Some(base_thin(900)),
        );

        let mut base_table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for item in [a, b, c, d] {
            base_table.insert(item.name.clone(), item);
        }
        let base_reach: Vec<JsName> = base_table.keys().cloned().collect();
        let opts = Opts::for_profile(Profile::ReleaseSize);

        let base_plan = solve_stage1_with_str_prov_mode(
            &base_table,
            &base_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        let slice_a = &base_plan.slices[&pid_a];
        let name_a = JsName::new("fn_a".to_owned());
        let name_b = JsName::new("fn_b".to_owned());
        let name_c = JsName::new("fn_c".to_owned());
        let name_d = JsName::new("fn_d".to_owned());
        assert_eq!(
            slice_a.inline_imports,
            BTreeSet::from([name_b.clone(), name_c.clone(), name_d.clone()]),
            "3-hop transitive sole-caller chain must import fn_b, fn_c, and fn_d into crate_a"
        );
        assert_eq!(
            slice_a.imported_sole_callers,
            BTreeMap::from([
                (name_b.clone(), name_a.clone()),
                (name_c.clone(), name_a.clone()),
                (name_d, name_a.clone()),
            ]),
            "every hop in a globally unique sole-caller chain must map to owning caller fn_a"
        );
        let base_key = slice_a.full_key;

        // Adding a second caller to `fn_c` removes `fn_c` and `fn_d` from `imported_sole_callers`
        // (and breaks their sole-caller import eligibility) while keeping `fn_b -> fn_a`, and MUST
        // change `pid_a`'s `full_key`.
        let mut table_extra_c = base_table.clone();
        let mut other_c_thin = base_thin(120);
        other_c_thin.call_edges.push(edge("fn_c"));
        let mut other_c = fn_item(
            "other_c",
            "crate_z",
            "crate_z::m::other",
            &["fn_c"],
            b"other_c",
            Some(other_c_thin),
        );
        other_c.linkage = Linkage::exported(other_c.name.clone());
        table_extra_c.insert(other_c.name.clone(), other_c);
        let reach_extra_c: Vec<JsName> = table_extra_c.keys().cloned().collect();
        let plan_extra_c = solve_stage1_with_str_prov_mode(
            &table_extra_c,
            &reach_extra_c,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        let slice_extra_c = &plan_extra_c.slices[&pid_a];
        assert_eq!(
            slice_extra_c.imported_sole_callers,
            BTreeMap::from([(name_b.clone(), name_a.clone())]),
            "second caller on fn_c must revoke sole-caller ownership of fn_c and downstream fn_d"
        );
        assert_ne!(
            slice_extra_c.full_key, base_key,
            "losing transitive sole-caller ownership must invalidate full_key"
        );

        // Even if `fn_b` and `fn_c` are tiny (so BOTH stay in `inline_imports` via general size),
        // adding a second caller to `fn_b` MUST still remove `fn_b` AND `fn_c` from
        // `imported_sole_callers` AND change `full_key`!
        let mut tiny_table = BTreeMap::new();
        let mut ta_thin = base_thin(200);
        ta_thin.call_edges.push(edge("fn_b"));
        let mut ta = fn_item(
            "fn_a",
            "crate_a",
            "crate_a::m::a",
            &["fn_b"],
            b"ta",
            Some(ta_thin),
        );
        ta.linkage = Linkage::exported(ta.name.clone());
        let mut tb_thin = base_thin(80);
        tb_thin.call_edges.push(edge("fn_c"));
        let tb = fn_item(
            "fn_b",
            "crate_b",
            "crate_b::m::b",
            &["fn_c"],
            b"tb",
            Some(tb_thin),
        );
        let tc = fn_item(
            "fn_c",
            "crate_c",
            "crate_c::m::c",
            &[],
            b"tc",
            Some(base_thin(80)),
        );
        for item in [ta, tb, tc] {
            tiny_table.insert(item.name.clone(), item);
        }
        let tiny_reach: Vec<JsName> = tiny_table.keys().cloned().collect();
        let tiny_plan1 = solve_stage1_with_str_prov_mode(
            &tiny_table,
            &tiny_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert_eq!(
            tiny_plan1.slices[&pid_a].inline_imports,
            BTreeSet::from([name_b.clone(), name_c.clone()])
        );
        assert_eq!(
            tiny_plan1.slices[&pid_a].imported_sole_callers,
            BTreeMap::from([(name_b.clone(), name_a.clone()), (name_c.clone(), name_a),])
        );

        let mut tiny_table2 = tiny_table.clone();
        let mut other_b_thin = base_thin(120);
        other_b_thin.call_edges.push(edge("fn_b"));
        let mut other_b = fn_item(
            "other_b",
            "crate_z",
            "crate_z::m::other_b",
            &["fn_b"],
            b"other_b",
            Some(other_b_thin),
        );
        other_b.linkage = Linkage::exported(other_b.name.clone());
        tiny_table2.insert(other_b.name.clone(), other_b);
        let tiny_reach2: Vec<JsName> = tiny_table2.keys().cloned().collect();
        let tiny_plan2 = solve_stage1_with_str_prov_mode(
            &tiny_table2,
            &tiny_reach2,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert_eq!(
            tiny_plan2.slices[&pid_a].inline_imports,
            BTreeSet::from([name_b, name_c]),
            "tiny fn_b and fn_c remain imported via general threshold even when non-sole"
        );
        assert!(
            tiny_plan2.slices[&pid_a].imported_sole_callers.is_empty(),
            "second caller on fn_b must strip both fn_b and fn_c from imported_sole_callers"
        );
        assert_ne!(
            tiny_plan2.slices[&pid_a].full_key, tiny_plan1.slices[&pid_a].full_key,
            "imported_sole_callers change alone (same inline_imports) must invalidate full_key"
        );
    }

    #[test]
    fn whole_program_b1_active_enables_for_bounded_release_size_and_speed_profiles() {
        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut item = fn_item(
            "pure_fn",
            "crate_crypto",
            "crate_crypto::core::step",
            &[],
            b"pure_fn",
            Some(base_thin(128)),
        );
        item.linkage = Linkage::exported(item.name.clone());
        item.allocator_provider = AllocatorProvider::Default;
        table.insert(item.name.clone(), item);
        let reach: Vec<JsName> = table.keys().cloned().collect();
        let cgu = CguPartitionMap::default();
        let dcx = Sink::new();
        let runner = CountingStrProvLowerer::new();

        let fast_plan = solve_stage1_full_for_test(
            &dcx,
            &mut table.clone(),
            &reach,
            &Opts::for_profile(Profile::ReleaseFast),
            None,
            StrProvenanceMode::Auto,
            &cgu,
            None,
            &runner,
        );
        assert!(
            !fast_plan.whole_program_b1_active,
            "ReleaseFast without native_types/fat_str/SoA must stay in selective incremental mode"
        );

        let size_plan = solve_stage1_full_for_test(
            &dcx,
            &mut table.clone(),
            &reach,
            &Opts::for_profile(Profile::ReleaseSize),
            None,
            StrProvenanceMode::Auto,
            &cgu,
            None,
            &runner,
        );
        assert!(
            size_plan.whole_program_b1_active,
            "bounded ReleaseSize must activate whole_program_b1_active for full hoist_consts + post-O passes"
        );
        assert!(!size_plan.may_run_native_types);
        assert!(!size_plan.may_run_fat_region);
        assert!(!size_plan.may_run_soa);

        let speed_plan = solve_stage1_full_for_test(
            &dcx,
            &mut table.clone(),
            &reach,
            &Opts::for_profile(Profile::ReleaseSpeed),
            None,
            StrProvenanceMode::Auto,
            &cgu,
            None,
            &runner,
        );
        assert!(
            speed_plan.whole_program_b1_active,
            "bounded ReleaseSpeed must activate whole_program_b1_active for full hoist_consts + post-O passes"
        );

        let large_size_plan = solve_stage1_full_with_limit_for_test(
            &dcx,
            &mut table,
            &reach,
            &Opts::for_profile(Profile::ReleaseSize),
            None,
            StrProvenanceMode::Auto,
            &cgu,
            None,
            &runner,
            0,
        );
        assert!(
            !large_size_plan.whole_program_b1_active,
            "programs exceeding max_full_strprov_items must NEVER activate whole_program_b1_active"
        );
    }

    #[test]
    fn stage1_cha_preserves_across_esm_import_and_release_speed_propagates_pic_targets_and_imports()
    {
        let trait_mono = DefinitionId {
            crate_id: 9,
            local_hash: 10,
        };
        let trait_pic = DefinitionId {
            crate_id: 9,
            local_hash: 20,
        };

        let mut virt_caller_thin = base_thin(80);
        virt_caller_thin.flags = ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL;
        let mut virt_caller = fn_item(
            "virt_caller",
            "crate_caller",
            "crate_caller::dispatch::call",
            &["vt_mono", "vt_a", "vt_b", "vt_c", "js_wasm_import"],
            b"virt_caller",
            Some(virt_caller_thin),
        );
        virt_caller.linkage = Linkage::exported(virt_caller.name.clone());
        let pid_caller = partition_id_for(&virt_caller);

        // Separate partition containing ONLY a dynamic drop glue (no `HAS_INDIRECT_OR_VIRTUAL_CALL`).
        let mut dyn_drop_thin = base_thin(48);
        dyn_drop_thin.drop_glue_ty = Some(TypeId(777));
        let mut dyn_drop_caller = fn_item(
            "drop_dyn_box",
            "crate_dropper",
            "core::ptr::drop_in_place::<Box<dyn PicTrait>>",
            &[],
            b"drop_dyn_box",
            Some(dyn_drop_thin),
        );
        dyn_drop_caller.linkage = Linkage::exported(dyn_drop_caller.name.clone());
        let pid_dropper = partition_id_for(&dyn_drop_caller);

        // Unrelated JS ESM `ItemKind::Import` (no ThinSummary): MUST NOT wipe CHA!
        let mut import_item = LinkItem {
            name: JsName::from("js_wasm_import"),
            kind: ItemKind::Import,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "js_sys::import".to_owned(),
            crate_name: "js_sys".to_owned(),
            synthesized: Some(mires_object::item::SynthesizedItem::ExternImport {
                exported_name: "foo".to_owned(),
                module: "js_sys".to_owned(),
            }),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Unknown,
            jir: LinkJir::Synthesized,
        };
        import_item.name = JsName::from("js_wasm_import");

        // Small cross-partition PIC target methods + concrete drop glue in `crate_impls`.
        let m_mono = fn_item(
            "m_mono",
            "crate_impls",
            "crate_impls::m_mono",
            &[],
            b"m_mono",
            Some(base_thin(32)),
        );
        let m_a = fn_item(
            "m_a",
            "crate_impls",
            "crate_impls::m_a",
            &[],
            b"m_a",
            Some(base_thin(32)),
        );
        let m_b = fn_item(
            "m_b",
            "crate_impls",
            "crate_impls::m_b",
            &[],
            b"m_b",
            Some(base_thin(32)),
        );
        let m_c = fn_item(
            "m_c",
            "crate_impls",
            "crate_impls::m_c",
            &[],
            b"m_c",
            Some(base_thin(32)),
        );
        let mut dg_a_thin = base_thin(36);
        dg_a_thin.drop_glue_ty = Some(TypeId(201));
        let dg_a = fn_item(
            "dg_a",
            "crate_impls",
            "core::ptr::drop_in_place::<ImplA>",
            &[],
            b"dg_a",
            Some(dg_a_thin),
        );

        let vt_mono = vtable_item(
            "vt_mono",
            "crate_impls",
            "crate_impls::vt_mono",
            TypeId(200),
            Some(trait_mono),
            &["m_mono"],
            &[],
        );
        let vt_a = vtable_item(
            "vt_a",
            "crate_impls",
            "crate_impls::vt_a",
            TypeId(201),
            Some(trait_pic),
            &["m_a"],
            &["dg_a"],
        );
        let vt_b = vtable_item(
            "vt_b",
            "crate_impls",
            "crate_impls::vt_b",
            TypeId(202),
            Some(trait_pic),
            &["m_b"],
            &[],
        );
        let vt_c = vtable_item(
            "vt_c",
            "crate_impls",
            "crate_impls::vt_c",
            TypeId(203),
            Some(trait_pic),
            &["m_c"],
            &[],
        );

        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for item in [
            virt_caller,
            dyn_drop_caller,
            import_item,
            m_mono,
            m_a,
            m_b,
            m_c,
            dg_a,
            vt_mono,
            vt_a,
            vt_b,
            vt_c,
        ] {
            table.insert(item.name.clone(), item);
        }
        let reach: Vec<JsName> = table.keys().cloned().collect();

        // 1. `ReleaseFast`: unrelated `ItemKind::Import` must NOT wipe closed-world `trait_mono` CHA!
        let fast_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reach,
            &Opts::for_profile(Profile::ReleaseFast),
            None,
            StrProvenanceMode::Auto,
        );
        assert_eq!(
            fast_plan.cha_targets.get(&trait_mono),
            Some(&ChaTargets::Small {
                vtables: vec![JsName::from("vt_mono")],
                complete: true,
            }),
            "unrelated ItemKind::Import must NOT disqualify closed-world CHA"
        );
        assert!(
            !fast_plan.cha_targets.contains_key(&trait_pic),
            "ReleaseFast only retains monomorphic complete CHA targets"
        );

        // 2. `ReleaseSpeed`: propagates 3-vtable `ChaTargets::Small` into `slice.relevant_cha`
        //    AND pulls cross-partition PIC target methods + concrete drop glue into `inline_imports`!
        let speed_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reach,
            &Opts::for_profile(Profile::ReleaseSpeed),
            None,
            StrProvenanceMode::Auto,
        );
        let expected_pic = ChaTargets::Small {
            vtables: vec![
                JsName::from("vt_a"),
                JsName::from("vt_b"),
                JsName::from("vt_c"),
            ],
            complete: true,
        };
        assert_eq!(speed_plan.cha_targets.get(&trait_pic), Some(&expected_pic));

        let caller_slice = &speed_plan.slices[&pid_caller];
        assert_eq!(
            caller_slice.relevant_cha.get(&trait_pic),
            Some(&expected_pic),
            "virtual-call partition must receive multi-target ChaTargets under ReleaseSpeed"
        );
        for imported in ["m_mono", "m_a", "m_b", "m_c", "dg_a"] {
            assert!(
                caller_slice.inline_imports.contains(&JsName::from(imported)),
                "ReleaseSpeed Stage 1 must import small cross-partition PIC target `{imported}`: {:?}",
                caller_slice.inline_imports
            );
        }

        let dropper_slice = &speed_plan.slices[&pid_dropper];
        assert_eq!(
            dropper_slice.relevant_cha.get(&trait_pic),
            Some(&expected_pic),
            "drop-glue partition must receive ChaTargets under ReleaseSpeed"
        );
        assert!(
            dropper_slice.inline_imports.contains(&JsName::from("dg_a")),
            "drop-glue partition must import cross-partition concrete drop glue `dg_a`: {:?}",
            dropper_slice.inline_imports
        );
    }

    #[test]
    fn stage1_imports_small_cross_partition_drop_glues_via_refs_and_transitive_hops() {
        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();

        // Partition A (`crate_a`): caller references cross-partition `dg_guard` (small/cleanup)
        // and `dg_huge` ONLY via `item.refs` (empty `call_edges`, matching `Terminator::Drop`),
        // plus a tiny forwarding drop glue `dg_tiny`.
        let mut caller_a = fn_item(
            "caller_a",
            "crate_a",
            "crate_a::entry::run",
            &["dg_guard", "dg_tiny", "dg_huge"],
            b"caller_a",
            Some(base_thin(80)),
        );
        caller_a.linkage = Linkage::exported(caller_a.name.clone());
        let pid_a = partition_id_for(&caller_a);
        table.insert(caller_a.name.clone(), caller_a);

        // Vtable living in Partition A referencing `dg_vtable_only` via `refs`: a vtable is not a
        // function body so it must NOT trigger cross-partition `drop_inline` imports.
        let vt_in_a = vtable_item(
            "vt_in_a",
            "crate_a",
            "crate_a::entry::vt",
            TypeId(900),
            None,
            &[],
            &["dg_vtable_only"],
        );
        assert_eq!(partition_id_for(&vt_in_a), pid_a);
        table.insert(vt_in_a.name.clone(), vt_in_a);

        // Partition B (`crate_b`): `dg_guard` (400 B, HAS_CLEANUP, drop_glue_ty = Some) references
        // `dg_inner` in Partition C via `refs` and calls `guard_drop_impl` via `call_edges`.
        let mut dg_guard_thin = base_thin(400);
        dg_guard_thin.flags = ThinFlags::HAS_CLEANUP;
        dg_guard_thin.drop_glue_ty = Some(TypeId(501));
        dg_guard_thin.call_edges.push(ThinCallEdge {
            callee: JsName::from("guard_drop_impl"),
            in_loop: false,
            const_arg_mask: 0,
            call_count: 1,
        });
        let dg_guard = fn_item(
            "dg_guard",
            "crate_b",
            "core::ptr::drop_in_place::<RwLockReadGuard>",
            &["dg_inner", "guard_drop_impl"],
            b"dg_guard",
            Some(dg_guard_thin),
        );
        table.insert(dg_guard.name.clone(), dg_guard);

        let mut dg_tiny_thin = base_thin(64);
        dg_tiny_thin.drop_glue_ty = Some(TypeId(502));
        let dg_tiny = fn_item(
            "dg_tiny",
            "crate_b",
            "core::ptr::drop_in_place::<SmallWrapper>",
            &[],
            b"dg_tiny",
            Some(dg_tiny_thin),
        );
        table.insert(dg_tiny.name.clone(), dg_tiny);

        let mut dg_huge_thin = base_thin(2_000);
        dg_huge_thin.flags = ThinFlags::HAS_CLEANUP;
        dg_huge_thin.drop_glue_ty = Some(TypeId(503));
        let dg_huge = fn_item(
            "dg_huge",
            "crate_b",
            "core::ptr::drop_in_place::<HugeGraph>",
            &[],
            b"dg_huge",
            Some(dg_huge_thin),
        );
        table.insert(dg_huge.name.clone(), dg_huge);

        let mut dg_vtable_thin = base_thin(32);
        dg_vtable_thin.drop_glue_ty = Some(TypeId(504));
        let dg_vtable_only = fn_item(
            "dg_vtable_only",
            "crate_b",
            "core::ptr::drop_in_place::<VtableOnly>",
            &[],
            b"dg_vtable_only",
            Some(dg_vtable_thin),
        );
        table.insert(dg_vtable_only.name.clone(), dg_vtable_only);

        // Partition C (`crate_c`): transitive hop-1 targets of `dg_guard`.
        let mut dg_inner_thin = base_thin(96);
        dg_inner_thin.drop_glue_ty = Some(TypeId(505));
        let dg_inner = fn_item(
            "dg_inner",
            "crate_c",
            "core::ptr::drop_in_place::<RawTable>",
            &[],
            b"dg_inner",
            Some(dg_inner_thin),
        );
        table.insert(dg_inner.name.clone(), dg_inner);

        let guard_drop_impl = fn_item(
            "guard_drop_impl",
            "crate_c",
            "crate_c::lock::drop",
            &[],
            b"guard_drop_impl",
            Some(base_thin(120)),
        );
        table.insert(guard_drop_impl.name.clone(), guard_drop_impl);

        let reach: Vec<JsName> = table.keys().cloned().collect();

        // 1. ReleaseSpeed: imports `dg_guard` (hop 0 via refs), `dg_tiny` (hop 0 via refs),
        //    `dg_inner` (hop 1 via refs), and `guard_drop_impl` (hop 1 via call_edges); excludes
        //    `dg_huge` (>768 B) and `dg_vtable_only` (referenced only by a vtable).
        let speed_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reach,
            &Opts::for_profile(Profile::ReleaseSpeed),
            None,
            StrProvenanceMode::Auto,
        );
        let speed_slice = &speed_plan.slices[&pid_a];
        let expected_speed: BTreeSet<JsName> =
            ["dg_guard", "dg_tiny", "dg_inner", "guard_drop_impl"]
                .into_iter()
                .map(JsName::from)
                .collect();
        assert_eq!(speed_slice.inline_imports, expected_speed);
        assert!(
            !speed_slice
                .imported_sole_callers
                .contains_key(&JsName::from("dg_guard")),
            "refs-sourced drop_glue import must not claim sole-caller ownership"
        );
        assert!(
            !speed_plan
                .sole_callers
                .contains_key(&JsName::from("dg_guard")),
            "refs-only drop_glue must not be marked as a sole direct-fn callee"
        );

        // 2. ReleaseSize: keeps tiny forwarding drop glue (`dg_tiny`, 64 B) while skipping the
        //    400 B cleanup guard drop glue (`dg_guard`) to avoid code-size bloat.
        let size_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reach,
            &Opts::for_profile(Profile::ReleaseSize),
            None,
            StrProvenanceMode::Auto,
        );
        assert_eq!(
            size_plan.slices[&pid_a].inline_imports,
            BTreeSet::from([JsName::from("dg_tiny")])
        );
    }

    #[test]
    fn stage1_cha_collects_wide_trait_without_overflow_and_skips_blind_pic_imports() {
        let trait_wide = DefinitionId {
            crate_id: 11,
            local_hash: 100,
        };
        let trait_narrow = DefinitionId {
            crate_id: 11,
            local_hash: 200,
        };

        let mut caller_thin = base_thin(80);
        caller_thin.flags = ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL;
        let mut caller = fn_item(
            "virt_caller",
            "crate_caller",
            "crate_caller::dispatch::call",
            &[
                "vt_w0", "vt_w1", "vt_w2", "vt_w3", "vt_w4", "vt_w5", "vt_n0", "vt_n1",
            ],
            b"virt_caller",
            Some(caller_thin),
        );
        caller.linkage = Linkage::exported(caller.name.clone());
        let pid_caller = partition_id_for(&caller);

        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        table.insert(caller.name.clone(), caller);

        for i in 0..6u128 {
            let m_name = format!("m_w{i}");
            let vt_name = format!("vt_w{i}");
            let m = fn_item(
                &m_name,
                "crate_impls",
                &format!("crate_impls::{m_name}"),
                &[],
                m_name.as_bytes(),
                Some(base_thin(32)),
            );
            let vt = vtable_item(
                &vt_name,
                "crate_impls",
                &format!("crate_impls::{vt_name}"),
                TypeId(300 + i),
                Some(trait_wide),
                &[&m_name],
                &[],
            );
            table.insert(m.name.clone(), m);
            table.insert(vt.name.clone(), vt);
        }
        for i in 0..2u128 {
            let m_name = format!("m_n{i}");
            let vt_name = format!("vt_n{i}");
            let m = fn_item(
                &m_name,
                "crate_impls",
                &format!("crate_impls::{m_name}"),
                &[],
                m_name.as_bytes(),
                Some(base_thin(32)),
            );
            let vt = vtable_item(
                &vt_name,
                "crate_impls",
                &format!("crate_impls::{vt_name}"),
                TypeId(400 + i),
                Some(trait_narrow),
                &[&m_name],
                &[],
            );
            table.insert(m.name.clone(), m);
            table.insert(vt.name.clone(), vt);
        }

        let reach: Vec<JsName> = table.keys().cloned().collect();
        let speed_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reach,
            &Opts::for_profile(Profile::ReleaseSpeed),
            None,
            StrProvenanceMode::Auto,
        );

        let (wide_vts, wide_complete) = speed_plan
            .cha_targets
            .get(&trait_wide)
            .and_then(ChaTargets::vtables)
            .expect("6-vtable trait must not overflow CHA collection");
        assert_eq!(wide_vts.len(), 6);
        assert!(wide_complete);

        let caller_slice = &speed_plan.slices[&pid_caller];
        assert_eq!(
            caller_slice.relevant_cha.get(&trait_wide),
            speed_plan.cha_targets.get(&trait_wide),
            "wide trait ChaTargets must propagate to relevant_cha for signature-filtered Stage 2 devirt"
        );
        assert!(
            caller_slice.inline_imports.contains(&JsName::from("m_n0"))
                && caller_slice.inline_imports.contains(&JsName::from("m_n1")),
            "narrow trait (<= MAX_PIC_TARGETS) methods should still be imported: {:?}",
            caller_slice.inline_imports
        );
        for i in 0..6 {
            let m_name = JsName::from(format!("m_w{i}"));
            assert!(
                !caller_slice.inline_imports.contains(&m_name),
                "wide trait (> MAX_PIC_TARGETS) method `{m_name}` must not be imported blindly: {:?}",
                caller_slice.inline_imports
            );
        }
    }
}
