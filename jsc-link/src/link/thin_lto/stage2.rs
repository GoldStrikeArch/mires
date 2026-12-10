//! Stage 2 ThinLTO partition runner, isolated per-partition Phase O, disk cache integration,
//! and Stage 3 splice.
//!
//! Each cache-miss partition executes its interprocedural Phase O passes (`type_id_fold`,
//! `prune_drops`, `prune_invoke`, `devirtualize`, `inline`, `projection`) strictly against its own
//! items, Stage 1 `inline_imports`, `relevant_cha`, and `local_only_callees` without observing
//! mutations from any sibling partition. This guarantees 100% bit-identical JS across cold vs.
//! warm incremental builds and across `RCGJS_THREADS=1` vs. `N`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::ops::Bound;
use std::sync::Arc;

use mires_jir_ssa::repr::{AbiRewritten, PreAbi, VerifiedFunc};
use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::item::AllocatorProvider;
use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::origin::OriginTable;
use rcgjs_object::jir::semantic::{
    AbiSignature, Body, BodySemantic, DefinitionId, FnBody, ItemId, Signature,
};
use rcgjs_object::jir::summary::{ItemClass, ItemSummary};
use rcgjs_object::jir::types::TypeId;
use rcgjs_object::object::ItemKind;

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::callgraph;
use crate::analysis::heap::HeapPlan;
use crate::analysis::type_escape::InternsKey;
use crate::diag::Sink;
use crate::item::{FlatZombie, ItemMap, JsName, LinkItem, LinkJir, Linkage};
use crate::link::partition::cache::{
    CachedItem, CachedPartition, CachedSynthesizedItem, PartitionCache, PARTITION_CACHE_SCHEMA,
};
use crate::link::partition::{
    self, active_cache_dir_for_thin_lto, decode_name_set, ensure_core_and_location_decoded,
    is_offered_item,
};
use crate::lower::bigint::BigIntNames;
use crate::lower::js::host::{DropGlueIndex, ItemIndex};
use crate::lower::js::unsize::VtableIndex;
use crate::opt::devirtualize::{DevirtStats, WorldClosure};
use crate::opt::inline::{InlineConfig, InlineStats, Metadata};
use crate::opt::pipeline::OPass;
use crate::opt::OptStats;
use crate::opts::{EcmaTarget, OptimizerPass, Opts};
use crate::plan::abi_flat::AbiPlan;
use crate::plan::ir_cost::estimate_inline_cost;
use crate::rt_helper::RtHelper;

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
    pub(crate) added_items: bool,
    pub(crate) byte_views: ByteViewPlan,
    pub(crate) heap: HeapPlan,
}

/// Read-only lowering parameters shared across `build_funcs` and Phase C in [`ThinLtoLowerer`].
pub(crate) struct ThinLtoLowerEnv<'a> {
    pub(crate) opts: &'a Opts,
    pub(crate) items: &'a ItemIndex,
    pub(crate) drop_glue: &'a DropGlueIndex,
    pub(crate) vtables: &'a VtableIndex,
    pub(crate) byte_views: ByteViewPlan,
    pub(crate) heap: &'a HeapPlan,
    pub(crate) fat_str: bool,
    pub(crate) track_panic_unwind: bool,
}

/// Inputs passed to [`ThinLtoLowerer::lower_miss_batch`] for all cache-miss offered items.
pub(crate) struct ThinLtoLowerBatchInput<'a> {
    pub(crate) dcx: &'a Sink,
    pub(crate) table: &'a mut BTreeMap<JsName, LinkItem>,
    pub(crate) defined: &'a mut BTreeSet<JsName>,
    pub(crate) live: &'a mut BTreeSet<JsName>,
    pub(crate) miss_offered: &'a [JsName],
    /// Disjoint per-partition item groups so speed local-coalescing recursion detection stays
    /// strictly partition-independent (cold == warm bit-identical JS).
    pub(crate) miss_partition_groups: &'a [Vec<JsName>],
    pub(crate) funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    pub(crate) env: ThinLtoLowerEnv<'a>,
    pub(crate) has_int_to_ptr: bool,
    pub(crate) bigint_names: Option<&'a BigIntNames>,
    pub(crate) bstr_const_items: Vec<LinkItem>,
    pub(crate) all_bigints: &'a mut BTreeSet<String>,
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
    pub(crate) added_items: bool,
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

/// Callback boundary implemented by `link/lane/driver.rs` so Stage 2 reuses the driver's exact
/// index builders, `build_funcs`, `prepare_opt_func`, `lower_one_item`, and `prepare_apply`
/// without duplicating driver lowering logic.
pub(crate) trait ThinLtoLowerer {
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
    zombies: Vec<FlatZombie>,
    refs_changed: bool,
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
}

fn str_range_from(prefix: &str) -> (Bound<&str>, Bound<&str>) {
    (Bound::Included(prefix), Bound::Unbounded)
}

struct HitSpliceState {
    outcomes: BTreeMap<JsName, ThinLtoItemOutcome>,
    all_bigints: BTreeSet<String>,
    hit_synth_names: BTreeSet<JsName>,
    hit_extra_refs: Vec<JsName>,
    miss_indices: Vec<usize>,
    witnesses_recorded: u64,
    added_items: bool,
}

struct PartitionPhaseOOutput {
    part_idx: usize,
    funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns: BTreeMap<JsName, Arc<Interns>>,
    origins: BTreeMap<JsName, OriginTable>,
    summaries: BTreeMap<JsName, ItemSummary>,
    inline_stats: InlineStats,
    devirt_stats: DevirtStats,
    dce_items: BTreeSet<JsName>,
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

    // Step 1: Stage 1 summary-only solve (zero body decoding).
    let bigint_names = crate::profile::time("thin_lto.bigint_alloc", || {
        if opts.link.ecma_target == EcmaTarget::Es2018 {
            BigIntNames::allocate(table, &[])
        } else {
            None
        }
    });
    let bigint_prefix = bigint_names.as_ref().map(BigIntNames::ok);
    let global_plan =
        partition::GlobalPlan::ThinLto(Box::new(super::stage1::solve_stage1_with_cgu(
            table,
            reachable,
            opts,
            bigint_prefix.as_deref(),
            cgu_map,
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

    let bstr_const_items = crate::profile::time("thin_lto.bstr_consts", || {
        prepare_bstr_const_items_fast(table, &initial_live, &mut extra_live, opts, plan.fat_str)
    });

    // Step 2: Parallel disk cache probe + hit splicing.
    let cache = active_cache_dir_for_thin_lto(opts).map(PartitionCache::new);
    let part_lookups = match &cache {
        Some(cache) => lookup_cached_partitions(cache, &partitions),
        None => (0..partitions.len()).map(|_| None).collect(),
    };
    let mut spliced = crate::profile::time("thin_lto.hit_splice", || {
        splice_hit_partitions(
            table,
            &initial_live,
            &mut extra_live,
            &partitions,
            part_lookups,
        )
    });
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

    if std::env::var_os("RCGJS_THIN_LTO_DEBUG").is_some_and(|v| !v.is_empty() && v != "0") {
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
    let (bstr_const_items_pending, miss_reachable) = if had_misses {
        let reachable_mut = run_thin_lto_misses(
            ThinLtoMissCtx {
                dcx,
                table,
                reachable,
                extra_reachable: &extra_reachable,
                extra_live: &extra_live,
                partitions: &partitions,
                plan: &plan,
                opts,
                runner,
                cache: cache.as_ref(),
                bigint_names: bigint_names.as_ref(),
            },
            bstr_const_items,
            extra_miss_offered,
            &mut spliced,
            &mut stats,
        );
        (Vec::new(), Some(reachable_mut))
    } else {
        (bstr_const_items, None)
    };

    // Step 4: Stage 3 splice (global ES2018 BigInts on 100%-hit runs, `bs$h*`, `i64_pair`, and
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
            bigint_names.as_ref(),
            &spliced.all_bigints,
            bstr_const_items_pending,
            &mut spliced.added_items,
        );
    });

    crate::profile::time("thin_lto.finish", || {
        if partitions.len() > 32 && crate::par::num_threads() > 1 {
            crate::par::for_each_mut(&mut partitions, |work| {
                work.offered_items.clear();
                work.slice.items.clear();
                work.slice.inline_imports.clear();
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
            added_items: spliced.added_items,
            byte_views,
            heap,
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
}

struct ThinLtoMissCtx<'a> {
    dcx: &'a Sink,
    table: &'a mut BTreeMap<JsName, LinkItem>,
    reachable: &'a [JsName],
    extra_reachable: &'a [JsName],
    extra_live: &'a HashSet<JsName>,
    partitions: &'a [PartitionWork],
    plan: &'a ThinLtoPlan,
    opts: &'a Opts,
    runner: &'a dyn ThinLtoLowerer,
    cache: Option<&'a PartitionCache>,
    bigint_names: Option<&'a BigIntNames>,
}

fn run_thin_lto_misses(
    ctx: ThinLtoMissCtx<'_>,
    bstr_const_items: Vec<LinkItem>,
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

    let mut reachable_mut: Vec<JsName> =
        Vec::with_capacity(reachable.len() + extra_reachable.len());
    reachable_mut.extend(reachable.iter().cloned());
    reachable_mut.extend(extra_reachable.iter().cloned());

    let (mut defined, mut live) = crate::profile::time("thin_lto.defined_live", || {
        materialize_defined_and_live(table, &reachable_mut, extra_live, &bstr_const_items)
    });

    // Step 3a: Minimal decode set for miss partitions + their imports/deps/CHA targets.
    let MissDecodeSet {
        miss_offered,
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
        )
    });

    // Build `VerifiedFunc<PreAbi>` for miss items + inline imports + CHA devirt targets.
    let mut build_names: BTreeSet<JsName> = miss_offered.iter().cloned().collect();
    build_names.extend(import_names.iter().cloned());
    build_names.extend(cha_target_methods.iter().cloned());
    let build_list: Vec<JsName> = build_names.into_iter().collect();

    let (item_index, drop_glue_index, vtable_index) =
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

    let env = ThinLtoLowerEnv {
        opts,
        items: &item_index,
        drop_glue: &drop_glue_index,
        vtables: &vtable_index,
        byte_views: plan.byte_views,
        heap: &plan.heap,
        fat_str: plan.fat_str,
        track_panic_unwind: plan.track_panic_unwind,
    };
    let built_funcs = crate::profile::time("thin_lto.build_funcs", || {
        runner.build_funcs(table, &build_list, &env)
    });

    let need_prune_invoke = opts.applies(OptimizerPass::AstDce)
        && OPass::Dce.enabled()
        && built_funcs
            .values()
            .any(|res| res.as_ref().is_ok_and(|func| func.has_invoke()));
    let has_custom_allocator = need_prune_invoke
        && table.values().any(|item| {
            matches!(
                item.allocator_provider,
                AllocatorProvider::Custom | AllocatorProvider::Conflict
            )
        });

    // Step 3b: Partition-independent Phase O across miss partitions.
    let phase_o_results = crate::profile::time("thin_lto.phase_o", || {
        run_miss_partitions_phase_o(
            table,
            &built_funcs,
            partitions,
            &spliced.miss_indices,
            plan,
            &env,
            has_custom_allocator,
        )
    });

    // Apply each miss partition's Phase O metadata updates strictly to its own disjoint items,
    // and collect the optimized `PreAbi` funcs.
    let mut final_pre_abi_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> =
        BTreeMap::new();
    let mut part_o_witnesses: BTreeMap<usize, (u32, u32)> = BTreeMap::new();
    for res in phase_o_results {
        part_o_witnesses.insert(res.part_idx, (res.witnesses_recorded, res.witnesses_failed));
        stats.witnesses_recorded += u64::from(res.witnesses_recorded);
        stats.witnesses_failed += u64::from(res.witnesses_failed);
        stats.inline_stats.merge(res.inline_stats);
        stats.devirt_stats.applied += res.devirt_stats.applied;
        stats.devirt_stats.items.extend(res.devirt_stats.items);
        stats.dce_items.extend(res.dce_items);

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
        final_pre_abi_funcs.extend(res.funcs);
    }
    // Include any uncached extra miss items (not owned by a regular miss partition).
    for name in &extra_miss_offered {
        if !final_pre_abi_funcs.contains_key(name) {
            if let Some(built) = built_funcs.get(name) {
                final_pre_abi_funcs.insert(name.clone(), built.clone());
            }
        }
    }
    drop(built_funcs);

    let rewritten_funcs = AbiPlan::default().rewrite_verified(final_pre_abi_funcs, table);

    let mut miss_partition_groups: Vec<Vec<JsName>> = spliced
        .miss_indices
        .iter()
        .map(|&idx| partitions[idx].offered_items.clone())
        .collect();
    if !extra_miss_offered.is_empty() {
        miss_partition_groups.push(extra_miss_offered);
    }

    // Step 3c: Partition-independent Phase C (LPT-sorted across all cores) + Stage 6/7 commit.
    let has_int_to_ptr = !plan.heap.typed_heap_enabled;
    let miss_out = crate::profile::time("thin_lto.phase_c", || {
        runner.lower_miss_batch(ThinLtoLowerBatchInput {
            dcx,
            table,
            defined: &mut defined,
            live: &mut live,
            miss_offered: &miss_offered,
            miss_partition_groups: &miss_partition_groups,
            funcs: rewritten_funcs,
            env: ThinLtoLowerEnv {
                opts,
                items: &item_index,
                drop_glue: &drop_glue_index,
                vtables: &vtable_index,
                byte_views: plan.byte_views,
                heap: &plan.heap,
                fat_str: plan.fat_str,
                track_panic_unwind: plan.track_panic_unwind,
            },
            has_int_to_ptr,
            bigint_names,
            bstr_const_items,
            all_bigints: &mut spliced.all_bigints,
        })
    });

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

    spliced.added_items |= miss_out.added_items;
    spliced.outcomes.extend(miss_out.outcomes);
    reachable_mut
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

fn prepare_bstr_const_items_fast(
    table: &mut BTreeMap<JsName, LinkItem>,
    initial_live: &HashSet<&str>,
    extra_live: &mut HashSet<JsName>,
    opts: &Opts,
    fat_str: bool,
) -> Vec<LinkItem> {
    let mut bstr_const_items = Vec::new();
    if fat_str || crate::lower::js::PassGroup::BstrOpt.is_disabled() {
        return bstr_const_items;
    }
    for (name, item) in table
        .range_mut::<str, _>(str_range_from("loc$h"))
        .take_while(|(name, _)| name.as_str().starts_with("loc$h"))
    {
        if item.kind == ItemKind::Const
            && (initial_live.contains(name.as_str()) || extra_live.contains(name))
        {
            if let Some(rewritten) =
                crate::link::hoist_consts::rewrite_bstr_location_const_item(&item.js)
            {
                item.js = rewritten;
            }
        }
    }
    for (name, item) in table
        .range::<str, _>(str_range_from("s$h"))
        .take_while(|(name, _)| name.as_str().starts_with("s$h"))
    {
        if item.kind == ItemKind::Const
            && (initial_live.contains(name.as_str()) || extra_live.contains(name))
        {
            if let Some(bs_item) =
                crate::link::hoist_consts::synthesize_bstr_const_item(name.as_str(), &item.js, opts)
            {
                if !table.contains_key(&bs_item.name) {
                    bstr_const_items.push(bs_item);
                }
            }
        }
    }
    for bs_item in &bstr_const_items {
        extra_live.insert(bs_item.name.clone());
    }
    bstr_const_items
}

fn materialize_defined_and_live(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    extra_live: &HashSet<JsName>,
    bstr_const_items: &[LinkItem],
) -> (BTreeSet<JsName>, BTreeSet<JsName>) {
    let mut defined: BTreeSet<JsName> = table.keys().cloned().collect();
    for bs_item in bstr_const_items {
        defined.insert(bs_item.name.clone());
    }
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
        hit_extra_refs: Vec::new(),
        miss_indices: Vec::new(),
        witnesses_recorded: 0,
        added_items: false,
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
) -> MissDecodeSet {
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
        let wave: Vec<JsName> = miss_offered[cursor..wave_end].to_vec();
        decode_name_set(dcx, table, &wave, opts);
        let mut s2_queue: VecDeque<JsName> = VecDeque::new();
        for name in &wave {
            let Some(item) = table.get(name) else {
                continue;
            };
            for dep in crate::link::collect_jir_link_dependencies(&item.jir) {
                if table.contains_key(&dep) && live.insert(dep.clone()) {
                    reachable.push(dep.clone());
                    s2_queue.push_back(dep);
                }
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
    //    vtables + their target methods.
    let mut import_names: BTreeSet<JsName> = BTreeSet::new();
    let mut cha_vtable_names: BTreeSet<JsName> = BTreeSet::new();
    let mut extra_to_decode: BTreeSet<JsName> = BTreeSet::new();

    for &idx in miss_indices {
        let slice = &partitions[idx].slice;
        for imp in &slice.inline_imports {
            if table.contains_key(imp) {
                import_names.insert(imp.clone());
                extra_to_decode.insert(imp.clone());
                if let Some(imp_item) = table.get(imp) {
                    for dep in &imp_item.refs {
                        if table.contains_key(dep) {
                            extra_to_decode.insert(dep.clone());
                        }
                    }
                }
            }
        }
        for dep in &slice.external_deps {
            if table.contains_key(dep) {
                extra_to_decode.insert(dep.clone());
            }
        }
        for vtable_name in slice.relevant_cha.values() {
            if table.contains_key(vtable_name) {
                cha_vtable_names.insert(vtable_name.clone());
                extra_to_decode.insert(vtable_name.clone());
            }
        }
    }
    for name in extra_miss_offered.iter() {
        if let Some(item) = table.get(name) {
            for dep in &item.refs {
                if table.contains_key(dep) {
                    extra_to_decode.insert(dep.clone());
                }
            }
        }
    }

    // Collect CHA method targets from S2 `ThinVtableFact` without waiting for vtable decoding.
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
                    if table.contains_key(method) {
                        cha_target_methods.insert(method.clone());
                        extra_to_decode.insert(method.clone());
                    }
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
                extra_to_decode.insert(name.clone());
            }
        }
    }

    extra_to_decode.retain(|n| !miss_set.contains(n));
    let extra_vec: Vec<JsName> = extra_to_decode.into_iter().collect();
    if !extra_vec.is_empty() {
        decode_name_set(dcx, table, &extra_vec, opts);
    }

    // Collect any semantic link dependencies revealed by decoded `inline_imports`.
    let mut imp_deps_queue: VecDeque<JsName> = VecDeque::new();
    for imp in &import_names {
        if let Some(item) = table.get(imp) {
            for dep in crate::link::collect_jir_link_dependencies(&item.jir) {
                if table.contains_key(&dep) && live.insert(dep.clone()) {
                    reachable.push(dep.clone());
                    imp_deps_queue.push_back(dep);
                }
            }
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

fn run_miss_partitions_phase_o(
    table: &BTreeMap<JsName, LinkItem>,
    built_funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    partitions: &[PartitionWork],
    miss_indices: &[usize],
    plan: &ThinLtoPlan,
    env: &ThinLtoLowerEnv<'_>,
    has_custom_allocator: bool,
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
        )
    });
    results.sort_by_key(|r| r.part_idx);
    results
}

fn run_one_partition_phase_o(
    part_idx: usize,
    work: &PartitionWork,
    table: &BTreeMap<JsName, LinkItem>,
    built_funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    plan: &ThinLtoPlan,
    env: &ThinLtoLowerEnv<'_>,
    has_custom_allocator: bool,
) -> PartitionPhaseOOutput {
    let slice = &work.slice;
    let mut own_fn_set: BTreeSet<JsName> = BTreeSet::new();
    let mut part_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    for name in &work.offered_items {
        if let Some(res) = built_funcs.get(name) {
            if res.is_ok() {
                own_fn_set.insert(name.clone());
            }
            part_funcs.insert(name.clone(), res.clone());
        }
    }
    if own_fn_set.is_empty() {
        return PartitionPhaseOOutput {
            part_idx,
            funcs: part_funcs,
            interns: BTreeMap::new(),
            origins: BTreeMap::new(),
            summaries: BTreeMap::new(),
            inline_stats: InlineStats::default(),
            devirt_stats: DevirtStats::default(),
            dce_items: BTreeSet::new(),
            witnesses_recorded: 0,
            witnesses_failed: 0,
        };
    }

    let mut import_fn_set: BTreeSet<JsName> = BTreeSet::new();
    for imp in &slice.inline_imports {
        if own_fn_set.contains(imp) {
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

    let run_ast_dce = env.opts.applies(OptimizerPass::AstDce);
    let run_inline = run_ast_dce && OPass::Inline.enabled();
    let run_devirt = run_ast_dce && OPass::Devirt.enabled();
    let run_dce = run_ast_dce && OPass::Dce.enabled();

    // 2. Partition-local no-op drop-glue pruning under active `native_string` / `native_vec` /
    //    `typed_heap` flags (depends strictly on `part_funcs` and `plan.heap`).
    if run_dce {
        let pruned_drops = crate::opt::prune_drops::run(table, &mut part_funcs, &plan.heap);
        for name in pruned_drops {
            if own_fn_set.contains(&name) {
                dce_items.insert(name);
            }
        }
    }

    // 3. Pre-inline `prune_invoke` with conservative open-world sentinels.
    if run_dce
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
            &env.opts.link.roots,
        );
        witnesses_recorded += pruned.witnesses_recorded;
        witnesses_failed += pruned.witnesses_failed;
    }

    // 4. Pre-inline `devirtualize::run_with_world` using Stage 1 `slice.relevant_cha`.
    if run_devirt {
        let pre_devirt = run_partition_devirt(
            slice,
            &own_fn_set,
            &part_scope,
            table,
            built_funcs,
            env.vtables,
            &mut part_funcs,
            &mut part_interns,
        );
        devirt_stats.applied += pre_devirt.applied;
        devirt_stats.items.extend(pre_devirt.items);
    }

    // 5. Partition-local cost-guided inlining (`eligible_callers = Some(own_fn_set)`,
    //    `sole_referrer` restricted to `slice.local_only_callees`, `estimate_inline_cost`).
    if run_inline {
        let round_inline = run_partition_inline(
            slice,
            &own_fn_set,
            &part_scope,
            table,
            env,
            &mut part_funcs,
            &mut part_interns,
            &mut part_origins,
            &mut part_summaries,
        );
        witnesses_recorded += round_inline.witnesses_recorded;
        witnesses_failed += round_inline.witnesses_failed;
        inline_stats.merge(round_inline);
    }

    // 6. Post-inline `devirtualize` (inlining can expose concrete unsizing casts / fn pointers).
    if run_devirt && inline_stats.applied > 0 {
        let post_devirt = run_partition_devirt(
            slice,
            &own_fn_set,
            &part_scope,
            table,
            built_funcs,
            env.vtables,
            &mut part_funcs,
            &mut part_interns,
        );
        devirt_stats.applied += post_devirt.applied;
        devirt_stats.items.extend(post_devirt.items);
    }

    // 7. Post-inline `prune_invoke` and `projection` (still seeing `import_fn_set` for empty
    //    unwind callees and forwarded aggregate contracts), then discard `import_fn_set`.
    if run_dce {
        if (inline_stats.applied > 0 || devirt_stats.applied > 0)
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
                &env.opts.link.roots,
            );
            witnesses_recorded += pruned.witnesses_recorded;
            witnesses_failed += pruned.witnesses_failed;
        }
        let interns_map = build_part_interns_map(&part_scope, table, &part_interns);
        let projection = crate::opt::projection::run(&mut part_funcs, &interns_map);
        for name in projection.items {
            if own_fn_set.contains(&name) {
                dce_items.insert(name);
            }
        }
    }

    // Discard read-only `inline_imports` clones: retain ONLY this partition's own offered items.
    let offered_set: BTreeSet<&JsName> = work.offered_items.iter().collect();
    part_funcs.retain(|name, _| offered_set.contains(name));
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
                refs: BTreeSet::from([JsName::new(RtHelper::JsPanicError.js_name().to_owned())]),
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

/// Runs `devirtualize::run_with_world` strictly on `own_fn_set` using `slice.relevant_cha`,
/// temporarily exposing CHA target method signatures and removing non-scope methods immediately
/// afterwards so downstream inlining never touches targets outside `slice.inline_imports`.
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

    // Include decoded vtables from `slice.items`, `slice.external_deps`, and `slice.relevant_cha`.
    for vname in slice
        .items
        .iter()
        .chain(slice.external_deps.iter())
        .chain(slice.relevant_cha.values())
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

    // Temporarily expose CHA vtable method `Func`s (for signature alignment checks only) and
    // record which ones are outside `part_scope` so we remove them immediately after devirt.
    let mut temp_cha_targets: Vec<JsName> = Vec::new();
    for vtable_name in slice.relevant_cha.values() {
        let Some(vtable_item) = devirt_items.get(vtable_name) else {
            continue;
        };
        let Some(vtable_body) = vtable_item.jir.body().and_then(Body::as_vtable) else {
            continue;
        };
        let Some(vtable_interns) = vtable_item.jir.interns() else {
            continue;
        };
        let mut method_names: Vec<JsName> = Vec::new();
        for method in &vtable_body.methods {
            if let rcgjs_object::jir::semantic::VtableMethod::Method(target) = method {
                if let Some(sym) = vtable_interns.str(target.link_name) {
                    method_names.push(JsName::new(sym.to_owned()));
                }
            }
        }
        for method_name in method_names {
            if !devirt_items.contains_key(&method_name) {
                if let Some(item) = table.get(&method_name) {
                    devirt_items.insert(
                        method_name.clone(),
                        light_interns_shell(item, part_interns.get(&method_name)),
                    );
                }
            }
            if !part_funcs.contains_key(&method_name) {
                if let Some(Ok(func)) = built_funcs.get(&method_name) {
                    part_funcs.insert(method_name.clone(), Ok(func.clone()));
                    temp_cha_targets.push(method_name);
                }
            }
        }
    }

    let world = WorldClosure::from_cha_vtables(slice.relevant_cha.clone());
    let stats = crate::opt::devirtualize::run_with_world(
        part_funcs,
        &mut devirt_items,
        vtables,
        &world,
        Some(own_fn_set),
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

#[expect(
    clippy::too_many_arguments,
    reason = "runs isolated partition inlining with local metadata overlays and analytical sizing"
)]
fn run_partition_inline(
    slice: &ThinLtoPartitionSlice,
    own_fn_set: &BTreeSet<JsName>,
    part_scope: &BTreeSet<JsName>,
    table: &BTreeMap<JsName, LinkItem>,
    env: &ThinLtoLowerEnv<'_>,
    part_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    part_interns: &mut BTreeMap<JsName, Arc<Interns>>,
    part_origins: &mut BTreeMap<JsName, OriginTable>,
    part_summaries: &mut BTreeMap<JsName, ItemSummary>,
) -> InlineStats {
    let empty_renames: BTreeMap<String, String> = BTreeMap::new();
    let opts = env.opts;

    let (graph, sizes, own_refs) = {
        let interns_map = build_part_interns_map(part_scope, table, part_interns);
        let graph = callgraph::build(part_funcs, &interns_map);
        let mut sizes: BTreeMap<JsName, u64> = BTreeMap::new();
        let mut own_refs: BTreeMap<JsName, BTreeSet<JsName>> = BTreeMap::new();
        for (name, res) in part_funcs.iter() {
            let (Ok(func), Some(&interns)) = (res, interns_map.get(name)) else {
                continue;
            };
            let (bytes, refs) = estimate_inline_cost(func.as_func(), interns, &empty_renames, opts);
            sizes.insert(name.clone(), bytes);
            if own_fn_set.contains(name) {
                own_refs.insert(name.clone(), refs);
            }
        }
        (graph, sizes, own_refs)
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

    // Sole-referrer map restricted strictly to `slice.local_only_callees` (hashed in `full_key`).
    let mut local_referrers: BTreeMap<JsName, Option<JsName>> = BTreeMap::new();
    if !slice.local_only_callees.is_empty() {
        for item_name in &slice.items {
            let refs_iter: Box<dyn Iterator<Item = &JsName>> =
                if let Some(refs) = own_refs.get(item_name) {
                    Box::new(refs.iter())
                } else if let Some(item) = table.get(item_name) {
                    Box::new(item.refs.iter())
                } else {
                    continue;
                };
            for target in refs_iter {
                if target == item_name || !slice.local_only_callees.contains(target) {
                    continue;
                }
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
        }
    }

    let sole = |callee: &JsName, caller: &JsName| -> bool {
        slice.local_only_callees.contains(callee)
            && local_referrers.get(callee).and_then(Option::as_ref) == Some(caller)
    };
    let zombie_free = |name: &JsName| table.get(name).is_some_and(|item| item.zombies.is_empty());

    let (stats, own_universe_keys, shared_interns, owned_origins, owned_summaries) = {
        let mut metadata: BTreeMap<JsName, Metadata<'_>> = BTreeMap::new();
        let mut own_universe_keys: Vec<(JsName, usize)> = Vec::with_capacity(own_fn_set.len());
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
            if own_fn_set.contains(name) {
                own_universe_keys.push((name.clone(), InternsKey::of(interns).as_usize()));
            }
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

        let measure_imported = |name: &JsName, func: &VerifiedFunc<PreAbi>, meta: &Metadata<'_>| {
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
                profile: opts.link.profile,
                call_retargets: None,
                fat_str: env.fat_str,
            },
            Some(own_fn_set.clone()),
        );

        let mut owned_origins: Vec<(JsName, OriginTable)> = Vec::new();
        let mut owned_summaries: Vec<(JsName, ItemSummary)> = Vec::new();
        for (name, meta) in metadata {
            if !own_fn_set.contains(&name) {
                continue;
            }
            if let Some(Cow::Owned(origins)) = meta.origins {
                owned_origins.push((name.clone(), origins));
            }
            if let Some(Cow::Owned(summary)) = meta.summary {
                owned_summaries.push((name, summary));
            }
        }
        (
            stats,
            own_universe_keys,
            shared_interns,
            owned_origins,
            owned_summaries,
        )
    };

    for (name, uk) in own_universe_keys {
        if let Some(shared) = shared_interns.get(&uk) {
            part_interns.insert(name, Arc::clone(shared));
        }
    }
    for (name, origins) in owned_origins {
        part_origins.insert(name, origins);
    }
    for (name, summary) in owned_summaries {
        part_summaries.insert(name, summary);
    }

    stats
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
        let declined_any = work.offered_items.iter().any(|name| {
            miss_out.declined_items.contains(name) || !miss_out.cached_items.contains_key(name)
        });
        if declined_any {
            continue;
        }

        let (o_rec, o_fail) = part_o_witnesses.get(&idx).copied().unwrap_or((0, 0));
        let mut part_witnesses_recorded = o_rec;
        let mut part_witnesses_failed = o_fail;
        for name in &work.offered_items {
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
    reason = "installs global BigInt, bstr, and i64_pair helpers and decodes facade metadata"
)]
fn splice_stage3(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    had_misses: bool,
    bigint_names: Option<&BigIntNames>,
    all_bigints: &BTreeSet<String>,
    bstr_const_items_pending: Vec<LinkItem>,
    added_items: &mut bool,
) {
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
                                "rustc_codegen_js: the BigInt constant hoist allocated the \
                                 name `{}`, which the program already defines; this is a \
                                 compiler bug, please report it",
                                slot.key().as_str()
                            ));
                        }
                    }
                }
            }
        }
        for bs_item in bstr_const_items_pending {
            if let std::collections::btree_map::Entry::Vacant(slot) =
                table.entry(bs_item.name.clone())
            {
                slot.insert(bs_item);
                *added_items = true;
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

    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::{
        read_object, write_object, ItemKind, JirItem, JsName, LinkItem, Linkage, ObjectIdentity,
    };
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::origin::{CallerLocation, Origin, OriginId, OriginKind, OriginTable};
    use rcgjs_object::jir::semantic::{
        AbiSignature, BasicBlock, BinaryOp, BlockId, Body, BodySemantic, Call, CallSemantic,
        Callee, Constant, DefinitionId, DirectItemRef, FnBody, InlineHint, ItemId, Local, LocalId,
        LocalRole, Operand, OperandKind, Place, Rvalue, Signature, Statement, StatementKind,
        Terminator, Unwind,
    };
    use rcgjs_object::jir::types::{
        IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
    };
    use rcgjs_object::opts::{Opts, Profile, RawOpts};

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

    fn make_origins(item_path: rcgjs_object::jir::interns::StrId, body: &Body) -> OriginTable {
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
        let js_item = rcgjs_object::item::JsItem::new_jir(
            JsName::new(sym.to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            linkage,
            debug_path.to_owned(),
            rcgjs_object::item::JsItemPayload::encoded(JirItem { body, origins }),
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
        let js_item = rcgjs_object::item::JsItem::new_jir(
            JsName::new("app_entry".to_owned()),
            ItemKind::Fn,
            BTreeSet::from([
                JsName::new(math_sym.to_owned()),
                JsName::new(util_sym.to_owned()),
            ]),
            Vec::new(),
            Linkage::exported(JsName::new("app_entry".to_owned())),
            "crate_app::main::entry".to_owned(),
            rcgjs_object::item::JsItemPayload::encoded(JirItem { body, origins }),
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
        let js_item = rcgjs_object::item::JsItem::new_jir(
            JsName::new(sym.to_owned()),
            ItemKind::Fn,
            BTreeSet::from([JsName::new(callee_sym.to_owned())]),
            Vec::new(),
            Linkage::exported(JsName::new(sym.to_owned())),
            debug_path.to_owned(),
            rcgjs_object::item::JsItemPayload::encoded(JirItem { body, origins }),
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
        raw.runtime = rcgjs_object::opts::RuntimeMode::None;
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
                .expect("rcgjs object");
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
        let warm_run = crate::link::lane::run(&dcx, &mut warm_table, &warm_reach, &warm_opts);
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
        let edit_run = crate::link::lane::run(&dcx2, &mut edit_table, &edit_reach, &warm_opts);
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
        let js_item = rcgjs_object::item::JsItem::new_jir(
            JsName::new("big_entry".to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(JsName::new("big_entry".to_owned())),
            "crate_big::math::add_big".to_owned(),
            rcgjs_object::item::JsItemPayload::encoded(JirItem { body, origins }),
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

        let link_to = |out_name: &str, cdir: Option<PathBuf>| -> String {
            let out_js = dir.join(out_name);
            let manifest = Manifest {
                version: MANIFEST_VERSION,
                crate_name: "crate_big".to_owned(),
                objects: vec![big_o.clone(), sib_o.clone()],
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
        let warm_v2_js = link_to("warm_v2.js", Some(cache_dir));
        let cold_v2_js = link_to("cold_v2.js", Some(dir.join("fresh_v2")));
        assert_eq!(
            warm_v2_js, cold_v2_js,
            "ES2018 BigInt warm HIT + sibling MISS != fresh cold v2"
        );

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }
}
