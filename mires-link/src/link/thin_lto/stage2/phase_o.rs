//! Isolated per-partition Phase O optimization passes (`type_id_fold`, `prune_drops`,
//! `prune_invoke`, `devirtualize`, `inline`, `projection`).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use mires_jir_ssa::repr::{Func, OpKind, PreAbi, RBlockId, RCallee, VerifiedFunc};
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::item::AllocatorProvider;
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::OriginTable;
use mires_object::jir::semantic::{
    AbiSignature, Body, BodySemantic, DefinitionId, FnBody, ItemId, Signature,
};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::TypeId;
use mires_object::object::ItemKind;

use crate::analysis::callgraph;
use crate::item::{ItemMap, JsName, LinkItem, LinkJir, Linkage};
use crate::jir::decline::Decline;
use crate::link::partition::{self, PartIdx};
use crate::opt::devirtualize::{DevirtConfig, DevirtStats, WorldClosure};
use crate::opt::inline::{InlineConfig, InlineStats, Metadata};
use crate::opt::pass_config::PassConfig;
use crate::plan::ir_cost::estimate_inline_cost;
use crate::ptr_key::InternsKey;
use crate::rt_helper::ShimHelper;

use super::super::stage1::{ThinLtoPartitionSlice, ThinLtoPlan};
use super::{PartitionWork, PreAbiFuncMap, ThinLtoLowerEnv};

pub(super) struct PartitionPreAbi {
    pub(super) part_idx: PartIdx,
    pub(super) funcs: PreAbiFuncMap,
}

pub(super) struct PartitionPhaseOOutput {
    pub(super) part_idx: PartIdx,
    pub(super) funcs: PreAbiFuncMap,
    pub(super) interns: BTreeMap<JsName, Arc<Interns>>,
    pub(super) origins: BTreeMap<JsName, OriginTable>,
    pub(super) summaries: BTreeMap<JsName, ItemSummary>,
    pub(super) inline_stats: InlineStats,
    pub(super) devirt_stats: DevirtStats,
    pub(super) dce_items: BTreeSet<JsName>,
    pub(super) fmt_touched: BTreeSet<JsName>,
    pub(super) witnesses_recorded: u32,
    pub(super) witnesses_failed: u32,
}

// -------------------------------------------------------------------------------------------
// Step 3b: Partition-independent parallel Phase O
// -------------------------------------------------------------------------------------------

pub(super) struct PhaseOConfig<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) built_funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    pub(super) plan: &'a ThinLtoPlan,
    pub(super) env: &'a ThinLtoLowerEnv<'a>,
    pub(super) has_custom_allocator: bool,
    pub(super) skip_repr_bodies: &'a BTreeSet<JsName>,
    pub(super) run_partition_fmt_kernel: bool,
}

struct PartitionPhaseOState {
    own_fn_set: BTreeSet<JsName>,
    part_scope: BTreeSet<JsName>,
    funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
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

impl PartitionPhaseOState {
    fn any_own_invoke(&self) -> bool {
        self.own_fn_set.iter().any(|n| {
            self.funcs
                .get(n)
                .and_then(|r| r.as_ref().ok())
                .is_some_and(|f| f.has_invoke())
        })
    }

    fn part_scope_uses_type_id(&self, table: &BTreeMap<JsName, LinkItem>) -> bool {
        self.part_scope.iter().any(|name| {
            let thin_has_tid = table
                .get(name)
                .and_then(|it| it.jir.summary())
                .and_then(|s| s.thin())
                .is_some_and(|t| {
                    t.flags
                        .contains(crate::jir::summary::ThinFlags::HAS_TYPE_ID)
                });
            thin_has_tid
                || self
                    .funcs
                    .get(name)
                    .and_then(|r| r.as_ref().ok())
                    .zip(
                        self.interns
                            .get(name)
                            .map(Arc::as_ref)
                            .or_else(|| table.get(name).and_then(|it| it.jir.interns())),
                    )
                    .is_some_and(|(func, interns)| partition::func_uses_type_id(func, interns))
        })
    }

    /// Runs `type_id_fold` with whole-program live vtable metadata and copy-on-write `self.interns`
    /// so cross-CGU `dyn core::any::Any::type_id == TypeId::of::<T>()` comparisons fold to
    /// `OpKind::VtableEq` even when `vt_T` is an undecoded `ThinSummaryKind::Vtable` or not yet
    /// interned in the caller's string table.
    ///
    /// Runs strictly AFTER `prune_drops` (which verifies against immutable `table` interns).
    fn run_partition_type_id_vtable_fold(&mut self, cfg: &PhaseOConfig<'_>) -> bool {
        if !self.part_scope_uses_type_id(cfg.table) {
            return false;
        }
        let live_vtables: BTreeSet<JsName> = cfg
            .env
            .vtables
            .values()
            .map(|name| JsName::new(name.clone()))
            .collect();
        let may_split_fstr_vtables = cfg.plan.fat_str()
            || cfg.plan.b1_plan.passes().is_some_and(
                crate::link::thin_lto::stage1::WholeProgramB1Passes::may_run_fat_region,
            )
            || cfg.plan.str_prov.is_fat_decoupled();
        let touched = crate::opt::type_id_fold::fold_const_type_id_branches_with_interns(
            cfg.table,
            &self.part_scope,
            &mut self.interns,
            &mut self.funcs,
            crate::opt::type_id_fold::AnyVtableFoldConfig {
                may_split_fstr_vtables,
                live_vtables: Some(&live_vtables),
                items: Some(cfg.env.items),
            },
        );
        let mut own_changed = false;
        for name in touched {
            if self.own_fn_set.contains(&name) {
                self.dce_items.insert(name);
                own_changed = true;
            }
        }
        own_changed
    }

    fn run_pre_inline_passes(
        &mut self,
        slice: &ThinLtoPartitionSlice,
        cfg: &PhaseOConfig<'_>,
        passes: &PassConfig,
        devirt_config: DevirtConfig,
        speed_profile: bool,
    ) {
        let table = cfg.table;
        let plan = cfg.plan;
        let env = cfg.env;
        let run_inline = passes.inline();
        let run_devirt = passes.devirt();
        let run_dce = passes.ssa_dce();

        // 1. Partition-local `type_id_fold` (always-on soundness floor, scoped strictly to `part_scope`).
        //    Runs without mutating `self.interns` before `prune_drops` (which verifies against `table` interns).
        if self.part_scope_uses_type_id(table) {
            crate::opt::type_id_fold::fold_const_type_id_branches(
                table,
                &self.part_scope,
                &mut self.funcs,
            );
        }

        // 2. Partition-local no-op drop-glue pruning under active `native_string` / `native_vec` /
        //    `typed_heap` flags (depends strictly on `self.funcs` and `env.heap`).
        //    When Stage 1 needed exact Tier-A isolation (`plan.heap_iso_override.is_some()`), Stage 1
        //    facts do not record per-type `vec_from_raw_disqualified_types`; fail closed here and let
        //    whole-program `run_whole_program_post_o_refresh` prune with the exact post-O `HeapPlan`.
        if run_dce {
            let prune_heap = if plan.heap_iso_override.is_some()
                && (env.heap.native_vec_enabled() || env.heap.has_typed_heap())
            {
                Cow::Owned(env.heap.without_typed_heap_or_native_vec())
            } else {
                Cow::Borrowed(env.heap)
            };
            let noop_dyn_drops = crate::opt::devirtualize::WorldClosure::from_cha_targets(
                slice.relevant_cha.clone(),
            )
            .noop_dyn_drop_traits(table);
            let pruned_drops = crate::opt::prune_drops::run_with_extra_noops_rcfree_and_dyn_noops(
                table,
                &mut self.funcs,
                prune_heap.as_ref(),
                &BTreeSet::new(),
                &BTreeSet::new(),
                &noop_dyn_drops,
            );
            for name in pruned_drops {
                if self.own_fn_set.contains(&name) {
                    self.dce_items.insert(name);
                }
            }
        }

        // 2b. Cross-CGU `Any::type_id` -> `OpKind::VtableEq` folding with whole-program live
        //     vtable summaries and copy-on-write `self.interns` (every subsequent pass reads
        //     `self.interns`).
        if env.opts.is_optimized() {
            let _ = self.run_partition_type_id_vtable_fold(cfg);
        }

        // 3. Pre-inline `prune_invoke` and single-threaded atomic `Ordering` switch collapse on
        //    `part_scope` (matching monolithic `o_group.rs` so imported `Arc`/`Weak` helpers shrink
        //    before inlining into `own_fn_set`).
        if run_dce {
            if self.any_own_invoke() {
                let pruned = run_partition_prune_invoke(
                    table,
                    &self.part_scope,
                    &self.interns,
                    &mut self.funcs,
                    plan.track_panic_unwind(),
                    cfg.has_custom_allocator,
                    env.opts.roots(),
                );
                self.witnesses_recorded += pruned.witnesses_recorded;
                self.witnesses_failed += pruned.witnesses_failed;
            }
            if env.opts.is_optimized() {
                let (atomic_modified, rec, fail) = run_partition_pre_atomic_switch_collapse(
                    &self.part_scope,
                    table,
                    &self.interns,
                    &mut self.funcs,
                );
                self.witnesses_recorded += rec;
                self.witnesses_failed += fail;
                for name in atomic_modified {
                    if self.own_fn_set.contains(&name) {
                        self.dce_items.insert(name);
                    }
                }
                if run_inline {
                    let (simplified, rec, fail) =
                        run_partition_pre_simplify_compact_inline_always_wrappers(
                            &self.part_scope,
                            table,
                            &self.interns,
                            &mut self.funcs,
                        );
                    self.witnesses_recorded += rec;
                    self.witnesses_failed += fail;
                    for name in simplified {
                        if self.own_fn_set.contains(&name) {
                            self.dce_items.insert(name);
                        }
                    }
                }
            }
        }

        // 4. Pre-inline `devirtualize::run_with_world_and_config` using Stage 1 `slice.relevant_cha`,
        //    followed by pre-inline `drop_inline` (matching monolithic `o_group.rs`).
        if run_devirt {
            let pre_devirt = run_partition_devirt(slice, cfg, devirt_config, self);
            self.devirt_stats.applied += pre_devirt.applied;
            self.devirt_stats.items.extend(pre_devirt.items);
            self.witnesses_recorded += pre_devirt.witnesses_recorded;
            self.witnesses_failed += pre_devirt.witnesses_failed;
        }
        if run_inline && env.opts.is_optimized() {
            let drop_inlined = crate::opt::drop_inline::run_with_interns(
                table,
                &mut self.interns,
                &mut self.funcs,
                Some(&self.own_fn_set),
                speed_profile,
            );
            self.dce_items.extend(drop_inlined);
        }
    }

    fn run_inline_devirt_rounds(
        &mut self,
        slice: &ThinLtoPartitionSlice,
        cfg: &PhaseOConfig<'_>,
        passes: &PassConfig,
        devirt_config: DevirtConfig,
        speed_profile: bool,
    ) {
        let table = cfg.table;
        let plan = cfg.plan;
        let env = cfg.env;
        let run_inline = passes.inline();
        let run_devirt = passes.devirt();
        let run_dce = passes.ssa_dce();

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
                let round_inline = run_partition_inline(slice, cfg, inline_fat_str, self);
                self.witnesses_recorded += round_inline.witnesses_recorded;
                self.witnesses_failed += round_inline.witnesses_failed;
                let applied = round_inline.applied;
                self.inline_stats.merge(round_inline);
                applied
            } else {
                0
            };

            // Fold any `Any::type_id == TypeId::of::<T>()` pairs exposed by inlining
            // `Any::is` / `Any::downcast_ref` / `TypeId::of`.
            let post_inline_tid_folded = if env.opts.is_optimized() && round_inline_applied > 0 {
                self.run_partition_type_id_vtable_fold(cfg)
            } else {
                false
            };

            let mut pruned_post_inline = post_inline_tid_folded;
            if run_dce
                && (round_inline_applied > 0 || (round == 0 && self.devirt_stats.applied > 0))
                && self.any_own_invoke()
            {
                let pruned = run_partition_prune_invoke(
                    table,
                    &self.part_scope,
                    &self.interns,
                    &mut self.funcs,
                    plan.track_panic_unwind(),
                    cfg.has_custom_allocator,
                    env.opts.roots(),
                );
                self.witnesses_recorded += pruned.witnesses_recorded;
                self.witnesses_failed += pruned.witnesses_failed;
                pruned_post_inline |= pruned.modified > 0;
            }

            let mut round_devirt_applied = 0u32;
            if run_devirt && round_inline_applied > 0 {
                let post_devirt = run_partition_devirt(slice, cfg, devirt_config, self);
                round_devirt_applied = post_devirt.applied;
                self.devirt_stats.applied += post_devirt.applied;
                self.devirt_stats.items.extend(post_devirt.items);
                self.witnesses_recorded += post_devirt.witnesses_recorded;
                self.witnesses_failed += post_devirt.witnesses_failed;
            }

            let mut post_drop_inlined = false;
            if run_inline
                && env.opts.is_optimized()
                && (round_inline_applied > 0 || round_devirt_applied > 0)
            {
                let drop_inlined = crate::opt::drop_inline::run_with_interns(
                    table,
                    &mut self.interns,
                    &mut self.funcs,
                    Some(&self.own_fn_set),
                    speed_profile,
                );
                if !drop_inlined.is_empty() {
                    post_drop_inlined = true;
                    self.dce_items.extend(drop_inlined);
                }
            }

            if run_dce {
                let interns_map = build_part_interns_map(&self.part_scope, table, &self.interns);
                let projection = crate::opt::projection::run(&mut self.funcs, &interns_map);
                for name in projection.items {
                    if self.own_fn_set.contains(&name) {
                        self.dce_items.insert(name);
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
    }

    fn run_post_inline_passes(&mut self, cfg: &PhaseOConfig<'_>, run_dce: bool) {
        // 8. Partition-local `fmt_kernel` (under `native_string_enabled && !fat_str`; when
        //    whole-program `FatStrRegion` is active, `fmt_kernel` runs after `compute_fat_region` so
        //    only `!R` items are committed).
        if cfg.run_partition_fmt_kernel {
            self.fmt_touched =
                crate::lower::semantic_ops::fmt_kernel::commit_universal_native_string_sites_with_interns(
                    cfg.table,
                    &mut self.funcs,
                    &self.own_fn_set,
                    cfg.skip_repr_bodies,
                    cfg.env.items,
                    &self.interns,
                );
            if !self.fmt_touched.is_empty() && run_dce {
                let pruned = run_partition_prune_invoke(
                    cfg.table,
                    &self.part_scope,
                    &self.interns,
                    &mut self.funcs,
                    cfg.plan.track_panic_unwind(),
                    cfg.has_custom_allocator,
                    cfg.env.opts.roots(),
                );
                self.witnesses_recorded += pruned.witnesses_recorded;
                self.witnesses_failed += pruned.witnesses_failed;
            }
        }

        // 9. Partition-local recursive `Box<T>` drop-glue loopification and self-tail-call elimination.
        let mut empty_repr = BTreeMap::new();
        let _ = crate::opt::tail_call::eliminate_recursive_drop_glue_with_overrides(
            cfg.table,
            &mut self.funcs,
            &mut empty_repr,
            &mut self.interns,
            Some(&self.own_fn_set),
            crate::opt::tail_call::DropGlueTcoOptions {
                has_custom_allocator: cfg.has_custom_allocator,
                allow_cross_universe: true,
            },
        );
        let _ = crate::opt::tail_call::run_self_tail_calls(
            cfg.table,
            &mut self.funcs,
            Some(&self.interns),
            Some(&self.own_fn_set),
        );
    }
}

pub(super) fn run_miss_partitions_phase_o(
    partitions: &IndexVec<PartIdx, PartitionWork>,
    miss_indices: &[PartIdx],
    cfg: &PhaseOConfig<'_>,
) -> Vec<PartitionPhaseOOutput> {
    if miss_indices.is_empty() {
        return Vec::new();
    }
    // Single-miss warm edit: run directly on the caller thread so `opt::inline`'s internal DAG
    // worker pool can saturate all cores inside that single partition.
    if miss_indices.len() == 1 || crate::par::num_threads() <= 1 {
        return miss_indices
            .iter()
            .map(|&part_idx| run_one_partition_phase_o(part_idx, &partitions[part_idx], cfg))
            .collect();
    }

    // Multi-partition cold/broad rebuild: sort heaviest-first (LPT) across partitions so
    // work-stealing avoids tail-straggler stalls while preserving exact deterministic output.
    let mut ordered: Vec<(PartIdx, usize)> = miss_indices
        .iter()
        .map(|&part_idx| {
            let weight: usize = partitions[part_idx]
                .offered_items
                .iter()
                .map(|name| {
                    cfg.built_funcs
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
        run_one_partition_phase_o(part_idx, &partitions[part_idx], cfg)
    });
    results.sort_by_key(|r| r.part_idx);
    results
}

fn run_one_partition_phase_o(
    part_idx: PartIdx,
    work: &PartitionWork,
    cfg: &PhaseOConfig<'_>,
) -> PartitionPhaseOOutput {
    let slice = &work.slice;
    let mut own_fn_set: BTreeSet<JsName> = BTreeSet::new();
    let mut part_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut excluded_repr_funcs: PreAbiFuncMap = BTreeMap::new();
    for name in &work.offered_items {
        if let Some(res) = cfg.built_funcs.get(name) {
            if cfg.skip_repr_bodies.contains(name) {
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

    let mut part_scope: BTreeSet<JsName> = own_fn_set.clone();
    for imp in &slice.inline_imports {
        if own_fn_set.contains(imp) || cfg.skip_repr_bodies.contains(imp) {
            continue;
        }
        if let Some(Ok(func)) = cfg.built_funcs.get(imp) {
            part_scope.insert(imp.clone());
            part_funcs.insert(imp.clone(), Ok(func.clone()));
        }
    }

    let mut state = PartitionPhaseOState {
        own_fn_set,
        part_scope,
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

    let passes = PassConfig::from_opts(cfg.env.opts);
    let speed_profile = matches!(
        cfg.env.opts.profile(),
        Some(crate::opts::Profile::ReleaseSpeed)
    );
    let devirt_config = DevirtConfig {
        ssa_pic: speed_profile && cfg.env.devirt_policy.allows_whole_program(),
    };
    state.run_pre_inline_passes(slice, cfg, &passes, devirt_config, speed_profile);
    state.run_inline_devirt_rounds(slice, cfg, &passes, devirt_config, speed_profile);
    state.run_post_inline_passes(cfg, passes.ssa_dce());

    // Discard read-only `inline_imports` clones: retain ONLY this partition's own offered items,
    // restoring any excluded `repr.bodies` entries so ownership stays complete.
    let offered_set: BTreeSet<&JsName> = work.offered_items.iter().collect();
    state.funcs.retain(|name, _| offered_set.contains(name));
    state.funcs.extend(excluded_repr_funcs);
    state.interns.retain(|name, _| offered_set.contains(name));
    state.origins.retain(|name, _| offered_set.contains(name));
    state.summaries.retain(|name, _| offered_set.contains(name));

    PartitionPhaseOOutput {
        part_idx,
        funcs: state.funcs,
        interns: state.interns,
        origins: state.origins,
        summaries: state.summaries,
        inline_stats: state.inline_stats,
        devirt_stats: state.devirt_stats,
        dce_items: state.dce_items,
        fmt_touched: state.fmt_touched,
        witnesses_recorded: state.witnesses_recorded,
        witnesses_failed: state.witnesses_failed,
    }
}

pub(super) fn build_part_interns_map<'a>(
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

pub(super) fn light_interns_shell(
    item: &LinkItem,
    override_interns: Option<&Arc<Interns>>,
) -> LinkItem {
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

pub(super) fn fresh_sentinel_name(base: &str, avoid: &BTreeMap<JsName, LinkItem>) -> JsName {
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
pub(super) fn run_partition_prune_invoke(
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
pub(super) fn run_partition_pre_atomic_switch_collapse(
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
        let mut witnesses = Vec::new();
        let Ok((verified, Ok(()), _)) = func.clone().try_pass_tracked_with_interns(interns, |fm| {
            if crate::opt::dce::pre_inline_collapse_atomic_switches(
                fm.raw_mut(),
                &interns.types,
                interns,
                &mut witnesses,
            ) {
                Ok(())
            } else {
                Err(())
            }
        }) else {
            continue;
        };
        witnesses_recorded += witnesses.len() as u32;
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

/// Simplifies compact multi-block `#[inline(always)]` wrappers across `part_scope` (including
/// read-only `inline_imports` clones) before inlining, collapsing redundant MIR `Goto` chains so
/// ThinLTO inliner cost probes match monolithic post-DCE sizes (e.g. straight-line host-extern
/// forwarding wrappers such as `Object.assign(b, a); return b`).
pub(super) fn run_partition_pre_simplify_compact_inline_always_wrappers(
    part_scope: &BTreeSet<JsName>,
    table: &BTreeMap<JsName, LinkItem>,
    part_interns: &BTreeMap<JsName, Arc<Interns>>,
    part_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> (BTreeSet<JsName>, u32, u32) {
    const MAX_BLOCKS: usize = 16;
    const MAX_OPS: usize = 64;

    let no_constant_params = !crate::opt::pass_config::JirPassMask::from_env()
        .contains(crate::opt::pass_config::JirPass::Constprop);
    let check_witnesses = crate::opt::witness::enabled();
    let dce_options = crate::opt::dce::Options {
        no_constant_params,
        no_deletions: false,
        pure_call: None,
    };
    let mut modified = BTreeSet::new();
    let mut witnesses_recorded = 0u32;
    let mut witnesses_failed = 0u32;
    for name in part_scope {
        let Some(Ok(func)) = part_funcs.get(name) else {
            continue;
        };
        let raw = func.as_func();
        if !raw.sig.abi.inline.is_always()
            || raw.blocks.len() <= 1
            || raw.blocks.len() > MAX_BLOCKS
            || raw.has_invoke()
            || raw.blocks.iter().map(|b| b.op_count()).sum::<usize>() > MAX_OPS
        {
            continue;
        }
        let Some(interns) = part_interns
            .get(name)
            .map(Arc::as_ref)
            .or_else(|| table.get(name).and_then(|it| it.jir.interns()))
        else {
            continue;
        };
        let mut witnesses = Vec::new();
        let blocks_before = raw.blocks.len();
        let Ok((verified, changed, _)) =
            func.clone().try_pass_tracked_with_interns(interns, |fm| {
                crate::opt::cfg::collapse_forwarders(fm.raw_mut());
                let dce_changed = crate::opt::dce::run_tracked_with_interns(
                    fm,
                    &interns.types,
                    interns,
                    &dce_options,
                    &mut witnesses,
                );
                dce_changed || fm.as_func().blocks.len() != blocks_before
            })
        else {
            continue;
        };
        if !changed {
            continue;
        }
        witnesses_recorded += witnesses.len() as u32;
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
fn run_partition_devirt(
    slice: &ThinLtoPartitionSlice,
    cfg: &PhaseOConfig<'_>,
    config: DevirtConfig,
    state: &mut PartitionPhaseOState,
) -> DevirtStats {
    let table = cfg.table;
    let built_funcs = cfg.built_funcs;
    let vtables = cfg.env.vtables;
    let own_fn_set = &state.own_fn_set;
    let part_scope = &state.part_scope;
    let part_funcs = &mut state.funcs;
    let part_interns = &mut state.interns;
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

    let world = if cfg.env.devirt_policy.allows_whole_program() {
        WorldClosure::from_cha_targets(slice.relevant_cha.clone())
    } else {
        WorldClosure::Open
    };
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

pub(super) fn compute_live_partition_items(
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

pub(super) fn compute_partition_sole_maps(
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

pub(super) fn direct_import_calls(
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

fn run_partition_inline(
    slice: &ThinLtoPartitionSlice,
    cfg: &PhaseOConfig<'_>,
    inline_fat_str: bool,
    state: &mut PartitionPhaseOState,
) -> InlineStats {
    const MAX_INLINE_ROUNDS: usize = 3;

    let table = cfg.table;
    let env = cfg.env;
    let own_fn_set = &state.own_fn_set;
    let part_scope = &state.part_scope;
    let part_funcs = &mut state.funcs;
    let part_interns = &mut state.interns;
    let part_origins = &mut state.origins;
    let part_summaries = &mut state.summaries;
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
        let (mut round_stats, new_interns, owned_origins, owned_summaries) = {
            let sole = |callee: &JsName, caller: &JsName| -> bool {
                (slice.local_only_callees.contains(callee)
                    && local_referrers.get(callee).and_then(Option::as_ref) == Some(caller))
                    || imported_sole.get(callee) == Some(caller)
            };
            let mut metadata: BTreeMap<JsName, Metadata<'_>> = BTreeMap::new();
            let mut scope_universe_keys: Vec<(JsName, InternsKey<'_>)> =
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
                scope_universe_keys.push((name.clone(), InternsKey::of(interns)));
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
                    profile: opts.profile(),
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
            let new_interns: Vec<(JsName, Arc<Interns>)> = scope_universe_keys
                .into_iter()
                .filter_map(|(name, uk)| {
                    shared_interns
                        .get(&uk.as_usize())
                        .map(|shared| (name, Arc::clone(shared)))
                })
                .collect();
            (stats, new_interns, owned_origins, owned_summaries)
        };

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RTerm};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{CallSemantic, HostPayload, InlineHint};
    use mires_object::jir::types::{IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};

    #[test]
    fn wave8_pre_simplify_compact_inline_always_wrappers_collapses_goto_chains() {
        let mut interns = Interns::new();
        let nz4 = NonZeroU64::new(4).expect("non-zero");
        let t_obj = TypeId(1);
        interns.types.insert(TypeDescriptor {
            id: t_obj,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_obj),
        });
        let s_marker_fn = interns.intern_str("mires$host$marker$h0123456789abcdef");
        let s_marker_sec = interns.intern_str("mires.host.rawfromjs");
        let s_assign_fn = interns.intern_str("mires_react$__private$assign$h0123456789abcdef");
        let b_assign = interns.intern_bytes(b"3.c-.-.0,13.Object.assign");

        let mk_wrapper = |hint: InlineHint, with_invoke: bool, extra_blocks: usize| -> Func {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash: 42,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        spread: None,
                        caller_location: false,
                        inline: hint,
                    },
                    arguments: vec![t_obj, t_obj],
                    result: t_obj,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_src = b.param(t_obj, OriginId(0));
            let p_dst = b.param(t_obj, OriginId(0));
            let mut cur_bb = e;
            let mut cur_src = p_src;
            for step in 0..extra_blocks {
                let next_bb = b.block();
                if step == 0 && with_invoke {
                    let uw_bb = b.block();
                    b.terminate(uw_bb, RTerm::Unreachable);
                    cur_src = b.invoke_op(
                        cur_bb,
                        mires_jir_ssa::repr::CallLikeThrowingOpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 100 + step as u64,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_marker_fn,
                            },
                            args: vec![cur_src],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Host(HostPayload::Marker {
                                section: s_marker_sec,
                                def: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 100,
                                },
                                helpers: Vec::new(),
                            }),
                        },
                        t_obj,
                        OriginId(0),
                        BlockTarget::bare(next_bb),
                        BlockTarget::bare(uw_bb),
                    );
                } else {
                    cur_src = b.op(
                        cur_bb,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 100 + step as u64,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_marker_fn,
                            },
                            args: vec![cur_src],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Host(HostPayload::Marker {
                                section: s_marker_sec,
                                def: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 100,
                                },
                                helpers: Vec::new(),
                            }),
                        },
                        t_obj,
                        OriginId(0),
                    );
                    b.terminate(cur_bb, RTerm::Goto(BlockTarget::bare(next_bb)));
                }
                cur_bb = next_bb;
            }
            let _ = b.op(
                cur_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 200,
                            },
                            instantiation: 0,
                        },
                        link_name: s_assign_fn,
                    },
                    args: vec![p_dst, cur_src],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(b_assign)),
                },
                t_obj,
                OriginId(0),
            );
            b.terminate(cur_bb, RTerm::Return(Some(p_dst)));
            b.finish()
        };

        let shared = Arc::new(interns);
        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let empty_renames = BTreeMap::new();
        let table = BTreeMap::new();

        let n_ok = JsName::from("spread_always");
        let n_hint = JsName::from("spread_hint");
        let n_invoke = JsName::from("spread_invoke");
        let n_huge = JsName::from("spread_many_blocks");

        let f_ok = mk_wrapper(InlineHint::Always, false, 4);
        let f_hint = mk_wrapper(InlineHint::Hint, false, 4);
        let f_invoke = mk_wrapper(InlineHint::Always, true, 4);
        let f_huge = mk_wrapper(InlineHint::Always, false, 18);

        let before_bytes = estimate_inline_cost(&f_ok, &shared, &empty_renames, &opts).0;
        let mut part_funcs = BTreeMap::new();
        let mut part_interns = BTreeMap::new();
        let mut part_scope = BTreeSet::new();
        for (name, func) in [
            (n_ok.clone(), f_ok),
            (n_hint.clone(), f_hint),
            (n_invoke.clone(), f_invoke),
            (n_huge.clone(), f_huge),
        ] {
            let vf = func
                .into_verified::<PreAbi>(&shared.types)
                .expect("verifies");
            part_scope.insert(name.clone());
            part_interns.insert(name.clone(), Arc::clone(&shared));
            part_funcs.insert(name, Ok(vf));
        }

        let (modified, _, failed) = run_partition_pre_simplify_compact_inline_always_wrappers(
            &part_scope,
            &table,
            &part_interns,
            &mut part_funcs,
        );
        assert_eq!(failed, 0);
        assert!(
            modified.contains(&n_ok),
            "compact 5-block #[inline(always)] wrapper must be pre-simplified"
        );
        assert!(
            !modified.contains(&n_hint)
                && !modified.contains(&n_invoke)
                && !modified.contains(&n_huge),
            "non-#[inline(always)], invoke-bearing, and >16-block functions MUST be skipped"
        );
        let after_fn = part_funcs[&n_ok].as_ref().expect("ok").as_func();
        assert_eq!(
            after_fn.blocks.len(),
            1,
            "straight-line Goto chain must collapse to 1 block"
        );
        let after_bytes = estimate_inline_cost(after_fn, &shared, &empty_renames, &opts).0;
        assert!(
            after_bytes < before_bytes,
            "collapsed wrapper must have strictly smaller inline cost ({after_bytes} < {before_bytes})"
        );
    }
}
