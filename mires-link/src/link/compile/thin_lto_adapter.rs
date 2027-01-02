//! ThinLTO Stage 1/Stage 2 lowerer adapter and transactional miss-batch lowering.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use mires_object::index_vec::{Idx, IndexVec};
use mires_object::jir::hash::{Hash128, Hasher128};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::analysis::heap::HeapPlan;
use crate::analysis::str_provenance::StrProvenancePlan;
use crate::diag::Sink;
use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{AbiRewritten, Func, PreAbi, VerifiedFunc};
use crate::jsast;
use crate::link::partition::{GroupIdx, PartIdx};
use crate::lower::bstr::FatStrOptCtx;
use crate::lower::js::host::{DropGlueIndex, ItemIndex};
use crate::lower::js::unsize::VtableIndex;
use crate::opt::pass_config::PassConfig;
use crate::opt::post_dce::{
    apply_post_dce_to_retry_map, fold_unused_custom_panic_hook_in_funcs,
    optimize_whole_program_post_dce, optimize_whole_program_post_dce_cached, PostDceInput,
    PostDceOutcome,
};
use crate::opt::OptStats;
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::native_types::ReprOutcome;
use crate::plan::physical_cost::LocalDelta;
use crate::plan::soa_vec::SoaPlan;

use super::fat_region::InstalledStrRegion;
use super::report::{LaneDisposition, LaneOutcome, LaneRun, OGroup, Passes};

use super::abi_screen::{
    affected_non_clone_names, interns_shell_link_item, propagated_alloc_term, LocalAbiScreener,
    LocalLowering,
};
use super::commit::{
    has_coalesce_uninit_threshold, prepare_apply, refs_of, sort_lowered_by_work_weight, Applied,
    ApplyCtx, ApplyFlags, CommitAction, CommitItemMeta, CommitSink, DeclineSource, PreparedApply,
    PreparedCommit,
};
use super::fn_cache::{
    self, ApplyKeyInput, BoundsFastLookup, EffectsFastLookup, FatStrOptFastLookup, FnLowerKeyInput,
    LinkPhaseEnvExtras, LinkPhaseEnvHash, TypeTableHashCache, TypeWalkScratch,
};
use super::indexes::build_thin_lto_indexes;
use super::monolithic::record_applied_passes;
use super::phase_c::{
    absorb_const_into_fat_str_opt, build_funcs, build_vtable_pic_index, from_hoist_rows,
    func_op_weight, lower_one_item, prepare_opt_func, to_hoist_rows, Ctx, LowerAllCx,
    LowerWorkItem, LoweredRow, OptFuncCx, PhaseCRow,
};
use super::phase_c_cache::{
    CachedAbiGroupScreen, CachedAbiItemScreenContrib, CachedCanonOptOutcome, CachedOptPostMeta,
    CachedPreOptScan, CachedRetainedAst, PhaseCAnalysesMemCache,
};
use super::stage6_synth::{
    hoist_bigints_in_lowered, install_bigint_support_items,
    install_enum_clone_helpers_with_collections, install_hoisted_const_refs, str_range_from,
    EnumClonePlans, SynthWorldMut,
};

#[expect(
    clippy::too_many_arguments,
    reason = "ThinLTO adapter forwards link world, devirt policy, disk cache dir, CGU map, and daemon caches"
)]
pub(super) fn run_thin_lto_lane_with_cgu(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    devirt_policy: crate::link::DevirtWorldPolicy,
    cache_dir: Option<&std::path::Path>,
    cgu_map: &crate::link::partition::CguPartitionMap,
    caches: Option<&crate::daemon::LinkCaches>,
) -> (
    LaneRun,
    bool,
    BTreeMap<JsName, crate::link::partition::cache::ItemLexFacts>,
    BTreeMap<JsName, crate::jir::ItemId>,
) {
    use crate::link::thin_lto::stage2::{
        run_thin_lto_with_cgu, ThinLtoItemOutcome, ThinLtoRunInput,
    };

    let _lane_scope = crate::profile::scope("lane.total");
    let runner = DriverThinLtoRunner {
        ram_caches: caches.filter(|_| crate::daemon::ram_ir_cache_enabled(opts)),
    };
    let res = run_thin_lto_with_cgu(
        table,
        ThinLtoRunInput {
            dcx,
            reachable,
            opts,
            devirt_policy,
            cache_dir,
            cgu_map,
            caches,
        },
        &runner,
    );

    let o = OGroup {
        inline: res.inline_stats,
        devirt: res.devirt_stats,
        dce_items: res.dce_items,
        ..OGroup::default()
    };
    let mut passes = Passes::default();
    let mut outcomes = BTreeMap::new();
    for (name, outcome) in res.outcomes {
        match outcome {
            ThinLtoItemOutcome::Applied {
                class,
                bytes_jir,
                bytes_min,
                refs_changed,
                stats,
                alloc_json,
                js_alloc_json,
            } => {
                let mut host_args = stats.host_args.clone();
                let mut slice_iterator_final_emitted = 0;
                if PassConfig::from_opts(opts).ast_dce() {
                    host_args.final_emitted = stats.host_args.would_lower;
                    slice_iterator_final_emitted = stats.slice_iterator_loops_would_lower;
                }
                if let Some(item) = table.get_mut(&name) {
                    record_applied_passes(&mut passes, item, &name, &stats, &o, opts);
                }
                outcomes.insert(
                    name.clone(),
                    LaneOutcome {
                        name,
                        class,
                        disposition: LaneDisposition::Jir {
                            bytes_jir,
                            bytes_min,
                            refs_equal: !refs_changed,
                        },
                        alloc_json,
                        js_alloc_json,
                        host_args,
                        slice_iterator_would_lower: stats.slice_iterator_loops_would_lower,
                        slice_iterator_final_emitted,
                    },
                );
            }
            ThinLtoItemOutcome::Declined {
                class,
                decline,
                refs_equal,
            } => {
                outcomes.insert(
                    name.clone(),
                    LaneOutcome {
                        name,
                        class,
                        disposition: LaneDisposition::Declined {
                            decline,
                            refs_equal,
                        },
                        alloc_json: None,
                        js_alloc_json: None,
                        host_args: Default::default(),
                        slice_iterator_would_lower: 0,
                        slice_iterator_final_emitted: 0,
                    },
                );
            }
        }
    }

    let needs_box_sym_non_enum = res.needs_box_sym_non_enum;
    let lex_facts = res.lex_facts;
    let root_item_ids = res.root_item_ids;
    (
        LaneRun {
            outcomes,
            passes,
            o,
            range_asserts: res.range_asserts,
            range_comparisons: res.range_comparisons,
            witnesses_recorded: res.witnesses_recorded,
            witnesses_failed: res.witnesses_failed,
            abi_json: res.abi_json,
            repr: None,
            plan_retries: 0,
            added_items: res.added_items,
            byte_views: res.byte_views,
            heap: res.heap,
            host_str_mode: res.host_str_mode,
            react_report: res.react_report,
        },
        needs_box_sym_non_enum,
        lex_facts,
        root_item_ids,
    )
}

struct DriverThinLtoRunner<'a> {
    ram_caches: Option<&'a crate::daemon::LinkCaches>,
}

impl crate::link::thin_lto::stage2::ThinLtoLowerer for DriverThinLtoRunner<'_> {
    fn probe_stage1_fat_str(
        &self,
        input: crate::link::thin_lto::stage2::ThinLtoStrProvProbeInput<'_>,
    ) -> Option<Vec<BTreeSet<JsName>>> {
        let items = ItemIndex::new();
        let drop_glue = DropGlueIndex::new();
        let vtables = VtableIndex::new();
        let default_heap = HeapPlan::default();
        let phase_a_ctx = Ctx {
            opts: input.opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            items: &items,
            drop_glue: &drop_glue,
            vec_oob_asserts: crate::lower::js::host::EMPTY_VEC_OOB_ASSERTS,
            vtables: &vtables,
            byte_views: ByteViewPlan::default(),
            heap: &default_heap,
            fat_str: false,
            track_panic_unwind: false,
        };
        let mut funcs = build_funcs(input.table, input.probe_names, &phase_a_ctx);
        if input.need_type_id_fold {
            let any_probe_tid = funcs.iter().any(|(name, res)| {
                res.as_ref()
                    .ok()
                    .zip(input.table.get(name).and_then(|it| it.jir.interns()))
                    .is_some_and(|(func, interns)| {
                        crate::link::partition::func_uses_type_id(func, interns)
                    })
            });
            if !any_probe_tid && input.total_thin_type_id_fns > input.probe_thin_type_id_fns {
                return None;
            }
            let probe_live: BTreeSet<JsName> = input.probe_names.iter().cloned().collect();
            crate::opt::type_id_fold::fold_const_type_id_branches(
                input.table,
                &probe_live,
                &mut funcs,
            );
        }
        if input.fold_unused_panic_hook && input.opts.is_optimized() {
            let _folded = fold_unused_custom_panic_hook_in_funcs(input.table, &mut funcs);
        }
        crate::analysis::str_provenance::probe_fat_str_witness(
            input.table,
            &funcs,
            input.complete_candidates,
            input.opts.roots(),
            input.s2_core_and_alloc_ids,
        )
    }

    fn analyze_stage1_fat_str(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        live: &BTreeSet<JsName>,
        offered_names: &[JsName],
        fold_unused_panic_hook: bool,
        opts: &Opts,
        prebuilt_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ) -> crate::link::thin_lto::stage2::ThinLtoStrProvAnalysis {
        let missing: Vec<JsName> = offered_names
            .iter()
            .filter(|name| !prebuilt_funcs.contains_key(*name))
            .cloned()
            .collect();
        if !missing.is_empty() {
            let items = ItemIndex::new();
            let drop_glue = DropGlueIndex::new();
            let vtables = VtableIndex::new();
            let default_heap = HeapPlan::default();
            let phase_a_ctx = Ctx {
                opts,
                devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
                items: &items,
                drop_glue: &drop_glue,
                vec_oob_asserts: crate::lower::js::host::EMPTY_VEC_OOB_ASSERTS,
                vtables: &vtables,
                byte_views: ByteViewPlan::default(),
                heap: &default_heap,
                fat_str: false,
                track_panic_unwind: false,
            };
            prebuilt_funcs.extend(build_funcs(table, &missing, &phase_a_ctx));
        }
        crate::opt::type_id_fold::fold_const_type_id_branches(table, live, prebuilt_funcs);
        if fold_unused_panic_hook && opts.is_optimized() {
            let _folded = fold_unused_custom_panic_hook_in_funcs(table, prebuilt_funcs);
        }
        let empty_native_bodies = BTreeMap::new();
        if crate::analysis::str_provenance::env_mode()
            == crate::analysis::str_provenance::StrProvenanceMode::Auto
        {
            let result = crate::analysis::str_provenance::analyze_plan_with_witnesses(
                table,
                prebuilt_funcs,
                &empty_native_bodies,
                opts.roots(),
            );
            crate::link::thin_lto::stage2::ThinLtoStrProvAnalysis {
                fat_str: !matches!(result.plan, StrProvenancePlan::Primitive),
                string_provenance_observed: result.plan.string_provenance_observed(),
                witnesses: result.witnesses,
            }
        } else {
            let plan = crate::analysis::str_provenance::analyze_plan_with_mode(
                table,
                prebuilt_funcs,
                &empty_native_bodies,
                opts.roots(),
                crate::analysis::str_provenance::StrProvenanceMode::Auto,
            );
            crate::link::thin_lto::stage2::ThinLtoStrProvAnalysis {
                fat_str: !matches!(plan, StrProvenancePlan::Primitive),
                string_provenance_observed: plan.string_provenance_observed(),
                witnesses: Vec::new(),
            }
        }
    }

    fn build_indexes(
        &self,
        input: crate::link::thin_lto::stage2::ThinLtoIndexInput<'_>,
    ) -> (
        ItemIndex,
        DropGlueIndex,
        VtableIndex,
        crate::lower::js::host::VecOobAssertIndex,
    ) {
        build_thin_lto_indexes(input)
    }

    fn build_funcs(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        names: &[JsName],
        env: &crate::link::thin_lto::stage2::ThinLtoLowerEnv<'_>,
    ) -> BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> {
        let ctx = Ctx {
            opts: env.opts,
            devirt_policy: env.devirt_policy,
            items: env.items,
            drop_glue: env.drop_glue,
            vec_oob_asserts: env.vec_oob_asserts,
            vtables: env.vtables,
            byte_views: env.byte_views,
            heap: env.heap,
            fat_str: env.fat_str,
            track_panic_unwind: env.track_panic_unwind,
        };
        build_funcs(table, names, &ctx)
    }

    fn screen_partition_abi(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        env: &crate::link::thin_lto::stage2::ThinLtoLowerEnv<'_>,
        candidate: &AbiPlan,
    ) -> AbiPlan {
        if candidate.is_empty() {
            return candidate.clone();
        }
        let is_release_speed =
            env.opts.profile() == Some(mires_object::opts::Profile::ReleaseSpeed);
        let Some(caches) = self.ram_caches else {
            let screener = LocalAbiScreener::new(table, funcs, env.opts, candidate);
            return crate::plan::physical_cost::evaluate_groups_local_for_profile(
                candidate,
                is_release_speed,
                |group_plan| screener.screen_local(group_plan),
            );
        };
        screen_partition_abi_incremental(
            table,
            funcs,
            env.opts,
            env.devirt_policy,
            candidate,
            is_release_speed,
            &caches.phase_c_analyses,
        )
    }

    fn lower_miss_batch(
        &self,
        input: crate::link::thin_lto::stage2::ThinLtoLowerBatchInput<'_>,
    ) -> crate::link::thin_lto::stage2::ThinLtoLowerBatchOutput {
        lower_thin_lto_batch(input, self.ram_caches)
    }
}

/// Parallelized drop-in equivalent of [`super::abi_screen::compute_hot_items`], skipping `Cfg::of`
/// for functions with zero direct calls/drops or a single non-self-looping block.
fn compute_hot_items_par(
    source_table: &BTreeMap<JsName, LinkItem>,
    source_funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> BTreeSet<JsName> {
    use mires_jir_ssa::repr::{OpKind, RCallee};
    use mires_object::jir::semantic::DropGlue;

    let entries: Vec<(&JsName, &Func, &crate::jir::Interns)> = source_funcs
        .iter()
        .filter_map(|(name, res)| {
            let vf = res.as_ref().ok()?;
            let interns = source_table.get(name)?.jir.interns()?;
            Some((name, vf.as_func(), interns))
        })
        .collect();

    fn scan_hot_entry<'a>(
        &(name, func, interns): &(&'a JsName, &Func, &crate::jir::Interns),
    ) -> (Option<(&'a JsName, BTreeSet<JsName>)>, Vec<JsName>) {
        let mut has_direct = false;
        'check: for block in &func.blocks {
            for op in block.all_ops() {
                if matches!(
                    &op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { .. },
                        ..
                    } | OpKind::Drop {
                        glue: DropGlue::Direct(_),
                        ..
                    }
                ) {
                    has_direct = true;
                    break 'check;
                }
            }
        }
        if !has_direct {
            return (None, Vec::new());
        }
        let looping: Vec<bool> = if func.blocks.len() == 1 {
            let self_loop = func.blocks[mires_jir_ssa::repr::RBlockId(0)]
                .term
                .edges()
                .iter()
                .any(|(target, _)| target.0 == 0);
            vec![self_loop]
        } else {
            crate::opt::cfg::Cfg::of(func).looping_blocks()
        };
        let mut callees = BTreeSet::new();
        let mut hot_seeds = Vec::new();
        for (block_id, block) in func.blocks.iter_enumerated() {
            let in_loop = looping.get(block_id.0 as usize).copied().unwrap_or(false);
            for op in block.all_ops() {
                let link_name = match &op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } => *link_name,
                    OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } => target.link_name,
                    _ => continue,
                };
                if let Some(callee_str) = interns.str(link_name) {
                    let callee_name = JsName::new(callee_str.to_owned());
                    if in_loop {
                        hot_seeds.push(callee_name.clone());
                    }
                    callees.insert(callee_name);
                }
            }
        }
        let entry = (!callees.is_empty()).then_some((name, callees));
        (entry, hot_seeds)
    }

    type HotScanEntry<'a> = (Option<(&'a JsName, BTreeSet<JsName>)>, Vec<JsName>);
    let scanned: Vec<HotScanEntry<'_>> = if entries.len() >= 64 && crate::par::num_threads() > 1 {
        let num_chunks = (crate::par::num_threads() * 4).clamp(1, entries.len());
        let chunk_size = entries.len().div_ceil(num_chunks).max(1);
        let chunks: Vec<&[(&JsName, &Func, &crate::jir::Interns)]> =
            entries.chunks(chunk_size).collect();
        crate::par::map(&chunks, |chunk| {
            chunk.iter().map(scan_hot_entry).collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect()
    } else {
        entries.iter().map(scan_hot_entry).collect()
    };

    let mut direct_calls: LookupMap<&str, BTreeSet<JsName>> =
        LookupMap::with_capacity(entries.len());
    let mut hot_work: Vec<JsName> = Vec::new();
    for (entry, seeds) in scanned {
        if let Some((name, callees)) = entry {
            direct_calls.insert(name.as_str(), callees);
        }
        hot_work.extend(seeds);
    }

    let mut hot_items = BTreeSet::new();
    while let Some(name) = hot_work.pop() {
        if hot_items.contains(&name) {
            continue;
        }
        if let Some(callees) = direct_calls.get(name.as_str()) {
            hot_work.extend(callees.iter().cloned());
        }
        hot_items.insert(name);
    }
    hot_items
}

fn non_clone_item_delta(
    before: &LocalLowering,
    after: &LocalLowering,
    hot: bool,
    weight_alloc: u64,
) -> (LocalDelta, bool) {
    let (before_alloc, before_lex_loops, before_lex_term) = before.alloc;
    let before_eff_loops = if hot { before_alloc } else { before_lex_loops };
    let before_eff_term = propagated_alloc_term(before_alloc, before_lex_term, hot, weight_alloc);
    let (after_alloc, after_lex_loops, after_lex_term) = after.alloc;
    let after_eff_loops = if hot { after_alloc } else { after_lex_loops };
    let after_eff_term = propagated_alloc_term(after_alloc, after_lex_term, hot, weight_alloc);
    let cg_changed =
        before.direct_calls != after.direct_calls || before.loop_calls != after.loop_calls;
    (
        LocalDelta {
            before_min: before.bytes,
            delta_min: after.bytes as i64 - before.bytes as i64,
            delta_alloc: after_alloc as i64 - before_alloc as i64,
            delta_loop_alloc: after_eff_loops as i64 - before_eff_loops as i64,
            delta_alloc_term: after_eff_term as i64 - before_eff_term as i64,
            call_graph_changed: cg_changed,
        },
        cg_changed,
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "incremental O(|changed|) per-economic-group local ABI screener with bit-exact fallback"
)]
fn screen_partition_abi_incremental(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    opts: &Opts,
    devirt_policy: crate::link::DevirtWorldPolicy,
    candidate: &AbiPlan,
    is_release_speed: bool,
    phase_c_cache: &PhaseCAnalysesMemCache,
) -> AbiPlan {
    let hot_items = compute_hot_items_par(table, funcs);
    let mut candidate_names: BTreeSet<JsName> = affected_non_clone_names(candidate);
    for src in candidate.clones().values() {
        candidate_names.insert(src.clone());
    }
    let candidate_names_vec: Vec<JsName> = candidate_names.into_iter().collect();
    let type_cache =
        TypeTableHashCache::from_table_cached(table, &candidate_names_vec, phase_c_cache);
    let opts_digest =
        crate::link::thin_lto::stage1::thin_lto_opts_hash_for_policy(opts, devirt_policy);
    let weight_alloc = opts.weight_alloc();

    let digest_items = |names: &[JsName]| -> BTreeMap<JsName, Option<Hash128>> {
        let compute_one = |name: &JsName, scratch: &mut TypeWalkScratch| -> Option<Hash128> {
            let vf = funcs.get(name)?.as_ref().ok()?;
            let interns = table.get(name)?.jir.interns()?;
            Some(fn_cache::hash_pre_abi_func_with_types_canonical(
                vf,
                interns,
                &type_cache,
                scratch,
            ))
        };
        let vals: Vec<Option<Hash128>> = if names.len() >= 16 && crate::par::num_threads() > 1 {
            let num_chunks = (crate::par::num_threads() * 4).clamp(1, names.len());
            let chunk_size = names.len().div_ceil(num_chunks).max(1);
            let chunks: Vec<&[JsName]> = names.chunks(chunk_size).collect();
            crate::par::map(&chunks, |chunk| {
                let mut scratch = TypeWalkScratch::new();
                chunk
                    .iter()
                    .map(|n| compute_one(n, &mut scratch))
                    .collect::<Vec<_>>()
            })
            .into_iter()
            .flatten()
            .collect()
        } else {
            let mut scratch = TypeWalkScratch::new();
            names.iter().map(|n| compute_one(n, &mut scratch)).collect()
        };
        names.iter().cloned().zip(vals).collect()
    };

    let measure_pre_abi = |name: &JsName| -> Option<LocalLowering> {
        let vf = funcs.get(name)?.as_ref().ok()?;
        let interns = table.get(name)?.jir.interns()?;
        Some(LocalLowering::from_ir_estimate(
            crate::plan::ir_cost::estimate_abi_cost(vf.as_func(), interns, opts, weight_alloc),
        ))
    };

    let screen_group_full = |group_plan: &AbiPlan,
                             affected: &BTreeSet<JsName>,
                             affected_digests: &BTreeMap<JsName, Option<Hash128>>,
                             clone_source_digests: &BTreeMap<JsName, Hash128>,
                             group_key: Option<Hash128>|
     -> Option<LocalDelta> {
        crate::profile::bump(crate::profile::Counter::TrialPhysical);
        let mut clone_items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut trial_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> =
            BTreeMap::new();
        for name in affected {
            if let Some(entry) = funcs.get(name) {
                trial_funcs.insert(name.clone(), entry.clone());
            }
        }
        if !group_plan.clones().is_empty() {
            let mut shell_sources: BTreeMap<JsName, LinkItem> = BTreeMap::new();
            for source in group_plan.clones().values() {
                if !shell_sources.contains_key(source) {
                    if let Some(item) = table.get(source) {
                        shell_sources.insert(source.clone(), interns_shell_link_item(item));
                    }
                }
            }
            group_plan.install_clones_into(
                &shell_sources,
                funcs,
                &mut clone_items,
                &mut trial_funcs,
            );
        }
        let trial_funcs = group_plan.rewrite_subset_verified(trial_funcs, table, &clone_items);

        type AbiTrialEval = Option<(JsName, bool, Option<LocalLowering>, LocalLowering)>;
        let eval_one = |(name, entry): (JsName, Result<VerifiedFunc<AbiRewritten>, Decline>)| -> Result<
            AbiTrialEval,
            (),
        > {
            let Ok(func) = entry else {
                return if group_plan.touches(&name) {
                    Err(())
                } else {
                    Ok(None)
                };
            };
            let is_clone = clone_items.contains_key(&name);
            let Some(item) = clone_items.get(&name).or_else(|| table.get(&name)) else {
                return Err(());
            };
            let Some(interns) = item.jir.interns() else {
                return Err(());
            };
            let after = LocalLowering::from_ir_estimate(crate::plan::ir_cost::estimate_abi_cost(
                func.as_func(),
                interns,
                opts,
                weight_alloc,
            ));
            drop(func);
            let before = if is_clone {
                None
            } else {
                let Some(b) = measure_pre_abi(&name) else {
                    return Err(());
                };
                Some(b)
            };
            Ok(Some((name, is_clone, before, after)))
        };

        let measured = if trial_funcs.len() >= 16 && crate::par::num_threads() > 1 {
            let mut work: Vec<(JsName, Result<VerifiedFunc<AbiRewritten>, Decline>)> =
                trial_funcs.into_iter().collect();
            work.sort_by(|(na, ea), (nb, eb)| {
                let blocks = |e: &Result<VerifiedFunc<AbiRewritten>, Decline>| {
                    e.as_ref().map_or(0, |f| f.blocks.len())
                };
                blocks(eb).cmp(&blocks(ea)).then_with(|| na.cmp(nb))
            });
            crate::par::map_owned(work, eval_one)
        } else {
            trial_funcs.into_iter().map(eval_one).collect()
        };
        drop(clone_items);

        let mut total_delta = LocalDelta {
            before_min: 0,
            delta_min: group_plan
                .spill_items()
                .iter()
                .map(|item| item.js.len() as i64)
                .sum(),
            delta_alloc: 0,
            delta_loop_alloc: 0,
            delta_alloc_term: 0,
            call_graph_changed: false,
        };
        let mut cg_changed_count: u32 = 0;
        let mut per_non_clone: BTreeMap<JsName, CachedAbiItemScreenContrib> = BTreeMap::new();
        let mut all_non_clones_cacheable = group_key.is_some();

        for res in measured {
            match res {
                Err(()) => return None,
                Ok(None) => {
                    all_non_clones_cacheable = false;
                }
                Ok(Some((name, true, _, after))) => {
                    let hot = hot_items.contains(&name);
                    let (after_alloc, after_lex_loops, after_lex_term) = after.alloc;
                    let after_eff_loops = if hot { after_alloc } else { after_lex_loops };
                    let after_eff_term =
                        propagated_alloc_term(after_alloc, after_lex_term, hot, weight_alloc);
                    total_delta.delta_min += after.bytes as i64;
                    total_delta.delta_alloc += after_alloc as i64;
                    total_delta.delta_loop_alloc += after_eff_loops as i64;
                    total_delta.delta_alloc_term += after_eff_term as i64;
                    cg_changed_count = cg_changed_count.saturating_add(1);
                }
                Ok(Some((name, false, Some(before), after))) => {
                    let hot = hot_items.contains(&name);
                    let (d, cg) = non_clone_item_delta(&before, &after, hot, weight_alloc);
                    total_delta.before_min = total_delta.before_min.saturating_add(d.before_min);
                    total_delta.delta_min += d.delta_min;
                    total_delta.delta_alloc += d.delta_alloc;
                    total_delta.delta_loop_alloc += d.delta_loop_alloc;
                    total_delta.delta_alloc_term += d.delta_alloc_term;
                    if cg {
                        cg_changed_count = cg_changed_count.saturating_add(1);
                    }
                    if all_non_clones_cacheable {
                        if let Some(Some(item_digest)) = affected_digests.get(&name).copied() {
                            per_non_clone.insert(
                                name,
                                CachedAbiItemScreenContrib {
                                    item_digest,
                                    delta: d,
                                    cg_changed: cg,
                                },
                            );
                        } else {
                            all_non_clones_cacheable = false;
                        }
                    }
                }
                Ok(Some((_, false, None, _))) => return None,
            }
        }
        total_delta.call_graph_changed = cg_changed_count > 0;

        if let Some(key) = group_key {
            if all_non_clones_cacheable && per_non_clone.len() == affected.len() {
                phase_c_cache.insert_abi_screen_group(
                    key,
                    Arc::new(CachedAbiGroupScreen {
                        total_delta,
                        cg_changed_count,
                        per_non_clone,
                        clone_source_digests: clone_source_digests.clone(),
                    }),
                );
            }
        }
        Some(total_delta)
    };

    crate::plan::physical_cost::evaluate_groups_local_for_profile(
        candidate,
        is_release_speed,
        |group_plan| {
            if group_plan.is_empty() {
                return Some(LocalDelta::default());
            }
            let affected = affected_non_clone_names(group_plan);
            let can_cache_group = group_plan.site_retargeted_callers().next().is_none();
            if !can_cache_group {
                let empty_digests = BTreeMap::new();
                let empty_clones = BTreeMap::new();
                return screen_group_full(
                    group_plan,
                    &affected,
                    &empty_digests,
                    &empty_clones,
                    None,
                );
            }

            let mut gh = Hasher128::new();
            gh.write(b"mires.abi_screen.group.v1\0");
            gh.write(&crate::link::partition::cache::exe_fingerprint().to_bytes());
            gh.write(&opts_digest.to_bytes());
            fn_cache::hash_abi_plan_full(&mut gh, group_plan);
            let spill_bytes: i64 = group_plan
                .spill_items()
                .iter()
                .map(|item| item.js.len() as i64)
                .sum();
            gh.write(&spill_bytes.to_le_bytes());
            gh.write(&(affected.len() as u64).to_le_bytes());
            for name in &affected {
                gh.write(&(name.as_str().len() as u64).to_le_bytes());
                gh.write(name.as_str().as_bytes());
                gh.write(&[u8::from(hot_items.contains(name))]);
            }
            for clone_name in group_plan.clones().keys() {
                gh.write(&[u8::from(hot_items.contains(clone_name))]);
            }
            let group_key = gh.finish();

            let mut names_to_digest: Vec<JsName> = affected.iter().cloned().collect();
            let mut unique_clone_sources: BTreeSet<JsName> = BTreeSet::new();
            for src in group_plan.clones().values() {
                if unique_clone_sources.insert(src.clone()) && !affected.contains(src) {
                    names_to_digest.push(src.clone());
                }
            }
            let all_digests = digest_items(&names_to_digest);
            let mut clone_source_digests: BTreeMap<JsName, Hash128> = BTreeMap::new();
            let mut all_clone_sources_ok = true;
            for src in &unique_clone_sources {
                if let Some(Some(d)) = all_digests.get(src).copied() {
                    clone_source_digests.insert(src.clone(), d);
                } else {
                    all_clone_sources_ok = false;
                }
            }

            if all_clone_sources_ok {
                if let Some(cached) = phase_c_cache.get_abi_screen_group(group_key) {
                    if cached.clone_source_digests == clone_source_digests
                        && cached.per_non_clone.len() == affected.len()
                    {
                        let mut shape_ok = true;
                        let mut changed: Vec<(JsName, Hash128, CachedAbiItemScreenContrib)> =
                            Vec::new();
                        for name in &affected {
                            let (Some(&prev_contrib), Some(Some(cur_d))) = (
                                cached.per_non_clone.get(name),
                                all_digests.get(name).copied(),
                            ) else {
                                shape_ok = false;
                                break;
                            };
                            if cur_d != prev_contrib.item_digest {
                                changed.push((name.clone(), cur_d, prev_contrib));
                            }
                        }
                        if shape_ok && changed.is_empty() {
                            return Some(cached.total_delta);
                        }
                        if shape_ok && changed.len() <= 16 {
                            let mut subset_funcs: BTreeMap<
                                JsName,
                                Result<VerifiedFunc<PreAbi>, Decline>,
                            > = BTreeMap::new();
                            let mut all_present = true;
                            for (name, _, _) in &changed {
                                if let Some(entry @ Ok(_)) = funcs.get(name) {
                                    subset_funcs.insert(name.clone(), entry.clone());
                                } else {
                                    all_present = false;
                                    break;
                                }
                            }
                            if all_present {
                                crate::profile::bump(crate::profile::Counter::TrialPhysical);
                                let empty_clones: BTreeMap<JsName, LinkItem> = BTreeMap::new();
                                let rewritten = group_plan.rewrite_subset_verified(
                                    subset_funcs,
                                    table,
                                    &empty_clones,
                                );
                                let mut next_delta = cached.total_delta;
                                let mut next_cg_count = cached.cg_changed_count;
                                let mut next_per = cached.per_non_clone.clone();
                                let mut inc_ok = true;
                                for (name, cur_d, old_contrib) in changed {
                                    let (Some(Ok(after_vf)), Some(interns), Some(before)) = (
                                        rewritten.get(&name),
                                        table.get(&name).and_then(|it| it.jir.interns()),
                                        measure_pre_abi(&name),
                                    ) else {
                                        inc_ok = false;
                                        break;
                                    };
                                    let after = LocalLowering::from_ir_estimate(
                                        crate::plan::ir_cost::estimate_abi_cost(
                                            after_vf.as_func(),
                                            interns,
                                            opts,
                                            weight_alloc,
                                        ),
                                    );
                                    let hot = hot_items.contains(&name);
                                    let (new_d, new_cg) =
                                        non_clone_item_delta(&before, &after, hot, weight_alloc);
                                    let Some(sub_bm) = next_delta
                                        .before_min
                                        .checked_sub(old_contrib.delta.before_min)
                                    else {
                                        inc_ok = false;
                                        break;
                                    };
                                    next_delta.before_min = sub_bm.saturating_add(new_d.before_min);
                                    next_delta.delta_min = next_delta.delta_min
                                        - old_contrib.delta.delta_min
                                        + new_d.delta_min;
                                    next_delta.delta_alloc = next_delta.delta_alloc
                                        - old_contrib.delta.delta_alloc
                                        + new_d.delta_alloc;
                                    next_delta.delta_loop_alloc = next_delta.delta_loop_alloc
                                        - old_contrib.delta.delta_loop_alloc
                                        + new_d.delta_loop_alloc;
                                    next_delta.delta_alloc_term = next_delta.delta_alloc_term
                                        - old_contrib.delta.delta_alloc_term
                                        + new_d.delta_alloc_term;
                                    next_cg_count = next_cg_count
                                        .saturating_sub(u32::from(old_contrib.cg_changed))
                                        .saturating_add(u32::from(new_cg));
                                    next_per.insert(
                                        name,
                                        CachedAbiItemScreenContrib {
                                            item_digest: cur_d,
                                            delta: new_d,
                                            cg_changed: new_cg,
                                        },
                                    );
                                }
                                if inc_ok {
                                    next_delta.call_graph_changed = next_cg_count > 0;
                                    phase_c_cache.insert_abi_screen_group(
                                        group_key,
                                        Arc::new(CachedAbiGroupScreen {
                                            total_delta: next_delta,
                                            cg_changed_count: next_cg_count,
                                            per_non_clone: next_per,
                                            clone_source_digests,
                                        }),
                                    );
                                    return Some(next_delta);
                                }
                            }
                        }
                    }
                }
            }

            screen_group_full(
                group_plan,
                &affected,
                &all_digests,
                &clone_source_digests,
                all_clone_sources_ok.then_some(group_key),
            )
        },
    )
}

#[inline]
fn remap_str_id(
    old: &crate::jir::Interns,
    new: &crate::jir::Interns,
    id: mires_object::jir::interns::StrId,
) -> Option<mires_object::jir::interns::StrId> {
    let s = old.str(id)?;
    new.str_id(s)
}

#[inline]
fn remap_bytes_id(
    old: &crate::jir::Interns,
    new: &crate::jir::Interns,
    id: mires_object::jir::interns::BytesId,
) -> Option<mires_object::jir::interns::BytesId> {
    let b = old.bytes(id)?;
    new.bytes.find(b)
}

#[inline]
fn remap_source_fact_id(
    old: &crate::jir::Interns,
    new: &crate::jir::Interns,
    id: mires_object::jir::origin::SourceFactId,
) -> Option<mires_object::jir::origin::SourceFactId> {
    let sf = old.source_fact(id)?;
    let new_file = remap_str_id(old, new, sf.file)?;
    new.source_facts
        .find(&mires_object::jir::origin::SourceFact {
            file: new_file,
            line: sf.line,
            col: sf.col,
        })
}

fn remap_const_tree_interns(
    tree: &mut mires_object::jir::semantic::ConstTree,
    old: &crate::jir::Interns,
    new: &crate::jir::Interns,
) -> Option<()> {
    use mires_object::jir::semantic::{ConstTree, GlobalReference, StaticStep};

    match tree {
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => {}
        ConstTree::Str(id) => *id = remap_str_id(old, new, *id)?,
        ConstTree::Aggregate(fields)
        | ConstTree::Slice(fields)
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => {
            for f in fields {
                remap_const_tree_interns(f, old, new)?;
            }
        }
        ConstTree::Variant { fields, .. } => {
            for f in fields {
                remap_const_tree_interns(f, old, new)?;
            }
        }
        ConstTree::Reference(inner) => remap_const_tree_interns(inner, old, new)?,
        ConstTree::Global { target, .. } => match target {
            GlobalReference::Function(dir) => {
                dir.link_name = remap_str_id(old, new, dir.link_name)?
            }
            GlobalReference::Static(sref) => {
                sref.link_name = remap_str_id(old, new, sref.link_name)?
            }
            GlobalReference::Type(_) => {}
        },
        ConstTree::Dyn { data, vtable, .. } => {
            remap_const_tree_interns(data, old, new)?;
            *vtable = remap_str_id(old, new, *vtable)?;
        }
        ConstTree::StaticField { target, path } => {
            target.link_name = remap_str_id(old, new, target.link_name)?;
            if let StaticStep::Field(s) = &mut path.first {
                *s = remap_str_id(old, new, *s)?;
            }
            for step in &mut path.rest {
                if let StaticStep::Field(s) = step {
                    *s = remap_str_id(old, new, *s)?;
                }
            }
        }
        ConstTree::StaticSlice { target, path, .. } => {
            target.link_name = remap_str_id(old, new, target.link_name)?;
            for step in path {
                if let StaticStep::Field(s) = step {
                    *s = remap_str_id(old, new, *s)?;
                }
            }
        }
    }
    Some(())
}

fn remap_host_payload_interns(
    payload: &mut mires_object::jir::semantic::HostPayload,
    old: &crate::jir::Interns,
    new: &crate::jir::Interns,
) -> Option<()> {
    use mires_object::jir::semantic::HostPayload;
    match payload {
        HostPayload::Extern(id) | HostPayload::Block(id) => *id = remap_bytes_id(old, new, *id)?,
        HostPayload::Marker {
            section, helpers, ..
        } => {
            *section = remap_str_id(old, new, *section)?;
            for (key, helper) in helpers {
                *key = remap_str_id(old, new, *key)?;
                helper.link_name = remap_str_id(old, new, helper.link_name)?;
            }
        }
        HostPayload::Map { marker } => *marker = remap_str_id(old, new, *marker)?,
    }
    Some(())
}

fn remap_caller_loc_interns(
    loc: &mut mires_object::jir::origin::CallerLocation,
    old: &crate::jir::Interns,
    new: &crate::jir::Interns,
) -> Option<()> {
    if let mires_object::jir::origin::CallerLocation::Site(id) = loc {
        *id = remap_source_fact_id(old, new, *id)?;
    }
    Some(())
}

fn remap_op_interns(
    op: &mut mires_jir_ssa::repr::Op,
    old: &crate::jir::Interns,
    new: &crate::jir::Interns,
) -> Option<()> {
    use mires_jir_ssa::repr::{OpKind, RCallee};
    use mires_object::jir::semantic::{CallSemantic, DropGlue};

    match &mut op.kind {
        OpKind::Const(tree) => remap_const_tree_interns(tree, old, new)?,
        OpKind::Call {
            callee,
            track_caller,
            semantic,
            ..
        } => {
            match callee {
                RCallee::Direct { link_name, .. } => {
                    *link_name = remap_str_id(old, new, *link_name)?
                }
                RCallee::Foreign { symbol, .. } => *symbol = remap_str_id(old, new, *symbol)?,
                RCallee::Runtime { member, .. } => *member = remap_str_id(old, new, *member)?,
                RCallee::Indirect { .. } | RCallee::Virtual { .. } | RCallee::Nop => {}
            }
            remap_caller_loc_interns(track_caller, old, new)?;
            if let CallSemantic::Host(payload) = semantic {
                remap_host_payload_interns(payload, old, new)?;
            }
        }
        OpKind::Intrinsic {
            name,
            fallback,
            track_caller,
            ..
        } => {
            *name = remap_str_id(old, new, *name)?;
            if let Some(dir) = fallback {
                dir.link_name = remap_str_id(old, new, dir.link_name)?;
            }
            remap_caller_loc_interns(track_caller, old, new)?;
        }
        OpKind::Host { payload, .. } => remap_host_payload_interns(payload, old, new)?,
        OpKind::Drop { glue, .. } => {
            if let DropGlue::Direct(dir) = glue {
                dir.link_name = remap_str_id(old, new, dir.link_name)?;
            }
        }
        OpKind::Assert { track_caller, .. } => remap_caller_loc_interns(track_caller, old, new)?,
        OpKind::VtableEq { vtable, .. } => *vtable = remap_str_id(old, new, *vtable)?,
        OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_) => {}
    }
    Some(())
}

fn remap_invoke_op_interns(
    op: &mut mires_jir_ssa::repr::InvokeOp,
    old: &crate::jir::Interns,
    new: &crate::jir::Interns,
) -> Option<()> {
    use mires_jir_ssa::repr::{RCallee, ThrowingOpMut};
    use mires_object::jir::semantic::{CallSemantic, DropGlue};

    match op.as_throwing_mut() {
        ThrowingOpMut::Call {
            callee,
            track_caller,
            semantic,
            ..
        } => {
            match callee {
                RCallee::Direct { link_name, .. } => {
                    *link_name = remap_str_id(old, new, *link_name)?
                }
                RCallee::Foreign { symbol, .. } => *symbol = remap_str_id(old, new, *symbol)?,
                RCallee::Runtime { member, .. } => *member = remap_str_id(old, new, *member)?,
                RCallee::Indirect { .. } | RCallee::Virtual { .. } | RCallee::Nop => {}
            }
            remap_caller_loc_interns(track_caller, old, new)?;
            if let CallSemantic::Host(payload) = semantic {
                remap_host_payload_interns(payload, old, new)?;
            }
        }
        ThrowingOpMut::Intrinsic {
            name,
            fallback,
            track_caller,
            ..
        } => {
            *name = remap_str_id(old, new, *name)?;
            if let Some(dir) = fallback {
                dir.link_name = remap_str_id(old, new, dir.link_name)?;
            }
            remap_caller_loc_interns(track_caller, old, new)?;
        }
        ThrowingOpMut::Host { payload, .. } => remap_host_payload_interns(payload, old, new)?,
        ThrowingOpMut::Drop { glue, .. } => {
            if let DropGlue::Direct(dir) = glue {
                dir.link_name = remap_str_id(old, new, dir.link_name)?;
            }
        }
        ThrowingOpMut::Assert { track_caller, .. } => {
            remap_caller_loc_interns(track_caller, old, new)?
        }
        ThrowingOpMut::NativeVec(_) | ThrowingOpMut::SoaVec(_) => {}
    }
    Some(())
}

/// Remaps every `StrId`/`BytesId`/`SourceFactId` in `cached_func` from `old_interns` into
/// `new_interns` using O(1) `InternPool::find` lookups and re-verifies the function against
/// `new_interns` (fail-closed -> `None`).
fn remap_verified_func_interns(
    cached_func: &VerifiedFunc<AbiRewritten>,
    old_interns: &crate::jir::Interns,
    new_interns: &crate::jir::Interns,
) -> Option<VerifiedFunc<AbiRewritten>> {
    if std::ptr::eq(old_interns, new_interns) {
        return Some(cached_func.clone());
    }
    let cloned = cached_func.clone();
    let res = cloned.try_pass_tracked_with_interns(new_interns, |f| {
        // Touch `blocks_mut` unconditionally so `try_pass_tracked_with_interns` always runs full
        // verification against `new_interns` (even if numeric IDs happened to stay identical).
        for block in f.blocks_mut() {
            for op in &mut block.plain_ops {
                remap_op_interns(op, old_interns, new_interns)?;
            }
            if let mires_jir_ssa::repr::RTerm::Invoke { op, .. } = &mut block.term {
                remap_invoke_op_interns(op, old_interns, new_interns)?;
            }
        }
        Some(())
    });
    match res {
        Ok((verified, Some(()), _)) => Some(verified),
        _ => None,
    }
}

fn insert_partition_hoist_items(
    synth_items: Vec<LinkItem>,
    table: &mut BTreeMap<JsName, LinkItem>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    synthesized_names: &mut BTreeSet<JsName>,
    added_items: &mut bool,
) {
    let mut used_rt_helper = false;
    for synth in synth_items {
        if synth.refs.contains(crate::link::SHIM_NAMESPACE) {
            used_rt_helper = true;
        }
        defined.insert(synth.name.clone());
        live.insert(synth.name.clone());
        synthesized_names.insert(synth.name.clone());
        match table.entry(synth.name.clone()) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(synth);
                *added_items = true;
            }
            std::collections::btree_map::Entry::Occupied(slot) => {
                assert_eq!(
                    slot.get().js,
                    synth.js,
                    "invariant: content-hashed hoisted const `{}` must have identical JS across partitions",
                    slot.key().as_str()
                );
                assert_eq!(
                    slot.get().kind,
                    synth.kind,
                    "invariant: content-hashed hoisted const `{}` must have identical ItemKind across partitions",
                    slot.key().as_str()
                );
            }
        }
    }
    if used_rt_helper {
        let rt_name = JsName::new(crate::link::SHIM_NAMESPACE.to_owned());
        if defined.contains(&rt_name) && live.insert(rt_name) {
            *added_items = true;
        }
    }
}

struct PartitionHoistScope<'a> {
    num_groups: usize,
    item_to_group: &'a BTreeMap<JsName, GroupIdx>,
    hit_hoist_synth_names: &'a BTreeSet<JsName>,
    opts: &'a Opts,
    fat_str: bool,
}

fn run_thin_lto_partition_hoist_consts(
    world: &mut SynthWorldMut<'_>,
    lowered: &mut Vec<LoweredRow>,
    scope: &PartitionHoistScope<'_>,
    added_items: &mut bool,
) {
    let PartitionHoistScope {
        num_groups,
        item_to_group,
        hit_hoist_synth_names,
        opts,
        fat_str,
    } = *scope;
    let table = &mut *world.table;
    let defined = &mut *world.defined;
    let live = &mut *world.live;
    let synthesized_names = world
        .synthesized_names
        .as_deref_mut()
        .expect("invariant: ThinLTO partition hoisting records synthesized names");
    if !PassConfig::from_opts(opts).hoist_consts() || lowered.is_empty() || num_groups == 0 {
        return;
    }

    let total = lowered.len();
    let mut grouped_rows: Vec<Vec<(usize, LoweredRow)>> =
        (0..num_groups).map(|_| Vec::new()).collect();
    let mut ungrouped_rows: Vec<(usize, LoweredRow)> = Vec::new();
    for (orig_idx, row) in std::mem::take(lowered).into_iter().enumerate() {
        if let Some(&g_idx) = item_to_group.get(&row.name) {
            grouped_rows[g_idx.index()].push((orig_idx, row));
        } else {
            ungrouped_rows.push((orig_idx, row));
        }
    }

    // Exclude hit-partition hoisted consts from `reserved_names` so miss partitions hash
    // identical constants to identical `$ht_h*`/`$hc_h*`/`$fn_h*`/`$hu_h*` names across cold
    // and warm builds and deduplicate cleanly against `table`.
    let reserved_names: std::borrow::Cow<'_, BTreeSet<JsName>> = if hit_hoist_synth_names.is_empty()
    {
        std::borrow::Cow::Borrowed(defined)
    } else {
        std::borrow::Cow::Owned(
            defined
                .iter()
                .filter(|name| !hit_hoist_synth_names.contains(*name))
                .cloned()
                .collect(),
        )
    };
    let reserved_ref: &BTreeSet<JsName> = reserved_names.as_ref();

    struct PartitionHoistOutcome {
        restored: Vec<(usize, LoweredRow)>,
        synth_items: Vec<LinkItem>,
    }

    let run_one = |mut entries: Vec<(usize, LoweredRow)>| {
        if entries.is_empty() {
            return PartitionHoistOutcome {
                restored: entries,
                synth_items: Vec::new(),
            };
        }
        entries.sort_by(|a, b| a.1.name.cmp(&b.1.name));
        let indices: Vec<usize> = entries.iter().map(|(i, _)| *i).collect();
        let (mut rows, was_verified) = to_hoist_rows(entries.into_iter().map(|(_, r)| r).collect());
        let synth_items =
            crate::link::hoist_consts::run_partition_scoped(&mut rows, opts, fat_str, reserved_ref);
        let hoist_touched = !synth_items.is_empty();
        let rows = from_hoist_rows(rows, &was_verified, hoist_touched);
        let restored: Vec<(usize, LoweredRow)> = indices.into_iter().zip(rows).collect();
        PartitionHoistOutcome {
            restored,
            synth_items,
        }
    };

    let non_empty_groups = grouped_rows.iter().filter(|g| !g.is_empty()).count();
    let group_results: Vec<PartitionHoistOutcome> =
        if non_empty_groups > 1 && crate::par::num_threads() > 1 {
            grouped_rows.sort_by_key(|g| std::cmp::Reverse(g.len()));
            crate::par::map_owned(grouped_rows, run_one)
        } else {
            grouped_rows.into_iter().map(run_one).collect()
        };

    let mut ordered: Vec<Option<LoweredRow>> = (0..total).map(|_| None).collect();
    for (orig_idx, row) in ungrouped_rows {
        ordered[orig_idx] = Some(row);
    }
    for PartitionHoistOutcome {
        restored,
        synth_items,
    } in group_results
    {
        for (orig_idx, row) in restored {
            ordered[orig_idx] = Some(row);
        }
        insert_partition_hoist_items(
            synth_items,
            table,
            defined,
            live,
            synthesized_names,
            added_items,
        );
    }
    *lowered = ordered
        .into_iter()
        .map(|slot| slot.expect("invariant: every ThinLTO lowered row restored after hoist_consts"))
        .collect();
}

fn body_ref_needs_box_sym_non_enum(
    body_ref: Option<crate::item::BodyRef<'_>>,
    interns: Option<&crate::jir::Interns>,
) -> bool {
    let Some(body_ref) = body_ref else {
        return true;
    };
    match body_ref {
        crate::item::BodyRef::EvictedFn(header) => header.has_host_block_or_extern,
        crate::item::BodyRef::Decoded(body) => {
            crate::link::partition::body_needs_box_sym_non_enum(Some(body), interns)
        }
    }
}

fn effects_local_cache_key(
    fn_digest: mires_object::jir::hash::Hash128,
    options: crate::analysis::effects::EffectsOptions,
) -> mires_object::jir::hash::Hash128 {
    let mut h = mires_object::jir::hash::Hasher128::new();
    h.write(b"mires.phase_c.effects_local.v1\0");
    h.write(&crate::link::partition::cache::exe_fingerprint().to_bytes());
    h.write(&fn_digest.to_bytes());
    h.write(&[
        u8::from(options.has_custom_allocator),
        u8::from(options.has_unwinding_panic),
    ]);
    h.finish()
}

fn compute_thin_lto_b1_effects(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    track_panic_unwind: bool,
    pre_opt_scans: Option<&LookupMap<&str, Arc<CachedPreOptScan>>>,
    phase_c_cache: Option<&PhaseCAnalysesMemCache>,
) -> EffectsSummaries {
    let has_custom_allocator = table.values().any(|item| {
        matches!(
            item.allocator_provider,
            mires_object::item::AllocatorProvider::Custom
                | mires_object::item::AllocatorProvider::Conflict
        )
    });
    let options = crate::analysis::effects::EffectsOptions {
        has_custom_allocator,
        has_unwinding_panic: track_panic_unwind,
    };

    if let (Some(scans), Some(cache)) = (pre_opt_scans, phase_c_cache) {
        let ok_entries: Vec<(&JsName, &Func, Option<&crate::jir::Interns>)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                let func = res.as_ref().ok()?.as_func();
                let interns = table.get(name).and_then(|item| item.jir.interns());
                Some((name, func, interns))
            })
            .collect();
        let has_declined = funcs.len() != ok_entries.len();
        let keys: Vec<Option<mires_object::jir::hash::Hash128>> = ok_entries
            .iter()
            .map(|(name, _, _)| {
                scans
                    .get(name.as_str())
                    .map(|pre| effects_local_cache_key(pre.canonical_with_types_digest, options))
            })
            .collect();
        let present_keys: Vec<mires_object::jir::hash::Hash128> =
            keys.iter().copied().flatten().collect();
        let mut cached_hits = cache.get_effects_local_batch(&present_keys).into_iter();
        let mut resolved: Vec<Option<Arc<crate::analysis::effects::LocalEffectsSummary>>> =
            Vec::with_capacity(ok_entries.len());
        let mut miss_indices: Vec<usize> = Vec::new();
        for (idx, key) in keys.iter().enumerate() {
            let hit = if key.is_some() {
                cached_hits.next().flatten()
            } else {
                None
            };
            if hit.is_none() {
                miss_indices.push(idx);
            }
            resolved.push(hit);
        }
        if !miss_indices.is_empty() {
            let computed: Vec<(usize, Arc<crate::analysis::effects::LocalEffectsSummary>)> =
                if miss_indices.len() > 16 && crate::par::num_threads() > 1 {
                    crate::par::map(&miss_indices, |&idx| {
                        let (_, func, interns) = ok_entries[idx];
                        (
                            idx,
                            Arc::new(crate::analysis::effects::extract_local_effects(
                                func, interns, options,
                            )),
                        )
                    })
                } else {
                    miss_indices
                        .iter()
                        .map(|&idx| {
                            let (_, func, interns) = ok_entries[idx];
                            (
                                idx,
                                Arc::new(crate::analysis::effects::extract_local_effects(
                                    func, interns, options,
                                )),
                            )
                        })
                        .collect()
                };
            let mut to_insert = Vec::with_capacity(computed.len());
            for (idx, local) in computed {
                if let Some(k) = keys[idx] {
                    to_insert.push((k, Arc::clone(&local)));
                }
                resolved[idx] = Some(local);
            }
            if !to_insert.is_empty() {
                cache.insert_effects_local_batch(to_insert);
            }
        }
        let ordered: Vec<(&JsName, &crate::analysis::effects::LocalEffectsSummary)> = ok_entries
            .iter()
            .zip(resolved.iter())
            .map(|(&(name, _, _), slot)| {
                (
                    name,
                    slot.as_deref()
                        .expect("invariant: every ok function produced a LocalEffectsSummary"),
                )
            })
            .collect();
        return crate::analysis::effects::compute_from_local_summaries(&ordered, has_declined);
    }

    let interns_map: BTreeMap<JsName, &crate::jir::Interns> = funcs
        .keys()
        .filter_map(|name| {
            table
                .get(name)
                .and_then(|item| item.jir.interns())
                .map(|interns| (name.clone(), interns))
        })
        .collect();
    crate::analysis::effects::compute_parallel_with_options(funcs, &interns_map, options)
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct HostBoxEffects {
    /// May transitively execute `box_ref`, `box_val`, or `box_alive` (observes `$b < 0`,
    /// harmless inside an outer `BoxRef` where `$b >= 0`, but observable inside an outer `BoxMut`).
    may_shared_box: bool,
    /// May transitively execute `box_mut`, `box_take`, `box_drop`, `box_replace`, or any
    /// opaque/external/JS/virtual/indirect call that could mutate or inspect `HostBox.$b`.
    may_mut_or_opaque: bool,
}

impl HostBoxEffects {
    const NONE: Self = Self {
        may_shared_box: false,
        may_mut_or_opaque: false,
    };
    const OPAQUE: Self = Self {
        may_shared_box: true,
        may_mut_or_opaque: true,
    };
}

fn is_pure_noop_drop_op(
    op: &crate::jir::repr::Op,
    interns: &crate::jir::Interns,
    noop: &BTreeSet<JsName>,
) -> bool {
    use crate::jir::repr::{OpKind, RCallee};
    use crate::jir::semantic::DropGlue;

    match &op.kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::SpillRead(_)
        | OpKind::VtableEq { .. } => true,
        OpKind::NativeRc(rc) => rc.effects().is_pure(),
        OpKind::NativeVec(nv) => nv.effects().is_pure(),
        OpKind::SoaVec(soa) => soa.effects().is_pure(),
        OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => true,
        OpKind::Drop {
            glue: DropGlue::Direct(target),
            ..
        } => interns
            .str(target.link_name)
            .is_some_and(|sym| noop.contains(sym)),
        OpKind::Call {
            callee: RCallee::Nop,
            ..
        } => true,
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            semantic,
            ..
        } if semantic.host_payload().is_none() => interns
            .str(*link_name)
            .is_some_and(|sym| noop.contains(sym)),
        _ => false,
    }
}

/// Computes the set of drop-glue / container-drop functions proven to have zero observable
/// effects, unwinds, or aborts across the whole ThinLTO program.
#[expect(
    clippy::too_many_arguments,
    reason = "needs whole-program table, funcs, effects, repr, soa, and per-group heap plans"
)]
fn compute_thin_lto_noop_drop_glues(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    effects: Option<&EffectsSummaries>,
    repr: &ReprOutcome,
    soa: Option<&SoaPlan>,
    default_heap: &HeapPlan,
    item_to_group: &BTreeMap<JsName, GroupIdx>,
    group_heaps: &IndexVec<GroupIdx, Option<HeapPlan>>,
) -> BTreeSet<JsName> {
    use crate::jir::repr::RTerm;
    use crate::jir::semantic::{BodySemantic, StandardOperation};
    use crate::jir::types::RepresentationCandidate;

    let mut noop: BTreeSet<JsName> = repr.noop_drop_glues.clone();
    for (name, body) in &repr.bodies {
        if body.statements.is_empty() {
            noop.insert(name.clone());
        }
    }
    let mut candidate_glues: Vec<JsName> = Vec::new();
    for (name, item) in table {
        if soa.is_some_and(|s| !s.is_empty() && s.is_noop_drop_fn(name)) {
            noop.insert(name.clone());
            continue;
        }
        let Some(body_ref) = item.jir.body_ref() else {
            continue;
        };
        let Some(semantic) = body_ref.semantic() else {
            continue;
        };
        let heap = item_to_group
            .get(name)
            .and_then(|&g| group_heaps[g].as_ref())
            .unwrap_or(default_heap);
        match semantic {
            BodySemantic::DropGlue { ty, .. } => {
                if !repr.bodies.contains_key(name)
                    && effects
                        .and_then(|e| e.usable(name))
                        .is_some_and(crate::analysis::effects::Summary::is_deletable_when_unused)
                {
                    noop.insert(name.clone());
                    continue;
                }
                if let Some(interns) = item.jir.interns() {
                    let no_vec_heap;
                    let eff_heap = if heap.non_rc_raw_alloc_reachable() && heap.native_vec_enabled()
                    {
                        no_vec_heap = heap.without_native_vec();
                        &no_vec_heap
                    } else {
                        heap
                    };
                    let is_noop_str = heap.native_string_enabled()
                        && interns
                            .types
                            .get(ty)
                            .is_some_and(|d| d.candidate() == RepresentationCandidate::String);
                    let is_noop_unboxed_box = crate::analysis::heap::is_drop_free_unboxed_box_ty(
                        &interns.types,
                        ty,
                        heap,
                    );
                    let is_noop_ty = !crate::analysis::heap::ty_effectively_needs_drop_for_heap(
                        &interns.types,
                        ty,
                        eff_heap,
                        &repr.committed_rcfree_types,
                    );
                    if is_noop_str || is_noop_unboxed_box || is_noop_ty {
                        noop.insert(name.clone());
                        continue;
                    }
                }
                if !repr.bodies.contains_key(name)
                    && !noop.contains(name)
                    && funcs.get(name).is_some_and(Result::is_ok)
                {
                    candidate_glues.push(name.clone());
                }
            }
            BodySemantic::StdContainerDrop | BodySemantic::Standard(StandardOperation::BoxDrop) => {
                if let (Some(sig), Some(interns)) = (body_ref.fn_signature(), item.jir.interns()) {
                    if interns.types.is_zst(sig.result) {
                        if let [arg0] = sig.arguments.as_slice() {
                            if let Some(pt) =
                                crate::lower::js::value::pointee_of(&interns.types, *arg0)
                            {
                                if heap.is_unboxed_box_ty(&interns.types, pt) {
                                    noop.insert(name.clone());
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    loop {
        let mut changed = false;
        candidate_glues.retain(|name| {
            let Some(Ok(vf)) = funcs.get(name) else {
                return false;
            };
            let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
                return false;
            };
            let is_noop = vf.blocks.iter().all(|block| {
                !matches!(block.term, RTerm::Throw(_))
                    && block
                        .all_ops()
                        .all(|op| is_pure_noop_drop_op(op, interns, &noop))
            });
            if is_noop {
                noop.insert(name.clone());
                changed = true;
                false
            } else {
                true
            }
        });
        if !changed {
            break;
        }
    }
    noop
}

/// Identifies `BodySemantic::JsMarshalFromJs` items whose lowered JS body is the pure identity
/// `function ($p0) { return $p0; }` under the active `Opts::boundary_checks()`, `HeapPlan`, and
/// `StrWireRepr`.
#[expect(
    clippy::too_many_arguments,
    reason = "matches lower_js_marshal_from_js inputs (table, live, heap, str_region, opts)"
)]
fn compute_thin_lto_identity_marshals(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    miss_groups: &IndexVec<GroupIdx, crate::link::thin_lto::stage2::ThinLtoMissGroup>,
    item_to_group: &BTreeMap<JsName, GroupIdx>,
    group_heaps: &IndexVec<GroupIdx, Option<HeapPlan>>,
    default_heap: &HeapPlan,
    str_region: &InstalledStrRegion,
    opts: &Opts,
) -> BTreeSet<JsName> {
    use crate::jir::semantic::BodySemantic;
    use crate::lower::js::export_boundary::BoundaryCx;

    let mut out = BTreeSet::new();
    let boundary_checks = opts.boundary_checks();
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(body_ref) = item.jir.body_ref() else {
            continue;
        };
        if body_ref.semantic() != Some(BodySemantic::JsMarshalFromJs) {
            continue;
        }
        let Some(sig) = body_ref.fn_signature() else {
            continue;
        };
        if sig.arguments.len() != 1 {
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let g = item_to_group.get(name).copied();
        let heap = g
            .and_then(|gi| group_heaps[gi].as_ref())
            .unwrap_or(default_heap);
        let abi_plan = g.and_then(|gi| miss_groups[gi].abi.plan());
        let str_repr = str_region.str_repr_for(name, abi_plan);
        let boundary = BoundaryCx {
            table: &interns.types,
            interns,
            heap,
            str_repr,
        };
        if crate::lower::js::host::is_identity_marshal_from_js_body(
            &boundary,
            sig.result,
            boundary_checks,
        ) {
            out.insert(name.clone());
        }
    }
    out
}

fn is_safe_host_box_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "abort"
            | "unreachable"
            | "assume"
            | "likely"
            | "unlikely"
            | "cold_path"
            | "black_box"
            | "forget"
            | "transmute"
            | "size_of"
            | "align_of"
            | "min_align_of"
            | "size_of_val"
            | "min_align_of_val"
            | "needs_drop"
            | "type_id"
            | "type_name"
            | "caller_location"
            | "discriminant_value"
            | "variant_count"
            | "assert_inhabited"
            | "assert_zero_valid"
            | "assert_mem_uninitialized_valid"
            | "copy"
            | "copy_nonoverlapping"
            | "write_bytes"
            | "raw_eq"
            | "compare_bytes"
            | "arith_offset"
            | "offset"
            | "ptr_offset_from"
            | "ptr_offset_from_unsigned"
            | "ptr_guaranteed_cmp"
            | "ctlz"
            | "ctlz_nonzero"
            | "cttz"
            | "cttz_nonzero"
            | "ctpop"
            | "bswap"
            | "bitreverse"
            | "rotate_left"
            | "rotate_right"
            | "exact_div"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "saturating_add"
            | "saturating_sub"
            | "integer_min"
            | "integer_max"
            | "unchecked_add"
            | "unchecked_sub"
            | "unchecked_mul"
            | "unchecked_div"
            | "unchecked_rem"
            | "unchecked_shl"
            | "unchecked_shr"
            | "disjoint_bitor"
            | "add_with_overflow"
            | "sub_with_overflow"
            | "mul_with_overflow"
            | "minimumf32"
            | "maximumf32"
            | "minimumf64"
            | "maximumf64"
            | "minimum_number_nsz_f32"
            | "maximum_number_nsz_f32"
            | "minimum_number_nsz_f64"
            | "maximum_number_nsz_f64"
            | "fabsf32"
            | "fabsf64"
            | "copysignf32"
            | "copysignf64"
            | "sqrtf32"
            | "sqrtf64"
            | "floorf32"
            | "floorf64"
            | "ceilf32"
            | "ceilf64"
            | "truncf32"
            | "truncf64"
            | "roundf32"
            | "roundf64"
            | "round_ties_even_f32"
            | "round_ties_even_f64"
            | "sinf32"
            | "sinf64"
            | "cosf32"
            | "cosf64"
            | "expf32"
            | "expf64"
            | "exp2f32"
            | "exp2f64"
            | "logf32"
            | "logf64"
            | "log2f32"
            | "log2f64"
            | "log10f32"
            | "log10f64"
            | "powf32"
            | "powf64"
            | "powif32"
            | "powif64"
            | "fmaf32"
            | "fmaf64"
            | "fmuladdf32"
            | "fmuladdf64"
            | "fadd_fast"
            | "fsub_fast"
            | "fmul_fast"
            | "fdiv_fast"
            | "frem_fast"
            | "fadd_algebraic"
            | "fsub_algebraic"
            | "fmul_algebraic"
            | "fdiv_algebraic"
            | "frem_algebraic"
            | "float_to_int_unchecked"
            | "select_unpredictable"
    )
}

fn is_safe_host_box_sysroot_runtime(name: &str, track_panic_unwind: bool) -> bool {
    if name == "js_panic_error" {
        return !track_panic_unwind;
    }
    matches!(
        name,
        "js_abort"
            | "_cap_overflow"
            | "js_unwind_depth"
            | "js_set_unwind_depth"
            | "js_now_ms"
            | "js_epoch_ms"
            | "js_eprint_str"
            | "js_log_i32"
            | "js_log_i64"
            | "js_log_f64"
            | "js_log_bool"
            | "js_log_str"
            | "sb_new"
            | "sb_push"
            | "sb_push_char"
            | "sb_take"
            | "js_getrandom_bytes"
            | "host_str_to_lowercase"
            | "host_str_to_uppercase"
    )
}

fn is_safe_host_box_standard_op(op: crate::jir::semantic::StandardOperation) -> bool {
    use crate::jir::semantic::StandardOperation as S;
    matches!(
        op,
        S::VecNew
            | S::VecWithCapacity
            | S::VecLen
            | S::VecIsEmpty
            | S::VecCapacity
            | S::VecAsSlice
            | S::VecAsMutSlice
            | S::VecPush
            | S::VecPushMut
            | S::VecReserve
            | S::VecReserveExact
            | S::NativeVecNew
            | S::NativeVecWithCapacity
            | S::NativeVecCapacity
            | S::NativeVecAsPtr
            | S::NativeVecAsMutPtr
            | S::NativeVecAsSlice
            | S::NativeVecAsMutSlice
            | S::NativeVecPush
            | S::NativeVecPushMut
            | S::NativeVecReserve
            | S::NativeVecReserveExact
            | S::NativeVecTryReserve
            | S::NativeVecTryReserveExact
            | S::NativeVecShrinkTo
            | S::NativeVecTryShrinkTo
            | S::NativeVecGrowOne
            | S::StringNew
            | S::StringWithCapacity
            | S::StringLen
            | S::StringCapacity
            | S::StringAsStr
            | S::StringPush
            | S::StringPushStr
            | S::StringClear
            | S::NativeStrNew
            | S::NativeStrWithCapacity
            | S::NativeStrFromStr
            | S::NativeStrLen
            | S::NativeStrCapacity
            | S::NativeStrAsStr
            | S::NativeStrPush
            | S::NativeStrPushStr
            | S::NativeStrReserve
            | S::NativeStrShrinkTo
            | S::NativeStrClear
            | S::NativeStrTruncate
            | S::NativeStrPop
            | S::StrLen
            | S::StrIsCharBoundary
            | S::StrIsAscii
            | S::SliceIsAscii
            | S::StrByteAt
            | S::StrSliceUnchecked
            | S::StrEq
            | S::StrCmp
            | S::StrPartialCmp
            | S::StrStartsWith
            | S::StrEndsWith
            | S::StrContains
            | S::BstrEq
            | S::BstrCmp
            | S::BstrStartsWith
            | S::BstrEndsWith
            | S::BstrContains
            | S::BoxNew
            | S::RcNew
            | S::RcClone
            | S::RcDeref
            | S::RcStrongCount
            | S::RcPtrEq
            | S::RcSameAlloc
            | S::NativeRcNew
            | S::NativeRcClone
            | S::NativeRcDeref
            | S::NativeRcStrongCount
            | S::NativeRcWeakCount
            | S::NativeRcDowngrade
            | S::NativeRcGetMutUnchecked
            | S::NativeRcIsUnique
            | S::NativeRcAsPtr
            | S::NativeRcIncStrong
            | S::NativeWeakNew
            | S::NativeWeakClone
            | S::NativeWeakUpgrade
            | S::NativeWeakStrongCount
            | S::NativeWeakWeakCount
            | S::NativeWeakPtrEq
            | S::NativeWeakAsPtr
            | S::RefCellNew
            | S::RefCellBorrow
            | S::RefCellBorrowMut
            | S::RefCellRefDeref
            | S::RefCellRefMutDeref
            | S::RefCellRefMutDerefMut
            | S::RefCellGetMut
            | S::RefCellReplace
            | S::RefCellIntoInner
            | S::CellSwap
            | S::BTreeMapLen
            | S::BTreeMapIsEmpty
            | S::TypeIdEq
            | S::TypeIdPartialEq
            | S::TypeIdPartialNe
            | S::PanicHasCustomHook
            | S::RcFromVec
            | S::RcFromSliceCopy
            | S::RcFromBox
            | S::RcFromStr
            | S::RcFromString
    )
}

fn is_safe_native_body_rt_helper(prop: &str, track_panic_unwind: bool) -> bool {
    if prop == "js_panic_error" {
        return !track_panic_unwind;
    }
    if prop.starts_with("box_")
        || prop.starts_with("cb_")
        || prop.starts_with("host_")
        || matches!(prop, "settled" | "js_catch_unwind" | "_drop_fr")
    {
        return false;
    }
    prop.starts_with("bt_")
        || prop.starts_with("_bt_")
        || prop.starts_with("hm_")
        || prop.starts_with("hs_")
        || prop.starts_with("t1_")
        || prop.starts_with("_t1_")
        || prop.starts_with("nv_")
        || prop.starts_with("_nv_")
        || prop.starts_with("bstr_")
        || prop.starts_with("_bstr_")
        || prop.starts_with("utf8_")
        || prop.starts_with("utf16_")
        || prop.starts_with("rc_")
        || prop.starts_with("cell_")
        || matches!(
            prop,
            "js_abort"
                | "_cap_overflow"
                | "_set_prop"
                | "shallow_clone"
                | "deep_clone"
                | "_blk_get"
                | "_boxes"
                | "alloc_obj"
                | "slot"
                | "unwrap_or_abort"
                | "map_keys"
                | "map_values"
        )
}

/// Non-callable JS built-in bindings and compiler-synthesized module-scope immutable sentinel
/// symbols (`arguments`, `$sn` SentinelNone, `$er` ErrBox tag, `$se` SentinelResult, plus
/// collision-suffixed `$sn$N`/`$er$N`/`$se$N`) safe to reference as values inside a `NativeBody`
/// when not shadowed by a `LinkItem` in `table` (still rejected if invoked as callees in
/// `Expr::Call`).
fn is_safe_native_body_value_ident(id: &str, table: &BTreeMap<JsName, LinkItem>) -> bool {
    if id == "arguments" {
        return true;
    }
    let is_sentinel = matches!(id, "$sn" | "$se" | "$er")
        || id
            .strip_prefix("$sn$")
            .or_else(|| id.strip_prefix("$se$"))
            .or_else(|| id.strip_prefix("$er$"))
            .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()));
    is_sentinel && !table.contains_key(id)
}

fn is_js_builtin_ident(id: &str) -> bool {
    matches!(
        id,
        "__rt"
            | "globalThis"
            | "Map"
            | "Set"
            | "Array"
            | "Object"
            | "Math"
            | "Number"
            | "String"
            | "BigInt"
            | "Boolean"
            | "Error"
            | "TypeError"
            | "RangeError"
            | "Uint8Array"
            | "Int8Array"
            | "Uint16Array"
            | "Int16Array"
            | "Uint32Array"
            | "Int32Array"
            | "Float32Array"
            | "Float64Array"
            | "Reflect"
            | "Symbol"
            | "undefined"
            | "NaN"
            | "Infinity"
    )
}

fn is_safe_native_body_method(prop: &str) -> bool {
    matches!(
        prop,
        "get"
            | "set"
            | "has"
            | "delete"
            | "add"
            | "clear"
            | "keys"
            | "values"
            | "entries"
            | "push"
            | "pop"
            | "shift"
            | "unshift"
            | "slice"
            | "splice"
            | "fill"
            | "copyWithin"
            | "subarray"
            | "indexOf"
            | "includes"
            | "from"
            | "isArray"
            | "is"
            | "defineProperty"
            | "create"
            | "charCodeAt"
            | "startsWith"
            | "endsWith"
            | "toLowerCase"
            | "toUpperCase"
            | "trim"
            | "repeat"
            | "next"
            | "min"
            | "max"
            | "floor"
            | "ceil"
            | "imul"
            | "clz32"
            | "fround"
            | "trunc"
    )
}

fn scan_native_body_host_box(
    body: &crate::plan::native_types::NativeBody,
    table: &BTreeMap<JsName, LinkItem>,
    track_panic_unwind: bool,
) -> (HostBoxEffects, BTreeSet<JsName>) {
    use mires_jsast::jsast::{visit_bindings, walk_expr, walk_stmt, Expr, Stmt, Visit};

    let mut locals: HashSet<String> = body.parameters.iter().cloned().collect();
    for stmt in &body.statements {
        visit_bindings(stmt, &mut |name| {
            locals.insert(name.to_owned());
        });
    }

    struct Scanner<'a> {
        locals: &'a HashSet<String>,
        table: &'a BTreeMap<JsName, LinkItem>,
        track_panic_unwind: bool,
        eff: HostBoxEffects,
        edges: BTreeSet<JsName>,
    }

    impl Visit for Scanner<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.eff.may_mut_or_opaque {
                return;
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if self.eff.may_mut_or_opaque {
                return;
            }
            match expr {
                Expr::Raw(_) => {
                    self.eff = HostBoxEffects::OPAQUE;
                    return;
                }
                Expr::Call(callee, args) | Expr::New(callee, args) => {
                    let callee_safe = match callee.as_ref() {
                        Expr::Ident(id) => {
                            if self.locals.contains(id) {
                                false
                            } else if is_js_builtin_ident(id) {
                                true
                            } else {
                                self.edges.insert(JsName::new(id.clone()));
                                true
                            }
                        }
                        Expr::Member(base, prop) => {
                            let is_rt = matches!(base.as_ref(), Expr::Ident(b) if b == "__rt")
                                || matches!(
                                    base.as_ref(),
                                    Expr::Member(g, r)
                                        if matches!(g.as_ref(), Expr::Ident(gn) if gn == "globalThis")
                                            && r == "__rt"
                                );
                            if is_rt {
                                is_safe_native_body_rt_helper(prop, self.track_panic_unwind)
                            } else {
                                self.visit_expr(base);
                                is_safe_native_body_method(prop)
                            }
                        }
                        Expr::Arrow(_, _) => {
                            self.visit_expr(callee);
                            true
                        }
                        _ => false,
                    };
                    if !callee_safe {
                        self.eff = HostBoxEffects::OPAQUE;
                        return;
                    }
                    for arg in args {
                        match arg {
                            jsast::ArgOrElem::Value(e) | jsast::ArgOrElem::Spread(e) => {
                                self.visit_expr(e);
                            }
                        }
                    }
                    return;
                }
                Expr::Ident(id) => {
                    if !self.locals.contains(id)
                        && !is_js_builtin_ident(id)
                        && !is_safe_native_body_value_ident(id, self.table)
                        && !self.table.get(id.as_str()).is_some_and(|it| {
                            matches!(
                                it.kind,
                                mires_object::item::ItemKind::Static
                                    | mires_object::item::ItemKind::Const
                            )
                        })
                    {
                        self.edges.insert(JsName::new(id.clone()));
                    }
                    return;
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let mut scanner = Scanner {
        locals: &locals,
        table,
        track_panic_unwind,
        eff: HostBoxEffects::NONE,
        edges: BTreeSet::new(),
    };
    for stmt in &body.statements {
        scanner.visit_stmt(stmt);
    }
    (scanner.eff, scanner.edges)
}

/// Returns `true` iff `root_ty` cannot carry any user ADT (which could implement `Debug`/
/// `Display`/`Drop`), user callback, `FnDef`, trait object (`&dyn Debug`), function pointer
/// (`fmt::Arguments`), raw pointer, `HostBox`, or opaque JS handle.
fn is_callback_free_panic_param_ty(
    types: &crate::jir::types::TypeTable,
    root_ty: crate::jir::semantic::TypeId,
    std_idx: &crate::analysis::std_index::StdCrateIndex,
) -> bool {
    use crate::jir::types::{AdtKind, BoundaryKind, TypeKind};

    let mut visited = BTreeSet::new();
    let mut stack = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let Some(desc) = types.get(ty) else {
            return false;
        };
        if matches!(
            desc.boundary_kind(),
            BoundaryKind::HostAny
                | BoundaryKind::JsObject
                | BoundaryKind::Opaque
                | BoundaryKind::JsFn
                | BoundaryKind::Promise
                | BoundaryKind::TypedPromise
                | BoundaryKind::HostBox
                | BoundaryKind::DisposableCallback
                | BoundaryKind::JsCallback
        ) {
            return false;
        }
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
        }
        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never => {}
            TypeKind::Reference { pointee, .. }
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Slice(pointee)
            | TypeKind::Pattern(pointee) => stack.push(*pointee),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Adt {
                def, args, kind, ..
            } => {
                // Only authenticated `core` ADTs (e.g. `BorrowError`, `AssertKind`, `Option<&str>`)
                // are permitted; user ADTs may carry custom `Debug`/`Display`/`Drop` impls.
                if !std_idx.auth_core.contains(&def.crate_id) {
                    return false;
                }
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } => {
                        stack.extend(fields.iter().map(|f| f.ty));
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                    AdtKind::Union { .. } | AdtKind::Opaque => return false,
                }
            }
            TypeKind::RawPointer { .. }
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => return false,
        }
    }
    true
}

/// Returns `true` iff `item` is an authenticated, abort-only diverging (`-> !`) panic helper
/// that cannot invoke any user callback, custom panic hook, custom allocator, user `Debug`/`Display`
/// formatter, or `HostBox` operation before aborting under `panic = "abort"`.
fn is_authenticated_abort_only_panic_item(
    item: &LinkItem,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    std_idx: &crate::analysis::std_index::StdCrateIndex,
) -> bool {
    use crate::jir::repr::{OpKind, RCallee};
    use crate::jir::semantic::{BodySemantic, DropGlue};
    use crate::jir::types::TypeKind;

    if item.kind != mires_object::object::ItemKind::Fn {
        return false;
    }
    let (Some(body_ref), Some(interns)) = (item.jir.body_ref(), item.jir.interns()) else {
        return false;
    };
    let Some(sig) = body_ref.fn_signature() else {
        return false;
    };
    let returns_never = matches!(
        interns
            .types
            .get(interns.types.peeled(sig.result))
            .map(|d| &d.kind),
        Some(TypeKind::Never)
    );
    if !returns_never {
        return false;
    }
    // Even for authenticated stdlib items, if SSA is present verify it never touches `Host` ops,
    // indirect/virtual calls, user-crate direct calls, or user-crate drop glues.
    if let Some(Ok(vf)) = funcs.get(&item.name) {
        let has_unsafe_op = vf.blocks.iter().any(|block| {
            block.all_ops().any(|op| match &op.kind {
                OpKind::Host { .. } => true,
                OpKind::Call {
                    callee, semantic, ..
                } => {
                    if semantic.host_payload().is_some() {
                        return true;
                    }
                    match callee {
                        RCallee::Nop => false,
                        RCallee::Runtime { sysroot: true, .. } => false,
                        RCallee::Runtime { sysroot: false, .. }
                        | RCallee::Indirect { .. }
                        | RCallee::Virtual { .. } => true,
                        RCallee::Direct {
                            item: c_item,
                            link_name,
                        } => {
                            if std_idx.auth_core.contains(&c_item.definition.crate_id) {
                                false
                            } else {
                                interns.str(*link_name).is_none_or(|sym| {
                                    table.get(sym).is_none_or(|it| {
                                        it.jir.semantic() != Some(BodySemantic::PanicImpl)
                                    })
                                })
                            }
                        }
                        RCallee::Foreign { symbol, .. } => interns.str(*symbol).is_none_or(|sym| {
                            table
                                .get(sym)
                                .is_none_or(|it| it.jir.semantic() != Some(BodySemantic::PanicImpl))
                        }),
                    }
                }
                OpKind::Drop { glue, .. } => match glue {
                    DropGlue::None => false,
                    DropGlue::Direct(d) => !std_idx.auth_core.contains(&d.item.definition.crate_id),
                    DropGlue::Dynamic => true,
                },
                OpKind::NativeRc(rc) => rc.effects().calls_unknown(),
                OpKind::NativeVec(nv) => nv.effects().calls_unknown(),
                OpKind::SoaVec(soa) => soa.effects().calls_unknown(),
                _ => false,
            })
        });
        if has_unsafe_op {
            return false;
        }
    }
    if body_ref.semantic() == Some(BodySemantic::PanicImpl) {
        // Evicted/synthesized `PanicImpl` with no refs (or only `__rt` / `js_abort`).
        return !funcs.contains_key(&item.name)
            && item
                .refs
                .iter()
                .all(|r| matches!(r.as_str(), "__rt" | "js_abort"));
    }
    let crate_id = body_ref.item().definition.crate_id;
    if !std_idx.auth_core.contains(&crate_id)
        || !sig
            .arguments
            .iter()
            .all(|&arg_ty| is_callback_free_panic_param_ty(&interns.types, arg_ty, std_idx))
    {
        return false;
    }
    // When SSA was evicted, also verify every referenced function belongs to authenticated `core`,
    // `PanicImpl`, or abort-only sysroot runtime helpers (blocks evicted zero-arg `core` generics
    // calling a user trait impl).
    if !funcs.contains_key(&item.name) {
        let has_non_core_fn_ref = item.refs.iter().any(|r| {
            if matches!(r.as_str(), "__rt" | "js_abort" | "js_panic_error") {
                return false;
            }
            match table.get(r) {
                Some(it) if it.kind != mires_object::object::ItemKind::Fn => false,
                Some(it) => it.jir.body_ref().is_none_or(|b| {
                    !std_idx.auth_core.contains(&b.item().definition.crate_id)
                        && b.semantic() != Some(BodySemantic::PanicImpl)
                }),
                None => true,
            }
        });
        if has_non_core_fn_ref {
            return false;
        }
    }
    true
}

/// Computes interprocedural `HostBox`-reentrancy summaries (`SharedSafe` / `MutSafe`) over all
/// offered functions, `repr.bodies`, `repr.rc_cell_ops`, `noop_drop_glues`, and `identity_marshals`.
///
/// Strictly fail-closed: any opaque host call, `js!{}` block, `BoxMut`/`BoxTake`/`BoxDrop`/
/// `box_replace`, virtual call, indirect fn-pointer call, custom allocator, or unresolved callee
/// sets `may_mut_or_opaque = true`. Under `panic = "abort"` (`!track_panic_unwind`) with no custom
/// panic hook and no custom allocator, authenticated abort-only diverging (`-> !`) panic helpers
/// cannot mutate `HostBox` before terminating and are treated as `HostBoxEffects::NONE`; under
/// `panic = "unwind"` (`track_panic_unwind == true`), unwinding panic paths fail closed.
#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "exhaustive fail-closed OpKind/HostIntrinsic/RCallee transfer plus reverse-BFS fixpoint"
)]
fn compute_thin_lto_host_box_effects(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    live: &BTreeSet<JsName>,
    effects: Option<&EffectsSummaries>,
    repr: &ReprOutcome,
    noop_drop_glues: &BTreeSet<JsName>,
    identity_marshals: &BTreeSet<JsName>,
    track_panic_unwind: bool,
) -> BTreeMap<JsName, HostBoxEffects> {
    use crate::jir::repr::{OpKind, RCallee};
    use crate::jir::semantic::{
        BodySemantic, CallSemantic, DropGlue, HostPayload, ItemId, StandardOperation, TypeId,
    };
    use crate::jir::types::TypeKind;
    use mires_marker_abi::host::{HostIntrinsic, HOST_PREFIX, MAP_PREFIX};

    let has_custom_allocator = table.values().any(|item| {
        matches!(
            item.allocator_provider,
            mires_object::item::AllocatorProvider::Custom
                | mires_object::item::AllocatorProvider::Conflict
        )
    });
    let has_custom_panic_hook = if live.is_empty() {
        table.values().any(|item| {
            item.jir.semantic() == Some(BodySemantic::Standard(StandardOperation::PanicHookInstall))
        })
    } else {
        live.iter().any(|name| {
            table.get(name).is_some_and(|item| {
                item.jir.semantic()
                    == Some(BodySemantic::Standard(StandardOperation::PanicHookInstall))
            })
        })
    };
    let abort_only_panics_safe =
        !track_panic_unwind && !has_custom_panic_hook && !has_custom_allocator;
    let std_idx = abort_only_panics_safe.then(|| {
        let mut idx = crate::analysis::std_index::StdCrateIndex::discover(table);
        for item in table.values() {
            if let Some(body_ref) = item.jir.body_ref() {
                if matches!(
                    body_ref.semantic(),
                    Some(BodySemantic::Standard(
                        StandardOperation::RefCellNew
                            | StandardOperation::RefCellBorrow
                            | StandardOperation::RefCellBorrowMut
                            | StandardOperation::RefCellRefDeref
                            | StandardOperation::RefCellRefMutDeref
                            | StandardOperation::RefCellRefMutDerefMut
                            | StandardOperation::RefCellIntoInner
                            | StandardOperation::RefCellGetMut
                            | StandardOperation::RefCellReplace
                    ))
                ) {
                    idx.auth_core.insert(body_ref.item().definition.crate_id);
                }
            }
        }
        idx
    });

    let mut by_item: BTreeMap<ItemId, Vec<JsName>> = BTreeMap::new();
    let mut drop_glue_by_ty: BTreeMap<TypeId, JsName> = BTreeMap::new();
    for (name, item) in table {
        if let Some(body_ref) = item.jir.body_ref() {
            if body_ref.is_function() {
                by_item
                    .entry(body_ref.item())
                    .or_default()
                    .push(name.clone());
                if let Some(BodySemantic::DropGlue { ty, .. }) = body_ref.semantic() {
                    drop_glue_by_ty.entry(ty).or_insert_with(|| name.clone());
                }
            }
        }
    }

    let mut local_eff: BTreeMap<JsName, HostBoxEffects> = BTreeMap::new();
    let mut edges: BTreeMap<JsName, BTreeSet<JsName>> = BTreeMap::new();

    for name in noop_drop_glues {
        local_eff.insert(name.clone(), HostBoxEffects::NONE);
    }
    for name in identity_marshals {
        local_eff
            .entry(name.clone())
            .or_insert(HostBoxEffects::NONE);
    }
    if let Some(std_idx) = &std_idx {
        for (name, item) in table {
            if !local_eff.contains_key(name)
                && is_authenticated_abort_only_panic_item(item, table, funcs, std_idx)
            {
                local_eff.insert(name.clone(), HostBoxEffects::NONE);
            }
        }
    }
    for (name, body) in &repr.bodies {
        if local_eff.contains_key(name) {
            continue;
        }
        let (eff, body_edges) = scan_native_body_host_box(body, table, track_panic_unwind);
        local_eff.insert(name.clone(), eff);
        if !body_edges.is_empty() {
            edges.insert(name.clone(), body_edges);
        }
    }
    for (name, inline) in &repr.rc_cell_ops {
        if local_eff.contains_key(name) {
            continue;
        }
        let safe = is_safe_host_box_standard_op(inline.op)
            || (inline.op == crate::jir::semantic::StandardOperation::RcDrop
                && inline
                    .rc_payload
                    .as_ref()
                    .is_some_and(crate::plan::rc_cell::RcPayloadKind::is_rcfree));
        local_eff.insert(
            name.clone(),
            if safe {
                HostBoxEffects::NONE
            } else {
                HostBoxEffects::OPAQUE
            },
        );
    }

    for (name, res) in funcs {
        if local_eff.contains_key(name) {
            continue;
        }
        let Ok(vf) = res else {
            local_eff.insert(name.clone(), HostBoxEffects::OPAQUE);
            continue;
        };
        // A function already proven `Purity != Effect` by `effects.rs` (untouched by `repr`)
        // makes zero host calls, zero `HostBox` calls, and zero unclosed indirect/virtual calls.
        if !repr.touched.contains(name)
            && effects
                .and_then(|e| e.usable(name))
                .is_some_and(|s| s.purity != crate::analysis::effects::Purity::Effect)
        {
            local_eff.insert(name.clone(), HostBoxEffects::NONE);
            continue;
        }
        let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
            local_eff.insert(name.clone(), HostBoxEffects::OPAQUE);
            continue;
        };
        let types = &interns.types;
        let func = vf.as_func();
        let live_blocks = crate::plan::rc_cell::live_blocks_with_const_switches(
            func,
            table,
            interns,
            crate::plan::rc_cell::func_returns_never(func, types),
            !has_custom_panic_hook,
        );
        let mut eff = HostBoxEffects::NONE;
        let mut fn_edges: BTreeSet<JsName> = BTreeSet::new();

        'blocks: for (bi, block) in func.blocks.iter().enumerate() {
            if !live_blocks[bi] {
                continue;
            }
            for op in block.all_ops() {
                if eff.may_mut_or_opaque {
                    break 'blocks;
                }
                match &op.kind {
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => {}
                    OpKind::NativeRc(rc) => {
                        if rc.effects().calls_unknown() {
                            eff = HostBoxEffects::OPAQUE;
                        }
                    }
                    OpKind::NativeVec(nv) => {
                        if nv.effects().calls_unknown() {
                            eff = HostBoxEffects::OPAQUE;
                        }
                    }
                    OpKind::SoaVec(soa) => {
                        if soa.effects().calls_unknown() {
                            eff = HostBoxEffects::OPAQUE;
                        }
                    }
                    OpKind::Host { .. } => {
                        eff = HostBoxEffects::OPAQUE;
                    }
                    OpKind::Intrinsic {
                        name: intr_name,
                        fallback,
                        ..
                    } => {
                        let intr = interns.str(*intr_name);
                        if intr.is_some_and(is_safe_host_box_intrinsic) {
                            // Pure compiler intrinsic.
                        } else if let Some(target) = fallback {
                            if let Some(sym) = interns.str(target.link_name) {
                                fn_edges.insert(JsName::new(sym.to_owned()));
                            } else {
                                eff = HostBoxEffects::OPAQUE;
                            }
                        } else {
                            eff = HostBoxEffects::OPAQUE;
                        }
                    }
                    OpKind::Drop { glue, .. } => match glue {
                        DropGlue::None => {}
                        DropGlue::Direct(target) => match interns.str(target.link_name) {
                            Some(sym) if noop_drop_glues.contains(sym) => {}
                            Some(sym) => {
                                fn_edges.insert(JsName::new(sym.to_owned()));
                            }
                            None => eff = HostBoxEffects::OPAQUE,
                        },
                        DropGlue::Dynamic => eff = HostBoxEffects::OPAQUE,
                    },
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        // 1. Host payload or host/map marker link name.
                        let host_marker = match semantic.host_payload() {
                            Some(HostPayload::Extern(_)) => {
                                if crate::analysis::effects::classify_pure_js_string_op(
                                    func, types, interns, semantic, args, op.result,
                                )
                                .is_none()
                                {
                                    eff = HostBoxEffects::OPAQUE;
                                }
                                continue;
                            }
                            Some(HostPayload::Block(_)) => {
                                eff = HostBoxEffects::OPAQUE;
                                continue;
                            }
                            Some(HostPayload::Map { .. }) => continue,
                            Some(HostPayload::Marker { section, .. }) => interns
                                .str(*section)
                                .and_then(|s| s.strip_prefix(HOST_PREFIX))
                                .map(HostIntrinsic::from_host_marker),
                            None => {
                                if let RCallee::Direct { link_name, .. } = callee {
                                    if let Some(sym) = interns.str(*link_name) {
                                        if sym.starts_with(MAP_PREFIX) {
                                            continue;
                                        }
                                        sym.strip_prefix(HOST_PREFIX)
                                            .map(HostIntrinsic::from_host_marker)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            }
                        };
                        if let Some(maybe_intrinsic) = host_marker {
                            match maybe_intrinsic {
                                Some(HostIntrinsic::BoxRef) => {
                                    eff.may_shared_box = true;
                                    // Trace nested `BoxRef` closure body and closure drop glue.
                                    let Some(&cl_val) = args.get(1) else {
                                        eff = HostBoxEffects::OPAQUE;
                                        continue;
                                    };
                                    let Some(cl_ty) = func.ty(cl_val) else {
                                        eff = HostBoxEffects::OPAQUE;
                                        continue;
                                    };
                                    let peeled = types.peeled(cl_ty);
                                    let def_id = match types.get(peeled).map(|d| &d.kind) {
                                        Some(
                                            TypeKind::Closure { def, .. }
                                            | TypeKind::FnDef { def, .. },
                                        ) => *def,
                                        _ => {
                                            eff = HostBoxEffects::OPAQUE;
                                            continue;
                                        }
                                    };
                                    let item_id = ItemId {
                                        definition: def_id,
                                        instantiation: peeled.0,
                                    };
                                    match by_item.get(&item_id) {
                                        Some(targets) if !targets.is_empty() => {
                                            for t in targets {
                                                fn_edges.insert(t.clone());
                                            }
                                        }
                                        _ => {
                                            eff = HostBoxEffects::OPAQUE;
                                            continue;
                                        }
                                    }
                                    if types.get(cl_ty).is_some_and(|d| d.layout.needs_drop()) {
                                        match drop_glue_by_ty
                                            .get(&cl_ty)
                                            .or_else(|| drop_glue_by_ty.get(&peeled))
                                        {
                                            Some(g) if noop_drop_glues.contains(g) => {}
                                            Some(g) => {
                                                fn_edges.insert(g.clone());
                                            }
                                            None => eff = HostBoxEffects::OPAQUE,
                                        }
                                    }
                                }
                                Some(HostIntrinsic::BoxVal | HostIntrinsic::BoxAlive) => {
                                    eff.may_shared_box = true;
                                }
                                Some(HostIntrinsic::BoxNew) => {
                                    // 1-arg `box_new` allocates a fresh cell; 2-arg `box_replace`
                                    // inspects `prev.$b !== 0`.
                                    if args.len() != 1 {
                                        eff = HostBoxEffects::OPAQUE;
                                    }
                                }
                                Some(
                                    HostIntrinsic::Callback0
                                    | HostIntrinsic::Callback1
                                    | HostIntrinsic::Callback2
                                    | HostIntrinsic::Callback3
                                    | HostIntrinsic::Callback4,
                                ) => {
                                    // 1-arg creates a fresh JS arrow; 2-arg `cb_replace` mutates
                                    // the stabilized wrapper's `$f` target in place.
                                    if args.len() != 1 {
                                        eff = HostBoxEffects::OPAQUE;
                                    }
                                }
                                Some(
                                    HostIntrinsic::RawToJs
                                    | HostIntrinsic::RawFromJs
                                    | HostIntrinsic::OpaqueToJs
                                    | HostIntrinsic::OpaqueFromJs
                                    | HostIntrinsic::Erase
                                    | HostIntrinsic::Read
                                    | HostIntrinsic::Undefined
                                    | HostIntrinsic::Null
                                    | HostIntrinsic::IsNull
                                    | HostIntrinsic::IsUndefined
                                    | HostIntrinsic::IsBoolean
                                    | HostIntrinsic::IsNumber
                                    | HostIntrinsic::IsString
                                    | HostIntrinsic::IsBigInt
                                    | HostIntrinsic::IsFunction
                                    | HostIntrinsic::IsObject
                                    | HostIntrinsic::IsError
                                    | HostIntrinsic::ObjLit
                                    | HostIntrinsic::ArrLit
                                    | HostIntrinsic::NoMemo
                                    | HostIntrinsic::VecArr
                                    | HostIntrinsic::BadRead
                                    | HostIntrinsic::Throw
                                    | HostIntrinsic::Abort
                                    | HostIntrinsic::CallbackMut
                                    | HostIntrinsic::CallbackOnce
                                    | HostIntrinsic::CallbackDisposable
                                    | HostIntrinsic::Task
                                    | HostIntrinsic::Map(_),
                                ) => {}
                                _ => eff = HostBoxEffects::OPAQUE,
                            }
                            continue;
                        }

                        // 2. Non-host Rust/runtime calls.
                        if matches!(semantic, CallSemantic::GlobalAllocator) {
                            if has_custom_allocator {
                                eff = HostBoxEffects::OPAQUE;
                            }
                            continue;
                        }
                        if let CallSemantic::Standard(std_op) = semantic {
                            if !has_custom_allocator && is_safe_host_box_standard_op(*std_op) {
                                continue;
                            }
                        }
                        match callee {
                            RCallee::Nop => {}
                            RCallee::Direct { link_name, .. } => match interns.str(*link_name) {
                                Some(sym)
                                    if noop_drop_glues.contains(sym)
                                        || identity_marshals.contains(sym) => {}
                                Some(sym) => {
                                    fn_edges.insert(JsName::new(sym.to_owned()));
                                }
                                None => eff = HostBoxEffects::OPAQUE,
                            },
                            RCallee::Runtime {
                                member,
                                sysroot: true,
                            } => {
                                if !interns.str(*member).is_some_and(|m| {
                                    is_safe_host_box_sysroot_runtime(m, track_panic_unwind)
                                }) {
                                    eff = HostBoxEffects::OPAQUE;
                                }
                            }
                            RCallee::Foreign { symbol, .. } => {
                                let sym = interns.str(*symbol);
                                if !has_custom_allocator
                                    && sym.is_some_and(|s| {
                                        crate::analysis::ptr_world::is_raw_alloc_shim_name(s)
                                            || s.contains("__rust_no_alloc_shim_is_unstable")
                                            || s.contains("__rust_alloc_error_handler")
                                    })
                                {
                                    // Default allocator / OOM shim under global allocator.
                                } else if let Some(s) = sym {
                                    if table.get(s).is_some_and(|it| {
                                        it.kind == mires_object::object::ItemKind::Fn
                                    }) {
                                        fn_edges.insert(JsName::new(s.to_owned()));
                                    } else {
                                        eff = HostBoxEffects::OPAQUE;
                                    }
                                } else {
                                    eff = HostBoxEffects::OPAQUE;
                                }
                            }
                            RCallee::Indirect { .. }
                            | RCallee::Virtual { .. }
                            | RCallee::Runtime { sysroot: false, .. } => {
                                eff = HostBoxEffects::OPAQUE;
                            }
                        }
                    }
                }
            }
        }

        local_eff.insert(name.clone(), eff);
        if !fn_edges.is_empty() {
            edges.insert(name.clone(), fn_edges);
        }
    }

    // Build reverse adjacency (`callers[callee]`) and fail closed whenever an edge targets a
    // symbol absent from `local_eff` (e.g., an external/unoffered function).
    let mut callers: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
    for (caller, targets) in &edges {
        let mut missing_target = false;
        for target in targets {
            if local_eff.contains_key(target) {
                callers
                    .entry(target.clone())
                    .or_default()
                    .push(caller.clone());
            } else {
                missing_target = true;
            }
        }
        if missing_target {
            if let Some(entry) = local_eff.get_mut(caller) {
                *entry = HostBoxEffects::OPAQUE;
            }
        }
    }

    // Iterative reverse-BFS propagation for `may_mut_or_opaque` and `may_shared_box`.
    let mut mut_queue: Vec<JsName> = local_eff
        .iter()
        .filter(|(_, v)| v.may_mut_or_opaque)
        .map(|(k, _)| k.clone())
        .collect();
    while let Some(node) = mut_queue.pop() {
        if let Some(cs) = callers.get(&node) {
            for caller in cs {
                if let Some(entry) = local_eff.get_mut(caller) {
                    if !entry.may_mut_or_opaque {
                        entry.may_mut_or_opaque = true;
                        mut_queue.push(caller.clone());
                    }
                }
            }
        }
    }

    let mut shared_queue: Vec<JsName> = local_eff
        .iter()
        .filter(|(_, v)| v.may_shared_box)
        .map(|(k, _)| k.clone())
        .collect();
    while let Some(node) = shared_queue.pop() {
        if let Some(cs) = callers.get(&node) {
            for caller in cs {
                if let Some(entry) = local_eff.get_mut(caller) {
                    if !entry.may_shared_box {
                        entry.may_shared_box = true;
                        shared_queue.push(caller.clone());
                    }
                }
            }
        }
    }

    local_eff
}

#[expect(
    clippy::too_many_arguments,
    reason = "assembles readonly_callees plus typed HostBox streamlining, no-op drop glue, and identity marshal summaries"
)]
fn build_thin_lto_readonly_callees(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    live: &BTreeSet<JsName>,
    effects: Option<&EffectsSummaries>,
    repr: &crate::plan::native_types::ReprOutcome,
    soa: Option<&SoaPlan>,
    miss_groups: &IndexVec<GroupIdx, crate::link::thin_lto::stage2::ThinLtoMissGroup>,
    item_to_group: &BTreeMap<JsName, GroupIdx>,
    group_heaps: &IndexVec<GroupIdx, Option<HeapPlan>>,
    default_heap: &HeapPlan,
    str_region: &InstalledStrRegion,
    opts: &Opts,
    track_panic_unwind: bool,
) -> Option<Arc<BTreeSet<JsName>>> {
    use crate::lower::js::host_box::HostBoxStreamlineKey;

    effects.map(|effects| {
        let mut set = BTreeSet::new();
        for (name, state) in effects.iter() {
            if state
                .usable()
                .is_some_and(|summary| summary.purity != crate::analysis::effects::Purity::Effect)
                && !repr.bodies.contains_key(name)
                && !repr.touched.contains(name)
            {
                set.insert(name.clone());
            }
        }

        let noop_drop_glues = compute_thin_lto_noop_drop_glues(
            table,
            funcs,
            Some(effects),
            repr,
            soa,
            default_heap,
            item_to_group,
            group_heaps,
        );
        let identity_marshals = compute_thin_lto_identity_marshals(
            table,
            live,
            miss_groups,
            item_to_group,
            group_heaps,
            default_heap,
            str_region,
            opts,
        );
        let host_box_eff = compute_thin_lto_host_box_effects(
            table,
            funcs,
            live,
            Some(effects),
            repr,
            &noop_drop_glues,
            &identity_marshals,
            track_panic_unwind,
        );

        for name in &noop_drop_glues {
            set.insert(HostBoxStreamlineKey::NoopDropGlue.encode(name.as_str()));
        }
        for name in &identity_marshals {
            set.insert(HostBoxStreamlineKey::IdentityMarshal.encode(name.as_str()));
        }
        for (name, eff) in &host_box_eff {
            if !eff.may_mut_or_opaque {
                set.insert(HostBoxStreamlineKey::SharedSafe.encode(name.as_str()));
                if !eff.may_shared_box {
                    set.insert(HostBoxStreamlineKey::MutSafe.encode(name.as_str()));
                }
            }
        }

        for group in miss_groups {
            if let Some(plan) = group.abi.plan() {
                for (clone, source) in plan.clones() {
                    if set.contains(source) {
                        set.insert(clone.clone());
                    }
                    for key in [
                        HostBoxStreamlineKey::SharedSafe,
                        HostBoxStreamlineKey::MutSafe,
                        HostBoxStreamlineKey::NoopDropGlue,
                        HostBoxStreamlineKey::IdentityMarshal,
                    ] {
                        if key.contains(&set, source.as_str()) {
                            set.insert(key.encode(clone.as_str()));
                        }
                    }
                }
            }
        }
        Arc::new(set)
    })
}

fn filter_readonly_callees_after_rollback(
    readonly_callees: Option<&Arc<BTreeSet<JsName>>>,
    removed_clones: &BTreeSet<JsName>,
) -> Option<Arc<BTreeSet<JsName>>> {
    readonly_callees.map(|ro| {
        if removed_clones.is_empty() {
            Arc::clone(ro)
        } else {
            let filtered: BTreeSet<JsName> = ro
                .iter()
                .filter(|name| {
                    let base = crate::lower::js::host_box::HostBoxStreamlineKey::decode_callee(
                        name.as_str(),
                    )
                    .unwrap_or(name.as_str());
                    !removed_clones.contains(base)
                })
                .cloned()
                .collect();
            Arc::new(filtered)
        }
    })
}

fn mark_direct_callees_open_for_ascii(
    name: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    roots: &mut BTreeSet<JsName>,
) {
    if let Some(item) = table.get(name) {
        for r in &item.refs {
            roots.insert(r.clone());
        }
        if let (Some(Ok(vf)), Some(interns)) = (funcs.get(name), item.jir.interns()) {
            for block in &vf.blocks {
                for op in block.all_ops() {
                    if let mires_jir_ssa::repr::OpKind::Call {
                        callee: mires_jir_ssa::repr::RCallee::Direct { link_name, .. },
                        ..
                    } = &op.kind
                    {
                        if let Some(sym) = interns.str(*link_name) {
                            roots.insert(JsName::new(sym.to_owned()));
                        }
                    }
                }
            }
        }
    }
}

fn return_ty_is_always_non_ascii_tracked(
    name: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
) -> bool {
    let (Some(Ok(vf)), Some(interns)) = (
        funcs.get(name),
        table.get(name).and_then(|it| it.jir.interns()),
    ) else {
        return false;
    };
    let types = &interns.types;
    let res_ty = vf.sig.result;
    if types.is_zst(res_ty) {
        return true;
    }
    matches!(
        types.get(types.peeled(res_ty)).map(|d| &d.kind),
        Some(
            crate::jir::types::TypeKind::Bool
                | crate::jir::types::TypeKind::Char
                | crate::jir::types::TypeKind::Integer { .. }
                | crate::jir::types::TypeKind::Float(_)
                | crate::jir::types::TypeKind::Never
        )
    )
}

struct OptCacheCx<'a> {
    opt_fns: &'a crate::daemon::OptFuncMemCache,
    phase_c_analyses: &'a PhaseCAnalysesMemCache,
    opts_digest: mires_object::jir::hash::Hash128,
    type_cache: &'a TypeTableHashCache<'a>,
    pre_opt_scans: Option<&'a LookupMap<&'a str, Arc<CachedPreOptScan>>>,
    bounds_fast: Option<&'a BoundsFastLookup<'a>>,
    effects_fast: Option<&'a EffectsFastLookup<'a>>,
}

struct FnLowerCacheCx<'a> {
    opt_fns: &'a crate::daemon::OptFuncMemCache,
    fn_lowers: &'a crate::daemon::FnLowerMemCache,
    phase_c_analyses: &'a PhaseCAnalysesMemCache,
    opts_digest: mires_object::jir::hash::Hash128,
    type_cache: &'a TypeTableHashCache<'a>,
    env_hash: &'a LinkPhaseEnvHash<'a>,
    pre_opt_scans: Option<&'a LookupMap<&'a str, Arc<CachedPreOptScan>>>,
    bounds_fast: Option<&'a BoundsFastLookup<'a>>,
    effects_fast: Option<&'a EffectsFastLookup<'a>>,
    post_opt_meta: &'a LookupMap<JsName, Arc<CachedOptPostMeta>>,
    defined_fast: &'a LookupSet<&'a str>,
    live_fast: &'a LookupSet<&'a str>,
    ascii_facts_digest: Option<Hash128>,
}

type PendingOptInsert = (crate::daemon::OptFuncKey, Arc<crate::daemon::CachedOptFunc>);
type PendingOptMetaInsert = (crate::daemon::OptFuncKey, Arc<CachedOptPostMeta>);
type PendingFnLowerInsert = (crate::daemon::FnLowerKey, Arc<crate::daemon::CachedFnLower>);
type PendingRetainedAstInsert = (crate::daemon::FnLowerKey, Arc<CachedRetainedAst>);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FnLowerHitStat {
    None,
    Streamed,
    Retained,
    Miss,
}

struct LowerItemOutcome {
    idx: usize,
    row: ThinLtoRow,
    item_retry: bool,
    hit_stat: FnLowerHitStat,
    pending_opt: Option<PendingOptInsert>,
    pending_opt_meta: Option<PendingOptMetaInsert>,
    pending_fn_lower: Option<PendingFnLowerInsert>,
    pending_retained_ast: Option<PendingRetainedAstInsert>,
}

fn reconstruct_prepared_commit_from_cache(
    name: &JsName,
    item: &LinkItem,
    cached: &crate::daemon::CachedPrepareApply,
    stats: OptStats,
    alloc: Option<String>,
    refs_changed: bool,
    prepare_view: &ThinLtoPrepareView<'_>,
) -> ThinLtoPreparedCommit {
    use crate::link::partition::cache::{CachedItem, CachedZombie};

    let bytes = cached.js.len();
    let ready = PreparedApply {
        js: cached.js.clone(),
        refs: cached.refs.clone(),
        map: cached.map.clone(),
        dts: cached.dts.clone(),
        zombies: cached.zombies.clone(),
        applied: Applied {
            bytes,
            bytes_min: 0,
            refs_changed,
        },
    };
    let cached_item = if prepare_view.cache_enabled && prepare_view.miss_set.contains(name) {
        Some(Box::new(CachedItem {
            name: name.clone(),
            js: ready.js.clone(),
            refs: ready.refs.iter().cloned().collect(),
            map: ready.map.clone(),
            dts: ready.dts.clone(),
            zombies: ready.zombies.iter().map(CachedZombie::from).collect(),
            bigints: Vec::new(),
            refs_changed,
            needs_box_sym_non_enum: body_ref_needs_box_sym_non_enum(
                item.jir.body_ref(),
                item.jir.interns(),
            ),
            lex_facts: cached.lex_facts.clone(),
        }))
    } else {
        None
    };
    ThinLtoPreparedCommit {
        commit: PreparedCommit {
            name: name.clone(),
            stats,
            alloc,
            js_alloc_json: None,
            action: CommitAction::Applied(Box::new(ready)),
        },
        extra: ThinLtoPreparedExtra {
            cached_item,
            lex_facts: Some(cached.lex_facts.clone()),
        },
    }
}

/// ThinLTO bounded B1 counterpart to [`prepare_bstr_ascii`], handling per-partition `AbiPlan`s
/// soundly (exact when <= 1 partition has private clones; fail-closed on clone/source interactions
/// when >= 2 partitions have private clones while preserving full `core::slice::*` & `slice_error_fail`).
/// Optimizes eligible non-fat functions ahead of `post_dce` and [`compute_bstr_ascii_thin_lto`],
/// populating `prepared_meta` and `post_opt_meta` via zero-contention `OptFuncMemCache` + canon
/// remap lookups.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "internal ThinLTO B1 per-function opt preparation coordinating zero-contention OptFuncMemCache and canon opt outcomes"
)]
fn prepare_opt_funcs_thin_lto<'a>(
    lcx: &LowerAllCx<'a>,
    miss_groups: &IndexVec<GroupIdx, crate::link::thin_lto::stage2::ThinLtoMissGroup>,
    item_to_group: &BTreeMap<JsName, GroupIdx>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    opt_cx: &OptFuncCx<'_>,
    prepared_meta: &mut LookupMap<JsName, (OptStats, Option<String>)>,
    post_opt_meta: &mut LookupMap<JsName, Arc<CachedOptPostMeta>>,
    opt_cache: Option<&OptCacheCx<'_>>,
) {
    let is_partitioned_fat = matches!(lcx.str_region, InstalledStrRegion::PartitionedFat(_));
    let partitioned_has_clones = is_partitioned_fat
        && miss_groups
            .iter()
            .any(|g| g.abi.plan().is_some_and(|p| !p.clones().is_empty()));
    let item_is_fat = |name: &JsName| {
        if partitioned_has_clones {
            let abi_plan = item_to_group
                .get(name)
                .and_then(|&g| miss_groups[g].abi.plan());
            lcx.str_region.is_fat(name, abi_plan)
        } else {
            lcx.str_region.is_fat(name, None)
        }
    };
    let eligible: Vec<(
        &JsName,
        &LinkItem,
        &crate::jir::Interns,
        crate::item::BodyRef<'_>,
    )> = lcx
        .names
        .iter()
        .filter_map(|name| {
            if lcx.repr.bodies.contains_key(name) || item_is_fat(name) {
                return None;
            }
            let item = lcx.table.get(name)?;
            item.jir.summary()?;
            let body_ref = item.jir.body_ref()?;
            let interns = item.jir.interns()?;
            funcs
                .get(name)
                .is_some_and(Result::is_ok)
                .then_some((name, item, interns, body_ref))
        })
        .collect();

    if let Some(oc) = opt_cache {
        crate::profile::time("thin_lto.phase_c.ascii.opt_prep", || {
            let needs_telemetry = opt_cx.opts.needs_lane_telemetry();
            // Phase 1 (Parallel chunked, 0 locks): compute dual (raw, canon) OptFuncKeys.
            let keys: Vec<(crate::daemon::OptFuncKey, Hash128)> =
                crate::profile::time("thin_lto.phase_c.ascii.opt_keys", || {
                    let key_inputs: Vec<(
                        &JsName,
                        &VerifiedFunc<AbiRewritten>,
                        &crate::jir::Interns,
                    )> = eligible
                        .iter()
                        .map(|&(name, _, interns, _)| {
                            let func = funcs
                                .get(name)
                                .and_then(|r| r.as_ref().ok())
                                .expect("invariant: eligible function is Ok");
                            (name, func, interns)
                        })
                        .collect();
                    let compute_one = |&(name, func, interns): &(
                        &JsName,
                        &VerifiedFunc<AbiRewritten>,
                        &crate::jir::Interns,
                    ),
                                       extra_arena_defs: &mut Vec<
                        mires_object::jir::semantic::DefinitionId,
                    >| {
                        let pre = oc
                            .pre_opt_scans
                            .and_then(|s| s.get(name.as_str()).map(Arc::as_ref));
                        fn_cache::compute_prepare_opt_keys_dual_with_cached_scan_fast(
                            name,
                            func,
                            interns,
                            oc.opts_digest,
                            opt_cx,
                            oc.bounds_fast,
                            oc.effects_fast,
                            oc.type_cache,
                            pre,
                            extra_arena_defs,
                        )
                    };
                    if key_inputs.len() > 32 && crate::par::num_threads() > 1 {
                        let num_chunks = (crate::par::num_threads() * 4).clamp(1, key_inputs.len());
                        let chunk_size = key_inputs.len().div_ceil(num_chunks).max(1);
                        let chunks: Vec<
                            &[(&JsName, &VerifiedFunc<AbiRewritten>, &crate::jir::Interns)],
                        > = key_inputs.chunks(chunk_size).collect();
                        crate::par::map(&chunks, |chunk| {
                            let mut extra_arena_defs = Vec::new();
                            let mut out = Vec::with_capacity(chunk.len());
                            for item in *chunk {
                                out.push(compute_one(item, &mut extra_arena_defs));
                            }
                            out
                        })
                        .into_iter()
                        .flatten()
                        .collect()
                    } else {
                        let mut extra_arena_defs = Vec::new();
                        key_inputs
                            .iter()
                            .map(|item| compute_one(item, &mut extra_arena_defs))
                            .collect()
                    }
                });

            // Phase 2 (Main thread, 0 cross-thread contention): batch-lookup `opt_fns`,
            // `opt_post_meta`, and `canon_opt_outcomes` for any raw-ID misses.
            let (cached_opts, hit_metas_vec, canon_hits_vec) =
                crate::profile::time("thin_lto.phase_c.ascii.opt_peek", || {
                    let cached_opts: Vec<Option<Arc<crate::daemon::CachedOptFunc>>> =
                        keys.iter().map(|&(k, _)| oc.opt_fns.get(k)).collect();
                    let hit_keys: Vec<crate::daemon::OptFuncKey> = keys
                        .iter()
                        .zip(cached_opts.iter())
                        .filter_map(|(&(k, _), opt)| opt.is_some().then_some(k))
                        .collect();
                    let hit_metas_vec = oc.phase_c_analyses.get_opt_post_meta_batch(&hit_keys);
                    let miss_canon_keys: Vec<Hash128> = keys
                        .iter()
                        .zip(cached_opts.iter())
                        .filter_map(|(&(_, ck), opt)| opt.is_none().then_some(ck))
                        .collect();
                    let canon_hits_vec = if !miss_canon_keys.is_empty() && !needs_telemetry {
                        oc.phase_c_analyses
                            .get_canon_opt_outcomes_batch(&miss_canon_keys)
                    } else {
                        vec![None; miss_canon_keys.len()]
                    };
                    (cached_opts, hit_metas_vec, canon_hits_vec)
                });
            let mut hit_metas = hit_metas_vec.into_iter();
            let mut canon_hits = canon_hits_vec.into_iter();

            struct OptHitWork<'i> {
                name: &'i JsName,
                key: crate::daemon::OptFuncKey,
                interns: &'i crate::jir::Interns,
                body_ref: crate::item::BodyRef<'i>,
                cached_opt: Arc<crate::daemon::CachedOptFunc>,
                cached_meta: Option<Arc<CachedOptPostMeta>>,
            }
            struct OptCanonRemapWork<'i> {
                name: &'i JsName,
                item: &'i LinkItem,
                key: crate::daemon::OptFuncKey,
                canon_key: Hash128,
                pre_func: VerifiedFunc<AbiRewritten>,
                interns: &'i crate::jir::Interns,
                body_ref: crate::item::BodyRef<'i>,
                outcome: Arc<CachedCanonOptOutcome>,
            }
            struct OptMissWork<'i> {
                name: &'i JsName,
                item: &'i LinkItem,
                key: crate::daemon::OptFuncKey,
                canon_key: Hash128,
                func: VerifiedFunc<AbiRewritten>,
                interns: &'i crate::jir::Interns,
                body_ref: crate::item::BodyRef<'i>,
            }

            let mut hit_work: Vec<OptHitWork<'_>> = Vec::new();
            let mut canon_remap_work: Vec<OptCanonRemapWork<'_>> = Vec::new();
            let mut miss_work: Vec<OptMissWork<'_>> = Vec::new();
            let mut pending_meta_batch: Vec<PendingOptMetaInsert> = Vec::new();
            let mut pending_canon_batch: Vec<(Hash128, Arc<CachedCanonOptOutcome>)> = Vec::new();

            for ((name, item, interns, body_ref), ((key, canon_key), cached_opt)) in
                eligible.into_iter().zip(keys.into_iter().zip(cached_opts))
            {
                match cached_opt {
                    Some(cached) => {
                        let cached_meta = hit_metas.next().flatten();
                        match cached_meta {
                            Some(meta) if meta.unchanged_by_opt => {
                                post_opt_meta.insert(name.clone(), meta);
                                prepared_meta.insert(name.clone(), (cached.stats.clone(), None));
                            }
                            other_meta => {
                                hit_work.push(OptHitWork {
                                    name,
                                    key,
                                    interns,
                                    body_ref,
                                    cached_opt: cached,
                                    cached_meta: other_meta,
                                });
                            }
                        }
                    }
                    None => {
                        let canon_hit = canon_hits.next().flatten();
                        if let Some(outcome) = canon_hit {
                            if outcome.post_meta.unchanged_by_opt {
                                // Pre-opt `funcs[name]` is already identical to post-opt with
                                // current raw IDs! Update `post_opt_raw_ids_func_hash` to current
                                // raw IDs so `PostDceSnapshot` validation stays exact.
                                let cur_raw = oc
                                    .pre_opt_scans
                                    .and_then(|s| s.get(name.as_str()))
                                    .map(|p| p.raw_ids_func_hash)
                                    .or_else(|| {
                                        funcs.get(name).and_then(|r| r.as_ref().ok()).map(|vf| {
                                            fn_cache::compute_func_raw_ids_hash(
                                                vf.as_func(),
                                                interns,
                                                oc.type_cache,
                                            )
                                        })
                                    });
                                if let Some(cur_raw_hash) = cur_raw {
                                    let meta = if outcome.post_meta.post_opt_raw_ids_func_hash
                                        == cur_raw_hash
                                    {
                                        Arc::clone(&outcome.post_meta)
                                    } else {
                                        let mut updated = (*outcome.post_meta).clone();
                                        updated.post_opt_raw_ids_func_hash = cur_raw_hash;
                                        Arc::new(updated)
                                    };
                                    if let Some(Ok(cur_vf)) = funcs.get(name) {
                                        oc.opt_fns.insert(
                                            key,
                                            Arc::new(crate::daemon::CachedOptFunc {
                                                func: cur_vf.clone(),
                                                stats: outcome.stats.clone(),
                                            }),
                                        );
                                        pending_meta_batch.push((key, Arc::clone(&meta)));
                                    }
                                    post_opt_meta.insert(name.clone(), meta);
                                    prepared_meta
                                        .insert(name.clone(), (outcome.stats.clone(), None));
                                    continue;
                                }
                            } else if outcome.old_interns.is_some() && outcome.cached_opt.is_some()
                            {
                                if let Some(Ok(pre_func)) = funcs.remove(name) {
                                    canon_remap_work.push(OptCanonRemapWork {
                                        name,
                                        item,
                                        key,
                                        canon_key,
                                        pre_func,
                                        interns,
                                        body_ref,
                                        outcome,
                                    });
                                    continue;
                                }
                            }
                        }
                        if let Some(Ok(func)) = funcs.remove(name) {
                            miss_work.push(OptMissWork {
                                name,
                                item,
                                key,
                                canon_key,
                                func,
                                interns,
                                body_ref,
                            });
                        }
                    }
                }
            }

            // Phase 3a-remap: O(|ops|) `StrId`/`BytesId`/`SourceFactId` remap for canon-opt hits
            // from a recompiled CGU, failing closed to `miss_work` (`prepare_opt_func`) on any
            // unmappable ID or verification failure.
            if !canon_remap_work.is_empty() {
                let remap_one = |item: OptCanonRemapWork<'a>| {
                    let remapped = item
                        .outcome
                        .old_interns
                        .as_ref()
                        .and_then(|old_snap| old_snap.interns())
                        .zip(item.outcome.cached_opt.as_ref())
                        .and_then(|(old_interns, cached_opt)| {
                            remap_verified_func_interns(&cached_opt.func, old_interns, item.interns)
                        });
                    match remapped {
                        Some(vf) => {
                            let new_raw = fn_cache::compute_func_raw_ids_hash(
                                vf.as_func(),
                                item.interns,
                                oc.type_cache,
                            );
                            let mut updated = (*item.outcome.post_meta).clone();
                            updated.post_opt_raw_ids_func_hash = new_raw;
                            let meta = Arc::new(updated);
                            let stats = item.outcome.stats.clone();
                            let opt_arc = Arc::new(crate::daemon::CachedOptFunc {
                                func: vf.clone(),
                                stats: stats.clone(),
                            });
                            Ok((item.name, item.key, vf, stats, opt_arc, meta))
                        }
                        None => Err(Box::new(OptMissWork {
                            name: item.name,
                            item: item.item,
                            key: item.key,
                            canon_key: item.canon_key,
                            func: item.pre_func,
                            interns: item.interns,
                            body_ref: item.body_ref,
                        })),
                    }
                };
                let remapped_results =
                    if canon_remap_work.len() > 8 && crate::par::num_threads() > 1 {
                        crate::par::map_owned(canon_remap_work, remap_one)
                    } else {
                        canon_remap_work.into_iter().map(remap_one).collect()
                    };
                for res in remapped_results {
                    match res {
                        Ok((name, key, vf, stats, opt_arc, meta)) => {
                            oc.opt_fns.insert(key, opt_arc);
                            pending_meta_batch.push((key, Arc::clone(&meta)));
                            funcs.insert(name.clone(), Ok(vf));
                            post_opt_meta.insert(name.clone(), meta);
                            prepared_meta.insert(name.clone(), (stats, None));
                        }
                        Err(fallback_miss) => miss_work.push(*fallback_miss),
                    }
                }
            }

            // Phase 3a (Parallel chunked, 0 locks): clone changed-by-opt hits & compute any evicted post-meta.
            if !hit_work.is_empty() {
                crate::profile::time("thin_lto.phase_c.ascii.opt_apply", || {
                    let run_hit = |item: OptHitWork<'a>| {
                        let pre = oc
                            .pre_opt_scans
                            .and_then(|s| s.get(item.name.as_str()).map(Arc::as_ref));
                        let (meta, pending_meta) = match item.cached_meta {
                            Some(meta) => (meta, None),
                            None => {
                                let meta =
                                    Arc::new(fn_cache::compute_opt_post_meta_with_cached_pre(
                                        &item.cached_opt.func,
                                        item.interns,
                                        oc.type_cache,
                                        pre,
                                        Some(item.body_ref),
                                    ));
                                (Arc::clone(&meta), Some((item.key, meta)))
                            }
                        };
                        let func_update =
                            (!meta.unchanged_by_opt).then(|| item.cached_opt.func.clone());
                        (
                            item.name,
                            func_update,
                            item.cached_opt.stats.clone(),
                            meta,
                            pending_meta,
                        )
                    };
                    let resolved_hits: Vec<_> = if hit_work.len() > 16
                        && crate::par::num_threads() > 1
                    {
                        let num_chunks = (crate::par::num_threads() * 4).clamp(1, hit_work.len());
                        let chunk_size = hit_work.len().div_ceil(num_chunks).max(1);
                        let mut chunks: Vec<Vec<OptHitWork<'_>>> = Vec::with_capacity(num_chunks);
                        let mut it = hit_work.into_iter();
                        loop {
                            let chunk: Vec<_> = it.by_ref().take(chunk_size).collect();
                            if chunk.is_empty() {
                                break;
                            }
                            chunks.push(chunk);
                        }
                        crate::par::map_owned(chunks, |chunk| {
                            chunk.into_iter().map(run_hit).collect::<Vec<_>>()
                        })
                        .into_iter()
                        .flatten()
                        .collect()
                    } else {
                        hit_work.into_iter().map(run_hit).collect()
                    };
                    let mut replaced_old_funcs: Vec<Result<VerifiedFunc<AbiRewritten>, Decline>> =
                        Vec::with_capacity(resolved_hits.len());
                    for (name, func_update, stats, meta, pending_meta) in resolved_hits {
                        if let Some(func) = func_update {
                            if let Some(slot) = funcs.get_mut(name) {
                                replaced_old_funcs.push(std::mem::replace(slot, Ok(func)));
                            } else {
                                funcs.insert(name.clone(), Ok(func));
                            }
                        }
                        if let Some(ins) = pending_meta {
                            pending_meta_batch.push(ins);
                        }
                        post_opt_meta.insert(name.clone(), meta);
                        prepared_meta.insert(name.clone(), (stats, None));
                    }
                    if replaced_old_funcs.len() > 16 && crate::par::num_threads() > 1 {
                        let num_chunks =
                            (crate::par::num_threads() * 4).clamp(1, replaced_old_funcs.len());
                        let chunk_size = replaced_old_funcs.len().div_ceil(num_chunks).max(1);
                        let mut chunks = Vec::with_capacity(num_chunks);
                        let mut it = replaced_old_funcs.into_iter();
                        loop {
                            let chunk: Vec<_> = it.by_ref().take(chunk_size).collect();
                            if chunk.is_empty() {
                                break;
                            }
                            chunks.push(chunk);
                        }
                        let _ = crate::par::map_owned(chunks, drop);
                    }
                });
            }

            // Phase 3b (Parallel, 0 locks): optimize cache misses + compute post-meta + populate canon outcomes.
            if !miss_work.is_empty() {
                crate::profile::time("thin_lto.phase_c.ascii.opt_miss", || {
                    miss_work.sort_by(|a, b| {
                        func_op_weight(b.func.as_func())
                            .cmp(&func_op_weight(a.func.as_func()))
                            .then_with(|| a.name.cmp(b.name))
                    });
                    let run_miss = |item: OptMissWork<'a>| {
                        let pre = oc
                            .pre_opt_scans
                            .and_then(|s| s.get(item.name.as_str()).map(Arc::as_ref));
                        let res = prepare_opt_func(item.name, item.func, item.interns, opt_cx);
                        let (pending_opt, pending_meta, pending_canon, post_meta) = match &res {
                            Ok((opt_fn, opt_stats, _)) if opt_stats.witnesses_failed == 0 => {
                                let opt_arc = Arc::new(crate::daemon::CachedOptFunc {
                                    func: opt_fn.clone(),
                                    stats: opt_stats.clone(),
                                });
                                let meta =
                                    Arc::new(fn_cache::compute_opt_post_meta_with_cached_pre(
                                        opt_fn,
                                        item.interns,
                                        oc.type_cache,
                                        pre,
                                        Some(item.body_ref),
                                    ));
                                let canon_ins = Some((
                                    item.canon_key,
                                    Arc::new(CachedCanonOptOutcome {
                                        stats: opt_stats.clone(),
                                        post_meta: Arc::clone(&meta),
                                        post_opt_carrier_policy: Some(opt_fn.carrier_policy()),
                                        old_interns: (!meta.unchanged_by_opt)
                                            .then(|| item.item.jir.snapshot_interns())
                                            .flatten(),
                                        cached_opt: (!meta.unchanged_by_opt)
                                            .then(|| Arc::clone(&opt_arc)),
                                    }),
                                ));
                                (
                                    Some((item.key, opt_arc)),
                                    Some((item.key, Arc::clone(&meta))),
                                    canon_ins,
                                    Some(meta),
                                )
                            }
                            _ => (None, None, None, None),
                        };
                        (
                            item.name,
                            res,
                            pending_opt,
                            pending_meta,
                            pending_canon,
                            post_meta,
                        )
                    };
                    let resolved_misses = if miss_work.len() > 1 && crate::par::num_threads() > 1 {
                        crate::par::map_owned(miss_work, run_miss)
                    } else {
                        miss_work.into_iter().map(run_miss).collect()
                    };
                    for (name, res, pending_opt, pending_meta, pending_canon, post_meta) in
                        resolved_misses
                    {
                        if let Some((key, entry)) = pending_opt {
                            oc.opt_fns.insert(key, entry);
                        }
                        if let Some(ins) = pending_meta {
                            pending_meta_batch.push(ins);
                        }
                        if let Some(ins) = pending_canon {
                            pending_canon_batch.push(ins);
                        }
                        match res {
                            Ok((func, opt_stats, opt_alloc)) => {
                                funcs.insert(name.clone(), Ok(func));
                                if let Some(meta) = post_meta {
                                    post_opt_meta.insert(name.clone(), meta);
                                }
                                prepared_meta.insert(name.clone(), (opt_stats, opt_alloc));
                            }
                            Err(decline) => {
                                funcs.insert(name.clone(), Err(decline));
                            }
                        }
                    }
                });
            }

            if !pending_meta_batch.is_empty() {
                oc.phase_c_analyses
                    .insert_opt_post_meta_batch(pending_meta_batch);
            }
            if !pending_canon_batch.is_empty() {
                oc.phase_c_analyses
                    .insert_canon_opt_outcomes_batch(pending_canon_batch);
            }
        });
    } else {
        let mut work: Vec<(&JsName, VerifiedFunc<AbiRewritten>, &crate::jir::Interns)> =
            Vec::with_capacity(eligible.len());
        for (name, _, interns, _) in eligible {
            if let Some(Ok(func)) = funcs.remove(name) {
                work.push((name, func, interns));
            }
        }
        work.sort_by(|(a_name, a_func, _), (b_name, b_func, _)| {
            func_op_weight(b_func.as_func())
                .cmp(&func_op_weight(a_func.as_func()))
                .then_with(|| a_name.cmp(b_name))
        });
        let prepared = crate::par::map_owned(work, |(name, func, interns)| {
            let res = prepare_opt_func(name, func, interns, opt_cx);
            (name, res)
        });
        for (name, res) in prepared {
            match res {
                Ok((func, opt_stats, opt_alloc)) => {
                    funcs.insert(name.clone(), Ok(func));
                    prepared_meta.insert(name.clone(), (opt_stats, opt_alloc));
                }
                Err(decline) => {
                    funcs.insert(name.clone(), Err(decline));
                }
            }
        }
    }
}

/// Computes whole-program B1 ASCII provenance facts on the final post-`post_dce` SSA functions
/// (after `post_dce` has finished renumbering `ValueId`s and updating `post_opt_meta` /
/// `repr_body_overrides`), so `AsciiFacts::funcs` `ValueId` sets always match lowered functions.
fn compute_bstr_ascii_thin_lto(
    lcx: &LowerAllCx<'_>,
    miss_groups: &IndexVec<GroupIdx, crate::link::thin_lto::stage2::ThinLtoMissGroup>,
    item_to_group: &BTreeMap<JsName, GroupIdx>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    post_opt_meta: &LookupMap<JsName, Arc<CachedOptPostMeta>>,
    phase_c_analyses: Option<&crate::link::compile::phase_c_cache::PhaseCAnalysesMemCache>,
) -> (Arc<crate::analysis::ascii::AsciiFacts>, Hash128) {
    let is_partitioned_fat = matches!(lcx.str_region, InstalledStrRegion::PartitionedFat(_));
    let partitioned_has_clones = is_partitioned_fat
        && miss_groups
            .iter()
            .any(|g| g.abi.plan().is_some_and(|p| !p.clones().is_empty()));
    let item_is_fat = |name: &JsName| {
        if partitioned_has_clones {
            let abi_plan = item_to_group
                .get(name)
                .and_then(|&g| miss_groups[g].abi.plan());
            lcx.str_region.is_fat(name, abi_plan)
        } else {
            lcx.str_region.is_fat(name, None)
        }
    };
    let is_repr_body = |name: &JsName| {
        lcx.repr.bodies.contains_key(name)
            || lcx
                .repr_body_overrides
                .is_some_and(|overrides| overrides.contains_key(name))
    };

    let clones_plans: Vec<&AbiPlan> = miss_groups
        .iter()
        .filter_map(|g| g.abi.plan())
        .filter(|abi| !abi.clones().is_empty())
        .collect();
    let mut roots: BTreeSet<JsName> = lcx
        .ctx
        .opts
        .roots()
        .iter()
        .map(|r| JsName::new(r.clone()))
        .collect();
    let mut excluded_for_ascii: BTreeSet<JsName> = BTreeSet::new();
    let all_cross_partition_clones = !clones_plans.is_empty()
        && miss_groups
            .iter()
            .filter(|g| g.abi.plan().is_some_and(|abi| !abi.clones().is_empty()))
            .all(|g| g.abi.is_cross_partition());
    let ascii_abi: &AbiPlan = match clones_plans.as_slice() {
        [] => lcx.plan,
        [single] => single,
        [first, ..] if all_cross_partition_clones => first,
        _ => {
            for group in miss_groups {
                if let Some(plan) = group.abi.plan() {
                    for (clone, source) in plan.clones() {
                        roots.insert(clone.clone());
                        roots.insert(source.clone());
                        excluded_for_ascii.insert(clone.clone());
                        mark_direct_callees_open_for_ascii(clone, lcx.table, funcs, &mut roots);
                        if !return_ty_is_always_non_ascii_tracked(source, lcx.table, funcs) {
                            excluded_for_ascii.insert(source.clone());
                            mark_direct_callees_open_for_ascii(
                                source, lcx.table, funcs, &mut roots,
                            );
                        }
                    }
                }
            }
            lcx.plan
        }
    };

    let (mut ascii, mut ascii_digest) =
        crate::profile::time("thin_lto.phase_c.ascii.compute", || {
            if let Some(analyses) = phase_c_analyses {
                let sorted_funcs: Vec<(&JsName, &Func)> = funcs
                    .iter()
                    .filter_map(|(name, res)| {
                        if is_repr_body(name)
                            || item_is_fat(name)
                            || excluded_for_ascii.contains(name)
                        {
                            return None;
                        }
                        res.as_ref().ok().map(|f| (name, f.as_func()))
                    })
                    .collect();
                crate::analysis::ascii::compute_cached_sorted(
                    &sorted_funcs,
                    lcx.table,
                    lcx.repr,
                    ascii_abi,
                    &roots,
                    lcx.defined,
                    lcx.live,
                    |name| {
                        post_opt_meta
                            .get(name)
                            .map(|m| m.post_opt_with_types_digest)
                    },
                    analyses,
                )
            } else {
                let live_funcs: BTreeMap<JsName, &Func> = funcs
                    .iter()
                    .filter_map(|(name, res)| {
                        if is_repr_body(name)
                            || item_is_fat(name)
                            || excluded_for_ascii.contains(name)
                        {
                            return None;
                        }
                        res.as_ref().ok().map(|f| (name.clone(), f.as_func()))
                    })
                    .collect();
                let facts = crate::analysis::ascii::compute(
                    &live_funcs,
                    lcx.table,
                    lcx.repr,
                    ascii_abi,
                    &roots,
                    lcx.defined,
                    lcx.live,
                );
                let digest = crate::analysis::ascii::compute_ascii_facts_digest(&facts);
                (Arc::new(facts), digest)
            }
        });

    let mut mutated_ascii = false;
    let should_clear_fail = ascii.slice_error_fail.as_ref().is_some_and(|fail_name| {
        funcs.get(fail_name).is_some_and(|res| {
            res.as_ref().is_ok_and(|vf| {
                miss_groups
                    .iter()
                    .filter_map(|g| g.abi.plan())
                    .any(|plan| plan.call_signature(vf.item).is_some())
            })
        })
    });
    if should_clear_fail {
        Arc::make_mut(&mut ascii).slice_error_fail = None;
        mutated_ascii = true;
    }
    for group in miss_groups {
        let Some(plan) = group.abi.plan() else {
            continue;
        };
        for (clone, source) in plan.clones() {
            if let (Some(&synth_id), Some(Ok(src_f))) =
                (plan.synthetic_items.get(clone), funcs.get(source))
            {
                let src_id = src_f.item;
                let needs_rev = ascii.slice_reverse.contains(&src_id)
                    && !ascii.slice_reverse.contains(&synth_id);
                let needs_revswap = ascii.slice_revswap.contains(&src_id)
                    && !ascii.slice_revswap.contains(&synth_id);
                let needs_starts = ascii.slice_starts_with.contains(&src_id)
                    && !ascii.slice_starts_with.contains(&synth_id);
                let needs_ends = ascii.slice_ends_with.contains(&src_id)
                    && !ascii.slice_ends_with.contains(&synth_id);
                if needs_rev || needs_revswap || needs_starts || needs_ends {
                    let a = Arc::make_mut(&mut ascii);
                    if needs_rev {
                        a.slice_reverse.insert(synth_id);
                    }
                    if needs_revswap {
                        a.slice_revswap.insert(synth_id);
                    }
                    if needs_starts {
                        a.slice_starts_with.insert(synth_id);
                    }
                    if needs_ends {
                        a.slice_ends_with.insert(synth_id);
                    }
                    mutated_ascii = true;
                }
            }
        }
    }
    if mutated_ascii {
        ascii_digest = crate::analysis::ascii::compute_ascii_facts_digest(&ascii);
    }
    (ascii, ascii_digest)
}

struct ThinLtoPreparedExtra {
    cached_item: Option<Box<crate::link::partition::cache::CachedItem>>,
    lex_facts: Option<crate::link::partition::cache::ItemLexFacts>,
}

struct ThinLtoPreparedCommit {
    commit: PreparedCommit,
    extra: ThinLtoPreparedExtra,
}

type ThinLtoRow = PhaseCRow<ThinLtoPreparedCommit>;

fn thin_lto_row_name(row: &ThinLtoRow) -> &JsName {
    match row {
        PhaseCRow::Streamed { name, .. } | PhaseCRow::Declined { name, .. } => name,
        PhaseCRow::Retained(entry) => &entry.name,
    }
}

fn collect_missing_enum_clone_refs_thin_lto(
    rows: &[ThinLtoRow],
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeSet<JsName> {
    let prefix = crate::lower::js::value::LARGE_ENUM_CLONE_PREFIX;
    let mut out = BTreeSet::new();
    let mut scan_refs = |refs: &BTreeSet<JsName>| {
        if refs.is_empty() {
            return;
        }
        for r in refs
            .range::<str, _>(str_range_from(prefix))
            .take_while(|r| r.as_str().starts_with(prefix))
        {
            if !table.contains_key(r) {
                out.insert(r.clone());
            }
        }
    };
    for row in rows {
        match row {
            PhaseCRow::Retained(entry) => {
                if let Ok(lowering) = &entry.result {
                    scan_refs(&lowering.refs);
                }
            }
            PhaseCRow::Streamed { commit, .. } => {
                if let CommitAction::Applied(ready) = &commit.commit.action {
                    scan_refs(&ready.refs);
                }
            }
            PhaseCRow::Declined { .. } => {}
        }
    }
    out
}

fn hoist_bigints_in_thin_lto_rows(
    rows: &mut [ThinLtoRow],
    names: &crate::lower::bigint::BigIntNames,
    allow_parallel: bool,
) {
    let hoist_one = |row: &mut ThinLtoRow| {
        let PhaseCRow::Retained(entry) = row else {
            return;
        };
        let Ok(lowering) = &mut entry.result else {
            return;
        };
        if !matches!(lowering.decl.as_stmt(), jsast::Stmt::FunctionDecl { .. }) {
            return;
        }
        let has_bigint = match lowering.decl.cached_ast() {
            Some(cached) => cached.has_bigint_literal,
            None => crate::link::hoist_consts::stmt_has_bigint_literal(lowering.decl.as_stmt()),
        };
        if !has_bigint {
            return;
        }
        let prev_bigints = lowering.bigints.len();
        lowering.decl.edit_if_changed(|stmt| {
            crate::lower::bigint::hoist(stmt, names, &mut lowering.bigints);
            lowering.bigints.len() != prev_bigints
        });
        if !lowering.bigints.is_empty() {
            lowering.refs = refs_of(lowering.decl.as_stmt(), &entry.name);
        }
    };
    if allow_parallel && rows.len() > 256 && crate::par::num_threads() > 1 {
        crate::par::for_each_mut(rows, hoist_one);
    } else {
        for row in rows {
            hoist_one(row);
        }
    }
}

/// Computes the set of functions sitting on any direct-call cycle directly from post-ABI JIR +
/// `repr.bodies` while honoring per-group `AbiPlan` call retargets so whole-program ThinLTO
/// streaming workers can run `prepare_apply` without waiting for a post-lowering JS AST scan.
fn compute_thin_lto_recursive_fns_jir(
    lcx: &LowerAllCx<'_>,
    miss_groups: &IndexVec<GroupIdx, crate::link::thin_lto::stage2::ThinLtoMissGroup>,
    item_to_group: &BTreeMap<JsName, GroupIdx>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    post_opt_meta: Option<&LookupMap<JsName, Arc<CachedOptPostMeta>>>,
) -> HashSet<String> {
    let repr_body_of = |name: &JsName| {
        lcx.repr_body_overrides
            .and_then(|m| m.get(name))
            .or_else(|| lcx.repr.bodies.get(name))
    };
    let mut node_names: Vec<&JsName> = Vec::with_capacity(lcx.names.len());
    let mut name_to_idx: crate::fast_hash::LookupMap<&str, usize> =
        crate::fast_hash::LookupMap::with_capacity(lcx.names.len());
    for name in lcx.names {
        if funcs.get(name).is_some_and(Result::is_ok) || repr_body_of(name).is_some() {
            let idx = node_names.len();
            if name_to_idx.insert(name.as_str(), idx).is_none() {
                node_names.push(name);
            }
        }
    }
    let n = node_names.len();
    if n == 0 {
        return HashSet::new();
    }
    let build_edges = |&caller_name: &&JsName| -> Vec<usize> {
        let mut edges = Vec::new();
        if let Some(native_body) = repr_body_of(caller_name) {
            for stmt in &native_body.statements {
                jsast::visit_idents(stmt, &mut |ident| {
                    if let Some(&callee_idx) = name_to_idx.get(ident) {
                        edges.push(callee_idx);
                    }
                });
            }
            edges.sort_unstable();
            edges.dedup();
            return edges;
        }
        let abi_plan = item_to_group
            .get(caller_name)
            .and_then(|&g| miss_groups[g].abi.plan())
            .unwrap_or(lcx.plan);
        let str_repr = lcx.str_region.str_repr_for(caller_name, Some(abi_plan));
        let plan_retargets = abi_plan.call_retargets(caller_name);
        let merged = lcx
            .str_region
            .merged_retargets_for(str_repr, plan_retargets);
        let retargets = merged.as_ref().unwrap_or(plan_retargets);
        if let Some(meta) = post_opt_meta.and_then(|m| m.get(caller_name)) {
            for (item, opt_link_name) in &meta.direct_call_drop_targets {
                let target_str = retargets
                    .get(item)
                    .map(JsName::as_str)
                    .or_else(|| lcx.ctx.items.get(item).map(|e| e.name.as_str()))
                    .or_else(|| opt_link_name.as_ref().map(JsName::as_str));
                if let Some(callee_idx) = target_str.and_then(|s| name_to_idx.get(s).copied()) {
                    edges.push(callee_idx);
                }
            }
            edges.sort_unstable();
            edges.dedup();
            return edges;
        }
        let Some(Ok(func)) = funcs.get(caller_name) else {
            return edges;
        };
        let Some(interns) = lcx.table.get(caller_name).and_then(|it| it.jir.interns()) else {
            return edges;
        };
        let mut record_target = |item: &crate::jir::ItemId, link_name: crate::jir::StrId| {
            let target_str = retargets
                .get(item)
                .map(JsName::as_str)
                .or_else(|| lcx.ctx.items.get(item).map(|e| e.name.as_str()))
                .or_else(|| interns.str(link_name));
            if let Some(callee_idx) = target_str.and_then(|s| name_to_idx.get(s).copied()) {
                edges.push(callee_idx);
            }
        };
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    mires_jir_ssa::repr::OpKind::Call {
                        callee: mires_jir_ssa::repr::RCallee::Direct { item, link_name },
                        ..
                    } => record_target(item, *link_name),
                    mires_jir_ssa::repr::OpKind::Drop {
                        glue: mires_object::jir::semantic::DropGlue::Direct(target),
                        ..
                    } => record_target(&target.item, target.link_name),
                    _ => {}
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        edges
    };
    let adj: Vec<Vec<usize>> = if n > 256 && crate::par::num_threads() > 1 {
        crate::par::map(&node_names, build_edges)
    } else {
        node_names.iter().map(build_edges).collect()
    };
    let cyclic = crate::analysis::graph::cyclic_nodes(n, |i| adj[i].iter().copied());
    node_names
        .into_iter()
        .zip(cyclic)
        .filter(|&(_, is_cyclic)| is_cyclic)
        .map(|(name, _)| name.as_str().to_owned())
        .collect()
}

struct ThinLtoStreamCx<'a> {
    lcx: &'a LowerAllCx<'a>,
    opt_cx: &'a OptFuncCx<'a>,
    ascii: Option<&'a crate::analysis::ascii::AsciiFacts>,
    readonly_callees: Option<&'a Arc<BTreeSet<JsName>>>,
    erased_cast_facts: Option<&'a crate::lower::js::ptr::ErasedCastFacts>,
    prepare_view: ThinLtoPrepareView<'a>,
    apply_ctx: &'a ApplyCtx<'a>,
    fat_str_opt_fast: &'a FatStrOptFastLookup<'a>,
    recursive_fns: Option<&'a HashSet<String>>,
    spill_prefix: &'a str,
    sentinel_err: &'a JsName,
    needs_telemetry: bool,
    hoist_enabled: bool,
    cache_cx: Option<&'a FnLowerCacheCx<'a>>,
}

struct FnLowerProbeCx<'a> {
    lcx: &'a LowerAllCx<'a>,
    opt_cx: &'a OptFuncCx<'a>,
    ascii: Option<&'a crate::analysis::ascii::AsciiFacts>,
    readonly_callees: Option<&'a Arc<BTreeSet<JsName>>>,
    erased_cast_facts: Option<&'a crate::lower::js::ptr::ErasedCastFacts>,
    spill_prefix: &'a str,
    sentinel_err: &'a JsName,
    is_streaming: bool,
}

struct BatchedFnProbe<'a> {
    item_work: LowerWorkItem<'a>,
    /// Deferred `OptFuncMemCache` hit held by `Arc` so `fn_lowers` hits never clone
    /// `VerifiedFunc<AbiRewritten>`; materialized only if `fn_lowers` misses.
    deferred_opt_func: Option<Arc<crate::daemon::CachedOptFunc>>,
    /// True iff `item_work.prepared` came from a lazy canonical-opt outcome hit (avoiding
    /// `prepare_opt_func` on `fn_lowers` hits); on any `fn_lowers` miss/refusal, `item_work.prepared`
    /// is cleared so `lower_one_item` runs `prepare_opt_func` cleanly.
    deferred_canon_opt_lazy: bool,
    fn_lower_key: Option<crate::daemon::FnLowerKey>,
    is_fat: bool,
    peeked_lower: Option<Arc<crate::daemon::CachedFnLower>>,
    peeked_retained_ast: Option<Arc<CachedRetainedAst>>,
    pending_opt: Option<PendingOptInsert>,
    pending_opt_meta: Option<PendingOptMetaInsert>,
}

/// Zero-contention batch preparation & cache probe for `fn_work`:
/// 1. Prepares any unprepared `Fn` items via parallel dual `(raw, canon)` `OptFuncKey` ->
///    main-thread `opt_fns`/`opt_post_meta`/`canon_opt_outcomes` lookup -> parallel skip/optimize.
/// 2. Memo-probes `FnLowerKey`s in parallel (`fn_lower_key_memo`) before computing exact
///    `compute_fn_lower_key_with_scratch` only on memo misses.
/// 3. Main-thread uncontended `fn_lowers.peek` + single-lock `get_retained_ast_batch`.
#[expect(
    clippy::too_many_lines,
    reason = "four-phase zero-contention cache probe with canon-opt lazy defer and FnLowerKey memoization"
)]
fn batch_probe_fn_work<'a>(
    pcx: &FnLowerProbeCx<'_>,
    cache_cx: &FnLowerCacheCx<'_>,
    mut work: Vec<LowerWorkItem<'a>>,
) -> Vec<BatchedFnProbe<'a>> {
    use crate::daemon::CachedFnLower;

    let _scope = crate::profile::scope("thin_lto.phase_c.batch_probe");
    let lcx = pcx.lcx;
    let len = work.len();
    let needs_telemetry = pcx.opt_cx.opts.needs_lane_telemetry();
    let mut local_post_meta: Vec<Option<Arc<CachedOptPostMeta>>> = (0..len).map(|_| None).collect();
    let mut deferred_opt_slots: Vec<Option<Arc<crate::daemon::CachedOptFunc>>> =
        (0..len).map(|_| None).collect();
    let mut deferred_canon_opt_policy: Vec<Option<mires_jir_ssa::repr::CarrierPolicy>> =
        vec![None; len];
    let mut deferred_canon_opt_lazy: Vec<bool> = vec![false; len];
    let mut pending_opt_slots: Vec<Option<PendingOptInsert>> = (0..len).map(|_| None).collect();
    let mut pending_opt_meta_slots: Vec<Option<PendingOptMetaInsert>> =
        (0..len).map(|_| None).collect();

    let is_cacheable_fn = |item_work: &LowerWorkItem<'_>| {
        let item_name = item_work.name;
        let is_repr_body = lcx.repr.bodies.contains_key(item_name)
            || lcx
                .repr_body_overrides
                .is_some_and(|m| m.contains_key(item_name));
        item_work.item.kind == crate::item::ItemKind::Fn
            && !is_repr_body
            && item_work.item.jir.interns().is_some()
            && item_work.func.as_ref().is_some_and(Result::is_ok)
    };

    // Step 0: batch-prepare any eligible Fn items not yet prepared by `prepare_bstr_ascii_thin_lto`.
    let unprepared_indices: Vec<usize> = (0..len)
        .filter(|&i| work[i].prepared.is_none() && is_cacheable_fn(&work[i]))
        .collect();
    if !unprepared_indices.is_empty() {
        let opt_keys: Vec<(crate::daemon::OptFuncKey, Hash128)> =
            crate::profile::time("thin_lto.phase_c.batch_probe.opt_keys", || {
                let work_ref = &work;
                let compute_key = |i: usize,
                                   extra_arena_defs: &mut Vec<
                    mires_object::jir::semantic::DefinitionId,
                >| {
                    let item_work = &work_ref[i];
                    let interns = item_work.item.jir.interns().expect("checked");
                    let func = item_work
                        .func
                        .as_ref()
                        .and_then(|r| r.as_ref().ok())
                        .expect("checked");
                    let pre = cache_cx
                        .pre_opt_scans
                        .and_then(|scans| scans.get(item_work.name.as_str()).map(Arc::as_ref));
                    fn_cache::compute_prepare_opt_keys_dual_with_cached_scan_fast(
                        item_work.name,
                        func,
                        interns,
                        cache_cx.opts_digest,
                        pcx.opt_cx,
                        cache_cx.bounds_fast,
                        cache_cx.effects_fast,
                        cache_cx.type_cache,
                        pre,
                        extra_arena_defs,
                    )
                };
                if unprepared_indices.len() > 32 && crate::par::num_threads() > 1 {
                    let num_chunks =
                        (crate::par::num_threads() * 4).clamp(1, unprepared_indices.len());
                    let chunk_size = unprepared_indices.len().div_ceil(num_chunks).max(1);
                    let chunks: Vec<&[usize]> = unprepared_indices.chunks(chunk_size).collect();
                    crate::par::map(&chunks, |chunk| {
                        let mut extra_arena_defs = Vec::new();
                        let mut out = Vec::with_capacity(chunk.len());
                        for &i in *chunk {
                            out.push(compute_key(i, &mut extra_arena_defs));
                        }
                        out
                    })
                    .into_iter()
                    .flatten()
                    .collect()
                } else {
                    let mut extra_arena_defs = Vec::new();
                    unprepared_indices
                        .iter()
                        .map(|&i| compute_key(i, &mut extra_arena_defs))
                        .collect()
                }
            });
        let (cached_opts, hit_metas_vec, canon_hits_vec) =
            crate::profile::time("thin_lto.phase_c.batch_probe.opt_peek", || {
                let cached_opts: Vec<Option<Arc<crate::daemon::CachedOptFunc>>> = opt_keys
                    .iter()
                    .map(|&(k, _)| cache_cx.opt_fns.get(k))
                    .collect();
                let hit_keys: Vec<crate::daemon::OptFuncKey> = opt_keys
                    .iter()
                    .zip(cached_opts.iter())
                    .filter_map(|(&(k, _), opt)| opt.is_some().then_some(k))
                    .collect();
                let hit_metas_vec = cache_cx.phase_c_analyses.get_opt_post_meta_batch(&hit_keys);
                let miss_canon_keys: Vec<Hash128> = opt_keys
                    .iter()
                    .zip(cached_opts.iter())
                    .filter_map(|(&(_, ck), opt)| opt.is_none().then_some(ck))
                    .collect();
                let canon_hits_vec = if !miss_canon_keys.is_empty() && !needs_telemetry {
                    cache_cx
                        .phase_c_analyses
                        .get_canon_opt_outcomes_batch(&miss_canon_keys)
                } else {
                    vec![None; miss_canon_keys.len()]
                };
                (cached_opts, hit_metas_vec, canon_hits_vec)
            });
        let mut hit_metas = hit_metas_vec.into_iter();
        let mut canon_hits = canon_hits_vec.into_iter();

        struct UnprepMetaMiss<'i> {
            idx: usize,
            name: &'i JsName,
            key: crate::daemon::OptFuncKey,
            interns: &'i crate::jir::Interns,
            body_ref: Option<crate::item::BodyRef<'i>>,
            cached_opt: Arc<crate::daemon::CachedOptFunc>,
        }
        struct UnprepMiss<'i> {
            idx: usize,
            name: &'i JsName,
            item: &'i LinkItem,
            key: crate::daemon::OptFuncKey,
            canon_key: Hash128,
            func: VerifiedFunc<AbiRewritten>,
            interns: &'i crate::jir::Interns,
            body_ref: Option<crate::item::BodyRef<'i>>,
        }
        let mut meta_miss_work: Vec<UnprepMetaMiss<'_>> = Vec::new();
        let mut miss_work: Vec<UnprepMiss<'_>> = Vec::new();
        crate::profile::time("thin_lto.phase_c.batch_probe.opt_apply", || {
            for ((idx, (key, canon_key)), cached_opt) in unprepared_indices
                .into_iter()
                .zip(opt_keys)
                .zip(cached_opts)
            {
                match cached_opt {
                    Some(cached) => match hit_metas.next().flatten() {
                        Some(meta) => {
                            work[idx].prepared = Some((cached.stats.clone(), None));
                            if !meta.unchanged_by_opt {
                                deferred_opt_slots[idx] = Some(cached);
                            }
                            local_post_meta[idx] = Some(meta);
                        }
                        None => {
                            let interns = work[idx].item.jir.interns().expect("checked");
                            let body_ref = work[idx].item.jir.body_ref();
                            meta_miss_work.push(UnprepMetaMiss {
                                idx,
                                name: work[idx].name,
                                key,
                                interns,
                                body_ref,
                                cached_opt: cached,
                            });
                        }
                    },
                    None => {
                        let canon_hit = canon_hits.next().flatten();
                        if let Some(outcome) = canon_hit {
                            if outcome.post_meta.unchanged_by_opt {
                                work[idx].prepared = Some((outcome.stats.clone(), None));
                                local_post_meta[idx] = Some(Arc::clone(&outcome.post_meta));
                                continue;
                            }
                            if let Some(post_policy) = outcome.post_opt_carrier_policy {
                                if outcome.post_meta.owned_scan.is_some()
                                    && outcome.post_meta.owned_closure.is_some()
                                {
                                    // Defer `prepare_opt_func` lazily: if `fn_lower_key_memo` and
                                    // `fn_lowers` hit, we never run `prepare_opt_func` at all!
                                    work[idx].prepared = Some((outcome.stats.clone(), None));
                                    local_post_meta[idx] = Some(Arc::clone(&outcome.post_meta));
                                    deferred_canon_opt_policy[idx] = Some(post_policy);
                                    deferred_canon_opt_lazy[idx] = true;
                                    continue;
                                }
                            }
                        }
                        let interns = work[idx].item.jir.interns().expect("checked");
                        let body_ref = work[idx].item.jir.body_ref();
                        if let Some(Ok(pre_opt_func)) = work[idx].func.take() {
                            miss_work.push(UnprepMiss {
                                idx,
                                name: work[idx].name,
                                item: work[idx].item,
                                key,
                                canon_key,
                                func: pre_opt_func,
                                interns,
                                body_ref,
                            });
                        }
                    }
                }
            }
            if !meta_miss_work.is_empty() {
                let run_hit = |item: UnprepMetaMiss<'_>| {
                    let pre = cache_cx
                        .pre_opt_scans
                        .and_then(|s| s.get(item.name.as_str()).map(Arc::as_ref));
                    let meta = Arc::new(fn_cache::compute_opt_post_meta_with_cached_pre(
                        &item.cached_opt.func,
                        item.interns,
                        cache_cx.type_cache,
                        pre,
                        item.body_ref,
                    ));
                    let pending_meta = Some((item.key, Arc::clone(&meta)));
                    let stats = item.cached_opt.stats.clone();
                    let deferred_opt = (!meta.unchanged_by_opt).then_some(item.cached_opt);
                    (item.idx, deferred_opt, stats, meta, pending_meta)
                };
                let resolved = if meta_miss_work.len() > 16 && crate::par::num_threads() > 1 {
                    crate::par::map_owned(meta_miss_work, run_hit)
                } else {
                    meta_miss_work.into_iter().map(run_hit).collect()
                };
                for (idx, deferred_opt, stats, meta, pending_meta) in resolved {
                    deferred_opt_slots[idx] = deferred_opt;
                    work[idx].prepared = Some((stats, None));
                    local_post_meta[idx] = Some(meta);
                    pending_opt_meta_slots[idx] = pending_meta;
                }
            }
        });
        if !miss_work.is_empty() {
            crate::profile::time("thin_lto.phase_c.batch_probe.opt_miss", || {
                let run_miss = |item: UnprepMiss<'_>| {
                    let pre = cache_cx
                        .pre_opt_scans
                        .and_then(|s| s.get(item.name.as_str()).map(Arc::as_ref));
                    let res = prepare_opt_func(item.name, item.func, item.interns, pcx.opt_cx);
                    let (pending_opt, pending_meta, pending_canon, post_meta) = match &res {
                        Ok((opt_fn, opt_stats, _)) if opt_stats.witnesses_failed == 0 => {
                            let opt_arc = Arc::new(crate::daemon::CachedOptFunc {
                                func: opt_fn.clone(),
                                stats: opt_stats.clone(),
                            });
                            let meta = Arc::new(fn_cache::compute_opt_post_meta_with_cached_pre(
                                opt_fn,
                                item.interns,
                                cache_cx.type_cache,
                                pre,
                                item.body_ref,
                            ));
                            let canon_ins = Some((
                                item.canon_key,
                                Arc::new(CachedCanonOptOutcome {
                                    stats: opt_stats.clone(),
                                    post_meta: Arc::clone(&meta),
                                    post_opt_carrier_policy: Some(opt_fn.carrier_policy()),
                                    old_interns: (!meta.unchanged_by_opt)
                                        .then(|| item.item.jir.snapshot_interns())
                                        .flatten(),
                                    cached_opt: (!meta.unchanged_by_opt)
                                        .then(|| Arc::clone(&opt_arc)),
                                }),
                            ));
                            (
                                Some((item.key, opt_arc)),
                                Some((item.key, Arc::clone(&meta))),
                                canon_ins,
                                Some(meta),
                            )
                        }
                        _ => (None, None, None, None),
                    };
                    (
                        item.idx,
                        res,
                        pending_opt,
                        pending_meta,
                        pending_canon,
                        post_meta,
                    )
                };
                let resolved = if miss_work.len() > 1 && crate::par::num_threads() > 1 {
                    crate::par::map_owned(miss_work, run_miss)
                } else {
                    miss_work.into_iter().map(run_miss).collect()
                };
                let mut canon_inserts: Vec<(Hash128, Arc<CachedCanonOptOutcome>)> = Vec::new();
                for (idx, res, pending_opt, pending_meta, pending_canon, post_meta) in resolved {
                    if let Some(ins) = pending_canon {
                        canon_inserts.push(ins);
                    }
                    match res {
                        Ok((opt_fn, opt_stats, opt_alloc)) => {
                            work[idx].func = Some(Ok(opt_fn));
                            work[idx].prepared = Some((opt_stats, opt_alloc));
                            local_post_meta[idx] = post_meta;
                            pending_opt_slots[idx] = pending_opt;
                            pending_opt_meta_slots[idx] = pending_meta;
                        }
                        Err(decline) => {
                            work[idx].func = Some(Err(decline));
                        }
                    }
                }
                if !canon_inserts.is_empty() {
                    cache_cx
                        .phase_c_analyses
                        .insert_canon_opt_outcomes_batch(canon_inserts);
                }
            });
        }
    }

    // Step 1: O(1) `fn_lower_key_memo` batch probe using precomputed batch/group environment
    // digests, falling back to exact `compute_fn_lower_key_with_scratch` ONLY for memo misses.
    let keys_and_fat: Vec<(Option<crate::daemon::FnLowerKey>, bool)> =
        crate::profile::time("thin_lto.phase_c.batch_probe.lower_keys", || {
            let batch_env = fn_cache::compute_fn_lower_batch_env_digest(
                lcx,
                cache_cx.env_hash,
                cache_cx.opts_digest,
                pcx.is_streaming,
                pcx.spill_prefix,
                pcx.sentinel_err,
                pcx.readonly_callees,
                pcx.erased_cast_facts,
                cache_cx.ascii_facts_digest,
            );
            // Deduplicate unique `(abi_plan_ptr, heap_override_ptr, windowed_override_ptr)` groups
            // (~13 per batch) so each group's environment digest is computed ONCE.
            let mut group_env_by_ptr: LookupMap<(usize, usize, usize), Hash128> = LookupMap::new();
            let mut item_group_digest: Vec<Hash128> = Vec::with_capacity(len);
            for item_work in &work {
                let plan = item_work.abi_plan.unwrap_or(lcx.plan);
                let pk = (
                    std::ptr::from_ref(plan) as usize,
                    item_work
                        .heap_override
                        .map_or(0, |h| std::ptr::from_ref(h) as usize),
                    item_work
                        .windowed_override
                        .map_or(0, |w| std::ptr::from_ref(w) as usize),
                );
                let gd = *group_env_by_ptr.entry(pk).or_insert_with(|| {
                    fn_cache::compute_fn_lower_group_env_digest(
                        &batch_env,
                        plan,
                        item_work.heap_override,
                        item_work.windowed_override,
                    )
                });
                item_group_digest.push(gd);
            }

            let work_ref = &work;
            let local_meta_ref = &local_post_meta;
            let deferred_opt_ref = &deferred_opt_slots;
            let deferred_canon_policy_ref = &deferred_canon_opt_policy;
            let item_group_digest_ref = &item_group_digest;

            let compute_memo_one =
                |i: usize, scratch: &mut fn_cache::FnLowerKeyScratch| -> (Option<Hash128>, bool) {
                    let item_work = &work_ref[i];
                    let item_name = item_work.name;
                    let item_ref = item_work.item;
                    let plan = item_work.abi_plan.unwrap_or(lcx.plan);
                    let is_fat = lcx.str_region.is_fat(item_name, Some(plan));
                    if !is_cacheable_fn(item_work) {
                        return (None, is_fat);
                    }
                    let Some((opt_stats, _)) = item_work.prepared.as_ref() else {
                        return (None, is_fat);
                    };
                    if opt_stats.witnesses_failed != 0 {
                        return (None, is_fat);
                    }
                    let Some(interns) = item_ref.jir.interns() else {
                        return (None, is_fat);
                    };
                    let precomputed_post_opt = local_meta_ref[i]
                        .as_deref()
                        .or_else(|| cache_cx.post_opt_meta.get(item_name).map(Arc::as_ref));
                    let Some(post_meta) = precomputed_post_opt else {
                        return (None, is_fat);
                    };
                    let (func_item, carrier_policy) =
                        if let Some(post_policy) = deferred_canon_policy_ref[i] {
                            let Some(Ok(pre_vf)) = item_work.func.as_ref() else {
                                return (None, is_fat);
                            };
                            (pre_vf.item, post_policy)
                        } else if let Some(cached_opt) = deferred_opt_ref[i].as_deref() {
                            (cached_opt.func.item, cached_opt.func.carrier_policy())
                        } else if let Some(Ok(vf)) = item_work.func.as_ref() {
                            (vf.item, vf.carrier_policy())
                        } else {
                            return (None, is_fat);
                        };
                    let heap = item_work.heap_override.unwrap_or(lcx.ctx.heap);
                    let mk = fn_cache::compute_fn_lower_memo_key(
                        item_group_digest_ref[i],
                        item_name,
                        item_ref,
                        func_item,
                        carrier_policy,
                        interns,
                        lcx,
                        pcx.opt_cx,
                        plan,
                        heap,
                        cache_cx.type_cache,
                        cache_cx.env_hash,
                        post_meta,
                        scratch,
                    );
                    (mk, is_fat)
                };

            let memo_and_fat: Vec<(Option<Hash128>, bool)> =
                if len > 32 && crate::par::num_threads() > 1 {
                    let num_chunks = (crate::par::num_threads() * 4).clamp(1, len);
                    let chunk_size = len.div_ceil(num_chunks).max(1);
                    let ranges: Vec<std::ops::Range<usize>> = (0..len)
                        .step_by(chunk_size)
                        .map(|start| start..(start + chunk_size).min(len))
                        .collect();
                    crate::par::map(&ranges, |range| {
                        let mut scratch = fn_cache::FnLowerKeyScratch::new();
                        let mut out = Vec::with_capacity(range.len());
                        for i in range.clone() {
                            out.push(compute_memo_one(i, &mut scratch));
                        }
                        out
                    })
                    .into_iter()
                    .flatten()
                    .collect()
                } else {
                    let mut scratch = fn_cache::FnLowerKeyScratch::new();
                    (0..len)
                        .map(|i| compute_memo_one(i, &mut scratch))
                        .collect()
                };

            let present_memo_keys: Vec<Hash128> =
                memo_and_fat.iter().filter_map(|&(mk, _)| mk).collect();
            let mut memo_hits = cache_cx
                .phase_c_analyses
                .get_fn_lower_keys_batch(&present_memo_keys)
                .into_iter();

            let mut out: Vec<(Option<crate::daemon::FnLowerKey>, bool)> = Vec::with_capacity(len);
            let mut miss_indices: Vec<(usize, Option<Hash128>)> = Vec::new();
            for (i, &(mk_opt, is_fat)) in memo_and_fat.iter().enumerate() {
                let hit = mk_opt.and_then(|_| memo_hits.next().flatten());
                if hit.is_some() {
                    out.push((hit, is_fat));
                } else {
                    out.push((None, is_fat));
                    if is_cacheable_fn(&work_ref[i]) {
                        miss_indices.push((i, mk_opt));
                    }
                }
            }

            if !miss_indices.is_empty() {
                let compute_exact_one = |i: usize,
                                         scratch: &mut fn_cache::FnLowerKeyScratch|
                 -> Option<crate::daemon::FnLowerKey> {
                    if deferred_canon_opt_lazy[i] {
                        // Lazy canon-opt missed `fn_lower_key_memo`: fail closed to `None` so the
                        // worker clears `prepared` and runs `prepare_opt_func` + lowering cleanly.
                        return None;
                    }
                    let item_work = &work_ref[i];
                    let item_name = item_work.name;
                    let item_ref = item_work.item;
                    let plan = item_work.abi_plan.unwrap_or(lcx.plan);
                    let is_fat = out[i].1;
                    let post_opt_func_opt = deferred_opt_ref[i]
                        .as_deref()
                        .map(|c| &c.func)
                        .or_else(|| item_work.func.as_ref().and_then(|r| r.as_ref().ok()));
                    let (Some(interns), Some(post_opt_func), Some((opt_stats, _))) = (
                        item_ref.jir.interns(),
                        post_opt_func_opt,
                        item_work.prepared.as_ref(),
                    ) else {
                        return None;
                    };
                    if opt_stats.witnesses_failed != 0 {
                        return None;
                    }
                    let heap = item_work.heap_override.unwrap_or(lcx.ctx.heap);
                    let windowed = item_work
                        .windowed_override
                        .unwrap_or(lcx.windowed_chunk_slice_params);
                    let ascii_for_item = (!is_fat)
                        .then(|| pcx.ascii.map(|a| a.for_item(item_name)))
                        .flatten();
                    let precomputed_post_opt = local_meta_ref[i]
                        .as_deref()
                        .or_else(|| cache_cx.post_opt_meta.get(item_name).map(Arc::as_ref));
                    fn_cache::compute_fn_lower_key_with_scratch(
                        &FnLowerKeyInput {
                            name: item_name,
                            item: item_ref,
                            func: post_opt_func,
                            interns,
                            lcx,
                            opt_cx: pcx.opt_cx,
                            abi_plan: plan,
                            heap,
                            windowed,
                            ascii: ascii_for_item,
                            readonly_callees: pcx.readonly_callees,
                            erased_cast_facts: pcx.erased_cast_facts,
                            spill_prefix: pcx.spill_prefix,
                            sentinel_err: pcx.sentinel_err,
                            opts_digest: cache_cx.opts_digest,
                            is_streaming: pcx.is_streaming,
                            type_cache: cache_cx.type_cache,
                            env_hash: cache_cx.env_hash,
                            precomputed_post_opt,
                            phase_c_cache: Some(cache_cx.phase_c_analyses),
                        },
                        scratch,
                    )
                };
                let computed: Vec<(usize, Option<Hash128>, Option<crate::daemon::FnLowerKey>)> =
                    if miss_indices.len() > 32 && crate::par::num_threads() > 1 {
                        let num_chunks =
                            (crate::par::num_threads() * 4).clamp(1, miss_indices.len());
                        let chunk_size = miss_indices.len().div_ceil(num_chunks).max(1);
                        let chunks: Vec<&[(usize, Option<Hash128>)]> =
                            miss_indices.chunks(chunk_size).collect();
                        crate::par::map(&chunks, |chunk| {
                            let mut scratch = fn_cache::FnLowerKeyScratch::new();
                            let mut chunk_out = Vec::with_capacity(chunk.len());
                            for &(i, mk_opt) in *chunk {
                                chunk_out.push((i, mk_opt, compute_exact_one(i, &mut scratch)));
                            }
                            chunk_out
                        })
                        .into_iter()
                        .flatten()
                        .collect()
                    } else {
                        let mut scratch = fn_cache::FnLowerKeyScratch::new();
                        miss_indices
                            .iter()
                            .map(|&(i, mk_opt)| (i, mk_opt, compute_exact_one(i, &mut scratch)))
                            .collect()
                    };
                let mut to_memo: Vec<(Hash128, crate::daemon::FnLowerKey)> = Vec::new();
                for (i, mk_opt, key_opt) in computed {
                    out[i].0 = key_opt;
                    if let (Some(mk), Some(lk)) = (mk_opt, key_opt) {
                        to_memo.push((mk, lk));
                    }
                }
                if !to_memo.is_empty() {
                    cache_cx
                        .phase_c_analyses
                        .insert_fn_lower_keys_batch(to_memo);
                }
            }
            out
        });

    // Step 2 (Main thread, 0 cross-thread contention): peek `fn_lowers` + batch-get `retained_ast`.
    let (peeked_lowers, retained_asts_vec) =
        crate::profile::time("thin_lto.phase_c.batch_probe.peek", || {
            let peeked_lowers: Vec<Option<Arc<CachedFnLower>>> = keys_and_fat
                .iter()
                .map(|&(key, _)| key.and_then(|k| cache_cx.fn_lowers.peek(k)))
                .collect();
            let retained_keys: Vec<crate::daemon::FnLowerKey> = keys_and_fat
                .iter()
                .zip(peeked_lowers.iter())
                .filter_map(|(&(key, _), peeked)| {
                    let k = key?;
                    matches!(peeked.as_deref(), Some(CachedFnLower::Retained { .. })).then_some(k)
                })
                .collect();
            let retained_asts = cache_cx
                .phase_c_analyses
                .get_retained_ast_batch(&retained_keys);
            (peeked_lowers, retained_asts)
        });
    crate::profile::time("thin_lto.phase_c.batch_probe.assemble", || {
        let mut retained_asts = retained_asts_vec.into_iter();
        let mut probes = Vec::with_capacity(len);
        for (
            (
                (
                    (((item_work, deferred_opt_func), is_canon_lazy), (fn_lower_key, is_fat)),
                    peeked_lower,
                ),
                pending_opt,
            ),
            pending_opt_meta,
        ) in work
            .into_iter()
            .zip(deferred_opt_slots)
            .zip(deferred_canon_opt_lazy)
            .zip(keys_and_fat)
            .zip(peeked_lowers)
            .zip(pending_opt_slots)
            .zip(pending_opt_meta_slots)
        {
            let peeked_retained_ast = if fn_lower_key.is_some()
                && matches!(
                    peeked_lower.as_deref(),
                    Some(CachedFnLower::Retained { .. })
                ) {
                retained_asts.next().flatten()
            } else {
                None
            };
            probes.push(BatchedFnProbe {
                item_work,
                deferred_opt_func,
                deferred_canon_opt_lazy: is_canon_lazy,
                fn_lower_key,
                is_fat,
                peeked_lower,
                peeked_retained_ast,
                pending_opt,
                pending_opt_meta,
            });
        }
        probes
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal zero-lock FnLowerMemCache hit reconstruction helper"
)]
fn try_hit_streamed_or_retained_fn_lower_batched(
    scx: &ThinLtoStreamCx<'_>,
    cache_cx: &FnLowerCacheCx<'_>,
    key: crate::daemon::FnLowerKey,
    item_work: &LowerWorkItem<'_>,
    is_fat: bool,
    peeked_lower: &crate::daemon::CachedFnLower,
    peeked_retained_ast: Option<Arc<CachedRetainedAst>>,
    pending_opt: Option<PendingOptInsert>,
    pending_opt_meta: Option<PendingOptMetaInsert>,
) -> Option<LowerItemOutcome> {
    use crate::daemon::CachedFnLower;

    let (opt_stats, opt_alloc) = item_work.prepared.as_ref()?;
    let lcx = scx.lcx;
    let opts = lcx.ctx.opts;
    let idx = item_work.idx;
    let name = item_work.name;
    let item = item_work.item;
    match peeked_lower {
        CachedFnLower::Streamed {
            apply_key,
            pre_apply_refs,
            has_dts,
            hoist_facts,
            prepared,
        } => {
            let Ok(pre_refs_changed) = fn_cache::check_cached_refs_refusal_fast(
                item,
                pre_apply_refs,
                cache_cx.defined_fast,
                cache_cx.live_fast,
            ) else {
                return None;
            };
            let clone_prefix = crate::lower::js::value::LARGE_ENUM_CLONE_PREFIX;
            let has_unregistered_clone = pre_apply_refs
                .range::<str, _>(str_range_from(clone_prefix))
                .take_while(|r| r.as_str().starts_with(clone_prefix))
                .any(|r| !cache_cx.defined_fast.contains(r.as_str()));
            if has_unregistered_clone {
                return None;
            }
            if opts.is_optimized()
                && pre_apply_refs
                    .iter()
                    .any(|r| fn_cache::ref_may_be_const_or_static(r, lcx.table))
            {
                return None;
            }
            let is_recursive = scx
                .recursive_fns
                .is_some_and(|set| set.contains(name.as_str()));
            let cur_apply_key = fn_cache::compute_apply_key_with_fast(
                &ApplyKeyInput {
                    item,
                    pre_apply_refs,
                    opts,
                    opts_digest: cache_cx.opts_digest,
                    fat_str_opt: scx.apply_ctx.fat_str_opt,
                    plain_box_only: scx.apply_ctx.plain_box_only,
                    fat_str: is_fat,
                    is_recursive,
                },
                Some(scx.fat_str_opt_fast),
            );
            if cur_apply_key != *apply_key {
                return None;
            }
            if !fn_cache::prepare_apply_verify_deps_valid(prepared, scx.apply_ctx.verify_cfg) {
                return None;
            }
            let refs_changed = if std::ptr::eq(lcx.defined, scx.apply_ctx.defined)
                && std::ptr::eq(lcx.live, scx.apply_ctx.live)
            {
                if pre_apply_refs == &prepared.refs {
                    pre_refs_changed
                } else {
                    let Ok(changed) = fn_cache::check_cached_refs_refusal_fast(
                        item,
                        &prepared.refs,
                        cache_cx.defined_fast,
                        cache_cx.live_fast,
                    ) else {
                        return None;
                    };
                    changed
                }
            } else {
                let Ok(changed) = fn_cache::check_cached_refs_refusal(
                    item,
                    &prepared.refs,
                    scx.apply_ctx.defined,
                    scx.apply_ctx.live,
                ) else {
                    return None;
                };
                changed
            };
            let commit = reconstruct_prepared_commit_from_cache(
                name,
                item,
                prepared,
                opt_stats.clone(),
                opt_alloc.clone(),
                refs_changed,
                &scx.prepare_view,
            );
            Some(LowerItemOutcome {
                idx,
                row: PhaseCRow::Streamed {
                    name: name.clone(),
                    has_dts: *has_dts,
                    commit,
                    facts: scx.hoist_enabled.then(|| hoist_facts.clone()),
                },
                item_retry: false,
                hit_stat: FnLowerHitStat::Streamed,
                pending_opt,
                pending_opt_meta,
                pending_fn_lower: None,
                pending_retained_ast: None,
            })
        }
        CachedFnLower::Retained { body } => {
            if fn_cache::check_cached_refs_refusal_fast(
                item,
                &body.refs,
                cache_cx.defined_fast,
                cache_cx.live_fast,
            )
            .is_err()
            {
                return None;
            }
            let allow_bigint = opts.ecma_target().supports_bigint_literals();
            let bstr_strings = !lcx.ctx.fat_str;
            let (cached_ast, pending_retained_ast) = match peeked_retained_ast {
                Some(ast) => (Some(ast), None),
                None => {
                    let ast = Arc::new(CachedRetainedAst::build(
                        Arc::new(body.decl.clone()),
                        allow_bigint,
                        bstr_strings,
                        scx.hoist_enabled,
                    ));
                    (Some(Arc::clone(&ast)), Some((key, ast)))
                }
            };
            let restored = fn_cache::restore_lowered_body_cow(body, lcx.defined, cached_ast);
            Some(LowerItemOutcome {
                idx,
                row: PhaseCRow::Retained(Box::new(LoweredRow {
                    name: name.clone(),
                    result: Ok(restored),
                    stats: opt_stats.clone(),
                    alloc: opt_alloc.clone(),
                })),
                item_retry: false,
                hit_stat: FnLowerHitStat::Retained,
                pending_opt,
                pending_opt_meta,
                pending_fn_lower: None,
                pending_retained_ast,
            })
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "streaming vs retained lowering dispatcher coordinating FnLowerMemCache and CachedRetainedAst"
)]
fn stream_or_retain_thin_lto_fn_item(
    scx: &ThinLtoStreamCx<'_>,
    probe: BatchedFnProbe<'_>,
) -> LowerItemOutcome {
    use crate::daemon::CachedFnLower;
    use crate::link::hoist_consts::{prescan_item_for_hoist_consts, HoistPreScan};

    let BatchedFnProbe {
        mut item_work,
        deferred_opt_func,
        deferred_canon_opt_lazy,
        fn_lower_key,
        is_fat,
        peeked_lower,
        peeked_retained_ast,
        mut pending_opt,
        mut pending_opt_meta,
    } = probe;
    let lcx = scx.lcx;
    let opts = lcx.ctx.opts;
    let fat_str = lcx.ctx.fat_str;
    let item_ref = item_work.item;
    let hit_stat = if let (Some(cache_cx), Some(key)) = (scx.cache_cx, fn_lower_key) {
        if let Some(peeked) = peeked_lower.as_deref() {
            if let Some(hit) = try_hit_streamed_or_retained_fn_lower_batched(
                scx,
                cache_cx,
                key,
                &item_work,
                is_fat,
                peeked,
                peeked_retained_ast,
                pending_opt.take(),
                pending_opt_meta.take(),
            ) {
                return hit;
            }
        }
        FnLowerHitStat::Miss
    } else {
        FnLowerHitStat::None
    };

    if deferred_canon_opt_lazy {
        // Lazy canon-opt missed or was refused by `fn_lowers`: clear `prepared` so
        // `lower_one_item` runs `prepare_opt_func` on this item cleanly.
        item_work.prepared = None;
    } else if let Some(cached_opt) = deferred_opt_func {
        item_work.func = Some(Ok(cached_opt.func.clone()));
    }

    let (idx, row, item_retry) = lower_one_item(
        lcx,
        scx.opt_cx,
        scx.ascii,
        scx.readonly_callees,
        scx.erased_cast_facts,
        item_work,
    );
    let LoweredRow {
        name,
        result,
        stats,
        alloc,
    } = row;
    if item_retry {
        let phase_row = match result {
            Ok(lowering) => PhaseCRow::Retained(Box::new(LoweredRow {
                name,
                result: Ok(lowering),
                stats,
                alloc,
            })),
            Err(decline) => PhaseCRow::Declined {
                name,
                decline,
                stats,
                alloc,
            },
        };
        return LowerItemOutcome {
            idx,
            row: phase_row,
            item_retry: true,
            hit_stat,
            pending_opt,
            pending_opt_meta,
            pending_fn_lower: None,
            pending_retained_ast: None,
        };
    }
    match result {
        Err(decline) => LowerItemOutcome {
            idx,
            row: PhaseCRow::Declined {
                name,
                decline,
                stats,
                alloc,
            },
            item_retry: false,
            hit_stat,
            pending_opt,
            pending_opt_meta,
            pending_fn_lower: None,
            pending_retained_ast: None,
        },
        Ok(mut lowered_body) => {
            let clone_prefix = crate::lower::js::value::LARGE_ENUM_CLONE_PREFIX;
            let has_unregistered_clone_helper = lowered_body
                .refs
                .range::<str, _>(str_range_from(clone_prefix))
                .take_while(|r| r.as_str().starts_with(clone_prefix))
                .any(|r| !lcx.defined.contains(r));
            let references_abi_spill = lowered_body.refs.contains(scx.sentinel_err)
                || lowered_body
                    .refs
                    .range::<str, _>(str_range_from(scx.spill_prefix))
                    .take_while(|r| r.as_str().starts_with(scx.spill_prefix))
                    .next()
                    .is_some();
            let prescan = if !matches!(
                lowered_body.decl.as_stmt(),
                jsast::Stmt::FunctionDecl { .. }
            ) || !lowered_body.hoisted_consts.is_empty()
                || !lowered_body.bigints.is_empty()
                || has_unregistered_clone_helper
                || references_abi_spill
            {
                HoistPreScan::Retain
            } else {
                prescan_item_for_hoist_consts(
                    &name,
                    lowered_body.decl.as_stmt(),
                    &lowered_body.refs,
                    false,
                    lcx.table,
                    opts,
                    fat_str,
                )
            };
            let cacheable_body = fn_lower_key.is_some()
                && stats.witnesses_failed == 0
                && lowered_body.zombies.is_empty();
            match prescan {
                HoistPreScan::Retain => {
                    let (pending_fn_lower, pending_retained_ast) = if cacheable_body {
                        let key = fn_lower_key.expect("checked above");
                        let ast = Arc::new(CachedRetainedAst::build(
                            Arc::clone(lowered_body.decl.as_stmt_arc()),
                            opts.ecma_target().supports_bigint_literals(),
                            !fat_str,
                            scx.hoist_enabled,
                        ));
                        lowered_body.decl.attach_cached_ast(Arc::clone(&ast));
                        (
                            Some((
                                key,
                                Arc::new(CachedFnLower::Retained {
                                    body: fn_cache::build_cached_lowered_body(
                                        &lowered_body,
                                        lcx.defined,
                                    ),
                                }),
                            )),
                            Some((key, ast)),
                        )
                    } else {
                        (None, None)
                    };
                    LowerItemOutcome {
                        idx,
                        row: PhaseCRow::Retained(Box::new(LoweredRow {
                            name,
                            result: Ok(lowered_body),
                            stats,
                            alloc,
                        })),
                        item_retry: false,
                        hit_stat,
                        pending_opt,
                        pending_opt_meta,
                        pending_fn_lower,
                        pending_retained_ast,
                    }
                }
                HoistPreScan::Skip(facts) => {
                    let has_dts = lowered_body.dts.is_some();
                    let pre_apply_refs = cacheable_body.then(|| lowered_body.refs.clone());
                    let cached_hoist_facts = cacheable_body.then(|| facts.clone());
                    let commit = scx.prepare_view.prepare_one_row(
                        LoweredRow {
                            name: name.clone(),
                            result: Ok(lowered_body),
                            stats,
                            alloc,
                        },
                        scx.apply_ctx,
                        scx.recursive_fns,
                        scx.needs_telemetry,
                    );
                    let pending_fn_lower = if let (
                        Some(cache_cx),
                        Some(key),
                        Some(pre_refs),
                        Some(hoist_facts),
                        CommitAction::Applied(ref ready),
                        Some(ref lex_facts),
                    ) = (
                        scx.cache_cx,
                        fn_lower_key,
                        pre_apply_refs,
                        cached_hoist_facts,
                        &commit.commit.action,
                        &commit.extra.lex_facts,
                    ) {
                        if ready.zombies.is_empty() && commit.commit.stats.witnesses_failed == 0 {
                            let is_recursive = scx
                                .recursive_fns
                                .is_some_and(|set| set.contains(name.as_str()));
                            let apply_key = fn_cache::compute_apply_key_with_fast(
                                &ApplyKeyInput {
                                    item: item_ref,
                                    pre_apply_refs: &pre_refs,
                                    opts,
                                    opts_digest: cache_cx.opts_digest,
                                    fat_str_opt: scx.apply_ctx.fat_str_opt,
                                    plain_box_only: scx.apply_ctx.plain_box_only,
                                    fat_str: is_fat,
                                    is_recursive,
                                },
                                Some(scx.fat_str_opt_fast),
                            );
                            Some((
                                key,
                                Arc::new(CachedFnLower::Streamed {
                                    apply_key,
                                    pre_apply_refs: pre_refs,
                                    has_dts,
                                    hoist_facts,
                                    prepared: fn_cache::build_cached_prepare_apply(
                                        ready,
                                        lex_facts,
                                        scx.apply_ctx,
                                    ),
                                }),
                            ))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    LowerItemOutcome {
                        idx,
                        row: PhaseCRow::Streamed {
                            name,
                            has_dts,
                            commit,
                            facts: scx.hoist_enabled.then_some(facts),
                        },
                        item_retry: false,
                        hit_stat,
                        pending_opt,
                        pending_opt_meta,
                        pending_fn_lower,
                        pending_retained_ast: None,
                    }
                }
            }
        }
    }
}

struct IncrementalLowerCx<'a> {
    lcx: &'a LowerAllCx<'a>,
    opt_cx: &'a OptFuncCx<'a>,
    ascii: Option<&'a crate::analysis::ascii::AsciiFacts>,
    readonly_callees: Option<&'a Arc<BTreeSet<JsName>>>,
    erased_cast_facts: Option<&'a crate::lower::js::ptr::ErasedCastFacts>,
    cache_cx: Option<&'a FnLowerCacheCx<'a>>,
}

fn lower_incremental_fn_item_cached(
    icx: &IncrementalLowerCx<'_>,
    probe: BatchedFnProbe<'_>,
) -> LowerItemOutcome {
    use crate::daemon::CachedFnLower;

    let BatchedFnProbe {
        mut item_work,
        deferred_opt_func,
        deferred_canon_opt_lazy,
        fn_lower_key,
        peeked_lower,
        peeked_retained_ast,
        pending_opt,
        pending_opt_meta,
        ..
    } = probe;
    let lcx = icx.lcx;
    let item_name = item_work.name;
    let item_ref = item_work.item;
    let hit_stat = if let (Some(cache_cx), Some(key)) = (icx.cache_cx, fn_lower_key) {
        if let Some((opt_stats, opt_alloc)) = item_work.prepared.as_ref() {
            if let Some(CachedFnLower::Retained { body }) = peeked_lower.as_deref() {
                if fn_cache::check_cached_refs_refusal_fast(
                    item_ref,
                    &body.refs,
                    cache_cx.defined_fast,
                    cache_cx.live_fast,
                )
                .is_ok()
                {
                    let allow_bigint = lcx.ctx.opts.ecma_target().supports_bigint_literals();
                    let bstr_strings = !lcx.ctx.fat_str;
                    let hoist_enabled = PassConfig::from_opts(lcx.ctx.opts).hoist_consts();
                    let (cached_ast, pending_retained_ast) = match peeked_retained_ast {
                        Some(ast) => (Some(ast), None),
                        None => {
                            let ast = Arc::new(CachedRetainedAst::build(
                                Arc::new(body.decl.clone()),
                                allow_bigint,
                                bstr_strings,
                                hoist_enabled,
                            ));
                            (Some(Arc::clone(&ast)), Some((key, ast)))
                        }
                    };
                    let restored =
                        fn_cache::restore_lowered_body_cow(body, lcx.defined, cached_ast);
                    return LowerItemOutcome {
                        idx: item_work.idx,
                        row: PhaseCRow::Retained(Box::new(LoweredRow {
                            name: item_name.clone(),
                            result: Ok(restored),
                            stats: opt_stats.clone(),
                            alloc: opt_alloc.clone(),
                        })),
                        item_retry: false,
                        hit_stat: FnLowerHitStat::Retained,
                        pending_opt,
                        pending_opt_meta,
                        pending_fn_lower: None,
                        pending_retained_ast,
                    };
                }
            }
            FnLowerHitStat::Miss
        } else {
            FnLowerHitStat::None
        }
    } else {
        FnLowerHitStat::None
    };

    if deferred_canon_opt_lazy {
        item_work.prepared = None;
    } else if let Some(cached_opt) = deferred_opt_func {
        item_work.func = Some(Ok(cached_opt.func.clone()));
    }

    let (idx, mut row, item_retry) = lower_one_item(
        lcx,
        icx.opt_cx,
        icx.ascii,
        icx.readonly_callees,
        icx.erased_cast_facts,
        item_work,
    );
    let (pending_fn_lower, pending_retained_ast) = if !item_retry {
        match (&mut row.result, fn_lower_key) {
            (Ok(body), Some(key)) if row.stats.witnesses_failed == 0 && body.zombies.is_empty() => {
                let ast = Arc::new(CachedRetainedAst::build(
                    Arc::clone(body.decl.as_stmt_arc()),
                    lcx.ctx.opts.ecma_target().supports_bigint_literals(),
                    !lcx.ctx.fat_str,
                    PassConfig::from_opts(lcx.ctx.opts).hoist_consts(),
                ));
                body.decl.attach_cached_ast(Arc::clone(&ast));
                (
                    Some((
                        key,
                        Arc::new(CachedFnLower::Retained {
                            body: fn_cache::build_cached_lowered_body(body, lcx.defined),
                        }),
                    )),
                    Some((key, ast)),
                )
            }
            _ => (None, None),
        }
    } else {
        (None, None)
    };
    LowerItemOutcome {
        idx,
        row: PhaseCRow::Retained(Box::new(row)),
        item_retry,
        hit_stat,
        pending_opt,
        pending_opt_meta,
        pending_fn_lower,
        pending_retained_ast,
    }
}

struct LoweredBatch {
    lowered: Vec<ThinLtoRow>,
    max_spills: u32,
    any_sentinel_err: bool,
    readonly_callees: Option<Arc<BTreeSet<JsName>>>,
    post_dce_out: Option<PostDceOutcome>,
    recursive_fns: Option<HashSet<String>>,
}

struct LoweringRetry {
    lowered: Vec<ThinLtoRow>,
    failed_groups: BTreeSet<GroupIdx>,
    readonly_callees: Option<Arc<BTreeSet<JsName>>>,
    post_dce_out: Option<PostDceOutcome>,
    recursive_fns: Option<HashSet<String>>,
}

enum AfterLower {
    Ready(LoweredBatch),
    Retry(LoweringRetry),
}

struct PreStage6HoistSnapshot {
    retained_rows: Vec<LoweredRow>,
    skipped_summary: crate::link::hoist_consts::HoistSkippedSummary,
    hoist_synthesized_names: BTreeSet<JsName>,
}

struct SynthesizedBatch {
    lowered: Vec<ThinLtoRow>,
    max_spills: u32,
    any_sentinel_err: bool,
    readonly_callees: Option<Arc<BTreeSet<JsName>>>,
    post_dce_out: Option<PostDceOutcome>,
    hoisted_consts_by_item: BTreeMap<JsName, Vec<JsName>>,
    added_items: bool,
    synthesized_names: BTreeSet<JsName>,
    fat_str_opt: FatStrOptCtx,
    bigints_by_item: BTreeMap<JsName, Vec<String>>,
    recursive_fns: Option<HashSet<String>>,
    pre_hoist_snapshot: Option<PreStage6HoistSnapshot>,
}

struct InstallableBatch {
    ordered_commits: Vec<ThinLtoPreparedCommit>,
    hoisted_consts_by_item: BTreeMap<JsName, Vec<JsName>>,
    added_items: bool,
    synthesized_names: BTreeSet<JsName>,
    bigints_by_item: BTreeMap<JsName, Vec<String>>,
}

struct PreparationRetry {
    ordered_commits: Vec<ThinLtoPreparedCommit>,
    failed_groups: BTreeSet<GroupIdx>,
    prev_max_spills: u32,
    prev_any_sentinel_err: bool,
    readonly_callees: Option<Arc<BTreeSet<JsName>>>,
    post_dce_out: Option<PostDceOutcome>,
    hoisted_consts_by_item: BTreeMap<JsName, Vec<JsName>>,
    added_items: bool,
    synthesized_names: BTreeSet<JsName>,
    fat_str_opt: FatStrOptCtx,
    bigints_by_item: BTreeMap<JsName, Vec<String>>,
    recursive_fns: Option<HashSet<String>>,
    pre_hoist_snapshot: Option<PreStage6HoistSnapshot>,
}

enum AfterPrepare {
    Ready(InstallableBatch),
    Retry(Box<PreparationRetry>),
}

struct RetryRollbackOpts {
    prev_max_spills: u32,
    prev_any_sentinel_err: bool,
    allow_parallel: bool,
}

struct RetryRollbackResult {
    removed_clones: BTreeSet<JsName>,
    retried_rows: Vec<LoweredRow>,
    readonly_callees: Option<Arc<BTreeSet<JsName>>>,
    max_spills: u32,
    any_sentinel_err: bool,
}

struct ThinLtoPrepareView<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    miss_groups: &'a IndexVec<GroupIdx, crate::link::thin_lto::stage2::ThinLtoMissGroup>,
    item_to_group: &'a BTreeMap<JsName, GroupIdx>,
    str_region: &'a InstalledStrRegion,
    cache_enabled: bool,
    miss_set: &'a BTreeSet<JsName>,
}

impl ThinLtoPrepareView<'_> {
    fn prepare_one_row(
        &self,
        row: LoweredRow,
        apply_ctx: &ApplyCtx<'_>,
        recursive_fns: Option<&HashSet<String>>,
        needs_telemetry: bool,
    ) -> ThinLtoPreparedCommit {
        use crate::link::partition::cache::{CachedItem, CachedZombie, ItemLexFacts};

        let LoweredRow {
            name,
            result: lowering_res,
            stats,
            alloc,
        } = row;
        let js_alloc_json = if needs_telemetry {
            lowering_res.as_ref().ok().map(|lowered_body| {
                crate::analysis::js_alloc::JsAllocSites::of_with_origins(
                    lowered_body.decl.as_stmt(),
                    &lowered_body.js_alloc_origins,
                )
                .to_json()
            })
        } else {
            None
        };
        let is_recursive = recursive_fns.is_some_and(|set| set.contains(name.as_str()));
        let item_abi_plan = self
            .item_to_group
            .get(&name)
            .and_then(|&g| self.miss_groups[g].abi.plan());
        let item_fat = self.str_region.is_fat(&name, item_abi_plan);
        let (action, extra) = match self.table.get(&name) {
            None => (
                CommitAction::Missing,
                ThinLtoPreparedExtra {
                    cached_item: None,
                    lex_facts: None,
                },
            ),
            Some(item) => match lowering_res {
                Err(decline) => (
                    CommitAction::Declined(decline),
                    ThinLtoPreparedExtra {
                        cached_item: None,
                        lex_facts: None,
                    },
                ),
                Ok(lowered_body) => match prepare_apply(
                    item,
                    lowered_body,
                    apply_ctx,
                    ApplyFlags {
                        fat_str: item_fat,
                        is_recursive,
                    },
                ) {
                    Ok(ready) => {
                        let lex_facts =
                            ItemLexFacts::compute(name.as_str(), &ready.js, &ready.refs);
                        let cached_item = if self.cache_enabled && self.miss_set.contains(&name) {
                            Some(Box::new(CachedItem {
                                name: name.clone(),
                                js: ready.js.clone(),
                                refs: ready.refs.iter().cloned().collect(),
                                map: ready.map.clone(),
                                dts: ready.dts.clone(),
                                zombies: ready.zombies.iter().map(CachedZombie::from).collect(),
                                bigints: Vec::new(),
                                refs_changed: ready.applied.refs_changed,
                                needs_box_sym_non_enum: body_ref_needs_box_sym_non_enum(
                                    item.jir.body_ref(),
                                    item.jir.interns(),
                                ),
                                lex_facts: lex_facts.clone(),
                            }))
                        } else {
                            None
                        };
                        (
                            CommitAction::Applied(Box::new(ready)),
                            ThinLtoPreparedExtra {
                                cached_item,
                                lex_facts: Some(lex_facts),
                            },
                        )
                    }
                    Err((message, decline)) => (
                        CommitAction::Refused { message, decline },
                        ThinLtoPreparedExtra {
                            cached_item: None,
                            lex_facts: None,
                        },
                    ),
                },
            },
        };
        ThinLtoPreparedCommit {
            commit: PreparedCommit {
                name,
                stats,
                alloc,
                js_alloc_json,
                action,
            },
            extra,
        }
    }
}

struct ThinLtoCommitSink<'a> {
    miss_set: &'a BTreeSet<JsName>,
    all_surviving_clones: &'a BTreeSet<JsName>,
    bigints_by_item: BTreeMap<JsName, Vec<String>>,
    cached_items: BTreeMap<JsName, crate::link::partition::cache::CachedItem>,
    lex_facts: BTreeMap<JsName, crate::link::partition::cache::ItemLexFacts>,
    outcomes: BTreeMap<JsName, crate::link::thin_lto::stage2::ThinLtoItemOutcome>,
    declined_items: BTreeSet<JsName>,
    item_witnesses: BTreeMap<JsName, (u32, u32)>,
}

impl CommitSink for ThinLtoCommitSink<'_> {
    type Extra = ThinLtoPreparedExtra;

    fn on_applied(
        &mut self,
        meta: CommitItemMeta<Self::Extra>,
        ready: Box<PreparedApply>,
        item: &mut LinkItem,
    ) {
        let applied = ready.install(item);
        if let Some(facts) = meta.extra.lex_facts {
            self.lex_facts.insert(meta.name.clone(), facts);
        }
        if let Some(mut cached) = meta.extra.cached_item {
            cached.bigints = self.bigints_by_item.remove(&meta.name).unwrap_or_default();
            self.cached_items.insert(meta.name.clone(), *cached);
        }
        let rec = meta.stats.witnesses_recorded;
        let fail = meta.stats.witnesses_failed;
        if rec > 0 || fail > 0 {
            self.item_witnesses.insert(meta.name.clone(), (rec, fail));
        }
        self.outcomes.insert(
            meta.name,
            crate::link::thin_lto::stage2::ThinLtoItemOutcome::Applied {
                class: meta.class,
                bytes_jir: applied.bytes,
                bytes_min: applied.bytes_min,
                refs_changed: applied.refs_changed,
                stats: meta.stats,
                alloc_json: meta.alloc,
                js_alloc_json: meta.js_alloc_json,
            },
        );
    }

    fn on_declined(
        &mut self,
        meta: CommitItemMeta<Self::Extra>,
        decline: Decline,
        source: DeclineSource,
    ) {
        let is_miss_offered = self.miss_set.contains(&meta.name);
        let is_abi_clone = self.all_surviving_clones.contains(&meta.name);
        let mut rec = meta.stats.witnesses_recorded;
        let mut fail = meta.stats.witnesses_failed;
        if matches!(decline, Decline::Proof(_)) {
            if source == DeclineSource::ApplyRefused {
                rec = rec.saturating_add(1);
            }
            fail = fail.max(1);
        }
        if rec > 0 || fail > 0 {
            self.item_witnesses.insert(meta.name.clone(), (rec, fail));
        }
        if is_miss_offered || is_abi_clone {
            self.declined_items.insert(meta.name.clone());
        }
        self.outcomes.insert(
            meta.name,
            crate::link::thin_lto::stage2::ThinLtoItemOutcome::Declined {
                class: meta.class,
                decline,
                refs_equal: source.refs_equal(),
            },
        );
    }
}

#[derive(Clone, Copy, Debug)]
struct AbiScratchBudget {
    max_spills: u32,
    any_sentinel_err: bool,
}

struct ThinLtoBatchCx<'a> {
    dcx: &'a Sink,
    table: &'a mut BTreeMap<JsName, LinkItem>,
    defined: &'a mut BTreeSet<JsName>,
    live: &'a mut BTreeSet<JsName>,
    miss_offered: &'a [JsName],
    miss_set: BTreeSet<JsName>,
    miss_groups: IndexVec<GroupIdx, crate::link::thin_lto::stage2::ThinLtoMissGroup>,
    group_heaps: IndexVec<GroupIdx, Option<HeapPlan>>,
    item_to_group: BTreeMap<JsName, GroupIdx>,
    all_work_names: Vec<JsName>,
    env: crate::link::thin_lto::stage2::ThinLtoLowerEnv<'a>,
    repr: &'a ReprOutcome,
    soa: &'a SoaPlan,
    str_region: &'a InstalledStrRegion,
    fat_str_opt_base: &'a FatStrOptCtx,
    active_global_windowed: &'a BTreeMap<JsName, u64>,
    pre_abi_windowed_chunk_slice_params: &'a BTreeMap<JsName, u64>,
    windowed_fallback_funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    plain_box_only: bool,
    spill_prefix: &'a str,
    sentinel_err: &'a JsName,
    hit_hoist_synth_names: &'a BTreeSet<JsName>,
    has_int_to_ptr: bool,
    bigint_names: Option<&'a crate::lower::bigint::BigIntNames>,
    all_bigints: &'a mut BTreeSet<String>,
    miss_mode: crate::link::thin_lto::stage2::MissMode,
    cache_enabled: bool,
    ram_caches: Option<&'a crate::daemon::LinkCaches>,
    opts_digest: mires_object::jir::hash::Hash128,
    empty_abi: AbiPlan,
    initial_abi_budget: AbiScratchBudget,
}

impl<'a> ThinLtoBatchCx<'a> {
    fn is_post_o_audited(&self, name: &JsName) -> bool {
        let group_idx = self.item_to_group.get(name).copied();
        let pre_abi_name = group_idx
            .and_then(|g| self.miss_groups[g].abi.plan())
            .and_then(|plan| plan.clones().get(name))
            .unwrap_or(name);
        let heap = group_idx
            .and_then(|g| self.group_heaps[g].as_ref())
            .unwrap_or(self.env.heap);
        let skip_soa = heap.skips_hook(self.table.get(name));
        self.env.flat_fields.is_item_audited(pre_abi_name)
            && self.env.flat_i64_array.is_item_audited(pre_abi_name)
            && (skip_soa || self.soa.is_item_audited(name))
    }

    fn new(
        input: crate::link::thin_lto::stage2::ThinLtoLowerBatchInput<'a>,
        ram_caches: Option<&'a crate::daemon::LinkCaches>,
    ) -> (
        Self,
        BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    ) {
        let crate::link::thin_lto::stage2::ThinLtoLowerBatchInput {
            dcx,
            table,
            defined,
            live,
            miss_offered,
            miss_groups,
            funcs,
            env,
            repr,
            soa,
            str_region,
            fat_str_opt: fat_str_opt_base,
            windowed_chunk_slice_params,
            pre_abi_windowed_chunk_slice_params,
            windowed_fallback_funcs,
            plain_box_only,
            spill_prefix,
            sentinel_err,
            hit_hoist_synth_names,
            has_int_to_ptr,
            bigint_names,
            all_bigints,
            miss_mode,
            cache_enabled,
        } = input;

        let miss_set: BTreeSet<JsName> = miss_offered.iter().cloned().collect();
        let group_heaps: IndexVec<GroupIdx, Option<HeapPlan>> = miss_groups
            .iter()
            .map(|g| {
                (!g.id_free_array_params.is_empty()).then(|| {
                    let mut heap = env.heap.clone();
                    let mut merged = env.heap.identity_free_array_params().clone();
                    for (name, &mask) in &g.id_free_array_params {
                        merged
                            .entry(name.clone())
                            .and_modify(|existing| *existing |= mask)
                            .or_insert(mask);
                    }
                    heap.set_identity_free_array_params(merged);
                    heap
                })
            })
            .collect();

        let mut item_to_group: BTreeMap<JsName, GroupIdx> = BTreeMap::new();
        let mut all_work_names: Vec<JsName> = miss_offered.to_vec();
        for (g_idx, group) in miss_groups.iter_enumerated() {
            for name in &group.offered_items {
                item_to_group.insert(name.clone(), g_idx);
            }
            for clone in group.abi.clones() {
                item_to_group.insert(clone.clone(), g_idx);
                all_work_names.push(clone.clone());
            }
        }

        // Register helper, ABI clone, spill, and sentinel names before Phase C and Stage 7 validation.
        for helper in crate::lower::js::i64_pair::HELPER_NAMES {
            if !table.contains_key(*helper) {
                let name = JsName::new((*helper).to_owned());
                defined.insert(name.clone());
                live.insert(name);
            }
        }
        for helper in
            crate::lower::js::value::all_large_enum_clone_helper_names(table, &all_work_names)
        {
            if !table.contains_key(&helper) {
                defined.insert(helper.clone());
                live.insert(helper);
            }
        }
        for sentinel in env.enum_repr.synthesized_item_names() {
            defined.insert(sentinel.clone());
            live.insert(sentinel.clone());
        }
        let initial_max_spills: u32 = miss_groups
            .iter()
            .filter_map(|g| g.abi.plan())
            .map(AbiPlan::registers)
            .max()
            .unwrap_or(0);
        let initial_any_sentinel_err: bool = miss_groups
            .iter()
            .filter_map(|g| g.abi.plan())
            .any(AbiPlan::uses_sentinel_err);
        for reg in 1..=initial_max_spills {
            let name = JsName::new(format!("{spill_prefix}{reg}"));
            defined.insert(name.clone());
            live.insert(name);
        }
        if initial_any_sentinel_err {
            defined.insert(sentinel_err.clone());
            live.insert(sentinel_err.clone());
        }

        let opts_digest = if ram_caches.is_some() {
            crate::link::thin_lto::stage1::thin_lto_opts_hash_for_policy(
                env.opts,
                env.devirt_policy,
            )
        } else {
            mires_object::jir::hash::Hash128::from_bytes([0; 16])
        };
        let cx = Self {
            dcx,
            table,
            defined,
            live,
            miss_offered,
            miss_set,
            miss_groups,
            group_heaps,
            item_to_group,
            all_work_names,
            env,
            repr,
            soa,
            str_region,
            fat_str_opt_base,
            active_global_windowed: windowed_chunk_slice_params,
            pre_abi_windowed_chunk_slice_params,
            windowed_fallback_funcs,
            plain_box_only,
            spill_prefix,
            sentinel_err,
            hit_hoist_synth_names,
            has_int_to_ptr,
            bigint_names,
            all_bigints,
            miss_mode,
            cache_enabled,
            opts_digest,
            ram_caches,
            empty_abi: AbiPlan::default(),
            initial_abi_budget: AbiScratchBudget {
                max_spills: initial_max_spills,
                any_sentinel_err: initial_any_sentinel_err,
            },
        };
        (cx, funcs)
    }

    fn base_ctx(&self) -> Ctx<'a> {
        Ctx {
            opts: self.env.opts,
            devirt_policy: self.env.devirt_policy,
            items: self.env.items,
            drop_glue: self.env.drop_glue,
            vec_oob_asserts: self.env.vec_oob_asserts,
            vtables: self.env.vtables,
            byte_views: self.env.byte_views,
            heap: self.env.heap,
            fat_str: self.env.fat_str,
            track_panic_unwind: self.env.track_panic_unwind,
        }
    }

    fn current_spill_usage(&self) -> (u32, bool) {
        let max_spills = self
            .miss_groups
            .iter()
            .filter_map(|g| g.abi.plan())
            .map(AbiPlan::registers)
            .max()
            .unwrap_or(0);
        let any_sentinel_err = self
            .miss_groups
            .iter()
            .filter_map(|g| g.abi.plan())
            .any(AbiPlan::uses_sentinel_err);
        (max_spills, any_sentinel_err)
    }

    fn prune_unused_spills(
        &mut self,
        prev_max_spills: u32,
        prev_any_sentinel_err: bool,
        new_max_spills: u32,
        new_any_sentinel_err: bool,
    ) {
        for reg in (new_max_spills + 1)..=prev_max_spills {
            let name = JsName::new(format!("{}{reg}", self.spill_prefix));
            if !self.table.contains_key(&name) {
                self.defined.remove(&name);
                self.live.remove(&name);
            }
        }
        if prev_any_sentinel_err
            && !new_any_sentinel_err
            && !self.table.contains_key(self.sentinel_err)
        {
            self.defined.remove(self.sentinel_err);
            self.live.remove(self.sentinel_err);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Phase C ThinLTO orchestrator threading precomputed digests and PhaseCAnalysesMemCache"
    )]
    fn lower_initial(
        &self,
        mut funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    ) -> AfterLower {
        crate::profile::time("thin_lto.phase_c.lower", || {
            let opts = self.env.opts;
            let whole_program_b1 = self.miss_mode.is_whole_program();
            let mut abi_stripped_loc_ids: BTreeSet<crate::jir::semantic::ItemId> = BTreeSet::new();
            for group in &self.miss_groups {
                if let Some(plan) = group.abi.plan() {
                    abi_stripped_loc_ids.extend(plan.stripped_caller_loc_items().iter().copied());
                }
            }
            let pinned_loc_items: BTreeSet<crate::jir::semantic::ItemId> = if abi_stripped_loc_ids
                .is_empty()
            {
                BTreeSet::new()
            } else {
                // Pin every speculatively stripped callee and every speculative `pre_abi_touched`
                // `#[track_caller]` function during `post_dce` so `post_dce` never strips `$loc`
                // from a caller whose forwarding edge only disappeared under a speculative ABI
                // plan that may later roll back.
                let mut pinned = abi_stripped_loc_ids.clone();
                for group in &self.miss_groups {
                    if let crate::link::thin_lto::stage2::GroupAbi::Speculative(spec) = &group.abi {
                        for vf in spec.pre_abi_touched.values().flatten() {
                            if self
                                .env
                                .items
                                .get(&vf.item)
                                .is_some_and(|e| e.caller_location)
                            {
                                pinned.insert(vf.item);
                            }
                        }
                    }
                }
                pinned
            };
            let abi_stripped_loc_items: Option<ItemIndex> = if abi_stripped_loc_ids.is_empty() {
                None
            } else {
                let mut updated = self.env.items.clone();
                for &id in &abi_stripped_loc_ids {
                    if let Some(entry) = updated.get_mut(&id) {
                        if entry.caller_location {
                            entry.caller_location = false;
                            entry.caller_location_def = None;
                            if let Some(p) = &mut entry.params {
                                *p = p.saturating_sub(1);
                            }
                        }
                    }
                }
                Some(updated)
            };
            let base_ctx = self.base_ctx();
            let ctx = match &abi_stripped_loc_items {
                Some(items) => Ctx { items, ..base_ctx },
                None => base_ctx,
            };

            let run_opt_analyses = whole_program_b1 && opts.is_optimized();
            let run_vtable_pics = whole_program_b1
                && self.env.devirt_policy.allows_whole_program()
                && matches!(
                    opts.profile(),
                    Some(mires_object::opts::Profile::ReleaseSpeed)
                );
            let table: &BTreeMap<JsName, LinkItem> = &*self.table;
            let live: &BTreeSet<JsName> = &*self.live;
            let all_work_names = &self.all_work_names;
            let track_panic_unwind = self.env.track_panic_unwind;
            let phase_c_cache = self.ram_caches.map(|c| &c.phase_c_analyses);
            let type_cache = phase_c_cache.map(|cache| {
                crate::profile::time("thin_lto.phase_c.type_cache", || {
                    TypeTableHashCache::from_table_cached(table, all_work_names, cache)
                })
            });
            let mut pre_opt_scans: Option<LookupMap<&str, Arc<CachedPreOptScan>>> =
                type_cache.as_ref().map(|tc| {
                    crate::profile::time("thin_lto.phase_c.pre_opt_scans", || {
                        let entries: Vec<(
                            &str,
                            &VerifiedFunc<AbiRewritten>,
                            &crate::jir::Interns,
                        )> = funcs
                            .iter()
                            .filter_map(|(name, res)| {
                                let vf = res.as_ref().ok()?;
                                let (tname, item) = table.get_key_value(name)?;
                                let interns = item.jir.interns()?;
                                Some((tname.as_str(), vf, interns))
                            })
                            .collect();
                        if let Some(cache) = phase_c_cache {
                            let keys: Vec<mires_object::jir::hash::Hash128> =
                                if entries.len() > 32 && crate::par::num_threads() > 1 {
                                    let num_chunks =
                                        (crate::par::num_threads() * 4).clamp(1, entries.len());
                                    let chunk_size = entries.len().div_ceil(num_chunks).max(1);
                                    let chunks: Vec<
                                        &[(&str, &VerifiedFunc<AbiRewritten>, &crate::jir::Interns)],
                                    > = entries.chunks(chunk_size).collect();
                                    crate::par::map(&chunks, |chunk| {
                                        let mut scratch = TypeWalkScratch::new();
                                        let mut out = Vec::with_capacity(chunk.len());
                                        for &(_, vf, interns) in *chunk {
                                            out.push(
                                                fn_cache::compute_pre_opt_scan_cache_key_with_scratch(
                                                    vf,
                                                    interns,
                                                    tc,
                                                    &mut scratch,
                                                ),
                                            );
                                        }
                                        out
                                    })
                                    .into_iter()
                                    .flatten()
                                    .collect()
                                } else {
                                    let mut scratch = TypeWalkScratch::new();
                                    entries
                                        .iter()
                                        .map(|&(_, vf, interns)| {
                                            fn_cache::compute_pre_opt_scan_cache_key_with_scratch(
                                                vf,
                                                interns,
                                                tc,
                                                &mut scratch,
                                            )
                                        })
                                        .collect()
                                };
                            let cached_hits = cache.get_pre_opt_scans_batch(&keys);
                            let mut map: LookupMap<&str, Arc<CachedPreOptScan>> =
                                LookupMap::with_capacity(entries.len());
                            let mut misses: Vec<usize> = Vec::new();
                            for (i, hit) in cached_hits.into_iter().enumerate() {
                                if let Some(scan) = hit {
                                    map.insert(entries[i].0, scan);
                                } else {
                                    misses.push(i);
                                }
                            }
                            if !misses.is_empty() {
                                let computed: Vec<(usize, Arc<CachedPreOptScan>)> =
                                    if misses.len() > 16 && crate::par::num_threads() > 1 {
                                        let num_chunks =
                                            (crate::par::num_threads() * 4).clamp(1, misses.len());
                                        let chunk_size = misses.len().div_ceil(num_chunks).max(1);
                                        let chunks: Vec<&[usize]> =
                                            misses.chunks(chunk_size).collect();
                                        crate::par::map(&chunks, |chunk| {
                                            let mut scratch = TypeWalkScratch::new();
                                            let mut out = Vec::with_capacity(chunk.len());
                                            for &i in *chunk {
                                                let (_, vf, interns) = entries[i];
                                                out.push((
                                                    i,
                                                    Arc::new(
                                                        fn_cache::precompute_pre_opt_scan_owned_with_scratch(
                                                            vf,
                                                            interns,
                                                            tc,
                                                            &mut scratch,
                                                        ),
                                                    ),
                                                ));
                                            }
                                            out
                                        })
                                        .into_iter()
                                        .flatten()
                                        .collect()
                                    } else {
                                        let mut scratch = TypeWalkScratch::new();
                                        misses
                                            .iter()
                                            .map(|&i| {
                                                let (_, vf, interns) = entries[i];
                                                (
                                                    i,
                                                    Arc::new(
                                                        fn_cache::precompute_pre_opt_scan_owned_with_scratch(
                                                            vf,
                                                            interns,
                                                            tc,
                                                            &mut scratch,
                                                        ),
                                                    ),
                                                )
                                            })
                                            .collect()
                                    };
                                let mut to_insert = Vec::with_capacity(computed.len());
                                for (i, scan) in computed {
                                    to_insert.push((keys[i], Arc::clone(&scan)));
                                    map.insert(entries[i].0, scan);
                                }
                                cache.insert_pre_opt_scans_batch(to_insert);
                            }
                            map
                        } else {
                            let computed: Vec<(&str, Arc<CachedPreOptScan>)> =
                                if entries.len() > 32 && crate::par::num_threads() > 1 {
                                    let num_chunks =
                                        (crate::par::num_threads() * 4).clamp(1, entries.len());
                                    let chunk_size = entries.len().div_ceil(num_chunks).max(1);
                                    let chunks: Vec<
                                        &[(&str, &VerifiedFunc<AbiRewritten>, &crate::jir::Interns)],
                                    > = entries.chunks(chunk_size).collect();
                                    crate::par::map(&chunks, |chunk| {
                                        let mut scratch = TypeWalkScratch::new();
                                        let mut out = Vec::with_capacity(chunk.len());
                                        for &(name, vf, interns) in *chunk {
                                            out.push((
                                                name,
                                                Arc::new(
                                                    fn_cache::precompute_pre_opt_scan_owned_with_scratch(
                                                        vf,
                                                        interns,
                                                        tc,
                                                        &mut scratch,
                                                    ),
                                                ),
                                            ));
                                        }
                                        out
                                    })
                                    .into_iter()
                                    .flatten()
                                    .collect()
                                } else {
                                    let mut scratch = TypeWalkScratch::new();
                                    entries
                                        .iter()
                                        .map(|&(name, vf, interns)| {
                                            (
                                                name,
                                                Arc::new(
                                                    fn_cache::precompute_pre_opt_scan_owned_with_scratch(
                                                        vf,
                                                        interns,
                                                        tc,
                                                        &mut scratch,
                                                    ),
                                                ),
                                            )
                                        })
                                        .collect()
                                };
                            computed.into_iter().collect()
                        }
                    })
                });
            let need_pw_digest = self.ram_caches.is_some();
            let (bounds_facts, effects, vtable_pics, base_pw_digest, defined_fast, live_fast) =
                if run_opt_analyses && crate::par::num_threads() > 1 {
                    let funcs_ref = &funcs;
                    let pre_scans_ref = pre_opt_scans.as_ref();
                    let base_pw = need_pw_digest.then(|| self.env.heap.ptr_world()).flatten();
                    let defined_ref: &BTreeSet<JsName> = &*self.defined;
                    let live_ref: &BTreeSet<JsName> = &*self.live;
                    std::thread::scope(|scope| {
                        let effects_h = scope.spawn(|| {
                            crate::profile::time("thin_lto.phase_c.effects", || {
                                compute_thin_lto_b1_effects(
                                    table,
                                    funcs_ref,
                                    track_panic_unwind,
                                    pre_scans_ref,
                                    phase_c_cache,
                                )
                            })
                        });
                        let vp_h = scope
                            .spawn(|| run_vtable_pics.then(|| build_vtable_pic_index(table, live)));
                        let pw_h = scope.spawn(|| {
                            let pw_d = base_pw.map(fn_cache::compute_ptr_world_plan_digest);
                            let (df, lf) = if need_pw_digest {
                                let mut df = LookupSet::with_capacity(defined_ref.len());
                                for n in defined_ref.iter() {
                                    df.insert(n.as_str());
                                }
                                let mut lf = LookupSet::with_capacity(live_ref.len());
                                for n in live_ref.iter() {
                                    lf.insert(n.as_str());
                                }
                                (df, lf)
                            } else {
                                (LookupSet::new(), LookupSet::new())
                            };
                            (pw_d, df, lf)
                        });
                        let bf = crate::profile::time("thin_lto.phase_c.bounds", || {
                            if let (Some(scans), Some(cache)) = (pre_scans_ref, phase_c_cache) {
                                crate::analysis::arena::analyze_cached(
                                    table,
                                    funcs_ref,
                                    &self.repr.bodies,
                                    live,
                                    opts,
                                    self.env.heap,
                                    |name| {
                                        scans
                                            .get(name.as_str())
                                            .map(|p| p.canonical_with_types_digest)
                                    },
                                    cache,
                                )
                            } else {
                                crate::analysis::arena::analyze(
                                    table,
                                    funcs_ref,
                                    &self.repr.bodies,
                                    live,
                                    opts,
                                    self.env.heap,
                                )
                            }
                        });
                        let eff = effects_h
                            .join()
                            .expect("thin_lto.phase_c.effects worker panicked");
                        let vp = vp_h
                            .join()
                            .expect("thin_lto.phase_c vtable_pics worker panicked");
                        let (pw_d, df, lf) = pw_h
                            .join()
                            .expect("thin_lto.phase_c pw_digest worker panicked");
                        (Some(bf), Some(eff), vp, pw_d, df, lf)
                    })
                } else {
                    let bf = run_opt_analyses.then(|| {
                        crate::profile::time("thin_lto.phase_c.bounds", || {
                            if let (Some(scans), Some(cache)) =
                                (pre_opt_scans.as_ref(), phase_c_cache)
                            {
                                crate::analysis::arena::analyze_cached(
                                    table,
                                    &funcs,
                                    &self.repr.bodies,
                                    live,
                                    opts,
                                    self.env.heap,
                                    |name| {
                                        scans
                                            .get(name.as_str())
                                            .map(|p| p.canonical_with_types_digest)
                                    },
                                    cache,
                                )
                            } else {
                                crate::analysis::arena::analyze(
                                    table,
                                    &funcs,
                                    &self.repr.bodies,
                                    live,
                                    opts,
                                    self.env.heap,
                                )
                            }
                        })
                    });
                    let eff = run_opt_analyses.then(|| {
                        crate::profile::time("thin_lto.phase_c.effects", || {
                            compute_thin_lto_b1_effects(
                                table,
                                &funcs,
                                track_panic_unwind,
                                pre_opt_scans.as_ref(),
                                phase_c_cache,
                            )
                        })
                    });
                    let vp = run_vtable_pics.then(|| build_vtable_pic_index(table, live));
                    let pw_d = need_pw_digest
                        .then(|| self.env.heap.ptr_world())
                        .flatten()
                        .map(fn_cache::compute_ptr_world_plan_digest);
                    let (df, lf) = if need_pw_digest {
                        let mut df = LookupSet::with_capacity(self.defined.len());
                        for n in self.defined.iter() {
                            df.insert(n.as_str());
                        }
                        let mut lf = LookupSet::with_capacity(self.live.len());
                        for n in self.live.iter() {
                            lf.insert(n.as_str());
                        }
                        (df, lf)
                    } else {
                        (LookupSet::new(), LookupSet::new())
                    };
                    (bf, eff, vp, pw_d, df, lf)
                };
            let readonly_callees = build_thin_lto_readonly_callees(
                self.table,
                &funcs,
                self.live,
                effects.as_ref(),
                self.repr,
                Some(self.soa),
                &self.miss_groups,
                &self.item_to_group,
                &self.group_heaps,
                self.env.heap,
                self.str_region,
                opts,
                self.env.track_panic_unwind,
            );
            let lcx = LowerAllCx {
                table: self.table,
                names: &self.all_work_names,
                ctx: &ctx,
                plan: &self.empty_abi,
                repr: self.repr,
                repr_body_overrides: None,
                soa: self.soa,
                pod_flat: self.env.pod_flat,
                flat_i64_array: self.env.flat_i64_array,
                flat_fields: self.env.flat_fields,
                str_region: self.str_region,
                effects: effects.as_ref(),
                windowed_chunk_slice_params: self.active_global_windowed,
                has_int_to_ptr: self.has_int_to_ptr,
                defined: self.defined,
                live: self.live,
                fault: None,
                bigints: self.bigint_names,
                vtable_pics: vtable_pics.as_ref(),
            };
            let opt_cx = OptFuncCx {
                opts,
                bounds_facts: bounds_facts.as_ref(),
                effects: effects.as_ref(),
            };
            let bounds_fast = self.ram_caches.and_then(|_| {
                bounds_facts
                    .as_ref()
                    .map(fn_cache::build_bounds_fast_lookup)
            });
            let effects_fast = self
                .ram_caches
                .and_then(|_| effects.as_ref().map(fn_cache::build_effects_fast_lookup));
            let opt_cache_cx = self
                .ram_caches
                .zip(type_cache.as_ref())
                .map(|(c, tc)| OptCacheCx {
                    opt_fns: &c.opt_fns,
                    phase_c_analyses: &c.phase_c_analyses,
                    opts_digest: self.opts_digest,
                    type_cache: tc,
                    pre_opt_scans: pre_opt_scans.as_ref(),
                    bounds_fast: bounds_fast.as_ref(),
                    effects_fast: effects_fast.as_ref(),
                });
            let mut prepared_meta: LookupMap<JsName, (OptStats, Option<String>)> =
                LookupMap::with_capacity(funcs.len());
            let mut post_opt_meta: LookupMap<JsName, Arc<CachedOptPostMeta>> =
                LookupMap::with_capacity(funcs.len());
            let run_ascii_b1 = whole_program_b1
                && PassConfig::from_opts(opts).ascii_analysis()
                && self.str_region.has_non_fat_items();
            let has_opt_cache = opt_cache_cx.is_some();
            if run_ascii_b1 {
                crate::profile::time("thin_lto.phase_c.ascii", || {
                    prepare_opt_funcs_thin_lto(
                        &lcx,
                        &self.miss_groups,
                        &self.item_to_group,
                        &mut funcs,
                        &opt_cx,
                        &mut prepared_meta,
                        &mut post_opt_meta,
                        opt_cache_cx.as_ref(),
                    );
                });
            }
            let post_dce_out = (whole_program_b1 && opts.is_optimized()).then(|| {
                crate::profile::time("thin_lto.phase_c.post_dce", || {
                    let can_use_native_string = |name: &JsName| {
                        let g = self.item_to_group.get(name).copied();
                        let h = g
                            .and_then(|gi| self.group_heaps[gi].as_ref())
                            .unwrap_or(ctx.heap);
                        h.native_string_enabled()
                            && !self
                                .str_region
                                .is_fat(name, g.and_then(|gi| self.miss_groups[gi].abi.plan()))
                    };
                    let post_input = PostDceInput {
                        table: self.table,
                        live: self.live,
                        items: self.env.items,
                        repr: self.repr,
                        str_region: self.str_region,
                        opts,
                        can_use_native_string: &can_use_native_string,
                        pinned_loc_items: (!pinned_loc_items.is_empty())
                            .then_some(&pinned_loc_items),
                    };
                    if let Some(cache) = phase_c_cache {
                        let pre_scans_ref = pre_opt_scans.as_ref();
                        let post_meta_ref = &post_opt_meta;
                        let prepared_meta_ref = &prepared_meta;
                        optimize_whole_program_post_dce_cached(
                            &mut funcs,
                            post_input,
                            |name| {
                                post_meta_ref
                                    .get(name)
                                    .map(|m| m.post_opt_with_types_digest)
                                    .or_else(|| {
                                        (!prepared_meta_ref.contains_key(name))
                                            .then(|| {
                                                pre_scans_ref
                                                    .and_then(|s| s.get(name.as_str()))
                                                    .map(|p| p.canonical_with_types_digest)
                                            })
                                            .flatten()
                                    })
                            },
                            |name| {
                                post_meta_ref
                                    .get(name)
                                    .map(|m| m.post_opt_raw_ids_func_hash)
                                    .or_else(|| {
                                        (!prepared_meta_ref.contains_key(name))
                                            .then(|| {
                                                pre_scans_ref
                                                    .and_then(|s| s.get(name.as_str()))
                                                    .map(|p| p.raw_ids_func_hash)
                                            })
                                            .flatten()
                                    })
                            },
                            cache,
                        )
                    } else {
                        optimize_whole_program_post_dce(&mut funcs, post_input)
                    }
                })
            });
            if let Some(out) = &post_dce_out {
                if !out.mutated_funcs.is_empty() {
                    // Fail closed for any unprepared function (e.g. fat-region function not run
                    // through `prepare_bstr_ascii_thin_lto`) mutated in place by `post_dce`:
                    // drop its stale pre-`post_dce` entry from `pre_opt_scans` so `batch_probe`
                    // Step 0 recomputes a fresh post-DCE `OptFuncKey` and skip wasted `post_meta`
                    // work on pre-opt IR.
                    if let Some(scans) = pre_opt_scans.as_mut() {
                        for name in &out.mutated_funcs {
                            if !prepared_meta.contains_key(name) {
                                scans.remove(name.as_str());
                            }
                        }
                    }
                    if let (Some(cache), Some(tc)) = (phase_c_cache, type_cache.as_ref()) {
                        crate::profile::time("thin_lto.phase_c.post_dce.post_meta", || {
                            struct PostDceMetaEntry<'e> {
                                name: &'e JsName,
                                vf: &'e VerifiedFunc<AbiRewritten>,
                                interns: &'e crate::jir::Interns,
                                body_ref: Option<crate::item::BodyRef<'e>>,
                                prev_meta: Option<Arc<CachedOptPostMeta>>,
                            }
                            let mut entries: Vec<PostDceMetaEntry<'_>> =
                                Vec::with_capacity(out.mutated_funcs.len());
                            for name in &out.mutated_funcs {
                                let prev_meta = post_opt_meta.remove(name);
                                if !prepared_meta.contains_key(name) {
                                    continue;
                                }
                                if let (Some(Ok(vf)), Some(item)) =
                                    (funcs.get(name), table.get(name))
                                {
                                    if let Some(interns) = item.jir.interns() {
                                        entries.push(PostDceMetaEntry {
                                            name,
                                            vf,
                                            interns,
                                            body_ref: item.jir.body_ref(),
                                            prev_meta,
                                        });
                                    }
                                }
                            }
                            if !entries.is_empty() {
                                // Fast path: probe single-hasher raw+`instance_id` key first.
                                let fast_keys: Vec<Hash128> =
                                    if entries.len() > 8 && crate::par::num_threads() > 1 {
                                        crate::par::map(&entries, |entry| {
                                            fn_cache::compute_post_dce_post_meta_fast_key(
                                                entry.name,
                                                entry.vf,
                                                entry.interns,
                                                tc,
                                                entry.body_ref,
                                            )
                                        })
                                    } else {
                                        entries
                                            .iter()
                                            .map(|entry| {
                                                fn_cache::compute_post_dce_post_meta_fast_key(
                                                    entry.name,
                                                    entry.vf,
                                                    entry.interns,
                                                    tc,
                                                    entry.body_ref,
                                                )
                                            })
                                            .collect()
                                    };
                                let fast_hits = cache.get_post_dce_post_meta_batch(&fast_keys);
                                let mut fast_misses: Vec<usize> = Vec::new();
                                for (i, hit) in fast_hits.into_iter().enumerate() {
                                    if let Some(meta) = hit {
                                        post_opt_meta.insert(entries[i].name.clone(), meta);
                                    } else {
                                        fast_misses.push(i);
                                    }
                                }
                                if !fast_misses.is_empty() {
                                    // Canonical fallback for recompiled CGUs whose `instance_id` shifted.
                                    let canon_keys: Vec<Option<Hash128>> = if fast_misses.len() > 8
                                        && crate::par::num_threads() > 1
                                    {
                                        let num_chunks = (crate::par::num_threads() * 4)
                                            .clamp(1, fast_misses.len());
                                        let chunk_size =
                                            fast_misses.len().div_ceil(num_chunks).max(1);
                                        let chunks: Vec<&[usize]> =
                                            fast_misses.chunks(chunk_size).collect();
                                        crate::par::map(&chunks, |chunk| {
                                            let mut scratch = TypeWalkScratch::new();
                                            let mut out = Vec::with_capacity(chunk.len());
                                            for &idx in *chunk {
                                                let entry = &entries[idx];
                                                let k = entry
                                                    .prev_meta
                                                    .as_deref()
                                                    .and_then(|m| m.owned_closure.as_ref())
                                                    .and_then(|prev_cl| {
                                                        fn_cache::compute_post_dce_post_meta_key_with_scratch(
                                                            entry.name,
                                                            entry.vf,
                                                            entry.interns,
                                                            tc,
                                                            prev_cl,
                                                            entry.body_ref,
                                                            &mut scratch,
                                                        )
                                                    });
                                                out.push(k);
                                            }
                                            out
                                        })
                                        .into_iter()
                                        .flatten()
                                        .collect()
                                    } else {
                                        let mut scratch = TypeWalkScratch::new();
                                        fast_misses
                                            .iter()
                                            .map(|&idx| {
                                                let entry = &entries[idx];
                                                entry
                                                    .prev_meta
                                                    .as_deref()
                                                    .and_then(|m| m.owned_closure.as_ref())
                                                    .and_then(|prev_cl| {
                                                        fn_cache::compute_post_dce_post_meta_key_with_scratch(
                                                            entry.name,
                                                            entry.vf,
                                                            entry.interns,
                                                            tc,
                                                            prev_cl,
                                                            entry.body_ref,
                                                            &mut scratch,
                                                        )
                                                    })
                                            })
                                            .collect()
                                    };
                                    let present_keys: Vec<Hash128> =
                                        canon_keys.iter().copied().flatten().collect();
                                    let mut canon_hits = cache
                                        .get_post_dce_post_meta_batch(&present_keys)
                                        .into_iter();
                                    let mut misses: Vec<(usize, Option<Hash128>)> = Vec::new();
                                    let mut to_cache: Vec<(Hash128, Arc<CachedOptPostMeta>)> =
                                        Vec::new();
                                    for (&idx, &key_opt) in fast_misses.iter().zip(&canon_keys) {
                                        let hit = key_opt.and_then(|_| canon_hits.next().flatten());
                                        if let Some(meta) = hit {
                                            to_cache.push((fast_keys[idx], Arc::clone(&meta)));
                                            post_opt_meta.insert(entries[idx].name.clone(), meta);
                                        } else {
                                            misses.push((idx, key_opt));
                                        }
                                    }
                                    if !misses.is_empty() {
                                        let computed: Vec<(
                                            usize,
                                            Option<Hash128>,
                                            Arc<CachedOptPostMeta>,
                                        )> = if misses.len() > 8 && crate::par::num_threads() > 1 {
                                            crate::par::map(&misses, |&(idx, key_opt)| {
                                                let entry = &entries[idx];
                                                let meta =
                                                    Arc::new(fn_cache::compute_opt_post_meta(
                                                        entry.vf,
                                                        entry.interns,
                                                        tc,
                                                        None,
                                                        entry.body_ref,
                                                    ));
                                                (idx, key_opt, meta)
                                            })
                                        } else {
                                            misses
                                                .iter()
                                                .map(|&(idx, key_opt)| {
                                                    let entry = &entries[idx];
                                                    let meta =
                                                        Arc::new(fn_cache::compute_opt_post_meta(
                                                            entry.vf,
                                                            entry.interns,
                                                            tc,
                                                            None,
                                                            entry.body_ref,
                                                        ));
                                                    (idx, key_opt, meta)
                                                })
                                                .collect()
                                        };
                                        for (idx, key_opt, meta) in computed {
                                            to_cache.push((fast_keys[idx], Arc::clone(&meta)));
                                            if let Some(k) = key_opt {
                                                to_cache.push((k, Arc::clone(&meta)));
                                            }
                                            post_opt_meta.insert(entries[idx].name.clone(), meta);
                                        }
                                    }
                                    if !to_cache.is_empty() {
                                        cache.insert_post_dce_post_meta_batch(to_cache);
                                    }
                                }
                            }
                        });
                    } else {
                        for name in &out.mutated_funcs {
                            post_opt_meta.remove(name);
                        }
                    }
                }
            }
            let merged_post_dce_items: Option<ItemIndex> = post_dce_out
                .as_ref()
                .and_then(|o| o.updated_items.as_ref())
                .filter(|_| !abi_stripped_loc_ids.is_empty())
                .map(|post_items| {
                    let mut updated = post_items.clone();
                    for &id in &abi_stripped_loc_ids {
                        if let Some(entry) = updated.get_mut(&id) {
                            if entry.caller_location {
                                entry.caller_location = false;
                                entry.caller_location_def = None;
                                if let Some(p) = &mut entry.params {
                                    *p = p.saturating_sub(1);
                                }
                            }
                        }
                    }
                    updated
                });
            let effective_ctx = merged_post_dce_items
                .as_ref()
                .or_else(|| post_dce_out.as_ref().and_then(|o| o.updated_items.as_ref()))
                .map(|items| Ctx { items, ..ctx });
            let repr_overrides = post_dce_out
                .as_ref()
                .and_then(|o| o.updated_repr_bodies.as_ref());
            let effective_lcx =
                (effective_ctx.is_some() || repr_overrides.is_some()).then(|| LowerAllCx {
                    ctx: effective_ctx.as_ref().unwrap_or(&ctx),
                    repr_body_overrides: repr_overrides,
                    ..lcx
                });
            let lcx_ref = effective_lcx.as_ref().unwrap_or(&lcx);

            let (ascii, ascii_facts_digest) = if run_ascii_b1 {
                let (facts, digest) = crate::profile::time("thin_lto.phase_c.ascii", || {
                    compute_bstr_ascii_thin_lto(
                        lcx_ref,
                        &self.miss_groups,
                        &self.item_to_group,
                        &funcs,
                        &post_opt_meta,
                        has_opt_cache.then_some(phase_c_cache).flatten(),
                    )
                });
                (Some(facts), Some(digest))
            } else {
                (None, None)
            };

            let erased_cast_facts = self.env.erased_cast_facts;
            let env_hash = self.ram_caches.map(|_| {
                crate::profile::time("thin_lto.phase_c.env_hash", || {
                    LinkPhaseEnvHash::build_full(
                        lcx_ref.ctx.items,
                        lcx_ref.repr,
                        lcx_ref.str_region,
                        lcx_ref.ctx.vtables,
                        lcx_ref.ctx.heap,
                        LinkPhaseEnvExtras {
                            precomputed_pw_digest: base_pw_digest,
                            drop_glue: Some(lcx_ref.ctx.drop_glue),
                            vec_oob_asserts: Some(lcx_ref.ctx.vec_oob_asserts),
                            type_cache: type_cache.as_ref(),
                            erased_cast_facts,
                            base_windowed: Some(lcx_ref.windowed_chunk_slice_params),
                            base_readonly: readonly_callees.as_deref(),
                            bounds_fast: bounds_fast.as_ref(),
                            pod_flat: Some(lcx_ref.pod_flat),
                            flat_i64_array: Some(lcx_ref.flat_i64_array),
                            flat_fields: Some(lcx_ref.flat_fields),
                            soa: Some(lcx_ref.soa),
                        },
                    )
                })
            });
            let fn_cache_cx = self
                .ram_caches
                .zip(type_cache.as_ref())
                .zip(env_hash.as_ref())
                .map(|((c, tc), eh)| FnLowerCacheCx {
                    opt_fns: &c.opt_fns,
                    fn_lowers: &c.fn_lowers,
                    phase_c_analyses: &c.phase_c_analyses,
                    opts_digest: self.opts_digest,
                    type_cache: tc,
                    env_hash: eh,
                    pre_opt_scans: pre_opt_scans.as_ref(),
                    bounds_fast: bounds_fast.as_ref(),
                    effects_fast: effects_fast.as_ref(),
                    post_opt_meta: &post_opt_meta,
                    defined_fast: &defined_fast,
                    live_fast: &live_fast,
                    ascii_facts_digest,
                });
            let (ordered, failed_groups, recursive_fns) = if whole_program_b1 {
                self.lower_initial_whole_program(
                    lcx_ref,
                    &opt_cx,
                    ascii.as_deref(),
                    readonly_callees.as_ref(),
                    erased_cast_facts,
                    fn_cache_cx.as_ref(),
                    funcs,
                    prepared_meta,
                )
            } else {
                let (ordered, failed_groups) = self.lower_initial_incremental(
                    lcx_ref,
                    &opt_cx,
                    ascii.as_deref(),
                    readonly_callees.as_ref(),
                    erased_cast_facts,
                    fn_cache_cx.as_ref(),
                    funcs,
                    prepared_meta,
                );
                (ordered, failed_groups, None)
            };
            let lowered: Vec<ThinLtoRow> = ordered
                .into_iter()
                .map(|slot| slot.expect("every ThinLTO miss item populated"))
                .collect();

            if failed_groups.is_empty() {
                AfterLower::Ready(LoweredBatch {
                    lowered,
                    max_spills: self.initial_abi_budget.max_spills,
                    any_sentinel_err: self.initial_abi_budget.any_sentinel_err,
                    readonly_callees,
                    post_dce_out,
                    recursive_fns,
                })
            } else {
                AfterLower::Retry(LoweringRetry {
                    lowered,
                    failed_groups,
                    readonly_callees,
                    post_dce_out,
                    recursive_fns,
                })
            }
        })
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "internal whole-program streaming Phase-C worker dispatcher"
    )]
    fn lower_initial_whole_program(
        &self,
        lcx_ref: &LowerAllCx<'_>,
        opt_cx: &OptFuncCx<'_>,
        ascii: Option<&crate::analysis::ascii::AsciiFacts>,
        readonly_callees: Option<&Arc<BTreeSet<JsName>>>,
        erased_cast_facts: Option<&crate::lower::js::ptr::ErasedCastFacts>,
        cache_cx: Option<&FnLowerCacheCx<'_>>,
        mut funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
        mut prepared_meta: LookupMap<JsName, (OptStats, Option<String>)>,
    ) -> (
        Vec<Option<ThinLtoRow>>,
        BTreeSet<GroupIdx>,
        Option<HashSet<String>>,
    ) {
        let opts = self.env.opts;
        let passes = PassConfig::from_opts(opts);
        let run_bstr_opt = passes.bstr_opt();
        let run_post_opt = passes.post_opt();
        let is_size_mode = opts.profile() == Some(crate::opts::Profile::ReleaseSize);
        let recursive_fns = (!is_size_mode && run_post_opt && opts.is_optimized()).then(|| {
            crate::profile::time("thin_lto.phase_c.recursive_fns_jir", || {
                compute_thin_lto_recursive_fns_jir(
                    lcx_ref,
                    &self.miss_groups,
                    &self.item_to_group,
                    &funcs,
                    cache_cx.map(|c| c.post_opt_meta),
                )
            })
        });

        let mut non_fn_work: Vec<LowerWorkItem<'_>> = Vec::new();
        let mut fn_work: Vec<LowerWorkItem<'_>> = Vec::with_capacity(self.all_work_names.len());
        let mut total = 0usize;
        for name in &self.all_work_names {
            let Some(item) = self.table.get(name) else {
                continue;
            };
            if item.jir.interns().is_none()
                || item.jir.summary().is_none()
                || item.jir.body_ref().is_none()
            {
                continue;
            }
            let func = funcs.remove(name);
            let prepared = prepared_meta.remove(name);
            let group_idx = self.item_to_group.get(name).copied();
            let abi_plan = group_idx.and_then(|g| self.miss_groups[g].abi.plan());
            let heap_override = group_idx.and_then(|g| self.group_heaps[g].as_ref());
            let windowed_override = group_idx.and_then(|g| {
                let w = &self.miss_groups[g].windowed_chunk_slice_params;
                (!w.is_empty()).then_some(w)
            });
            let idx = total;
            total += 1;
            let is_non_fn = func.is_none()
                && !lcx_ref.repr.bodies.contains_key(name)
                && !lcx_ref
                    .repr_body_overrides
                    .is_some_and(|m| m.contains_key(name));
            let work_item = LowerWorkItem {
                idx,
                name,
                item,
                func,
                prepared,
                abi_plan,
                heap_override,
                windowed_override,
            };
            if is_non_fn {
                non_fn_work.push(work_item);
            } else {
                fn_work.push(work_item);
            }
        }

        // Pre-wave: lower `Static` and `Vtable` items first (always `Retained`) so
        // `stream_fat_str_opt.const_bytes` is populated before streaming function workers.
        let pre_wave_results = crate::par::map_owned(non_fn_work, |item_work| {
            lower_one_item(
                lcx_ref,
                opt_cx,
                ascii,
                readonly_callees,
                erased_cast_facts,
                item_work,
            )
        });
        let mut stream_fat_str_opt = self.fat_str_opt_base.clone();
        let mut ordered: Vec<Option<ThinLtoRow>> = (0..total).map(|_| None).collect();
        let mut failed_groups: BTreeSet<GroupIdx> = BTreeSet::new();
        for (idx, row, item_retry) in pre_wave_results {
            if let Some(&g_idx) = self.item_to_group.get(&row.name) {
                if self.miss_groups[g_idx].abi.is_speculative()
                    && (item_retry || (row.result.is_err() && self.is_post_o_audited(&row.name)))
                {
                    failed_groups.insert(g_idx);
                }
            }
            let phase_row = match row.result {
                Ok(body) => {
                    if run_bstr_opt && self.str_region.has_fat_items() && opts.is_optimized() {
                        absorb_const_into_fat_str_opt(body.decl.as_stmt(), &mut stream_fat_str_opt);
                    }
                    PhaseCRow::Retained(Box::new(LoweredRow {
                        name: row.name,
                        result: Ok(body),
                        stats: row.stats,
                        alloc: row.alloc,
                    }))
                }
                Err(decline) => PhaseCRow::Declined {
                    name: row.name,
                    decline,
                    stats: row.stats,
                    alloc: row.alloc,
                },
            };
            ordered[idx] = Some(phase_row);
        }

        let active_spill_names: Vec<JsName> = (1..=self.initial_abi_budget.max_spills)
            .map(|r| JsName::new(format!("{}{r}", self.spill_prefix)))
            .collect();
        let active_sentinel_err: Option<&str> = self
            .initial_abi_budget
            .any_sentinel_err
            .then_some(self.sentinel_err.as_str());
        let verify_cfg = crate::opt::witness::enabled().then(|| {
            let mut known_globals: BTreeSet<&str> =
                self.defined.iter().map(JsName::as_str).collect();
            for spill in &active_spill_names {
                known_globals.insert(spill.as_str());
            }
            if let Some(se) = active_sentinel_err {
                known_globals.insert(se);
            }
            crate::lower::js::verify_ast::VerifyConfig {
                spills: &active_spill_names,
                spills_exact: true,
                sentinel_err: active_sentinel_err,
                known_globals,
            }
        });
        let apply_ctx = ApplyCtx {
            defined: self.defined,
            live: self.live,
            opts,
            fat_str_opt: &stream_fat_str_opt,
            plain_box_only: self.plain_box_only,
            verify_cfg: verify_cfg.as_ref(),
        };
        let stream_fat_str_opt_fast = FatStrOptFastLookup::build(&stream_fat_str_opt);
        let stream_cx = ThinLtoStreamCx {
            lcx: lcx_ref,
            opt_cx,
            ascii,
            readonly_callees,
            erased_cast_facts,
            prepare_view: self.prepare_view(),
            apply_ctx: &apply_ctx,
            fat_str_opt_fast: &stream_fat_str_opt_fast,
            recursive_fns: recursive_fns.as_ref(),
            spill_prefix: self.spill_prefix,
            sentinel_err: self.sentinel_err,
            needs_telemetry: opts.needs_lane_telemetry(),
            hoist_enabled: passes.hoist_consts(),
            cache_cx,
        };
        let mut probes: Vec<BatchedFnProbe<'_>> = if let Some(ccx) = cache_cx {
            let probe_cx = FnLowerProbeCx {
                lcx: lcx_ref,
                opt_cx,
                ascii,
                readonly_callees,
                erased_cast_facts,
                spill_prefix: self.spill_prefix,
                sentinel_err: self.sentinel_err,
                is_streaming: true,
            };
            batch_probe_fn_work(&probe_cx, ccx, fn_work)
        } else {
            fn_work
                .into_iter()
                .map(|item_work| {
                    let plan = item_work.abi_plan.unwrap_or(lcx_ref.plan);
                    let is_fat = lcx_ref.str_region.is_fat(item_work.name, Some(plan));
                    BatchedFnProbe {
                        item_work,
                        deferred_opt_func: None,
                        deferred_canon_opt_lazy: false,
                        fn_lower_key: None,
                        is_fat,
                        peeked_lower: None,
                        peeked_retained_ast: None,
                        pending_opt: None,
                        pending_opt_meta: None,
                    }
                })
                .collect()
        };
        // Only compute LPT work weights when at least two probes missed cache; on 100%-hit or
        // single-miss runs, skip walking `func.blocks` completely.
        let miss_count = probes
            .iter()
            .filter(|p| p.peeked_lower.is_none())
            .take(2)
            .count();
        if miss_count > 1 {
            probes.sort_by_cached_key(|p| {
                let is_hit = p.peeked_lower.is_some();
                let w = if is_hit {
                    0
                } else {
                    p.deferred_opt_func
                        .as_deref()
                        .map(|c| func_op_weight(c.func.as_func()))
                        .or_else(|| {
                            p.item_work
                                .func
                                .as_ref()
                                .and_then(|res| res.as_ref().ok())
                                .map(|f| func_op_weight(f.as_func()))
                        })
                        .unwrap_or(0)
                };
                (is_hit, std::cmp::Reverse(w), p.item_work.idx)
            });
        }
        let fn_results = crate::profile::time("thin_lto.phase_c.lower_items", || {
            crate::par::map_owned(probes, |probe| {
                stream_or_retain_thin_lto_fn_item(&stream_cx, probe)
            })
        });
        let mut pending_opt_inserts: Vec<(Option<GroupIdx>, PendingOptInsert)> = Vec::new();
        let mut pending_opt_meta_inserts: Vec<(Option<GroupIdx>, PendingOptMetaInsert)> =
            Vec::new();
        let mut pending_fn_lower_inserts: Vec<(Option<GroupIdx>, PendingFnLowerInsert)> =
            Vec::new();
        let mut pending_retained_ast_inserts: Vec<(Option<GroupIdx>, PendingRetainedAstInsert)> =
            Vec::new();
        for outcome in fn_results {
            let LowerItemOutcome {
                idx,
                row: phase_row,
                item_retry,
                hit_stat,
                pending_opt,
                pending_opt_meta,
                pending_fn_lower,
                pending_retained_ast,
            } = outcome;
            if let Some(ccx) = cache_cx {
                match hit_stat {
                    FnLowerHitStat::None => {}
                    FnLowerHitStat::Streamed => ccx.fn_lowers.record_streamed_hit(),
                    FnLowerHitStat::Retained => ccx.fn_lowers.record_retained_hit(),
                    FnLowerHitStat::Miss => ccx.fn_lowers.record_miss(),
                }
            }
            let row_name = thin_lto_row_name(&phase_row);
            let group_idx = self.item_to_group.get(row_name).copied();
            let row_declined = matches!(&phase_row, PhaseCRow::Declined { .. })
                || matches!(&phase_row, PhaseCRow::Retained(r) if r.result.is_err());
            if let Some(g_idx) = group_idx {
                if self.miss_groups[g_idx].abi.is_speculative()
                    && (item_retry || (row_declined && self.is_post_o_audited(row_name)))
                {
                    failed_groups.insert(g_idx);
                }
            }
            if let Some(ins) = pending_opt {
                pending_opt_inserts.push((group_idx, ins));
            }
            if let Some(ins) = pending_opt_meta {
                pending_opt_meta_inserts.push((group_idx, ins));
            }
            if let Some(ins) = pending_fn_lower {
                pending_fn_lower_inserts.push((group_idx, ins));
            }
            if let Some(ins) = pending_retained_ast {
                pending_retained_ast_inserts.push((group_idx, ins));
            }
            ordered[idx] = Some(phase_row);
        }
        // Cross-partition speculative ABI plans share rewrite/clone state across all participating
        // partitions: if any cross-partition group failed Phase C, expand `failed_groups` before
        // committing speculative entries to `cache_cx` so sibling partitions are never cached from
        // a rolled-back ABI plan.
        if failed_groups
            .iter()
            .any(|&g| self.miss_groups[g].abi.is_cross_partition())
        {
            for (g_idx, group) in self.miss_groups.iter_enumerated() {
                if group.abi.is_cross_partition() {
                    failed_groups.insert(g_idx);
                }
            }
        }
        if let Some(cache_cx) = cache_cx {
            for (g_idx, (k, entry)) in pending_opt_inserts {
                if !g_idx.is_some_and(|g| failed_groups.contains(&g)) {
                    cache_cx.opt_fns.insert(k, entry);
                }
            }
            let valid_opt_meta: Vec<_> = pending_opt_meta_inserts
                .into_iter()
                .filter(|(g_idx, _)| !g_idx.is_some_and(|g| failed_groups.contains(&g)))
                .map(|(_, ins)| ins)
                .collect();
            if !valid_opt_meta.is_empty() {
                cache_cx
                    .phase_c_analyses
                    .insert_opt_post_meta_batch(valid_opt_meta);
            }
            for (g_idx, (k, entry)) in pending_fn_lower_inserts {
                if !g_idx.is_some_and(|g| failed_groups.contains(&g)) {
                    cache_cx.fn_lowers.insert(k, entry);
                }
            }
            let valid_retained_ast: Vec<_> = pending_retained_ast_inserts
                .into_iter()
                .filter(|(g_idx, _)| !g_idx.is_some_and(|g| failed_groups.contains(&g)))
                .map(|(_, ins)| ins)
                .collect();
            if !valid_retained_ast.is_empty() {
                cache_cx
                    .phase_c_analyses
                    .insert_retained_ast_batch(valid_retained_ast);
            }
        }
        (ordered, failed_groups, recursive_fns)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal incremental Phase-C worker dispatcher"
    )]
    fn lower_initial_incremental(
        &self,
        lcx_ref: &LowerAllCx<'_>,
        opt_cx: &OptFuncCx<'_>,
        ascii: Option<&crate::analysis::ascii::AsciiFacts>,
        readonly_callees: Option<&Arc<BTreeSet<JsName>>>,
        erased_cast_facts: Option<&crate::lower::js::ptr::ErasedCastFacts>,
        cache_cx: Option<&FnLowerCacheCx<'_>>,
        mut funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
        mut prepared_meta: LookupMap<JsName, (OptStats, Option<String>)>,
    ) -> (Vec<Option<ThinLtoRow>>, BTreeSet<GroupIdx>) {
        let mut work: Vec<LowerWorkItem<'_>> = Vec::with_capacity(self.all_work_names.len());
        for name in &self.all_work_names {
            let Some(item) = self.table.get(name) else {
                continue;
            };
            if item.jir.interns().is_none()
                || item.jir.summary().is_none()
                || item.jir.body_ref().is_none()
            {
                continue;
            }
            let func = funcs.remove(name);
            let prepared = prepared_meta.remove(name);
            let group_idx = self.item_to_group.get(name).copied();
            let abi_plan = group_idx.and_then(|g| self.miss_groups[g].abi.plan());
            let heap_override = group_idx.and_then(|g| self.group_heaps[g].as_ref());
            let windowed_override = group_idx.and_then(|g| {
                let w = &self.miss_groups[g].windowed_chunk_slice_params;
                (!w.is_empty()).then_some(w)
            });
            let idx = work.len();
            work.push(LowerWorkItem {
                idx,
                name,
                item,
                func,
                prepared,
                abi_plan,
                heap_override,
                windowed_override,
            });
        }
        let total = work.len();
        let icx = IncrementalLowerCx {
            lcx: lcx_ref,
            opt_cx,
            ascii,
            readonly_callees,
            erased_cast_facts,
            cache_cx,
        };
        let mut probes: Vec<BatchedFnProbe<'_>> = if let Some(ccx) = cache_cx {
            let probe_cx = FnLowerProbeCx {
                lcx: lcx_ref,
                opt_cx,
                ascii,
                readonly_callees,
                erased_cast_facts,
                spill_prefix: self.spill_prefix,
                sentinel_err: self.sentinel_err,
                is_streaming: false,
            };
            batch_probe_fn_work(&probe_cx, ccx, work)
        } else {
            work.into_iter()
                .map(|item_work| BatchedFnProbe {
                    item_work,
                    deferred_opt_func: None,
                    deferred_canon_opt_lazy: false,
                    fn_lower_key: None,
                    is_fat: false,
                    peeked_lower: None,
                    peeked_retained_ast: None,
                    pending_opt: None,
                    pending_opt_meta: None,
                })
                .collect()
        };
        let miss_count = probes
            .iter()
            .filter(|p| p.peeked_lower.is_none())
            .take(2)
            .count();
        if miss_count > 1 {
            probes.sort_by_cached_key(|p| {
                let is_hit = p.peeked_lower.is_some();
                let w = if is_hit {
                    0
                } else {
                    p.deferred_opt_func
                        .as_deref()
                        .map(|c| func_op_weight(c.func.as_func()))
                        .or_else(|| {
                            p.item_work
                                .func
                                .as_ref()
                                .and_then(|res| res.as_ref().ok())
                                .map(|f| func_op_weight(f.as_func()))
                        })
                        .unwrap_or(0)
                };
                (is_hit, std::cmp::Reverse(w), p.item_work.idx)
            });
        }
        let results = crate::profile::time("thin_lto.phase_c.lower_items", || {
            crate::par::map_owned(probes, |probe| {
                lower_incremental_fn_item_cached(&icx, probe)
            })
        });
        let mut ordered: Vec<Option<ThinLtoRow>> = (0..total).map(|_| None).collect();
        let mut failed_groups: BTreeSet<GroupIdx> = BTreeSet::new();
        let mut pending_opt_inserts: Vec<(Option<GroupIdx>, PendingOptInsert)> = Vec::new();
        let mut pending_opt_meta_inserts: Vec<(Option<GroupIdx>, PendingOptMetaInsert)> =
            Vec::new();
        let mut pending_fn_lower_inserts: Vec<(Option<GroupIdx>, PendingFnLowerInsert)> =
            Vec::new();
        let mut pending_retained_ast_inserts: Vec<(Option<GroupIdx>, PendingRetainedAstInsert)> =
            Vec::new();
        for outcome in results {
            let LowerItemOutcome {
                idx,
                row: phase_row,
                item_retry,
                hit_stat,
                pending_opt,
                pending_opt_meta,
                pending_fn_lower,
                pending_retained_ast,
            } = outcome;
            if let Some(ccx) = cache_cx {
                match hit_stat {
                    FnLowerHitStat::None => {}
                    FnLowerHitStat::Streamed => ccx.fn_lowers.record_streamed_hit(),
                    FnLowerHitStat::Retained => ccx.fn_lowers.record_retained_hit(),
                    FnLowerHitStat::Miss => ccx.fn_lowers.record_miss(),
                }
            }
            let row_name = thin_lto_row_name(&phase_row);
            let group_idx = self.item_to_group.get(row_name).copied();
            let row_declined = matches!(&phase_row, PhaseCRow::Declined { .. })
                || matches!(&phase_row, PhaseCRow::Retained(r) if r.result.is_err());
            if let Some(g_idx) = group_idx {
                if self.miss_groups[g_idx].abi.is_speculative()
                    && (item_retry || (row_declined && self.is_post_o_audited(row_name)))
                {
                    failed_groups.insert(g_idx);
                }
            }
            if let Some(ins) = pending_opt {
                pending_opt_inserts.push((group_idx, ins));
            }
            if let Some(ins) = pending_opt_meta {
                pending_opt_meta_inserts.push((group_idx, ins));
            }
            if let Some(ins) = pending_fn_lower {
                pending_fn_lower_inserts.push((group_idx, ins));
            }
            if let Some(ins) = pending_retained_ast {
                pending_retained_ast_inserts.push((group_idx, ins));
            }
            ordered[idx] = Some(phase_row);
        }
        // Cross-partition speculative ABI plans share rewrite/clone state across all participating
        // partitions: if any cross-partition group failed Phase C, expand `failed_groups` before
        // committing speculative entries to `cache_cx` so sibling partitions are never cached from
        // a rolled-back ABI plan.
        if failed_groups
            .iter()
            .any(|&g| self.miss_groups[g].abi.is_cross_partition())
        {
            for (g_idx, group) in self.miss_groups.iter_enumerated() {
                if group.abi.is_cross_partition() {
                    failed_groups.insert(g_idx);
                }
            }
        }
        if let Some(cache_cx) = cache_cx {
            for (g_idx, (k, entry)) in pending_opt_inserts {
                if !g_idx.is_some_and(|g| failed_groups.contains(&g)) {
                    cache_cx.opt_fns.insert(k, entry);
                }
            }
            let valid_opt_meta: Vec<_> = pending_opt_meta_inserts
                .into_iter()
                .filter(|(g_idx, _)| !g_idx.is_some_and(|g| failed_groups.contains(&g)))
                .map(|(_, ins)| ins)
                .collect();
            if !valid_opt_meta.is_empty() {
                cache_cx
                    .phase_c_analyses
                    .insert_opt_post_meta_batch(valid_opt_meta);
            }
            for (g_idx, (k, entry)) in pending_fn_lower_inserts {
                if !g_idx.is_some_and(|g| failed_groups.contains(&g)) {
                    cache_cx.fn_lowers.insert(k, entry);
                }
            }
            let valid_retained_ast: Vec<_> = pending_retained_ast_inserts
                .into_iter()
                .filter(|(g_idx, _)| !g_idx.is_some_and(|g| failed_groups.contains(&g)))
                .map(|(_, ins)| ins)
                .collect();
            if !valid_retained_ast.is_empty() {
                cache_cx
                    .phase_c_analyses
                    .insert_retained_ast_batch(valid_retained_ast);
            }
        }
        (ordered, failed_groups)
    }

    /// Unified fail-closed ABI rollback & re-lowering shared between Phase C (early) and Stage 7
    /// (late) retries: reverts failed groups from [`GroupAbi::Speculative`] to [`GroupAbi::Baseline`],
    /// removes their clones, gates untouched `PreAbi -> AbiRewritten` restoration through
    /// [`AbiPlan::noop_witness`], preserves [`PostDceOutcome`], prunes obsolete spills/sentinels,
    /// and re-lowers affected functions.
    fn relower_retry(
        &mut self,
        failed_groups: &BTreeSet<GroupIdx>,
        readonly_callees: Option<&Arc<BTreeSet<JsName>>>,
        post_dce_out: Option<&PostDceOutcome>,
        mut synthesized_names: Option<&mut BTreeSet<JsName>>,
        opts: RetryRollbackOpts,
    ) -> RetryRollbackResult {
        use crate::link::thin_lto::stage2::GroupAbi;
        let RetryRollbackOpts {
            prev_max_spills,
            prev_any_sentinel_err,
            allow_parallel,
        } = opts;

        let expanded_failed: BTreeSet<GroupIdx>;
        let failed_groups = if failed_groups
            .iter()
            .any(|&g| self.miss_groups[g].abi.is_cross_partition())
        {
            expanded_failed = self
                .miss_groups
                .iter_enumerated()
                .filter_map(|(g, group)| {
                    (failed_groups.contains(&g) || group.abi.is_cross_partition()).then_some(g)
                })
                .collect();
            &expanded_failed
        } else {
            failed_groups
        };

        let noop = AbiPlan::default()
            .noop_witness()
            .expect("invariant: default AbiPlan is a no-op");
        let mut removed_clones: BTreeSet<JsName> = BTreeSet::new();
        let mut rolled_back_loc_ids: BTreeSet<crate::jir::semantic::ItemId> = BTreeSet::new();
        let mut retry_map: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> =
            BTreeMap::new();
        for &g_idx in failed_groups {
            let group = &mut self.miss_groups[g_idx];
            let prev_abi = std::mem::replace(&mut group.abi, GroupAbi::Baseline);
            let GroupAbi::Speculative(spec) = prev_abi else {
                continue;
            };
            let crate::link::thin_lto::stage2::SpeculativeGroupAbi {
                plan: failed_plan,
                clones,
                pre_abi_touched,
                pre_abi_windowed_chunk_slice_params,
                windowed_fallback_touched,
                cross_partition: _,
            } = *spec;
            rolled_back_loc_ids.extend(failed_plan.stripped_caller_loc_items().iter().copied());
            for clone in clones {
                self.table.remove(&clone);
                self.defined.remove(&clone);
                self.live.remove(&clone);
                if let Some(synth) = synthesized_names.as_deref_mut() {
                    synth.remove(&clone);
                }
                self.item_to_group.remove(&clone);
                removed_clones.insert(clone);
            }
            if !pre_abi_windowed_chunk_slice_params.is_empty()
                || !windowed_fallback_touched.is_empty()
            {
                group.windowed_chunk_slice_params = pre_abi_windowed_chunk_slice_params;
            }
            for (name, pre_res) in pre_abi_touched {
                retry_map.insert(name, pre_res.map(|f| noop.advance_unchanged(f)));
            }
            for (name, fb_res) in windowed_fallback_touched {
                retry_map.entry(name).or_insert(fb_res);
            }
        }
        if self.miss_mode.is_whole_program() && !self.windowed_fallback_funcs.is_empty() {
            self.active_global_windowed = self.pre_abi_windowed_chunk_slice_params;
            for (name, fb_res) in std::mem::take(&mut self.windowed_fallback_funcs) {
                if !removed_clones.contains(&name) {
                    retry_map.entry(name).or_insert(fb_res);
                }
            }
        }

        let filtered_readonly =
            filter_readonly_callees_after_rollback(readonly_callees, &removed_clones);
        let (max_spills, any_sentinel_err) = self.current_spill_usage();
        self.prune_unused_spills(
            prev_max_spills,
            prev_any_sentinel_err,
            max_spills,
            any_sentinel_err,
        );

        let retried_rows = if retry_map.is_empty() {
            Vec::new()
        } else {
            if let Some(post) = post_dce_out {
                apply_post_dce_to_retry_map(self.table, &mut retry_map, post);
            }
            let base_ctx = self.base_ctx();
            let mut surviving_loc_ids: BTreeSet<crate::jir::semantic::ItemId> = BTreeSet::new();
            for group in &self.miss_groups {
                if let Some(plan) = group.abi.plan() {
                    surviving_loc_ids.extend(plan.stripped_caller_loc_items().iter().copied());
                }
            }
            let adjusted_retry_items: Option<ItemIndex> = if !rolled_back_loc_ids.is_empty()
                || !surviving_loc_ids.is_empty()
            {
                let mut updated = post_dce_out
                    .and_then(|o| o.updated_items.as_ref())
                    .unwrap_or(self.env.items)
                    .clone();
                for id in &rolled_back_loc_ids {
                    if let (Some(orig), Some(entry)) = (self.env.items.get(id), updated.get_mut(id))
                    {
                        entry.caller_location = orig.caller_location;
                        entry.caller_location_def = orig.caller_location_def;
                        entry.params = orig.params;
                    }
                }
                for id in &surviving_loc_ids {
                    if let Some(entry) = updated.get_mut(id) {
                        if entry.caller_location {
                            entry.caller_location = false;
                            entry.caller_location_def = None;
                            if let Some(p) = &mut entry.params {
                                *p = p.saturating_sub(1);
                            }
                        }
                    }
                }
                Some(updated)
            } else {
                None
            };
            let retry_ctx = adjusted_retry_items
                .as_ref()
                .or_else(|| post_dce_out.and_then(|o| o.updated_items.as_ref()))
                .map(|items| Ctx { items, ..base_ctx });
            let retry_names: Vec<JsName> = retry_map.keys().cloned().collect();
            let lcx = LowerAllCx {
                table: self.table,
                names: &retry_names,
                ctx: retry_ctx.as_ref().unwrap_or(&base_ctx),
                plan: &self.empty_abi,
                repr: self.repr,
                repr_body_overrides: post_dce_out.and_then(|o| o.updated_repr_bodies.as_ref()),
                soa: self.soa,
                pod_flat: self.env.pod_flat,
                flat_i64_array: self.env.flat_i64_array,
                flat_fields: self.env.flat_fields,
                str_region: self.str_region,
                effects: None,
                windowed_chunk_slice_params: self.active_global_windowed,
                has_int_to_ptr: self.has_int_to_ptr,
                defined: self.defined,
                live: self.live,
                fault: None,
                bigints: self.bigint_names,
                vtable_pics: None,
            };
            let opt_cx = OptFuncCx {
                opts: self.env.opts,
                bounds_facts: None,
                effects: None,
            };
            let mut retry_work: Vec<LowerWorkItem<'_>> = Vec::with_capacity(retry_map.len());
            for (idx, (name, func)) in retry_map.into_iter().enumerate() {
                if let Some((key, item)) = self.table.get_key_value(&name) {
                    if item.jir.interns().is_some()
                        && item.jir.summary().is_some()
                        && item.jir.body_ref().is_some()
                    {
                        let group_idx = self.item_to_group.get(key).copied();
                        let abi_plan = group_idx
                            .and_then(|g| self.miss_groups[g].abi.plan())
                            .or(Some(&self.empty_abi));
                        let heap_override = group_idx.and_then(|g| self.group_heaps[g].as_ref());
                        let windowed_override = group_idx.and_then(|g| {
                            let w = &self.miss_groups[g].windowed_chunk_slice_params;
                            (!w.is_empty()).then_some(w)
                        });
                        retry_work.push(LowerWorkItem {
                            idx,
                            name: key,
                            item,
                            func: Some(func),
                            prepared: None,
                            abi_plan,
                            heap_override,
                            windowed_override,
                        });
                    }
                }
            }
            if allow_parallel {
                crate::par::map_owned(retry_work, |item_work| {
                    lower_one_item(
                        &lcx,
                        &opt_cx,
                        None,
                        filtered_readonly.as_ref(),
                        None,
                        item_work,
                    )
                    .1
                })
            } else {
                retry_work
                    .into_iter()
                    .map(|item_work| {
                        lower_one_item(
                            &lcx,
                            &opt_cx,
                            None,
                            filtered_readonly.as_ref(),
                            None,
                            item_work,
                        )
                        .1
                    })
                    .collect()
            }
        };

        RetryRollbackResult {
            removed_clones,
            retried_rows,
            readonly_callees: filtered_readonly,
            max_spills,
            any_sentinel_err,
        }
    }

    fn resolve_lowering_retry(&mut self, retry: LoweringRetry) -> LoweredBatch {
        let LoweringRetry {
            mut lowered,
            failed_groups,
            readonly_callees,
            post_dce_out,
            mut recursive_fns,
        } = retry;
        let rolled = self.relower_retry(
            &failed_groups,
            readonly_callees.as_ref(),
            post_dce_out.as_ref(),
            None,
            RetryRollbackOpts {
                prev_max_spills: self.initial_abi_budget.max_spills,
                prev_any_sentinel_err: self.initial_abi_budget.any_sentinel_err,
                allow_parallel: true,
            },
        );
        if !rolled.removed_clones.is_empty() {
            lowered.retain(|row| !rolled.removed_clones.contains(thin_lto_row_name(row)));
            if let Some(rec) = recursive_fns.as_mut() {
                for clone in &rolled.removed_clones {
                    rec.remove(clone.as_str());
                }
            }
        }
        if !rolled.retried_rows.is_empty() {
            let mut retried: BTreeMap<JsName, LoweredRow> = rolled
                .retried_rows
                .into_iter()
                .map(|row| (row.name.clone(), row))
                .collect();
            for row in &mut lowered {
                let name = thin_lto_row_name(row);
                if let Some(replacement) = retried.remove(name) {
                    *row = PhaseCRow::Retained(Box::new(replacement));
                }
            }
        }
        LoweredBatch {
            lowered,
            max_spills: rolled.max_spills,
            any_sentinel_err: rolled.any_sentinel_err,
            readonly_callees: rolled.readonly_callees,
            post_dce_out,
            recursive_fns,
        }
    }

    fn synthesize_stage6(&mut self, batch: LoweredBatch) -> SynthesizedBatch {
        let LoweredBatch {
            mut lowered,
            max_spills,
            any_sentinel_err,
            readonly_callees,
            post_dce_out,
            recursive_fns,
        } = batch;
        let opts = self.env.opts;
        let fat_str = self.env.fat_str;
        let es2018_target = !opts.ecma_target().supports_bigint_literals();

        crate::profile::time("thin_lto.phase_c.stage6", || {
            let mut added_items = false;
            let mut synthesized_names: BTreeSet<JsName> = BTreeSet::new();

            let (hoisted_consts_by_item, fat_str_opt) = crate::profile::time(
                "thin_lto.stage6.collect",
                || {
                    let mut hoisted_consts_by_item: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
                    if self.cache_enabled {
                        for row in &lowered {
                            if let PhaseCRow::Retained(entry) = row {
                                if let Ok(lowering) = &entry.result {
                                    if !lowering.hoisted_consts.is_empty() {
                                        hoisted_consts_by_item.insert(
                                            entry.name.clone(),
                                            lowering.hoisted_consts.keys().cloned().collect(),
                                        );
                                    }
                                }
                            }
                        }
                    }

                    let clone_referenced =
                        collect_missing_enum_clone_refs_thin_lto(&lowered, self.table);
                    let mut synth_world = SynthWorldMut {
                        table: self.table,
                        defined: self.defined,
                        live: self.live,
                        synthesized_names: Some(&mut synthesized_names),
                    };
                    let mut new_clone_rows: Vec<LoweredRow> = Vec::new();
                    added_items |= install_enum_clone_helpers_with_collections(
                        &mut synth_world,
                        &mut new_clone_rows,
                        self.miss_offered
                            .iter()
                            .chain(self.miss_groups.iter().flat_map(|g| g.abi.clones().iter())),
                        &clone_referenced,
                        &EnumClonePlans {
                            pod_flat: Some(self.env.pod_flat),
                            flat_i64_array: Some(self.env.flat_i64_array),
                            flat_fields: Some(self.env.flat_fields),
                            split_i64_fields: Some(self.env.heap.split_i64_fields()),
                            soa: Some(self.soa),
                            native_map_iters: (!self.repr.committed_iter_types.is_empty())
                                .then_some(&self.repr.committed_iter_types),
                            heap: Some(self.env.heap),
                            string_capacity_observed: Some(
                                self.env.heap.string_capacity_observed(),
                            ),
                        },
                        Some(self.repr.committed_collections()),
                    );
                    lowered.extend(
                        new_clone_rows
                            .into_iter()
                            .map(|r| PhaseCRow::Retained(Box::new(r))),
                    );

                    let mut const_refs: BTreeMap<JsName, jsast::Expr> = BTreeMap::new();
                    for row in &mut lowered {
                        if let PhaseCRow::Retained(entry) = row {
                            if let Ok(lowering) = &mut entry.result {
                                if !lowering.hoisted_consts.is_empty() {
                                    for (const_name, expr) in
                                        std::mem::take(&mut lowering.hoisted_consts)
                                    {
                                        const_refs.entry(const_name).or_insert(expr);
                                    }
                                }
                            }
                        }
                    }
                    let passes = PassConfig::from_opts(opts);
                    let collect_fat_str_consts = self.str_region.has_fat_items()
                        && passes.is_optimized()
                        && passes.bstr_opt();
                    let mut fat_str_opt = self.fat_str_opt_base.clone();
                    if collect_fat_str_consts {
                        for row in &lowered {
                            if let PhaseCRow::Retained(entry) = row {
                                if let Ok(item) = &entry.result {
                                    absorb_const_into_fat_str_opt(
                                        item.decl.as_stmt(),
                                        &mut fat_str_opt,
                                    );
                                }
                            }
                        }
                        for (const_name, expr) in &const_refs {
                            if let jsast::Expr::Call(callee, args) = expr {
                                if args.len() == 1
                                    && matches!(
                                        callee.as_ref(),
                                        jsast::Expr::Member(obj, member)
                                            if member == "bstr_bytes"
                                                && matches!(obj.as_ref(), jsast::Expr::Ident(id) if id == "__rt")
                                    )
                                {
                                    if let jsast::ArgOrElem::Value(jsast::Expr::Str(encoded)) =
                                        &args[0]
                                    {
                                        fat_str_opt.const_bytes.insert(
                                            const_name.as_str().to_owned(),
                                            encoded.clone(),
                                        );
                                    }
                                }
                            }
                        }
                    }
                    let mut new_const_rows: Vec<LoweredRow> = Vec::new();
                    added_items |= install_hoisted_const_refs(
                        self.table,
                        self.defined,
                        self.live,
                        &mut new_const_rows,
                        const_refs,
                        es2018_target,
                        Some(&mut synthesized_names),
                    );
                    lowered.extend(
                        new_const_rows
                            .into_iter()
                            .map(|r| PhaseCRow::Retained(Box::new(r))),
                    );
                    (hoisted_consts_by_item, fat_str_opt)
                },
            );

            let capture_pre_hoist = self.miss_mode.is_whole_program()
                && PassConfig::from_opts(opts).hoist_consts()
                && self.miss_groups.iter().any(|g| g.abi.is_speculative());
            let pre_hoist_retained: Option<Vec<LoweredRow>> = capture_pre_hoist.then(|| {
                lowered
                    .iter()
                    .filter_map(|row| match row {
                        PhaseCRow::Retained(entry) => Some((**entry).clone()),
                        PhaseCRow::Streamed { .. } | PhaseCRow::Declined { .. } => None,
                    })
                    .collect()
            });

            let pre_hoist_snapshot = crate::profile::time("thin_lto.stage6.hoist", || {
                self.synthesize_stage6_hoist(
                    &mut lowered,
                    opts,
                    fat_str,
                    &mut synthesized_names,
                    &mut added_items,
                    pre_hoist_retained,
                )
            });

            let bigints_by_item = crate::profile::time("thin_lto.stage6.bigint", || {
                if opts.is_optimized() {
                    if let Some(names) = self.bigint_names {
                        hoist_bigints_in_thin_lto_rows(&mut lowered, names, true);
                    }
                }

                let mut bigints_by_item: BTreeMap<JsName, Vec<String>> = BTreeMap::new();
                for row in &mut lowered {
                    if let PhaseCRow::Retained(entry) = row {
                        if let Ok(lowering) = &mut entry.result {
                            if !lowering.bigints.is_empty() {
                                let _ = lowering.decl.edit_mut();
                                let list: Vec<String> = lowering.bigints.iter().cloned().collect();
                                self.all_bigints.extend(list.iter().cloned());
                                if self.cache_enabled {
                                    bigints_by_item.insert(entry.name.clone(), list);
                                }
                            }
                        }
                    }
                }
                if self.cache_enabled {
                    for group in &self.miss_groups {
                        if let Some(plan) = group.abi.plan() {
                            for (clone, source) in plan.clones() {
                                if let Some(clone_bigints) = bigints_by_item.remove(clone) {
                                    let entry = bigints_by_item.entry(source.clone()).or_default();
                                    entry.extend(clone_bigints);
                                    entry.sort();
                                    entry.dedup();
                                }
                            }
                        }
                    }
                }
                if let Some(names) = self.bigint_names {
                    added_items |= install_bigint_support_items(
                        self.dcx,
                        self.table,
                        self.defined,
                        self.live,
                        names,
                        self.all_bigints.iter().map(String::as_str),
                        opts,
                    );
                }
                bigints_by_item
            });

            SynthesizedBatch {
                lowered,
                max_spills,
                any_sentinel_err,
                readonly_callees,
                post_dce_out,
                hoisted_consts_by_item,
                added_items,
                synthesized_names,
                fat_str_opt,
                bigints_by_item,
                recursive_fns,
                pre_hoist_snapshot,
            }
        })
    }

    fn synthesize_stage6_hoist(
        &mut self,
        lowered: &mut Vec<ThinLtoRow>,
        opts: &Opts,
        fat_str: bool,
        synthesized_names: &mut BTreeSet<JsName>,
        added_items: &mut bool,
        pre_hoist_retained: Option<Vec<LoweredRow>>,
    ) -> Option<PreStage6HoistSnapshot> {
        if !PassConfig::from_opts(opts).hoist_consts() {
            return None;
        }
        if self.miss_mode.is_whole_program() {
            let pre_hoist_keys: BTreeSet<JsName> = self.table.keys().cloned().collect();
            let mut skipped_summary = crate::link::hoist_consts::HoistSkippedSummary::default();
            for row in lowered.iter_mut() {
                if let PhaseCRow::Streamed { name, facts, .. } = row {
                    if let Some(item_facts) = facts.take() {
                        skipped_summary.absorb(item_facts, self.live.contains(name));
                    }
                }
            }
            let hoisted_any = crate::profile::time("thin_lto.hoist_consts", || {
                crate::link::hoist_consts::run_sparse_cached(
                    self.table,
                    lowered,
                    &skipped_summary,
                    self.defined,
                    self.live,
                    opts,
                    fat_str,
                    self.ram_caches.map(|c| &c.phase_c_analyses),
                )
            });
            if hoisted_any {
                *added_items = true;
            }
            let mut hoist_synthesized_names: BTreeSet<JsName> = BTreeSet::new();
            for name in self.table.keys() {
                if !pre_hoist_keys.contains(name) {
                    synthesized_names.insert(name.clone());
                    hoist_synthesized_names.insert(name.clone());
                    *added_items = true;
                }
            }
            return pre_hoist_retained.map(|retained_rows| PreStage6HoistSnapshot {
                retained_rows,
                skipped_summary,
                hoist_synthesized_names,
            });
        } else if !lowered.is_empty() && !self.miss_groups.is_empty() {
            let mut retained_only: Vec<LoweredRow> = std::mem::take(lowered)
                .into_iter()
                .map(|row| match row {
                    PhaseCRow::Retained(entry) => *entry,
                    PhaseCRow::Declined {
                        name,
                        decline,
                        stats,
                        alloc,
                    } => LoweredRow {
                        name,
                        result: Err(decline),
                        stats,
                        alloc,
                    },
                    PhaseCRow::Streamed { .. } => {
                        unreachable!("invariant: incremental ThinLTO does not stream rows")
                    }
                })
                .collect();
            crate::profile::time("thin_lto.hoist_consts", || {
                let mut synth_world = SynthWorldMut {
                    table: self.table,
                    defined: self.defined,
                    live: self.live,
                    synthesized_names: Some(synthesized_names),
                };
                run_thin_lto_partition_hoist_consts(
                    &mut synth_world,
                    &mut retained_only,
                    &PartitionHoistScope {
                        num_groups: self.miss_groups.len(),
                        item_to_group: &self.item_to_group,
                        hit_hoist_synth_names: self.hit_hoist_synth_names,
                        opts,
                        fat_str,
                    },
                    added_items,
                );
            });
            *lowered = retained_only
                .into_iter()
                .map(|row| PhaseCRow::Retained(Box::new(row)))
                .collect();
        }
        None
    }

    fn compute_recursive_fns(&self, lowered: &[LoweredRow]) -> Option<HashSet<String>> {
        let opts = self.env.opts;
        let run_post_opt = PassConfig::from_opts(opts).post_opt();
        let is_size_mode = opts.profile() == Some(crate::opts::Profile::ReleaseSize);
        let needs_speed_coalesce = !is_size_mode
            && run_post_opt
            && opts.is_optimized()
            && lowered.iter().any(|row| {
                row.result.as_ref().is_ok_and(|item| {
                    has_coalesce_uninit_threshold(
                        item.decl.as_stmt(),
                        crate::lower::js::post_opt::CoalescePolicy::Speed { is_recursive: true },
                    )
                })
            });
        needs_speed_coalesce.then(|| {
            let mut decl_by_name =
                crate::link::thin_lto::stage1::FastStrMap::with_capacity_and_hasher(
                    lowered.len(),
                    crate::link::thin_lto::stage1::FastStrBuildHasher,
                );
            for row in lowered {
                if let Ok(item) = &row.result {
                    decl_by_name.insert(row.name.as_str(), item.decl.as_stmt());
                }
            }
            let compute_group = |group: &crate::link::thin_lto::stage2::ThinLtoMissGroup| {
                let group_decls: Vec<&jsast::Stmt> = group
                    .offered_items
                    .iter()
                    .chain(group.abi.clones().iter())
                    .filter_map(|name| decl_by_name.get(name.as_str()).copied())
                    .collect();
                if group_decls.is_empty() {
                    HashSet::new()
                } else {
                    crate::lower::js::post_opt::recursive_function_names(group_decls)
                }
            };
            if self.miss_groups.len() > 1 && crate::par::num_threads() > 1 {
                let mut group_order: Vec<GroupIdx> = self.miss_groups.indices().collect();
                group_order.sort_unstable_by_key(|&g| {
                    (
                        std::cmp::Reverse(
                            self.miss_groups[g].offered_items.len()
                                + self.miss_groups[g].abi.clones().len(),
                        ),
                        g,
                    )
                });
                let mut combined = HashSet::new();
                let miss_groups = &self.miss_groups;
                for part_rec in crate::par::map(&group_order, |&g| compute_group(&miss_groups[g])) {
                    combined.extend(part_rec);
                }
                combined
            } else if self.miss_groups.len() == 1 && crate::par::num_threads() > 1 {
                let group = &self.miss_groups[GroupIdx::new(0)];
                let group_decls: Vec<&jsast::Stmt> = group
                    .offered_items
                    .iter()
                    .chain(group.abi.clones().iter())
                    .filter_map(|name| decl_by_name.get(name.as_str()).copied())
                    .collect();
                if group_decls.is_empty() {
                    HashSet::new()
                } else {
                    crate::lower::js::post_opt::recursive_function_names_par(&group_decls)
                }
            } else {
                let mut combined = HashSet::new();
                for group in &self.miss_groups {
                    combined.extend(compute_group(group));
                }
                combined
            }
        })
    }

    fn prepare_view(&self) -> ThinLtoPrepareView<'_> {
        ThinLtoPrepareView {
            table: self.table,
            miss_groups: &self.miss_groups,
            item_to_group: &self.item_to_group,
            str_region: self.str_region,
            cache_enabled: self.cache_enabled,
            miss_set: &self.miss_set,
        }
    }

    fn prepare_one_row(
        &self,
        row: LoweredRow,
        apply_ctx: &ApplyCtx<'_>,
        recursive_fns: Option<&HashSet<String>>,
        needs_telemetry: bool,
    ) -> ThinLtoPreparedCommit {
        self.prepare_view()
            .prepare_one_row(row, apply_ctx, recursive_fns, needs_telemetry)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "batched PrepareApplyMemCache key/peek/apply worker pipeline with parallel chunking"
    )]
    fn prepare_retained_rows_with_cache(
        &self,
        retained_indices: &[usize],
        retained_rows: Vec<LoweredRow>,
        apply_ctx: &ApplyCtx<'_>,
        recursive_fns: Option<&HashSet<String>>,
        needs_telemetry: bool,
        ordered: &mut [Option<ThinLtoPreparedCommit>],
    ) -> Vec<(
        JsName,
        crate::daemon::PrepareApplyKey,
        Arc<crate::daemon::CachedPrepareApply>,
    )> {
        let prepare_view = self.prepare_view();
        let pa_cache = self.ram_caches.map(|c| &c.prepare_applies);
        let opts = self.env.opts;
        let opts_digest = self.opts_digest;
        let prepared = crate::profile::time("thin_lto.prepare.workers", || {
            if let Some(cache) = pa_cache {
                // Step 1 (Parallel, 0 locks): compute PrepareApplyKey directly on `retained_rows`
                // BEFORE sorting so 100%-hit / 1-miss runs skip `sort_lowered_by_work_weight`
                // AST walks completely.
                let fat_str_opt_fast = FatStrOptFastLookup::build(apply_ctx.fat_str_opt);
                let is_partitioned_fat = matches!(
                    prepare_view.str_region,
                    InstalledStrRegion::PartitionedFat(_)
                );
                let partitioned_has_clones = is_partitioned_fat
                    && prepare_view
                        .miss_groups
                        .iter()
                        .any(|g| g.abi.plan().is_some_and(|p| !p.clones().is_empty()));
                let pa_keys: Vec<(Option<&LinkItem>, Option<crate::daemon::PrepareApplyKey>)> =
                    crate::profile::time("thin_lto.prepare.keys", || {
                        let compute_pa_key = |row: &LoweredRow| {
                            if row.stats.witnesses_failed > 0 {
                                return (None, None);
                            }
                            let Ok(ref lowered_body) = row.result else {
                                return (None, None);
                            };
                            if !lowered_body.zombies.is_empty() {
                                return (None, None);
                            }
                            let Some(item) = prepare_view.table.get(&row.name) else {
                                return (None, None);
                            };
                            let is_recursive =
                                recursive_fns.is_some_and(|set| set.contains(row.name.as_str()));
                            let item_fat = if partitioned_has_clones {
                                let item_abi_plan = prepare_view
                                    .item_to_group
                                    .get(&row.name)
                                    .and_then(|&g| prepare_view.miss_groups[g].abi.plan());
                                prepare_view.str_region.is_fat(&row.name, item_abi_plan)
                            } else {
                                prepare_view.str_region.is_fat(&row.name, None)
                            };
                            let apply_key = fn_cache::compute_apply_key_with_fast(
                                &ApplyKeyInput {
                                    item,
                                    pre_apply_refs: &lowered_body.refs,
                                    opts,
                                    opts_digest,
                                    fat_str_opt: apply_ctx.fat_str_opt,
                                    plain_box_only: apply_ctx.plain_box_only,
                                    fat_str: item_fat,
                                    is_recursive,
                                },
                                Some(&fat_str_opt_fast),
                            );
                            (
                                Some(item),
                                Some(fn_cache::compute_prepare_apply_key(
                                    item,
                                    lowered_body,
                                    apply_key,
                                )),
                            )
                        };
                        if retained_rows.len() > 64 && crate::par::num_threads() > 1 {
                            let num_chunks =
                                (crate::par::num_threads() * 4).clamp(1, retained_rows.len());
                            let chunk_size = retained_rows.len().div_ceil(num_chunks).max(1);
                            let chunks: Vec<&[LoweredRow]> =
                                retained_rows.chunks(chunk_size).collect();
                            crate::par::map(&chunks, |chunk| {
                                chunk.iter().map(compute_pa_key).collect::<Vec<_>>()
                            })
                            .into_iter()
                            .flatten()
                            .collect()
                        } else if retained_rows.len() > 32 && crate::par::num_threads() > 1 {
                            crate::par::map(&retained_rows, compute_pa_key)
                        } else {
                            retained_rows.iter().map(compute_pa_key).collect()
                        }
                    });

                // Step 2 (Main thread, 0 cross-thread contention): peek PrepareApplyMemCache.
                let peeked: Vec<Option<Arc<crate::daemon::CachedPrepareApply>>> =
                    crate::profile::time("thin_lto.prepare.peek", || {
                        pa_keys
                            .iter()
                            .map(|&(_, k)| k.and_then(|key| cache.peek(key)))
                            .collect()
                    });

                // Step 3: Split hits vs misses; only compute AST work weights when > 1 row missed.
                type PrepareBundledRow<'i> = (
                    usize,
                    LoweredRow,
                    Option<&'i LinkItem>,
                    Option<crate::daemon::PrepareApplyKey>,
                    Option<Arc<crate::daemon::CachedPrepareApply>>,
                );
                let mut hit_bundled: Vec<PrepareBundledRow<'_>> =
                    Vec::with_capacity(retained_rows.len());
                let mut miss_rows: Vec<(
                    usize,
                    LoweredRow,
                    Option<&LinkItem>,
                    Option<crate::daemon::PrepareApplyKey>,
                )> = Vec::new();
                for ((ret_idx, row), ((item_opt, pa_key), peeked_entry)) in retained_rows
                    .into_iter()
                    .enumerate()
                    .zip(pa_keys.into_iter().zip(peeked))
                {
                    if peeked_entry.is_some() {
                        hit_bundled.push((ret_idx, row, item_opt, pa_key, peeked_entry));
                    } else {
                        miss_rows.push((ret_idx, row, item_opt, pa_key));
                    }
                }
                let mut defined_fast = LookupSet::with_capacity(apply_ctx.defined.len());
                for n in apply_ctx.defined {
                    defined_fast.insert(n.as_str());
                }
                let mut live_fast = LookupSet::with_capacity(apply_ctx.live.len());
                for n in apply_ctx.live {
                    live_fast.insert(n.as_str());
                }
                let process_one =
                    |(ret_idx, row, item_opt, pa_key, peeked_entry): PrepareBundledRow<'_>| {
                        let orig_idx = retained_indices[ret_idx];
                        if let (Some(_key), Some(cached)) = (pa_key, peeked_entry) {
                            if let Some(item) =
                                item_opt.or_else(|| prepare_view.table.get(&row.name))
                            {
                                if fn_cache::prepare_apply_verify_deps_valid(
                                    &cached,
                                    apply_ctx.verify_cfg,
                                ) {
                                    if let Ok(refs_changed) =
                                        fn_cache::check_cached_refs_refusal_fast(
                                            item,
                                            &cached.refs,
                                            &defined_fast,
                                            &live_fast,
                                        )
                                    {
                                        let commit = reconstruct_prepared_commit_from_cache(
                                            &row.name,
                                            item,
                                            &cached,
                                            row.stats,
                                            row.alloc,
                                            refs_changed,
                                            &prepare_view,
                                        );
                                        return (orig_idx, commit, None, Some(true));
                                    }
                                }
                            }
                        }
                        let commit = prepare_view.prepare_one_row(
                            row,
                            apply_ctx,
                            recursive_fns,
                            needs_telemetry,
                        );
                        let pending = if let (
                            Some(key),
                            CommitAction::Applied(ref ready),
                            Some(ref lex_facts),
                        ) =
                            (pa_key, &commit.commit.action, &commit.extra.lex_facts)
                        {
                            if ready.zombies.is_empty() && commit.commit.stats.witnesses_failed == 0
                            {
                                Some((
                                    commit.commit.name.clone(),
                                    key,
                                    Arc::new(fn_cache::build_cached_prepare_apply(
                                        ready, lex_facts, apply_ctx,
                                    )),
                                ))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        (orig_idx, commit, pending, pa_key.map(|_| false))
                    };

                let results = crate::profile::time("thin_lto.prepare.apply", || {
                    // Combine heaviest-first `miss_rows` (placed FIRST) and `hit_bundled` chunks
                    // into ONE parallel wave so 1-2 cache misses never stall the remaining cores.
                    enum PrepareTask<'a> {
                        Miss(Box<PrepareBundledRow<'a>>),
                        HitChunk(Vec<PrepareBundledRow<'a>>),
                    }
                    let mut tasks: Vec<PrepareTask<'_>> = Vec::new();
                    if !miss_rows.is_empty() {
                        if miss_rows.len() > 1 {
                            let (miss_meta, miss_only_rows): (Vec<_>, Vec<_>) = miss_rows
                                .into_iter()
                                .map(|(ret_idx, row, item_opt, pa_key)| {
                                    ((ret_idx, item_opt, pa_key), row)
                                })
                                .unzip();
                            let sorted_misses =
                                crate::profile::time("thin_lto.prepare.sort_weight", || {
                                    sort_lowered_by_work_weight(miss_only_rows)
                                });
                            for (local_i, row) in sorted_misses {
                                let (ret_idx, item_opt, pa_key) = miss_meta[local_i];
                                tasks.push(PrepareTask::Miss(Box::new((
                                    ret_idx, row, item_opt, pa_key, None,
                                ))));
                            }
                        } else {
                            for (ret_idx, row, item_opt, pa_key) in miss_rows {
                                tasks.push(PrepareTask::Miss(Box::new((
                                    ret_idx, row, item_opt, pa_key, None,
                                ))));
                            }
                        }
                    }
                    if !hit_bundled.is_empty() {
                        if hit_bundled.len() > 64 && crate::par::num_threads() > 1 {
                            let num_chunks =
                                (crate::par::num_threads() * 4).clamp(1, hit_bundled.len());
                            let chunk_size = hit_bundled.len().div_ceil(num_chunks).max(1);
                            let mut it = hit_bundled.into_iter();
                            loop {
                                let chunk: Vec<_> = it.by_ref().take(chunk_size).collect();
                                if chunk.is_empty() {
                                    break;
                                }
                                tasks.push(PrepareTask::HitChunk(chunk));
                            }
                        } else {
                            tasks.push(PrepareTask::HitChunk(hit_bundled));
                        }
                    }
                    if tasks.len() > 1 && crate::par::num_threads() > 1 {
                        crate::par::map_owned(tasks, |task| match task {
                            PrepareTask::Miss(row) => vec![process_one(*row)],
                            PrepareTask::HitChunk(chunk) => {
                                chunk.into_iter().map(&process_one).collect()
                            }
                        })
                        .into_iter()
                        .flatten()
                        .collect()
                    } else {
                        let mut results = Vec::new();
                        for task in tasks {
                            match task {
                                PrepareTask::Miss(row) => results.push(process_one(*row)),
                                PrepareTask::HitChunk(chunk) => {
                                    results.extend(chunk.into_iter().map(&process_one));
                                }
                            }
                        }
                        results
                    }
                });

                // Step 4 (Main thread, 0 contention): replay hit/miss stats.
                results
                    .into_iter()
                    .map(|(orig_idx, commit, pending, hit_opt)| {
                        match hit_opt {
                            Some(true) => cache.record_hit(),
                            Some(false) => cache.record_miss(),
                            None => {}
                        }
                        (orig_idx, commit, pending)
                    })
                    .collect()
            } else {
                let work = crate::profile::time("thin_lto.prepare.sort_weight", || {
                    sort_lowered_by_work_weight(retained_rows)
                });
                crate::par::map_owned(work, |(ret_idx, row)| {
                    let orig_idx = retained_indices[ret_idx];
                    let commit = prepare_view.prepare_one_row(
                        row,
                        apply_ctx,
                        recursive_fns,
                        needs_telemetry,
                    );
                    (orig_idx, commit, None)
                })
            }
        });
        let mut pending_pa_inserts = Vec::new();
        for (idx, commit, pending) in prepared {
            ordered[idx] = Some(commit);
            if let Some(ins) = pending {
                pending_pa_inserts.push(ins);
            }
        }
        pending_pa_inserts
    }

    fn prepare_batch(&self, batch: SynthesizedBatch) -> AfterPrepare {
        crate::profile::time("thin_lto.phase_c.prepare_apply", || {
            let SynthesizedBatch {
                lowered,
                max_spills,
                any_sentinel_err,
                readonly_callees,
                post_dce_out,
                hoisted_consts_by_item,
                added_items,
                synthesized_names,
                fat_str_opt,
                bigints_by_item,
                recursive_fns: precomputed_recursive_fns,
                pre_hoist_snapshot,
            } = batch;
            let opts = self.env.opts;
            let needs_telemetry = opts.needs_lane_telemetry();
            let total = lowered.len();
            let mut ordered: Vec<Option<ThinLtoPreparedCommit>> =
                (0..total).map(|_| None).collect();
            let mut retained_indices: Vec<usize> = Vec::new();
            let mut retained_rows: Vec<LoweredRow> = Vec::new();
            for (idx, row) in lowered.into_iter().enumerate() {
                match row {
                    PhaseCRow::Streamed { commit, .. } => {
                        ordered[idx] = Some(commit);
                    }
                    PhaseCRow::Declined {
                        name,
                        decline,
                        stats,
                        alloc,
                    } => {
                        let action = if self.table.contains_key(&name) {
                            CommitAction::Declined(decline)
                        } else {
                            CommitAction::Missing
                        };
                        ordered[idx] = Some(ThinLtoPreparedCommit {
                            commit: PreparedCommit {
                                name,
                                stats,
                                alloc,
                                js_alloc_json: None,
                                action,
                            },
                            extra: ThinLtoPreparedExtra {
                                cached_item: None,
                                lex_facts: None,
                            },
                        });
                    }
                    PhaseCRow::Retained(entry) => {
                        retained_indices.push(idx);
                        retained_rows.push(*entry);
                    }
                }
            }

            let recursive_fns = if precomputed_recursive_fns.is_some() {
                precomputed_recursive_fns
            } else {
                crate::profile::time("thin_lto.prepare.recursive", || {
                    self.compute_recursive_fns(&retained_rows)
                })
            };

            let pending_pa_inserts = if !retained_rows.is_empty() {
                let active_spill_names: Vec<JsName> = (1..=max_spills)
                    .map(|r| JsName::new(format!("{}{r}", self.spill_prefix)))
                    .collect();
                let active_sentinel_err: Option<&str> =
                    any_sentinel_err.then_some(self.sentinel_err.as_str());
                let verify_cfg = crate::opt::witness::enabled().then(|| {
                    let mut known_globals: BTreeSet<&str> =
                        self.defined.iter().map(JsName::as_str).collect();
                    for spill in &active_spill_names {
                        known_globals.insert(spill.as_str());
                    }
                    if let Some(se) = active_sentinel_err {
                        known_globals.insert(se);
                    }
                    crate::lower::js::verify_ast::VerifyConfig {
                        spills: &active_spill_names,
                        spills_exact: true,
                        sentinel_err: active_sentinel_err,
                        known_globals,
                    }
                });
                let apply_ctx = ApplyCtx {
                    defined: self.defined,
                    live: self.live,
                    opts,
                    fat_str_opt: &fat_str_opt,
                    plain_box_only: self.plain_box_only,
                    verify_cfg: verify_cfg.as_ref(),
                };
                self.prepare_retained_rows_with_cache(
                    &retained_indices,
                    retained_rows,
                    &apply_ctx,
                    recursive_fns.as_ref(),
                    needs_telemetry,
                    &mut ordered,
                )
            } else {
                Vec::new()
            };
            let ordered_commits: Vec<ThinLtoPreparedCommit> = ordered
                .into_iter()
                .map(|slot| slot.expect("every ThinLTO commit item prepared"))
                .collect();

            let failed_groups: BTreeSet<GroupIdx> = ordered_commits
                .iter()
                .filter_map(|entry| {
                    if matches!(
                        entry.commit.action,
                        CommitAction::Declined(_) | CommitAction::Refused { .. }
                    ) {
                        let &g_idx = self.item_to_group.get(&entry.commit.name)?;
                        self.miss_groups[g_idx]
                            .abi
                            .is_speculative()
                            .then_some(g_idx)
                    } else {
                        None
                    }
                })
                .collect();
            if let Some(cache) = self.ram_caches.map(|c| &c.prepare_applies) {
                for (name, key, entry) in pending_pa_inserts {
                    if !self
                        .item_to_group
                        .get(&name)
                        .is_some_and(|g| failed_groups.contains(g))
                    {
                        cache.insert(key, entry);
                    }
                }
            }

            if failed_groups.is_empty() {
                AfterPrepare::Ready(InstallableBatch {
                    ordered_commits,
                    hoisted_consts_by_item,
                    added_items,
                    synthesized_names,
                    bigints_by_item,
                })
            } else {
                AfterPrepare::Retry(Box::new(PreparationRetry {
                    ordered_commits,
                    failed_groups,
                    prev_max_spills: max_spills,
                    prev_any_sentinel_err: any_sentinel_err,
                    readonly_callees,
                    post_dce_out,
                    hoisted_consts_by_item,
                    added_items,
                    synthesized_names,
                    fat_str_opt,
                    bigints_by_item,
                    recursive_fns,
                    pre_hoist_snapshot,
                }))
            }
        })
    }

    fn resolve_preparation_retry(&mut self, retry: PreparationRetry) -> InstallableBatch {
        let PreparationRetry {
            mut ordered_commits,
            failed_groups,
            prev_max_spills,
            prev_any_sentinel_err,
            readonly_callees,
            post_dce_out,
            mut hoisted_consts_by_item,
            mut added_items,
            mut synthesized_names,
            fat_str_opt,
            mut bigints_by_item,
            recursive_fns,
            pre_hoist_snapshot,
        } = retry;
        let opts = self.env.opts;
        let fat_str = self.env.fat_str;
        let es2018_target = !opts.ecma_target().supports_bigint_literals();
        let needs_telemetry = opts.needs_lane_telemetry();

        let rolled = self.relower_retry(
            &failed_groups,
            readonly_callees.as_ref(),
            post_dce_out.as_ref(),
            Some(&mut synthesized_names),
            RetryRollbackOpts {
                prev_max_spills,
                prev_any_sentinel_err,
                allow_parallel: false,
            },
        );
        if !rolled.removed_clones.is_empty() {
            ordered_commits.retain(|entry| !rolled.removed_clones.contains(&entry.commit.name));
        }

        let mut retry_lowered = rolled.retried_rows;
        if !retry_lowered.is_empty()
            || (pre_hoist_snapshot.is_some() && !rolled.removed_clones.is_empty())
        {
            let mut retry_const_refs: BTreeMap<JsName, jsast::Expr> = BTreeMap::new();
            for row in &mut retry_lowered {
                if let Ok(lowering) = &mut row.result {
                    if !lowering.hoisted_consts.is_empty() {
                        if self.cache_enabled {
                            hoisted_consts_by_item.insert(
                                row.name.clone(),
                                lowering.hoisted_consts.keys().cloned().collect(),
                            );
                        }
                        for (const_name, expr) in std::mem::take(&mut lowering.hoisted_consts) {
                            retry_const_refs.entry(const_name).or_insert(expr);
                        }
                    }
                }
            }
            added_items |= install_hoisted_const_refs(
                self.table,
                self.defined,
                self.live,
                &mut retry_lowered,
                retry_const_refs,
                es2018_target,
                Some(&mut synthesized_names),
            );
            if let Some(mut snapshot) = pre_hoist_snapshot {
                // Whole-program Stage 6 hoisting (`split_bigint_props_cached` and
                // `encode_internal_tags`) mutated statics and sibling functions in lockstep
                // before `prepare_batch` rolled back speculative ABI groups. Re-run whole-program
                // hoisting from the pre-Stage-6 CoW snapshot with the retried rows spliced in so
                // every static and function agrees on split BigInt properties and encoded tags.
                for stale in &snapshot.hoist_synthesized_names {
                    self.table.remove(stale);
                    self.defined.remove(stale);
                    self.live.remove(stale);
                    synthesized_names.remove(stale);
                }
                if !snapshot.hoist_synthesized_names.is_empty() {
                    ordered_commits.retain(|entry| {
                        !snapshot
                            .hoist_synthesized_names
                            .contains(&entry.commit.name)
                    });
                }
                if !rolled.removed_clones.is_empty() {
                    snapshot
                        .retained_rows
                        .retain(|row| !rolled.removed_clones.contains(&row.name));
                }
                let mut replacements: BTreeMap<JsName, LoweredRow> = retry_lowered
                    .into_iter()
                    .map(|r| (r.name.clone(), r))
                    .collect();
                for row in &mut snapshot.retained_rows {
                    if let Some(rep) = replacements.remove(&row.name) {
                        *row = rep;
                    }
                }
                snapshot.retained_rows.extend(replacements.into_values());

                let mut rebuilt_rows: Vec<ThinLtoRow> = snapshot
                    .retained_rows
                    .into_iter()
                    .map(|r| PhaseCRow::Retained(Box::new(r)))
                    .collect();
                let pre_hoist_keys: BTreeSet<JsName> = self.table.keys().cloned().collect();
                let hoisted_any = crate::profile::time("thin_lto.hoist_consts.retry", || {
                    crate::link::hoist_consts::run_sparse_cached(
                        self.table,
                        &mut rebuilt_rows,
                        &snapshot.skipped_summary,
                        self.defined,
                        self.live,
                        opts,
                        fat_str,
                        self.ram_caches.map(|c| &c.phase_c_analyses),
                    )
                });
                if hoisted_any {
                    added_items = true;
                }
                for name in self.table.keys() {
                    if !pre_hoist_keys.contains(name) {
                        synthesized_names.insert(name.clone());
                        added_items = true;
                    }
                }
                retry_lowered = rebuilt_rows
                    .into_iter()
                    .filter_map(|row| match row {
                        PhaseCRow::Retained(entry) => Some(*entry),
                        PhaseCRow::Streamed { .. } | PhaseCRow::Declined { .. } => None,
                    })
                    .collect();
            } else if PassConfig::from_opts(opts).hoist_consts() {
                let reserved_names: BTreeSet<JsName> = self
                    .defined
                    .iter()
                    .filter(|name| {
                        !self.hit_hoist_synth_names.contains(*name)
                            && !synthesized_names.contains(*name)
                    })
                    .cloned()
                    .collect();
                let (mut hoist_rows, was_verified) =
                    to_hoist_rows(std::mem::take(&mut retry_lowered));
                let synth_items = crate::link::hoist_consts::run_partition_scoped(
                    &mut hoist_rows,
                    opts,
                    fat_str,
                    &reserved_names,
                );
                retry_lowered = from_hoist_rows(hoist_rows, &was_verified, true);
                insert_partition_hoist_items(
                    synth_items,
                    self.table,
                    self.defined,
                    self.live,
                    &mut synthesized_names,
                    &mut added_items,
                );
            }
            if opts.is_optimized() {
                if let Some(names) = self.bigint_names {
                    hoist_bigints_in_lowered(&mut retry_lowered, names, false);
                }
            }
            for row in &mut retry_lowered {
                if let Ok(lowering) = &mut row.result {
                    if !lowering.bigints.is_empty() {
                        let _ = lowering.decl.edit_mut();
                        let list: Vec<String> = lowering.bigints.iter().cloned().collect();
                        self.all_bigints.extend(list.iter().cloned());
                        if self.cache_enabled {
                            bigints_by_item.insert(row.name.clone(), list);
                        }
                    } else if self.cache_enabled {
                        bigints_by_item.remove(&row.name);
                    }
                }
            }
            if let Some(names) = self.bigint_names {
                if !self.all_bigints.is_empty() {
                    for constant in names.support(opts).into_iter().chain(
                        self.all_bigints
                            .iter()
                            .filter_map(|digits| names.item(digits, opts)),
                    ) {
                        self.defined.insert(constant.name.clone());
                        self.live.insert(constant.name.clone());
                        if let std::collections::btree_map::Entry::Vacant(slot) =
                            self.table.entry(constant.name.clone())
                        {
                            slot.insert(constant);
                            added_items = true;
                        }
                    }
                }
            }
            let late_spill_names: Vec<JsName> = (1..=rolled.max_spills)
                .map(|r| JsName::new(format!("{}{r}", self.spill_prefix)))
                .collect();
            let late_sentinel_err: Option<&str> = rolled
                .any_sentinel_err
                .then_some(self.sentinel_err.as_str());
            let retry_verify_cfg = crate::opt::witness::enabled().then(|| {
                let mut known_globals: BTreeSet<&str> =
                    self.defined.iter().map(JsName::as_str).collect();
                for spill in &late_spill_names {
                    known_globals.insert(spill.as_str());
                }
                if let Some(se) = late_sentinel_err {
                    known_globals.insert(se);
                }
                crate::lower::js::verify_ast::VerifyConfig {
                    spills: &late_spill_names,
                    spills_exact: true,
                    sentinel_err: late_sentinel_err,
                    known_globals,
                }
            });
            let retry_apply_ctx = ApplyCtx {
                defined: self.defined,
                live: self.live,
                opts,
                fat_str_opt: &fat_str_opt,
                plain_box_only: self.plain_box_only,
                verify_cfg: retry_verify_cfg.as_ref(),
            };
            let mut replacement_commits: BTreeMap<JsName, ThinLtoPreparedCommit> = retry_lowered
                .into_iter()
                .map(|row| {
                    let prepared = self.prepare_one_row(
                        row,
                        &retry_apply_ctx,
                        recursive_fns.as_ref(),
                        needs_telemetry,
                    );
                    (prepared.commit.name.clone(), prepared)
                })
                .collect();
            for entry in &mut ordered_commits {
                if let Some(replacement) = replacement_commits.remove(&entry.commit.name) {
                    *entry = replacement;
                }
            }
            ordered_commits.extend(replacement_commits.into_values());
        }

        InstallableBatch {
            ordered_commits,
            hoisted_consts_by_item,
            added_items,
            synthesized_names,
            bigints_by_item,
        }
    }
}

impl InstallableBatch {
    fn install(
        self,
        cx: &mut ThinLtoBatchCx<'_>,
    ) -> crate::link::thin_lto::stage2::ThinLtoLowerBatchOutput {
        use crate::link::thin_lto::stage2::{PartitionAbiSummary, ThinLtoLowerBatchOutput};

        let Self {
            ordered_commits,
            hoisted_consts_by_item,
            mut added_items,
            mut synthesized_names,
            bigints_by_item,
        } = self;

        crate::profile::time("thin_lto.phase_c.commit", || {
            let mut all_surviving_clones: BTreeSet<JsName> = BTreeSet::new();
            let mut part_abi_summary: BTreeMap<PartIdx, PartitionAbiSummary> = BTreeMap::new();
            for group in &cx.miss_groups {
                for clone in group.abi.clones() {
                    all_surviving_clones.insert(clone.clone());
                    synthesized_names.insert(clone.clone());
                    added_items = true;
                }
                if let Some(part_idx) = group.kind.part_idx() {
                    let plan = group.abi.plan();
                    part_abi_summary.insert(
                        part_idx,
                        PartitionAbiSummary {
                            spills_used: plan.map_or(0, AbiPlan::registers),
                            uses_sentinel_err: plan.is_some_and(AbiPlan::uses_sentinel_err),
                            abi_clones: group.abi.clones().to_vec(),
                        },
                    );
                }
            }

            let mut sink = ThinLtoCommitSink {
                miss_set: &cx.miss_set,
                all_surviving_clones: &all_surviving_clones,
                bigints_by_item,
                cached_items: BTreeMap::new(),
                lex_facts: BTreeMap::new(),
                outcomes: BTreeMap::new(),
                declined_items: BTreeSet::new(),
                item_witnesses: BTreeMap::new(),
            };
            let unaudited_post_o: BTreeSet<JsName> = ordered_commits
                .iter()
                .filter_map(|c| {
                    matches!(c.commit.action, CommitAction::Declined(_))
                        .then_some(&c.commit.name)
                        .filter(|name| !cx.is_post_o_audited(name))
                        .cloned()
                })
                .collect();
            super::commit::commit_prepared_items_with_post_o_filter(
                cx.dcx,
                cx.table,
                ordered_commits.into_iter().map(|c| (c.commit, c.extra)),
                &mut sink,
                Some(cx.env.opts),
                |name| unaudited_post_o.contains(name),
            );

            if !cx.soa.is_empty() {
                let all_soa_helpers_vec = cx.soa.all_helper_names();
                let mut all_soa_helpers_fast: LookupSet<&str> =
                    LookupSet::with_capacity(all_soa_helpers_vec.len());
                for name in &all_soa_helpers_vec {
                    all_soa_helpers_fast.insert(name.as_str());
                }
                let mut referenced: BTreeSet<JsName> = BTreeSet::new();
                for item in cx.table.values() {
                    for r in &item.refs {
                        if all_soa_helpers_fast.contains(r.as_str()) {
                            referenced.insert(r.clone());
                        }
                    }
                }
                let existing: BTreeSet<JsName> = all_soa_helpers_vec
                    .into_iter()
                    .filter(|name| cx.table.contains_key(name))
                    .collect();
                let soa_helper_items =
                    crate::lower::js::soa::needed_helper_items(cx.soa, &referenced, &existing);
                for helper in soa_helper_items {
                    cx.defined.insert(helper.name.clone());
                    cx.live.insert(helper.name.clone());
                    synthesized_names.insert(helper.name.clone());
                    if let std::collections::btree_map::Entry::Vacant(slot) =
                        cx.table.entry(helper.name.clone())
                    {
                        slot.insert(helper);
                        added_items = true;
                    }
                }
            }

            let mut any_needs_box_sym_non_enum = false;
            for name in cx.miss_offered {
                let Some(item) = cx.table.get(name) else {
                    any_needs_box_sym_non_enum = true;
                    break;
                };
                if body_ref_needs_box_sym_non_enum(item.jir.body_ref(), item.jir.interns()) {
                    any_needs_box_sym_non_enum = true;
                    break;
                }
            }

            let abi_json = if cx.env.opts.needs_lane_telemetry() {
                AbiPlan::json_merged(
                    cx.miss_groups
                        .iter()
                        .map(|g| g.abi.plan().unwrap_or(&cx.empty_abi)),
                    true,
                )
            } else {
                None
            };

            ThinLtoLowerBatchOutput {
                cached_items: sink.cached_items,
                lex_facts: sink.lex_facts,
                outcomes: sink.outcomes,
                declined_items: sink.declined_items,
                synthesized_names,
                hoisted_consts_by_item,
                item_witnesses: sink.item_witnesses,
                part_abi_summary,
                abi_json,
                added_items,
                any_needs_box_sym_non_enum,
            }
        })
    }
}

fn lower_thin_lto_batch(
    input: crate::link::thin_lto::stage2::ThinLtoLowerBatchInput<'_>,
    ram_caches: Option<&crate::daemon::LinkCaches>,
) -> crate::link::thin_lto::stage2::ThinLtoLowerBatchOutput {
    let (mut cx, funcs) = ThinLtoBatchCx::new(input, ram_caches);
    let lowered = match cx.lower_initial(funcs) {
        AfterLower::Ready(batch) => batch,
        AfterLower::Retry(retry) => cx.resolve_lowering_retry(retry),
    };
    let synthesized = cx.synthesize_stage6(lowered);
    let installable = match cx.prepare_batch(synthesized) {
        AfterPrepare::Ready(batch) => batch,
        AfterPrepare::Retry(retry) => cx.resolve_preparation_retry(*retry),
    };
    installable.install(&mut cx)
}

#[cfg(test)]
mod host_box_reentrancy_tests {
    use super::*;
    use crate::jir::interns::Interns;
    use crate::jir::origin::{CallerLocation, OriginTable};
    use crate::jir::repr::{FuncBuilder, OpKind, RCallee, RTerm};
    use crate::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, DirectItemRef,
        DropGlue, FnBody, HostPayload, InlineHint, ItemId, Signature, StandardOperation, TypeId,
    };
    use crate::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
    use crate::lower::js::host_box::HostBoxStreamlineKey;
    use crate::lower::plan::NO_ORIGIN;
    use mires_object::item::{AllocatorProvider, ItemKind, LinkItem, LinkJir, Linkage};
    use mires_object::jir::summary::ItemSummary;

    fn mk_def(n: u64) -> DefinitionId {
        DefinitionId {
            crate_id: 1,
            local_hash: n,
        }
    }

    fn mk_item(n: u64) -> ItemId {
        ItemId {
            definition: mk_def(n),
            instantiation: u128::from(n),
        }
    }

    fn mk_ty(id: u128, kind: TypeKind) -> TypeDescriptor {
        let tid = TypeId(id);
        let layout = match &kind {
            TypeKind::Tuple(fields) if fields.is_empty() => {
                LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap())
            }
            _ => LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout,
            js: JsFacts::plain(tid),
        }
    }

    fn insert_fn(
        table: &mut BTreeMap<JsName, LinkItem>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
        name: &str,
        semantic: BodySemantic,
        path_str: crate::jir::interns::StrId,
        interns: Arc<Interns>,
        func: Func,
    ) {
        let js_name = JsName::new(name.to_owned());
        let body = Body::Function(FnBody {
            item: func.item,
            semantic,
            signature: func.sig.clone(),
            locals: Default::default(),
            blocks: Default::default(),
        });
        let vf = func
            .into_verified::<PreAbi>(&interns.types)
            .expect("valid test func")
            .into_abi_rewritten_unchanged();
        funcs.insert(js_name.clone(), Ok(vf));
        let item = LinkItem {
            name: js_name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::Internal,
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            synthesized: None,
            jir: LinkJir::from_decoded(
                ItemSummary::synthetic_available(js_name.clone(), None),
                body,
                OriginTable::empty(path_str),
                interns,
            ),
        };
        table.insert(js_name, item);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end interprocedural fixture covering direct, transitive, nested BoxRef, drop-glue, and opaque HostBox effects"
    )]
    fn host_box_reentrancy_and_noop_drop_glue_summaries_are_sound_and_precise() {
        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const CL_SAFE: TypeId = TypeId(3);
        const CL_MUT: TypeId = TypeId(4);
        const DROP_TY: TypeId = TypeId(5);

        let mut interns = Interns::new();
        interns.intern_type(mk_ty(1, TypeKind::Tuple(Vec::new())));
        interns.intern_type(mk_ty(
            2,
            TypeKind::Integer {
                signed: false,
                width: crate::jir::types::IntWidth::W32,
            },
        ));
        interns.intern_type(mk_ty(
            3,
            TypeKind::Closure {
                def: mk_def(30),
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
        ));
        interns.intern_type(mk_ty(
            4,
            TypeKind::Closure {
                def: mk_def(40),
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
        ));
        let mut drop_desc = mk_ty(5, TypeKind::Tuple(vec![U32]));
        drop_desc.layout.drop = mires_object::jir::types::DropKind::Own;
        interns.intern_type(drop_desc);
        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_boxmut = interns.intern_str("mires.host.boxmut");
        let s_marker = interns.intern_str("host_marker");
        let s_refcell_bm = interns.intern_str("refcell_borrow_mut");
        let s_inner_noop = interns.intern_str("drop_leaf_noop");
        let s_inner_real = interns.intern_str("drop_leaf_real");
        let s_path = interns.intern_str("test::item");
        let interns = Arc::new(interns);

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut repr = ReprOutcome::default();
        repr.noop_drop_glues
            .insert(JsName::new("drop_leaf_noop".to_owned()));

        let sig0 = Signature {
            abi: AbiSignature {
                parameters: 0,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: Vec::new(),
            result: UNIT,
        };

        // 1. Transitive no-op DropGlue calling only `drop_leaf_noop`.
        let mut b = FuncBuilder::new(mk_item(10), sig0.clone());
        let cell = b.cell(UNIT, true, NO_ORIGIN);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: crate::jir::repr::Root::Cell(cell),
                path: Vec::new(),
                glue: DropGlue::Direct(DirectItemRef {
                    item: mk_item(11),
                    link_name: s_inner_noop,
                }),
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "drop_composite_noop",
            BodySemantic::DropGlue {
                ty: DROP_TY,
                loop_bound: mires_object::jir::DropGlueLoop::General,
            },
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // 2. Non-noop DropGlue calling `drop_leaf_real` (unknown/real drop) -> must NOT enter noop set.
        let mut b = FuncBuilder::new(mk_item(12), sig0.clone());
        let cell = b.cell(UNIT, true, NO_ORIGIN);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: crate::jir::repr::Root::Cell(cell),
                path: Vec::new(),
                glue: DropGlue::Direct(DirectItemRef {
                    item: mk_item(13),
                    link_name: s_inner_real,
                }),
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "drop_composite_real",
            BodySemantic::DropGlue {
                ty: DROP_TY,
                loop_bound: mires_object::jir::DropGlueLoop::General,
            },
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // 3. Closure mutating RefCell (no HostBox, no opaque calls) -> BOTH SharedSafe AND MutSafe!
        let mut b = FuncBuilder::new(
            ItemId {
                definition: mk_def(30),
                instantiation: CL_SAFE.0,
            },
            sig0.clone(),
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(31),
                    link_name: s_refcell_bm,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "fn_mutates_refcell",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // 4. Closure calling `BoxMut` -> NEITHER SharedSafe NOR MutSafe.
        let mut b = FuncBuilder::new(
            ItemId {
                definition: mk_def(40),
                instantiation: CL_MUT.0,
            },
            sig0.clone(),
        );
        let c0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            U32,
            NO_ORIGIN,
        );
        let c1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            CL_SAFE,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(41),
                    link_name: s_marker,
                },
                args: vec![c0, c1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_boxmut,
                    def: mk_def(41),
                    helpers: Vec::new(),
                }),
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "fn_calls_boxmut",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // 5. Function calling nested `BoxRef` with `fn_mutates_refcell` -> SharedSafe, NOT MutSafe!
        let mut b = FuncBuilder::new(mk_item(50), sig0.clone());
        let c0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            U32,
            NO_ORIGIN,
        );
        let cl = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            CL_SAFE,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(51),
                    link_name: s_marker,
                },
                args: vec![c0, cl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_boxref,
                    def: mk_def(51),
                    helpers: Vec::new(),
                }),
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "fn_nested_boxref_safe",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // 6. Function calling nested `BoxRef` whose inner closure calls `BoxMut` -> OPAQUE!
        let mut b = FuncBuilder::new(mk_item(60), sig0);
        let c0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            U32,
            NO_ORIGIN,
        );
        let cl = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            CL_MUT,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(61),
                    link_name: s_marker,
                },
                args: vec![c0, cl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_boxref,
                    def: mk_def(61),
                    helpers: Vec::new(),
                }),
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "fn_nested_boxref_reenters_mut",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        let empty_groups: IndexVec<GroupIdx, Option<HeapPlan>> = IndexVec::new();
        let item_to_group = BTreeMap::new();
        let noop_glues = compute_thin_lto_noop_drop_glues(
            &table,
            &funcs,
            None,
            &repr,
            None,
            &crate::analysis::heap::DEFAULT_HEAP_PLAN,
            &item_to_group,
            &empty_groups,
        );
        assert!(noop_glues.contains("drop_composite_noop"));
        assert!(!noop_glues.contains("drop_composite_real"));

        let eff = compute_thin_lto_host_box_effects(
            &table,
            &funcs,
            &BTreeSet::new(),
            None,
            &repr,
            &noop_glues,
            &BTreeSet::new(),
            false,
        );
        assert_eq!(eff.get("fn_mutates_refcell"), Some(&HostBoxEffects::NONE));
        assert_eq!(
            eff.get("fn_nested_boxref_safe"),
            Some(&HostBoxEffects {
                may_shared_box: true,
                may_mut_or_opaque: false,
            })
        );
        assert!(eff["fn_calls_boxmut"].may_mut_or_opaque);
        assert!(
            eff["fn_nested_boxref_reenters_mut"].may_mut_or_opaque,
            "nested BoxRef calling BoxMut inside its closure MUST taint outer caller"
        );

        // Verify rollback filter removes both plain and `#hb:*` encoded keys for removed clones.
        let ro = Arc::new(BTreeSet::from([
            JsName::new("keep_fn".to_owned()),
            JsName::new("dead_clone".to_owned()),
            HostBoxStreamlineKey::SharedSafe.encode("keep_fn"),
            HostBoxStreamlineKey::MutSafe.encode("dead_clone"),
            HostBoxStreamlineKey::NoopDropGlue.encode("dead_clone"),
        ]));
        let removed = BTreeSet::from([JsName::new("dead_clone".to_owned())]);
        let filtered = filter_readonly_callees_after_rollback(Some(&ro), &removed).unwrap();
        assert!(filtered.contains("keep_fn"));
        assert!(HostBoxStreamlineKey::SharedSafe.contains(&filtered, "keep_fn"));
        assert!(!filtered.contains("dead_clone"));
        assert!(!HostBoxStreamlineKey::MutSafe.contains(&filtered, "dead_clone"));
        assert!(!HostBoxStreamlineKey::NoopDropGlue.contains(&filtered, "dead_clone"));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive abort vs unwind, custom panic hook, spoofed core, dyn Debug, and user diverging panic matrix"
    )]
    fn host_box_diverging_panic_callees_abort_vs_unwind_and_fail_closed() {
        const UNIT: TypeId = TypeId(1);
        const NEVER: TypeId = TypeId(2);
        const BOOL: TypeId = TypeId(3);
        const U32: TypeId = TypeId(4);
        const STR_TY: TypeId = TypeId(5);
        const STR_REF: TypeId = TypeId(6);
        const DYN_DEBUG: TypeId = TypeId(7);
        const DYN_DEBUG_REF: TypeId = TypeId(8);
        const CL_SAFE: TypeId = TypeId(9);
        const FN_PTR: TypeId = TypeId(10);
        const USER_ADT: TypeId = TypeId(11);
        const USER_ADT_REF: TypeId = TypeId(12);

        const AUTH_CORE_CRATE: u64 = 77;
        const SPOOF_CORE_CRATE: u64 = 88;
        const USER_CRATE: u64 = 1;

        let mk_crate_def = |crate_id: u64, h: u64| DefinitionId {
            crate_id,
            local_hash: h,
        };
        let mk_crate_item = |crate_id: u64, h: u64| ItemId {
            definition: mk_crate_def(crate_id, h),
            instantiation: u128::from(h),
        };

        let mut interns = Interns::new();
        interns.intern_type(mk_ty(1, TypeKind::Tuple(Vec::new())));
        interns.intern_type(mk_ty(2, TypeKind::Never));
        interns.intern_type(mk_ty(3, TypeKind::Bool));
        interns.intern_type(mk_ty(
            4,
            TypeKind::Integer {
                signed: false,
                width: crate::jir::types::IntWidth::W32,
            },
        ));
        interns.intern_type(mk_ty(5, TypeKind::Str));
        interns.intern_type(mk_ty(
            6,
            TypeKind::Reference {
                pointee: STR_TY,
                mutable: false,
            },
        ));
        interns.intern_type(mk_ty(
            7,
            TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    mk_crate_def(AUTH_CORE_CRATE, 700),
                )),
                auto: Vec::new(),
            },
        ));
        interns.intern_type(mk_ty(
            8,
            TypeKind::Reference {
                pointee: DYN_DEBUG,
                mutable: false,
            },
        ));
        interns.intern_type(mk_ty(
            9,
            TypeKind::Closure {
                def: mk_crate_def(USER_CRATE, 90),
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
        ));
        let fn_sig_id = interns.intern_sig(crate::jir::types::SigDescriptor {
            inputs: Vec::new(),
            output: UNIT,
            abi: crate::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns.intern_type(mk_ty(10, TypeKind::FnPtr { sig: fn_sig_id }));
        let s_user_adt = interns.intern_str("UserDebugType");
        interns.intern_type(mk_ty(
            11,
            TypeKind::Adt {
                def: mk_crate_def(USER_CRATE, 711),
                args: Vec::new(),
                abi: crate::jir::types::NominalAbi::Rust,
                boundary: crate::jir::types::PinnedBoundary::None,
                kind: crate::jir::types::AdtKind::Struct {
                    name: s_user_adt,
                    fields: Default::default(),
                    meta: Default::default(),
                },
            },
        ));
        interns.intern_type(mk_ty(
            12,
            TypeKind::Reference {
                pointee: USER_ADT,
                mutable: false,
            },
        ));

        let s_path = interns.intern_str("test::item");
        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_boxmut = interns.intern_str("mires.host.boxmut");
        let s_marker = interns.intern_str("host_marker");
        let s_panic_borrow = interns.intern_str("core_panic_already_mutably_borrowed");
        let s_spoof_panic = interns.intern_str("spoof_core_panic");
        let s_unwrap_failed = interns.intern_str("core_unwrap_failed");
        let s_assert_failed_user = interns.intern_str("core_assert_failed_user_adt");
        let s_core_zero_arg_user = interns.intern_str("core_zero_arg_calls_user_trait");
        let s_evicted_panic_impl = interns.intern_str("evicted_panic_impl");
        let s_rust_begin_unwind = interns.intern_str("rust_begin_unwind");
        let s_has_hook = interns.intern_str("std_has_custom_hook");
        let s_js_abort = interns.intern_str("js_abort");
        let s_js_panic_error = interns.intern_str("js_panic_error");
        let s_user_diverge_mut = interns.intern_str("user_diverge_mutates_host_box");
        let interns = Arc::new(interns);

        let mk_sig = |arguments: Vec<TypeId>, result: TypeId| Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments,
            result,
        };

        let insert_evicted_item = |table: &mut BTreeMap<JsName, LinkItem>,
                                   name: &str,
                                   crate_name: &str,
                                   item_id: ItemId,
                                   semantic: BodySemantic,
                                   sig: Signature,
                                   refs: Vec<&str>| {
            let js_name = JsName::new(name.to_owned());
            let body = Body::Function(FnBody {
                item: item_id,
                semantic,
                signature: sig,
                locals: Default::default(),
                blocks: Default::default(),
            });
            table.insert(
                js_name.clone(),
                LinkItem {
                    name: js_name.clone(),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: refs
                        .into_iter()
                        .map(|s| JsName::new(s.to_owned()))
                        .collect(),
                    zombies: Vec::new(),
                    linkage: Linkage::Internal,
                    debug_path: name.to_owned(),
                    crate_name: crate_name.to_owned(),
                    map: Default::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: AllocatorProvider::Default,
                    synthesized: None,
                    jir: LinkJir::from_decoded(
                        ItemSummary::synthetic_available(js_name, None),
                        body,
                        OriginTable::empty(s_path),
                        Arc::clone(&interns),
                    ),
                },
            );
        };

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let repr = ReprOutcome::default();

        // Anchor authentic `core` crate ID via a rustc-tagged `core` standard op (`StrLen`).
        insert_evicted_item(
            &mut table,
            "core_str_len_anchor",
            "core",
            mk_crate_item(AUTH_CORE_CRATE, 1),
            BodySemantic::Standard(StandardOperation::StrLen),
            mk_sig(vec![STR_REF], U32),
            vec![],
        );

        // Authenticated evicted `core` panic helper taking only `&str` -> `!`.
        insert_evicted_item(
            &mut table,
            "core_panic_already_mutably_borrowed",
            "core",
            mk_crate_item(AUTH_CORE_CRATE, 2),
            BodySemantic::Ordinary,
            mk_sig(vec![STR_REF], NEVER),
            vec!["rust_begin_unwind"],
        );

        // Spoofed `--crate-name core` (unauthenticated crate_id = 88) -> `!` MUST fail closed!
        insert_evicted_item(
            &mut table,
            "spoof_core_panic",
            "core",
            mk_crate_item(SPOOF_CORE_CRATE, 3),
            BodySemantic::Ordinary,
            mk_sig(vec![STR_REF], NEVER),
            vec![],
        );

        // Authenticated `core` `unwrap_failed(&str, &dyn Debug) -> !` (evicted) MUST fail closed
        // because `&dyn Debug` could invoke a user `Debug::fmt` that mutates `HostBox`.
        insert_evicted_item(
            &mut table,
            "core_unwrap_failed",
            "core",
            mk_crate_item(AUTH_CORE_CRATE, 4),
            BodySemantic::Ordinary,
            mk_sig(vec![STR_REF, DYN_DEBUG_REF], NEVER),
            vec!["rust_begin_unwind"],
        );

        // Authenticated `core` `assert_failed::<UserDebugType>(&UserDebugType) -> !` (evicted)
        // MUST fail closed because user ADTs can implement `Debug` mutating `HostBox`.
        insert_evicted_item(
            &mut table,
            "core_assert_failed_user_adt",
            "core",
            mk_crate_item(AUTH_CORE_CRATE, 21),
            BodySemantic::Ordinary,
            mk_sig(vec![USER_ADT_REF], NEVER),
            vec!["rust_begin_unwind"],
        );

        // Authenticated `core` 0-arg generic `-> !` whose SSA calls a user trait impl that mutates
        // `HostBox` MUST fail closed.
        let mut b = FuncBuilder::new(mk_crate_item(AUTH_CORE_CRATE, 22), mk_sig(vec![], NEVER));
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_crate_item(USER_CRATE, 16),
                    link_name: s_user_diverge_mut,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        insert_fn(
            &mut table,
            &mut funcs,
            "core_zero_arg_calls_user_trait",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // Evicted pure abort-only `PanicImpl` with empty refs.
        insert_evicted_item(
            &mut table,
            "evicted_panic_impl",
            "std",
            mk_crate_item(USER_CRATE, 5),
            BodySemantic::PanicImpl,
            mk_sig(vec![], NEVER),
            vec![],
        );

        // `std_has_custom_hook`: `StandardOperation::PanicHasCustomHook`.
        let mut b = FuncBuilder::new(mk_crate_item(USER_CRATE, 6), mk_sig(vec![], BOOL));
        let f_const = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: crate::jir::types::IntWidth::W8,
            }),
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(f_const)));
        insert_fn(
            &mut table,
            &mut funcs,
            "std_has_custom_hook",
            BodySemantic::Standard(StandardOperation::PanicHasCustomHook),
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // `rust_begin_unwind` (`BodySemantic::PanicImpl` in SSA): branches on `has_custom_hook()`.
        // When `true`, invokes an opaque `RCallee::Indirect` hook; when `false`, calls `js_abort`.
        let mut b = FuncBuilder::new(mk_crate_item(USER_CRATE, 7), mk_sig(vec![FN_PTR], NEVER));
        let p_hook_fn = b.param(FN_PTR, NO_ORIGIN);
        let bb_hook = b.block();
        let bb_abort = b.block();
        let has_hook = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_crate_item(USER_CRATE, 6),
                    link_name: s_has_hook,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::PanicHasCustomHook),
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: has_hook,
                scrut_ty: BOOL,
                cases: vec![crate::jir::repr::SwitchCase {
                    value: 0,
                    target: crate::jir::repr::BlockTarget {
                        block: bb_abort,
                        args: vec![],
                    },
                }],
                default: crate::jir::repr::BlockTarget {
                    block: bb_hook,
                    args: vec![],
                },
            },
        );
        b.effect(
            bb_hook,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: p_hook_fn,
                    signature: FN_PTR,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(bb_hook, RTerm::Unreachable);
        b.effect(
            bb_abort,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: s_js_abort,
                    sysroot: true,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(bb_abort, RTerm::Unreachable);
        insert_fn(
            &mut table,
            &mut funcs,
            "rust_begin_unwind",
            BodySemantic::PanicImpl,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // Safe nested closure for `BoxRef`.
        let mut b = FuncBuilder::new(
            ItemId {
                definition: mk_crate_def(USER_CRATE, 90),
                instantiation: CL_SAFE.0,
            },
            mk_sig(vec![], UNIT),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "cl_pure",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // Caller 1: calls `core_panic_already_mutably_borrowed` -> SAFE under abort, OPAQUE under unwind/hook.
        let mut b = FuncBuilder::new(mk_crate_item(USER_CRATE, 10), mk_sig(vec![STR_REF], UNIT));
        let p_s = b.param(STR_REF, NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_crate_item(AUTH_CORE_CRATE, 2),
                    link_name: s_panic_borrow,
                },
                args: vec![p_s],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "fn_calls_core_panic",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // Caller 2: calls nested `BoxRef` + `core_panic_already_mutably_borrowed` -> SharedSafe under abort!
        let mut b = FuncBuilder::new(mk_crate_item(USER_CRATE, 11), mk_sig(vec![STR_REF], UNIT));
        let p_s = b.param(STR_REF, NO_ORIGIN);
        let c0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            U32,
            NO_ORIGIN,
        );
        let cl = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            CL_SAFE,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_crate_item(USER_CRATE, 111),
                    link_name: s_marker,
                },
                args: vec![c0, cl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_boxref,
                    def: mk_crate_def(USER_CRATE, 111),
                    helpers: Vec::new(),
                }),
            },
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_crate_item(AUTH_CORE_CRATE, 2),
                    link_name: s_panic_borrow,
                },
                args: vec![p_s],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "fn_nested_boxref_plus_core_panic",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // Caller 3: calls `rust_begin_unwind` via `RCallee::Foreign` -> SAFE under abort & no hook!
        let mut b = FuncBuilder::new(mk_crate_item(USER_CRATE, 12), mk_sig(vec![FN_PTR], UNIT));
        let p_fn = b.param(FN_PTR, NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: mk_crate_def(AUTH_CORE_CRATE, 405),
                    symbol: s_rust_begin_unwind,
                },
                args: vec![p_fn],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "fn_calls_foreign_panic_impl",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // Caller 4: calls evicted empty-refs `PanicImpl`.
        let mut b = FuncBuilder::new(mk_crate_item(USER_CRATE, 13), mk_sig(vec![], UNIT));
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_crate_item(USER_CRATE, 5),
                    link_name: s_evicted_panic_impl,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "fn_calls_evicted_panic_impl",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // Caller 5 (negative): calls spoofed `--crate-name core` `-> !` fn -> MUST fail closed.
        let mut b = FuncBuilder::new(mk_crate_item(USER_CRATE, 14), mk_sig(vec![STR_REF], UNIT));
        let p_s = b.param(STR_REF, NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_crate_item(SPOOF_CORE_CRATE, 3),
                    link_name: s_spoof_panic,
                },
                args: vec![p_s],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "fn_calls_spoof_core_panic",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // Caller 6 (negative): calls `unwrap_failed(&str, &dyn Debug) -> !` -> MUST fail closed.
        let mut b = FuncBuilder::new(
            mk_crate_item(USER_CRATE, 15),
            mk_sig(vec![STR_REF, DYN_DEBUG_REF], UNIT),
        );
        let p_s = b.param(STR_REF, NO_ORIGIN);
        let p_d = b.param(DYN_DEBUG_REF, NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_crate_item(AUTH_CORE_CRATE, 4),
                    link_name: s_unwrap_failed,
                },
                args: vec![p_s, p_d],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "fn_calls_unwrap_failed_dyn_debug",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // Caller 6b (negative): calls `core::assert_failed::<UserDebugType>(&UserDebugType) -> !`.
        let mut b = FuncBuilder::new(
            mk_crate_item(USER_CRATE, 23),
            mk_sig(vec![USER_ADT_REF], UNIT),
        );
        let p_u = b.param(USER_ADT_REF, NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_crate_item(AUTH_CORE_CRATE, 21),
                    link_name: s_assert_failed_user,
                },
                args: vec![p_u],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "fn_calls_core_assert_failed_user_adt",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // Caller 6c (negative): calls 0-arg `core` generic whose SSA calls user `HostBox`-mutating fn.
        let mut b = FuncBuilder::new(mk_crate_item(USER_CRATE, 24), mk_sig(vec![], UNIT));
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_crate_item(AUTH_CORE_CRATE, 22),
                    link_name: s_core_zero_arg_user,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "fn_calls_core_zero_arg_user_trait",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // Caller 7 (negative): user `-> !` function that mutates `HostBox` before aborting.
        let mut b = FuncBuilder::new(mk_crate_item(USER_CRATE, 16), mk_sig(vec![], NEVER));
        let c0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            U32,
            NO_ORIGIN,
        );
        let cl = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            CL_SAFE,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_crate_item(USER_CRATE, 161),
                    link_name: s_marker,
                },
                args: vec![c0, cl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_boxmut,
                    def: mk_crate_def(USER_CRATE, 161),
                    helpers: Vec::new(),
                }),
            },
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: s_js_abort,
                    sysroot: true,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        insert_fn(
            &mut table,
            &mut funcs,
            "user_diverge_mutates_host_box",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        let mut b = FuncBuilder::new(mk_crate_item(USER_CRATE, 17), mk_sig(vec![], UNIT));
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_crate_item(USER_CRATE, 16),
                    link_name: s_user_diverge_mut,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "fn_calls_user_diverge_mut",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // Caller 8: direct `js_panic_error` runtime call (safe only when `!track_panic_unwind`).
        let mut b = FuncBuilder::new(mk_crate_item(USER_CRATE, 18), mk_sig(vec![], UNIT));
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: s_js_panic_error,
                    sysroot: true,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "fn_calls_js_panic_error",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        let live_no_hook: BTreeSet<JsName> = table.keys().cloned().collect();

        // 1. `--panic abort` (`track_panic_unwind = false`), no custom panic hook.
        let eff_abort = compute_thin_lto_host_box_effects(
            &table,
            &funcs,
            &live_no_hook,
            None,
            &repr,
            &BTreeSet::new(),
            &BTreeSet::new(),
            false,
        );
        assert_eq!(
            eff_abort.get("fn_calls_core_panic"),
            Some(&HostBoxEffects::NONE),
            "authenticated core diverging panic helper MUST be HostBox-safe under panic=abort"
        );
        assert_eq!(
            eff_abort.get("fn_nested_boxref_plus_core_panic"),
            Some(&HostBoxEffects {
                may_shared_box: true,
                may_mut_or_opaque: false,
            }),
            "nested BoxRef + authenticated core diverging panic MUST remain SharedSafe under panic=abort"
        );
        assert_eq!(
            eff_abort.get("fn_calls_foreign_panic_impl"),
            Some(&HostBoxEffects::NONE),
            "RCallee::Foreign rust_begin_unwind with dead custom-hook branch MUST be HostBox-safe under panic=abort"
        );
        assert_eq!(
            eff_abort.get("fn_calls_evicted_panic_impl"),
            Some(&HostBoxEffects::NONE),
            "evicted empty-refs PanicImpl MUST be HostBox-safe under panic=abort"
        );
        assert!(
            eff_abort["fn_calls_spoof_core_panic"].may_mut_or_opaque,
            "SOUNDNESS: unauthenticated spoofed `--crate-name core` diverging fn MUST fail closed"
        );
        assert!(
            eff_abort["fn_calls_unwrap_failed_dyn_debug"].may_mut_or_opaque,
            "SOUNDNESS: evicted core diverging fn carrying &dyn Debug MUST fail closed"
        );
        assert!(
            eff_abort["fn_calls_core_assert_failed_user_adt"].may_mut_or_opaque,
            "SOUNDNESS: core diverging fn taking user ADT (&UserDebugType) MUST fail closed"
        );
        assert!(
            eff_abort["fn_calls_core_zero_arg_user_trait"].may_mut_or_opaque,
            "SOUNDNESS: 0-arg core diverging fn whose SSA calls user HostBox-mutating fn MUST fail closed"
        );
        assert!(
            eff_abort["fn_calls_user_diverge_mut"].may_mut_or_opaque,
            "SOUNDNESS: user -> ! function mutating HostBox before abort MUST fail closed"
        );

        // 2. `--panic unwind` (`track_panic_unwind = true`): ALL panic callees MUST fail closed!
        let eff_unwind = compute_thin_lto_host_box_effects(
            &table,
            &funcs,
            &live_no_hook,
            None,
            &repr,
            &BTreeSet::new(),
            &BTreeSet::new(),
            true,
        );
        assert!(
            eff_unwind["fn_calls_core_panic"].may_mut_or_opaque,
            "SOUNDNESS: --panic unwind MUST fail closed on core diverging panic callees"
        );
        assert!(
            eff_unwind["fn_nested_boxref_plus_core_panic"].may_mut_or_opaque,
            "SOUNDNESS: --panic unwind MUST fail closed on nested BoxRef + panic callee"
        );
        assert!(
            eff_unwind["fn_calls_evicted_panic_impl"].may_mut_or_opaque,
            "SOUNDNESS: --panic unwind MUST fail closed on evicted PanicImpl"
        );
        assert!(
            eff_unwind["fn_calls_js_panic_error"].may_mut_or_opaque,
            "SOUNDNESS: --panic unwind MUST fail closed on js_panic_error"
        );

        // 3. `--panic abort` WITH a live custom panic hook (`PanicHookInstall`) -> MUST fail closed!
        insert_evicted_item(
            &mut table,
            "std_set_panic_hook",
            "std",
            mk_crate_item(USER_CRATE, 19),
            BodySemantic::Standard(StandardOperation::PanicHookInstall),
            mk_sig(vec![], UNIT),
            vec![],
        );
        let live_with_hook: BTreeSet<JsName> = table.keys().cloned().collect();
        let eff_hook = compute_thin_lto_host_box_effects(
            &table,
            &funcs,
            &live_with_hook,
            None,
            &repr,
            &BTreeSet::new(),
            &BTreeSet::new(),
            false,
        );
        assert!(
            eff_hook["fn_calls_core_panic"].may_mut_or_opaque,
            "SOUNDNESS: custom panic hook installed MUST fail closed on core diverging panic callees"
        );
        assert!(
            eff_hook["fn_calls_foreign_panic_impl"].may_mut_or_opaque,
            "SOUNDNESS: custom panic hook installed MUST keep panic_handler hook branch live and fail closed"
        );
        assert!(
            eff_hook["fn_calls_evicted_panic_impl"].may_mut_or_opaque,
            "SOUNDNESS: custom panic hook installed MUST fail closed on evicted PanicImpl"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests NativeBody BTreeMap::insert/remove with arguments.length/$sn/$se plus fail-closed callee and comparator negatives"
    )]
    fn host_box_native_body_arguments_and_sentinel_none_are_sound_and_precise() {
        use crate::plan::native_types::NativeBody;
        use mires_jsast::jsast::{self, ArgOrElem, BinOp, Expr, Stmt};

        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const CL_SAFE: TypeId = TypeId(3);

        let mut interns = Interns::new();
        interns.intern_type(mk_ty(1, TypeKind::Tuple(Vec::new())));
        interns.intern_type(mk_ty(
            2,
            TypeKind::Integer {
                signed: false,
                width: crate::jir::types::IntWidth::W32,
            },
        ));
        interns.intern_type(mk_ty(
            3,
            TypeKind::Closure {
                def: mk_def(90),
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
        ));
        let s_path = interns.intern_str("test::native_body");
        let s_boxmut = interns.intern_str("mires.host.boxmut");
        let s_marker = interns.intern_str("host_marker");
        let s_bt_insert = interns.intern_str("native_bt_insert");
        let s_bt_remove = interns.intern_str("native_bt_remove");
        let s_bt_bad_call_args = interns.intern_str("native_bt_calls_arguments");
        let s_bt_bad_call_sn = interns.intern_str("native_bt_calls_sn");
        let s_bt_bad_cmp = interns.intern_str("native_bt_mutating_cmp");
        let s_bt_shadowed_er = interns.intern_str("native_bt_shadowed_er");
        let interns = Arc::new(interns);

        let mk_sig = |arguments: Vec<TypeId>, result: TypeId| Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments,
            result,
        };

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut repr = ReprOutcome::default();

        // Comparator helper that mutates a `HostBox`.
        let mut b = FuncBuilder::new(mk_item(10), mk_sig(vec![], UNIT));
        let c0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            U32,
            NO_ORIGIN,
        );
        let cl = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            CL_SAFE,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(11),
                    link_name: s_marker,
                },
                args: vec![c0, cl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_boxmut,
                    def: mk_def(11),
                    helpers: Vec::new(),
                }),
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "cmp_mutates_box",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // User function colliding with `$er` that mutates a `HostBox`: referencing `$er` when
        // shadowed in `table` MUST fail closed rather than treating it as an immutable sentinel.
        let mut b = FuncBuilder::new(mk_item(12), mk_sig(vec![], UNIT));
        let c1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            U32,
            NO_ORIGIN,
        );
        let cl1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            CL_SAFE,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(13),
                    link_name: s_marker,
                },
                args: vec![c1, cl1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_boxmut,
                    def: mk_def(13),
                    helpers: Vec::new(),
                }),
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        insert_fn(
            &mut table,
            &mut funcs,
            "$er",
            BodySemantic::Ordinary,
            s_path,
            Arc::clone(&interns),
            b.finish(),
        );

        // Positive 1: `NativeBody` matching `BTreeMap::insert` using `arguments.length` + `$sn`.
        repr.bodies.insert(
            JsName::from("native_bt_insert"),
            NativeBody {
                parameters: vec!["a".into(), "b".into(), "c".into()],
                statements: vec![
                    Stmt::Let(
                        "d".into(),
                        Some(Expr::Call(
                            Box::new(Expr::Member(Box::new(jsast::id("__rt")), "bt_set".into())),
                            vec![
                                ArgOrElem::Value(jsast::id("a")),
                                ArgOrElem::Value(jsast::id("b")),
                                ArgOrElem::Value(jsast::id("c")),
                                ArgOrElem::Value(Expr::Null),
                            ],
                        )),
                    ),
                    Stmt::If(
                        Expr::Binary(
                            BinOp::Gt,
                            Box::new(Expr::Member(
                                Box::new(jsast::id("arguments")),
                                "length".into(),
                            )),
                            Box::new(Expr::Num(3.0)),
                        ),
                        vec![Stmt::Return(None)],
                        None,
                    ),
                    Stmt::Return(Some(Expr::Cond(
                        Box::new(Expr::Binary(
                            BinOp::StrictEq,
                            Box::new(jsast::id("d")),
                            Box::new(jsast::id("undefined")),
                        )),
                        Box::new(jsast::id("$sn")),
                        Box::new(jsast::id("d")),
                    ))),
                ],
            },
        );

        // Positive 2: `NativeBody` matching `BTreeMap::remove` referencing `$se`.
        repr.bodies.insert(
            JsName::from("native_bt_remove"),
            NativeBody {
                parameters: vec!["a".into(), "b".into()],
                statements: vec![
                    Stmt::Let(
                        "d".into(),
                        Some(Expr::Call(
                            Box::new(Expr::Member(Box::new(jsast::id("__rt")), "bt_del".into())),
                            vec![
                                ArgOrElem::Value(jsast::id("a")),
                                ArgOrElem::Value(jsast::id("b")),
                                ArgOrElem::Value(Expr::Null),
                            ],
                        )),
                    ),
                    Stmt::Return(Some(Expr::Cond(
                        Box::new(Expr::Binary(
                            BinOp::StrictEq,
                            Box::new(jsast::id("d")),
                            Box::new(jsast::id("undefined")),
                        )),
                        Box::new(jsast::id("$se")),
                        Box::new(jsast::id("d")),
                    ))),
                ],
            },
        );

        // Negative 1: `NativeBody` invoking `arguments()` as a callee MUST fail closed.
        repr.bodies.insert(
            JsName::from("native_bt_calls_arguments"),
            NativeBody {
                parameters: vec![],
                statements: vec![Stmt::ExprStmt(Expr::Call(
                    Box::new(jsast::id("arguments")),
                    vec![],
                ))],
            },
        );

        // Negative 2: `NativeBody` invoking `$sn()` as a callee MUST fail closed.
        repr.bodies.insert(
            JsName::from("native_bt_calls_sn"),
            NativeBody {
                parameters: vec![],
                statements: vec![Stmt::ExprStmt(Expr::Call(
                    Box::new(jsast::id("$sn")),
                    vec![],
                ))],
            },
        );

        // Negative 3: `NativeBody` passing `cmp_mutates_box` to `__rt.bt_set` MUST propagate OPAQUE.
        repr.bodies.insert(
            JsName::from("native_bt_mutating_cmp"),
            NativeBody {
                parameters: vec!["a".into(), "b".into(), "c".into()],
                statements: vec![Stmt::Return(Some(Expr::Call(
                    Box::new(Expr::Member(Box::new(jsast::id("__rt")), "bt_set".into())),
                    vec![
                        ArgOrElem::Value(jsast::id("a")),
                        ArgOrElem::Value(jsast::id("b")),
                        ArgOrElem::Value(jsast::id("c")),
                        ArgOrElem::Value(jsast::id("cmp_mutates_box")),
                    ],
                )))],
            },
        );

        // Negative 4: `NativeBody` referencing `$er` when `$er` is shadowed by a user `ItemKind::Fn`
        // in `table` MUST propagate that user function's `HostBoxEffects::OPAQUE`.
        repr.bodies.insert(
            JsName::from("native_bt_shadowed_er"),
            NativeBody {
                parameters: vec![],
                statements: vec![Stmt::Return(Some(jsast::id("$er")))],
            },
        );

        // Wrapper callers invoking each NativeBody.
        for (idx, (caller_name, callee_sym)) in [
            ("caller_bt_insert", s_bt_insert),
            ("caller_bt_remove", s_bt_remove),
            ("caller_bt_bad_args", s_bt_bad_call_args),
            ("caller_bt_bad_sn", s_bt_bad_call_sn),
            ("caller_bt_bad_cmp", s_bt_bad_cmp),
            ("caller_bt_shadowed_er", s_bt_shadowed_er),
        ]
        .into_iter()
        .enumerate()
        {
            let mut b = FuncBuilder::new(mk_item(20 + idx as u64), mk_sig(vec![], UNIT));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(100 + idx as u64),
                        link_name: callee_sym,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            insert_fn(
                &mut table,
                &mut funcs,
                caller_name,
                BodySemantic::Ordinary,
                s_path,
                Arc::clone(&interns),
                b.finish(),
            );
        }

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let eff = compute_thin_lto_host_box_effects(
            &table,
            &funcs,
            &live,
            None,
            &repr,
            &BTreeSet::new(),
            &BTreeSet::new(),
            false,
        );
        assert_eq!(
            eff.get("caller_bt_insert"),
            Some(&HostBoxEffects::NONE),
            "NativeBody BTreeMap::insert with arguments.length and $sn MUST be HostBox-safe"
        );
        assert_eq!(
            eff.get("caller_bt_remove"),
            Some(&HostBoxEffects::NONE),
            "NativeBody BTreeMap::remove with $se MUST be HostBox-safe"
        );
        assert!(
            eff["caller_bt_bad_args"].may_mut_or_opaque,
            "SOUNDNESS: NativeBody invoking `arguments()` as a callee MUST fail closed"
        );
        assert!(
            eff["caller_bt_bad_sn"].may_mut_or_opaque,
            "SOUNDNESS: NativeBody invoking `$sn()` as a callee MUST fail closed"
        );
        assert!(
            eff["caller_bt_bad_cmp"].may_mut_or_opaque,
            "SOUNDNESS: NativeBody passing HostBox-mutating comparator MUST propagate OPAQUE"
        );
        assert!(
            eff["caller_bt_shadowed_er"].may_mut_or_opaque,
            "SOUNDNESS: sentinel ident shadowed by a user Fn item in table MUST fail closed"
        );
    }
}
