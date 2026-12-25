//! ThinLTO Stage 1/Stage 2 lowerer adapter and transactional miss-batch lowering.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use mires_object::index_vec::{Idx, IndexVec};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::analysis::heap::HeapPlan;
use crate::analysis::str_provenance::StrProvenancePlan;
use crate::diag::Sink;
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
    optimize_whole_program_post_dce, PostDceInput, PostDceOutcome,
};
use crate::opt::OptStats;
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::native_types::ReprOutcome;
use crate::plan::soa_vec::SoaPlan;

use super::fat_region::InstalledStrRegion;
use super::report::{LaneDisposition, LaneOutcome, LaneRun, OGroup, Passes};

use super::abi_screen::LocalAbiScreener;
use super::commit::{
    has_coalesce_uninit_threshold, prepare_apply, sort_lowered_by_work_weight, ApplyCtx,
    ApplyFlags, CommitAction, CommitItemMeta, CommitSink, DeclineSource, PreparedApply,
    PreparedCommit,
};
use super::indexes::build_thin_lto_indexes;
use super::monolithic::record_applied_passes;
use super::phase_c::{
    absorb_const_into_fat_str_opt, build_funcs, build_vtable_pic_index, from_hoist_rows,
    func_op_weight, lower_one_item, prepare_opt_func, to_hoist_rows, Ctx, LowerAllCx,
    LowerWorkItem, LoweredRow, OptFuncCx,
};
use super::stage6_synth::{
    collect_missing_enum_clone_refs, hoist_bigints_in_lowered, install_bigint_support_items,
    install_enum_clone_helpers, install_hoisted_const_refs, EnumClonePlans, SynthWorldMut,
};

pub(super) fn run_thin_lto_lane_with_cgu(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    cache_dir: Option<&std::path::Path>,
    cgu_map: &crate::link::partition::CguPartitionMap,
    caches: Option<&crate::daemon::LinkCaches>,
) -> (
    LaneRun,
    bool,
    BTreeMap<JsName, crate::link::partition::cache::ItemLexFacts>,
) {
    use crate::link::thin_lto::stage2::{
        run_thin_lto_with_cgu, ThinLtoItemOutcome, ThinLtoRunInput,
    };

    let _lane_scope = crate::profile::scope("lane.total");
    let runner = DriverThinLtoRunner;
    let res = run_thin_lto_with_cgu(
        table,
        ThinLtoRunInput {
            dcx,
            reachable,
            opts,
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
    )
}

struct DriverThinLtoRunner;

impl crate::link::thin_lto::stage2::ThinLtoLowerer for DriverThinLtoRunner {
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
        let screener = LocalAbiScreener::new(table, funcs, env.opts, candidate);
        let is_release_speed =
            env.opts.profile() == Some(mires_object::opts::Profile::ReleaseSpeed);
        crate::plan::physical_cost::evaluate_groups_local_for_profile(
            candidate,
            is_release_speed,
            |group_plan| screener.screen_local(group_plan),
        )
    }

    fn lower_miss_batch(
        &self,
        input: crate::link::thin_lto::stage2::ThinLtoLowerBatchInput<'_>,
    ) -> crate::link::thin_lto::stage2::ThinLtoLowerBatchOutput {
        lower_thin_lto_batch(input)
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
    if matches!(
        body_ref.semantic(),
        Some(
            mires_object::jir::semantic::BodySemantic::JsMarshalToJs
                | mires_object::jir::semantic::BodySemantic::JsExportOut
        )
    ) {
        return true;
    }
    match body_ref {
        crate::item::BodyRef::EvictedFn(header) => header.has_host_block_or_extern,
        crate::item::BodyRef::Decoded(body) => {
            crate::link::partition::body_needs_box_sym_non_enum(Some(body), interns)
        }
    }
}

fn compute_thin_lto_b1_effects(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    track_panic_unwind: bool,
) -> EffectsSummaries {
    let interns_map: BTreeMap<JsName, &crate::jir::Interns> = funcs
        .keys()
        .filter_map(|name| {
            table
                .get(name)
                .and_then(|item| item.jir.interns())
                .map(|interns| (name.clone(), interns))
        })
        .collect();
    let graph = crate::analysis::callgraph::build(funcs, &interns_map);
    let has_custom_allocator = table.values().any(|item| {
        matches!(
            item.allocator_provider,
            mires_object::item::AllocatorProvider::Custom
                | mires_object::item::AllocatorProvider::Conflict
        )
    });
    crate::analysis::effects::compute_with_options(
        funcs,
        &interns_map,
        &graph,
        crate::analysis::effects::EffectsOptions {
            has_custom_allocator,
            has_unwinding_panic: track_panic_unwind,
        },
    )
}

fn build_thin_lto_readonly_callees(
    effects: Option<&EffectsSummaries>,
    repr: &crate::plan::native_types::ReprOutcome,
    miss_groups: &IndexVec<GroupIdx, crate::link::thin_lto::stage2::ThinLtoMissGroup>,
) -> Option<Arc<BTreeSet<JsName>>> {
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
        for group in miss_groups {
            if let Some(plan) = group.abi.plan() {
                for (clone, source) in plan.clones() {
                    if set.contains(source) {
                        set.insert(clone.clone());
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
                .filter(|name| !removed_clones.contains(*name))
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

/// ThinLTO bounded B1 counterpart to [`prepare_bstr_ascii`], handling per-partition `AbiPlan`s
/// soundly (exact when <= 1 partition has private clones; fail-closed on clone/source interactions
/// when >= 2 partitions have private clones while preserving full `core::slice::*` & `slice_error_fail`).
fn prepare_bstr_ascii_thin_lto(
    lcx: &LowerAllCx<'_>,
    miss_groups: &IndexVec<GroupIdx, crate::link::thin_lto::stage2::ThinLtoMissGroup>,
    item_to_group: &BTreeMap<JsName, GroupIdx>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    opt_cx: &OptFuncCx<'_>,
    prepared_meta: &mut BTreeMap<JsName, (OptStats, Option<String>)>,
) -> crate::analysis::ascii::AsciiFacts {
    let item_is_fat = |name: &JsName| {
        let abi_plan = item_to_group
            .get(name)
            .and_then(|&g| miss_groups[g].abi.plan());
        lcx.str_region.is_fat(name, abi_plan)
    };
    let mut work: Vec<(JsName, VerifiedFunc<AbiRewritten>, &crate::jir::Interns)> = Vec::new();
    for name in lcx.names {
        if lcx.repr.bodies.contains_key(name) || item_is_fat(name) {
            continue;
        }
        let Some(item) = lcx.table.get(name) else {
            continue;
        };
        if item.jir.summary().is_none() || item.jir.body_ref().is_none() {
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if !funcs.get(name).is_some_and(Result::is_ok) {
            continue;
        }
        if let Some(Ok(func)) = funcs.remove(name) {
            work.push((name.clone(), func, interns));
        }
    }
    work.sort_by(|(a_name, a_func, _), (b_name, b_func, _)| {
        func_op_weight(b_func.as_func())
            .cmp(&func_op_weight(a_func.as_func()))
            .then_with(|| a_name.cmp(b_name))
    });
    let prepared = crate::par::map_owned(work, |(name, func, interns)| {
        let res = prepare_opt_func(&name, func, interns, opt_cx);
        (name, res)
    });
    for (name, res) in prepared {
        match res {
            Ok((func, opt_stats, opt_alloc)) => {
                funcs.insert(name.clone(), Ok(func));
                prepared_meta.insert(name, (opt_stats, opt_alloc));
            }
            Err(decline) => {
                funcs.insert(name, Err(decline));
            }
        }
    }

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
    let ascii_abi: &AbiPlan = match clones_plans.as_slice() {
        [] => lcx.plan,
        [single] => single,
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

    let live_funcs: BTreeMap<JsName, &Func> = funcs
        .iter()
        .filter_map(|(name, res)| {
            if lcx.repr.bodies.contains_key(name)
                || item_is_fat(name)
                || excluded_for_ascii.contains(name)
            {
                return None;
            }
            res.as_ref().ok().map(|f| (name.clone(), f.as_func()))
        })
        .collect();

    let mut ascii = crate::analysis::ascii::compute(
        &live_funcs,
        lcx.table,
        lcx.repr,
        ascii_abi,
        &roots,
        lcx.defined,
        lcx.live,
    );

    if let Some(fail_name) = &ascii.slice_error_fail {
        if let Some(Ok(vf)) = funcs.get(fail_name) {
            if miss_groups
                .iter()
                .filter_map(|g| g.abi.plan())
                .any(|plan| plan.call_signature(vf.item).is_some())
            {
                ascii.slice_error_fail = None;
            }
        }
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
                if ascii.slice_reverse.contains(&src_id) {
                    ascii.slice_reverse.insert(synth_id);
                }
                if ascii.slice_revswap.contains(&src_id) {
                    ascii.slice_revswap.insert(synth_id);
                }
                if ascii.slice_starts_with.contains(&src_id) {
                    ascii.slice_starts_with.insert(synth_id);
                }
                if ascii.slice_ends_with.contains(&src_id) {
                    ascii.slice_ends_with.insert(synth_id);
                }
            }
        }
    }
    ascii
}

struct ThinLtoPreparedExtra {
    cached_item: Option<Box<crate::link::partition::cache::CachedItem>>,
    lex_facts: Option<crate::link::partition::cache::ItemLexFacts>,
}

struct ThinLtoPreparedCommit {
    commit: PreparedCommit,
    extra: ThinLtoPreparedExtra,
}

struct LoweredBatch {
    lowered: Vec<LoweredRow>,
    max_spills: u32,
    any_sentinel_err: bool,
    readonly_callees: Option<Arc<BTreeSet<JsName>>>,
    post_dce_out: Option<PostDceOutcome>,
}

struct LoweringRetry {
    lowered: Vec<LoweredRow>,
    failed_groups: BTreeSet<GroupIdx>,
    readonly_callees: Option<Arc<BTreeSet<JsName>>>,
    post_dce_out: Option<PostDceOutcome>,
}

enum AfterLower {
    Ready(LoweredBatch),
    Retry(LoweringRetry),
}

struct SynthesizedBatch {
    lowered: Vec<LoweredRow>,
    max_spills: u32,
    any_sentinel_err: bool,
    readonly_callees: Option<Arc<BTreeSet<JsName>>>,
    post_dce_out: Option<PostDceOutcome>,
    hoisted_consts_by_item: BTreeMap<JsName, Vec<JsName>>,
    added_items: bool,
    synthesized_names: BTreeSet<JsName>,
    fat_str_opt: FatStrOptCtx,
    bigints_by_item: BTreeMap<JsName, Vec<String>>,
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
                    heap.set_identity_free_array_params(g.id_free_array_params.clone());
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

    fn lower_initial(
        &self,
        mut funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    ) -> AfterLower {
        crate::profile::time("thin_lto.phase_c.lower", || {
            let opts = self.env.opts;
            let whole_program_b1 = self.miss_mode.is_whole_program();
            let ctx = self.base_ctx();

            let bounds_facts = (whole_program_b1 && opts.is_optimized()).then(|| {
                crate::profile::time("thin_lto.phase_c.bounds", || {
                    crate::analysis::arena::analyze(
                        self.table,
                        &funcs,
                        &self.repr.bodies,
                        self.live,
                        opts,
                        self.env.heap,
                    )
                })
            });
            let effects = (whole_program_b1 && opts.is_optimized()).then(|| {
                crate::profile::time("thin_lto.phase_c.effects", || {
                    compute_thin_lto_b1_effects(self.table, &funcs, self.env.track_panic_unwind)
                })
            });
            let readonly_callees =
                build_thin_lto_readonly_callees(effects.as_ref(), self.repr, &self.miss_groups);
            let vtable_pics = (whole_program_b1
                && matches!(
                    opts.profile(),
                    Some(mires_object::opts::Profile::ReleaseSpeed)
                ))
            .then(|| build_vtable_pic_index(self.table, self.live));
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
            let mut prepared_meta: BTreeMap<JsName, (OptStats, Option<String>)> = BTreeMap::new();
            let ascii = (whole_program_b1
                && PassConfig::from_opts(opts).ascii_analysis()
                && self.str_region.has_non_fat_items())
            .then(|| {
                crate::profile::time("thin_lto.phase_c.ascii", || {
                    prepare_bstr_ascii_thin_lto(
                        &lcx,
                        &self.miss_groups,
                        &self.item_to_group,
                        &mut funcs,
                        &opt_cx,
                        &mut prepared_meta,
                    )
                })
            });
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
                    optimize_whole_program_post_dce(
                        &mut funcs,
                        PostDceInput {
                            table: self.table,
                            live: self.live,
                            items: ctx.items,
                            repr: self.repr,
                            str_region: self.str_region,
                            opts,
                            can_use_native_string: &can_use_native_string,
                        },
                    )
                })
            });
            let effective_ctx = post_dce_out
                .as_ref()
                .and_then(|o| o.updated_items.as_ref())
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
            work.sort_by(|a, b| {
                let weight = |w: &LowerWorkItem<'_>| {
                    w.func
                        .as_ref()
                        .and_then(|res| res.as_ref().ok())
                        .map_or(0, |f| func_op_weight(f.as_func()))
                };
                weight(b).cmp(&weight(a)).then_with(|| a.idx.cmp(&b.idx))
            });
            let erased_cast_facts = self.env.erased_cast_facts;
            let results = crate::par::map_owned(work, |item_work| {
                lower_one_item(
                    lcx_ref,
                    &opt_cx,
                    ascii.as_ref(),
                    readonly_callees.as_ref(),
                    erased_cast_facts,
                    item_work,
                )
            });

            let mut ordered: Vec<Option<LoweredRow>> = (0..total).map(|_| None).collect();
            let mut failed_groups: BTreeSet<GroupIdx> = BTreeSet::new();
            for (idx, row, item_retry) in results {
                if let Some(&g_idx) = self.item_to_group.get(&row.name) {
                    if self.miss_groups[g_idx].abi.is_speculative()
                        && (item_retry
                            || (row.result.is_err() && self.is_post_o_audited(&row.name)))
                    {
                        failed_groups.insert(g_idx);
                    }
                }
                ordered[idx] = Some(row);
            }
            let lowered: Vec<LoweredRow> = ordered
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
                })
            } else {
                AfterLower::Retry(LoweringRetry {
                    lowered,
                    failed_groups,
                    readonly_callees,
                    post_dce_out,
                })
            }
        })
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

        let noop = AbiPlan::default()
            .noop_witness()
            .expect("invariant: default AbiPlan is a no-op");
        let mut removed_clones: BTreeSet<JsName> = BTreeSet::new();
        let mut retry_map: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> =
            BTreeMap::new();
        for &g_idx in failed_groups {
            let group = &mut self.miss_groups[g_idx];
            let prev_abi = std::mem::replace(&mut group.abi, GroupAbi::Baseline);
            let GroupAbi::Speculative(spec) = prev_abi else {
                continue;
            };
            let crate::link::thin_lto::stage2::SpeculativeGroupAbi {
                clones,
                pre_abi_touched,
                pre_abi_windowed_chunk_slice_params,
                windowed_fallback_touched,
                ..
            } = *spec;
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
            let retry_ctx = post_dce_out
                .and_then(|o| o.updated_items.as_ref())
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
            lowered.retain(|row| !rolled.removed_clones.contains(&row.name));
        }
        if !rolled.retried_rows.is_empty() {
            let mut retried: BTreeMap<JsName, LoweredRow> = rolled
                .retried_rows
                .into_iter()
                .map(|row| (row.name.clone(), row))
                .collect();
            for row in &mut lowered {
                if let Some(replacement) = retried.remove(&row.name) {
                    *row = replacement;
                }
            }
        }
        LoweredBatch {
            lowered,
            max_spills: rolled.max_spills,
            any_sentinel_err: rolled.any_sentinel_err,
            readonly_callees: rolled.readonly_callees,
            post_dce_out,
        }
    }

    fn synthesize_stage6(&mut self, batch: LoweredBatch) -> SynthesizedBatch {
        let LoweredBatch {
            mut lowered,
            max_spills,
            any_sentinel_err,
            readonly_callees,
            post_dce_out,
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
                            if let Ok(lowering) = &row.result {
                                if !lowering.hoisted_consts.is_empty() {
                                    hoisted_consts_by_item.insert(
                                        row.name.clone(),
                                        lowering.hoisted_consts.keys().cloned().collect(),
                                    );
                                }
                            }
                        }
                    }

                    let clone_referenced = collect_missing_enum_clone_refs(&lowered, self.table);
                    let mut synth_world = SynthWorldMut {
                        table: self.table,
                        defined: self.defined,
                        live: self.live,
                        synthesized_names: Some(&mut synthesized_names),
                    };
                    added_items |= install_enum_clone_helpers(
                        &mut synth_world,
                        &mut lowered,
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
                            string_capacity_observed: Some(
                                self.env.heap.string_capacity_observed(),
                            ),
                        },
                    );

                    let mut const_refs: BTreeMap<JsName, jsast::Expr> = BTreeMap::new();
                    for row in &mut lowered {
                        if let Ok(lowering) = &mut row.result {
                            if !lowering.hoisted_consts.is_empty() {
                                for (const_name, expr) in
                                    std::mem::take(&mut lowering.hoisted_consts)
                                {
                                    const_refs.entry(const_name).or_insert(expr);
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
                            if let Ok(item) = &row.result {
                                absorb_const_into_fat_str_opt(
                                    item.decl.as_stmt(),
                                    &mut fat_str_opt,
                                );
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
                    added_items |= install_hoisted_const_refs(
                        self.table,
                        self.defined,
                        self.live,
                        &mut lowered,
                        const_refs,
                        es2018_target,
                        Some(&mut synthesized_names),
                    );
                    (hoisted_consts_by_item, fat_str_opt)
                },
            );

            crate::profile::time("thin_lto.stage6.hoist", || {
                if self.miss_mode.is_whole_program() {
                    if PassConfig::from_opts(opts).hoist_consts() {
                        let pre_hoist_keys: BTreeSet<JsName> = self.table.keys().cloned().collect();
                        let (mut hoist_rows, was_verified) =
                            to_hoist_rows(std::mem::take(&mut lowered));
                        let hoisted_any = crate::profile::time("thin_lto.hoist_consts", || {
                            crate::link::hoist_consts::run(
                                self.table,
                                &mut hoist_rows,
                                self.defined,
                                self.live,
                                opts,
                                fat_str,
                            )
                        });
                        lowered = from_hoist_rows(hoist_rows, &was_verified, true);
                        if hoisted_any {
                            added_items = true;
                        }
                        for name in self.table.keys() {
                            if !pre_hoist_keys.contains(name) {
                                synthesized_names.insert(name.clone());
                                added_items = true;
                            }
                        }
                    }
                } else if PassConfig::from_opts(opts).hoist_consts()
                    && !lowered.is_empty()
                    && !self.miss_groups.is_empty()
                {
                    crate::profile::time("thin_lto.hoist_consts", || {
                        let mut synth_world = SynthWorldMut {
                            table: self.table,
                            defined: self.defined,
                            live: self.live,
                            synthesized_names: Some(&mut synthesized_names),
                        };
                        run_thin_lto_partition_hoist_consts(
                            &mut synth_world,
                            &mut lowered,
                            &PartitionHoistScope {
                                num_groups: self.miss_groups.len(),
                                item_to_group: &self.item_to_group,
                                hit_hoist_synth_names: self.hit_hoist_synth_names,
                                opts,
                                fat_str,
                            },
                            &mut added_items,
                        );
                    });
                }
            });

            let bigints_by_item = crate::profile::time("thin_lto.stage6.bigint", || {
                if opts.is_optimized() {
                    if let Some(names) = self.bigint_names {
                        hoist_bigints_in_lowered(&mut lowered, names, true);
                    }
                }

                let mut bigints_by_item: BTreeMap<JsName, Vec<String>> = BTreeMap::new();
                for row in &mut lowered {
                    if let Ok(lowering) = &mut row.result {
                        if !lowering.bigints.is_empty() {
                            let _ = lowering.decl.edit_mut();
                            let list: Vec<String> = lowering.bigints.iter().cloned().collect();
                            self.all_bigints.extend(list.iter().cloned());
                            if self.cache_enabled {
                                bigints_by_item.insert(row.name.clone(), list);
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
            }
        })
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
            } = batch;
            let opts = self.env.opts;
            let needs_telemetry = opts.needs_lane_telemetry();
            let recursive_fns = crate::profile::time("thin_lto.prepare.recursive", || {
                self.compute_recursive_fns(&lowered)
            });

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

            let total = lowered.len();
            let work = crate::profile::time("thin_lto.prepare.sort_weight", || {
                sort_lowered_by_work_weight(lowered)
            });
            let prepare_view = self.prepare_view();
            let prepared = crate::profile::time("thin_lto.prepare.workers", || {
                crate::par::map_owned(work, |(idx, row)| {
                    (
                        idx,
                        prepare_view.prepare_one_row(
                            row,
                            &apply_ctx,
                            recursive_fns.as_ref(),
                            needs_telemetry,
                        ),
                    )
                })
            });
            let mut ordered: Vec<Option<ThinLtoPreparedCommit>> =
                (0..total).map(|_| None).collect();
            for (idx, commit) in prepared {
                ordered[idx] = Some(commit);
            }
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
        if !retry_lowered.is_empty() {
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
            if PassConfig::from_opts(opts).hoist_consts() {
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
                let all_soa_helpers: BTreeSet<JsName> =
                    cx.soa.all_helper_names().into_iter().collect();
                let mut referenced: BTreeSet<JsName> = BTreeSet::new();
                for item in cx.table.values() {
                    for r in &item.refs {
                        if all_soa_helpers.contains(r) {
                            referenced.insert(r.clone());
                        }
                    }
                }
                let existing: BTreeSet<JsName> = all_soa_helpers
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
) -> crate::link::thin_lto::stage2::ThinLtoLowerBatchOutput {
    let (mut cx, funcs) = ThinLtoBatchCx::new(input);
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
