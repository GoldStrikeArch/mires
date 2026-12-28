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
    install_enum_clone_helpers_with_collections, install_hoisted_const_refs, EnumClonePlans,
    SynthWorldMut,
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
) -> (LaneRun, bool) {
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

struct ThinLtoPreparedCommit {
    commit: PreparedCommit,
    cached_item: Option<Box<crate::link::partition::cache::CachedItem>>,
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
        use crate::link::partition::cache::{CachedItem, CachedZombie};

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
        let (action, cached_item) = match self.table.get(&name) {
            None => (CommitAction::Missing, None),
            Some(item) => match lowering_res {
                Err(decline) => (CommitAction::Declined(decline), None),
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
                            }))
                        } else {
                            None
                        };
                        (CommitAction::Applied(Box::new(ready)), cached_item)
                    }
                    Err((message, decline)) => (CommitAction::Refused { message, decline }, None),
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
            cached_item,
        }
    }
}

struct ThinLtoCommitSink<'a> {
    miss_set: &'a BTreeSet<JsName>,
    all_surviving_clones: &'a BTreeSet<JsName>,
    bigints_by_item: BTreeMap<JsName, Vec<String>>,
    cached_items: BTreeMap<JsName, crate::link::partition::cache::CachedItem>,
    outcomes: BTreeMap<JsName, crate::link::thin_lto::stage2::ThinLtoItemOutcome>,
    declined_items: BTreeSet<JsName>,
    item_witnesses: BTreeMap<JsName, (u32, u32)>,
}

impl CommitSink for ThinLtoCommitSink<'_> {
    type Extra = Option<Box<crate::link::partition::cache::CachedItem>>;

    fn on_applied(
        &mut self,
        meta: CommitItemMeta<Self::Extra>,
        ready: Box<PreparedApply>,
        item: &mut LinkItem,
    ) {
        let applied = ready.install(item);
        if let Some(mut cached) = meta.extra {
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
            let vtable_pics = (whole_program_b1
                && self.env.devirt_policy.allows_whole_program()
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
            let ascii =
                (whole_program_b1 && opts.is_optimized() && self.str_region.has_non_fat_items())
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
                    added_items |= install_enum_clone_helpers_with_collections(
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
                            heap: Some(self.env.heap),
                            string_capacity_observed: Some(
                                self.env.heap.string_capacity_observed(),
                            ),
                        },
                        Some(self.repr.committed_collections()),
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
                ordered_commits
                    .into_iter()
                    .map(|c| (c.commit, c.cached_item)),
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
                principal: Some(mk_crate_def(AUTH_CORE_CRATE, 700)),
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
