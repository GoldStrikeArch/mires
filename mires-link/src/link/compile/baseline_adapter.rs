//! Partitioned-baseline (unoptimized dev-cache) lowerer adapter and miss-batch execution.

use std::collections::{BTreeMap, BTreeSet};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::HeapPlan;
use crate::analysis::str_provenance::StrProvenancePlan;
use crate::diag::Sink;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{PreAbi, VerifiedFunc};
use crate::jsast;
use crate::lower::bstr::FatStrOptCtx;
use crate::lower::js::host::{DropGlueIndex, ItemIndex};
use crate::lower::js::unsize::VtableIndex;
use crate::lower::StrWireRepr;
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::flat_fields::FlatFieldsPlan;
use crate::plan::flat_i64_array::FlatI64ArrayPlan;
use crate::plan::native_types::ReprOutcome;
use crate::plan::pod_flat::PodFlatPlan;
use crate::plan::soa_vec::SoaPlan;

use super::fat_region::{B1Step, HeapSnapshot, InstalledStrRegion, LaneStrategy};
use super::report::{LaneDisposition, LaneOutcome, LaneRun, OGroup, Passes};

use super::commit::{
    commit_prepared_items, prepare_commits, CommitItemMeta, CommitSink, DeclineSource,
    PrepareCommitsCx, PreparedApply,
};
use super::indexes::{build_scoped_indexes_for_dev, refresh_index_entries_for_names};
use super::phase_c::{build_funcs, lower_all, Ctx, LowerAllCx, LoweredRow};
use super::stage6_synth::{
    collect_missing_enum_clone_refs, install_bigint_support_items, install_enum_clone_helpers,
    install_hoisted_const_refs, EnumClonePlans, SynthWorldMut,
};

#[cfg(test)]
pub(super) fn run_partitioned_baseline(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    cache_dir: &std::path::Path,
) -> LaneRun {
    let default_cgu = crate::link::partition::CguPartitionMap::default();
    run_partitioned_baseline_with_cgu(dcx, table, reachable, opts, cache_dir, &default_cgu, None).0
}

pub(super) fn run_partitioned_baseline_with_cgu(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    cache_dir: &std::path::Path,
    cgu_map: &crate::link::partition::CguPartitionMap,
    caches: Option<&crate::daemon::LinkCaches>,
) -> (
    LaneRun,
    BTreeMap<JsName, crate::link::partition::cache::ItemLexFacts>,
    BTreeMap<JsName, crate::jir::ItemId>,
) {
    let _lane_scope = crate::profile::scope("lane.total");
    let runner = DriverBaselineRunner;
    let res = crate::link::partition::run_baseline_with_cgu(
        table,
        crate::link::partition::BaselineRunInput {
            dcx,
            reachable,
            opts,
            cache_dir,
            cgu_map,
            caches,
        },
        &runner,
    );
    let mut outcomes = BTreeMap::new();
    for (name, outcome) in res.outcomes {
        let (class, disposition) = match outcome {
            crate::link::partition::BaselineItemOutcome::Applied {
                class,
                bytes_jir,
                refs_changed,
            } => (
                class,
                LaneDisposition::Jir {
                    bytes_jir,
                    bytes_min: 0,
                    refs_equal: !refs_changed,
                },
            ),
            crate::link::partition::BaselineItemOutcome::Declined {
                class,
                decline,
                refs_equal,
            } => (
                class,
                LaneDisposition::Declined {
                    decline,
                    refs_equal,
                },
            ),
        };
        outcomes.insert(
            name.clone(),
            LaneOutcome {
                name,
                class,
                disposition,
                alloc_json: None,
                js_alloc_json: None,
                host_args: Default::default(),
                slice_iterator_would_lower: 0,
                slice_iterator_final_emitted: 0,
            },
        );
    }
    let snapshot = HeapSnapshot::conservative_dev(res.fat_str);
    (
        LaneRun {
            outcomes,
            passes: Passes::default(),
            o: OGroup::default(),
            range_asserts: 0,
            range_comparisons: 0,
            witnesses_recorded: 0,
            witnesses_failed: 0,
            abi_json: AbiPlan::default().json(true),
            repr: None,
            plan_retries: 0,
            added_items: res.added_items,
            byte_views: snapshot.byte_views,
            heap: snapshot.heap,
            host_str_mode: super::report::LaneHostStrMode::Off,
            react_report: None,
        },
        res.lex_facts,
        res.root_item_ids,
    )
}

struct DriverBaselineRunner;

impl crate::link::partition::BaselineLowerer for DriverBaselineRunner {
    fn analyze_stage1_full(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        live: &BTreeSet<JsName>,
        offered_names: &[JsName],
        opts: &Opts,
    ) -> crate::link::partition::Stage1FullAnalysis {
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
        let mut funcs = build_funcs(table, offered_names, &phase_a_ctx);
        crate::opt::type_id_fold::fold_const_type_id_branches(table, live, &mut funcs);
        let empty_native_bodies = BTreeMap::new();
        let result = crate::analysis::str_provenance::analyze_plan_with_witnesses(
            table,
            &funcs,
            &empty_native_bodies,
            opts.roots(),
        );
        let (fat_str, trigger_funcs) = match result.plan {
            StrProvenancePlan::Primitive => (false, BTreeSet::new()),
            StrProvenancePlan::FatDecoupled { trigger_funcs }
            | StrProvenancePlan::FatObserved { trigger_funcs } => (true, trigger_funcs),
        };
        let track_panic_unwind =
            crate::opt::prune_invoke::program_uses_js_panic_error(table, &funcs);
        crate::link::partition::Stage1FullAnalysis {
            funcs,
            fat_str,
            trigger_funcs,
            str_prov_witnesses: result.witnesses,
            track_panic_unwind,
        }
    }

    fn probe_stage1_fat_str(
        &self,
        input: crate::link::partition::Stage1ProbeInput<'_>,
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
            let _ = crate::opt::type_id_fold::fold_const_type_id_branches_tracking(
                input.table,
                &probe_live,
                &mut funcs,
                any_probe_tid,
            );
        }
        crate::analysis::str_provenance::probe_fat_str_witness(
            input.table,
            &funcs,
            input.complete_candidates,
            input.opts.roots(),
            input.s2_core_and_alloc_ids,
        )
    }

    fn probe_item_meta_facts(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        names: &[JsName],
        opts: &Opts,
    ) -> BTreeMap<JsName, Option<crate::link::partition::ItemMetaFacts>> {
        let items = ItemIndex::new();
        let drop_glue = DropGlueIndex::new();
        let vtables = VtableIndex::new();
        let default_heap = HeapPlan::default();
        let ctx = Ctx {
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
        let funcs = build_funcs(table, names, &ctx);
        let mut out = BTreeMap::new();
        for (name, res) in funcs {
            let facts = res.ok().zip(table.get(&name)).and_then(|(func, item)| {
                item.jir.interns().map(|interns| {
                    crate::link::partition::compute_item_meta_facts(item, &func, interns)
                })
            });
            out.insert(name, facts);
        }
        out
    }

    fn lower_miss_batch(
        &self,
        input: crate::link::partition::MissBatchInput<'_>,
    ) -> crate::link::partition::MissBatchOutput {
        lower_partition_miss_batch(input)
    }
}

struct FastDevBatchCx<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    defined: &'a BTreeSet<JsName>,
    live: &'a BTreeSet<JsName>,
    miss_offered: &'a [JsName],
    opts: &'a Opts,
    plan: &'a crate::link::partition::BaselinePlan,
    items_idx: &'a ItemIndex,
    drop_glue_idx: &'a DropGlueIndex,
    pre_built_funcs: Option<&'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>>,
    need_type_id_fold: bool,
}

fn try_fast_dev_miss_batch(
    cx: &FastDevBatchCx<'_>,
) -> (
    Vec<(
        JsName,
        crate::lower::fast_dev::FastDevItem,
        crate::link::partition::ItemMetaFacts,
    )>,
    Vec<JsName>,
) {
    use crate::link::partition::{compute_fn_body_meta_facts, func_uses_type_id, ItemMetaFacts};
    use crate::lower::fast_dev::{try_lower_fn, FastDevInput, FastDevItem, FastDevOutcome};

    let FastDevBatchCx {
        table,
        defined,
        live,
        miss_offered,
        opts,
        plan,
        items_idx,
        drop_glue_idx,
        pre_built_funcs,
        need_type_id_fold,
    } = *cx;
    let allow_fast_dev =
        opts.use_fast_dev() && !opts.needs_lane_telemetry() && !crate::opt::witness::enabled();
    if !allow_fast_dev || miss_offered.is_empty() {
        return (Vec::new(), miss_offered.to_vec());
    }
    let results: Vec<Option<(FastDevItem, ItemMetaFacts)>> =
        crate::profile::time("lane.C.fast_dev", || {
            crate::par::map(miss_offered, |name| {
                let item = table.get(name)?;
                let body = item.jir.body()?.as_fn()?;
                let interns = item.jir.interns()?;
                if let Some(pre) = pre_built_funcs {
                    if let Some(Ok(func)) = pre.get(name) {
                        if func_uses_type_id(func, interns) {
                            return None;
                        }
                    }
                }
                let meta = compute_fn_body_meta_facts(item, body, interns);
                if meta.uses_type_id() || (need_type_id_fold && meta.has_zero_arg_bool_or_tid()) {
                    return None;
                }
                let FastDevOutcome::Emitted(fast_item) = try_lower_fn(&FastDevInput {
                    name,
                    body,
                    interns,
                    origins: item.jir.origins(),
                    table: &interns.types,
                    items: items_idx,
                    drop_glue: drop_glue_idx,
                    opts,
                    str_repr: StrWireRepr::from_fat(plan.fat_str),
                    track_panic_unwind: plan.track_panic_unwind,
                    link_table: table,
                }) else {
                    return None;
                };
                let refs_valid = fast_item.refs.iter().all(|r| {
                    let s = r.as_str();
                    if defined.contains(r) || crate::link::is_namer_name(s) {
                        live.contains(r)
                    } else {
                        s == crate::link::SHIM_NAMESPACE
                            || matches!(
                                s,
                                "Error"
                                    | "Object"
                                    | "Math"
                                    | "BigInt"
                                    | "Array"
                                    | "Number"
                                    | "Float32Array"
                                    | "Float64Array"
                                    | "Uint32Array"
                                    | "Int32Array"
                                    | "Uint8Array"
                                    | "globalThis"
                                    | "undefined"
                                    | "NaN"
                                    | "Infinity"
                            )
                    }
                });
                if !refs_valid {
                    return None;
                }
                Some((fast_item, meta))
            })
        });
    let mut fast_dev_hits = Vec::new();
    let mut fallback = Vec::new();
    for (name, res) in miss_offered.iter().zip(results) {
        match res {
            Some((fast_item, meta)) => fast_dev_hits.push((name.clone(), fast_item, meta)),
            None => fallback.push(name.clone()),
        }
    }
    (fast_dev_hits, fallback)
}

struct BaselineFallbackBuildCx<'a> {
    dcx: &'a Sink,
    live: &'a BTreeSet<JsName>,
    miss_set: &'a BTreeSet<JsName>,
    fallback_offered: &'a [JsName],
    opts: &'a Opts,
    plan: &'a crate::link::partition::BaselinePlan,
    heap_state: &'a HeapSnapshot,
    core_crate_ids: &'a BTreeSet<u64>,
    need_type_id_fold: bool,
}

fn build_baseline_fallback_funcs(
    table: &mut BTreeMap<JsName, LinkItem>,
    indexes: (&mut ItemIndex, &mut DropGlueIndex, &mut VtableIndex),
    pre_built_funcs: Option<BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>>,
    bcx: &BaselineFallbackBuildCx<'_>,
) -> BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> {
    use crate::link::partition::func_uses_type_id;

    let (items_idx, drop_glue_idx, vtables_idx) = indexes;
    let fallback_set: BTreeSet<JsName> = bcx.fallback_offered.iter().cloned().collect();
    let has_custom_allocator = crate::opt::tail_call::table_has_custom_allocator(table);

    if bcx.fallback_offered.is_empty() {
        return BTreeMap::new();
    }
    let mut funcs = if let Some(mut all_funcs) = pre_built_funcs {
        all_funcs.retain(|name, _| bcx.miss_set.contains(name));
        let mut empty_repr = BTreeMap::new();
        let drop_stats = crate::opt::tail_call::eliminate_recursive_drop_glue(
            table,
            &mut all_funcs,
            &mut empty_repr,
            Some(&fallback_set),
            crate::opt::tail_call::DropGlueTcoOptions {
                has_custom_allocator,
                allow_cross_universe: false,
            },
        );
        if !drop_stats.new_callees.is_empty() {
            let extra: Vec<JsName> = drop_stats.new_callees.into_iter().collect();
            refresh_index_entries_for_names(
                table,
                &extra,
                bcx.core_crate_ids,
                items_idx,
                drop_glue_idx,
                vtables_idx,
            );
        }
        all_funcs.retain(|name, _| fallback_set.contains(name));
        all_funcs
    } else {
        let mut built = {
            let build_ctx = Ctx {
                opts: bcx.opts,
                items: items_idx,
                drop_glue: drop_glue_idx,
                vec_oob_asserts: crate::lower::js::host::EMPTY_VEC_OOB_ASSERTS,
                vtables: vtables_idx,
                byte_views: bcx.heap_state.byte_views,
                heap: &bcx.heap_state.heap,
                fat_str: bcx.plan.fat_str,
                track_panic_unwind: bcx.plan.track_panic_unwind,
            };
            build_funcs(table, bcx.fallback_offered, &build_ctx)
        };
        let any_miss_type_id = built.iter().any(|(name, res)| {
            res.as_ref()
                .ok()
                .zip(table.get(name).and_then(|it| it.jir.interns()))
                .is_some_and(|(func, interns)| func_uses_type_id(func, interns))
        });
        if bcx.need_type_id_fold || any_miss_type_id {
            let helper_names =
                crate::link::partition::collect_zero_arg_callees(table, bcx.fallback_offered);
            let mut extra_to_decode = Vec::new();
            for h in &helper_names {
                if !built.contains_key(h) && table.get(h).is_some_and(|it| it.jir.body().is_none())
                {
                    extra_to_decode.push(h.clone());
                }
            }
            for h in &extra_to_decode {
                if let Some(item) = table.get_mut(h) {
                    if let Err(err) = item.jir.decode() {
                        bcx.dcx.err(format!(
                            "mires: {err}; rebuild the sysroot and dependencies \
                             (`cargo mires sysroot --clean`)"
                        ));
                    }
                }
            }
            if !extra_to_decode.is_empty() {
                refresh_index_entries_for_names(
                    table,
                    &extra_to_decode,
                    bcx.core_crate_ids,
                    items_idx,
                    drop_glue_idx,
                    vtables_idx,
                );
            }
            if !helper_names.is_empty() {
                let extra_ctx = Ctx {
                    opts: bcx.opts,
                    items: items_idx,
                    drop_glue: drop_glue_idx,
                    vec_oob_asserts: crate::lower::js::host::EMPTY_VEC_OOB_ASSERTS,
                    vtables: vtables_idx,
                    byte_views: bcx.heap_state.byte_views,
                    heap: &bcx.heap_state.heap,
                    fat_str: bcx.plan.fat_str,
                    track_panic_unwind: bcx.plan.track_panic_unwind,
                };
                let extra_funcs = build_funcs(table, &helper_names, &extra_ctx);
                for (k, v) in extra_funcs {
                    built.entry(k).or_insert(v);
                }
            }
            let _ = crate::opt::type_id_fold::fold_const_type_id_branches_tracking(
                table,
                bcx.live,
                &mut built,
                bcx.need_type_id_fold,
            );
            built.retain(|name, _| fallback_set.contains(name));
        }
        let drop_helpers = crate::opt::tail_call::collect_box_drop_wrapper_callees(
            table,
            bcx.fallback_offered,
            Some(bcx.miss_set),
        );
        if !drop_helpers.is_empty() {
            let to_build: Vec<JsName> = drop_helpers
                .into_iter()
                .filter(|h| !built.contains_key(h))
                .collect();
            if !to_build.is_empty() {
                let extra_ctx = Ctx {
                    opts: bcx.opts,
                    items: items_idx,
                    drop_glue: drop_glue_idx,
                    vec_oob_asserts: crate::lower::js::host::EMPTY_VEC_OOB_ASSERTS,
                    vtables: vtables_idx,
                    byte_views: bcx.heap_state.byte_views,
                    heap: &bcx.heap_state.heap,
                    fat_str: bcx.plan.fat_str,
                    track_panic_unwind: bcx.plan.track_panic_unwind,
                };
                let extra_funcs = build_funcs(table, &to_build, &extra_ctx);
                for (k, v) in extra_funcs {
                    built.entry(k).or_insert(v);
                }
            }
        }
        let mut empty_repr = BTreeMap::new();
        let drop_stats = crate::opt::tail_call::eliminate_recursive_drop_glue(
            table,
            &mut built,
            &mut empty_repr,
            Some(&fallback_set),
            crate::opt::tail_call::DropGlueTcoOptions {
                has_custom_allocator,
                allow_cross_universe: false,
            },
        );
        if !drop_stats.new_callees.is_empty() {
            let extra: Vec<JsName> = drop_stats.new_callees.into_iter().collect();
            refresh_index_entries_for_names(
                table,
                &extra,
                bcx.core_crate_ids,
                items_idx,
                drop_glue_idx,
                vtables_idx,
            );
        }
        built.retain(|name, _| fallback_set.contains(name));
        built
    };

    if !funcs.is_empty()
        && LaneStrategy::PartitionedBaseline.runs_partition_local(B1Step::TailCallOpt)
    {
        let _ = crate::opt::tail_call::run_self_tail_calls(table, &mut funcs, None, None);
    }
    funcs
}

struct BaselineCommitSink<'a> {
    miss_set: &'a BTreeSet<JsName>,
    bigints_by_item: BTreeMap<JsName, Vec<String>>,
    needs_box_sym_by_item: BTreeMap<JsName, bool>,
    cached_items: BTreeMap<JsName, crate::link::partition::cache::CachedItem>,
    outcomes: BTreeMap<JsName, crate::link::partition::BaselineItemOutcome>,
    declined_items: BTreeSet<JsName>,
}

impl CommitSink for BaselineCommitSink<'_> {
    type Extra = ();

    fn on_applied(
        &mut self,
        meta: CommitItemMeta<Self::Extra>,
        ready: Box<PreparedApply>,
        item: &mut LinkItem,
    ) {
        use crate::link::partition::cache::{CachedItem, CachedZombie, ItemLexFacts};
        use crate::link::partition::BaselineItemOutcome;

        let dts_override = ready.dts.clone();
        let zombies_cached: Vec<CachedZombie> =
            ready.zombies.iter().map(CachedZombie::from).collect();
        let applied = ready.install(item);
        if self.miss_set.contains(&meta.name) {
            let lex_facts = ItemLexFacts::compute(meta.name.as_str(), &item.js, &item.refs);
            self.cached_items.insert(
                meta.name.clone(),
                CachedItem {
                    name: meta.name.clone(),
                    js: item.js.clone(),
                    refs: item.refs.iter().cloned().collect(),
                    map: item.map.clone(),
                    dts: dts_override,
                    zombies: zombies_cached,
                    bigints: self.bigints_by_item.remove(&meta.name).unwrap_or_default(),
                    refs_changed: applied.refs_changed,
                    needs_box_sym_non_enum: self
                        .needs_box_sym_by_item
                        .get(&meta.name)
                        .copied()
                        .unwrap_or(false),
                    lex_facts,
                },
            );
        }
        self.outcomes.insert(
            meta.name,
            BaselineItemOutcome::Applied {
                class: meta.class,
                bytes_jir: applied.bytes,
                refs_changed: applied.refs_changed,
            },
        );
    }

    fn on_declined(
        &mut self,
        meta: CommitItemMeta<Self::Extra>,
        decline: Decline,
        source: DeclineSource,
    ) {
        use crate::link::partition::BaselineItemOutcome;

        if self.miss_set.contains(&meta.name) {
            self.declined_items.insert(meta.name.clone());
        }
        self.outcomes.insert(
            meta.name,
            BaselineItemOutcome::Declined {
                class: meta.class,
                decline,
                refs_equal: source.refs_equal(),
            },
        );
    }
}

struct LoweredMissMeta {
    bigints_by_item: BTreeMap<JsName, Vec<String>>,
    hoisted_consts_by_item: BTreeMap<JsName, Vec<JsName>>,
    needs_box_sym_by_item: BTreeMap<JsName, bool>,
}

fn snapshot_lowered_miss_meta(
    table: &BTreeMap<JsName, LinkItem>,
    lowered: &[LoweredRow],
    all_bigints: &mut BTreeSet<String>,
) -> LoweredMissMeta {
    use crate::link::partition::body_needs_box_sym_non_enum;

    let mut bigints_by_item: BTreeMap<JsName, Vec<String>> = BTreeMap::new();
    let mut hoisted_consts_by_item: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
    let mut needs_box_sym_by_item: BTreeMap<JsName, bool> = BTreeMap::new();
    for row in lowered {
        needs_box_sym_by_item.insert(
            row.name.clone(),
            body_needs_box_sym_non_enum(
                table.get(&row.name).and_then(|it| it.jir.body()),
                table.get(&row.name).and_then(|it| it.jir.interns()),
            ),
        );
        if let Ok(lowering) = &row.result {
            if !lowering.bigints.is_empty() {
                let list: Vec<String> = lowering.bigints.iter().cloned().collect();
                all_bigints.extend(list.iter().cloned());
                bigints_by_item.insert(row.name.clone(), list);
            }
            if !lowering.hoisted_consts.is_empty() {
                hoisted_consts_by_item.insert(
                    row.name.clone(),
                    lowering.hoisted_consts.keys().cloned().collect(),
                );
            }
        }
    }
    LoweredMissMeta {
        bigints_by_item,
        hoisted_consts_by_item,
        needs_box_sym_by_item,
    }
}

fn commit_fast_dev_hits(
    table: &mut BTreeMap<JsName, LinkItem>,
    fast_dev_hits: Vec<(
        JsName,
        crate::lower::fast_dev::FastDevItem,
        crate::link::partition::ItemMetaFacts,
    )>,
    meta_by_item: &mut BTreeMap<JsName, crate::link::partition::ItemMetaFacts>,
    sink: &mut BaselineCommitSink<'_>,
) {
    use crate::link::partition::cache::{CachedItem, CachedZombie, ItemLexFacts};
    use crate::link::partition::{body_needs_box_sym_non_enum, BaselineItemOutcome};

    for (name, fast_item, meta) in fast_dev_hits {
        meta_by_item.insert(name.clone(), meta);
        let Some(item) = table.get_mut(&name) else {
            continue;
        };
        let class = item.jir.summary().map(|s| s.class()).unwrap_or_default();
        let bytes_jir = fast_item.js.len();
        let refs_changed = item.refs != fast_item.refs;
        let needs_box_sym = body_needs_box_sym_non_enum(item.jir.body(), item.jir.interns());
        let zombies_cached: Vec<CachedZombie> =
            fast_item.zombies.iter().map(CachedZombie::from).collect();
        let bigints_list: Vec<String> = fast_item.bigints.into_iter().collect();
        item.js = fast_item.js;
        item.refs = fast_item.refs;
        item.map = fast_item.map;
        item.zombies = fast_item.zombies;
        let lex_facts = ItemLexFacts::compute(name.as_str(), &item.js, &item.refs);
        sink.cached_items.insert(
            name.clone(),
            CachedItem {
                name: name.clone(),
                js: item.js.clone(),
                refs: item.refs.iter().cloned().collect(),
                map: item.map.clone(),
                dts: None,
                zombies: zombies_cached,
                bigints: bigints_list,
                refs_changed,
                needs_box_sym_non_enum: needs_box_sym,
                lex_facts,
            },
        );
        sink.outcomes.insert(
            name,
            BaselineItemOutcome::Applied {
                class,
                bytes_jir,
                refs_changed,
            },
        );
    }
}

fn lower_partition_miss_batch(
    input: crate::link::partition::MissBatchInput<'_>,
) -> crate::link::partition::MissBatchOutput {
    use crate::link::partition::{compute_item_meta_facts, ItemMetaFacts, MissBatchOutput};

    let crate::link::partition::MissBatchInput {
        dcx,
        table,
        defined,
        live,
        miss_offered,
        opts,
        plan,
        bigint_names,
        pre_built_funcs,
        all_bigints,
        need_type_id_fold,
    } = input;

    let miss_set: BTreeSet<JsName> = miss_offered.iter().cloned().collect();
    let (mut items_idx, mut drop_glue_idx, mut vtables_idx, vec_oob_asserts, core_crate_ids) =
        build_scoped_indexes_for_dev(table, live, miss_offered);
    let heap_state = HeapSnapshot::conservative_dev(plan.fat_str);

    // Register helper names before Phase C and Stage 7 refusal validation.
    for helper in crate::lower::js::i64_pair::HELPER_NAMES {
        if !table.contains_key(*helper) {
            let name = JsName::new((*helper).to_owned());
            defined.insert(name.clone());
            live.insert(name);
        }
    }

    let (fast_dev_hits, fallback_offered) = try_fast_dev_miss_batch(&FastDevBatchCx {
        table,
        defined,
        live,
        miss_offered,
        opts,
        plan,
        items_idx: &items_idx,
        drop_glue_idx: &drop_glue_idx,
        pre_built_funcs: pre_built_funcs.as_ref(),
        need_type_id_fold,
    });

    let mut funcs = build_baseline_fallback_funcs(
        table,
        (&mut items_idx, &mut drop_glue_idx, &mut vtables_idx),
        pre_built_funcs,
        &BaselineFallbackBuildCx {
            dcx,
            live,
            miss_set: &miss_set,
            fallback_offered: &fallback_offered,
            opts,
            plan,
            heap_state: &heap_state,
            core_crate_ids: &core_crate_ids,
            need_type_id_fold,
        },
    );

    let mut meta_by_item: BTreeMap<JsName, ItemMetaFacts> = BTreeMap::new();
    for (name, res) in &funcs {
        let (Ok(func), Some(item)) = (res, table.get(name)) else {
            continue;
        };
        if let Some(interns) = item.jir.interns() {
            meta_by_item.insert(name.clone(), compute_item_meta_facts(item, func, interns));
        }
    }

    let empty_abi = AbiPlan::default();
    let empty_repr = ReprOutcome::default();
    let empty_soa = SoaPlan::default();
    let empty_pod_flat = PodFlatPlan::default();
    let empty_flat_i64_array = FlatI64ArrayPlan::default();
    let empty_flat_fields = FlatFieldsPlan::default();
    let str_region = InstalledStrRegion::uniform(plan.fat_str);
    let empty_fat_str_opt = FatStrOptCtx::default();

    let rewritten_funcs = if funcs.is_empty() {
        BTreeMap::new()
    } else {
        empty_abi.rewrite_verified(std::mem::take(&mut funcs), table)
    };

    for helper in
        crate::lower::js::value::all_large_enum_clone_helper_names(table, &fallback_offered)
    {
        if !table.contains_key(&helper) {
            defined.insert(helper.clone());
            live.insert(helper);
        }
    }

    let ctx = Ctx {
        opts,
        items: &items_idx,
        drop_glue: &drop_glue_idx,
        vec_oob_asserts: &vec_oob_asserts,
        vtables: &vtables_idx,
        byte_views: heap_state.byte_views,
        heap: &heap_state.heap,
        fat_str: plan.fat_str,
        track_panic_unwind: plan.track_panic_unwind,
    };

    let (mut lowered, _retry): (Vec<LoweredRow>, bool) = if fallback_offered.is_empty() {
        (Vec::new(), false)
    } else {
        let lcx = LowerAllCx {
            table,
            names: &fallback_offered,
            ctx: &ctx,
            plan: &empty_abi,
            repr: &empty_repr,
            repr_body_overrides: None,
            soa: &empty_soa,
            pod_flat: &empty_pod_flat,
            flat_i64_array: &empty_flat_i64_array,
            flat_fields: &empty_flat_fields,
            str_region: &str_region,
            effects: None,
            windowed_chunk_slice_params: &heap_state.windowed_chunk_slice_params,
            has_int_to_ptr: heap_state.has_int_to_ptr,
            defined,
            live,
            fault: None,
            bigints: bigint_names,
            vtable_pics: None,
        };
        lower_all(&lcx, rewritten_funcs)
    };

    // Snapshot per-item BigInts, hoisted const keys, and box_sym flags before Stage 6 drains them.
    let LoweredMissMeta {
        bigints_by_item,
        hoisted_consts_by_item,
        needs_box_sym_by_item,
    } = snapshot_lowered_miss_meta(table, &lowered, all_bigints);

    // Stage 6 synthesis for MISS items (large-enum clone helpers, promoted const refs, and ES2018
    // BigInt bindings).
    let mut added_items = false;
    let mut synthesized_names: BTreeSet<JsName> = BTreeSet::new();

    let clone_referenced = collect_missing_enum_clone_refs(&lowered, table);
    {
        let mut synth_world = SynthWorldMut {
            table,
            defined,
            live,
            synthesized_names: Some(&mut synthesized_names),
        };
        added_items |= install_enum_clone_helpers(
            &mut synth_world,
            &mut lowered,
            miss_offered,
            &clone_referenced,
            &EnumClonePlans {
                pod_flat: Some(&empty_pod_flat),
                flat_i64_array: Some(&empty_flat_i64_array),
                flat_fields: Some(&empty_flat_fields),
                split_i64_fields: None,
                soa: None,
                native_map_iters: None,
                string_capacity_observed: Some(heap_state.heap.string_capacity_observed()),
            },
        );
    }

    let mut const_refs: BTreeMap<JsName, jsast::Expr> = BTreeMap::new();
    for row in &mut lowered {
        if let Ok(lowering) = &mut row.result {
            for (const_name, expr) in std::mem::take(&mut lowering.hoisted_consts) {
                const_refs.entry(const_name).or_insert(expr);
            }
        }
    }
    let es2018_target = !opts.ecma_target().supports_bigint_literals();
    added_items |= install_hoisted_const_refs(
        table,
        defined,
        live,
        &mut lowered,
        const_refs,
        es2018_target,
        Some(&mut synthesized_names),
    );

    for (_, fast_item, _) in &fast_dev_hits {
        if !fast_item.bigints.is_empty() {
            all_bigints.extend(fast_item.bigints.iter().cloned());
        }
    }

    if let Some(names) = bigint_names {
        added_items |= install_bigint_support_items(
            dcx,
            table,
            defined,
            live,
            names,
            all_bigints.iter().map(String::as_str),
            opts,
        );
    }

    let prepared_commits = prepare_commits(
        &PrepareCommitsCx {
            table,
            defined,
            live,
            opts,
            plain_box_only: false,
            str_region: &str_region,
            plan: &empty_abi,
            fat_str_opt_base: &empty_fat_str_opt,
        },
        lowered,
    );

    let mut sink = BaselineCommitSink {
        miss_set: &miss_set,
        bigints_by_item,
        needs_box_sym_by_item,
        cached_items: BTreeMap::new(),
        outcomes: BTreeMap::new(),
        declined_items: BTreeSet::new(),
    };

    commit_fast_dev_hits(table, fast_dev_hits, &mut meta_by_item, &mut sink);

    commit_prepared_items(
        dcx,
        table,
        prepared_commits.into_iter().map(|c| (c, ())),
        &mut sink,
    );

    MissBatchOutput {
        cached_items: sink.cached_items,
        outcomes: sink.outcomes,
        declined_items: sink.declined_items,
        synthesized_names,
        hoisted_consts_by_item,
        meta_by_item,
        added_items,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::repr::{BlockTarget, FuncBuilder, OpKind, RCallee, RTerm, SwitchCase};
    use crate::jir::semantic::{
        AbiSignature, CallSemantic, ConstTree, DefinitionId, ItemId, Signature, TypeId,
    };
    use crate::jir::types::{IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor};
    use mires_object::item::{AllocatorProvider, ItemKind, LinkJir, Linkage, OptimizationInfo};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::types::TypeKind;
    use mires_object::object::ItemMap;

    const O: OriginId = OriginId(0);
    const BOOL: TypeId = TypeId(1);
    const USIZE: TypeId = TypeId(2);

    fn make_interns() -> Interns {
        let mut interns = Interns::default();
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(BOOL),
        });
        let mut usize_js = JsFacts::plain(USIZE);
        usize_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.intern_type(TypeDescriptor {
            id: USIZE,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: usize_js,
        });
        interns
    }

    fn mk_link_item(name: &str, interns: Interns) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::default(),
            jir: LinkJir::from_summary_with_interns(
                crate::jir::summary::ItemSummary::synthetic_available(JsName::from(name), None),
                std::sync::Arc::new(interns),
            ),
        }
    }

    /// Regression test for the `vite-react-app` `dev` cached-vs-uncached parity bug:
    /// when `need_type_id_fold` is true because a `TypeId`-using function lives in a HIT partition
    /// (not in the MISS `built` map), folding MUST still run with `force_run = true` so 0-arg
    /// `size_of`-like constant branches inside MISS functions fold identically to uncached builds.
    #[test]
    fn type_id_fold_force_run_folds_zero_arg_size_of_when_type_id_fn_is_cached() {
        let helper_name = JsName::new("core$mem$size_of$Zst".to_owned());
        let caller_name = JsName::new("pack_rust_props".to_owned());

        let helper_interns = make_interns();
        let mut caller_interns = make_interns();
        let helper_sym = caller_interns.intern_str(helper_name.as_str());

        let helper_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            instantiation: 0,
        };
        let caller_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 20,
            },
            instantiation: 0,
        };

        let mut hb = FuncBuilder::new(
            helper_id,
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: USIZE,
            },
        );
        let z = hb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            USIZE,
            O,
        );
        hb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(z)));
        let helper_vf = hb
            .finish()
            .into_verified::<PreAbi>(&helper_interns.types)
            .expect("helper verifies");

        let mut cb = FuncBuilder::new(
            caller_id,
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: USIZE,
            },
        );
        let e = FuncBuilder::ENTRY;
        let sz = cb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: helper_id,
                    link_name: helper_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            USIZE,
            O,
        );
        let zero = cb.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            USIZE,
            O,
        );
        let eq = cb.op(
            e,
            OpKind::Binary {
                op: crate::jir::semantic::BinaryOp::Eq,
                l: sz,
                r: zero,
                ty: USIZE,
            },
            BOOL,
            O,
        );
        let b_true = cb.block();
        let b_false = cb.block();
        let c1 = cb.op(
            b_true,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            USIZE,
            O,
        );
        cb.terminate(b_true, RTerm::Return(Some(c1)));
        let c2 = cb.op(
            b_false,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            USIZE,
            O,
        );
        cb.terminate(b_false, RTerm::Return(Some(c2)));
        cb.terminate(
            e,
            RTerm::Switch {
                scrut: eq,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, b_true)],
                default: BlockTarget::bare(b_false),
            },
        );
        let caller_vf = cb
            .finish()
            .into_verified::<PreAbi>(&caller_interns.types)
            .expect("caller verifies");

        let mut table = BTreeMap::new();
        table.insert(
            helper_name.clone(),
            mk_link_item(helper_name.as_str(), helper_interns),
        );
        table.insert(
            caller_name.clone(),
            mk_link_item(caller_name.as_str(), caller_interns),
        );
        let live: BTreeSet<JsName> = [helper_name.clone(), caller_name.clone()]
            .into_iter()
            .collect();

        let mut built_without_force = BTreeMap::new();
        built_without_force.insert(helper_name.clone(), Ok(helper_vf.clone()));
        built_without_force.insert(caller_name.clone(), Ok(caller_vf.clone()));
        let touched_unforced = crate::opt::type_id_fold::fold_const_type_id_branches_tracking(
            &table,
            &live,
            &mut built_without_force,
            false,
        );
        assert!(
            touched_unforced.is_empty(),
            "without force_run, missing TypeId fn skips folding"
        );

        let mut built_forced = BTreeMap::new();
        built_forced.insert(helper_name, Ok(helper_vf));
        built_forced.insert(caller_name.clone(), Ok(caller_vf));
        let touched_forced = crate::opt::type_id_fold::fold_const_type_id_branches_tracking(
            &table,
            &live,
            &mut built_forced,
            true,
        );
        assert!(
            touched_forced.contains(&caller_name),
            "force_run = true must fold size_of == 0 branch even when TypeId fn lives in HIT partition"
        );
        let folded_caller = built_forced[&caller_name].as_ref().expect("verified");
        assert!(
            !folded_caller
                .as_func()
                .blocks
                .iter()
                .any(|b| matches!(b.term, RTerm::Switch { .. })),
            "switch on size_of() == 0 must be pruned"
        );
    }
}
