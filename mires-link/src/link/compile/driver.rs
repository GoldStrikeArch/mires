//! Keep speculative lowering separate from installation. A rejected representation
//! changes how other items call or access it, so a retry must rebuild dependent IR
//! and refresh its analyses before committing any declarations.
//!
//! Phase order is encoded in [`run_with_opts`] via the move-consumed [`LaneSession`]
//! typestate chain (`PhaseABuilt` -> `PhaseB1Planned` -> `PhaseB2Ready` -> `PhaseCLowered`
//! -> `PhaseInstalled`); partitioned ThinLTO enters through [`run_thin_lto_lane_with_cgu`].

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ops::Bound;
use std::sync::Arc;

use crate::analysis::arena::ProgramBoundsFacts;
use crate::analysis::byte_views::{ByteViewMode, ByteViewPlan};
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::analysis::heap::HeapPlan;
use crate::analysis::reach::InterceptedOpPolicy;
use crate::analysis::str_provenance::StrProvenancePlan;
use crate::diag::Sink;
use crate::item::{InternsSnapshot, ItemKind, ItemMap, JsName, LinkItem, Linkage};
use crate::jir::decline::{Decline, LowerDecline, OpClass, ProofDecline};
use crate::jir::repr::{AbiRewritten, Func, PreAbi, RCallee, VerifiedFunc};
use crate::jir::semantic::BodySemantic;
use crate::jsast;
use crate::lower::bstr::FatStrOptCtx;
use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
use crate::lower::js::unsize::VtableIndex;
use crate::lower::{
    lower_item_with_plans, ActiveAbi, LowerInput, LoweredItem, LoweringPhase, StrWireRepr,
};
use crate::opt::pass_config::{PassConfig, PassGroup};
use crate::opt::OptStats;
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::flat_i64_array::{compute_post_o_ir_live_set, FlatI64ArrayPlan};
use crate::plan::native_types::{NativeBody, ReprOutcome};
use crate::plan::pod_flat::PodFlatPlan;
use crate::plan::soa_vec::SoaPlan;
use crate::sourcemap::item_map;

use super::fat_region::{install_fat_region_and_bodies, FatRegionEnv, InstalledFatRegion};
use super::o_group::{merge_o_stats, o_group, o_group_with_cache, OGroupCache};
use super::report::{LaneDisposition, LaneOutcome, LaneRun, OGroup, Passes};

#[cfg(test)]
pub(crate) fn run(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
) -> LaneRun {
    let default_cgu = crate::link::partition::CguPartitionMap::default();
    run_with_cgu(dcx, table, reachable, opts, &default_cgu).0
}

pub(crate) fn run_with_cgu(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    cgu_map: &crate::link::partition::CguPartitionMap,
) -> (LaneRun, crate::link::BoxSymPrescan) {
    if crate::link::thin_lto_enabled(opts) {
        let (lane_run, needs_box_sym_non_enum) =
            run_thin_lto_lane_with_cgu(dcx, table, reachable, opts, cgu_map);
        let prescan = if needs_box_sym_non_enum {
            crate::link::BoxSymPrescan::NeedsNonEnumerable
        } else {
            crate::link::BoxSymPrescan::BodiesSafe
        };
        return (lane_run, prescan);
    }
    if let Some(cache_dir) = crate::link::partition::active_cache_dir(opts) {
        return (
            run_partitioned_baseline_with_cgu(dcx, table, reachable, opts, &cache_dir, cgu_map),
            crate::link::BoxSymPrescan::NotScanned,
        );
    }
    let fault = abi_fault();
    (
        run_with_opts(dcx, table, reachable, opts, fault.as_deref()),
        crate::link::BoxSymPrescan::NotScanned,
    )
}

pub(super) fn run_thin_lto_lane_with_cgu(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    cgu_map: &crate::link::partition::CguPartitionMap,
) -> (LaneRun, bool) {
    use crate::link::thin_lto::stage2::{run_thin_lto_with_cgu, ThinLtoItemOutcome};

    let _lane_scope = crate::profile::scope("lane.total");
    let runner = DriverThinLtoRunner;
    let res = run_thin_lto_with_cgu(dcx, table, reachable, opts, cgu_map, &runner);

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
            items: &items,
            drop_glue: &drop_glue,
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
            &input.opts.roots,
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
                &opts.roots,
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
                &opts.roots,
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
    ) -> (ItemIndex, DropGlueIndex, VtableIndex) {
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
        let is_release_speed = env.opts.profile == Some(mires_object::opts::Profile::ReleaseSpeed);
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

fn make_generated_link_item(
    name: JsName,
    kind: ItemKind,
    refs: BTreeSet<JsName>,
    debug_path: &str,
) -> LinkItem {
    LinkItem {
        name,
        kind,
        js: String::new(),
        refs,
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: debug_path.to_owned(),
        crate_name: "generated".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared Stage 6 large-enum clone helper synthesis across monolithic, ThinLTO, and baseline lowering"
)]
fn install_enum_clone_helpers<'a>(
    table: &mut BTreeMap<JsName, LinkItem>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    lowered: &mut Vec<Lowered>,
    ast_verified_flags: &mut Vec<bool>,
    scan_items: impl IntoIterator<Item = &'a JsName>,
    clone_referenced: &BTreeSet<JsName>,
    pod_flat: Option<&PodFlatPlan>,
    flat_i64_array: Option<&FlatI64ArrayPlan>,
    split_i64_fields: Option<&BTreeSet<(mires_object::jir::TypeId, u32)>>,
    soa: Option<&SoaPlan>,
    native_map_iters: Option<&BTreeSet<mires_object::jir::TypeId>>,
    mut synthesized_names: Option<&mut BTreeSet<JsName>>,
) -> bool {
    if clone_referenced.is_empty() {
        return false;
    }
    let mut added = false;
    for (helper_name, helper_lowering) in
        crate::lower::js::value::needed_enum_clone_lowerings_for_table(
            table,
            scan_items,
            clone_referenced,
            pod_flat,
            flat_i64_array,
            split_i64_fields,
            soa,
            native_map_iters,
        )
    {
        defined.insert(helper_name.clone());
        live.insert(helper_name.clone());
        if let Some(synth) = synthesized_names.as_deref_mut() {
            synth.insert(helper_name.clone());
        }
        if let std::collections::btree_map::Entry::Vacant(slot) = table.entry(helper_name.clone()) {
            slot.insert(make_generated_link_item(
                helper_name.clone(),
                ItemKind::Fn,
                helper_lowering.refs.clone(),
                "large enum clone helper",
            ));
            lowered.push((helper_name, Ok(helper_lowering), OptStats::default(), None));
            ast_verified_flags.push(false);
            added = true;
        }
    }
    added
}

fn wrap_es2018_bigint_const(expr: jsast::Expr, es2018_target: bool) -> jsast::Expr {
    if !es2018_target || !expr_contains_bigint(&expr) {
        return expr;
    }
    let fallback = match &expr {
        jsast::Expr::Array(_) => jsast::array(Vec::new()),
        jsast::Expr::Object(_) => jsast::object(Vec::new()),
        _ => jsast::undefined(),
    };
    let has_bigint = jsast::binary(
        jsast::BinOp::StrictEq,
        jsast::unary(jsast::UnOp::TypeOf, jsast::id("BigInt")),
        jsast::string("function"),
    );
    jsast::cond(has_bigint, expr, fallback)
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared Stage 6 hoisted const-ref synthesis across ThinLTO and baseline lowering"
)]
fn install_hoisted_const_refs(
    table: &mut BTreeMap<JsName, LinkItem>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    lowered: &mut Vec<Lowered>,
    ast_verified_flags: &mut Vec<bool>,
    const_refs: BTreeMap<JsName, jsast::Expr>,
    es2018_target: bool,
    mut synthesized_names: Option<&mut BTreeSet<JsName>>,
) -> bool {
    let mut added = false;
    for (const_name, expr) in const_refs {
        defined.insert(const_name.clone());
        live.insert(const_name.clone());
        if let Some(synth) = synthesized_names.as_deref_mut() {
            synth.insert(const_name.clone());
        }
        if let std::collections::btree_map::Entry::Vacant(slot) = table.entry(const_name.clone()) {
            let expr = wrap_es2018_bigint_const(expr, es2018_target);
            let decl = jsast::const_(const_name.as_str(), expr);
            let refs = refs_of(&decl, &const_name);
            slot.insert(make_generated_link_item(
                const_name.clone(),
                ItemKind::Const,
                refs.clone(),
                "hoisted constant reference",
            ));
            lowered.push((
                const_name,
                Ok(LoweredItem {
                    decl,
                    refs,
                    names: Vec::new(),
                    loc: None,
                    dts: None,
                    zombies: Vec::new(),
                    js_alloc_origins: Vec::new(),
                    bigints: BTreeSet::new(),
                    hoisted_consts: BTreeMap::new(),
                }),
                OptStats::default(),
                None,
            ));
            ast_verified_flags.push(false);
            added = true;
        }
    }
    added
}

fn hoist_bigints_in_lowered(
    lowered: &mut [Lowered],
    names: &crate::lower::bigint::BigIntNames,
    allow_parallel: bool,
) {
    let hoist_one = |(item_name, result, _, _): &mut Lowered| {
        let Ok(lowering) = result else { return };
        if !matches!(lowering.decl, jsast::Stmt::FunctionDecl { .. }) {
            return;
        }
        crate::lower::bigint::hoist(&mut lowering.decl, names, &mut lowering.bigints);
        if !lowering.bigints.is_empty() {
            lowering.refs = refs_of(&lowering.decl, item_name);
        }
    };
    if allow_parallel && lowered.len() > 256 && crate::par::num_threads() > 1 {
        crate::par::for_each_mut(lowered, hoist_one);
    } else {
        for row in lowered {
            hoist_one(row);
        }
    }
}

fn install_bigint_support_items<'a>(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    names: &crate::lower::bigint::BigIntNames,
    digits: impl IntoIterator<Item = &'a str>,
    opts: &Opts,
) -> bool {
    let digits: Vec<&'a str> = digits.into_iter().collect();
    if digits.is_empty() {
        return false;
    }
    let mut added = false;
    for constant in names
        .support(opts)
        .into_iter()
        .chain(digits.into_iter().filter_map(|d| names.item(d, opts)))
    {
        defined.insert(constant.name.clone());
        live.insert(constant.name.clone());
        match table.entry(constant.name.clone()) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(constant);
                added = true;
            }
            std::collections::btree_map::Entry::Occupied(slot) => {
                dcx.err(format!(
                    "mires: the BigInt constant hoist allocated the name `{}`, \
                     which the program already defines; this is a compiler bug, please report it",
                    slot.key().as_str()
                ));
            }
        }
    }
    added
}

/// Formats a user-facing `file:line:col` location from `item`'s JIR [`OriginTable`], checking
/// the item's root span first and falling back to the first statement/origin source fact.
fn item_source_location(item: &LinkItem) -> Option<String> {
    let origins = item.jir.origins()?;
    let interns = item.jir.interns()?;
    let fact_id = origins
        .root
        .or_else(|| origins.origins.iter().find_map(|origin| origin.source))?;
    let fact = interns.source_fact(fact_id)?;
    let file = interns.str(fact.file)?;
    if file.is_empty() {
        return None;
    }
    Some(format!("{file}:{}:{}", fact.line, fact.col + 1))
}

/// Walks `table` iteratively (BFS from exported roots) to find a shortest caller chain reaching
/// `target`, returning displayable paths ordered from immediate caller back to the root.
fn reachability_chain_from_table(
    table: &BTreeMap<JsName, LinkItem>,
    target: &JsName,
) -> Vec<String> {
    let mut parents: BTreeMap<&JsName, &JsName> = BTreeMap::new();
    let mut visited: BTreeSet<&JsName> = BTreeSet::new();
    let mut queue: std::collections::VecDeque<&JsName> = std::collections::VecDeque::new();

    for (name, item) in table {
        if item.linkage.is_root() && visited.insert(name) {
            queue.push_back(name);
        }
    }

    let mut found = visited.contains(target);
    while !found {
        let Some(current) = queue.pop_front() else {
            break;
        };
        let Some(item) = table.get(current) else {
            continue;
        };
        for dep in &item.refs {
            let Some((dep_key, _)) = table.get_key_value(dep) else {
                continue;
            };
            if visited.insert(dep_key) {
                parents.insert(dep_key, current);
                if dep_key == target {
                    found = true;
                    break;
                }
                queue.push_back(dep_key);
            }
        }
    }

    if !found {
        return Vec::new();
    }
    let mut chain = Vec::new();
    let mut cursor = target;
    while let Some(&caller) = parents.get(cursor) {
        let label = table
            .get(caller)
            .filter(|item| !item.debug_path.is_empty())
            .map(|item| item.debug_path.clone())
            .unwrap_or_else(|| caller.as_str().to_owned());
        chain.push(label);
        cursor = caller;
    }
    chain
}

fn emit_lowering_declined_diag(
    dcx: &Sink,
    name: &JsName,
    decline: Option<&Decline>,
    item: Option<&LinkItem>,
    table: Option<&BTreeMap<JsName, LinkItem>>,
) {
    let debug_path = item
        .map(|it| it.debug_path.as_str())
        .filter(|path| !path.is_empty());
    let display_name = debug_path.unwrap_or_else(|| name.as_str());
    let headline = match decline {
        Some(reason) => format!("mires: cannot lower `{display_name}` to JavaScript: {reason}"),
        None => format!("mires: cannot lower `{display_name}` to JavaScript"),
    };
    let mut diag = dcx.struct_err(headline);
    if let Some(loc) = item.and_then(item_source_location) {
        diag.note(format!("at {loc}"));
    }
    if let Some(path) = debug_path {
        if path != name.as_str() {
            diag.note(format!("symbol `{}`", name.as_str()));
        }
    }
    if let Some(table) = table {
        for caller in reachability_chain_from_table(table, name) {
            diag.note(format!("required by `{caller}`"));
        }
    }
    diag.emit();
}

#[expect(
    clippy::too_many_arguments,
    reason = "runs partition-scoped content-hashed constant hoisting across disjoint miss groups and deduplicates synthesized items"
)]
fn run_thin_lto_partition_hoist_consts(
    table: &mut BTreeMap<JsName, LinkItem>,
    lowered: &mut Vec<Lowered>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    num_groups: usize,
    item_to_group: &BTreeMap<JsName, usize>,
    hit_hoist_synth_names: &BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
    synthesized_names: &mut BTreeSet<JsName>,
    added_items: &mut bool,
) {
    if !PassConfig::from_opts(opts).hoist_consts() || lowered.is_empty() || num_groups == 0 {
        return;
    }

    let total = lowered.len();
    let mut grouped_rows: Vec<Vec<(usize, Lowered)>> =
        (0..num_groups).map(|_| Vec::new()).collect();
    let mut ungrouped_rows: Vec<(usize, Lowered)> = Vec::new();
    for (orig_idx, row) in std::mem::take(lowered).into_iter().enumerate() {
        if let Some(&g_idx) = item_to_group.get(&row.0) {
            grouped_rows[g_idx].push((orig_idx, row));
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
        restored: Vec<(usize, Lowered)>,
        synth_items: Vec<LinkItem>,
    }

    let run_one = |mut entries: Vec<(usize, Lowered)>| {
        if entries.is_empty() {
            return PartitionHoistOutcome {
                restored: entries,
                synth_items: Vec::new(),
            };
        }
        entries.sort_by(|a, b| a.1 .0.cmp(&b.1 .0));
        let indices: Vec<usize> = entries.iter().map(|(i, _)| *i).collect();
        let mut rows: Vec<Lowered> = entries.into_iter().map(|(_, r)| r).collect();
        let synth_items =
            crate::link::hoist_consts::run_partition_scoped(&mut rows, opts, fat_str, reserved_ref);
        let restored: Vec<(usize, Lowered)> = indices.into_iter().zip(rows).collect();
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

    let mut ordered: Vec<Option<Lowered>> = (0..total).map(|_| None).collect();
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
    miss_groups: &[crate::link::thin_lto::stage2::ThinLtoMissGroup],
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
            for (clone, source) in group.abi_plan.clones() {
                if set.contains(source) {
                    set.insert(clone.clone());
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
    miss_groups: &[crate::link::thin_lto::stage2::ThinLtoMissGroup],
    item_to_group: &BTreeMap<JsName, usize>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    opt_cx: &OptFuncCx<'_>,
    prepared_meta: &mut BTreeMap<JsName, (OptStats, Option<String>)>,
) -> crate::analysis::ascii::AsciiFacts {
    let item_is_fat = |name: &JsName| {
        let abi_plan = item_to_group.get(name).map(|&g| &miss_groups[g].abi_plan);
        lcx.fat_region.is_fat(name, lcx.ctx.fat_str, abi_plan)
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
        .map(|g| &g.abi_plan)
        .filter(|abi| !abi.clones().is_empty())
        .collect();
    let mut roots: BTreeSet<JsName> = lcx
        .ctx
        .opts
        .roots
        .iter()
        .map(|r| JsName::new(r.clone()))
        .collect();
    let mut excluded_for_ascii: BTreeSet<JsName> = BTreeSet::new();
    let ascii_abi: &AbiPlan = match clones_plans.as_slice() {
        [] => lcx.plan,
        [single] => single,
        _ => {
            for group in miss_groups {
                for (clone, source) in group.abi_plan.clones() {
                    roots.insert(clone.clone());
                    roots.insert(source.clone());
                    excluded_for_ascii.insert(clone.clone());
                    mark_direct_callees_open_for_ascii(clone, lcx.table, funcs, &mut roots);
                    if !return_ty_is_always_non_ascii_tracked(source, lcx.table, funcs) {
                        excluded_for_ascii.insert(source.clone());
                        mark_direct_callees_open_for_ascii(source, lcx.table, funcs, &mut roots);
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
                .any(|g| g.abi_plan.call_signature(vf.item).is_some())
            {
                ascii.slice_error_fail = None;
            }
        }
    }
    for group in miss_groups {
        for (clone, source) in group.abi_plan.clones() {
            if let (Some(&synth_id), Some(Ok(src_f))) =
                (group.abi_plan.synthetic_items.get(clone), funcs.get(source))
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

#[expect(
    clippy::too_many_lines,
    reason = "ThinLTO miss batch executes partition-independent Phase C, fail-closed ABI fallback, Stage 6 synthesis, and Stage 7 parallel commit in one cohesive sequence"
)]
fn lower_thin_lto_batch(
    input: crate::link::thin_lto::stage2::ThinLtoLowerBatchInput<'_>,
) -> crate::link::thin_lto::stage2::ThinLtoLowerBatchOutput {
    use crate::link::partition::cache::{CachedItem, CachedZombie};
    use crate::link::thin_lto::stage2::{
        PartitionAbiSummary, ThinLtoItemOutcome, ThinLtoLowerBatchInput, ThinLtoLowerBatchOutput,
    };

    let ThinLtoLowerBatchInput {
        dcx,
        table,
        defined,
        live,
        miss_offered,
        mut miss_groups,
        mut funcs,
        env,
        repr,
        soa,
        fat_region,
        fat_str_opt: fat_str_opt_base,
        windowed_chunk_slice_params,
        pre_abi_windowed_chunk_slice_params,
        mut windowed_fallback_funcs,
        plain_box_only,
        spill_prefix,
        sentinel_err,
        hit_hoist_synth_names,
        has_int_to_ptr,
        bigint_names,
        all_bigints,
        whole_program_b1_active,
        cache_enabled,
    } = input;

    let mut active_global_windowed: &BTreeMap<JsName, u64> = windowed_chunk_slice_params;

    let opts = env.opts;
    let fat_str = env.fat_str;
    let es2018_target = !opts.ecma_target.supports_bigint_literals();
    let miss_set: BTreeSet<JsName> = miss_offered.iter().cloned().collect();

    // Pre-build per-group `HeapPlan` overrides only for incremental groups that have partition-local
    // `identity_free_array_params` so sibling miss partitions stay strictly isolated.
    let group_heaps: Vec<Option<HeapPlan>> = miss_groups
        .iter()
        .map(|g| {
            (!g.id_free_array_params.is_empty()).then(|| {
                let mut h = env.heap.clone();
                h.identity_free_array_params = g.id_free_array_params.clone();
                h
            })
        })
        .collect();

    let mut item_to_group: BTreeMap<JsName, usize> = BTreeMap::new();
    let mut all_work_names: Vec<JsName> = miss_offered.to_vec();
    for (g_idx, group) in miss_groups.iter().enumerate() {
        for name in &group.offered_items {
            item_to_group.insert(name.clone(), g_idx);
        }
        for clone in &group.abi_clones {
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
    for helper in crate::lower::js::value::all_large_enum_clone_helper_names(table, &all_work_names)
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
        .map(|g| g.abi_plan.registers())
        .max()
        .unwrap_or(0);
    let initial_any_sentinel_err: bool = miss_groups.iter().any(|g| g.abi_plan.uses_sentinel_err());
    for reg in 1..=initial_max_spills {
        let name = JsName::new(format!("{spill_prefix}{reg}"));
        defined.insert(name.clone());
        live.insert(name);
    }
    if initial_any_sentinel_err {
        defined.insert(sentinel_err.clone());
        live.insert(sentinel_err.clone());
    }

    let empty_abi = AbiPlan::default();

    let ctx = Ctx {
        opts,
        items: env.items,
        drop_glue: env.drop_glue,
        vtables: env.vtables,
        byte_views: env.byte_views,
        heap: env.heap,
        fat_str,
        track_panic_unwind: env.track_panic_unwind,
    };

    // Phase C: op-weighted LPT-sorted per-item SSA optimization + JS lowering with each
    // partition's own `AbiPlan`, plus whole-program `bounds_facts`, `effects`, `ascii`, and
    // `readonly_callees` whenever bounded whole-program B1 mode is active.
    type ThinLtoPhaseCOut = (
        Vec<Lowered>,
        Vec<bool>,
        u32,
        bool,
        Option<Arc<BTreeSet<JsName>>>,
        Option<PostDceOutcome>,
    );
    type ThinLtoLowerOut = (
        Vec<Lowered>,
        Vec<bool>,
        BTreeSet<usize>,
        Option<Arc<BTreeSet<JsName>>>,
        Option<PostDceOutcome>,
    );

    let (
        mut lowered,
        mut ast_verified_flags,
        phase_c_max_spills,
        phase_c_any_sentinel_err,
        readonly_callees,
        post_dce_out,
    ): ThinLtoPhaseCOut = crate::profile::time("thin_lto.phase_c.lower", || {
        let (
            mut lowered,
            mut ast_verified_flags,
            failed_abi_groups,
            mut readonly_callees,
            post_dce_out,
        ): ThinLtoLowerOut = {
            let bounds_facts = (whole_program_b1_active && opts.is_optimized()).then(|| {
                crate::profile::time("thin_lto.phase_c.bounds", || {
                    crate::analysis::arena::analyze(
                        table,
                        &funcs,
                        &repr.bodies,
                        live,
                        opts,
                        env.heap,
                    )
                })
            });
            let effects = (whole_program_b1_active && opts.is_optimized()).then(|| {
                crate::profile::time("thin_lto.phase_c.effects", || {
                    compute_thin_lto_b1_effects(table, &funcs, env.track_panic_unwind)
                })
            });
            let readonly_callees =
                build_thin_lto_readonly_callees(effects.as_ref(), repr, &miss_groups);
            let vtable_pics = (whole_program_b1_active
                && matches!(
                    opts.profile,
                    Some(mires_object::opts::Profile::ReleaseSpeed)
                ))
            .then(|| build_vtable_pic_index(table, live));
            let lcx = LowerAllCx {
                table,
                names: &all_work_names,
                ctx: &ctx,
                plan: &empty_abi,
                repr,
                repr_body_overrides: None,
                soa,
                pod_flat: env.pod_flat,
                flat_i64_array: env.flat_i64_array,
                fat_region,
                effects: effects.as_ref(),
                windowed_chunk_slice_params: active_global_windowed,
                has_int_to_ptr,
                defined,
                live,
                fault: None,
                bigints: bigint_names,
                vtable_pics: vtable_pics.as_ref(),
            };
            let opt_cx = OptFuncCx {
                opts,
                bounds_facts: bounds_facts.as_ref(),
                effects: effects.as_ref(),
            };
            let mut prepared_meta: BTreeMap<JsName, (OptStats, Option<String>)> = BTreeMap::new();
            let ascii = (whole_program_b1_active
                && opts.is_optimized()
                && (!fat_str || fat_region.is_enabled()))
            .then(|| {
                crate::profile::time("thin_lto.phase_c.ascii", || {
                    prepare_bstr_ascii_thin_lto(
                        &lcx,
                        &miss_groups,
                        &item_to_group,
                        &mut funcs,
                        &opt_cx,
                        &mut prepared_meta,
                    )
                })
            });
            let post_dce_out = (whole_program_b1_active && opts.is_optimized()).then(|| {
                crate::profile::time("thin_lto.phase_c.post_dce", || {
                    let can_use_native_string = |name: &JsName| {
                        let g = item_to_group.get(name).copied();
                        let h = g
                            .and_then(|gi| group_heaps[gi].as_ref())
                            .unwrap_or(ctx.heap);
                        h.native_string_enabled
                            && !fat_region
                                .str_repr_for(
                                    name,
                                    ctx.fat_str,
                                    g.map(|gi| &miss_groups[gi].abi_plan),
                                )
                                .is_fat()
                    };
                    optimize_whole_program_post_dce(
                        table,
                        live,
                        &mut funcs,
                        ctx.items,
                        repr,
                        fat_region,
                        ctx.fat_str,
                        opts,
                        &can_use_native_string,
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
            let mut work: Vec<LowerWorkItem<'_>> = Vec::with_capacity(all_work_names.len());
            for name in &all_work_names {
                let Some(item) = table.get(name) else {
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
                let group_idx = item_to_group.get(name).copied();
                let abi_plan = group_idx.map(|g| &miss_groups[g].abi_plan);
                let heap_override = group_idx.and_then(|g| group_heaps[g].as_ref());
                let windowed_override = group_idx.and_then(|g| {
                    let w = &miss_groups[g].windowed_chunk_slice_params;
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
            let results = crate::par::map_owned(work, |item_work| {
                lower_one_item(
                    lcx_ref,
                    &opt_cx,
                    ascii.as_ref(),
                    readonly_callees.as_ref(),
                    env.erased_cast_facts,
                    item_work,
                )
            });
            let mut ordered: Vec<Option<(Lowered, bool)>> = (0..total).map(|_| None).collect();
            let mut failed_groups: BTreeSet<usize> = BTreeSet::new();
            for (idx, entry, ast_verified, item_retry) in results {
                if let Some(&g_idx) = item_to_group.get(&entry.0) {
                    if !miss_groups[g_idx].abi_plan.is_empty() && (entry.1.is_err() || item_retry) {
                        failed_groups.insert(g_idx);
                    }
                }
                ordered[idx] = Some((entry, ast_verified));
            }
            let mut rows = Vec::with_capacity(total);
            let mut flags = Vec::with_capacity(total);
            for slot in ordered {
                let (entry, ast_verified) = slot.expect("every ThinLTO miss item populated");
                rows.push(entry);
                flags.push(ast_verified);
            }
            (rows, flags, failed_groups, readonly_callees, post_dce_out)
        };

        // Fail-closed Phase C fallback: if any item in a partition declined or failed ref
        // validation after `plan_partition_local` reshaped ABIs in that partition, discard its
        // ABI clones and re-lower its touched items (plus any windowed chunk-slice fallback
        // callers whose callee mask reverted) under baseline `AbiPlan::default()`.
        if !failed_abi_groups.is_empty() {
            let mut removed_clones: BTreeSet<JsName> = BTreeSet::new();
            let mut retry_map: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> =
                BTreeMap::new();
            for &g_idx in &failed_abi_groups {
                let group = &mut miss_groups[g_idx];
                for clone in group.abi_clones.drain(..) {
                    table.remove(&clone);
                    defined.remove(&clone);
                    live.remove(&clone);
                    item_to_group.remove(&clone);
                    removed_clones.insert(clone);
                }
                group.abi_plan = AbiPlan::default();
                if !group.pre_abi_windowed_chunk_slice_params.is_empty()
                    || !group.windowed_fallback_touched.is_empty()
                {
                    group.windowed_chunk_slice_params =
                        std::mem::take(&mut group.pre_abi_windowed_chunk_slice_params);
                }
                for (name, pre_res) in std::mem::take(&mut group.pre_abi_touched) {
                    retry_map.insert(
                        name,
                        pre_res.map(VerifiedFunc::into_abi_rewritten_unchanged),
                    );
                }
                for (name, fb_res) in std::mem::take(&mut group.windowed_fallback_touched) {
                    retry_map.entry(name).or_insert(fb_res);
                }
            }
            if whole_program_b1_active && !windowed_fallback_funcs.is_empty() {
                active_global_windowed = pre_abi_windowed_chunk_slice_params;
                for (name, fb_res) in std::mem::take(&mut windowed_fallback_funcs) {
                    if !removed_clones.contains(&name) {
                        retry_map.entry(name).or_insert(fb_res);
                    }
                }
            }
            readonly_callees =
                filter_readonly_callees_after_rollback(readonly_callees.as_ref(), &removed_clones);
            if !removed_clones.is_empty() {
                let mut keep_lowered = Vec::with_capacity(lowered.len());
                let mut keep_verified = Vec::with_capacity(ast_verified_flags.len());
                for (row, verified) in lowered.into_iter().zip(ast_verified_flags) {
                    if !removed_clones.contains(&row.0) {
                        keep_lowered.push(row);
                        keep_verified.push(verified);
                    }
                }
                lowered = keep_lowered;
                ast_verified_flags = keep_verified;
            }
            if !retry_map.is_empty() {
                if let Some(post) = post_dce_out.as_ref() {
                    apply_post_dce_to_retry_map(table, &mut retry_map, post);
                }
                let retry_ctx = post_dce_out
                    .as_ref()
                    .and_then(|o| o.updated_items.as_ref())
                    .map(|items| Ctx { items, ..ctx });
                let retry_names: Vec<JsName> = retry_map.keys().cloned().collect();
                let lcx = LowerAllCx {
                    table,
                    names: &retry_names,
                    ctx: retry_ctx.as_ref().unwrap_or(&ctx),
                    plan: &empty_abi,
                    repr,
                    repr_body_overrides: post_dce_out
                        .as_ref()
                        .and_then(|o| o.updated_repr_bodies.as_ref()),
                    soa,
                    pod_flat: env.pod_flat,
                    flat_i64_array: env.flat_i64_array,
                    fat_region,
                    effects: None,
                    windowed_chunk_slice_params: active_global_windowed,
                    has_int_to_ptr,
                    defined,
                    live,
                    fault: None,
                    bigints: bigint_names,
                    vtable_pics: None,
                };
                let opt_cx = OptFuncCx {
                    opts,
                    bounds_facts: None,
                    effects: None,
                };
                let mut retry_work: Vec<LowerWorkItem<'_>> = Vec::with_capacity(retry_map.len());
                for (idx, (name, func)) in retry_map.into_iter().enumerate() {
                    if let Some((key, item)) = table.get_key_value(&name) {
                        if item.jir.interns().is_some()
                            && item.jir.summary().is_some()
                            && item.jir.body_ref().is_some()
                        {
                            let group_idx = item_to_group.get(key).copied();
                            let abi_plan = group_idx
                                .map(|g| &miss_groups[g].abi_plan)
                                .or(Some(&empty_abi));
                            let heap_override = group_idx.and_then(|g| group_heaps[g].as_ref());
                            let windowed_override = group_idx.and_then(|g| {
                                let w = &miss_groups[g].windowed_chunk_slice_params;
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
                let mut retried: BTreeMap<JsName, (Lowered, bool)> =
                    crate::par::map_owned(retry_work, |item_work| {
                        lower_one_item(
                            &lcx,
                            &opt_cx,
                            None,
                            readonly_callees.as_ref(),
                            None,
                            item_work,
                        )
                    })
                    .into_iter()
                    .map(|(_, entry, verified, _)| (entry.0.clone(), (entry, verified)))
                    .collect();
                for (row, verified) in lowered.iter_mut().zip(ast_verified_flags.iter_mut()) {
                    if let Some((rep_row, rep_verified)) = retried.remove(&row.0) {
                        *row = rep_row;
                        *verified = rep_verified;
                    }
                }
            }
        }

        // Prune any spill/sentinel names no longer needed after Phase C fallback.
        let phase_c_max_spills: u32 = miss_groups
            .iter()
            .map(|g| g.abi_plan.registers())
            .max()
            .unwrap_or(0);
        let phase_c_any_sentinel_err: bool =
            miss_groups.iter().any(|g| g.abi_plan.uses_sentinel_err());
        for reg in (phase_c_max_spills + 1)..=initial_max_spills {
            let name = JsName::new(format!("{spill_prefix}{reg}"));
            if !table.contains_key(&name) {
                defined.remove(&name);
                live.remove(&name);
            }
        }
        if initial_any_sentinel_err
            && !phase_c_any_sentinel_err
            && !table.contains_key(sentinel_err)
        {
            defined.remove(sentinel_err);
            live.remove(sentinel_err);
        }
        (
            lowered,
            ast_verified_flags,
            phase_c_max_spills,
            phase_c_any_sentinel_err,
            readonly_callees,
            post_dce_out,
        )
    });

    // Stage 6 synthesis for MISS items: content-hashed clone helpers, `$cr$h*` const refs,
    // whole-program `hoist_consts::run` (in bounded B1 mode) or per-partition content-hashed
    // `hoist_consts::run_partition_scoped`, ES2018 BigInt hoisting + bindings, and `bs$h*`
    // byte-string consts.
    let (
        mut hoisted_consts_by_item,
        mut added_items,
        mut synthesized_names,
        fat_str_opt,
        mut bigints_by_item,
        hoist_touched,
    ) = crate::profile::time("thin_lto.phase_c.stage6", || {
        let mut added_items = false;
        let mut synthesized_names: BTreeSet<JsName> = BTreeSet::new();

        let (hoisted_consts_by_item, fat_str_opt) = crate::profile::time(
            "thin_lto.stage6.collect",
            || {
                // Snapshot per-item hoisted const keys before Stage 6 drains them (only needed for
                // disk cache persistence).
                let mut hoisted_consts_by_item: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
                if cache_enabled {
                    for (name, res, _, _) in &lowered {
                        if let Ok(lowering) = res {
                            if !lowering.hoisted_consts.is_empty() {
                                hoisted_consts_by_item.insert(
                                    name.clone(),
                                    lowering.hoisted_consts.keys().cloned().collect(),
                                );
                            }
                        }
                    }
                }

                let clone_referenced = collect_missing_enum_clone_refs(&lowered, table);
                added_items |= install_enum_clone_helpers(
                    table,
                    defined,
                    live,
                    &mut lowered,
                    &mut ast_verified_flags,
                    miss_offered
                        .iter()
                        .chain(miss_groups.iter().flat_map(|g| g.abi_clones.iter())),
                    &clone_referenced,
                    Some(env.pod_flat),
                    Some(env.flat_i64_array),
                    Some(&env.heap.split_i64_fields),
                    Some(soa),
                    (!repr.committed_iter_types.is_empty()).then_some(&repr.committed_iter_types),
                    Some(&mut synthesized_names),
                );

                let mut const_refs: BTreeMap<JsName, jsast::Expr> = BTreeMap::new();
                for (_, res, _, _) in lowered.iter_mut() {
                    if let Ok(lowering) = res {
                        if !lowering.hoisted_consts.is_empty() {
                            for (const_name, expr) in std::mem::take(&mut lowering.hoisted_consts) {
                                const_refs.entry(const_name).or_insert(expr);
                            }
                        }
                    }
                }
                let passes = PassConfig::from_opts(opts);
                let collect_fat_str_consts = fat_str && passes.is_optimized() && passes.bstr_opt();
                let mut fat_str_opt = fat_str_opt_base.clone();
                if collect_fat_str_consts {
                    for (_, res, _, _) in &lowered {
                        if let Ok(item) = res {
                            if let jsast::Stmt::Const(name, jsast::Expr::Call(callee, args)) =
                                &item.decl
                            {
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
                                        fat_str_opt
                                            .const_bytes
                                            .insert(name.clone(), encoded.clone());
                                    }
                                }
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
                                if let jsast::ArgOrElem::Value(jsast::Expr::Str(encoded)) = &args[0]
                                {
                                    fat_str_opt
                                        .const_bytes
                                        .insert(const_name.as_str().to_owned(), encoded.clone());
                                }
                            }
                        }
                    }
                }
                added_items |= install_hoisted_const_refs(
                    table,
                    defined,
                    live,
                    &mut lowered,
                    &mut ast_verified_flags,
                    const_refs,
                    es2018_target,
                    Some(&mut synthesized_names),
                );
                (hoisted_consts_by_item, fat_str_opt)
            },
        );

        // Whole-program `hoist_consts::run` (slice pooling, internal tag encoding, const table
        // compaction, BigInt prop splitting) when all partitions are decoded in bounded B1 mode;
        // per-partition content-hashed hoisting for large incremental builds.
        let mut hoist_touched = false;
        crate::profile::time("thin_lto.stage6.hoist", || {
            if whole_program_b1_active {
                if PassConfig::from_opts(opts).hoist_consts() {
                    hoist_touched = true;
                    let pre_hoist_keys: BTreeSet<JsName> = table.keys().cloned().collect();
                    let hoisted_any = crate::profile::time("thin_lto.hoist_consts", || {
                        crate::link::hoist_consts::run(
                            table,
                            &mut lowered,
                            defined,
                            live,
                            opts,
                            fat_str,
                        )
                    });
                    if hoisted_any {
                        added_items = true;
                    }
                    for name in table.keys() {
                        if !pre_hoist_keys.contains(name) {
                            synthesized_names.insert(name.clone());
                            added_items = true;
                        }
                    }
                }
            } else if PassConfig::from_opts(opts).hoist_consts()
                && !lowered.is_empty()
                && !miss_groups.is_empty()
            {
                hoist_touched = true;
                crate::profile::time("thin_lto.hoist_consts", || {
                    run_thin_lto_partition_hoist_consts(
                        table,
                        &mut lowered,
                        defined,
                        live,
                        miss_groups.len(),
                        &item_to_group,
                        hit_hoist_synth_names,
                        opts,
                        fat_str,
                        &mut synthesized_names,
                        &mut added_items,
                    );
                });
            }
        });

        // `lower_func` skips BigInt hoisting when `opts.is_optimized()` is true, expecting Stage 6
        // to run it on every lowered function declaration.
        let bigints_by_item = crate::profile::time("thin_lto.stage6.bigint", || {
            if opts.is_optimized() {
                if let Some(names) = bigint_names {
                    hoist_bigints_in_lowered(&mut lowered, names, true);
                }
            }

            let mut bigints_by_item: BTreeMap<JsName, Vec<String>> = BTreeMap::new();
            for (idx, (name, res, _, _)) in lowered.iter().enumerate() {
                if let Ok(lowering) = res {
                    if !lowering.bigints.is_empty() {
                        ast_verified_flags[idx] = false;
                        let list: Vec<String> = lowering.bigints.iter().cloned().collect();
                        all_bigints.extend(list.iter().cloned());
                        if cache_enabled {
                            bigints_by_item.insert(name.clone(), list);
                        }
                    }
                }
            }
            // Attach any ES2018 BigInt digits used by private ABI clones onto their canonical
            // source item in the same partition so 100%-warm cache hits always synthesize those
            // BigInt bindings.
            if cache_enabled {
                for group in &miss_groups {
                    for (clone, source) in group.abi_plan.clones() {
                        if let Some(clone_bigints) = bigints_by_item.remove(clone) {
                            let entry = bigints_by_item.entry(source.clone()).or_default();
                            entry.extend(clone_bigints);
                            entry.sort();
                            entry.dedup();
                        }
                    }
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
            bigints_by_item
        });
        (
            hoisted_consts_by_item,
            added_items,
            synthesized_names,
            fat_str_opt,
            bigints_by_item,
            hoist_touched,
        )
    });

    struct ThinLtoPreparedCommit {
        commit: PreparedCommit,
        cached_item: Option<Box<CachedItem>>,
    }

    // Stage 7a: parallel `prepare_apply` with parallel per-partition speed-coalescing recursion
    // detection, parallel `CachedItem` preparation (skipped when caching is disabled), and exact
    // active spill/sentinel verification config.
    let ordered_commits: Vec<ThinLtoPreparedCommit> =
        crate::profile::time("thin_lto.phase_c.prepare_apply", || {
            let passes = PassConfig::from_opts(opts);
            let needs_telemetry = opts.needs_lane_telemetry();
            let run_post_opt = passes.post_opt();

            let is_size_mode = opts.profile == Some(crate::opts::Profile::ReleaseSize);
            let recursive_fns: Option<std::collections::HashSet<String>> =
                crate::profile::time("thin_lto.prepare.recursive", || {
                    let needs_speed_coalesce = !is_size_mode
                        && run_post_opt
                        && opts.is_optimized()
                        && lowered.iter().any(|(_, res, _, _)| {
                            res.as_ref().is_ok_and(|item| {
                                has_coalesce_uninit_threshold(
                                    &item.decl,
                                    crate::lower::js::post_opt::CoalescePolicy::Speed {
                                        is_recursive: true,
                                    },
                                )
                            })
                        });
                    needs_speed_coalesce.then(|| {
                        let mut decl_by_name =
                            crate::link::thin_lto::stage1::FastStrMap::with_capacity_and_hasher(
                                lowered.len(),
                                crate::link::thin_lto::stage1::FastStrBuildHasher,
                            );
                        for (name, res, _, _) in &lowered {
                            if let Ok(item) = res {
                                decl_by_name.insert(name.as_str(), &item.decl);
                            }
                        }
                        let compute_group =
                            |group: &crate::link::thin_lto::stage2::ThinLtoMissGroup| {
                                let group_decls: Vec<&jsast::Stmt> = group
                                    .offered_items
                                    .iter()
                                    .chain(group.abi_clones.iter())
                                    .filter_map(|name| decl_by_name.get(name.as_str()).copied())
                                    .collect();
                                if group_decls.is_empty() {
                                    std::collections::HashSet::new()
                                } else {
                                    crate::lower::js::post_opt::recursive_function_names(
                                        group_decls,
                                    )
                                }
                            };
                        if miss_groups.len() > 1 && crate::par::num_threads() > 1 {
                            let mut group_order: Vec<usize> = (0..miss_groups.len()).collect();
                            group_order.sort_unstable_by_key(|&g| {
                                (
                                    std::cmp::Reverse(
                                        miss_groups[g].offered_items.len()
                                            + miss_groups[g].abi_clones.len(),
                                    ),
                                    g,
                                )
                            });
                            let mut combined = std::collections::HashSet::new();
                            for part_rec in
                                crate::par::map(&group_order, |&g| compute_group(&miss_groups[g]))
                            {
                                combined.extend(part_rec);
                            }
                            combined
                        } else if miss_groups.len() == 1 && crate::par::num_threads() > 1 {
                            let group = &miss_groups[0];
                            let group_decls: Vec<&jsast::Stmt> = group
                                .offered_items
                                .iter()
                                .chain(group.abi_clones.iter())
                                .filter_map(|name| decl_by_name.get(name.as_str()).copied())
                                .collect();
                            if group_decls.is_empty() {
                                std::collections::HashSet::new()
                            } else {
                                crate::lower::js::post_opt::recursive_function_names_par(
                                    &group_decls,
                                )
                            }
                        } else {
                            let mut combined = std::collections::HashSet::new();
                            for group in &miss_groups {
                                combined.extend(compute_group(group));
                            }
                            combined
                        }
                    })
                });

            let active_spill_names: Vec<JsName> = (1..=phase_c_max_spills)
                .map(|r| JsName::new(format!("{spill_prefix}{r}")))
                .collect();
            let active_sentinel_err: Option<&str> =
                phase_c_any_sentinel_err.then_some(sentinel_err.as_str());

            let mut ordered_commits: Vec<ThinLtoPreparedCommit> = {
                let verify_cfg = crate::opt::witness::enabled().then(|| {
                    let mut known_globals: BTreeSet<&str> =
                        defined.iter().map(JsName::as_str).collect();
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
                    defined,
                    live,
                    opts,
                    fat_str_opt: &fat_str_opt,
                    plain_box_only,
                    verify_cfg: verify_cfg.as_ref(),
                };

                let total = lowered.len();
                let work = crate::profile::time("thin_lto.prepare.sort_weight", || {
                    sort_lowered_by_work_weight(lowered, ast_verified_flags)
                });
                let prepared = crate::profile::time("thin_lto.prepare.workers", || {
                    crate::par::map_owned(
                        work,
                        |(idx, (name, lowering_res, stats, alloc), ast_verified)| {
                            let js_alloc_json = if needs_telemetry {
                                lowering_res.as_ref().ok().map(|lowered_item| {
                                    crate::analysis::js_alloc::JsAllocSites::of_with_origins(
                                        &lowered_item.decl,
                                        &lowered_item.js_alloc_origins,
                                    )
                                    .to_json()
                                })
                            } else {
                                None
                            };
                            let is_recursive = recursive_fns
                                .as_ref()
                                .is_some_and(|set| set.contains(name.as_str()));
                            let item_abi_plan =
                                item_to_group.get(&name).map(|&g| &miss_groups[g].abi_plan);
                            let item_fat = fat_region.is_fat(&name, fat_str, item_abi_plan);
                            let (action, cached_item) = match table.get(&name) {
                                None => (CommitAction::Missing, None),
                                Some(item) => match lowering_res {
                                    Err(decline) => (CommitAction::Declined(decline), None),
                                    Ok(lowered_item) => match prepare_apply(
                                        item,
                                        lowered_item,
                                        &apply_ctx,
                                        ApplyFlags {
                                            fat_str: item_fat,
                                            is_recursive,
                                            ast_verified,
                                            hoist_touched,
                                        },
                                    ) {
                                        Ok(ready) => {
                                            let cached_item =
                                                if cache_enabled && miss_set.contains(&name) {
                                                    Some(Box::new(CachedItem {
                                                        name: name.clone(),
                                                        js: ready.js.clone(),
                                                        refs: ready.refs.iter().cloned().collect(),
                                                        map: ready.map.clone(),
                                                        dts: ready.dts.clone(),
                                                        zombies: ready
                                                            .zombies
                                                            .iter()
                                                            .map(CachedZombie::from)
                                                            .collect(),
                                                        bigints: Vec::new(),
                                                        refs_changed: ready.applied.refs_changed,
                                                        needs_box_sym_non_enum:
                                                            body_ref_needs_box_sym_non_enum(
                                                                item.jir.body_ref(),
                                                                item.jir.interns(),
                                                            ),
                                                    }))
                                                } else {
                                                    None
                                                };
                                            (CommitAction::Applied(Box::new(ready)), cached_item)
                                        }
                                        Err((message, decline)) => {
                                            (CommitAction::Refused { message, decline }, None)
                                        }
                                    },
                                },
                            };
                            (
                                idx,
                                ThinLtoPreparedCommit {
                                    commit: PreparedCommit {
                                        name,
                                        stats,
                                        alloc,
                                        js_alloc_json,
                                        action,
                                    },
                                    cached_item,
                                },
                            )
                        },
                    )
                });
                let mut ordered: Vec<Option<ThinLtoPreparedCommit>> =
                    (0..total).map(|_| None).collect();
                for (idx, commit) in prepared {
                    ordered[idx] = Some(commit);
                }
                ordered
                    .into_iter()
                    .map(|slot| slot.expect("every ThinLTO commit item prepared"))
                    .collect()
            };

            // Late fail-closed check: if Stage 7 `prepare_apply` / `verify_ast` refused any item
            // in a partition with a non-empty `AbiPlan`, roll back that partition to baseline
            // `AbiPlan::default()` before mutating `table` or emitting any diagnostic to `dcx`.
            let late_failed_groups: BTreeSet<usize> = ordered_commits
                .iter()
                .filter_map(|entry| {
                    if matches!(
                        entry.commit.action,
                        CommitAction::Declined(_) | CommitAction::Refused { .. }
                    ) {
                        let &g_idx = item_to_group.get(&entry.commit.name)?;
                        (!miss_groups[g_idx].abi_plan.is_empty()).then_some(g_idx)
                    } else {
                        None
                    }
                })
                .collect();
            if !late_failed_groups.is_empty() {
                let mut removed_clones: BTreeSet<JsName> = BTreeSet::new();
                let mut retry_map: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> =
                    BTreeMap::new();
                for &g_idx in &late_failed_groups {
                    let group = &mut miss_groups[g_idx];
                    for clone in group.abi_clones.drain(..) {
                        table.remove(&clone);
                        defined.remove(&clone);
                        live.remove(&clone);
                        synthesized_names.remove(&clone);
                        item_to_group.remove(&clone);
                        removed_clones.insert(clone);
                    }
                    group.abi_plan = AbiPlan::default();
                    if !group.pre_abi_windowed_chunk_slice_params.is_empty()
                        || !group.windowed_fallback_touched.is_empty()
                    {
                        group.windowed_chunk_slice_params =
                            std::mem::take(&mut group.pre_abi_windowed_chunk_slice_params);
                    }
                    for (name, pre_res) in std::mem::take(&mut group.pre_abi_touched) {
                        retry_map.insert(
                            name,
                            pre_res.map(VerifiedFunc::into_abi_rewritten_unchanged),
                        );
                    }
                    for (name, fb_res) in std::mem::take(&mut group.windowed_fallback_touched) {
                        retry_map.entry(name).or_insert(fb_res);
                    }
                }
                if whole_program_b1_active && !windowed_fallback_funcs.is_empty() {
                    active_global_windowed = pre_abi_windowed_chunk_slice_params;
                    for (name, fb_res) in std::mem::take(&mut windowed_fallback_funcs) {
                        if !removed_clones.contains(&name) {
                            retry_map.entry(name).or_insert(fb_res);
                        }
                    }
                }
                let late_readonly_callees = filter_readonly_callees_after_rollback(
                    readonly_callees.as_ref(),
                    &removed_clones,
                );
                let late_max_spills: u32 = miss_groups
                    .iter()
                    .map(|g| g.abi_plan.registers())
                    .max()
                    .unwrap_or(0);
                let late_any_sentinel_err: bool =
                    miss_groups.iter().any(|g| g.abi_plan.uses_sentinel_err());
                for reg in (late_max_spills + 1)..=phase_c_max_spills {
                    let name = JsName::new(format!("{spill_prefix}{reg}"));
                    if !table.contains_key(&name) {
                        defined.remove(&name);
                        live.remove(&name);
                    }
                }
                if phase_c_any_sentinel_err
                    && !late_any_sentinel_err
                    && !table.contains_key(sentinel_err)
                {
                    defined.remove(sentinel_err);
                    live.remove(sentinel_err);
                }
                if !removed_clones.is_empty() {
                    ordered_commits.retain(|entry| !removed_clones.contains(&entry.commit.name));
                }
                if !retry_map.is_empty() {
                    if let Some(post) = post_dce_out.as_ref() {
                        apply_post_dce_to_retry_map(table, &mut retry_map, post);
                    }
                    let retry_ctx = post_dce_out
                        .as_ref()
                        .and_then(|o| o.updated_items.as_ref())
                        .map(|items| Ctx { items, ..ctx });
                    let retry_names: Vec<JsName> = retry_map.keys().cloned().collect();
                    let (mut retry_lowered, mut retry_ast_verified): (Vec<Lowered>, Vec<bool>) = {
                        let lcx = LowerAllCx {
                            table,
                            names: &retry_names,
                            ctx: retry_ctx.as_ref().unwrap_or(&ctx),
                            plan: &empty_abi,
                            repr,
                            repr_body_overrides: post_dce_out
                                .as_ref()
                                .and_then(|o| o.updated_repr_bodies.as_ref()),
                            soa,
                            pod_flat: env.pod_flat,
                            flat_i64_array: env.flat_i64_array,
                            fat_region,
                            effects: None,
                            windowed_chunk_slice_params: active_global_windowed,
                            has_int_to_ptr,
                            defined,
                            live,
                            fault: None,
                            bigints: bigint_names,
                            vtable_pics: None,
                        };
                        let opt_cx = OptFuncCx {
                            opts,
                            bounds_facts: None,
                            effects: None,
                        };
                        let mut retry_work: Vec<LowerWorkItem<'_>> =
                            Vec::with_capacity(retry_map.len());
                        for (idx, (name, func)) in retry_map.into_iter().enumerate() {
                            if let Some((key, item)) = table.get_key_value(&name) {
                                if item.jir.interns().is_some()
                                    && item.jir.summary().is_some()
                                    && item.jir.body_ref().is_some()
                                {
                                    let group_idx = item_to_group.get(key).copied();
                                    let abi_plan = group_idx
                                        .map(|g| &miss_groups[g].abi_plan)
                                        .or(Some(&empty_abi));
                                    let heap_override =
                                        group_idx.and_then(|g| group_heaps[g].as_ref());
                                    let windowed_override = group_idx.and_then(|g| {
                                        let w = &miss_groups[g].windowed_chunk_slice_params;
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
                        retry_work
                            .into_iter()
                            .map(|w| {
                                let (_, entry, verified, _) = lower_one_item(
                                    &lcx,
                                    &opt_cx,
                                    None,
                                    late_readonly_callees.as_ref(),
                                    None,
                                    w,
                                );
                                (entry, verified)
                            })
                            .unzip()
                    };
                    let mut retry_const_refs: BTreeMap<JsName, jsast::Expr> = BTreeMap::new();
                    for (name, res, _, _) in retry_lowered.iter_mut() {
                        if let Ok(lowering) = res {
                            if !lowering.hoisted_consts.is_empty() {
                                if cache_enabled {
                                    hoisted_consts_by_item.insert(
                                        name.clone(),
                                        lowering.hoisted_consts.keys().cloned().collect(),
                                    );
                                }
                                for (const_name, expr) in
                                    std::mem::take(&mut lowering.hoisted_consts)
                                {
                                    retry_const_refs.entry(const_name).or_insert(expr);
                                }
                            }
                        }
                    }
                    added_items |= install_hoisted_const_refs(
                        table,
                        defined,
                        live,
                        &mut retry_lowered,
                        &mut retry_ast_verified,
                        retry_const_refs,
                        es2018_target,
                        Some(&mut synthesized_names),
                    );
                    let retry_hoist_touched = PassConfig::from_opts(opts).hoist_consts();
                    if retry_hoist_touched {
                        let reserved_names: BTreeSet<JsName> = defined
                            .iter()
                            .filter(|name| {
                                !hit_hoist_synth_names.contains(*name)
                                    && !synthesized_names.contains(*name)
                            })
                            .cloned()
                            .collect();
                        let synth_items = crate::link::hoist_consts::run_partition_scoped(
                            &mut retry_lowered,
                            opts,
                            fat_str,
                            &reserved_names,
                        );
                        insert_partition_hoist_items(
                            synth_items,
                            table,
                            defined,
                            live,
                            &mut synthesized_names,
                            &mut added_items,
                        );
                    }
                    if opts.is_optimized() {
                        if let Some(names) = bigint_names {
                            hoist_bigints_in_lowered(&mut retry_lowered, names, false);
                        }
                    }
                    for (idx, (name, res, _, _)) in retry_lowered.iter().enumerate() {
                        if let Ok(lowering) = res {
                            if !lowering.bigints.is_empty() {
                                retry_ast_verified[idx] = false;
                                let list: Vec<String> = lowering.bigints.iter().cloned().collect();
                                all_bigints.extend(list.iter().cloned());
                                if cache_enabled {
                                    bigints_by_item.insert(name.clone(), list);
                                }
                            } else if cache_enabled {
                                bigints_by_item.remove(name);
                            }
                        }
                    }
                    if let Some(names) = bigint_names {
                        if !all_bigints.is_empty() {
                            for constant in names.support(opts).into_iter().chain(
                                all_bigints
                                    .iter()
                                    .filter_map(|digits| names.item(digits, opts)),
                            ) {
                                defined.insert(constant.name.clone());
                                live.insert(constant.name.clone());
                                if let std::collections::btree_map::Entry::Vacant(slot) =
                                    table.entry(constant.name.clone())
                                {
                                    slot.insert(constant);
                                    added_items = true;
                                }
                            }
                        }
                    }
                    let late_spill_names: Vec<JsName> = (1..=late_max_spills)
                        .map(|r| JsName::new(format!("{spill_prefix}{r}")))
                        .collect();
                    let late_sentinel_err: Option<&str> =
                        late_any_sentinel_err.then_some(sentinel_err.as_str());
                    let retry_verify_cfg = crate::opt::witness::enabled().then(|| {
                        let mut known_globals: BTreeSet<&str> =
                            defined.iter().map(JsName::as_str).collect();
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
                        defined,
                        live,
                        opts,
                        fat_str_opt: &fat_str_opt,
                        plain_box_only,
                        verify_cfg: retry_verify_cfg.as_ref(),
                    };
                    let mut replacement_commits: BTreeMap<JsName, ThinLtoPreparedCommit> =
                        retry_lowered
                            .into_iter()
                            .zip(retry_ast_verified)
                            .map(|((name, lowering_res, stats, alloc), ast_verified)| {
                                let js_alloc_json = if needs_telemetry {
                                    lowering_res.as_ref().ok().map(|lowered_item| {
                                        crate::analysis::js_alloc::JsAllocSites::of_with_origins(
                                            &lowered_item.decl,
                                            &lowered_item.js_alloc_origins,
                                        )
                                        .to_json()
                                    })
                                } else {
                                    None
                                };
                                let is_recursive = recursive_fns
                                    .as_ref()
                                    .is_some_and(|set| set.contains(name.as_str()));
                                let item_abi_plan =
                                    item_to_group.get(&name).map(|&g| &miss_groups[g].abi_plan);
                                let item_fat = fat_region.is_fat(&name, fat_str, item_abi_plan);
                                let (action, cached_item) = match table.get(&name) {
                                    None => (CommitAction::Missing, None),
                                    Some(item) => match lowering_res {
                                        Err(decline) => (CommitAction::Declined(decline), None),
                                        Ok(lowered_item) => match prepare_apply(
                                            item,
                                            lowered_item,
                                            &retry_apply_ctx,
                                            ApplyFlags {
                                                fat_str: item_fat,
                                                is_recursive,
                                                ast_verified,
                                                hoist_touched: retry_hoist_touched,
                                            },
                                        ) {
                                            Ok(ready) => {
                                                let cached_item = if cache_enabled
                                                    && miss_set.contains(&name)
                                                {
                                                    Some(Box::new(CachedItem {
                                                        name: name.clone(),
                                                        js: ready.js.clone(),
                                                        refs: ready.refs.iter().cloned().collect(),
                                                        map: ready.map.clone(),
                                                        dts: ready.dts.clone(),
                                                        zombies: ready
                                                            .zombies
                                                            .iter()
                                                            .map(CachedZombie::from)
                                                            .collect(),
                                                        bigints: Vec::new(),
                                                        refs_changed: ready.applied.refs_changed,
                                                        needs_box_sym_non_enum:
                                                            body_ref_needs_box_sym_non_enum(
                                                                item.jir.body_ref(),
                                                                item.jir.interns(),
                                                            ),
                                                    }))
                                                } else {
                                                    None
                                                };
                                                (
                                                    CommitAction::Applied(Box::new(ready)),
                                                    cached_item,
                                                )
                                            }
                                            Err((message, decline)) => {
                                                (CommitAction::Refused { message, decline }, None)
                                            }
                                        },
                                    },
                                };
                                (
                                    name.clone(),
                                    ThinLtoPreparedCommit {
                                        commit: PreparedCommit {
                                            name,
                                            stats,
                                            alloc,
                                            js_alloc_json,
                                            action,
                                        },
                                        cached_item,
                                    },
                                )
                            })
                            .collect();
                    for entry in &mut ordered_commits {
                        if let Some(replacement) = replacement_commits.remove(&entry.commit.name) {
                            *entry = replacement;
                        }
                    }
                    ordered_commits.extend(replacement_commits.into_values());
                }
            }
            ordered_commits
        });

    // Stage 7b: install finalized JS into `table`, assemble outcomes/cached_items, and add SoA
    // helpers.
    crate::profile::time("thin_lto.phase_c.commit", || {
        let mut all_surviving_clones: BTreeSet<JsName> = BTreeSet::new();
        let mut part_abi_summary: BTreeMap<usize, PartitionAbiSummary> = BTreeMap::new();
        for group in &miss_groups {
            for clone in &group.abi_clones {
                all_surviving_clones.insert(clone.clone());
                synthesized_names.insert(clone.clone());
                added_items = true;
            }
            if let Some(part_idx) = group.part_idx {
                part_abi_summary.insert(
                    part_idx,
                    PartitionAbiSummary {
                        spills_used: group.abi_plan.registers(),
                        uses_sentinel_err: group.abi_plan.uses_sentinel_err(),
                        abi_clones: group.abi_clones.clone(),
                    },
                );
            }
        }

        let mut cached_items: BTreeMap<JsName, CachedItem> = BTreeMap::new();
        let mut outcomes: BTreeMap<JsName, ThinLtoItemOutcome> = BTreeMap::new();
        let mut declined_items: BTreeSet<JsName> = BTreeSet::new();
        let mut item_witnesses: BTreeMap<JsName, (u32, u32)> = BTreeMap::new();

        for ThinLtoPreparedCommit {
            commit: prepared,
            cached_item,
        } in ordered_commits
        {
            let Some(item) = table.get_mut(&prepared.name) else {
                continue;
            };
            let class = item.jir.summary().map(|s| s.class()).unwrap_or_default();
            let mut rec = prepared.stats.witnesses_recorded;
            let mut fail = prepared.stats.witnesses_failed;
            match prepared.action {
                CommitAction::Missing => continue,
                CommitAction::Applied(ready) => {
                    let applied = ready.install(item);
                    if let Some(mut cached) = cached_item {
                        cached.bigints = bigints_by_item.remove(&prepared.name).unwrap_or_default();
                        cached_items.insert(prepared.name.clone(), *cached);
                    }
                    if rec > 0 || fail > 0 {
                        item_witnesses.insert(prepared.name.clone(), (rec, fail));
                    }
                    outcomes.insert(
                        prepared.name,
                        ThinLtoItemOutcome::Applied {
                            class,
                            bytes_jir: applied.bytes,
                            bytes_min: applied.bytes_min,
                            refs_changed: applied.refs_changed,
                            stats: prepared.stats,
                            alloc_json: prepared.alloc,
                            js_alloc_json: prepared.js_alloc_json,
                        },
                    );
                }
                CommitAction::Declined(decline) => {
                    let is_miss_offered = miss_set.contains(&prepared.name);
                    let is_abi_clone = all_surviving_clones.contains(&prepared.name);
                    if matches!(decline, Decline::Proof(_)) {
                        fail = fail.max(1);
                    }
                    if rec > 0 || fail > 0 {
                        item_witnesses.insert(prepared.name.clone(), (rec, fail));
                    }
                    emit_lowering_declined_diag(
                        dcx,
                        &prepared.name,
                        Some(&decline),
                        table.get(&prepared.name),
                        Some(&*table),
                    );
                    if is_miss_offered || is_abi_clone {
                        declined_items.insert(prepared.name.clone());
                    }
                    outcomes.insert(
                        prepared.name,
                        ThinLtoItemOutcome::Declined {
                            class,
                            decline,
                            refs_equal: true,
                        },
                    );
                }
                CommitAction::Refused { message, decline } => {
                    let is_miss_offered = miss_set.contains(&prepared.name);
                    let is_abi_clone = all_surviving_clones.contains(&prepared.name);
                    if matches!(decline, Decline::Proof(_)) {
                        rec = rec.saturating_add(1);
                        fail = fail.max(1);
                    }
                    if rec > 0 || fail > 0 {
                        item_witnesses.insert(prepared.name.clone(), (rec, fail));
                    }
                    dcx.err(message);
                    emit_lowering_declined_diag(
                        dcx,
                        &prepared.name,
                        Some(&decline),
                        table.get(&prepared.name),
                        Some(&*table),
                    );
                    if is_miss_offered || is_abi_clone {
                        declined_items.insert(prepared.name.clone());
                    }
                    outcomes.insert(
                        prepared.name,
                        ThinLtoItemOutcome::Declined {
                            class,
                            decline,
                            refs_equal: false,
                        },
                    );
                }
            }
        }

        if !soa.is_empty() {
            let all_soa_helpers: BTreeSet<JsName> = soa.all_helper_names().into_iter().collect();
            let mut referenced: BTreeSet<JsName> = BTreeSet::new();
            for item in table.values() {
                for r in &item.refs {
                    if all_soa_helpers.contains(r) {
                        referenced.insert(r.clone());
                    }
                }
            }
            let existing: BTreeSet<JsName> = all_soa_helpers
                .into_iter()
                .filter(|name| table.contains_key(name))
                .collect();
            let soa_helper_items =
                crate::lower::js::soa::needed_helper_items(soa, &referenced, &existing);
            for helper in soa_helper_items {
                defined.insert(helper.name.clone());
                live.insert(helper.name.clone());
                synthesized_names.insert(helper.name.clone());
                if let std::collections::btree_map::Entry::Vacant(slot) =
                    table.entry(helper.name.clone())
                {
                    slot.insert(helper);
                    added_items = true;
                }
            }
        }

        let mut any_needs_box_sym_non_enum = false;
        for name in miss_offered {
            let Some(item) = table.get(name) else {
                any_needs_box_sym_non_enum = true;
                break;
            };
            if body_ref_needs_box_sym_non_enum(item.jir.body_ref(), item.jir.interns()) {
                any_needs_box_sym_non_enum = true;
                break;
            }
        }

        let abi_json = if opts.needs_lane_telemetry() {
            AbiPlan::json_merged(miss_groups.iter().map(|g| &g.abi_plan), true)
        } else {
            None
        };

        ThinLtoLowerBatchOutput {
            cached_items,
            outcomes,
            declined_items,
            synthesized_names,
            hoisted_consts_by_item,
            item_witnesses,
            part_abi_summary,
            abi_json,
            added_items,
            any_needs_box_sym_non_enum,
        }
    })
}

#[cfg(test)]
pub(super) fn run_partitioned_baseline(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    cache_dir: &std::path::Path,
) -> LaneRun {
    let default_cgu = crate::link::partition::CguPartitionMap::default();
    run_partitioned_baseline_with_cgu(dcx, table, reachable, opts, cache_dir, &default_cgu)
}

pub(super) fn run_partitioned_baseline_with_cgu(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    cache_dir: &std::path::Path,
    cgu_map: &crate::link::partition::CguPartitionMap,
) -> LaneRun {
    let _lane_scope = crate::profile::scope("lane.total");
    let runner = DriverBaselineRunner;
    let res = crate::link::partition::run_baseline_with_cgu(
        dcx, table, reachable, opts, cache_dir, cgu_map, &runner,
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
    }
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
            &opts.roots,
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
        crate::analysis::str_provenance::probe_fat_str_witness(
            input.table,
            &funcs,
            input.complete_candidates,
            &input.opts.roots,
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

#[expect(
    clippy::too_many_lines,
    reason = "baseline miss batch executes Phase A/C, Stage 6 synthesis, and Stage 7 commit in one cohesive sequence"
)]
fn lower_partition_miss_batch(
    input: crate::link::partition::MissBatchInput<'_>,
) -> crate::link::partition::MissBatchOutput {
    use crate::link::partition::cache::{CachedItem, CachedZombie};
    use crate::link::partition::{
        body_needs_box_sym_non_enum, compute_fn_body_meta_facts, compute_item_meta_facts,
        func_uses_type_id, BaselineItemOutcome, ItemMetaFacts, MissBatchOutput,
    };
    use crate::lower::fast_dev::{try_lower_fn, FastDevInput, FastDevItem, FastDevOutcome};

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
    let (mut items_idx, mut drop_glue_idx, mut vtables_idx, core_crate_ids) =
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

    let mut fast_dev_hits: Vec<(JsName, FastDevItem, ItemMetaFacts)> = Vec::new();
    let allow_fast_dev =
        opts.use_fast_dev() && !opts.needs_lane_telemetry() && !crate::opt::witness::enabled();
    let fallback_offered: Vec<JsName> = if allow_fast_dev && !miss_offered.is_empty() {
        let pre_built_ref = pre_built_funcs.as_ref();
        let results: Vec<Option<(FastDevItem, ItemMetaFacts)>> =
            crate::profile::time("lane.C.fast_dev", || {
                crate::par::map(miss_offered, |name| {
                    let item = table.get(name)?;
                    let body = item.jir.body()?.as_fn()?;
                    let interns = item.jir.interns()?;
                    if let Some(pre) = pre_built_ref {
                        if let Some(Ok(func)) = pre.get(name) {
                            if func_uses_type_id(func, interns) {
                                return None;
                            }
                        }
                    }
                    let meta = compute_fn_body_meta_facts(item, body, interns);
                    if meta.uses_type_id || (need_type_id_fold && meta.has_zero_arg_bool_or_tid) {
                        return None;
                    }
                    let FastDevOutcome::Emitted(fast_item) = try_lower_fn(&FastDevInput {
                        name,
                        body,
                        interns,
                        origins: item.jir.origins(),
                        table: &interns.types,
                        items: &items_idx,
                        drop_glue: &drop_glue_idx,
                        opts,
                        fat_str: plan.fat_str,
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
        let mut fallback = Vec::new();
        for (name, res) in miss_offered.iter().zip(results) {
            match res {
                Some((fast_item, meta)) => fast_dev_hits.push((name.clone(), fast_item, meta)),
                None => fallback.push(name.clone()),
            }
        }
        fallback
    } else {
        miss_offered.to_vec()
    };

    let fallback_set: BTreeSet<JsName> = fallback_offered.iter().cloned().collect();
    let has_custom_allocator = crate::opt::tail_call::table_has_custom_allocator(table);

    let mut funcs = if fallback_offered.is_empty() {
        BTreeMap::new()
    } else if let Some(mut all_funcs) = pre_built_funcs {
        all_funcs.retain(|name, _| miss_set.contains(name));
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
                &core_crate_ids,
                &mut items_idx,
                &mut drop_glue_idx,
                &mut vtables_idx,
            );
        }
        all_funcs.retain(|name, _| fallback_set.contains(name));
        all_funcs
    } else {
        let mut built = {
            let build_ctx = Ctx {
                opts,
                items: &items_idx,
                drop_glue: &drop_glue_idx,
                vtables: &vtables_idx,
                byte_views: heap_state.byte_views,
                heap: &heap_state.heap,
                fat_str: plan.fat_str,
                track_panic_unwind: plan.track_panic_unwind,
            };
            build_funcs(table, &fallback_offered, &build_ctx)
        };
        let any_miss_type_id = built.iter().any(|(name, res)| {
            res.as_ref()
                .ok()
                .zip(table.get(name).and_then(|it| it.jir.interns()))
                .is_some_and(|(func, interns)| func_uses_type_id(func, interns))
        });
        if need_type_id_fold || any_miss_type_id {
            let helper_names =
                crate::link::partition::collect_zero_arg_callees(table, &fallback_offered);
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
                        dcx.err(format!(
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
                    &core_crate_ids,
                    &mut items_idx,
                    &mut drop_glue_idx,
                    &mut vtables_idx,
                );
            }
            if !helper_names.is_empty() {
                let extra_ctx = Ctx {
                    opts,
                    items: &items_idx,
                    drop_glue: &drop_glue_idx,
                    vtables: &vtables_idx,
                    byte_views: heap_state.byte_views,
                    heap: &heap_state.heap,
                    fat_str: plan.fat_str,
                    track_panic_unwind: plan.track_panic_unwind,
                };
                let extra_funcs = build_funcs(table, &helper_names, &extra_ctx);
                for (k, v) in extra_funcs {
                    built.entry(k).or_insert(v);
                }
            }
            crate::opt::type_id_fold::fold_const_type_id_branches(table, live, &mut built);
            built.retain(|name, _| fallback_set.contains(name));
        }
        let drop_helpers = crate::opt::tail_call::collect_box_drop_wrapper_callees(
            table,
            &fallback_offered,
            Some(&miss_set),
        );
        if !drop_helpers.is_empty() {
            let to_build: Vec<JsName> = drop_helpers
                .into_iter()
                .filter(|h| !built.contains_key(h))
                .collect();
            if !to_build.is_empty() {
                let extra_ctx = Ctx {
                    opts,
                    items: &items_idx,
                    drop_glue: &drop_glue_idx,
                    vtables: &vtables_idx,
                    byte_views: heap_state.byte_views,
                    heap: &heap_state.heap,
                    fat_str: plan.fat_str,
                    track_panic_unwind: plan.track_panic_unwind,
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
                &core_crate_ids,
                &mut items_idx,
                &mut drop_glue_idx,
                &mut vtables_idx,
            );
        }
        built.retain(|name, _| fallback_set.contains(name));
        built
    };

    if !funcs.is_empty() {
        let _ = crate::opt::tail_call::run_self_tail_calls(table, &mut funcs, None, None);
    }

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
    let empty_fat_region = InstalledFatRegion::default();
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
        vtables: &vtables_idx,
        byte_views: heap_state.byte_views,
        heap: &heap_state.heap,
        fat_str: plan.fat_str,
        track_panic_unwind: plan.track_panic_unwind,
    };

    let (mut lowered, mut ast_verified_flags, _retry) = if fallback_offered.is_empty() {
        (Vec::new(), Vec::new(), false)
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
            fat_region: &empty_fat_region,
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
    let mut bigints_by_item: BTreeMap<JsName, Vec<String>> = BTreeMap::new();
    let mut hoisted_consts_by_item: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
    let mut needs_box_sym_by_item: BTreeMap<JsName, bool> = BTreeMap::new();
    for (name, res, _, _) in &lowered {
        needs_box_sym_by_item.insert(
            name.clone(),
            body_needs_box_sym_non_enum(
                table.get(name).and_then(|it| it.jir.body()),
                table.get(name).and_then(|it| it.jir.interns()),
            ),
        );
        if let Ok(lowering) = res {
            if !lowering.bigints.is_empty() {
                let list: Vec<String> = lowering.bigints.iter().cloned().collect();
                all_bigints.extend(list.iter().cloned());
                bigints_by_item.insert(name.clone(), list);
            }
            if !lowering.hoisted_consts.is_empty() {
                hoisted_consts_by_item.insert(
                    name.clone(),
                    lowering.hoisted_consts.keys().cloned().collect(),
                );
            }
        }
    }

    // Stage 6 synthesis for MISS items (large-enum clone helpers, promoted const refs, and ES2018
    // BigInt bindings).
    let mut added_items = false;
    let mut synthesized_names: BTreeSet<JsName> = BTreeSet::new();

    let clone_referenced = collect_missing_enum_clone_refs(&lowered, table);
    added_items |= install_enum_clone_helpers(
        table,
        defined,
        live,
        &mut lowered,
        &mut ast_verified_flags,
        miss_offered,
        &clone_referenced,
        Some(&empty_pod_flat),
        Some(&empty_flat_i64_array),
        None,
        None,
        None,
        Some(&mut synthesized_names),
    );

    let mut const_refs: BTreeMap<JsName, jsast::Expr> = BTreeMap::new();
    for (_, res, _, _) in lowered.iter_mut() {
        if let Ok(lowering) = res {
            for (const_name, expr) in std::mem::take(&mut lowering.hoisted_consts) {
                const_refs.entry(const_name).or_insert(expr);
            }
        }
    }
    let es2018_target = !opts.ecma_target.supports_bigint_literals();
    added_items |= install_hoisted_const_refs(
        table,
        defined,
        live,
        &mut lowered,
        &mut ast_verified_flags,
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
        table,
        defined,
        live,
        opts,
        plan.fat_str,
        false,
        &empty_fat_region,
        &empty_abi,
        &empty_fat_str_opt,
        lowered,
        ast_verified_flags,
        false,
    );

    let mut cached_items: BTreeMap<JsName, CachedItem> = BTreeMap::new();
    let mut outcomes: BTreeMap<JsName, BaselineItemOutcome> = BTreeMap::new();
    let mut declined_items: BTreeSet<JsName> = BTreeSet::new();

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
        cached_items.insert(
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
            },
        );
        outcomes.insert(
            name,
            BaselineItemOutcome::Applied {
                class,
                bytes_jir,
                refs_changed,
            },
        );
    }

    for prepared in prepared_commits {
        let Some(item) = table.get_mut(&prepared.name) else {
            continue;
        };
        let is_miss_offered = miss_set.contains(&prepared.name);
        let class = item.jir.summary().map(|s| s.class()).unwrap_or_default();
        match prepared.action {
            CommitAction::Missing => continue,
            CommitAction::Applied(ready) => {
                let dts_override = ready.dts.clone();
                let zombies_cached: Vec<CachedZombie> =
                    ready.zombies.iter().map(CachedZombie::from).collect();
                let applied = ready.install(item);
                if is_miss_offered {
                    cached_items.insert(
                        prepared.name.clone(),
                        CachedItem {
                            name: prepared.name.clone(),
                            js: item.js.clone(),
                            refs: item.refs.iter().cloned().collect(),
                            map: item.map.clone(),
                            dts: dts_override,
                            zombies: zombies_cached,
                            bigints: bigints_by_item.remove(&prepared.name).unwrap_or_default(),
                            refs_changed: applied.refs_changed,
                            needs_box_sym_non_enum: needs_box_sym_by_item
                                .get(&prepared.name)
                                .copied()
                                .unwrap_or(false),
                        },
                    );
                }
                outcomes.insert(
                    prepared.name,
                    BaselineItemOutcome::Applied {
                        class,
                        bytes_jir: applied.bytes,
                        refs_changed: applied.refs_changed,
                    },
                );
            }
            CommitAction::Declined(decline) => {
                emit_lowering_declined_diag(
                    dcx,
                    &prepared.name,
                    Some(&decline),
                    table.get(&prepared.name),
                    Some(&*table),
                );
                if is_miss_offered {
                    declined_items.insert(prepared.name.clone());
                }
                outcomes.insert(
                    prepared.name,
                    BaselineItemOutcome::Declined {
                        class,
                        decline,
                        refs_equal: true,
                    },
                );
            }
            CommitAction::Refused { message, decline } => {
                dcx.err(message);
                emit_lowering_declined_diag(
                    dcx,
                    &prepared.name,
                    Some(&decline),
                    table.get(&prepared.name),
                    Some(&*table),
                );
                if is_miss_offered {
                    declined_items.insert(prepared.name.clone());
                }
                outcomes.insert(
                    prepared.name,
                    BaselineItemOutcome::Declined {
                        class,
                        decline,
                        refs_equal: false,
                    },
                );
            }
        }
    }

    MissBatchOutput {
        cached_items,
        outcomes,
        declined_items,
        synthesized_names,
        hoisted_consts_by_item,
        meta_by_item,
        added_items,
    }
}

pub(super) fn run_with_opts(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    fault: Option<&str>,
) -> LaneRun {
    let _lane_scope = crate::profile::scope("lane.total");
    LaneSession::new(dcx, table, reachable, opts, fault)
        .build_phase_a()
        .run_phase_o_and_b1()
        .plan_abi_phase_b2()
        .lower_phase_c_with_retry()
        .install_synthesized()
        .commit()
}

/// Whole-program `&str` representation and owned-`String` provenance state.
///
/// Encoding this as a 3-state enum eliminates the impossible `(fat_str = false,
/// string_provenance_observed = true)` combination.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum StrProvState {
    /// Default primitive JS string representation for `&str`.
    #[default]
    Primitive,
    /// Fat-slice `&str` (`{ $b, $o, $l }`) with owned-`String` provenance still unobserved, so
    /// universal `{ s, cap }` `String` and fast fat-slice `str` hooks stay decoupled.
    FatDecoupled,
    /// Fat-slice `&str` with observed owned-`String` provenance.
    FatObserved,
}

impl StrProvState {
    fn from_plan(plan: &StrProvenancePlan) -> Self {
        match plan {
            StrProvenancePlan::Primitive => Self::Primitive,
            StrProvenancePlan::FatDecoupled { .. } => Self::FatDecoupled,
            StrProvenancePlan::FatObserved { .. } => Self::FatObserved,
        }
    }

    const fn is_fat(self) -> bool {
        !matches!(self, Self::Primitive)
    }

    const fn string_observed(self) -> bool {
        matches!(self, Self::FatObserved)
    }

    const fn is_fat_decoupled(self) -> bool {
        matches!(self, Self::FatDecoupled)
    }

    fn observe_string_provenance(&mut self, observed: bool) {
        if observed && matches!(self, Self::FatDecoupled) {
            *self = Self::FatObserved;
        }
    }
}

/// Atomically refreshed whole-program byte-view and heap analysis snapshot.
struct HeapSnapshot {
    byte_views: ByteViewPlan,
    heap: HeapPlan,
    plain_box_only: bool,
    windowed_chunk_slice_params: BTreeMap<JsName, u64>,
    has_int_to_ptr: bool,
}

impl Default for HeapSnapshot {
    fn default() -> Self {
        Self {
            byte_views: ByteViewPlan::default(),
            heap: HeapPlan::default(),
            plain_box_only: false,
            windowed_chunk_slice_params: BTreeMap::new(),
            has_int_to_ptr: true,
        }
    }
}

impl HeapSnapshot {
    /// Sound conservative snapshot for unoptimized (`dev`) builds, avoiding 3× whole-program
    /// byte-view and heap reachability scans whose optimizations are all disabled in `dev`.
    pub(super) fn conservative_dev(fat_str: bool) -> Self {
        let heap = HeapPlan {
            fat_str,
            ..HeapPlan::default()
        };
        Self {
            byte_views: ByteViewPlan::RawByteDerefs,
            heap,
            plain_box_only: false,
            windowed_chunk_slice_params: BTreeMap::new(),
            has_int_to_ptr: true,
        }
    }
}

/// Monotone [`HeapPlan`] assumptions relied upon by [`crate::opt::prune_drops::run`].
///
/// If a post-repr heap refresh revokes any assumption from `true` to `false` (for example
/// downgrading `typed_heap_mode` from `Unregistered` to `BlkRegistered` or `Off`, or newly
/// disqualifying a `Vec<T, Global>` type), any drop glues emptied pre-O under the stronger
/// assumption must be rolled back so `_blk`-registered or non-native allocations never skip
/// deallocation/poisoning.
#[derive(Clone, Debug, Eq, PartialEq)]
struct PruneDropsAssumptions {
    nstr: bool,
    nvec: bool,
    all_vecs_disqualified: bool,
    disqualified_vecs: BTreeSet<mires_object::jir::TypeId>,
    typed_dealloc_noop: bool,
    typed_dealloc_raw_noop: bool,
}

impl PruneDropsAssumptions {
    fn from_heap(heap: &HeapPlan) -> Self {
        let unregistered_typed =
            heap.is_unregistered_typed_heap() && !heap.has_vec_from_raw_disqualified();
        let (all_vecs_disqualified, disqualified_vecs) = match heap.ext() {
            Some(ext) => {
                let mut disq = ext.vec_internally_accessed_types.clone();
                disq.extend(ext.vec_from_raw_disqualified_types.iter().copied());
                (
                    ext.all_vecs_internally_accessed || ext.all_vecs_from_raw_disqualified,
                    disq,
                )
            }
            None => (false, BTreeSet::new()),
        };
        Self {
            nstr: heap.native_string_enabled,
            nvec: heap.native_vec_enabled,
            all_vecs_disqualified,
            disqualified_vecs,
            typed_dealloc_noop: unregistered_typed,
            typed_dealloc_raw_noop: unregistered_typed && !heap.raw_alloc_reachable,
        }
    }

    fn downgraded_by(&self, later: &Self) -> bool {
        let vec_set_downgraded = self.nvec
            && !self.all_vecs_disqualified
            && (later.all_vecs_disqualified
                || !later.disqualified_vecs.is_subset(&self.disqualified_vecs));
        (self.nstr && !later.nstr)
            || (self.nvec && !later.nvec)
            || vec_set_downgraded
            || (self.typed_dealloc_noop && !later.typed_dealloc_noop)
            || (self.typed_dealloc_raw_noop && !later.typed_dealloc_raw_noop)
    }
}

/// Pre-repr native container mode snapshot kept in lockstep between `repr.bodies` and post-repr
/// heap refreshes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct NativeContainerModes {
    native_string: bool,
    native_vec: bool,
}

impl NativeContainerModes {
    const fn from_heap(heap: &HeapPlan) -> Self {
        Self {
            native_string: heap.native_string_enabled,
            native_vec: heap.native_vec_enabled,
        }
    }

    const fn can_upgrade(self) -> bool {
        !self.native_string || !self.native_vec
    }

    const fn is_upgraded_by(self, heap: &HeapPlan) -> bool {
        (heap.native_string_enabled && !self.native_string)
            || (heap.native_vec_enabled && !self.native_vec)
    }

    fn clamp_heap(self, heap: &mut HeapPlan) {
        heap.native_string_enabled &= self.native_string;
        heap.native_vec_enabled &= self.native_vec;
    }
}

/// Owned program-wide indexes and analyses held alongside [`LaneCore`], borrowable as a [`Ctx`]
/// independently of `table`, `defined`, and `live`.
struct LaneIndexes<'a> {
    opts: &'a Opts,
    items: ItemIndex,
    drop_glue: DropGlueIndex,
    vtables: VtableIndex,
    heap_state: HeapSnapshot,
    pod_flat: PodFlatPlan,
    flat_i64_array: FlatI64ArrayPlan,
    str_prov: StrProvState,
    track_panic_unwind: bool,
}

impl LaneIndexes<'_> {
    fn heap(&self) -> &HeapPlan {
        &self.heap_state.heap
    }

    fn pod_flat(&self) -> &PodFlatPlan {
        &self.pod_flat
    }

    fn flat_i64_array(&self) -> &FlatI64ArrayPlan {
        &self.flat_i64_array
    }

    fn windowed_chunk_slice_params(&self) -> &BTreeMap<JsName, u64> {
        &self.heap_state.windowed_chunk_slice_params
    }

    fn has_int_to_ptr(&self) -> bool {
        self.heap_state.has_int_to_ptr
    }

    fn byte_views(&self) -> ByteViewPlan {
        self.heap_state.byte_views
    }

    fn fat_str(&self) -> bool {
        self.str_prov.is_fat()
    }

    fn op_policy(&self) -> InterceptedOpPolicy {
        InterceptedOpPolicy::from_heap(&self.heap_state.heap, self.str_prov.is_fat())
    }

    fn fast_direct_bytes(&self) -> bool {
        self.heap_state.heap.typed_heap_enabled
            && !self.heap_state.heap.non_rc_raw_alloc_reachable()
            && self.heap_state.byte_views.mode() != ByteViewMode::RawByteDerefs
    }

    fn ctx(&self) -> Ctx<'_> {
        Ctx {
            opts: self.opts,
            items: &self.items,
            drop_glue: &self.drop_glue,
            vtables: &self.vtables,
            byte_views: self.heap_state.byte_views,
            heap: &self.heap_state.heap,
            fat_str: self.str_prov.is_fat(),
            track_panic_unwind: self.track_panic_unwind,
        }
    }

    /// When only borrowed strings expose offsets, preserve native owned-string
    /// operations through inlining even though some borrows need fat slices.
    fn o_group_ctx(&self) -> Ctx<'_> {
        let mut ctx = self.ctx();
        if self.str_prov.is_fat_decoupled() && self.opts.is_optimized() {
            ctx.fat_str = false;
        }
        ctx
    }
}

/// Keep shared intern handles alive across retries without cloning the entire item table.
struct JirShellSnapshot {
    shells: BTreeMap<JsName, InternsSnapshot>,
}

impl JirShellSnapshot {
    fn capture(table: &BTreeMap<JsName, LinkItem>) -> Self {
        let mut shells = BTreeMap::new();
        for (name, item) in table {
            if let Some(snapshot) = item.jir.snapshot_interns() {
                shells.insert(name.clone(), snapshot);
            }
        }
        Self { shells }
    }

    fn restore(&self, table: &mut BTreeMap<JsName, LinkItem>) {
        for (name, snapshot) in &self.shells {
            if let Some(item) = table.get_mut(name) {
                item.jir.restore_interns(snapshot);
            }
        }
    }
}

enum OriginUndo {
    /// Original `OriginTable` lives in backing `Object` S5 (kept alive until `compile::run_with_cgu`
    /// returns): drop the displaced heap table immediately and re-decode only on rare retry.
    ReDecodeFromObject,
    /// Original `OriginTable` came from a synthetic item without S5 backing: retain in heap RAM.
    Saved(crate::jir::origin::OriginTable),
}

/// Save the first displaced value for each item. A retry must undo all rewrites,
/// including consecutive rewrites of the same body.
#[derive(Default)]
pub(super) struct TableUndoLog {
    origins: BTreeMap<JsName, OriginUndo>,
    summaries: BTreeMap<JsName, crate::jir::summary::ItemSummary>,
    bodies: BTreeMap<JsName, crate::jir::semantic::Body>,
}

impl TableUndoLog {
    pub(super) fn record_origins(
        &mut self,
        name: &JsName,
        prev: crate::jir::origin::OriginTable,
        can_redecode_from_object: bool,
    ) {
        self.origins.entry(name.clone()).or_insert_with(|| {
            if can_redecode_from_object {
                OriginUndo::ReDecodeFromObject
            } else {
                OriginUndo::Saved(prev)
            }
        });
    }

    pub(super) fn record_summary(&mut self, name: &JsName, prev: crate::jir::summary::ItemSummary) {
        self.summaries.entry(name.clone()).or_insert(prev);
    }

    pub(super) fn record_body(&mut self, name: &JsName, prev: crate::jir::semantic::Body) {
        self.bodies.entry(name.clone()).or_insert(prev);
    }

    fn restore(&mut self, table: &mut BTreeMap<JsName, LinkItem>) {
        // Restore summaries before origins so `redecode_origins_from_object` reads pristine blob
        // descriptors even when Phase O updated both summary and origins.
        for (name, prev) in std::mem::take(&mut self.summaries) {
            if let Some(item) = table.get_mut(&name) {
                let _ = item.jir.replace_summary(prev);
            }
        }
        for (name, prev) in std::mem::take(&mut self.origins) {
            if let Some(item) = table.get_mut(&name) {
                match prev {
                    OriginUndo::Saved(origins) => {
                        let _ = item.jir.replace_origins(origins);
                    }
                    OriginUndo::ReDecodeFromObject => {
                        item.jir.redecode_origins_from_object().expect(
                            "invariant: backing object S5 origins remain available during retry",
                        );
                    }
                }
            }
        }
        for (name, prev) in std::mem::take(&mut self.bodies) {
            if let Some(item) = table.get_mut(&name) {
                let _ = item.jir.replace_body(prev);
            }
        }
    }
}

/// ABI planning needs fresh summaries. Invalidate them after changing the IR even
/// when later optimizations can use conservative estimates from the previous revision.
enum EffectsState {
    Absent,
    Fresh(EffectsSummaries),
    Stale(EffectsSummaries),
}

impl EffectsState {
    fn from_cache(cache: Option<OGroupCache>) -> (Self, u64, u64) {
        match cache {
            None => (Self::Absent, 0, 0),
            Some(cache) => {
                let (summaries, asserts, comps) = cache.into_effects_and_range();
                (Self::Fresh(summaries), asserts, comps)
            }
        }
    }

    fn fresh(&self) -> Option<&EffectsSummaries> {
        match self {
            Self::Fresh(summaries) => Some(summaries),
            Self::Absent | Self::Stale(_) => None,
        }
    }

    fn latest(&self) -> Option<&EffectsSummaries> {
        match self {
            Self::Fresh(summaries) | Self::Stale(summaries) => Some(summaries),
            Self::Absent => None,
        }
    }

    fn mark_stale(&mut self) {
        if let Self::Fresh(_) = self {
            let Self::Fresh(summaries) = std::mem::replace(self, Self::Absent) else {
                unreachable!()
            };
            *self = Self::Stale(summaries);
        }
    }
}

/// Other passes can install bodies even when native representation planning is skipped.
/// Once that planner emits bodies, keep subsequent heap decisions compatible with them.
enum ReprState {
    Skipped(ReprOutcome),
    Applied {
        outcome: ReprOutcome,
        locked_modes: NativeContainerModes,
    },
    /// Native representations were cleared for a fail-closed retry. Keeps `was_applied` so
    /// `js-opt-report` still emits an empty `ReprBlock` when planning had run, while preventing
    /// retry helpers such as `apply_utf16_str_plan` from re-committing `native_types`.
    RolledBack {
        outcome: ReprOutcome,
        was_applied: bool,
    },
}

impl ReprState {
    fn outcome(&self) -> &ReprOutcome {
        match self {
            Self::Skipped(outcome)
            | Self::Applied { outcome, .. }
            | Self::RolledBack { outcome, .. } => outcome,
        }
    }

    fn outcome_mut(&mut self) -> &mut ReprOutcome {
        match self {
            Self::Skipped(outcome)
            | Self::Applied { outcome, .. }
            | Self::RolledBack { outcome, .. } => outcome,
        }
    }

    const fn allows_native_repr(&self) -> bool {
        matches!(self, Self::Applied { .. })
    }

    #[cfg(test)]
    const fn is_applied(&self) -> bool {
        matches!(self, Self::Applied { .. })
    }

    #[cfg(test)]
    const fn is_rolled_back(&self) -> bool {
        matches!(self, Self::RolledBack { .. })
    }

    const fn can_upgrade_modes(&self) -> bool {
        matches!(self, Self::Applied { locked_modes, .. } if locked_modes.can_upgrade())
    }

    const fn modes_upgraded_by(&self, heap: &HeapPlan) -> bool {
        matches!(self, Self::Applied { locked_modes, .. } if locked_modes.is_upgraded_by(heap))
    }

    fn replace_applied(&mut self, new_outcome: ReprOutcome, new_modes: NativeContainerModes) {
        *self = Self::Applied {
            outcome: new_outcome,
            locked_modes: new_modes,
        };
    }

    /// Clamps `heap` to the container modes locked when `outcome.bodies` were emitted.
    fn clamp_heap_if_locked(&self, heap: &mut HeapPlan) {
        if let Self::Applied {
            outcome,
            locked_modes,
        } = self
        {
            if !outcome.bodies.is_empty() || !outcome.ssa_bodies.is_empty() {
                locked_modes.clamp_heap(heap);
            }
        }
    }

    fn clear_for_retry(&mut self) {
        let was_applied = matches!(
            self,
            Self::Applied { .. }
                | Self::RolledBack {
                    was_applied: true,
                    ..
                }
        );
        let emptied = self.outcome().emptied();
        *self = Self::RolledBack {
            outcome: emptied,
            was_applied,
        };
    }

    fn report_block(&self) -> Option<super::report::ReprBlock> {
        match self {
            Self::Skipped(_)
            | Self::RolledBack {
                was_applied: false, ..
            } => None,
            Self::Applied { outcome, .. }
            | Self::RolledBack {
                outcome,
                was_applied: true,
            } => Some(outcome.block.clone()),
        }
    }
}

#[derive(Default)]
struct ActiveSoaHelpers(Vec<JsName>);

impl ActiveSoaHelpers {
    fn clear(&mut self, defined: &mut BTreeSet<JsName>, live: &mut BTreeSet<JsName>) {
        for helper in self.0.drain(..) {
            defined.remove(&helper);
            live.remove(&helper);
        }
    }

    fn activate(
        &mut self,
        plan: &SoaPlan,
        defined: &mut BTreeSet<JsName>,
        live: &mut BTreeSet<JsName>,
    ) {
        self.clear(defined, live);
        self.0 = plan.all_helper_names();
        for helper in &self.0 {
            defined.insert(helper.clone());
            live.insert(helper.clone());
        }
    }
}

/// Monotone retry progression for Phase C lowering so retries terminate in at most two steps
/// once every speculative plan has been rolled back to baseline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RetryStage {
    /// Initial lowering attempt with all enabled speculative plans active.
    Initial,
    /// Primary speculative plans (`abi_flat`, `native_types`, `soa_vec`, `pod_flat`,
    /// `flat_i64_array`) were rolled back; string plans (`utf16_str`, `fat_region` /
    /// `host_str_region`) remain eligible without re-committing `native_types`.
    PrimaryCleared,
    /// All speculative plans (including string carrier/region plans) were rolled back to
    /// baseline; no further retry is possible.
    BaselineOnly,
}

impl RetryStage {
    const fn next(self, has_primary_plans: bool, has_str_plans: bool) -> Option<Self> {
        match self {
            Self::Initial => {
                if has_primary_plans {
                    Some(Self::PrimaryCleared)
                } else if has_str_plans {
                    Some(Self::BaselineOnly)
                } else {
                    None
                }
            }
            Self::PrimaryCleared => {
                if has_primary_plans || has_str_plans {
                    Some(Self::BaselineOnly)
                } else {
                    None
                }
            }
            Self::BaselineOnly => None,
        }
    }

    const fn allows_str_plans(self) -> bool {
        !matches!(self, Self::BaselineOnly)
    }
}

enum LowerAttemptOutcome {
    Done(LoweringResult),
    Retry {
        disable_soa: bool,
        next_stage: RetryStage,
    },
}

struct StageA {
    enum_plan: Option<EnumReprPlan>,
    pristine_shells: Option<JirShellSnapshot>,
    initial_str_prov: StrProvState,
}

struct StageB1 {
    table_undo: TableUndoLog,
    o_stats: OGroup,
    effects: EffectsState,
    o_range_asserts: u64,
    o_range_comparisons: u64,
    repr: ReprState,
    fat_str_opt: FatStrOptCtx,
    fat_region: InstalledFatRegion,
    react_report: Option<mires_jsast::artifact::ReactArtifactReport>,
}

/// Release the undo log and native bodies before allocating the final rendered output.
struct StageB1Committed {
    o_stats: OGroup,
    o_range_asserts: u64,
    o_range_comparisons: u64,
    repr_report: Option<super::report::ReprBlock>,
    committed_iter_types: BTreeSet<mires_object::jir::TypeId>,
    fat_str_opt: FatStrOptCtx,
    fat_region: InstalledFatRegion,
    react_report: Option<mires_jsast::artifact::ReactArtifactReport>,
}

impl StageB1 {
    fn into_committed(self) -> StageB1Committed {
        let repr_report = self.repr.report_block();
        let committed_iter_types = self.repr.outcome().committed_iter_types.clone();
        drop(self.table_undo);
        drop(self.effects);
        drop(self.repr);
        StageB1Committed {
            o_stats: self.o_stats,
            o_range_asserts: self.o_range_asserts,
            o_range_comparisons: self.o_range_comparisons,
            repr_report,
            committed_iter_types,
            fat_str_opt: self.fat_str_opt,
            fat_region: self.fat_region,
            react_report: self.react_report,
        }
    }
}

struct StageB2 {
    plan: AbiPlan,
    abi_clone_names: BTreeSet<JsName>,
}

struct SyntheticNames {
    bigint_names: Option<crate::lower::bigint::BigIntNames>,
}

/// Aligned one-to-one with [`LoweringResult::sparse_rows`].
enum PipelinedItem {
    /// No hoisting needed, so the worker can release the AST after printing.
    Streamed {
        commit: PreparedCommit,
        facts: Option<crate::link::hoist_consts::HoistSkippedItemFacts>,
    },
    Retained {
        ast_verified: bool,
    },
    Declined {
        name: JsName,
        decline: Decline,
        stats: OptStats,
        alloc: Option<String>,
    },
}

struct LoweringResult {
    sparse_rows: Vec<crate::link::hoist_consts::SparseLoweredRow>,
    pipelined: Vec<PipelinedItem>,
    final_soa_plan: Arc<SoaPlan>,
    plan_retries: u32,
    recursive_fns: Option<BTreeSet<JsName>>,
}

fn install_enum_sentinels(
    table: &mut BTreeMap<JsName, LinkItem>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    enum_plan: &EnumReprPlan,
) {
    for sentinel in enum_plan.synthesized_items() {
        defined.insert(sentinel.name.clone());
        live.insert(sentinel.name.clone());
        table.insert(sentinel.name.clone(), sentinel);
    }
}

struct LaneSession<'a> {
    dcx: &'a Sink,
    table: &'a mut BTreeMap<JsName, LinkItem>,
    reachable: &'a [JsName],
    opts: &'a Opts,
    fault: Option<&'a str>,
}

struct LaneCore<'a> {
    dcx: &'a Sink,
    table: &'a mut BTreeMap<JsName, LinkItem>,
    reachable: &'a [JsName],
    opts: &'a Opts,
    fault: Option<&'a str>,
    defined: BTreeSet<JsName>,
    live: BTreeSet<JsName>,
    indexes: LaneIndexes<'a>,
    original_names: Vec<JsName>,
    names: Vec<JsName>,
}

struct PhaseABuilt<'a> {
    core: LaneCore<'a>,
    stage_a: StageA,
    funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
}

struct PhaseB1Planned<'a> {
    core: LaneCore<'a>,
    stage_a: StageA,
    stage_b1: StageB1,
    funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
}

/// Planning leaves signatures intact until the driver can rewrite both ends of each call.
struct PhaseB2Ready<'a> {
    core: LaneCore<'a>,
    stage_a: StageA,
    stage_b1: StageB1,
    stage_b2: StageB2,
    synth: SyntheticNames,
    funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
}

struct PhaseCLowered<'a> {
    core: LaneCore<'a>,
    has_enum_sentinel: bool,
    stage_b1: StageB1Committed,
    stage_b2: StageB2,
    synth: SyntheticNames,
    result: LoweringResult,
}

struct PhaseInstalled<'a> {
    core: LaneCore<'a>,
    stage_b1: StageB1Committed,
    stage_b2: StageB2,
    result: LoweringResult,
    added_items: bool,
    hoist_ran: bool,
}

impl<'a> LaneSession<'a> {
    fn new(
        dcx: &'a Sink,
        table: &'a mut BTreeMap<JsName, LinkItem>,
        reachable: &'a [JsName],
        opts: &'a Opts,
        fault: Option<&'a str>,
    ) -> Self {
        Self {
            dcx,
            table,
            reachable,
            opts,
            fault,
        }
    }

    fn build_phase_a(self) -> PhaseABuilt<'a> {
        let Self {
            dcx,
            table,
            reachable,
            opts,
            fault,
        } = self;
        // The names the reachability walk can follow, taken before any item is replaced. Cloned
        // rather than borrowed because downstream loops hold `&mut` on items of the same table.
        let mut defined: BTreeSet<JsName> = table.keys().cloned().collect();
        // Lowering can introduce dependencies on any item the walk already prepared.
        let mut live: BTreeSet<JsName> = reachable.iter().cloned().collect();
        // Every item of the program by its semantic identity: what the host lowering resolves a
        // closure body's name and arity through (`lower/js/host.rs`).
        let (items, drop_glue, vtables) = item_and_vtable_index_full(table);
        let original_names = offered(table, reachable, opts);
        let names = original_names.clone();

        // Specialize before SSA construction so discriminants, cell boxing and pointer
        // forms all use the same type table.
        let allow_enum_repr = PassConfig::from_opts(opts).enum_repr();
        let enum_plan = allow_enum_repr.then(|| {
            let empty_excluded = BTreeSet::new();
            let plan = crate::profile::time("lane.A.enum_repr", || {
                crate::plan::enum_repr::specialize_table(
                    table,
                    reachable,
                    &original_names,
                    &empty_excluded,
                    opts,
                )
            });
            install_enum_sentinels(table, &mut defined, &mut live, &plan);
            plan
        });

        // A retry rebuilds the functions consumed by the first rewrite.
        let default_heap = HeapPlan::default();
        let phase_a_ctx = Ctx {
            opts,
            items: &items,
            drop_glue: &drop_glue,
            vtables: &vtables,
            byte_views: ByteViewPlan::default(),
            heap: &default_heap,
            fat_str: false,
            track_panic_unwind: false,
        };
        let mut pristine_funcs = {
            let _scope = crate::profile::scope("lane.A.build_funcs");
            build_funcs(table, &original_names, &phase_a_ctx)
        };
        crate::opt::type_id_fold::fold_const_type_id_branches(table, &live, &mut pristine_funcs);
        if opts.is_optimized() {
            fold_unused_custom_panic_hook(table, &live, &mut pristine_funcs);
        }
        let empty_native_bodies = BTreeMap::new();
        let str_prov_plan = crate::profile::time("lane.A.str_prov", || {
            crate::analysis::str_provenance::analyze_plan(
                table,
                &pristine_funcs,
                &empty_native_bodies,
                &opts.roots,
            )
        });
        let str_prov = StrProvState::from_plan(&str_prov_plan);
        let heap_state = if opts.is_optimized() {
            crate::profile::time("lane.A.heap", || {
                refresh_heap_analyses(
                    table,
                    &pristine_funcs,
                    &empty_native_bodies,
                    opts,
                    enum_plan.as_ref(),
                    str_prov,
                    None,
                )
            })
        } else {
            HeapSnapshot::conservative_dev(str_prov.is_fat())
        };
        // Effects-summary coverage: analysis only, stderr only, computed on demand.
        if crate::env::read_bool_knob(crate::env::EnvKnob::SummaryReport) == Some(true) {
            crate::analysis::effects::print_report(table, &pristine_funcs);
        }
        let pristine_shells = crate::profile::time("lane.A.clone_pristine", || {
            opts.is_optimized()
                .then(|| JirShellSnapshot::capture(table))
        });
        let track_panic_unwind =
            crate::opt::prune_invoke::program_uses_js_panic_error(table, &pristine_funcs);
        // Once SSA owns the CFG, only a retry needs to decode the original body again.
        crate::profile::time("lane.A.evict_fn_bodies", || {
            evict_phase_a_fn_bodies(table, &pristine_funcs, opts);
        });

        let core = LaneCore {
            dcx,
            table,
            reachable,
            opts,
            fault,
            defined,
            live,
            indexes: LaneIndexes {
                opts,
                items,
                drop_glue,
                vtables,
                heap_state,
                pod_flat: PodFlatPlan::default(),
                flat_i64_array: FlatI64ArrayPlan::default(),
                str_prov,
                track_panic_unwind,
            },
            original_names,
            names,
        };
        PhaseABuilt {
            core,
            stage_a: StageA {
                enum_plan,
                pristine_shells,
                initial_str_prov: str_prov,
            },
            funcs: pristine_funcs,
        }
    }
}

impl<'a> PhaseABuilt<'a> {
    #[expect(
        clippy::too_many_lines,
        reason = "stage 2 sequences O-group, native container planning, region partitioning, and fmt kernel"
    )]
    fn run_phase_o_and_b1(mut self) -> PhaseB1Planned<'a> {
        if !self.core.opts.is_optimized() {
            crate::profile::time("lane.O.tail_call", || {
                let has_custom_allocator =
                    crate::opt::tail_call::table_has_custom_allocator(self.core.table);
                let mut empty_repr = BTreeMap::new();
                let _ = crate::opt::tail_call::eliminate_recursive_drop_glue(
                    self.core.table,
                    &mut self.funcs,
                    &mut empty_repr,
                    None,
                    crate::opt::tail_call::DropGlueTcoOptions {
                        has_custom_allocator,
                        allow_cross_universe: true,
                    },
                );
                let _ = crate::opt::tail_call::run_self_tail_calls(
                    self.core.table,
                    &mut self.funcs,
                    None,
                    None,
                );
            });
            return PhaseB1Planned {
                core: self.core,
                stage_a: self.stage_a,
                stage_b1: StageB1 {
                    table_undo: TableUndoLog::default(),
                    o_stats: OGroup::default(),
                    effects: EffectsState::Absent,
                    o_range_asserts: 0,
                    o_range_comparisons: 0,
                    repr: ReprState::Skipped(ReprOutcome::default()),
                    fat_str_opt: FatStrOptCtx::default(),
                    fat_region: InstalledFatRegion::default(),
                    react_report: None,
                },
                funcs: self.funcs,
            };
        }
        let mut table_undo = TableUndoLog::default();
        let empty_native_bodies = BTreeMap::new();
        let initial_str_prov = self.stage_a.initial_str_prov;
        let mut allow_pre_o_prune_drops = true;
        let (mut o_stats, mut effects, o_range_asserts, o_range_comparisons, mut repr) = loop {
            let (mut o_stats, mut o_cache) = crate::profile::time("lane.O", || {
                self.core.run_o_if_enabled(
                    &mut self.funcs,
                    self.core.opts.is_optimized().then_some(&mut table_undo),
                )
            });
            if self.core.opts.is_optimized() {
                let mut dso_touched = crate::profile::time("lane.B1.dead_static_once", || {
                    crate::opt::dead_static_once::run(
                        self.core.table,
                        &mut self.funcs,
                        &self.core.live,
                        self.core.opts,
                        &self.core.indexes.items,
                    )
                });
                let sym_touched = crate::profile::time("lane.B1.promote_symbol_once", || {
                    crate::opt::dead_static_once::promote_pure_symbol_once(
                        self.core.table,
                        &mut self.funcs,
                        &self.core.live,
                        self.core.opts,
                        &self.core.indexes.items,
                    )
                });
                dso_touched.extend(sym_touched);
                if !dso_touched.is_empty() {
                    if let Some(cache) = o_cache.as_mut() {
                        cache.mark_dirty(dso_touched);
                    }
                }
            }
            self.core
                .refresh_str_prov_string_obs(&self.funcs, &empty_native_bodies);
            let passes = PassConfig::from_opts(self.core.opts);
            self.core.indexes.pod_flat = if passes.pod_flat() {
                crate::profile::time("lane.B1.pod_flat", || {
                    PodFlatPlan::analyze(
                        self.core.table,
                        &self.funcs,
                        &empty_native_bodies,
                        &self.core.live,
                        self.core.opts,
                    )
                })
            } else {
                PodFlatPlan::default()
            };
            self.core.indexes.heap_state = crate::profile::time("lane.B1.heap_pre_repr", || {
                refresh_heap_analyses(
                    self.core.table,
                    &self.funcs,
                    &empty_native_bodies,
                    self.core.opts,
                    self.stage_a.enum_plan.as_ref(),
                    self.core.indexes.str_prov,
                    Some(&self.core.indexes.pod_flat),
                )
            });
            let pre_repr_native_modes = NativeContainerModes::from_heap(self.core.indexes.heap());

            let mut repr = if passes.native_representations() {
                let repr_live = crate::analysis::heap::filter_live_for_repr(
                    self.core.table,
                    &self.funcs,
                    &self.core.live,
                    self.core.opts,
                    self.core.indexes.heap(),
                );
                let repr_cx = crate::plan::native_types::ReprCx {
                    opts: self.core.opts,
                    drop_glue: &self.core.indexes.drop_glue,
                    heap: self.core.indexes.heap(),
                };
                let outcome = crate::profile::time("lane.B1.native_types", || {
                    crate::plan::native_types::plan_and_commit(
                        self.core.table,
                        &self.funcs,
                        &repr_live,
                        &repr_cx,
                    )
                });
                if !outcome.ssa_bodies.is_empty() {
                    let mut dirty = Vec::with_capacity(outcome.ssa_bodies.len());
                    for (name, ssa_func) in &outcome.ssa_bodies {
                        self.funcs.insert(name.clone(), Ok(ssa_func.clone()));
                        dirty.push(name.clone());
                    }
                    if let Some(cache) = o_cache.as_mut() {
                        cache.mark_dirty(dirty);
                    }
                }
                if !outcome.authenticated_random_state_ctors.is_empty() {
                    let rs_dirty = crate::profile::time("lane.B1.random_state_dce", || {
                        crate::plan::native_types::eliminate_dead_random_state_calls(
                            self.core.table,
                            &mut self.funcs,
                            &outcome.authenticated_random_state_ctors,
                            &outcome.discarding_hasher_callees,
                        )
                    });
                    if let Some(cache) = o_cache.as_mut() {
                        cache.mark_dirty(rs_dirty);
                    }
                }
                ReprState::Applied {
                    outcome,
                    locked_modes: pre_repr_native_modes,
                }
            } else {
                ReprState::Skipped(ReprOutcome::default())
            };
            let pre_prune_assumptions = PruneDropsAssumptions::from_heap(self.core.indexes.heap());
            let pre_noop_drop_glues = repr.outcome().noop_drop_glues.clone();
            let pre_committed_rcfree = repr.outcome().committed_rcfree_types.clone();
            let mut had_pre_o_pruned_drops = false;
            let (mut effects, o_range_asserts, o_range_comparisons) = if passes.o_group() {
                if allow_pre_o_prune_drops {
                    let pruned_drops = crate::profile::time("lane.B1.prune_drops", || {
                        crate::opt::prune_drops::run_with_extra_noops_and_rcfree(
                            self.core.table,
                            &mut self.funcs,
                            self.core.indexes.heap(),
                            &repr.outcome().noop_drop_glues,
                            &repr.outcome().committed_rcfree_types,
                        )
                    });
                    had_pre_o_pruned_drops = !pruned_drops.is_empty();
                    if let Some(cache) = o_cache.as_mut() {
                        cache.mark_dirty(pruned_drops);
                    }
                    if self.core.opts.is_optimized() {
                        let excluded = remove_repr_bodies(&mut self.funcs, &repr.outcome().bodies);
                        let zc_touched =
                            crate::profile::time("lane.B1.react_memo_zero_copy", || {
                                crate::opt::react_memo::run_pre_post_repr_zero_copy(
                                    self.core.table,
                                    &mut self.funcs,
                                    &self.core.live,
                                    &self.core.indexes.items,
                                    self.core.indexes.heap(),
                                )
                            });
                        self.funcs.extend(excluded);
                        if !zc_touched.is_empty() {
                            had_pre_o_pruned_drops = true;
                            if let Some(cache) = o_cache.as_mut() {
                                cache.mark_dirty(zc_touched);
                            }
                        }
                    }
                }
                let excluded = remove_repr_bodies(&mut self.funcs, &repr.outcome().bodies);
                let ctx = self.core.indexes.o_group_ctx();
                let post_o = crate::profile::time("lane.O.post_repr", || {
                    o_group_with_cache(
                        self.core.table,
                        &mut self.funcs,
                        &ctx,
                        &self.core.live,
                        true,
                        &repr.outcome().authenticated_random_state_ctors,
                        &mut o_cache,
                        self.core.opts.is_optimized().then_some(&mut table_undo),
                    )
                });
                merge_o_stats(&mut o_stats, post_o);
                self.funcs.extend(excluded);
                EffectsState::from_cache(o_cache)
            } else {
                EffectsState::from_cache(o_cache)
            };
            self.core
                .refresh_str_prov_string_obs(&self.funcs, &repr.outcome().bodies);
            let post_o_snapshot = if repr.can_upgrade_modes() {
                // Post-repr Phase O (`allow_std_post_repr = true`) can inline and prune cold stdlib
                // fallback paths (e.g. `from_iter_in_place` -> `needs_realloc() == false` ->
                // `Global::shrink_impl_runtime`), unlocking `native_string_enabled` /
                // `native_vec_enabled`. Re-emit `repr.bodies` against the upgraded `HeapPlan` when
                // that happens so native bodies and lowered items stay in lockstep instead of
                // clamping the post-O upgrade back down to the stale pre-repr flags.
                let snapshot = crate::profile::time("lane.B1.heap_post_o_check", || {
                    refresh_heap_analyses(
                        self.core.table,
                        &self.funcs,
                        &repr.outcome().bodies,
                        self.core.opts,
                        self.stage_a.enum_plan.as_ref(),
                        self.core.indexes.str_prov,
                        Some(&self.core.indexes.pod_flat),
                    )
                });
                if repr.modes_upgraded_by(&snapshot.heap) {
                    let repr_live = crate::analysis::heap::filter_live_for_repr(
                        self.core.table,
                        &self.funcs,
                        &self.core.live,
                        self.core.opts,
                        &snapshot.heap,
                    );
                    let repr_cx = crate::plan::native_types::ReprCx {
                        opts: self.core.opts,
                        drop_glue: &self.core.indexes.drop_glue,
                        heap: &snapshot.heap,
                    };
                    let new_repr = crate::profile::time("lane.B1.native_types.post_o", || {
                        crate::plan::native_types::plan_and_commit_post_o(
                            self.core.table,
                            &self.funcs,
                            &repr_live,
                            &repr_cx,
                            repr.outcome(),
                        )
                    });
                    let verify_snapshot =
                        crate::profile::time("lane.B1.heap_post_o_verify", || {
                            refresh_heap_analyses(
                                self.core.table,
                                &self.funcs,
                                &new_repr.bodies,
                                self.core.opts,
                                self.stage_a.enum_plan.as_ref(),
                                self.core.indexes.str_prov,
                                Some(&self.core.indexes.pod_flat),
                            )
                        });
                    let upgraded_modes = NativeContainerModes::from_heap(&snapshot.heap);
                    if NativeContainerModes::from_heap(&verify_snapshot.heap) == upgraded_modes
                        && repr.outcome().is_compatible_post_o_upgrade(&new_repr)
                    {
                        let mut post_o_repr_changed = false;
                        for (name, ssa_func) in &new_repr.ssa_bodies {
                            if !repr.outcome().ssa_bodies.contains_key(name) {
                                self.funcs.insert(name.clone(), Ok(ssa_func.clone()));
                                post_o_repr_changed = true;
                            }
                        }
                        if !new_repr.authenticated_random_state_ctors.is_empty() {
                            let rs_dirty =
                                crate::plan::native_types::eliminate_dead_random_state_calls(
                                    self.core.table,
                                    &mut self.funcs,
                                    &new_repr.authenticated_random_state_ctors,
                                    &new_repr.discarding_hasher_callees,
                                );
                            post_o_repr_changed |= !rs_dirty.is_empty();
                        }
                        if post_o_repr_changed {
                            effects.mark_stale();
                        }
                        let mut new_repr = new_repr;
                        let mut merged_touched = repr.outcome().touched.clone();
                        merged_touched.extend(new_repr.touched.iter().cloned());
                        new_repr.touched = merged_touched;
                        repr.replace_applied(new_repr, upgraded_modes);
                        Some(verify_snapshot)
                    } else {
                        Some(snapshot)
                    }
                } else {
                    Some(snapshot)
                }
            } else {
                None
            };
            if let Some(snapshot) = post_o_snapshot {
                self.core.install_heap_post_repr(snapshot, &repr);
            } else {
                crate::profile::time("lane.B1.heap_post_repr", || {
                    self.core.refresh_heap_post_repr(
                        &self.funcs,
                        &repr,
                        self.stage_a.enum_plan.as_ref(),
                    );
                });
            }
            let post_repr_assumptions = PruneDropsAssumptions::from_heap(self.core.indexes.heap());
            if had_pre_o_pruned_drops
                && (pre_prune_assumptions.downgraded_by(&post_repr_assumptions)
                    || !pre_noop_drop_glues.is_subset(&repr.outcome().noop_drop_glues)
                    || !pre_committed_rcfree.is_subset(&repr.outcome().committed_rcfree_types))
            {
                // A post-repr heap refresh revoked an assumption (`typed_heap_enabled`,
                // `raw_alloc_reachable`, `native_vec_enabled`, or `native_string_enabled`) that
                // pre-O `prune_drops` relied on. Restore Stage A IR and replay Stage 2 once with
                // destructive drop pruning deferred strictly until after `refresh_heap_post_repr`.
                let redecoded =
                    redecode_evicted_fn_bodies(self.core.table, &self.core.original_names);
                table_undo.restore(self.core.table);
                if let Some(pristine) = &self.stage_a.pristine_shells {
                    pristine.restore(self.core.table);
                }
                if let Some(enum_plan) = self.stage_a.enum_plan.as_ref() {
                    crate::plan::enum_repr::reapply_newtype_const_trees(
                        self.core.table,
                        enum_plan,
                        &redecoded,
                    );
                }
                let ctx = self.core.indexes.ctx();
                self.funcs = build_funcs(self.core.table, &self.core.original_names, &ctx);
                crate::opt::type_id_fold::fold_const_type_id_branches(
                    self.core.table,
                    &self.core.live,
                    &mut self.funcs,
                );
                if self.core.opts.is_optimized() {
                    fold_unused_custom_panic_hook(
                        self.core.table,
                        &self.core.live,
                        &mut self.funcs,
                    );
                }
                evict_phase_a_fn_bodies(self.core.table, &self.funcs, self.core.opts);
                self.core.indexes.str_prov = initial_str_prov;
                self.core.indexes.pod_flat = PodFlatPlan::default();
                self.core.indexes.heap_state = refresh_heap_analyses(
                    self.core.table,
                    &self.funcs,
                    &empty_native_bodies,
                    self.core.opts,
                    self.stage_a.enum_plan.as_ref(),
                    self.core.indexes.str_prov,
                    None,
                );
                allow_pre_o_prune_drops = false;
                continue;
            }
            break (o_stats, effects, o_range_asserts, o_range_comparisons, repr);
        };
        let post_repr_assumptions = PruneDropsAssumptions::from_heap(self.core.indexes.heap());
        let passes = PassConfig::from_opts(self.core.opts);
        if passes.o_group() {
            let noop_dyn_drops = if self.core.opts.is_optimized() {
                crate::opt::devirtualize::WorldClosure::analyze(
                    self.core.table,
                    &self.funcs,
                    &self.core.live,
                )
                .noop_dyn_drop_traits(self.core.table)
            } else {
                BTreeSet::new()
            };
            let excluded = remove_repr_bodies(&mut self.funcs, &repr.outcome().bodies);
            let post_pruned_drops = crate::profile::time("lane.B1.post_prune_drops", || {
                crate::opt::prune_drops::run_with_extra_noops_rcfree_and_dyn_noops(
                    self.core.table,
                    &mut self.funcs,
                    self.core.indexes.heap(),
                    &repr.outcome().noop_drop_glues,
                    &repr.outcome().committed_rcfree_types,
                    &noop_dyn_drops,
                )
            });
            if !post_pruned_drops.is_empty() {
                effects.mark_stale();
                if passes.ssa_dce() {
                    let pruned = crate::profile::time("lane.B1.post_prune_invoke", || {
                        crate::opt::prune_invoke::run_checked(
                            self.core.table,
                            &mut self.funcs,
                            &self.core.live,
                            &self.core.opts.roots,
                        )
                    });
                    o_stats.witnesses_recorded += pruned.witnesses_recorded;
                    o_stats.witnesses_failed += pruned.witnesses_failed;
                }
            }
            self.funcs.extend(excluded);
        }

        // Whole-program React SSA memoization (custom-hook `c(N)` memoization + verified
        // event-only `Callback` stabilization): runs after post-repr `o_group` + `prune_drops`,
        // before `plan_abi_phase_b2`.
        let mut react_report = None;
        if self.core.opts.is_optimized() {
            let excluded = remove_repr_bodies(&mut self.funcs, &repr.outcome().bodies);
            let memo_out = crate::profile::time("lane.B1.react_memo", || {
                crate::opt::react_memo::run(
                    self.core.table,
                    &mut self.funcs,
                    &self.core.live,
                    &self.core.indexes.items,
                    self.core.indexes.heap(),
                )
            });
            self.funcs.extend(excluded);
            react_report = memo_out.report;
            if !memo_out.touched.is_empty() {
                effects.mark_stale();
                repr.outcome_mut().touched.extend(memo_out.touched);
            }
        }

        let region_plan = crate::profile::time("lane.B1.fat_region_plan", || {
            self.core
                .compute_fat_region_plan(&self.funcs, &repr.outcome().bodies)
        });

        // Let inlining see ordinary format calls. Decide which sites to rewrite
        // once the heap plan and string representation are known.
        let active_region = match &region_plan {
            crate::analysis::str_provenance::FatStrRegion::Active(r) => Some(r.as_ref()),
            crate::analysis::str_provenance::FatStrRegion::Disabled => None,
        };
        if self.core.opts.is_optimized()
            && self.core.indexes.heap().native_string_enabled
            && (!self.core.indexes.fat_str() || active_region.is_some())
        {
            let mut skip_bodies: BTreeSet<JsName> = repr.outcome().bodies.keys().cloned().collect();
            if let Some(region) = active_region {
                skip_bodies.extend(region.fat_only.iter().cloned());
                skip_bodies.extend(region.shared_clones.iter().cloned());
            }
            let fmt_touched = crate::profile::time("lane.B1.fmt_kernel", || {
                crate::lower::semantic_ops::fmt_kernel::commit_universal_native_string_sites(
                    self.core.table,
                    &mut self.funcs,
                    &self.core.live,
                    &skip_bodies,
                    &self.core.indexes.items,
                )
            });
            if !fmt_touched.is_empty() {
                effects.mark_stale();
                if passes.ssa_dce() {
                    let excluded = remove_repr_bodies(&mut self.funcs, &repr.outcome().bodies);
                    let pruned = crate::profile::time("lane.B1.fmt_prune_invoke", || {
                        crate::opt::prune_invoke::run_checked(
                            self.core.table,
                            &mut self.funcs,
                            &self.core.live,
                            &self.core.opts.roots,
                        )
                    });
                    o_stats.witnesses_recorded += pruned.witnesses_recorded;
                    o_stats.witnesses_failed += pruned.witnesses_failed;
                    self.funcs.extend(excluded);
                }
                // Eliminating MIR-inlined `Arguments` (`&raw const *s as NonNull<()>`) can
                // remove the last raw-pointer erasure of `String` / formatted types from
                // `heap.boxed_defs`; refresh before Phase B2/C.
                self.core.refresh_heap_post_repr(
                    &self.funcs,
                    &repr,
                    self.stage_a.enum_plan.as_ref(),
                );
                debug_assert!(
                    !post_repr_assumptions
                        .downgraded_by(&PruneDropsAssumptions::from_heap(self.core.indexes.heap())),
                    "invariant: fmt_kernel must not downgrade heap drop-pruning assumptions"
                );
                repr.outcome_mut().touched.extend(fmt_touched);
            }
        }

        if !self.core.indexes.fat_str() {
            let utf16_funcs_changed = crate::profile::time("lane.B1.utf16_str_plan", || {
                self.core.apply_utf16_str_plan(&mut self.funcs, &mut repr)
            });
            if utf16_funcs_changed {
                effects.mark_stale();
            }
        }

        let (fat_region, fat_str_opt) = if self.core.indexes.fat_str() {
            crate::profile::time("lane.B1.install_fat_region", || {
                self.core.install_fat_region_and_bodies(
                    &mut self.funcs,
                    &mut repr.outcome_mut().bodies,
                    &region_plan,
                    self.core.opts.is_optimized().then_some(&mut table_undo),
                )
            })
        } else {
            let host_region = crate::profile::time("lane.B1.host_str_region", || {
                let host_plan = self
                    .core
                    .compute_host_str_region_plan(&self.funcs, &repr.outcome().bodies);
                self.core
                    .install_host_region_and_bodies(&mut repr.outcome_mut().bodies, &host_plan)
            });
            (host_region, FatStrOptCtx::default())
        };
        if fat_region.has_added_items() {
            effects.mark_stale();
        }
        let tco_changed = crate::profile::time("lane.B1.tail_call", || {
            let has_custom_allocator =
                crate::opt::tail_call::table_has_custom_allocator(self.core.table);
            let drop_stats = crate::opt::tail_call::eliminate_recursive_drop_glue(
                self.core.table,
                &mut self.funcs,
                &mut repr.outcome_mut().bodies,
                None,
                crate::opt::tail_call::DropGlueTcoOptions {
                    has_custom_allocator,
                    allow_cross_universe: true,
                },
            );
            let excluded = remove_repr_bodies(&mut self.funcs, &repr.outcome().bodies);
            let self_tco = crate::opt::tail_call::run_self_tail_calls(
                self.core.table,
                &mut self.funcs,
                None,
                None,
            );
            self.funcs.extend(excluded);
            if !drop_stats.repr_bodies_replaced.is_empty() {
                repr.outcome_mut()
                    .touched
                    .extend(drop_stats.repr_bodies_replaced.iter().cloned());
            }
            !drop_stats.funcs_transformed.is_empty() || !self_tco.is_empty()
        });
        if tco_changed {
            effects.mark_stale();
        }
        // `FlatI64ArrayPlan::analyze` performs its own per-type raw-pointer, cast, `RawView`,
        // `Slot`, and memory-intrinsic audit, so unrelated `byte_views.raw_byte_derefs()`
        // elsewhere in the program cannot alias a committed flat `i64`/`u64` array.
        self.core.indexes.flat_i64_array =
            if passes.is_optimized() && passes.group_enabled(PassGroup::I64Pair) {
                crate::profile::time("lane.B1.flat_i64_array", || {
                    let post_o_live = compute_post_o_ir_live_set(
                        self.core.table,
                        &self.funcs,
                        &repr.outcome().bodies,
                        &self.core.live,
                        self.core.opts,
                    );
                    FlatI64ArrayPlan::analyze(
                        self.core.table,
                        &self.funcs,
                        &repr.outcome().bodies,
                        &post_o_live,
                        self.core.opts,
                    )
                })
            } else {
                FlatI64ArrayPlan::default()
            };

        PhaseB1Planned {
            core: self.core,
            stage_a: self.stage_a,
            stage_b1: StageB1 {
                table_undo,
                o_stats,
                effects,
                o_range_asserts,
                o_range_comparisons,
                repr,
                fat_str_opt,
                fat_region,
                react_report,
            },
            funcs: self.funcs,
        }
    }
}

impl<'a> PhaseB1Planned<'a> {
    fn plan_abi_phase_b2(mut self) -> PhaseB2Ready<'a> {
        if !self.core.opts.is_optimized() {
            let plan = AbiPlan::default();
            let synth = self.core.prepare_synthetic_names(&plan);
            return PhaseB2Ready {
                core: self.core,
                stage_a: self.stage_a,
                stage_b1: self.stage_b1,
                stage_b2: StageB2 {
                    plan,
                    abi_clone_names: BTreeSet::new(),
                },
                synth,
                funcs: self.funcs,
            };
        }
        let repr_outcome = self.stage_b1.repr.outcome();
        let mut abi_excluded: BTreeSet<crate::jir::semantic::ItemId> = repr_outcome
            .bodies
            .keys()
            .filter_map(|source| self.funcs.get(source)?.as_ref().ok().map(|func| func.item))
            .collect();
        // Synthetic `NativeBody` ASTs (e.g. ordered map `key_clone`/`val_clone`/`key_eq`/drop
        // helpers) call referenced Rust items using the baseline calling convention, so those
        // callees must never be rewritten in place to a flat ABI.
        for body in repr_outcome.bodies.values() {
            for stmt in &body.statements {
                crate::jsast::visit_idents(stmt, &mut |ident| {
                    if let Some(Ok(func)) = self.funcs.get(ident) {
                        abi_excluded.insert(func.item);
                    }
                });
            }
        }
        abi_excluded.extend(self.stage_b1.fat_region.abi_excluded_ids());
        // Preserve unflattened `&[[E; N]]` / `&mut [[E; N]]` parameters on functions proven safe
        // for windowed chunk slices so `abi_flat` does not strip `$w` into `(buf, off, len)` lanes
        // and force callers back onto `__rt.chunk_slice` (`new Proxy`).
        for name in self.core.indexes.windowed_chunk_slice_params().keys() {
            if let Some(Ok(func)) = self.funcs.get(name) {
                abi_excluded.insert(func.item);
            }
        }
        let mut abi_opaque_types;
        let opaque_types = if self.core.indexes.pod_flat.is_empty()
            && self.core.indexes.flat_i64_array.is_empty()
            && self.core.indexes.heap().split_i64_fields.is_empty()
            && !self.core.indexes.heap().utf16_str_enabled
        {
            Some(&repr_outcome.committed_native_types)
        } else {
            abi_opaque_types = repr_outcome.committed_native_types.clone();
            abi_opaque_types.extend(self.core.indexes.pod_flat.types());
            abi_opaque_types.extend(self.core.indexes.flat_i64_array.types());
            abi_opaque_types.extend(
                self.core
                    .indexes
                    .heap()
                    .split_i64_fields
                    .iter()
                    .map(|&(ty, _)| ty),
            );
            if self.core.indexes.heap().utf16_str_enabled {
                crate::analysis::utf16_str::collect_abi_opaque_types(
                    self.core
                        .live
                        .iter()
                        .filter_map(|name| self.core.table.get(name)),
                    &mut abi_opaque_types,
                );
            }
            Some(&abi_opaque_types)
        };
        let precomputed_effects = self.stage_b1.effects.fresh();
        let mut plan = if !PassConfig::from_opts(self.core.opts).flat_abi() {
            AbiPlan::default()
        } else {
            crate::profile::time("lane.B2.abi_flat", || {
                AbiPlan::plan_with_effects(
                    self.core.table,
                    &self.funcs,
                    self.core.opts,
                    &abi_excluded,
                    self.core.indexes.op_policy(),
                    opaque_types,
                    precomputed_effects,
                    self.stage_b1.fat_region.host_str_mask(),
                )
            })
        };
        if !plan.is_empty() {
            let _scope = crate::profile::scope("lane.B2.physical");
            let screener =
                LocalAbiScreener::new(self.core.table, &self.funcs, self.core.opts, &plan);
            let is_release_speed =
                self.core.opts.profile == Some(mires_object::opts::Profile::ReleaseSpeed);
            plan = crate::plan::physical_cost::evaluate_groups_local_for_profile(
                &plan,
                is_release_speed,
                |candidate| screener.screen_local(candidate),
            );
        }
        let abi_clone_names: BTreeSet<JsName> = plan.clones().keys().cloned().collect();
        if self.core.opts.is_optimized() {
            plan.install_clones(self.core.table, &mut self.funcs);
            self.core
                .register_offered_names(abi_clone_names.iter().cloned());
        }
        let synth = self.core.prepare_synthetic_names(&plan);
        PhaseB2Ready {
            core: self.core,
            stage_a: self.stage_a,
            stage_b1: self.stage_b1,
            stage_b2: StageB2 {
                plan,
                abi_clone_names,
            },
            synth,
            funcs: self.funcs,
        }
    }
}

impl<'a> PhaseB2Ready<'a> {
    fn has_primary_speculative_plans(
        core: &LaneCore<'_>,
        stage_b1: &StageB1,
        stage_b2: &StageB2,
        soa_plan: &SoaPlan,
    ) -> bool {
        !stage_b2.plan.is_empty()
            || !stage_b1.repr.outcome().touched.is_empty()
            || !soa_plan.is_empty()
            || !core.indexes.pod_flat.is_empty()
            || !core.indexes.flat_i64_array.is_empty()
    }

    fn has_str_speculative_plans(core: &LaneCore<'_>, stage_b1: &StageB1) -> bool {
        stage_b1.fat_region.is_enabled() || core.indexes.heap().utf16_str_enabled
    }

    /// Retry incompatible shared plans as a unit. Installing only the successful
    /// declarations could leave callers using a signature their callee rejected.
    fn lower_phase_c_with_retry(mut self) -> PhaseCLowered<'a> {
        let emitting_plans = self.core.opts.is_optimized();
        let mut funcs = self.funcs;
        let mut plan_retries = 0u32;
        let mut retry_stage = RetryStage::Initial;
        let mut soa_allowed = PassConfig::from_opts(self.core.opts).soa_vec();
        let mut active_soa_helpers = ActiveSoaHelpers::default();

        let result = loop {
            let rewritten_funcs = {
                let _rewrite_scope = crate::profile::scope("lane.rewrite");
                self.stage_b2.plan.rewrite_verified(funcs, self.core.table)
            };
            // ABI rewriting shifts parameter positions. Keep the pre-rewrite map for
            // exclusions and recompute masks for emission.
            let post_abi_windowed = if emitting_plans
                && !self.stage_b2.plan.is_empty()
                && !self.core.indexes.byte_views().raw_byte_derefs()
            {
                crate::profile::time("lane.C.windowed_chunk_slice_post_abi", || {
                    let abi_plan = &self.stage_b2.plan;
                    let fat_region = &self.stage_b1.fat_region;
                    let fat_str = self.core.indexes.fat_str();
                    let repr_bodies = &self.stage_b1.repr.outcome().bodies;
                    let post_abi_live: BTreeSet<JsName> = self
                        .core
                        .live
                        .iter()
                        .filter(|name| !repr_bodies.contains_key(*name))
                        .cloned()
                        .collect();
                    Some(
                        crate::analysis::heap::compute_windowed_chunk_slice_params_post_abi(
                            self.core.table,
                            &rewritten_funcs,
                            &post_abi_live,
                            Some(self.core.indexes.pod_flat()),
                            abi_plan,
                            |caller| {
                                let str_repr =
                                    fat_region.str_repr_for(caller, fat_str, Some(abi_plan));
                                let plan_retargets = abi_plan.call_retargets(caller);
                                match fat_region.merged_retargets_for(str_repr, plan_retargets) {
                                    Some(merged) => std::borrow::Cow::Owned(merged),
                                    None => std::borrow::Cow::Borrowed(plan_retargets),
                                }
                            },
                        ),
                    )
                })
            } else {
                None
            };
            active_soa_helpers.clear(&mut self.core.defined, &mut self.core.live);
            let soa_plan = if soa_allowed && emitting_plans {
                crate::profile::time("lane.C.soa_plan", || {
                    Arc::new(crate::plan::soa_vec::plan_with_pod_flat(
                        self.core.table,
                        &rewritten_funcs,
                        &self.stage_b1.repr.outcome().bodies,
                        &self.core.live,
                        self.core.opts,
                        self.core.indexes.heap(),
                        Some(self.core.indexes.pod_flat()),
                    ))
                })
            } else {
                Arc::new(SoaPlan::default())
            };
            active_soa_helpers.activate(&soa_plan, &mut self.core.defined, &mut self.core.live);

            let (sparse_rows, pipelined, recursive_fns, retry) =
                crate::profile::time("lane.C.lower_all", || {
                    let ctx = self.core.indexes.ctx();
                    let windowed = post_abi_windowed
                        .as_ref()
                        .unwrap_or_else(|| self.core.indexes.windowed_chunk_slice_params());
                    let vtable_pics = matches!(
                        self.core.opts.profile,
                        Some(mires_object::opts::Profile::ReleaseSpeed)
                    )
                    .then(|| build_vtable_pic_index(self.core.table, &self.core.live));
                    let lcx = LowerAllCx {
                        table: self.core.table,
                        names: &self.core.names,
                        ctx: &ctx,
                        plan: &self.stage_b2.plan,
                        repr: self.stage_b1.repr.outcome(),
                        repr_body_overrides: None,
                        soa: &soa_plan,
                        pod_flat: self.core.indexes.pod_flat(),
                        flat_i64_array: self.core.indexes.flat_i64_array(),
                        fat_region: &self.stage_b1.fat_region,
                        effects: self.stage_b1.effects.latest(),
                        windowed_chunk_slice_params: windowed,
                        has_int_to_ptr: self.core.indexes.has_int_to_ptr(),
                        defined: &self.core.defined,
                        live: &self.core.live,
                        fault: self.core.fault,
                        bigints: self.synth.bigint_names.as_ref(),
                        vtable_pics: vtable_pics.as_ref(),
                    };
                    lower_all_streaming(
                        &lcx,
                        &self.stage_b1.fat_str_opt,
                        self.core.indexes.heap_state.plain_box_only,
                        rewritten_funcs,
                    )
                });

            let next_stage = retry.then(|| {
                retry_stage.next(
                    Self::has_primary_speculative_plans(
                        &self.core,
                        &self.stage_b1,
                        &self.stage_b2,
                        &soa_plan,
                    ),
                    Self::has_str_speculative_plans(&self.core, &self.stage_b1),
                )
            });
            let outcome = if let Some(Some(next_stage)) = next_stage {
                LowerAttemptOutcome::Retry {
                    disable_soa: !soa_plan.is_empty()
                        || matches!(next_stage, RetryStage::BaselineOnly),
                    next_stage,
                }
            } else {
                LowerAttemptOutcome::Done(LoweringResult {
                    sparse_rows,
                    pipelined,
                    final_soa_plan: soa_plan,
                    plan_retries,
                    recursive_fns,
                })
            };

            match outcome {
                LowerAttemptOutcome::Done(result) => {
                    if crate::env::knob_enabled(crate::env::EnvKnob::ExplainRepr) {
                        let hp = &self.core.indexes.heap_state.heap;
                        let abi_drops = self.stage_b2.plan.drop_reason_counts();
                        eprintln!(
                            "[repr] heap: typed_mode={:?} nvec={} nstr={} w2={:?} boxed_defs={} packed_vecs={} smi_u32={} split_i64={} fat_str={} host_str={:?}",
                            hp.typed_heap_mode,
                            hp.native_vec_enabled,
                            hp.native_string_enabled,
                            hp.world2_mode,
                            hp.boxed_defs.len(),
                            hp.packed_arr_vec_types.len(),
                            hp.smi_u32_fields.len(),
                            hp.split_i64_fields.len(),
                            hp.fat_str,
                            match &self.stage_b1.fat_region {
                                InstalledFatRegion::HostUtf16Whole => "whole".to_owned(),
                                InstalledFatRegion::HostUtf16Partition(p) => {
                                    format!("part({})", p.host_items.len())
                                }
                                _ => "off".to_owned(),
                            },
                        );
                        eprintln!(
                            "[repr] plans: repr_touched={} soa_types={} pod_flat_active={} flat_i64_arr_active={} abi_accepted={} abi_drops={:?}",
                            self.stage_b1.repr.outcome().touched.len(),
                            result.final_soa_plan.layouts().len(),
                            !self.core.indexes.pod_flat.is_empty(),
                            !self.core.indexes.flat_i64_array.is_empty(),
                            self.stage_b2.plan.flat_map().len(),
                            abi_drops,
                        );
                        for dec in &self.stage_b1.repr.outcome().block.decisions {
                            eprintln!(
                                "[repr.decision] {} family={} chosen={} decline={:?}",
                                dec.subject,
                                dec.family,
                                dec.choice.chosen_str(),
                                dec.choice.decline_str(),
                            );
                        }
                    }
                    break result;
                }
                LowerAttemptOutcome::Retry {
                    disable_soa,
                    next_stage,
                } => {
                    if disable_soa {
                        soa_allowed = false;
                    }
                    retry_stage = next_stage;
                    active_soa_helpers.clear(&mut self.core.defined, &mut self.core.live);
                    plan_retries += 1;
                    funcs = self.core.reset_for_retry(
                        &self.stage_a,
                        &mut self.stage_b1,
                        &mut self.stage_b2,
                        retry_stage.allows_str_plans(),
                    );
                }
            }
        };

        // Remove any tentative ABI or fat-region clones that did not lower `Ok` so downstream
        // passes (`hoist_consts`, `commit`) see the exact same `core.table` entries as staging
        // clones in a scratch table and copying them in only on `Ok`.
        if !self.stage_b2.abi_clone_names.is_empty() || self.stage_b1.fat_region.has_added_items() {
            let lowered_ok: BTreeSet<&JsName> = result
                .sparse_rows
                .iter()
                .filter_map(|row| match row {
                    crate::link::hoist_consts::SparseLoweredRow::Retained(r) => {
                        r.1.is_ok().then_some(&r.0)
                    }
                    crate::link::hoist_consts::SparseLoweredRow::Streamed { name, .. } => {
                        Some(name)
                    }
                    crate::link::hoist_consts::SparseLoweredRow::Declined => None,
                })
                .collect();
            for name in self
                .stage_b2
                .abi_clone_names
                .iter()
                .chain(self.stage_b1.fat_region.added_items())
            {
                if !lowered_ok.contains(name) {
                    self.core.table.remove(name);
                }
            }
        }

        // No further retries are possible. Release snapshots before hoisting and printing.
        let has_enum_sentinel = self
            .stage_a
            .enum_plan
            .as_ref()
            .is_some_and(EnumReprPlan::has_synthesized_items);
        drop(self.stage_a);
        let stage_b1 = self.stage_b1.into_committed();
        self.core.indexes.items = ItemIndex::new();
        self.core.indexes.drop_glue = DropGlueIndex::new();
        self.core.indexes.vtables = VtableIndex::new();
        self.core.indexes.heap_state.windowed_chunk_slice_params = BTreeMap::new();
        self.core.original_names = Vec::new();
        self.core.names = Vec::new();
        PhaseCLowered {
            core: self.core,
            has_enum_sentinel,
            stage_b1,
            stage_b2: self.stage_b2,
            synth: self.synth,
            result,
        }
    }
}

impl<'a> PhaseCLowered<'a> {
    fn install_synthesized(mut self) -> PhaseInstalled<'a> {
        let (added_items, hoist_ran) = self.core.install_synthesized_items_sparse(
            &mut self.result.sparse_rows,
            &mut self.result.pipelined,
            &self.stage_b2.plan,
            self.has_enum_sentinel,
            &self.stage_b2.abi_clone_names,
            &self.stage_b1.fat_region,
            &self.result.final_soa_plan,
            &self.stage_b1.committed_iter_types,
            self.synth,
        );
        PhaseInstalled {
            core: self.core,
            stage_b1: self.stage_b1,
            stage_b2: self.stage_b2,
            result: self.result,
            added_items,
            hoist_ran,
        }
    }
}

impl PhaseInstalled<'_> {
    fn commit(self) -> LaneRun {
        self.core.commit_outcomes(
            self.result,
            self.stage_b1,
            &self.stage_b2,
            self.added_items,
            self.hoist_ran,
        )
    }
}

impl LaneCore<'_> {
    fn register_name(&mut self, name: JsName) {
        self.defined.insert(name.clone());
        self.live.insert(name);
    }

    /// Registers newly offered clone names across `names`, `defined`, and `live` in lockstep.
    fn register_offered_names(&mut self, names: impl IntoIterator<Item = JsName>) {
        let prev_len = self.names.len();
        for name in names {
            self.names.push(name.clone());
            self.register_name(name);
        }
        if self.names.len() != prev_len {
            self.names.sort();
            self.names.dedup();
        }
    }

    /// Removes a previously installed synthetic item from `table`, `defined`, and `live` in
    /// lockstep.
    fn remove_synthetic_item(&mut self, name: &JsName) {
        self.table.remove(name);
        self.defined.remove(name);
        self.live.remove(name);
    }

    /// Registers a freshly allocated compiler-generated item in `defined` and `live` and inserts
    /// it into `table`, emitting a compiler bug diagnostic if the allocated name collides with an
    /// existing program item.
    fn try_insert_generated_item(&mut self, item: LinkItem) -> bool {
        self.register_name(item.name.clone());
        match self.table.entry(item.name.clone()) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(item);
                true
            }
            std::collections::btree_map::Entry::Occupied(_) => false,
        }
    }

    fn insert_fresh_item_or_err(&mut self, item: LinkItem, pass_label: &str) -> bool {
        self.register_name(item.name.clone());
        match self.table.entry(item.name.clone()) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(item);
                true
            }
            std::collections::btree_map::Entry::Occupied(slot) => {
                self.dcx.err(format!(
                    "mires: {pass_label} allocated the name `{}`, which the \
                     program already defines; this is a compiler bug, please report it",
                    slot.key().as_str()
                ));
                false
            }
        }
    }

    fn run_o_if_enabled(
        &mut self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        undo: Option<&mut TableUndoLog>,
    ) -> (OGroup, Option<OGroupCache>) {
        if PassConfig::from_opts(self.opts).o_group() {
            let ctx = self.indexes.o_group_ctx();
            o_group(self.table, funcs, &ctx, &self.live, undo)
        } else {
            (OGroup::default(), None)
        }
    }

    fn refresh_str_prov_string_obs<F: Borrow<Func>>(
        &mut self,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        native_bodies: &BTreeMap<JsName, NativeBody>,
    ) {
        if self.indexes.str_prov.is_fat_decoupled() {
            let post_prov = crate::analysis::str_provenance::analyze_plan(
                self.table,
                funcs,
                native_bodies,
                &self.opts.roots,
            );
            self.indexes
                .str_prov
                .observe_string_provenance(post_prov.string_provenance_observed());
        }
    }

    fn compute_fat_region_plan<F: Borrow<Func>>(
        &self,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, NativeBody>,
    ) -> crate::analysis::str_provenance::FatStrRegion {
        let passes = PassConfig::from_opts(self.opts);
        if self.indexes.fat_str() && passes.is_optimized() && passes.bstr_opt() {
            crate::analysis::str_provenance::compute_fat_region(
                self.table,
                funcs,
                repr_bodies,
                &self.indexes.vtables,
                &self.opts.roots,
                self.indexes.heap().native_string_enabled,
                self.indexes.fast_direct_bytes(),
            )
        } else {
            crate::analysis::str_provenance::FatStrRegion::default()
        }
    }

    fn install_fat_region_and_bodies<S>(
        &mut self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        repr_bodies: &mut BTreeMap<JsName, NativeBody>,
        region_plan: &crate::analysis::str_provenance::FatStrRegion,
        table_undo: Option<&mut TableUndoLog>,
    ) -> (InstalledFatRegion, FatStrOptCtx) {
        let fat_str = self.indexes.fat_str();
        let byte_views = self.indexes.byte_views();
        let mut env = FatRegionEnv {
            table: self.table,
            defined: &mut self.defined,
            live: &mut self.live,
            names: &mut self.names,
            items: &mut self.indexes.items,
            vtables: &self.indexes.vtables,
            byte_views,
            heap: &mut self.indexes.heap_state.heap,
            fat_str,
            opts: self.opts,
        };
        install_fat_region_and_bodies(&mut env, funcs, repr_bodies, region_plan, table_undo)
    }

    /// Computes and installs `Utf16StrPlan` when eligible. Returns `true` iff any function's
    /// SSA body in `funcs` was updated so callers can invalidate cached `EffectsState`.
    fn apply_utf16_str_plan(
        &mut self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        repr: &mut ReprState,
    ) -> bool {
        let plan = crate::analysis::utf16_str::compute_utf16_str_plan(
            self.table,
            funcs,
            repr.outcome(),
            &self.live,
            self.indexes.heap(),
            self.indexes.fat_str(),
            self.opts,
        );
        if !plan.enabled {
            return false;
        }
        self.indexes.heap_state.heap.utf16_str_enabled = true;
        let mut funcs_changed = false;
        if repr.allows_native_repr() && PassConfig::from_opts(self.opts).native_representations() {
            let repr_live = crate::analysis::heap::filter_live_for_repr(
                self.table,
                funcs,
                &self.live,
                self.opts,
                self.indexes.heap(),
            );
            let repr_cx = crate::plan::native_types::ReprCx {
                opts: self.opts,
                drop_glue: &self.indexes.drop_glue,
                heap: self.indexes.heap(),
            };
            let new_repr = crate::plan::native_types::plan_and_commit_post_o(
                self.table,
                funcs,
                &repr_live,
                &repr_cx,
                repr.outcome(),
            );
            let cur = repr.outcome();
            if !cur.is_compatible_post_o_upgrade(&new_repr) {
                self.indexes.heap_state.heap.utf16_str_enabled = false;
                return false;
            }
            let out = repr.outcome_mut();
            for (name, ssa_func) in &new_repr.ssa_bodies {
                if !out.ssa_bodies.contains_key(name) {
                    funcs.insert(name.clone(), Ok(ssa_func.clone()));
                    funcs_changed = true;
                }
            }
            let mut merged_touched = std::mem::take(&mut out.touched);
            merged_touched.extend(new_repr.touched.iter().cloned());
            *out = new_repr;
            out.touched = merged_touched;
        }
        crate::analysis::utf16_str::install_utf16_str_stub_bodies(
            &plan,
            funcs,
            &self.live,
            repr.outcome_mut(),
        );
        funcs_changed
    }

    fn compute_host_str_region_plan<F: Borrow<Func>>(
        &self,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, NativeBody>,
    ) -> crate::analysis::host_str_region::HostStrRegion {
        let passes = PassConfig::from_opts(self.opts);
        if !self.indexes.fat_str()
            && passes.is_optimized()
            && passes.bstr_opt()
            && crate::analysis::host_str_region::env_enabled()
        {
            crate::analysis::host_str_region::compute_host_str_region(
                self.table,
                funcs,
                repr_bodies,
                &self.indexes.items,
                &self.indexes.drop_glue,
                &self.indexes.vtables,
                &self.opts.roots,
                self.indexes.heap().native_string_enabled,
                self.indexes.heap().native_vec_enabled,
                self.indexes.heap().string_capacity_observed,
            )
        } else {
            crate::analysis::host_str_region::HostStrRegion::Disabled
        }
    }

    fn install_host_region_and_bodies(
        &mut self,
        repr_bodies: &mut BTreeMap<JsName, NativeBody>,
        host_plan: &crate::analysis::host_str_region::HostStrRegion,
    ) -> InstalledFatRegion {
        let fat_str = self.indexes.fat_str();
        let byte_views = self.indexes.byte_views();
        let mut env = FatRegionEnv {
            table: self.table,
            defined: &mut self.defined,
            live: &mut self.live,
            names: &mut self.names,
            items: &mut self.indexes.items,
            vtables: &self.indexes.vtables,
            byte_views,
            heap: &mut self.indexes.heap_state.heap,
            fat_str,
            opts: self.opts,
        };
        crate::link::compile::fat_region::install_host_region_and_bodies(
            &mut env,
            repr_bodies,
            host_plan,
        )
    }

    fn install_heap_post_repr(&mut self, mut snapshot: HeapSnapshot, repr: &ReprState) {
        // `repr.bodies` were emitted against `repr`'s locked container modes; keep the post-repr
        // heap plan in lockstep so native bodies and lowered items agree.
        repr.clamp_heap_if_locked(&mut snapshot.heap);
        self.indexes.heap_state = snapshot;
    }

    fn refresh_heap_post_repr<F: Borrow<Func> + Sync>(
        &mut self,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr: &ReprState,
        enum_plan: Option<&EnumReprPlan>,
    ) {
        if !self.opts.is_optimized() {
            self.indexes.heap_state =
                HeapSnapshot::conservative_dev(self.indexes.str_prov.is_fat());
            return;
        }
        let snapshot = refresh_heap_analyses(
            self.table,
            funcs,
            &repr.outcome().bodies,
            self.opts,
            enum_plan,
            self.indexes.str_prov,
            Some(&self.indexes.pod_flat),
        );
        self.install_heap_post_repr(snapshot, repr);
    }

    /// Reference validation needs the names of synthetic items before they are emitted.
    fn prepare_synthetic_names(&mut self, plan: &AbiPlan) -> SyntheticNames {
        for register in plan.spill_names() {
            self.register_name(register.clone());
        }
        if let Some(sentinel) = plan.sentinel_err_name() {
            self.register_name(sentinel.clone());
        }
        for helper in crate::lower::js::i64_pair::HELPER_NAMES {
            if !self.table.contains_key(*helper) {
                self.register_name(JsName::new((*helper).to_owned()));
            }
        }
        for helper in
            crate::lower::js::value::all_large_enum_clone_helper_names(self.table, self.reachable)
        {
            if !self.table.contains_key(&helper) {
                self.register_name(helper);
            }
        }
        // Avoid collisions with private clones and spill registers as well as user symbols.
        let bigint_names = if !self.opts.ecma_target.supports_bigint_literals() {
            crate::lower::bigint::BigIntNames::allocate(self.table, plan.spill_names())
        } else {
            None
        };
        SyntheticNames { bigint_names }
    }

    fn reset_for_retry(
        &mut self,
        stage_a: &StageA,
        stage_b1: &mut StageB1,
        stage_b2: &mut StageB2,
        allow_str_plans: bool,
    ) -> BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> {
        let _scope = crate::profile::scope("lane.retry");
        // Prune spill/sentinel names registered in `defined`/`live` by `prepare_synthetic_names`
        // for the discarded `AbiPlan`, matching ThinLTO rollback cleanup.
        for register in stage_b2.plan.spill_names() {
            if !self.table.contains_key(register) {
                self.defined.remove(register);
                self.live.remove(register);
            }
        }
        if let Some(sentinel) = stage_b2.plan.sentinel_err_name() {
            if !self.table.contains_key(sentinel) {
                self.defined.remove(sentinel);
                self.live.remove(sentinel);
            }
        }
        // Discard speculative layouts across callers and callees, preserving refusal
        // counts for the optimization report.
        stage_b2.plan = stage_b2.plan.emptied();
        stage_b1.repr.clear_for_retry();
        stage_b1.react_report = None;
        self.indexes.str_prov = stage_a.initial_str_prov;
        self.indexes.pod_flat = PodFlatPlan::default();
        self.indexes.flat_i64_array = FlatI64ArrayPlan::default();
        self.indexes.heap_state.heap.utf16_str_enabled = false;
        for clone in std::mem::take(&mut stage_b2.abi_clone_names) {
            self.remove_synthetic_item(&clone);
        }
        let fat_added_items: Vec<JsName> = stage_b1.fat_region.added_items().cloned().collect();
        for added in &fat_added_items {
            self.remove_synthetic_item(added);
        }
        for id in stage_b1.fat_region.added_item_ids() {
            self.indexes.items.remove(id);
        }
        stage_b1.fat_region = InstalledFatRegion::default();
        self.names.clone_from(&self.original_names);
        // Restore original bodies before undoing edits. Re-decoding also lost the
        // newtype constant rewrites that the retained enum layout still requires.
        let redecoded = redecode_evicted_fn_bodies(self.table, &self.original_names);
        stage_b1.table_undo.restore(self.table);
        if let Some(pristine) = &stage_a.pristine_shells {
            pristine.restore(self.table);
        }
        if let Some(enum_plan) = stage_a.enum_plan.as_ref() {
            crate::plan::enum_repr::reapply_newtype_const_trees(self.table, enum_plan, &redecoded);
        }
        let mut funcs = {
            let ctx = self.indexes.ctx();
            build_funcs(self.table, &self.original_names, &ctx)
        };
        crate::opt::type_id_fold::fold_const_type_id_branches(self.table, &self.live, &mut funcs);
        if self.opts.is_optimized() {
            fold_unused_custom_panic_hook(self.table, &self.live, &mut funcs);
        }
        evict_phase_a_fn_bodies(self.table, &funcs, self.opts);
        self.refresh_heap_post_repr(&funcs, &stage_b1.repr, stage_a.enum_plan.as_ref());
        // The O group re-runs on the pristine table and Funcs (both `run_o` and `post_o`,
        // matching a plan-less run), so the retried program is byte-identical to
        // `js-jir-flat-abi=off`.
        let (retry_o, mut retry_cache) = self.run_o_if_enabled(
            &mut funcs,
            self.opts.is_optimized().then_some(&mut stage_b1.table_undo),
        );
        stage_b1.o_stats = retry_o;
        if PassConfig::from_opts(self.opts).o_group() {
            let ctx = self.indexes.o_group_ctx();
            let empty_extra_deletable = BTreeSet::new();
            let post_o = o_group_with_cache(
                self.table,
                &mut funcs,
                &ctx,
                &self.live,
                true,
                &empty_extra_deletable,
                &mut retry_cache,
                Some(&mut stage_b1.table_undo),
            );
            merge_o_stats(&mut stage_b1.o_stats, post_o);
        }
        self.refresh_str_prov_string_obs(&funcs, &stage_b1.repr.outcome().bodies);
        let (mut effects, o_range_asserts, o_range_comparisons) =
            EffectsState::from_cache(retry_cache);
        stage_b1.o_range_asserts = o_range_asserts;
        stage_b1.o_range_comparisons = o_range_comparisons;
        self.refresh_heap_post_repr(&funcs, &stage_b1.repr, stage_a.enum_plan.as_ref());
        if allow_str_plans
            && !self.indexes.fat_str()
            && self.apply_utf16_str_plan(&mut funcs, &mut stage_b1.repr)
        {
            effects.mark_stale();
        }
        let (fat_region, fat_str_opt) = if !allow_str_plans {
            (InstalledFatRegion::default(), FatStrOptCtx::default())
        } else if self.indexes.fat_str() {
            let region_plan = self.compute_fat_region_plan(&funcs, &stage_b1.repr.outcome().bodies);
            self.install_fat_region_and_bodies(
                &mut funcs,
                &mut stage_b1.repr.outcome_mut().bodies,
                &region_plan,
                self.opts.is_optimized().then_some(&mut stage_b1.table_undo),
            )
        } else {
            let host_plan =
                self.compute_host_str_region_plan(&funcs, &stage_b1.repr.outcome().bodies);
            let host_region = self.install_host_region_and_bodies(
                &mut stage_b1.repr.outcome_mut().bodies,
                &host_plan,
            );
            (host_region, FatStrOptCtx::default())
        };
        if fat_region.has_added_items() {
            effects.mark_stale();
        }
        let tco_changed = {
            let has_custom_allocator =
                crate::opt::tail_call::table_has_custom_allocator(self.table);
            let drop_stats = crate::opt::tail_call::eliminate_recursive_drop_glue(
                self.table,
                &mut funcs,
                &mut stage_b1.repr.outcome_mut().bodies,
                None,
                crate::opt::tail_call::DropGlueTcoOptions {
                    has_custom_allocator,
                    allow_cross_universe: true,
                },
            );
            let excluded = remove_repr_bodies(&mut funcs, &stage_b1.repr.outcome().bodies);
            let self_tco =
                crate::opt::tail_call::run_self_tail_calls(self.table, &mut funcs, None, None);
            funcs.extend(excluded);
            if !drop_stats.repr_bodies_replaced.is_empty() {
                stage_b1
                    .repr
                    .outcome_mut()
                    .touched
                    .extend(drop_stats.repr_bodies_replaced.iter().cloned());
            }
            !drop_stats.funcs_transformed.is_empty() || !self_tco.is_empty()
        };
        if tco_changed {
            effects.mark_stale();
        }
        stage_b1.effects = effects;
        stage_b1.fat_region = fat_region;
        stage_b1.fat_str_opt = fat_str_opt;
        funcs
    }

    /// Stage 6: hoist constant tables and ES2018 BigInts and insert synthesized spill, BigInt, and
    /// byte-string constant items into `self.table` over sparse rows where hoist-free functions
    /// already streamed through `prepare_apply` and dropped their ASTs.
    #[expect(
        clippy::too_many_arguments,
        reason = "stage 6 coordinates sparse rows, pipelined facts, ABI spills, fat regions, and synthetic names"
    )]
    fn install_synthesized_items_sparse(
        &mut self,
        sparse_rows: &mut Vec<crate::link::hoist_consts::SparseLoweredRow>,
        pipelined: &mut Vec<PipelinedItem>,
        plan: &AbiPlan,
        has_enum_sentinel: bool,
        abi_clone_names: &BTreeSet<JsName>,
        fat_region: &InstalledFatRegion,
        soa: &SoaPlan,
        committed_iter_types: &BTreeSet<mires_object::jir::TypeId>,
        synth: SyntheticNames,
    ) -> (bool, bool) {
        use crate::link::hoist_consts::{HoistSkippedSummary, SparseLoweredRow};

        // The spill registers the plan needs are items like any other, and they have to be in the
        // table and reachable before a lowering that names them is checked against either.
        let spills = plan.spill_items();
        let mut added_items = !spills.is_empty()
            || has_enum_sentinel
            || !abi_clone_names.is_empty()
            || fat_region.has_added_items();
        // Synthesize deduplicated deep-clone helpers for large enums BEFORE `hoist_consts::run_sparse`
        // so internal tag encoding and BigInt hoisting process them in lockstep with callers.
        let mut clone_referenced =
            collect_missing_enum_clone_refs_sparse(sparse_rows, pipelined, self.table);
        let clone_prefix = crate::lower::js::value::LARGE_ENUM_CLONE_PREFIX;
        for item in self.table.values() {
            if item.refs.is_empty() {
                continue;
            }
            for r in item
                .refs
                .range::<str, _>(str_range_from(clone_prefix))
                .take_while(|r| r.as_str().starts_with(clone_prefix))
            {
                if !clone_referenced.contains(r) && !self.table.contains_key(r) {
                    clone_referenced.insert(r.clone());
                }
            }
        }
        if !clone_referenced.is_empty() {
            for (helper_name, helper_lowering) in
                crate::lower::js::value::needed_enum_clone_lowerings_for_table(
                    self.table,
                    self.reachable,
                    &clone_referenced,
                    Some(self.indexes.pod_flat()),
                    Some(self.indexes.flat_i64_array()),
                    Some(&self.indexes.heap().split_i64_fields),
                    Some(soa),
                    (!committed_iter_types.is_empty()).then_some(committed_iter_types),
                )
            {
                let inserted = self.try_insert_generated_item(make_generated_link_item(
                    helper_name.clone(),
                    ItemKind::Fn,
                    helper_lowering.refs.clone(),
                    "large enum clone helper",
                ));
                if inserted {
                    sparse_rows.push(SparseLoweredRow::Retained(Box::new((
                        helper_name,
                        Ok(helper_lowering),
                        OptStats::default(),
                        None,
                    ))));
                    pipelined.push(PipelinedItem::Retained {
                        ast_verified: false,
                    });
                    added_items = true;
                }
            }
        }
        // `pod_flat` and `flat_i64_array` are no longer queried after enum-clone helper synthesis;
        // release them before `hoist_consts::run_sparse` and Stage 7 allocate peak buffers.
        self.indexes.pod_flat = PodFlatPlan::default();
        self.indexes.flat_i64_array = FlatI64ArrayPlan::default();
        self.indexes.heap_state.heap.utf16_str_enabled = false;
        // Synthesize shared module-level `const` bindings for pure immutable promoted constant
        // references (`ConstTree::Reference`, e.g. `&RawWakerVTable::new(...)`) BEFORE
        // `hoist_consts::run_sparse` so internal tag encoding and `apply` process them in lockstep.
        let mut const_refs: BTreeMap<JsName, jsast::Expr> = BTreeMap::new();
        for row in sparse_rows.iter_mut() {
            if let SparseLoweredRow::Retained(entry) = row {
                if let Ok(lowering) = &mut entry.1 {
                    for (const_name, expr) in std::mem::take(&mut lowering.hoisted_consts) {
                        const_refs.entry(const_name).or_insert(expr);
                    }
                }
            }
        }
        let es2018_target = !self.opts.ecma_target.supports_bigint_literals();
        for (const_name, expr) in const_refs {
            let expr = wrap_es2018_bigint_const(expr, es2018_target);
            let decl = jsast::const_(const_name.as_str(), expr);
            let refs = refs_of(&decl, &const_name);
            let inserted = self.try_insert_generated_item(make_generated_link_item(
                const_name.clone(),
                ItemKind::Const,
                refs.clone(),
                "hoisted constant reference",
            ));
            if inserted {
                sparse_rows.push(SparseLoweredRow::Retained(Box::new((
                    const_name,
                    Ok(LoweredItem {
                        decl,
                        refs,
                        names: Vec::new(),
                        loc: None,
                        dts: None,
                        zombies: Vec::new(),
                        js_alloc_origins: Vec::new(),
                        bigints: BTreeSet::new(),
                        hoisted_consts: BTreeMap::new(),
                    }),
                    OptStats::default(),
                    None,
                ))));
                pipelined.push(PipelinedItem::Retained {
                    ast_verified: false,
                });
                added_items = true;
            }
        }
        let mut hoist_ran = false;
        let passes = PassConfig::from_opts(self.opts);
        if passes.is_optimized() {
            if passes.hoist_consts() {
                let mut skipped_summary = HoistSkippedSummary::default();
                for (row, slot) in sparse_rows.iter().zip(pipelined.iter_mut()) {
                    if let (
                        SparseLoweredRow::Streamed { name, .. },
                        PipelinedItem::Streamed { facts, .. },
                    ) = (row, slot)
                    {
                        if let Some(item_facts) = facts.take() {
                            skipped_summary.absorb(item_facts, self.live.contains(name));
                        }
                    }
                }
                hoist_ran = true;
                added_items |= crate::profile::time("lane.S6.hoist_consts", || {
                    crate::link::hoist_consts::run_sparse(
                        self.table,
                        sparse_rows,
                        &skipped_summary,
                        &mut self.defined,
                        &mut self.live,
                        self.opts,
                        self.indexes.fat_str(),
                    )
                });
            }
            if let Some(names) = &synth.bigint_names {
                for (row, slot) in sparse_rows.iter_mut().zip(pipelined.iter_mut()) {
                    let SparseLoweredRow::Retained(entry) = row else {
                        continue;
                    };
                    let Ok(lowering) = &mut entry.1 else { continue };
                    if !matches!(lowering.decl, jsast::Stmt::FunctionDecl { .. }) {
                        continue;
                    }
                    let prev_bigints = lowering.bigints.len();
                    crate::lower::bigint::hoist(&mut lowering.decl, names, &mut lowering.bigints);
                    if lowering.bigints.len() != prev_bigints {
                        if let PipelinedItem::Retained { ast_verified } = slot {
                            *ast_verified = false;
                        }
                    }
                    lowering.refs = refs_of(&lowering.decl, &entry.0);
                }
            }
        }
        for spill in spills {
            // Never `insert`: a register's name was allocated around every name the program already
            // spells (`plan::abi_flat::allocate_spill_names`), and overwriting an item that the
            // program does define would delete it. Unreachable, and a hard error if it ever is not.
            self.insert_fresh_item_or_err(spill, "the flat direct-call ABI spill register");
        }

        // One `const` per BigInt constant the lowerings name, plus the `BigInt` test and the
        // throwing function the guarded uses name, the same way: prepared before `apply` checks a
        // lowering against `defined` and `live`, and never over an item the program defines (the
        // prefix was allocated around all of them). A binding no installed item ends up naming is
        // unreachable and is not printed.
        let constants: BTreeSet<&str> = sparse_rows
            .iter()
            .filter_map(|row| match row {
                SparseLoweredRow::Retained(entry) => entry.1.as_ref().ok(),
                SparseLoweredRow::Streamed { .. } | SparseLoweredRow::Declined => None,
            })
            .flat_map(|lowering| lowering.bigints.iter().map(String::as_str))
            .collect();
        let added_bigints = match &synth.bigint_names {
            Some(names) => install_bigint_support_items(
                self.dcx,
                self.table,
                &mut self.defined,
                &mut self.live,
                names,
                constants,
                self.opts,
            ),
            None => false,
        };
        (added_items || added_bigints, hoist_ran)
    }

    /// Stage 7: apply every lowered declaration into `self.table`, emit diagnostics for any
    /// declined item, install required runtime helper items, and assemble the final [`LaneRun`].
    fn commit_outcomes(
        self,
        result: LoweringResult,
        stage_b1: StageB1Committed,
        stage_b2: &StageB2,
        added_items: bool,
        hoist_ran: bool,
    ) -> LaneRun {
        let mut passes = Passes::default();
        let mut range_asserts: u64 = stage_b1.o_range_asserts;
        let mut range_comparisons: u64 = stage_b1.o_range_comparisons;
        let mut witnesses_recorded: u64 = u64::from(
            stage_b1.o_stats.witnesses_recorded + stage_b1.o_stats.inline.witnesses_recorded,
        );
        let mut witnesses_failed: u64 =
            u64::from(stage_b1.o_stats.witnesses_failed + stage_b1.o_stats.inline.witnesses_failed);
        let prepared_commits = crate::profile::time("lane.S7.prepare_commits", || {
            prepare_commits_sparse(
                self.table,
                &self.defined,
                &self.live,
                self.opts,
                self.indexes.fat_str(),
                self.indexes.heap_state.plain_box_only,
                &stage_b1.fat_region,
                &stage_b2.plan,
                &stage_b1.fat_str_opt,
                result.sparse_rows,
                result.pipelined,
                result.recursive_fns.as_ref(),
                hoist_ran,
            )
        });
        let mut outcomes = BTreeMap::new();
        for prepared in prepared_commits {
            range_asserts += u64::from(prepared.stats.asserts_removed);
            range_comparisons += u64::from(prepared.stats.range_comparisons_folded);
            witnesses_recorded += u64::from(prepared.stats.witnesses_recorded);
            witnesses_failed += u64::from(prepared.stats.witnesses_failed);
            let Some(item) = self.table.get_mut(&prepared.name) else {
                continue;
            };
            let class = item.jir.summary().map(|s| s.class()).unwrap_or_default();
            let mut host_args = prepared.stats.host_args.clone();
            let mut slice_iterator_final_emitted = 0;
            let disposition = match prepared.action {
                CommitAction::Missing => continue,
                CommitAction::Declined(decline) => LaneDisposition::Declined {
                    decline,
                    refs_equal: true,
                },
                CommitAction::Applied(ready) => {
                    let applied = ready.install(item);
                    if PassConfig::from_opts(self.opts).ast_dce() {
                        host_args.final_emitted = prepared.stats.host_args.would_lower;
                        slice_iterator_final_emitted =
                            prepared.stats.slice_iterator_loops_would_lower;
                    }
                    record_applied_passes(
                        &mut passes,
                        item,
                        &prepared.name,
                        &prepared.stats,
                        &stage_b1.o_stats,
                        self.opts,
                    );
                    LaneDisposition::Jir {
                        bytes_jir: applied.bytes,
                        bytes_min: applied.bytes_min,
                        refs_equal: !applied.refs_changed,
                    }
                }
                CommitAction::Refused { message, decline } => {
                    self.dcx.err(message);
                    LaneDisposition::Declined {
                        decline,
                        refs_equal: false,
                    }
                }
            };
            let outcome = LaneOutcome {
                name: prepared.name.clone(),
                class,
                disposition,
                alloc_json: prepared.alloc,
                js_alloc_json: prepared.js_alloc_json,
                host_args,
                slice_iterator_would_lower: prepared.stats.slice_iterator_loops_would_lower,
                slice_iterator_final_emitted,
            };
            outcomes.insert(prepared.name, outcome);
        }

        // JIR is the only lowering lane: any offered item that fails to lower is a hard link error.
        for outcome in outcomes.values().filter(|o| !o.is_jir()) {
            emit_lowering_declined_diag(
                self.dcx,
                &outcome.name,
                outcome.decline(),
                self.table.get(&outcome.name),
                Some(&*self.table),
            );
        }

        let mut helper_candidates: BTreeSet<JsName> = crate::lower::js::i64_pair::HELPER_NAMES
            .iter()
            .map(|&name| JsName::new(name.to_owned()))
            .collect();
        helper_candidates.extend(result.final_soa_plan.all_helper_names());
        let mut existing: BTreeSet<JsName> = BTreeSet::new();
        for cand in &helper_candidates {
            if self.table.contains_key(cand) {
                existing.insert(cand.clone());
            }
        }
        let mut referenced: BTreeSet<JsName> = BTreeSet::new();
        let mut remaining: Vec<JsName> = helper_candidates.into_iter().collect();
        for item in self.table.values() {
            if remaining.is_empty() {
                break;
            }
            if item.refs.is_empty() {
                continue;
            }
            remaining.retain(|cand| {
                if item.refs.contains(cand) {
                    referenced.insert(cand.clone());
                    false
                } else {
                    true
                }
            });
        }
        let helper_items = crate::lower::js::i64_pair::needed_helper_items(&referenced, &existing);
        let soa_helper_items = crate::lower::js::soa::needed_helper_items(
            &result.final_soa_plan,
            &referenced,
            &existing,
        );
        let added_items = added_items || !helper_items.is_empty() || !soa_helper_items.is_empty();
        for helper in helper_items.into_iter().chain(soa_helper_items) {
            if let std::collections::btree_map::Entry::Vacant(slot) =
                self.table.entry(helper.name.clone())
            {
                slot.insert(helper);
            }
        }

        // When region-scoped `fat_str` kept every root/export outside `R`, report `fat_str = false`
        // to `link.rs` so host export facades use fast `StrWireRepr::Bytes`.
        let final_fat_str = if stage_b1.fat_region.is_fat_partition() {
            false
        } else {
            self.indexes.fat_str()
        };
        let mut heap = self.indexes.heap_state.heap;
        heap.fat_str = final_fat_str;
        let host_str_mode = stage_b1.fat_region.host_str_mode();

        LaneRun {
            outcomes,
            passes,
            o: stage_b1.o_stats,
            range_asserts,
            range_comparisons,
            witnesses_recorded,
            witnesses_failed,
            abi_json: stage_b2.plan.json(true),
            // The representation plan's accounting: present whenever its analysis ran.
            repr: stage_b1.repr_report,
            plan_retries: result.plan_retries,
            added_items,
            byte_views: self.indexes.heap_state.byte_views,
            heap,
            host_str_mode,
            react_report: stage_b1.react_report,
        }
    }
}

/// Records pass counts and item optimization metadata for a successfully applied item.
fn record_applied_passes(
    passes: &mut Passes,
    item: &mut LinkItem,
    name: &JsName,
    stats: &OptStats,
    o_stats: &OGroup,
    opts: &Opts,
) {
    // What `js-opt-report`'s `passes.applied` reads: a pass is applied to an item only when it
    // changed the item AND that item's lowering is what was printed.
    let pass_cfg = PassConfig::from_opts(opts);
    if stats.sroa_changed && pass_cfg.sroa_ast() {
        passes.applied.sroa += 1;
        item.optimization.applied.insert("sroa".to_owned());
    }
    if (stats.ast_dce_changed || o_stats.dce_items.contains(name)) && pass_cfg.ast_dce() {
        passes.applied.ast_dce += 1;
        item.optimization.applied.insert("ast-dce".to_owned());
    }
    if o_stats.inline.items.contains(name) && pass_cfg.o_group() {
        passes.applied.inline += 1;
    }
    if o_stats.devirt.items.contains(name) && pass_cfg.o_group() {
        passes.applied.devirt += 1;
    }
}

/// Recomputes the reachable byte-view policy, heap plan, and post-SSA SMI `u32` fields together
/// so the `raw_byte_derefs` guard cannot drift between initial lowering and retries.
fn remove_repr_bodies<S>(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
) -> BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>> {
    let mut excluded = BTreeMap::new();
    for name in repr_bodies.keys() {
        if let Some(entry) = funcs.remove(name) {
            excluded.insert(name.clone(), entry);
        }
    }
    excluded
}

fn refresh_heap_analyses<F: Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    opts: &Opts,
    enum_plan: Option<&EnumReprPlan>,
    str_prov: StrProvState,
    pod_flat: Option<&PodFlatPlan>,
) -> HeapSnapshot {
    let byte_views = crate::analysis::byte_views::analyze_reachable(
        table,
        funcs,
        native_bodies,
        &opts.roots,
        pod_flat,
    );
    let analysis = crate::analysis::heap::analyze_reachable_with_str_prov_and_pod_flat_ex(
        table,
        funcs,
        native_bodies,
        opts,
        byte_views,
        str_prov.is_fat(),
        str_prov.string_observed(),
        pod_flat,
    );
    let mut heap = analysis.plan;
    let raw_bv = byte_views.mode() == ByteViewMode::RawByteDerefs;
    heap.smi_u32_fields = if let Some(enum_plan) = enum_plan {
        let filtered = crate::analysis::heap::filter_ptr_world_escaped_fields(
            table,
            heap.ptr_world(),
            raw_bv,
            &enum_plan.smi_u32_fields,
        );
        crate::analysis::heap::filter_smi_u32_fields_post_ssa(table, funcs, &filtered)
    } else {
        BTreeSet::new()
    };
    heap.split_i64_fields = if let Some(enum_plan) = enum_plan {
        let filtered = crate::analysis::heap::filter_ptr_world_escaped_fields(
            table,
            heap.ptr_world(),
            raw_bv,
            &enum_plan.split_i64_fields,
        );
        crate::analysis::heap::filter_split_i64_fields_post_ssa(table, funcs, &filtered)
    } else {
        BTreeSet::new()
    };
    HeapSnapshot {
        byte_views,
        heap,
        plain_box_only: analysis.plain_box_only,
        windowed_chunk_slice_params: analysis.windowed_chunk_slice_params,
        has_int_to_ptr: analysis.has_int_to_ptr,
    }
}

/// What every lowering of one lane pass shares: the options and the program-wide indexes/analyses.
pub(super) struct Ctx<'a> {
    pub(super) opts: &'a Opts,
    pub(super) items: &'a ItemIndex,
    pub(super) drop_glue: &'a DropGlueIndex,
    pub(super) vtables: &'a VtableIndex,
    pub(super) byte_views: ByteViewPlan,
    pub(super) heap: &'a HeapPlan,
    pub(super) fat_str: bool,
    pub(super) track_panic_unwind: bool,
}

/// The names the lane offers to the lowerer, sorted and deduplicated.
fn offered(table: &BTreeMap<JsName, LinkItem>, reachable: &[JsName], _opts: &Opts) -> Vec<JsName> {
    let mut names: Vec<JsName> = reachable
        .iter()
        .filter(|name| {
            let Some(item) = table.get(*name) else {
                return false;
            };
            // A body the link step decoded is the whole of what the lowerer can be given: an item
            // without one was never encoded (it is synthesized) and is not a lane decision at all.
            matches!(
                (item.jir.body(), item.jir.summary(), item.jir.interns()),
                (Some(_), Some(_), Some(_))
            )
        })
        .cloned()
        .collect();
    names.sort();
    names.dedup();
    names
}

/// One item's declaration, or the decline that stopped it, what the passes did to it, and its
/// alloc-site accounting as the sidecar's `alloc` block (`None` for an item with no `Func`).
type Lowered = (
    JsName,
    Result<LoweredItem, Decline>,
    OptStats,
    Option<String>,
);

/// The lowerer's view of one item, or `None` when the item is not a lane decision.
pub(super) fn lower_input<'a>(
    name: &'a JsName,
    item: &'a LinkItem,
    ctx: &Ctx<'a>,
    phase: LoweringPhase<'a>,
) -> Option<LowerInput<'a>> {
    lower_input_with_retargets(name, item, ctx, phase, crate::lower::EMPTY_CALL_RETARGETS)
}

fn lower_input_with_retargets<'a>(
    name: &'a JsName,
    item: &'a LinkItem,
    ctx: &Ctx<'a>,
    phase: LoweringPhase<'a>,
    call_retargets: &'a crate::lower::CallRetargets,
) -> Option<LowerInput<'a>> {
    let interns = item.jir.interns()?;
    Some(LowerInput {
        name,
        summary: item.jir.summary()?,
        body: item.jir.body_ref()?,
        origins: item.jir.origins(),
        interns,
        table: &interns.types,
        opts: ctx.opts,
        items: ctx.items,
        drop_glue: ctx.drop_glue,
        vtables: ctx.vtables,
        phase,
        call_retargets,
        byte_views: ctx.byte_views,
        heap: Some(ctx.heap),
        nested_clone: crate::lower::NestedClone::default(),
        str_repr: StrWireRepr::from_fat(ctx.fat_str),
        track_panic_unwind: ctx.track_panic_unwind,
    })
}

/// Compact local measurements for one function during Phase B2 ABI screening.
#[derive(Debug, Eq, PartialEq)]
struct LocalLowering {
    bytes: u64,
    alloc: (u64, u64, u64),
    direct_calls: BTreeSet<JsName>,
    loop_calls: BTreeSet<JsName>,
}

impl LocalLowering {
    fn from_ir_estimate(estimate: crate::plan::ir_cost::AbiIrEstimate) -> Self {
        Self {
            bytes: estimate.bytes,
            alloc: estimate.alloc,
            direct_calls: estimate.direct_calls,
            loop_calls: estimate.loop_calls,
        }
    }
}

/// Computes transitively loop-called function names directly from JIR-R CFGs so local ABI
/// screening does not have to lower untouched functions.
fn compute_hot_items<F: Borrow<Func>>(
    source_table: &BTreeMap<JsName, LinkItem>,
    source_funcs: &BTreeMap<JsName, Result<F, Decline>>,
) -> BTreeSet<JsName> {
    let mut direct_calls: BTreeMap<JsName, BTreeSet<JsName>> = BTreeMap::new();
    let mut hot_work: Vec<JsName> = Vec::new();
    for (name, entry) in source_funcs {
        let Ok(func) = entry else { continue };
        let func = func.borrow();
        let Some(interns) = source_table.get(name).and_then(|item| item.jir.interns()) else {
            continue;
        };
        let looping = crate::opt::cfg::Cfg::of(func).looping_blocks();
        let mut callees = BTreeSet::new();
        for (block_id, block) in func.blocks.iter_enumerated() {
            let in_loop = looping.get(block_id.0 as usize).copied().unwrap_or(false);
            for op in block.all_ops() {
                let link_name = match &op.kind {
                    crate::jir::repr::OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } => *link_name,
                    crate::jir::repr::OpKind::Drop {
                        glue: crate::jir::semantic::DropGlue::Direct(target),
                        ..
                    } => target.link_name,
                    _ => continue,
                };
                if let Some(callee_str) = interns.str(link_name) {
                    let callee_name = JsName::new(callee_str.to_owned());
                    if in_loop {
                        hot_work.push(callee_name.clone());
                    }
                    callees.insert(callee_name);
                }
            }
        }
        if !callees.is_empty() {
            direct_calls.insert(name.clone(), callees);
        }
    }
    let mut hot_items = BTreeSet::new();
    while let Some(name) = hot_work.pop() {
        if hot_items.contains(&name) {
            continue;
        }
        if let Some(callees) = direct_calls.get(&name) {
            hot_work.extend(callees.iter().cloned());
        }
        hot_items.insert(name);
    }
    hot_items
}

/// All non-clone function names whose bodies are affected by `abi`.
fn affected_non_clone_names(abi: &AbiPlan) -> BTreeSet<JsName> {
    let mut affected: BTreeSet<JsName> = BTreeSet::new();
    affected.extend(abi.touched_names().iter().cloned());
    affected.extend(abi.retargeted_callers().cloned());
    affected.extend(abi.site_retargeted_callers().cloned());
    affected.extend(abi.target_names().cloned());
    for clone in abi.clones().keys() {
        affected.remove(clone);
    }
    affected
}

/// Local-delta physical ABI screener: precomputes untouched baseline analytical estimates and then
/// measures only the functions touched by each economic group after its ABI rewrite.
struct LocalAbiScreener<'a> {
    source_table: &'a BTreeMap<JsName, LinkItem>,
    source_funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    opts: &'a Opts,
    hot_items: BTreeSet<JsName>,
    baseline_cache: BTreeMap<JsName, Option<LocalLowering>>,
}

impl<'a> LocalAbiScreener<'a> {
    fn new(
        source_table: &'a BTreeMap<JsName, LinkItem>,
        source_funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        opts: &'a Opts,
        candidate: &AbiPlan,
    ) -> Self {
        let hot_items = compute_hot_items(source_table, source_funcs);
        let mut ordered: Vec<JsName> = affected_non_clone_names(candidate).into_iter().collect();
        ordered.sort_by(|a, b| {
            let blocks = |name: &JsName| {
                source_funcs
                    .get(name)
                    .and_then(|entry| entry.as_ref().ok())
                    .map_or(0, |func| func.blocks.len())
            };
            blocks(b).cmp(&blocks(a)).then_with(|| a.cmp(b))
        });
        let weight_alloc = opts.weight_alloc();
        let measure = |name: &JsName| {
            source_funcs
                .get(name)
                .and_then(|entry| entry.as_ref().ok())
                .and_then(|func| {
                    let interns = source_table.get(name)?.jir.interns()?;
                    Some(LocalLowering::from_ir_estimate(
                        crate::plan::ir_cost::estimate_abi_cost(
                            func.as_func(),
                            interns,
                            opts,
                            weight_alloc,
                        ),
                    ))
                })
        };
        let lowered = if ordered.len() >= 64 && crate::par::num_threads() > 1 {
            crate::par::map(&ordered, measure)
        } else {
            ordered.iter().map(measure).collect()
        };
        let baseline_cache = ordered.into_iter().zip(lowered).collect();
        Self {
            source_table,
            source_funcs,
            opts,
            hot_items,
            baseline_cache,
        }
    }

    fn baseline_lowering(&self, name: &JsName) -> Option<&LocalLowering> {
        self.baseline_cache.get(name).and_then(Option::as_ref)
    }

    /// Computes the uncompressed local minified-byte and allocation deltas over only the
    /// functions touched by `abi` (plus any private clones and spill registers it adds).
    fn screen_local(&self, abi: &AbiPlan) -> Option<crate::plan::physical_cost::LocalDelta> {
        crate::profile::bump(crate::profile::Counter::TrialPhysical);
        if abi.is_empty() {
            return Some(crate::plan::physical_cost::LocalDelta::default());
        }

        let affected = affected_non_clone_names(abi);

        let mut clone_items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut trial_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> =
            BTreeMap::new();
        for name in &affected {
            if let Some(entry) = self.source_funcs.get(name) {
                trial_funcs.insert(name.clone(), entry.clone());
            }
        }
        if !abi.clones().is_empty() {
            // Screening needs only the intern tables of private clones.
            let mut shell_sources: BTreeMap<JsName, LinkItem> = BTreeMap::new();
            for source in abi.clones().values() {
                if !shell_sources.contains_key(source) {
                    if let Some(item) = self.source_table.get(source) {
                        shell_sources.insert(source.clone(), interns_shell_link_item(item));
                    }
                }
            }
            abi.install_clones_into(
                &shell_sources,
                self.source_funcs,
                &mut clone_items,
                &mut trial_funcs,
            );
        }
        let trial_funcs = abi.rewrite_subset_verified(trial_funcs, self.source_table, &clone_items);

        let weight_alloc = self.opts.weight_alloc();
        let measure_one = |name: &JsName,
                           entry: &Result<VerifiedFunc<AbiRewritten>, Decline>|
         -> Result<Option<LocalLowering>, ()> {
            let Ok(func) = entry else {
                return if abi.touches(name) { Err(()) } else { Ok(None) };
            };
            let Some(item) = clone_items
                .get(name)
                .or_else(|| self.source_table.get(name))
            else {
                return Err(());
            };
            let Some(interns) = item.jir.interns() else {
                return Err(());
            };
            Ok(Some(LocalLowering::from_ir_estimate(
                crate::plan::ir_cost::estimate_abi_cost(
                    func.as_func(),
                    interns,
                    self.opts,
                    weight_alloc,
                ),
            )))
        };

        let mut before_min: u64 = 0;
        let mut delta_min: i64 = abi
            .spill_items()
            .iter()
            .map(|item| item.js.len() as i64)
            .sum();
        let mut delta_alloc: i64 = 0;
        let mut delta_loop_alloc: i64 = 0;
        let mut delta_alloc_term: i64 = 0;
        let mut call_graph_changed = false;
        let mut absorb_lowering =
            |name: &JsName, is_clone: bool, after: LocalLowering| -> Option<()> {
                let hot = self.hot_items.contains(name);
                let (after_alloc, after_lex_loops, after_lex_term) = after.alloc;
                let after_eff_loops = if hot { after_alloc } else { after_lex_loops };
                let after_eff_term =
                    propagated_alloc_term(after_alloc, after_lex_term, hot, weight_alloc);
                delta_min += after.bytes as i64;
                delta_alloc += after_alloc as i64;
                delta_loop_alloc += after_eff_loops as i64;
                delta_alloc_term += after_eff_term as i64;

                if is_clone {
                    call_graph_changed = true;
                } else {
                    let before = self.baseline_lowering(name)?;
                    let (before_alloc, before_lex_loops, before_lex_term) = before.alloc;
                    let before_eff_loops = if hot { before_alloc } else { before_lex_loops };
                    let before_eff_term =
                        propagated_alloc_term(before_alloc, before_lex_term, hot, weight_alloc);
                    before_min = before_min.saturating_add(before.bytes);
                    delta_min -= before.bytes as i64;
                    delta_alloc -= before_alloc as i64;
                    delta_loop_alloc -= before_eff_loops as i64;
                    delta_alloc_term -= before_eff_term as i64;
                    if before.direct_calls != after.direct_calls
                        || before.loop_calls != after.loop_calls
                    {
                        call_graph_changed = true;
                    }
                }
                Some(())
            };

        if trial_funcs.len() >= 64 && crate::par::num_threads() > 1 {
            // Giant ABI-connected parser clusters (hundreds of mutually recursive functions)
            // would otherwise serialize all of `lane.B2.physical` on a single core. Measure them
            // heaviest-first across all cores, consuming and dropping each trial `Func` inside its
            // worker before returning scalar `LocalLowering` metrics.
            let mut work: Vec<(JsName, Result<VerifiedFunc<AbiRewritten>, Decline>)> =
                trial_funcs.into_iter().collect();
            work.sort_by(|(na, ea), (nb, eb)| {
                let blocks = |e: &Result<VerifiedFunc<AbiRewritten>, Decline>| {
                    e.as_ref().map_or(0, |f| f.blocks.len())
                };
                blocks(eb).cmp(&blocks(ea)).then_with(|| na.cmp(nb))
            });
            let aborted = std::sync::atomic::AtomicBool::new(false);
            let results = crate::par::map_owned(work, |(name, entry)| {
                if aborted.load(std::sync::atomic::Ordering::Relaxed) {
                    drop(entry);
                    return Err(());
                }
                let is_clone = clone_items.contains_key(&name);
                let res = measure_one(&name, &entry);
                drop(entry);
                match res {
                    Ok(Some(lowering)) => Ok(Some((name, is_clone, lowering))),
                    Ok(None) => Ok(None),
                    Err(()) => {
                        aborted.store(true, std::sync::atomic::Ordering::Relaxed);
                        Err(())
                    }
                }
            });
            drop(clone_items);
            for res in results {
                match res {
                    Ok(Some((name, is_clone, lowering))) => {
                        absorb_lowering(&name, is_clone, lowering)?;
                    }
                    Ok(None) => {}
                    Err(()) => return None,
                }
            }
        } else {
            for (name, entry) in trial_funcs {
                let is_clone = clone_items.contains_key(&name);
                let res = measure_one(&name, &entry);
                drop(entry);
                match res {
                    Ok(Some(lowering)) => {
                        absorb_lowering(&name, is_clone, lowering)?;
                    }
                    Ok(None) => {}
                    Err(()) => return None,
                }
            }
            drop(clone_items);
        }

        Some(crate::plan::physical_cost::LocalDelta {
            before_min,
            delta_min,
            delta_alloc,
            delta_loop_alloc,
            delta_alloc_term,
            call_graph_changed,
        })
    }
}

/// Builds a lightweight [`LinkItem`] shell carrying only `source`'s `Arc<Interns>` / `Arc<Object>`
/// handle so analytical ABI screening clones never duplicate `ItemSummary`, `OriginTable`,
/// `FnBodyHeader`, `refs`, or baseline `js`.
fn interns_shell_link_item(source: &LinkItem) -> LinkItem {
    let summary = Box::new(
        mires_object::jir::summary::ItemSummary::synthetic_available(
            JsName::new(String::new()),
            None,
        ),
    );
    let jir = match &source.jir {
        crate::item::LinkJir::Synthesized => crate::item::LinkJir::Synthesized,
        crate::item::LinkJir::SummaryOnly { linked_interns, .. } => {
            crate::item::LinkJir::SummaryOnly {
                summary,
                linked_interns: linked_interns.clone(),
            }
        }
        crate::item::LinkJir::Encoded {
            object,
            linked_interns,
            ..
        }
        | crate::item::LinkJir::EvictedFn {
            object,
            linked_interns,
            ..
        } => match linked_interns {
            Some(arc) => crate::item::LinkJir::SummaryOnly {
                summary,
                linked_interns: Some(Arc::clone(arc)),
            },
            None => crate::item::LinkJir::Encoded {
                summary,
                object: Arc::clone(object),
                linked_interns: None,
            },
        },
        crate::item::LinkJir::Decoded {
            object,
            linked_interns,
            ..
        } => match (linked_interns, object) {
            (Some(arc), _) => crate::item::LinkJir::SummaryOnly {
                summary,
                linked_interns: Some(Arc::clone(arc)),
            },
            (None, Some(obj)) => crate::item::LinkJir::Encoded {
                summary,
                object: Arc::clone(obj),
                linked_interns: None,
            },
            (None, None) => crate::item::LinkJir::Synthesized,
        },
    };
    LinkItem {
        name: source.name.clone(),
        kind: source.kind,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: String::new(),
        crate_name: String::new(),
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        synthesized: None,
        jir,
    }
}

/// Charges every allocation in a transitively loop-called item at depth one or deeper.
///
/// The declaration-local term already carries exact higher lexical depths, so propagation is a
/// lower bound rather than a replacement. Keeping this calculation beside the final direct-call
/// closure makes `loop_allocations` and the balanced profile's score describe the same emitted
/// program.
pub(super) fn propagated_alloc_term(
    allocations: u64,
    lexical_term: u64,
    transitively_hot: bool,
    weight_alloc: u64,
) -> u64 {
    if transitively_hot {
        lexical_term.max(allocations.saturating_mul(weight_alloc).saturating_mul(4))
    } else {
        lexical_term
    }
}

/// Phase A: the JIR-R of every offered **function**, or the decline that stopped it.
/// When `std::panicking::set_hook` is unreachable in the whole-program link graph, no custom
/// panic hook can ever be installed at runtime. Folding `std::panicking::has_custom_hook() -> bool`
/// (and its direct call sites) to `false` lets Phase O eliminate the dead `invoke_custom_hook` /
/// `PANIC_HOOK_CUSTOM` / `PanicHookInfo` / `<&str as Any>` branches before `str_provenance` and
/// `heap` analyses run.
fn is_std_panicking_item(item: &LinkItem, tail: &str) -> bool {
    item.crate_name == "std"
        && (item.debug_path == tail
            || item
                .debug_path
                .strip_prefix("std::")
                .is_some_and(|rest| rest == tail))
}

fn fold_unused_custom_panic_hook(
    table: &mut BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) {
    let hook_install_reachable = live.iter().any(|name| {
        table.get(name).is_some_and(|item| {
            item.crate_name == "std"
                && (item.debug_path.ends_with("::set_hook")
                    || item.debug_path.ends_with("::update_hook"))
        })
    });
    if hook_install_reachable {
        return;
    }
    let has_custom_names: BTreeSet<JsName> = live
        .iter()
        .filter(|name| {
            table
                .get(*name)
                .is_some_and(|item| is_std_panicking_item(item, "panicking::has_custom_hook"))
        })
        .cloned()
        .collect();
    let folded_names = fold_unused_custom_panic_hook_in_funcs_for(table, &has_custom_names, funcs);
    for name in folded_names {
        if let Some(item) = table.get_mut(&name) {
            item.refs.clear();
        }
    }
}

fn fold_unused_custom_panic_hook_in_funcs(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> BTreeSet<JsName> {
    let has_custom_names: BTreeSet<JsName> = funcs
        .keys()
        .filter(|name| {
            table
                .get(*name)
                .is_some_and(|item| is_std_panicking_item(item, "panicking::has_custom_hook"))
        })
        .cloned()
        .collect();
    fold_unused_custom_panic_hook_in_funcs_for(table, &has_custom_names, funcs)
}

pub(crate) fn fold_unused_custom_panic_hook_in_funcs_for(
    table: &BTreeMap<JsName, LinkItem>,
    has_custom_names: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> BTreeSet<JsName> {
    if has_custom_names.is_empty() {
        return BTreeSet::new();
    }
    let mut folded_names: BTreeSet<JsName> = BTreeSet::new();
    for name in has_custom_names {
        let Some(Ok(func)) = funcs.get_mut(name) else {
            continue;
        };
        if !func.params().is_empty() {
            continue;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns().cloned() else {
            continue;
        };
        let is_bool_ret = matches!(
            interns.types.get(func.sig.result).map(|d| &d.kind),
            Some(mires_object::jir::types::TypeKind::Bool)
        );
        if !is_bool_ret {
            continue;
        }
        let origin = func
            .blocks
            .get(mires_jir_ssa::repr::RBlockId(0))
            .and_then(|b| b.plain_ops.first().map(|op| op.origin))
            .unwrap_or(mires_object::jir::OriginId(0));
        let mut values = mires_object::index_vec::IndexVec::new();
        let ret_val = values.push(mires_jir_ssa::repr::ValueDef {
            ty: func.sig.result,
            carrier: mires_jir_ssa::repr::Carrier::Baseline,
            origin,
        });
        let mut blocks = mires_object::index_vec::IndexVec::new();
        blocks.push(mires_jir_ssa::repr::RBlock {
            params: Vec::new(),
            plain_ops: vec![mires_jir_ssa::repr::Op {
                result: Some(ret_val),
                origin,
                kind: mires_jir_ssa::repr::OpKind::Const(
                    mires_object::jir::semantic::ConstTree::Scalar { bits: 0, bytes: 1 },
                ),
            }],
            term: mires_jir_ssa::repr::RTerm::Return(Some(ret_val)),
        });
        let mut candidate = func.as_func().clone();
        candidate.sig.abi.inline = mires_object::jir::semantic::InlineHint::Always;
        candidate.values = values;
        candidate.cells = mires_object::index_vec::IndexVec::new();
        candidate.blocks = blocks;
        if let Ok(verified) = candidate.into_verified_with_interns::<PreAbi>(&interns) {
            *func = verified;
            folded_names.insert(name.clone());
        }
    }
    if folded_names.is_empty() {
        return folded_names;
    }
    if crate::env::knob_enabled(crate::env::EnvKnob::StrProvDebug) {
        eprintln!(
            "[panic-hook] folded {} unused `has_custom_hook` symbol(s) to false",
            folded_names.len()
        );
    }
    // Directly substitute calls to folded `has_custom_hook()` with `false` even inside `#[cold]`
    // panic functions so Phase O CFG simplification immediately removes dead hook branches.
    let calls_folded_hook = |func: &Func, interns: &crate::jir::Interns| {
        func.blocks.iter().any(|block| {
            block.all_ops().any(|op| {
                matches!(
                    &op.kind,
                    mires_jir_ssa::repr::OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } if args.is_empty()
                        && interns
                            .str(*link_name)
                            .is_some_and(|s| folded_names.contains(s))
                )
            })
        })
    };
    for (fname, res) in funcs.iter_mut() {
        let Ok(func) = res else {
            continue;
        };
        let Some(interns) = table.get(fname).and_then(|it| it.jir.interns()) else {
            continue;
        };
        if !calls_folded_hook(func, interns) {
            continue;
        }
        let mut candidate = func.as_func().clone();
        for block in &mut candidate.blocks {
            for op in &mut block.plain_ops {
                if let mires_jir_ssa::repr::OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    ..
                } = &op.kind
                {
                    if args.is_empty()
                        && interns
                            .str(*link_name)
                            .is_some_and(|s| folded_names.contains(s))
                    {
                        op.kind = mires_jir_ssa::repr::OpKind::Const(
                            mires_object::jir::semantic::ConstTree::Scalar { bits: 0, bytes: 1 },
                        );
                    }
                }
            }
            let replace_invoke = match &block.term {
                mires_jir_ssa::repr::RTerm::Invoke { op, normal, .. } => match &op.kind {
                    mires_jir_ssa::repr::OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } if args.is_empty()
                        && interns
                            .str(*link_name)
                            .is_some_and(|s| folded_names.contains(s)) =>
                    {
                        Some((op.result, op.origin, normal.clone()))
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some((result, origin, normal)) = replace_invoke {
                block.plain_ops.push(mires_jir_ssa::repr::Op {
                    result,
                    origin,
                    kind: mires_jir_ssa::repr::OpKind::Const(
                        mires_object::jir::semantic::ConstTree::Scalar { bits: 0, bytes: 1 },
                    ),
                });
                block.term = mires_jir_ssa::repr::RTerm::Goto(normal);
            }
        }
        let policy = crate::opt::observed_carriers(&candidate);
        if let Ok(verified) =
            candidate.into_verified_carriers_with_interns::<PreAbi>(interns, policy)
        {
            *func = verified;
        }
    }
    folded_names
}

struct PostDceOutcome {
    updated_items: Option<ItemIndex>,
    updated_repr_bodies: Option<BTreeMap<JsName, crate::plan::native_types::NativeBody>>,
    stripped_loc_items: BTreeSet<mires_object::jir::semantic::ItemId>,
    stripped_panic_info_location: bool,
}

fn item_index_crate_is_core(items: &ItemIndex, crate_id: u64) -> bool {
    if items.is_empty() {
        return true;
    }
    let lo = mires_object::jir::semantic::ItemId {
        definition: mires_object::jir::semantic::DefinitionId {
            crate_id,
            local_hash: 0,
        },
        instantiation: 0,
    };
    let hi = mires_object::jir::semantic::ItemId {
        definition: mires_object::jir::semantic::DefinitionId {
            crate_id,
            local_hash: u64::MAX,
        },
        instantiation: u128::MAX,
    };
    items
        .range(lo..=hi)
        .next()
        .is_some_and(|(_, entry)| entry.is_core)
}

fn is_core_panic_info_path(name: &str) -> bool {
    matches!(
        name,
        "core::panic::panic_info::PanicInfo" | "core::panic::PanicInfo"
    ) || name.starts_with("core::panic::panic_info::PanicInfo<")
        || name.starts_with("core::panic::PanicInfo<")
}

fn is_core_two_way_searcher_path(name: &str) -> bool {
    name == "core::str::pattern::TwoWaySearcher"
        || name.starts_with("core::str::pattern::TwoWaySearcher<")
}

fn field_key_name(
    interns: &crate::jir::Interns,
    key: mires_object::jir::types::FieldKey,
) -> Option<&str> {
    match key {
        mires_object::jir::types::FieldKey::Name(id) => interns.str(id),
        _ => None,
    }
}

fn find_panic_info_types(
    interns: &crate::jir::Interns,
    items: &ItemIndex,
) -> BTreeMap<mires_object::jir::TypeId, (u32, mires_object::jir::TypeId)> {
    use mires_object::jir::types::{AdtKind, TypeKind};
    let mut out = BTreeMap::new();
    for desc in interns.types.iter() {
        let TypeKind::Adt {
            def,
            kind:
                AdtKind::Struct {
                    name: struct_name,
                    fields,
                },
            ..
        } = &desc.kind
        else {
            continue;
        };
        if !item_index_crate_is_core(items, def.crate_id) {
            continue;
        }
        if interns.str(*struct_name) != Some("PanicInfo") {
            continue;
        }
        if let Some(full_name) = desc.name.and_then(|id| interns.str(id)) {
            if !is_core_panic_info_path(full_name) {
                continue;
            }
        }
        let mut has_message = false;
        let mut has_can_unwind = false;
        let mut has_force_no_bt = false;
        let mut loc_field: Option<(u32, mires_object::jir::TypeId)> = None;
        for (idx, field) in fields.iter().enumerate() {
            match field_key_name(interns, field.key) {
                Some("message") => has_message = true,
                Some("can_unwind")
                    if matches!(
                        interns
                            .types
                            .get(interns.types.peeled(field.ty))
                            .map(|d| &d.kind),
                        Some(TypeKind::Bool)
                    ) =>
                {
                    has_can_unwind = true;
                }
                Some("force_no_backtrace")
                    if matches!(
                        interns
                            .types
                            .get(interns.types.peeled(field.ty))
                            .map(|d| &d.kind),
                        Some(TypeKind::Bool)
                    ) =>
                {
                    has_force_no_bt = true;
                }
                Some("location") => {
                    if let Ok(field_idx) = u32::try_from(idx) {
                        if matches!(
                            interns
                                .types
                                .get(interns.types.peeled(field.ty))
                                .map(|d| &d.kind),
                            Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                        ) {
                            loc_field = Some((field_idx, field.ty));
                        }
                    }
                }
                _ => {}
            }
        }
        if has_message && has_can_unwind && has_force_no_bt {
            if let Some(loc) = loc_field {
                out.insert(desc.id, loc);
            }
        }
    }
    out
}

fn find_two_way_searcher_types(
    interns: &crate::jir::Interns,
    items: &ItemIndex,
) -> BTreeMap<mires_object::jir::TypeId, BTreeSet<u32>> {
    use mires_object::jir::types::{AdtKind, TypeKind};
    let mut out = BTreeMap::new();
    for desc in interns.types.iter() {
        let TypeKind::Adt {
            def,
            kind:
                AdtKind::Struct {
                    name: struct_name,
                    fields,
                },
            ..
        } = &desc.kind
        else {
            continue;
        };
        if !item_index_crate_is_core(items, def.crate_id) {
            continue;
        }
        if interns.str(*struct_name) != Some("TwoWaySearcher") {
            continue;
        }
        if let Some(full_name) = desc.name.and_then(|id| interns.str(id)) {
            if !is_core_two_way_searcher_path(full_name) {
                continue;
            }
        }
        let mut algo_fields = BTreeSet::new();
        let mut seen_required = 0u32;
        let mut all_int = true;
        for (idx, field) in fields.iter().enumerate() {
            let Some(fname) = field_key_name(interns, field.key) else {
                all_int = false;
                break;
            };
            if interns.types.int_info(field.ty).is_none() {
                all_int = false;
                break;
            }
            match fname {
                "crit_pos" | "crit_pos_back" | "period" | "byteset" => {
                    if let Ok(field_idx) = u32::try_from(idx) {
                        algo_fields.insert(field_idx);
                    }
                }
                "position" | "end" | "memory" | "memory_back" => {
                    seen_required += 1;
                }
                _ => {
                    all_int = false;
                    break;
                }
            }
        }
        if all_int && algo_fields.len() == 4 && seen_required == 4 && fields.len() == 8 {
            out.insert(desc.id, algo_fields);
        }
    }
    out
}

fn is_ptr_to_any(
    types: &crate::jir::TypeTable,
    ty: mires_object::jir::TypeId,
    targets: &BTreeSet<mires_object::jir::TypeId>,
) -> bool {
    let peeled = types.peeled(ty);
    match types.get(peeled).map(|d| &d.kind) {
        Some(
            mires_object::jir::types::TypeKind::Reference { pointee, .. }
            | mires_object::jir::types::TypeKind::RawPointer { pointee, .. },
        ) => targets.contains(&types.peeled(*pointee)),
        _ => false,
    }
}

fn type_matches_or_ptr(
    types: &crate::jir::TypeTable,
    ty: mires_object::jir::TypeId,
    targets: &BTreeSet<mires_object::jir::TypeId>,
) -> bool {
    targets.contains(&types.peeled(ty)) || is_ptr_to_any(types, ty, targets)
}

fn proj_path_reads_target_field(
    types: &crate::jir::TypeTable,
    mut cur_ty: mires_object::jir::TypeId,
    path: &[mires_jir_ssa::repr::Proj],
    target_fields: &BTreeMap<mires_object::jir::TypeId, BTreeSet<u32>>,
) -> bool {
    use mires_jir_ssa::repr::Proj;
    for step in path {
        match *step {
            Proj::Deref => {
                let Some(pt) = types.pointee(cur_ty) else {
                    return true;
                };
                cur_ty = pt;
            }
            Proj::Field { field, ty } => {
                let peeled = types.peeled(cur_ty);
                if target_fields
                    .get(&peeled)
                    .is_some_and(|fs| fs.contains(&field))
                {
                    return true;
                }
                cur_ty = ty;
            }
            Proj::Downcast { .. } => {}
            Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                let elem = match types.get(types.peeled(cur_ty)).map(|d| &d.kind) {
                    Some(
                        mires_object::jir::types::TypeKind::Array { element, .. }
                        | mires_object::jir::types::TypeKind::Slice(element),
                    ) => *element,
                    _ => return true,
                };
                cur_ty = elem;
            }
        }
    }
    false
}

fn is_all_live_fns_complete(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    repr: &ReprOutcome,
) -> bool {
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Fn {
            continue;
        }
        if repr.bodies.contains_key(name) || item.crate_name == "generated" {
            continue;
        }
        if !funcs.get(name).is_some_and(Result::is_ok) || item.jir.interns().is_none() {
            return false;
        }
    }
    true
}

fn zero_panic_info_location_in_func(
    vf: &VerifiedFunc<AbiRewritten>,
    interns: &crate::jir::Interns,
    items: &ItemIndex,
) -> Option<VerifiedFunc<AbiRewritten>> {
    use mires_jir_ssa::repr::{Carrier, Op, OpKind, PassResult, ValueDef};
    use mires_object::jir::semantic::ConstTree;

    let pi_tys = find_panic_info_types(interns, items);
    if pi_tys.is_empty() {
        return None;
    }
    let types = &interns.types;
    let res = vf.clone().try_pass_with_interns(
        interns,
        crate::opt::observed_carriers,
        |candidate| {
            let mut modified = false;
            for block in &mut candidate.blocks {
                let mut idx = 0usize;
                while idx < block.plain_ops.len() {
                    let rewrite = match &block.plain_ops[idx].kind {
                        OpKind::Aggregate {
                            variant: 0,
                            fields,
                            active_field: None,
                            ..
                        } => block.plain_ops[idx].result.and_then(|res| {
                            let peeled = types.peeled(candidate.values[res].ty);
                            let &(loc_idx, loc_ty) = pi_tys.get(&peeled)?;
                            let cur_v = *fields.get(loc_idx as usize)?;
                            let already_zero = block.plain_ops[..idx].iter().any(|prev| {
                                prev.result == Some(cur_v)
                                    && matches!(prev.kind, OpKind::Const(ConstTree::Address(0)))
                            });
                            if already_zero {
                                None
                            } else {
                                Some((loc_ty, Some(loc_idx as usize), block.plain_ops[idx].origin))
                            }
                        }),
                        OpKind::SetField {
                            base,
                            variant: None,
                            field,
                            ..
                        } => {
                            let peeled = types.peeled(candidate.values[*base].ty);
                            pi_tys.get(&peeled).and_then(|&(loc_idx, loc_ty)| {
                                (*field == loc_idx).then_some((
                                    loc_ty,
                                    None,
                                    block.plain_ops[idx].origin,
                                ))
                            })
                        }
                        _ => None,
                    };
                    if let Some((loc_ty, agg_field_idx, origin)) = rewrite {
                        let zero_v = candidate.values.push(ValueDef {
                            ty: loc_ty,
                            carrier: Carrier::Baseline,
                            origin,
                        });
                        block.plain_ops.insert(
                            idx,
                            Op {
                                result: Some(zero_v),
                                origin,
                                kind: OpKind::Const(ConstTree::Address(0)),
                            },
                        );
                        idx += 1;
                        match (&mut block.plain_ops[idx].kind, agg_field_idx) {
                            (OpKind::Aggregate { fields, .. }, Some(fidx)) => {
                                fields[fidx] = zero_v;
                                modified = true;
                            }
                            (OpKind::SetField { v, .. }, None) => {
                                *v = zero_v;
                                modified = true;
                            }
                            _ => {}
                        }
                    }
                    idx += 1;
                }
            }
            if !modified {
                return PassResult::Unchanged(false);
            }
            let mut witnesses = Vec::new();
            let _ = crate::opt::dce::run_with_interns(
                candidate,
                &interns.types,
                interns,
                &crate::opt::dce::Options::default(),
                &mut witnesses,
            );
            PassResult::Changed(true)
        },
        |_| (),
    );
    match res {
        Ok((updated, true)) => Some(updated),
        _ => None,
    }
}

fn non_fn_item_uses_types(
    item: &LinkItem,
    interns: &crate::jir::Interns,
    targets: &BTreeSet<mires_object::jir::TypeId>,
) -> bool {
    use mires_object::jir::semantic::Body;
    use mires_object::jir::types::TypeWalk;

    if targets.is_empty() {
        return false;
    }
    let types = &interns.types;
    let ty_hits = |root_ty: mires_object::jir::TypeId| {
        let mut hit = false;
        types.visit_types(root_ty, TypeWalk::ThroughPointers, &mut |t| {
            if targets.contains(&types.peeled(t)) {
                hit = true;
            }
        });
        hit
    };
    match item.jir.body() {
        Some(Body::Static(s)) => ty_hits(s.ty),
        Some(Body::Vtable(v)) => ty_hits(v.concrete),
        Some(Body::Function(_)) => false,
        None => item.kind != ItemKind::Import,
    }
}

fn find_unique_rust_begin_unwind(
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
) -> Option<JsName> {
    let mut found: Option<&JsName> = None;
    for (k, v) in funcs {
        if v.is_ok()
            && (k.as_str() == "rust_begin_unwind" || k.as_str().ends_with("17rust_begin_unwind"))
        {
            if found.is_some() {
                return None;
            }
            found = Some(k);
        }
    }
    found.cloned()
}

fn strip_dead_panic_info_location(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    opts: &Opts,
) -> bool {
    use mires_jir_ssa::repr::{OpKind, RTerm, Root};
    use mires_object::jir::semantic::{CastKind, DropGlue};

    let unique_rust_begin_unwind = find_unique_rust_begin_unwind(funcs);

    // Fail closed if any live non-function item (`Static`/`Vtable`) actually references `PanicInfo`.
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind == ItemKind::Fn {
            continue;
        }
        if let Some(interns) = item.jir.interns() {
            let pi_tys = find_panic_info_types(interns, items);
            if !pi_tys.is_empty() {
                let pi_set: BTreeSet<mires_object::jir::TypeId> =
                    pi_tys.keys().map(|&t| interns.types.peeled(t)).collect();
                if non_fn_item_uses_types(item, interns, &pi_set) {
                    return false;
                }
            }
        }
    }

    let mut candidate_funcs: Vec<JsName> = Vec::new();

    for (name, res) in funcs.iter() {
        if !live.contains(name) {
            continue;
        }
        let Ok(func) = res else {
            continue;
        };
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let pi_tys = find_panic_info_types(interns, items);
        if pi_tys.is_empty() {
            continue;
        }
        let types = &interns.types;
        let pi_set: BTreeSet<mires_object::jir::TypeId> =
            pi_tys.keys().map(|&t| types.peeled(t)).collect();
        let pi_fields: BTreeMap<mires_object::jir::TypeId, BTreeSet<u32>> = pi_tys
            .iter()
            .map(|(&t, &(f, _))| (types.peeled(t), BTreeSet::from([f])))
            .collect();

        // Root/exported functions taking or returning `PanicInfo` abort conservatively, except
        // Rust's internal `#[lang = "panic_impl"]` (`rust_begin_unwind`), which is `Linkage::Rooted`
        // for linker symbol resolution but not a JS export.
        let is_internal_panic_impl = (name.as_str() == "rust_begin_unwind"
            || name.as_str().ends_with("17rust_begin_unwind"))
            && !item.linkage.is_exported()
            && !opts.roots.iter().any(|r| r == name.as_str());
        let is_external_root = !is_internal_panic_impl
            && (item.linkage.is_root() || opts.roots.iter().any(|r| r == name.as_str()));
        if is_external_root
            && (func
                .sig
                .arguments
                .iter()
                .any(|&t| type_matches_or_ptr(types, t, &pi_set))
                || type_matches_or_ptr(types, func.sig.result, &pi_set))
        {
            return false;
        }

        let mut writes_loc = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } => {
                        let peeled = types.peeled(func.values[*base].ty);
                        if pi_tys.get(&peeled).is_some_and(|&(f, _)| f == *field) {
                            return false;
                        }
                    }
                    OpKind::BorrowView {
                        root,
                        path,
                        mutable,
                    } => {
                        let root_ty = match *root {
                            Root::Cell(c) => func.cells[c].ty,
                            Root::Value(v) => func.values[v].ty,
                        };
                        if proj_path_reads_target_field(types, root_ty, path, &pi_fields) {
                            return false;
                        }
                        if *mutable
                            && type_matches_or_ptr(types, root_ty, &pi_set)
                            && path.is_empty()
                        {
                            return false;
                        }
                    }
                    OpKind::RawView { root, .. } => {
                        let root_ty = match *root {
                            Root::Cell(c) => func.cells[c].ty,
                            Root::Value(v) => func.values[v].ty,
                        };
                        if type_matches_or_ptr(types, root_ty, &pi_set) {
                            return false;
                        }
                    }
                    OpKind::Cast {
                        kind, v, from, to, ..
                    } => {
                        if !matches!(kind, CastKind::Subtype)
                            && (type_matches_or_ptr(types, func.values[*v].ty, &pi_set)
                                || type_matches_or_ptr(types, *from, &pi_set)
                                || type_matches_or_ptr(types, *to, &pi_set))
                        {
                            return false;
                        }
                    }
                    OpKind::Call { callee, args, .. } => {
                        if args
                            .iter()
                            .any(|&a| type_matches_or_ptr(types, func.values[a].ty, &pi_set))
                        {
                            let callee_known_internal = match callee {
                                RCallee::Direct { link_name, .. } => interns
                                    .str(*link_name)
                                    .is_some_and(|s| funcs.get(s).is_some_and(Result::is_ok)),
                                RCallee::Foreign { symbol, .. } => {
                                    interns.str(*symbol).is_some_and(|s| {
                                        funcs.get(s).is_some_and(Result::is_ok)
                                            || ((s == "rust_begin_unwind"
                                                || s.ends_with("17rust_begin_unwind"))
                                                && unique_rust_begin_unwind.is_some())
                                    })
                                }
                                _ => false,
                            };
                            if !callee_known_internal {
                                return false;
                            }
                        }
                    }
                    OpKind::Intrinsic { args, .. } | OpKind::Host { args, .. } => {
                        if args
                            .iter()
                            .any(|&a| type_matches_or_ptr(types, func.values[a].ty, &pi_set))
                        {
                            return false;
                        }
                    }
                    OpKind::Aggregate {
                        variant: 0,
                        fields,
                        active_field: None,
                        ..
                    } => {
                        let is_pi_ctor = op
                            .result
                            .is_some_and(|r| pi_set.contains(&types.peeled(func.values[r].ty)));
                        if is_pi_ctor {
                            writes_loc = true;
                        } else if fields
                            .iter()
                            .any(|&f| type_matches_or_ptr(types, func.values[f].ty, &pi_set))
                        {
                            return false;
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        if fields
                            .iter()
                            .any(|&f| type_matches_or_ptr(types, func.values[f].ty, &pi_set))
                        {
                            return false;
                        }
                    }
                    OpKind::Repeat { v, .. } | OpKind::StoreThrough { v, .. } => {
                        if type_matches_or_ptr(types, func.values[*v].ty, &pi_set) {
                            return false;
                        }
                    }
                    OpKind::SetField {
                        base,
                        variant: None,
                        field,
                        v,
                    } => {
                        if type_matches_or_ptr(types, func.values[*v].ty, &pi_set) {
                            return false;
                        }
                        let peeled = types.peeled(func.values[*base].ty);
                        if pi_tys.get(&peeled).is_some_and(|&(f, _)| f == *field) {
                            writes_loc = true;
                        }
                    }
                    OpKind::SetField { v, .. } => {
                        if type_matches_or_ptr(types, func.values[*v].ty, &pi_set) {
                            return false;
                        }
                    }
                    OpKind::Drop { root, glue, .. } if !matches!(glue, DropGlue::None) => {
                        let root_ty = match *root {
                            Root::Cell(c) => func.cells[c].ty,
                            Root::Value(v) => func.values[v].ty,
                        };
                        if type_matches_or_ptr(types, root_ty, &pi_set) {
                            return false;
                        }
                    }
                    _ => {}
                }
            }
            if let RTerm::Return(Some(v)) = block.term {
                if type_matches_or_ptr(types, func.values[v].ty, &pi_set) {
                    return false;
                }
            }
        }
        if writes_loc {
            candidate_funcs.push(name.clone());
        }
    }

    if candidate_funcs.is_empty() {
        return false;
    }

    let mut any_modified = false;
    for name in candidate_funcs {
        let Some(interns) = table.get(&name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        if let Some(Ok(vf)) = funcs.get_mut(&name) {
            if let Some(updated) = zero_panic_info_location_in_func(vf, interns, items) {
                *vf = updated;
                any_modified = true;
            }
        }
    }
    any_modified
}

fn func_last_param_is_unused(func: &Func) -> bool {
    let Some(&last_param) = func.params().last() else {
        return false;
    };
    !func.blocks.iter().any(|block| {
        let mut used = false;
        for op in block.all_ops() {
            op.kind.for_each_use(|v| {
                if v == last_param {
                    used = true;
                }
            });
            if used {
                return true;
            }
        }
        block.term.for_each_use(|v| {
            if v == last_param {
                used = true;
            }
        });
        used
    })
}

fn strip_unused_trailing_loc_param(func: &mut Func) -> bool {
    use mires_jir_ssa::repr::ValueId;
    if !func.sig.abi.caller_location || !func_last_param_is_unused(func) {
        return false;
    }
    let Some(removed) = func.params_mut().pop() else {
        return false;
    };
    func.sig.abi.parameters = func.sig.abi.parameters.saturating_sub(1);
    func.sig.abi.caller_location = false;
    let mut values = std::mem::take(&mut func.values).into_vec();
    values.remove(removed.0 as usize);
    func.values = values.into();
    let remap_val = |v: ValueId| {
        if v.0 > removed.0 {
            ValueId(v.0 - 1)
        } else {
            v
        }
    };
    for block in &mut func.blocks {
        for p in &mut block.params {
            *p = remap_val(*p);
        }
        for mut op in block.all_ops_mut() {
            if let Some(res) = op.result_mut() {
                *res = remap_val(*res);
            }
            op.visit_values_mut(|v| *v = remap_val(*v));
        }
        block.term.visit_values_mut(|v| *v = remap_val(*v));
    }
    true
}

fn collect_const_tree_fn_items(
    tree: &mires_object::jir::semantic::ConstTree,
    out: &mut BTreeSet<mires_object::jir::semantic::ItemId>,
) {
    use mires_object::jir::semantic::{ConstTree, GlobalReference};
    let mut stack = vec![tree];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Global {
                target: GlobalReference::Function(f),
                ..
            } => {
                out.insert(f.item);
            }
            ConstTree::Aggregate(xs)
            | ConstTree::Variant { fields: xs, .. }
            | ConstTree::Slice(xs)
            | ConstTree::ConstSlot { elements: xs, .. } => {
                stack.extend(xs.iter());
            }
            ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
                stack.push(inner);
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::Global {
                target: GlobalReference::Static(_) | GlobalReference::Type(_),
                ..
            } => {}
        }
    }
}

fn resolve_assert_lang_item_id(
    msg: &mires_jir_ssa::repr::RAssertMessage,
    summary: &mires_object::jir::ItemSummary,
    name_to_item: &BTreeMap<JsName, mires_object::jir::semantic::ItemId>,
) -> Option<Option<mires_object::jir::semantic::ItemId>> {
    use crate::lower::js::emit::{names_lang_fn, panic_function};
    use mires_jir_ssa::repr::RAssertMessage;

    let lang_fn = match msg {
        RAssertMessage::BoundsCheck { .. } => "panic_bounds_check",
        RAssertMessage::MisalignedPointer { .. } => "panic_misaligned_pointer_dereference",
        RAssertMessage::InvalidEnum(_) => "panic_invalid_enum_construction",
        other => panic_function(other),
    };
    let candidates: Vec<&JsName> = summary
        .deps
        .iter()
        .filter(|dep| names_lang_fn(dep.as_str(), lang_fn))
        .collect();
    match candidates.as_slice() {
        [name] => name_to_item.get(*name).copied().map(Some),
        [] => Some(None),
        _ => None,
    }
}

fn rewrite_stripped_caller_loc_sites(
    func: &mut Func,
    stripped: &BTreeSet<mires_object::jir::semantic::ItemId>,
) -> bool {
    use mires_jir_ssa::repr::ThrowingOpMut;
    use mires_object::jir::origin::CallerLocation;

    let mut changed = false;
    for block in &mut func.blocks {
        for mut op in block.all_ops_mut() {
            if let Some(ThrowingOpMut::Call {
                callee: RCallee::Direct { item, .. },
                track_caller,
                ..
            }) = op.as_throwing_mut()
            {
                if stripped.contains(item) && !matches!(track_caller, CallerLocation::NotTracked) {
                    *track_caller = CallerLocation::NotTracked;
                    changed = true;
                }
            }
        }
    }
    changed
}

fn apply_stripped_caller_loc_items(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    item_to_names: &BTreeMap<mires_object::jir::semantic::ItemId, Vec<JsName>>,
    stripped: &BTreeSet<mires_object::jir::semantic::ItemId>,
) -> (
    Option<ItemIndex>,
    BTreeSet<mires_object::jir::semantic::ItemId>,
) {
    use mires_object::jir::semantic::ItemId;

    let mut updated_items = items.clone();
    let mut actually_stripped: BTreeSet<ItemId> = BTreeSet::new();
    for &id in stripped {
        let mut staged: Vec<(JsName, VerifiedFunc<AbiRewritten>)> = Vec::new();
        let mut ok = true;
        for name in &item_to_names[&id] {
            let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
                ok = false;
                break;
            };
            let Some(Ok(vf)) = funcs.get(name) else {
                ok = false;
                break;
            };
            let pass_res = vf.clone().try_pass_with_interns(
                interns,
                crate::opt::observed_carriers,
                |candidate| {
                    if strip_unused_trailing_loc_param(candidate) {
                        mires_jir_ssa::repr::PassResult::Changed(())
                    } else {
                        mires_jir_ssa::repr::PassResult::Abort(())
                    }
                },
                |_| (),
            );
            let Ok((verified, ())) = pass_res else {
                ok = false;
                break;
            };
            staged.push((name.clone(), verified));
        }
        if ok {
            for (name, verified) in staged {
                funcs.insert(name, Ok(verified));
            }
            if let Some(entry) = updated_items.get_mut(&id) {
                entry.caller_location = false;
                entry.caller_location_def = None;
                if let Some(p) = &mut entry.params {
                    *p = p.saturating_sub(1);
                }
            }
            actually_stripped.insert(id);
        }
    }

    if actually_stripped.is_empty() {
        return (None, actually_stripped);
    }

    for (name, res) in funcs.iter_mut() {
        let Ok(vf) = res else {
            continue;
        };
        let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        if let Ok((verified, true)) = vf.clone().try_pass_with_interns(
            interns,
            crate::opt::observed_carriers,
            |candidate| {
                if rewrite_stripped_caller_loc_sites(candidate, &actually_stripped) {
                    mires_jir_ssa::repr::PassResult::Changed(true)
                } else {
                    mires_jir_ssa::repr::PassResult::Unchanged(false)
                }
            },
            |_| (),
        ) {
            *vf = verified;
        }
    }

    (Some(updated_items), actually_stripped)
}

/// Inspects a synthesized `$h2b` `NativeBody` adapter (`fat_region.rs`) and, if its trailing
/// `"$loc"` parameter is forwarded solely as the last argument to `target_name`, returns the
/// stripped `NativeBody` with `"$loc"` removed from both parameters and call arguments.
fn strip_loc_from_h2b_adapter(
    body: &crate::plan::native_types::NativeBody,
    target_name: &str,
) -> Option<crate::plan::native_types::NativeBody> {
    use mires_jsast::jsast::{ArgOrElem, Expr, Stmt};

    if body.parameters.last().map(String::as_str) != Some("$loc") {
        return None;
    }
    let mut updated = body.clone();
    updated.parameters.pop();
    let mut stripped_count = 0usize;
    let strip_call = |expr: &mut Expr, count: &mut usize| {
        if let Expr::Call(callee, args) = expr {
            if matches!(callee.as_ref(), Expr::Ident(id) if id == target_name)
                && matches!(
                    args.last(),
                    Some(ArgOrElem::Value(Expr::Ident(id))) if id == "$loc"
                )
            {
                args.pop();
                *count += 1;
            }
        }
    };
    for stmt in &mut updated.statements {
        match stmt {
            Stmt::Return(Some(expr)) => {
                strip_call(expr, &mut stripped_count);
                if stripped_count == 0 {
                    if let Expr::Call(_, outer_args) = expr {
                        if let [ArgOrElem::Value(inner)] = outer_args.as_mut_slice() {
                            strip_call(inner, &mut stripped_count);
                        }
                    }
                }
            }
            Stmt::Const(_, init) => {
                strip_call(init, &mut stripped_count);
            }
            _ => {}
        }
    }
    if stripped_count != 1 {
        return None;
    }
    // Fail closed if `"$loc"` still appears anywhere inside the stripped adapter body.
    let rendered: String = updated
        .statements
        .iter()
        .map(mires_jsast::jsast::stmt_to_string)
        .collect();
    if rendered.contains("$loc") {
        return None;
    }
    Some(updated)
}

fn strip_dead_caller_location_params(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    repr: &ReprOutcome,
    fat_region: &InstalledFatRegion,
    opts: &Opts,
) -> (
    Option<ItemIndex>,
    Option<BTreeMap<JsName, crate::plan::native_types::NativeBody>>,
    BTreeSet<mires_object::jir::semantic::ItemId>,
) {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::origin::CallerLocation;
    use mires_object::jir::semantic::{CastKind, ItemId};
    use mires_object::jir::types::TypeKind;

    let mut name_to_item: BTreeMap<JsName, ItemId> = BTreeMap::new();
    for (&id, entry) in items {
        name_to_item.insert(JsName::new(entry.name.clone()), id);
    }
    let mut item_to_names: BTreeMap<ItemId, Vec<JsName>> = BTreeMap::new();
    for (name, res) in funcs.iter() {
        if !live.contains(name) {
            continue;
        }
        if let Ok(vf) = res {
            name_to_item.entry(name.clone()).or_insert(vf.item);
            item_to_names.entry(vf.item).or_default().push(name.clone());
        }
    }

    // Transparent `$h2b` boundary adapters only forward `$loc` directly to their target callee;
    // do not let them pin the target into `needs_loc`, and strip `$loc` from the adapter body if
    // the target is stripped.
    let mut transparent_h2b_adapters: BTreeMap<
        JsName,
        (ItemId, crate::plan::native_types::NativeBody),
    > = BTreeMap::new();
    if let InstalledFatRegion::HostUtf16Partition(active) = fat_region {
        for (&callee_id, adapter_name) in &active.host_call_retargets {
            if let (Some(entry), Some(body)) =
                (items.get(&callee_id), repr.bodies.get(adapter_name))
            {
                if let Some(stripped_body) = strip_loc_from_h2b_adapter(body, &entry.name) {
                    transparent_h2b_adapters
                        .insert(adapter_name.clone(), (callee_id, stripped_body));
                }
            }
        }
    }

    let mut needs_loc: BTreeSet<ItemId> = BTreeSet::new();
    let mut forward_edges: Vec<(ItemId, ItemId)> = Vec::new();

    for (&id, entry) in items {
        if !entry.caller_location {
            continue;
        }
        let js_name = JsName::new(entry.name.clone());
        let names = item_to_names.get(&id);
        let all_live_ok = names.is_some_and(|ns| {
            !ns.is_empty()
                && ns.iter().all(|name| {
                    funcs.get(name).is_some_and(|res| {
                        res.as_ref().is_ok_and(|vf| {
                            vf.sig.abi.caller_location && func_last_param_is_unused(vf)
                        })
                    })
                })
        });
        if !all_live_ok
            || table.get(&js_name).is_some_and(|it| it.linkage.is_root())
            || opts.roots.iter().any(|r| r == entry.name.as_str())
        {
            needs_loc.insert(id);
        }
    }

    // Any live non-`funcs` item (`Static`, `Vtable`, non-adapter `repr.bodies`, `generated`,
    // declined) keeps `$loc` on every callee it actually references. For `repr.bodies` items,
    // scan the synthesized `NativeBody`'s live identifiers rather than stale pre-replacement
    // `item.refs` (e.g. `$h2b` adapters cloned from callers that do not themselves call every
    // callee in the original function).
    for name in live {
        if funcs.get(name).is_some_and(Result::is_ok) || transparent_h2b_adapters.contains_key(name)
        {
            continue;
        }
        if let Some(body) = repr.bodies.get(name) {
            for ident in crate::analysis::reach::native_body_idents(body) {
                if let Some(&dep_id) = name_to_item.get(ident.as_str()) {
                    needs_loc.insert(dep_id);
                }
            }
            continue;
        }
        if let Some(item) = table.get(name) {
            for dep in &item.refs {
                if let Some(&dep_id) = name_to_item.get(dep) {
                    needs_loc.insert(dep_id);
                }
            }
        }
    }

    for (name, res) in funcs.iter() {
        if !live.contains(name) {
            continue;
        }
        let Ok(vf) = res else {
            continue;
        };
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let caller_id = vf.item;
        let caller_tracks = vf.sig.abi.caller_location;
        if caller_tracks && !func_last_param_is_unused(vf.as_func()) {
            needs_loc.insert(caller_id);
        }

        for block in &vf.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Const(tree) => {
                        collect_const_tree_fn_items(tree, &mut needs_loc);
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion | CastKind::Transmute,
                        from,
                        ..
                    } => {
                        if let Some(TypeKind::FnDef {
                            instance: Some(target),
                            ..
                        }) = interns
                            .types
                            .get(interns.types.peeled(*from))
                            .map(|d| &d.kind)
                        {
                            needs_loc.insert(target.item);
                        }
                    }
                    OpKind::Intrinsic {
                        name: iname,
                        fallback,
                        track_caller,
                        ..
                    } => {
                        if let Some(fb) = fallback {
                            needs_loc.insert(fb.item);
                        }
                        if caller_tracks
                            && interns.str(*iname) == Some("caller_location")
                            && !matches!(track_caller, CallerLocation::Site(_))
                        {
                            needs_loc.insert(caller_id);
                        }
                    }
                    OpKind::Call {
                        callee,
                        track_caller,
                        ..
                    } if caller_tracks => {
                        let forwards =
                            matches!(track_caller, CallerLocation::Forward | CallerLocation::None);
                        if forwards {
                            match callee {
                                RCallee::Direct {
                                    item: callee_id, ..
                                } => match items.get(callee_id) {
                                    Some(entry) if entry.caller_location => {
                                        forward_edges.push((caller_id, *callee_id));
                                    }
                                    Some(_) => {}
                                    None => {
                                        needs_loc.insert(caller_id);
                                    }
                                },
                                _ if matches!(track_caller, CallerLocation::Forward) => {
                                    needs_loc.insert(caller_id);
                                }
                                _ => {}
                            }
                        }
                    }
                    OpKind::Assert {
                        msg, track_caller, ..
                    } if caller_tracks && !matches!(track_caller, CallerLocation::Site(_)) => {
                        match item
                            .jir
                            .summary()
                            .and_then(|s| resolve_assert_lang_item_id(msg, s, &name_to_item))
                        {
                            Some(Some(callee_id)) => {
                                if items.get(&callee_id).is_some_and(|e| e.caller_location) {
                                    forward_edges.push((caller_id, callee_id));
                                }
                            }
                            Some(None) => {}
                            None => {
                                needs_loc.insert(caller_id);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    loop {
        let mut changed = false;
        for &(caller_id, callee_id) in &forward_edges {
            if needs_loc.contains(&callee_id) && needs_loc.insert(caller_id) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut stripped: BTreeSet<ItemId> = BTreeSet::new();
    for (&id, names) in &item_to_names {
        if needs_loc.contains(&id) || !items.get(&id).is_some_and(|e| e.caller_location) {
            continue;
        }
        let all_ok = !names.is_empty()
            && names.iter().all(|name| {
                funcs.get(name).is_some_and(|res| {
                    res.as_ref()
                        .is_ok_and(|vf| vf.sig.abi.caller_location && func_last_param_is_unused(vf))
                })
            });
        if all_ok {
            stripped.insert(id);
        }
    }

    if stripped.is_empty() {
        return (None, None, stripped);
    }
    let (updated_items, actually_stripped) =
        apply_stripped_caller_loc_items(table, funcs, items, &item_to_names, &stripped);
    let mut updated_repr_bodies: BTreeMap<JsName, crate::plan::native_types::NativeBody> =
        BTreeMap::new();
    for (adapter_name, (callee_id, stripped_body)) in transparent_h2b_adapters {
        if actually_stripped.contains(&callee_id) {
            updated_repr_bodies.insert(adapter_name, stripped_body);
        }
    }
    let repr_overrides = (!updated_repr_bodies.is_empty()).then_some(updated_repr_bodies);
    (updated_items, repr_overrides, actually_stripped)
}

fn rewrite_two_way_searcher_new_body(
    vf: &mut VerifiedFunc<AbiRewritten>,
    interns: &crate::jir::Interns,
) {
    use mires_jir_ssa::repr::{Carrier, Op, OpKind, RBlock, RBlockId, RTerm, ValueDef};
    use mires_object::jir::semantic::ConstTree;
    use mires_object::jir::types::{AdtKind, TypeKind};

    let orig = vf.as_func();
    let types = &interns.types;
    let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = types.get(types.peeled(orig.sig.result)).map(|d| &d.kind)
    else {
        return;
    };
    let Some(&orig_end_param) = orig.params().last() else {
        return;
    };
    let end_param_def = orig.values[orig_end_param];
    if end_param_def.carrier != Carrier::Baseline
        || orig.params().len() < 2
        || orig.sig.abi.parameters as usize != orig.params().len()
    {
        return;
    }
    let origin = orig
        .blocks
        .get(RBlockId(0))
        .and_then(|b| b.plain_ops.first().map(|op| op.origin))
        .unwrap_or(mires_object::jir::OriginId(0));

    let mut values = mires_object::index_vec::IndexVec::new();
    let mut new_params = Vec::with_capacity(orig.params().len());
    let mut new_end_param = None;
    for &p in orig.params() {
        let pdef = orig.values[p];
        let np = values.push(pdef);
        if p == orig_end_param {
            new_end_param = Some(np);
        }
        new_params.push(np);
    }
    let Some(end_param) = new_end_param else {
        return;
    };

    let mut plain_ops = Vec::with_capacity(fields.len() + 1);
    let mut field_vals = Vec::with_capacity(fields.len());
    for field in fields {
        let Some(fname) = field_key_name(interns, field.key) else {
            return;
        };
        match fname {
            "end" => {
                if types.peeled(field.ty) != types.peeled(end_param_def.ty) {
                    return;
                }
                let fv = values.push(ValueDef {
                    ty: field.ty,
                    carrier: Carrier::Baseline,
                    origin,
                });
                plain_ops.push(Op {
                    result: Some(fv),
                    origin,
                    kind: OpKind::Copy(end_param),
                });
                field_vals.push(fv);
            }
            "position" | "crit_pos" | "crit_pos_back" | "period" | "byteset" => {
                let Some((_, bits)) = types.int_info(field.ty) else {
                    return;
                };
                let Ok(bytes) = u8::try_from(bits / 8) else {
                    return;
                };
                let fv = values.push(ValueDef {
                    ty: field.ty,
                    carrier: Carrier::Baseline,
                    origin,
                });
                plain_ops.push(Op {
                    result: Some(fv),
                    origin,
                    kind: OpKind::Const(ConstTree::Scalar { bits: 0, bytes }),
                });
                field_vals.push(fv);
            }
            "memory" | "memory_back" => {
                let Some((_, bits)) = types.int_info(field.ty) else {
                    return;
                };
                let Ok(bytes) = u8::try_from(bits / 8) else {
                    return;
                };
                let max_bits = if bits >= 128 {
                    u128::MAX
                } else {
                    (1u128 << bits) - 1
                };
                let fv = values.push(ValueDef {
                    ty: field.ty,
                    carrier: Carrier::Baseline,
                    origin,
                });
                plain_ops.push(Op {
                    result: Some(fv),
                    origin,
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: max_bits,
                        bytes,
                    }),
                });
                field_vals.push(fv);
            }
            _ => return,
        }
    }
    let agg = values.push(ValueDef {
        ty: orig.sig.result,
        carrier: Carrier::Baseline,
        origin,
    });
    plain_ops.push(Op {
        result: Some(agg),
        origin,
        kind: OpKind::Aggregate {
            ty: orig.sig.result,
            variant: 0,
            fields: field_vals,
            active_field: None,
        },
    });
    let mut blocks = mires_object::index_vec::IndexVec::new();
    blocks.push(RBlock {
        params: new_params,
        plain_ops,
        term: RTerm::Return(Some(agg)),
    });
    if let Ok((verified, ())) = vf.clone().try_pass_with_interns(
        interns,
        crate::opt::observed_carriers,
        |candidate| {
            candidate.values = values;
            candidate.cells = mires_object::index_vec::IndexVec::new();
            candidate.blocks = blocks;
            mires_jir_ssa::repr::PassResult::Changed(())
        },
        |_| (),
    ) {
        *vf = verified;
    }
}

fn collect_non_intercepted_fn_refs(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    repr: &ReprOutcome,
) -> BTreeSet<mires_object::jir::semantic::ItemId> {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::semantic::{CastKind, ItemId};
    use mires_object::jir::types::TypeKind;

    let mut refs: BTreeSet<ItemId> = BTreeSet::new();
    let mut name_to_item: BTreeMap<JsName, ItemId> = BTreeMap::new();
    for (&id, entry) in items {
        name_to_item.insert(JsName::new(entry.name.clone()), id);
    }
    for name in live {
        if funcs.get(name).is_some_and(Result::is_ok) {
            continue;
        }
        if let Some(body) = repr.bodies.get(name) {
            for ident in crate::analysis::reach::native_body_idents(body) {
                if let Some(&dep_id) = name_to_item.get(ident.as_str()) {
                    refs.insert(dep_id);
                }
            }
            continue;
        }
        if let Some(item) = table.get(name) {
            for dep in &item.refs {
                if let Some(&dep_id) = name_to_item.get(dep) {
                    refs.insert(dep_id);
                }
            }
        }
    }
    for (name, res) in funcs {
        if !live.contains(name) {
            continue;
        }
        let Ok(vf) = res else {
            continue;
        };
        let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        for block in &vf.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Const(tree) => collect_const_tree_fn_items(tree, &mut refs),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion | CastKind::Transmute,
                        from,
                        ..
                    } => {
                        if let Some(TypeKind::FnDef {
                            instance: Some(target),
                            ..
                        }) = interns
                            .types
                            .get(interns.types.peeled(*from))
                            .map(|d| &d.kind)
                        {
                            refs.insert(target.item);
                        }
                    }
                    OpKind::Intrinsic {
                        fallback: Some(fb), ..
                    } => {
                        refs.insert(fb.item);
                    }
                    _ => {}
                }
            }
        }
    }
    refs
}

fn simplify_unread_two_way_searcher_new(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    repr: &ReprOutcome,
    bstr_unconditional: bool,
    opts: &Opts,
) {
    use mires_jir_ssa::repr::{OpKind, PassResult, Root};
    use mires_object::jir::semantic::CastKind;

    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind == ItemKind::Fn {
            continue;
        }
        if let Some(interns) = item.jir.interns() {
            let tw_tys = find_two_way_searcher_types(interns, items);
            if !tw_tys.is_empty() {
                let tw_set: BTreeSet<mires_object::jir::TypeId> =
                    tw_tys.keys().map(|&t| interns.types.peeled(t)).collect();
                if non_fn_item_uses_types(item, interns, &tw_set) {
                    return;
                }
            }
        }
    }

    // Fast-str bodies (`StandardOperation::BstrFindStr` etc.) are intercepted directly at every
    // call site when `bstr_unconditional` (`!fat_str && !fat_region.is_fat_partition()`), so
    // their Rust fallback bodies are unreachable unless address-taken, rooted, or referenced by a
    // non-`funcs` item.
    let non_intercepted_refs = if bstr_unconditional {
        collect_non_intercepted_fn_refs(table, live, funcs, items, repr)
    } else {
        BTreeSet::new()
    };

    // Ensure every live function mentioning `TwoWaySearcher` has already had dominating
    // discriminant DCE run (in `release-size`, `StrSearcher::next_match` is not inlined and
    // otherwise wouldn't run `opt::dce` until `lower_one_item`).
    let tw_dce_names: Vec<JsName> = funcs
        .iter()
        .filter_map(|(name, res)| {
            if !live.contains(name) || !res.is_ok() {
                return None;
            }
            let interns = table.get(name)?.jir.interns()?;
            (!find_two_way_searcher_types(interns, items).is_empty()).then(|| name.clone())
        })
        .collect();
    for name in tw_dce_names {
        let Some(interns) = table.get(&name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let Some(Ok(vf)) = funcs.get_mut(&name) else {
            continue;
        };
        if let Ok((verified, true)) = vf.clone().try_pass_with_interns(
            interns,
            crate::opt::observed_carriers,
            |candidate| {
                let mut witnesses = Vec::new();
                let res = crate::opt::dce::run_with_interns(
                    candidate,
                    &interns.types,
                    interns,
                    &crate::opt::dce::Options::default(),
                    &mut witnesses,
                );
                if res {
                    PassResult::Changed(true)
                } else {
                    PassResult::Unchanged(false)
                }
            },
            |_| (),
        ) {
            *vf = verified;
        }
    }

    let mut ctor_candidates: Vec<JsName> = Vec::new();
    for (name, res) in funcs.iter() {
        if !live.contains(name) {
            continue;
        }
        let Ok(func) = res else {
            continue;
        };
        let Some(item) = table.get(name) else {
            continue;
        };
        if bstr_unconditional
            && !item.linkage.is_root()
            && !opts.roots.iter().any(|r| r == name.as_str())
            && !non_intercepted_refs.contains(&func.item)
            && items
                .get(&func.item)
                .and_then(|e| e.standard)
                .is_some_and(mires_object::jir::semantic::StandardOperation::is_fast_str_op)
        {
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let tw_tys = find_two_way_searcher_types(interns, items);
        if tw_tys.is_empty() {
            continue;
        }
        let types = &interns.types;
        let tw_set: BTreeSet<mires_object::jir::TypeId> =
            tw_tys.keys().map(|&t| types.peeled(t)).collect();
        let tw_fields: BTreeMap<mires_object::jir::TypeId, BTreeSet<u32>> = tw_tys
            .iter()
            .map(|(&t, fs)| (types.peeled(t), fs.clone()))
            .collect();

        if (item.linkage.is_root() || opts.roots.iter().any(|r| r == name.as_str()))
            && (func
                .sig
                .arguments
                .iter()
                .any(|&t| type_matches_or_ptr(types, t, &tw_set))
                || type_matches_or_ptr(types, func.sig.result, &tw_set))
        {
            return;
        }

        let is_ctor_candidate = (item.crate_name == "core"
            || item_index_crate_is_core(items, func.item.definition.crate_id))
            && item.debug_path.ends_with("::new")
            && !func.sig.abi.caller_location
            && func.sig.abi.spread.is_none()
            && func.sig.arguments.len() >= 2
            && tw_set.contains(&types.peeled(func.sig.result));

        if is_ctor_candidate {
            ctor_candidates.push(name.clone());
            continue;
        }

        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } => {
                        let peeled = types.peeled(func.values[*base].ty);
                        if tw_fields.get(&peeled).is_some_and(|fs| fs.contains(field)) {
                            return;
                        }
                    }
                    OpKind::BorrowView { root, path, .. } => {
                        let root_ty = match *root {
                            Root::Cell(c) => func.cells[c].ty,
                            Root::Value(v) => func.values[v].ty,
                        };
                        if proj_path_reads_target_field(types, root_ty, path, &tw_fields) {
                            return;
                        }
                    }
                    OpKind::RawView { root, .. } => {
                        let root_ty = match *root {
                            Root::Cell(c) => func.cells[c].ty,
                            Root::Value(v) => func.values[v].ty,
                        };
                        if type_matches_or_ptr(types, root_ty, &tw_set) {
                            return;
                        }
                    }
                    OpKind::Cast {
                        kind, v, from, to, ..
                    } => {
                        if !matches!(kind, CastKind::Subtype)
                            && (type_matches_or_ptr(types, func.values[*v].ty, &tw_set)
                                || type_matches_or_ptr(types, *from, &tw_set)
                                || type_matches_or_ptr(types, *to, &tw_set))
                        {
                            return;
                        }
                    }
                    OpKind::Call { callee, args, .. } => {
                        if args
                            .iter()
                            .any(|&a| type_matches_or_ptr(types, func.values[a].ty, &tw_set))
                        {
                            let known = matches!(
                                callee,
                                RCallee::Direct { link_name, .. }
                                    if interns
                                        .str(*link_name)
                                        .is_some_and(|s| funcs.get(s).is_some_and(Result::is_ok))
                            );
                            if !known {
                                return;
                            }
                        }
                    }
                    OpKind::Intrinsic { args, .. } | OpKind::Host { args, .. }
                        if args
                            .iter()
                            .any(|&a| type_matches_or_ptr(types, func.values[a].ty, &tw_set)) =>
                    {
                        return;
                    }
                    _ => {}
                }
            }
        }
    }

    for name in ctor_candidates {
        let Some(interns) = table.get(&name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let Some(Ok(vf)) = funcs.get_mut(&name) else {
            continue;
        };
        rewrite_two_way_searcher_new_body(vf, interns);
    }
}

struct FuncDefInfo<'a> {
    defs: Vec<Option<&'a mires_jir_ssa::repr::Op>>,
    mutated: Vec<bool>,
}

impl<'a> FuncDefInfo<'a> {
    fn def(&self, v: mires_jir_ssa::repr::ValueId) -> Option<&'a mires_jir_ssa::repr::Op> {
        self.defs.get(v.0 as usize).copied().flatten()
    }

    fn is_mutated(&self, v: mires_jir_ssa::repr::ValueId) -> bool {
        self.mutated.get(v.0 as usize).copied().unwrap_or(true)
    }
}

fn build_func_def_info(func: &Func) -> FuncDefInfo<'_> {
    use mires_jir_ssa::repr::{OpKind, Root};
    use mires_object::jir::semantic::DropGlue;

    let mut defs = vec![None; func.values.len()];
    let mut mutated = vec![false; func.values.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                if let Some(slot) = defs.get_mut(res.0 as usize) {
                    *slot = Some(op);
                }
            }
            match &op.kind {
                OpKind::SetField { base: v, .. }
                | OpKind::SetDiscriminant { base: v, .. }
                | OpKind::BorrowView {
                    root: Root::Value(v),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    ..
                } => {
                    if let Some(slot) = mutated.get_mut(v.0 as usize) {
                        *slot = true;
                    }
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    if let Some(slot) = mutated.get_mut(v.0 as usize) {
                        *slot = true;
                    }
                }
                _ => {}
            }
        }
    }
    FuncDefInfo { defs, mutated }
}

fn func_const_scalar_u128(
    func: &Func,
    info: &FuncDefInfo<'_>,
    mut v: mires_jir_ssa::repr::ValueId,
) -> Option<(u128, u8)> {
    use mires_jir_ssa::repr::{Carrier, OpKind};
    use mires_object::jir::semantic::ConstTree;

    for _ in 0..8 {
        // In-place writes (`SetField`/`SetDiscriminant`) or address-taking views invalidate
        // treating an SSA value (or any `Copy`/`Move` source it aliases) as its initial scalar.
        if info.is_mutated(v) || func.values[v].carrier != Carrier::Baseline {
            return None;
        }
        let op = info.def(v)?;
        match &op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
            OpKind::Const(ConstTree::Scalar { bits, bytes }) => return Some((*bits, *bytes)),
            _ => return None,
        }
    }
    None
}

fn is_formatter_struct_ty(interns: &crate::jir::Interns, ty: mires_object::jir::TypeId) -> bool {
    use mires_object::jir::types::{AdtKind, TypeKind};
    let peeled = interns.types.peeled(ty);
    let Some(TypeKind::Adt {
        kind: AdtKind::Struct { name, fields },
        ..
    }) = interns.types.get(peeled).map(|d| &d.kind)
    else {
        return false;
    };
    if interns.str(*name) != Some("Formatter") {
        return false;
    }
    let mut has_options = false;
    let mut has_buf = false;
    for f in fields {
        if interns.types.is_zst(f.ty) {
            continue;
        }
        match field_key_name(interns, f.key) {
            Some("options") => has_options = true,
            Some("buf") => has_buf = true,
            _ => return false,
        }
    }
    has_options && has_buf
}

fn is_verified_f64_display_fmt_body(
    func: &Func,
    interns: &crate::jir::Interns,
    items: &ItemIndex,
) -> bool {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::types::{FloatWidth, TypeKind};

    if func.sig.abi.caller_location
        || func.sig.abi.spread.is_some()
        || func.sig.arguments.len() != 2
    {
        return false;
    }
    let types = &interns.types;
    let arg0_ok = matches!(
        types.get(types.peeled(func.sig.arguments[0])).map(|d| &d.kind),
        Some(TypeKind::Reference { pointee, mutable: false })
            if matches!(
                types.get(types.peeled(*pointee)).map(|d| &d.kind),
                Some(TypeKind::Float(FloatWidth::F64))
            )
    );
    let arg1_ok = matches!(
        types.get(types.peeled(func.sig.arguments[1])).map(|d| &d.kind),
        Some(TypeKind::Reference { pointee, mutable: true })
            if is_formatter_struct_ty(interns, *pointee)
    );
    if !arg0_ok || !arg1_ok {
        return false;
    }
    let def_info = build_func_def_info(func);
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, .. },
                args,
                ..
            } = &op.kind
            {
                if args.len() == 5
                    && items.get(item).is_some_and(|e| {
                        e.is_core
                            && crate::lower::js::emit::names_lang_fn(&e.name, "mires_pad_float")
                    })
                    && func_const_scalar_u128(func, &def_info, args[2]).map(|(b, _)| b) == Some(0)
                    && func_const_scalar_u128(func, &def_info, args[3]).map(|(b, _)| b) == Some(1)
                    && func_const_scalar_u128(func, &def_info, args[4]).map(|(b, _)| b) == Some(0)
                {
                    return true;
                }
            }
        }
    }
    false
}

fn is_default_fmt_options_val(
    func: &Func,
    interns: &crate::jir::Interns,
    info: &FuncDefInfo<'_>,
    mut v: mires_jir_ssa::repr::ValueId,
) -> bool {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::semantic::ConstTree;
    use mires_object::jir::types::{AdtKind, TypeKind};
    const DEFAULT_FMT_FLAGS: u128 = ((' ' as u32) | (3 << 29)) as u128;

    let types = &interns.types;
    for _ in 0..8 {
        if info.is_mutated(v) {
            return false;
        }
        let Some(op) = info.def(v) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
            OpKind::Const(ConstTree::Aggregate(cfields)) => {
                let Some(TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: ofields, ..
                        },
                    ..
                }) = types.get(types.peeled(func.values[v].ty)).map(|d| &d.kind)
                else {
                    return false;
                };
                if ofields.len() != cfields.len() {
                    return false;
                }
                let mut flags_ok = false;
                for (of, cf) in ofields.iter().zip(cfields) {
                    if types.is_zst(of.ty) {
                        continue;
                    }
                    let ConstTree::Scalar { bits, .. } = cf else {
                        return false;
                    };
                    match field_key_name(interns, of.key) {
                        Some("flags") if *bits == DEFAULT_FMT_FLAGS => flags_ok = true,
                        Some("width" | "precision") if *bits == 0 => {}
                        _ => return false,
                    }
                }
                return flags_ok;
            }
            OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields: afields,
            } => {
                let Some(TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: ofields, ..
                        },
                    ..
                }) = types.get(types.peeled(*ty)).map(|d| &d.kind)
                else {
                    return false;
                };
                if ofields.len() != afields.len() {
                    return false;
                }
                let mut flags_ok = false;
                for (of, &af) in ofields.iter().zip(afields) {
                    if types.is_zst(of.ty) {
                        continue;
                    }
                    let Some((bits, _)) = func_const_scalar_u128(func, info, af) else {
                        return false;
                    };
                    match field_key_name(interns, of.key) {
                        Some("flags") if bits == DEFAULT_FMT_FLAGS => flags_ok = true,
                        Some("width" | "precision") if bits == 0 => {}
                        _ => return false,
                    }
                }
                return flags_ok;
            }
            _ => return false,
        }
    }
    false
}

fn is_empty_string_const_tree(
    types: &crate::jir::TypeTable,
    ty: mires_object::jir::TypeId,
    tree: &mires_object::jir::semantic::ConstTree,
) -> bool {
    use mires_object::jir::semantic::ConstTree;
    use mires_object::jir::types::{AdtKind, TypeKind};

    let peeled = types.peeled(ty);
    if types.is_zst(peeled) {
        return true;
    }
    match tree {
        ConstTree::Unit | ConstTree::Address(_) => true,
        ConstTree::Scalar { bits, .. } => {
            // `NonNull::dangling()` inside empty `RawVec` is a raw pointer with alignment bits.
            matches!(
                types.get(peeled).map(|d| &d.kind),
                Some(TypeKind::RawPointer { .. })
            ) || *bits == 0
        }
        ConstTree::Aggregate(cfields) => match types.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            }) if fields.len() == cfields.len() => fields
                .iter()
                .zip(cfields)
                .all(|(f, cf)| is_empty_string_const_tree(types, f.ty, cf)),
            Some(TypeKind::Tuple(elems)) if elems.len() == cfields.len() => elems
                .iter()
                .zip(cfields)
                .all(|(&et, cf)| is_empty_string_const_tree(types, et, cf)),
            _ => false,
        },
        ConstTree::Variant { variant, fields } => {
            let variants = types.variants(peeled);
            variants.get(*variant as usize).is_some_and(|v| {
                v.fields.len() == fields.len()
                    && v.fields
                        .iter()
                        .zip(fields)
                        .all(|(f, cf)| is_empty_string_const_tree(types, f.ty, cf))
            })
        }
        _ => false,
    }
}

fn is_empty_string_init_val(
    func: &Func,
    interns: &crate::jir::Interns,
    items: &ItemIndex,
    def_info: &FuncDefInfo<'_>,
    v: mires_jir_ssa::repr::ValueId,
    depth: usize,
) -> bool {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::semantic::{CallSemantic, ConstTree, StandardOperation};
    use mires_object::jir::types::TypeKind;

    if depth > 8 {
        return false;
    }
    let types = &interns.types;
    let val_ty = func.values[v].ty;
    if types.is_zst(val_ty) {
        return true;
    }
    let Some(op) = def_info.def(v) else {
        return false;
    };
    match &op.kind {
        OpKind::Copy(inner) | OpKind::Move(inner) => {
            is_empty_string_init_val(func, interns, items, def_info, *inner, depth + 1)
        }
        OpKind::Call {
            callee, semantic, ..
        } => {
            if matches!(
                semantic,
                CallSemantic::Standard(
                    StandardOperation::StringNew
                        | StandardOperation::NativeStrNew
                        | StandardOperation::VecNew
                        | StandardOperation::NativeVecNew
                )
            ) {
                return true;
            }
            matches!(
                callee,
                RCallee::Direct { item, .. }
                    if items.get(item).and_then(|e| e.standard).is_some_and(|s| matches!(
                        s,
                        StandardOperation::StringNew
                            | StandardOperation::NativeStrNew
                            | StandardOperation::VecNew
                            | StandardOperation::NativeVecNew
                    ))
            )
        }
        OpKind::Const(ConstTree::Scalar { bits, .. }) => {
            let ty = types.peeled(val_ty);
            matches!(
                types.get(ty).map(|d| &d.kind),
                Some(TypeKind::RawPointer { .. })
            ) || *bits == 0
        }
        OpKind::Const(tree) => is_empty_string_const_tree(types, val_ty, tree),
        OpKind::Cast { to, .. }
            if matches!(
                types.get(types.peeled(*to)).map(|d| &d.kind),
                Some(TypeKind::RawPointer { .. })
            ) =>
        {
            true
        }
        OpKind::Aggregate {
            variant: 0,
            active_field: None,
            fields,
            ..
        } => fields
            .iter()
            .all(|&f| is_empty_string_init_val(func, interns, items, def_info, f, depth + 1)),
        _ => false,
    }
}

enum StrDest {
    Cell(mires_jir_ssa::repr::CellId),
    Value {
        str_val: mires_jir_ssa::repr::ValueId,
        str_borrow_val: mires_jir_ssa::repr::ValueId,
    },
}

struct UnpaddedF64DisplaySite {
    bb: mires_jir_ssa::repr::RBlockId,
    /// `Some(oi)` for a `plain_ops[oi]` call, `None` for `RTerm::Invoke`.
    op_idx: Option<usize>,
    val_ref: mires_jir_ssa::repr::ValueId,
    str_dest: StrDest,
    ok_variant: Option<(
        mires_object::jir::TypeId,
        u32,
        Vec<mires_object::jir::TypeId>,
    )>,
}

fn count_value_uses(func: &Func, target: mires_jir_ssa::repr::ValueId) -> usize {
    let mut uses = 0usize;
    for b in &func.blocks {
        for op in b.all_ops() {
            op.kind.for_each_use(|u| {
                if u == target {
                    uses += 1;
                }
            });
        }
        b.term.for_each_use(|u| {
            if u == target {
                uses += 1;
            }
        });
    }
    uses
}

fn resolve_single_use_formatter_init(
    func: &Func,
    def_info: &FuncDefInfo<'_>,
    fmt_ref: mires_jir_ssa::repr::ValueId,
) -> Option<(mires_jir_ssa::repr::ValueId, mires_jir_ssa::repr::ValueId)> {
    use mires_jir_ssa::repr::{OpKind, Root};
    use mires_object::jir::semantic::CastKind;

    let mut cur_fmt = fmt_ref;
    for _ in 0..8 {
        if count_value_uses(func, cur_fmt) != 1 {
            return None;
        }
        let def = def_info.def(cur_fmt)?;
        match &def.kind {
            OpKind::Copy(inner)
            | OpKind::Move(inner)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: inner,
                ..
            } => cur_fmt = *inner,
            OpKind::BorrowView {
                root: Root::Cell(fmt_cell),
                path,
                mutable: true,
            } if path.is_empty() => {
                let mut fmt_init = None;
                let mut fmt_borrows = 0usize;
                for b in &func.blocks {
                    for bop in b.all_ops() {
                        match &bop.kind {
                            OpKind::CellAlloc(c) if *c == *fmt_cell => {}
                            OpKind::CellStore { cell, v } if *cell == *fmt_cell => {
                                if fmt_init.is_some() {
                                    return None;
                                }
                                fmt_init = Some(*v);
                            }
                            OpKind::CellLoad(c) if *c == *fmt_cell => return None,
                            OpKind::BorrowView {
                                root: Root::Cell(c),
                                ..
                            } if *c == *fmt_cell => {
                                if bop.result != Some(cur_fmt) {
                                    return None;
                                }
                                fmt_borrows += 1;
                            }
                            OpKind::RawView {
                                root: Root::Cell(c),
                                ..
                            }
                            | OpKind::Drop {
                                root: Root::Cell(c),
                                ..
                            } if *c == *fmt_cell => return None,
                            _ => {}
                        }
                    }
                }
                return (fmt_borrows == 1).then_some((fmt_init?, cur_fmt));
            }
            OpKind::BorrowView {
                root: Root::Value(fmt_val),
                path,
                mutable: true,
            } if path.is_empty() => {
                if count_value_uses(func, *fmt_val) != 1 {
                    return None;
                }
                return Some((*fmt_val, cur_fmt));
            }
            _ => return None,
        }
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "resolves &mut dyn Write String target across Cell and Value forms with dominator soundness checks"
)]
fn resolve_dyn_write_string_target(
    func: &Func,
    interns: &crate::jir::Interns,
    items: &ItemIndex,
    def_info: &FuncDefInfo<'_>,
    doms: &mires_jir_ssa::repr::Dominators,
    bb: mires_jir_ssa::repr::RBlockId,
    op_idx: Option<usize>,
    buf_v: mires_jir_ssa::repr::ValueId,
    fmt_borrow_val: mires_jir_ssa::repr::ValueId,
) -> Option<StrDest> {
    use mires_jir_ssa::repr::{OpKind, Root};
    use mires_object::jir::semantic::CastKind;
    use mires_object::jir::types::{AllocatorIdentity, RepresentationCandidate, TypeKind};

    let types = &interns.types;
    let mut cur_buf = buf_v;
    let mut sref_inner = None;
    for _ in 0..8 {
        if count_value_uses(func, cur_buf) != 1 {
            return None;
        }
        let def = def_info.def(cur_buf)?;
        match &def.kind {
            OpKind::Copy(inner)
            | OpKind::Move(inner)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: inner,
                ..
            } => cur_buf = *inner,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: inner,
                from,
                to,
            } => {
                let Some(TypeKind::Reference {
                    pointee: from_pt,
                    mutable: true,
                }) = types.get(types.peeled(*from)).map(|d| &d.kind)
                else {
                    return None;
                };
                let Some(TypeKind::Reference {
                    pointee: to_pt,
                    mutable: true,
                }) = types.get(types.peeled(*to)).map(|d| &d.kind)
                else {
                    return None;
                };
                if !matches!(
                    types.get(types.peeled(*to_pt)).map(|d| &d.kind),
                    Some(TypeKind::Dynamic { .. })
                ) {
                    return None;
                }
                let sdesc = types.get(types.peeled(*from_pt))?;
                if sdesc.candidate() != RepresentationCandidate::String
                    || sdesc.allocator() != AllocatorIdentity::Global
                {
                    return None;
                }
                sref_inner = Some(*inner);
                break;
            }
            _ => return None,
        }
    }
    let mut sref = sref_inner?;
    let mut dest_raw: Option<(Root, mires_jir_ssa::repr::ValueId)> = None;
    for _ in 0..8 {
        if count_value_uses(func, sref) != 1 {
            return None;
        }
        let sdef = def_info.def(sref)?;
        match &sdef.kind {
            OpKind::Copy(x)
            | OpKind::Move(x)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: x,
                ..
            } => sref = *x,
            OpKind::BorrowView {
                root,
                path,
                mutable: true,
            } if path.is_empty() => {
                dest_raw = Some((*root, sref));
                break;
            }
            _ => return None,
        }
    }
    let (root, str_borrow_val) = dest_raw?;
    let block = &func.blocks[bb];
    let limit = op_idx.unwrap_or(block.plain_ops.len());
    match root {
        Root::Cell(str_cell) => {
            let mut init_store_idx = None;
            for (idx, prev) in block.plain_ops[..limit].iter().enumerate() {
                match &prev.kind {
                    OpKind::CellStore { cell, v } if *cell == str_cell => {
                        if is_empty_string_init_val(func, interns, items, def_info, *v, 0) {
                            init_store_idx = Some(idx);
                        } else {
                            init_store_idx = None;
                        }
                    }
                    OpKind::CellLoad(c) if *c == str_cell => init_store_idx = None,
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    } if *c == str_cell => {
                        if prev.result != Some(str_borrow_val) {
                            init_store_idx = None;
                        }
                    }
                    OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        ..
                    } if *c == str_cell => init_store_idx = None,
                    OpKind::Call { .. } | OpKind::Intrinsic { .. } | OpKind::Host { .. }
                        if init_store_idx.is_some() =>
                    {
                        let mut aliases_str = false;
                        prev.kind.for_each_use(|u| {
                            if u == str_borrow_val || u == fmt_borrow_val {
                                aliases_str = true;
                            }
                        });
                        if aliases_str {
                            init_store_idx = None;
                        }
                    }
                    _ => {}
                }
            }
            init_store_idx?;
            Some(StrDest::Cell(str_cell))
        }
        Root::Value(str_val) => {
            if !is_empty_string_init_val(func, interns, items, def_info, str_val, 0) {
                return None;
            }
            for (use_bb, use_block) in func.blocks.iter_enumerated() {
                for (uoi, uop) in use_block.plain_ops.iter().enumerate() {
                    if uop.result == Some(str_borrow_val) {
                        continue;
                    }
                    let mut used = false;
                    uop.kind.for_each_use(|u| {
                        if u == str_val {
                            used = true;
                        }
                    });
                    if used {
                        if use_bb == bb {
                            if uoi <= limit {
                                return None;
                            }
                        } else if !doms.dominates(bb, use_bb) {
                            return None;
                        }
                    }
                }
                if let Some(inv_op) = use_block.invoke_op() {
                    if inv_op.result != Some(str_borrow_val) {
                        let mut used = false;
                        inv_op.kind.for_each_use(|u| {
                            if u == str_val {
                                used = true;
                            }
                        });
                        if used
                            && ((use_bb == bb && op_idx.is_none()) || !doms.dominates(bb, use_bb))
                        {
                            return None;
                        }
                    }
                }
                let mut term_used = false;
                use_block.term.for_each_use(|u| {
                    if u == str_val {
                        term_used = true;
                    }
                });
                if term_used && use_bb != bb && !doms.dominates(bb, use_bb) {
                    return None;
                }
            }
            Some(StrDest::Value {
                str_val,
                str_borrow_val,
            })
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "matches unpadded f64 Display::fmt call site with dominator and ItemIndex context"
)]
fn match_unpadded_f64_display_site(
    func: &Func,
    interns: &crate::jir::Interns,
    items: &ItemIndex,
    def_info: &FuncDefInfo<'_>,
    doms: &mires_jir_ssa::repr::Dominators,
    bb: mires_jir_ssa::repr::RBlockId,
    op_idx: Option<usize>,
    op: &mires_jir_ssa::repr::Op,
    args: &[mires_jir_ssa::repr::ValueId],
) -> Option<UnpaddedF64DisplaySite> {
    use mires_jir_ssa::repr::{Carrier, OpKind};
    use mires_object::jir::types::{AdtKind, FloatWidth, TypeKind};

    let [val_ref, fmt_ref] = args else {
        return None;
    };
    let types = &interns.types;
    if func.values[*val_ref].carrier != Carrier::Baseline {
        return None;
    }
    let val_ok = matches!(
        types.get(types.peeled(func.values[*val_ref].ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { pointee, .. })
            if matches!(
                types.get(types.peeled(*pointee)).map(|d| &d.kind),
                Some(TypeKind::Float(FloatWidth::F64))
            )
    );
    if !val_ok {
        return None;
    }
    let ok_variant = if let Some(res) = op.result {
        let rdef = func.values[res];
        if rdef.carrier != Carrier::Baseline {
            return None;
        }
        let peeled = types.peeled(rdef.ty);
        let variants = types.variants(peeled);
        let ok_idx = variants
            .iter()
            .position(|v| interns.str(v.name) == Some("Ok"))?;
        if variants[ok_idx].fields.iter().any(|f| !types.is_zst(f.ty)) {
            return None;
        }
        let zst_tys: Vec<_> = variants[ok_idx].fields.iter().map(|f| f.ty).collect();
        Some((rdef.ty, u32::try_from(ok_idx).ok()?, zst_tys))
    } else {
        None
    };

    let (mut fmt_init_v, fmt_borrow_val) =
        resolve_single_use_formatter_init(func, def_info, *fmt_ref)?;
    let (fmt_ty, fmt_fields) = loop {
        let def = def_info.def(fmt_init_v)?;
        match &def.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => fmt_init_v = *inner,
            OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields,
            } => break (*ty, fields.as_slice()),
            _ => return None,
        }
    };
    let Some(TypeKind::Adt {
        kind: AdtKind::Struct {
            fields: sfields, ..
        },
        ..
    }) = types.get(types.peeled(fmt_ty)).map(|d| &d.kind)
    else {
        return None;
    };
    if sfields.len() != fmt_fields.len() {
        return None;
    }
    let mut opt_v = None;
    let mut buf_v = None;
    for (sf, &fv) in sfields.iter().zip(fmt_fields) {
        if types.is_zst(sf.ty) {
            continue;
        }
        match field_key_name(interns, sf.key) {
            Some("options") => opt_v = Some(fv),
            Some("buf") => buf_v = Some(fv),
            _ => return None,
        }
    }
    if !is_default_fmt_options_val(func, interns, def_info, opt_v?) {
        return None;
    }
    let str_dest = resolve_dyn_write_string_target(
        func,
        interns,
        items,
        def_info,
        doms,
        bb,
        op_idx,
        buf_v?,
        fmt_borrow_val,
    )?;

    Some(UnpaddedF64DisplaySite {
        bb,
        op_idx,
        val_ref: *val_ref,
        str_dest,
        ok_variant,
    })
}

fn lower_unpadded_f64_display_to_string(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    can_use_native_string: &dyn Fn(&JsName) -> bool,
) {
    use mires_jir_ssa::repr::{Carrier, Dominators, Op, OpKind, PassResult, RTerm, ValueDef};
    use mires_object::jir::origin::CallerLocation;
    use mires_object::jir::semantic::{CallSemantic, ConstTree, ItemId, StandardOperation};

    let mut f64_display_items: BTreeSet<ItemId> = BTreeSet::new();
    for (name, res) in funcs.iter() {
        if !live.contains(name) {
            continue;
        }
        let Ok(vf) = res else {
            continue;
        };
        let Some(item) = table.get(name) else {
            continue;
        };
        if !(item.crate_name == "core"
            || item_index_crate_is_core(items, vf.item.definition.crate_id))
        {
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if is_verified_f64_display_fmt_body(vf.as_func(), interns, items) {
            f64_display_items.insert(vf.item);
        }
    }
    if f64_display_items.is_empty() {
        return;
    }

    let caller_names: Vec<JsName> = funcs
        .keys()
        .filter(|name| live.contains(*name))
        .cloned()
        .collect();
    for name in caller_names {
        if !can_use_native_string(&name) {
            continue;
        }
        let Some(interns) = table.get(&name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let Some(Ok(vf)) = funcs.get_mut(&name) else {
            continue;
        };
        let sites: Vec<UnpaddedF64DisplaySite> = {
            let f = vf.as_func();
            let def_info = build_func_def_info(f);
            let mut doms_cache: Option<Dominators> = None;
            let mut found = Vec::new();
            for (bb, block) in f.blocks.iter_enumerated() {
                for (oi, op) in block.plain_ops.iter().enumerate() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        args,
                        ..
                    } = &op.kind
                    {
                        if f64_display_items.contains(item) {
                            let doms = doms_cache.get_or_insert_with(|| Dominators::of(f));
                            if let Some(site) = match_unpadded_f64_display_site(
                                f,
                                interns,
                                items,
                                &def_info,
                                doms,
                                bb,
                                Some(oi),
                                op,
                                args,
                            ) {
                                found.push(site);
                            }
                        }
                    }
                }
                if let Some(inv_op) = block.invoke_op() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        args,
                        ..
                    } = &inv_op.kind
                    {
                        if f64_display_items.contains(item) {
                            let doms = doms_cache.get_or_insert_with(|| Dominators::of(f));
                            if let Some(site) = match_unpadded_f64_display_site(
                                f, interns, items, &def_info, doms, bb, None, inv_op, args,
                            ) {
                                found.push(site);
                            }
                        }
                    }
                }
            }
            found
        };
        if sites.is_empty() {
            continue;
        }
        let mut sites_rev = sites;
        sites_rev.sort_by(|a, b| b.bb.cmp(&a.bb).then_with(|| b.op_idx.cmp(&a.op_idx)));
        if let Ok((verified, true)) = vf.clone().try_pass_with_interns(
            interns,
            crate::opt::observed_carriers,
            |candidate| {
                for site in sites_rev {
                    let origin = match site.op_idx {
                        Some(oi) => candidate.blocks[site.bb].plain_ops[oi].origin,
                        None => candidate.blocks[site.bb]
                            .invoke_op()
                            .map_or(mires_object::jir::OriginId(0), |op| op.origin),
                    };
                    let str_ty = match site.str_dest {
                        StrDest::Cell(c) => candidate.cells[c].ty,
                        StrDest::Value { str_val, .. } => candidate.values[str_val].ty,
                    };
                    let new_str = candidate.values.push(ValueDef {
                        ty: str_ty,
                        carrier: Carrier::Baseline,
                        origin,
                    });
                    let mut inserted = Vec::new();
                    inserted.push(Op {
                        result: Some(new_str),
                        origin,
                        kind: OpKind::Call {
                            callee: RCallee::Nop,
                            args: vec![site.val_ref],
                            semantic: CallSemantic::Standard(StandardOperation::F64SpecToString),
                            track_caller: CallerLocation::NotTracked,
                        },
                    });
                    match site.str_dest {
                        StrDest::Cell(str_cell) => {
                            inserted.push(Op {
                                result: None,
                                origin,
                                kind: OpKind::CellStore {
                                    cell: str_cell,
                                    v: new_str,
                                },
                            });
                        }
                        StrDest::Value {
                            str_val,
                            str_borrow_val,
                        } => {
                            for block in &mut candidate.blocks {
                                for mut op in block.all_ops_mut() {
                                    if op.result() == Some(str_borrow_val) {
                                        continue;
                                    }
                                    op.visit_values_mut(|v| {
                                        if *v == str_val {
                                            *v = new_str;
                                        }
                                    });
                                }
                                block.term.visit_values_mut(|v| {
                                    if *v == str_val {
                                        *v = new_str;
                                    }
                                });
                            }
                        }
                    }
                    let mut ok_fields = Vec::new();
                    if let Some((_, _, ref zst_tys)) = site.ok_variant {
                        for &zty in zst_tys {
                            let zv = candidate.values.push(ValueDef {
                                ty: zty,
                                carrier: Carrier::Baseline,
                                origin,
                            });
                            inserted.push(Op {
                                result: Some(zv),
                                origin,
                                kind: OpKind::Const(ConstTree::Unit),
                            });
                            ok_fields.push(zv);
                        }
                    }
                    match site.op_idx {
                        Some(oi) => {
                            if let Some((res_ty, ok_idx, _)) = site.ok_variant {
                                candidate.blocks[site.bb].plain_ops[oi].kind = OpKind::Aggregate {
                                    ty: res_ty,
                                    variant: ok_idx,
                                    active_field: None,
                                    fields: ok_fields,
                                };
                                candidate.blocks[site.bb].plain_ops.splice(oi..oi, inserted);
                            } else {
                                candidate.blocks[site.bb]
                                    .plain_ops
                                    .splice(oi..=oi, inserted);
                            }
                        }
                        None => {
                            let old_term = std::mem::replace(
                                &mut candidate.blocks[site.bb].term,
                                RTerm::Unreachable,
                            );
                            if let RTerm::Invoke { op, normal, .. } = old_term {
                                candidate.blocks[site.bb].plain_ops.extend(inserted);
                                if let (Some(res), Some((res_ty, ok_idx, _))) =
                                    (op.result, site.ok_variant)
                                {
                                    candidate.blocks[site.bb].plain_ops.push(Op {
                                        result: Some(res),
                                        origin,
                                        kind: OpKind::Aggregate {
                                            ty: res_ty,
                                            variant: ok_idx,
                                            active_field: None,
                                            fields: ok_fields,
                                        },
                                    });
                                }
                                candidate.blocks[site.bb].term = RTerm::Goto(normal);
                            }
                        }
                    }
                }
                let mut witnesses = Vec::new();
                let _ = crate::opt::dce::run_with_interns(
                    candidate,
                    &interns.types,
                    interns,
                    &crate::opt::dce::Options::default(),
                    &mut witnesses,
                );
                PassResult::Changed(true)
            },
            |_| (),
        ) {
            *vf = verified;
        }
    }
}

#[derive(Clone, Copy)]
enum UniformArgConst {
    Unseen,
    Same(u128, u8),
    Varied,
}

fn apply_uniform_const_scalar_params_to_func(
    vf: &mut VerifiedFunc<AbiRewritten>,
    interns: &crate::jir::Interns,
    slots: &[UniformArgConst],
) {
    use mires_jir_ssa::repr::{Carrier, Op, OpKind, PassResult, RBlockId, ValueDef, ValueId};
    use mires_object::jir::semantic::ConstTree;
    use mires_object::jir::types::TypeKind;

    if !slots
        .iter()
        .any(|slot| matches!(slot, UniformArgConst::Same(..)))
    {
        return;
    }
    let types = &interns.types;
    let callee_info = build_func_def_info(vf.as_func());
    let mut to_replace: Vec<(ValueId, u128, u8)> = Vec::new();
    for (idx, &slot) in slots.iter().enumerate() {
        let UniformArgConst::Same(bits, bytes) = slot else {
            continue;
        };
        let Some(&param_v) = vf.params().get(idx) else {
            continue;
        };
        // Never substitute an in-place mutated or address-taken parameter with an immutable `Const`.
        if callee_info.is_mutated(param_v) {
            continue;
        }
        let pdef = vf.values[param_v];
        if pdef.carrier != Carrier::Baseline {
            continue;
        }
        let expected_bytes = match types.int_info(pdef.ty) {
            Some((_, w)) => u8::try_from(w / 8).ok(),
            None if matches!(
                types.get(types.peeled(pdef.ty)).map(|d| &d.kind),
                Some(TypeKind::Bool)
            ) =>
            {
                Some(1)
            }
            None => None,
        };
        if expected_bytes != Some(bytes) {
            continue;
        }
        let used = vf.blocks.iter().any(|b| {
            let mut found = false;
            for op in b.all_ops() {
                op.kind.for_each_use(|u| {
                    if u == param_v {
                        found = true;
                    }
                });
            }
            b.term.for_each_use(|u| {
                if u == param_v {
                    found = true;
                }
            });
            found
        });
        if used {
            to_replace.push((param_v, bits, bytes));
        }
    }
    if to_replace.is_empty() {
        return;
    }
    if let Ok((verified, true)) = vf.clone().try_pass_with_interns(
        interns,
        crate::opt::observed_carriers,
        |candidate| {
            let mut subst: BTreeMap<ValueId, ValueId> = BTreeMap::new();
            let mut const_ops: Vec<Op> = Vec::with_capacity(to_replace.len());
            for &(param_v, bits, bytes) in &to_replace {
                let pdef = candidate.values[param_v];
                let cv = candidate.values.push(ValueDef {
                    ty: pdef.ty,
                    carrier: Carrier::Baseline,
                    origin: pdef.origin,
                });
                const_ops.push(Op {
                    result: Some(cv),
                    origin: pdef.origin,
                    kind: OpKind::Const(ConstTree::Scalar { bits, bytes }),
                });
                subst.insert(param_v, cv);
            }
            for block in &mut candidate.blocks {
                for mut op in block.all_ops_mut() {
                    op.visit_values_mut(|v| {
                        if let Some(&cv) = subst.get(v) {
                            *v = cv;
                        }
                    });
                }
                block.term.visit_values_mut(|v| {
                    if let Some(&cv) = subst.get(v) {
                        *v = cv;
                    }
                });
            }
            candidate.blocks[RBlockId(0)]
                .plain_ops
                .splice(0..0, const_ops);
            let mut witnesses = Vec::new();
            let _ = crate::opt::dce::run_with_interns(
                candidate,
                &interns.types,
                interns,
                &crate::opt::dce::Options::default(),
                &mut witnesses,
            );
            PassResult::Changed(true)
        },
        |_| (),
    ) {
        *vf = verified;
    }
}

fn propagate_uniform_const_scalar_params(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    repr: &ReprOutcome,
    opts: &Opts,
) {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::semantic::{CastKind, ItemId};
    use mires_object::jir::types::TypeKind;

    let mut name_to_item: BTreeMap<JsName, ItemId> = BTreeMap::new();
    for (&id, entry) in items {
        name_to_item.insert(JsName::new(entry.name.clone()), id);
    }
    let mut item_to_names: BTreeMap<ItemId, Vec<JsName>> = BTreeMap::new();
    for (name, res) in funcs.iter() {
        if !live.contains(name) {
            continue;
        }
        if let Ok(vf) = res {
            name_to_item.entry(name.clone()).or_insert(vf.item);
            item_to_names.entry(vf.item).or_default().push(name.clone());
        }
    }

    let mut excluded: BTreeSet<ItemId> = BTreeSet::new();
    for (&id, names) in &item_to_names {
        if names.len() != 1 {
            excluded.insert(id);
            continue;
        }
        let name = &names[0];
        let Some(item) = table.get(name) else {
            excluded.insert(id);
            continue;
        };
        if item.linkage.is_root()
            || crate::analysis::type_escape::is_root_or_js_boundary_item(item, opts)
        {
            excluded.insert(id);
            continue;
        }
        if let Some(Ok(vf)) = funcs.get(name) {
            if vf.sig.abi.spread.is_some() {
                excluded.insert(id);
            }
        }
    }

    // Any live non-`funcs` item (`Static`, `Vtable`, `repr.bodies`, `$h2b` adapters, declined)
    // excludes every callee it references.
    for name in live {
        if funcs.get(name).is_some_and(Result::is_ok) {
            continue;
        }
        if let Some(body) = repr.bodies.get(name) {
            for ident in crate::analysis::reach::native_body_idents(body) {
                if let Some(&dep_id) = name_to_item.get(ident.as_str()) {
                    excluded.insert(dep_id);
                }
            }
            continue;
        }
        if let Some(item) = table.get(name) {
            for dep in &item.refs {
                if let Some(&dep_id) = name_to_item.get(dep) {
                    excluded.insert(dep_id);
                }
            }
        }
    }

    // `param_const[callee_id][param_idx]` tracks whether every direct call passes the same scalar.
    let mut param_const: BTreeMap<ItemId, Vec<UniformArgConst>> = BTreeMap::new();
    for (&id, names) in &item_to_names {
        if excluded.contains(&id) {
            continue;
        }
        let name = &names[0];
        let Some(Ok(vf)) = funcs.get(name) else {
            continue;
        };
        let n_params = vf
            .params()
            .len()
            .saturating_sub(usize::from(vf.sig.abi.caller_location));
        if n_params > 0 {
            param_const.insert(id, vec![UniformArgConst::Unseen; n_params]);
        }
    }
    if param_const.is_empty() {
        return;
    }

    let exclude_link_name = |excluded: &mut BTreeSet<ItemId>, s: Option<&str>| {
        if let Some(s) = s {
            if let Some(&target_id) = name_to_item.get(s) {
                excluded.insert(target_id);
            }
            if let Some(Ok(target_vf)) = funcs.get(s) {
                excluded.insert(target_vf.item);
            }
        }
    };

    for (caller_name, res) in funcs.iter() {
        if !live.contains(caller_name) {
            continue;
        }
        let Ok(vf) = res else {
            continue;
        };
        let Some(interns) = table.get(caller_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let def_info = build_func_def_info(vf.as_func());
        for block in &vf.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Const(tree) => {
                        collect_const_tree_fn_items(tree, &mut excluded);
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion | CastKind::Transmute,
                        from,
                        ..
                    } => {
                        if let Some(TypeKind::FnDef {
                            instance: Some(target),
                            ..
                        }) = interns
                            .types
                            .get(interns.types.peeled(*from))
                            .map(|d| &d.kind)
                        {
                            excluded.insert(target.item);
                        }
                    }
                    OpKind::Intrinsic {
                        fallback: Some(fb), ..
                    } => {
                        excluded.insert(fb.item);
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { item, link_name },
                        args,
                        ..
                    } => {
                        let Some(names) = item_to_names.get(item) else {
                            exclude_link_name(&mut excluded, interns.str(*link_name));
                            continue;
                        };
                        if interns.str(*link_name) != Some(names[0].as_str()) {
                            excluded.insert(*item);
                            exclude_link_name(&mut excluded, interns.str(*link_name));
                            continue;
                        }
                        if excluded.contains(item) {
                            continue;
                        }
                        let Some(slots) = param_const.get_mut(item) else {
                            continue;
                        };
                        if args.len() != slots.len() {
                            excluded.insert(*item);
                            continue;
                        }
                        for (slot, &arg) in slots.iter_mut().zip(args.iter()) {
                            if matches!(slot, UniformArgConst::Varied) {
                                continue;
                            }
                            match func_const_scalar_u128(vf.as_func(), &def_info, arg) {
                                Some((bits, bytes)) => match *slot {
                                    UniformArgConst::Unseen => {
                                        *slot = UniformArgConst::Same(bits, bytes);
                                    }
                                    UniformArgConst::Same(b0, by0)
                                        if b0 == bits && by0 == bytes => {}
                                    _ => *slot = UniformArgConst::Varied,
                                },
                                None => *slot = UniformArgConst::Varied,
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    for (id, slots) in param_const {
        if excluded.contains(&id) {
            continue;
        }
        let name = &item_to_names[&id][0];
        let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let Some(Ok(vf)) = funcs.get_mut(name) else {
            continue;
        };
        apply_uniform_const_scalar_params_to_func(vf, interns, &slots);
    }
}

/// Whole-program post-DCE cleanup over the complete live `funcs` map:
/// 1. Zeroes dead `core::panic::PanicInfo.location` stores when no live function reads/escapes it.
/// 2. Strips dead trailing `$loc` (`caller_location`) parameters and call-site arguments across
///    a fixed point over all live functions (including transparent `$h2b` adapters).
/// 3. Simplifies `core::str::pattern::TwoWaySearcher::new` when its algorithmic fields
///    (`crit_pos`, `crit_pos_back`, `period`, `byteset`) have zero live reads.
/// 4. Lowers unpadded `<f64 as core::fmt::Display>::fmt` into a freshly-empty `String` cell
///    directly to `StandardOperation::F64SpecToString`.
/// 5. Propagates all-callers-equal scalar constant arguments into closed internal callees
///    (e.g. `is_f32` into `mires_pad_float` -> `MiresFmtF64Parts`/`MiresFmtF32Parts`).
#[expect(
    clippy::too_many_arguments,
    reason = "whole-program post-DCE orchestrator threading table, live set, funcs, items, repr, fat_region, opts, and native-string predicate"
)]
fn optimize_whole_program_post_dce(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    repr: &ReprOutcome,
    fat_region: &InstalledFatRegion,
    fat_str: bool,
    opts: &Opts,
    can_use_native_string: &dyn Fn(&JsName) -> bool,
) -> PostDceOutcome {
    let complete = is_all_live_fns_complete(table, live, funcs, repr);
    let mut post_live = if complete {
        crate::plan::flat_i64_array::compute_post_o_ir_live_set(
            table,
            funcs,
            &repr.bodies,
            live,
            opts,
        )
    } else {
        live.clone()
    };
    if let InstalledFatRegion::HostUtf16Partition(active) = fat_region {
        for (&callee_id, adapter_name) in &active.host_call_retargets {
            if items
                .get(&callee_id)
                .is_some_and(|e| post_live.contains(e.name.as_str()))
                && live.contains(adapter_name)
            {
                post_live.insert(adapter_name.clone());
            }
        }
    }
    let stripped_panic_info_location = if complete {
        strip_dead_panic_info_location(table, &post_live, funcs, items, opts)
    } else {
        false
    };
    let (updated_items, updated_repr_bodies, stripped_loc_items) =
        strip_dead_caller_location_params(table, &post_live, funcs, items, repr, fat_region, opts);
    let effective_items = updated_items.as_ref().unwrap_or(items);
    let bstr_unconditional = !fat_str && !fat_region.is_fat_partition();
    if complete {
        simplify_unread_two_way_searcher_new(
            table,
            &post_live,
            funcs,
            effective_items,
            repr,
            bstr_unconditional,
            opts,
        );
    }
    lower_unpadded_f64_display_to_string(
        table,
        &post_live,
        funcs,
        effective_items,
        can_use_native_string,
    );
    if complete {
        propagate_uniform_const_scalar_params(
            table,
            &post_live,
            funcs,
            effective_items,
            repr,
            opts,
        );
    }
    PostDceOutcome {
        updated_items,
        updated_repr_bodies,
        stripped_loc_items,
        stripped_panic_info_location,
    }
}

fn apply_post_dce_to_retry_map(
    table: &BTreeMap<JsName, LinkItem>,
    retry_map: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    post: &PostDceOutcome,
) {
    if !post.stripped_panic_info_location && post.stripped_loc_items.is_empty() {
        return;
    }
    let items_ref = post.updated_items.as_ref();
    let empty_items = ItemIndex::new();
    let items_for_pi = items_ref.unwrap_or(&empty_items);
    for (name, res) in retry_map.iter_mut() {
        let Ok(vf) = res else {
            continue;
        };
        let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        if post.stripped_panic_info_location {
            if let Some(updated) = zero_panic_info_location_in_func(vf, interns, items_for_pi) {
                *vf = updated;
            }
        }
        if !post.stripped_loc_items.is_empty() {
            if let Ok((verified, true)) = vf.clone().try_pass_with_interns(
                interns,
                crate::opt::observed_carriers,
                |candidate| {
                    let mut changed = false;
                    if post.stripped_loc_items.contains(&candidate.item) {
                        changed |= strip_unused_trailing_loc_param(candidate);
                    }
                    changed |=
                        rewrite_stripped_caller_loc_sites(candidate, &post.stripped_loc_items);
                    if changed {
                        mires_jir_ssa::repr::PassResult::Changed(true)
                    } else {
                        mires_jir_ssa::repr::PassResult::Unchanged(false)
                    }
                },
                |_| (),
            ) {
                *vf = verified;
            }
        }
    }
}

/// A `static` and a vtable are absent: they have no `Func`, and phase C lowers them from the
/// body's own tree.
pub(super) fn build_funcs(
    table: &BTreeMap<JsName, LinkItem>,
    names: &[JsName],
    ctx: &Ctx<'_>,
) -> BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> {
    let mut eligible: Vec<(&JsName, &LinkItem)> = names
        .iter()
        .filter_map(|name| {
            let item = table.get(name)?;
            let body = item.jir.body()?;
            if item.jir.summary().is_none() || item.jir.interns().is_none() || !body.is_function() {
                return None;
            }
            Some((name, item))
        })
        .collect();
    eligible.sort_by(|(a_name, a_item), (b_name, b_item)| {
        let blocks = |item: &LinkItem| {
            item.jir
                .body()
                .and_then(crate::jir::Body::as_fn)
                .map_or(0, |fn_body| fn_body.blocks.len())
        };
        blocks(b_item)
            .cmp(&blocks(a_item))
            .then_with(|| a_name.cmp(b_name))
    });
    let built = crate::par::map(&eligible, |&(name, item)| {
        // Phase A never prints, so the register names it would print are not needed here.
        let input = lower_input(name, item, ctx, LoweringPhase::BuildOnly)
            .expect("eligible item has JIR inputs");
        crate::lower::build_func(&input)
    });
    eligible
        .into_iter()
        .zip(built)
        .map(|((name, _), res)| (name.clone(), res))
        .collect()
}

fn opt_debug_func() -> Option<&'static str> {
    static FILTER: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    FILTER
        .get_or_init(|| crate::env::read_knob(crate::env::EnvKnob::OptDebugFunc))
        .as_deref()
}

fn repr_debug_solve() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::env::knob_enabled(crate::env::EnvKnob::ReprDebugSolve))
}

/// Shared immutable inputs for [`prepare_opt_func`].
struct OptFuncCx<'a> {
    opts: &'a Opts,
    bounds_facts: Option<&'a ProgramBoundsFacts>,
    effects: Option<&'a EffectsSummaries>,
}

/// Op-weighted cost heuristic for LPT work scheduling so giant low-block functions launch at t=0.
fn func_op_weight(func: &Func) -> usize {
    func.blocks.iter().map(|b| b.plain_ops.len() + 2).sum()
}

fn build_evicted_fn_header(
    fn_body: &crate::jir::FnBody,
    interns: Option<&crate::jir::Interns>,
    live_jir_fn_ids: &HashSet<crate::jir::semantic::ItemId>,
    live_jir_fn_names: &HashSet<&str>,
) -> crate::item::FnBodyHeader {
    let mut caller_location_tys = Vec::new();
    let mut has_host_block_or_extern = false;
    let mut boundary_call_tys = Vec::new();
    let mut boundary_host_helpers = Vec::new();
    let mut std_call_crates = Vec::new();
    for block in &fn_body.blocks {
        let crate::jir::semantic::Terminator::Call(call) = &block.terminator else {
            continue;
        };
        if let crate::jir::semantic::CallSemantic::Standard(op) = call.semantic {
            if let crate::jir::semantic::Callee::Direct(callee_ref) = &call.callee {
                let entry = (op, callee_ref.item.definition.crate_id);
                if !std_call_crates.contains(&entry) {
                    std_call_crates.push(entry);
                }
            }
        }
        if crate::link::emit::host_call_may_expose_box_sym(interns.map(|i| &i.types), call) {
            has_host_block_or_extern = true;
        }
        if let Some(interns) = interns {
            let types = &interns.types;
            if let crate::jir::semantic::Callee::Intrinsic { name, .. } = &call.callee {
                if interns.str(*name) == Some("caller_location") {
                    let loc_ty = crate::lower::js::value::pointee_of(types, call.destination.ty)
                        .unwrap_or(call.destination.ty);
                    caller_location_tys.push(types.peeled(loc_ty));
                }
            }
            let is_boundary_call =
                matches!(
                    call.semantic,
                    crate::jir::semantic::CallSemantic::Host(_)
                        | crate::jir::semantic::CallSemantic::RawParts
                ) || (matches!(
                    call.callee,
                    crate::jir::semantic::Callee::Foreign { .. }
                        | crate::jir::semantic::Callee::Runtime { .. }
                ) && !crate::plan::enum_repr::is_representation_opaque_runtime(
                    &call.callee,
                    interns,
                )) || match &call.callee {
                    crate::jir::semantic::Callee::Direct(target) => {
                        !live_jir_fn_ids.contains(&target.item)
                            && !interns
                                .str(target.link_name)
                                .is_some_and(|n| live_jir_fn_names.contains(n))
                    }
                    _ => false,
                };
            if is_boundary_call {
                for arg in &call.arguments {
                    boundary_call_tys.push(arg.ty);
                }
                boundary_call_tys.push(call.destination.ty);
                if let Some(host) = call.semantic.host_payload() {
                    for (_, helper) in host.helpers() {
                        boundary_host_helpers.push(helper.item);
                    }
                }
            }
        }
    }
    crate::item::FnBodyHeader {
        item: fn_body.item,
        semantic: fn_body.semantic,
        signature: fn_body.signature.clone(),
        caller_location_tys,
        has_host_block_or_extern,
        boundary_call_tys,
        boundary_host_helpers,
        std_call_crates,
    }
}

/// Evicts JIR-S `Body::Function` `locals`/`blocks` CFGs into compact `LinkJir::EvictedFn` headers
/// for every successfully built function with a backing `Object`, keeping `Static`/`Vtable` and
/// declined functions decoded. Skipped when `--js-opt-report` or `--jir-dump-conflicts` needs full
/// JIR-S bodies later in the link.
fn evict_phase_a_fn_bodies<S>(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    opts: &Opts,
) {
    if opts.optimization_report.is_some() || opts.jir_dump_conflicts.is_some() {
        return;
    }
    let mut live_jir_fn_ids: HashSet<crate::jir::semantic::ItemId> =
        HashSet::with_capacity(funcs.len());
    let mut live_jir_fn_names: HashSet<&str> = HashSet::with_capacity(funcs.len());
    for (name, res) in funcs {
        if let Ok(func) = res {
            live_jir_fn_ids.insert(func.item);
            live_jir_fn_names.insert(name.as_str());
        }
    }
    for (name, res) in funcs {
        if res.is_err() {
            continue;
        }
        if let Some(item) = table.get_mut(name) {
            item.jir.evict_fn_body(|fn_body, interns| {
                build_evicted_fn_header(fn_body, interns, &live_jir_fn_ids, &live_jir_fn_names)
            });
        }
    }
}

/// Re-decodes any [`crate::item::LinkJir::EvictedFn`] items in `names` back into full decoded
/// `Body::Function`s from backing `Object` section S3 (used only on rare Phase B1/C retries).
fn redecode_evicted_fn_bodies(
    table: &mut BTreeMap<JsName, LinkItem>,
    names: &[JsName],
) -> Vec<JsName> {
    let to_redecode: Vec<JsName> = names
        .iter()
        .filter(|name| {
            table
                .get(*name)
                .is_some_and(|item| item.jir.fn_header().is_some())
        })
        .cloned()
        .collect();
    if to_redecode.is_empty() {
        return Vec::new();
    }
    if crate::par::num_threads() > 1 && to_redecode.len() > 1 {
        let taken: Vec<(JsName, crate::item::LinkJir)> = to_redecode
            .iter()
            .filter_map(|name| {
                let item = table.get_mut(name)?;
                Some((name.clone(), std::mem::take(&mut item.jir)))
            })
            .collect();
        let restored = crate::par::map_owned(taken, |(name, mut jir)| {
            jir.ensure_decoded_fn()
                .expect("invariant: backing object S3 body remains available during lane retry");
            (name, jir)
        });
        for (name, jir) in restored {
            if let Some(item) = table.get_mut(&name) {
                item.jir = jir;
            }
        }
    } else {
        for name in &to_redecode {
            if let Some(item) = table.get_mut(name) {
                item.jir.ensure_decoded_fn().expect(
                    "invariant: backing object S3 body remains available during lane retry",
                );
            }
        }
    }
    to_redecode
}

/// Shared immutable inputs for Phase C [`lower_all`] / [`lower_all_streaming`].
struct LowerAllCx<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    names: &'a [JsName],
    ctx: &'a Ctx<'a>,
    plan: &'a AbiPlan,
    repr: &'a ReprOutcome,
    repr_body_overrides: Option<&'a BTreeMap<JsName, crate::plan::native_types::NativeBody>>,
    soa: &'a SoaPlan,
    pod_flat: &'a PodFlatPlan,
    flat_i64_array: &'a FlatI64ArrayPlan,
    fat_region: &'a InstalledFatRegion,
    effects: Option<&'a EffectsSummaries>,
    windowed_chunk_slice_params: &'a BTreeMap<JsName, u64>,
    has_int_to_ptr: bool,
    defined: &'a BTreeSet<JsName>,
    live: &'a BTreeSet<JsName>,
    fault: Option<&'a str>,
    bigints: Option<&'a crate::lower::bigint::BigIntNames>,
    vtable_pics: Option<&'a crate::lower::js::unsize::VtablePicIndex>,
}

/// Extracts `(param_count, peeled_non_receiver_arg_tys, peeled_non_zst_ret_ty)` from a vtable
/// method's JIR `Signature`, unpacking `"rust-call"` spread tuples when present.
fn unpack_vtable_pic_method_sig(
    sig: &mires_object::jir::semantic::Signature,
    types: &crate::jir::types::TypeTable,
) -> Option<(
    usize,
    Vec<crate::jir::types::TypeId>,
    Option<crate::jir::types::TypeId>,
)> {
    if sig.abi.caller_location || sig.arguments.is_empty() {
        return None;
    }
    let mut arg_tys = Vec::new();
    for (idx, &arg_ty) in sig.arguments.iter().enumerate().skip(1) {
        let is_spread = sig
            .abi
            .spread
            .is_some_and(|sp| sp.local.0 as usize == idx + 1);
        if is_spread {
            let sp = sig.abi.spread.expect("checked is_some_and");
            let peeled = types.peeled(arg_ty);
            let mires_object::jir::types::TypeKind::Tuple(elems) = &types.get(peeled)?.kind else {
                return None;
            };
            if elems.len() != usize::from(sp.arity) {
                return None;
            }
            for &elem in elems {
                arg_tys.push(types.peeled(elem));
            }
        } else {
            arg_tys.push(types.peeled(arg_ty));
        }
    }
    let ret_ty = (!types.is_zst(sig.result)).then(|| types.peeled(sig.result));
    Some((1 + arg_tys.len(), arg_tys, ret_ty))
}

/// Builds a deterministic signature-tagged guarded polymorphic inline cache index from live
/// decoded `ItemKind::Vtable` items.
pub(crate) fn build_vtable_pic_index(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> crate::lower::js::unsize::VtablePicIndex {
    use crate::lower::js::unsize::{
        VtablePicEntry, VtablePicIndex, VtablePicMethod, MAX_VIRTUAL_PIC_CANDIDATES,
    };
    use mires_object::jir::semantic::{DefinitionId, VtableMethod};

    let mut pics: VtablePicIndex = BTreeMap::new();
    let mut disqualified: BTreeSet<DefinitionId> = BTreeSet::new();
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Vtable {
            continue;
        }
        let (Some(vtable), Some(interns)) = (
            item.jir.body().and_then(|b| b.as_vtable()),
            item.jir.interns(),
        ) else {
            continue;
        };
        let Some(principal) = vtable.trait_ref else {
            continue;
        };
        if disqualified.contains(&principal) {
            continue;
        }
        let entry = pics.entry(principal).or_default();
        if entry.len() >= MAX_VIRTUAL_PIC_CANDIDATES {
            pics.remove(&principal);
            disqualified.insert(principal);
            continue;
        }
        let mut methods = BTreeMap::new();
        for (idx, method) in vtable.methods.iter().enumerate() {
            if let VtableMethod::Method(direct_ref) = method {
                let Some(fn_name) = interns.str(direct_ref.link_name) else {
                    continue;
                };
                if !live.contains(fn_name) {
                    continue;
                }
                let Some(fn_item) = table
                    .get(fn_name)
                    .filter(|f| f.kind == ItemKind::Fn && f.zombies.is_empty())
                else {
                    continue;
                };
                let (Some(fn_sig), Some(fn_interns)) =
                    (fn_item.jir.fn_signature(), fn_item.jir.interns())
                else {
                    continue;
                };
                let Some((param_count, arg_tys, ret_ty)) =
                    unpack_vtable_pic_method_sig(fn_sig, &fn_interns.types)
                else {
                    continue;
                };
                methods.insert(
                    3u32 + idx as u32,
                    VtablePicMethod {
                        name: fn_name.to_owned(),
                        param_count,
                        arg_tys,
                        ret_ty,
                    },
                );
            }
        }
        entry.push(VtablePicEntry {
            vtable: name.as_str().to_owned(),
            methods,
        });
    }
    pics.retain(|_, entries| entries.iter().any(|e| !e.methods.is_empty()));
    pics
}

/// On a failed proof, replay can recover the pre-pass IR. Preserve the failure
/// count so strict links still reject the result.
fn prepare_opt_func(
    name: &JsName,
    func: VerifiedFunc<AbiRewritten>,
    interns: &crate::jir::Interns,
    opt_cx: &OptFuncCx<'_>,
) -> Result<(VerifiedFunc<AbiRewritten>, OptStats, Option<String>), Decline> {
    let mut stats = OptStats::default();
    let saved = crate::opt::witness::enabled().then(|| func.clone());
    let outcome = crate::opt::pipeline::optimize_verified_with_facts_and_effects(
        func,
        &interns.types,
        interns,
        opt_cx.opts,
        opt_cx.bounds_facts,
        opt_cx.effects,
        &mut stats,
    );
    match outcome {
        Err(Decline::Proof(_)) if saved.is_some() => {
            let func = saved.expect("checked above");
            let recorded = stats.witnesses_recorded;
            let failed = stats.witnesses_failed.max(1);
            stats = OptStats {
                witnesses_recorded: recorded,
                witnesses_failed: failed,
                ..OptStats::default()
            };
            let alloc = opt_cx
                .opts
                .needs_lane_telemetry()
                .then(|| crate::analysis::alloc_sites::AllocSites::of(&func, interns).to_json());
            Ok((func, stats, alloc))
        }
        Err(decline) => {
            if opt_debug_func().is_some_and(|filter| name.as_str().contains(filter)) {
                eprintln!("opt-func: {} declined: {decline}", name.as_str());
            }
            Err(decline)
        }
        Ok(func) => {
            // The `MIRES_O_DEBUG_FUNC` precedent, after the per-item passes: the exact `Func`
            // the alloc analysis counts and the printer prints.
            if opt_debug_func().is_some_and(|filter| name.as_str().contains(filter)) {
                eprintln!("opt-func: {} = {:#?}", name.as_str(), func.as_func());
            }
            let alloc = opt_cx
                .opts
                .needs_lane_telemetry()
                .then(|| crate::analysis::alloc_sites::AllocSites::of(&func, interns).to_json());
            Ok((func, stats, alloc))
        }
    }
}

fn prepare_bstr_ascii(
    lcx: &LowerAllCx<'_>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    opt_cx: &OptFuncCx<'_>,
    prepared_meta: &mut BTreeMap<JsName, (OptStats, Option<String>)>,
) -> crate::analysis::ascii::AsciiFacts {
    let mut work: Vec<(JsName, VerifiedFunc<AbiRewritten>, &crate::jir::Interns)> = Vec::new();
    for name in lcx.names {
        if lcx.repr.bodies.contains_key(name)
            || lcx.fat_region.is_fat(name, lcx.ctx.fat_str, Some(lcx.plan))
        {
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
    let live_funcs: BTreeMap<JsName, &Func> = funcs
        .iter()
        .filter_map(|(name, res)| {
            if lcx.repr.bodies.contains_key(name)
                || lcx.fat_region.is_fat(name, lcx.ctx.fat_str, Some(lcx.plan))
            {
                return None;
            }
            res.as_ref().ok().map(|f| (name.clone(), f.as_func()))
        })
        .collect();
    let roots: BTreeSet<JsName> = lcx
        .ctx
        .opts
        .roots
        .iter()
        .map(|r| JsName::new(r.clone()))
        .collect();
    crate::analysis::ascii::compute(
        &live_funcs,
        lcx.table,
        lcx.repr,
        lcx.plan,
        &roots,
        lcx.defined,
        lcx.live,
    )
}

struct LowerWorkItem<'a> {
    idx: usize,
    name: &'a JsName,
    item: &'a LinkItem,
    func: Option<Result<VerifiedFunc<AbiRewritten>, Decline>>,
    prepared: Option<(OptStats, Option<String>)>,
    abi_plan: Option<&'a AbiPlan>,
    heap_override: Option<&'a HeapPlan>,
    windowed_override: Option<&'a BTreeMap<JsName, u64>>,
}

/// Computes whole-program ZST-erasure facts (`erased_cast_targets` + `non_arith_zst_erasers`)
/// across all live non-`repr.bodies` JIR functions, failing closed to `None` when unoptimized or
/// when any live non-JIR function is empty or calls `__rt.thin(`.
fn compute_program_erased_cast_facts(
    lcx: &LowerAllCx<'_>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
) -> Option<crate::lower::js::ptr::ErasedCastFacts> {
    if !lcx.ctx.opts.is_optimized() {
        return None;
    }
    let mut all_funcs: Vec<(&Func, &crate::jir::Interns)> = Vec::new();
    let mut allow_non_arith_zst = lcx.ctx.opts.is_optimized();
    for name in lcx.live {
        let Some(item) = lcx.table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Fn || lcx.repr.bodies.contains_key(name) {
            continue;
        }
        if let Some(Ok(func)) = funcs.get(name) {
            let interns = item.jir.interns()?;
            all_funcs.push((func.as_func(), interns));
        } else if item.js.is_empty() || item.js.contains("__rt.thin(") {
            return None;
        } else {
            allow_non_arith_zst = false;
        }
    }
    Some(crate::lower::js::ptr::compute_erased_cast_facts(
        &all_funcs,
        allow_non_arith_zst,
    ))
}

fn lower_one_item(
    lcx: &LowerAllCx<'_>,
    opt_cx: &OptFuncCx<'_>,
    ascii: Option<&crate::analysis::ascii::AsciiFacts>,
    readonly_callees: Option<&Arc<BTreeSet<JsName>>>,
    erased_cast_facts: Option<&crate::lower::js::ptr::ErasedCastFacts>,
    work: LowerWorkItem<'_>,
) -> (usize, Lowered, bool, bool) {
    let LowerWorkItem {
        idx,
        name,
        item,
        func,
        prepared,
        abi_plan,
        heap_override,
        windowed_override,
    } = work;
    let plan = abi_plan.unwrap_or(lcx.plan);
    let str_repr = lcx
        .fat_region
        .str_repr_for(name, lcx.ctx.fat_str, Some(plan));
    let is_fat = str_repr.is_fat();
    let plan_retargets = plan.call_retargets(name);
    let merged = lcx
        .fat_region
        .merged_retargets_for(str_repr, plan_retargets);
    let retargets = merged.as_ref().unwrap_or(plan_retargets);
    let mut input = lower_input_with_retargets(
        name,
        item,
        lcx.ctx,
        LoweringPhase::Final {
            abi: Some(ActiveAbi::new(plan)),
            bigints: lcx.bigints,
        },
        retargets,
    )
    .expect("pre-filtered item has JIR inputs");
    if let Some(heap) = heap_override {
        input.heap = Some(heap);
    }
    input.str_repr = str_repr;
    input.vtables = lcx.fat_region.vtables_for(is_fat, lcx.ctx.vtables);
    input.nested_clone.map = lcx.repr.has_native_map();
    input.nested_clone.rc_cell = lcx.repr.has_rc_cell();
    crate::profile::bump(crate::profile::Counter::LowerFinal);
    let mut stats = OptStats::default();
    let mut alloc = None;
    let mut ast_verified = false;
    let mut result = match lcx
        .repr_body_overrides
        .and_then(|m| m.get(name))
        .or_else(|| lcx.repr.bodies.get(name))
    {
        // A committed standard-operation item: the registry's native body replaces the `Func`
        // whole.
        Some(body) => Ok(native_body_item(
            name,
            body,
            (!lcx.ctx.opts.is_optimized())
                .then_some(lcx.bigints)
                .flatten(),
        )),
        None => match func {
            // A `static` or a vtable: no `Func`, no passes, lowered from its own tree.
            None => lower_item_with_plans(&input, Some(lcx.pod_flat), Some(lcx.flat_i64_array))
                .map(|out| {
                    ast_verified = out.ast_verified;
                    out.item
                }),
            Some(Err(decline)) => Err(decline),
            Some(Ok(func)) => {
                let prepared = match prepared {
                    Some((opt_stats, opt_alloc)) => Ok((func, opt_stats, opt_alloc)),
                    None => prepare_opt_func(name, func, input.interns, opt_cx),
                };
                match prepared {
                    Err(decline) => Err(decline),
                    Ok((func, opt_stats, opt_alloc)) => {
                        stats = opt_stats;
                        alloc = opt_alloc;
                        let skip_soa = input.heap.is_some_and(|h| h.skips_hook(Some(item)));
                        crate::lower::js::function::lower_func_with_flat_and_erased_facts(
                            &input,
                            &func,
                            crate::lower::LowerPassPlans {
                                ascii: (!is_fat).then(|| ascii.map(|a| a.for_item(name))).flatten(),
                                soa: (!skip_soa).then_some(lcx.soa),
                                pod_flat: Some(lcx.pod_flat),
                                rc_cell_ops: (!lcx.repr.rc_cell_ops.is_empty())
                                    .then_some(&lcx.repr.rc_cell_ops),
                                map_inline_ops: (!lcx.repr.map_inline_ops.is_empty())
                                    .then_some(&lcx.repr.map_inline_ops),
                                native_map_iters: (!lcx.repr.committed_iter_types.is_empty())
                                    .then_some(&lcx.repr.committed_iter_types),
                                windowed_chunk_slice_params: Some(
                                    windowed_override.unwrap_or(lcx.windowed_chunk_slice_params),
                                ),
                                has_int_to_ptr: lcx.has_int_to_ptr,
                                readonly_callees,
                                vtable_pics: (!is_fat).then_some(lcx.vtable_pics).flatten(),
                                bounds_facts: opt_cx.bounds_facts,
                                origin_object: item.jir.object().map(Arc::as_ref),
                            },
                            Some(lcx.flat_i64_array),
                            erased_cast_facts,
                        )
                        .map(|out| {
                            ast_verified = out.ast_verified;
                            out.item
                        })
                    }
                }
            }
        },
    };
    if let Err(decline) = &result {
        if opt_debug_func().is_some_and(|filter| name.as_str().contains(filter)) {
            eprintln!("opt-func: {} declined: {decline}", name.as_str());
        }
    }
    let touched = plan.touches(name) || lcx.repr.touched.contains(name);
    if touched && lcx.fault.is_some_and(|item| name.as_str().contains(item)) {
        result = Err(Decline::Lower(LowerDecline::Other {
            op: OpClass::Region,
            detail: "MIRES_JIR_ABI_FAULT".to_owned(),
        }));
    }
    if touched && repr_debug_solve() {
        if let Err(decline) = &result {
            eprintln!("lane-retry: `{}` declined: {decline:?}", name.as_str());
        }
    }
    let skip_soa = input.heap.is_some_and(|h| h.skips_hook(Some(item)));
    let soa_touched = !skip_soa && !lcx.soa.is_empty() && lcx.soa.item_may_touch_soa(item);
    let pod_flat_touched = !lcx.pod_flat.is_empty();
    let flat_i64_touched = !lcx.flat_i64_array.is_empty();
    let str_plan_touched =
        lcx.fat_region.is_enabled() || input.heap.is_some_and(|h| h.utf16_str_enabled);
    let item_retry =
        (touched || soa_touched || pod_flat_touched || flat_i64_touched || str_plan_touched)
            && match &result {
                Err(_) => true,
                Ok(lowering) => refusal(
                    item,
                    lowering,
                    &refs_of(&lowering.decl, name),
                    lcx.defined,
                    lcx.live,
                )
                .is_err(),
            };
    (
        idx,
        (name.clone(), result, stats, alloc),
        ast_verified,
        item_retry,
    )
}

/// Computes the set of functions sitting on any direct-call cycle (self-recursive or mutually
/// recursive SCC) directly from the post-ABI JIR-R call graph + `repr.bodies` using an iterative
/// Tarjan SCC walk, avoiding a post-lowering JS-AST scan across all 15k+ items.
fn compute_recursive_function_names_jir(
    lcx: &LowerAllCx<'_>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
) -> BTreeSet<JsName> {
    let mut node_names: Vec<&JsName> = Vec::with_capacity(lcx.names.len());
    let mut name_to_idx: BTreeMap<&str, usize> = BTreeMap::new();
    for name in lcx.names {
        if funcs.get(name).is_some_and(Result::is_ok) || lcx.repr.bodies.contains_key(name) {
            let idx = node_names.len();
            node_names.push(name);
            name_to_idx.insert(name.as_str(), idx);
        }
    }
    let n = node_names.len();
    if n == 0 {
        return BTreeSet::new();
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (caller_idx, &caller_name) in node_names.iter().enumerate() {
        if let Some(native_body) = lcx.repr.bodies.get(caller_name) {
            for stmt in &native_body.statements {
                jsast::visit_idents(stmt, &mut |ident| {
                    if let Some(&callee_idx) = name_to_idx.get(ident) {
                        adj[caller_idx].push(callee_idx);
                    }
                });
            }
            continue;
        }
        let Some(Ok(func)) = funcs.get(caller_name) else {
            continue;
        };
        let Some(interns) = lcx.table.get(caller_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let str_repr = lcx
            .fat_region
            .str_repr_for(caller_name, lcx.ctx.fat_str, Some(lcx.plan));
        let plan_retargets = lcx.plan.call_retargets(caller_name);
        let merged = lcx
            .fat_region
            .merged_retargets_for(str_repr, plan_retargets);
        let retargets = merged.as_ref().unwrap_or(plan_retargets);
        let mut record_callee = |callee: &RCallee| {
            let RCallee::Direct { item, link_name } = callee else {
                return;
            };
            let target_str = retargets
                .get(item)
                .map(JsName::as_str)
                .or_else(|| lcx.ctx.items.get(item).map(|e| e.name.as_str()))
                .or_else(|| interns.str(*link_name));
            if let Some(callee_idx) = target_str.and_then(|s| name_to_idx.get(s).copied()) {
                adj[caller_idx].push(callee_idx);
            }
        };
        for block in &func.blocks {
            // `all_ops()` yields both plain ops and the embedded `RTerm::Invoke` op.
            for op in block.all_ops() {
                if let mires_jir_ssa::repr::OpKind::Call { callee, .. } = &op.kind {
                    record_callee(callee);
                }
            }
        }
    }
    for edges in &mut adj {
        edges.sort_unstable();
        edges.dedup();
    }

    // Iterative Tarjan SCC.
    const UNVISITED: u32 = u32::MAX;
    let mut index_of = vec![UNVISITED; n];
    let mut lowlink = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut next_index = 0u32;
    let mut recursive = BTreeSet::new();
    let mut call_stack: Vec<(usize, usize)> = Vec::new();

    for start in 0..n {
        if index_of[start] != UNVISITED {
            continue;
        }
        index_of[start] = next_index;
        lowlink[start] = next_index;
        next_index += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        call_stack.push((start, 0));

        while let Some((v, edge_pos)) = call_stack.last_mut() {
            let v = *v;
            if *edge_pos < adj[v].len() {
                let w = adj[v][*edge_pos];
                *edge_pos += 1;
                if index_of[w] == UNVISITED {
                    index_of[w] = next_index;
                    lowlink[w] = next_index;
                    next_index += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(index_of[w]);
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v]);
                }
                if lowlink[v] == index_of[v] {
                    let mut scc = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        scc.push(w);
                        if w == v {
                            break;
                        }
                    }
                    let is_cycle = scc.len() > 1 || adj[v].binary_search(&v).is_ok();
                    if is_cycle {
                        for idx in scc {
                            recursive.insert(node_names[idx].clone());
                        }
                    }
                }
            }
        }
    }
    recursive
}

fn build_readonly_callees(lcx: &LowerAllCx<'_>) -> Option<Arc<BTreeSet<JsName>>> {
    lcx.effects.map(|effects| {
        let mut set = BTreeSet::new();
        for (name, state) in effects.iter() {
            if state
                .usable()
                .is_some_and(|summary| summary.purity != crate::analysis::effects::Purity::Effect)
                && !lcx.repr.bodies.contains_key(name)
                && !lcx.repr.touched.contains(name)
            {
                set.insert(name.clone());
            }
        }
        for (clone, source) in lcx.plan.clones() {
            if set.contains(source) {
                set.insert(clone.clone());
            }
        }
        Arc::new(set)
    })
}

/// Phase C (batch mode for partitioned baseline fallback): optimize and print each item.
fn lower_all(
    lcx: &LowerAllCx<'_>,
    mut funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
) -> (Vec<Lowered>, Vec<bool>, bool) {
    let bounds_facts = lcx.ctx.opts.is_optimized().then(|| {
        crate::analysis::arena::analyze(
            lcx.table,
            &funcs,
            &lcx.repr.bodies,
            lcx.live,
            lcx.ctx.opts,
            lcx.ctx.heap,
        )
    });
    let opt_cx = OptFuncCx {
        opts: lcx.ctx.opts,
        bounds_facts: bounds_facts.as_ref(),
        effects: lcx.effects,
    };
    let mut prepared_meta: BTreeMap<JsName, (OptStats, Option<String>)> = BTreeMap::new();
    let ascii = (lcx.ctx.opts.is_optimized() && (!lcx.ctx.fat_str || lcx.fat_region.is_enabled()))
        .then(|| prepare_bstr_ascii(lcx, &mut funcs, &opt_cx, &mut prepared_meta));
    let post_dce_out = lcx.ctx.opts.is_optimized().then(|| {
        crate::profile::time("lane.C.post_dce", || {
            let can_use_native_string = |name: &JsName| {
                lcx.ctx.heap.native_string_enabled
                    && !lcx
                        .fat_region
                        .str_repr_for(name, lcx.ctx.fat_str, Some(lcx.plan))
                        .is_fat()
            };
            optimize_whole_program_post_dce(
                lcx.table,
                lcx.live,
                &mut funcs,
                lcx.ctx.items,
                lcx.repr,
                lcx.fat_region,
                lcx.ctx.fat_str,
                lcx.ctx.opts,
                &can_use_native_string,
            )
        })
    });
    let effective_ctx = post_dce_out
        .as_ref()
        .and_then(|o| o.updated_items.as_ref())
        .map(|items| Ctx { items, ..*lcx.ctx });
    let repr_overrides = post_dce_out
        .as_ref()
        .and_then(|o| o.updated_repr_bodies.as_ref());
    let effective_lcx = (effective_ctx.is_some() || repr_overrides.is_some()).then(|| LowerAllCx {
        ctx: effective_ctx.as_ref().unwrap_or(lcx.ctx),
        repr_body_overrides: repr_overrides,
        ..*lcx
    });
    let lcx = effective_lcx.as_ref().unwrap_or(lcx);

    let erased_cast_facts = crate::profile::time("lane.C.erased_cast_facts", || {
        compute_program_erased_cast_facts(lcx, &funcs)
    });

    let mut work: Vec<LowerWorkItem<'_>> = Vec::with_capacity(lcx.names.len());
    for name in lcx.names {
        let Some(item) = lcx.table.get(name) else {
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
        let idx = work.len();
        work.push(LowerWorkItem {
            idx,
            name,
            item,
            func,
            prepared,
            abi_plan: None,
            heap_override: None,
            windowed_override: None,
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
        weight(b).cmp(&weight(a)).then_with(|| a.name.cmp(b.name))
    });
    let readonly_callees = build_readonly_callees(lcx);
    let results = crate::par::map_owned(work, |item_work| {
        lower_one_item(
            lcx,
            &opt_cx,
            ascii.as_ref(),
            readonly_callees.as_ref(),
            erased_cast_facts.as_ref(),
            item_work,
        )
    });

    let mut ordered: Vec<Option<(Lowered, bool)>> = (0..total).map(|_| None).collect();
    let mut retry = false;
    for (idx, entry, ast_verified, item_retry) in results {
        retry |= item_retry;
        ordered[idx] = Some((entry, ast_verified));
    }
    let mut lowered = Vec::with_capacity(total);
    let mut ast_verified_flags = Vec::with_capacity(total);
    for slot in ordered {
        let (entry, verified) = slot.expect("every lowered item populated");
        lowered.push(entry);
        ast_verified_flags.push(verified);
    }
    (lowered, ast_verified_flags, retry)
}

fn absorb_const_into_fat_str_opt(decl: &jsast::Stmt, fat_str_opt: &mut FatStrOptCtx) {
    if let jsast::Stmt::Const(name, jsast::Expr::Call(callee, args)) = decl {
        if args.len() == 1
            && matches!(
                callee.as_ref(),
                jsast::Expr::Member(obj, member)
                    if member == "bstr_bytes"
                        && matches!(obj.as_ref(), jsast::Expr::Ident(id) if id == "__rt")
            )
        {
            if let jsast::ArgOrElem::Value(jsast::Expr::Str(encoded)) = &args[0] {
                fat_str_opt
                    .const_bytes
                    .insert(name.clone(), encoded.clone());
            }
        }
    }
}

/// Pipelined Phase C → Stage 7 streaming lowering: lowers non-`Fn` items (`Static`/`Vtable`) in a
/// fast pre-wave so `fat_str_opt.const_bytes` is finalized, precomputes recursive functions from
/// JIR-R, then lowers functions in op-weighted order — running `prepare_apply` immediately inside
/// each worker and dropping the `jsast::Stmt` AST for every function proven hoist-free by
/// `hoist_consts::prescan_item_for_hoist_consts`.
fn lower_all_streaming(
    lcx: &LowerAllCx<'_>,
    fat_str_opt_base: &FatStrOptCtx,
    plain_box_only: bool,
    mut funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
) -> (
    Vec<crate::link::hoist_consts::SparseLoweredRow>,
    Vec<PipelinedItem>,
    Option<BTreeSet<JsName>>,
    bool,
) {
    use crate::link::hoist_consts::SparseLoweredRow;

    let opts = lcx.ctx.opts;
    let fat_str = lcx.ctx.fat_str;
    let bounds_facts = opts.is_optimized().then(|| {
        crate::analysis::arena::analyze(
            lcx.table,
            &funcs,
            &lcx.repr.bodies,
            lcx.live,
            opts,
            lcx.ctx.heap,
        )
    });
    let opt_cx = OptFuncCx {
        opts,
        bounds_facts: bounds_facts.as_ref(),
        effects: lcx.effects,
    };
    let mut prepared_meta: BTreeMap<JsName, (OptStats, Option<String>)> = BTreeMap::new();
    let ascii = (opts.is_optimized() && (!fat_str || lcx.fat_region.is_enabled()))
        .then(|| prepare_bstr_ascii(lcx, &mut funcs, &opt_cx, &mut prepared_meta));
    let post_dce_out = opts.is_optimized().then(|| {
        crate::profile::time("lane.C.post_dce", || {
            let can_use_native_string = |name: &JsName| {
                lcx.ctx.heap.native_string_enabled
                    && !lcx
                        .fat_region
                        .str_repr_for(name, fat_str, Some(lcx.plan))
                        .is_fat()
            };
            optimize_whole_program_post_dce(
                lcx.table,
                lcx.live,
                &mut funcs,
                lcx.ctx.items,
                lcx.repr,
                lcx.fat_region,
                fat_str,
                opts,
                &can_use_native_string,
            )
        })
    });
    let effective_ctx = post_dce_out
        .as_ref()
        .and_then(|o| o.updated_items.as_ref())
        .map(|items| Ctx { items, ..*lcx.ctx });
    let repr_overrides = post_dce_out
        .as_ref()
        .and_then(|o| o.updated_repr_bodies.as_ref());
    let effective_lcx = (effective_ctx.is_some() || repr_overrides.is_some()).then(|| LowerAllCx {
        ctx: effective_ctx.as_ref().unwrap_or(lcx.ctx),
        repr_body_overrides: repr_overrides,
        ..*lcx
    });
    let lcx = effective_lcx.as_ref().unwrap_or(lcx);

    let erased_cast_facts = crate::profile::time("lane.C.erased_cast_facts", || {
        compute_program_erased_cast_facts(lcx, &funcs)
    });

    let passes = PassConfig::from_opts(opts);
    let run_bstr_opt = passes.bstr_opt();
    let run_post_opt = passes.post_opt();
    let is_size_mode = opts.profile == Some(crate::opts::Profile::ReleaseSize);
    let recursive_fns = (!is_size_mode && run_post_opt && opts.is_optimized()).then(|| {
        crate::profile::time("lane.C.recursive_fns_jir", || {
            compute_recursive_function_names_jir(lcx, &funcs)
        })
    });

    let mut non_fn_work: Vec<LowerWorkItem<'_>> = Vec::new();
    let mut fn_work: Vec<LowerWorkItem<'_>> = Vec::with_capacity(lcx.names.len());
    let mut total = 0usize;
    for name in lcx.names {
        let Some(item) = lcx.table.get(name) else {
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
        let idx = total;
        total += 1;
        let is_non_fn = func.is_none() && !lcx.repr.bodies.contains_key(name);
        let work_item = LowerWorkItem {
            idx,
            name,
            item,
            func,
            prepared,
            abi_plan: None,
            heap_override: None,
            windowed_override: None,
        };
        if is_non_fn {
            non_fn_work.push(work_item);
        } else {
            fn_work.push(work_item);
        }
    }
    drop(funcs);
    drop(prepared_meta);

    let readonly_callees = build_readonly_callees(lcx);

    // Pre-wave: lower `Static` and `Vtable` items first (always `Retained`) so
    // `fat_str_opt.const_bytes` is populated before streaming function workers launch.
    let pre_wave_results = crate::par::map_owned(non_fn_work, |item_work| {
        lower_one_item(
            lcx,
            &opt_cx,
            ascii.as_ref(),
            readonly_callees.as_ref(),
            erased_cast_facts.as_ref(),
            item_work,
        )
    });

    let mut stream_fat_str_opt = fat_str_opt_base.clone();

    let mut ordered_sparse: Vec<Option<SparseLoweredRow>> = (0..total).map(|_| None).collect();
    let mut ordered_pipe: Vec<Option<PipelinedItem>> = (0..total).map(|_| None).collect();
    let mut retry = false;

    for (idx, entry, ast_verified, item_retry) in pre_wave_results {
        retry |= item_retry;
        if let Ok(item) = &entry.1 {
            if run_bstr_opt && fat_str && opts.is_optimized() {
                absorb_const_into_fat_str_opt(&item.decl, &mut stream_fat_str_opt);
            }
            ordered_sparse[idx] = Some(SparseLoweredRow::Retained(Box::new(entry)));
            ordered_pipe[idx] = Some(PipelinedItem::Retained { ast_verified });
        } else {
            let (name, res, stats, alloc) = entry;
            let Err(decline) = res else {
                unreachable!("checked Err branch above");
            };
            ordered_sparse[idx] = Some(SparseLoweredRow::Declined);
            ordered_pipe[idx] = Some(PipelinedItem::Declined {
                name,
                decline,
                stats,
                alloc,
            });
        }
    }

    // Main wave: op-weighted LPT scheduling for functions, streaming hoist-free items straight
    // through `prepare_apply` and dropping their `jsast::Stmt` ASTs inside each worker.
    fn_work.sort_by(|a, b| {
        let weight = |w: &LowerWorkItem<'_>| {
            w.func
                .as_ref()
                .and_then(|res| res.as_ref().ok())
                .map_or(0, |f| func_op_weight(f.as_func()))
        };
        weight(b).cmp(&weight(a)).then_with(|| a.name.cmp(b.name))
    });

    let verify_cfg = crate::opt::witness::enabled().then(|| {
        let mut known_globals: BTreeSet<&str> = lcx.defined.iter().map(JsName::as_str).collect();
        for spill in lcx.plan.spill_names() {
            known_globals.insert(spill.as_str());
        }
        let sentinel_err = lcx.plan.sentinel_err_name().map(JsName::as_str);
        if let Some(se) = sentinel_err {
            known_globals.insert(se);
        }
        crate::lower::js::verify_ast::VerifyConfig {
            spills: lcx.plan.spill_names(),
            spills_exact: true,
            sentinel_err,
            known_globals,
        }
    });
    let apply_ctx = ApplyCtx {
        defined: lcx.defined,
        live: lcx.live,
        opts,
        fat_str_opt: &stream_fat_str_opt,
        plain_box_only,
        verify_cfg: verify_cfg.as_ref(),
    };
    let needs_telemetry = opts.needs_lane_telemetry();
    let hoist_enabled = passes.hoist_consts();

    let fn_results = crate::par::map_owned(fn_work, |item_work| {
        stream_or_retain_fn_item(
            lcx,
            &opt_cx,
            ascii.as_ref(),
            readonly_callees.as_ref(),
            erased_cast_facts.as_ref(),
            &apply_ctx,
            recursive_fns.as_ref(),
            needs_telemetry,
            hoist_enabled,
            item_work,
        )
    });

    for (idx, sparse_row, pipe_slot, item_retry) in fn_results {
        retry |= item_retry;
        ordered_sparse[idx] = Some(sparse_row);
        ordered_pipe[idx] = Some(pipe_slot);
    }

    let sparse_rows = ordered_sparse
        .into_iter()
        .map(|slot| slot.expect("every sparse row populated"))
        .collect();
    let pipelined = ordered_pipe
        .into_iter()
        .map(|slot| slot.expect("every pipelined slot populated"))
        .collect();
    (sparse_rows, pipelined, recursive_fns, retry)
}

#[expect(
    clippy::too_many_arguments,
    reason = "worker step for pipelined Stage 5 lowering coordinates per-program analysis snapshots and streaming apply context"
)]
fn stream_or_retain_fn_item(
    lcx: &LowerAllCx<'_>,
    opt_cx: &OptFuncCx<'_>,
    ascii: Option<&crate::analysis::ascii::AsciiFacts>,
    readonly_callees: Option<&Arc<BTreeSet<JsName>>>,
    erased_cast_facts: Option<&crate::lower::js::ptr::ErasedCastFacts>,
    apply_ctx: &ApplyCtx<'_>,
    recursive_fns: Option<&BTreeSet<JsName>>,
    needs_telemetry: bool,
    hoist_enabled: bool,
    item_work: LowerWorkItem<'_>,
) -> (
    usize,
    crate::link::hoist_consts::SparseLoweredRow,
    PipelinedItem,
    bool,
) {
    use crate::link::hoist_consts::{
        prescan_item_for_hoist_consts, HoistPreScan, SparseLoweredRow,
    };

    let opts = lcx.ctx.opts;
    let fat_str = lcx.ctx.fat_str;
    let link_item = item_work.item;
    let (idx, entry, ast_verified, item_retry) = lower_one_item(
        lcx,
        opt_cx,
        ascii,
        readonly_callees,
        erased_cast_facts,
        item_work,
    );
    if item_retry {
        let (name, res, stats, alloc) = entry;
        return match res {
            Ok(lowering) => (
                idx,
                SparseLoweredRow::Retained(Box::new((name, Ok(lowering), stats, alloc))),
                PipelinedItem::Retained { ast_verified },
                true,
            ),
            Err(decline) => (
                idx,
                SparseLoweredRow::Declined,
                PipelinedItem::Declined {
                    name,
                    decline,
                    stats,
                    alloc,
                },
                true,
            ),
        };
    }
    let (name, res, stats, alloc) = entry;
    match res {
        Err(decline) => (
            idx,
            SparseLoweredRow::Declined,
            PipelinedItem::Declined {
                name,
                decline,
                stats,
                alloc,
            },
            false,
        ),
        Ok(lowered_item) => {
            // Any non-function decl, item with hoisted consts / pre-hoisted ES2018 BigInts,
            // or item referencing Stage-6-materialized spill registers or unregistered clone
            // helpers stays Retained so Stage 6 registers those bindings before `prepare_apply`.
            let clone_prefix = crate::lower::js::value::LARGE_ENUM_CLONE_PREFIX;
            let has_unregistered_clone_helper = lowered_item
                .refs
                .range::<str, _>(str_range_from(clone_prefix))
                .take_while(|r| r.as_str().starts_with(clone_prefix))
                .any(|r| !lcx.defined.contains(r));
            let references_abi_spill = lcx
                .plan
                .spill_names()
                .iter()
                .any(|spill| lowered_item.refs.contains(spill));
            let prescan = if !matches!(lowered_item.decl, jsast::Stmt::FunctionDecl { .. })
                || !lowered_item.hoisted_consts.is_empty()
                || !lowered_item.bigints.is_empty()
                || has_unregistered_clone_helper
                || references_abi_spill
            {
                HoistPreScan::Retain
            } else {
                prescan_item_for_hoist_consts(
                    &name,
                    &lowered_item.decl,
                    &lowered_item.refs,
                    false,
                    lcx.table,
                    opts,
                    fat_str,
                )
            };
            match prescan {
                HoistPreScan::Retain => (
                    idx,
                    SparseLoweredRow::Retained(Box::new((name, Ok(lowered_item), stats, alloc))),
                    PipelinedItem::Retained { ast_verified },
                    false,
                ),
                HoistPreScan::Skip(facts) => {
                    let has_dts = lowered_item.dts.is_some();
                    let js_alloc_json = needs_telemetry.then(|| {
                        crate::analysis::js_alloc::JsAllocSites::of_with_origins(
                            &lowered_item.decl,
                            &lowered_item.js_alloc_origins,
                        )
                        .to_json()
                    });
                    let is_recursive = recursive_fns.is_some_and(|set| set.contains(&name));
                    let item_fat = lcx.fat_region.is_fat(&name, fat_str, Some(lcx.plan));
                    let action = match prepare_apply(
                        link_item,
                        lowered_item,
                        apply_ctx,
                        ApplyFlags {
                            fat_str: item_fat,
                            is_recursive,
                            ast_verified,
                            hoist_touched: false,
                        },
                    ) {
                        Ok(ready) => CommitAction::Applied(Box::new(ready)),
                        Err((message, decline)) => CommitAction::Refused { message, decline },
                    };
                    let stub = SparseLoweredRow::Streamed {
                        name: name.clone(),
                        has_dts,
                    };
                    let commit = PreparedCommit {
                        name,
                        stats,
                        alloc,
                        js_alloc_json,
                        action,
                    };
                    (
                        idx,
                        stub,
                        PipelinedItem::Streamed {
                            commit,
                            facts: hoist_enabled.then_some(facts),
                        },
                        false,
                    )
                }
            }
        }
    }
}

/// The [`LoweredItem`] of one committed standard-operation body: the registry's statements as a
/// function declaration, its BigInt constants hoisted as `js::function::finish` hoists them, its
/// refs exactly as `finish` reports them (the driver demands equality with the declaration's own
/// identifiers).
fn native_body_item(
    name: &JsName,
    body: &NativeBody,
    bigint_names: Option<&crate::lower::bigint::BigIntNames>,
) -> LoweredItem {
    let mut decl = jsast::function(
        name.as_str().to_owned(),
        body.parameters.clone(),
        body.statements.clone(),
    );
    let mut bigints = BTreeSet::new();
    if let Some(names) = bigint_names {
        crate::lower::bigint::hoist(&mut decl, names, &mut bigints);
    }
    let refs = refs_of(&decl, name);
    LoweredItem {
        decl,
        refs,
        names: Vec::new(),
        loc: None,
        dts: None,
        zombies: Vec::new(),
        js_alloc_origins: Vec::new(),
        bigints,
        hoisted_consts: BTreeMap::new(),
    }
}

/// Release-mode fixtures inject a lowering decline to exercise the ordinary retry path.
fn abi_fault() -> Option<String> {
    crate::env::read_knob(crate::env::EnvKnob::JirAbiFault).filter(|item| !item.is_empty())
}

fn str_range_from(prefix: &str) -> (Bound<&str>, Bound<&str>) {
    (Bound::Included(prefix), Bound::Unbounded)
}

fn collect_missing_enum_clone_refs_sparse(
    sparse_rows: &[crate::link::hoist_consts::SparseLoweredRow],
    pipelined: &[PipelinedItem],
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeSet<JsName> {
    use crate::link::hoist_consts::SparseLoweredRow;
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
    for (row, slot) in sparse_rows.iter().zip(pipelined.iter()) {
        match (row, slot) {
            (SparseLoweredRow::Retained(entry), _) => {
                if let Ok(lowering) = &entry.1 {
                    scan_refs(&lowering.refs);
                }
            }
            (SparseLoweredRow::Streamed { .. }, PipelinedItem::Streamed { commit, .. }) => {
                if let CommitAction::Applied(ready) = &commit.action {
                    scan_refs(&ready.refs);
                }
            }
            _ => {}
        }
    }
    out
}

/// Collects only missing `$__mires_clone_*` helper references emitted by `lowered` (not already
/// defined in `table`), avoiding full-table `item.refs` and `table.keys()` clones on warm edits.
fn collect_missing_enum_clone_refs(
    lowered: &[Lowered],
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeSet<JsName> {
    let prefix = crate::lower::js::value::LARGE_ENUM_CLONE_PREFIX;
    let mut out = BTreeSet::new();
    for (_, res, _, _) in lowered {
        let Ok(lowering) = res else { continue };
        if lowering.refs.is_empty() {
            continue;
        }
        for r in lowering
            .refs
            .range::<str, _>(str_range_from(prefix))
            .take_while(|r| r.as_str().starts_with(prefix))
        {
            if !out.contains(r) && !table.contains_key(r) {
                out.insert(r.clone());
            }
        }
    }
    out
}

const SCOPED_INDEX_MIN_TABLE: usize = 1_024;

fn use_scoped_indexes(table_len: usize, work_len: usize) -> bool {
    table_len > SCOPED_INDEX_MIN_TABLE && work_len.saturating_mul(8) < table_len
}

#[derive(Default)]
struct BodyIndexNeeds<'a> {
    item_ids: BTreeSet<mires_object::jir::semantic::ItemId>,
    direct_link_names: BTreeSet<&'a str>,
    needs_vtable: bool,
    needs_drop_glue: bool,
}

fn record_direct_ref<'a>(
    direct: mires_object::jir::semantic::DirectItemRef,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    needs.item_ids.insert(direct.item);
    if let Some(link_name) = interns.and_then(|i| i.str(direct.link_name)) {
        needs.direct_link_names.insert(link_name);
    }
}

fn record_fn_or_closure_ty<'a>(
    interns: &'a mires_object::jir::interns::Interns,
    ty: mires_object::jir::types::TypeId,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::ItemId;
    use mires_object::jir::types::TypeKind;
    let peeled = interns.types.peeled(ty);
    for candidate_ty in [ty, peeled] {
        let Some(desc) = interns.types.get(candidate_ty) else {
            continue;
        };
        match &desc.kind {
            TypeKind::Closure {
                def,
                fn_pointer_shim,
                ..
            } => {
                needs.item_ids.insert(ItemId {
                    definition: *def,
                    instantiation: candidate_ty.0,
                });
                if let Some(shim) = fn_pointer_shim {
                    record_direct_ref(*shim, Some(interns), needs);
                }
            }
            TypeKind::FnDef { def, instance, .. } => {
                needs.item_ids.insert(ItemId {
                    definition: *def,
                    instantiation: candidate_ty.0,
                });
                if let Some(direct) = instance {
                    record_direct_ref(*direct, Some(interns), needs);
                }
            }
            _ => {}
        }
    }
}

fn collect_global_ref_needs<'a>(
    target: &mires_object::jir::semantic::GlobalReference,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::GlobalReference;
    match target {
        GlobalReference::Function(direct) => record_direct_ref(*direct, interns, needs),
        GlobalReference::Static(_) | GlobalReference::Type(_) => {}
    }
}

fn collect_const_tree_needs<'a>(
    root: &mires_object::jir::semantic::ConstTree,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::ConstTree;
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. } => {}
            ConstTree::Global { target, offset: _ } => {
                collect_global_ref_needs(target, interns, needs);
            }
            ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
                stack.push(inner);
            }
            ConstTree::Aggregate(items)
            | ConstTree::Slice(items)
            | ConstTree::ConstSlot {
                elements: items, ..
            } => {
                stack.extend(items.iter());
            }
            ConstTree::Variant { variant: _, fields } => {
                stack.extend(fields.iter());
            }
        }
    }
}

fn collect_operand_needs<'a>(
    op: &mires_object::jir::semantic::Operand,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::{Constant, OperandKind};
    match &op.kind {
        OperandKind::Copy(_) | OperandKind::Move(_) | OperandKind::RuntimeCheck(_) => {}
        OperandKind::Constant(constant) => match constant {
            Constant::ZeroSized | Constant::Scalar { .. } | Constant::String(_) => {}
            Constant::Pointer { target, offset: _ } => {
                collect_global_ref_needs(target, interns, needs);
            }
            Constant::Memory(tree) => collect_const_tree_needs(tree, interns, needs),
        },
    }
}

fn collect_rvalue_needs<'a>(
    value: &mires_object::jir::semantic::Rvalue,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::{CastKind, Rvalue};
    match value {
        Rvalue::Use(op)
        | Rvalue::Repeat { value: op, .. }
        | Rvalue::Unary { value: op, .. }
        | Rvalue::WrapUnsafeBinder(op) => collect_operand_needs(op, interns, needs),
        Rvalue::Cast {
            kind,
            value,
            result: _,
        } => {
            if matches!(kind, CastKind::PointerCoercion) {
                needs.needs_vtable = true;
            }
            collect_operand_needs(value, interns, needs);
        }
        Rvalue::Binary { op: _, left, right } => {
            collect_operand_needs(left, interns, needs);
            collect_operand_needs(right, interns, needs);
        }
        Rvalue::Aggregate {
            kind: _,
            result: _,
            operands,
        } => {
            for op in operands {
                collect_operand_needs(op, interns, needs);
            }
        }
        Rvalue::Reference { .. }
        | Rvalue::RawPointer { .. }
        | Rvalue::Discriminant(_)
        | Rvalue::CopyForDeref(_)
        | Rvalue::Reborrow { .. } => {}
    }
}

fn collect_stmt_needs<'a>(
    kind: &mires_object::jir::semantic::StatementKind,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::StatementKind;
    match kind {
        StatementKind::Assign {
            destination: _,
            value,
        } => collect_rvalue_needs(value, interns, needs),
        StatementKind::Assume(op) => collect_operand_needs(op, interns, needs),
        StatementKind::CopyNonOverlapping {
            source,
            destination,
            count,
        } => {
            collect_operand_needs(source, interns, needs);
            collect_operand_needs(destination, interns, needs);
            collect_operand_needs(count, interns, needs);
        }
        StatementKind::SetDiscriminant { .. }
        | StatementKind::StorageLive(_)
        | StatementKind::StorageDead(_)
        | StatementKind::Nop => {}
    }
}

fn collect_terminator_needs<'a>(
    term: &mires_object::jir::semantic::Terminator,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::{CallSemantic, Callee, DropGlue, HostPayload, Terminator};
    use mires_object::jir::types::TypeKind;
    match term {
        Terminator::Switch {
            discriminant,
            targets: _,
            otherwise: _,
        } => collect_operand_needs(discriminant, interns, needs),
        Terminator::Call(call) => {
            let mut is_host_call = false;
            match &call.callee {
                Callee::Direct(direct) => {
                    record_direct_ref(*direct, interns, needs);
                    if interns
                        .and_then(|i| i.str(direct.link_name))
                        .is_some_and(crate::lower::js::host::is_marker_name)
                    {
                        is_host_call = true;
                    }
                }
                Callee::Indirect {
                    function,
                    signature: _,
                } => collect_operand_needs(function, interns, needs),
                Callee::Intrinsic {
                    name: _,
                    types: _,
                    fallback,
                } => {
                    if let Some(direct) = fallback {
                        record_direct_ref(*direct, interns, needs);
                    }
                }
                Callee::Foreign { .. }
                | Callee::Virtual { .. }
                | Callee::Runtime { .. }
                | Callee::Nop => {}
            }
            match &call.semantic {
                CallSemantic::Host(payload) => {
                    is_host_call = true;
                    match payload {
                        HostPayload::Marker {
                            section: _,
                            def: _,
                            helpers,
                        } => {
                            for &(_, direct) in helpers {
                                record_direct_ref(direct, interns, needs);
                            }
                        }
                        HostPayload::Extern(_)
                        | HostPayload::Block(_)
                        | HostPayload::Map { .. } => {}
                    }
                }
                CallSemantic::Ordinary
                | CallSemantic::GlobalAllocator
                | CallSemantic::RawParts
                | CallSemantic::Standard(_) => {}
            }
            if is_host_call {
                needs.needs_drop_glue = true;
                if let Some(interns) = interns {
                    for arg in &call.arguments {
                        record_fn_or_closure_ty(interns, arg.ty, needs);
                        if let Some(TypeKind::Reference { pointee, .. }) = interns
                            .types
                            .get(interns.types.peeled(arg.ty))
                            .map(|d| &d.kind)
                        {
                            record_fn_or_closure_ty(interns, *pointee, needs);
                        }
                    }
                }
            }
            for arg in &call.arguments {
                collect_operand_needs(arg, interns, needs);
            }
        }
        Terminator::Drop {
            place: _,
            target: _,
            unwind: _,
            replace: _,
            async_drop: _,
            glue,
        } => match glue {
            DropGlue::Direct(direct) => record_direct_ref(*direct, interns, needs),
            DropGlue::None | DropGlue::Dynamic => {}
        },
        Terminator::Assert {
            condition,
            expected: _,
            message,
            target: _,
            unwind: _,
            track_caller: _,
        } => {
            collect_operand_needs(condition, interns, needs);
            message.for_each_operand(|op| collect_operand_needs(op, interns, needs));
        }
        Terminator::Goto(_)
        | Terminator::Return
        | Terminator::Unreachable
        | Terminator::UnwindResume
        | Terminator::UnwindTerminate(_)
        | Terminator::FalseEdge { .. }
        | Terminator::FalseUnwind { .. } => {}
    }
}

/// Exhaustively collects every `ItemId` (and `VtableIndex` / `DropGlueIndex` demand) that
/// lowering, inlining, or devirtualization of `body` can query.
fn collect_body_item_ids_and_needs<'a>(
    body: &mires_object::jir::semantic::Body,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::{Body, VtableMethod};
    use mires_object::jir::types::TypeKind;
    match body {
        Body::Function(func) => {
            needs.item_ids.insert(func.item);
            if let Some(interns) = interns {
                for &arg_ty in &func.signature.arguments {
                    if let Some(TypeKind::Reference { pointee, .. }) =
                        interns.types.get(arg_ty).map(|d| &d.kind)
                    {
                        if let Some(TypeKind::FnDef {
                            instance: Some(direct),
                            ..
                        }) = interns.types.get(*pointee).map(|d| &d.kind)
                        {
                            record_direct_ref(*direct, Some(interns), needs);
                        }
                    }
                }
            }
            for block in &func.blocks {
                for stmt in &block.statements {
                    collect_stmt_needs(&stmt.kind, interns, needs);
                }
                collect_terminator_needs(&block.terminator, interns, needs);
            }
        }
        Body::Static(stat) => {
            needs.item_ids.insert(stat.item);
            collect_const_tree_needs(&stat.init, interns, needs);
        }
        Body::Vtable(vtable) => {
            needs.item_ids.insert(vtable.item);
            if let Some(direct) = vtable.drop_in_place {
                record_direct_ref(direct, interns, needs);
            }
            for method in &vtable.methods {
                match method {
                    VtableMethod::Method(direct) => record_direct_ref(*direct, interns, needs),
                    VtableMethod::Vacant | VtableMethod::TraitVPtr(_) => {}
                }
            }
        }
    }
}

fn scan_item_for_core_ids(
    item: &LinkItem,
    auth_core: &mut BTreeSet<u64>,
    named_core: &mut BTreeSet<u64>,
) {
    let Some(body_ref) = item.jir.body_ref() else {
        return;
    };
    let crate_id = body_ref.item().definition.crate_id;
    if matches!(
        body_ref.semantic(),
        Some(BodySemantic::Standard(op)) if crate::analysis::std_index::is_core_std_op(op)
    ) {
        auth_core.insert(crate_id);
    }
    if let Some(func) = body_ref.as_decoded().and_then(crate::jir::Body::as_fn) {
        for block in &func.blocks {
            if let mires_object::jir::semantic::Terminator::Call(call) = &block.terminator {
                if let mires_object::jir::semantic::CallSemantic::Standard(op) = call.semantic {
                    if crate::analysis::std_index::is_core_std_op(op) {
                        if let mires_object::jir::semantic::Callee::Direct(callee_ref) =
                            &call.callee
                        {
                            auth_core.insert(callee_ref.item.definition.crate_id);
                        }
                    }
                }
            }
        }
    }
    if item.crate_name == "core" {
        if let Some(interns) = item.jir.interns() {
            let (origin_crate, _) = crate::lower::semantic_ops::item_origin_info(item, interns);
            if origin_crate == "core" {
                named_core.insert(crate_id);
            }
        }
    }
}

fn discover_core_crate_ids_from_entries(entries: &[(&JsName, &LinkItem)]) -> BTreeSet<u64> {
    let n = entries.len();
    let threads = crate::par::num_threads();
    if n > SCOPED_INDEX_MIN_TABLE && threads > 1 {
        let n_chunks = (threads * 4).clamp(1, n);
        let chunk_size = n.div_ceil(n_chunks).max(1);
        let ranges: Vec<std::ops::Range<usize>> = (0..n)
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(n))
            .collect();
        let partials = crate::par::map(&ranges, |range| {
            let mut auth = BTreeSet::new();
            let mut named = BTreeSet::new();
            for &(_, item) in &entries[range.clone()] {
                scan_item_for_core_ids(item, &mut auth, &mut named);
            }
            (auth, named)
        });
        let mut auth_core = BTreeSet::new();
        let mut named_core = BTreeSet::new();
        for (auth, named) in partials {
            auth_core.extend(auth);
            named_core.extend(named);
        }
        if !auth_core.is_empty() {
            auth_core
        } else {
            named_core
        }
    } else {
        let mut auth_core = BTreeSet::new();
        let mut named_core = BTreeSet::new();
        for &(_, item) in entries {
            scan_item_for_core_ids(item, &mut auth_core, &mut named_core);
        }
        if !auth_core.is_empty() {
            auth_core
        } else {
            named_core
        }
    }
}

fn discover_core_crate_ids_full(table: &BTreeMap<JsName, LinkItem>) -> BTreeSet<u64> {
    if table.len() <= SCOPED_INDEX_MIN_TABLE {
        return crate::link::collect_panic_location_context(table).1;
    }
    if crate::par::num_threads() > 1 {
        let entries: Vec<(&JsName, &LinkItem)> = table.iter().collect();
        discover_core_crate_ids_from_entries(&entries)
    } else {
        let mut auth_core = BTreeSet::new();
        let mut named_core = BTreeSet::new();
        for item in table.values() {
            scan_item_for_core_ids(item, &mut auth_core, &mut named_core);
        }
        if !auth_core.is_empty() {
            auth_core
        } else {
            named_core
        }
    }
}

fn discover_core_crate_ids_fast<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    candidates: &mut Vec<(&'a JsName, &'a LinkItem)>,
    seen_candidates: &mut BTreeSet<&'a JsName>,
) -> BTreeSet<u64> {
    let mut auth_core = BTreeSet::new();
    let mut named_core = BTreeSet::new();
    for &(_, item) in candidates.iter() {
        scan_item_for_core_ids(item, &mut auth_core, &mut named_core);
    }
    if !auth_core.is_empty() {
        let mut missing_cids: BTreeSet<u64> = auth_core
            .iter()
            .copied()
            .filter(|cid| {
                !candidates.iter().any(|(_, item)| {
                    item.jir
                        .summary()
                        .and_then(|s| s.key.item)
                        .is_some_and(|id| id.definition.crate_id == *cid)
                })
            })
            .collect();
        if !missing_cids.is_empty() {
            for (k, item) in table
                .range::<str, _>(str_range_from("core$"))
                .take_while(|(k, _)| k.as_str().starts_with("core$"))
            {
                if let Some(id) = item.jir.summary().and_then(|s| s.key.item) {
                    if missing_cids.remove(&id.definition.crate_id) {
                        if seen_candidates.insert(k) {
                            candidates.push((k, item));
                        }
                        if missing_cids.is_empty() {
                            break;
                        }
                    }
                }
            }
        }
        return auth_core;
    }

    let mut core_summary_cids: BTreeSet<u64> = BTreeSet::new();
    let mut saw_any_core_prefix = false;
    let mut first_decoded_core: Option<(&'a JsName, &'a LinkItem)> = None;
    for (k, item) in table
        .range::<str, _>(str_range_from("core$"))
        .take_while(|(k, _)| k.as_str().starts_with("core$"))
    {
        saw_any_core_prefix = true;
        if item.crate_name == "core" {
            if let Some(id) = item.jir.summary().and_then(|s| s.key.item) {
                core_summary_cids.insert(id.definition.crate_id);
            }
        }
        if item.jir.has_body_or_header() {
            scan_item_for_core_ids(item, &mut auth_core, &mut named_core);
            if item.crate_name == "core" && first_decoded_core.is_none() {
                first_decoded_core = Some((k, item));
            }
        }
    }
    if let Some((k, item)) = first_decoded_core {
        if seen_candidates.insert(k) {
            candidates.push((k, item));
        }
    }
    if !auth_core.is_empty() {
        return auth_core;
    }
    if core_summary_cids.len() > 1
        || named_core.len() > 1
        || (!named_core.is_empty()
            && !core_summary_cids.is_empty()
            && named_core != core_summary_cids)
        || !saw_any_core_prefix
    {
        return discover_core_crate_ids_full(table);
    }
    named_core
}

fn build_item_entry(
    name: &JsName,
    item: &LinkItem,
    core_crate_ids: &BTreeSet<u64>,
) -> Option<(mires_object::jir::semantic::ItemId, ItemEntry)> {
    let summary = item.jir.summary()?;
    let id = summary.key.item?;
    let abi = summary.abi().unwrap_or_default();
    let caller_location_def = item
        .jir
        .body_ref()
        .zip(item.jir.interns())
        .and_then(|(body, interns)| crate::link::item_caller_location_def(body, interns));
    let is_zst_closure_receiver = item
        .jir
        .fn_signature()
        .and_then(|sig| sig.arguments.first().copied())
        .zip(item.jir.interns())
        .is_some_and(|(first, interns)| {
            interns.types.is_zst(first)
                && matches!(
                    crate::lower::js::value::kind(&interns.types, interns.types.peeled(first)),
                    Some(crate::jir::types::TypeKind::Closure { .. })
                )
        });
    Some((
        id,
        ItemEntry {
            name: name.as_str().to_owned(),
            params: summary.abi().map(|abi| abi.parameters as usize),
            result: item.jir.fn_signature().map(|sig| sig.result),
            arguments: item
                .jir
                .fn_signature()
                .map(|sig| sig.arguments.clone())
                .unwrap_or_default(),
            caller_location: abi.caller_location,
            caller_location_def,
            is_core: core_crate_ids.contains(&id.definition.crate_id),
            is_zst_closure_receiver,
            standard: match item.jir.semantic() {
                Some(BodySemantic::Standard(operation)) => Some(operation),
                _ => None,
            },
        },
    ))
}

fn insert_item_index_entry(
    name: &JsName,
    item: &LinkItem,
    core_crate_ids: &BTreeSet<u64>,
    items: &mut ItemIndex,
    drop_glue: &mut DropGlueIndex,
    vtables: &mut VtableIndex,
) {
    if let Some((id, entry)) = build_item_entry(name, item, core_crate_ids) {
        items.insert(id, entry);
    }
    if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
        drop_glue.insert(ty, name.as_str().to_owned());
    }
    if let Some(vtable) = item.jir.body().and_then(crate::jir::Body::as_vtable) {
        vtables.insert(
            (vtable.concrete, vtable.trait_ref),
            name.as_str().to_owned(),
        );
    }
}

fn refresh_index_entries_for_names(
    table: &BTreeMap<JsName, LinkItem>,
    names: &[JsName],
    core_crate_ids: &BTreeSet<u64>,
    items: &mut ItemIndex,
    drop_glue: &mut DropGlueIndex,
    vtables: &mut VtableIndex,
) {
    for name in names {
        if let Some((k, item)) = table.get_key_value(name) {
            insert_item_index_entry(k, item, core_crate_ids, items, drop_glue, vtables);
        }
    }
}

fn push_candidate<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    name: &JsName,
    seen: &mut BTreeSet<&'a JsName>,
    out: &mut Vec<(&'a JsName, &'a LinkItem)>,
) -> Option<(&'a JsName, &'a LinkItem)> {
    let (k, item) = table.get_key_value(name)?;
    if seen.insert(k) {
        out.push((k, item));
    }
    Some((k, item))
}

struct ScopedIndexes {
    items: ItemIndex,
    drop_glue: DropGlueIndex,
    vtables: VtableIndex,
    core_crate_ids: BTreeSet<u64>,
    needs_vtable: bool,
    needs_drop_glue: bool,
}

fn build_scoped_indexes_inner(
    table: &BTreeMap<JsName, LinkItem>,
    work_names: &[JsName],
    extra_seed_names: Option<&BTreeSet<JsName>>,
) -> ScopedIndexes {
    let mut candidates: Vec<(&JsName, &LinkItem)> =
        Vec::with_capacity(work_names.len().saturating_mul(4));
    let mut seen_candidates: BTreeSet<&JsName> = BTreeSet::new();

    for name in work_names {
        let Some((_, item)) = push_candidate(table, name, &mut seen_candidates, &mut candidates)
        else {
            continue;
        };
        for dep in &item.refs {
            if let Some((_, dep_item)) =
                push_candidate(table, dep, &mut seen_candidates, &mut candidates)
            {
                if matches!(
                    dep_item.kind,
                    ItemKind::Vtable | ItemKind::Static | ItemKind::Const
                ) {
                    for hop in &dep_item.refs {
                        push_candidate(table, hop, &mut seen_candidates, &mut candidates);
                    }
                }
            }
        }
    }
    if let Some(seeds) = extra_seed_names {
        for seed in seeds {
            if let Some((_, seed_item)) =
                push_candidate(table, seed, &mut seen_candidates, &mut candidates)
            {
                for dep in &seed_item.refs {
                    push_candidate(table, dep, &mut seen_candidates, &mut candidates);
                }
            }
        }
    }
    // Include decoded `core$panic$` items (e.g. `core::panic::Location::caller`) so
    // `caller_location_def` and `core` crate identity stay intact for panic-location keys.
    for (k, item) in table
        .range::<str, _>(str_range_from("core$panic$"))
        .take_while(|(k, _)| k.as_str().starts_with("core$panic$"))
    {
        if item.jir.has_body_or_header() && seen_candidates.insert(k) {
            candidates.push((k, item));
        }
    }

    let core_crate_ids = discover_core_crate_ids_fast(table, &mut candidates, &mut seen_candidates);
    if !core_crate_ids.is_empty() {
        let mut missing_core_cids: BTreeSet<u64> = core_crate_ids
            .iter()
            .copied()
            .filter(|cid| {
                !candidates.iter().any(|(_, item)| {
                    item.jir
                        .summary()
                        .and_then(|s| s.key.item)
                        .is_some_and(|id| id.definition.crate_id == *cid)
                })
            })
            .collect();
        if !missing_core_cids.is_empty() {
            for (k, item) in table {
                if let Some(id) = item.jir.summary().and_then(|s| s.key.item) {
                    if missing_core_cids.remove(&id.definition.crate_id) {
                        if seen_candidates.insert(k) {
                            candidates.push((k, item));
                        }
                        if missing_core_cids.is_empty() {
                            break;
                        }
                    }
                }
            }
        }
    }

    let mut items = ItemIndex::new();
    let mut drop_glue = DropGlueIndex::new();
    let mut vtables = VtableIndex::new();
    for &(name, item) in &candidates {
        insert_item_index_entry(
            name,
            item,
            &core_crate_ids,
            &mut items,
            &mut drop_glue,
            &mut vtables,
        );
    }

    let mut needs = BodyIndexNeeds::default();
    for name in work_names {
        let Some(item) = table.get(name) else {
            continue;
        };
        if let Some(body) = item.jir.body() {
            collect_body_item_ids_and_needs(body, item.jir.interns(), &mut needs);
        }
    }
    for &(_, item) in &candidates {
        if let Some(body) = item.jir.body() {
            if body.is_vtable() {
                collect_body_item_ids_and_needs(body, item.jir.interns(), &mut needs);
            }
        }
    }

    for &link_name in &needs.direct_link_names {
        if let Some((k, item)) = table.get_key_value(link_name) {
            if seen_candidates.insert(k) {
                insert_item_index_entry(
                    k,
                    item,
                    &core_crate_ids,
                    &mut items,
                    &mut drop_glue,
                    &mut vtables,
                );
            }
        }
    }

    // Fail-closed fallback: scan `table` only for any referenced `ItemId` still absent from
    // `items` (e.g. a closure `ItemId` or an item missing from `item.refs`).
    let missing_ids: HashSet<mires_object::jir::semantic::ItemId> = needs
        .item_ids
        .into_iter()
        .filter(|id| !items.contains_key(id))
        .collect();
    if !missing_ids.is_empty() {
        for (name, item) in table {
            let Some(id) = item.jir.summary().and_then(|s| s.key.item) else {
                continue;
            };
            if missing_ids.contains(&id) {
                insert_item_index_entry(
                    name,
                    item,
                    &core_crate_ids,
                    &mut items,
                    &mut drop_glue,
                    &mut vtables,
                );
            }
        }
    }

    if items.is_empty() {
        for (name, item) in table {
            if item.jir.summary().and_then(|s| s.key.item).is_some() {
                insert_item_index_entry(
                    name,
                    item,
                    &core_crate_ids,
                    &mut items,
                    &mut drop_glue,
                    &mut vtables,
                );
                break;
            }
        }
    }

    ScopedIndexes {
        items,
        drop_glue,
        vtables,
        core_crate_ids,
        needs_vtable: needs.needs_vtable,
        needs_drop_glue: needs.needs_drop_glue,
    }
}

fn collect_decoded_drop_glues_into(
    table: &BTreeMap<JsName, LinkItem>,
    drop_glue: &mut DropGlueIndex,
) {
    for (name, item) in table {
        if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
            drop_glue.insert(ty, name.as_str().to_owned());
        }
    }
}

fn collect_decoded_vtables_into(table: &BTreeMap<JsName, LinkItem>, vtables: &mut VtableIndex) {
    for (name, item) in table {
        if let Some(vtable) = item.jir.body().and_then(crate::jir::Body::as_vtable) {
            vtables.insert(
                (vtable.concrete, vtable.trait_ref),
                name.as_str().to_owned(),
            );
        }
    }
}

fn populate_dev_vtables_and_drop_glues(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    needs_vtable: bool,
    needs_drop_glue: bool,
    vtables: &mut VtableIndex,
    drop_glue: &mut DropGlueIndex,
) {
    if !needs_vtable && !needs_drop_glue {
        return;
    }
    let mut thin_vtables: Vec<(
        (
            mires_object::jir::types::TypeId,
            Option<mires_object::jir::semantic::DefinitionId>,
        ),
        &JsName,
    )> = Vec::new();
    let mut thin_drop_glues: Vec<(mires_object::jir::types::TypeId, &JsName)> = Vec::new();
    for (name, item) in table {
        if needs_vtable {
            if let Some(vtable) = item.jir.body().and_then(crate::jir::Body::as_vtable) {
                vtables.insert(
                    (vtable.concrete, vtable.trait_ref),
                    name.as_str().to_owned(),
                );
            } else if item.kind == ItemKind::Vtable {
                if let Some(vfact) = item
                    .jir
                    .summary()
                    .and_then(|s| s.thin())
                    .and_then(|t| t.vtable_fact.as_ref())
                {
                    if live.contains(name) {
                        thin_vtables.push(((vfact.concrete, vfact.trait_ref), name));
                    }
                }
            }
        }
        if needs_drop_glue {
            if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
                drop_glue.insert(ty, name.as_str().to_owned());
            } else if let Some(ty) = item
                .jir
                .summary()
                .and_then(|s| s.thin())
                .and_then(|t| t.drop_glue_ty)
            {
                if live.contains(name) {
                    thin_drop_glues.push((ty, name));
                }
            }
        }
    }
    for (key, name) in thin_vtables {
        vtables
            .entry(key)
            .or_insert_with(|| name.as_str().to_owned());
    }
    for (ty, name) in thin_drop_glues {
        drop_glue
            .entry(ty)
            .or_insert_with(|| name.as_str().to_owned());
    }
}

fn build_thin_lto_indexes(
    input: crate::link::thin_lto::stage2::ThinLtoIndexInput<'_>,
) -> (ItemIndex, DropGlueIndex, VtableIndex) {
    let crate::link::thin_lto::stage2::ThinLtoIndexInput {
        table,
        work_names,
        cha_vtable_names,
        summary_vtables,
        summary_drop_glues,
        any_missing_summary,
    } = input;

    if use_scoped_indexes(table.len(), work_names.len()) {
        let mut scoped = build_scoped_indexes_inner(table, work_names, Some(cha_vtable_names));
        if scoped.needs_drop_glue {
            if any_missing_summary {
                collect_decoded_drop_glues_into(table, &mut scoped.drop_glue);
            }
            for (&ty, name) in summary_drop_glues {
                scoped
                    .drop_glue
                    .entry(ty)
                    .or_insert_with(|| name.as_str().to_owned());
            }
        }
        if scoped.needs_vtable {
            if any_missing_summary {
                collect_decoded_vtables_into(table, &mut scoped.vtables);
            }
            for (&key, name) in summary_vtables {
                scoped
                    .vtables
                    .entry(key)
                    .or_insert_with(|| name.as_str().to_owned());
            }
        }
        return (scoped.items, scoped.drop_glue, scoped.vtables);
    }

    let (items, mut drop_glue, mut vtables) = item_and_vtable_index_full(table);
    for (&ty, name) in summary_drop_glues {
        drop_glue
            .entry(ty)
            .or_insert_with(|| name.as_str().to_owned());
    }
    for (&key, name) in summary_vtables {
        vtables
            .entry(key)
            .or_insert_with(|| name.as_str().to_owned());
    }
    (items, drop_glue, vtables)
}

fn build_scoped_indexes_for_dev(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    miss_offered: &[JsName],
) -> (ItemIndex, DropGlueIndex, VtableIndex, BTreeSet<u64>) {
    if use_scoped_indexes(table.len(), miss_offered.len()) {
        let mut scoped = build_scoped_indexes_inner(table, miss_offered, None);
        populate_dev_vtables_and_drop_glues(
            table,
            live,
            scoped.needs_vtable,
            scoped.needs_drop_glue,
            &mut scoped.vtables,
            &mut scoped.drop_glue,
        );
        return (
            scoped.items,
            scoped.drop_glue,
            scoped.vtables,
            scoped.core_crate_ids,
        );
    }
    item_and_vtable_index_full_with_core(table)
}

fn item_and_vtable_index_full_with_core(
    table: &BTreeMap<JsName, LinkItem>,
) -> (ItemIndex, DropGlueIndex, VtableIndex, BTreeSet<u64>) {
    let n = table.len();
    let threads = crate::par::num_threads();
    if n > SCOPED_INDEX_MIN_TABLE && threads > 1 {
        let entries: Vec<(&JsName, &LinkItem)> = table.iter().collect();
        let core_crate_ids = discover_core_crate_ids_from_entries(&entries);
        let n_chunks = (threads * 4).clamp(1, n);
        let chunk_size = n.div_ceil(n_chunks).max(1);
        let ranges: Vec<std::ops::Range<usize>> = (0..n)
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(n))
            .collect();
        let partials = crate::par::map(&ranges, |range| {
            let mut chunk_items = Vec::new();
            let mut chunk_drop_glue = Vec::new();
            let mut chunk_vtables = Vec::new();
            for &(name, item) in &entries[range.clone()] {
                if let Some((id, entry)) = build_item_entry(name, item, &core_crate_ids) {
                    chunk_items.push((id, entry));
                }
                if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
                    chunk_drop_glue.push((ty, name.as_str().to_owned()));
                }
                if let Some(vtable) = item.jir.body().and_then(crate::jir::Body::as_vtable) {
                    chunk_vtables.push((
                        (vtable.concrete, vtable.trait_ref),
                        name.as_str().to_owned(),
                    ));
                }
            }
            (chunk_items, chunk_drop_glue, chunk_vtables)
        });
        let mut items = ItemIndex::new();
        let mut drop_glue = DropGlueIndex::new();
        let mut vtables = VtableIndex::new();
        for (chunk_items, chunk_drop_glue, chunk_vtables) in partials {
            for (id, entry) in chunk_items {
                items.insert(id, entry);
            }
            for (ty, name) in chunk_drop_glue {
                drop_glue.insert(ty, name);
            }
            for (key, name) in chunk_vtables {
                vtables.insert(key, name);
            }
        }
        return (items, drop_glue, vtables, core_crate_ids);
    }

    let core_crate_ids = discover_core_crate_ids_full(table);
    let mut items = ItemIndex::new();
    let mut drop_glue = DropGlueIndex::new();
    let mut vtables = VtableIndex::new();
    for (name, item) in table {
        insert_item_index_entry(
            name,
            item,
            &core_crate_ids,
            &mut items,
            &mut drop_glue,
            &mut vtables,
        );
    }
    (items, drop_glue, vtables, core_crate_ids)
}

fn item_and_vtable_index_full(
    table: &BTreeMap<JsName, LinkItem>,
) -> (ItemIndex, DropGlueIndex, VtableIndex) {
    let (items, drop_glue, vtables, _) = item_and_vtable_index_full_with_core(table);
    (items, drop_glue, vtables)
}

/// Every item of the program by its [`crate::jir::ItemId`], with the JavaScript name and parameter
/// shape a host lowering needs to spell a call to it.
///
/// The index is built once per lane pass, before any item is replaced, for the same reason
/// `defined` is: the loop holds `&mut` on one item of the same table.
#[cfg(test)]
pub(super) fn item_index(table: &BTreeMap<JsName, LinkItem>) -> (ItemIndex, DropGlueIndex) {
    let (items, drop_glue, _, _) = item_and_vtable_index_full_with_core(table);
    (items, drop_glue)
}

/// Every vtable item of the program by the `(concrete type, principal trait)` pair it is the
/// vtable of, which is what an unsizing coercion to `dyn` names (`lower/js/unsize.rs`).
///
/// Built the same way and for the same reason as [`item_index`]: the vtable item itself is the
/// authoritative mapping from `(concrete type, principal trait)` to its linked JS name.
#[cfg(test)]
pub(super) fn vtable_index(table: &BTreeMap<JsName, LinkItem>) -> VtableIndex {
    let mut index = VtableIndex::new();
    collect_decoded_vtables_into(table, &mut index);
    index
}

/// Purely formatted output of [`prepare_apply`], ready to install into a [`LinkItem`].
struct PreparedApply {
    js: String,
    refs: BTreeSet<JsName>,
    map: ItemMap,
    dts: Option<crate::dts::Dts>,
    zombies: Vec<crate::item::Zombie>,
    applied: Applied,
}

impl PreparedApply {
    fn install(self, item: &mut LinkItem) -> Applied {
        // Subsequent reachability walks must follow the emitted body.
        item.js = self.js;
        item.refs = self.refs;
        item.map = self.map;
        // Preserve the encoded signature when lowering supplies no override.
        if self.dts.is_some() {
            item.dts = self.dts;
        }
        item.zombies = self.zombies;
        self.applied
    }
}

enum CommitAction {
    Missing,
    Declined(Decline),
    Applied(Box<PreparedApply>),
    Refused { message: String, decline: Decline },
}

struct PreparedCommit {
    name: JsName,
    stats: OptStats,
    alloc: Option<String>,
    js_alloc_json: Option<String>,
    action: CommitAction,
}

/// Fast O(prefix) pre-filter matching `post_opt::coalesce::CoalescePolicy::min_prefix_uninit`:
/// returns `true` iff `decl` is a `FunctionDecl` whose leading `let`/`const` prefix declares at
/// least `policy.min_prefix_uninit()` uninitialized `let` locals.
fn has_coalesce_uninit_threshold(
    decl: &jsast::Stmt,
    policy: crate::lower::js::post_opt::CoalescePolicy,
) -> bool {
    let threshold = policy.min_prefix_uninit();
    let jsast::Stmt::FunctionDecl { body, .. } = decl else {
        return false;
    };
    let mut uninit = 0usize;
    for stmt in body {
        match stmt {
            jsast::Stmt::Let(_, init) => {
                if init.is_none() {
                    uninit += 1;
                    if uninit >= threshold {
                        return true;
                    }
                }
            }
            jsast::Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if init.is_none() {
                        uninit += 1;
                        if uninit >= threshold {
                            return true;
                        }
                    }
                }
            }
            jsast::Stmt::Const(_, _) => {}
            _ => break,
        }
    }
    false
}

fn stmt_shallow_weight(stmt: &jsast::Stmt) -> usize {
    match stmt {
        jsast::Stmt::Lets(decls) => decls.len().max(1),
        jsast::Stmt::Switch(_, cases) => {
            cases.iter().map(|c| c.body().len() + 1).sum::<usize>() + 1
        }
        jsast::Stmt::LoopForever(body) | jsast::Stmt::While(_, body) => {
            body.iter().map(stmt_shallow_weight).sum::<usize>() + 1
        }
        jsast::Stmt::If(_, then_b, else_b) => {
            1 + then_b.len() + else_b.as_ref().map_or(0, Vec::len)
        }
        jsast::Stmt::TryCatch { body, handler, .. } => 1 + body.len() + handler.len(),
        jsast::Stmt::Labeled(_, inner) => stmt_shallow_weight(inner) + 1,
        _ => 1,
    }
}

fn decl_work_weight(item: &LoweredItem) -> usize {
    let body_weight = match &item.decl {
        jsast::Stmt::FunctionDecl { body, .. } => body.iter().map(stmt_shallow_weight).sum(),
        _ => 1,
    };
    body_weight + item.names.len() + item.refs.len()
}

fn sort_lowered_by_work_weight(
    lowered: Vec<Lowered>,
    ast_verified_flags: Vec<bool>,
) -> Vec<(usize, Lowered, bool)> {
    debug_assert_eq!(lowered.len(), ast_verified_flags.len());
    let total = lowered.len();
    let weights: Vec<usize> = if total > 256 && crate::par::num_threads() > 1 {
        crate::par::map(&lowered, |entry| {
            entry.1.as_ref().ok().map_or(0, decl_work_weight)
        })
    } else {
        lowered
            .iter()
            .map(|entry| entry.1.as_ref().ok().map_or(0, decl_work_weight))
            .collect()
    };
    let mut order: Vec<(usize, usize)> = weights
        .into_iter()
        .enumerate()
        .map(|(idx, weight)| (weight, idx))
        .collect();
    order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut slots: Vec<Option<(Lowered, bool)>> = lowered
        .into_iter()
        .zip(ast_verified_flags)
        .map(Some)
        .collect();
    order
        .into_iter()
        .map(|(_, idx)| {
            let (row, verified) = slots[idx]
                .take()
                .expect("invariant: unique index per lowered item");
            (idx, row, verified)
        })
        .collect()
}

/// Runs the pure per-item rewrite, local coalescing, local shortening, and JS printing passes in
/// parallel while preserving the exact input order for diagnostic reporting and table installation.
#[expect(
    clippy::too_many_arguments,
    reason = "parallel commit preparation reads lane tables, region partition, and ABI plan"
)]
fn prepare_commits(
    table: &BTreeMap<JsName, LinkItem>,
    defined: &BTreeSet<JsName>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
    plain_box_only: bool,
    fat_region: &InstalledFatRegion,
    plan: &AbiPlan,
    fat_str_opt_base: &FatStrOptCtx,
    lowered: Vec<Lowered>,
    ast_verified_flags: Vec<bool>,
    hoist_touched: bool,
) -> Vec<PreparedCommit> {
    if lowered.is_empty() {
        return Vec::new();
    }
    let pass_cfg = PassConfig::from_opts(opts);
    let needs_telemetry = opts.needs_lane_telemetry();
    let run_bstr_opt = pass_cfg.bstr_opt();
    let run_post_opt = pass_cfg.post_opt();
    let mut fat_str_opt = fat_str_opt_base.clone();
    if run_bstr_opt && fat_str && opts.is_optimized() {
        for (_, res, _, _) in &lowered {
            if let Ok(item) = res {
                absorb_const_into_fat_str_opt(&item.decl, &mut fat_str_opt);
            }
        }
    }
    let is_size_mode = opts.profile == Some(crate::opts::Profile::ReleaseSize);
    let needs_speed_coalesce = !is_size_mode
        && run_post_opt
        && opts.is_optimized()
        && lowered.iter().any(|(_, res, _, _)| {
            res.as_ref().is_ok_and(|item| {
                has_coalesce_uninit_threshold(
                    &item.decl,
                    crate::lower::js::post_opt::CoalescePolicy::Speed { is_recursive: true },
                )
            })
        });
    let recursive_fns = needs_speed_coalesce.then(|| {
        if crate::par::num_threads() <= 1 {
            crate::lower::js::post_opt::recursive_function_names(
                lowered
                    .iter()
                    .filter_map(|(_, res, _, _)| res.as_ref().ok().map(|item| &item.decl)),
            )
        } else {
            let decls: Vec<&jsast::Stmt> = lowered
                .iter()
                .filter_map(|(_, res, _, _)| res.as_ref().ok().map(|item| &item.decl))
                .collect();
            crate::lower::js::post_opt::recursive_function_names_par(&decls)
        }
    });
    let verify_cfg = crate::opt::witness::enabled().then(|| {
        let mut known_globals: BTreeSet<&str> = defined.iter().map(JsName::as_str).collect();
        for spill in plan.spill_names() {
            known_globals.insert(spill.as_str());
        }
        let sentinel_err = plan.sentinel_err_name().map(JsName::as_str);
        if let Some(se) = sentinel_err {
            known_globals.insert(se);
        }
        crate::lower::js::verify_ast::VerifyConfig {
            spills: plan.spill_names(),
            spills_exact: true,
            sentinel_err,
            known_globals,
        }
    });
    let apply_ctx = ApplyCtx {
        defined,
        live,
        opts,
        fat_str_opt: &fat_str_opt,
        plain_box_only,
        verify_cfg: verify_cfg.as_ref(),
    };
    let total = lowered.len();
    let work = sort_lowered_by_work_weight(lowered, ast_verified_flags);
    let prepared = crate::par::map_owned(
        work,
        |(idx, (name, lowering_res, stats, alloc), ast_verified)| {
            let js_alloc_json = if needs_telemetry {
                lowering_res.as_ref().ok().map(|lowered_item| {
                    crate::analysis::js_alloc::JsAllocSites::of_with_origins(
                        &lowered_item.decl,
                        &lowered_item.js_alloc_origins,
                    )
                    .to_json()
                })
            } else {
                None
            };
            let is_recursive = recursive_fns
                .as_ref()
                .is_some_and(|set| set.contains(name.as_str()));
            let item_fat = fat_region.is_fat(&name, fat_str, Some(plan));
            let action = match table.get(&name) {
                None => CommitAction::Missing,
                Some(item) => match lowering_res {
                    Err(decline) => CommitAction::Declined(decline),
                    Ok(lowered_item) => match prepare_apply(
                        item,
                        lowered_item,
                        &apply_ctx,
                        ApplyFlags {
                            fat_str: item_fat,
                            is_recursive,
                            ast_verified,
                            hoist_touched,
                        },
                    ) {
                        Ok(ready) => CommitAction::Applied(Box::new(ready)),
                        Err((message, decline)) => CommitAction::Refused { message, decline },
                    },
                },
            };
            (
                idx,
                PreparedCommit {
                    name,
                    stats,
                    alloc,
                    js_alloc_json,
                    action,
                },
            )
        },
    );
    let mut ordered: Vec<Option<PreparedCommit>> = (0..total).map(|_| None).collect();
    for (idx, commit) in prepared {
        ordered[idx] = Some(commit);
    }
    ordered
        .into_iter()
        .map(|slot| slot.expect("every commit item prepared"))
        .collect()
}

/// Sparse Stage 7 commit preparation: reuses pre-rendered [`PreparedCommit`]s for all `Streamed`
/// rows and runs `prepare_apply` in parallel ONLY on `Retained` rows.
#[expect(
    clippy::too_many_arguments,
    reason = "sparse commit preparation coordinates retained ASTs, streamed commits, and lane tables"
)]
fn prepare_commits_sparse(
    table: &BTreeMap<JsName, LinkItem>,
    defined: &BTreeSet<JsName>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
    plain_box_only: bool,
    fat_region: &InstalledFatRegion,
    plan: &AbiPlan,
    fat_str_opt_base: &FatStrOptCtx,
    sparse_rows: Vec<crate::link::hoist_consts::SparseLoweredRow>,
    pipelined: Vec<PipelinedItem>,
    recursive_fns: Option<&BTreeSet<JsName>>,
    hoist_touched: bool,
) -> Vec<PreparedCommit> {
    use crate::link::hoist_consts::SparseLoweredRow;

    let total = sparse_rows.len();
    if total == 0 {
        return Vec::new();
    }
    let needs_telemetry = opts.needs_lane_telemetry();
    let run_bstr_opt = PassConfig::from_opts(opts).bstr_opt();
    let mut fat_str_opt = fat_str_opt_base.clone();

    let mut ordered: Vec<Option<PreparedCommit>> = (0..total).map(|_| None).collect();
    let mut retained_work: Vec<(usize, Lowered, bool)> = Vec::new();

    for (idx, (row, pipe)) in sparse_rows.into_iter().zip(pipelined).enumerate() {
        match (row, pipe) {
            (SparseLoweredRow::Streamed { .. }, PipelinedItem::Streamed { commit, .. }) => {
                ordered[idx] = Some(commit);
            }
            (
                SparseLoweredRow::Declined,
                PipelinedItem::Declined {
                    name,
                    decline,
                    stats,
                    alloc,
                },
            ) => {
                let action = if table.contains_key(&name) {
                    CommitAction::Declined(decline)
                } else {
                    CommitAction::Missing
                };
                ordered[idx] = Some(PreparedCommit {
                    name,
                    stats,
                    alloc,
                    js_alloc_json: None,
                    action,
                });
            }
            (SparseLoweredRow::Retained(entry), PipelinedItem::Retained { ast_verified }) => {
                if let Ok(item) = &entry.1 {
                    if run_bstr_opt && fat_str && opts.is_optimized() {
                        absorb_const_into_fat_str_opt(&item.decl, &mut fat_str_opt);
                    }
                }
                retained_work.push((idx, *entry, ast_verified));
            }
            _ => unreachable!("invariant: sparse_rows and pipelined stay 1:1 aligned"),
        }
    }

    if !retained_work.is_empty() {
        let verify_cfg = crate::opt::witness::enabled().then(|| {
            let mut known_globals: BTreeSet<&str> = defined.iter().map(JsName::as_str).collect();
            for spill in plan.spill_names() {
                known_globals.insert(spill.as_str());
            }
            let sentinel_err = plan.sentinel_err_name().map(JsName::as_str);
            if let Some(se) = sentinel_err {
                known_globals.insert(se);
            }
            crate::lower::js::verify_ast::VerifyConfig {
                spills: plan.spill_names(),
                spills_exact: true,
                sentinel_err,
                known_globals,
            }
        });
        let apply_ctx = ApplyCtx {
            defined,
            live,
            opts,
            fat_str_opt: &fat_str_opt,
            plain_box_only,
            verify_cfg: verify_cfg.as_ref(),
        };
        retained_work.sort_by(|(a_idx, a, _), (b_idx, b, _)| {
            let weight = |entry: &Lowered| entry.1.as_ref().ok().map_or(0, decl_work_weight);
            weight(b).cmp(&weight(a)).then_with(|| a_idx.cmp(b_idx))
        });
        let prepared = crate::par::map_owned(
            retained_work,
            |(idx, (name, lowering_res, stats, alloc), ast_verified)| {
                let js_alloc_json = if needs_telemetry {
                    lowering_res.as_ref().ok().map(|lowered_item| {
                        crate::analysis::js_alloc::JsAllocSites::of_with_origins(
                            &lowered_item.decl,
                            &lowered_item.js_alloc_origins,
                        )
                        .to_json()
                    })
                } else {
                    None
                };
                let is_recursive = recursive_fns.is_some_and(|set| set.contains(&name));
                let item_fat = fat_region.is_fat(&name, fat_str, Some(plan));
                let action = match table.get(&name) {
                    None => CommitAction::Missing,
                    Some(item) => match lowering_res {
                        Err(decline) => CommitAction::Declined(decline),
                        Ok(lowered_item) => match prepare_apply(
                            item,
                            lowered_item,
                            &apply_ctx,
                            ApplyFlags {
                                fat_str: item_fat,
                                is_recursive,
                                ast_verified,
                                hoist_touched,
                            },
                        ) {
                            Ok(ready) => CommitAction::Applied(Box::new(ready)),
                            Err((message, decline)) => CommitAction::Refused { message, decline },
                        },
                    },
                };
                (
                    idx,
                    PreparedCommit {
                        name,
                        stats,
                        alloc,
                        js_alloc_json,
                        action,
                    },
                )
            },
        );
        for (idx, commit) in prepared {
            ordered[idx] = Some(commit);
        }
    }

    ordered
        .into_iter()
        .map(|slot| slot.expect("every sparse commit item prepared"))
        .collect()
}

struct ApplyCtx<'a> {
    defined: &'a BTreeSet<JsName>,
    live: &'a BTreeSet<JsName>,
    opts: &'a Opts,
    fat_str_opt: &'a FatStrOptCtx,
    plain_box_only: bool,
    verify_cfg: Option<&'a crate::lower::js::verify_ast::VerifyConfig<'a>>,
}

#[derive(Clone, Copy)]
struct ApplyFlags {
    fat_str: bool,
    is_recursive: bool,
    ast_verified: bool,
    hoist_touched: bool,
}

/// Validates, post-rewrites, coalesces locals, shortens locals, and prints one lowering without
/// mutating `item` or touching the diagnostics sink.
fn prepare_apply(
    item: &LinkItem,
    mut lowered: LoweredItem,
    ctx: &ApplyCtx<'_>,
    flags: ApplyFlags,
) -> Result<PreparedApply, (String, Decline)> {
    let ApplyFlags {
        fat_str,
        is_recursive,
        ast_verified,
        hoist_touched,
    } = flags;
    let ApplyCtx {
        defined,
        live,
        opts,
        fat_str_opt,
        plain_box_only,
        verify_cfg,
    } = *ctx;
    // Validate that the lowerer's declared `refs` match its emitted declaration BEFORE `bstr::rewrite`
    // rewrites `__rt.*` calls and updates `lowered.refs` accordingly. Gated to debug/test/witness
    // builds because every lowering and `hoist_consts` maintains `lowered.refs` directly, while
    // `rewrote_decl`, `coalesced`, and `refusal` still verify live/defined refs unconditionally.
    if cfg!(any(debug_assertions, test)) || crate::opt::witness::enabled() {
        let pre_rewrite_refs = refs_of(&lowered.decl, &item.name);
        if lowered.refs != pre_rewrite_refs {
            let message = format!(
                "internal error: `{}` lowered with inconsistent refs (declared {:?}, actual {:?})",
                item.name, lowered.refs, pre_rewrite_refs
            );
            return Err((
                message,
                refs_disagreement("lowered refs disagree with declaration"),
            ));
        }
    }
    let pass_cfg = PassConfig::from_opts(opts);
    let run_bstr_opt = pass_cfg.bstr_opt();
    let run_post_opt = pass_cfg.post_opt();
    let has_rt = lowered.refs.contains(crate::link::SHIM_NAMESPACE);
    let mut rewrote_decl = false;
    if !fat_str {
        if has_rt && run_bstr_opt {
            rewrote_decl |= crate::lower::bstr::rewrite(&mut lowered.decl, opts);
        }
    } else if run_bstr_opt && fat_str && opts.is_optimized() {
        rewrote_decl |= crate::lower::bstr::rewrite_fat_str_decl(&mut lowered.decl, fat_str_opt);
    }
    if run_bstr_opt && opts.is_optimized() && plain_box_only && (has_rt || rewrote_decl) {
        rewrote_decl |= crate::lower::bstr::rewrite_plain_boxes(&mut lowered.decl);
    }
    if rewrote_decl {
        lowered.refs = refs_of(&lowered.decl, &item.name);
    }
    let coalesce_policy = if opts.profile == Some(crate::opts::Profile::ReleaseSize) {
        crate::lower::js::post_opt::CoalescePolicy::Size
    } else {
        crate::lower::js::post_opt::CoalescePolicy::Speed { is_recursive }
    };
    let coalesced = run_post_opt
        && opts.is_optimized()
        && has_coalesce_uninit_threshold(&lowered.decl, coalesce_policy)
        && crate::lower::js::post_opt::coalesce_disjoint_locals_decl(
            &mut lowered.decl,
            coalesce_policy,
        );
    // Reuse a previous verification only while the declaration is unchanged.
    if let Some(cfg) = verify_cfg {
        if !ast_verified || rewrote_decl || coalesced || hoist_touched {
            if let Err(errors) = crate::lower::js::verify_ast::verify_decl(&lowered.decl, cfg) {
                let message = format!(
                    "internal error: JS-AST invariant verification failed for `{}` after post-link passes: {}",
                    item.name,
                    crate::lower::js::verify_ast::format_errors(&errors),
                );
                return Err((message, Decline::Proof(ProofDecline::Witness)));
            }
        }
    }
    // Coalescing may have changed the declaration since the last reference scan.
    let post_coalesce_refs = coalesced.then(|| refs_of(&lowered.decl, &item.name));
    let refs_ref = post_coalesce_refs.as_ref().unwrap_or(&lowered.refs);
    let refs_changed = match refusal(item, &lowered, refs_ref, defined, live) {
        Ok(changed) => changed,
        Err((message, what)) => {
            return Err((message, refs_disagreement(what)));
        }
    };
    let refs = post_coalesce_refs.unwrap_or(lowered.refs);
    let mut decl = lowered.decl;
    let mut names = lowered.names;
    crate::minify::shorten_locals_decl(&mut decl, &mut names, opts.minify);
    if let Some(cfg) = verify_cfg {
        if opts.minify.is_enabled() {
            if let Err(errors) = crate::lower::js::verify_ast::verify_decl(&decl, cfg) {
                let message = format!(
                    "internal error: JS-AST invariant verification failed for `{}` after local minification: {}",
                    item.name,
                    crate::lower::js::verify_ast::format_errors(&errors),
                );
                return Err((message, Decline::Proof(ProofDecline::Witness)));
            }
        }
    }
    // What the item costs minified, measured only when lane telemetry is requested so ordinary
    // links skip cloning, local-shortening, and compact-printing every item a second time.
    let bytes_min = if opts.needs_lane_telemetry() {
        measure_bytes_min(&decl, opts)
    } else {
        0
    };
    let (js, map) = if opts.source_map {
        let (js, mappings) = jsast::render_item_mapped(
            &decl,
            item.kind,
            &item.debug_path,
            lowered.loc,
            &names,
            opts.comments,
            opts,
        );
        (js, item_map(mappings))
    } else {
        let print_opts = jsast::PrintOptions::from_opts(opts);
        let js = if opts.comments && item.kind != ItemKind::Const {
            let header = jsast::comment(item.debug_path.clone());
            jsast::program_to_string_with_options(&[header, decl], print_opts)
        } else {
            jsast::program_to_string_with_options(std::slice::from_ref(&decl), print_opts)
        };
        (js, ItemMap::default())
    };
    let bytes = js.len();
    Ok(PreparedApply {
        js,
        refs,
        map,
        dts: lowered.dts,
        zombies: lowered.zombies,
        applied: Applied {
            bytes,
            bytes_min,
            refs_changed,
        },
    })
}

fn measure_bytes_min(decl: &jsast::Stmt, opts: &Opts) -> usize {
    let target = opts.ecma_target;
    if opts.minify.is_enabled() {
        return jsast::decl_compact_len(decl, target);
    }
    if let Some(delta) = crate::minify::shorten_locals_len_delta(decl, target) {
        let base = jsast::decl_compact_len(decl, target) as isize;
        return usize::try_from(base + delta)
            .expect("shortened compact byte length stays nonnegative");
    }
    let mut measured = decl.clone();
    crate::minify::shorten_locals_for_measurement(&mut measured);
    jsast::decl_compact_len(&measured, target)
}

#[cfg(test)]
pub(super) fn apply(
    dcx: &Sink,
    item: &mut LinkItem,
    lowered: LoweredItem,
    defined: &BTreeSet<JsName>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
) -> Result<Applied, Decline> {
    let empty_fat_opt = FatStrOptCtx::default();
    let verify_cfg =
        crate::opt::witness::enabled().then(|| crate::lower::js::verify_ast::VerifyConfig {
            spills: &[],
            spills_exact: true,
            sentinel_err: None,
            known_globals: defined.iter().map(JsName::as_str).collect(),
        });
    let ctx = ApplyCtx {
        defined,
        live,
        opts,
        fat_str_opt: &empty_fat_opt,
        plain_box_only: false,
        verify_cfg: verify_cfg.as_ref(),
    };
    match prepare_apply(
        item,
        lowered,
        &ctx,
        ApplyFlags {
            fat_str,
            is_recursive: false,
            ast_verified: false,
            hoist_touched: false,
        },
    ) {
        Ok(prepared) => Ok(prepared.install(item)),
        Err((message, decline)) => {
            dcx.err(message);
            Err(decline)
        }
    }
}

/// What installing one lowering cost, and whether it moved the program's reachability.
pub(super) struct Applied {
    /// The bytes the lowering printed.
    pub(super) bytes: usize,
    /// The bytes it takes printed compact.
    pub(super) bytes_min: usize,
    /// Whether the installed references require another reachability walk.
    pub(super) refs_changed: bool,
}

/// Check dependencies before mutating the table so a shared plan can still be retried.
fn refusal(
    item: &LinkItem,
    lowered: &LoweredItem,
    refs: &BTreeSet<JsName>,
    defined: &BTreeSet<JsName>,
    live: &BTreeSet<JsName>,
) -> Result<bool, (String, &'static str)> {
    if !std::ptr::eq(refs, &lowered.refs) && refs != &lowered.refs {
        return Err((
            format!(
                "mires: the JIR lowering of `{}` declared references its declaration \
                 does not make; this is a compiler bug, please report it",
                item.name.as_str()
            ),
            "the lowering's declared refs",
        ));
    }
    let lowered_links = linkable(refs, defined);
    let baseline_links = linkable(&item.refs, defined);
    let unprepared: Vec<&&JsName> = lowered_links
        .iter()
        .filter(|name| !live.contains(**name) && !baseline_links.contains(*name))
        .collect();
    if !unprepared.is_empty() {
        return Err((
            format!(
                "mires: the JIR lowering of `{}` references {unprepared:?}, which the \
                 link step did not prepare: not reachable, and not referenced by the baseline \
                 either. This is a compiler bug, please report it",
                item.name.as_str(),
            ),
            "what the link step prepared",
        ));
    }
    Ok(lowered_links != baseline_links)
}

fn refs_disagreement(what: &str) -> Decline {
    Decline::Lower(LowerDecline::Other {
        op: OpClass::Other,
        detail: format!("the JIR lowering disagrees with {what}"),
    })
}

/// The subset of `refs` that has any effect on the program.
///
/// `refs` contains free identifier uses. Reachability follows names the item table defines;
/// `stub_missing` supplies a throwing body for an undefined namer-shaped `$h` name. Other free
/// names, such as JavaScript builtins, do not create dependencies between linked items.
fn linkable<'a>(refs: &'a BTreeSet<JsName>, defined: &BTreeSet<JsName>) -> BTreeSet<&'a JsName> {
    refs.iter()
        .filter(|name| defined.contains(*name) || crate::link::is_namer_name(name.as_str()))
        .collect()
}

/// Only free uses other than the declaration's own name can add dependencies.
pub(crate) fn refs_of(decl: &jsast::Stmt, name: &JsName) -> BTreeSet<JsName> {
    let mut refs = BTreeSet::new();
    jsast::visit_free_idents(decl, &mut |ident| {
        if ident != name.as_str() && !refs.contains(ident) {
            refs.insert(JsName::new(ident.to_owned()));
        }
    });
    refs
}

/// Returns `true` if `expr` contains an `Expr::BigInt` literal anywhere inside its pure
/// container/subexpression tree (used to guard ES2018 module-level hoisted const initializers).
fn expr_contains_bigint(expr: &jsast::Expr) -> bool {
    match expr {
        jsast::Expr::BigInt(_) => true,
        jsast::Expr::Unary(_, inner) | jsast::Expr::Member(inner, _) => expr_contains_bigint(inner),
        jsast::Expr::Binary(_, a, b) | jsast::Expr::Index(a, b) => {
            expr_contains_bigint(a) || expr_contains_bigint(b)
        }
        jsast::Expr::Cond(c, t, f) => {
            expr_contains_bigint(c) || expr_contains_bigint(t) || expr_contains_bigint(f)
        }
        jsast::Expr::Array(elems) => elems.iter().any(|e| expr_contains_bigint(e.expr())),
        jsast::Expr::Object(entries) => entries.iter().any(|(_, v)| expr_contains_bigint(v)),
        jsast::Expr::Call(callee, args) | jsast::Expr::New(callee, args) => {
            expr_contains_bigint(callee) || args.iter().any(|a| expr_contains_bigint(a.expr()))
        }
        jsast::Expr::Arrow(_, jsast::ArrowBody::Expr(body)) => expr_contains_bigint(body),
        _ => false,
    }
}

#[cfg(test)]
mod phase_state_tests {
    use super::{
        EffectsState, HeapSnapshot, InstalledFatRegion, LaneCore, LaneIndexes,
        NativeContainerModes, PruneDropsAssumptions, ReprState, RetryStage, StageA, StageB1,
        StageB2, StrProvState, TableUndoLog,
    };
    use crate::analysis::effects::Summaries as EffectsSummaries;
    use crate::analysis::heap::HeapPlan;
    use crate::diag::Sink;
    use crate::item::{ItemKind, JsName};
    use crate::link::compile::fat_region::ActiveFatRegion;
    use crate::link::compile::report::OGroup;
    use crate::lower::bstr::FatStrOptCtx;
    use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
    use crate::lower::js::unsize::VtableIndex;
    use crate::opts::{OptimizerConfig, Opts};
    use crate::plan::abi_flat::{AbiPlan, FlatSig};
    use crate::plan::flat_i64_array::FlatI64ArrayPlan;
    use crate::plan::native_types::{NativeBody, ReprOutcome};
    use crate::plan::pod_flat::PodFlatPlan;
    use mires_object::jir::semantic::{DefinitionId, ItemId};
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn effects_state_hides_stale_summaries_from_fresh_consumers() {
        let mut state = EffectsState::Absent;
        assert!(state.fresh().is_none());
        assert!(state.latest().is_none());
        state.mark_stale();
        assert!(state.fresh().is_none());
        assert!(state.latest().is_none());

        let mut state = EffectsState::Fresh(EffectsSummaries::default());
        assert!(state.fresh().is_some());
        assert!(state.latest().is_some());

        state.mark_stale();
        assert!(state.fresh().is_none());
        assert!(state.latest().is_some());

        // Marking stale a second time is idempotent and preserves `latest`.
        state.mark_stale();
        assert!(state.fresh().is_none());
        assert!(state.latest().is_some());
    }

    #[test]
    fn repr_state_preserves_applied_vs_skipped_across_retry_clear() {
        let mut skipped = ReprState::Skipped(ReprOutcome::default());
        assert!(!skipped.is_applied());
        assert!(!skipped.allows_native_repr());
        assert!(!skipped.is_rolled_back());
        assert!(skipped.report_block().is_none());
        skipped
            .outcome_mut()
            .touched
            .insert(JsName::new("fmt_site".to_owned()));
        assert_eq!(skipped.outcome().touched.len(), 1);
        skipped.clear_for_retry();
        assert!(!skipped.is_applied());
        assert!(!skipped.allows_native_repr());
        assert!(skipped.is_rolled_back());
        assert!(skipped.report_block().is_none());
        assert!(skipped.outcome().touched.is_empty());

        let mut outcome = ReprOutcome::default();
        outcome.block.committed = 2;
        outcome.touched.insert(JsName::new("map_fn".to_owned()));
        outcome.bodies.insert(
            JsName::new("map_fn".to_owned()),
            NativeBody {
                parameters: Vec::new(),
                statements: Vec::new(),
            },
        );
        let mut applied = ReprState::Applied {
            outcome,
            locked_modes: NativeContainerModes {
                native_string: false,
                native_vec: true,
            },
        };
        assert!(applied.is_applied());
        assert!(applied.allows_native_repr());
        assert!(!applied.is_rolled_back());
        assert_eq!(applied.report_block().map(|b| b.committed), Some(2));
        let mut heap = HeapPlan {
            native_string_enabled: true,
            native_vec_enabled: true,
            ..HeapPlan::default()
        };
        applied.clamp_heap_if_locked(&mut heap);
        assert!(!heap.native_string_enabled);
        assert!(heap.native_vec_enabled);

        applied.clear_for_retry();
        assert!(!applied.is_applied());
        assert!(!applied.allows_native_repr());
        assert!(applied.is_rolled_back());
        assert_eq!(applied.report_block().map(|b| b.committed), Some(0));
        assert!(applied.outcome().touched.is_empty());
        // Calling `clear_for_retry` a second time preserves `was_applied` report accounting.
        applied.clear_for_retry();
        assert!(applied.is_rolled_back());
        assert!(!applied.allows_native_repr());
        assert_eq!(applied.report_block().map(|b| b.committed), Some(0));
        // After retry clears `bodies`, clamping is a no-op.
        let mut retry_heap = HeapPlan {
            native_string_enabled: true,
            native_vec_enabled: true,
            ..HeapPlan::default()
        };
        applied.clamp_heap_if_locked(&mut retry_heap);
        assert!(retry_heap.native_string_enabled);
        assert!(retry_heap.native_vec_enabled);
    }

    #[test]
    fn retry_stage_terminates_and_covers_str_speculative_plans() {
        // No speculative plans active on initial attempt: do not retry.
        assert_eq!(RetryStage::Initial.next(false, false), None);

        // Primary plans active: first retry clears primary plans while keeping string plans.
        let stage1 = RetryStage::Initial.next(true, false);
        assert_eq!(stage1, Some(RetryStage::PrimaryCleared));
        assert!(stage1.unwrap().allows_str_plans());

        // Only string plans (`fat_region` or `utf16_str_enabled`) active: jump directly to
        // baseline-only retry so string plans are actually disabled.
        let str_only = RetryStage::Initial.next(false, true);
        assert_eq!(str_only, Some(RetryStage::BaselineOnly));
        assert!(!str_only.unwrap().allows_str_plans());

        // After `PrimaryCleared`, if string plans remain active and fail, escalate once to
        // `BaselineOnly`; if no speculative plans remain, stop immediately.
        assert_eq!(RetryStage::PrimaryCleared.next(false, false), None);
        assert_eq!(
            RetryStage::PrimaryCleared.next(false, true),
            Some(RetryStage::BaselineOnly)
        );
        assert_eq!(
            RetryStage::PrimaryCleared.next(true, false),
            Some(RetryStage::BaselineOnly)
        );

        // `BaselineOnly` never retries again regardless of flags, preventing infinite loops.
        assert_eq!(RetryStage::BaselineOnly.next(false, false), None);
        assert_eq!(RetryStage::BaselineOnly.next(true, true), None);
    }

    #[test]
    fn reset_for_retry_clears_str_prov_clones_spills_sentinel_react_report_and_fat_items() {
        let dcx = Sink::default();
        let opts = Opts {
            optimizer: OptimizerConfig::on(),
            ..Opts::default()
        };
        let orig_name = JsName::new("app$main$h1".to_owned());
        let clone_name = JsName::new("app$main$h1$abi0".to_owned());
        let fat_clone_name = JsName::new("app$main$h1$fstr".to_owned());
        let sentinel_name = JsName::new("$err".to_owned());
        let spill_r1 = JsName::new("$r1".to_owned());
        let spill_r2 = JsName::new("$r2".to_owned());
        let fat_item_id = ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 7,
            },
            instantiation: 0,
        };

        let mut table = BTreeMap::new();
        table.insert(
            orig_name.clone(),
            super::make_generated_link_item(orig_name.clone(), ItemKind::Fn, BTreeSet::new(), "f"),
        );
        table.insert(
            clone_name.clone(),
            super::make_generated_link_item(
                clone_name.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                "abi clone",
            ),
        );
        table.insert(
            fat_clone_name.clone(),
            super::make_generated_link_item(
                fat_clone_name.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                "fat clone",
            ),
        );

        let mut items = ItemIndex::new();
        items.insert(
            fat_item_id,
            ItemEntry {
                name: fat_clone_name.as_str().to_owned(),
                params: Some(0),
                result: None,
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );

        let reachable = vec![orig_name.clone()];
        let defined: BTreeSet<JsName> = table.keys().cloned().collect();
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let mut heap_state = HeapSnapshot::default();
        heap_state.heap.utf16_str_enabled = true;

        let mut core = LaneCore {
            dcx: &dcx,
            table: &mut table,
            reachable: &reachable,
            opts: &opts,
            fault: None,
            defined,
            live,
            indexes: LaneIndexes {
                opts: &opts,
                items,
                drop_glue: DropGlueIndex::new(),
                vtables: VtableIndex::new(),
                heap_state,
                pod_flat: PodFlatPlan::default(),
                flat_i64_array: FlatI64ArrayPlan::default(),
                // Simulate Phase B1 having promoted `FatDecoupled` -> `FatObserved`.
                str_prov: StrProvState::FatObserved,
                track_panic_unwind: false,
            },
            original_names: vec![orig_name.clone()],
            names: vec![
                orig_name.clone(),
                clone_name.clone(),
                fat_clone_name.clone(),
            ],
        };

        let plan = AbiPlan::for_target_test(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            orig_name.clone(),
            FlatSig {
                spill: 2,
                ..FlatSig::default()
            },
        )
        .with_sentinel_err_test(sentinel_name.clone());
        let _synth = core.prepare_synthetic_names(&plan);
        assert!(core.defined.contains(&spill_r1));
        assert!(core.defined.contains(&spill_r2));
        assert!(core.defined.contains(&sentinel_name));
        assert!(core.live.contains(&spill_r1));
        assert!(core.live.contains(&spill_r2));
        assert!(core.live.contains(&sentinel_name));

        let stage_a = StageA {
            enum_plan: None,
            pristine_shells: None,
            initial_str_prov: StrProvState::FatDecoupled,
        };
        let mut outcome = ReprOutcome::default();
        outcome.block.committed = 1;
        outcome.touched.insert(orig_name.clone());
        let mut stage_b1 = StageB1 {
            table_undo: TableUndoLog::default(),
            o_stats: OGroup::default(),
            effects: EffectsState::Fresh(EffectsSummaries::default()),
            o_range_asserts: 3,
            o_range_comparisons: 5,
            repr: ReprState::Applied {
                outcome,
                locked_modes: NativeContainerModes {
                    native_string: true,
                    native_vec: true,
                },
            },
            fat_str_opt: FatStrOptCtx::default(),
            fat_region: InstalledFatRegion::Active(Box::new(ActiveFatRegion {
                added_items: BTreeSet::from([fat_clone_name.clone()]),
                added_item_ids: vec![fat_item_id],
                ..ActiveFatRegion::default()
            })),
            react_report: Some(mires_jsast::artifact::ReactArtifactReport {
                schema: 1,
                browser_dom_only: true,
                templates_synthesized: 2,
                custom_hooks_memoized: 1,
                callbacks_stabilized: 0,
                zero_copy_slots: 0,
                scalar_states_unboxed: 0,
                plugins: mires_jsast::artifact::ReactPluginUsage::default(),
                components: Vec::new(),
            }),
        };
        let mut stage_b2 = StageB2 {
            plan,
            abi_clone_names: BTreeSet::from([clone_name.clone()]),
        };

        let _ = core.reset_for_retry(&stage_a, &mut stage_b1, &mut stage_b2, false);

        assert_eq!(
            core.indexes.str_prov,
            StrProvState::FatDecoupled,
            "reset_for_retry must restore Phase A initial_str_prov"
        );
        assert!(
            stage_b2.abi_clone_names.is_empty(),
            "reset_for_retry must clear stage_b2.abi_clone_names after removing clones"
        );
        assert!(!core.table.contains_key(&clone_name));
        assert!(!core.defined.contains(&clone_name));
        assert!(!core.live.contains(&clone_name));
        assert!(
            stage_b1.react_report.is_none(),
            "reset_for_retry must clear stale react_report"
        );
        assert!(
            !core.defined.contains(&spill_r1) && !core.live.contains(&spill_r1),
            "stale spill register $r1 must be pruned from defined/live"
        );
        assert!(
            !core.defined.contains(&spill_r2) && !core.live.contains(&spill_r2),
            "stale spill register $r2 must be pruned from defined/live"
        );
        assert!(
            !core.defined.contains(&sentinel_name) && !core.live.contains(&sentinel_name),
            "stale sentinel $err must be pruned from defined/live"
        );
        assert!(
            stage_b1.repr.is_rolled_back() && !stage_b1.repr.allows_native_repr(),
            "reset_for_retry must transition repr to RolledBack so native_types cannot re-commit"
        );
        assert_eq!(
            stage_b1.repr.report_block().map(|b| b.committed),
            Some(0),
            "rolled-back Applied repr must keep empty report_block accounting"
        );
        assert!(!core.table.contains_key(&fat_clone_name));
        assert!(!core.defined.contains(&fat_clone_name));
        assert!(!core.live.contains(&fat_clone_name));
        assert!(!core.indexes.items.contains_key(&fat_item_id));
        assert!(!stage_b1.fat_region.is_enabled());
        assert!(!core.indexes.heap().utf16_str_enabled);
        assert_eq!(core.names, vec![orig_name]);
        assert!(stage_b2.plan.is_empty());
    }

    #[test]
    fn prune_drops_assumptions_detects_every_post_repr_downgrade_and_allows_upgrades() {
        let unreg = HeapPlan {
            typed_heap_enabled: true,
            typed_heap_mode: crate::analysis::heap::TypedHeapMode::Unregistered,
            native_string_enabled: true,
            native_vec_enabled: true,
            raw_alloc_reachable: false,
            non_rc_raw_alloc_reachable: false,
            ..HeapPlan::default()
        };
        let blk = HeapPlan {
            typed_heap_enabled: false,
            typed_heap_mode: crate::analysis::heap::TypedHeapMode::BlkRegistered,
            native_string_enabled: true,
            native_vec_enabled: false,
            raw_alloc_reachable: true,
            non_rc_raw_alloc_reachable: true,
            ..HeapPlan::default()
        };
        let off = HeapPlan::default();
        let rc_raw_only = HeapPlan {
            raw_alloc_reachable: true,
            ..unreg.clone()
        };
        let no_nstr = HeapPlan {
            native_string_enabled: false,
            ..unreg.clone()
        };

        let a_unreg = PruneDropsAssumptions::from_heap(&unreg);
        let a_blk = PruneDropsAssumptions::from_heap(&blk);
        let a_off = PruneDropsAssumptions::from_heap(&off);
        let a_rc_raw = PruneDropsAssumptions::from_heap(&rc_raw_only);
        let a_no_nstr = PruneDropsAssumptions::from_heap(&no_nstr);

        assert!(a_unreg.downgraded_by(&a_blk));
        assert!(a_unreg.downgraded_by(&a_off));
        assert!(a_unreg.downgraded_by(&a_rc_raw));
        assert!(a_unreg.downgraded_by(&a_no_nstr));
        assert!(a_blk.downgraded_by(&a_off));

        assert!(!a_unreg.downgraded_by(&a_unreg));
        assert!(!a_off.downgraded_by(&a_blk));
        assert!(!a_blk.downgraded_by(&a_unreg));
        assert!(!a_off.downgraded_by(&a_unreg));

        // Newly disqualifying a `Vec` TypeId post-O must count as a downgrade, while retaining or
        // shrinking the disqualified set must not.
        let mut one_disq = unreg.clone();
        let mut ext1 = crate::analysis::heap::HeapPlanExt::default();
        ext1.vec_internally_accessed_types
            .insert(mires_object::jir::TypeId(101));
        one_disq.set_ext(ext1);
        let mut two_disq = unreg;
        let mut ext2 = crate::analysis::heap::HeapPlanExt::default();
        ext2.vec_internally_accessed_types
            .insert(mires_object::jir::TypeId(101));
        ext2.vec_internally_accessed_types
            .insert(mires_object::jir::TypeId(102));
        two_disq.set_ext(ext2);
        let a_one_disq = PruneDropsAssumptions::from_heap(&one_disq);
        let a_two_disq = PruneDropsAssumptions::from_heap(&two_disq);
        assert!(a_unreg.downgraded_by(&a_one_disq));
        assert!(a_one_disq.downgraded_by(&a_two_disq));
        assert!(!a_two_disq.downgraded_by(&a_one_disq));
        assert!(!a_one_disq.downgraded_by(&a_one_disq));
    }

    #[test]
    fn conservative_dev_heap_snapshot_keeps_sound_defaults() {
        for fat_str in [false, true] {
            let snap = super::HeapSnapshot::conservative_dev(fat_str);
            assert_eq!(
                snap.byte_views,
                crate::analysis::byte_views::ByteViewPlan::RawByteDerefs
            );
            assert!(!snap.heap.typed_heap_enabled);
            assert!(!snap.heap.native_string_enabled);
            assert!(!snap.heap.native_vec_enabled);
            assert!(snap.heap.raw_alloc_reachable);
            assert!(snap.heap.non_rc_raw_alloc_reachable);
            assert!(snap.heap.any_boxed);
            assert!(snap.heap.all_adts_boxed);
            assert!(snap.heap.all_non_adt_boxed);
            assert!(snap.heap.all_zst_fields_observed);
            assert_eq!(snap.heap.fat_str, fat_str);
            assert!(!snap.plain_box_only);
            assert!(snap.windowed_chunk_slice_params.is_empty());
            assert!(snap.has_int_to_ptr);
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end partition cache test builds two real JIR objects and checks cold/warm/corrupt/edit/opts invariants"
    )]
    fn partitioned_baseline_cold_warm_corrupt_and_invalidation_are_bit_identical() {
        use std::collections::BTreeMap;
        use std::fs;
        use std::sync::atomic::{AtomicU64, Ordering};

        use mires_object::index_vec::IndexVec;
        use mires_object::item::{
            read_object, write_object, ItemKind, JirItem, LinkItem, Linkage, ObjectIdentity,
        };
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
        use mires_object::jir::semantic::*;
        use mires_object::jir::types::*;
        use mires_object::jir::CallerLocation;

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let cache_dir = std::env::temp_dir().join(format!(
            "mires-driver-part-test-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        if cache_dir.exists() {
            fs::remove_dir_all(&cache_dir).expect("clean stale temp dir");
        }
        fs::create_dir_all(&cache_dir).expect("create temp dir");

        const U32: TypeId = TypeId(10);
        let u32_desc = || TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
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
        };
        let make_origins = |item_path, body: &Body| {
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
        };
        let u32_const = |v: u128| Operand {
            kind: OperandKind::Constant(Constant::Scalar { bits: v, bytes: 4 }),
            ty: U32,
        };
        let copy_u32 = |local: u32| Operand {
            kind: OperandKind::Copy(Place {
                local: LocalId(local),
                projection: Vec::new(),
                ty: U32,
            }),
            ty: U32,
        };
        let helper_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 20,
            },
            instantiation: 0,
        };
        let entry_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            instantiation: 0,
        };

        let build_helper_bytes = || -> Vec<u8> {
            let mut interns = Interns::new();
            interns.intern_type(u32_desc());
            let path = interns.intern_str("crate_lib::math::helper");
            let body = Body::Function(FnBody {
                item: helper_id,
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
                                left: copy_u32(1),
                                right: u32_const(7),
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
                        inline: InlineHint::None,
                    },
                },
            });
            let origins = make_origins(path, &body);
            let item = mires_object::item::JsItem::new_jir(
                JsName::new("helper$h2".to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::internal(),
                "crate_lib::math::helper".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[item],
                "crate_lib",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let build_entry_bytes = |add_const: u128| -> Vec<u8> {
            let mut interns = Interns::new();
            interns.intern_type(u32_desc());
            let path = interns.intern_str("crate_app::main::entry");
            let helper_link = interns.intern_str("helper$h2");
            let body = Body::Function(FnBody {
                item: entry_id,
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
                ]),
                blocks: IndexVec::from(vec![
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(DirectItemRef {
                                item: helper_id,
                                link_name: helper_link,
                            }),
                            semantic: CallSemantic::Ordinary,
                            arguments: vec![copy_u32(1)],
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
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy_u32(2),
                                    right: u32_const(add_const),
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
            let origins = make_origins(path, &body);
            let item = mires_object::item::JsItem::new_jir(
                JsName::new("entry$h1".to_owned()),
                ItemKind::Fn,
                BTreeSet::from([JsName::new("helper$h2".to_owned())]),
                Vec::new(),
                Linkage::exported("entry$h1".into()),
                "crate_app::main::entry".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[item],
                "crate_app",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let helper_bytes = build_helper_bytes();
        let entry_v1_bytes = build_entry_bytes(42);
        let entry_v2_bytes = build_entry_bytes(99);

        let load_fresh = |entry_bytes: &[u8]| -> BTreeMap<JsName, LinkItem> {
            let mut table = BTreeMap::new();
            for bytes in [entry_bytes, helper_bytes.as_slice()] {
                let read = read_object(bytes)
                    .expect("valid object")
                    .expect("mires object");
                for item in read.items {
                    table.insert(item.name.clone(), item);
                }
            }
            table
        };

        let reachable = vec![
            JsName::new("entry$h1".to_owned()),
            JsName::new("helper$h2".to_owned()),
        ];
        let opts = crate::opts::Opts::default();

        let render_table = |table: &BTreeMap<JsName, LinkItem>| -> String {
            let mut out = String::new();
            for name in &reachable {
                out.push_str(&table[name].js);
            }
            out
        };

        // 1. Uncached dev baseline reference.
        let mut uncached_table = load_fresh(&entry_v1_bytes);
        for item in uncached_table.values_mut() {
            assert!(item.jir.decode().expect("decode"));
        }
        let dcx_uncached = crate::diag::Sink::new();
        let uncached_run =
            super::run_with_opts(&dcx_uncached, &mut uncached_table, &reachable, &opts, None);
        assert_eq!(dcx_uncached.errors(), 0);
        let uncached_js = render_table(&uncached_table);

        // 2. Cold partitioned baseline cache run.
        let mut cold_table = load_fresh(&entry_v1_bytes);
        let dcx_cold = crate::diag::Sink::new();
        let cold_run = super::run_partitioned_baseline(
            &dcx_cold,
            &mut cold_table,
            &reachable,
            &opts,
            &cache_dir,
        );
        assert_eq!(dcx_cold.errors(), 0);
        assert_eq!(render_table(&cold_table), uncached_js);
        assert_eq!(cold_run.wide_byte_views(), uncached_run.wide_byte_views());
        assert_eq!(cold_run.fat_str(), uncached_run.fat_str());
        for name in &reachable {
            assert_eq!(cold_table[name].refs, uncached_table[name].refs);
            assert_eq!(cold_table[name].map, uncached_table[name].map);
        }

        // 3. Warm partitioned baseline cache run: bit-identical AND skips decoding non-exported helper!
        let mut warm_table = load_fresh(&entry_v1_bytes);
        assert!(warm_table["helper$h2"].jir.body().is_none());
        let dcx_warm = crate::diag::Sink::new();
        let warm_run = super::run_partitioned_baseline(
            &dcx_warm,
            &mut warm_table,
            &reachable,
            &opts,
            &cache_dir,
        );
        assert_eq!(dcx_warm.errors(), 0);
        assert_eq!(render_table(&warm_table), uncached_js);
        assert_eq!(warm_run.wide_byte_views(), uncached_run.wide_byte_views());
        assert_eq!(warm_run.fat_str(), uncached_run.fat_str());
        assert!(
            warm_table["helper$h2"].jir.body().is_none(),
            "cache-HIT non-exported partition item must not decode its JIR body"
        );

        // 4. Truncate/corrupt every `.part` file -> fail closed, recover bit-identically, and overwrite cache.
        let parts_dir = cache_dir.join("parts");
        let mut corrupted = 0usize;
        for entry in fs::read_dir(&parts_dir).expect("read parts dir") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|e| e.to_str()) == Some("part") {
                let bytes = fs::read(&path).expect("read part");
                fs::write(&path, &bytes[..bytes.len() / 2]).expect("truncate part");
                corrupted += 1;
            }
        }
        assert!(corrupted >= 2, "expected at least 2 cached partition files");

        let mut recovered_table = load_fresh(&entry_v1_bytes);
        let dcx_rec = crate::diag::Sink::new();
        let _rec_run = super::run_partitioned_baseline(
            &dcx_rec,
            &mut recovered_table,
            &reachable,
            &opts,
            &cache_dir,
        );
        assert_eq!(dcx_rec.errors(), 0);
        assert_eq!(render_table(&recovered_table), uncached_js);

        // Confirm overwritten cache heals cleanly into a zero-decode warm hit again.
        let mut healed_table = load_fresh(&entry_v1_bytes);
        let dcx_healed = crate::diag::Sink::new();
        let _healed_run = super::run_partitioned_baseline(
            &dcx_healed,
            &mut healed_table,
            &reachable,
            &opts,
            &cache_dir,
        );
        assert_eq!(dcx_healed.errors(), 0);
        assert_eq!(render_table(&healed_table), uncached_js);
        assert!(healed_table["helper$h2"].jir.body().is_none());

        // 5. Semantic edit in `crate_app::entry$h1` invalidates only entry and matches uncached v2.
        let mut uncached_v2 = load_fresh(&entry_v2_bytes);
        for item in uncached_v2.values_mut() {
            assert!(item.jir.decode().expect("decode v2"));
        }
        let dcx_u2 = crate::diag::Sink::new();
        let _u2_run = super::run_with_opts(&dcx_u2, &mut uncached_v2, &reachable, &opts, None);
        assert_eq!(dcx_u2.errors(), 0);
        let uncached_v2_js = render_table(&uncached_v2);
        assert_ne!(uncached_v2_js, uncached_js);

        let mut edited_table = load_fresh(&entry_v2_bytes);
        let dcx_edit = crate::diag::Sink::new();
        let _edit_run = super::run_partitioned_baseline(
            &dcx_edit,
            &mut edited_table,
            &reachable,
            &opts,
            &cache_dir,
        );
        assert_eq!(dcx_edit.errors(), 0);
        assert_eq!(render_table(&edited_table), uncached_v2_js);

        // 6. Option change (`minify = Locals`) invalidates cache and matches uncached minified JS.
        let mut min_opts = opts.clone();
        min_opts.minify = crate::opts::MinifyMode::Locals;
        let mut uncached_min = load_fresh(&entry_v2_bytes);
        for item in uncached_min.values_mut() {
            assert!(item.jir.decode().expect("decode min"));
        }
        let dcx_umin = crate::diag::Sink::new();
        let _umin = super::run_with_opts(&dcx_umin, &mut uncached_min, &reachable, &min_opts, None);
        assert_eq!(dcx_umin.errors(), 0);

        let mut cached_min = load_fresh(&entry_v2_bytes);
        let dcx_cmin = crate::diag::Sink::new();
        let _cmin = super::run_partitioned_baseline(
            &dcx_cmin,
            &mut cached_min,
            &reachable,
            &min_opts,
            &cache_dir,
        );
        assert_eq!(dcx_cmin.errors(), 0);
        assert_eq!(render_table(&cached_min), render_table(&uncached_min));

        fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
    }

    #[test]
    fn local_lowering_from_ir_estimate_preserves_fields() {
        use std::collections::BTreeSet;

        let direct_calls: BTreeSet<JsName> = [
            JsName::new("callee_a$h1".to_owned()),
            JsName::new("callee_b$h2".to_owned()),
        ]
        .into_iter()
        .collect();
        let loop_calls: BTreeSet<JsName> = [JsName::new("callee_b$h2".to_owned())]
            .into_iter()
            .collect();
        let estimate = crate::plan::ir_cost::AbiIrEstimate {
            bytes: 384,
            alloc: (5, 2, 144),
            direct_calls: direct_calls.clone(),
            loop_calls: loop_calls.clone(),
        };

        let lowering = super::LocalLowering::from_ir_estimate(estimate);
        assert_eq!(lowering.bytes, 384);
        assert_eq!(lowering.alloc, (5, 2, 144));
        assert_eq!(lowering.direct_calls, direct_calls);
        assert_eq!(lowering.loop_calls, loop_calls);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds a real two-function JIR object to verify LocalAbiScreener under both Analytical and Exact cost modes plus fail-closed handling"
    )]
    fn local_abi_screener_supports_analytical_and_exact_modes_and_fails_closed() {
        use std::collections::BTreeMap;

        use mires_object::index_vec::IndexVec;
        use mires_object::item::{
            read_object, write_object, ItemKind, JirItem, Linkage, ObjectIdentity,
        };
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
        use mires_object::jir::semantic::*;
        use mires_object::jir::types::*;
        use mires_object::jir::CallerLocation;

        const U32: TypeId = TypeId(10);
        const PAIR: TypeId = TypeId(11);

        let u32_desc = TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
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
        };
        let pair_desc = TypeDescriptor {
            id: PAIR,
            name: None,
            kind: TypeKind::Tuple(vec![U32, U32]),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: PAIR,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U32,
                        offset: 4,
                    },
                ],
            },
        };

        let mut interns = Interns::new();
        interns.intern_type(u32_desc);
        interns.intern_type(pair_desc);
        let caller_path = interns.intern_str("crate_app::caller");
        let callee_path = interns.intern_str("crate_app::callee");
        let callee_link = interns.intern_str("callee$h2");

        let make_origins = |item_path, body: &Body| {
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
        };
        let copy = |local: u32, ty: TypeId| Operand {
            kind: OperandKind::Copy(Place {
                local: LocalId(local),
                projection: Vec::new(),
                ty,
            }),
            ty,
        };
        let callee_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 2,
            },
            instantiation: 0,
        };
        let caller_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 0,
        };

        let callee_body = Body::Function(FnBody {
            item: callee_id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: PAIR,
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
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(Operand {
                                kind: OperandKind::Copy(Place {
                                    local: LocalId(1),
                                    projection: vec![Projection::Field { field: 0, ty: U32 }],
                                    ty: U32,
                                }),
                                ty: U32,
                            }),
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(3),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(Operand {
                                kind: OperandKind::Copy(Place {
                                    local: LocalId(1),
                                    projection: vec![Projection::Field { field: 1, ty: U32 }],
                                    ty: U32,
                                }),
                                ty: U32,
                            }),
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy(2, U32),
                                right: copy(3, U32),
                            },
                        },
                    },
                ],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![PAIR],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let caller_body = Body::Function(FnBody {
            item: caller_id,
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
                    ty: PAIR,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: PAIR,
                            },
                            value: Rvalue::Aggregate {
                                kind: AggregateKind::Tuple,
                                result: PAIR,
                                operands: vec![
                                    copy(1, U32),
                                    Operand {
                                        kind: OperandKind::Constant(Constant::Scalar {
                                            bits: 9,
                                            bytes: 4,
                                        }),
                                        ty: U32,
                                    },
                                ],
                            },
                        },
                    }],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: callee_id,
                            link_name: callee_link,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![Operand {
                            kind: OperandKind::Move(Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: PAIR,
                            }),
                            ty: PAIR,
                        }],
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

        let caller_name = JsName::new("caller$h1".to_owned());
        let callee_name = JsName::new("callee$h2".to_owned());
        let caller_origins = make_origins(caller_path, &caller_body);
        let callee_origins = make_origins(callee_path, &callee_body);
        let caller_item = mires_object::item::JsItem::new_jir(
            caller_name.clone(),
            ItemKind::Fn,
            BTreeSet::from([callee_name.clone()]),
            Vec::new(),
            Linkage::exported("caller$h1".into()),
            "crate_app::caller".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: caller_body,
                origins: caller_origins,
            }),
        );
        let callee_item = mires_object::item::JsItem::new_jir(
            callee_name.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate_app::callee".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: callee_body,
                origins: callee_origins,
            }),
        );
        let bytes = write_object(
            &[caller_item, callee_item],
            "crate_app",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        let read = read_object(&bytes)
            .expect("valid object")
            .expect("mires object");
        let mut table = BTreeMap::new();
        for mut item in read.items {
            assert!(item.jir.decode().expect("decode"));
            table.insert(item.name.clone(), item);
        }

        let opts = crate::opts::Opts {
            optimizer: crate::opts::OptimizerConfig::on(),
            flat_abi: true,
            ..crate::opts::Opts::default()
        };
        let (items, drop_glue) = super::item_index(&table);
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let heap = HeapPlan::default();
        let ctx = super::Ctx {
            opts: &opts,
            items: &items,
            drop_glue: &drop_glue,
            vtables: &vtables,
            byte_views: crate::analysis::byte_views::ByteViewPlan::RawByteDerefs,
            heap: &heap,
            fat_str: false,
            track_panic_unwind: false,
        };
        let names = vec![caller_name.clone(), callee_name.clone()];
        let funcs = super::build_funcs(&table, &names, &ctx);

        let mut candidate = crate::plan::abi_flat::AbiPlan::for_target_test(
            callee_id,
            callee_name.clone(),
            crate::plan::abi_flat::FlatSig {
                params: vec![Some(crate::plan::abi_flat::FlatParam::aggregate(
                    PAIR,
                    vec![U32, U32],
                    vec![0, 1],
                    crate::plan::abi_flat::ParamAccess::ByValue,
                ))],
                ..crate::plan::abi_flat::FlatSig::default()
            },
        );
        candidate.add_test_callers(callee_id, [caller_name.clone()]);

        let screener = super::LocalAbiScreener::new(&table, &funcs, &opts, &candidate);
        assert!(screener.baseline_lowering(&caller_name).is_some());
        assert!(screener.baseline_lowering(&callee_name).is_some());
        assert_eq!(
            screener.screen_local(&crate::plan::abi_flat::AbiPlan::default()),
            Some(crate::plan::physical_cost::LocalDelta::default())
        );
        let delta = screener
            .screen_local(&candidate)
            .expect("valid flat aggregate rewrite should measure cleanly");
        assert!(delta.before_min > 0);
        assert!(
            delta.delta_alloc < 0,
            "flattening freshly constructed (u32, u32) pair must eliminate its allocation: {delta:?}"
        );

        let mut declined_funcs = funcs;
        declined_funcs.insert(
            caller_name,
            Err(crate::jir::decline::Decline::Lower(
                crate::jir::decline::LowerDecline::Other {
                    op: crate::jir::decline::OpClass::Region,
                    detail: "injected decline".to_owned(),
                },
            )),
        );
        let screener = super::LocalAbiScreener::new(&table, &declined_funcs, &opts, &candidate);
        assert_eq!(
            screener.screen_local(&candidate),
            None,
            "touched declined function must fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "fixture constructs core, referenced, unreferenced, vtable, and drop-glue items to compare scoped vs full index lookups"
    )]
    fn scoped_build_indexes_matches_full_including_unrefd_item_id_fallback() {
        use std::collections::BTreeMap;

        use mires_object::index_vec::IndexVec;
        use mires_object::item::{
            read_object, write_object, ItemKind, JirItem, LinkItem, Linkage, ObjectIdentity,
        };
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
        use mires_object::jir::semantic::*;
        use mires_object::jir::types::*;
        use mires_object::jir::CallerLocation;

        const U32: TypeId = TypeId(10);
        const REF_U32: TypeId = TypeId(11);
        const DYN_TRAIT: TypeId = TypeId(12);
        const REF_DYN: TypeId = TypeId(13);

        let trait_def = DefinitionId {
            crate_id: 1,
            local_hash: 500,
        };
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let add_types = |interns: &mut Interns| {
            interns.intern_type(TypeDescriptor {
                id: U32,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, align4),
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
            });
            interns.intern_type(TypeDescriptor {
                id: REF_U32,
                name: None,
                kind: TypeKind::Reference {
                    pointee: U32,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: REF_U32,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: Some(PointerForm::Slot),
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
            interns.intern_type(TypeDescriptor {
                id: DYN_TRAIT,
                name: None,
                kind: TypeKind::Dynamic {
                    principal: Some(trait_def),
                    auto: Vec::new(),
                },
                layout: LayoutFacts::unsized_layout(0, align4),
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: DYN_TRAIT,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
            interns.intern_type(TypeDescriptor {
                id: REF_DYN,
                name: None,
                kind: TypeKind::Reference {
                    pointee: DYN_TRAIT,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align4),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: REF_DYN,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: Some(PointerForm::FatDyn),
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
        };

        let make_origins = |item_path, body: &Body| {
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
        };

        let mk_id = |crate_id: u64, local_hash: u64| ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash,
            },
            instantiation: u128::from(local_hash),
        };
        let leaf_fn = |item: ItemId, semantic: BodySemantic| {
            Body::Function(FnBody {
                item,
                locals: IndexVec::from(vec![Local {
                    role: LocalRole::Return,
                    ty: U32,
                }]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
                semantic,
                signature: Signature {
                    arguments: Vec::new(),
                    result: U32,
                    abi: AbiSignature {
                        parameters: 0,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
            })
        };

        let core_id = mk_id(99, 1);
        let refd_id = mk_id(1, 2);
        let unrefd_id = mk_id(1, 3);
        let unrelated_id = mk_id(2, 4);
        let vt_id = mk_id(1, 5);
        let vt_method_id = mk_id(1, 6);
        let drop_glue_id = mk_id(1, 7);
        let caller_plain_id = mk_id(1, 8);
        let caller_rich_id = mk_id(1, 9);

        let core_name = JsName::new("core$str$len$h1".to_owned());
        let refd_name = JsName::new("app$refd$h2".to_owned());
        let unrefd_name = JsName::new("app$unrefd$h3".to_owned());
        let unrelated_name = JsName::new("other$unused$h4".to_owned());
        let vt_name = JsName::new("app$vtable$h5".to_owned());
        let vt_method_name = JsName::new("app$vt_method$h6".to_owned());
        let drop_glue_name = JsName::new("app$drop_u32$h7".to_owned());
        let caller_plain_name = JsName::new("app$caller_plain$h8".to_owned());
        let caller_rich_name = JsName::new("app$caller_rich$h9".to_owned());

        // Core object with an authenticated `StandardOperation::StrLen` body.
        let core_bytes = {
            let mut interns = Interns::new();
            add_types(&mut interns);
            let path = interns.intern_str("core::str::len");
            let body = leaf_fn(core_id, BodySemantic::Standard(StandardOperation::StrLen));
            let origins = make_origins(path, &body);
            let item = mires_object::item::JsItem::new_jir(
                core_name,
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::internal(),
                "core::str::len".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[item],
                "core",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        // App object with referenced, unreferenced (with missing alias link_name), unrelated,
        // vtable, drop glue, and two callers (plain vs pointer-coercion + host).
        let app_bytes = {
            let mut interns = Interns::new();
            add_types(&mut interns);
            let refd_link = interns.intern_str(refd_name.as_str());
            let missing_alias_link = interns.intern_str("app$missing_alias$h999");
            let vt_method_link = interns.intern_str(vt_method_name.as_str());
            let host_marker = interns.intern_str("new");

            let mk_js = |interns: &mut Interns,
                         name: &JsName,
                         kind: ItemKind,
                         refs: BTreeSet<JsName>,
                         debug_path: &str,
                         body: Body| {
                let p = interns.intern_str(debug_path);
                let origins = make_origins(p, &body);
                mires_object::item::JsItem::new_jir(
                    name.clone(),
                    kind,
                    refs,
                    Vec::new(),
                    Linkage::internal(),
                    debug_path.to_owned(),
                    mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
                )
            };

            let caller_plain_body = Body::Function(FnBody {
                item: caller_plain_id,
                locals: IndexVec::from(vec![Local {
                    role: LocalRole::Return,
                    ty: U32,
                }]),
                blocks: IndexVec::from(vec![
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(DirectItemRef {
                                item: refd_id,
                                link_name: refd_link,
                            }),
                            semantic: CallSemantic::Ordinary,
                            arguments: Vec::new(),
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
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(DirectItemRef {
                                item: unrefd_id,
                                link_name: missing_alias_link,
                            }),
                            semantic: CallSemantic::Ordinary,
                            arguments: Vec::new(),
                            destination: Place {
                                local: LocalId(0),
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
                        statements: Vec::new(),
                        terminator: Terminator::Return,
                    },
                ]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: U32,
                    abi: AbiSignature::default(),
                },
            });

            let caller_rich_body = Body::Function(FnBody {
                item: caller_rich_id,
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: REF_U32,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: REF_DYN,
                    },
                ]),
                blocks: IndexVec::from(vec![
                    BasicBlock {
                        cleanup: false,
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(2),
                                    projection: Vec::new(),
                                    ty: REF_DYN,
                                },
                                value: Rvalue::Cast {
                                    kind: CastKind::PointerCoercion,
                                    value: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(1),
                                            projection: Vec::new(),
                                            ty: REF_U32,
                                        }),
                                        ty: REF_U32,
                                    },
                                    result: REF_DYN,
                                },
                            },
                        }],
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(DirectItemRef {
                                item: refd_id,
                                link_name: refd_link,
                            }),
                            semantic: CallSemantic::Host(HostPayload::Map {
                                marker: host_marker,
                            }),
                            arguments: Vec::new(),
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
                    arguments: vec![REF_U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
            });

            let vt_body = Body::Vtable(VtableBody {
                item: vt_id,
                concrete: U32,
                trait_ref: Some(trait_def),
                drop_in_place: None,
                size: 4,
                align: align4,
                methods: vec![VtableMethod::Method(DirectItemRef {
                    item: vt_method_id,
                    link_name: vt_method_link,
                })],
            });

            let items = vec![
                mk_js(
                    &mut interns,
                    &refd_name,
                    ItemKind::Fn,
                    BTreeSet::new(),
                    "app::refd",
                    leaf_fn(refd_id, BodySemantic::Ordinary),
                ),
                mk_js(
                    &mut interns,
                    &unrefd_name,
                    ItemKind::Fn,
                    BTreeSet::new(),
                    "app::unrefd",
                    leaf_fn(unrefd_id, BodySemantic::Ordinary),
                ),
                mk_js(
                    &mut interns,
                    &unrelated_name,
                    ItemKind::Fn,
                    BTreeSet::new(),
                    "other::unused",
                    leaf_fn(unrelated_id, BodySemantic::Ordinary),
                ),
                mk_js(
                    &mut interns,
                    &vt_method_name,
                    ItemKind::Fn,
                    BTreeSet::new(),
                    "app::vt_method",
                    leaf_fn(vt_method_id, BodySemantic::Ordinary),
                ),
                mk_js(
                    &mut interns,
                    &vt_name,
                    ItemKind::Vtable,
                    BTreeSet::from([vt_method_name]),
                    "app::vtable",
                    vt_body,
                ),
                mk_js(
                    &mut interns,
                    &drop_glue_name,
                    ItemKind::Fn,
                    BTreeSet::new(),
                    "app::drop_u32",
                    leaf_fn(drop_glue_id, BodySemantic::drop_glue(U32)),
                ),
                // Deliberately omit `unrefd_name` from `refs` to exercise the fail-closed fallback.
                mk_js(
                    &mut interns,
                    &caller_plain_name,
                    ItemKind::Fn,
                    BTreeSet::from([refd_name.clone()]),
                    "app::caller_plain",
                    caller_plain_body,
                ),
                mk_js(
                    &mut interns,
                    &caller_rich_name,
                    ItemKind::Fn,
                    BTreeSet::from([refd_name.clone()]),
                    "app::caller_rich",
                    caller_rich_body,
                ),
            ];
            write_object(
                &items,
                "app",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for bytes in [&core_bytes, &app_bytes] {
            let read = read_object(bytes)
                .expect("valid object")
                .expect("mires object");
            for mut item in read.items {
                assert!(item.jir.decode().expect("decode"));
                table.insert(item.name.clone(), item);
            }
        }
        // Keep `unrefd_name` absent from `caller_plain.refs` after object decode.
        table
            .get_mut(&caller_plain_name)
            .expect("caller_plain present")
            .refs = BTreeSet::from([refd_name]);

        let (full_items, full_drop_glue) = super::item_index(&table);
        let full_vtables = super::vtable_index(&table);

        let assert_entry_eq = |scoped: &super::ItemIndex, id: ItemId| {
            let a = scoped.get(&id).expect("scoped index must contain item");
            let e = full_items.get(&id).expect("full index must contain item");
            assert_eq!(a.name, e.name);
            assert_eq!(a.params, e.params);
            assert_eq!(a.result, e.result);
            assert_eq!(a.arguments, e.arguments);
            assert_eq!(a.caller_location, e.caller_location);
            assert_eq!(a.caller_location_def, e.caller_location_def);
            assert_eq!(a.is_core, e.is_core);
            assert_eq!(a.is_zst_closure_receiver, e.is_zst_closure_receiver);
            assert_eq!(a.standard, e.standard);
        };

        // 1. Plain caller: finds referenced item, fail-closed unreferenced item, and core crate,
        //    skips unrelated item, and reports no vtable / drop-glue demand.
        let scoped_plain = super::build_scoped_indexes_inner(&table, &[caller_plain_name], None);
        assert!(!scoped_plain.needs_vtable);
        assert!(!scoped_plain.needs_drop_glue);
        assert_entry_eq(&scoped_plain.items, caller_plain_id);
        assert_entry_eq(&scoped_plain.items, refd_id);
        assert_entry_eq(&scoped_plain.items, unrefd_id);
        assert_entry_eq(&scoped_plain.items, core_id);
        assert!(scoped_plain.items[&core_id].is_core);
        assert!(!scoped_plain.items[&refd_id].is_core);
        assert!(!scoped_plain.items.contains_key(&unrelated_id));

        // 2. Pointer-coercion + host caller: detects vtable & drop-glue demand and matches full
        //    vtable / drop-glue lookups once populated.
        let mut scoped_rich = super::build_scoped_indexes_inner(&table, &[caller_rich_name], None);
        assert!(scoped_rich.needs_vtable);
        assert!(scoped_rich.needs_drop_glue);
        assert_entry_eq(&scoped_rich.items, caller_rich_id);
        assert_entry_eq(&scoped_rich.items, refd_id);
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        super::populate_dev_vtables_and_drop_glues(
            &table,
            &live,
            scoped_rich.needs_vtable,
            scoped_rich.needs_drop_glue,
            &mut scoped_rich.vtables,
            &mut scoped_rich.drop_glue,
        );
        assert_eq!(
            scoped_rich.vtables.get(&(U32, Some(trait_def))),
            full_vtables.get(&(U32, Some(trait_def)))
        );
        assert_eq!(scoped_rich.drop_glue.get(&U32), full_drop_glue.get(&U32));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds a multi-item JIR fixture mixing hoist-free loops, shared constant arrays, and statics to prove streaming == batch hoisting bit-for-bit"
    )]
    fn pipelined_streaming_lower_matches_batch_hoist_bit_for_bit() {
        use std::collections::{BTreeMap, BTreeSet};

        use mires_object::index_vec::IndexVec;
        use mires_object::item::{
            read_object, write_object, ItemKind, JirItem, LinkItem, Linkage, ObjectIdentity,
        };
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
        use mires_object::jir::semantic::*;
        use mires_object::jir::types::*;
        use mires_object::jir::CallerLocation;

        use crate::link::hoist_consts::{HoistSkippedSummary, SparseLoweredRow};
        use crate::opts::{OptimizerConfig, Opts};
        use crate::plan::abi_flat::AbiPlan;
        use crate::plan::flat_i64_array::FlatI64ArrayPlan;
        use crate::plan::pod_flat::PodFlatPlan;
        use crate::plan::soa_vec::SoaPlan;

        const U32: TypeId = TypeId(1);
        const BOOL: TypeId = TypeId(2);
        const USIZE: TypeId = TypeId(3);
        const ARR4_U32: TypeId = TypeId(4);
        const REF_ARR4_U32: TypeId = TypeId(5);
        const FN_PURE: TypeId = TypeId(6);
        const FN_HOIST_A: TypeId = TypeId(7);
        const FN_HOIST_B: TypeId = TypeId(8);

        let mk_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: h,
            },
            instantiation: u128::from(h),
        };
        let entry_id = mk_id(10);
        let pure_id = mk_id(11);
        let hoist_a_id = mk_id(12);
        let hoist_b_id = mk_id(13);
        let static_id = mk_id(14);

        let mut interns = Interns::new();
        let entry_s = interns.intern_str("entry$h0");
        let pure_s = interns.intern_str("pure_loop$h1");
        let hoist_a_s = interns.intern_str("hoist_a$h2");
        let hoist_b_s = interns.intern_str("hoist_b$h3");
        let static_s = interns.intern_str("STATIC_ARR$h4");

        let empty_js = |peeled: TypeId| JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        };
        let int_desc = |id: TypeId, width: IntWidth, size: u64| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width,
            },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::MIN),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width,
                }),
                ..empty_js(id)
            },
        };
        let bool_desc = TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: empty_js(BOOL),
        };
        let arr_desc = TypeDescriptor {
            id: ARR4_U32,
            name: None,
            kind: TypeKind::Array {
                element: U32,
                length: 4,
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::MIN),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..empty_js(ARR4_U32)
            },
        };
        let ref_arr_desc = TypeDescriptor {
            id: REF_ARR4_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: ARR4_U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: JsFacts {
                pointer_form: Some(PointerForm::Thin),
                ..empty_js(REF_ARR4_U32)
            },
        };
        let fn_desc = |id: TypeId, h: u64, item: ItemId, link_name| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::FnDef {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: h,
                },
                sig: mires_object::jir::interns::SigId(0),
                instance: Some(DirectItemRef { item, link_name }),
            },
            layout: LayoutFacts::zst(),
            js: empty_js(id),
        };
        for desc in [
            int_desc(U32, IntWidth::W32, 4),
            bool_desc,
            int_desc(USIZE, IntWidth::W32, 4),
            arr_desc,
            ref_arr_desc,
            fn_desc(FN_PURE, 11, pure_id, pure_s),
            fn_desc(FN_HOIST_A, 12, hoist_a_id, hoist_a_s),
            fn_desc(FN_HOIST_B, 13, hoist_b_id, hoist_b_s),
        ] {
            interns.types.insert(desc);
        }

        let place = |local: u32, ty: TypeId, proj: Vec<Projection>| Place {
            local: LocalId(local),
            projection: proj,
            ty,
        };
        let copy = |local: u32, ty: TypeId| Operand {
            ty,
            kind: OperandKind::Copy(place(local, ty, Vec::new())),
        };
        let u32_c = |v: u128| Operand {
            ty: U32,
            kind: OperandKind::Constant(Constant::Scalar { bits: v, bytes: 4 }),
        };
        let usize_c = |v: u128| Operand {
            ty: USIZE,
            kind: OperandKind::Constant(Constant::Scalar { bits: v, bytes: 4 }),
        };
        let assign = |dest: u32, ty: TypeId, value: Rvalue| Statement {
            kind: StatementKind::Assign {
                destination: place(dest, ty, Vec::new()),
                value,
            },
        };

        // 1. `STATIC_ARR$h4: [u32; 4] = [100, 200, 300, 400]` (lowered in pre-wave).
        let static_body = Body::Static(StaticBody {
            item: static_id,
            ty: ARR4_U32,
            init: ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 100,
                    bytes: 4,
                },
                ConstTree::Scalar {
                    bits: 200,
                    bytes: 4,
                },
                ConstTree::Scalar {
                    bits: 300,
                    bytes: 4,
                },
                ConstTree::Scalar {
                    bits: 400,
                    bytes: 4,
                },
            ]),
            mutable: false,
        });

        // 2. `pure_loop$h1(n: u32) -> u32`: pure arithmetic loop with ZERO constants/statics/tags
        //    (must be classified `HoistPreScan::Skip` and streamed/dropped in Stage 5).
        let pure_body = Body::Function(FnBody {
            item: pure_id,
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
                }, // acc
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                }, // i
                Local {
                    role: LocalRole::Temporary,
                    ty: BOOL,
                }, // cond
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                }, // tmp
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        assign(2, U32, Rvalue::Use(u32_c(0))),
                        assign(3, U32, Rvalue::Use(u32_c(0))),
                    ],
                    terminator: Terminator::Goto(BlockId(1)),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![assign(
                        4,
                        BOOL,
                        Rvalue::Binary {
                            op: BinaryOp::Lt,
                            left: copy(3, U32),
                            right: copy(1, U32),
                        },
                    )],
                    terminator: Terminator::Switch {
                        discriminant: copy(4, BOOL),
                        targets: vec![(0, BlockId(3))],
                        otherwise: BlockId(2),
                    },
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        assign(
                            5,
                            U32,
                            Rvalue::Binary {
                                op: BinaryOp::Mul,
                                left: copy(3, U32),
                                right: u32_c(3),
                            },
                        ),
                        assign(
                            2,
                            U32,
                            Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy(2, U32),
                                right: copy(5, U32),
                            },
                        ),
                        assign(
                            3,
                            U32,
                            Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy(3, U32),
                                right: u32_c(1),
                            },
                        ),
                    ],
                    terminator: Terminator::Goto(BlockId(1)),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![assign(0, U32, Rvalue::Use(copy(2, U32)))],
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
                    inline: InlineHint::Never,
                },
            },
        });

        // 3. `hoist_a$h2` & `hoist_b$h3`: loop indexing shared constant array `[10, 20, 30, 40]`
        //    plus reading `STATIC_ARR$h4[0]`, triggering `hoist_consts::run_sparse`.
        let shared_arr_const = || Operand {
            ty: ARR4_U32,
            kind: OperandKind::Constant(Constant::Memory(ConstTree::Aggregate(vec![
                ConstTree::Scalar { bits: 10, bytes: 4 },
                ConstTree::Scalar { bits: 20, bytes: 4 },
                ConstTree::Scalar { bits: 30, bytes: 4 },
                ConstTree::Scalar { bits: 40, bytes: 4 },
            ]))),
        };
        let static_ref_op = || Operand {
            ty: REF_ARR4_U32,
            kind: OperandKind::Constant(Constant::Pointer {
                target: GlobalReference::Static(StaticRef {
                    definition: static_id.definition,
                    link_name: static_s,
                }),
                offset: 0,
            }),
        };
        let mk_hoist_fn = |id: ItemId, xor_mask: u128| {
            Body::Function(FnBody {
                item: id,
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: USIZE,
                    }, // n
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    }, // acc
                    Local {
                        role: LocalRole::Temporary,
                        ty: USIZE,
                    }, // i
                    Local {
                        role: LocalRole::Temporary,
                        ty: BOOL,
                    }, // cond
                    Local {
                        role: LocalRole::Temporary,
                        ty: ARR4_U32,
                    }, // table
                    Local {
                        role: LocalRole::Temporary,
                        ty: USIZE,
                    }, // idx
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    }, // elem
                    Local {
                        role: LocalRole::Temporary,
                        ty: REF_ARR4_U32,
                    }, // static_ref
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    }, // static_elem
                ]),
                blocks: IndexVec::from(vec![
                    BasicBlock {
                        cleanup: false,
                        statements: vec![
                            assign(2, U32, Rvalue::Use(u32_c(0))),
                            assign(3, USIZE, Rvalue::Use(usize_c(0))),
                            assign(8, REF_ARR4_U32, Rvalue::Use(static_ref_op())),
                            assign(
                                9,
                                U32,
                                Rvalue::Use(Operand {
                                    ty: U32,
                                    kind: OperandKind::Copy(place(
                                        8,
                                        U32,
                                        vec![
                                            Projection::Deref,
                                            Projection::ConstantIndex {
                                                offset: 0,
                                                min_length: 4,
                                                from_end: false,
                                            },
                                        ],
                                    )),
                                }),
                            ),
                        ],
                        terminator: Terminator::Goto(BlockId(1)),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: vec![assign(
                            4,
                            BOOL,
                            Rvalue::Binary {
                                op: BinaryOp::Lt,
                                left: copy(3, USIZE),
                                right: copy(1, USIZE),
                            },
                        )],
                        terminator: Terminator::Switch {
                            discriminant: copy(4, BOOL),
                            targets: vec![(0, BlockId(3))],
                            otherwise: BlockId(2),
                        },
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: vec![
                            assign(5, ARR4_U32, Rvalue::Use(shared_arr_const())),
                            assign(
                                6,
                                USIZE,
                                Rvalue::Binary {
                                    op: BinaryOp::BitAnd,
                                    left: copy(3, USIZE),
                                    right: usize_c(3),
                                },
                            ),
                            assign(
                                7,
                                U32,
                                Rvalue::Use(Operand {
                                    ty: U32,
                                    kind: OperandKind::Copy(place(
                                        5,
                                        U32,
                                        vec![Projection::Index(LocalId(6))],
                                    )),
                                }),
                            ),
                            assign(
                                7,
                                U32,
                                Rvalue::Binary {
                                    op: BinaryOp::BitXor,
                                    left: copy(7, U32),
                                    right: u32_c(xor_mask),
                                },
                            ),
                            assign(
                                2,
                                U32,
                                Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy(2, U32),
                                    right: copy(7, U32),
                                },
                            ),
                            assign(
                                3,
                                USIZE,
                                Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy(3, USIZE),
                                    right: usize_c(1),
                                },
                            ),
                        ],
                        terminator: Terminator::Goto(BlockId(1)),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: vec![assign(
                            0,
                            U32,
                            Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy(2, U32),
                                right: copy(9, U32),
                            },
                        )],
                        terminator: Terminator::Return,
                    },
                ]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![USIZE],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Never,
                    },
                },
            })
        };
        let hoist_a_body = mk_hoist_fn(hoist_a_id, 1);
        let hoist_b_body = mk_hoist_fn(hoist_b_id, 2);

        // 4. `entry$h0(n: u32) -> u32`: calls `pure_loop$h1`, `hoist_a$h2`, and `hoist_b$h3`.
        let entry_body = Body::Function(FnBody {
            item: entry_id,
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
                    ty: USIZE,
                },
                Local {
                    role: LocalRole::Temporary,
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
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![assign(
                        2,
                        USIZE,
                        Rvalue::Cast {
                            kind: CastKind::IntToInt,
                            value: copy(1, U32),
                            result: USIZE,
                        },
                    )],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: pure_id,
                            link_name: pure_s,
                        }),
                        arguments: vec![copy(1, U32)],
                        destination: place(3, U32, Vec::new()),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: hoist_a_id,
                            link_name: hoist_a_s,
                        }),
                        arguments: vec![copy(2, USIZE)],
                        destination: place(4, U32, Vec::new()),
                        target: Some(BlockId(2)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: hoist_b_id,
                            link_name: hoist_b_s,
                        }),
                        arguments: vec![copy(2, USIZE)],
                        destination: place(5, U32, Vec::new()),
                        target: Some(BlockId(3)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        assign(
                            6,
                            U32,
                            Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy(3, U32),
                                right: copy(4, U32),
                            },
                        ),
                        assign(
                            0,
                            U32,
                            Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy(6, U32),
                                right: copy(5, U32),
                            },
                        ),
                    ],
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

        let body_origins = |item_path, body: &Body| {
            let stmt_count: usize = body
                .function_blocks()
                .iter()
                .map(|b| b.statements.len())
                .sum();
            let make_origin = |kind| Origin {
                kind,
                source: None,
                local_name: None,
                inline_stack: Vec::new(),
            };
            OriginTable {
                origins: IndexVec::from(vec![
                    make_origin(OriginKind::Statement),
                    make_origin(OriginKind::Terminator),
                    make_origin(OriginKind::Local),
                ]),
                statements: vec![OriginId(0); stmt_count],
                terminators: IndexVec::from(vec![OriginId(1); body.function_blocks().len()]),
                locals: IndexVec::from(vec![OriginId(2); body.function_locals().len()]),
                item_path,
                root: None,
            }
        };

        let js_items = vec![
            mires_object::item::JsItem::new_jir(
                JsName::new("entry$h0".to_owned()),
                ItemKind::Fn,
                BTreeSet::from([
                    JsName::new("pure_loop$h1".to_owned()),
                    JsName::new("hoist_a$h2".to_owned()),
                    JsName::new("hoist_b$h3".to_owned()),
                ]),
                Vec::new(),
                Linkage::exported("entry$h0".into()),
                "test::entry$h0".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem {
                    origins: body_origins(entry_s, &entry_body),
                    body: entry_body,
                }),
            ),
            mires_object::item::JsItem::new_jir(
                JsName::new("pure_loop$h1".to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::internal(),
                "test::pure_loop$h1".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem {
                    origins: body_origins(pure_s, &pure_body),
                    body: pure_body,
                }),
            ),
            mires_object::item::JsItem::new_jir(
                JsName::new("hoist_a$h2".to_owned()),
                ItemKind::Fn,
                BTreeSet::from([JsName::new("STATIC_ARR$h4".to_owned())]),
                Vec::new(),
                Linkage::internal(),
                "test::hoist_a$h2".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem {
                    origins: body_origins(hoist_a_s, &hoist_a_body),
                    body: hoist_a_body,
                }),
            ),
            mires_object::item::JsItem::new_jir(
                JsName::new("hoist_b$h3".to_owned()),
                ItemKind::Fn,
                BTreeSet::from([JsName::new("STATIC_ARR$h4".to_owned())]),
                Vec::new(),
                Linkage::internal(),
                "test::hoist_b$h3".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem {
                    origins: body_origins(hoist_b_s, &hoist_b_body),
                    body: hoist_b_body,
                }),
            ),
            mires_object::item::JsItem::new_jir(
                JsName::new("STATIC_ARR$h4".to_owned()),
                ItemKind::Static,
                BTreeSet::new(),
                Vec::new(),
                Linkage::internal(),
                "test::STATIC_ARR$h4".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem {
                    origins: body_origins(static_s, &static_body),
                    body: static_body,
                }),
            ),
        ];

        let obj_bytes = write_object(
            &js_items,
            "test",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        let read = read_object(&obj_bytes)
            .expect("valid object")
            .expect("mires object");
        let mut pristine: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for mut item in read.items {
            assert!(item.jir.decode_with_origins(true).expect("decode"));
            pristine.insert(item.name.clone(), item);
        }

        let names: Vec<JsName> = vec![
            JsName::new("entry$h0".to_owned()),
            JsName::new("pure_loop$h1".to_owned()),
            JsName::new("hoist_a$h2".to_owned()),
            JsName::new("hoist_b$h3".to_owned()),
            JsName::new("STATIC_ARR$h4".to_owned()),
        ];
        let opts = Opts {
            optimizer: OptimizerConfig::on(),
            ..Opts::default()
        };

        let (items_idx, drop_glue_idx, vtables_idx) = super::item_and_vtable_index_full(&pristine);
        let heap = crate::analysis::heap::HeapPlan::default();
        let ctx = super::Ctx {
            opts: &opts,
            items: &items_idx,
            drop_glue: &drop_glue_idx,
            vtables: &vtables_idx,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            heap: &heap,
            fat_str: false,
            track_panic_unwind: false,
        };
        let pre_funcs = super::build_funcs(&pristine, &names, &ctx);
        let plan = AbiPlan::default();
        let rewritten_batch = plan.rewrite_verified(pre_funcs.clone(), &pristine);
        let rewritten_stream = plan.rewrite_verified(pre_funcs, &pristine);

        let repr = super::ReprOutcome::default();
        let soa = SoaPlan::default();
        let pod_flat = PodFlatPlan::default();
        let flat_i64_array = FlatI64ArrayPlan::default();
        let fat_region = super::InstalledFatRegion::default();
        let fat_str_opt = crate::lower::bstr::FatStrOptCtx::default();
        let windowed = BTreeMap::new();
        let defined_init: BTreeSet<JsName> = pristine.keys().cloned().collect();
        let live_init: BTreeSet<JsName> = names.iter().cloned().collect();

        // 1. Batch reference path: `lower_all` + `hoist_consts::run` + `prepare_commits`.
        let mut batch_table = pristine.clone();
        let mut batch_defined = defined_init.clone();
        let mut batch_live = live_init.clone();
        let (mut batch_lowered, batch_verified, batch_retry) = {
            let lcx = super::LowerAllCx {
                table: &batch_table,
                names: &names,
                ctx: &ctx,
                plan: &plan,
                repr: &repr,
                repr_body_overrides: None,
                soa: &soa,
                pod_flat: &pod_flat,
                flat_i64_array: &flat_i64_array,
                fat_region: &fat_region,
                effects: None,
                windowed_chunk_slice_params: &windowed,
                has_int_to_ptr: false,
                defined: &batch_defined,
                live: &batch_live,
                fault: None,
                bigints: None,
                vtable_pics: None,
            };
            super::lower_all(&lcx, rewritten_batch)
        };
        assert!(!batch_retry);
        let batch_added = crate::link::hoist_consts::run(
            &mut batch_table,
            &mut batch_lowered,
            &mut batch_defined,
            &mut batch_live,
            &opts,
            false,
        );
        assert!(
            batch_added,
            "shared constant array in hoist_a$h2 and hoist_b$h3 must trigger hoist_consts"
        );
        let batch_commits = super::prepare_commits(
            &batch_table,
            &batch_defined,
            &batch_live,
            &opts,
            false,
            false,
            &fat_region,
            &plan,
            &fat_str_opt,
            batch_lowered,
            batch_verified,
            true,
        );
        for commit in batch_commits {
            if let super::CommitAction::Applied(ready) = commit.action {
                let item = batch_table.get_mut(&commit.name).expect("batch item");
                item.js = ready.js;
                item.refs = ready.refs;
                item.map = ready.map;
            }
        }

        // 2. Pipelined streaming path: `lower_all_streaming` + `hoist_consts::run_sparse`
        //    + `prepare_commits_sparse`.
        let mut stream_table = pristine.clone();
        let mut stream_defined = defined_init;
        let mut stream_live = live_init;
        let (mut sparse_rows, mut pipelined, recursive_fns, stream_retry) = {
            let lcx = super::LowerAllCx {
                table: &stream_table,
                names: &names,
                ctx: &ctx,
                plan: &plan,
                repr: &repr,
                repr_body_overrides: None,
                soa: &soa,
                pod_flat: &pod_flat,
                flat_i64_array: &flat_i64_array,
                fat_region: &fat_region,
                effects: None,
                windowed_chunk_slice_params: &windowed,
                has_int_to_ptr: false,
                defined: &stream_defined,
                live: &stream_live,
                fault: None,
                bigints: None,
                vtable_pics: None,
            };
            super::lower_all_streaming(&lcx, &fat_str_opt, false, rewritten_stream)
        };
        assert!(!stream_retry);

        // Verify `pure_loop$h1` genuinely streamed (AST dropped in Stage 5), while hoist
        // candidates and the static stayed `Retained`.
        let mut saw_streamed_pure = false;
        let mut saw_retained_hoist = 0usize;
        for row in &sparse_rows {
            match row {
                SparseLoweredRow::Streamed { name, .. } if name.as_str() == "pure_loop$h1" => {
                    saw_streamed_pure = true;
                }
                SparseLoweredRow::Retained(entry)
                    if matches!(entry.0.as_str(), "hoist_a$h2" | "hoist_b$h3") =>
                {
                    saw_retained_hoist += 1;
                }
                _ => {}
            }
        }
        assert!(
            saw_streamed_pure,
            "hoist-free pure_loop$h1 must be streamed and dropped inside Stage 5"
        );
        assert_eq!(
            saw_retained_hoist, 2,
            "both hoist_a$h2 and hoist_b$h3 must stay Retained for hoist_consts::run_sparse"
        );

        let mut skipped_summary = HoistSkippedSummary::default();
        for (row, slot) in sparse_rows.iter().zip(pipelined.iter_mut()) {
            if let (
                SparseLoweredRow::Streamed { name, .. },
                super::PipelinedItem::Streamed { facts, .. },
            ) = (row, slot)
            {
                if let Some(item_facts) = facts.take() {
                    skipped_summary.absorb(item_facts, stream_live.contains(name));
                }
            }
        }
        let sparse_added = crate::link::hoist_consts::run_sparse(
            &mut stream_table,
            &mut sparse_rows,
            &skipped_summary,
            &mut stream_defined,
            &mut stream_live,
            &opts,
            false,
        );
        assert_eq!(sparse_added, batch_added);
        let stream_commits = super::prepare_commits_sparse(
            &stream_table,
            &stream_defined,
            &stream_live,
            &opts,
            false,
            false,
            &fat_region,
            &plan,
            &fat_str_opt,
            sparse_rows,
            pipelined,
            recursive_fns.as_ref(),
            true,
        );
        for commit in stream_commits {
            if let super::CommitAction::Applied(ready) = commit.action {
                let item = stream_table.get_mut(&commit.name).expect("stream item");
                item.js = ready.js;
                item.refs = ready.refs;
                item.map = ready.map;
            }
        }

        assert_eq!(
            stream_table.keys().collect::<Vec<_>>(),
            batch_table.keys().collect::<Vec<_>>(),
            "streaming and batch hoisting must synthesize the exact same set of item names"
        );
        assert!(
            stream_table.keys().any(|k| k.as_str().starts_with("$hc")),
            "expected at least one synthesized $hc hoisted constant item"
        );
        for (name, batch_item) in &batch_table {
            let stream_item = &stream_table[name];
            assert_eq!(
                stream_item.js, batch_item.js,
                "streaming JS diverged from batch hoist_consts for {name}"
            );
            assert_eq!(
                stream_item.refs, batch_item.refs,
                "streaming refs diverged from batch hoist_consts for {name}"
            );
            assert_eq!(
                stream_item.map, batch_item.map,
                "streaming source map diverged from batch hoist_consts for {name}"
            );
        }

        // 3. Full driver `run_with_opts` parity across `!source_map` vs `source_map=true`.
        let dcx = crate::diag::Sink::default();
        let mut full_no_map = pristine.clone();
        let _ = super::run_with_opts(&dcx, &mut full_no_map, &names, &opts, None);
        let opts_map = Opts {
            optimizer: OptimizerConfig::on(),
            source_map: true,
            ..Opts::default()
        };
        let mut full_with_map = pristine;
        let _ = super::run_with_opts(&dcx, &mut full_with_map, &names, &opts_map, None);
        assert_eq!(
            full_no_map.keys().collect::<Vec<_>>(),
            full_with_map.keys().collect::<Vec<_>>()
        );
        for (name, map_item) in &full_with_map {
            assert_eq!(
                full_no_map[name].js, map_item.js,
                "full driver !source_map JS diverged from source_map=true for {name}"
            );
            assert_eq!(
                full_no_map[name].refs, map_item.refs,
                "full driver !source_map refs diverged from source_map=true for {name}"
            );
            assert!(
                full_no_map[name].map.segments.is_empty(),
                "full driver !source_map must leave ItemMap empty for {name}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test builds PanicInfo/panic_fmt/rust_begin_unwind whole-program JIR fixture inline"
    )]
    fn post_dce_strips_dead_panic_info_location_and_loc_params_and_preserves_when_read() {
        use crate::item::ItemKind;
        use crate::lower::js::host::{ItemEntry, ItemIndex};
        use crate::opts::Opts;
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RCallee, RTerm, Root};
        use mires_object::item::{ItemSummary, JsName};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId, SourceFact};
        use mires_object::jir::semantic::{
            AbiSignature, CallSemantic, ConstTree, DefinitionId, ItemId, Signature,
        };
        use mires_object::jir::types::{
            AdtKind, AdtMeta, FieldDescriptor, FieldKey, JsFacts, LayoutFacts, PointerForm,
            TypeDescriptor, TypeId, TypeKind,
        };
        use std::collections::BTreeMap;
        use std::sync::Arc;

        const O: OriginId = OriginId(0);
        let run_case = |unwind_reads_location: bool| {
            let mut interns = Interns::new();
            let file_id = interns.intern_str("/Users/secret-host/src/main.rs");
            let fact_id = interns.intern_source_fact(SourceFact {
                file: file_id,
                line: 7,
                col: 3,
            });
            let unit = TypeId(1);
            let bool_ty = TypeId(2);
            let loc_ty = TypeId(3);
            let ref_loc = TypeId(4);
            let pi_ty = TypeId(5);
            let ref_pi = TypeId(6);

            let mk_js = |id: TypeId, is_indirect: bool| JsFacts {
                int: None,
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            };
            interns.types.insert(TypeDescriptor {
                id: unit,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
                js: mk_js(unit, false),
            });
            interns.types.insert(TypeDescriptor {
                id: bool_ty,
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
                js: mk_js(bool_ty, false),
            });
            let loc_short = interns.intern_str("Location");
            interns.types.insert(TypeDescriptor {
                id: loc_ty,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 1,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: loc_short,
                        fields: Vec::new(),
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
                js: mk_js(loc_ty, true),
            });
            let mut ref_loc_js = mk_js(ref_loc, false);
            ref_loc_js.pointer_form = Some(PointerForm::Slot);
            interns.types.insert(TypeDescriptor {
                id: ref_loc,
                name: None,
                kind: TypeKind::Reference {
                    pointee: loc_ty,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: ref_loc_js,
            });
            let pi_short = interns.intern_str("PanicInfo");
            let k_msg = FieldKey::Name(interns.intern_str("message"));
            let k_loc = FieldKey::Name(interns.intern_str("location"));
            let k_unwind = FieldKey::Name(interns.intern_str("can_unwind"));
            let k_no_bt = FieldKey::Name(interns.intern_str("force_no_backtrace"));
            interns.types.insert(TypeDescriptor {
                id: pi_ty,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 2,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: pi_short,
                        fields: vec![
                            FieldDescriptor {
                                key: k_msg,
                                ty: unit,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: k_loc,
                                ty: ref_loc,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: k_unwind,
                                ty: bool_ty,
                                offset: 4,
                            },
                            FieldDescriptor {
                                key: k_no_bt,
                                ty: bool_ty,
                                offset: 5,
                            },
                        ],
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: mk_js(pi_ty, true),
            });
            let mut ref_pi_js = mk_js(ref_pi, false);
            ref_pi_js.pointer_form = Some(PointerForm::Slot);
            interns.types.insert(TypeDescriptor {
                id: ref_pi,
                name: None,
                kind: TypeKind::Reference {
                    pointee: pi_ty,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: ref_pi_js,
            });

            let unwind_sym = interns.intern_str("rust_begin_unwind");
            let panic_fmt_sym = interns.intern_str("core$panicking$panic_fmt");
            let caller_loc_sym = interns.intern_str("caller_location");

            let unwind_item = ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 10,
                },
                instantiation: 0,
            };
            let panic_fmt_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 11,
                },
                instantiation: 0,
            };
            let caller_item = ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 12,
                },
                instantiation: 0,
            };

            // `rust_begin_unwind(info: &PanicInfo)`
            let mut b_u = FuncBuilder::new(
                unwind_item,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_pi],
                    result: unit,
                },
            );
            let eu = FuncBuilder::ENTRY;
            let p_info = b_u.param(ref_pi, O);
            let d_info = b_u.op(eu, OpKind::Deref(p_info), pi_ty, O);
            if unwind_reads_location {
                let _loc = b_u.op(
                    eu,
                    OpKind::Field {
                        base: d_info,
                        variant: None,
                        field: 1,
                    },
                    ref_loc,
                    O,
                );
            } else {
                let _cw = b_u.op(
                    eu,
                    OpKind::Field {
                        base: d_info,
                        variant: None,
                        field: 2,
                    },
                    bool_ty,
                    O,
                );
            }
            b_u.terminate(eu, RTerm::Return(None));
            let f_u = b_u
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("f_u verifies")
                .into_abi_rewritten_unchanged();

            // `panic_fmt($loc)` -> packs `PanicInfo { location: caller_location(), can_unwind: true }`
            let mut b_pf = FuncBuilder::new(
                panic_fmt_item,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        caller_location: true,
                        ..AbiSignature::default()
                    },
                    arguments: Vec::new(),
                    result: unit,
                },
            );
            let ep = FuncBuilder::ENTRY;
            let _loc_param = b_pf.param(ref_loc, O);
            let loc_v = b_pf.op(
                ep,
                OpKind::Intrinsic {
                    name: caller_loc_sym,
                    types: Vec::new(),
                    fallback: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::Forward,
                },
                ref_loc,
                O,
            );
            let msg = b_pf.op(
                ep,
                OpKind::Aggregate {
                    ty: unit,
                    variant: 0,
                    fields: Vec::new(),
                    active_field: None,
                },
                unit,
                O,
            );
            let cw = b_pf.op(
                ep,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
                bool_ty,
                O,
            );
            let no_bt = b_pf.op(
                ep,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                bool_ty,
                O,
            );
            let pi = b_pf.op(
                ep,
                OpKind::Aggregate {
                    ty: pi_ty,
                    variant: 0,
                    fields: vec![msg, loc_v, cw, no_bt],
                    active_field: None,
                },
                pi_ty,
                O,
            );
            let cell = b_pf.cell(pi_ty, false, O);
            b_pf.effect(ep, OpKind::CellAlloc(cell), O);
            b_pf.effect(ep, OpKind::CellStore { cell, v: pi }, O);
            let pi_ref = b_pf.op(
                ep,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_pi,
                O,
            );
            let _c = b_pf.op(
                ep,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: unwind_item.definition,
                        symbol: unwind_sym,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![pi_ref],
                    track_caller: CallerLocation::NotTracked,
                },
                unit,
                O,
            );
            b_pf.terminate(ep, RTerm::Return(None));
            let f_pf = b_pf
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("f_pf verifies")
                .into_abi_rewritten_unchanged();

            // `caller()` calls `panic_fmt()` with `CallerLocation::Site(fact_id)`
            let mut b_c = FuncBuilder::new(
                caller_item,
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: unit,
                },
            );
            let ec = FuncBuilder::ENTRY;
            let _call_pf = b_c.op(
                ec,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: panic_fmt_item,
                        link_name: panic_fmt_sym,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: Vec::new(),
                    track_caller: CallerLocation::Site(fact_id),
                },
                unit,
                O,
            );
            b_c.terminate(ec, RTerm::Return(None));
            let f_c = b_c
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("f_c verifies")
                .into_abi_rewritten_unchanged();

            let shared_interns = Arc::new(interns);
            let mk_item = |name: &str, crate_name: &str| {
                let mut it = super::make_generated_link_item(
                    JsName::new(name.to_owned()),
                    ItemKind::Fn,
                    BTreeSet::new(),
                    name,
                );
                it.crate_name = crate_name.to_owned();
                it.jir = crate::item::LinkJir::from_summary_with_interns(
                    ItemSummary::synthetic_available(JsName::from(name), None),
                    Arc::clone(&shared_interns),
                );
                it
            };

            let n_u = JsName::new("rust_begin_unwind".to_owned());
            let n_pf = JsName::new("core$panicking$panic_fmt".to_owned());
            let n_pf_h2b = JsName::new("core$panicking$panic_fmt$h2b".to_owned());
            let n_c = JsName::new("caller".to_owned());
            let mut table = BTreeMap::new();
            table.insert(n_u.clone(), mk_item("rust_begin_unwind", "std"));
            table.insert(n_pf.clone(), mk_item("core$panicking$panic_fmt", "core"));
            table.insert(
                n_pf_h2b.clone(),
                mk_item("core$panicking$panic_fmt$h2b", "core"),
            );
            table.insert(n_c.clone(), mk_item("caller", "app"));
            let live = BTreeSet::from([n_u.clone(), n_pf.clone(), n_pf_h2b.clone(), n_c.clone()]);
            let mut funcs = BTreeMap::from([
                (n_u, Ok(f_u)),
                (n_pf.clone(), Ok(f_pf)),
                (n_c.clone(), Ok(f_c)),
            ]);
            let mut items = ItemIndex::new();
            items.insert(
                panic_fmt_item,
                ItemEntry {
                    name: n_pf.as_str().to_owned(),
                    params: Some(1),
                    result: Some(unit),
                    arguments: Vec::new(),
                    caller_location: true,
                    caller_location_def: None,
                    is_core: true,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            let mut repr = ReprOutcome::default();
            repr.bodies.insert(
                n_pf_h2b.clone(),
                crate::plan::native_types::NativeBody {
                    parameters: vec!["$loc".to_owned()],
                    statements: vec![mires_jsast::jsast::Stmt::Return(Some(
                        mires_jsast::jsast::call(
                            mires_jsast::jsast::Expr::Ident(n_pf.as_str().to_owned()),
                            vec![mires_jsast::jsast::Expr::Ident("$loc".to_owned())],
                        ),
                    ))],
                },
            );
            let opts = Opts {
                optimizer: crate::opts::OptimizerConfig::on(),
                ..Opts::default()
            };

            let mut host_part =
                crate::link::compile::fat_region::ActiveHostRegionInstalled::default();
            host_part
                .host_call_retargets
                .insert(panic_fmt_item, n_pf_h2b.clone());
            let fat_region = super::InstalledFatRegion::HostUtf16Partition(Box::new(host_part));
            let out = super::optimize_whole_program_post_dce(
                &table,
                &live,
                &mut funcs,
                &items,
                &repr,
                &fat_region,
                false,
                &opts,
                &|_| false,
            );
            (out, funcs, panic_fmt_item, n_pf, n_pf_h2b, n_c)
        };

        // 1. `rust_begin_unwind` does NOT read `.location` -> stripped completely (including `$h2b` adapter)!
        let (out_min, funcs_min, pf_id, n_pf, n_pf_h2b, n_c) = run_case(false);
        assert!(out_min.stripped_panic_info_location);
        assert!(out_min.stripped_loc_items.contains(&pf_id));
        let updated = out_min.updated_items.expect("updated ItemIndex");
        assert!(!updated[&pf_id].caller_location);
        assert_eq!(updated[&pf_id].params, Some(0));
        let updated_bodies = out_min
            .updated_repr_bodies
            .expect("updated $h2b adapter bodies");
        let stripped_adapter = &updated_bodies[&n_pf_h2b];
        assert!(
            stripped_adapter.parameters.is_empty(),
            "transparent $h2b adapter must drop trailing $loc param"
        );
        let pf_fn = funcs_min[&n_pf].as_ref().expect("pf ok");
        assert!(!pf_fn.sig.abi.caller_location);
        assert!(pf_fn.params().is_empty());
        let caller_fn = funcs_min[&n_c].as_ref().expect("caller ok");
        assert!(caller_fn.blocks[mires_jir_ssa::repr::RBlockId(0)]
            .plain_ops
            .iter()
            .any(|op| matches!(
                op.kind,
                OpKind::Call {
                    track_caller: CallerLocation::NotTracked,
                    ..
                }
            )));

        // 2. `rust_begin_unwind` DOES read `.location` -> preserved untouched!
        let (out_full, funcs_full, pf_id_full, n_pf_full, _, _) = run_case(true);
        assert!(!out_full.stripped_panic_info_location);
        assert!(!out_full.stripped_loc_items.contains(&pf_id_full));
        assert!(out_full.updated_items.is_none());
        assert!(out_full.updated_repr_bodies.is_none());
        let pf_full = funcs_full[&n_pf_full].as_ref().expect("pf full ok");
        assert!(pf_full.sig.abi.caller_location);
        assert_eq!(pf_full.params().len(), 1);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test builds TwoWaySearcher::new and reader whole-program JIR fixture inline"
    )]
    fn post_dce_simplifies_two_way_searcher_new_only_when_algo_fields_unread() {
        use crate::item::ItemKind;
        use crate::lower::js::host::ItemIndex;
        use crate::opts::Opts;
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RTerm};
        use mires_object::item::{ItemSummary, JsName};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{
            AbiSignature, ConstTree, DefinitionId, ItemId, Signature,
        };
        use mires_object::jir::types::{
            AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
            PointerForm, TypeDescriptor, TypeId, TypeKind,
        };
        use std::collections::BTreeMap;
        use std::sync::Arc;

        const O: OriginId = OriginId(0);
        let run_case = |reader_reads_crit_pos: bool| {
            let mut interns = Interns::new();
            let u8_ty = TypeId(1);
            let slice_u8 = TypeId(2);
            let ref_slice_u8 = TypeId(3);
            let usize_ty = TypeId(4);
            let u64_ty = TypeId(5);
            let tw_ty = TypeId(6);

            let mk_js = |id: TypeId, is_indirect: bool| JsFacts {
                int: None,
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            };
            let mk_int = |id: TypeId, width: IntWidth, size: u64| {
                let mut js = mk_js(id, false);
                js.int = Some(IntFacts {
                    signed: false,
                    width,
                });
                TypeDescriptor {
                    id,
                    name: None,
                    kind: TypeKind::Integer {
                        signed: false,
                        width,
                    },
                    layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size).unwrap()),
                    js,
                }
            };
            interns.types.insert(mk_int(u8_ty, IntWidth::W8, 1));
            interns.types.insert(TypeDescriptor {
                id: slice_u8,
                name: None,
                kind: TypeKind::Slice(u8_ty),
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
                js: mk_js(slice_u8, true),
            });
            let mut r_slice_js = mk_js(ref_slice_u8, false);
            r_slice_js.pointer_form = Some(PointerForm::FatSlice);
            interns.types.insert(TypeDescriptor {
                id: ref_slice_u8,
                name: None,
                kind: TypeKind::Reference {
                    pointee: slice_u8,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: r_slice_js,
            });
            interns.types.insert(mk_int(usize_ty, IntWidth::W32, 4));
            interns.types.insert(mk_int(u64_ty, IntWidth::W64, 8));

            let tw_short = interns.intern_str("TwoWaySearcher");
            let field_specs: &[(&str, TypeId)] = &[
                ("crit_pos", usize_ty),
                ("crit_pos_back", usize_ty),
                ("period", usize_ty),
                ("byteset", u64_ty),
                ("position", usize_ty),
                ("end", usize_ty),
                ("memory", usize_ty),
                ("memory_back", usize_ty),
            ];
            let fields: Vec<FieldDescriptor> = field_specs
                .iter()
                .enumerate()
                .map(|(i, &(fname, fty))| FieldDescriptor {
                    key: FieldKey::Name(interns.intern_str(fname)),
                    ty: fty,
                    offset: (i * 8) as u64,
                })
                .collect();
            interns.types.insert(TypeDescriptor {
                id: tw_ty,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 50,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: tw_short,
                        fields,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(64, std::num::NonZeroU64::new(8).unwrap()),
                js: mk_js(tw_ty, true),
            });

            let ctor_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 51,
                },
                instantiation: 0,
            };
            let reader_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 52,
                },
                instantiation: 0,
            };

            // Multi-block `TwoWaySearcher::new` with a dummy second block.
            let mut b_ctor = FuncBuilder::new(
                ctor_item,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_slice_u8, usize_ty],
                    result: tw_ty,
                },
            );
            let ec = FuncBuilder::ENTRY;
            let _needle = b_ctor.param(ref_slice_u8, O);
            let end_p = b_ctor.param(usize_ty, O);
            let b_next = b_ctor.block();
            b_ctor.terminate(
                ec,
                RTerm::Goto(mires_jir_ssa::repr::BlockTarget::bare(b_next)),
            );
            let c1 = b_ctor.op(
                b_next,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                usize_ty,
                O,
            );
            let c1_64 = b_ctor.op(
                b_next,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 8 }),
                u64_ty,
                O,
            );
            let agg = b_ctor.op(
                b_next,
                OpKind::Aggregate {
                    ty: tw_ty,
                    variant: 0,
                    fields: vec![c1, c1, c1, c1_64, c1, end_p, c1, c1],
                    active_field: None,
                },
                tw_ty,
                O,
            );
            b_ctor.terminate(b_next, RTerm::Return(Some(agg)));
            let f_ctor = b_ctor
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("ctor verifies")
                .into_abi_rewritten_unchanged();

            // Reader either reads `position` (field 4) or `crit_pos` (field 0).
            let mut b_rd = FuncBuilder::new(
                reader_item,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![tw_ty],
                    result: usize_ty,
                },
            );
            let er = FuncBuilder::ENTRY;
            let tw_p = b_rd.param(tw_ty, O);
            let f_val = b_rd.op(
                er,
                OpKind::Field {
                    base: tw_p,
                    variant: None,
                    field: if reader_reads_crit_pos { 0 } else { 4 },
                },
                usize_ty,
                O,
            );
            b_rd.terminate(er, RTerm::Return(Some(f_val)));
            let f_rd = b_rd
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("reader verifies")
                .into_abi_rewritten_unchanged();

            let shared_interns = Arc::new(interns);
            let mk_item = |name: &str, debug_path: &str| {
                let mut it = super::make_generated_link_item(
                    JsName::new(name.to_owned()),
                    ItemKind::Fn,
                    BTreeSet::new(),
                    debug_path,
                );
                it.crate_name = "core".to_owned();
                it.jir = crate::item::LinkJir::from_summary_with_interns(
                    ItemSummary::synthetic_available(JsName::from(name), None),
                    Arc::clone(&shared_interns),
                );
                it
            };

            let n_ctor = JsName::new("core$str$pattern$TwoWaySearcher$new".to_owned());
            let n_rd = JsName::new("core$str$pattern$reader".to_owned());
            let mut table = BTreeMap::new();
            table.insert(
                n_ctor.clone(),
                mk_item(n_ctor.as_str(), "core::str::pattern::TwoWaySearcher::new"),
            );
            table.insert(
                n_rd.clone(),
                mk_item(n_rd.as_str(), "core::str::pattern::reader"),
            );
            let live = BTreeSet::from([n_ctor.clone(), n_rd.clone()]);
            let mut funcs = BTreeMap::from([(n_ctor.clone(), Ok(f_ctor)), (n_rd, Ok(f_rd))]);
            let mut items = ItemIndex::new();
            items.insert(
                ctor_item,
                crate::lower::js::host::ItemEntry {
                    name: n_ctor.as_str().to_owned(),
                    params: Some(2),
                    result: Some(tw_ty),
                    arguments: vec![ref_slice_u8, usize_ty],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: true,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            let repr = ReprOutcome::default();
            let opts = Opts {
                optimizer: crate::opts::OptimizerConfig::on(),
                ..Opts::default()
            };

            let fat_region = super::InstalledFatRegion::Disabled;
            let _ = super::optimize_whole_program_post_dce(
                &table,
                &live,
                &mut funcs,
                &items,
                &repr,
                &fat_region,
                false,
                &opts,
                &|_| false,
            );
            funcs
                .remove(&n_ctor)
                .expect("ctor present")
                .expect("ctor ok")
        };

        // Positive: `crit_pos`/`crit_pos_back`/`period`/`byteset` unread -> 1-block ctor.
        let simplified = run_case(false);
        assert_eq!(
            simplified.blocks.len(),
            1,
            "TwoWaySearcher::new must simplify to 1 block when algo fields are unread"
        );

        // Negative: `crit_pos` read -> 2-block original body preserved!
        let preserved = run_case(true);
        assert_eq!(
            preserved.blocks.len(),
            2,
            "TwoWaySearcher::new must NOT simplify when crit_pos is read"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test builds multi-caller whole-program JIR fixture for uniform constant arg propagation"
    )]
    fn post_dce_propagates_uniform_const_scalar_params_only_when_all_callers_agree() {
        use crate::item::ItemKind;
        use crate::lower::js::host::{ItemEntry, ItemIndex};
        use crate::opts::Opts;
        use mires_jir_ssa::repr::{
            BlockTarget, FuncBuilder, OpKind, PreAbi, RCallee, RTerm, SwitchCase,
        };
        use mires_object::item::{ItemSummary, JsName};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, CallSemantic, ConstTree, DefinitionId, ItemId, Signature,
        };
        use mires_object::jir::types::{
            IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
        };
        use std::collections::BTreeMap;
        use std::sync::Arc;

        const O: OriginId = OriginId(0);
        let run_case = |second_call_flag: u128| {
            let mut interns = Interns::new();
            let bool_ty = TypeId(1);
            let u32_ty = TypeId(2);
            let mk_js = |id: TypeId, int: Option<IntFacts>| JsFacts {
                int,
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
            };
            interns.types.insert(TypeDescriptor {
                id: bool_ty,
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
                js: mk_js(bool_ty, None),
            });
            interns.types.insert(TypeDescriptor {
                id: u32_ty,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: mk_js(
                    u32_ty,
                    Some(IntFacts {
                        signed: false,
                        width: IntWidth::W32,
                    }),
                ),
            });

            let callee_sym = interns.intern_str("helper_pad");
            let callee_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 81,
                },
                instantiation: 0,
            };
            let caller_item = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 82,
                },
                instantiation: 0,
            };

            // `helper_pad(is_f32: bool) -> u32`: returns 11 if false, 99 if true.
            let mut b_cal = FuncBuilder::new(
                callee_item,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![bool_ty],
                    result: u32_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let flag = b_cal.param(bool_ty, O);
            let b_false = b_cal.block();
            let b_true = b_cal.block();
            b_cal.terminate(
                e,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(0, b_false)],
                    default: BlockTarget::bare(b_true),
                },
            );
            let c11 = b_cal.op(
                b_false,
                OpKind::Const(ConstTree::Scalar { bits: 11, bytes: 4 }),
                u32_ty,
                O,
            );
            b_cal.terminate(b_false, RTerm::Return(Some(c11)));
            let c99 = b_cal.op(
                b_true,
                OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 }),
                u32_ty,
                O,
            );
            b_cal.terminate(b_true, RTerm::Return(Some(c99)));
            let f_cal = b_cal
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("callee verifies")
                .into_abi_rewritten_unchanged();

            // Caller invokes `helper_pad(false)` and `helper_pad(second_call_flag != 0)`.
            let mut b_c = FuncBuilder::new(
                caller_item,
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: u32_ty,
                },
            );
            let ec = FuncBuilder::ENTRY;
            let arg0 = b_c.op(
                ec,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                bool_ty,
                O,
            );
            let _r0 = b_c.op(
                ec,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_item,
                        link_name: callee_sym,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![arg0],
                    track_caller: CallerLocation::NotTracked,
                },
                u32_ty,
                O,
            );
            let arg1 = b_c.op(
                ec,
                OpKind::Const(ConstTree::Scalar {
                    bits: second_call_flag,
                    bytes: 1,
                }),
                bool_ty,
                O,
            );
            let r1 = b_c.op(
                ec,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_item,
                        link_name: callee_sym,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![arg1],
                    track_caller: CallerLocation::NotTracked,
                },
                u32_ty,
                O,
            );
            b_c.terminate(ec, RTerm::Return(Some(r1)));
            let f_c = b_c
                .finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("caller verifies")
                .into_abi_rewritten_unchanged();

            let shared_interns = Arc::new(interns);
            let mk_item = |name: &str, crate_name: &str| {
                let mut it = super::make_generated_link_item(
                    JsName::new(name.to_owned()),
                    ItemKind::Fn,
                    BTreeSet::new(),
                    name,
                );
                it.crate_name = crate_name.to_owned();
                it.jir = crate::item::LinkJir::from_summary_with_interns(
                    ItemSummary::synthetic_available(JsName::from(name), None),
                    Arc::clone(&shared_interns),
                );
                it
            };
            let n_cal = JsName::new("helper_pad".to_owned());
            let n_c = JsName::new("caller".to_owned());
            let mut table = BTreeMap::new();
            table.insert(n_cal.clone(), mk_item("helper_pad", "core"));
            table.insert(n_c.clone(), mk_item("caller", "app"));
            let live = BTreeSet::from([n_cal.clone(), n_c.clone()]);
            let mut funcs = BTreeMap::from([(n_cal.clone(), Ok(f_cal)), (n_c, Ok(f_c))]);
            let mut items = ItemIndex::new();
            items.insert(
                callee_item,
                ItemEntry {
                    name: n_cal.as_str().to_owned(),
                    params: Some(1),
                    result: Some(u32_ty),
                    arguments: vec![bool_ty],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: true,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            let repr = ReprOutcome::default();
            let opts = Opts {
                optimizer: crate::opts::OptimizerConfig::on(),
                ..Opts::default()
            };
            let fat_region = super::InstalledFatRegion::Disabled;
            let _ = super::optimize_whole_program_post_dce(
                &table,
                &live,
                &mut funcs,
                &items,
                &repr,
                &fat_region,
                false,
                &opts,
                &|_| false,
            );
            funcs
                .remove(&n_cal)
                .expect("callee present")
                .expect("callee ok")
        };

        // Positive: both callers pass `false` -> `flag` constant-propagated, `99` branch pruned.
        let folded = run_case(0);
        assert!(
            !folded.blocks.iter().any(|b| b.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 })
                )
            })),
            "uniform false param must fold switch and prune the `99` branch"
        );

        // Negative: callers pass `false` and `true` -> both branches preserved.
        let kept = run_case(1);
        assert!(
            kept.blocks.iter().any(|b| b.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 })
                )
            })),
            "mixed false/true callers must NOT fold the param"
        );
    }

    #[derive(Clone, Copy)]
    enum TransparentScalarMutCase {
        UnmutatedCopy,
        MutatedCopy,
        MutatedSourceBeforeCopy,
        CalleeMutatesParam,
    }

    fn make_transparent_options_interns() -> (
        mires_object::jir::interns::Interns,
        mires_object::jir::types::TypeId,
        mires_object::jir::types::TypeId,
    ) {
        use mires_object::jir::interns::Interns;
        use mires_object::jir::semantic::DefinitionId;
        use mires_object::jir::types::{
            AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
            TransparentField, TypeDescriptor, TypeId, TypeKind,
        };

        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        let options_ty = TypeId(2);
        let u32_int = Some(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: u32_int,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: u32_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let options_name = interns.intern_str("Options");
        let field0 = FieldDescriptor {
            key: FieldKey::Transparent,
            ty: u32_ty,
            offset: 0,
        };
        interns.types.insert(TypeDescriptor {
            id: options_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 90,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: options_name,
                    fields: vec![field0.clone()],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: u32_int,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: Some(TransparentField {
                    field: 0,
                    ty: u32_ty,
                }),
                peeled: u32_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: vec![field0],
            },
        });
        (interns, u32_ty, options_ty)
    }

    fn build_transparent_options_callee(
        interns: &mires_object::jir::interns::Interns,
        callee_item: mires_object::jir::semantic::ItemId,
        u32_ty: mires_object::jir::types::TypeId,
        options_ty: mires_object::jir::types::TypeId,
        case: TransparentScalarMutCase,
    ) -> mires_jir_ssa::repr::VerifiedFunc<mires_jir_ssa::repr::AbiRewritten> {
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, OpKind, PreAbi, RTerm, SwitchCase};
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{AbiSignature, ConstTree, Signature};

        const O: OriginId = OriginId(0);
        let mut b_cal = FuncBuilder::new(
            callee_item,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![options_ty],
                result: u32_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let param_opts = b_cal.param(options_ty, O);
        if matches!(case, TransparentScalarMutCase::CalleeMutatesParam) {
            let two = b_cal.op(
                e,
                OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                u32_ty,
                O,
            );
            b_cal.effect(
                e,
                OpKind::SetField {
                    base: param_opts,
                    variant: None,
                    field: 0,
                    v: two,
                },
                O,
            );
            let bits = b_cal.op(
                e,
                OpKind::Field {
                    base: param_opts,
                    variant: None,
                    field: 0,
                },
                u32_ty,
                O,
            );
            b_cal.terminate(e, RTerm::Return(Some(bits)));
        } else {
            let bits = b_cal.op(
                e,
                OpKind::Field {
                    base: param_opts,
                    variant: None,
                    field: 0,
                },
                u32_ty,
                O,
            );
            let b_zero = b_cal.block();
            let b_other = b_cal.block();
            b_cal.terminate(
                e,
                RTerm::Switch {
                    scrut: bits,
                    scrut_ty: u32_ty,
                    cases: vec![SwitchCase::bare(0, b_zero)],
                    default: BlockTarget::bare(b_other),
                },
            );
            let c11 = b_cal.op(
                b_zero,
                OpKind::Const(ConstTree::Scalar { bits: 11, bytes: 4 }),
                u32_ty,
                O,
            );
            b_cal.terminate(b_zero, RTerm::Return(Some(c11)));
            let c99 = b_cal.op(
                b_other,
                OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 }),
                u32_ty,
                O,
            );
            b_cal.terminate(b_other, RTerm::Return(Some(c99)));
        }
        b_cal
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("callee verifies")
            .into_abi_rewritten_unchanged()
    }

    fn run_transparent_scalar_param_case(
        case: TransparentScalarMutCase,
    ) -> mires_jir_ssa::repr::VerifiedFunc<mires_jir_ssa::repr::AbiRewritten> {
        use crate::item::ItemKind;
        use crate::lower::js::host::{ItemEntry, ItemIndex};
        use crate::opts::Opts;
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RCallee, RTerm};
        use mires_object::item::{ItemSummary, JsName};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, CallSemantic, ConstTree, DefinitionId, ItemId, Signature,
        };
        use std::collections::BTreeMap;
        use std::sync::Arc;

        const O: OriginId = OriginId(0);
        let (mut interns, u32_ty, options_ty) = make_transparent_options_interns();
        let callee_sym = interns.intern_str("consume_options");
        let callee_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 91,
            },
            instantiation: 0,
        };
        let caller_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 92,
            },
            instantiation: 0,
        };
        let f_cal =
            build_transparent_options_callee(&interns, callee_item, u32_ty, options_ty, case);

        let mut b_c = FuncBuilder::new(
            caller_item,
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: u32_ty,
            },
        );
        let ec = FuncBuilder::ENTRY;
        let mk_call = |b: &mut FuncBuilder, arg| {
            b.op(
                ec,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_item,
                        link_name: callee_sym,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![arg],
                    track_caller: CallerLocation::NotTracked,
                },
                u32_ty,
                O,
            )
        };
        let c0 = b_c.op(
            ec,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            options_ty,
            O,
        );
        let ret = match case {
            TransparentScalarMutCase::UnmutatedCopy => {
                let _r0 = mk_call(&mut b_c, c0);
                let copy = b_c.op(ec, OpKind::Copy(c0), options_ty, O);
                mk_call(&mut b_c, copy)
            }
            TransparentScalarMutCase::MutatedCopy => {
                let _r0 = mk_call(&mut b_c, c0);
                let copy = b_c.op(ec, OpKind::Copy(c0), options_ty, O);
                let two = b_c.op(
                    ec,
                    OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                    u32_ty,
                    O,
                );
                b_c.effect(
                    ec,
                    OpKind::SetField {
                        base: copy,
                        variant: None,
                        field: 0,
                        v: two,
                    },
                    O,
                );
                mk_call(&mut b_c, copy)
            }
            TransparentScalarMutCase::MutatedSourceBeforeCopy => {
                let two = b_c.op(
                    ec,
                    OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                    u32_ty,
                    O,
                );
                b_c.effect(
                    ec,
                    OpKind::SetField {
                        base: c0,
                        variant: None,
                        field: 0,
                        v: two,
                    },
                    O,
                );
                let copy = b_c.op(ec, OpKind::Copy(c0), options_ty, O);
                mk_call(&mut b_c, copy)
            }
            TransparentScalarMutCase::CalleeMutatesParam => mk_call(&mut b_c, c0),
        };
        b_c.terminate(ec, RTerm::Return(Some(ret)));
        let f_c = b_c
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("caller verifies")
            .into_abi_rewritten_unchanged();

        let shared_interns = Arc::new(interns);
        let mk_item = |name: &str| {
            let mut it = super::make_generated_link_item(
                JsName::new(name.to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                name,
            );
            it.crate_name = "app".to_owned();
            it.jir = crate::item::LinkJir::from_summary_with_interns(
                ItemSummary::synthetic_available(JsName::from(name), None),
                Arc::clone(&shared_interns),
            );
            it
        };
        let n_cal = JsName::new("consume_options".to_owned());
        let n_c = JsName::new("caller".to_owned());
        let mut table = BTreeMap::new();
        table.insert(n_cal.clone(), mk_item("consume_options"));
        table.insert(n_c.clone(), mk_item("caller"));
        let live = BTreeSet::from([n_cal.clone(), n_c.clone()]);
        let mut funcs = BTreeMap::from([(n_cal.clone(), Ok(f_cal)), (n_c, Ok(f_c))]);
        let mut items = ItemIndex::new();
        items.insert(
            callee_item,
            ItemEntry {
                name: n_cal.as_str().to_owned(),
                params: Some(1),
                result: Some(u32_ty),
                arguments: vec![options_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let repr = ReprOutcome::default();
        let opts = Opts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ..Opts::default()
        };
        let fat_region = super::InstalledFatRegion::Disabled;
        let _ = super::optimize_whole_program_post_dce(
            &table,
            &live,
            &mut funcs,
            &items,
            &repr,
            &fat_region,
            false,
            &opts,
            &|_| false,
        );
        funcs
            .remove(&n_cal)
            .expect("callee present")
            .expect("callee ok")
    }

    #[test]
    fn post_dce_does_not_fold_transparent_scalar_param_when_caller_mutates_copy() {
        use mires_jir_ssa::repr::OpKind;
        use mires_object::jir::semantic::ConstTree;

        // Positive control: unmutated `Const(0)` + `Copy(c0)` folds `param_opts`.
        let folded = run_transparent_scalar_param_case(TransparentScalarMutCase::UnmutatedCopy);
        assert_eq!(
            super::count_value_uses(folded.as_func(), folded.params()[0]),
            0,
            "unmutated transparent scalar copies must fold callee parameter"
        );

        // Negative: `copy = Copy(c0); SetField(copy, 0, 2); Call(copy)` must NOT fold to 0.
        let kept = run_transparent_scalar_param_case(TransparentScalarMutCase::MutatedCopy);
        assert_eq!(
            super::count_value_uses(kept.as_func(), kept.params()[0]),
            1,
            "mutated copy of transparent scalar const must NOT fold callee parameter"
        );
        assert!(
            !kept.blocks.iter().any(|b| b.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 })
                )
            })),
            "callee must NOT receive injected Const(0) when caller mutates copy via SetField"
        );
        assert!(
            kept.blocks.iter().any(|b| b.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 })
                )
            })),
            "non-zero branch must be preserved when caller mutates copy"
        );
    }

    #[test]
    fn post_dce_does_not_fold_transparent_scalar_param_when_source_mutated_before_copy() {
        use mires_jir_ssa::repr::OpKind;
        use mires_object::jir::semantic::ConstTree;

        let kept =
            run_transparent_scalar_param_case(TransparentScalarMutCase::MutatedSourceBeforeCopy);
        assert_eq!(
            super::count_value_uses(kept.as_func(), kept.params()[0]),
            1,
            "copy from a source mutated via SetField must NOT fold callee parameter"
        );
        assert!(
            !kept.blocks.iter().any(|b| b.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 })
                )
            })),
            "callee must NOT receive injected Const(0) when source was mutated before Copy"
        );
        assert!(
            kept.blocks.iter().any(|b| b.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 })
                )
            })),
            "non-zero branch must be preserved when source was mutated before Copy"
        );
    }

    #[test]
    fn post_dce_does_not_fold_transparent_scalar_param_when_callee_mutates_param() {
        use mires_jir_ssa::repr::OpKind;
        use mires_object::jir::semantic::ConstTree;

        let kept = run_transparent_scalar_param_case(TransparentScalarMutCase::CalleeMutatesParam);
        let param_v = kept.params()[0];
        assert_eq!(
            super::count_value_uses(kept.as_func(), param_v),
            2,
            "callee parameter mutated via SetField must NOT be replaced with Const"
        );
        assert!(
            !kept.blocks.iter().any(|b| b.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 })
                )
            })),
            "callee must NOT receive injected Const(0) when it mutates its own param"
        );
        assert!(
            kept.blocks
                .iter()
                .any(|b| b.plain_ops.iter().any(|op| {
                    matches!(op.kind, OpKind::SetField { base, .. } if base == param_v)
                })),
            "SetField in callee must still target the original param"
        );
    }
}
