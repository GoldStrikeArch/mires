//! Per-partition ABI planning, local screening, ABI rewriting, and post-ABI windowed
//! array/erased-cast analyses for ThinLTO miss partitions.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, OpKind, RCallee};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::ItemId;
use mires_object::jir::types::TypeId;
use mires_object::object::ItemKind;

use crate::analysis::callgraph;
use crate::item::{JsName, LinkItem};
use crate::link::compile::InstalledStrRegion;
use crate::link::partition::{GroupIdx, PartIdx};
use crate::lower::js::ptr::ErasedCastFacts;
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::pod_flat::PodFlatPlan;

use super::super::stage1::ThinLtoPlan;
use super::phase_o::PartitionPreAbi;
use super::{
    AbiRewrittenFuncMap, ArrayParamMaps, GroupAbi, MissGroupKind, MissMode, PartitionWork,
    PreAbiFuncMap, SpeculativeGroupAbi, ThinLtoLowerEnv, ThinLtoLowerer, ThinLtoMissGroup,
};

// -------------------------------------------------------------------------------------------
// Step 3b-2: Partition-local flat ABI planning + screening
// -------------------------------------------------------------------------------------------

pub(super) struct PartitionAbiPlanCtx<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) live: &'a BTreeSet<JsName>,
    pub(super) partitions: &'a IndexVec<PartIdx, PartitionWork>,
    pub(super) plan: &'a ThinLtoPlan,
    pub(super) env: &'a ThinLtoLowerEnv<'a>,
    pub(super) has_custom_allocator: bool,
    pub(super) base_abi_excluded: &'a BTreeSet<ItemId>,
    pub(super) committed_native_types: &'a BTreeSet<TypeId>,
    pub(super) part_array_params: &'a [ArrayParamMaps],
    pub(super) host_str: crate::plan::bstr_abi::HostStrMask<'a>,
}

pub(super) fn plan_and_screen_miss_partitions(
    ctx: &PartitionAbiPlanCtx<'_>,
    part_pre_abi: &[PartitionPreAbi],
    runner: &dyn ThinLtoLowerer,
) -> Vec<AbiPlan> {
    let PartitionAbiPlanCtx {
        table,
        live,
        partitions,
        plan,
        env,
        has_custom_allocator,
        base_abi_excluded,
        committed_native_types,
        part_array_params,
        host_str,
    } = *ctx;
    let op_policy = crate::analysis::reach::InterceptedOpPolicy::from_heap(env.heap, env.fat_str);
    let encode_utf16_abi_opaque = !env.heap.utf16_str_enabled()
        && !env.fat_str
        && (env.heap.native_string_enabled()
            || !matches!(host_str, crate::plan::bstr_abi::HostStrMask::None));
    let opaque_types: Option<BTreeSet<TypeId>> = if committed_native_types.is_empty()
        && plan.pod_flat.is_empty()
        && env.flat_i64_array.is_empty()
        && env.flat_fields.is_empty()
        && env.heap.split_i64_fields().is_empty()
        && !env.heap.utf16_str_enabled()
        && !encode_utf16_abi_opaque
    {
        None
    } else {
        let mut set = committed_native_types.clone();
        set.extend(plan.pod_flat.types());
        set.extend(env.flat_i64_array.types());
        set.extend(env.flat_fields.types());
        set.extend(env.heap.split_i64_fields().iter().map(|&(ty, _)| ty));
        if env.heap.utf16_str_enabled() {
            crate::analysis::utf16_str::collect_abi_opaque_types(
                live.iter().filter_map(|name| table.get(name)),
                &mut set,
            );
        } else if encode_utf16_abi_opaque {
            crate::analysis::utf16_str::collect_encode_utf16_abi_opaque_types(
                live.iter().filter_map(|name| table.get(name)),
                &mut set,
            );
        }
        Some(set)
    };

    let str_join_excluded: BTreeSet<ItemId> = if env.heap.native_string_enabled()
        && !env.fat_str
        && !matches!(host_str, crate::plan::bstr_abi::HostStrMask::None)
    {
        let mut set = BTreeSet::new();
        crate::analysis::host_str_region::collect_str_join_abi_excluded_ids(
            live.iter().filter_map(|name| table.get(name)),
            &mut set,
        );
        set
    } else {
        BTreeSet::new()
    };

    let run_one = |pos: usize, entry: &PartitionPreAbi| {
        let part_funcs = &entry.funcs;
        if !part_funcs.values().any(Result::is_ok) {
            return AbiPlan::default();
        }
        let work = &partitions[entry.part_idx];
        let part_owned: BTreeSet<JsName> = work.slice.items.iter().cloned().collect();
        let interns: BTreeMap<JsName, &Interns> = part_funcs
            .keys()
            .filter_map(|name| {
                table
                    .get(name)
                    .and_then(|item| item.jir.interns())
                    .map(|interns| (name.clone(), interns))
            })
            .collect();
        let graph = callgraph::build(part_funcs, &interns);
        let part_effects = crate::analysis::effects::compute_with_options(
            part_funcs,
            &interns,
            &graph,
            crate::analysis::effects::EffectsOptions {
                has_custom_allocator,
                has_unwinding_panic: plan.track_panic_unwind(),
            },
        );
        let part_windowed = part_array_params.get(pos).map(|(_, w)| w);
        let has_extra_excluded =
            !str_join_excluded.is_empty() || part_windowed.is_some_and(|w| !w.is_empty());
        let local_excluded_owned: Option<BTreeSet<ItemId>> = has_extra_excluded.then(|| {
            let mut set = base_abi_excluded.clone();
            set.extend(str_join_excluded.iter().copied());
            if let Some(w) = part_windowed {
                for name in w.keys() {
                    if let Some(Ok(func)) = part_funcs.get(name) {
                        set.insert(func.item);
                    }
                }
            }
            set
        });
        let abi_excluded = local_excluded_owned.as_ref().unwrap_or(base_abi_excluded);
        let candidate = AbiPlan::plan_partition_local(
            AbiPlan::input(table, part_funcs, env.opts, abi_excluded, op_policy)
                .with_opaque_types(opaque_types.as_ref())
                .with_precomputed_effects(Some(&part_effects))
                .with_host_str(host_str),
            AbiPlan::partition_scope(
                &part_owned,
                &work.slice.local_only_callees,
                &plan.spill_prefix,
                &plan.sentinel_err,
            ),
        );
        if candidate.is_empty() {
            candidate
        } else {
            runner.screen_partition_abi(table, part_funcs, env, &candidate)
        }
    };

    if part_pre_abi.len() == 1 || crate::par::num_threads() <= 1 {
        return part_pre_abi
            .iter()
            .enumerate()
            .map(|(pos, entry)| run_one(pos, entry))
            .collect();
    }

    let mut ordered: Vec<(usize, usize)> = part_pre_abi
        .iter()
        .enumerate()
        .map(|(pos, entry)| {
            let weight: usize = entry
                .funcs
                .values()
                .map(|res| res.as_ref().map_or(1, |f| f.blocks.len()))
                .sum();
            (pos, weight)
        })
        .collect();
    ordered.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let planned: Vec<(usize, AbiPlan)> = crate::par::map(&ordered, |&(pos, _)| {
        (pos, run_one(pos, &part_pre_abi[pos]))
    });
    let mut slots: Vec<Option<AbiPlan>> = (0..part_pre_abi.len()).map(|_| None).collect();
    for (pos, abi) in planned {
        slots[pos] = Some(abi);
    }
    slots
        .into_iter()
        .map(|slot| slot.expect("invariant: every miss partition ABI slot populated"))
        .collect()
}

pub(super) struct PostAbiWindowedCfg<'a> {
    pub(super) miss_mode: MissMode,
    pub(super) opts: &'a Opts,
    pub(super) raw_byte_derefs: bool,
    pub(super) pod_flat: &'a PodFlatPlan,
}

pub(super) fn collect_changed_windowed_targets(
    pre_abi: &BTreeMap<JsName, u64>,
    post_abi: &BTreeMap<JsName, u64>,
) -> BTreeSet<JsName> {
    let mut changed = BTreeSet::new();
    for (name, &mask) in post_abi {
        if pre_abi.get(name).copied() != Some(mask) {
            changed.insert(name.clone());
        }
    }
    for (name, &mask) in pre_abi {
        if post_abi.get(name).copied() != Some(mask) {
            changed.insert(name.clone());
        }
    }
    changed
}

pub(super) fn func_calls_any_target(
    func: &Func,
    interns: &Interns,
    retargets: &crate::lower::CallRetargets,
    targets: &BTreeSet<JsName>,
) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                ..
            } = &op.kind
            {
                if let Some(retargeted) = retargets.get(item) {
                    if targets.contains(retargeted) {
                        return true;
                    }
                }
                if let Some(sym) = interns.str(*link_name) {
                    if targets.contains(sym) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

pub(super) fn collect_windowed_fallback_funcs<'a, S, R>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &AbiRewrittenFuncMap,
    changed: &BTreeSet<JsName>,
    skip_name: S,
    retargets_for: R,
) -> AbiRewrittenFuncMap
where
    S: Fn(&JsName) -> bool,
    R: Fn(&JsName) -> Cow<'a, crate::lower::CallRetargets>,
{
    if changed.is_empty() {
        return BTreeMap::new();
    }
    let mut out: AbiRewrittenFuncMap = BTreeMap::new();
    for (name, res) in funcs {
        if skip_name(name) {
            continue;
        }
        let affected = if changed.contains(name) {
            true
        } else if let (Ok(vf), Some(interns)) =
            (res, table.get(name).and_then(|it| it.jir.interns()))
        {
            let retargets = retargets_for(name);
            func_calls_any_target(vf.as_func(), interns, &retargets, changed)
        } else {
            false
        };
        if affected {
            out.insert(name.clone(), res.clone());
        }
    }
    out
}

pub(super) struct WholeProgramWindowedInput<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) rewritten_funcs: &'a AbiRewrittenFuncMap,
    pub(super) miss_groups: &'a IndexVec<GroupIdx, ThinLtoMissGroup>,
    pub(super) live: &'a BTreeSet<JsName>,
    pub(super) repr_bodies: &'a BTreeMap<JsName, crate::plan::native_types::NativeBody>,
    pub(super) pod_flat: &'a PodFlatPlan,
    pub(super) str_region: &'a InstalledStrRegion,
    pub(super) pre_abi_windowed: &'a BTreeMap<JsName, u64>,
}

pub(super) fn compute_whole_program_post_abi_windowed(
    input: WholeProgramWindowedInput<'_>,
) -> (BTreeMap<JsName, u64>, AbiRewrittenFuncMap) {
    let WholeProgramWindowedInput {
        table,
        rewritten_funcs,
        miss_groups,
        live,
        repr_bodies,
        pod_flat,
        str_region,
        pre_abi_windowed,
    } = input;
    let mut item_to_group: BTreeMap<&JsName, GroupIdx> = BTreeMap::new();
    for (g_idx, group) in miss_groups.iter_enumerated() {
        for name in group.offered_items.iter().chain(group.abi.clones().iter()) {
            item_to_group.insert(name, g_idx);
        }
    }
    let post_abi_live: BTreeSet<JsName> = live
        .iter()
        .filter(|name| !repr_bodies.contains_key(*name))
        .cloned()
        .collect();
    let retargets_for = |caller: &JsName| -> Cow<'_, crate::lower::CallRetargets> {
        let abi_plan = item_to_group
            .get(caller)
            .and_then(|&g| miss_groups[g].abi.plan());
        let str_repr = str_region.str_repr_for(caller, abi_plan);
        let plan_retargets = abi_plan.map_or(crate::lower::EMPTY_CALL_RETARGETS, |abi| {
            abi.call_retargets(caller)
        });
        match str_region.merged_retargets_for(str_repr, plan_retargets) {
            Some(merged) => Cow::Owned(merged),
            None => Cow::Borrowed(plan_retargets),
        }
    };
    let post_abi_windowed =
        crate::analysis::heap::compute_windowed_chunk_slice_params_post_abi_with(
            table,
            rewritten_funcs,
            &post_abi_live,
            Some(pod_flat),
            |name, item| {
                let &g_idx = item_to_group.get(name)?;
                miss_groups[g_idx].abi.plan()?.target_signature(name, item)
            },
            retargets_for,
        );
    let changed = collect_changed_windowed_targets(pre_abi_windowed, &post_abi_windowed);
    let fallback = collect_windowed_fallback_funcs(
        table,
        rewritten_funcs,
        &changed,
        |name| repr_bodies.contains_key(name),
        retargets_for,
    );
    (post_abi_windowed, fallback)
}

pub(super) fn compute_post_abi_erased_cast_facts(
    table: &BTreeMap<JsName, LinkItem>,
    rewritten_funcs: &AbiRewrittenFuncMap,
    repr_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
) -> Option<ErasedCastFacts> {
    if !opts.is_optimized() {
        return None;
    }
    let mut all_funcs: Vec<(&Func, &Interns)> = Vec::new();
    let mut allow_non_arith_zst = true;
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Fn || repr_bodies.contains_key(name) {
            continue;
        }
        if let Some(Ok(func)) = rewritten_funcs.get(name) {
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

pub(super) struct PartitionAbiInstallCtx<'a> {
    pub(super) partitions: &'a IndexVec<PartIdx, PartitionWork>,
    pub(super) win_cfg: PostAbiWindowedCfg<'a>,
}

pub(super) struct PartitionAbiInstallWork {
    pub(super) part_pre_abi: Vec<PartitionPreAbi>,
    pub(super) part_abis: Vec<AbiPlan>,
    pub(super) part_array_params: Vec<ArrayParamMaps>,
    pub(super) extra_miss_offered: Vec<JsName>,
    pub(super) extra_pre_abi: PreAbiFuncMap,
}

/// Installs disjoint per-partition ABI clones on the main thread, saves PreAbi backups of
/// rewritten items for fail-closed fallback, and advances `PreAbi -> AbiRewritten`.
pub(super) fn install_and_rewrite_partition_abis(
    table: &mut BTreeMap<JsName, LinkItem>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    ctx: &PartitionAbiInstallCtx<'_>,
    work: PartitionAbiInstallWork,
) -> (AbiRewrittenFuncMap, IndexVec<GroupIdx, ThinLtoMissGroup>) {
    let partitions = ctx.partitions;
    let win_cfg = &ctx.win_cfg;
    let PartitionAbiInstallWork {
        part_pre_abi,
        part_abis,
        mut part_array_params,
        extra_miss_offered,
        extra_pre_abi,
    } = work;
    let mut rewritten_funcs: AbiRewrittenFuncMap = BTreeMap::new();
    let mut miss_groups: IndexVec<GroupIdx, ThinLtoMissGroup> =
        IndexVec::with_capacity(part_pre_abi.len() + usize::from(!extra_miss_offered.is_empty()));
    let mut array_params_iter = part_array_params.drain(..);
    for (
        PartitionPreAbi {
            part_idx,
            funcs: mut part_funcs,
        },
        part_abi,
    ) in part_pre_abi.into_iter().zip(part_abis)
    {
        let (id_free_array_params, mut windowed_chunk_slice_params) =
            array_params_iter.next().unwrap_or_default();
        let work = &partitions[part_idx];
        if !part_abi.is_empty() {
            let mut pre_abi_touched: PreAbiFuncMap = BTreeMap::new();
            for (name, res) in &part_funcs {
                let needs_backup = part_abi.touches(name)
                    || part_abi.target_names().any(|t| t == name)
                    || part_abi.site_retargeted_callers().any(|c| c == name);
                if needs_backup {
                    pre_abi_touched.insert(name.clone(), res.clone());
                }
            }
            let abi_clones = part_abi.clone_items(table);
            part_abi.install_clones(table, &mut part_funcs);
            let ok_before: Vec<JsName> = part_funcs
                .iter()
                .filter(|(_, res)| res.is_ok())
                .map(|(name, _)| name.clone())
                .collect();
            let mut part_rewritten = part_abi.rewrite_verified(part_funcs, table);
            let rewrite_failed = ok_before
                .iter()
                .any(|name| part_rewritten.get(name).is_some_and(Result::is_err));
            let group_abi = if rewrite_failed {
                // Fail closed immediately: undo clones and restore untouched baseline IR for P.
                let noop = AbiPlan::default()
                    .noop_witness()
                    .expect("invariant: default AbiPlan is a no-op");
                for clone in &abi_clones {
                    table.remove(clone);
                    part_rewritten.remove(clone);
                }
                for (name, pre_res) in pre_abi_touched {
                    part_rewritten.insert(name, pre_res.map(|f| noop.advance_unchanged(f)));
                }
                GroupAbi::Baseline
            } else {
                for clone in &abi_clones {
                    defined.insert(clone.clone());
                    live.insert(clone.clone());
                }
                for spill in part_abi.spill_names() {
                    defined.insert(spill.clone());
                    live.insert(spill.clone());
                }
                if let Some(se) = part_abi.sentinel_err_name() {
                    defined.insert(se.clone());
                    live.insert(se.clone());
                }
                let mut pre_abi_windowed_chunk_slice_params = BTreeMap::new();
                let mut windowed_fallback_touched = BTreeMap::new();
                if !win_cfg.miss_mode.is_whole_program()
                    && win_cfg.opts.is_optimized()
                    && !win_cfg.raw_byte_derefs
                {
                    let part_scope: BTreeSet<JsName> = part_rewritten.keys().cloned().collect();
                    let post_abi_windowed =
                        crate::analysis::heap::compute_windowed_chunk_slice_params_post_abi(
                            table,
                            &part_rewritten,
                            &part_scope,
                            Some(win_cfg.pod_flat),
                            &part_abi,
                            |caller| Cow::Borrowed(part_abi.call_retargets(caller)),
                        );
                    let changed = collect_changed_windowed_targets(
                        &windowed_chunk_slice_params,
                        &post_abi_windowed,
                    );
                    if !changed.is_empty() {
                        let clone_set: BTreeSet<&JsName> = abi_clones.iter().collect();
                        windowed_fallback_touched = collect_windowed_fallback_funcs(
                            table,
                            &part_rewritten,
                            &changed,
                            |name| pre_abi_touched.contains_key(name) || clone_set.contains(name),
                            |caller| Cow::Borrowed(part_abi.call_retargets(caller)),
                        );
                    }
                    pre_abi_windowed_chunk_slice_params = windowed_chunk_slice_params;
                    windowed_chunk_slice_params = post_abi_windowed;
                }
                GroupAbi::Speculative(Box::new(SpeculativeGroupAbi {
                    plan: part_abi,
                    clones: abi_clones,
                    pre_abi_touched,
                    pre_abi_windowed_chunk_slice_params,
                    windowed_fallback_touched,
                }))
            };
            rewritten_funcs.extend(part_rewritten);
            miss_groups.push(ThinLtoMissGroup {
                kind: MissGroupKind::CachedPartition(part_idx),
                offered_items: work.offered_items.clone(),
                abi: group_abi,
                id_free_array_params,
                windowed_chunk_slice_params,
            });
        } else {
            rewritten_funcs.extend(AbiPlan::default().rewrite_verified(part_funcs, table));
            miss_groups.push(ThinLtoMissGroup {
                kind: MissGroupKind::CachedPartition(part_idx),
                offered_items: work.offered_items.clone(),
                abi: GroupAbi::Baseline,
                id_free_array_params,
                windowed_chunk_slice_params,
            });
        }
    }
    if !extra_miss_offered.is_empty() {
        rewritten_funcs.extend(AbiPlan::default().rewrite_verified(extra_pre_abi, table));
        miss_groups.push(ThinLtoMissGroup {
            kind: MissGroupKind::ExtraUncached,
            offered_items: extra_miss_offered,
            abi: GroupAbi::Baseline,
            id_free_array_params: BTreeMap::new(),
            windowed_chunk_slice_params: BTreeMap::new(),
        });
    }
    (rewritten_funcs, miss_groups)
}
