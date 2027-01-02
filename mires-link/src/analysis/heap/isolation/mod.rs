//! Tier-A allocator isolation and inter-procedural pointer-provenance verification.
//!
//! Proves whether non-`Rc`/`Arc` raw allocations (`__rust_alloc` / `__rust_dealloc` /
//! `__rust_realloc`) and byte-to-non-scalar pointer retypes (`unscale` / `unscale_uninit` /
//! `unscale_1_ind` / `retype`) are strictly isolated from Tier-A typed-heap buffers.

#![deny(clippy::wildcard_enum_match_arm)]

mod dealloc_flow;
mod dyn_bytes;
mod field_audit;
mod prov;
mod refine;
#[cfg(test)]
mod tests;
mod vec_from_raw;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{Func, OpKind, RCallee, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{CallSemantic, CastKind, DefinitionId, StandardOperation};
use mires_object::jir::types::{TypeId, TypeKind, TypeTable};

use crate::analysis::byte_views::{reachable_blocks, ByteViewPlan};
use crate::analysis::graph::Lattice;
use crate::analysis::reach::InterceptedOpPolicy;
use crate::analysis::std_index::visit_const_fn_names;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::pod_flat::PodFlatPlan;

use super::{item_std_op, HeapReachFlags, ReachOutcome, TrackedSet};

pub(super) use dyn_bytes::{func_has_byte_retype_candidate, func_has_unsized_dyn_byte_access};

use dyn_bytes::is_tier_a_byte_retype_cast;
use field_audit::{audit_isolated_raw_fields, FieldAuditEnv};
use prov::{
    callee_is_raw_dealloc_or_realloc, check_prov_at_sink, compute_func_ptr_prov,
    is_intercepted_tier_a_call, FnProvInfo,
};
use refine::{const_folded_live_blocks, refine_dealloc_prov_at_block, RefineCx};
use vec_from_raw::{verify_vec_from_raw_parts_tier_a_only, VecFromRawAudit};

struct SinkDemandState {
    eff_non_rc_raw_alloc: bool,
    byte_buf_retyped: bool,
    debug_reason: Option<String>,
    dealloc_fields: BTreeSet<AdtField>,
    retype_fields: BTreeSet<AdtField>,
    param_reaches_dealloc: BTreeMap<JsName, u64>,
    param_reaches_retype: BTreeMap<JsName, u64>,
}

struct IsolationFixpointMaps {
    prov_info_map: BTreeMap<JsName, FnProvInfo>,
    val_prov_map: BTreeMap<JsName, Vec<PtrProv>>,
    cell_prov_map: BTreeMap<JsName, Vec<PtrProv>>,
}

fn solve_interproc_ptr_prov<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    policy: InterceptedOpPolicy,
    reach: &ReachOutcome,
    pod_flat: Option<&PodFlatPlan>,
) -> IsolationFixpointMaps {
    let jir_work: Vec<(&JsName, &Func, &Interns)> = reach
        .reachable_jir
        .iter()
        .filter_map(|name| {
            let func: &Func = funcs.get(name)?.as_ref().ok()?.borrow();
            let interns = table.get(name)?.jir.interns()?;
            Some((name, func, interns))
        })
        .collect();
    let name_to_idx: HashMap<&str, usize> = jir_work
        .iter()
        .enumerate()
        .map(|(i, &(name, ..))| (name.as_str(), i))
        .collect();
    let name_to_idx_ref = &name_to_idx;
    let built_infos = crate::par::map(&jir_work, |&(name, func, interns)| {
        let info = FnProvInfo::build(func, interns);
        let mut callees = Vec::new();
        for &b_id in &info.rpo_blocks {
            if let Some(block) = func.blocks.get(b_id) {
                for op in block.all_ops() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } = &op.kind
                    {
                        if let Some(&callee_i) =
                            interns.str(*link_name).and_then(|s| name_to_idx_ref.get(s))
                        {
                            callees.push(callee_i);
                        }
                    }
                }
            }
        }
        callees.sort_unstable();
        callees.dedup();
        (name, info, callees)
    });
    let mut prov_info_map: BTreeMap<JsName, FnProvInfo> = BTreeMap::new();
    let mut callers_of: Vec<Vec<usize>> = vec![Vec::new(); jir_work.len()];
    // Seed every JIR item in `jir_work` with `PtrProv::bottom()` while leaving external/non-JIR
    // callees absent (`None -> PtrProv::Top` fail-closed). This makes Pass 0 order-independent
    // and parallelizable while converging monotonically to the canonical least fixed point.
    let mut func_ret_prov: BTreeMap<JsName, PtrProv> = BTreeMap::new();
    for (caller_idx, (name, info, callees)) in built_infos.into_iter().enumerate() {
        prov_info_map.insert(name.clone(), info);
        func_ret_prov.insert(name.clone(), PtrProv::bottom());
        for callee_idx in callees {
            callers_of[callee_idx].push(caller_idx);
        }
    }

    let mut val_prov_map: BTreeMap<JsName, Vec<PtrProv>> = BTreeMap::new();
    let mut cell_prov_map: BTreeMap<JsName, Vec<PtrProv>> = BTreeMap::new();

    let mut dirty: Vec<usize> = (0..jir_work.len()).collect();
    let mut next_dirty_mark: Vec<bool> = vec![false; jir_work.len()];
    while !dirty.is_empty() {
        let ret_snapshot = &func_ret_prov;
        let prov_ref = &prov_info_map;
        let jir_ref = &jir_work;
        let eval_one = |idx: usize| {
            let (name, func, interns) = jir_ref[idx];
            let prov_info = &prov_ref[name];
            let (vprov, cprov, rprov) = compute_func_ptr_prov(
                func,
                interns,
                prov_info,
                table,
                policy,
                ret_snapshot,
                pod_flat,
            );
            (idx, name, vprov, cprov, rprov)
        };
        let wave = if dirty.len() >= 16 && crate::par::num_threads() > 1 {
            crate::par::map(&dirty, |&idx| eval_one(idx))
        } else {
            dirty.iter().map(|&idx| eval_one(idx)).collect()
        };
        let mut next_dirty = Vec::new();
        for (idx, name, vprov, cprov, rprov) in wave {
            val_prov_map.insert(name.clone(), vprov);
            cell_prov_map.insert(name.clone(), cprov);
            let entry = func_ret_prov
                .entry(name.clone())
                .or_insert_with(PtrProv::bottom);
            if entry.join(&rprov) {
                for &caller_idx in &callers_of[idx] {
                    if !next_dirty_mark[caller_idx] {
                        next_dirty_mark[caller_idx] = true;
                        next_dirty.push(caller_idx);
                    }
                }
            }
        }
        next_dirty.sort_unstable();
        for &idx in &next_dirty {
            next_dirty_mark[idx] = false;
        }
        dirty = next_dirty;
    }

    IsolationFixpointMaps {
        prov_info_map,
        val_prov_map,
        cell_prov_map,
    }
}

fn collect_direct_sink_demands<F: std::borrow::Borrow<Func>>(
    refine_cx: &RefineCx<'_, F>,
    reach: &ReachOutcome,
    is_external: &impl Fn(&JsName) -> bool,
    demands: &mut SinkDemandState,
) {
    let table = refine_cx.link_table;
    let funcs = refine_cx.funcs;
    let policy = refine_cx.policy;
    for name in &reach.reachable_non_rc_jir {
        let (Some(prov_info), Some(val_prov)) = (
            refine_cx.prov_info_map.get(name),
            refine_cx.val_prov_map.get(name),
        ) else {
            continue;
        };
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|i| i.jir.interns()),
        ) else {
            continue;
        };
        let func: &Func = func.borrow();
        let caller_ext = is_external(name);
        let mut live_blocks: Option<BTreeSet<mires_jir_ssa::repr::RBlockId>> = None;
        for &b_id in &prov_info.rpo_blocks {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                if let OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } = &op.kind
                {
                    if reach.flags.raw_alloc_reach.non_rc()
                        && !demands.eff_non_rc_raw_alloc
                        && !is_intercepted_tier_a_call(semantic, callee, interns, table, policy)
                        && callee_is_raw_dealloc_or_realloc(callee, interns)
                    {
                        let live = live_blocks.get_or_insert_with(|| {
                            const_folded_live_blocks(refine_cx, func, interns, prov_info)
                        });
                        if !live.contains(&b_id) {
                            continue;
                        }
                        if let Some(&ptr_arg) = args.first() {
                            let mask = demands
                                .param_reaches_dealloc
                                .entry(name.clone())
                                .or_insert(0);
                            let refined = refine_dealloc_prov_at_block(
                                refine_cx, func, interns, prov_info, b_id, ptr_arg, val_prov,
                            );
                            if let Err(err) = check_prov_at_sink(
                                &refined,
                                false,
                                caller_ext,
                                &mut demands.dealloc_fields,
                                mask,
                                &format!("{name}: dealloc/realloc"),
                            ) {
                                demands.eff_non_rc_raw_alloc = true;
                                demands.debug_reason = Some(err);
                            }
                        } else {
                            demands.eff_non_rc_raw_alloc = true;
                            demands.debug_reason =
                                Some(format!("{name}: dealloc/realloc missing ptr arg"));
                        }
                    }
                } else if let OpKind::Cast {
                    kind, v, from, to, ..
                } = &op.kind
                {
                    if !demands.byte_buf_retyped
                        && is_tier_a_byte_retype_cast(
                            &interns.types,
                            refine_cx.pod_flat,
                            *kind,
                            *from,
                            *to,
                        )
                    {
                        let live = live_blocks.get_or_insert_with(|| {
                            const_folded_live_blocks(refine_cx, func, interns, prov_info)
                        });
                        if !live.contains(&b_id) {
                            continue;
                        }
                        let mask = demands
                            .param_reaches_retype
                            .entry(name.clone())
                            .or_insert(0);
                        if let Err(err) = check_prov_at_sink(
                            &val_prov[v.0 as usize],
                            true,
                            caller_ext,
                            &mut demands.retype_fields,
                            mask,
                            &format!("{name}: byte retype cast"),
                        ) {
                            demands.byte_buf_retyped = true;
                            if demands.debug_reason.is_none() {
                                demands.debug_reason = Some(err);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn propagate_caller_sink_demands<F: std::borrow::Borrow<Func>>(
    refine_cx: &RefineCx<'_, F>,
    reach: &ReachOutcome,
    is_external: &impl Fn(&JsName) -> bool,
    demands: &mut SinkDemandState,
) {
    if (demands.eff_non_rc_raw_alloc || demands.param_reaches_dealloc.values().all(|&m| m == 0))
        && (demands.byte_buf_retyped || demands.param_reaches_retype.values().all(|&m| m == 0))
    {
        return;
    }
    let table = refine_cx.link_table;
    let funcs = refine_cx.funcs;
    let policy = refine_cx.policy;
    loop {
        let mut changed = false;
        let snapshot_dealloc = demands.param_reaches_dealloc.clone();
        let snapshot_retype = demands.param_reaches_retype.clone();
        for name in &reach.reachable_jir {
            let is_non_rc = reach.reachable_non_rc_jir.contains(name);
            let (Some(prov_info), Some(val_prov)) = (
                refine_cx.prov_info_map.get(name),
                refine_cx.val_prov_map.get(name),
            ) else {
                continue;
            };
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(name),
                table.get(name).and_then(|i| i.jir.interns()),
            ) else {
                continue;
            };
            let func: &Func = func.borrow();
            let caller_ext = is_external(name);
            let mut live_blocks: Option<BTreeSet<mires_jir_ssa::repr::RBlockId>> = None;
            for &b_id in &prov_info.rpo_blocks {
                let Some(block) = func.blocks.get(b_id) else {
                    continue;
                };
                for op in block.all_ops() {
                    let OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } = &op.kind
                    else {
                        continue;
                    };
                    let RCallee::Direct { link_name, .. } = callee else {
                        continue;
                    };
                    if is_intercepted_tier_a_call(semantic, callee, interns, table, policy) {
                        continue;
                    }
                    let Some(cname) = interns.str(*link_name) else {
                        continue;
                    };
                    if is_non_rc && !demands.eff_non_rc_raw_alloc {
                        if let Some(&dmask) = snapshot_dealloc.get(cname) {
                            let live = live_blocks.get_or_insert_with(|| {
                                const_folded_live_blocks(refine_cx, func, interns, prov_info)
                            });
                            if !live.contains(&b_id) {
                                continue;
                            }
                            let mut m = dmask;
                            while m != 0 {
                                let idx = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let Some(&arg) = args.get(idx) else {
                                    demands.eff_non_rc_raw_alloc = true;
                                    demands.debug_reason =
                                        Some(format!("{name}: missing dealloc arg {idx}"));
                                    break;
                                };
                                let prev_fields = demands.dealloc_fields.len();
                                let entry = demands
                                    .param_reaches_dealloc
                                    .entry(name.clone())
                                    .or_insert(0);
                                let prev_mask = *entry;
                                let refined = refine_dealloc_prov_at_block(
                                    refine_cx, func, interns, prov_info, b_id, arg, val_prov,
                                );
                                if let Err(err) = check_prov_at_sink(
                                    &refined,
                                    false,
                                    caller_ext,
                                    &mut demands.dealloc_fields,
                                    entry,
                                    &format!("{name}: caller dealloc arg {idx} -> `{cname}`"),
                                ) {
                                    demands.eff_non_rc_raw_alloc = true;
                                    demands.debug_reason = Some(err);
                                    break;
                                }
                                if *entry != prev_mask
                                    || demands.dealloc_fields.len() != prev_fields
                                {
                                    changed = true;
                                }
                            }
                        }
                    }
                    if !demands.byte_buf_retyped {
                        if let Some(&rmask) = snapshot_retype.get(cname) {
                            let live = live_blocks.get_or_insert_with(|| {
                                const_folded_live_blocks(refine_cx, func, interns, prov_info)
                            });
                            if !live.contains(&b_id) {
                                continue;
                            }
                            let mut m = rmask;
                            while m != 0 {
                                let idx = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let Some(&arg) = args.get(idx) else {
                                    demands.byte_buf_retyped = true;
                                    if demands.debug_reason.is_none() {
                                        demands.debug_reason =
                                            Some(format!("{name}: missing retype arg {idx}"));
                                    }
                                    break;
                                };
                                let prev_fields = demands.retype_fields.len();
                                let entry = demands
                                    .param_reaches_retype
                                    .entry(name.clone())
                                    .or_insert(0);
                                let prev_mask = *entry;
                                if let Err(err) = check_prov_at_sink(
                                    &val_prov[arg.0 as usize],
                                    true,
                                    caller_ext,
                                    &mut demands.retype_fields,
                                    entry,
                                    &format!("{name}: caller retype arg {idx} -> `{cname}`"),
                                ) {
                                    demands.byte_buf_retyped = true;
                                    if demands.debug_reason.is_none() {
                                        demands.debug_reason = Some(err);
                                    }
                                    break;
                                }
                                if *entry != prev_mask || demands.retype_fields.len() != prev_fields
                                {
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// Verifies whether Tier-A (`typed_heap_enabled` / `native_vec_enabled`) is sound in the presence
/// of non-`Rc`/`Arc` raw allocations (`__rust_alloc` / `__rust_dealloc` / `__rust_realloc`) and
/// byte-to-non-scalar pointer retypes (`unscale` / `unscale_uninit` / `unscale_1_ind` / `retype`).
///
/// 100% fail-closed: any non-isolated raw dealloc/realloc or unverified byte retype disables Tier A.
pub(super) fn verify_tier_a_isolation<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    opts: &Opts,
    byte_views: ByteViewPlan,
    policy: InterceptedOpPolicy,
    reach: &ReachOutcome,
    pod_flat: Option<&PodFlatPlan>,
) -> TierAIsolation {
    let mut demands = SinkDemandState {
        eff_non_rc_raw_alloc: false,
        byte_buf_retyped: reach.flags.has(HeapReachFlags::HAS_FALLBACK_BYTE_RETYPE),
        debug_reason: None,
        dealloc_fields: BTreeSet::new(),
        retype_fields: BTreeSet::new(),
        param_reaches_dealloc: BTreeMap::new(),
        param_reaches_retype: BTreeMap::new(),
    };

    if reach.flags.raw_alloc_reach.non_rc()
        && reach
            .flags
            .has(HeapReachFlags::HAS_FALLBACK_FN | HeapReachFlags::HAS_NON_RC_FALLBACK_RAW_ALLOC)
    {
        demands.eff_non_rc_raw_alloc = true;
        demands.debug_reason = Some("fallback_fn_with_non_rc_raw_alloc".to_owned());
    }

    let has_any_byte_retype_cast =
        if reach.reachable_non_rc_jir.len() >= 64 && crate::par::num_threads() > 1 {
            let work: Vec<(&Func, &TypeTable)> = reach
                .reachable_non_rc_jir
                .iter()
                .filter_map(|name| {
                    let func: &Func = funcs.get(name)?.as_ref().ok()?.borrow();
                    let types = &table.get(name)?.jir.interns()?.types;
                    Some((func, types))
                })
                .collect();
            let n_chunks = (crate::par::num_threads() * 4).clamp(1, work.len().max(1));
            let chunk_size = work.len().div_ceil(n_chunks);
            let chunks: Vec<&[(&Func, &TypeTable)]> = work.chunks(chunk_size).collect();
            crate::par::map(&chunks, |chunk| {
                chunk
                    .iter()
                    .any(|&(func, types)| func_has_byte_retype_candidate(func, types, pod_flat))
            })
            .into_iter()
            .any(|hit| hit)
        } else {
            reach.reachable_non_rc_jir.iter().any(|name| {
                let (Some(Ok(func)), Some(interns)) = (
                    funcs.get(name),
                    table.get(name).and_then(|i| i.jir.interns()),
                ) else {
                    return false;
                };
                func_has_byte_retype_candidate(func.borrow(), &interns.types, pod_flat)
            })
        };

    if (!reach.flags.raw_alloc_reach.non_rc() || demands.eff_non_rc_raw_alloc)
        && !has_any_byte_retype_cast
    {
        return TierAIsolation {
            non_rc_raw_alloc_reachable: demands.eff_non_rc_raw_alloc,
            byte_buf_retyped_on_tier_a: demands.byte_buf_retyped,
            isolated_raw_alloc_needs_byte_slice_ref: false,
            vec_from_raw_disqualified: TrackedSet::empty(),
            debug_reason: demands.debug_reason.or_else(|| {
                demands
                    .byte_buf_retyped
                    .then(|| "fallback_fn_byte_retype".to_owned())
            }),
        };
    }

    let maps = solve_interproc_ptr_prov(table, funcs, policy, reach, pod_flat);
    let is_external = |name: &JsName| -> bool {
        reach.flags.has(HeapReachFlags::HAS_FALLBACK_FN)
            || reach.addr_taken_items.contains(name)
            || opts.roots().iter().any(|r| r == name.as_str())
            || table
                .get(name)
                .is_some_and(|item| item.linkage.is_root() || item.linkage.is_exported())
    };
    let refine_cx = RefineCx {
        link_table: table,
        funcs,
        policy,
        prov_info_map: &maps.prov_info_map,
        val_prov_map: &maps.val_prov_map,
        pod_flat,
    };

    collect_direct_sink_demands(&refine_cx, reach, &is_external, &mut demands);
    propagate_caller_sink_demands(&refine_cx, reach, &is_external, &mut demands);

    if !demands.eff_non_rc_raw_alloc && !demands.dealloc_fields.is_empty() {
        let audit_env = FieldAuditEnv {
            table,
            funcs,
            policy,
            prov_info_map: &maps.prov_info_map,
            val_prov_map: &maps.val_prov_map,
            cell_prov_map: &maps.cell_prov_map,
            is_external: &is_external,
        };
        if let Err(err) = audit_isolated_raw_fields(&demands.dealloc_fields, audit_env) {
            demands.eff_non_rc_raw_alloc = true;
            demands.debug_reason = Some(format!("dealloc field audit failed: {err}"));
        }
    }
    if !demands.byte_buf_retyped && !demands.retype_fields.is_empty() {
        let audit_env = FieldAuditEnv {
            table,
            funcs,
            policy,
            prov_info_map: &maps.prov_info_map,
            val_prov_map: &maps.val_prov_map,
            cell_prov_map: &maps.cell_prov_map,
            is_external: &is_external,
        };
        if let Err(err) = audit_isolated_raw_fields(&demands.retype_fields, audit_env) {
            demands.byte_buf_retyped = true;
            if demands.debug_reason.is_none() {
                demands.debug_reason = Some(format!("retype field audit failed: {err}"));
            }
        }
    }

    let mut vec_from_raw_disqualified = TrackedSet::empty();
    if reach.flags.raw_alloc_reach.non_rc()
        && !demands.eff_non_rc_raw_alloc
        && reach.flags.has(HeapReachFlags::NATIVE_VEC_FROM_RAW_PARTS)
    {
        match verify_vec_from_raw_parts_tier_a_only(
            table,
            funcs,
            policy,
            reach,
            &maps.prov_info_map,
            &is_external,
        ) {
            VecFromRawAudit::AllClean => {}
            VecFromRawAudit::DisqualifiedTypes { types, reason } => {
                vec_from_raw_disqualified = TrackedSet::Exact(types);
                if demands.debug_reason.is_none() {
                    demands.debug_reason = Some(format!(
                        "vec_from_raw_parts per-type disqualification: {reason}"
                    ));
                }
            }
            VecFromRawAudit::DisqualifyAll(err) => {
                vec_from_raw_disqualified.mark_all();
                demands.eff_non_rc_raw_alloc = true;
                demands.debug_reason =
                    Some(format!("vec_from_raw_parts tier-a audit failed: {err}"));
            }
        }
    }

    let isolated_raw_alloc_needs_byte_slice_ref = reach.flags.raw_alloc_reach.non_rc()
        && !demands.eff_non_rc_raw_alloc
        && !byte_views.raw_byte_derefs();

    TierAIsolation {
        non_rc_raw_alloc_reachable: demands.eff_non_rc_raw_alloc,
        byte_buf_retyped_on_tier_a: demands.byte_buf_retyped,
        isolated_raw_alloc_needs_byte_slice_ref,
        vec_from_raw_disqualified,
        debug_reason: demands.debug_reason,
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum AdtTarget {
    Struct(DefinitionId),
    Enum(TypeId),
    Union(TypeId),
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum AdtFieldBase {
    Struct(DefinitionId, u32),
    Enum(TypeId, u32, u32),
    Union(TypeId, u32),
}

impl AdtFieldBase {
    const fn target(self) -> AdtTarget {
        match self {
            Self::Struct(def, _) => AdtTarget::Struct(def),
            Self::Enum(ty, _, _) => AdtTarget::Enum(ty),
            Self::Union(ty, _) => AdtTarget::Union(ty),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct AdtField {
    base: AdtFieldBase,
    /// Optional tuple element index when `base` has `TypeKind::Tuple` (e.g. a union's heap
    /// variant holding `(NonNull<T>, usize)` where element `0` is the heap pointer and element
    /// `1` is the mutable length).
    tuple_elem: Option<u32>,
}

impl AdtField {
    const fn plain(base: AdtFieldBase) -> Self {
        Self {
            base,
            tuple_elem: None,
        }
    }

    const fn with_tuple_elem(base: AdtFieldBase, elem: u32) -> Self {
        Self {
            base,
            tuple_elem: Some(elem),
        }
    }

    const fn target(self) -> AdtTarget {
        self.base.target()
    }
}

const MAX_TRACKED_FIELDS: usize = 8;

/// Finite set of tracked pointer provenance sources (`KnownProv::default()` is canonical bottom).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct KnownProv {
    flags: u8,
    fields: BTreeSet<AdtField>,
    /// ADT fields whose pointers passed through `scale`: required only at `dealloc`/`realloc`
    /// sinks (byte retypes reverse `$s` without consulting `_blocks`).
    scaled_fields: BTreeSet<AdtField>,
    params: u64,
    /// Parameter bits that passed through `scale`: required only at `dealloc`/`realloc` sinks.
    scaled_params: u64,
}

impl KnownProv {
    const RAW_ALLOC: u8 = 1 << 0;
    const CONST_OR_DANGLING: u8 = 1 << 1;
    /// Set when a provenance-free thin raw pointer was transmuted directly from a fieldless
    /// integer-repr enum (e.g. `core::ptr::Alignment::dangling()`). Safe at raw-alloc / isolated
    /// field sinks, while `is_pure_const()` remains `false` so re-exposing it still fails closed.
    const NO_PROV_DANGLING: u8 = 1 << 2;
    /// Set when a `Top` pointer passed through a wide-to-byte `scale` cast (safe for byte
    /// retypes, fails closed at `dealloc`/`realloc`).
    const SCALED_TOP: u8 = 1 << 3;

    #[inline]
    const fn has_scaled_top(&self) -> bool {
        (self.flags & Self::SCALED_TOP) != 0
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.flags == 0
            && self.fields.is_empty()
            && self.scaled_fields.is_empty()
            && self.params == 0
            && self.scaled_params == 0
    }
}

/// Canonical abstract pointer provenance for verifying Tier-A isolation of raw allocations and
/// byte-to-non-scalar retype casts (`unscale` / `unscale_uninit` / `unscale_1_ind` / `retype`).
///
/// Bottom is uniquely represented by `PtrProv::Finite(KnownProv::default())`, making an empty
/// `Known` duplicating a separate `Bot` variant unrepresentable.
#[derive(Clone, Debug, PartialEq, Eq)]
enum PtrProv {
    Finite(KnownProv),
    Top,
}

impl PtrProv {
    fn raw_alloc() -> Self {
        Self::Finite(KnownProv {
            flags: KnownProv::RAW_ALLOC,
            ..KnownProv::default()
        })
    }

    fn const_or_dangling() -> Self {
        Self::Finite(KnownProv {
            flags: KnownProv::CONST_OR_DANGLING,
            ..KnownProv::default()
        })
    }

    fn no_prov_dangling() -> Self {
        Self::Finite(KnownProv {
            flags: KnownProv::NO_PROV_DANGLING,
            ..KnownProv::default()
        })
    }

    fn scaled_from(inner: &Self) -> Self {
        match inner {
            Self::Top => Self::Finite(KnownProv {
                flags: KnownProv::SCALED_TOP,
                ..KnownProv::default()
            }),
            Self::Finite(known) => {
                let mut scaled_fields = known.scaled_fields.clone();
                scaled_fields.extend(known.fields.iter().copied());
                Self::Finite(KnownProv {
                    flags: known.flags,
                    fields: BTreeSet::new(),
                    scaled_fields,
                    params: 0,
                    scaled_params: known.params | known.scaled_params,
                })
            }
        }
    }

    fn field(af: AdtField) -> Self {
        let mut fields = BTreeSet::new();
        fields.insert(af);
        Self::Finite(KnownProv {
            fields,
            ..KnownProv::default()
        })
    }

    fn param(idx: usize) -> Self {
        if idx < 64 {
            Self::Finite(KnownProv {
                params: 1u64 << idx,
                ..KnownProv::default()
            })
        } else {
            Self::Top
        }
    }

    fn is_non_empty_finite(&self) -> bool {
        matches!(self, Self::Finite(known) if !known.is_empty())
    }

    fn is_pure_const(&self) -> bool {
        matches!(
            self,
            Self::Finite(KnownProv {
                flags: KnownProv::CONST_OR_DANGLING,
                fields,
                scaled_fields,
                params: 0,
                scaled_params: 0,
            }) if fields.is_empty() && scaled_fields.is_empty()
        )
    }

    fn substitute_params(&self, args: &[ValueId], caller_prov: &[PtrProv]) -> Self {
        match self {
            Self::Top => Self::Top,
            Self::Finite(known) => {
                let mut out = Self::Finite(KnownProv {
                    flags: known.flags,
                    fields: known.fields.clone(),
                    scaled_fields: known.scaled_fields.clone(),
                    params: 0,
                    scaled_params: 0,
                });
                let mut mask = known.params;
                while mask != 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    if let Some(&arg) = args.get(idx) {
                        out.join(&caller_prov[arg.0 as usize]);
                    } else {
                        out.join(&Self::Top);
                    }
                }
                let mut smask = known.scaled_params;
                while smask != 0 {
                    let idx = smask.trailing_zeros() as usize;
                    smask &= smask - 1;
                    if let Some(&arg) = args.get(idx) {
                        out.join(&Self::scaled_from(&caller_prov[arg.0 as usize]));
                    } else {
                        out.join(&Self::scaled_from(&Self::Top));
                    }
                }
                out
            }
        }
    }
}

impl Lattice for PtrProv {
    fn bottom() -> Self {
        Self::Finite(KnownProv::default())
    }

    fn join(&mut self, other: &Self) -> bool {
        match (&mut *self, other) {
            (Self::Top, Self::Finite(_) | Self::Top) => false,
            (Self::Finite(_), Self::Top) => {
                *self = Self::Top;
                true
            }
            (Self::Finite(dst), Self::Finite(src)) => {
                if src.is_empty() {
                    return false;
                }
                let mut changed = false;
                if (dst.flags | src.flags) != dst.flags {
                    dst.flags |= src.flags;
                    changed = true;
                }
                if (dst.params | src.params) != dst.params {
                    dst.params |= src.params;
                    changed = true;
                }
                if (dst.scaled_params | src.scaled_params) != dst.scaled_params {
                    dst.scaled_params |= src.scaled_params;
                    changed = true;
                }
                for af in &src.fields {
                    if dst.fields.insert(*af) {
                        changed = true;
                    }
                }
                for af in &src.scaled_fields {
                    if dst.scaled_fields.insert(*af) {
                        changed = true;
                    }
                }
                if dst.fields.len() + dst.scaled_fields.len() > MAX_TRACKED_FIELDS {
                    *self = Self::Top;
                    return true;
                }
                changed
            }
        }
    }
}

pub(super) struct TierAIsolation {
    pub(super) non_rc_raw_alloc_reachable: bool,
    pub(super) byte_buf_retyped_on_tier_a: bool,
    pub(super) isolated_raw_alloc_needs_byte_slice_ref: bool,
    pub(super) vec_from_raw_disqualified: TrackedSet<TypeId>,
    pub(super) debug_reason: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct ConversionHookFlags {
    bits: u8,
    pub(super) rc_retyped_types: BTreeSet<TypeId>,
}

impl ConversionHookFlags {
    pub(super) const NATIVE_VEC_FROM_RAW_PARTS: u8 = 1 << 0;
    pub(super) const NATIVE_STR_INTO_BYTES: u8 = 1 << 1;
    pub(super) const NATIVE_STR_FROM_VEC: u8 = 1 << 2;
    pub(super) const NATIVE_STR_CAPACITY: u8 = 1 << 3;
    pub(super) const RC_RETYPE: u8 = 1 << 4;

    #[inline]
    pub(super) const fn has(&self, mask: u8) -> bool {
        (self.bits & mask) != 0
    }

    #[inline]
    pub(super) fn set(&mut self, mask: u8) {
        self.bits |= mask;
    }

    #[inline]
    pub(super) const fn bits(&self) -> u8 {
        self.bits
    }

    #[inline]
    pub(super) fn set_bits(&mut self, bits: u8) {
        self.bits |= bits;
    }
}

pub(crate) fn leaf_unsized_tail_ty(table: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    let mut last = None;
    for _ in 0..8 {
        let Some(tail) = table.unsized_tail(ty) else {
            break;
        };
        last = Some(tail.ty);
        ty = tail.ty;
    }
    last
}

/// Collects peeled pointee and unsized-tail `TypeId`s (`RcInner<[T]>`, `[T]`, `str`) targeted by
/// pointer casts or fat-pointer constructions that lower to `__rt.retype_rc` (such as
/// `Rc::from_raw` / `Arc::from_raw` / `Rc::<CStr>::from` / `Rc::allocate_for_ptr_in`).
pub(super) fn collect_func_rc_retyped_types(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    out_types: &mut BTreeSet<TypeId>,
) -> bool {
    let mut found = false;
    for b_id in reachable_blocks(func, table) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Cast { kind, from, to, .. } => {
                    if !matches!(kind, CastKind::PtrToPtr | CastKind::Transmute) {
                        continue;
                    }
                    let Some(to_pt) = value::pointee_of(table, *to) else {
                        continue;
                    };
                    let Some(to_leaf) = leaf_unsized_tail_ty(table, to_pt) else {
                        continue;
                    };
                    if !matches!(
                        value::kind(table, to_leaf),
                        Some(TypeKind::Slice(_) | TypeKind::Str)
                    ) {
                        continue;
                    }
                    let from_has_tail = value::pointee_of(table, *from)
                        .and_then(|fp| leaf_unsized_tail_ty(table, fp))
                        .is_some();
                    if !from_has_tail {
                        out_types.insert(table.peeled(to_pt));
                        out_types.insert(table.peeled(to_leaf));
                        found = true;
                    }
                }
                OpKind::Aggregate { ty, .. } => {
                    if let Some(pt) = value::pointee_of(table, *ty) {
                        if let Some(tail) = table.unsized_tail(pt) {
                            if matches!(
                                value::kind(table, tail.ty),
                                Some(TypeKind::Slice(_) | TypeKind::Str)
                            ) {
                                out_types.insert(table.peeled(pt));
                                out_types.insert(table.peeled(tail.ty));
                                found = true;
                            }
                        }
                    }
                }
                OpKind::Intrinsic { name, .. } => {
                    if interns.str(*name) == Some("aggregate_raw_ptr") {
                        if let Some(res_ty) =
                            op.result.and_then(|r| func.values.get(r)).map(|d| d.ty)
                        {
                            if let Some(pt) = value::pointee_of(table, res_ty) {
                                if let Some(tail) = table.unsized_tail(pt) {
                                    if matches!(
                                        value::kind(table, tail.ty),
                                        Some(TypeKind::Slice(_) | TypeKind::Str)
                                    ) {
                                        out_types.insert(table.peeled(pt));
                                        out_types.insert(table.peeled(tail.ty));
                                        found = true;
                                    }
                                }
                            }
                        }
                    }
                }
                // No other op lowers to `__rt.retype_rc` on an unsized-tail pointer.
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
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
                | OpKind::Call { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    found
}

pub(super) fn scan_func_for_conversion_hooks_and_addr_taken(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    hooks: &mut ConversionHookFlags,
    addr_taken: &mut BTreeSet<JsName>,
) {
    for b_id in reachable_blocks(func, &interns.types) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            if let OpKind::Call {
                callee, semantic, ..
            } = &op.kind
            {
                let std_op = if let CallSemantic::Standard(std_op) = semantic {
                    Some(*std_op)
                } else if let RCallee::Direct { link_name, .. } = callee {
                    item_std_op(interns.str(*link_name).and_then(|s| table.get(s)))
                } else {
                    None
                };
                if let Some(sop) = std_op {
                    if sop == StandardOperation::NativeVecFromRawParts {
                        hooks.set(ConversionHookFlags::NATIVE_VEC_FROM_RAW_PARTS);
                    } else if sop == StandardOperation::NativeStrIntoBytes {
                        hooks.set(ConversionHookFlags::NATIVE_STR_INTO_BYTES);
                    } else if sop == StandardOperation::NativeStrFromVec {
                        hooks.set(ConversionHookFlags::NATIVE_STR_FROM_VEC);
                    } else if sop == StandardOperation::NativeStrCapacity {
                        hooks.set(ConversionHookFlags::NATIVE_STR_CAPACITY);
                    }
                }
            } else if let OpKind::Const(tree) = &op.kind {
                visit_const_fn_names(tree, interns, &mut |s| {
                    if let Some((key, _)) = table.get_key_value(s) {
                        addr_taken.insert(key.clone());
                    }
                });
            }
        }
    }
    if collect_func_rc_retyped_types(func, &interns.types, interns, &mut hooks.rc_retyped_types) {
        hooks.set(ConversionHookFlags::RC_RETYPE);
    }
}
