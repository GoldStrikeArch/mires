//! Whole-program zero-offset slice specialization (`off === 0`) under `OptimizerMode::On`.
//!
//! Runs a greatest fixpoint proving which flattened slice parameters (and direct slice leaves
//! inside `RecursiveShape` parameters) are provably called exclusively with `off === 0`, narrowing
//! them from 3 JS parameters `(buf, off, len)` to 2 JS parameters `(buf, len)`.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{JsName, LinkItem, Linkage};
use crate::jir::decline::Decline;
use crate::jir::repr::{
    Carrier, CellId, Func, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use crate::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, CastKind, ConstTree, GlobalReference, ItemId,
    StandardOperation, TypeId,
};
use crate::jir::types::{PointerForm, TypeKind, TypeTable};

use super::plan::{refuses, type_table, PlannedAbi};
use super::shapes::{FlatParamKind, LaneComponent, ProductNode};

/// Read-only program context passed into [`specialize_zero_offset_slices`].
pub(super) struct ZeroOffsetContext<'a, F> {
    pub table: &'a BTreeMap<JsName, LinkItem>,
    pub funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub excluded: &'a BTreeSet<ItemId>,
    pub non_call_named: &'a BTreeSet<ItemId>,
    pub ineligible: &'a BTreeSet<ItemId>,
    pub pinned_by_tracked_caller: &'a BTreeSet<ItemId>,
    pub chunked: bool,
    pub native_vec_enabled: bool,
}

/// Identifies one slice position eligible for whole-program zero-offset (`off === 0`)
/// specialization (`[Buffer, Offset, Length]` -> `[Buffer, Length]`).
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum SliceSlot {
    /// A top-level `FlatParamKind::Slice` parameter.
    Top(usize),
    /// A direct slice leaf field `field_idx` inside a `FlatParamKind::Recursive` product.
    RecursiveField(usize, usize),
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum RetZeroMode {
    Disallowed,
    CheckBody,
    AlwaysZero,
}

/// Return-value zero-offset verification state for one function body, replacing the correlated
/// `(ret_candidate: bool, always_zero_ret: bool, returns: Vec<ValueId>)` triple.
enum RetZeroState {
    Disallowed,
    AlwaysZero,
    CheckReturns(Vec<ValueId>),
}

impl RetZeroState {
    #[inline]
    fn is_candidate(&self) -> bool {
        !matches!(self, Self::Disallowed)
    }
}

struct OffZeroBody<'a> {
    item: ItemId,
    trust_own_params: bool,
    native_vec_enabled: bool,
    func: &'a Func,
    types: &'a TypeTable,
    calls: Vec<(ItemId, Vec<ValueId>)>,
    pure_cell_stores: BTreeMap<CellId, Vec<ValueId>>,
    block_param_incomings: BTreeMap<ValueId, Vec<ValueId>>,
    value_defs: Vec<Option<(RBlockId, usize)>>,
    mutated_values: BTreeSet<ValueId>,
    tracked_slices: Vec<ValueId>,
    tracked_ptrs: Vec<ValueId>,
    ret_zero: RetZeroState,
}

impl OffZeroBody<'_> {
    #[inline]
    fn value_def(&self, v: ValueId) -> Option<(RBlockId, usize)> {
        self.value_defs.get(v.0 as usize).copied().flatten()
    }

    #[inline]
    fn param_index(&self, v: ValueId) -> Option<usize> {
        self.func.params().iter().position(|&p| p == v)
    }
}

struct CollectedBodies<'a> {
    bodies: Vec<OffZeroBody<'a>>,
    untrusted_callees: BTreeSet<ItemId>,
    entry_targeted_items: BTreeSet<ItemId>,
    callee_has_sites: BTreeSet<ItemId>,
}

fn plan_has_zero_offset_candidates(plan: &PlannedAbi) -> bool {
    if plan.has_slice_result() {
        return true;
    }
    plan.flat_map().values().any(|sig| {
        sig.params.iter().flatten().any(|param| match &param.kind {
            FlatParamKind::Slice {
                zero_offset: false, ..
            } => true,
            FlatParamKind::Recursive(rec) => {
                let ProductNode::Product { fields, .. } = &rec.root else {
                    return false;
                };
                fields.iter().any(|node| {
                    matches!(
                        node,
                        ProductNode::Leaf { components, .. }
                            if components.as_slice()
                                == [
                                    LaneComponent::Buffer,
                                    LaneComponent::Offset,
                                    LaneComponent::Length,
                                ]
                    )
                })
            }
            _ => false,
        })
    })
}

/// Whole-program greatest fixpoint proving which flattened slice parameters (and direct slice
/// leaves inside `RecursiveShape` parameters) are provably called exclusively with `off === 0`.
pub(super) fn specialize_zero_offset_slices<F: std::borrow::Borrow<Func>>(
    ctx: ZeroOffsetContext<'_, F>,
    plan: &mut PlannedAbi,
) {
    if plan.is_empty() || !plan_has_zero_offset_candidates(plan) {
        return;
    }

    let reachable = compute_reachable_items(&ctx, plan);
    let collected = collect_bodies(&ctx, plan, reachable.as_ref());
    let (mut param_zero, mut ret_zero) = seed_fixpoint_sets(&collected, plan);
    if param_zero.is_empty() && !(plan.has_slice_result() && !ret_zero.is_empty()) {
        return;
    }

    solve_zero_offset_fixpoint(&collected.bodies, &mut param_zero, &mut ret_zero);
    apply_zero_offset_results(&collected, &param_zero, &ret_zero, ctx.funcs, plan);
}

fn compute_reachable_items<F: std::borrow::Borrow<Func>>(
    ctx: &ZeroOffsetContext<'_, F>,
    plan: &PlannedAbi,
) -> Option<BTreeSet<ItemId>> {
    if ctx.chunked {
        return None;
    }
    let entries: Vec<(&JsName, &Func)> = ctx
        .funcs
        .iter()
        .filter_map(|(name, entry)| Some((name, entry.as_ref().ok()?.borrow())))
        .collect();
    let table = ctx.table;
    let non_call_named = ctx.non_call_named;
    let excluded = ctx.excluded;
    let scan_one = |&(name, func): &(&JsName, &Func)| {
        let link_item = table.get(name);
        let semantic = link_item
            .and_then(|it| it.jir.body())
            .and_then(|b| b.semantic());
        let is_special_runtime = matches!(
            semantic,
            Some(
                BodySemantic::DropGlue { .. }
                    | BodySemantic::PanicImpl
                    | BodySemantic::JsExport
                    | BodySemantic::JsExportOut
                    | BodySemantic::JsMarshalToJs
                    | BodySemantic::JsMarshalFromJs
                    | BodySemantic::JsCodecToJs
                    | BodySemantic::JsCodecFromJs
            )
        ) || matches!(
            semantic,
            Some(BodySemantic::Standard(op))
                if crate::lower::semantic_ops::fmt_kernel::is_format_machinery(op)
                    || crate::lower::semantic_ops::num::is_float_from_str(op)
                    || matches!(
                        op,
                        StandardOperation::SliceSort | StandardOperation::SliceSortCmp
                    )
                    || op.is_typed_heap()
        );
        let is_root = link_item.is_none_or(|it| it.linkage != Linkage::internal())
            || non_call_named.contains(&func.item)
            || excluded.contains(&func.item)
            || is_special_runtime;
        let caller_sites = plan.caller_site_retargets(name);
        let mut callees = Vec::new();
        for (block_id, block) in func.blocks.iter_enumerated() {
            for (oi, op) in block.all_ops().enumerate() {
                if let OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    semantic,
                    ..
                } = &op.kind
                {
                    if semantic.is_host() {
                        continue;
                    }
                    callees.push(*item);
                    if let Some(&retarget) =
                        caller_sites.and_then(|sites| sites.get(&(block_id, oi)))
                    {
                        callees.push(retarget);
                    }
                }
            }
        }
        callees.sort_unstable();
        callees.dedup();
        (func.item, is_root, callees)
    };
    let scanned = if entries.len() > 32 && crate::par::num_threads() > 1 {
        crate::par::map(&entries, scan_one)
    } else {
        entries.iter().map(scan_one).collect()
    };

    let mut roots: BTreeSet<ItemId> = BTreeSet::new();
    let mut edges: BTreeMap<ItemId, Vec<ItemId>> = BTreeMap::new();
    for (item, is_root, callees) in scanned {
        if is_root {
            roots.insert(item);
        }
        if !callees.is_empty() {
            edges.entry(item).or_default().extend(callees);
        }
    }
    for (clone_name, source_name) in plan.clones() {
        let Some(Ok(func)) = ctx.funcs.get(source_name) else {
            continue;
        };
        let func: &Func = func.borrow();
        let clone_item = plan
            .synthetic_items
            .get(clone_name)
            .copied()
            .unwrap_or(func.item);
        if clone_item != func.item {
            edges.entry(func.item).or_default().push(clone_item);
            let src_edges = edges.get(&func.item).cloned().unwrap_or_default();
            edges.entry(clone_item).or_default().extend(src_edges);
        }
    }
    if roots.is_empty() {
        return None;
    }
    let mut seen = roots.clone();
    let mut work: Vec<ItemId> = roots.into_iter().collect();
    while let Some(cur) = work.pop() {
        if let Some(nexts) = edges.get(&cur) {
            for &next in nexts {
                if seen.insert(next) {
                    work.push(next);
                }
            }
        }
    }
    Some(seen)
}

enum BodyWorkItem<'a, 'b> {
    Canonical {
        name: &'a JsName,
        func: &'a Func,
    },
    Clone {
        clone_name: &'b JsName,
        source_name: &'b JsName,
        func: &'a Func,
        types: &'a TypeTable,
        clone_item: ItemId,
    },
}

enum BodyWorkResult<'a> {
    Untrusted(Vec<ItemId>),
    Body {
        entry_targeted: Option<ItemId>,
        body: Box<OffZeroBody<'a>>,
    },
}

#[expect(
    clippy::too_many_arguments,
    reason = "read-only context slices extracted for Sync parallel body collection"
)]
fn collect_one_body<'a>(
    work: &BodyWorkItem<'a, '_>,
    table: &'a BTreeMap<JsName, LinkItem>,
    excluded: &BTreeSet<ItemId>,
    ineligible: &BTreeSet<ItemId>,
    pinned_by_tracked_caller: &BTreeSet<ItemId>,
    chunked: bool,
    native_vec_enabled: bool,
    clone_sources: &BTreeSet<&JsName>,
    plan: &PlannedAbi,
) -> BodyWorkResult<'a> {
    match *work {
        BodyWorkItem::Canonical { name, func } => {
            let Some(types) = type_table(table, name) else {
                let caller_sites = plan.caller_site_retargets(name);
                let mut untrusted = Vec::new();
                for (block_id, block) in func.blocks.iter_enumerated() {
                    for (oi, op) in block.all_ops().enumerate() {
                        if let OpKind::Call {
                            callee: RCallee::Direct { item, .. },
                            semantic,
                            ..
                        } = &op.kind
                        {
                            if semantic.is_host() {
                                continue;
                            }
                            let target = caller_sites
                                .and_then(|sites| sites.get(&(block_id, oi)))
                                .copied()
                                .unwrap_or(*item);
                            untrusted.push(target);
                        }
                    }
                }
                return BodyWorkResult::Untrusted(untrusted);
            };
            let entry_targeted = func
                .blocks
                .iter()
                .any(|b| b.term.successors().contains(&RBlockId(0)));
            let entry_targeted_item =
                (entry_targeted && plan.target_name(func.item) == Some(name)).then_some(func.item);
            let link_item = table.get(name);
            let semantic = link_item
                .and_then(|it| it.jir.body())
                .and_then(|b| b.semantic());
            let in_place_flat = plan.flat_map().contains_key(&func.item)
                && plan.target_name(func.item) == Some(name);
            let internal_non_flat = !plan.flat_map().contains_key(&func.item)
                && !pinned_by_tracked_caller.contains(&func.item)
                && refuses(
                    link_item.map(|it| &it.linkage),
                    semantic,
                    func,
                    chunked,
                    ineligible,
                )
                .is_none();
            let trust_own_params = !entry_targeted && (in_place_flat || internal_non_flat);
            let ret_mode = if excluded.contains(&func.item) || clone_sources.contains(name) {
                RetZeroMode::Disallowed
            } else if matches!(
                semantic,
                Some(BodySemantic::Standard(
                    StandardOperation::NativeVecAsSlice | StandardOperation::NativeVecAsMutSlice
                ))
            ) {
                if first_param_is_native_global_vec(native_vec_enabled, func, types) {
                    RetZeroMode::AlwaysZero
                } else {
                    RetZeroMode::CheckBody
                }
            } else if matches!(
                semantic,
                Some(
                    BodySemantic::Ordinary
                        | BodySemantic::Standard(
                            StandardOperation::VecAsSlice | StandardOperation::VecAsMutSlice,
                        )
                )
            ) {
                RetZeroMode::CheckBody
            } else {
                RetZeroMode::Disallowed
            };
            let body = build_off_zero_body(
                name,
                func.item,
                trust_own_params,
                native_vec_enabled,
                ret_mode,
                func,
                types,
                plan,
            );
            BodyWorkResult::Body {
                entry_targeted: entry_targeted_item,
                body: Box::new(body),
            }
        }
        BodyWorkItem::Clone {
            clone_name,
            source_name,
            func,
            types,
            clone_item,
        } => {
            let entry_targeted = func
                .blocks
                .iter()
                .any(|b| b.term.successors().contains(&RBlockId(0)));
            let entry_targeted_item = entry_targeted.then_some(clone_item);
            let trust_own_params =
                !entry_targeted && plan.target_name(clone_item) == Some(clone_name);
            let source_semantic = table
                .get(source_name)
                .and_then(|it| it.jir.body())
                .and_then(|b| b.semantic());
            let clone_ret_mode = if excluded.contains(&clone_item)
                || excluded.contains(&func.item)
                || plan.target_name(clone_item) != Some(clone_name)
                || !plan
                    .flat_map()
                    .get(&clone_item)
                    .is_some_and(|sig| sig.result.as_ref().is_some_and(|r| r.is_slice()))
            {
                RetZeroMode::Disallowed
            } else if matches!(
                source_semantic,
                Some(BodySemantic::Standard(
                    StandardOperation::NativeVecAsSlice | StandardOperation::NativeVecAsMutSlice
                ))
            ) {
                if first_param_is_native_global_vec(native_vec_enabled, func, types) {
                    RetZeroMode::AlwaysZero
                } else {
                    RetZeroMode::CheckBody
                }
            } else if matches!(
                source_semantic,
                Some(
                    BodySemantic::Ordinary
                        | BodySemantic::Standard(
                            StandardOperation::VecAsSlice | StandardOperation::VecAsMutSlice,
                        )
                )
            ) {
                RetZeroMode::CheckBody
            } else {
                RetZeroMode::Disallowed
            };
            let body = build_off_zero_body(
                clone_name,
                clone_item,
                trust_own_params,
                native_vec_enabled,
                clone_ret_mode,
                func,
                types,
                plan,
            );
            BodyWorkResult::Body {
                entry_targeted: entry_targeted_item,
                body: Box::new(body),
            }
        }
    }
}

fn collect_bodies<'a, F: std::borrow::Borrow<Func>>(
    ctx: &ZeroOffsetContext<'a, F>,
    plan: &PlannedAbi,
    reachable: Option<&BTreeSet<ItemId>>,
) -> CollectedBodies<'a> {
    let clone_sources: BTreeSet<&JsName> = plan.clones().values().collect();
    let mut work: Vec<BodyWorkItem<'a, '_>> =
        Vec::with_capacity(ctx.funcs.len() + plan.clones().len());

    // Canonical / in-place bodies in deterministic `BTreeMap` order.
    for (name, entry) in ctx.funcs {
        let Ok(func) = entry else { continue };
        let func: &'a Func = func.borrow();
        if reachable.is_some_and(|reach| !reach.contains(&func.item)) {
            continue;
        }
        work.push(BodyWorkItem::Canonical { name, func });
    }

    // Private clone bodies in deterministic `BTreeMap` order.
    for (clone_name, source_name) in plan.clones() {
        let Some(Ok(func)) = ctx.funcs.get(source_name) else {
            continue;
        };
        let func: &'a Func = func.borrow();
        let Some(types) = type_table(ctx.table, source_name) else {
            continue;
        };
        let clone_item = plan
            .synthetic_items
            .get(clone_name)
            .copied()
            .unwrap_or(func.item);
        if reachable
            .is_some_and(|reach| !reach.contains(&clone_item) && !reach.contains(&func.item))
        {
            continue;
        }
        work.push(BodyWorkItem::Clone {
            clone_name,
            source_name,
            func,
            types,
            clone_item,
        });
    }

    let table = ctx.table;
    let excluded = ctx.excluded;
    let ineligible = ctx.ineligible;
    let pinned_by_tracked_caller = ctx.pinned_by_tracked_caller;
    let chunked = ctx.chunked;
    let native_vec_enabled = ctx.native_vec_enabled;
    let run_one = |item: &BodyWorkItem<'a, '_>| {
        collect_one_body(
            item,
            table,
            excluded,
            ineligible,
            pinned_by_tracked_caller,
            chunked,
            native_vec_enabled,
            &clone_sources,
            plan,
        )
    };
    let results = if work.len() > 32 && crate::par::num_threads() > 1 {
        crate::par::map(&work, run_one)
    } else {
        work.iter().map(run_one).collect()
    };

    let mut collected = CollectedBodies {
        bodies: Vec::with_capacity(results.len()),
        untrusted_callees: BTreeSet::new(),
        entry_targeted_items: BTreeSet::new(),
        callee_has_sites: BTreeSet::new(),
    };
    for result in results {
        match result {
            BodyWorkResult::Untrusted(callees) => {
                collected.untrusted_callees.extend(callees);
            }
            BodyWorkResult::Body {
                entry_targeted,
                body,
            } => {
                if let Some(item) = entry_targeted {
                    collected.entry_targeted_items.insert(item);
                }
                for &(callee, _) in &body.calls {
                    collected.callee_has_sites.insert(callee);
                }
                collected.bodies.push(*body);
            }
        }
    }
    collected
}

fn seed_fixpoint_sets(
    collected: &CollectedBodies<'_>,
    plan: &PlannedAbi,
) -> (BTreeSet<(ItemId, SliceSlot)>, BTreeSet<ItemId>) {
    let mut param_zero: BTreeSet<(ItemId, SliceSlot)> = BTreeSet::new();
    for (&item, sig) in plan.flat_map() {
        if !collected.callee_has_sites.contains(&item)
            || collected.untrusted_callees.contains(&item)
            || collected.entry_targeted_items.contains(&item)
        {
            continue;
        }
        for (pos, param_opt) in sig.params.iter().enumerate() {
            let Some(param) = param_opt else { continue };
            match &param.kind {
                FlatParamKind::Slice {
                    zero_offset: false, ..
                } => {
                    param_zero.insert((item, SliceSlot::Top(pos)));
                }
                FlatParamKind::Recursive(rec) => {
                    if let ProductNode::Product { fields, .. } = &rec.root {
                        for (fi, node) in fields.iter().enumerate() {
                            if matches!(
                                node,
                                ProductNode::Leaf { components, .. }
                                    if components.as_slice()
                                        == [
                                            LaneComponent::Buffer,
                                            LaneComponent::Offset,
                                            LaneComponent::Length,
                                        ]
                            ) {
                                param_zero.insert((item, SliceSlot::RecursiveField(pos, fi)));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if param_zero.is_empty() && !plan.has_slice_result() {
        return (param_zero, BTreeSet::new());
    }

    // Also seed trusted internal non-flat forwarders so `entry -> forwarder -> flat_callee`
    // propagates `off === 0` across unflattened internal helpers.
    for body in &collected.bodies {
        if plan.flat_map().contains_key(&body.item)
            || !body.trust_own_params
            || !collected.callee_has_sites.contains(&body.item)
            || collected.untrusted_callees.contains(&body.item)
        {
            continue;
        }
        for (pos, &p) in body.func.params().iter().enumerate() {
            let def = body.func.values[p];
            if def.carrier == Carrier::Baseline && slice_element_ty(body.types, def.ty).is_some() {
                param_zero.insert((body.item, SliceSlot::Top(pos)));
            }
        }
    }

    let ret_zero: BTreeSet<ItemId> = collected
        .bodies
        .iter()
        .filter(|b| b.ret_zero.is_candidate())
        .map(|b| b.item)
        .collect();
    (param_zero, ret_zero)
}

struct DirtyBodyRemovals {
    remove_ret: Option<ItemId>,
    remove_params: Vec<(ItemId, SliceSlot)>,
}

fn evaluate_dirty_body(
    body: &OffZeroBody<'_>,
    param_zero: &BTreeSet<(ItemId, SliceSlot)>,
    ret_zero: &BTreeSet<ItemId>,
) -> DirtyBodyRemovals {
    let mut slice_zero: BTreeSet<ValueId> = body.tracked_slices.iter().copied().collect();
    let mut ptr_zero: BTreeSet<ValueId> = body.tracked_ptrs.iter().copied().collect();
    if !slice_zero.is_empty() || !ptr_zero.is_empty() {
        loop {
            let before_s = slice_zero.len();
            let before_p = ptr_zero.len();
            let cur_s = slice_zero.clone();
            let cur_p = ptr_zero.clone();
            slice_zero.retain(|&v| {
                value_is_zero_offset_slice(body, v, &cur_s, &cur_p, param_zero, ret_zero)
            });
            ptr_zero.retain(|&v| value_is_zero_offset_ptr(body, v, &slice_zero, &cur_p));
            if slice_zero.len() == before_s && ptr_zero.len() == before_p {
                break;
            }
        }
    }

    let remove_ret = match &body.ret_zero {
        RetZeroState::CheckReturns(returns)
            if ret_zero.contains(&body.item) && !returns.iter().all(|v| slice_zero.contains(v)) =>
        {
            Some(body.item)
        }
        _ => None,
    };

    let mut remove_params = Vec::new();
    for (callee, args) in &body.calls {
        for &(_, slot) in param_zero
            .range((*callee, SliceSlot::Top(0))..)
            .take_while(|(id, _)| id == callee)
        {
            let ok = match slot {
                SliceSlot::Top(pos) => args.get(pos).is_some_and(|arg| slice_zero.contains(arg)),
                SliceSlot::RecursiveField(pos, field_idx) => args.get(pos).is_some_and(|arg| {
                    arg_recursive_field_is_zero(body, *arg, field_idx, &slice_zero, param_zero)
                }),
            };
            if !ok {
                remove_params.push((*callee, slot));
            }
        }
    }

    DirtyBodyRemovals {
        remove_ret,
        remove_params,
    }
}

fn solve_zero_offset_fixpoint(
    bodies: &[OffZeroBody<'_>],
    param_zero: &mut BTreeSet<(ItemId, SliceSlot)>,
    ret_zero: &mut BTreeSet<ItemId>,
) {
    let mut item_dependents: BTreeMap<ItemId, Vec<usize>> = BTreeMap::new();
    let mut dirty: Vec<bool> = vec![false; bodies.len()];
    for (bi, body) in bodies.iter().enumerate() {
        if body.trust_own_params || body.ret_zero.is_candidate() {
            item_dependents.entry(body.item).or_default().push(bi);
            dirty[bi] = true;
        }
        for &(callee, _) in &body.calls {
            if param_zero
                .range((callee, SliceSlot::Top(0))..)
                .next()
                .is_some_and(|(id, _)| *id == callee)
                || ret_zero.contains(&callee)
            {
                item_dependents.entry(callee).or_default().push(bi);
                dirty[bi] = true;
            }
        }
    }
    for deps in item_dependents.values_mut() {
        deps.sort_unstable();
        deps.dedup();
    }

    loop {
        let dirty_indices: Vec<usize> = dirty
            .iter()
            .enumerate()
            .filter_map(|(bi, &is_dirty)| is_dirty.then_some(bi))
            .collect();
        if dirty_indices.is_empty() {
            break;
        }

        let wave_results = if dirty_indices.len() > 32 && crate::par::num_threads() > 1 {
            crate::par::map(&dirty_indices, |&bi| {
                evaluate_dirty_body(&bodies[bi], param_zero, ret_zero)
            })
        } else {
            dirty_indices
                .iter()
                .map(|&bi| evaluate_dirty_body(&bodies[bi], param_zero, ret_zero))
                .collect()
        };

        let mut next_dirty = vec![false; bodies.len()];
        let mut any_changed = false;
        for removals in wave_results {
            if let Some(item) = removals.remove_ret {
                if ret_zero.remove(&item) {
                    any_changed = true;
                    if let Some(deps) = item_dependents.get(&item) {
                        for &dep_bi in deps {
                            next_dirty[dep_bi] = true;
                        }
                    }
                }
            }
            for (callee, slot) in removals.remove_params {
                if param_zero.remove(&(callee, slot)) {
                    any_changed = true;
                    if let Some(deps) = item_dependents.get(&callee) {
                        for &dep_bi in deps {
                            next_dirty[dep_bi] = true;
                        }
                    }
                }
            }
        }

        if !any_changed {
            break;
        }
        dirty = next_dirty;
    }
}

fn apply_zero_offset_results<F: std::borrow::Borrow<Func>>(
    collected: &CollectedBodies<'_>,
    param_zero: &BTreeSet<(ItemId, SliceSlot)>,
    ret_zero: &BTreeSet<ItemId>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    plan: &mut PlannedAbi,
) {
    let mut updated_items: BTreeSet<ItemId> = BTreeSet::new();
    for &(item, slot) in param_zero {
        let changed = match slot {
            SliceSlot::Top(pos) => plan.mark_zero_offset_slice(item, pos),
            SliceSlot::RecursiveField(pos, field_idx) => {
                plan.mark_zero_offset_recursive_field(item, pos, field_idx)
            }
        };
        if changed {
            updated_items.insert(item);
        }
    }
    for &item in ret_zero {
        if collected.untrusted_callees.contains(&item)
            || collected.entry_targeted_items.contains(&item)
        {
            continue;
        }
        if plan.mark_zero_offset_slice_result(item) {
            updated_items.insert(item);
        }
    }
    for item in updated_items {
        plan.refresh_decision_for_item(item, funcs);
    }
}

fn slice_element_ty(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let pointee = match types.get(types.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => return None,
    };
    match types.get(types.peeled(pointee)).map(|d| &d.kind) {
        Some(TypeKind::Slice(element)) => Some(*element),
        _ => None,
    }
}

fn array_ref_element_ty(types: &TypeTable, ty: TypeId) -> Option<(TypeId, bool)> {
    let (pointee, is_raw) = match types.get(types.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. }) => (*pointee, false),
        Some(TypeKind::RawPointer { pointee, .. }) => (*pointee, true),
        _ => return None,
    };
    match types.get(types.peeled(pointee)).map(|d| &d.kind) {
        Some(TypeKind::Array { element, .. }) => Some((*element, is_raw)),
        _ => None,
    }
}

fn ptr_pointee_ty(types: &TypeTable, ty: TypeId) -> Option<(TypeId, bool)> {
    match types.get(types.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. }) => Some((*pointee, false)),
        Some(TypeKind::RawPointer { pointee, .. }) => Some((*pointee, true)),
        _ => None,
    }
}

fn first_param_is_native_global_vec(
    native_vec_enabled: bool,
    func: &Func,
    types: &TypeTable,
) -> bool {
    native_vec_enabled
        && func.params().first().is_some_and(|&p| {
            func.ty(p)
                .and_then(|t| ptr_pointee_ty(types, t))
                .is_some_and(|(vt, _)| {
                    crate::analysis::heap::global_vec_elem_ty(types, vt).is_some()
                })
        })
}

fn receiver_is_native_global_vec(body: &OffZeroBody<'_>, args: &[ValueId]) -> bool {
    body.native_vec_enabled
        && args.first().is_some_and(|&a| {
            body.func
                .ty(a)
                .and_then(|t| ptr_pointee_ty(body.types, t))
                .is_some_and(|(vt, _)| {
                    crate::analysis::heap::global_vec_elem_ty(body.types, vt).is_some()
                })
        })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal zero-offset body builder"
)]
fn build_off_zero_body<'a>(
    name: &JsName,
    item: ItemId,
    trust_own_params: bool,
    native_vec_enabled: bool,
    ret_mode: RetZeroMode,
    func: &'a Func,
    types: &'a TypeTable,
    plan: &PlannedAbi,
) -> OffZeroBody<'a> {
    let mut tracked_slices = Vec::new();
    let mut tracked_ptrs = Vec::new();
    for (v, def) in func.values.iter_enumerated() {
        if def.carrier != Carrier::Baseline {
            continue;
        }
        if slice_element_ty(types, def.ty).is_some() {
            tracked_slices.push(v);
        } else if ptr_pointee_ty(types, def.ty).is_some() {
            tracked_ptrs.push(v);
        }
    }
    let has_tracked_slices = !tracked_slices.is_empty();
    let has_tracked = has_tracked_slices || !tracked_ptrs.is_empty();

    let caller_sites = plan.caller_site_retargets(name);
    let mut calls = Vec::new();
    let mut value_defs = vec![None; func.values.len()];
    let mut mutated_values = BTreeSet::new();
    let mut cell_stores: BTreeMap<CellId, Vec<ValueId>> = BTreeMap::new();
    let mut bad_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut returns = Vec::new();
    let mut has_void_return = false;

    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                if let Some(slot) = value_defs.get_mut(res.0 as usize) {
                    *slot = Some((bi, oi));
                }
            }
            match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { item: callee, .. },
                    args,
                    semantic,
                    ..
                } if !semantic.is_host() => {
                    let target = caller_sites
                        .and_then(|sites| sites.get(&(bi, oi)))
                        .copied()
                        .unwrap_or(*callee);
                    calls.push((target, args.clone()));
                }
                OpKind::CellStore { cell, v } if has_tracked_slices => {
                    cell_stores.entry(*cell).or_default().push(*v);
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    mutable: true,
                } if has_tracked_slices && path.is_empty() => {
                    bad_cells.insert(*cell);
                }
                OpKind::RawView {
                    root: Root::Cell(cell),
                    path,
                    ..
                } if has_tracked_slices && path.is_empty() => {
                    bad_cells.insert(*cell);
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    mutated_values.insert(*base);
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    ..
                } => {
                    mutated_values.insert(*v);
                }
                _ => {}
            }
        }
        match block.term {
            RTerm::Return(Some(v)) => returns.push(v),
            RTerm::Return(None) => has_void_return = true,
            _ => {}
        }
    }

    let pure_cell_stores: BTreeMap<CellId, Vec<ValueId>> = if has_tracked_slices {
        cell_stores
            .into_iter()
            .filter(|(cell, stores)| !bad_cells.contains(cell) && !stores.is_empty())
            .collect()
    } else {
        BTreeMap::new()
    };

    let mut block_param_incomings: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    if has_tracked {
        let mut is_tracked = vec![false; func.values.len()];
        for &v in &tracked_slices {
            if let Some(slot) = is_tracked.get_mut(v.0 as usize) {
                *slot = true;
            }
        }
        for &v in &tracked_ptrs {
            if let Some(slot) = is_tracked.get_mut(v.0 as usize) {
                *slot = true;
            }
        }
        for (block_id, block) in func.blocks.iter_enumerated() {
            if block_id != RBlockId(0) {
                for &param in &block.params {
                    if is_tracked.get(param.0 as usize).copied().unwrap_or(false) {
                        block_param_incomings.entry(param).or_default();
                    }
                }
            }
        }
        if !block_param_incomings.is_empty() {
            for block in &func.blocks {
                for (target, args) in block.term.edges() {
                    if target == RBlockId(0) {
                        continue;
                    }
                    let Some(target_block) = func.blocks.get(target) else {
                        continue;
                    };
                    for (pos, &param) in target_block.params.iter().enumerate() {
                        if let Some(incomings) = block_param_incomings.get_mut(&param) {
                            if let Some(&arg) = args.get(pos) {
                                incomings.push(arg);
                            }
                        }
                    }
                }
            }
        }
    }

    let ret_zero = if ret_mode == RetZeroMode::Disallowed
        || has_void_return
        || returns.is_empty()
        || slice_element_ty(types, func.sig.result).is_none()
    {
        RetZeroState::Disallowed
    } else if ret_mode == RetZeroMode::AlwaysZero {
        RetZeroState::AlwaysZero
    } else {
        RetZeroState::CheckReturns(returns)
    };

    OffZeroBody {
        item,
        trust_own_params,
        native_vec_enabled,
        func,
        types,
        calls,
        pure_cell_stores,
        block_param_incomings,
        value_defs,
        mutated_values,
        tracked_slices,
        tracked_ptrs,
        ret_zero,
    }
}

fn is_const_zero_scalar(body: &OffZeroBody<'_>, mut v: ValueId) -> bool {
    for _ in 0..8 {
        let Some((bi, oi)) = body.value_def(v) else {
            return false;
        };
        let Some(op) = body.func.blocks[bi].op(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits: 0, .. }) => return true,
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return false,
        }
    }
    false
}

fn arg_recursive_field_is_zero(
    body: &OffZeroBody<'_>,
    mut v: ValueId,
    field_idx: usize,
    slice_zero: &BTreeSet<ValueId>,
    param_zero: &BTreeSet<(ItemId, SliceSlot)>,
) -> bool {
    for _ in 0..16 {
        if body.mutated_values.contains(&v) {
            return false;
        }
        if let Some(p) = body.param_index(v) {
            return body.trust_own_params
                && param_zero.contains(&(body.item, SliceSlot::RecursiveField(p, field_idx)));
        }
        let Some((bi, oi)) = body.value_def(v) else {
            return false;
        };
        let Some(op) = body.func.blocks[bi].op(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::Aggregate {
                variant: 0, fields, ..
            } => {
                return fields
                    .get(field_idx)
                    .is_some_and(|f| slice_zero.contains(f));
            }
            _ => return false,
        }
    }
    false
}

fn value_is_zero_offset_slice(
    body: &OffZeroBody<'_>,
    v: ValueId,
    slice_zero: &BTreeSet<ValueId>,
    ptr_zero: &BTreeSet<ValueId>,
    param_zero: &BTreeSet<(ItemId, SliceSlot)>,
    ret_zero: &BTreeSet<ItemId>,
) -> bool {
    if let Some(p) = body.param_index(v) {
        return body.trust_own_params && param_zero.contains(&(body.item, SliceSlot::Top(p)));
    }
    if let Some(incomings) = body.block_param_incomings.get(&v) {
        return !incomings.is_empty() && incomings.iter().all(|inc| slice_zero.contains(inc));
    }
    let Some((bi, oi)) = body.value_def(v) else {
        return false;
    };
    let Some(op) = body.func.blocks[bi].op(oi) else {
        return false;
    };
    let types = body.types;
    let v_ty = body.func.values[v].ty;

    match &op.kind {
        OpKind::Copy(src) | OpKind::Move(src) => slice_zero.contains(src),
        OpKind::Const(tree) => match tree {
            ConstTree::Slice(_) | ConstTree::SliceAddress { .. } => true,
            ConstTree::Reference(inner) => matches!(inner.as_ref(), ConstTree::Slice(_)),
            ConstTree::StaticSlice { start: 0, .. } => true,
            _ => false,
        },
        OpKind::CellLoad(cell) => body
            .pure_cell_stores
            .get(cell)
            .is_some_and(|stores| stores.iter().all(|s| slice_zero.contains(s))),
        OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
            let whole_or_prefix0 = matches!(
                path.as_slice(),
                [Proj::Deref] | [Proj::Deref, Proj::Subslice { from: 0, .. }]
            );
            if !whole_or_prefix0 {
                return false;
            }
            match root {
                Root::Value(src) => {
                    body.func
                        .ty(*src)
                        .is_some_and(|t| slice_element_ty(types, t).is_some())
                        && slice_zero.contains(src)
                }
                Root::Cell(cell) => {
                    body.func
                        .cells
                        .get(*cell)
                        .is_some_and(|c| slice_element_ty(types, c.ty).is_some())
                        && body
                            .pure_cell_stores
                            .get(cell)
                            .is_some_and(|stores| stores.iter().all(|s| slice_zero.contains(s)))
                }
            }
        }
        OpKind::Cast {
            kind,
            v: src,
            from,
            to,
        } => match kind {
            CastKind::Subtype => {
                slice_element_ty(types, *from).is_some() && slice_zero.contains(src)
            }
            CastKind::PointerCoercion => {
                if let (Some((arr_elem, is_raw)), Some(slice_elem)) = (
                    array_ref_element_ty(types, *from),
                    slice_element_ty(types, *to),
                ) {
                    if types.peeled(arr_elem) == types.peeled(slice_elem) {
                        return !is_raw || types.is_zst(arr_elem) || ptr_zero.contains(src);
                    }
                }
                if let (Some(fe), Some(te)) =
                    (slice_element_ty(types, *from), slice_element_ty(types, *to))
                {
                    return types.peeled(fe) == types.peeled(te) && slice_zero.contains(src);
                }
                false
            }
            CastKind::PtrToPtr => {
                if let (Some(fe), Some(te)) =
                    (slice_element_ty(types, *from), slice_element_ty(types, *to))
                {
                    return types.peeled(fe) == types.peeled(te) && slice_zero.contains(src);
                }
                false
            }
            _ => false,
        },
        OpKind::SliceView { ptr, .. } => {
            let Some(slice_elem) = slice_element_ty(types, v_ty) else {
                return false;
            };
            if types.is_zst(slice_elem) {
                return true;
            }
            let Some(ptr_ty) = body.func.ty(*ptr) else {
                return false;
            };
            if types.pointer_form(ptr_ty) == Some(PointerForm::Thin)
                && array_ref_element_ty(types, ptr_ty)
                    .is_some_and(|(ae, _)| types.peeled(ae) == types.peeled(slice_elem))
            {
                return true;
            }
            if matches!(
                types.get(types.peeled(slice_elem)).map(|d| &d.kind),
                Some(TypeKind::Array { .. })
            ) {
                return false;
            }
            let same_elem_ptr = ptr_pointee_ty(types, ptr_ty)
                .is_some_and(|(tp, _)| types.peeled(tp) == types.peeled(slice_elem))
                && ptr_zero.contains(ptr);
            let same_elem_slice = slice_element_ty(types, ptr_ty)
                .is_some_and(|se| types.peeled(se) == types.peeled(slice_elem))
                && slice_zero.contains(ptr);
            same_elem_ptr || same_elem_slice
        }
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } if !semantic.is_host() && callee.indirect_function().is_none() => match semantic {
            CallSemantic::Standard(
                StandardOperation::NativeVecAsSlice
                | StandardOperation::NativeVecAsMutSlice
                | StandardOperation::VecAsSlice
                | StandardOperation::VecAsMutSlice,
            ) => receiver_is_native_global_vec(body, args),
            CallSemantic::Ordinary => match callee {
                RCallee::Direct { item, .. } => ret_zero.contains(item),
                _ => false,
            },
            _ => false,
        },
        OpKind::Field {
            base,
            variant: None,
            field,
        } => arg_recursive_field_is_zero(body, *base, *field as usize, slice_zero, param_zero),
        _ => false,
    }
}

fn value_is_zero_offset_ptr(
    body: &OffZeroBody<'_>,
    v: ValueId,
    slice_zero: &BTreeSet<ValueId>,
    ptr_zero: &BTreeSet<ValueId>,
) -> bool {
    if let Some(incomings) = body.block_param_incomings.get(&v) {
        return !incomings.is_empty() && incomings.iter().all(|inc| ptr_zero.contains(inc));
    }
    let Some((bi, oi)) = body.value_def(v) else {
        return false;
    };
    let Some(op) = body.func.blocks[bi].op(oi) else {
        return false;
    };
    let types = body.types;

    match &op.kind {
        OpKind::Copy(src) | OpKind::Move(src) => ptr_zero.contains(src),
        OpKind::Const(ConstTree::Address(_)) => true,
        OpKind::Const(ConstTree::Global {
            target: GlobalReference::Static(_),
            offset: 0,
        }) => true,
        OpKind::Call {
            args,
            semantic:
                CallSemantic::Standard(
                    StandardOperation::NativeVecAsPtr | StandardOperation::NativeVecAsMutPtr,
                ),
            ..
        } => receiver_is_native_global_vec(body, args),
        OpKind::Cast {
            kind,
            v: src,
            from,
            to,
        } => match kind {
            CastKind::Subtype => ptr_zero.contains(src),
            CastKind::PtrToPtr | CastKind::PointerCoercion => {
                if let (Some(se), Some((tp, _))) =
                    (slice_element_ty(types, *from), ptr_pointee_ty(types, *to))
                {
                    if types.peeled(se) == types.peeled(tp) {
                        return slice_zero.contains(src);
                    }
                }
                if matches!(kind, CastKind::PointerCoercion) {
                    if let (Some((ae, true)), Some((tp, true))) = (
                        array_ref_element_ty(types, *from),
                        ptr_pointee_ty(types, *to),
                    ) {
                        if types.peeled(ae) == types.peeled(tp) {
                            return true;
                        }
                    }
                }
                if let (Some((fp, _)), Some((tp, _))) =
                    (ptr_pointee_ty(types, *from), ptr_pointee_ty(types, *to))
                {
                    let fp_p = types.peeled(fp);
                    let tp_p = types.peeled(tp);
                    if fp_p == tp_p
                        && !matches!(
                            types.get(fp_p).map(|d| &d.kind),
                            Some(TypeKind::Str | TypeKind::Slice(_))
                        )
                    {
                        return ptr_zero.contains(src);
                    }
                }
                false
            }
            _ => false,
        },
        OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
            match (root, path.as_slice()) {
                (Root::Cell(_), []) => true,
                (Root::Value(val), []) => body.func.ty(*val).is_some_and(|t| {
                    matches!(
                        types.get(types.peeled(t)).map(|d| &d.kind),
                        Some(TypeKind::Array { .. })
                    )
                }),
                (
                    Root::Cell(c),
                    [Proj::ConstantIndex {
                        offset: 0,
                        from_end: false,
                        ..
                    }],
                ) => body.func.cells.get(*c).is_some_and(|cell| {
                    matches!(
                        types.get(types.peeled(cell.ty)).map(|d| &d.kind),
                        Some(TypeKind::Array { .. })
                    )
                }),
                (
                    Root::Value(src),
                    [Proj::Deref, Proj::ConstantIndex {
                        offset: 0,
                        from_end: false,
                        ..
                    }],
                ) => body.func.ty(*src).is_some_and(|t| {
                    (types.pointer_form(t) == Some(PointerForm::Thin)
                        && array_ref_element_ty(types, t).is_some())
                        || (slice_element_ty(types, t).is_some() && slice_zero.contains(src))
                }),
                (Root::Value(src), [Proj::Deref]) => {
                    body.func.ty(*src).is_some_and(|t| {
                        ptr_pointee_ty(types, t).is_some() && slice_element_ty(types, t).is_none()
                    }) && ptr_zero.contains(src)
                }
                _ => false,
            }
        }
        OpKind::Binary {
            op: BinaryOp::Offset,
            l,
            r,
            ..
        } => is_const_zero_scalar(body, *r) && ptr_zero.contains(l),
        _ => false,
    }
}
