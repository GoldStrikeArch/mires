//! Whole-program zero-offset slice specialization (`off === 0`) under `OptimizerMode::On`.
//!
//! Runs a greatest fixpoint proving which flattened slice parameters (and direct slice leaves
//! inside `RecursiveShape` parameters) are provably called exclusively with `off === 0`, narrowing
//! them from 3 JS parameters `(buf, off, len)` to 2 JS parameters `(buf, len)`.

use std::collections::{BTreeMap, BTreeSet};

use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::{JsName, Linkage};
use crate::jir::decline::Decline;
use crate::jir::repr::{
    Carrier, CellId, Func, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use crate::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, GlobalReference,
    ItemId, StandardOperation, TypeId,
};
use crate::jir::types::{PointerForm, TypeKind, TypeTable};
use crate::plan::names::NamePool;

use super::plan::{func_targets_entry, refuses, FuncEntry, PartitionIndex, PlannedAbi};
use super::shapes::{FlatParam, FlatParamKind, FlatSig, LaneComponent, ProductNode};

/// Chunking and single-chunk specialization options for [`ZeroOffsetContext`].
///
/// Makes `chunked` mutually exclusive with single-chunk constant pooling and mixed-caller cloning.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ZeroOffsetLayoutMode {
    /// Multi-chunk bundle: constant slice pooling and mixed-caller cloning are both disabled.
    Chunked,
    /// Single-chunk bundle with independent pooling and mixed-clone switches.
    SingleChunk {
        /// True when Stage 6 `hoist_consts::pool_small_slice_consts` may pack `1..=SLICE_POOL_MAX_ELEMS`
        /// constant arrays into a shared pool buffer at non-zero `$o`, invalidating `off === 0` on
        /// small constant slices.
        slice_pooling_possible: bool,
        /// True under `ReleaseSpeed` to clone hot mixed-caller slice callees for sites
        /// that provably pass `off === 0`.
        allow_mixed_clones: bool,
    },
}

impl ZeroOffsetLayoutMode {
    #[inline]
    const fn is_chunked(self) -> bool {
        matches!(self, Self::Chunked)
    }

    #[inline]
    const fn slice_pooling_possible(self) -> bool {
        matches!(
            self,
            Self::SingleChunk {
                slice_pooling_possible: true,
                ..
            }
        )
    }

    #[inline]
    const fn allow_mixed_clones(self) -> bool {
        matches!(
            self,
            Self::SingleChunk {
                allow_mixed_clones: true,
                ..
            }
        )
    }
}

/// Read-only program context passed into [`specialize_zero_offset_slices`].
pub(super) struct ZeroOffsetContext<'a, F> {
    pub index: &'a PartitionIndex<'a>,
    pub funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub excluded: &'a BTreeSet<ItemId>,
    pub non_call_named: &'a BTreeSet<ItemId>,
    pub ineligible: &'a BTreeSet<ItemId>,
    pub pinned_by_tracked_caller: &'a BTreeSet<ItemId>,
    pub native_vec_enabled: bool,
    pub layout: ZeroOffsetLayoutMode,
}

/// Identifies one slice position eligible for whole-program zero-offset (`off === 0`)
/// specialization (`[Buffer, Offset, Length]` -> `[Buffer, Length]`).
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum SliceSlot {
    /// A top-level `FlatParamKind::Slice` parameter.
    Top(usize),
    /// A direct slice leaf field `field_idx` inside a `FlatParamKind::Recursive` product.
    RecursiveField(usize, usize),
}

/// Compact snapshot of `specialize_zero_offset_slices` GFP and mixed-clone state enabling O(|W|)
/// caller-only incremental verification in [`crate::daemon::PartitionAbiMemCache`].
#[derive(Clone, Debug)]
pub(crate) struct ZeroOffsetSnapshotState {
    pub(crate) final_param_zero: BTreeMap<ItemId, Vec<SliceSlot>>,
    pub(crate) final_ret_zero: BTreeSet<ItemId>,
    /// Bodies that caused any removal at any iteration of `solve_zero_offset_fixpoint`.
    pub(crate) killing_callers: BTreeSet<JsName>,
    /// Bodies that contributed at least one zero-offset site to `clone_mixed_zero_offset_slices`.
    pub(crate) mixed_zero_callers: BTreeSet<JsName>,
    /// Candidate callees and their non-zero slice slots inspected by `clone_mixed_zero_offset_slices`.
    pub(crate) mixed_cand_slots: BTreeMap<ItemId, Vec<SliceSlot>>,
    /// `(total_program_ops, max_cloned_ops)` iff any mixed-clone candidate was skipped due to the
    /// `max_cloned_ops` budget cap.
    pub(crate) mixed_budget_ops: Option<(usize, usize)>,
    pub(crate) recursive_callees: BTreeSet<ItemId>,
    pub(crate) native_vec_enabled: bool,
    pub(crate) layout: ZeroOffsetLayoutMode,
}

#[derive(Default)]
struct MixedZeroCapture {
    mixed_zero_callers: BTreeSet<JsName>,
    mixed_cand_slots: BTreeMap<ItemId, Vec<SliceSlot>>,
    mixed_budget_ops: Option<(usize, usize)>,
}

/// Exact op count matching `clone_mixed_zero_offset_slices`'s `total_program_ops` calculation.
#[inline]
pub(crate) fn func_zero_offset_op_count(func: &Func) -> usize {
    func_op_count(func)
}

/// Verifies in O(|W|) time that editing caller-only function `name` (not itself a flat target,
/// clone, candidate, or site-retargeted caller) leaves `specialize_zero_offset_slices` (both GFP
/// and mixed-caller cloning) 100% bit-exact.
pub(crate) fn verify_caller_zero_offset_unchanged(
    state: &ZeroOffsetSnapshotState,
    name: &JsName,
    func: &Func,
    types: &TypeTable,
    prev_ops: usize,
    cur_ops: usize,
) -> bool {
    if let Some((prev_total_ops, prev_max_cloned)) = state.mixed_budget_ops {
        let new_total = prev_total_ops
            .saturating_sub(prev_ops)
            .saturating_add(cur_ops);
        let new_max =
            (new_total / 16).clamp(MIXED_ZERO_CLONE_MAX_OPS, MIXED_ZERO_CLONE_TOTAL_OP_CAP);
        if new_max != prev_max_cloned {
            return false;
        }
    }
    if state.killing_callers.contains(name) || state.mixed_zero_callers.contains(name) {
        return false;
    }
    let recursive_callees: LookupSet<ItemId> = state.recursive_callees.iter().copied().collect();
    let body = build_off_zero_body_with_sites(
        OffZeroBodySpec {
            name,
            item: func.item,
            trust_own_params: false,
            native_vec_enabled: state.native_vec_enabled,
            layout: state.layout,
            ret_mode: RetZeroMode::Disallowed,
            func,
            types,
        },
        &recursive_callees,
        None,
    );
    let mut param_zero: LookupMap<ItemId, Vec<SliceSlot>> =
        LookupMap::with_capacity(state.final_param_zero.len());
    for (&item, slots) in &state.final_param_zero {
        param_zero.insert(item, slots.clone());
    }
    let ret_zero: LookupSet<ItemId> = state.final_ret_zero.iter().copied().collect();
    let removals = evaluate_dirty_body(&body, &param_zero, &ret_zero);
    if removals.remove_ret.is_some() || !removals.remove_params.is_empty() {
        return false;
    }
    if state.layout.allow_mixed_clones() && !state.mixed_cand_slots.is_empty() {
        let calls_mixed = body
            .calls
            .iter()
            .any(|call| state.mixed_cand_slots.contains_key(&call.callee));
        if calls_mixed {
            let sbits = compute_body_slice_bits(&body, &param_zero, &ret_zero);
            for call in &body.calls {
                let Some(rem_slots) = state.mixed_cand_slots.get(&call.callee) else {
                    continue;
                };
                for &slot in rem_slots {
                    let is_zero = match slot {
                        SliceSlot::Top(pos) => call
                            .args
                            .get(pos)
                            .is_some_and(|&arg| bitset_contains(&sbits, arg)),
                        SliceSlot::RecursiveField(pos, field_idx) => {
                            call.args.get(pos).is_some_and(|&arg| {
                                arg_recursive_field_is_zero(
                                    &body,
                                    arg,
                                    field_idx,
                                    &sbits,
                                    &param_zero,
                                )
                            })
                        }
                    };
                    if is_zero {
                        return false;
                    }
                }
            }
        }
    }
    true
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

#[derive(Clone, Copy, Eq, PartialEq)]
enum ValuePtrClass {
    Other,
    Slice,
    NonSlicePtr,
}

const UNDEF_BLOCK: RBlockId = RBlockId(u32::MAX);

#[derive(Clone, Copy)]
struct OffZeroCall<'a> {
    block: RBlockId,
    op_idx: usize,
    callee: ItemId,
    args: &'a [ValueId],
}

struct OffZeroBody<'a> {
    name: JsName,
    item: ItemId,
    trust_own_params: bool,
    native_vec_enabled: bool,
    slice_pooling_possible: bool,
    func: &'a Func,
    types: &'a TypeTable,
    calls: Vec<OffZeroCall<'a>>,
    pure_cell_stores: LookupMap<CellId, Vec<ValueId>>,
    block_param_incomings: LookupMap<ValueId, Vec<ValueId>>,
    value_defs: Vec<(RBlockId, u32)>,
    mutated_bits: Vec<u64>,
    tracked_slices: Vec<ValueId>,
    tracked_ptrs: Vec<ValueId>,
    ret_zero: RetZeroState,
}

impl OffZeroBody<'_> {
    #[inline]
    fn value_def(&self, v: ValueId) -> Option<(RBlockId, usize)> {
        let &(bi, oi) = self.value_defs.get(v.0 as usize)?;
        (bi != UNDEF_BLOCK).then_some((bi, oi as usize))
    }

    #[inline]
    fn is_mutated(&self, v: ValueId) -> bool {
        bitset_contains(&self.mutated_bits, v)
    }

    #[inline]
    fn param_index(&self, v: ValueId) -> Option<usize> {
        self.func.params().iter().position(|&p| p == v)
    }
}

struct CollectedBodies<'a> {
    bodies: Vec<OffZeroBody<'a>>,
    untrusted_callees: LookupSet<ItemId>,
    entry_targeted_items: LookupSet<ItemId>,
    callee_has_sites: LookupSet<ItemId>,
}

#[inline]
fn bitset_contains(words: &[u64], v: ValueId) -> bool {
    let idx = v.0 as usize;
    words
        .get(idx / 64)
        .is_some_and(|&w| (w & (1u64 << (idx % 64))) != 0)
}

#[inline]
fn bitset_set(words: &mut [u64], v: ValueId) {
    let idx = v.0 as usize;
    if let Some(slot) = words.get_mut(idx / 64) {
        *slot |= 1u64 << (idx % 64);
    }
}

#[inline]
fn bitset_clear(words: &mut [u64], v: ValueId) {
    let idx = v.0 as usize;
    if let Some(slot) = words.get_mut(idx / 64) {
        *slot &= !(1u64 << (idx % 64));
    }
}

fn collect_recursive_slice_callees(plan: &PlannedAbi) -> (bool, LookupSet<ItemId>) {
    let mut has_any = plan.has_slice_result();
    let mut recursive_callees = LookupSet::new();
    for (&item, sig) in plan.flat_map() {
        for param in sig.params.iter().flatten() {
            match &param.kind {
                FlatParamKind::Slice {
                    zero_offset: false, ..
                } => {
                    has_any = true;
                }
                FlatParamKind::Recursive(rec) => {
                    if let ProductNode::Product { fields, .. } = &rec.root {
                        if fields.iter().any(|node| {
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
                        }) {
                            has_any = true;
                            recursive_callees.insert(item);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    (has_any, recursive_callees)
}

/// Whole-program greatest fixpoint proving which flattened slice parameters (and direct slice
/// leaves inside `RecursiveShape` parameters) are provably called exclusively with `off === 0`.
pub(super) fn specialize_zero_offset_slices<F: std::borrow::Borrow<Func>>(
    ctx: ZeroOffsetContext<'_, F>,
    pool: &mut NamePool,
    plan: &mut PlannedAbi,
    capture_state: bool,
) -> Option<ZeroOffsetSnapshotState> {
    if plan.is_empty() {
        return None;
    }
    let (has_candidates, recursive_callees) = collect_recursive_slice_callees(plan);
    if !has_candidates {
        return None;
    }

    let reachable = compute_reachable_items(&ctx, plan);
    let mut collected = collect_bodies(&ctx, plan, reachable.as_ref(), &recursive_callees);
    let (mut param_zero, mut ret_zero) = seed_fixpoint_sets(&collected, plan);
    if param_zero.is_empty() && !(plan.has_slice_result() && !ret_zero.is_empty()) {
        return None;
    }

    let mut killing_callers = capture_state.then(BTreeSet::new);
    solve_zero_offset_fixpoint(
        &collected.bodies,
        &mut param_zero,
        &mut ret_zero,
        killing_callers.as_mut(),
    );
    apply_zero_offset_results(&collected, &param_zero, &ret_zero, ctx.funcs, plan);

    let pre_mixed_param_zero = capture_state.then(|| {
        let mut map = BTreeMap::new();
        for (&item, slots) in param_zero.sorted_entries() {
            let mut s = slots.clone();
            s.sort_unstable();
            map.insert(item, s);
        }
        map
    });
    let pre_mixed_ret_zero = capture_state.then(|| ret_zero.sorted_vec().into_iter().collect());

    let mut mixed_capture =
        (capture_state && ctx.layout.allow_mixed_clones()).then(MixedZeroCapture::default);
    if ctx.layout.allow_mixed_clones() {
        clone_mixed_zero_offset_slices(
            &ctx,
            &mut collected,
            &mut param_zero,
            &mut ret_zero,
            &recursive_callees,
            pool,
            plan,
            mixed_capture.as_mut(),
        );
    }

    capture_state.then(|| {
        let mixed = mixed_capture.unwrap_or_default();
        ZeroOffsetSnapshotState {
            final_param_zero: pre_mixed_param_zero.unwrap_or_default(),
            final_ret_zero: pre_mixed_ret_zero.unwrap_or_default(),
            killing_callers: killing_callers.unwrap_or_default(),
            mixed_zero_callers: mixed.mixed_zero_callers,
            mixed_cand_slots: mixed.mixed_cand_slots,
            mixed_budget_ops: mixed.mixed_budget_ops,
            recursive_callees: recursive_callees.sorted_vec().into_iter().collect(),
            native_vec_enabled: ctx.native_vec_enabled,
            layout: ctx.layout,
        }
    })
}

fn compute_reachable_items<F: std::borrow::Borrow<Func>>(
    ctx: &ZeroOffsetContext<'_, F>,
    plan: &PlannedAbi,
) -> Option<LookupSet<ItemId>> {
    if ctx.layout.is_chunked() {
        return None;
    }
    let entries: Vec<(&FuncEntry<'_>, &Func)> = ctx
        .index
        .entries
        .iter()
        .filter_map(|entry| Some((entry, entry.func.ok()?)))
        .collect();
    let non_call_named = ctx.non_call_named;
    let excluded = ctx.excluded;
    let scan_one = |&(entry, func): &(&FuncEntry<'_>, &Func)| {
        let link_item = entry.item;
        let semantic = link_item.and_then(|it| it.jir.semantic());
        let is_special_runtime = matches!(
            semantic,
            Some(
                BodySemantic::DropGlue { .. }
                    | BodySemantic::PanicImpl
                    | BodySemantic::JsExport
                    | BodySemantic::JsExportUnchecked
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
        let caller_sites = plan.caller_site_retargets(entry.name);
        let mut callees = Vec::new();
        if let Some(sites) = caller_sites {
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
                        if let Some(&retarget) = sites.get(&(block_id, oi)) {
                            callees.push(retarget);
                        }
                    }
                }
            }
        } else {
            for block in &func.blocks {
                for op in block.all_ops() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        semantic,
                        ..
                    } = &op.kind
                    {
                        if !semantic.is_host() {
                            callees.push(*item);
                        }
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

    let mut seen: LookupSet<ItemId> = LookupSet::with_capacity(entries.len());
    let mut work: Vec<ItemId> = Vec::new();
    let mut edges: LookupMap<ItemId, Vec<ItemId>> = LookupMap::with_capacity(entries.len());
    for (item, is_root, callees) in scanned {
        if is_root && seen.insert(item) {
            work.push(item);
        }
        if !callees.is_empty() {
            edges.entry(item).or_default().extend(callees);
        }
    }
    for (clone_name, source_name) in plan.clones() {
        let Some(&entry_idx) = ctx.index.name_to_entry.get(source_name.as_str()) else {
            continue;
        };
        let Ok(func) = ctx.index.entries[entry_idx].func else {
            continue;
        };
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
    if work.is_empty() {
        return None;
    }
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
        entry_idx: usize,
        func: &'a Func,
    },
    Clone {
        clone_name: &'b JsName,
        source_entry_idx: usize,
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

struct CollectBodyCx<'a, 'b, 'p> {
    index: &'a PartitionIndex<'a>,
    excluded: &'a BTreeSet<ItemId>,
    ineligible: &'a BTreeSet<ItemId>,
    pinned_by_tracked_caller: &'a BTreeSet<ItemId>,
    layout: ZeroOffsetLayoutMode,
    native_vec_enabled: bool,
    clone_sources: LookupSet<&'p str>,
    recursive_callees: &'b LookupSet<ItemId>,
    plan: &'p PlannedAbi,
}

fn collect_one_body<'a>(
    work: &BodyWorkItem<'a, '_>,
    cx: &CollectBodyCx<'a, '_, '_>,
) -> BodyWorkResult<'a> {
    let index = cx.index;
    let excluded = cx.excluded;
    let ineligible = cx.ineligible;
    let pinned_by_tracked_caller = cx.pinned_by_tracked_caller;
    let chunked = cx.layout.is_chunked();
    let native_vec_enabled = cx.native_vec_enabled;
    let clone_sources = &cx.clone_sources;
    let recursive_callees = cx.recursive_callees;
    let plan = cx.plan;
    match *work {
        BodyWorkItem::Canonical { entry_idx, func } => {
            let entry = &index.entries[entry_idx];
            let name = entry.name;
            let Some(types) = index.entry_types(entry) else {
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
            let entry_targeted = func_targets_entry(func);
            let entry_targeted_item =
                (entry_targeted && plan.target_name(func.item) == Some(name)).then_some(func.item);
            let link_item = entry.item;
            let semantic = link_item.and_then(|it| it.jir.semantic());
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
            let ret_mode = if excluded.contains(&func.item) || clone_sources.contains(name.as_str())
            {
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
                OffZeroBodySpec {
                    name,
                    item: func.item,
                    trust_own_params,
                    native_vec_enabled,
                    layout: cx.layout,
                    ret_mode,
                    func,
                    types,
                },
                recursive_callees,
                plan,
            );
            BodyWorkResult::Body {
                entry_targeted: entry_targeted_item,
                body: Box::new(body),
            }
        }
        BodyWorkItem::Clone {
            clone_name,
            source_entry_idx,
            func,
            types,
            clone_item,
        } => {
            let entry_targeted = func_targets_entry(func);
            let entry_targeted_item = entry_targeted.then_some(clone_item);
            let trust_own_params =
                !entry_targeted && plan.target_name(clone_item) == Some(clone_name);
            let source_semantic = index.entries[source_entry_idx]
                .item
                .and_then(|it| it.jir.semantic());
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
                OffZeroBodySpec {
                    name: clone_name,
                    item: clone_item,
                    trust_own_params,
                    native_vec_enabled,
                    layout: cx.layout,
                    ret_mode: clone_ret_mode,
                    func,
                    types,
                },
                recursive_callees,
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
    reachable: Option<&LookupSet<ItemId>>,
    recursive_callees: &LookupSet<ItemId>,
) -> CollectedBodies<'a> {
    let mut work: Vec<BodyWorkItem<'a, '_>> =
        Vec::with_capacity(ctx.index.entries.len() + plan.clones().len());

    // Canonical / in-place bodies in deterministic `BTreeMap` order.
    for (entry_idx, entry) in ctx.index.entries.iter().enumerate() {
        let Ok(func) = entry.func else { continue };
        if reachable.is_some_and(|reach| !reach.contains(&func.item)) {
            continue;
        }
        work.push(BodyWorkItem::Canonical { entry_idx, func });
    }

    // Private clone bodies in deterministic `BTreeMap` order.
    for (clone_name, source_name) in plan.clones() {
        let Some(&source_entry_idx) = ctx.index.name_to_entry.get(source_name.as_str()) else {
            continue;
        };
        let source_entry = &ctx.index.entries[source_entry_idx];
        let Ok(func) = source_entry.func else {
            continue;
        };
        let Some(types) = ctx.index.entry_types(source_entry) else {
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
            source_entry_idx,
            func,
            types,
            clone_item,
        });
    }

    let collect_cx = CollectBodyCx {
        index: ctx.index,
        excluded: ctx.excluded,
        ineligible: ctx.ineligible,
        pinned_by_tracked_caller: ctx.pinned_by_tracked_caller,
        layout: ctx.layout,
        native_vec_enabled: ctx.native_vec_enabled,
        clone_sources: plan.clones().values().map(JsName::as_str).collect(),
        recursive_callees,
        plan,
    };
    let run_one = |item: &BodyWorkItem<'a, '_>| collect_one_body(item, &collect_cx);
    let results = if work.len() > 32 && crate::par::num_threads() > 1 {
        crate::par::map(&work, run_one)
    } else {
        work.iter().map(run_one).collect()
    };

    let mut collected = CollectedBodies {
        bodies: Vec::with_capacity(results.len()),
        untrusted_callees: LookupSet::new(),
        entry_targeted_items: LookupSet::new(),
        callee_has_sites: LookupSet::with_capacity(results.len()),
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
                for call in &body.calls {
                    collected.callee_has_sites.insert(call.callee);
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
) -> (LookupMap<ItemId, Vec<SliceSlot>>, LookupSet<ItemId>) {
    let mut param_zero: LookupMap<ItemId, Vec<SliceSlot>> = LookupMap::new();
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
                    param_zero
                        .entry(item)
                        .or_default()
                        .push(SliceSlot::Top(pos));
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
                                param_zero
                                    .entry(item)
                                    .or_default()
                                    .push(SliceSlot::RecursiveField(pos, fi));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if param_zero.is_empty() && !plan.has_slice_result() {
        return (param_zero, LookupSet::new());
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
                param_zero
                    .entry(body.item)
                    .or_default()
                    .push(SliceSlot::Top(pos));
            }
        }
    }

    let ret_zero: LookupSet<ItemId> = collected
        .bodies
        .iter()
        .filter(|b| b.ret_zero.is_candidate())
        .map(|b| b.item)
        .collect();
    (param_zero, ret_zero)
}

#[inline]
fn param_zero_contains(
    param_zero: &LookupMap<ItemId, Vec<SliceSlot>>,
    item: ItemId,
    slot: SliceSlot,
) -> bool {
    param_zero
        .get(&item)
        .is_some_and(|slots| slots.contains(&slot))
}

struct DirtyBodyRemovals {
    remove_ret: Option<ItemId>,
    remove_params: Vec<(ItemId, SliceSlot)>,
}

fn compute_body_slice_bits(
    body: &OffZeroBody<'_>,
    param_zero: &LookupMap<ItemId, Vec<SliceSlot>>,
    ret_zero: &LookupSet<ItemId>,
) -> Vec<u64> {
    if body.tracked_slices.is_empty() {
        return Vec::new();
    }
    let words = body.func.values.len().div_ceil(64);
    let mut slice_bits = vec![0u64; words];
    let mut ptr_bits = vec![0u64; words];
    for &v in &body.tracked_slices {
        bitset_set(&mut slice_bits, v);
    }
    for &v in &body.tracked_ptrs {
        bitset_set(&mut ptr_bits, v);
    }
    let mut live_slices = body.tracked_slices.clone();
    let mut live_ptrs = body.tracked_ptrs.clone();
    let mut cur_slice_bits = vec![0u64; words];
    let mut cur_ptr_bits = vec![0u64; words];
    loop {
        let before_s = live_slices.len();
        let before_p = live_ptrs.len();
        cur_slice_bits.copy_from_slice(&slice_bits);
        cur_ptr_bits.copy_from_slice(&ptr_bits);
        live_slices.retain(|&v| {
            let keep = value_is_zero_offset_slice(
                body,
                v,
                &cur_slice_bits,
                &cur_ptr_bits,
                param_zero,
                ret_zero,
            );
            if !keep {
                bitset_clear(&mut slice_bits, v);
            }
            keep
        });
        live_ptrs.retain(|&v| {
            let keep = value_is_zero_offset_ptr(body, v, &slice_bits, &cur_ptr_bits);
            if !keep {
                bitset_clear(&mut ptr_bits, v);
            }
            keep
        });
        if live_slices.len() == before_s && live_ptrs.len() == before_p {
            break;
        }
    }
    slice_bits
}

fn evaluate_dirty_body(
    body: &OffZeroBody<'_>,
    param_zero: &LookupMap<ItemId, Vec<SliceSlot>>,
    ret_zero: &LookupSet<ItemId>,
) -> DirtyBodyRemovals {
    let slice_bits = compute_body_slice_bits(body, param_zero, ret_zero);

    let remove_ret = match &body.ret_zero {
        RetZeroState::CheckReturns(returns)
            if ret_zero.contains(&body.item)
                && !returns.iter().all(|&v| bitset_contains(&slice_bits, v)) =>
        {
            Some(body.item)
        }
        _ => None,
    };

    let mut remove_params = Vec::new();
    for call in &body.calls {
        let Some(slots) = param_zero.get(&call.callee) else {
            continue;
        };
        for &slot in slots {
            let ok = match slot {
                SliceSlot::Top(pos) => call
                    .args
                    .get(pos)
                    .is_some_and(|&arg| bitset_contains(&slice_bits, arg)),
                SliceSlot::RecursiveField(pos, field_idx) => {
                    call.args.get(pos).is_some_and(|&arg| {
                        arg_recursive_field_is_zero(body, arg, field_idx, &slice_bits, param_zero)
                    })
                }
            };
            if !ok {
                remove_params.push((call.callee, slot));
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
    param_zero: &mut LookupMap<ItemId, Vec<SliceSlot>>,
    ret_zero: &mut LookupSet<ItemId>,
    mut killing_callers: Option<&mut BTreeSet<JsName>>,
) {
    let mut item_dependents: LookupMap<ItemId, Vec<usize>> = LookupMap::new();
    let mut dirty: Vec<bool> = vec![false; bodies.len()];
    for (bi, body) in bodies.iter().enumerate() {
        if body.trust_own_params || body.ret_zero.is_candidate() {
            let deps = item_dependents.entry(body.item).or_default();
            if deps.last() != Some(&bi) {
                deps.push(bi);
            }
            dirty[bi] = true;
        }
        for call in &body.calls {
            if param_zero.contains_key(&call.callee) || ret_zero.contains(&call.callee) {
                let deps = item_dependents.entry(call.callee).or_default();
                if deps.last() != Some(&bi) {
                    deps.push(bi);
                }
                dirty[bi] = true;
            }
        }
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
        for (&bi, removals) in dirty_indices.iter().zip(wave_results) {
            if let Some(kc) = killing_callers.as_deref_mut() {
                if removals.remove_ret.is_some() || !removals.remove_params.is_empty() {
                    kc.insert(bodies[bi].name.clone());
                }
            }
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
                let removed = if let Some(slots) = param_zero.get_mut(&callee) {
                    if let Some(pos) = slots.iter().position(|&s| s == slot) {
                        slots.swap_remove(pos);
                        if slots.is_empty() {
                            param_zero.remove(&callee);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if removed {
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
    param_zero: &LookupMap<ItemId, Vec<SliceSlot>>,
    ret_zero: &LookupSet<ItemId>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    plan: &mut PlannedAbi,
) {
    let mut updated_items: BTreeSet<ItemId> = BTreeSet::new();
    let mut sorted_params: Vec<(ItemId, SliceSlot)> = param_zero
        .sorted_entries()
        .into_iter()
        .flat_map(|(&item, slots)| slots.iter().map(move |&slot| (item, slot)))
        .collect();
    sorted_params.sort_unstable();
    for (item, slot) in sorted_params {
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
    for item in ret_zero.sorted_vec() {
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

const MIXED_ZERO_CLONE_MAX_OPS: usize = 512;
const MIXED_ZERO_CLONE_MAX_BLOCKS: usize = 96;
const MIXED_ZERO_CLONE_MAX_COUNT: usize = 16;
const MIXED_ZERO_CLONE_TOTAL_OP_CAP: usize = 8_192;

fn remaining_non_zero_slice_slots(sig: &FlatSig) -> Vec<SliceSlot> {
    let mut slots = Vec::new();
    for (pos, param_opt) in sig.params.iter().enumerate() {
        let Some(param) = param_opt else { continue };
        match &param.kind {
            FlatParamKind::Slice {
                zero_offset: false, ..
            } => slots.push(SliceSlot::Top(pos)),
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
                            slots.push(SliceSlot::RecursiveField(pos, fi));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    slots
}

fn apply_zero_slots_to_sig(sig: &mut FlatSig, slots: &[SliceSlot]) {
    for &slot in slots {
        match slot {
            SliceSlot::Top(pos) => {
                if let Some(Some(param)) = sig.params.get_mut(pos) {
                    let _ = FlatParam::set_off_zero_slice(param);
                }
            }
            SliceSlot::RecursiveField(pos, field_idx) => {
                if let Some(rec) = sig
                    .params
                    .get_mut(pos)
                    .and_then(Option::as_mut)
                    .and_then(FlatParam::recursive_mut)
                {
                    if let ProductNode::Product { fields, .. } = &mut rec.root {
                        if let Some(ProductNode::Leaf { components, .. }) =
                            fields.get_mut(field_idx)
                        {
                            if components.as_slice()
                                == [
                                    LaneComponent::Buffer,
                                    LaneComponent::Offset,
                                    LaneComponent::Length,
                                ]
                            {
                                *components = vec![LaneComponent::Buffer, LaneComponent::Length];
                            }
                        }
                    }
                }
            }
        }
    }
}

fn func_op_count(func: &Func) -> usize {
    func.blocks.iter().map(|b| b.op_count()).sum()
}

struct MixedZeroCloneInfo {
    synth_id: ItemId,
    clone_name: JsName,
    slots: Vec<SliceSlot>,
}

struct ZeroCloneCandidate<'a> {
    remaining: Vec<SliceSlot>,
    base_target_name: JsName,
    canonical_source: JsName,
    func: &'a Func,
    types: &'a TypeTable,
    ops: usize,
}

struct BestSubset {
    score: usize,
    slots: Vec<SliceSlot>,
    matched: Vec<(usize, usize)>,
}

struct RankedZeroClone {
    score: usize,
    ops: usize,
    callee: ItemId,
    subset: Vec<SliceSlot>,
    matched_sites: Vec<(usize, usize)>,
}

/// Dedicated synthetic `crate_id` for mixed zero-offset ABI clones.
/// Reserved synthetic `crate_id` namespaces:
/// - `u64::MAX`: tuple-box / fn_cache sentinels
/// - `u64::MAX - 1`: `bstr_abi` / `ptr_world` synthetic items
/// - `u64::MAX - 2`: `fat_region::FAT_CLONE_CRATE_ID` (`$fstr` / `$f2b` clones)
/// - `u64::MAX - 3`: ThinLTO `phase_o` synthetic items
/// - `u64::MAX - 4`: `abi_flat::zero_offset` mixed zero-offset clones (this constant)
const ZERO_OFFSET_CLONE_CRATE_ID: u64 = u64::MAX - 4;

/// Phase 2 (ReleaseSpeed): two-pass top-down cloning of mixed-caller flat slice callees.
///
/// When a flat slice callee is called with `off === 0` at some call sites and non-zero offsets at
/// others, Phase 1 cannot narrow it in place. This pass synthesizes at most one zero-offset clone
/// per eligible callee for the highest-leverage `off === 0` slot subset and retargets matching
/// call sites (including chained calls inside newly created clones on pass 2).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "2-pass mixed-caller zero-offset clone discovery, ranking, synthesis, retargeting, and snapshot capture"
)]
fn clone_mixed_zero_offset_slices<'a, F: std::borrow::Borrow<Func>>(
    ctx: &ZeroOffsetContext<'a, F>,
    collected: &mut CollectedBodies<'a>,
    param_zero: &mut LookupMap<ItemId, Vec<SliceSlot>>,
    ret_zero: &mut LookupSet<ItemId>,
    recursive_callees: &LookupSet<ItemId>,
    pool: &mut NamePool,
    plan: &mut PlannedAbi,
    mut capture: Option<&mut MixedZeroCapture>,
) {
    let total_program_ops: usize = collected.bodies.iter().map(|b| func_op_count(b.func)).sum();
    let max_cloned_ops =
        (total_program_ops / 16).clamp(MIXED_ZERO_CLONE_MAX_OPS, MIXED_ZERO_CLONE_TOTAL_OP_CAP);

    let mut existing_items: LookupSet<ItemId> = ctx
        .funcs
        .values()
        .filter_map(|r| r.as_ref().ok().map(|f| f.borrow().item))
        .chain(plan.flat_map().keys().copied())
        .chain(ctx.excluded.iter().copied())
        .chain(ctx.non_call_named.iter().copied())
        .chain(ctx.ineligible.iter().copied())
        .chain(ctx.pinned_by_tracked_caller.iter().copied())
        .collect();
    let mut next_synth_hash: u64 = 1;
    let mut clones_created: usize = 0;
    let mut cloned_ops: usize = 0;
    let mut clone_by_base: BTreeMap<ItemId, MixedZeroCloneInfo> = BTreeMap::new();
    let mut synth_clone_ids: LookupSet<ItemId> = LookupSet::new();

    for pass in 0..2 {
        // Compute per-body zero-offset slice bitsets under current `param_zero` / `ret_zero`.
        let slice_bits_per_body: Vec<Vec<u64>> =
            if collected.bodies.len() > 32 && crate::par::num_threads() > 1 {
                crate::par::map(&collected.bodies, |body| {
                    compute_body_slice_bits(body, param_zero, ret_zero)
                })
            } else {
                collected
                    .bodies
                    .iter()
                    .map(|body| compute_body_slice_bits(body, param_zero, ret_zero))
                    .collect()
            };

        // Pass 2 fast-path: retarget calls from newly created clones (or newly-zero callers) to
        // already-cloned `$0` callees when every required slot is provably `off === 0`.
        if pass > 0 && !clone_by_base.is_empty() {
            let mut reuse_retargets: Vec<(usize, usize, ItemId, JsName)> = Vec::new();
            for (bi, body) in collected.bodies.iter().enumerate() {
                let sbits = &slice_bits_per_body[bi];
                if sbits.is_empty() && !body.trust_own_params {
                    continue;
                }
                for (ci, call) in body.calls.iter().enumerate() {
                    let Some(info) = clone_by_base.get(&call.callee) else {
                        continue;
                    };
                    let ok = info.slots.iter().all(|&slot| match slot {
                        SliceSlot::Top(pos) => call
                            .args
                            .get(pos)
                            .is_some_and(|&arg| bitset_contains(sbits, arg)),
                        SliceSlot::RecursiveField(pos, field_idx) => {
                            call.args.get(pos).is_some_and(|&arg| {
                                arg_recursive_field_is_zero(body, arg, field_idx, sbits, param_zero)
                            })
                        }
                    });
                    if ok {
                        reuse_retargets.push((bi, ci, info.synth_id, info.clone_name.clone()));
                    }
                }
            }
            for (bi, ci, synth_id, clone_name) in reuse_retargets {
                let caller_name = collected.bodies[bi].name.clone();
                let call = &mut collected.bodies[bi].calls[ci];
                plan.add_site_retarget(caller_name, call.block, call.op_idx, synth_id, clone_name);
                call.callee = synth_id;
            }
        }

        if clones_created >= MIXED_ZERO_CLONE_MAX_COUNT || cloned_ops >= max_cloned_ops {
            break;
        }

        // Gather eligible candidate callees still carrying non-zero-offset slice slots.
        let mut cand_slots: BTreeMap<ItemId, ZeroCloneCandidate<'a>> = BTreeMap::new();
        for (&item, sig) in plan.flat_map() {
            if clone_by_base.contains_key(&item)
                || synth_clone_ids.contains(&item)
                || ctx.excluded.contains(&item)
                || ctx.pinned_by_tracked_caller.contains(&item)
                || collected.entry_targeted_items.contains(&item)
            {
                continue;
            }
            let remaining = remaining_non_zero_slice_slots(sig);
            if remaining.is_empty() {
                continue;
            }
            let Some(base_target_name) = plan.target_name(item).cloned() else {
                continue;
            };
            let canonical_source = plan
                .clones()
                .get(&base_target_name)
                .cloned()
                .unwrap_or_else(|| base_target_name.clone());
            let Some(&entry_idx) = ctx.index.name_to_entry.get(canonical_source.as_str()) else {
                continue;
            };
            let entry = &ctx.index.entries[entry_idx];
            let Ok(func) = entry.func else { continue };
            let Some(types) = ctx.index.entry_types(entry) else {
                continue;
            };
            if ctx.excluded.contains(&func.item)
                || ctx.pinned_by_tracked_caller.contains(&func.item)
                || func.sig.abi.caller_location
                || func.sig.abi.spread.is_some()
                || func.blocks.len() > MIXED_ZERO_CLONE_MAX_BLOCKS
            {
                continue;
            }
            let ops = func_op_count(func);
            if ops == 0 || ops > MIXED_ZERO_CLONE_MAX_OPS {
                continue;
            }
            cand_slots.insert(
                item,
                ZeroCloneCandidate {
                    remaining,
                    base_target_name,
                    canonical_source,
                    func,
                    types,
                    ops,
                },
            );
        }
        if cand_slots.is_empty() {
            break;
        }
        if let Some(cap) = capture.as_deref_mut() {
            for (&callee, cand) in &cand_slots {
                cap.mixed_cand_slots
                    .entry(callee)
                    .or_insert_with(|| cand.remaining.clone());
            }
        }

        // Record each call site's proven zero-offset subset for each candidate callee.
        let mut sites_by_callee: BTreeMap<ItemId, Vec<(usize, usize, Vec<SliceSlot>)>> =
            BTreeMap::new();
        for (bi, body) in collected.bodies.iter().enumerate() {
            let sbits = &slice_bits_per_body[bi];
            for (ci, call) in body.calls.iter().enumerate() {
                let Some(cand) = cand_slots.get(&call.callee) else {
                    continue;
                };
                let mut zero_here = Vec::new();
                for &slot in &cand.remaining {
                    let ok = match slot {
                        SliceSlot::Top(pos) => call
                            .args
                            .get(pos)
                            .is_some_and(|&arg| bitset_contains(sbits, arg)),
                        SliceSlot::RecursiveField(pos, field_idx) => {
                            call.args.get(pos).is_some_and(|&arg| {
                                arg_recursive_field_is_zero(body, arg, field_idx, sbits, param_zero)
                            })
                        }
                    };
                    if ok {
                        zero_here.push(slot);
                    }
                }
                if !zero_here.is_empty() {
                    if let Some(cap) = capture.as_deref_mut() {
                        cap.mixed_zero_callers.insert(body.name.clone());
                    }
                    sites_by_callee
                        .entry(call.callee)
                        .or_default()
                        .push((bi, ci, zero_here));
                }
            }
        }

        // Rank candidate callees deterministically by (matched_sites * slots DESC, ops ASC, item ASC).
        let mut ranked: Vec<RankedZeroClone> = Vec::new();
        for (callee, site_list) in sites_by_callee {
            let ops = cand_slots[&callee].ops;
            let mut distinct_subsets: Vec<Vec<SliceSlot>> = Vec::new();
            for (_, _, sub) in &site_list {
                if !distinct_subsets.contains(sub) {
                    distinct_subsets.push(sub.clone());
                }
            }
            distinct_subsets.sort();
            let mut best: Option<BestSubset> = None;
            for sub in distinct_subsets {
                let matched: Vec<(usize, usize)> = site_list
                    .iter()
                    .filter(|(_, _, s)| sub.iter().all(|slot| s.contains(slot)))
                    .map(|&(bi, ci, _)| (bi, ci))
                    .collect();
                let score = matched.len().saturating_mul(sub.len());
                let better = match &best {
                    None => score > 0,
                    Some(prev) => {
                        score > prev.score || (score == prev.score && sub.len() > prev.slots.len())
                    }
                };
                if better {
                    best = Some(BestSubset {
                        score,
                        slots: sub,
                        matched,
                    });
                }
            }
            if let Some(best) = best {
                ranked.push(RankedZeroClone {
                    score: best.score,
                    ops,
                    callee,
                    subset: best.slots,
                    matched_sites: best.matched,
                });
            }
        }
        if ranked.is_empty() {
            break;
        }
        ranked.sort_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| a.ops.cmp(&b.ops))
                .then_with(|| a.callee.cmp(&b.callee))
        });

        let mut created_any = false;
        let mut new_bodies: Vec<OffZeroBody<'a>> = Vec::new();
        for RankedZeroClone {
            ops,
            callee,
            subset,
            matched_sites,
            ..
        } in ranked
        {
            if clones_created >= MIXED_ZERO_CLONE_MAX_COUNT
                || cloned_ops.saturating_add(ops) > max_cloned_ops
            {
                if cloned_ops.saturating_add(ops) > max_cloned_ops {
                    if let Some(cap) = capture.as_deref_mut() {
                        cap.mixed_budget_ops = Some((total_program_ops, max_cloned_ops));
                    }
                }
                continue;
            }
            let Some(cand) = cand_slots.get(&callee) else {
                continue;
            };
            let base_target_name = &cand.base_target_name;
            let canonical_source = &cand.canonical_source;
            let func = cand.func;
            let types = cand.types;
            let Some(mut clone_sig) = plan.flat_map().get(&callee).cloned() else {
                continue;
            };
            apply_zero_slots_to_sig(&mut clone_sig, &subset);
            let Ok(clone_name) = pool.alloc_native_version(canonical_source.as_str()) else {
                continue;
            };
            let synth_id = loop {
                let id = ItemId {
                    definition: DefinitionId {
                        crate_id: ZERO_OFFSET_CLONE_CRATE_ID,
                        local_hash: next_synth_hash,
                    },
                    instantiation: 0,
                };
                next_synth_hash += 1;
                if existing_items.insert(id) {
                    break id;
                }
            };
            plan.register_clone_zero_offset(
                callee,
                base_target_name,
                clone_name.clone(),
                synth_id,
                clone_sig,
            );
            for (bi, ci) in matched_sites {
                let caller_name = collected.bodies[bi].name.clone();
                let call = &mut collected.bodies[bi].calls[ci];
                plan.add_site_retarget(
                    caller_name,
                    call.block,
                    call.op_idx,
                    synth_id,
                    clone_name.clone(),
                );
                call.callee = synth_id;
            }
            let mut merged_slots = param_zero.get(&callee).cloned().unwrap_or_default();
            for &slot in &subset {
                if !merged_slots.contains(&slot) {
                    merged_slots.push(slot);
                }
            }
            param_zero.insert(synth_id, merged_slots);
            if ret_zero.contains(&callee) {
                ret_zero.insert(synth_id);
            }
            let clone_body = build_off_zero_body(
                OffZeroBodySpec {
                    name: &clone_name,
                    item: synth_id,
                    trust_own_params: true,
                    native_vec_enabled: ctx.native_vec_enabled,
                    layout: ctx.layout,
                    ret_mode: RetZeroMode::Disallowed,
                    func,
                    types,
                },
                recursive_callees,
                plan,
            );
            new_bodies.push(clone_body);
            clone_by_base.insert(
                callee,
                MixedZeroCloneInfo {
                    synth_id,
                    clone_name,
                    slots: subset,
                },
            );
            synth_clone_ids.insert(synth_id);
            clones_created += 1;
            cloned_ops += ops;
            created_any = true;
        }
        collected.bodies.extend(new_bodies);
        if !created_any {
            break;
        }
    }
}

#[inline]
fn classify_ptr_or_slice(types: &TypeTable, ty: TypeId) -> ValuePtrClass {
    let Some(desc) = types.get(ty) else {
        return ValuePtrClass::Other;
    };
    let peeled_desc = if desc.js.peeled == ty {
        desc
    } else {
        let Some(p) = types.get(desc.js.peeled) else {
            return ValuePtrClass::Other;
        };
        p
    };
    let pointee = match peeled_desc.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => pointee,
        _ => return ValuePtrClass::Other,
    };
    let Some(pointee_desc) = types.get(pointee) else {
        return ValuePtrClass::NonSlicePtr;
    };
    let pointee_peeled = if pointee_desc.js.peeled == pointee {
        pointee_desc
    } else {
        let Some(p) = types.get(pointee_desc.js.peeled) else {
            return ValuePtrClass::NonSlicePtr;
        };
        p
    };
    if matches!(pointee_peeled.kind, TypeKind::Slice(_)) {
        ValuePtrClass::Slice
    } else {
        ValuePtrClass::NonSlicePtr
    }
}

fn slice_element_ty(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let desc = types.get(ty)?;
    let peeled_desc = if desc.js.peeled == ty {
        desc
    } else {
        types.get(desc.js.peeled)?
    };
    let pointee = match peeled_desc.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => pointee,
        _ => return None,
    };
    let p_desc = types.get(pointee)?;
    let p_peeled = if p_desc.js.peeled == pointee {
        p_desc
    } else {
        types.get(p_desc.js.peeled)?
    };
    match p_peeled.kind {
        TypeKind::Slice(element) => Some(element),
        _ => None,
    }
}

fn array_ref_element_ty(types: &TypeTable, ty: TypeId) -> Option<(TypeId, bool)> {
    array_ref_info(types, ty).map(|(elem, _, is_raw)| (elem, is_raw))
}

fn array_ref_info(types: &TypeTable, ty: TypeId) -> Option<(TypeId, u64, bool)> {
    let desc = types.get(ty)?;
    let peeled_desc = if desc.js.peeled == ty {
        desc
    } else {
        types.get(desc.js.peeled)?
    };
    let (pointee, is_raw) = match peeled_desc.kind {
        TypeKind::Reference { pointee, .. } => (pointee, false),
        TypeKind::RawPointer { pointee, .. } => (pointee, true),
        _ => return None,
    };
    let p_desc = types.get(pointee)?;
    let p_peeled = if p_desc.js.peeled == pointee {
        p_desc
    } else {
        types.get(p_desc.js.peeled)?
    };
    match p_peeled.kind {
        TypeKind::Array { element, length } => Some((element, length, is_raw)),
        _ => None,
    }
}

#[inline]
fn is_poolable_const_len(len: u64) -> bool {
    len >= 1 && len <= crate::link::SLICE_POOL_MAX_ELEMS as u64
}

/// Conservatively checks whether `v` may originate from a module-level `ItemKind::Const` array
/// whose slice representation could be repacked by Stage 6 `hoist_consts::pool_small_slice_consts`
/// to a non-zero `$o`.
fn may_originate_from_const_array(body: &OffZeroBody<'_>, mut v: ValueId) -> bool {
    for _ in 0..8 {
        if body.param_index(v).is_some() {
            // A function parameter received a bare array reference (`$msb$h...`), never a slice
            // literal `{ $b: $msb$h..., $o: 0, $l: N }`, so slice pooling disqualifies it.
            return false;
        }
        let Some((bi, oi)) = body.value_def(v) else {
            return true;
        };
        let Some(op) = body.func.blocks[bi].op(oi) else {
            return true;
        };
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PtrToPtr | CastKind::PointerCoercion,
                v: src,
                ..
            } => v = *src,
            OpKind::Const(_) => return true,
            OpKind::BorrowView {
                root: Root::Value(src),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(src),
                path,
                ..
            } if path.is_empty() || path.as_slice() == [Proj::Deref] => v = *src,
            OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Call { .. }
            | OpKind::SliceView { .. }
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_) => return false,
            _ => return true,
        }
    }
    true
}

fn ptr_pointee_ty(types: &TypeTable, ty: TypeId) -> Option<(TypeId, bool)> {
    let desc = types.get(ty)?;
    let peeled_desc = if desc.js.peeled == ty {
        desc
    } else {
        types.get(desc.js.peeled)?
    };
    match peeled_desc.kind {
        TypeKind::Reference { pointee, .. } => Some((pointee, false)),
        TypeKind::RawPointer { pointee, .. } => Some((pointee, true)),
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

#[derive(Clone, Copy)]
struct OffZeroBodySpec<'a, 'b> {
    name: &'b JsName,
    item: ItemId,
    trust_own_params: bool,
    native_vec_enabled: bool,
    layout: ZeroOffsetLayoutMode,
    ret_mode: RetZeroMode,
    func: &'a Func,
    types: &'a TypeTable,
}

fn build_off_zero_body<'a>(
    spec: OffZeroBodySpec<'a, '_>,
    recursive_callees: &LookupSet<ItemId>,
    plan: &PlannedAbi,
) -> OffZeroBody<'a> {
    let caller_sites = plan.caller_site_retargets(spec.name);
    build_off_zero_body_with_sites(spec, recursive_callees, caller_sites)
}

fn build_off_zero_body_with_sites<'a>(
    spec: OffZeroBodySpec<'a, '_>,
    recursive_callees: &LookupSet<ItemId>,
    caller_sites: Option<&BTreeMap<(RBlockId, usize), ItemId>>,
) -> OffZeroBody<'a> {
    let OffZeroBodySpec {
        name,
        item,
        trust_own_params,
        native_vec_enabled,
        layout,
        ret_mode,
        func,
        types,
    } = spec;
    let slice_pooling_possible = layout.slice_pooling_possible();
    let mut tracked_slices = Vec::new();
    let mut tracked_ptrs = Vec::new();
    let mut ty_cache: [Option<(TypeId, ValuePtrClass)>; 64] = [None; 64];
    for (v, def) in func.values.iter_enumerated() {
        if def.carrier != Carrier::Baseline {
            continue;
        }
        let slot = (def.ty.0 as usize) & 63;
        let class = match ty_cache[slot] {
            Some((cached_ty, cls)) if cached_ty == def.ty => cls,
            _ => {
                let cls = classify_ptr_or_slice(types, def.ty);
                ty_cache[slot] = Some((def.ty, cls));
                cls
            }
        };
        match class {
            ValuePtrClass::Slice => tracked_slices.push(v),
            ValuePtrClass::NonSlicePtr => tracked_ptrs.push(v),
            ValuePtrClass::Other => {}
        }
    }
    let has_tracked_slices = !tracked_slices.is_empty();
    // `ptr_zero` is only queried by `value_is_zero_offset_slice`, so functions with no slice
    // values never need pointer tracking or pointer block-parameter edges.
    if !has_tracked_slices {
        tracked_ptrs.clear();
    }

    let mut calls: Vec<OffZeroCall<'a>> = Vec::new();
    let mut calls_recursive_callee = false;
    let mut returns = Vec::new();
    let mut has_void_return = false;

    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            if let OpKind::Call {
                callee: RCallee::Direct { item: callee, .. },
                args,
                semantic,
                ..
            } = &op.kind
            {
                if !semantic.is_host() {
                    let target = caller_sites
                        .and_then(|sites| sites.get(&(bi, oi)))
                        .copied()
                        .unwrap_or(*callee);
                    if !calls_recursive_callee && recursive_callees.contains(&target) {
                        calls_recursive_callee = true;
                    }
                    calls.push(OffZeroCall {
                        block: bi,
                        op_idx: oi,
                        callee: target,
                        args: args.as_slice(),
                    });
                }
            }
        }
        match block.term {
            RTerm::Return(Some(v)) => returns.push(v),
            RTerm::Return(None) => has_void_return = true,
            _ => {}
        }
    }

    let needs_defs = has_tracked_slices || calls_recursive_callee;
    let mut value_defs = if needs_defs {
        vec![(UNDEF_BLOCK, 0u32); func.values.len()]
    } else {
        Vec::new()
    };
    let mut mutated_bits = if needs_defs {
        vec![0u64; func.values.len().div_ceil(64)]
    } else {
        Vec::new()
    };
    let mut pure_cell_stores: LookupMap<CellId, Vec<ValueId>> = LookupMap::new();
    let mut block_param_incomings: LookupMap<ValueId, Vec<ValueId>> = LookupMap::new();

    if needs_defs {
        let track_cells = has_tracked_slices && !func.cells.is_empty();
        let mut bad_cells = if track_cells {
            vec![false; func.cells.len()]
        } else {
            Vec::new()
        };
        for (bi, block) in func.blocks.iter_enumerated() {
            for (oi, op) in block.all_ops().enumerate() {
                if let Some(res) = op.result {
                    if let Some(slot) = value_defs.get_mut(res.0 as usize) {
                        *slot = (bi, oi as u32);
                    }
                }
                match &op.kind {
                    OpKind::CellStore { cell, v } if track_cells => {
                        pure_cell_stores.entry(*cell).or_default().push(*v);
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path,
                        mutable: true,
                    } if track_cells && path.is_empty() => {
                        if let Some(slot) = bad_cells.get_mut(cell.0 as usize) {
                            *slot = true;
                        }
                    }
                    OpKind::RawView {
                        root: Root::Cell(cell),
                        path,
                        ..
                    } if track_cells && path.is_empty() => {
                        if let Some(slot) = bad_cells.get_mut(cell.0 as usize) {
                            *slot = true;
                        }
                    }
                    OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                        bitset_set(&mut mutated_bits, *base);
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
                        bitset_set(&mut mutated_bits, *v);
                    }
                    _ => {}
                }
            }
        }
        if track_cells {
            pure_cell_stores.retain(|cell, stores| {
                !bad_cells.get(cell.0 as usize).copied().unwrap_or(false) && !stores.is_empty()
            });
        }
    }

    if has_tracked_slices {
        let mut is_tracked = vec![0u64; func.values.len().div_ceil(64)];
        for &v in &tracked_slices {
            bitset_set(&mut is_tracked, v);
        }
        for &v in &tracked_ptrs {
            bitset_set(&mut is_tracked, v);
        }
        for (block_id, block) in func.blocks.iter_enumerated() {
            if block_id != RBlockId(0) {
                for &param in &block.params {
                    if bitset_contains(&is_tracked, param) {
                        block_param_incomings.entry(param).or_default();
                    }
                }
            }
        }
        if !block_param_incomings.is_empty() {
            for block in &func.blocks {
                block.term.for_each_target(|target| {
                    if target.block == RBlockId(0) {
                        return;
                    }
                    let Some(target_block) = func.blocks.get(target.block) else {
                        return;
                    };
                    for (pos, &param) in target_block.params.iter().enumerate() {
                        if let Some(incomings) = block_param_incomings.get_mut(&param) {
                            if let Some(&arg) = target.args.get(pos) {
                                incomings.push(arg);
                            }
                        }
                    }
                });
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
        name: name.clone(),
        item,
        trust_own_params,
        native_vec_enabled,
        slice_pooling_possible,
        func,
        types,
        calls,
        pure_cell_stores,
        block_param_incomings,
        value_defs,
        mutated_bits,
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
    slice_bits: &[u64],
    param_zero: &LookupMap<ItemId, Vec<SliceSlot>>,
) -> bool {
    for _ in 0..16 {
        if body.is_mutated(v) {
            return false;
        }
        if let Some(p) = body.param_index(v) {
            return body.trust_own_params
                && param_zero_contains(
                    param_zero,
                    body.item,
                    SliceSlot::RecursiveField(p, field_idx),
                );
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
                    .is_some_and(|&f| bitset_contains(slice_bits, f));
            }
            _ => return false,
        }
    }
    false
}

fn value_is_zero_offset_slice(
    body: &OffZeroBody<'_>,
    v: ValueId,
    slice_bits: &[u64],
    ptr_bits: &[u64],
    param_zero: &LookupMap<ItemId, Vec<SliceSlot>>,
    ret_zero: &LookupSet<ItemId>,
) -> bool {
    if let Some(p) = body.param_index(v) {
        return body.trust_own_params
            && param_zero_contains(param_zero, body.item, SliceSlot::Top(p));
    }
    if let Some(incomings) = body.block_param_incomings.get(&v) {
        return !incomings.is_empty()
            && incomings
                .iter()
                .all(|&inc| bitset_contains(slice_bits, inc));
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
        OpKind::Copy(src) | OpKind::Move(src) => bitset_contains(slice_bits, *src),
        OpKind::Const(tree) => match tree {
            ConstTree::Slice(elems) => {
                !body.slice_pooling_possible || !is_poolable_const_len(elems.len() as u64)
            }
            ConstTree::SliceAddress { length, .. } => {
                !body.slice_pooling_possible || !is_poolable_const_len(*length)
            }
            ConstTree::Reference(inner) => match inner.as_ref() {
                ConstTree::Slice(elems) => {
                    !body.slice_pooling_possible || !is_poolable_const_len(elems.len() as u64)
                }
                _ => false,
            },
            ConstTree::StaticSlice { start: 0, .. } => true,
            _ => false,
        },
        OpKind::CellLoad(cell) => body
            .pure_cell_stores
            .get(cell)
            .is_some_and(|stores| stores.iter().all(|&s| bitset_contains(slice_bits, s))),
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
                        && bitset_contains(slice_bits, *src)
                }
                Root::Cell(cell) => {
                    body.func
                        .cells
                        .get(*cell)
                        .is_some_and(|c| slice_element_ty(types, c.ty).is_some())
                        && body.pure_cell_stores.get(cell).is_some_and(|stores| {
                            stores.iter().all(|&s| bitset_contains(slice_bits, s))
                        })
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
                slice_element_ty(types, *from).is_some() && bitset_contains(slice_bits, *src)
            }
            CastKind::PointerCoercion => {
                if let (Some((arr_elem, arr_len, is_raw)), Some(slice_elem)) =
                    (array_ref_info(types, *from), slice_element_ty(types, *to))
                {
                    if types.peeled(arr_elem) == types.peeled(slice_elem) {
                        if body.slice_pooling_possible
                            && is_poolable_const_len(arr_len)
                            && may_originate_from_const_array(body, *src)
                        {
                            return false;
                        }
                        return !is_raw
                            || types.is_zst(arr_elem)
                            || bitset_contains(ptr_bits, *src);
                    }
                }
                if let (Some(fe), Some(te)) =
                    (slice_element_ty(types, *from), slice_element_ty(types, *to))
                {
                    return types.peeled(fe) == types.peeled(te)
                        && bitset_contains(slice_bits, *src);
                }
                false
            }
            CastKind::PtrToPtr => {
                if let (Some(fe), Some(te)) =
                    (slice_element_ty(types, *from), slice_element_ty(types, *to))
                {
                    return types.peeled(fe) == types.peeled(te)
                        && bitset_contains(slice_bits, *src);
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
                && array_ref_info(types, ptr_ty).is_some_and(|(ae, arr_len, _)| {
                    types.peeled(ae) == types.peeled(slice_elem)
                        && (!body.slice_pooling_possible
                            || !is_poolable_const_len(arr_len)
                            || !may_originate_from_const_array(body, *ptr))
                })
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
                && bitset_contains(ptr_bits, *ptr);
            let same_elem_slice = slice_element_ty(types, ptr_ty)
                .is_some_and(|se| types.peeled(se) == types.peeled(slice_elem))
                && bitset_contains(slice_bits, *ptr);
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
            ) => {
                receiver_is_native_global_vec(body, args)
                    || matches!(callee, RCallee::Direct { item, .. } if ret_zero.contains(item))
            }
            CallSemantic::Ordinary => match callee {
                RCallee::Direct { item, .. } => ret_zero.contains(item),
                _ => false,
            },
            _ => false,
        },
        OpKind::SoaVec(soa)
            if matches!(
                soa.action,
                mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
            ) =>
        {
            true
        }
        OpKind::Field {
            base,
            variant: None,
            field,
        } => arg_recursive_field_is_zero(body, *base, *field as usize, slice_bits, param_zero),
        _ => false,
    }
}

fn value_is_zero_offset_ptr(
    body: &OffZeroBody<'_>,
    v: ValueId,
    slice_bits: &[u64],
    ptr_bits: &[u64],
) -> bool {
    if let Some(incomings) = body.block_param_incomings.get(&v) {
        return !incomings.is_empty()
            && incomings.iter().all(|&inc| bitset_contains(ptr_bits, inc));
    }
    let Some((bi, oi)) = body.value_def(v) else {
        return false;
    };
    let Some(op) = body.func.blocks[bi].op(oi) else {
        return false;
    };
    let types = body.types;

    match &op.kind {
        OpKind::Copy(src) | OpKind::Move(src) => bitset_contains(ptr_bits, *src),
        OpKind::Const(ConstTree::Address(_)) => !body.slice_pooling_possible,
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
        OpKind::SoaVec(soa)
            if matches!(
                soa.action,
                mires_jir_ssa::repr::SoaVecAction::AsPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutPtr { .. }
            ) =>
        {
            true
        }
        OpKind::Cast {
            kind,
            v: src,
            from,
            to,
        } => match kind {
            CastKind::Subtype => bitset_contains(ptr_bits, *src),
            CastKind::PtrToPtr | CastKind::PointerCoercion => {
                if let (Some(se), Some((tp, _))) =
                    (slice_element_ty(types, *from), ptr_pointee_ty(types, *to))
                {
                    if types.peeled(se) == types.peeled(tp) {
                        return bitset_contains(slice_bits, *src);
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
                        return bitset_contains(ptr_bits, *src);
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
                        Some(TypeKind::Array { length, .. })
                            if !body.slice_pooling_possible
                                || !is_poolable_const_len(*length)
                                || !may_originate_from_const_array(body, *val)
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
                        && array_ref_info(types, t).is_some_and(|(_, arr_len, _)| {
                            !body.slice_pooling_possible
                                || !is_poolable_const_len(arr_len)
                                || !may_originate_from_const_array(body, *src)
                        }))
                        || (slice_element_ty(types, t).is_some()
                            && bitset_contains(slice_bits, *src))
                }),
                (Root::Value(src), [Proj::Deref]) => {
                    body.func.ty(*src).is_some_and(|t| {
                        ptr_pointee_ty(types, t).is_some() && slice_element_ty(types, t).is_none()
                    }) && bitset_contains(ptr_bits, *src)
                }
                _ => false,
            }
        }
        OpKind::Binary {
            op: BinaryOp::Offset,
            l,
            r,
            ..
        } => is_const_zero_scalar(body, *r) && bitset_contains(ptr_bits, *l),
        _ => false,
    }
}
