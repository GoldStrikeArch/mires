//! Per-caller site preparation, splicing, cost acceptance, and verification worker.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_object::index_vec::IndexVec;

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::origin::OriginId;
use crate::jir::repr::{Func, Op, OpKind, PreAbi, RBlockId, RTerm, ValueId, VerifiedFunc};
use crate::jir::semantic::{BinaryOp, ConstTree};
use crate::jir::TypeTable;
use crate::ptr_key::InternsKey;

use super::super::cfg::Cfg;
use super::super::copy_elide::FreshOwnedTypeCache;
use super::super::dce::{DceRunOutcome, DceScope};
use super::super::observed_carriers;
use super::cost::{
    callee_is_multi_loop, is_speed_hot_loop_callee, BudgetTicket, CostModel, SiteCostInput,
    SpeedExemptQuery, SPEED_NON_LOOP_GROWTH_CAP, SPEED_NON_LOOP_TINY_DELTA,
};
use super::driver::{
    AcceptedUpdate, CallSiteAbi, CallerState, CallerWorkResult, CurrentFunc, ImportBackend,
    InlinedBatch, SiteLookup,
};
use super::eligibility::{
    bind_caller_location_param, bounded_iterator_step, callee_always_diverges,
    callee_copies_bytes_from_arg, callee_has_copy, callee_has_flat_multi_return,
    callee_is_inline_leaf, callee_may_unlock_payload_merge, clean_candidate_scoped,
    cold_diverging_blocks, count_item_refs, is_optional_assert, rewrite_forwarded_track_caller,
    site_has_str_derived_byte_arg, strip_unused_last_param, trivial_pure_leaf,
    try_import_assert_panic_dep, unused_caller_location, virtualizable, Criterion,
    SENTINEL_ASSERT_ORIGIN,
};
use super::remap::{InternsDelta, MetaRef, PreparedCalleeTemplate, WorkMeta};
use super::sites::{is_conditional_loop_block, SiteCollector};
use super::splice::{splice, splice_boundary_compatible, splice_owned};

/// Full pre-clean verification runs in debug and witness-checked builds; in release builds,
/// `splice_boundary_compatible` validates the call/return boundary up front and `clean_candidate`
/// always performs full `into_verified_carriers::<PreAbi>` verification before any candidate can
/// be measured or committed.
#[inline]
fn run_pre_clean_splice_verify() -> bool {
    cfg!(debug_assertions) || crate::opt::witness::enabled()
}
use super::{
    is_repr_unlocking_sole_leaf, is_speed_tiny_exempt, InlineConfig, InlineDecline, InlineStats,
    Measurement, SameCalleeBatchCx, Site, SiteCapQuery, SpeedBatchOutcome, MIN_SITE_CHARGE,
    SHARED_CALLEE_FOOTPRINT, SIZE_CALLER_CAP, SPEED_CALLER_CAP, SPEED_COLD_DIVERGING_CALLER_CAP,
    SPEED_HOT_LOOP_CALLER_CAP, SPEED_INLINE_ALWAYS_FOOTPRINT, SPEED_INLINE_HINT_FOOTPRINT,
    SPEED_LOOP_CALLEE_FOOTPRINT, SPEED_REPR_SOLE_CALLEE_FOOTPRINT, SPEED_REPR_SOLE_CALLER_CAP,
    SPEED_SHARED_CALLEE_FOOTPRINT, SPEED_SMALL_SOLE_CALLER_CAP, SPEED_STR_BYTE_COPY_FOOTPRINT,
    SPEED_TRACK_CALLER_SHARED_FOOTPRINT, TRACK_CALLER_SHARED_FOOTPRINT,
};

/// Lazy check for whether a loop-nested call site to `callee_func` lies in a conditional branch of
/// an enclosing loop. Only computes dominators/natural loops when `in_loop` is true and the callee
/// itself contains multiple loops.
fn site_conditional_in_loop(
    caller: &Func,
    block: RBlockId,
    in_loop: bool,
    callee_func: &Func,
) -> bool {
    in_loop && callee_is_multi_loop(callee_func) && is_conditional_loop_block(caller, block)
}

/// Linear-pass caller value facts cached once per `process_caller` to power O(1) pre-splice
/// screening and zero-cleanup in-place leaf inlining.
pub(super) struct CallerAnalysis {
    /// Values that may carry constant, aggregate, borrow, cell, or non-entry block-param facts
    /// capable of unlocking DCE/const-fold/cell-promotion inside a spliced callee.
    foldable: IndexVec<ValueId, bool>,
    /// Total use count of each value in the initial caller body (clamped at `u32::MAX`).
    uses: IndexVec<ValueId, u32>,
    /// Values consumed by `Discriminant` or `Copy` in the caller, so aggregate-returning leaves
    /// route through `clean_candidate` when constant-discriminant folding or copy elision applies.
    used_in_discr_or_copy: IndexVec<ValueId, bool>,
}

impl CallerAnalysis {
    pub(super) fn of(func: &Func) -> Self {
        let n = func.values.len();
        let entry_params = func.params();
        let mut foldable = IndexVec::from_elem(false, n);
        let mut uses = IndexVec::from_elem(0u32, n);
        let mut used_in_discr_or_copy = IndexVec::from_elem(false, n);
        for (block_id, block) in func.blocks.iter_enumerated() {
            if block_id != RBlockId(0) {
                for &p in &block.params {
                    if let Some(slot) = foldable.get_mut(p) {
                        *slot = true;
                    }
                }
            }
            for op in block.all_ops() {
                op.kind.for_each_use(|v| {
                    if let Some(slot) = uses.get_mut(v) {
                        *slot = slot.saturating_add(1);
                    }
                });
                if let OpKind::Discriminant(v) | OpKind::Copy(v) = op.kind {
                    if let Some(slot) = used_in_discr_or_copy.get_mut(v) {
                        *slot = true;
                    }
                }
                if let Some(res) = op.result {
                    let is_foldable = match &op.kind {
                        OpKind::Const(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::BorrowView { .. }
                        | OpKind::RawView { .. }
                        | OpKind::CellLoad(_)
                        | OpKind::Cast { .. } => true,
                        OpKind::Copy(src) | OpKind::Move(src) => !entry_params.contains(src),
                        _ => false,
                    };
                    if is_foldable {
                        if let Some(slot) = foldable.get_mut(res) {
                            *slot = true;
                        }
                    }
                }
            }
            block.term.for_each_use(|v| {
                if let Some(slot) = uses.get_mut(v) {
                    *slot = slot.saturating_add(1);
                }
            });
        }
        Self {
            foldable,
            uses,
            used_in_discr_or_copy,
        }
    }

    #[inline]
    fn is_used(&self, v: ValueId) -> bool {
        self.uses.get(v).copied().unwrap_or(0) > 0
    }

    #[inline]
    fn used_in_discr_or_copy(&self, v: ValueId) -> bool {
        self.used_in_discr_or_copy.get(v).copied().unwrap_or(false)
    }

    #[inline]
    fn any_foldable_or_dup(&self, args: &[ValueId]) -> bool {
        for (i, &arg) in args.iter().enumerate() {
            if self.foldable.get(arg).copied().unwrap_or(true) {
                return true;
            }
            if args[i + 1..].contains(&arg) {
                return true;
            }
        }
        false
    }
}

fn func_has_payload_merge_shape(func: &Func) -> bool {
    let mut non_entry_params = false;
    let mut has_agg = false;
    let mut has_variant_field = false;
    for (block_id, block) in func.blocks.iter_enumerated() {
        if block_id.0 != 0 && !block.params.is_empty() {
            non_entry_params = true;
        }
        for op in &block.plain_ops {
            match &op.kind {
                OpKind::Aggregate {
                    active_field: None, ..
                } => has_agg = true,
                OpKind::Field {
                    variant: Some(_), ..
                } => has_variant_field = true,
                _ => {}
            }
        }
    }
    non_entry_params && has_agg && has_variant_field
}

#[derive(Clone, Copy, Default)]
struct SplicedDceFacts {
    has_copy: bool,
    may_payload_merge: bool,
}

impl SplicedDceFacts {
    fn of_callee(callee: &Func) -> Self {
        Self {
            has_copy: callee_has_copy(callee),
            may_payload_merge: callee_may_unlock_payload_merge(callee),
        }
    }

    fn merge(&mut self, other: Self) {
        self.has_copy |= other.has_copy;
        self.may_payload_merge |= other.may_payload_merge;
    }
}

/// Per-caller reusable DCE memoization and deterministic pre-clean tracking across inline probes.
pub(super) struct ProbeDceState {
    fresh_cache: FreshOwnedTypeCache,
    cached_types_len: usize,
    caller_copy_elide_clean: bool,
    caller_payload_merge_clean: bool,
}

impl ProbeDceState {
    fn new(caller: &Func, table: &TypeTable) -> Self {
        Self {
            fresh_cache: FreshOwnedTypeCache::default(),
            cached_types_len: table.len(),
            caller_copy_elide_clean: !crate::opt::copy_elide::has_any_clone_copy(caller, table),
            caller_payload_merge_clean: !func_has_payload_merge_shape(caller),
        }
    }

    fn fresh_cache_for(&mut self, table: &TypeTable) -> &mut FreshOwnedTypeCache {
        let len = table.len();
        if len != self.cached_types_len {
            self.fresh_cache = FreshOwnedTypeCache::default();
            self.cached_types_len = len;
        }
        &mut self.fresh_cache
    }

    fn scope_for_probe(&self, facts: SplicedDceFacts) -> DceScope {
        DceScope {
            max_rounds: Some(2),
            skip_copy_elide: self.caller_copy_elide_clean && !facts.has_copy,
            skip_payload_merge: self.caller_payload_merge_clean && !facts.may_payload_merge,
        }
    }

    fn observe_probe(
        &mut self,
        scope: DceScope,
        outcome: DceRunOutcome,
        accepted: bool,
        facts: SplicedDceFacts,
    ) {
        if !scope.skip_copy_elide {
            if !outcome.copy_elide_changed {
                self.caller_copy_elide_clean = true;
            } else if accepted {
                self.caller_copy_elide_clean = false;
            }
        } else if accepted && facts.has_copy {
            self.caller_copy_elide_clean = false;
        }
        if !scope.skip_payload_merge {
            if !outcome.payload_merge_changed {
                self.caller_payload_merge_clean = true;
            } else if accepted {
                self.caller_payload_merge_clean = false;
            }
        } else if accepted && facts.may_payload_merge {
            self.caller_payload_merge_clean = false;
        }
    }
}

struct CallerProbeCx {
    analysis: CallerAnalysis,
    dce: ProbeDceState,
}

fn take_current_owned(state: &mut CallerState<'_, '_>) -> Func {
    match std::mem::replace(&mut state.current_source, CurrentFunc::Accepted) {
        CurrentFunc::Owned(func) => func,
        CurrentFunc::Borrowed(func) => func.clone(),
        CurrentFunc::Accepted => state
            .accepted
            .as_ref()
            .expect("invariant: CurrentFunc::Accepted requires accepted caller")
            .func
            .as_func()
            .clone(),
    }
}

fn replay_prepared_ops(
    state: &mut CallerState<'_, '_>,
    prepared_ops: Vec<(RBlockId, usize, Func, bool)>,
    table: &TypeTable,
    analysis: &CallerAnalysis,
) -> Func {
    let mut next_current = take_current_owned(state);
    for (blk, op_idx, prepared, used_in_place) in prepared_ops {
        if used_in_place {
            let ok = try_inline_leaf_in_place(
                &mut next_current,
                blk,
                op_idx,
                &prepared,
                table,
                analysis,
            );
            assert!(ok, "invariant: accepted in-place leaf replay must succeed");
        } else {
            splice_owned(&mut next_current, blk, op_idx, prepared);
        }
    }
    next_current
}

/// Whether `callee` is a 1-block pure leaf whose ops cannot unlock additional DCE, copy elision,
/// constant-comparison folding, or cell promotion when spliced with non-foldable arguments.
pub(super) fn is_zero_cleanup_leaf(callee: &Func, table: &TypeTable) -> bool {
    if callee.blocks.len() != 1 || !callee.cells.is_empty() || callee.has_invoke() {
        return false;
    }
    let block = &callee.blocks[RBlockId(0)];
    let RTerm::Return(Some(ret_val)) = block.term else {
        return false;
    };
    if block.plain_ops.is_empty() || block.plain_ops.len() > 8 {
        return false;
    }
    let entry_params = callee.params();
    if entry_params.len() + block.plain_ops.len() != callee.values.len() {
        return false;
    }
    let mut defines_ret = false;
    for op in &block.plain_ops {
        let Some(res) = op.result else {
            return false;
        };
        if res == ret_val {
            // Returning a bare constant can unlock constant folding in the caller, so route
            // constant-returning leaves through full `clean_candidate`.
            if matches!(op.kind, OpKind::Const(_)) {
                return false;
            }
            defines_ret = true;
        }
        let op_ok = match &op.kind {
            OpKind::Const(ConstTree::Unit | ConstTree::Scalar { .. })
            | OpKind::Binary {
                op:
                    BinaryOp::Add
                    | BinaryOp::Sub
                    | BinaryOp::Mul
                    | BinaryOp::Div
                    | BinaryOp::Rem
                    | BinaryOp::BitXor
                    | BinaryOp::BitOr
                    | BinaryOp::Shl
                    | BinaryOp::Shr
                    | BinaryOp::Offset,
                ..
            }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::Aggregate { .. } => true,
            OpKind::Copy(src) => {
                !table.needs_clone(callee.values[res].ty)
                    && !table.needs_clone(callee.values[*src].ty)
            }
            OpKind::Move(src) => {
                !entry_params.contains(src) || !table.needs_clone(callee.values[*src].ty)
            }
            _ => false,
        };
        if !op_ok {
            return false;
        }
    }
    defines_ret
}

/// Attempts to inline a 1-block zero-cleanup leaf directly into `func.blocks[block_id].plain_ops[at]`
/// in place, reusing `call_res` for the returned value so zero extra blocks or undefined values are
/// introduced and earlier `(block, op)` site indices remain exact.
pub(super) fn try_inline_leaf_in_place(
    func: &mut Func,
    block_id: RBlockId,
    at: usize,
    callee: &Func,
    table: &TypeTable,
    analysis: &CallerAnalysis,
) -> bool {
    if !is_zero_cleanup_leaf(callee, table) || func.blocks[block_id].is_invoke_op(at) {
        return false;
    }
    let Some(call_op) = func.blocks[block_id].plain_ops.get(at) else {
        return false;
    };
    let Some(call_res) = call_op.result else {
        return false;
    };
    if !analysis.is_used(call_res) {
        return false;
    }
    let OpKind::Call { args, .. } = &call_op.kind else {
        return false;
    };
    if args.len() != callee.params().len() || analysis.any_foldable_or_dup(args) {
        return false;
    }
    let callee_block = &callee.blocks[RBlockId(0)];
    let RTerm::Return(Some(ret_val)) = callee_block.term else {
        return false;
    };
    if analysis.used_in_discr_or_copy(call_res)
        && callee_block
            .plain_ops
            .iter()
            .any(|op| op.result == Some(ret_val) && matches!(op.kind, OpKind::Aggregate { .. }))
    {
        return false;
    }
    if func.values[call_res].ty != callee.values[ret_val].ty
        || func.values[call_res].carrier != callee.values[ret_val].carrier
    {
        return false;
    }
    for (&arg, &param) in args.iter().zip(callee.params().iter()) {
        if func.values[arg].ty != callee.values[param].ty
            || func.values[arg].carrier != callee.values[param].carrier
        {
            return false;
        }
    }
    let call_args = args.clone();
    let entry_params = callee.params();
    let mut val_map = vec![ValueId(0); callee.values.len()];
    for (&param, &arg) in entry_params.iter().zip(call_args.iter()) {
        val_map[param.0 as usize] = arg;
    }
    for op in &callee_block.plain_ops {
        let r = op.result.expect("checked Some in is_zero_cleanup_leaf");
        if r == ret_val {
            val_map[r.0 as usize] = call_res;
            func.values[call_res].origin = callee.values[r].origin;
        } else {
            let def = callee.values[r];
            let fresh = func.push_value(def.ty, def.carrier, def.origin);
            val_map[r.0 as usize] = fresh;
        }
    }
    let mut inlined_ops = Vec::with_capacity(callee_block.plain_ops.len());
    for op in &callee_block.plain_ops {
        let r = op.result.expect("checked Some in is_zero_cleanup_leaf");
        let kind = match &op.kind {
            // Rewriting non-cloning param `Move` to `Copy` keeps caller's argument unmoved on
            // later uses and loop backedges while preserving identical runtime semantics.
            OpKind::Move(src) if entry_params.contains(src) => {
                OpKind::Copy(val_map[src.0 as usize])
            }
            other => {
                let mut cloned = other.clone();
                cloned.visit_values_mut(|v| *v = val_map[v.0 as usize]);
                cloned
            }
        };
        inlined_ops.push(Op {
            result: Some(val_map[r.0 as usize]),
            origin: op.origin,
            kind,
        });
    }
    func.blocks[block_id].plain_ops.splice(at..=at, inlined_ops);
    true
}

/// Per-caller execution context shared by sequential runs and parallel wavefront workers.
pub(super) struct CallerWorker<'a, 'w, 'p, 'm> {
    pub(super) config: &'a InlineConfig<'a>,
    pub(super) sizes: &'a BTreeMap<JsName, u64>,
    pub(super) committed_universes: &'a BTreeSet<InternsKey<'m>>,
    pub(super) recursive: &'a HashSet<JsName>,
    pub(super) base_mutual_callees: &'a BTreeSet<JsName>,
    pub(super) cost: CostModel,
    pub(super) backend: ImportBackend<'a, 'w, 'p, 'm>,
    pub(super) stats: InlineStats,
    pub(super) mutual_inlined: Vec<JsName>,
    /// Pre-imported callee templates cached across multiple call sites and bisection retries of
    /// this caller (`!callee.sig.abi.caller_location` only; lookup is immutable for one caller).
    pub(super) prepared_cache: HashMap<JsName, PreparedCalleeTemplate>,
    /// Callees occurring `>= 2` times in the caller's collected sites (worth caching on first use).
    pub(super) multi_site_callees: HashSet<JsName>,
    /// Reusable DCE scratch workspace persisted across probes and callers on this worker.
    pub(super) dce_workspace: &'p mut crate::opt::dce::DceWorkspace,
}

impl<'a, 'w, 'p, 'm> CallerWorker<'a, 'w, 'p, 'm>
where
    'm: 'w,
{
    #[inline]
    fn size_of(&self, lookup: SiteLookup<'_, '_>, name: &JsName) -> Option<u64> {
        lookup.size(self.sizes, name)
    }

    #[inline]
    fn is_cross_object(
        caller_universe: &Interns,
        lookup: SiteLookup<'_, '_>,
        callee: &JsName,
        provider: MetaRef<'_>,
    ) -> bool {
        let orig = lookup.orig_universe(callee).unwrap_or(provider.universe);
        !std::ptr::eq(caller_universe, orig)
    }

    #[inline]
    fn site_is_cold_diverging(
        state: &CallerState<'_, '_>,
        site: &Site,
        callee_func: &Func,
    ) -> bool {
        state.is_cold_diverging(site.block) || callee_always_diverges(callee_func)
    }

    #[inline]
    fn commit_ticket(&mut self, state: &mut CallerState<'_, '_>, ticket: BudgetTicket) {
        self.cost.commit_tracked(
            ticket,
            state.start_growth,
            &mut state.peak_budget_checked_delta,
        );
    }

    pub(super) fn measure_with_pool(
        &self,
        name: &JsName,
        func: &VerifiedFunc<PreAbi>,
        meta: &WorkMeta<'_>,
    ) -> Option<Measurement> {
        let view = meta.as_measure_view(self.backend.caller_interns(meta));
        (self.config.measure)(name, func, &view)
    }

    pub(super) fn collect_sites_silent(
        &self,
        caller: &JsName,
        func: &Func,
        caller_metadata: &WorkMeta<'_>,
        lookup: SiteLookup<'_, '_>,
    ) -> Vec<Site> {
        let collector = SiteCollector {
            config: self.config,
            policy: self.cost.policy,
            resolver: self.backend.resolver(),
            recursive: self.recursive,
            base_mutual_callees: self.base_mutual_callees,
            local_mutual_callees: &self.mutual_inlined,
        };
        collector.collect_sites(caller, func, caller_metadata.as_ref(), lookup, None)
    }

    fn order_sites_for_caller(
        &self,
        state: &CallerState<'_, '_>,
        sites: &[Site],
        processed: &[bool],
        lookup: SiteLookup<'_, '_>,
    ) -> (Vec<usize>, usize, usize) {
        // Back to front within each block, so an earlier splice never moves a later site in
        // the same block (splicing only splits `site.block` and appends new blocks). Under
        // speed-first mode, prioritize:
        //   Tier 0: hot loop blocks (repr-sole-bearing loop blocks first),
        //   Tier 1: cold blocks carrying `repr_sole_exempt` sites (so block-0 sole-caller
        //           aggregate helpers like `[u64; 16]` are never starved by regular cold sites),
        //   Tier 2: remaining cold blocks.
        // Every tier key is strictly per-block so within any block sites stay in descending `op`
        // order.
        let mut block_has_repr_sole: Vec<bool> = Vec::new();
        if self.cost.is_speed() {
            block_has_repr_sole.resize(state.looping.len(), false);
            for (idx, site) in sites.iter().enumerate() {
                if !processed[idx] && self.site_is_repr_sole_exempt(state, site, lookup) {
                    block_has_repr_sole[site.block.0 as usize] = true;
                }
            }
        }
        let mut site_order: Vec<usize> = (0..sites.len()).rev().collect();
        if self.cost.is_speed() {
            site_order.sort_by_key(|&idx| {
                let s = &sites[idx];
                let in_loop = state.is_looping(s.block);
                let has_repr = block_has_repr_sole[s.block.0 as usize];
                let tier = if in_loop {
                    0u8
                } else if has_repr {
                    1u8
                } else {
                    2u8
                };
                (
                    tier,
                    !has_repr,
                    std::cmp::Reverse(s.block),
                    std::cmp::Reverse(s.op),
                )
            });
        }
        let first_cold = if self.cost.is_speed() {
            site_order
                .iter()
                .position(|&idx| !state.is_looping(sites[idx].block))
                .unwrap_or(site_order.len())
        } else {
            0
        };
        let cold_regular_start = if self.cost.is_speed() {
            first_cold
                + site_order[first_cold..]
                    .iter()
                    .position(|&idx| !block_has_repr_sole[sites[idx].block.0 as usize])
                    .unwrap_or(site_order.len() - first_cold)
        } else {
            0
        };
        (site_order, first_cold, cold_regular_start)
    }

    fn measure_baseline_entry_bytes(
        &mut self,
        caller: &JsName,
        func: &VerifiedFunc<PreAbi>,
        current_metadata: &WorkMeta<'_>,
        lookup: SiteLookup<'_, '_>,
        probe_dce: &mut ProbeDceState,
    ) -> Option<u64> {
        if let Some(bytes) = self.size_of(lookup, caller) {
            return Some(bytes);
        }
        // Ensure the baseline probe candidate is post-`clean_candidate` before calling
        // `measure`, matching all post-splice calls (`measure_inline_item_precleaned`).
        let table = &self.backend.caller_interns(current_metadata).types;
        let cleaned = clean_candidate_scoped(
            func.as_func().clone(),
            table,
            None,
            DceScope::default(),
            probe_dce.fresh_cache_for(table),
            self.dce_workspace,
        )
        .ok();
        if let Some(ref res) = cleaned {
            probe_dce.observe_probe(
                DceScope::default(),
                res.dce,
                false,
                SplicedDceFacts::default(),
            );
        }
        let probe_func = cleaned.as_ref().map_or(func, |res| &res.verified);
        self.measure_with_pool(caller, probe_func, current_metadata)
            .map(|(bytes, _)| bytes)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates caller pre-analysis, size/speed batching tiers, per-site fallback, and sole-caller batching"
    )]
    pub(super) fn process_caller(
        &mut self,
        caller: &JsName,
        func: &VerifiedFunc<PreAbi>,
        current_metadata: WorkMeta<'m>,
        sites: &[Site],
        lookup: SiteLookup<'_, 'm>,
    ) -> CallerWorkResult<'m> {
        let start_growth = self.cost.growth;
        if sites.len() >= 2 {
            let mut seen_once: HashSet<&str> = HashSet::with_capacity(sites.len());
            for site in sites {
                if !seen_once.insert(site.callee.as_str()) {
                    self.multi_site_callees.insert(site.callee.clone());
                }
            }
        }
        let looping: IndexVec<RBlockId, bool> = IndexVec::from(Cfg::of(func).looping_blocks());
        let cold_diverging: IndexVec<RBlockId, bool> = cold_diverging_blocks(func, &looping);
        let criteria: Vec<Option<Criterion>> = sites
            .iter()
            .map(|site| self.qualifies_on(caller, func, &current_metadata, &looping, site, lookup))
            .collect();
        let mut processed = vec![false; sites.len()];
        let mut any_qualifies = false;
        for (idx, crit) in criteria.iter().enumerate() {
            if crit.is_none() {
                processed[idx] = true;
                self.stats.decline(InlineDecline::CostNoOpportunity);
            } else {
                any_qualifies = true;
            }
        }
        if !any_qualifies {
            return CallerWorkResult {
                accepted: None,
                entry_bytes: 0,
                net_growth_charged: 0,
                peak_budget_checked_delta: None,
                max_rejected_budget_delta: 0,
                stats: std::mem::take(&mut self.stats),
                mutual_inlined: std::mem::take(&mut self.mutual_inlined),
            };
        }
        let mut probe_dce = ProbeDceState::new(
            func.as_func(),
            &self.backend.caller_interns(&current_metadata).types,
        );
        let Some(entry_bytes) = self.measure_baseline_entry_bytes(
            caller,
            func,
            &current_metadata,
            lookup,
            &mut probe_dce,
        ) else {
            return CallerWorkResult {
                accepted: None,
                entry_bytes: 0,
                net_growth_charged: 0,
                peak_budget_checked_delta: None,
                max_rejected_budget_delta: 0,
                stats: std::mem::take(&mut self.stats),
                mutual_inlined: std::mem::take(&mut self.mutual_inlined),
            };
        };
        let mut probe = CallerProbeCx {
            analysis: CallerAnalysis::of(func.as_func()),
            dce: probe_dce,
        };
        let mut state = CallerState {
            caller,
            current_source: CurrentFunc::Borrowed(func.as_func()),
            current_blocks: func.blocks.len(),
            initial_metadata: current_metadata,
            entry_bytes,
            limit: self.cost.caller_limit(entry_bytes),
            looping,
            cold_diverging,
            probes: 0,
            start_growth,
            peak_budget_checked_delta: None,
            max_rejected_budget_delta: 0,
            has_uncleaned_non_trivial_splice: false,
            accepted: None,
        };
        let (site_order, first_cold, cold_regular_start) =
            self.order_sites_for_caller(&state, sites, &processed, lookup);
        let mut batch_failed_callees: BTreeSet<JsName> = BTreeSet::new();
        let mut sole_full_batch_tried: BTreeSet<JsName> = BTreeSet::new();
        let empty_blocked: &[bool] = &[];
        // In SizeFirst mode (pre-repr Phase O and ReleaseSize), batch distinct single-occurrence
        // trivial pure leaves and small sole-caller helpers into one net-non-growing probe so
        // callers with many tiny helpers avoid N serial `clean_candidate` runs.
        if !self.cost.is_speed() && site_order.len() >= 2 {
            self.try_size_trivial_batch(
                &mut state,
                &mut probe,
                sites,
                &site_order,
                &mut processed,
                lookup,
            );
        }
        // Under ReleaseSpeed, batch cap- and budget-exempt tiny leaf sites inside loops first,
        // then pack remaining `speed_budget_free` hot-loop leaf sites into headroom-bounded chunks
        // so giant parser loops inline in 1-2 probes instead of N serial probes.
        if self.cost.is_speed() && first_cold >= 2 {
            let mut hot_deferred = self.try_speed_exempt_batch(
                &mut state,
                &mut probe,
                sites,
                &site_order[..first_cold],
                &mut processed,
                lookup,
            );
            self.try_speed_hot_loop_leaf_batches(
                &mut state,
                &mut probe,
                sites,
                &site_order[..first_cold],
                &mut processed,
                &mut hot_deferred,
                lookup,
            );
        }
        // Process remaining hot loop sites with exact per-site / same-callee precision.
        for pos in 0..first_cold {
            let site_idx = site_order[pos];
            if processed[site_idx] {
                continue;
            }
            if self.try_same_callee_batch_at(
                &mut state,
                &mut probe,
                sites,
                &criteria,
                &site_order[pos..first_cold],
                SameCalleeBatchCx {
                    processed: &mut processed,
                    failed_callees: &mut batch_failed_callees,
                    sole_full_batch_tried: &mut sole_full_batch_tried,
                    pre_blocked_blocks: empty_blocked,
                },
                lookup,
            ) {
                continue;
            }
            processed[site_idx] = true;
            let criterion = criteria[site_idx].expect("unprocessed site qualified");
            let need_uncleaned_current = processed.iter().any(|&done| !done);
            if self.try_inline_site(
                &mut state,
                &mut probe,
                &sites[site_idx],
                criterion,
                lookup,
                need_uncleaned_current,
            ) {
                sole_full_batch_tried.remove(&sites[site_idx].callee);
            }
        }
        // Under ReleaseSpeed, process `repr_sole_exempt`-bearing cold blocks ahead of regular cold
        // batches so sole-caller aggregate helpers (e.g. `[u64; 16]`) are never starved by earlier
        // cold blocks.
        for &site_idx in &site_order[first_cold..cold_regular_start] {
            if processed[site_idx] {
                continue;
            }
            processed[site_idx] = true;
            let criterion = criteria[site_idx].expect("unprocessed site qualified");
            let need_uncleaned_current = processed.iter().any(|&done| !done);
            if self.try_inline_site(
                &mut state,
                &mut probe,
                &sites[site_idx],
                criterion,
                lookup,
                need_uncleaned_current,
            ) {
                sole_full_batch_tried.remove(&sites[site_idx].callee);
            }
        }
        // Under ReleaseSpeed, resolve repeated cold callees first (committing or
        // fast-declining them in O(1) lowerings instead of bisecting heterogeneous chunks
        // full of one rejecting callee), then batch remaining heterogeneous cold sites.
        let cold_len = site_order.len().saturating_sub(cold_regular_start);
        if self.cost.is_speed() && cold_len >= 2 {
            let cold_slice = &site_order[cold_regular_start..];
            if cold_len >= 4 {
                let mut cold_counts: BTreeMap<&JsName, usize> = BTreeMap::new();
                for &idx in cold_slice {
                    if !processed[idx] {
                        *cold_counts.entry(&sites[idx].callee).or_default() += 1;
                    }
                }
                let mut pre_blocked = vec![false; state.looping.len()];
                for pos in 0..cold_slice.len() {
                    let site_idx = cold_slice[pos];
                    if processed[site_idx] {
                        continue;
                    }
                    let site = &sites[site_idx];
                    if !pre_blocked[site.block.0 as usize]
                        && cold_counts.get(&site.callee).copied().unwrap_or(0) >= 4
                        && self.try_same_callee_batch_at(
                            &mut state,
                            &mut probe,
                            sites,
                            &criteria,
                            &cold_slice[pos..],
                            SameCalleeBatchCx {
                                processed: &mut processed,
                                failed_callees: &mut batch_failed_callees,
                                sole_full_batch_tried: &mut sole_full_batch_tried,
                                pre_blocked_blocks: &pre_blocked,
                            },
                            lookup,
                        )
                    {
                        continue;
                    }
                    if !processed[site_idx] {
                        pre_blocked[site.block.0 as usize] = true;
                    }
                }
            }
            self.try_speed_cold_batches(
                &mut state,
                &mut probe,
                sites,
                cold_slice,
                &mut processed,
                lookup,
            );
        }
        for pos in cold_regular_start..site_order.len() {
            let site_idx = site_order[pos];
            if processed[site_idx] {
                continue;
            }
            if self.try_same_callee_batch_at(
                &mut state,
                &mut probe,
                sites,
                &criteria,
                &site_order[pos..],
                SameCalleeBatchCx {
                    processed: &mut processed,
                    failed_callees: &mut batch_failed_callees,
                    sole_full_batch_tried: &mut sole_full_batch_tried,
                    pre_blocked_blocks: empty_blocked,
                },
                lookup,
            ) {
                continue;
            }
            processed[site_idx] = true;
            let criterion = criteria[site_idx].expect("unprocessed site qualified");
            let need_uncleaned_current = processed.iter().any(|&done| !done);
            if self.try_inline_site(
                &mut state,
                &mut probe,
                &sites[site_idx],
                criterion,
                lookup,
                need_uncleaned_current,
            ) {
                sole_full_batch_tried.remove(&sites[site_idx].callee);
            }
        }

        self.try_sole_caller_batches(
            &mut state,
            &mut probe.dce,
            sites,
            &sole_full_batch_tried,
            lookup,
        );

        CallerWorkResult {
            accepted: state.accepted,
            entry_bytes: state.entry_bytes,
            net_growth_charged: self.cost.growth - start_growth,
            peak_budget_checked_delta: state.peak_budget_checked_delta,
            max_rejected_budget_delta: state.max_rejected_budget_delta,
            stats: std::mem::take(&mut self.stats),
            mutual_inlined: std::mem::take(&mut self.mutual_inlined),
        }
    }

    /// Multi-site sole-caller batching: when a callee has `K > 1` sites in its sole referrer and
    /// intermediate sites left `removed == 0` with `net > 0`, tries splicing all remaining sites to
    /// that callee as one atomic transaction.
    pub(super) fn try_sole_caller_batches(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        dce: &mut ProbeDceState,
        sites: &[Site],
        sole_full_batch_tried: &BTreeSet<JsName>,
        lookup: SiteLookup<'_, 'm>,
    ) {
        let mut sole_site_counts: BTreeMap<JsName, usize> = BTreeMap::new();
        for site in sites {
            if !site.host_boundary
                && !sole_full_batch_tried.contains(&site.callee)
                && (self.config.sole_referrer)(&site.callee, state.caller)
            {
                *sole_site_counts.entry(site.callee.clone()).or_default() += 1;
            }
        }
        let batch_callees: Vec<JsName> = sole_site_counts
            .into_iter()
            .filter_map(|(callee, count)| (count > 1).then_some(callee))
            .collect();
        let sole_batch_limit =
            CostModel::shrink_caller_limit(state.limit, state.bytes(), true).saturating_add(512);
        if batch_callees.is_empty()
            || state.bytes() > sole_batch_limit
            || state.probe_budget_exhausted()
        {
            return;
        }
        state.switch_to_accepted();
        let mut cached_sites =
            self.collect_sites_silent(state.caller, state.current(), state.metadata(), lookup);
        for (idx, callee) in batch_callees.iter().enumerate() {
            if state.bytes() > sole_batch_limit || state.probe_budget_exhausted() {
                self.stats.declined_budget += 1;
                self.stats.decline(InlineDecline::CostRejected);
                continue;
            }
            let remaining: Vec<Site> = cached_sites
                .iter()
                .filter(|site| site.callee == *callee)
                .map(|site| Site {
                    block: site.block,
                    op: site.op,
                    callee: site.callee.clone(),
                    has_track_caller: site.has_track_caller,
                    host_boundary: site.host_boundary,
                })
                .collect();
            if remaining.len() <= 1
                || remaining.iter().any(|site| site.host_boundary)
                || count_item_refs(
                    state.current(),
                    self.backend.caller_interns(state.metadata()),
                    callee.as_str(),
                ) != remaining.len()
            {
                continue;
            }
            let Some(callee_func) = lookup.func(callee) else {
                continue;
            };
            if self.cost.is_speed()
                && state.bytes() > SPEED_COLD_DIVERGING_CALLER_CAP
                && (callee_always_diverges(callee_func)
                    || remaining
                        .iter()
                        .all(|site| state.is_cold_diverging(site.block)))
            {
                self.stats.declined_budget += 1;
                self.stats.decline(InlineDecline::CostRejected);
                continue;
            }
            let Some(provider) = lookup.metadata(callee) else {
                continue;
            };
            match crate::profile::time("inline.sole_batch", || {
                self.try_inline_sole_caller_batch(
                    state,
                    dce,
                    callee,
                    &remaining,
                    callee_func,
                    provider,
                    lookup,
                )
            }) {
                Ok(batch) => {
                    self.stats.cross_object_applied += batch.cross_object;
                    let current_blocks = batch.candidate.blocks.len();
                    state.record_accepted(AcceptedUpdate {
                        current: None,
                        current_blocks,
                        func: batch.candidate,
                        metadata: batch.metadata,
                        bytes: batch.after_bytes,
                        refs: batch.refs,
                        sites_applied: batch.sites_applied,
                        used_pool_interns: batch.used_pool_interns,
                        inlined_non_leaf: !callee_is_inline_leaf(callee_func),
                        trivial_leaf_only: false,
                    });
                    if idx + 1 < batch_callees.len() {
                        cached_sites = self.collect_sites_silent(
                            state.caller,
                            state.current(),
                            state.metadata(),
                            lookup,
                        );
                    }
                }
                Err(reason) => {
                    if reason == InlineDecline::CostRejected {
                        self.stats.declined_budget += 1;
                    }
                    self.stats.decline(reason);
                }
            }
        }
    }

    /// Under `SizeFirst` (pre-repr Phase O and `ReleaseSize`), batches distinct single-occurrence
    /// trivial pure leaves and small sole-caller helpers into one strictly net-non-growing probe so
    /// callers with many tiny distinct helpers avoid N serial `clean_candidate` runs. Falls through
    /// cleanly to per-site evaluation if the combined batch does not satisfy `net <= 0`.
    fn try_size_trivial_batch(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &mut CallerProbeCx,
        sites: &[Site],
        site_order: &[usize],
        processed: &mut [bool],
        lookup: SiteLookup<'_, 'm>,
    ) {
        if state.probe_budget_exhausted() || state.bytes() >= state.limit {
            return;
        }
        let mut callee_counts: BTreeMap<&JsName, usize> = BTreeMap::new();
        for &idx in site_order {
            if !processed[idx] {
                *callee_counts.entry(&sites[idx].callee).or_default() += 1;
            }
        }
        let mut batch: Vec<usize> = Vec::new();
        let mut blocked_blocks = vec![false; state.looping.len()];
        let mut est_bytes = 0u64;
        let headroom = state.limit.saturating_sub(state.bytes());
        for &idx in site_order {
            if processed[idx] {
                continue;
            }
            let site = &sites[idx];
            if site.host_boundary
                || self.recursive.contains(&site.callee)
                || blocked_blocks[site.block.0 as usize]
                || callee_counts.get(&site.callee).copied().unwrap_or(0) != 1
                || batch.len() >= 64
            {
                blocked_blocks[site.block.0 as usize] = true;
                continue;
            }
            let Some(callee_func) = lookup.func(&site.callee) else {
                blocked_blocks[site.block.0 as usize] = true;
                continue;
            };
            let cb = self.size_of(lookup, &site.callee).unwrap_or(u64::MAX);
            let is_sole = (self.config.sole_referrer)(&site.callee, state.caller);
            let eligible = trivial_pure_leaf(callee_func) || (is_sole && cb <= 256);
            if eligible && est_bytes.saturating_add(cb) <= headroom {
                est_bytes = est_bytes.saturating_add(cb);
                batch.push(idx);
            } else {
                blocked_blocks[site.block.0 as usize] = true;
            }
        }
        if batch.len() < 2 {
            return;
        }
        let caller_uk = state.metadata().universe_key();
        let caller_universe = state.metadata().universe;
        let current_bytes = state.bytes();
        let mut trial_spliced = state.current().clone();
        let mut trial_meta = state.metadata().clone();
        let mut sentinel_origin: Option<OriginId> = None;
        let mut batch_used_pool = state.used_pool_interns();
        let mut sum_callee_bytes: u64 = 0;
        let mut any_non_leaf = false;
        let mut cross_count = 0u32;
        let mut all_in_place = !state.has_uncleaned_non_trivial_splice;
        let mut sole_callees: BTreeMap<JsName, u64> = BTreeMap::new();
        let need_uncleaned_current = processed.iter().filter(|&&done| !done).count() > batch.len();
        let mut prepared_ops: Vec<(RBlockId, usize, Func, bool)> = if need_uncleaned_current {
            Vec::with_capacity(batch.len())
        } else {
            Vec::new()
        };
        let mut batch_facts = SplicedDceFacts::default();

        for &idx in &batch {
            let site = &sites[idx];
            let (Some(callee_func), Some(provider)) =
                (lookup.func(&site.callee), lookup.metadata(&site.callee))
            else {
                return;
            };
            let callee_bytes = self.size_of(lookup, &site.callee).unwrap_or(u64::MAX);
            if (self.config.sole_referrer)(&site.callee, state.caller) {
                sole_callees
                    .entry(site.callee.clone())
                    .or_insert(callee_bytes);
            }
            any_non_leaf |= !callee_is_inline_leaf(callee_func);
            sum_callee_bytes = sum_callee_bytes.saturating_add(callee_bytes);
            let Some(call_op) = trial_spliced.blocks[site.block].op(site.op) else {
                return;
            };
            let origin = call_op.origin;
            let (site_args_len, site_track_caller) = match &call_op.kind {
                OpKind::Call {
                    args, track_caller, ..
                } => (args.len(), *track_caller),
                _ => return,
            };
            let site_abi = CallSiteAbi {
                args_len: site_args_len,
                caller_caller_location: trial_spliced.sig.abi.caller_location,
                track_caller: site_track_caller,
            };
            let cache_callee = self.multi_site_callees.contains(&site.callee);
            let Ok((prepared, site_sentinel, site_cross)) =
                crate::profile::time("inline.prepare_callee", || {
                    self.prepare_callee_for_site(
                        &mut trial_meta,
                        &site.callee,
                        provider,
                        lookup.universe_key(&site.callee),
                        lookup.delta(&site.callee),
                        callee_func,
                        origin,
                        site_abi,
                        cache_callee,
                    )
                })
            else {
                return;
            };
            batch_used_pool |= site_cross || self.committed_universes.contains(&caller_uk);
            cross_count += u32::from(Self::is_cross_object(
                caller_universe,
                lookup,
                &site.callee,
                provider,
            ));
            if sentinel_origin.is_none() {
                sentinel_origin = site_sentinel;
            }
            let site_table = &self.backend.caller_interns(&trial_meta).types;
            if site_sentinel.is_none()
                && try_inline_leaf_in_place(
                    &mut trial_spliced,
                    site.block,
                    site.op,
                    &prepared,
                    site_table,
                    &probe.analysis,
                )
            {
                if need_uncleaned_current {
                    prepared_ops.push((site.block, site.op, prepared, true));
                }
                continue;
            }
            if !splice_boundary_compatible(
                &trial_spliced,
                site.block,
                site.op,
                &prepared,
                site_table,
            ) {
                return;
            }
            all_in_place = false;
            batch_facts.merge(SplicedDceFacts::of_callee(&prepared));
            if need_uncleaned_current {
                splice(&mut trial_spliced, site.block, site.op, &prepared);
                prepared_ops.push((site.block, site.op, prepared, false));
            } else {
                splice_owned(&mut trial_spliced, site.block, site.op, prepared);
            }
        }

        let table = &self.backend.caller_interns(&trial_meta).types;
        let current_blocks = trial_spliced.blocks.len();
        let (candidate, clean_info) = if all_in_place && sentinel_origin.is_none() {
            let carriers = observed_carriers(&trial_spliced);
            let Ok(verified) = crate::profile::time("inline.splice_verify", || {
                trial_spliced.into_verified_carriers::<PreAbi>(table, carriers)
            }) else {
                return;
            };
            (verified, None)
        } else {
            if run_pre_clean_splice_verify()
                && crate::profile::time("inline.splice_verify", || {
                    trial_spliced
                        .verify_carriers(table, observed_carriers(&trial_spliced))
                        .is_err()
                })
            {
                return;
            }
            let scope = probe.dce.scope_for_probe(batch_facts);
            let Ok(cleaned) = crate::profile::time("inline.clean_candidate", || {
                clean_candidate_scoped(
                    trial_spliced,
                    table,
                    sentinel_origin,
                    scope,
                    probe.dce.fresh_cache_for(table),
                    self.dce_workspace,
                )
            }) else {
                return;
            };
            (cleaned.verified, Some((scope, cleaned.dce)))
        };
        state.probes = state.probes.saturating_add(1);
        let Some((after, refs)) = crate::profile::time("inline.measure", || {
            self.measure_with_pool(state.caller, &candidate, &trial_meta)
        }) else {
            if let Some((scope, outcome)) = clean_info {
                probe.dce.observe_probe(scope, outcome, false, batch_facts);
            }
            return;
        };
        let removed: u64 = sole_callees
            .iter()
            .filter(|(callee, _)| !refs.contains(*callee))
            .map(|(_, bytes)| *bytes)
            .sum();
        let delta = after as i64 - current_bytes as i64;
        let net = delta.saturating_sub(removed.min(i64::MAX as u64) as i64);
        if net <= 0
            && after <= state.limit
            && after <= current_bytes.saturating_add(sum_callee_bytes)
        {
            if let Some(ticket) = self.cost.try_batch_ticket(0, true, true) {
                if let Some((scope, outcome)) = clean_info {
                    probe.dce.observe_probe(scope, outcome, true, batch_facts);
                }
                for &idx in &batch {
                    processed[idx] = true;
                }
                self.commit_ticket(state, ticket);
                self.stats.cross_object_applied += cross_count;
                let next_current = if clean_info.is_some() && need_uncleaned_current {
                    let replay_table = &self.backend.caller_interns(&trial_meta).types;
                    Some(replay_prepared_ops(
                        state,
                        prepared_ops,
                        replay_table,
                        &probe.analysis,
                    ))
                } else {
                    None
                };
                state.record_accepted(AcceptedUpdate {
                    current: next_current,
                    current_blocks,
                    func: candidate,
                    metadata: trial_meta,
                    bytes: after,
                    refs,
                    sites_applied: batch.len() as u32,
                    used_pool_interns: batch_used_pool,
                    inlined_non_leaf: any_non_leaf,
                    trivial_leaf_only: all_in_place,
                });
                return;
            }
        }
        if let Some((scope, outcome)) = clean_info {
            probe.dce.observe_probe(scope, outcome, false, batch_facts);
        }
    }

    /// Under `ReleaseSpeed`, commits all cap- and budget-exempt `speed_tiny_exempt` sites in
    /// `slice_order` in one shot (bisecting only on rare verification failures), respecting
    /// same-block descending `op` ordering. Returns the blocks deferred by bisection.
    fn try_speed_exempt_batch(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &mut CallerProbeCx,
        sites: &[Site],
        slice_order: &[usize],
        processed: &mut [bool],
        lookup: SiteLookup<'_, 'm>,
    ) -> Vec<bool> {
        let mut deferred_blocks = vec![false; state.looping.len()];
        if state.probe_budget_exhausted() {
            return deferred_blocks;
        }
        let caller_recursive = self.recursive.contains(state.caller);
        let exempt_headroom = state.speed_exempt_limit().saturating_sub(state.bytes());
        if exempt_headroom == 0 {
            return deferred_blocks;
        }
        let mut exempt: Vec<usize> = Vec::new();
        let mut blocked_blocks = vec![false; state.looping.len()];
        let mut est_bytes = 0u64;
        let mut batch_all_non_loop_tiny = true;
        for &idx in slice_order {
            if processed[idx] {
                continue;
            }
            let site = &sites[idx];
            let in_loop = state.is_looping(site.block);
            let cb = self.size_of(lookup, &site.callee).unwrap_or(u64::MAX);
            let non_loop_budget_ok = in_loop
                || caller_recursive
                || state.bytes().saturating_add(est_bytes).saturating_add(cb)
                    <= SPEED_NON_LOOP_GROWTH_CAP
                || (batch_all_non_loop_tiny && cb <= SPEED_NON_LOOP_TINY_DELTA as u64)
                || est_bytes.saturating_add(cb) <= SPEED_NON_LOOP_TINY_DELTA as u64;
            let is_small_sole = state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP
                && cb <= 512
                && (self.config.sole_referrer)(&site.callee, state.caller);
            let ok_exempt = !site.host_boundary
                && !self.recursive.contains(&site.callee)
                && !blocked_blocks[site.block.0 as usize]
                && non_loop_budget_ok
                && lookup.func(&site.callee).is_some_and(|cf| {
                    let cold_div_blocked = state.bytes().saturating_add(est_bytes)
                        > SPEED_COLD_DIVERGING_CALLER_CAP
                        && Self::site_is_cold_diverging(state, site, cf);
                    !cold_div_blocked
                        && (is_small_sole || is_speed_tiny_exempt(cf, cb, trivial_pure_leaf(cf)))
                });
            if ok_exempt && est_bytes.saturating_add(cb) <= exempt_headroom {
                if !in_loop && cb > SPEED_NON_LOOP_TINY_DELTA as u64 {
                    batch_all_non_loop_tiny = false;
                }
                est_bytes = est_bytes.saturating_add(cb);
                exempt.push(idx);
            } else {
                blocked_blocks[site.block.0 as usize] = true;
            }
        }
        if exempt.len() >= 2 {
            self.apply_speed_exempt_bisect(
                state,
                probe,
                sites,
                &exempt,
                processed,
                &mut deferred_blocks,
                lookup,
            );
        }
        deferred_blocks
    }

    /// Under `ReleaseSpeed`, packs `speed_budget_free` hot-loop leaf sites (`in_loop &&
    /// callee_is_leaf && callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT`) into headroom-bounded
    /// chunks against `state.limit.max(SPEED_HOT_LOOP_CALLER_CAP)` and commits each chunk in one
    /// probe (bisecting on overflow/failure).
    #[expect(
        clippy::too_many_arguments,
        reason = "hot-loop batching threads caller state, analysis, sites, processed mask, and deferred blocks"
    )]
    fn try_speed_hot_loop_leaf_batches(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &mut CallerProbeCx,
        sites: &[Site],
        hot_order: &[usize],
        processed: &mut [bool],
        deferred_blocks: &mut [bool],
        lookup: SiteLookup<'_, 'm>,
    ) {
        if state.probe_budget_exhausted() {
            return;
        }
        let max_hot_limit = state.limit.max(SPEED_HOT_LOOP_CALLER_CAP);
        if state.bytes() >= max_hot_limit {
            return;
        }
        let mut hot_leaves: Vec<usize> = Vec::new();
        {
            let mut blocked_blocks = deferred_blocks.to_vec();
            for &idx in hot_order {
                if processed[idx] {
                    continue;
                }
                let site = &sites[idx];
                let cb = self.size_of(lookup, &site.callee).unwrap_or(u64::MAX);
                let ok_hot_leaf = !site.host_boundary
                    && !self.recursive.contains(&site.callee)
                    && !blocked_blocks[site.block.0 as usize]
                    && lookup.func(&site.callee).is_some_and(|cf| {
                        !callee_always_diverges(cf)
                            && is_speed_hot_loop_callee(
                                cf,
                                cb,
                                self.callee_has_multi_ret(lookup, &site.callee, cf),
                                site_conditional_in_loop(state.current(), site.block, true, cf),
                            )
                    })
                    && !self.site_is_repr_sole_exempt(state, site, lookup);
                if ok_hot_leaf {
                    hot_leaves.push(idx);
                } else {
                    blocked_blocks[site.block.0 as usize] = true;
                }
            }
        }
        if hot_leaves.len() < 2 {
            return;
        }
        let mut cursor = 0usize;
        while cursor < hot_leaves.len() {
            if state.probe_budget_exhausted() {
                break;
            }
            let headroom = max_hot_limit.saturating_sub(state.bytes());
            if headroom == 0 {
                break;
            }
            if deferred_blocks[sites[hot_leaves[cursor]].block.0 as usize] {
                cursor += 1;
                continue;
            }
            let mut end = cursor;
            let mut est = 0u64;
            while end < hot_leaves.len() && end - cursor < 64 {
                let s = &sites[hot_leaves[end]];
                if deferred_blocks[s.block.0 as usize] {
                    break;
                }
                let cb = self.size_of(lookup, &s.callee).unwrap_or(u64::MAX);
                if end > cursor
                    && sites[hot_leaves[end - 1]].block != s.block
                    && est.saturating_add(cb) > headroom
                {
                    break;
                }
                est = est.saturating_add(cb);
                end += 1;
            }
            let slice = &hot_leaves[cursor..end];
            if slice.len() >= 2 {
                self.apply_speed_hot_leaf_bisect(
                    state,
                    probe,
                    sites,
                    slice,
                    processed,
                    deferred_blocks,
                    lookup,
                );
            } else {
                for &idx in slice {
                    deferred_blocks[sites[idx].block.0 as usize] = true;
                }
            }
            cursor = end.max(cursor + 1);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "recursive bisection threads caller state, analysis, sites, processed mask, and deferred blocks"
    )]
    fn apply_speed_hot_leaf_bisect(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &mut CallerProbeCx,
        sites: &[Site],
        slice: &[usize],
        processed: &mut [bool],
        deferred_blocks: &mut [bool],
        lookup: SiteLookup<'_, 'm>,
    ) {
        if slice.len() < 2
            || state.probe_budget_exhausted()
            || slice
                .iter()
                .any(|&idx| deferred_blocks[sites[idx].block.0 as usize])
        {
            for &idx in slice {
                deferred_blocks[sites[idx].block.0 as usize] = true;
            }
            return;
        }
        if matches!(
            self.try_commit_speed_slice(state, probe, sites, slice, processed, lookup, false),
            SpeedBatchOutcome::Committed
        ) {
            return;
        }
        if slice.len() < 4 || state.probe_budget_exhausted() {
            for &idx in slice {
                deferred_blocks[sites[idx].block.0 as usize] = true;
            }
            return;
        }
        let mid = split_slice_mid(sites, slice);
        self.apply_speed_hot_leaf_bisect(
            state,
            probe,
            sites,
            &slice[..mid],
            processed,
            deferred_blocks,
            lookup,
        );
        self.apply_speed_hot_leaf_bisect(
            state,
            probe,
            sites,
            &slice[mid..],
            processed,
            deferred_blocks,
            lookup,
        );
    }

    /// Under `ReleaseSpeed`, batches cold sites in callers with `>= 2` cold sites: first commits
    /// all cap-exempt tiny leaf sites in one shot (bisecting only on rare verification failures),
    /// then packs non-exempt cold sites into headroom-bounded chunks and stops re-lowering once
    /// the caller's hard size cap is saturated.
    fn try_speed_cold_batches(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &mut CallerProbeCx,
        sites: &[Site],
        cold_order: &[usize],
        processed: &mut [bool],
        lookup: SiteLookup<'_, 'm>,
    ) {
        // Phase 1: commit all cold `speed_tiny_exempt` sites (no caller-cap or global-budget
        // limit), respecting same-block descending `op` ordering.
        let mut deferred_blocks =
            self.try_speed_exempt_batch(state, probe, sites, cold_order, processed, lookup);

        // Phase 2: pack remaining cold non-exempt sites into headroom-bounded chunks against the
        // exact upper bound on `size_limit` for any cold non-exempt site in `evaluate_site`.
        let mut cold_capped: Vec<usize> = Vec::new();
        {
            let mut blocked_blocks = deferred_blocks.clone();
            for &idx in cold_order {
                if processed[idx] {
                    continue;
                }
                let site = &sites[idx];
                let Some(callee_func) = lookup.func(&site.callee) else {
                    blocked_blocks[site.block.0 as usize] = true;
                    continue;
                };
                if site.host_boundary
                    || self.recursive.contains(&site.callee)
                    || blocked_blocks[site.block.0 as usize]
                    || (state.bytes() > SPEED_COLD_DIVERGING_CALLER_CAP
                        && Self::site_is_cold_diverging(state, site, callee_func))
                {
                    blocked_blocks[site.block.0 as usize] = true;
                    continue;
                }
                cold_capped.push(idx);
            }
        }
        if cold_capped.len() < 2 {
            return;
        }
        let caller_recursive = self.recursive.contains(state.caller);
        let max_cold_limit = state.limit.max(SPEED_HOT_LOOP_CALLER_CAP);
        let mut cursor = 0usize;
        let mut cap_saturated = state.bytes() > max_cold_limit.saturating_add(512);
        while cursor < cold_capped.len() {
            if state.probe_budget_exhausted() {
                for &idx in &cold_capped[cursor..] {
                    if self.site_is_repr_sole_exempt(state, &sites[idx], lookup) {
                        continue;
                    }
                    processed[idx] = true;
                    self.stats.declined_budget += 1;
                    self.stats.decline(InlineDecline::CostRejected);
                }
                break;
            }
            let headroom = max_cold_limit.saturating_sub(state.bytes());
            if cap_saturated {
                let idx = cold_capped[cursor];
                let cb = self.size_of(lookup, &sites[idx].callee).unwrap_or(u64::MAX);
                let is_sole = (self.config.sole_referrer)(&sites[idx].callee, state.caller);
                let is_small_sole =
                    state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP && cb <= 512 && is_sole;
                let is_shrink_candidate = state.bytes() <= SIZE_CALLER_CAP
                    && (is_sole || cb <= SPEED_SHARED_CALLEE_FOOTPRINT);
                let is_repr_sole = self.site_is_repr_sole_exempt(state, &sites[idx], lookup);
                if !is_small_sole
                    && !is_shrink_candidate
                    && !is_repr_sole
                    && cb > headroom.saturating_add(128)
                {
                    processed[idx] = true;
                    self.stats.declined_budget += 1;
                    self.stats.decline(InlineDecline::CostRejected);
                } else {
                    deferred_blocks[sites[idx].block.0 as usize] = true;
                }
                cursor += 1;
                continue;
            }
            if deferred_blocks[sites[cold_capped[cursor]].block.0 as usize] {
                cursor += 1;
                continue;
            }
            let first_cb = self
                .size_of(lookup, &sites[cold_capped[cursor]].callee)
                .unwrap_or(u64::MAX);
            if headroom == 0 || first_cb > headroom.saturating_add(128) {
                let mut end = cursor;
                while end < cold_capped.len() && end - cursor < 32 {
                    let s = &sites[cold_capped[end]];
                    let cb = self.size_of(lookup, &s.callee).unwrap_or(u64::MAX);
                    let is_sole = (self.config.sole_referrer)(&s.callee, state.caller);
                    let is_small_sole =
                        state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP && cb <= 512 && is_sole;
                    let is_shrink_candidate = state.bytes() <= SIZE_CALLER_CAP
                        && (is_sole || cb <= SPEED_SHARED_CALLEE_FOOTPRINT);
                    let is_repr_sole = self.site_is_repr_sole_exempt(state, s, lookup);
                    if deferred_blocks[s.block.0 as usize]
                        || is_small_sole
                        || is_shrink_candidate
                        || is_repr_sole
                        || cb <= headroom.saturating_add(128)
                    {
                        break;
                    }
                    end += 1;
                }
                let slice = &cold_capped[cursor..end];
                if slice.len() >= 4 {
                    match self.try_commit_speed_slice(
                        state, probe, sites, slice, processed, lookup, false,
                    ) {
                        SpeedBatchOutcome::Committed => {}
                        SpeedBatchOutcome::CapOverflow => {
                            cap_saturated = true;
                            for &idx in slice {
                                processed[idx] = true;
                                self.stats.declined_budget += 1;
                                self.stats.decline(InlineDecline::CostRejected);
                            }
                        }
                        SpeedBatchOutcome::Failed => {
                            for &idx in slice {
                                deferred_blocks[sites[idx].block.0 as usize] = true;
                            }
                        }
                    }
                } else {
                    for &idx in slice {
                        deferred_blocks[sites[idx].block.0 as usize] = true;
                    }
                }
                cursor = end.max(cursor + 1);
                continue;
            }

            // Pack a chunk whose estimated callee bytes fit within `batch_headroom`, keeping
            // same-block sites together so a failed prefix never leaves an earlier op unprocessed.
            // Above `SPEED_NON_LOOP_GROWTH_CAP`, pack consecutive tiny (`<= 128 B`) callees up to
            // `headroom` instead of splitting every 128 B into a separate probe.
            let tiny_above_non_loop = !caller_recursive
                && state.bytes() > SPEED_NON_LOOP_GROWTH_CAP
                && first_cb <= SPEED_NON_LOOP_TINY_DELTA as u64;
            let batch_headroom = if caller_recursive || tiny_above_non_loop {
                headroom
            } else {
                SPEED_NON_LOOP_GROWTH_CAP
                    .saturating_sub(state.bytes())
                    .max(SPEED_NON_LOOP_TINY_DELTA as u64)
                    .min(headroom)
            };
            let mut end = cursor;
            let mut est = 0u64;
            while end < cold_capped.len() && end - cursor < 64 {
                let s = &sites[cold_capped[end]];
                if deferred_blocks[s.block.0 as usize] {
                    break;
                }
                let cb = self.size_of(lookup, &s.callee).unwrap_or(u64::MAX);
                if tiny_above_non_loop && cb > SPEED_NON_LOOP_TINY_DELTA as u64 {
                    break;
                }
                if end > cursor
                    && sites[cold_capped[end - 1]].block != s.block
                    && est.saturating_add(cb) > batch_headroom
                {
                    break;
                }
                est = est.saturating_add(cb);
                end += 1;
            }
            let slice = &cold_capped[cursor..end];
            if slice.len() >= 2 {
                self.apply_speed_capped_bisect(
                    state,
                    probe,
                    sites,
                    slice,
                    processed,
                    &mut deferred_blocks,
                    &mut cap_saturated,
                    max_cold_limit,
                    lookup,
                );
            } else {
                for &idx in slice {
                    deferred_blocks[sites[idx].block.0 as usize] = true;
                }
            }
            cursor = end.max(cursor + 1);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "recursive bisection threads caller state, analysis, sites, processed mask, and deferred blocks"
    )]
    fn apply_speed_exempt_bisect(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &mut CallerProbeCx,
        sites: &[Site],
        slice: &[usize],
        processed: &mut [bool],
        deferred_blocks: &mut [bool],
        lookup: SiteLookup<'_, 'm>,
    ) {
        if slice.len() < 2
            || state.probe_budget_exhausted()
            || slice
                .iter()
                .any(|&idx| deferred_blocks[sites[idx].block.0 as usize])
        {
            for &idx in slice {
                deferred_blocks[sites[idx].block.0 as usize] = true;
            }
            return;
        }
        if matches!(
            self.try_commit_speed_slice(state, probe, sites, slice, processed, lookup, true),
            SpeedBatchOutcome::Committed
        ) {
            return;
        }
        if slice.len() < 4 || state.probe_budget_exhausted() {
            for &idx in slice {
                deferred_blocks[sites[idx].block.0 as usize] = true;
            }
            return;
        }
        let mid = split_slice_mid(sites, slice);
        self.apply_speed_exempt_bisect(
            state,
            probe,
            sites,
            &slice[..mid],
            processed,
            deferred_blocks,
            lookup,
        );
        self.apply_speed_exempt_bisect(
            state,
            probe,
            sites,
            &slice[mid..],
            processed,
            deferred_blocks,
            lookup,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "recursive bisection shares mutable caller state, analysis, processed mask, and cap saturation flag"
    )]
    fn apply_speed_capped_bisect(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &mut CallerProbeCx,
        sites: &[Site],
        slice: &[usize],
        processed: &mut [bool],
        deferred_blocks: &mut [bool],
        cap_saturated: &mut bool,
        max_cold_limit: u64,
        lookup: SiteLookup<'_, 'm>,
    ) {
        if slice.len() < 2
            || state.probe_budget_exhausted()
            || slice
                .iter()
                .any(|&idx| deferred_blocks[sites[idx].block.0 as usize])
        {
            for &idx in slice {
                deferred_blocks[sites[idx].block.0 as usize] = true;
            }
            return;
        }
        match self.try_commit_speed_slice(state, probe, sites, slice, processed, lookup, false) {
            SpeedBatchOutcome::Committed => return,
            SpeedBatchOutcome::CapOverflow => {
                let headroom = max_cold_limit.saturating_sub(state.bytes());
                if slice.iter().all(|&idx| {
                    let cb = self.size_of(lookup, &sites[idx].callee).unwrap_or(u64::MAX);
                    let is_small_sole = state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP
                        && cb <= 512
                        && (self.config.sole_referrer)(&sites[idx].callee, state.caller);
                    let is_repr_sole = self.site_is_repr_sole_exempt(state, &sites[idx], lookup);
                    !is_small_sole && !is_repr_sole && cb > headroom.saturating_add(128)
                }) {
                    *cap_saturated = true;
                    for &idx in slice {
                        processed[idx] = true;
                        self.stats.declined_budget += 1;
                        self.stats.decline(InlineDecline::CostRejected);
                    }
                    return;
                }
            }
            SpeedBatchOutcome::Failed => {}
        }
        if slice.len() < 4 || state.probe_budget_exhausted() {
            for &idx in slice {
                deferred_blocks[sites[idx].block.0 as usize] = true;
            }
            return;
        }
        let mid = split_slice_mid(sites, slice);
        self.apply_speed_capped_bisect(
            state,
            probe,
            sites,
            &slice[..mid],
            processed,
            deferred_blocks,
            cap_saturated,
            max_cold_limit,
            lookup,
        );
        self.apply_speed_capped_bisect(
            state,
            probe,
            sites,
            &slice[mid..],
            processed,
            deferred_blocks,
            cap_saturated,
            max_cold_limit,
            lookup,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "atomic speed batch splice, clean, measure, and commit"
    )]
    fn try_commit_speed_slice(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &mut CallerProbeCx,
        sites: &[Site],
        slice: &[usize],
        processed: &mut [bool],
        lookup: SiteLookup<'_, 'm>,
        all_exempt: bool,
    ) -> SpeedBatchOutcome {
        let caller_uk = state.metadata().universe_key();
        let caller_universe = state.metadata().universe;
        let current_bytes = state.bytes();
        let mut trial_spliced = state.current().clone();
        let mut trial_meta = state.metadata().clone();
        let mut sentinel_origin: Option<OriginId> = None;
        let mut batch_used_pool = state.used_pool_interns();
        let mut sum_effective: u64 = 0;
        let caller_recursive = self.recursive.contains(state.caller);
        let mut non_loop_count: u64 = 0;
        let mut all_non_loop_tiny = true;
        let mut all_tiny_leaf = true;
        let mut all_budget_free = true;
        let mut all_sole = true;
        let mut any_non_leaf = false;
        let mut all_in_place = !state.has_uncleaned_non_trivial_splice;
        let mut cross_count = 0u32;
        let mut sole_callees: BTreeMap<JsName, u64> = BTreeMap::new();
        let need_uncleaned_current = processed.iter().filter(|&&done| !done).count() > slice.len();
        let mut prepared_ops: Vec<(RBlockId, usize, Func, bool)> = if need_uncleaned_current {
            Vec::with_capacity(slice.len())
        } else {
            Vec::new()
        };
        let mut batch_facts = SplicedDceFacts::default();

        for &idx in slice {
            let site = &sites[idx];
            let in_loop = state.is_looping(site.block);
            let Some(callee_func) = lookup.func(&site.callee) else {
                return SpeedBatchOutcome::Failed;
            };
            if self.cost.is_speed()
                && current_bytes > SPEED_COLD_DIVERGING_CALLER_CAP
                && Self::site_is_cold_diverging(state, site, callee_func)
            {
                return SpeedBatchOutcome::Failed;
            }
            let Some(provider) = lookup.metadata(&site.callee) else {
                return SpeedBatchOutcome::Failed;
            };
            let callee_bytes = self.size_of(lookup, &site.callee).unwrap_or(u64::MAX);
            if !in_loop {
                non_loop_count += 1;
                all_non_loop_tiny &= callee_bytes <= SPEED_NON_LOOP_TINY_DELTA as u64;
            }
            let is_sole = (self.config.sole_referrer)(&site.callee, state.caller);
            if is_sole {
                sole_callees
                    .entry(site.callee.clone())
                    .or_insert(callee_bytes);
            }
            all_sole &= is_sole && callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT;
            let callee_is_leaf = callee_is_inline_leaf(callee_func);
            any_non_leaf |= !callee_is_leaf;
            let trivial_leaf = trivial_pure_leaf(callee_func);
            let speed_tiny_exempt = is_speed_tiny_exempt(callee_func, callee_bytes, trivial_leaf);
            let callee_has_multi_ret = self.callee_has_multi_ret(lookup, &site.callee, callee_func);
            let site_in_loop = state.is_looping(site.block);
            let conditional_in_loop =
                site_conditional_in_loop(state.current(), site.block, site_in_loop, callee_func);
            let speed_hot_loop = site_in_loop
                && is_speed_hot_loop_callee(
                    callee_func,
                    callee_bytes,
                    callee_has_multi_ret,
                    conditional_in_loop,
                );
            let speed_tiny_leaf = speed_tiny_exempt
                || (callee_is_leaf
                    && (callee_bytes <= 180
                        || ((callee_func.sig.abi.inline.wants_inline() || site.has_track_caller)
                            && callee_bytes <= 384)));
            all_tiny_leaf &= speed_tiny_leaf;
            all_budget_free &= speed_tiny_leaf || speed_hot_loop;
            sum_effective = sum_effective.saturating_add(callee_bytes.saturating_add(96));

            let Some(call_op) = trial_spliced.blocks[site.block].op(site.op) else {
                return SpeedBatchOutcome::Failed;
            };
            let origin = call_op.origin;
            let (site_args_len, site_track_caller) = match &call_op.kind {
                OpKind::Call {
                    args, track_caller, ..
                } => (args.len(), *track_caller),
                _ => return SpeedBatchOutcome::Failed,
            };
            let site_abi = CallSiteAbi {
                args_len: site_args_len,
                caller_caller_location: trial_spliced.sig.abi.caller_location,
                track_caller: site_track_caller,
            };
            let cache_callee = slice.len() >= 2 || self.multi_site_callees.contains(&site.callee);
            let Ok((prepared, site_sentinel, site_cross)) =
                crate::profile::time("inline.prepare_callee", || {
                    self.prepare_callee_for_site(
                        &mut trial_meta,
                        &site.callee,
                        provider,
                        lookup.universe_key(&site.callee),
                        lookup.delta(&site.callee),
                        callee_func,
                        origin,
                        site_abi,
                        cache_callee,
                    )
                })
            else {
                return SpeedBatchOutcome::Failed;
            };
            batch_used_pool |= site_cross || self.committed_universes.contains(&caller_uk);
            cross_count += u32::from(Self::is_cross_object(
                caller_universe,
                lookup,
                &site.callee,
                provider,
            ));
            if sentinel_origin.is_none() {
                sentinel_origin = site_sentinel;
            }
            let site_table = &self.backend.caller_interns(&trial_meta).types;
            if site_sentinel.is_none()
                && try_inline_leaf_in_place(
                    &mut trial_spliced,
                    site.block,
                    site.op,
                    &prepared,
                    site_table,
                    &probe.analysis,
                )
            {
                if need_uncleaned_current {
                    prepared_ops.push((site.block, site.op, prepared, true));
                }
                continue;
            }
            if !splice_boundary_compatible(
                &trial_spliced,
                site.block,
                site.op,
                &prepared,
                site_table,
            ) {
                return SpeedBatchOutcome::Failed;
            }
            all_in_place = false;
            batch_facts.merge(SplicedDceFacts::of_callee(&prepared));
            if need_uncleaned_current {
                splice(&mut trial_spliced, site.block, site.op, &prepared);
                prepared_ops.push((site.block, site.op, prepared, false));
            } else {
                splice_owned(&mut trial_spliced, site.block, site.op, prepared);
            }
        }

        let max_growth_bound = current_bytes.saturating_add(sum_effective);
        let base_size_limit = if all_exempt {
            state
                .limit
                .max(SPEED_HOT_LOOP_CALLER_CAP)
                .max(max_growth_bound)
                .min(state.speed_exempt_limit())
        } else if all_budget_free {
            state.limit.max(SPEED_HOT_LOOP_CALLER_CAP)
        } else if all_sole {
            state.limit.max(SPEED_CALLER_CAP)
        } else {
            state.limit
        };

        let table = &self.backend.caller_interns(&trial_meta).types;
        let current_blocks = trial_spliced.blocks.len();
        let (candidate, clean_info) = if all_in_place && sentinel_origin.is_none() {
            let carriers = observed_carriers(&trial_spliced);
            let Ok(verified) = crate::profile::time("inline.splice_verify", || {
                trial_spliced.into_verified_carriers::<PreAbi>(table, carriers)
            }) else {
                return SpeedBatchOutcome::Failed;
            };
            (verified, None)
        } else {
            if run_pre_clean_splice_verify()
                && crate::profile::time("inline.splice_verify", || {
                    trial_spliced
                        .verify_carriers(table, observed_carriers(&trial_spliced))
                        .is_err()
                })
            {
                return SpeedBatchOutcome::Failed;
            }
            let scope = probe.dce.scope_for_probe(batch_facts);
            let Ok(cleaned) = crate::profile::time("inline.clean_candidate", || {
                clean_candidate_scoped(
                    trial_spliced,
                    table,
                    sentinel_origin,
                    scope,
                    probe.dce.fresh_cache_for(table),
                    self.dce_workspace,
                )
            }) else {
                return SpeedBatchOutcome::Failed;
            };
            (cleaned.verified, Some((scope, cleaned.dce)))
        };
        state.probes = state.probes.saturating_add(1);
        let Some((after, refs)) = crate::profile::time("inline.measure", || {
            self.measure_with_pool(state.caller, &candidate, &trial_meta)
        }) else {
            if let Some((scope, outcome)) = clean_info {
                probe.dce.observe_probe(scope, outcome, false, batch_facts);
            }
            return SpeedBatchOutcome::Failed;
        };
        let removed: u64 = sole_callees
            .iter()
            .filter(|(callee, _)| !refs.contains(*callee))
            .map(|(_, bytes)| *bytes)
            .sum();
        let delta = after as i64 - current_bytes as i64;
        let net = delta.saturating_sub(removed.min(i64::MAX as u64) as i64);
        let size_limit = if !all_exempt && net <= 0 && (all_sole || after <= current_bytes) {
            base_size_limit.max(CostModel::shrink_caller_limit(
                state.limit,
                current_bytes,
                all_sole,
            ))
        } else {
            base_size_limit
        };
        let charge = net.max(0);
        let tiny_batch_delta = if all_non_loop_tiny {
            (non_loop_count as i64).saturating_mul(SPEED_NON_LOOP_TINY_DELTA)
        } else {
            SPEED_NON_LOOP_TINY_DELTA
        };
        let non_loop_growth_capped = non_loop_count > 0
            && !caller_recursive
            && delta > tiny_batch_delta
            && after > SPEED_NON_LOOP_GROWTH_CAP;
        let ticket = self
            .cost
            .try_batch_ticket(charge, all_tiny_leaf, all_budget_free);
        let rej_delta = (self.cost.growth - state.start_growth) + charge;
        if ticket.is_none() {
            self.stats.hit_program_budget = true;
            state.record_rejected_budget_delta(rej_delta);
        } else if !all_budget_free
            && (non_loop_growth_capped || after > size_limit || after > max_growth_bound)
        {
            state.record_rejected_budget_delta(rej_delta);
        }
        if !non_loop_growth_capped && after <= size_limit && after <= max_growth_bound {
            if let Some(ticket) = ticket {
                if let Some((scope, outcome)) = clean_info {
                    probe.dce.observe_probe(scope, outcome, true, batch_facts);
                }
                let count = slice.len() as u32;
                for &idx in slice {
                    processed[idx] = true;
                }
                self.commit_ticket(state, ticket);
                self.stats.cross_object_applied += cross_count;
                let next_current = if clean_info.is_some() && need_uncleaned_current {
                    let replay_table = &self.backend.caller_interns(&trial_meta).types;
                    Some(replay_prepared_ops(
                        state,
                        prepared_ops,
                        replay_table,
                        &probe.analysis,
                    ))
                } else {
                    None
                };
                state.record_accepted(AcceptedUpdate {
                    current: next_current,
                    current_blocks,
                    func: candidate,
                    metadata: trial_meta,
                    bytes: after,
                    refs,
                    sites_applied: count,
                    used_pool_interns: batch_used_pool,
                    inlined_non_leaf: any_non_leaf,
                    trivial_leaf_only: all_in_place,
                });
                return SpeedBatchOutcome::Committed;
            }
        }
        if let Some((scope, outcome)) = clean_info {
            probe.dce.observe_probe(scope, outcome, false, batch_facts);
        }
        let max_cold_limit = state.limit.max(SPEED_HOT_LOOP_CALLER_CAP);
        if !all_exempt && after > max_cold_limit && after > current_bytes {
            SpeedBatchOutcome::CapOverflow
        } else {
            SpeedBatchOutcome::Failed
        }
    }

    /// Attempts atomic same-callee batch splicing when `remaining_order[0]` is part of a multi-site
    /// group calling the same non-recursive, non-host-boundary callee with no same-block ordering
    /// hazard. Returns `true` when `remaining_order[0]` was fully handled (committed or fast-declined).
    #[expect(
        clippy::too_many_arguments,
        reason = "atomic batch collect, pre-check, splice, clean, measure, cost-check, and fast-decline"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "atomic batch collect, pre-check, splice, clean, measure, cost-check, and fast-decline"
    )]
    fn try_same_callee_batch_at(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &mut CallerProbeCx,
        sites: &[Site],
        criteria: &[Option<Criterion>],
        remaining_order: &[usize],
        batch_cx: SameCalleeBatchCx<'_>,
        lookup: SiteLookup<'_, 'm>,
    ) -> bool {
        let SameCalleeBatchCx {
            processed,
            failed_callees: batch_failed_callees,
            sole_full_batch_tried,
            pre_blocked_blocks,
        } = batch_cx;
        let first_idx = remaining_order[0];
        let first = &sites[first_idx];
        if first.host_boundary
            || self.recursive.contains(&first.callee)
            || batch_failed_callees.contains(&first.callee)
            || pre_blocked_blocks
                .get(first.block.0 as usize)
                .copied()
                .unwrap_or(false)
        {
            return false;
        }
        let callee = &first.callee;
        let is_sole = (self.config.sole_referrer)(callee, state.caller);
        let first_in_loop = state.is_looping(first.block);
        let mut blocked_blocks = vec![false; state.looping.len()];
        if !pre_blocked_blocks.is_empty() {
            blocked_blocks[..pre_blocked_blocks.len()].copy_from_slice(pre_blocked_blocks);
        }
        let mut batch_indices: Vec<usize> = Vec::new();
        for &idx in remaining_order {
            if processed[idx] {
                continue;
            }
            let s = &sites[idx];
            let s_in_loop = state.is_looping(s.block);
            if s.callee != *callee || s.host_boundary || s_in_loop != first_in_loop {
                blocked_blocks[s.block.0 as usize] = true;
                continue;
            }
            if blocked_blocks[s.block.0 as usize] {
                continue;
            }
            batch_indices.push(idx);
        }
        let min_batch = if is_sole { 2 } else { 3 };
        if batch_indices.len() < min_batch {
            return false;
        }
        let Some(callee_func) = lookup.func(callee) else {
            return false;
        };
        let Some(provider) = lookup.metadata(callee) else {
            return false;
        };
        let callee_bytes = self.size_of(lookup, callee).unwrap_or(u64::MAX);
        let trivial_leaf = trivial_pure_leaf(callee_func);
        let all_cold_diverging = callee_always_diverges(callee_func)
            || batch_indices
                .iter()
                .all(|&idx| state.is_cold_diverging(sites[idx].block));
        // Fast pre-splice cap and probe-budget check matching `evaluate_site`: reject the
        // entire same-callee batch in O(1) without cloning/lowering oversized callers.
        let all_track_caller = batch_indices.iter().all(|&idx| sites[idx].has_track_caller);
        let callee_has_multi_ret = self.callee_has_multi_ret(lookup, callee, callee_func);
        let all_conditional_in_loop = first_in_loop
            && callee_is_multi_loop(callee_func)
            && batch_indices
                .iter()
                .any(|&idx| is_conditional_loop_block(state.current(), sites[idx].block));
        let blocked_by_cap = self.site_blocked_by_cap(
            state,
            &SiteCapQuery {
                callee_func,
                callee_bytes,
                is_sole,
                in_loop: first_in_loop,
                has_track_caller: all_track_caller,
                trivial_leaf,
                repr_sole_exempt: false,
                cold_diverging: all_cold_diverging,
                callee_has_multi_ret,
            },
            all_conditional_in_loop,
        );
        let caller_recursive = self.recursive.contains(state.caller);
        let speed_facts = self.cost.speed_exempt_facts(&SpeedExemptQuery {
            callee_func,
            callee_bytes,
            is_sole,
            caller_recursive,
            in_loop: first_in_loop,
            conditional_in_loop: all_conditional_in_loop,
            has_track_caller: all_track_caller,
            trivial_leaf,
            repr_sole_exempt: false,
            callee_has_multi_ret,
            caller_bytes: state.bytes(),
        });
        let blocked_by_budget = self.cost.speed_budget_exceeded()
            && !speed_facts.speed_budget_free
            && !(first_in_loop && callee_bytes <= 560);
        let blocked_by_non_loop_cap = self.cost.is_speed()
            && !first_in_loop
            && !caller_recursive
            && state.bytes() > SPEED_NON_LOOP_GROWTH_CAP
            && callee_bytes != u64::MAX
            && callee_bytes > 384
            && !callee_func.sig.abi.caller_location
            && callee_func.cells.is_empty()
            && state.current().cells.is_empty()
            && !self
                .backend
                .caller_interns(state.metadata())
                .types
                .is_indirect(callee_func.sig.result)
            && batch_indices.iter().all(|&idx| {
                let s = &sites[idx];
                state.current().blocks[s.block].op(s.op).is_some_and(|op| {
                    op.result.is_some_and(|r| probe.analysis.is_used(r))
                        && matches!(
                            &op.kind,
                            OpKind::Call { args, .. } if !probe.analysis.any_foldable_or_dup(args)
                        )
                })
            });
        if blocked_by_cap
            || blocked_by_budget
            || blocked_by_non_loop_cap
            || (self.cost.is_speed()
                && all_conditional_in_loop
                && callee_bytes > SPEED_LOOP_CALLEE_FOOTPRINT)
            || state.probe_budget_exhausted()
        {
            if blocked_by_budget {
                let rej_delta = (self.cost.growth - state.start_growth) + MIN_SITE_CHARGE;
                state.record_rejected_budget_delta(rej_delta);
                self.stats.hit_program_budget = true;
            }
            for &idx in &batch_indices {
                processed[idx] = true;
                self.stats.declined_budget += 1;
                self.stats.decline(InlineDecline::CostRejected);
            }
            return true;
        }
        let caller_uk = state.metadata().universe_key();
        let caller_universe = state.metadata().universe;
        let current_bytes = state.bytes();
        let mut trial_spliced = state.current().clone();
        let mut trial_meta = state.metadata().clone();
        let mut sentinel_origin: Option<OriginId> = None;
        let mut batch_used_pool = state.used_pool_interns();
        let mut all_in_place = !state.has_uncleaned_non_trivial_splice;
        let need_uncleaned_current =
            processed.iter().filter(|&&done| !done).count() > batch_indices.len();
        let mut prepared_ops: Vec<(RBlockId, usize, Func, bool)> = if need_uncleaned_current {
            Vec::with_capacity(batch_indices.len())
        } else {
            Vec::new()
        };
        let mut batch_facts = SplicedDceFacts::default();
        for &idx in &batch_indices {
            let site = &sites[idx];
            let Some(call_op) = trial_spliced.blocks[site.block].op(site.op) else {
                batch_failed_callees.insert(callee.clone());
                return false;
            };
            let origin = call_op.origin;
            let (site_args_len, site_track_caller) = match &call_op.kind {
                OpKind::Call {
                    args, track_caller, ..
                } => (args.len(), *track_caller),
                _ => {
                    batch_failed_callees.insert(callee.clone());
                    return false;
                }
            };
            let site_abi = CallSiteAbi {
                args_len: site_args_len,
                caller_caller_location: trial_spliced.sig.abi.caller_location,
                track_caller: site_track_caller,
            };
            let Ok((prepared, site_sentinel, site_cross)) =
                crate::profile::time("inline.prepare_callee", || {
                    self.prepare_callee_for_site(
                        &mut trial_meta,
                        callee,
                        provider,
                        lookup.universe_key(callee),
                        lookup.delta(callee),
                        callee_func,
                        origin,
                        site_abi,
                        true,
                    )
                })
            else {
                batch_failed_callees.insert(callee.clone());
                return false;
            };
            batch_used_pool |= site_cross || self.committed_universes.contains(&caller_uk);
            if sentinel_origin.is_none() {
                sentinel_origin = site_sentinel;
            }
            let site_table = &self.backend.caller_interns(&trial_meta).types;
            if site_sentinel.is_none()
                && try_inline_leaf_in_place(
                    &mut trial_spliced,
                    site.block,
                    site.op,
                    &prepared,
                    site_table,
                    &probe.analysis,
                )
            {
                if need_uncleaned_current {
                    prepared_ops.push((site.block, site.op, prepared, true));
                }
                continue;
            }
            if !splice_boundary_compatible(
                &trial_spliced,
                site.block,
                site.op,
                &prepared,
                site_table,
            ) {
                batch_failed_callees.insert(callee.clone());
                return false;
            }
            all_in_place = false;
            batch_facts.merge(SplicedDceFacts::of_callee(&prepared));
            if need_uncleaned_current {
                splice(&mut trial_spliced, site.block, site.op, &prepared);
                prepared_ops.push((site.block, site.op, prepared, false));
            } else {
                splice_owned(&mut trial_spliced, site.block, site.op, prepared);
            }
        }
        let table = &self.backend.caller_interns(&trial_meta).types;
        let current_blocks = trial_spliced.blocks.len();
        let (candidate, clean_info) = if all_in_place && sentinel_origin.is_none() {
            let carriers = observed_carriers(&trial_spliced);
            let Ok(verified) = crate::profile::time("inline.splice_verify", || {
                trial_spliced.into_verified_carriers::<PreAbi>(table, carriers)
            }) else {
                batch_failed_callees.insert(callee.clone());
                return false;
            };
            (verified, None)
        } else {
            if run_pre_clean_splice_verify()
                && crate::profile::time("inline.splice_verify", || {
                    trial_spliced
                        .verify_carriers(table, observed_carriers(&trial_spliced))
                        .is_err()
                })
            {
                batch_failed_callees.insert(callee.clone());
                return false;
            }
            let scope = probe.dce.scope_for_probe(batch_facts);
            let Ok(cleaned) = crate::profile::time("inline.clean_candidate", || {
                clean_candidate_scoped(
                    trial_spliced,
                    table,
                    sentinel_origin,
                    scope,
                    probe.dce.fresh_cache_for(table),
                    self.dce_workspace,
                )
            }) else {
                batch_failed_callees.insert(callee.clone());
                return false;
            };
            (cleaned.verified, Some((scope, cleaned.dce)))
        };
        state.probes = state.probes.saturating_add(1);
        let Some((after, refs)) = crate::profile::time("inline.measure", || {
            self.measure_with_pool(state.caller, &candidate, &trial_meta)
        }) else {
            if let Some((scope, outcome)) = clean_info {
                probe.dce.observe_probe(scope, outcome, false, batch_facts);
            }
            batch_failed_callees.insert(callee.clone());
            return false;
        };
        let delta = after as i64 - current_bytes as i64;
        let removed = if is_sole && !refs.contains(callee) {
            callee_bytes
        } else {
            0
        };
        let net = delta.saturating_sub(removed.min(i64::MAX as u64) as i64);
        let k = batch_indices.len() as u64;
        let per_site_cap = if self.cost.is_speed() {
            callee_bytes.saturating_add(96)
        } else {
            callee_bytes
        };
        let max_growth_bound = current_bytes.saturating_add(k.saturating_mul(per_site_cap));
        let batch_ticket = if self.cost.is_speed() {
            let callee_is_leaf = callee_is_inline_leaf(callee_func);
            let all_track_caller = batch_indices.iter().all(|&idx| sites[idx].has_track_caller);
            let speed_tiny_exempt = is_speed_tiny_exempt(callee_func, callee_bytes, trivial_leaf);
            let speed_hot_loop = first_in_loop
                && is_speed_hot_loop_callee(
                    callee_func,
                    callee_bytes,
                    callee_has_multi_ret,
                    all_conditional_in_loop,
                );
            let speed_tiny_leaf = speed_tiny_exempt
                || (callee_is_leaf
                    && (callee_bytes <= 180
                        || ((callee_func.sig.abi.inline.wants_inline() || all_track_caller)
                            && callee_bytes <= 384)));
            let speed_budget_free = speed_hot_loop || speed_tiny_leaf;
            let shrink_cap = if net <= 0 && (is_sole || after <= current_bytes) {
                CostModel::shrink_caller_limit(state.limit, current_bytes, is_sole)
            } else {
                0
            };
            let size_limit = if speed_tiny_exempt {
                state
                    .limit
                    .max(SPEED_HOT_LOOP_CALLER_CAP)
                    .max(max_growth_bound)
            } else if speed_budget_free {
                state.limit.max(SPEED_HOT_LOOP_CALLER_CAP).max(shrink_cap)
            } else if net <= 0 && (is_sole || after <= current_bytes) {
                shrink_cap
            } else if is_sole && callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT {
                state.limit.max(SPEED_CALLER_CAP)
            } else {
                state.limit
            };
            let caller_recursive = self.recursive.contains(state.caller);
            let tiny_batch_delta = if callee_bytes <= SPEED_NON_LOOP_TINY_DELTA as u64 {
                (k as i64).saturating_mul(SPEED_NON_LOOP_TINY_DELTA)
            } else {
                SPEED_NON_LOOP_TINY_DELTA
            };
            let non_loop_growth_capped = !first_in_loop
                && !caller_recursive
                && delta > tiny_batch_delta
                && after > SPEED_NON_LOOP_GROWTH_CAP;
            let charge = net.max(0);
            let ticket = self
                .cost
                .try_batch_ticket(charge, speed_tiny_leaf, speed_budget_free);
            let rej_delta = (self.cost.growth - state.start_growth) + charge;
            if ticket.is_none() {
                self.stats.hit_program_budget = true;
                state.record_rejected_budget_delta(rej_delta);
            } else if !speed_budget_free
                && (non_loop_growth_capped || after > size_limit || after > max_growth_bound)
            {
                state.record_rejected_budget_delta(rej_delta);
            }
            if !non_loop_growth_capped && after <= size_limit && after <= max_growth_bound {
                ticket
            } else {
                None
            }
        } else {
            let size_limit = if trivial_leaf && after <= current_bytes {
                state.limit.max(current_bytes)
            } else if is_sole && net <= 0 {
                state.limit.max(16_384)
            } else {
                state.limit
            };
            if net <= 0 && after <= size_limit && after <= max_growth_bound {
                self.cost.try_batch_ticket(0, true, true)
            } else {
                None
            }
        };
        if let Some(ticket) = batch_ticket {
            if let Some((scope, outcome)) = clean_info {
                probe.dce.observe_probe(scope, outcome, true, batch_facts);
            }
            let count = batch_indices.len() as u32;
            let cross = count
                * u32::from(Self::is_cross_object(
                    caller_universe,
                    lookup,
                    callee,
                    provider,
                ));
            for &idx in &batch_indices {
                processed[idx] = true;
            }
            self.commit_ticket(state, ticket);
            self.stats.cross_object_applied += cross;
            let next_current = if clean_info.is_some() && need_uncleaned_current {
                let replay_table = &self.backend.caller_interns(&trial_meta).types;
                Some(replay_prepared_ops(
                    state,
                    prepared_ops,
                    replay_table,
                    &probe.analysis,
                ))
            } else {
                None
            };
            state.record_accepted(AcceptedUpdate {
                current: next_current,
                current_blocks,
                func: candidate,
                metadata: trial_meta,
                bytes: after,
                refs,
                sites_applied: count,
                used_pool_interns: batch_used_pool,
                inlined_non_leaf: !callee_is_inline_leaf(callee_func),
                trivial_leaf_only: all_in_place,
            });
            return true;
        }
        if let Some((scope, outcome)) = clean_info {
            probe.dce.observe_probe(scope, outcome, false, batch_facts);
        }

        // If this batch already evaluated ALL remaining references to a sole-caller callee and
        // violated `try_inline_sole_caller_batch`'s acceptance rule, skip re-probing it at the
        // end of `process_caller`.
        if is_sole
            && (net > 0
                || after > CostModel::shrink_caller_limit(state.limit, current_bytes, true)
                || after > current_bytes.saturating_add(callee_bytes)
                || (self.cost.is_speed()
                    && !first_in_loop
                    && !self.recursive.contains(state.caller)
                    && delta > SPEED_NON_LOOP_TINY_DELTA
                    && after > SPEED_NON_LOOP_GROWTH_CAP))
            && count_item_refs(
                state.current(),
                self.backend.caller_interns(state.metadata()),
                callee.as_str(),
            ) == batch_indices.len()
        {
            sole_full_batch_tried.insert(callee.clone());
        }

        // Batch grew: for large cold callers with many calls to a growing callee, probe one
        // representative site; if it also fails cost rejection, avoid re-lowering the entire
        // giant caller O(K) times.
        batch_failed_callees.insert(callee.clone());
        let allow_fast_decline = if self.cost.is_speed() {
            !first_in_loop
                && !is_speed_tiny_exempt(callee_func, callee_bytes, trivial_leaf)
                && batch_indices.len() >= 4
                && state.current_blocks >= 32
                && delta > 0
        } else {
            !is_sole
                && !first_in_loop
                && !trivial_leaf
                && callee_bytes > 36
                && batch_indices.len() >= 4
                && state.current_blocks >= 64
                && delta > 0
        };
        if allow_fast_decline {
            let before_applied = state.applied_here();
            processed[first_idx] = true;
            let criterion = criteria[first_idx].expect("batch head site qualified");
            let need_uncleaned_current = processed.iter().any(|&done| !done);
            if self.try_inline_site(
                state,
                probe,
                first,
                criterion,
                lookup,
                need_uncleaned_current,
            ) {
                sole_full_batch_tried.remove(callee);
            }
            if state.applied_here() == before_applied {
                for &idx in &batch_indices[1..] {
                    processed[idx] = true;
                    self.stats.declined_budget += 1;
                    self.stats.decline(InlineDecline::CostRejected);
                }
            }
            return true;
        }
        false
    }

    /// Whether `site` is a non-recursive, single-callsite (`call_count == 1`), sole-caller small
    /// leaf returning an indirect fixed-size scalar array or small scalar struct/tuple under
    /// `ReleaseSpeed`, eligible to bypass `SPEED_SMALL_SOLE_CALLER_CAP` up to
    /// [`SPEED_REPR_SOLE_CALLER_CAP`].
    pub(super) fn site_is_repr_sole_exempt(
        &self,
        state: &CallerState<'_, '_>,
        site: &Site,
        lookup: SiteLookup<'_, '_>,
    ) -> bool {
        if !self.cost.is_speed()
            || site.host_boundary
            || self.recursive.contains(&site.callee)
            || state.bytes() > SPEED_REPR_SOLE_CALLER_CAP
        {
            return false;
        }
        let callee_bytes = self.size_of(lookup, &site.callee).unwrap_or(u64::MAX);
        if callee_bytes > SPEED_REPR_SOLE_CALLEE_FOOTPRINT
            || !(self.config.sole_referrer)(&site.callee, state.caller)
        {
            return false;
        }
        let (Some(callee_func), Some(provider)) =
            (lookup.func(&site.callee), lookup.metadata(&site.callee))
        else {
            return false;
        };
        is_repr_unlocking_sole_leaf(
            callee_func,
            self.backend
                .callee_view(provider, lookup.delta(&site.callee))
                .base_types(),
        ) && count_item_refs(
            state.current(),
            self.backend.caller_interns(state.metadata()),
            site.callee.as_str(),
        ) == 1
    }

    fn callee_has_multi_ret(
        &self,
        lookup: SiteLookup<'_, '_>,
        callee: &JsName,
        callee_func: &Func,
    ) -> bool {
        self.cost.is_speed()
            && lookup.metadata(callee).is_some_and(|meta| {
                callee_has_flat_multi_return(
                    callee_func,
                    self.backend
                        .callee_view(meta, lookup.delta(callee))
                        .base_types(),
                )
            })
    }

    /// Upper bound on `size_limit` that [`CostModel::evaluate_site`] can grant for `q`, returning
    /// `None` when `q` is cap-exempt (`speed_tiny_exempt`, `small_sole_exempt`, or `repr_sole_exempt`).
    fn site_max_size_limit(
        &self,
        state: &CallerState<'_, '_>,
        q: &SiteCapQuery<'_>,
        conditional_in_loop: bool,
    ) -> Option<u64> {
        let speed = self.cost.is_speed();
        let current_bytes = state.bytes();
        let facts = self.cost.speed_exempt_facts(&SpeedExemptQuery {
            callee_func: q.callee_func,
            callee_bytes: q.callee_bytes,
            is_sole: q.is_sole,
            caller_recursive: self.recursive.contains(state.caller),
            in_loop: q.in_loop,
            conditional_in_loop,
            has_track_caller: q.has_track_caller,
            trivial_leaf: q.trivial_leaf,
            repr_sole_exempt: q.repr_sole_exempt,
            callee_has_multi_ret: q.callee_has_multi_ret,
            caller_bytes: current_bytes,
        });
        let cold_branch_multi_loop =
            q.in_loop && conditional_in_loop && callee_is_multi_loop(q.callee_func);
        let small_sole_exempt = speed
            && q.is_sole
            && !cold_branch_multi_loop
            && q.callee_bytes <= 512
            && current_bytes <= SPEED_SMALL_SOLE_CALLER_CAP;
        if facts.speed_tiny_exempt || small_sole_exempt || facts.repr_sole_exempt {
            return None;
        }
        Some(if speed {
            let can_shrink_past_speed_cap = current_bytes <= SIZE_CALLER_CAP
                && (q.is_sole || q.trivial_leaf || q.callee_bytes <= SPEED_SHARED_CALLEE_FOOTPRINT);
            if facts.speed_budget_free {
                let hot_limit = state.limit.max(SPEED_HOT_LOOP_CALLER_CAP);
                if can_shrink_past_speed_cap {
                    hot_limit.max(CostModel::shrink_caller_limit(
                        state.limit,
                        current_bytes,
                        q.is_sole,
                    ))
                } else {
                    hot_limit
                }
            } else if can_shrink_past_speed_cap {
                CostModel::shrink_caller_limit(state.limit, current_bytes, q.is_sole)
            } else if q.is_sole && !cold_branch_multi_loop {
                state.limit.max(SPEED_CALLER_CAP)
            } else {
                state.limit
            }
        } else if q.trivial_leaf {
            state.limit.max(current_bytes)
        } else if q.is_sole {
            state.limit.max(16_384)
        } else {
            state.limit
        })
    }

    /// Exact pre-splice size-cap check matching [`CostModel::evaluate_site`], rejecting oversized
    /// sites before cloning, cleaning, and lowering the caller.
    pub(super) fn site_blocked_by_cap(
        &self,
        state: &CallerState<'_, '_>,
        q: &SiteCapQuery<'_>,
        conditional_in_loop: bool,
    ) -> bool {
        let speed = self.cost.is_speed();
        let current_bytes = state.bytes();
        if speed && q.cold_diverging && current_bytes > SPEED_COLD_DIVERGING_CALLER_CAP {
            return true;
        }
        if speed && q.repr_sole_exempt {
            return current_bytes > SPEED_REPR_SOLE_CALLER_CAP;
        }
        match self.site_max_size_limit(state, q, conditional_in_loop) {
            None => current_bytes > state.speed_exempt_limit(),
            Some(max_size_limit) => current_bytes > max_size_limit.saturating_add(512),
        }
    }

    /// Evaluates, splices, cleans, measures, and cost-checks one candidate call site.
    ///
    /// Leaves `state` untouched on any decline so no manual rollback is needed. Returns `true`
    /// iff the site was accepted and committed.
    #[expect(
        clippy::too_many_lines,
        reason = "single-site pre-screen, import, in-place/splice fast path, measure, and commit"
    )]
    fn try_inline_site(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &mut CallerProbeCx,
        site: &Site,
        criterion: Criterion,
        lookup: SiteLookup<'_, 'm>,
        need_uncleaned_current: bool,
    ) -> bool {
        let is_sole = (self.config.sole_referrer)(&site.callee, state.caller);
        if site.host_boundary
            && count_item_refs(
                state.current(),
                self.backend.caller_interns(state.metadata()),
                site.callee.as_str(),
            ) != 1
        {
            self.stats.decline(InlineDecline::HostBoundary);
            return false;
        }
        let Some(callee_func) = lookup.func(&site.callee) else {
            return false;
        };
        let callee_bytes = self.size_of(lookup, &site.callee).unwrap_or(u64::MAX);
        let trivial_leaf = trivial_pure_leaf(callee_func);
        let in_loop = state.is_looping(site.block);
        let conditional_in_loop =
            site_conditional_in_loop(state.current(), site.block, in_loop, callee_func);
        let cold_diverging = Self::site_is_cold_diverging(state, site, callee_func);
        let repr_sole_exempt =
            !cold_diverging && self.site_is_repr_sole_exempt(state, site, lookup);
        let callee_has_multi_ret = self.callee_has_multi_ret(lookup, &site.callee, callee_func);
        let cap_query = SiteCapQuery {
            callee_func,
            callee_bytes,
            is_sole,
            in_loop,
            has_track_caller: site.has_track_caller,
            trivial_leaf,
            repr_sole_exempt,
            cold_diverging,
            callee_has_multi_ret,
        };
        // Fast pre-splice cap and probe-budget check: if this site is over the exact
        // `size_limit` `evaluate_site` can grant (leaving 512 B headroom in case constant folding
        // shrinks the caller below the cap), or if a large caller exhausted its probe budget
        // (exempting `repr_sole_exempt` sites), reject immediately without cloning, cleaning,
        // lowering, and pretty-printing the caller.
        let over_cap = self.site_blocked_by_cap(state, &cap_query, conditional_in_loop);
        if over_cap || (!repr_sole_exempt && state.probe_budget_exhausted()) {
            self.stats.declined_budget += 1;
            self.stats.decline(InlineDecline::CostRejected);
            return false;
        }
        let iterator_step = lookup.metadata(&site.callee).is_some_and(|meta| {
            bounded_iterator_step(
                callee_func,
                self.backend
                    .callee_view(meta, lookup.delta(&site.callee))
                    .base_types(),
            )
        });
        let caller_recursive = self.recursive.contains(state.caller);
        let speed_facts = self.cost.speed_exempt_facts(&SpeedExemptQuery {
            callee_func,
            callee_bytes,
            is_sole,
            caller_recursive,
            in_loop,
            conditional_in_loop,
            has_track_caller: site.has_track_caller,
            trivial_leaf,
            repr_sole_exempt,
            callee_has_multi_ret,
            caller_bytes: state.bytes(),
        });
        let bounded_loop_virtualization = matches!(criterion, Criterion::LoopVirtualizable)
            && iterator_step
            && callee_bytes <= 560;
        if self.cost.speed_budget_exceeded()
            && !speed_facts.speed_budget_free
            && !bounded_loop_virtualization
        {
            let rej_delta = (self.cost.growth - state.start_growth) + MIN_SITE_CHARGE;
            state.record_rejected_budget_delta(rej_delta);
            self.stats.hit_program_budget = true;
            self.stats.declined_budget += 1;
            self.stats.decline(InlineDecline::CostRejected);
            return false;
        }
        let Some(provider) = lookup.metadata(&site.callee) else {
            return false;
        };
        let Some(call_op) = state.current().blocks[site.block].op(site.op) else {
            return false;
        };
        let origin = call_op.origin;
        let call_result = call_op.result;
        let (site_args_len, site_track_caller, args_foldable) = match &call_op.kind {
            OpKind::Call {
                args, track_caller, ..
            } => (
                args.len(),
                *track_caller,
                probe.analysis.any_foldable_or_dup(args),
            ),
            _ => return false,
        };
        // O(1) pre-splice screen for sites whose arguments/result cannot unlock DCE folding:
        // reject non-looping cold growth above `SPEED_NON_LOOP_GROWTH_CAP` and oversized
        // `current_bytes + callee_bytes > max_size_limit + 512` before cloning or cleaning.
        let cannot_fold_substantially = callee_bytes != u64::MAX
            && !callee_func.sig.abi.caller_location
            && callee_func.cells.is_empty()
            && state.current().cells.is_empty()
            && call_result.is_some_and(|r| probe.analysis.is_used(r))
            && !args_foldable
            && !self
                .backend
                .caller_interns(state.metadata())
                .types
                .is_indirect(callee_func.sig.result);
        if cannot_fold_substantially {
            let non_loop_blocked = self.cost.is_speed()
                && !in_loop
                && !caller_recursive
                && !repr_sole_exempt
                && state.bytes() > SPEED_NON_LOOP_GROWTH_CAP
                && callee_bytes > 384;
            let limit_blocked = self
                .site_max_size_limit(state, &cap_query, conditional_in_loop)
                .is_some_and(|max_limit| {
                    state.bytes().saturating_add(callee_bytes) > max_limit.saturating_add(512)
                });
            if non_loop_blocked || limit_blocked {
                self.stats.declined_budget += 1;
                self.stats.decline(InlineDecline::CostRejected);
                return false;
            }
        }
        let site_abi = CallSiteAbi {
            args_len: site_args_len,
            caller_caller_location: state.current().sig.abi.caller_location,
            track_caller: site_track_caller,
        };
        let mut imported = state.metadata().clone();
        let cache_callee = self.multi_site_callees.contains(&site.callee);
        let (prepared_callee, sentinel_assert_origin, cross_universe) =
            match crate::profile::time("inline.prepare_callee", || {
                self.prepare_callee_for_site(
                    &mut imported,
                    &site.callee,
                    provider,
                    lookup.universe_key(&site.callee),
                    lookup.delta(&site.callee),
                    callee_func,
                    origin,
                    site_abi,
                    cache_callee,
                )
            }) {
                Ok(value) => value,
                Err(reason) => {
                    self.stats.decline(reason);
                    return false;
                }
            };
        let table = &self.backend.caller_interns(&imported).types;
        if !splice_boundary_compatible(
            state.current(),
            site.block,
            site.op,
            &prepared_callee,
            table,
        ) {
            self.stats.decline(InlineDecline::SpliceInvalid);
            return false;
        }
        let mut spliced = state.current().clone();
        let keep_prepared = callee_func.sig.abi.caller_location;
        let mut kept_prepared: Option<Func> = None;
        let used_in_place = !state.has_uncleaned_non_trivial_splice
            && sentinel_assert_origin.is_none()
            && try_inline_leaf_in_place(
                &mut spliced,
                site.block,
                site.op,
                &prepared_callee,
                table,
                &probe.analysis,
            );
        let spliced_facts = if used_in_place {
            SplicedDceFacts::default()
        } else {
            SplicedDceFacts::of_callee(&prepared_callee)
        };
        let (candidate, clean_info, current_blocks) = if used_in_place {
            if keep_prepared {
                kept_prepared = Some(prepared_callee);
            }
            let current_blocks = spliced.blocks.len();
            let carriers = observed_carriers(&spliced);
            match crate::profile::time("inline.splice_verify", || {
                spliced.into_verified_carriers::<PreAbi>(table, carriers)
            }) {
                Ok(candidate) => (candidate, None, current_blocks),
                Err(_) => {
                    self.stats.decline(InlineDecline::SpliceInvalid);
                    return false;
                }
            }
        } else {
            let retain_prepared =
                keep_prepared || need_uncleaned_current || !run_pre_clean_splice_verify();
            if retain_prepared {
                splice(&mut spliced, site.block, site.op, &prepared_callee);
                kept_prepared = Some(prepared_callee);
            } else {
                splice_owned(&mut spliced, site.block, site.op, prepared_callee);
            }
            if run_pre_clean_splice_verify()
                && crate::profile::time("inline.splice_verify", || {
                    spliced
                        .verify_carriers(table, observed_carriers(&spliced))
                        .is_err()
                })
            {
                self.stats.decline(InlineDecline::SpliceInvalid);
                return false;
            }
            let current_blocks = spliced.blocks.len();
            let scope = probe.dce.scope_for_probe(spliced_facts);
            // Clean by value (avoiding a full caller clone) and replay `splice_owned` in place
            // onto `state.current_source` only when the probe is accepted and more sites remain.
            // In release builds without eager pre-clean verify, lazily re-splice on the rare
            // `CleanupInvalid` error path to preserve exact `SpliceInvalid` attribution.
            match crate::profile::time("inline.clean_candidate", || {
                clean_candidate_scoped(
                    spliced,
                    table,
                    sentinel_assert_origin,
                    scope,
                    probe.dce.fresh_cache_for(table),
                    self.dce_workspace,
                )
            }) {
                Ok(cleaned) => (cleaned.verified, Some((scope, cleaned.dce)), current_blocks),
                Err(InlineDecline::CleanupInvalid) if !run_pre_clean_splice_verify() => {
                    let mut check_spliced = state.current().clone();
                    let replay = kept_prepared
                        .as_ref()
                        .expect("invariant: prepared callee retained for lazy splice verify");
                    splice(&mut check_spliced, site.block, site.op, replay);
                    let splice_err = crate::profile::time("inline.splice_verify", || {
                        check_spliced
                            .verify_carriers(table, observed_carriers(&check_spliced))
                            .is_err()
                    });
                    self.stats.decline(if splice_err {
                        InlineDecline::SpliceInvalid
                    } else {
                        InlineDecline::CleanupInvalid
                    });
                    return false;
                }
                Err(reason) => {
                    self.stats.decline(reason);
                    return false;
                }
            }
        };
        let eval_callee = if keep_prepared {
            kept_prepared.as_ref().unwrap_or(callee_func)
        } else {
            callee_func
        };
        state.probes = state.probes.saturating_add(1);
        let Some((after, refs)) = crate::profile::time("inline.measure", || {
            self.measure_with_pool(state.caller, &candidate, &imported)
        }) else {
            if let Some((scope, outcome)) = clean_info {
                probe
                    .dce
                    .observe_probe(scope, outcome, false, spliced_facts);
            }
            self.stats.decline(InlineDecline::CostUnavailable);
            return false;
        };
        if site.host_boundary && refs.contains(&site.callee) {
            if let Some((scope, outcome)) = clean_info {
                probe
                    .dce
                    .observe_probe(scope, outcome, false, spliced_facts);
            }
            self.stats.decline(InlineDecline::HostBoundary);
            return false;
        }
        // The sole-referrer oracle excludes public and explicitly rooted items. Credit deletion
        // only after the emitted caller also lost every reference to the callee, including
        // function-pointer constants and retained indirect uses in this caller.
        let removed = if is_sole && !refs.contains(&site.callee) {
            self.size_of(lookup, &site.callee).unwrap_or_default()
        } else {
            0
        };
        let current_bytes = state.bytes();
        let ticket = match self.cost.evaluate_site(&SiteCostInput {
            caller: state.caller,
            site,
            criterion,
            is_sole,
            caller_recursive: self.recursive.contains(state.caller),
            in_loop,
            conditional_in_loop,
            limit: state.limit,
            bytes: current_bytes,
            after,
            callee_bytes,
            removed,
            trivial_leaf,
            iterator_step,
            repr_sole_exempt: repr_sole_exempt && !refs.contains(&site.callee),
            cold_diverging,
            callee_has_multi_ret,
            callee_func: eval_callee,
        }) {
            Ok(ticket) => ticket,
            Err(reason) => {
                if let Some((scope, outcome)) = clean_info {
                    probe
                        .dce
                        .observe_probe(scope, outcome, false, spliced_facts);
                }
                // `cost.budget`: the whole site is reverted, never a partial inline.
                let delta = after as i64 - current_bytes as i64;
                let rej_delta =
                    (self.cost.growth - state.start_growth) + delta.max(MIN_SITE_CHARGE);
                state.record_rejected_budget_delta(rej_delta);
                if self.cost.growth + delta.max(MIN_SITE_CHARGE) > self.cost.budget as i64 {
                    self.stats.hit_program_budget = true;
                }
                self.stats.declined_budget += 1;
                self.stats.decline(reason);
                return false;
            }
        };
        if let Some((scope, outcome)) = clean_info {
            probe.dce.observe_probe(scope, outcome, true, spliced_facts);
        }
        self.commit_ticket(state, ticket);
        if self.recursive.contains(&site.callee) {
            self.mutual_inlined.push(site.callee.clone());
        }
        self.stats.cross_object_applied += u32::from(Self::is_cross_object(
            state.metadata().universe,
            lookup,
            &site.callee,
            provider,
        ));
        let caller_uk = state.metadata().universe_key();
        let used_pool = cross_universe || self.committed_universes.contains(&caller_uk);
        let inlined_non_leaf = !callee_is_inline_leaf(eval_callee);
        let next_current = if clean_info.is_some() && need_uncleaned_current {
            let mut next_current = take_current_owned(state);
            let replay = kept_prepared
                .expect("invariant: prepared callee retained for accepted splice replay");
            splice_owned(&mut next_current, site.block, site.op, replay);
            Some(next_current)
        } else {
            None
        };
        state.record_accepted(AcceptedUpdate {
            current: next_current,
            current_blocks,
            func: candidate,
            metadata: imported,
            bytes: after,
            refs,
            sites_applied: 1,
            used_pool_interns: used_pool,
            inlined_non_leaf,
            trivial_leaf_only: used_in_place,
        });
        true
    }

    /// Atomically splices all `remaining` sites of sole-caller `callee` into a cloned trial copy
    /// of `state`, returning [`InlinedBatch`] only if verification, cleanup, and cost all pass.
    #[expect(
        clippy::too_many_arguments,
        reason = "atomic sole-caller batch splice, scoped DCE cleanup, measure, and cost check"
    )]
    pub(super) fn try_inline_sole_caller_batch(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        dce: &mut ProbeDceState,
        callee: &JsName,
        remaining: &[Site],
        callee_func: &Func,
        provider: MetaRef<'_>,
        lookup: SiteLookup<'_, 'm>,
    ) -> Result<InlinedBatch<'m>, InlineDecline> {
        let callee_bytes = self.size_of(lookup, callee).unwrap_or(u64::MAX);
        if self.cost.is_speed()
            && callee_bytes > SPEED_LOOP_CALLEE_FOOTPRINT
            && callee_is_multi_loop(callee_func)
            && remaining.iter().any(|site| {
                state.is_looping(site.block)
                    && is_conditional_loop_block(state.current(), site.block)
            })
        {
            return Err(InlineDecline::CostRejected);
        }
        let current_bytes = state.bytes();
        let caller_universe = state.metadata().universe;
        let mut trial_func = state.current().clone();
        let mut trial_meta = state.metadata().clone();
        let mut sentinel_origin: Option<OriginId> = None;
        let caller_uk = state.metadata().universe_key();
        let mut batch_used_pool = state.used_pool_interns();
        let retain_for_lazy_verify = !run_pre_clean_splice_verify();
        let mut prepared_sites: Vec<(RBlockId, usize, Func)> = if retain_for_lazy_verify {
            Vec::with_capacity(remaining.len())
        } else {
            Vec::new()
        };
        let mut batch_facts = SplicedDceFacts::default();

        for site in remaining.iter().rev() {
            let Some(call_op) = trial_func.blocks[site.block].op(site.op) else {
                return Err(InlineDecline::SpliceInvalid);
            };
            let origin = call_op.origin;
            let (site_args_len, site_track_caller) = match &call_op.kind {
                OpKind::Call {
                    args, track_caller, ..
                } => (args.len(), *track_caller),
                _ => return Err(InlineDecline::SpliceInvalid),
            };
            let site_abi = CallSiteAbi {
                args_len: site_args_len,
                caller_caller_location: trial_func.sig.abi.caller_location,
                track_caller: site_track_caller,
            };
            let (prepared, site_sentinel, site_cross) = self.prepare_callee_for_site(
                &mut trial_meta,
                callee,
                provider,
                lookup.universe_key(callee),
                lookup.delta(callee),
                callee_func,
                origin,
                site_abi,
                remaining.len() >= 2,
            )?;
            let site_table = &self.backend.caller_interns(&trial_meta).types;
            if !splice_boundary_compatible(&trial_func, site.block, site.op, &prepared, site_table)
            {
                return Err(InlineDecline::SpliceInvalid);
            }
            batch_used_pool |= site_cross || self.committed_universes.contains(&caller_uk);
            if sentinel_origin.is_none() {
                sentinel_origin = site_sentinel;
            }
            batch_facts.merge(SplicedDceFacts::of_callee(&prepared));
            if retain_for_lazy_verify {
                splice(&mut trial_func, site.block, site.op, &prepared);
                prepared_sites.push((site.block, site.op, prepared));
            } else {
                splice_owned(&mut trial_func, site.block, site.op, prepared);
            }
        }

        let table = &self.backend.caller_interns(&trial_meta).types;
        if run_pre_clean_splice_verify()
            && trial_func
                .verify_carriers(table, observed_carriers(&trial_func))
                .is_err()
        {
            return Err(InlineDecline::SpliceInvalid);
        }
        let scope = dce.scope_for_probe(batch_facts);
        let cleaned = match clean_candidate_scoped(
            trial_func,
            table,
            sentinel_origin,
            scope,
            dce.fresh_cache_for(table),
            self.dce_workspace,
        ) {
            Ok(cleaned) => cleaned,
            Err(InlineDecline::CleanupInvalid) if retain_for_lazy_verify => {
                let mut check_spliced = state.current().clone();
                for (blk, op_idx, prepared) in prepared_sites {
                    splice_owned(&mut check_spliced, blk, op_idx, prepared);
                }
                let splice_err = crate::profile::time("inline.splice_verify", || {
                    check_spliced
                        .verify_carriers(table, observed_carriers(&check_spliced))
                        .is_err()
                });
                return Err(if splice_err {
                    InlineDecline::SpliceInvalid
                } else {
                    InlineDecline::CleanupInvalid
                });
            }
            Err(reason) => return Err(reason),
        };
        dce.observe_probe(scope, cleaned.dce, false, batch_facts);
        let candidate = cleaned.verified;
        state.probes = state.probes.saturating_add(1);
        let (after, refs) = self
            .measure_with_pool(state.caller, &candidate, &trial_meta)
            .ok_or(InlineDecline::CostUnavailable)?;
        let delta = after as i64 - current_bytes as i64;
        let removed = if !refs.contains(callee) {
            callee_bytes
        } else {
            0
        };
        let net = delta.saturating_sub(removed.min(i64::MAX as u64) as i64);
        let size_limit = CostModel::shrink_caller_limit(state.limit, current_bytes, true);
        if self
            .cost
            .debug_func_filter
            .as_deref()
            .is_some_and(|filter| state.caller.as_str().contains(filter))
        {
            eprintln!(
                "inline-batch {:?} <- {callee:?} ({} sites): before={current_bytes}, after={after}, callee={callee_bytes}, delta={delta}, removed={removed}, net={net}, limit={size_limit}",
                state.caller,
                remaining.len(),
            );
        }
        let non_loop_growth_capped = self.cost.is_speed()
            && !self.recursive.contains(state.caller)
            && remaining.iter().all(|site| !state.is_looping(site.block))
            && delta > SPEED_NON_LOOP_TINY_DELTA
            && after > SPEED_NON_LOOP_GROWTH_CAP;
        if non_loop_growth_capped
            || net > 0
            || after > size_limit
            || after > current_bytes.saturating_add(callee_bytes)
        {
            return Err(InlineDecline::CostRejected);
        }
        let cross_object = (remaining.len() as u32)
            * u32::from(Self::is_cross_object(
                caller_universe,
                lookup,
                callee,
                provider,
            ));
        Ok(InlinedBatch {
            candidate,
            metadata: trial_meta,
            after_bytes: after,
            refs,
            sites_applied: remaining.len() as u32,
            cross_object,
            used_pool_interns: batch_used_pool,
        })
    }

    /// Prepares an imported callee for splicing at a call site, resolving any `#[track_caller]`
    /// location substitution, importing panic lang-item dependencies for non-optional `Assert` ops
    /// into the caller's summary when unambiguous, and tagging any still-unresolved callee `Assert`
    /// ops with a sentinel origin so any assert surviving DCE rejects inlining.
    #[expect(
        clippy::too_many_arguments,
        reason = "passes caller metadata, callee key/provider/delta/body, call-site ABI, and cache policy without temporary wrapper allocation"
    )]
    pub(super) fn prepare_callee_for_site(
        &mut self,
        imported: &mut WorkMeta<'m>,
        callee: &JsName,
        provider: MetaRef<'_>,
        provider_uk: Option<InternsKey<'m>>,
        provider_delta: Option<&InternsDelta>,
        callee_func: &Func,
        origin: OriginId,
        site_abi: CallSiteAbi,
        cache_callee: bool,
    ) -> Result<(Func, Option<OriginId>, bool), InlineDecline> {
        if !callee_func.sig.abi.caller_location {
            if let Some(tpl) = self.prepared_cache.get(callee) {
                let (body, cross_universe) = tpl.instantiate(imported, origin)?;
                for msg in &tpl.assert_msgs {
                    let _ = try_import_assert_panic_dep(imported, provider, msg);
                }
                return Ok((body, None, cross_universe));
            }
            if cache_callee {
                let mut tpl = self.backend.import_template(
                    imported,
                    provider,
                    provider_uk,
                    provider_delta,
                    callee_func,
                )?;
                for block in &mut tpl.body.blocks {
                    for mut op in block.all_ops_mut() {
                        if let OpKind::Assert { msg, .. } = &op.kind {
                            if !is_optional_assert(&op.kind) {
                                tpl.assert_msgs.push(msg.clone());
                            }
                        }
                        if let Some(mires_jir_ssa::repr::ThrowingOpMut::Call {
                            track_caller: tc @ crate::jir::origin::CallerLocation::None,
                            ..
                        }) = op.as_throwing_mut()
                        {
                            *tc = crate::jir::origin::CallerLocation::NotTracked;
                        }
                    }
                }
                let (body, cross_universe) = tpl.instantiate(imported, origin)?;
                for msg in &tpl.assert_msgs {
                    let _ = try_import_assert_panic_dep(imported, provider, msg);
                }
                self.prepared_cache.insert(callee.clone(), tpl);
                return Ok((body, None, cross_universe));
            }
        }
        let (mut callee_func, cross_universe) = self.backend.import_in_place(
            imported,
            provider,
            provider_uk,
            provider_delta,
            callee_func,
            origin,
        )?;
        let mut sentinel_assert_origin = None;
        if callee_func.sig.abi.caller_location
            && callee_func.params().len() == site_abi.args_len + 1
        {
            for block in &mut callee_func.blocks {
                for mut op in block.all_ops_mut() {
                    let needs_sentinel = match &op.kind {
                        OpKind::Assert { msg, .. } if !is_optional_assert(&op.kind) => {
                            !try_import_assert_panic_dep(imported, provider, msg)
                        }
                        _ => false,
                    };
                    if needs_sentinel {
                        *op.origin_mut() = SENTINEL_ASSERT_ORIGIN;
                        sentinel_assert_origin = Some(SENTINEL_ASSERT_ORIGIN);
                    }
                }
            }
            if let Some(site_fact) = site_abi.track_caller.site() {
                let imported_interns = self.backend.caller_interns(imported);
                rewrite_forwarded_track_caller(
                    &mut callee_func,
                    site_fact,
                    self.config.items,
                    imported_interns,
                );
                if !unused_caller_location(&callee_func) {
                    bind_caller_location_param(
                        &mut callee_func,
                        site_fact,
                        imported_interns,
                        origin,
                    )?;
                }
            }
            strip_unused_last_param(&mut callee_func);
        } else {
            let mark_untracked = !callee_func.sig.abi.caller_location;
            for block in &mut callee_func.blocks {
                for mut op in block.all_ops_mut() {
                    if let OpKind::Assert { msg, .. } = &op.kind {
                        if !is_optional_assert(&op.kind) {
                            let _ = try_import_assert_panic_dep(imported, provider, msg);
                        }
                    }
                    // Inside a non-`#[track_caller]` callee, `CallerLocation::None` means the call
                    // does NOT track its caller. Mark it `NotTracked` explicitly so splicing into a
                    // `#[track_caller]` caller never misinterprets it as forwarding `$loc`.
                    if mark_untracked {
                        if let Some(mires_jir_ssa::repr::ThrowingOpMut::Call {
                            track_caller: tc @ crate::jir::origin::CallerLocation::None,
                            ..
                        }) = op.as_throwing_mut()
                        {
                            *tc = crate::jir::origin::CallerLocation::NotTracked;
                        }
                    }
                }
            }
        }
        Ok((callee_func, sentinel_assert_origin, cross_universe))
    }

    /// The criterion one located site meets, if any (the checks that need the graph and interns
    /// were made when the site was collected). The loop shape is checked first: it is the one that
    /// may grow, so a site meeting it and a size criterion keeps the wider allowance.
    pub(super) fn qualifies_on(
        &self,
        caller: &JsName,
        func: &Func,
        metadata: &WorkMeta<'_>,
        looping: &IndexVec<RBlockId, bool>,
        site: &Site,
        lookup: SiteLookup<'_, '_>,
    ) -> Option<Criterion> {
        let callee = &site.callee;
        let table = &self.backend.caller_interns(metadata).types;
        let speed = self.cost.is_speed();
        if site.host_boundary {
            return (self.config.sole_referrer)(callee, caller).then_some(Criterion::SoleCaller);
        }
        let callee_bytes = self.size_of(lookup, callee).unwrap_or(u64::MAX);
        if speed {
            // Check loop sites BEFORE `#[inline]` hints so hot-loop helpers (e.g. `Ord::min`,
            // `Vec::len`, `Vec::index`, `Range::into_iter`, `compare$closure_1`) receive the wider
            // `LoopVirtualizable` budget and slack instead of being shadowed by `InlineHint`.
            if looping.get(site.block).copied().unwrap_or(false)
                && (callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT
                    || lookup.func(callee).is_some_and(|cf| {
                        is_speed_hot_loop_callee(
                            cf,
                            callee_bytes,
                            self.callee_has_multi_ret(lookup, callee, cf),
                            site_conditional_in_loop(func, site.block, true, cf),
                        )
                    }))
            {
                return Some(Criterion::LoopVirtualizable);
            }
            if let Some(callee_func) = lookup.func(callee) {
                if (callee_func.sig.abi.inline.is_always()
                    && callee_bytes <= SPEED_INLINE_ALWAYS_FOOTPRINT)
                    || (callee_func.sig.abi.inline.is_hint()
                        && callee_bytes <= SPEED_INLINE_HINT_FOOTPRINT)
                {
                    return Some(Criterion::InlineHint);
                }
            }
        }
        let loop_shape = || -> bool {
            if !looping.get(site.block).copied().unwrap_or(false) {
                return false;
            }
            let ty_of = |v: ValueId| func.values[v].ty;
            let Some(op) = func
                .blocks
                .get(site.block)
                .and_then(|block| block.op(site.op))
            else {
                return false;
            };
            let OpKind::Call { args, .. } = &op.kind else {
                return false;
            };
            args.iter()
                .map(|arg| ty_of(*arg))
                .chain(op.result.map(ty_of))
                .any(|ty| virtualizable(table, ty))
        };
        if loop_shape() {
            return Some(Criterion::LoopVirtualizable);
        }
        if (self.config.sole_referrer)(callee, caller) {
            return Some(Criterion::SoleCaller);
        }
        // A small callee at a shared site duplicates its body per site. The raw bytes can still
        // shrink, but the *compressed* program grows: N identical call sites are nearly free under
        // brotli, N copies of a body are not — measured on the idiomatic FingerprintJS bundle,
        // where accepting these sites cost ~500 brotli bytes while the minified count fell. So the
        // small-callee criterion only stands where the duplication is degenerate: a body at or
        // under the call's own post-minify footprint, or a trivial 1..=3 op pure scalar wrapper.
        let footprint_limit = match (speed, site.has_track_caller) {
            (true, true) => SPEED_TRACK_CALLER_SHARED_FOOTPRINT,
            (true, false) => SPEED_SHARED_CALLEE_FOOTPRINT,
            (false, true) => TRACK_CALLER_SHARED_FOOTPRINT,
            (false, false) => SHARED_CALLEE_FOOTPRINT,
        };
        if callee_bytes <= footprint_limit
            || lookup.func(callee).is_some_and(|f| trivial_pure_leaf(f))
        {
            return Some(Criterion::SmallCallee);
        }
        // Inlining can expose the backing string to the copy and avoid
        // materializing an intermediate byte array.
        if speed
            && self.config.allow_std_post_repr
            && !self.config.fat_str
            && callee_bytes <= SPEED_STR_BYTE_COPY_FOOTPRINT
        {
            let caller_interns = self.backend.caller_interns(metadata);
            if site_has_str_derived_byte_arg(func, table, caller_interns, site) {
                if let Some(callee_func) = lookup.func(callee) {
                    let leaf_ok = callee_bytes <= SPEED_INLINE_ALWAYS_FOOTPRINT
                        && callee_is_inline_leaf(callee_func);
                    let byte_copy_ok = !leaf_ok
                        && lookup.metadata(callee).is_some_and(|provider| {
                            callee_copies_bytes_from_arg(
                                callee_func,
                                self.backend.callee_view(provider, lookup.delta(callee)),
                            )
                        });
                    if leaf_ok || byte_copy_ok {
                        return Some(Criterion::InlineHint);
                    }
                }
            }
        }
        None
    }
}

/// Chooses a bisection split point near `slice.len() / 2`, preferring a block boundary when `slice`
/// spans multiple blocks so same-block ops stay together whenever possible.
fn split_slice_mid(sites: &[Site], slice: &[usize]) -> usize {
    let mid = slice.len() / 2;
    if sites[slice[mid - 1]].block != sites[slice[mid]].block {
        return mid;
    }
    for delta in 1..mid {
        if mid + delta < slice.len()
            && sites[slice[mid + delta - 1]].block != sites[slice[mid + delta]].block
        {
            return mid + delta;
        }
        if mid > delta && sites[slice[mid - delta - 1]].block != sites[slice[mid - delta]].block {
            return mid - delta;
        }
    }
    mid
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::callgraph;
    use crate::jir::origin::CallerLocation;
    use crate::jir::repr::{BlockTarget, FuncBuilder, RCallee, RTerm, SwitchCase};
    use crate::jir::semantic::{
        AbiSignature, BinaryOp, CallSemantic, ConstTree, DefinitionId, InlineHint, ItemId,
        Signature, TypeId,
    };
    use crate::jir::types::{IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
    use crate::lower::js::host::ItemIndex;
    use crate::opt::inline::{run_with_config, Metadata};

    const I32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const O: OriginId = OriginId(0);

    fn item(id: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: id,
            },
            instantiation: 0,
        }
    }

    fn test_interns() -> Interns {
        let mut interns = Interns::new();
        let i32_desc = TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: I32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        };
        let bool_desc = TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: BOOL,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        };
        interns.intern_type(i32_desc);
        interns.intern_type(bool_desc);
        interns
    }

    fn medium_leaf(id: u64, delta: u128, hint: InlineHint) -> Func {
        let sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: hint,
            },
            arguments: vec![I32],
            result: I32,
        };
        let mut b = FuncBuilder::new(item(id), sig);
        let mut cur = b.param(I32, O);
        let c = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: delta,
                bytes: 4,
            }),
            I32,
            O,
        );
        // 5 ops (> 4) so `trivial_pure_leaf` and `is_speed_tiny_exempt` are both false.
        for step in 0..5 {
            let op = if step % 2 == 0 {
                BinaryOp::Add
            } else {
                BinaryOp::BitXor
            };
            cur = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op,
                    l: cur,
                    r: c,
                    ty: I32,
                },
                I32,
                O,
            );
        }
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cur)));
        b.finish()
    }

    fn count_calls(func: &Func) -> usize {
        func.blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .filter(|op| matches!(op.kind, OpKind::Call { .. }))
            .count()
    }

    #[test]
    fn speed_batch_inlining_respects_non_loop_growth_cap_while_loops_continue() {
        // Build two identical scenarios (same 3,800 B caller, same 5 calls to 350 B callees):
        //  A) Non-looping caller calling the same 350 B `#[inline]` callee 5 times (exercises
        //     `try_same_callee_batch_at` + `try_speed_cold_batches`).
        //  B) Non-looping caller calling 4 distinct 350 B sole-caller callees (exercises
        //     `try_speed_exempt_batch` + `try_speed_cold_batches` + `try_commit_speed_slice`).
        //  C) Looping caller calling the same 350 B `#[inline]` callee 5 times inside a loop
        //     (must continue batch-inlining all 5 sites past `SPEED_NON_LOOP_GROWTH_CAP`).
        let run_case = |in_loop: bool, distinct_sole: bool| -> (u32, usize, u64) {
            let mut interns = test_interns();
            let callee_count = if distinct_sole { 4 } else { 5 };
            let mut callee_strs = Vec::new();
            let mut funcs: BTreeMap<
                JsName,
                Result<VerifiedFunc<PreAbi>, crate::jir::decline::Decline>,
            > = BTreeMap::new();
            let mut sizes: BTreeMap<JsName, u64> = BTreeMap::new();
            let verify = |f: Func, interns: &Interns| {
                let carriers = observed_carriers(&f);
                f.into_verified_carriers::<PreAbi>(&interns.types, carriers)
                    .expect("valid test func")
            };

            if distinct_sole {
                for i in 0..callee_count {
                    let cname = format!("sole_med_{i}");
                    let cstr = interns.intern_str(&cname);
                    let jname = JsName::new(cname);
                    funcs.insert(
                        jname.clone(),
                        Ok(verify(
                            medium_leaf(10 + i as u64, (i + 1) as u128, InlineHint::None),
                            &interns,
                        )),
                    );
                    sizes.insert(jname, 350);
                    callee_strs.push(cstr);
                }
            } else {
                let cname = "shared_med".to_owned();
                let cstr = interns.intern_str(&cname);
                let jname = JsName::new(cname);
                funcs.insert(
                    jname.clone(),
                    Ok(verify(medium_leaf(10, 7, InlineHint::Hint), &interns)),
                );
                sizes.insert(jname, 350);
                for _ in 0..callee_count {
                    callee_strs.push(cstr);
                }
            }

            let caller_sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![I32, BOOL],
                result: I32,
            };
            let mut b = FuncBuilder::new(item(1), caller_sig);
            let p_x = b.param(I32, O);
            let p_cond = b.param(BOOL, O);
            let call_bb = if in_loop {
                let hdr = b.block();
                let acc = b.block_param(hdr, I32, O);
                b.terminate(
                    FuncBuilder::ENTRY,
                    RTerm::Goto(BlockTarget::new(hdr, vec![p_x])),
                );
                let mut cur = acc;
                for (i, &callee_str) in callee_strs.iter().enumerate() {
                    let cid = if distinct_sole { 10 + i as u64 } else { 10 };
                    cur = b.op(
                        hdr,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item(cid),
                                link_name: callee_str,
                            },
                            args: vec![cur],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        I32,
                        O,
                    );
                }
                let exit = b.block();
                b.terminate(
                    hdr,
                    RTerm::Switch {
                        scrut: p_cond,
                        scrut_ty: BOOL,
                        cases: vec![SwitchCase::new(1, BlockTarget::new(hdr, vec![cur]))],
                        default: BlockTarget::bare(exit),
                    },
                );
                b.terminate(exit, RTerm::Return(Some(cur)));
                hdr
            } else {
                let mut cur = p_x;
                for (i, &callee_str) in callee_strs.iter().enumerate() {
                    let cid = if distinct_sole { 10 + i as u64 } else { 10 };
                    cur = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item(cid),
                                link_name: callee_str,
                            },
                            args: vec![cur],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        I32,
                        O,
                    );
                }
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cur)));
                FuncBuilder::ENTRY
            };
            let _ = call_bb;
            let caller_name = JsName::new("caller".to_owned());
            funcs.insert(caller_name.clone(), Ok(verify(b.finish(), &interns)));
            sizes.insert(caller_name.clone(), 3_800);

            let interns_map: BTreeMap<JsName, &Interns> =
                funcs.keys().map(|n| (n.clone(), &interns)).collect();
            let graph = callgraph::build(&funcs, &interns_map);
            let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
                .keys()
                .map(|n| {
                    (
                        n.clone(),
                        Metadata {
                            universe: &interns,
                            interns: std::borrow::Cow::Borrowed(&interns),
                            origins: None,
                            header: None,
                            summary: None,
                        },
                    )
                })
                .collect();

            let stats = run_with_config(
                &mut funcs,
                &mut metadata,
                InlineConfig {
                    graph: &graph,
                    items: &ItemIndex::new(),
                    measure: &|name, func, _| {
                        if name != &caller_name {
                            return Some((sizes[name], BTreeSet::new()));
                        }
                        let mut rem = 0u64;
                        let mut refs = BTreeSet::new();
                        for op in func.blocks.iter().flat_map(|bl| bl.all_ops()) {
                            if let OpKind::Call {
                                callee: RCallee::Direct { link_name, .. },
                                ..
                            } = &op.kind
                            {
                                rem += 1;
                                if let Some(s) = interns.str(*link_name) {
                                    refs.insert(JsName::new(s.to_owned()));
                                }
                            }
                        }
                        let inlined = (callee_count as u64).saturating_sub(rem);
                        Some((3_800 + inlined * 350, refs))
                    },
                    sole_referrer: &|callee, caller| {
                        distinct_sole && caller == &caller_name && callee != &caller_name
                    },
                    zombie_free: &|_| true,
                    program_bytes: 100_000,
                    sizes: &sizes,
                    allow_std_post_repr: true,
                    profile: Some(crate::opts::Profile::ReleaseSpeed),
                    call_retargets: None,
                    fat_str: false,
                },
            );
            let remaining = count_calls(funcs[&caller_name].as_ref().unwrap());
            let final_bytes = 3_800 + ((callee_count - remaining) as u64) * 350;
            (stats.applied, remaining, final_bytes)
        };

        // Case A: Non-looping same-callee batch stops at <= 4,608 B (2 of 5 sites: 3,800 -> 4,500 B).
        let (applied_non_loop, rem_non_loop, bytes_non_loop) = run_case(false, false);
        assert_eq!(
            applied_non_loop, 2,
            "non-looping same-callee batch must cap at 4,608 B"
        );
        assert_eq!(rem_non_loop, 3);
        assert!(bytes_non_loop <= SPEED_NON_LOOP_GROWTH_CAP);

        // Case B: Non-looping distinct sole-caller batch stops at <= 4,608 B (2 of 4 sites: 3,800 -> 4,500 B).
        let (applied_sole, rem_sole, bytes_sole) = run_case(false, true);
        assert_eq!(
            applied_sole, 2,
            "non-looping distinct sole-caller batch must cap at 4,608 B"
        );
        assert_eq!(rem_sole, 2);
        assert!(bytes_sole <= SPEED_NON_LOOP_GROWTH_CAP);

        // Case C: Looping caller continues batch-inlining all 5 sites past 4,608 B (3,800 -> 5,550 B).
        let (applied_loop, rem_loop, bytes_loop) = run_case(true, false);
        assert_eq!(
            applied_loop, 5,
            "looping caller must inline all 5 hot-loop sites"
        );
        assert_eq!(rem_loop, 0);
        assert!(bytes_loop > SPEED_NON_LOOP_GROWTH_CAP);
    }

    fn tiny_add_leaf(id: u64, delta: u128) -> Func {
        let sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![I32],
            result: I32,
        };
        let mut b = FuncBuilder::new(item(id), sig);
        let p = b.param(I32, O);
        let c = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: delta,
                bytes: 4,
            }),
            I32,
            O,
        );
        let sum = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p,
                r: c,
                ty: I32,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
        b.finish()
    }

    #[test]
    fn in_place_leaf_inline_handles_pure_leaves_and_defers_const_returning_or_foldable_args() {
        let mut interns = test_interns();
        let leaf_str = interns.intern_str("add_leaf");
        let leaf = tiny_add_leaf(10, 5);
        assert!(is_zero_cleanup_leaf(&leaf, &interns.types));

        // Constant-returning leaf must stay on `clean_candidate` so caller constants fold.
        let const_leaf = {
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![I32],
                result: I32,
            };
            let mut b = FuncBuilder::new(item(11), sig);
            let _ = b.param(I32, O);
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar { bits: 9, bytes: 4 }),
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            b.finish()
        };
        assert!(!is_zero_cleanup_leaf(&const_leaf, &interns.types));

        let caller_sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![I32],
            result: I32,
        };
        let mut b = FuncBuilder::new(item(1), caller_sig);
        let p0 = b.param(I32, O);
        let c0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 3, bytes: 4 }),
            I32,
            O,
        );
        let r0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(10),
                    link_name: leaf_str,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        let r1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(10),
                    link_name: leaf_str,
                },
                args: vec![c0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        let total = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: r0,
                r: r1,
                ty: I32,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(total)));
        let mut caller = b.finish();
        let analysis = CallerAnalysis::of(&caller);

        // Call with `Const` argument (`c0`, op 2) declines in-place so DCE can fold it.
        assert!(!try_inline_leaf_in_place(
            &mut caller,
            FuncBuilder::ENTRY,
            2,
            &leaf,
            &interns.types,
            &analysis
        ));
        // Call with entry parameter (`p0`, op 1) inlines in place and verifies cleanly.
        assert!(try_inline_leaf_in_place(
            &mut caller,
            FuncBuilder::ENTRY,
            1,
            &leaf,
            &interns.types,
            &analysis
        ));
        assert_eq!(caller.blocks.len(), 1);
        let carriers = observed_carriers(&caller);
        caller
            .into_verified_carriers::<PreAbi>(&interns.types, carriers)
            .expect("in-place inlined leaf must verify cleanly");
    }

    #[test]
    fn size_first_batches_distinct_trivial_leaves_and_speed_prescreens_cold_growth() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut interns = test_interns();
        let verify = |f: Func, interns: &Interns| {
            let carriers = observed_carriers(&f);
            f.into_verified_carriers::<PreAbi>(&interns.types, carriers)
                .expect("valid test func")
        };

        // 1. SizeFirst: 4 distinct trivial pure leaves commit in 1 batched probe instead of 4.
        let mut funcs = BTreeMap::new();
        let mut sizes = BTreeMap::new();
        let mut strs = Vec::new();
        for i in 0..4u64 {
            let name = format!("leaf_{i}");
            let sid = interns.intern_str(&name);
            let jn = JsName::new(name);
            funcs.insert(
                jn.clone(),
                Ok(verify(tiny_add_leaf(10 + i, u128::from(i + 1)), &interns)),
            );
            sizes.insert(jn, 40);
            strs.push(sid);
        }
        let caller_sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![I32],
            result: I32,
        };
        let mut cb = FuncBuilder::new(item(1), caller_sig.clone());
        let mut cur = cb.param(I32, O);
        for (i, &sid) in strs.iter().enumerate() {
            cur = cb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(10 + i as u64),
                        link_name: sid,
                    },
                    args: vec![cur],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
        }
        cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cur)));
        let caller_name = JsName::new("caller".to_owned());
        funcs.insert(caller_name.clone(), Ok(verify(cb.finish(), &interns)));
        sizes.insert(caller_name.clone(), 400);

        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|n| (n.clone(), &interns)).collect();
        let graph = callgraph::build(&funcs, &interns_map);
        let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
            .keys()
            .map(|n| {
                (
                    n.clone(),
                    Metadata {
                        universe: &interns,
                        interns: std::borrow::Cow::Borrowed(&interns),
                        origins: None,
                        header: None,
                        summary: None,
                    },
                )
            })
            .collect();
        let probes = AtomicUsize::new(0);
        let stats = run_with_config(
            &mut funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &ItemIndex::new(),
                measure: &|name, func, _| {
                    if name != &caller_name {
                        return Some((sizes[name], BTreeSet::new()));
                    }
                    probes.fetch_add(1, Ordering::Relaxed);
                    let rem = count_calls(func) as u64;
                    Some((360 + rem * 10, BTreeSet::new()))
                },
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: 10_000,
                sizes: &sizes,
                allow_std_post_repr: false,
                profile: None,
                call_retargets: None,
                fat_str: false,
            },
        );
        assert_eq!(stats.applied, 4);
        assert_eq!(probes.load(Ordering::Relaxed), 1);

        // 2. SpeedFirst above `SPEED_NON_LOOP_GROWTH_CAP`: 6 distinct 40 B tiny leaves commit in
        //    1 batch probe, while a 420 B cold non-foldable `#[inline]` callee rejects in O(1)
        //    with zero probes.
        let mut interns = test_interns();
        let mut funcs = BTreeMap::new();
        let mut sizes = BTreeMap::new();
        let mut tiny_sids = Vec::new();
        for i in 0..6u64 {
            let name = format!("tiny_{i}");
            let sid = interns.intern_str(&name);
            let jn = JsName::new(name);
            funcs.insert(
                jn.clone(),
                Ok(verify(tiny_add_leaf(30 + i, u128::from(i + 1)), &interns)),
            );
            sizes.insert(jn, 40);
            tiny_sids.push(sid);
        }
        let big_name = JsName::new("cold_big".to_owned());
        let big_sid = interns.intern_str("cold_big");
        funcs.insert(
            big_name.clone(),
            Ok(verify(medium_leaf(50, 9, InlineHint::Hint), &interns)),
        );
        sizes.insert(big_name, 420);

        let mut cb = FuncBuilder::new(item(2), caller_sig);
        let p0 = cb.param(I32, O);
        let mut cur = p0;
        for (i, &sid) in tiny_sids.iter().enumerate() {
            cur = cb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(30 + i as u64),
                        link_name: sid,
                    },
                    args: vec![cur],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
        }
        let cold_bb = cb.block();
        cb.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(cold_bb)));
        let big_res = cb.op(
            cold_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(50),
                    link_name: big_sid,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        let combined = cb.op(
            cold_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cur,
                r: big_res,
                ty: I32,
            },
            I32,
            O,
        );
        cb.terminate(cold_bb, RTerm::Return(Some(combined)));
        let caller_name = JsName::new("big_non_loop_caller".to_owned());
        funcs.insert(caller_name.clone(), Ok(verify(cb.finish(), &interns)));
        sizes.insert(caller_name.clone(), 8_000);

        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|n| (n.clone(), &interns)).collect();
        let graph = callgraph::build(&funcs, &interns_map);
        let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
            .keys()
            .map(|n| {
                (
                    n.clone(),
                    Metadata {
                        universe: &interns,
                        interns: std::borrow::Cow::Borrowed(&interns),
                        origins: None,
                        header: None,
                        summary: None,
                    },
                )
            })
            .collect();
        let speed_probes = AtomicUsize::new(0);
        let stats = run_with_config(
            &mut funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &ItemIndex::new(),
                measure: &|name, func, _| {
                    if name != &caller_name {
                        return Some((sizes[name], BTreeSet::new()));
                    }
                    speed_probes.fetch_add(1, Ordering::Relaxed);
                    let mut rem_tiny = 0u64;
                    let mut rem_big = 0u64;
                    for op in func.blocks.iter().flat_map(|b| b.all_ops()) {
                        if let OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            ..
                        } = &op.kind
                        {
                            if *link_name == big_sid {
                                rem_big += 1;
                            } else {
                                rem_tiny += 1;
                            }
                        }
                    }
                    let inlined_tiny = 6u64.saturating_sub(rem_tiny);
                    let inlined_big = 1u64.saturating_sub(rem_big);
                    Some((
                        8_000 + inlined_tiny * 40 + inlined_big * 420,
                        BTreeSet::new(),
                    ))
                },
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: 100_000,
                sizes: &sizes,
                allow_std_post_repr: true,
                profile: Some(crate::opts::Profile::ReleaseSpeed),
                call_retargets: None,
                fat_str: false,
            },
        );
        assert_eq!(stats.applied, 6, "all 6 tiny leaves should commit");
        assert_eq!(count_calls(funcs[&caller_name].as_ref().unwrap()), 1);
        assert_eq!(
            speed_probes.load(Ordering::Relaxed),
            1,
            "6 tiny leaves batch into 1 probe and 420 B cold callee rejects in O(1) without probing"
        );
    }
}
