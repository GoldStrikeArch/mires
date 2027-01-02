//! Per-caller site preparation, splicing, cost acceptance, and verification worker.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_object::index_vec::IndexVec;

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::origin::OriginId;
use crate::jir::repr::{
    CarrierCommit, CarrierPolicy, Func, Op, OpKind, PreAbi, RBlockId, RTerm, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{BinaryOp, ConstTree};
use crate::jir::TypeTable;
use crate::opt::graft::{remap_op_kind_values, Callee, CalleeMap};
use crate::ptr_key::InternsKey;

use super::super::cfg::Cfg;
use super::super::copy_elide::FreshOwnedTypeCache;
use super::super::dce::{DceRunOutcome, DceScope};
use super::cost::{
    callee_is_heavy_multi_loop_for_site, callee_is_multi_loop, callee_loop_shape,
    is_blocked_conditional_multi_loop_for_site, is_cold_fallback_site,
    is_compact_inline_always_non_loop_helper, is_speed_const_arg_single_loop_leaf,
    is_speed_early_exit_single_loop_leaf, is_speed_fast_exit_closure_helper,
    is_speed_hot_loop_callee, is_speed_in_loop_tiny_ref_leaf, is_speed_loop_consumed_agg_ctor,
    is_speed_small_in_loop_leaf, is_speed_sole_multi_loop_iter_callee,
    speed_fast_exit_closure_recursive_cap, speed_recursive_caller_cap, BudgetTicket, CostModel,
    SiteCostInput, SiteFlags, SiteReject, SpeedExemptFacts, SpeedExemptQuery,
    SPEED_NON_LOOP_GROWTH_CAP, SPEED_NON_LOOP_INLINE_ALWAYS_DELTA, SPEED_NON_LOOP_TINY_DELTA,
    SPEED_V8_CLIFF_MIN_DELTA, SPEED_V8_HOT_HELPER_CLIFF, SPEED_V8_SMALL_CALLER_BYTES,
};
use super::driver::{
    AcceptedUpdate, CallSiteAbi, CallerIr, CallerState, CallerWorkResult, ImportBackend,
    InlinedBatch, SiteLookup,
};
use super::eligibility::{
    bind_caller_location_param, bounded_iterator_step, callee_always_diverges,
    callee_copies_bytes_from_arg, callee_has_call_free_fast_path, callee_has_copy,
    callee_has_flat_multi_return, callee_has_loop, callee_has_mut_struct_param,
    callee_has_ref_or_slot_param, callee_is_closure, callee_is_inline_leaf,
    callee_is_tiny_for_recursive_caller, callee_is_tiny_sole_mutual_helper,
    callee_may_unlock_payload_merge, callee_returns_pea_aggregate, callee_takes_closure_param,
    callee_total_ops, clean_candidate_scoped, cold_diverging_blocks, count_item_refs,
    is_compact_acyclic_leaf, is_optional_assert, is_small_flat_struct_mutator,
    pure_known_variant_leaf, rewrite_forwarded_track_caller, site_has_const_or_foldable_arg,
    site_has_small_const_int_arg, site_has_str_derived_byte_arg, site_result_consumed_in_loop,
    strip_unused_last_param, trivial_pure_leaf, try_import_assert_panic_dep,
    unused_caller_location, virtualizable, Criterion, SENTINEL_ASSERT_ORIGIN,
};
use super::remap::{InternsDelta, InternsView, MetaRef, PreparedCalleeTemplate, WorkMeta};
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
    Measurement, SameCalleeBatchCx, Site, SiteCapQuery, SiteState, SpeedBatchOutcome,
    MIN_SITE_CHARGE, SHARED_CALLEE_FOOTPRINT, SIZE_CALLER_CAP, SPEED_CALLER_CAP,
    SPEED_COMPACT_LEAF_FOOTPRINT, SPEED_CONST_BOUND_MAX_VAL,
    SPEED_CONST_BOUND_SINGLE_LOOP_CALLER_CAP, SPEED_CONST_BOUND_SINGLE_LOOP_MAX_BYTES,
    SPEED_FAST_PATH_ACCESSOR_FOOTPRINT, SPEED_FLAT_MUTATOR_FOOTPRINT, SPEED_HOT_LOOP_CALLER_CAP,
    SPEED_HOT_LOOP_CLOSURE_CALLER_CAP, SPEED_HOT_LOOP_CLOSURE_FOOTPRINT,
    SPEED_INLINE_ALWAYS_FOOTPRINT, SPEED_INLINE_HINT_FOOTPRINT,
    SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT, SPEED_LOOP_AGG_CTOR_MAX_BYTES,
    SPEED_LOOP_AGG_CTOR_MAX_CALLERS, SPEED_LOOP_CALLEE_FOOTPRINT, SPEED_RECURSIVE_CALLEE_CAP,
    SPEED_RECURSIVE_CALLER_CAP, SPEED_RECURSIVE_COMPACT_LOOP_LEAF_FOOTPRINT,
    SPEED_RECURSIVE_HINT_CALLEE_CAP, SPEED_RECURSIVE_LOOP_CALLER_CAP,
    SPEED_REPR_SOLE_CALLEE_FOOTPRINT, SPEED_REPR_SOLE_CALLER_CAP, SPEED_SHARED_CALLEE_FOOTPRINT,
    SPEED_SINGLE_LOOP_CLOSURE_CALLER_CAP, SPEED_SINGLE_LOOP_CLOSURE_HELPER_FOOTPRINT,
    SPEED_SMALL_SOLE_CALLER_CAP, SPEED_SOLE_CLOSURE_HELPER_FOOTPRINT, SPEED_SOLE_ITER_CALLER_CAP,
    SPEED_SOLE_WRAPPER_CALLER_CAP, SPEED_STR_BYTE_COPY_FOOTPRINT, SPEED_TINY_REF_LEAF_CALLER_CAP,
    SPEED_TRACK_CALLER_SHARED_FOOTPRINT, TRACK_CALLER_SHARED_FOOTPRINT,
};

#[inline]
fn union_carrier_policy(caller: CarrierPolicy, callee: CarrierPolicy) -> CarrierPolicy {
    CarrierCommit::new(caller)
        .union(CarrierCommit::new(callee))
        .policy()
}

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

fn is_speed_v8_cliff_candidate(
    caller: &Func,
    block: RBlockId,
    callee_func: &Func,
    caller_bytes: u64,
    is_sole: bool,
    exempt: bool,
) -> bool {
    !exempt
        && !callee_func.sig.abi.inline.is_always()
        && caller_bytes <= SPEED_V8_SMALL_CALLER_BYTES
        && (is_sole || callee_is_multi_loop(callee_func))
        && is_cold_fallback_site(caller, block)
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

/// Mutable per-caller batching context threaded across size, speed, and same-callee passes.
struct BatchRunCx<'a, 's, 'b, 'm> {
    state: &'a mut CallerState<'b, 'm>,
    probe: &'a mut CallerProbeCx,
    sites: &'s [Site],
    site_states: &'a mut [SiteState],
    lookup: SiteLookup<'s, 'm>,
}

/// Mutable state threaded through recursive cold-capped speed bisection.
struct CappedBisectState<'a> {
    deferred_blocks: &'a mut [bool],
    cap_saturated: &'a mut bool,
    max_cold_limit: u64,
}

struct BatchCleanSpec {
    batch_policy: CarrierPolicy,
    sentinel_origin: Option<OriginId>,
    all_in_place: bool,
    batch_facts: SplicedDceFacts,
}

struct SplicedBatchTrial<'m> {
    trial_spliced: Func,
    trial_meta: WorkMeta<'m>,
    batch_policy: CarrierPolicy,
    sentinel_origin: Option<OriginId>,
    batch_used_pool: bool,
    all_in_place: bool,
    prepared_ops: Vec<(RBlockId, usize, Func, bool)>,
    batch_facts: SplicedDceFacts,
}

struct VerifiedBatchCandidate {
    candidate: VerifiedFunc<PreAbi>,
    clean_info: Option<(DceScope, DceRunOutcome)>,
    current_blocks: usize,
}

struct BatchCommit<'a, 'm> {
    indices: &'a [usize],
    trial_meta: WorkMeta<'m>,
    /// Prepared ops to replay onto the uncleaned caller IR when additional sites remain pending.
    replay_ops: Option<Vec<(RBlockId, usize, Func, bool)>>,
    batch_facts: SplicedDceFacts,
    batch_used_pool: bool,
    all_in_place: bool,
    verified: VerifiedBatchCandidate,
    after: u64,
    refs: BTreeSet<JsName>,
    ticket: BudgetTicket,
    cross_count: u32,
    inlined_non_leaf: bool,
}

#[derive(Clone, Copy, Default)]
struct SpeedSliceFlags(u16);

impl SpeedSliceFlags {
    const ALL_NON_LOOP_TINY: u16 = 1 << 0;
    const ALL_TINY_LEAF: u16 = 1 << 1;
    const ALL_BUDGET_FREE: u16 = 1 << 2;
    const ALL_SOLE: u16 = 1 << 3;
    const ANY_NON_LEAF: u16 = 1 << 4;
    const NEED_UNCLEANED_CURRENT: u16 = 1 << 5;
    const ALL_TINY_FOR_RECURSIVE: u16 = 1 << 6;
    const ALL_FLAT_MUTATOR: u16 = 1 << 7;
    const ALL_NON_LOOP_INLINE_ALWAYS: u16 = 1 << 8;
    const ANY_V8_CLIFF_CANDIDATE: u16 = 1 << 9;

    #[inline]
    const fn has(self, flag: u16) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    const fn with_if(self, flag: u16, cond: bool) -> Self {
        if cond {
            Self(self.0 | flag)
        } else {
            self
        }
    }
}

struct SpeedSliceSummary<'m> {
    trial: SplicedBatchTrial<'m>,
    sum_effective: u64,
    non_loop_count: u64,
    max_rec_caller_cap: u64,
    flags: SpeedSliceFlags,
    cross_count: u32,
    sole_callees: BTreeMap<JsName, u64>,
}

struct SameCalleeBatchInfo<'a, 'm> {
    sites: &'a [Site],
    lookup: SiteLookup<'a, 'm>,
    callee: &'a JsName,
    callee_func: &'a VerifiedFunc<PreAbi>,
    provider: MetaRef<'a>,
    callee_bytes: u64,
    flags: SiteFlags,
}

struct ScreenedInlineSite<'s, 'l> {
    site: &'s Site,
    callee_func: &'l VerifiedFunc<PreAbi>,
    provider: MetaRef<'l>,
    callee_bytes: u64,
    flags: SiteFlags,
    origin: OriginId,
    site_abi: CallSiteAbi,
}

struct PreparedSiteCandidate<'m> {
    imported: WorkMeta<'m>,
    cross_universe: bool,
    candidate: VerifiedFunc<PreAbi>,
    clean_info: Option<(DceScope, DceRunOutcome)>,
    current_blocks: usize,
    kept_prepared: Option<Func>,
    used_in_place: bool,
    spliced_facts: SplicedDceFacts,
}

/// Request inputs for [`CallerWorker::try_inline_sole_caller_batch`].
pub(super) struct SoleCallerBatchReq<'a, 'm> {
    pub(super) callee: &'a JsName,
    pub(super) remaining: &'a [Site],
    pub(super) callee_func: &'a VerifiedFunc<PreAbi>,
    pub(super) provider: MetaRef<'a>,
    pub(super) lookup: SiteLookup<'a, 'm>,
}

/// Request inputs for [`CallerWorker::prepare_callee_for_site`].
pub(super) struct PrepareCalleeReq<'a, 'm> {
    pub(super) callee: &'a JsName,
    pub(super) provider: MetaRef<'a>,
    pub(super) provider_uk: Option<InternsKey<'m>>,
    pub(super) provider_delta: Option<&'a InternsDelta>,
    pub(super) callee_func: &'a Func,
    pub(super) origin: OriginId,
    pub(super) site_abi: CallSiteAbi,
    pub(super) cache_callee: bool,
}

fn replay_prepared_ops(
    state: &mut CallerState<'_, '_>,
    prepared_ops: Vec<(RBlockId, usize, Func, bool)>,
    table: &TypeTable,
    analysis: &CallerAnalysis,
) -> Func {
    let mut next_current = state.take_working_owned();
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
            let res = splice_owned(&mut next_current, blk, op_idx, prepared);
            assert!(
                res.is_ok(),
                "invariant: accepted splice replay must succeed: {res:?}"
            );
        }
    }
    next_current
}

/// One validated op inside a [`ZeroCleanupLeaf`], proving `op.result` is `Some`.
struct LeafOp<'a> {
    result: Callee<ValueId>,
    op: &'a Op,
}

/// Proof witness that a callee is a 1-block pure leaf whose ops cannot unlock additional DCE,
/// copy elision, constant-comparison folding, or cell promotion when inlined with non-foldable
/// arguments.
struct ZeroCleanupLeaf<'a> {
    ret_val: Callee<ValueId>,
    ret_is_aggregate: bool,
    ops: Vec<LeafOp<'a>>,
}

/// Proves whether `callee` is a 1-block pure leaf eligible for zero-cleanup in-place inlining,
/// returning the validated [`ZeroCleanupLeaf`] op list with every op's result [`Callee<ValueId>`].
fn classify_zero_cleanup_leaf<'a>(
    callee: &'a Func,
    table: &TypeTable,
) -> Option<ZeroCleanupLeaf<'a>> {
    if callee.blocks.len() != 1 || !callee.cells.is_empty() || callee.has_invoke() {
        return None;
    }
    let block = &callee.blocks[RBlockId(0)];
    let RTerm::Return(Some(ret_val)) = block.term else {
        return None;
    };
    if block.plain_ops.is_empty() || block.plain_ops.len() > 8 {
        return None;
    }
    let entry_params = callee.params();
    if entry_params.len() + block.plain_ops.len() != callee.values.len() {
        return None;
    }
    let mut defines_ret = false;
    let mut ret_is_aggregate = false;
    let mut ops = Vec::with_capacity(block.plain_ops.len());
    for op in &block.plain_ops {
        let res = op.result?;
        if res == ret_val {
            // Returning a bare constant can unlock constant folding in the caller, so route
            // constant-returning leaves through full `clean_candidate`.
            if matches!(op.kind, OpKind::Const(_)) {
                return None;
            }
            ret_is_aggregate = matches!(op.kind, OpKind::Aggregate { .. });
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
            return None;
        }
        ops.push(LeafOp {
            result: Callee(res),
            op,
        });
    }
    defines_ret.then_some(ZeroCleanupLeaf {
        ret_val: Callee(ret_val),
        ret_is_aggregate,
        ops,
    })
}

/// Whether `callee` is a 1-block pure leaf whose ops cannot unlock additional DCE, copy elision,
/// constant-comparison folding, or cell promotion when spliced with non-foldable arguments.
#[cfg(test)]
pub(super) fn is_zero_cleanup_leaf(callee: &Func, table: &TypeTable) -> bool {
    classify_zero_cleanup_leaf(callee, table).is_some()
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
    let Some(leaf) = classify_zero_cleanup_leaf(callee, table) else {
        return false;
    };
    if func.blocks[block_id].is_invoke_op(at) {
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
    if analysis.used_in_discr_or_copy(call_res) && leaf.ret_is_aggregate {
        return false;
    }
    if func.values[call_res].ty != callee.values[leaf.ret_val.0].ty
        || func.values[call_res].carrier != callee.values[leaf.ret_val.0].carrier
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
    let orig_values_len = func.values.len();
    let orig_call_res_origin = func.values[call_res].origin;

    let mut val_map = CalleeMap::<ValueId>::empty(callee.values.len());
    for (&param, &arg) in entry_params.iter().zip(call_args.iter()) {
        val_map.insert(Callee(param), arg);
    }
    for leaf_op in &leaf.ops {
        if leaf_op.result == leaf.ret_val {
            val_map.insert(leaf_op.result, call_res);
            func.values[call_res].origin = callee.values[leaf_op.result.0].origin;
        } else {
            let def = callee.values[leaf_op.result.0];
            let fresh = func.push_value(def.ty, def.carrier, def.origin);
            val_map.insert(leaf_op.result, fresh);
        }
    }
    let mut inlined_ops = Vec::with_capacity(leaf.ops.len());
    for leaf_op in &leaf.ops {
        let Ok(mapped_res) = val_map.require(leaf_op.result) else {
            func.values.truncate(orig_values_len);
            func.values[call_res].origin = orig_call_res_origin;
            return false;
        };
        let kind = match &leaf_op.op.kind {
            // Rewriting non-cloning param `Move` to `Copy` keeps caller's argument unmoved on
            // later uses and loop backedges while preserving identical runtime semantics.
            OpKind::Move(src) if entry_params.contains(src) => {
                let Ok(mapped_src) = val_map.require(Callee(*src)) else {
                    func.values.truncate(orig_values_len);
                    func.values[call_res].origin = orig_call_res_origin;
                    return false;
                };
                OpKind::Copy(mapped_src)
            }
            other => {
                let mut cloned = other.clone();
                if remap_op_kind_values(&mut cloned, &val_map).is_err() {
                    func.values.truncate(orig_values_len);
                    func.values[call_res].origin = orig_call_res_origin;
                    return false;
                }
                cloned
            }
        };
        inlined_ops.push(Op {
            result: Some(mapped_res),
            origin: leaf_op.op.origin,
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
    fn blocks_cold_diverging(&self) -> bool {
        self.cost.is_speed() || self.config.profile == Some(crate::opts::Profile::ReleaseSpeed)
    }

    #[inline]
    fn site_is_cold_diverging(
        state: &CallerState<'_, '_>,
        site: &Site,
        callee_func: &Func,
    ) -> bool {
        state.is_cold_diverging(site.block) || callee_always_diverges(callee_func)
    }

    fn callee_is_flat_mutator(
        &self,
        lookup: SiteLookup<'_, '_>,
        callee: &JsName,
        callee_func: &Func,
    ) -> bool {
        self.cost.is_speed()
            && lookup.metadata(callee).is_some_and(|meta| {
                is_small_flat_struct_mutator(
                    callee_func,
                    self.backend
                        .callee_view(meta, lookup.delta(callee))
                        .base_types(),
                )
            })
    }

    fn callee_is_closure_func(
        &self,
        lookup: SiteLookup<'_, '_>,
        callee: &JsName,
        callee_func: &Func,
    ) -> bool {
        self.cost.is_speed()
            && lookup.metadata(callee).is_some_and(|meta| {
                callee_is_closure(
                    callee_func,
                    self.backend
                        .callee_view(meta, lookup.delta(callee))
                        .base_types(),
                )
            })
    }

    fn callee_takes_closure_func(
        &self,
        lookup: SiteLookup<'_, '_>,
        callee: &JsName,
        callee_func: &Func,
    ) -> bool {
        self.cost.is_speed()
            && lookup.metadata(callee).is_some_and(|meta| {
                callee_takes_closure_param(
                    callee_func,
                    self.backend
                        .callee_view(meta, lookup.delta(callee))
                        .base_types(),
                )
            })
    }

    fn callee_has_mut_struct_param_func(
        &self,
        lookup: SiteLookup<'_, '_>,
        callee: &JsName,
        callee_func: &Func,
    ) -> bool {
        self.cost.is_speed()
            && lookup.metadata(callee).is_some_and(|meta| {
                callee_has_mut_struct_param(
                    callee_func,
                    self.backend
                        .callee_view(meta, lookup.delta(callee))
                        .base_types(),
                )
            })
    }

    /// Whether `callee` is non-recursive and referenced by at most `max_callers` distinct callers
    /// in the direct callgraph (or is `sole_referrer`).
    fn callee_is_low_fanout(&self, callee: &JsName, is_sole: bool, max_callers: u8) -> bool {
        if is_sole {
            return true;
        }
        if self.recursive.contains(callee) {
            return false;
        }
        let mut count = 0u8;
        for callees in self.config.graph.callees.values() {
            if callees.contains(callee) {
                count += 1;
                if count > max_callers {
                    return false;
                }
            }
        }
        (1..=max_callers).contains(&count)
    }

    /// Whether `callee` is non-recursive and referenced by at most `2` distinct callers in the
    /// direct callgraph (or is `sole_referrer`).
    fn callee_is_tiny_fanout(&self, callee: &JsName, is_sole: bool) -> bool {
        self.callee_is_low_fanout(callee, is_sole, 2)
    }

    /// Whether `site` invokes a compact, acyclic, low-fanout (`<= 4` callers) aggregate
    /// constructor whose returned PEA-eligible aggregate is consumed inside a loop of `caller`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal predicate threading caller CFG, site, callee metadata, and fanout fact"
    )]
    fn site_is_loop_consumed_agg_ctor(
        &self,
        caller: &Func,
        site: &Site,
        looping: &IndexVec<RBlockId, bool>,
        callee: &JsName,
        callee_func: &Func,
        callee_bytes: u64,
        is_sole: bool,
        lookup: SiteLookup<'_, '_>,
    ) -> bool {
        self.cost.is_speed()
            && !self.recursive.contains(callee)
            && callee_bytes <= SPEED_LOOP_AGG_CTOR_MAX_BYTES
            && !callee_has_loop(callee_func)
            && !callee_always_diverges(callee_func)
            && self.callee_is_low_fanout(callee, is_sole, SPEED_LOOP_AGG_CTOR_MAX_CALLERS)
            && lookup.metadata(callee).is_some_and(|meta| {
                callee_returns_pea_aggregate(
                    callee_func,
                    self.backend
                        .callee_view(meta, lookup.delta(callee))
                        .base_types(),
                )
            })
            && site_result_consumed_in_loop(caller, site, looping)
    }

    fn site_is_const_arg_single_loop_leaf(
        &self,
        caller: &Func,
        caller_meta: &WorkMeta<'_>,
        site: &Site,
        callee_func: &Func,
        callee_bytes: u64,
        caller_bytes: u64,
    ) -> bool {
        self.cost.is_speed()
            && callee_bytes <= SPEED_CONST_BOUND_SINGLE_LOOP_MAX_BYTES
            && caller_bytes <= SPEED_CONST_BOUND_SINGLE_LOOP_CALLER_CAP
            && callee_is_inline_leaf(callee_func)
            && callee_loop_shape(callee_func) == (1, 1)
            && site_has_small_const_int_arg(
                caller,
                &self.backend.caller_interns(caller_meta).types,
                site,
                SPEED_CONST_BOUND_MAX_VAL,
            )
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
        site_states: &[SiteState],
        lookup: SiteLookup<'_, '_>,
    ) -> (Vec<usize>, usize, usize, usize) {
        // Back to front within each block, so an earlier splice never moves a later site in
        // the same block (splicing only splits `site.block` and appends new blocks). Under
        // speed-first mode, prioritize:
        //   Tier 0: cold blocks carrying `LOOP_CONSUMED_AGG_CTOR` sites (so iterator constructors
        //           such as `overlaps` inline and fold dead `frontiter`/`backiter` branches BEFORE
        //           in-loop consumers like `filter::fold` are checked against caller caps!),
        //   Tier 1: hot loop blocks (repr-sole-bearing loop blocks first),
        //   Tier 2: cold blocks carrying `repr_sole_exempt` sites (so block-0 sole-caller
        //           aggregate helpers like `[u64; 16]` are never starved by regular cold sites),
        //   Tier 3: remaining cold blocks.
        // Every tier key is strictly per-block so within any block sites stay in descending `op`
        // order.
        let mut block_has_agg_ctor: Vec<bool> = Vec::new();
        let mut block_has_repr_sole: Vec<bool> = Vec::new();
        if self.cost.is_speed() {
            block_has_agg_ctor.resize(state.looping.len(), false);
            block_has_repr_sole.resize(state.looping.len(), false);
            for (idx, site) in sites.iter().enumerate() {
                if !site_states[idx].is_pending() {
                    continue;
                }
                if self.site_is_repr_sole_exempt(state, site, lookup) {
                    block_has_repr_sole[site.block.0 as usize] = true;
                }
                if !state.is_looping(site.block) {
                    if let Some(callee_func) = lookup.func(&site.callee) {
                        if !Self::site_is_cold_diverging(state, site, callee_func) {
                            let callee_bytes =
                                self.size_of(lookup, &site.callee).unwrap_or(u64::MAX);
                            let is_sole = (self.config.sole_referrer)(&site.callee, state.caller);
                            if self.site_is_loop_consumed_agg_ctor(
                                state.current(),
                                site,
                                &state.looping,
                                &site.callee,
                                callee_func,
                                callee_bytes,
                                is_sole,
                                lookup,
                            ) {
                                block_has_agg_ctor[site.block.0 as usize] = true;
                            }
                        }
                    }
                }
            }
        }
        let mut site_order: Vec<usize> = (0..sites.len()).rev().collect();
        if self.cost.is_speed() {
            site_order.sort_by_key(|&idx| {
                let s = &sites[idx];
                let in_loop = state.is_looping(s.block);
                let has_agg_ctor = block_has_agg_ctor[s.block.0 as usize];
                let has_repr = block_has_repr_sole[s.block.0 as usize];
                let tier = if !in_loop && has_agg_ctor {
                    0u8
                } else if in_loop {
                    1u8
                } else if has_repr {
                    2u8
                } else {
                    3u8
                };
                (
                    tier,
                    !has_repr,
                    std::cmp::Reverse(s.block),
                    std::cmp::Reverse(s.op),
                )
            });
        }
        let first_loop = if self.cost.is_speed() {
            site_order
                .iter()
                .position(|&idx| {
                    let b = sites[idx].block;
                    state.is_looping(b) || !block_has_agg_ctor[b.0 as usize]
                })
                .unwrap_or(site_order.len())
        } else {
            0
        };
        let first_cold = if self.cost.is_speed() {
            first_loop
                + site_order[first_loop..]
                    .iter()
                    .position(|&idx| !state.is_looping(sites[idx].block))
                    .unwrap_or(site_order.len() - first_loop)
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
        (site_order, first_loop, first_cold, cold_regular_start)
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
        let caller_interns = self.backend.caller_interns(current_metadata);
        let baseline_scope = DceScope::default();
        let cleaned = clean_candidate_scoped(
            func.as_func().clone(),
            caller_interns,
            func.carrier_policy(),
            None,
            baseline_scope,
            probe_dce.fresh_cache_for(&caller_interns.types),
            self.dce_workspace,
        )
        .ok();
        if let Some(ref res) = cleaned {
            probe_dce.observe_probe(baseline_scope, res.dce, false, SplicedDceFacts::default());
        }
        let probe_func = cleaned.as_ref().map_or(func, |res| &res.verified);
        self.measure_with_pool(caller, probe_func, current_metadata)
            .map(|(bytes, _)| bytes)
    }

    pub(super) fn process_caller(
        &mut self,
        caller: &JsName,
        func: &VerifiedFunc<PreAbi>,
        current_metadata: WorkMeta<'m>,
        sites: &[Site],
        lookup: SiteLookup<'_, 'm>,
    ) -> CallerWorkResult<'m> {
        if !crate::opt::bisect::enabled("inline", caller.as_str()) {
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
        let blocks_cold_div = self.blocks_cold_diverging();
        let mut any_qualifies = false;
        let mut site_states: Vec<SiteState> = sites
            .iter()
            .map(|site| {
                if blocks_cold_div
                    && (cold_diverging.get(site.block).copied().unwrap_or(false)
                        || lookup
                            .func(&site.callee)
                            .is_some_and(|cf| callee_always_diverges(cf)))
                {
                    self.stats.declined_budget += 1;
                    self.stats.decline(InlineDecline::CostRejected);
                    return SiteState::Done;
                }
                match self.qualifies_on(caller, func, &current_metadata, &looping, site, lookup) {
                    Some(criterion) => {
                        any_qualifies = true;
                        SiteState::Pending(criterion)
                    }
                    None => {
                        self.stats.decline(InlineDecline::CostNoOpportunity);
                        SiteState::Done
                    }
                }
            })
            .collect();
        if !any_qualifies
            && !func_has_host_try_call(
                func.as_func(),
                self.backend.caller_interns(&current_metadata),
            )
            && !(self.config.allow_std_post_repr
                && func_has_host_box_borrow_call(
                    func.as_func(),
                    self.backend.caller_interns(&current_metadata),
                ))
        {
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
            ir: CallerIr::Initial {
                func,
                metadata: Box::new(current_metadata),
            },
            current_blocks: func.blocks.len(),
            entry_bytes,
            limit: self.cost.caller_limit(entry_bytes),
            looping,
            cold_diverging,
            probes: 0,
            start_growth,
            peak_budget_checked_delta: None,
            max_rejected_budget_delta: 0,
            has_uncleaned_non_trivial_splice: false,
        };
        let (site_order, first_loop, first_cold, cold_regular_start) =
            self.order_sites_for_caller(&state, sites, &site_states, lookup);
        let mut batch_failed_callees: BTreeSet<JsName> = BTreeSet::new();
        let mut sole_full_batch_tried: BTreeSet<JsName> = BTreeSet::new();
        {
            let mut cx = BatchRunCx {
                state: &mut state,
                probe: &mut probe,
                sites,
                site_states: &mut site_states,
                lookup,
            };
            // In SizeFirst mode (pre-repr Phase O and ReleaseSize), batch distinct single-occurrence
            // trivial pure leaves and small sole-caller helpers into one net-non-growing probe so
            // callers with many tiny helpers avoid N serial `clean_candidate` runs.
            if !self.cost.is_speed() && site_order.len() >= 2 {
                self.try_size_trivial_batch(&mut cx, &site_order);
            }
            // Under ReleaseSpeed, inline loop-consumed aggregate constructors first so constant
            // fields (e.g. `frontiter: null, backiter: null`) fold dead branches and dead calls
            // away before in-loop consumers are evaluated against caller size caps.
            if self.cost.is_speed() && first_loop > 0 {
                self.process_ordered_sites_range(
                    &mut cx,
                    &site_order[..first_loop],
                    &mut batch_failed_callees,
                    &mut sole_full_batch_tried,
                );
            }
            // Under ReleaseSpeed, batch cap- and budget-exempt tiny leaf sites inside loops first,
            // then pack remaining `speed_budget_free` hot-loop leaf sites into headroom-bounded
            // chunks so giant parser loops inline in 1-2 probes instead of N serial probes.
            let loop_slice = &site_order[first_loop..first_cold];
            if self.cost.is_speed() && loop_slice.len() >= 2 {
                let mut hot_deferred = self.try_speed_exempt_batch(&mut cx, loop_slice);
                self.try_speed_hot_loop_leaf_batches(&mut cx, loop_slice, &mut hot_deferred);
            }
            // Process remaining hot loop sites with exact per-site / same-callee precision.
            self.process_ordered_sites_range(
                &mut cx,
                loop_slice,
                &mut batch_failed_callees,
                &mut sole_full_batch_tried,
            );
            // Under ReleaseSpeed, process `repr_sole_exempt`-bearing cold blocks ahead of regular
            // cold batches so sole-caller aggregate helpers (e.g. `[u64; 16]`) are never starved
            // by earlier cold blocks.
            for &site_idx in &site_order[first_cold..cold_regular_start] {
                let Some(criterion) = cx.site_states[site_idx].take_pending() else {
                    continue;
                };
                let need_uncleaned_current = cx.site_states.iter().any(|s| s.is_pending());
                if self.try_inline_site(
                    cx.state,
                    cx.probe,
                    &cx.sites[site_idx],
                    criterion,
                    cx.lookup,
                    need_uncleaned_current,
                ) {
                    sole_full_batch_tried.remove(&cx.sites[site_idx].callee);
                }
            }
            // Under ReleaseSpeed, resolve repeated cold callees first (committing or
            // fast-declining them in O(1) lowerings instead of bisecting heterogeneous chunks
            // full of one rejecting callee), then batch remaining heterogeneous cold sites.
            let cold_slice = &site_order[cold_regular_start..];
            if self.cost.is_speed() && cold_slice.len() >= 2 {
                self.run_speed_cold_prebatch(
                    &mut cx,
                    cold_slice,
                    &mut batch_failed_callees,
                    &mut sole_full_batch_tried,
                );
            }
            self.process_ordered_sites_range(
                &mut cx,
                cold_slice,
                &mut batch_failed_callees,
                &mut sole_full_batch_tried,
            );
        }

        self.try_sole_caller_batches(
            &mut state,
            &mut probe.dce,
            sites,
            &sole_full_batch_tried,
            lookup,
        );
        self.try_inline_host_try_extern_closures(&mut state, &mut probe.dce, lookup);
        if self.config.allow_std_post_repr {
            self.try_inline_host_box_borrow_closures(&mut state, &mut probe.dce, lookup);
        }

        let entry_bytes = state.entry_bytes;
        let peak_budget_checked_delta = state.peak_budget_checked_delta;
        let max_rejected_budget_delta = state.max_rejected_budget_delta;
        CallerWorkResult {
            accepted: state.into_accepted(),
            entry_bytes,
            net_growth_charged: self.cost.growth - start_growth,
            peak_budget_checked_delta,
            max_rejected_budget_delta,
            stats: std::mem::take(&mut self.stats),
            mutual_inlined: std::mem::take(&mut self.mutual_inlined),
        }
    }

    fn process_ordered_sites_range(
        &mut self,
        cx: &mut BatchRunCx<'_, '_, '_, 'm>,
        order_slice: &[usize],
        batch_failed_callees: &mut BTreeSet<JsName>,
        sole_full_batch_tried: &mut BTreeSet<JsName>,
    ) {
        let empty_blocked: &[bool] = &[];
        for pos in 0..order_slice.len() {
            let site_idx = order_slice[pos];
            if cx.site_states[site_idx].is_done() {
                continue;
            }
            if self.try_same_callee_batch_at(
                cx.state,
                cx.probe,
                cx.sites,
                &order_slice[pos..],
                SameCalleeBatchCx {
                    site_states: cx.site_states,
                    failed_callees: batch_failed_callees,
                    sole_full_batch_tried,
                    pre_blocked_blocks: empty_blocked,
                },
                cx.lookup,
            ) {
                continue;
            }
            let Some(criterion) = cx.site_states[site_idx].take_pending() else {
                continue;
            };
            let need_uncleaned_current = cx.site_states.iter().any(|s| s.is_pending());
            if self.try_inline_site(
                cx.state,
                cx.probe,
                &cx.sites[site_idx],
                criterion,
                cx.lookup,
                need_uncleaned_current,
            ) {
                sole_full_batch_tried.remove(&cx.sites[site_idx].callee);
            }
        }
    }

    fn run_speed_cold_prebatch(
        &mut self,
        cx: &mut BatchRunCx<'_, '_, '_, 'm>,
        cold_slice: &[usize],
        batch_failed_callees: &mut BTreeSet<JsName>,
        sole_full_batch_tried: &mut BTreeSet<JsName>,
    ) {
        if cold_slice.len() >= 4 {
            let mut cold_counts: BTreeMap<&JsName, usize> = BTreeMap::new();
            for &idx in cold_slice {
                if cx.site_states[idx].is_pending() {
                    *cold_counts.entry(&cx.sites[idx].callee).or_default() += 1;
                }
            }
            let mut pre_blocked = vec![false; cx.state.looping.len()];
            for pos in 0..cold_slice.len() {
                let site_idx = cold_slice[pos];
                if cx.site_states[site_idx].is_done() {
                    continue;
                }
                let site = &cx.sites[site_idx];
                if !pre_blocked[site.block.0 as usize]
                    && cold_counts.get(&site.callee).copied().unwrap_or(0) >= 4
                    && self.try_same_callee_batch_at(
                        cx.state,
                        cx.probe,
                        cx.sites,
                        &cold_slice[pos..],
                        SameCalleeBatchCx {
                            site_states: cx.site_states,
                            failed_callees: batch_failed_callees,
                            sole_full_batch_tried,
                            pre_blocked_blocks: &pre_blocked,
                        },
                        cx.lookup,
                    )
                {
                    continue;
                }
                if cx.site_states[site_idx].is_pending() {
                    pre_blocked[site.block.0 as usize] = true;
                }
            }
        }
        self.try_speed_cold_batches(cx, cold_slice);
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
            if self.blocks_cold_diverging()
                && (callee_always_diverges(callee_func)
                    || remaining
                        .iter()
                        .any(|site| state.is_cold_diverging(site.block)))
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
                    SoleCallerBatchReq {
                        callee,
                        remaining: &remaining,
                        callee_func,
                        provider,
                        lookup,
                    },
                )
            }) {
                Ok(batch) => {
                    if let Some(ticket) = batch.ticket {
                        self.commit_ticket(state, ticket);
                    }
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
    fn collect_size_trivial_batch(
        &mut self,
        state: &CallerState<'_, 'm>,
        sites: &[Site],
        site_order: &[usize],
        site_states: &[SiteState],
        lookup: SiteLookup<'_, 'm>,
    ) -> Vec<usize> {
        let mut callee_counts: BTreeMap<&JsName, usize> = BTreeMap::new();
        for &idx in site_order {
            if site_states[idx].is_pending() {
                *callee_counts.entry(&sites[idx].callee).or_default() += 1;
            }
        }
        let mut batch: Vec<usize> = Vec::new();
        let mut blocked_blocks = vec![false; state.looping.len()];
        let mut est_bytes = 0u64;
        let headroom = state.limit.saturating_sub(state.bytes());
        for &idx in site_order {
            if site_states[idx].is_done() {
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
        batch
    }

    fn verify_or_clean_batch(
        &mut self,
        trial_spliced: Func,
        trial_meta: &WorkMeta<'m>,
        spec: BatchCleanSpec,
        probe: &mut CallerProbeCx,
    ) -> Option<VerifiedBatchCandidate> {
        let caller_interns = self.backend.caller_interns(trial_meta);
        let current_blocks = trial_spliced.blocks.len();
        if spec.all_in_place && spec.sentinel_origin.is_none() {
            let verified = crate::profile::time("inline.splice_verify", || {
                trial_spliced.into_verified_carriers_with_interns::<PreAbi>(
                    caller_interns,
                    spec.batch_policy,
                )
            })
            .ok()?;
            return Some(VerifiedBatchCandidate {
                candidate: verified,
                clean_info: None,
                current_blocks,
            });
        }
        if run_pre_clean_splice_verify()
            && crate::profile::time("inline.splice_verify", || {
                trial_spliced
                    .verify_carriers_with_interns(caller_interns, spec.batch_policy)
                    .is_err()
            })
        {
            return None;
        }
        let scope = probe.dce.scope_for_probe(spec.batch_facts);
        let cleaned = crate::profile::time("inline.clean_candidate", || {
            clean_candidate_scoped(
                trial_spliced,
                caller_interns,
                spec.batch_policy,
                spec.sentinel_origin,
                scope,
                probe.dce.fresh_cache_for(&caller_interns.types),
                self.dce_workspace,
            )
        })
        .ok()?;
        Some(VerifiedBatchCandidate {
            candidate: cleaned.verified,
            clean_info: Some((scope, cleaned.dce)),
            current_blocks,
        })
    }

    fn commit_accepted_batch(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &mut CallerProbeCx,
        site_states: &mut [SiteState],
        commit: BatchCommit<'_, 'm>,
    ) {
        if let Some((scope, outcome)) = commit.verified.clean_info {
            probe
                .dce
                .observe_probe(scope, outcome, true, commit.batch_facts);
        }
        for &idx in commit.indices {
            site_states[idx] = SiteState::Done;
        }
        self.commit_ticket(state, commit.ticket);
        self.stats.cross_object_applied += commit.cross_count;
        let next_current = match (commit.verified.clean_info.is_some(), commit.replay_ops) {
            (true, Some(prepared_ops)) => {
                let replay_table = &self.backend.caller_interns(&commit.trial_meta).types;
                Some(replay_prepared_ops(
                    state,
                    prepared_ops,
                    replay_table,
                    &probe.analysis,
                ))
            }
            _ => None,
        };
        state.record_accepted(AcceptedUpdate {
            current: next_current,
            current_blocks: commit.verified.current_blocks,
            func: commit.verified.candidate,
            metadata: commit.trial_meta,
            bytes: commit.after,
            refs: commit.refs,
            sites_applied: commit.indices.len() as u32,
            used_pool_interns: commit.batch_used_pool,
            inlined_non_leaf: commit.inlined_non_leaf,
            trivial_leaf_only: commit.all_in_place,
        });
    }

    fn try_size_trivial_batch(
        &mut self,
        cx: &mut BatchRunCx<'_, '_, '_, 'm>,
        site_order: &[usize],
    ) {
        if cx.state.probe_budget_exhausted() || cx.state.bytes() >= cx.state.limit {
            return;
        }
        let batch = self.collect_size_trivial_batch(
            cx.state,
            cx.sites,
            site_order,
            cx.site_states,
            cx.lookup,
        );
        if batch.len() < 2 {
            return;
        }
        let caller_uk = cx.state.metadata().universe_key();
        let caller_universe = cx.state.metadata().universe;
        let current_bytes = cx.state.bytes();
        let mut trial_spliced = cx.state.current().clone();
        let mut trial_meta = cx.state.metadata().clone();
        let mut batch_policy = cx.state.carrier_policy();
        let mut sentinel_origin: Option<OriginId> = None;
        let mut batch_used_pool = cx.state.used_pool_interns();
        let mut sum_callee_bytes: u64 = 0;
        let mut any_non_leaf = false;
        let mut cross_count = 0u32;
        let mut all_in_place = !cx.state.has_uncleaned_non_trivial_splice;
        let mut sole_callees: BTreeMap<JsName, u64> = BTreeMap::new();
        let need_uncleaned_current =
            cx.site_states.iter().filter(|s| s.is_pending()).count() > batch.len();
        let mut prepared_ops: Vec<(RBlockId, usize, Func, bool)> = if need_uncleaned_current {
            Vec::with_capacity(batch.len())
        } else {
            Vec::new()
        };
        let mut batch_facts = SplicedDceFacts::default();

        for &idx in &batch {
            let site = &cx.sites[idx];
            let (Some(callee_func), Some(provider)) = (
                cx.lookup.func(&site.callee),
                cx.lookup.metadata(&site.callee),
            ) else {
                return;
            };
            batch_policy = union_carrier_policy(batch_policy, callee_func.carrier_policy());
            let callee_bytes = self.size_of(cx.lookup, &site.callee).unwrap_or(u64::MAX);
            if (self.config.sole_referrer)(&site.callee, cx.state.caller) {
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
                        PrepareCalleeReq {
                            callee: &site.callee,
                            provider,
                            provider_uk: cx.lookup.universe_key(&site.callee),
                            provider_delta: cx.lookup.delta(&site.callee),
                            callee_func,
                            origin,
                            site_abi,
                            cache_callee,
                        },
                    )
                })
            else {
                return;
            };
            batch_used_pool |= site_cross || self.committed_universes.contains(&caller_uk);
            cross_count += u32::from(Self::is_cross_object(
                caller_universe,
                cx.lookup,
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
                    &cx.probe.analysis,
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
                if splice(&mut trial_spliced, site.block, site.op, &prepared).is_err() {
                    return;
                }
                prepared_ops.push((site.block, site.op, prepared, false));
            } else if splice_owned(&mut trial_spliced, site.block, site.op, prepared).is_err() {
                return;
            }
        }

        let Some(verified) = self.verify_or_clean_batch(
            trial_spliced,
            &trial_meta,
            BatchCleanSpec {
                batch_policy,
                sentinel_origin,
                all_in_place,
                batch_facts,
            },
            cx.probe,
        ) else {
            return;
        };
        cx.state.probes = cx.state.probes.saturating_add(1);
        let Some((after, refs)) = crate::profile::time("inline.measure", || {
            self.measure_with_pool(cx.state.caller, &verified.candidate, &trial_meta)
        }) else {
            if let Some((scope, outcome)) = verified.clean_info {
                cx.probe
                    .dce
                    .observe_probe(scope, outcome, false, batch_facts);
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
            && after <= cx.state.limit
            && after <= current_bytes.saturating_add(sum_callee_bytes)
        {
            if let Some(ticket) = self.cost.try_batch_ticket(0, true, true) {
                self.commit_accepted_batch(
                    cx.state,
                    cx.probe,
                    cx.site_states,
                    BatchCommit {
                        indices: &batch,
                        trial_meta,
                        replay_ops: need_uncleaned_current.then_some(prepared_ops),
                        batch_facts,
                        batch_used_pool,
                        all_in_place,
                        verified,
                        after,
                        refs,
                        ticket,
                        cross_count,
                        inlined_non_leaf: any_non_leaf,
                    },
                );
                return;
            }
        }
        if let Some((scope, outcome)) = verified.clean_info {
            cx.probe
                .dce
                .observe_probe(scope, outcome, false, batch_facts);
        }
    }

    /// Under `ReleaseSpeed`, commits all cap- and budget-exempt `speed_tiny_exempt` sites in
    /// `slice_order` in one shot (bisecting only on rare verification failures), respecting
    /// same-block descending `op` ordering. Returns the blocks deferred by bisection.
    fn try_speed_exempt_batch(
        &mut self,
        cx: &mut BatchRunCx<'_, '_, '_, 'm>,
        slice_order: &[usize],
    ) -> Vec<bool> {
        let mut deferred_blocks = vec![false; cx.state.looping.len()];
        if cx.state.probe_budget_exhausted() {
            return deferred_blocks;
        }
        let caller_recursive = self.recursive.contains(cx.state.caller);
        let exempt_headroom = cx
            .state
            .speed_exempt_limit()
            .saturating_sub(cx.state.bytes());
        if exempt_headroom == 0 {
            return deferred_blocks;
        }
        let mut exempt: Vec<usize> = Vec::new();
        let mut blocked_blocks = vec![false; cx.state.looping.len()];
        let mut est_bytes = 0u64;
        let mut batch_all_non_loop_tiny = true;
        for &idx in slice_order {
            if cx.site_states[idx].is_done() {
                continue;
            }
            let site = &cx.sites[idx];
            let in_loop = cx.state.is_looping(site.block);
            let cb = self.size_of(cx.lookup, &site.callee).unwrap_or(u64::MAX);
            let non_loop_budget_ok = in_loop
                || caller_recursive
                || cx
                    .state
                    .bytes()
                    .saturating_add(est_bytes)
                    .saturating_add(cb)
                    <= SPEED_NON_LOOP_GROWTH_CAP
                || (batch_all_non_loop_tiny && cb <= SPEED_NON_LOOP_TINY_DELTA as u64)
                || est_bytes.saturating_add(cb) <= SPEED_NON_LOOP_TINY_DELTA as u64;
            let is_small_sole = cx.state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP
                && cb <= 512
                && (self.config.sole_referrer)(&site.callee, cx.state.caller);
            let ok_exempt = !site.host_boundary
                && !self.recursive.contains(&site.callee)
                && !blocked_blocks[site.block.0 as usize]
                && cx.lookup.func(&site.callee).is_some_and(|cf| {
                    if Self::site_is_cold_diverging(cx.state, site, cf) {
                        return false;
                    }
                    let tiny_exempt = is_speed_tiny_exempt(cf, cb, trivial_pure_leaf(cf));
                    let tiny_for_rec = tiny_exempt || callee_is_tiny_for_recursive_caller(cf);
                    let flat_mutator = cb <= SPEED_FLAT_MUTATOR_FOOTPRINT
                        && cx.state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP
                        && self.callee_is_flat_mutator(cx.lookup, &site.callee, cf);
                    let rec_caller_cap = speed_recursive_caller_cap(in_loop, cf, cb);
                    let rec_ok = !caller_recursive
                        || tiny_for_rec
                        || cx
                            .state
                            .bytes()
                            .saturating_add(est_bytes)
                            .saturating_add(cb)
                            <= rec_caller_cap;
                    rec_ok
                        && (non_loop_budget_ok || flat_mutator)
                        && (is_small_sole || tiny_exempt || flat_mutator)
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
            self.apply_speed_exempt_bisect(cx, &exempt, &mut deferred_blocks);
        }
        deferred_blocks
    }

    /// Under `ReleaseSpeed`, packs `speed_budget_free` hot-loop leaf sites (`in_loop &&
    /// callee_is_leaf && callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT`) into headroom-bounded
    /// chunks against `state.limit.max(SPEED_HOT_LOOP_CALLER_CAP)` and commits each chunk in one
    /// probe (bisecting on overflow/failure).
    fn try_speed_hot_loop_leaf_batches(
        &mut self,
        cx: &mut BatchRunCx<'_, '_, '_, 'm>,
        hot_order: &[usize],
        deferred_blocks: &mut [bool],
    ) {
        if cx.state.probe_budget_exhausted() {
            return;
        }
        let max_hot_limit = cx.state.limit.max(SPEED_HOT_LOOP_CALLER_CAP);
        if cx.state.bytes() >= max_hot_limit {
            return;
        }
        let mut hot_leaves: Vec<usize> = Vec::new();
        {
            let mut blocked_blocks = deferred_blocks.to_vec();
            for &idx in hot_order {
                if cx.site_states[idx].is_done() {
                    continue;
                }
                let site = &cx.sites[idx];
                let cb = self.size_of(cx.lookup, &site.callee).unwrap_or(u64::MAX);
                let ok_hot_leaf = !site.host_boundary
                    && !self.recursive.contains(&site.callee)
                    && !blocked_blocks[site.block.0 as usize]
                    && cx.lookup.func(&site.callee).is_some_and(|cf| {
                        !callee_always_diverges(cf)
                            && is_speed_hot_loop_callee(
                                cf,
                                cb,
                                self.callee_has_multi_ret(cx.lookup, &site.callee, cf),
                                site_conditional_in_loop(cx.state.current(), site.block, true, cf),
                            )
                    })
                    && !self.site_is_repr_sole_exempt(cx.state, site, cx.lookup);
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
            if cx.state.probe_budget_exhausted() {
                break;
            }
            let headroom = max_hot_limit.saturating_sub(cx.state.bytes());
            if headroom == 0 {
                break;
            }
            if deferred_blocks[cx.sites[hot_leaves[cursor]].block.0 as usize] {
                cursor += 1;
                continue;
            }
            let mut end = cursor;
            let mut est = 0u64;
            while end < hot_leaves.len() && end - cursor < 64 {
                let s = &cx.sites[hot_leaves[end]];
                if deferred_blocks[s.block.0 as usize] {
                    break;
                }
                let cb = self.size_of(cx.lookup, &s.callee).unwrap_or(u64::MAX);
                if end > cursor
                    && cx.sites[hot_leaves[end - 1]].block != s.block
                    && est.saturating_add(cb) > headroom
                {
                    break;
                }
                est = est.saturating_add(cb);
                end += 1;
            }
            let slice = &hot_leaves[cursor..end];
            if slice.len() >= 2 {
                self.apply_speed_hot_leaf_bisect(cx, slice, deferred_blocks);
            } else {
                for &idx in slice {
                    deferred_blocks[cx.sites[idx].block.0 as usize] = true;
                }
            }
            cursor = end.max(cursor + 1);
        }
    }

    fn apply_speed_hot_leaf_bisect(
        &mut self,
        cx: &mut BatchRunCx<'_, '_, '_, 'm>,
        slice: &[usize],
        deferred_blocks: &mut [bool],
    ) {
        if slice.len() < 2
            || cx.state.probe_budget_exhausted()
            || slice
                .iter()
                .any(|&idx| deferred_blocks[cx.sites[idx].block.0 as usize])
        {
            for &idx in slice {
                deferred_blocks[cx.sites[idx].block.0 as usize] = true;
            }
            return;
        }
        if matches!(
            self.try_commit_speed_slice(cx, slice, false),
            SpeedBatchOutcome::Committed
        ) {
            return;
        }
        if slice.len() < 4 || cx.state.probe_budget_exhausted() {
            for &idx in slice {
                deferred_blocks[cx.sites[idx].block.0 as usize] = true;
            }
            return;
        }
        let mid = split_slice_mid(cx.sites, slice);
        self.apply_speed_hot_leaf_bisect(cx, &slice[..mid], deferred_blocks);
        self.apply_speed_hot_leaf_bisect(cx, &slice[mid..], deferred_blocks);
    }

    /// Under `ReleaseSpeed`, batches cold sites in callers with `>= 2` cold sites: first commits
    /// all cap-exempt tiny leaf sites in one shot (bisecting only on rare verification failures),
    /// then packs non-exempt cold sites into headroom-bounded chunks and stops re-lowering once
    /// the caller's hard size cap is saturated.
    fn try_speed_cold_batches(
        &mut self,
        cx: &mut BatchRunCx<'_, '_, '_, 'm>,
        cold_order: &[usize],
    ) {
        // Phase 1: commit all cold `speed_tiny_exempt` sites (no caller-cap or global-budget
        // limit), respecting same-block descending `op` ordering.
        let mut deferred_blocks = self.try_speed_exempt_batch(cx, cold_order);

        // Phase 2: pack remaining cold non-exempt sites into headroom-bounded chunks against the
        // exact upper bound on `size_limit` for any cold non-exempt site in `evaluate_site`.
        let mut cold_capped: Vec<usize> = Vec::new();
        {
            let mut blocked_blocks = deferred_blocks.clone();
            for &idx in cold_order {
                if cx.site_states[idx].is_done() {
                    continue;
                }
                let site = &cx.sites[idx];
                let Some(callee_func) = cx.lookup.func(&site.callee) else {
                    blocked_blocks[site.block.0 as usize] = true;
                    continue;
                };
                if site.host_boundary
                    || self.recursive.contains(&site.callee)
                    || blocked_blocks[site.block.0 as usize]
                    || Self::site_is_cold_diverging(cx.state, site, callee_func)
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
        let caller_recursive = self.recursive.contains(cx.state.caller);
        let max_cold_limit = if caller_recursive {
            SPEED_RECURSIVE_CALLER_CAP
        } else {
            cx.state.limit.max(SPEED_HOT_LOOP_CALLER_CAP)
        };
        let mut cursor = 0usize;
        let mut cap_saturated = cx.state.bytes() > max_cold_limit.saturating_add(512);
        while cursor < cold_capped.len() {
            if cx.state.probe_budget_exhausted() {
                for &idx in &cold_capped[cursor..] {
                    if self.site_is_repr_sole_exempt(cx.state, &cx.sites[idx], cx.lookup) {
                        continue;
                    }
                    cx.site_states[idx] = SiteState::Done;
                    self.stats.declined_budget += 1;
                    self.stats.decline(InlineDecline::CostRejected);
                }
                break;
            }
            let headroom = max_cold_limit.saturating_sub(cx.state.bytes());
            if cap_saturated {
                let idx = cold_capped[cursor];
                let cb = self
                    .size_of(cx.lookup, &cx.sites[idx].callee)
                    .unwrap_or(u64::MAX);
                let is_sole = (self.config.sole_referrer)(&cx.sites[idx].callee, cx.state.caller);
                let is_small_sole =
                    cx.state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP && cb <= 512 && is_sole;
                let is_shrink_candidate = cx.state.bytes() <= SIZE_CALLER_CAP
                    && (is_sole || cb <= SPEED_SHARED_CALLEE_FOOTPRINT);
                let is_repr_sole =
                    self.site_is_repr_sole_exempt(cx.state, &cx.sites[idx], cx.lookup);
                if !is_small_sole
                    && !is_shrink_candidate
                    && !is_repr_sole
                    && cb > headroom.saturating_add(128)
                {
                    cx.site_states[idx] = SiteState::Done;
                    self.stats.declined_budget += 1;
                    self.stats.decline(InlineDecline::CostRejected);
                } else {
                    deferred_blocks[cx.sites[idx].block.0 as usize] = true;
                }
                cursor += 1;
                continue;
            }
            if deferred_blocks[cx.sites[cold_capped[cursor]].block.0 as usize] {
                cursor += 1;
                continue;
            }
            let first_cb = self
                .size_of(cx.lookup, &cx.sites[cold_capped[cursor]].callee)
                .unwrap_or(u64::MAX);
            if headroom == 0 || first_cb > headroom.saturating_add(128) {
                let mut end = cursor;
                while end < cold_capped.len() && end - cursor < 32 {
                    let s = &cx.sites[cold_capped[end]];
                    let cb = self.size_of(cx.lookup, &s.callee).unwrap_or(u64::MAX);
                    let is_sole = (self.config.sole_referrer)(&s.callee, cx.state.caller);
                    let is_small_sole =
                        cx.state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP && cb <= 512 && is_sole;
                    let is_shrink_candidate = cx.state.bytes() <= SIZE_CALLER_CAP
                        && (is_sole || cb <= SPEED_SHARED_CALLEE_FOOTPRINT);
                    let is_repr_sole = self.site_is_repr_sole_exempt(cx.state, s, cx.lookup);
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
                    match self.try_commit_speed_slice(cx, slice, false) {
                        SpeedBatchOutcome::Committed => {}
                        SpeedBatchOutcome::CapOverflow => {
                            cap_saturated = true;
                            for &idx in slice {
                                cx.site_states[idx] = SiteState::Done;
                                self.stats.declined_budget += 1;
                                self.stats.decline(InlineDecline::CostRejected);
                            }
                        }
                        SpeedBatchOutcome::Failed => {
                            for &idx in slice {
                                deferred_blocks[cx.sites[idx].block.0 as usize] = true;
                            }
                        }
                    }
                } else {
                    for &idx in slice {
                        deferred_blocks[cx.sites[idx].block.0 as usize] = true;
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
                && cx.state.bytes() > SPEED_NON_LOOP_GROWTH_CAP
                && first_cb <= SPEED_NON_LOOP_TINY_DELTA as u64;
            let batch_headroom = if caller_recursive || tiny_above_non_loop {
                headroom
            } else {
                SPEED_NON_LOOP_GROWTH_CAP
                    .saturating_sub(cx.state.bytes())
                    .max(SPEED_NON_LOOP_TINY_DELTA as u64)
                    .min(headroom)
            };
            let mut end = cursor;
            let mut est = 0u64;
            while end < cold_capped.len() && end - cursor < 64 {
                let s = &cx.sites[cold_capped[end]];
                if deferred_blocks[s.block.0 as usize] {
                    break;
                }
                let cb = self.size_of(cx.lookup, &s.callee).unwrap_or(u64::MAX);
                if tiny_above_non_loop && cb > SPEED_NON_LOOP_TINY_DELTA as u64 {
                    break;
                }
                if end > cursor
                    && cx.sites[cold_capped[end - 1]].block != s.block
                    && est.saturating_add(cb) > batch_headroom
                {
                    break;
                }
                est = est.saturating_add(cb);
                end += 1;
            }
            let slice = &cold_capped[cursor..end];
            if slice.len() >= 2 {
                let mut bisect = CappedBisectState {
                    deferred_blocks: &mut deferred_blocks,
                    cap_saturated: &mut cap_saturated,
                    max_cold_limit,
                };
                self.apply_speed_capped_bisect(cx, slice, &mut bisect);
            } else {
                for &idx in slice {
                    deferred_blocks[cx.sites[idx].block.0 as usize] = true;
                }
            }
            cursor = end.max(cursor + 1);
        }
    }

    fn apply_speed_exempt_bisect(
        &mut self,
        cx: &mut BatchRunCx<'_, '_, '_, 'm>,
        slice: &[usize],
        deferred_blocks: &mut [bool],
    ) {
        if slice.len() < 2
            || cx.state.probe_budget_exhausted()
            || slice
                .iter()
                .any(|&idx| deferred_blocks[cx.sites[idx].block.0 as usize])
        {
            for &idx in slice {
                deferred_blocks[cx.sites[idx].block.0 as usize] = true;
            }
            return;
        }
        if matches!(
            self.try_commit_speed_slice(cx, slice, true),
            SpeedBatchOutcome::Committed
        ) {
            return;
        }
        if slice.len() < 4 || cx.state.probe_budget_exhausted() {
            for &idx in slice {
                deferred_blocks[cx.sites[idx].block.0 as usize] = true;
            }
            return;
        }
        let mid = split_slice_mid(cx.sites, slice);
        self.apply_speed_exempt_bisect(cx, &slice[..mid], deferred_blocks);
        self.apply_speed_exempt_bisect(cx, &slice[mid..], deferred_blocks);
    }

    fn apply_speed_capped_bisect(
        &mut self,
        cx: &mut BatchRunCx<'_, '_, '_, 'm>,
        slice: &[usize],
        bisect: &mut CappedBisectState<'_>,
    ) {
        if slice.len() < 2
            || cx.state.probe_budget_exhausted()
            || slice
                .iter()
                .any(|&idx| bisect.deferred_blocks[cx.sites[idx].block.0 as usize])
        {
            for &idx in slice {
                bisect.deferred_blocks[cx.sites[idx].block.0 as usize] = true;
            }
            return;
        }
        match self.try_commit_speed_slice(cx, slice, false) {
            SpeedBatchOutcome::Committed => return,
            SpeedBatchOutcome::CapOverflow => {
                let headroom = bisect.max_cold_limit.saturating_sub(cx.state.bytes());
                if slice.iter().all(|&idx| {
                    let cb = self
                        .size_of(cx.lookup, &cx.sites[idx].callee)
                        .unwrap_or(u64::MAX);
                    let is_small_sole = cx.state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP
                        && cb <= 512
                        && (self.config.sole_referrer)(&cx.sites[idx].callee, cx.state.caller);
                    let is_repr_sole =
                        self.site_is_repr_sole_exempt(cx.state, &cx.sites[idx], cx.lookup);
                    !is_small_sole && !is_repr_sole && cb > headroom.saturating_add(128)
                }) {
                    *bisect.cap_saturated = true;
                    for &idx in slice {
                        cx.site_states[idx] = SiteState::Done;
                        self.stats.declined_budget += 1;
                        self.stats.decline(InlineDecline::CostRejected);
                    }
                    return;
                }
            }
            SpeedBatchOutcome::Failed => {}
        }
        if slice.len() < 4 || cx.state.probe_budget_exhausted() {
            for &idx in slice {
                bisect.deferred_blocks[cx.sites[idx].block.0 as usize] = true;
            }
            return;
        }
        let mid = split_slice_mid(cx.sites, slice);
        self.apply_speed_capped_bisect(cx, &slice[..mid], bisect);
        self.apply_speed_capped_bisect(cx, &slice[mid..], bisect);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "evaluates trial splice, DCE cleanup, and speed slice cost thresholds in one transactional scope"
    )]
    fn splice_speed_slice(
        &mut self,
        cx: &BatchRunCx<'_, '_, '_, 'm>,
        slice: &[usize],
    ) -> Option<SpeedSliceSummary<'m>> {
        let caller_uk = cx.state.metadata().universe_key();
        let caller_universe = cx.state.metadata().universe;
        let current_bytes = cx.state.bytes();
        let mut trial_spliced = cx.state.current().clone();
        let mut trial_meta = cx.state.metadata().clone();
        let mut batch_policy = cx.state.carrier_policy();
        let mut sentinel_origin: Option<OriginId> = None;
        let mut batch_used_pool = cx.state.used_pool_interns();
        let mut sum_effective: u64 = 0;
        let mut non_loop_count: u64 = 0;
        let mut all_non_loop_tiny = true;
        let mut all_non_loop_inline_always = true;
        let mut all_tiny_leaf = true;
        let mut all_budget_free = true;
        let mut all_sole = true;
        let mut any_non_leaf = false;
        let mut all_tiny_for_recursive = true;
        let mut max_rec_caller_cap = SPEED_RECURSIVE_LOOP_CALLER_CAP;
        let mut all_flat_mutator = true;
        let mut any_v8_cliff_candidate = false;
        let mut all_in_place = !cx.state.has_uncleaned_non_trivial_splice;
        let caller_recursive = self.recursive.contains(cx.state.caller);
        let mut cross_count = 0u32;
        let mut sole_callees: BTreeMap<JsName, u64> = BTreeMap::new();
        let need_uncleaned_current =
            cx.site_states.iter().filter(|s| s.is_pending()).count() > slice.len();
        let mut prepared_ops: Vec<(RBlockId, usize, Func, bool)> = if need_uncleaned_current {
            Vec::with_capacity(slice.len())
        } else {
            Vec::new()
        };
        let mut batch_facts = SplicedDceFacts::default();

        for &idx in slice {
            let site = &cx.sites[idx];
            let in_loop = cx.state.is_looping(site.block);
            let callee_func = cx.lookup.func(&site.callee)?;
            batch_policy = union_carrier_policy(batch_policy, callee_func.carrier_policy());
            if self.cost.is_speed() && Self::site_is_cold_diverging(cx.state, site, callee_func) {
                return None;
            }
            let provider = cx.lookup.metadata(&site.callee)?;
            let callee_bytes = self.size_of(cx.lookup, &site.callee).unwrap_or(u64::MAX);
            let is_sole = (self.config.sole_referrer)(&site.callee, cx.state.caller);
            let conditional_in_loop =
                site_conditional_in_loop(cx.state.current(), site.block, in_loop, callee_func);
            let site_iter_flags = SiteFlags::default()
                .with_if(SiteFlags::IS_SOLE, is_sole)
                .with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive)
                .with_if(SiteFlags::IN_LOOP, in_loop)
                .with_if(SiteFlags::CONDITIONAL_IN_LOOP, conditional_in_loop)
                .with_if(
                    SiteFlags::CALLEE_MUT_STRUCT_PARAM,
                    self.callee_has_mut_struct_param_func(cx.lookup, &site.callee, callee_func),
                )
                .with_if(
                    SiteFlags::CALLEE_IS_CLOSURE,
                    self.callee_is_closure_func(cx.lookup, &site.callee, callee_func),
                )
                .with_if(
                    SiteFlags::TINY_FANOUT,
                    self.callee_is_tiny_fanout(&site.callee, is_sole),
                );
            if self.cost.is_speed()
                && in_loop
                && callee_is_heavy_multi_loop_for_site(
                    site_iter_flags,
                    callee_func,
                    callee_bytes,
                    current_bytes,
                )
            {
                return None;
            }
            let trivial_leaf = trivial_pure_leaf(callee_func);
            let speed_tiny_exempt = is_speed_tiny_exempt(callee_func, callee_bytes, trivial_leaf);
            let tiny_for_rec =
                speed_tiny_exempt || callee_is_tiny_for_recursive_caller(callee_func);
            if self.cost.is_speed() && caller_recursive && !tiny_for_rec && !in_loop {
                let max_rec_callee = if callee_func.sig.abi.inline.wants_inline() {
                    SPEED_RECURSIVE_HINT_CALLEE_CAP
                } else {
                    SPEED_RECURSIVE_CALLEE_CAP
                };
                if callee_bytes > max_rec_callee {
                    return None;
                }
            }
            all_tiny_for_recursive &= tiny_for_rec;
            if !tiny_for_rec {
                max_rec_caller_cap = max_rec_caller_cap.min(speed_recursive_caller_cap(
                    in_loop,
                    callee_func,
                    callee_bytes,
                ));
            }
            let flat_mutator = callee_bytes <= SPEED_FLAT_MUTATOR_FOOTPRINT
                && current_bytes <= SPEED_SMALL_SOLE_CALLER_CAP
                && self.callee_is_flat_mutator(cx.lookup, &site.callee, callee_func);
            all_flat_mutator &= flat_mutator;
            if !in_loop {
                non_loop_count += 1;
                all_non_loop_tiny &= callee_bytes <= SPEED_NON_LOOP_TINY_DELTA as u64;
                all_non_loop_inline_always &= callee_bytes <= SPEED_NON_LOOP_TINY_DELTA as u64
                    || is_compact_inline_always_non_loop_helper(callee_func, callee_bytes);
            }
            if is_sole {
                sole_callees
                    .entry(site.callee.clone())
                    .or_insert(callee_bytes);
            }
            if !in_loop
                && is_speed_v8_cliff_candidate(
                    cx.state.current(),
                    site.block,
                    callee_func,
                    current_bytes,
                    is_sole,
                    caller_recursive || speed_tiny_exempt || flat_mutator,
                )
            {
                any_v8_cliff_candidate = true;
            }
            let loop_acyclic_helper = in_loop
                && !callee_has_loop(callee_func)
                && callee_bytes <= SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT;
            let sole_multi_loop_iter = is_speed_sole_multi_loop_iter_callee(
                site_iter_flags,
                callee_func,
                callee_bytes,
                current_bytes,
            );
            all_sole &= is_sole
                && (callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT
                    || loop_acyclic_helper
                    || sole_multi_loop_iter);
            let callee_is_leaf = callee_is_inline_leaf(callee_func);
            any_non_leaf |= !callee_is_leaf;
            let callee_has_multi_ret =
                self.callee_has_multi_ret(cx.lookup, &site.callee, callee_func);
            let speed_hot_loop = in_loop
                && (sole_multi_loop_iter
                    || is_speed_hot_loop_callee(
                        callee_func,
                        callee_bytes,
                        callee_has_multi_ret,
                        conditional_in_loop,
                    ));
            let hot_loop_closure_helper = loop_acyclic_helper
                && self.callee_takes_closure_func(cx.lookup, &site.callee, callee_func);
            let speed_tiny_leaf = speed_tiny_exempt
                || (callee_is_leaf
                    && (callee_bytes <= 180
                        || ((callee_func.sig.abi.inline.wants_inline() || site.has_track_caller)
                            && callee_bytes <= 384)));
            all_tiny_leaf &= speed_tiny_leaf;
            all_budget_free &=
                speed_tiny_leaf || speed_hot_loop || flat_mutator || hot_loop_closure_helper;
            sum_effective = sum_effective.saturating_add(callee_bytes.saturating_add(96));

            let call_op = trial_spliced.blocks[site.block].op(site.op)?;
            let origin = call_op.origin;
            let (site_args_len, site_track_caller) = match &call_op.kind {
                OpKind::Call {
                    args, track_caller, ..
                } => (args.len(), *track_caller),
                _ => return None,
            };
            let site_abi = CallSiteAbi {
                args_len: site_args_len,
                caller_caller_location: trial_spliced.sig.abi.caller_location,
                track_caller: site_track_caller,
            };
            let cache_callee = slice.len() >= 2 || self.multi_site_callees.contains(&site.callee);
            let (prepared, site_sentinel, site_cross) =
                crate::profile::time("inline.prepare_callee", || {
                    self.prepare_callee_for_site(
                        &mut trial_meta,
                        PrepareCalleeReq {
                            callee: &site.callee,
                            provider,
                            provider_uk: cx.lookup.universe_key(&site.callee),
                            provider_delta: cx.lookup.delta(&site.callee),
                            callee_func,
                            origin,
                            site_abi,
                            cache_callee,
                        },
                    )
                })
                .ok()?;
            batch_used_pool |= site_cross || self.committed_universes.contains(&caller_uk);
            cross_count += u32::from(Self::is_cross_object(
                caller_universe,
                cx.lookup,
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
                    &cx.probe.analysis,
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
                return None;
            }
            all_in_place = false;
            batch_facts.merge(SplicedDceFacts::of_callee(&prepared));
            if need_uncleaned_current {
                splice(&mut trial_spliced, site.block, site.op, &prepared).ok()?;
                prepared_ops.push((site.block, site.op, prepared, false));
            } else {
                splice_owned(&mut trial_spliced, site.block, site.op, prepared).ok()?;
            }
        }

        Some(SpeedSliceSummary {
            trial: SplicedBatchTrial {
                trial_spliced,
                trial_meta,
                batch_policy,
                sentinel_origin,
                batch_used_pool,
                all_in_place,
                prepared_ops,
                batch_facts,
            },
            sum_effective,
            non_loop_count,
            max_rec_caller_cap,
            flags: SpeedSliceFlags::default()
                .with_if(SpeedSliceFlags::ALL_NON_LOOP_TINY, all_non_loop_tiny)
                .with_if(SpeedSliceFlags::ALL_TINY_LEAF, all_tiny_leaf)
                .with_if(SpeedSliceFlags::ALL_BUDGET_FREE, all_budget_free)
                .with_if(SpeedSliceFlags::ALL_SOLE, all_sole)
                .with_if(SpeedSliceFlags::ANY_NON_LEAF, any_non_leaf)
                .with_if(
                    SpeedSliceFlags::ANY_V8_CLIFF_CANDIDATE,
                    any_v8_cliff_candidate,
                )
                .with_if(
                    SpeedSliceFlags::NEED_UNCLEANED_CURRENT,
                    need_uncleaned_current,
                )
                .with_if(
                    SpeedSliceFlags::ALL_TINY_FOR_RECURSIVE,
                    all_tiny_for_recursive,
                )
                .with_if(SpeedSliceFlags::ALL_FLAT_MUTATOR, all_flat_mutator)
                .with_if(
                    SpeedSliceFlags::ALL_NON_LOOP_INLINE_ALWAYS,
                    all_non_loop_inline_always,
                ),
            cross_count,
            sole_callees,
        })
    }

    fn try_commit_speed_slice(
        &mut self,
        cx: &mut BatchRunCx<'_, '_, '_, 'm>,
        slice: &[usize],
        all_exempt: bool,
    ) -> SpeedBatchOutcome {
        let current_bytes = cx.state.bytes();
        let caller_recursive = self.recursive.contains(cx.state.caller);
        let Some(summary) = self.splice_speed_slice(cx, slice) else {
            return SpeedBatchOutcome::Failed;
        };
        let SpeedSliceSummary {
            trial,
            sum_effective,
            non_loop_count,
            flags,
            cross_count,
            sole_callees,
            max_rec_caller_cap,
        } = summary;
        let all_non_loop_tiny = flags.has(SpeedSliceFlags::ALL_NON_LOOP_TINY);
        let all_tiny_leaf = flags.has(SpeedSliceFlags::ALL_TINY_LEAF);
        let all_budget_free = flags.has(SpeedSliceFlags::ALL_BUDGET_FREE);
        let all_sole = flags.has(SpeedSliceFlags::ALL_SOLE);
        let any_non_leaf = flags.has(SpeedSliceFlags::ANY_NON_LEAF);
        let need_uncleaned_current = flags.has(SpeedSliceFlags::NEED_UNCLEANED_CURRENT);
        let all_tiny_for_recursive = flags.has(SpeedSliceFlags::ALL_TINY_FOR_RECURSIVE);
        let all_flat_mutator = flags.has(SpeedSliceFlags::ALL_FLAT_MUTATOR);
        let all_non_loop_inline_always = flags.has(SpeedSliceFlags::ALL_NON_LOOP_INLINE_ALWAYS);
        let any_v8_cliff_candidate = flags.has(SpeedSliceFlags::ANY_V8_CLIFF_CANDIDATE);

        let max_growth_bound = current_bytes.saturating_add(sum_effective);
        let base_size_limit = if all_exempt {
            cx.state
                .limit
                .max(SPEED_HOT_LOOP_CALLER_CAP)
                .max(max_growth_bound)
                .min(cx.state.speed_exempt_limit())
        } else if all_budget_free {
            cx.state.limit.max(SPEED_HOT_LOOP_CALLER_CAP)
        } else if all_sole {
            cx.state.limit.max(SPEED_CALLER_CAP)
        } else {
            cx.state.limit
        };

        let Some(verified) = self.verify_or_clean_batch(
            trial.trial_spliced,
            &trial.trial_meta,
            BatchCleanSpec {
                batch_policy: trial.batch_policy,
                sentinel_origin: trial.sentinel_origin,
                all_in_place: trial.all_in_place,
                batch_facts: trial.batch_facts,
            },
            cx.probe,
        ) else {
            return SpeedBatchOutcome::Failed;
        };
        cx.state.probes = cx.state.probes.saturating_add(1);
        let Some((after, refs)) = crate::profile::time("inline.measure", || {
            self.measure_with_pool(cx.state.caller, &verified.candidate, &trial.trial_meta)
        }) else {
            if let Some((scope, outcome)) = verified.clean_info {
                cx.probe
                    .dce
                    .observe_probe(scope, outcome, false, trial.batch_facts);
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
                cx.state.limit,
                current_bytes,
                all_sole,
            ))
        } else {
            base_size_limit
        };
        let charge = net.max(0);
        let tiny_batch_delta = if all_non_loop_tiny {
            (non_loop_count as i64).saturating_mul(SPEED_NON_LOOP_TINY_DELTA)
        } else if all_non_loop_inline_always && after <= SPEED_CALLER_CAP {
            (non_loop_count as i64).saturating_mul(SPEED_NON_LOOP_INLINE_ALWAYS_DELTA)
        } else {
            SPEED_NON_LOOP_TINY_DELTA
        };
        let sole_wrapper_collapse = all_sole
            && net <= 0
            && current_bytes <= SPEED_SOLE_WRAPPER_CALLER_CAP
            && after <= SPEED_CALLER_CAP;
        let v8_cliff_capped = any_v8_cliff_candidate
            && current_bytes <= SPEED_V8_SMALL_CALLER_BYTES
            && after > SPEED_V8_HOT_HELPER_CLIFF
            && delta > SPEED_V8_CLIFF_MIN_DELTA;
        let non_loop_growth_capped = v8_cliff_capped
            || (non_loop_count > 0
                && !caller_recursive
                && !all_exempt
                && !all_flat_mutator
                && !sole_wrapper_collapse
                && delta > tiny_batch_delta
                && after > SPEED_NON_LOOP_GROWTH_CAP);
        let recursive_growth_capped =
            caller_recursive && !all_tiny_for_recursive && delta > 0 && after > max_rec_caller_cap;
        let local_caps_ok = !non_loop_growth_capped
            && !recursive_growth_capped
            && after <= size_limit
            && after <= max_growth_bound;
        let ticket = self
            .cost
            .try_batch_ticket(charge, all_tiny_leaf, all_budget_free);
        if local_caps_ok {
            if let Some(ticket) = ticket {
                self.commit_accepted_batch(
                    cx.state,
                    cx.probe,
                    cx.site_states,
                    BatchCommit {
                        indices: slice,
                        trial_meta: trial.trial_meta,
                        replay_ops: need_uncleaned_current.then_some(trial.prepared_ops),
                        batch_facts: trial.batch_facts,
                        batch_used_pool: trial.batch_used_pool,
                        all_in_place: trial.all_in_place,
                        verified,
                        after,
                        refs,
                        ticket,
                        cross_count,
                        inlined_non_leaf: any_non_leaf,
                    },
                );
                return SpeedBatchOutcome::Committed;
            }
            let rej_delta = (self.cost.growth - cx.state.start_growth) + charge;
            self.stats.hit_program_budget = true;
            cx.state.record_rejected_budget_delta(rej_delta);
        }
        if let Some((scope, outcome)) = verified.clean_info {
            cx.probe
                .dce
                .observe_probe(scope, outcome, false, trial.batch_facts);
        }
        let max_cold_limit = cx.state.limit.max(SPEED_HOT_LOOP_CALLER_CAP);
        if !all_exempt && after > max_cold_limit && after > current_bytes {
            SpeedBatchOutcome::CapOverflow
        } else {
            SpeedBatchOutcome::Failed
        }
    }

    fn collect_same_callee_batch(
        &self,
        state: &CallerState<'_, 'm>,
        sites: &[Site],
        remaining_order: &[usize],
        batch_cx: &SameCalleeBatchCx<'_>,
    ) -> Option<(Vec<usize>, bool, bool)> {
        let first_idx = remaining_order[0];
        let first = &sites[first_idx];
        if first.host_boundary
            || self.recursive.contains(&first.callee)
            || batch_cx.failed_callees.contains(&first.callee)
            || batch_cx
                .pre_blocked_blocks
                .get(first.block.0 as usize)
                .copied()
                .unwrap_or(false)
        {
            return None;
        }
        let callee = &first.callee;
        let is_sole = (self.config.sole_referrer)(callee, state.caller);
        let first_in_loop = state.is_looping(first.block);
        let mut blocked_blocks = vec![false; state.looping.len()];
        if !batch_cx.pre_blocked_blocks.is_empty() {
            blocked_blocks[..batch_cx.pre_blocked_blocks.len()]
                .copy_from_slice(batch_cx.pre_blocked_blocks);
        }
        let mut batch_indices: Vec<usize> = Vec::new();
        for &idx in remaining_order {
            if batch_cx.site_states[idx].is_done() {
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
        (batch_indices.len() >= min_batch).then_some((batch_indices, is_sole, first_in_loop))
    }

    fn same_callee_batch_preblocked(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &CallerProbeCx,
        batch_indices: &[usize],
        info: &SameCalleeBatchInfo<'_, 'm>,
    ) -> bool {
        let first_in_loop = info.flags.has(SiteFlags::IN_LOOP);
        let all_conditional_in_loop = info.flags.has(SiteFlags::CONDITIONAL_IN_LOOP);
        let blocked_by_cap = self.site_blocked_by_cap(
            state,
            &SiteCapQuery {
                callee_func: info.callee_func,
                callee_bytes: info.callee_bytes,
                flags: info.flags,
            },
        );
        let caller_recursive = self.recursive.contains(state.caller);
        let eval_flags = info
            .flags
            .with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive);
        let speed_facts = self.cost.speed_exempt_facts(&SpeedExemptQuery {
            callee_func: info.callee_func,
            callee_bytes: info.callee_bytes,
            caller_bytes: state.bytes(),
            flags: eval_flags,
        });
        let blocked_by_budget = self.cost.speed_budget_exceeded()
            && !speed_facts.has(SpeedExemptFacts::SPEED_BUDGET_FREE)
            && !(first_in_loop && info.callee_bytes <= 560);
        let flat_mutator = self.cost.is_speed()
            && info.flags.has(SiteFlags::FLAT_MUTATOR)
            && info.callee_bytes <= SPEED_FLAT_MUTATOR_FOOTPRINT
            && state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP;
        let compact_inline_always =
            is_compact_inline_always_non_loop_helper(info.callee_func, info.callee_bytes);
        let sole_multi_loop_iter = self.cost.is_speed()
            && is_speed_sole_multi_loop_iter_callee(
                eval_flags,
                info.callee_func,
                info.callee_bytes,
                state.bytes(),
            );
        let loop_consumed_agg_ctor = self.cost.is_speed()
            && is_speed_loop_consumed_agg_ctor(
                eval_flags,
                info.callee_func,
                info.callee_bytes,
                state.bytes(),
            );
        let const_arg_single_loop_leaf = self.cost.is_speed()
            && is_speed_const_arg_single_loop_leaf(
                eval_flags,
                info.callee_func,
                info.callee_bytes,
                state.bytes(),
            );
        let fast_exit_sole_closure = self.cost.is_speed()
            && info.flags.has(SiteFlags::IS_SOLE)
            && is_speed_fast_exit_closure_helper(
                eval_flags,
                info.callee_func,
                info.callee_bytes,
                state.bytes(),
            );
        let blocked_by_non_loop_cap = self.cost.is_speed()
            && !first_in_loop
            && !caller_recursive
            && !speed_facts.has(SpeedExemptFacts::SPEED_TINY_EXEMPT)
            && !flat_mutator
            && !compact_inline_always
            && !sole_multi_loop_iter
            && !loop_consumed_agg_ctor
            && !const_arg_single_loop_leaf
            && !fast_exit_sole_closure
            && state.bytes() > SPEED_NON_LOOP_GROWTH_CAP
            && info.callee_bytes != u64::MAX
            && info.callee_bytes > 384
            && !info.callee_func.sig.abi.caller_location
            && info.callee_func.cells.is_empty()
            && state.current().cells.is_empty()
            && !self
                .backend
                .caller_interns(state.metadata())
                .types
                .is_indirect(info.callee_func.sig.result)
            && batch_indices.iter().all(|&idx| {
                let s = &info.sites[idx];
                state.current().blocks[s.block].op(s.op).is_some_and(|op| {
                    op.result.is_some_and(|r| probe.analysis.is_used(r))
                        && matches!(
                            &op.kind,
                            OpKind::Call { args, .. } if !probe.analysis.any_foldable_or_dup(args)
                        )
                })
            });
        let preblocked = blocked_by_cap
            || blocked_by_budget
            || blocked_by_non_loop_cap
            || (self.cost.is_speed()
                && ((first_in_loop
                    && callee_is_heavy_multi_loop_for_site(
                        info.flags
                            .with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive),
                        info.callee_func,
                        info.callee_bytes,
                        state.bytes(),
                    ))
                    || (is_blocked_conditional_multi_loop_for_site(
                        eval_flags.with_if(SiteFlags::CONDITIONAL_IN_LOOP, all_conditional_in_loop),
                        info.callee_func,
                        info.callee_bytes,
                        state.bytes(),
                    ) && info.callee_bytes > SPEED_LOOP_CALLEE_FOOTPRINT)))
            || state.probe_budget_exhausted();
        if preblocked && blocked_by_budget {
            let rej_delta = (self.cost.growth - state.start_growth) + MIN_SITE_CHARGE;
            state.record_rejected_budget_delta(rej_delta);
            self.stats.hit_program_budget = true;
        }
        preblocked
    }

    fn splice_same_callee_batch(
        &mut self,
        state: &CallerState<'_, 'm>,
        probe: &CallerProbeCx,
        batch_indices: &[usize],
        info: &SameCalleeBatchInfo<'_, 'm>,
        need_uncleaned_current: bool,
    ) -> Option<SplicedBatchTrial<'m>> {
        let caller_uk = state.metadata().universe_key();
        let mut trial_spliced = state.current().clone();
        let mut trial_meta = state.metadata().clone();
        let batch_policy =
            union_carrier_policy(state.carrier_policy(), info.callee_func.carrier_policy());
        let mut sentinel_origin: Option<OriginId> = None;
        let mut batch_used_pool = state.used_pool_interns();
        let mut all_in_place = !state.has_uncleaned_non_trivial_splice;
        let mut prepared_ops: Vec<(RBlockId, usize, Func, bool)> = if need_uncleaned_current {
            Vec::with_capacity(batch_indices.len())
        } else {
            Vec::new()
        };
        let mut batch_facts = SplicedDceFacts::default();
        for &idx in batch_indices {
            let site = &info.sites[idx];
            let call_op = trial_spliced.blocks[site.block].op(site.op)?;
            let origin = call_op.origin;
            let (site_args_len, site_track_caller) = match &call_op.kind {
                OpKind::Call {
                    args, track_caller, ..
                } => (args.len(), *track_caller),
                _ => return None,
            };
            let site_abi = CallSiteAbi {
                args_len: site_args_len,
                caller_caller_location: trial_spliced.sig.abi.caller_location,
                track_caller: site_track_caller,
            };
            let (prepared, site_sentinel, site_cross) =
                crate::profile::time("inline.prepare_callee", || {
                    self.prepare_callee_for_site(
                        &mut trial_meta,
                        PrepareCalleeReq {
                            callee: info.callee,
                            provider: info.provider,
                            provider_uk: info.lookup.universe_key(info.callee),
                            provider_delta: info.lookup.delta(info.callee),
                            callee_func: info.callee_func,
                            origin,
                            site_abi,
                            cache_callee: true,
                        },
                    )
                })
                .ok()?;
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
                return None;
            }
            all_in_place = false;
            batch_facts.merge(SplicedDceFacts::of_callee(&prepared));
            if need_uncleaned_current {
                splice(&mut trial_spliced, site.block, site.op, &prepared).ok()?;
                prepared_ops.push((site.block, site.op, prepared, false));
            } else {
                splice_owned(&mut trial_spliced, site.block, site.op, prepared).ok()?;
            }
        }
        Some(SplicedBatchTrial {
            trial_spliced,
            trial_meta,
            batch_policy,
            sentinel_origin,
            batch_used_pool,
            all_in_place,
            prepared_ops,
            batch_facts,
        })
    }

    fn evaluate_same_callee_batch_ticket(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        info: &SameCalleeBatchInfo<'_, 'm>,
        batch_len: usize,
        after: u64,
        refs: &BTreeSet<JsName>,
    ) -> (i64, i64, Option<BudgetTicket>) {
        let is_sole = info.flags.has(SiteFlags::IS_SOLE);
        let first_in_loop = info.flags.has(SiteFlags::IN_LOOP);
        let trivial_leaf = info.flags.has(SiteFlags::TRIVIAL_LEAF);
        let current_bytes = state.bytes();
        let delta = after as i64 - current_bytes as i64;
        let removed = if is_sole && !refs.contains(info.callee) {
            info.callee_bytes
        } else {
            0
        };
        let net = delta.saturating_sub(removed.min(i64::MAX as u64) as i64);
        let k = batch_len as u64;
        let per_site_cap = if self.cost.is_speed() {
            info.callee_bytes.saturating_add(96)
        } else {
            info.callee_bytes
        };
        let max_growth_bound = current_bytes.saturating_add(k.saturating_mul(per_site_cap));
        let batch_ticket = if self.cost.is_speed() {
            let callee_is_leaf = callee_is_inline_leaf(info.callee_func);
            let speed_tiny_exempt =
                is_speed_tiny_exempt(info.callee_func, info.callee_bytes, trivial_leaf);
            let caller_recursive = self.recursive.contains(state.caller);
            let batch_flags = info
                .flags
                .with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive);
            let sole_multi_loop_iter = is_speed_sole_multi_loop_iter_callee(
                batch_flags,
                info.callee_func,
                info.callee_bytes,
                current_bytes,
            );
            let loop_consumed_agg_ctor = is_speed_loop_consumed_agg_ctor(
                batch_flags,
                info.callee_func,
                info.callee_bytes,
                current_bytes,
            );
            let early_exit_single_loop_leaf = is_speed_early_exit_single_loop_leaf(
                batch_flags,
                info.callee_func,
                info.callee_bytes,
                current_bytes,
            );
            let const_arg_single_loop_leaf = is_speed_const_arg_single_loop_leaf(
                batch_flags,
                info.callee_func,
                info.callee_bytes,
                current_bytes,
            );
            let fast_exit_closure_helper = is_speed_fast_exit_closure_helper(
                batch_flags,
                info.callee_func,
                info.callee_bytes,
                current_bytes,
            );
            let speed_hot_loop = first_in_loop
                && (sole_multi_loop_iter
                    || is_speed_hot_loop_callee(
                        info.callee_func,
                        info.callee_bytes,
                        info.flags.has(SiteFlags::CALLEE_HAS_MULTI_RET),
                        info.flags.has(SiteFlags::CONDITIONAL_IN_LOOP),
                    ));
            let speed_tiny_leaf = speed_tiny_exempt
                || (callee_is_leaf
                    && (info.callee_bytes <= 180
                        || ((info.callee_func.sig.abi.inline.wants_inline()
                            || info.flags.has(SiteFlags::HAS_TRACK_CALLER))
                            && info.callee_bytes <= 384)));
            let flat_mutator_exempt = info.flags.has(SiteFlags::FLAT_MUTATOR)
                && info.callee_bytes <= SPEED_FLAT_MUTATOR_FOOTPRINT
                && current_bytes <= SPEED_SMALL_SOLE_CALLER_CAP;
            let loop_acyclic_helper = first_in_loop
                && !callee_has_loop(info.callee_func)
                && info.callee_bytes <= SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT;
            let hot_loop_closure_helper =
                loop_acyclic_helper && info.flags.has(SiteFlags::CALLEE_TAKES_CLOSURE);
            let speed_budget_free = speed_hot_loop
                || speed_tiny_leaf
                || flat_mutator_exempt
                || hot_loop_closure_helper
                || sole_multi_loop_iter
                || loop_consumed_agg_ctor
                || early_exit_single_loop_leaf
                || const_arg_single_loop_leaf
                || fast_exit_closure_helper;
            let shrink_cap = if net <= 0 && (is_sole || after <= current_bytes) {
                CostModel::shrink_caller_limit(state.limit, current_bytes, is_sole)
            } else {
                0
            };
            let tiny_ref_loop_leaf = is_speed_in_loop_tiny_ref_leaf(
                batch_flags,
                info.callee_func,
                info.callee_bytes,
                current_bytes,
            );
            let size_limit = if speed_tiny_exempt || flat_mutator_exempt {
                state
                    .limit
                    .max(SPEED_HOT_LOOP_CALLER_CAP)
                    .max(max_growth_bound)
            } else if sole_multi_loop_iter {
                state.limit.max(SPEED_SOLE_ITER_CALLER_CAP)
            } else if loop_consumed_agg_ctor {
                state.limit.max(SPEED_CALLER_CAP).max(shrink_cap)
            } else if const_arg_single_loop_leaf {
                state
                    .limit
                    .max(SPEED_CONST_BOUND_SINGLE_LOOP_CALLER_CAP)
                    .max(shrink_cap)
            } else if tiny_ref_loop_leaf {
                state
                    .limit
                    .max(SPEED_TINY_REF_LEAF_CALLER_CAP)
                    .max(shrink_cap)
            } else if speed_budget_free {
                state.limit.max(SPEED_HOT_LOOP_CALLER_CAP).max(shrink_cap)
            } else if net <= 0 && (is_sole || after <= current_bytes) {
                shrink_cap
            } else if is_sole
                && (info.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT || loop_acyclic_helper)
            {
                state.limit.max(SPEED_CALLER_CAP)
            } else {
                state.limit
            };
            let tiny_for_rec = speed_tiny_exempt
                || is_speed_small_in_loop_leaf(batch_flags, info.callee_func, info.callee_bytes)
                || callee_is_tiny_for_recursive_caller(info.callee_func);
            let max_rec_callee = if fast_exit_closure_helper && is_sole {
                SPEED_SOLE_CLOSURE_HELPER_FOOTPRINT
            } else if info.callee_func.sig.abi.inline.wants_inline()
                || (is_sole && info.flags.has(SiteFlags::CALLEE_IS_CLOSURE))
                || fast_exit_closure_helper
            {
                SPEED_RECURSIVE_HINT_CALLEE_CAP
            } else {
                SPEED_RECURSIVE_CALLEE_CAP
            };
            let rec_caller_cap = if fast_exit_closure_helper {
                speed_fast_exit_closure_recursive_cap(is_sole)
            } else {
                speed_recursive_caller_cap(first_in_loop, info.callee_func, info.callee_bytes)
            };
            let recursive_growth_capped = caller_recursive
                && !tiny_for_rec
                && delta > 0
                && (after > rec_caller_cap
                    || (!first_in_loop && info.callee_bytes > max_rec_callee));
            let tiny_batch_delta = if info.callee_bytes <= SPEED_NON_LOOP_TINY_DELTA as u64 {
                (k as i64).saturating_mul(SPEED_NON_LOOP_TINY_DELTA)
            } else if is_compact_inline_always_non_loop_helper(info.callee_func, info.callee_bytes)
                && after <= SPEED_CALLER_CAP
            {
                (k as i64).saturating_mul(SPEED_NON_LOOP_INLINE_ALWAYS_DELTA)
            } else {
                SPEED_NON_LOOP_TINY_DELTA
            };
            let sole_wrapper_collapse = is_sole
                && net <= 0
                && current_bytes <= SPEED_SOLE_WRAPPER_CALLER_CAP
                && after <= SPEED_CALLER_CAP;
            let v8_cliff_capped = self.cost.v8_hot_helper_cliff_capped(
                info.flags
                    .with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive),
                info.callee_func,
                speed_tiny_exempt || flat_mutator_exempt,
                current_bytes,
                after,
            );
            let non_loop_growth_capped = v8_cliff_capped
                || (!first_in_loop
                    && !caller_recursive
                    && !speed_tiny_exempt
                    && !flat_mutator_exempt
                    && !sole_wrapper_collapse
                    && !sole_multi_loop_iter
                    && !loop_consumed_agg_ctor
                    && !const_arg_single_loop_leaf
                    && !(fast_exit_closure_helper && is_sole)
                    && delta > tiny_batch_delta
                    && after > SPEED_NON_LOOP_GROWTH_CAP);
            let charge = net.max(0);
            let local_caps_ok = !non_loop_growth_capped
                && !recursive_growth_capped
                && after <= size_limit
                && after <= max_growth_bound;
            if local_caps_ok {
                let ticket = self
                    .cost
                    .try_batch_ticket(charge, speed_tiny_leaf, speed_budget_free);
                if ticket.is_none() {
                    let rej_delta = (self.cost.growth - state.start_growth) + charge;
                    self.stats.hit_program_budget = true;
                    state.record_rejected_budget_delta(rej_delta);
                }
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
        (delta, net, batch_ticket)
    }

    fn build_same_callee_batch_info<'s>(
        &mut self,
        state: &CallerState<'_, 'm>,
        sites: &'s [Site],
        batch_indices: &[usize],
        batch_flags: (bool, bool),
        lookup: SiteLookup<'s, 'm>,
    ) -> Option<SameCalleeBatchInfo<'s, 'm>> {
        let (is_sole, first_in_loop) = batch_flags;
        let callee = &sites[batch_indices[0]].callee;
        let callee_func = lookup.func(callee)?;
        let provider = lookup.metadata(callee)?;
        let callee_bytes = self.size_of(lookup, callee).unwrap_or(u64::MAX);
        let trivial_leaf = trivial_pure_leaf(callee_func);
        let all_cold_diverging = callee_always_diverges(callee_func)
            || batch_indices
                .iter()
                .any(|&idx| state.is_cold_diverging(sites[idx].block));
        let all_track_caller = batch_indices.iter().all(|&idx| sites[idx].has_track_caller);
        let callee_has_multi_ret = self.callee_has_multi_ret(lookup, callee, callee_func);
        let flat_mutator = self.callee_is_flat_mutator(lookup, callee, callee_func);
        let callee_is_closure = self.callee_is_closure_func(lookup, callee, callee_func);
        let callee_takes_closure = self.callee_takes_closure_func(lookup, callee, callee_func);
        let callee_has_ref_param = self.callee_has_ref_param(lookup, callee, callee_func);
        let callee_has_mut_struct =
            self.callee_has_mut_struct_param_func(lookup, callee, callee_func);
        let tiny_fanout = self.callee_is_tiny_fanout(callee, is_sole);
        let all_loop_consumed_agg_ctor = !first_in_loop
            && batch_indices.iter().all(|&idx| {
                self.site_is_loop_consumed_agg_ctor(
                    state.current(),
                    &sites[idx],
                    &state.looping,
                    callee,
                    callee_func,
                    callee_bytes,
                    is_sole,
                    lookup,
                )
            });
        let all_small_const_int_arg = !first_in_loop
            && !all_cold_diverging
            && batch_indices.iter().all(|&idx| {
                self.site_is_const_arg_single_loop_leaf(
                    state.current(),
                    state.metadata(),
                    &sites[idx],
                    callee_func,
                    callee_bytes,
                    state.bytes(),
                )
            });
        let all_conditional_in_loop = first_in_loop
            && callee_is_multi_loop(callee_func)
            && batch_indices
                .iter()
                .any(|&idx| is_conditional_loop_block(state.current(), sites[idx].block));
        let any_cold_fallback = !first_in_loop
            && state.bytes() <= SPEED_V8_SMALL_CALLER_BYTES
            && (is_sole || callee_is_multi_loop(callee_func))
            && batch_indices
                .iter()
                .any(|&idx| is_cold_fallback_site(state.current(), sites[idx].block));
        let flags = SiteFlags::default()
            .with_if(SiteFlags::IS_SOLE, is_sole)
            .with_if(SiteFlags::IN_LOOP, first_in_loop)
            .with_if(SiteFlags::TRIVIAL_LEAF, trivial_leaf)
            .with_if(SiteFlags::COLD_DIVERGING, all_cold_diverging)
            .with_if(SiteFlags::HAS_TRACK_CALLER, all_track_caller)
            .with_if(SiteFlags::CALLEE_HAS_MULTI_RET, callee_has_multi_ret)
            .with_if(SiteFlags::CONDITIONAL_IN_LOOP, all_conditional_in_loop)
            .with_if(SiteFlags::CALLEE_HAS_REF_PARAM, callee_has_ref_param)
            .with_if(SiteFlags::FLAT_MUTATOR, flat_mutator)
            .with_if(SiteFlags::CALLEE_IS_CLOSURE, callee_is_closure)
            .with_if(SiteFlags::CALLEE_TAKES_CLOSURE, callee_takes_closure)
            .with_if(SiteFlags::COLD_FALLBACK_SITE, any_cold_fallback)
            .with_if(SiteFlags::CALLEE_MUT_STRUCT_PARAM, callee_has_mut_struct)
            .with_if(SiteFlags::TINY_FANOUT, tiny_fanout)
            .with_if(
                SiteFlags::LOOP_CONSUMED_AGG_CTOR,
                all_loop_consumed_agg_ctor,
            )
            .with_if(SiteFlags::SMALL_CONST_INT_ARG, all_small_const_int_arg);
        Some(SameCalleeBatchInfo {
            sites,
            lookup,
            callee,
            callee_func,
            provider,
            callee_bytes,
            flags,
        })
    }

    /// Attempts atomic same-callee batch splicing when `remaining_order[0]` is part of a multi-site
    /// group calling the same non-recursive, non-host-boundary callee with no same-block ordering
    /// hazard. Returns `true` when `remaining_order[0]` was fully handled (committed or fast-declined).
    fn try_same_callee_batch_at(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &mut CallerProbeCx,
        sites: &[Site],
        remaining_order: &[usize],
        batch_cx: SameCalleeBatchCx<'_>,
        lookup: SiteLookup<'_, 'm>,
    ) -> bool {
        let Some((batch_indices, is_sole, first_in_loop)) =
            self.collect_same_callee_batch(state, sites, remaining_order, &batch_cx)
        else {
            return false;
        };
        let SameCalleeBatchCx {
            site_states,
            failed_callees: batch_failed_callees,
            sole_full_batch_tried,
            ..
        } = batch_cx;
        let Some(info) = self.build_same_callee_batch_info(
            state,
            sites,
            &batch_indices,
            (is_sole, first_in_loop),
            lookup,
        ) else {
            return false;
        };
        let first_idx = remaining_order[0];
        let first = &sites[first_idx];
        let callee = info.callee;
        let callee_func = info.callee_func;
        let provider = info.provider;
        let callee_bytes = info.callee_bytes;
        let trivial_leaf = info.flags.has(SiteFlags::TRIVIAL_LEAF);
        // Fast pre-splice cap and probe-budget check matching `evaluate_site`: reject the
        // entire same-callee batch in O(1) without cloning/lowering oversized callers.
        if self.same_callee_batch_preblocked(state, probe, &batch_indices, &info) {
            for &idx in &batch_indices {
                site_states[idx] = SiteState::Done;
                self.stats.declined_budget += 1;
                self.stats.decline(InlineDecline::CostRejected);
            }
            return true;
        }
        let caller_universe = state.metadata().universe;
        let current_bytes = state.bytes();
        let need_uncleaned_current =
            site_states.iter().filter(|s| s.is_pending()).count() > batch_indices.len();
        let Some(trial) = self.splice_same_callee_batch(
            state,
            probe,
            &batch_indices,
            &info,
            need_uncleaned_current,
        ) else {
            batch_failed_callees.insert(callee.clone());
            return false;
        };
        let Some(verified) = self.verify_or_clean_batch(
            trial.trial_spliced,
            &trial.trial_meta,
            BatchCleanSpec {
                batch_policy: trial.batch_policy,
                sentinel_origin: trial.sentinel_origin,
                all_in_place: trial.all_in_place,
                batch_facts: trial.batch_facts,
            },
            probe,
        ) else {
            batch_failed_callees.insert(callee.clone());
            return false;
        };
        state.probes = state.probes.saturating_add(1);
        let Some((after, refs)) = crate::profile::time("inline.measure", || {
            self.measure_with_pool(state.caller, &verified.candidate, &trial.trial_meta)
        }) else {
            if let Some((scope, outcome)) = verified.clean_info {
                probe
                    .dce
                    .observe_probe(scope, outcome, false, trial.batch_facts);
            }
            batch_failed_callees.insert(callee.clone());
            return false;
        };
        let (delta, net, batch_ticket) =
            self.evaluate_same_callee_batch_ticket(state, &info, batch_indices.len(), after, &refs);
        if let Some(ticket) = batch_ticket {
            let cross_count = (batch_indices.len() as u32)
                * u32::from(Self::is_cross_object(
                    caller_universe,
                    lookup,
                    callee,
                    provider,
                ));
            self.commit_accepted_batch(
                state,
                probe,
                site_states,
                BatchCommit {
                    indices: &batch_indices,
                    trial_meta: trial.trial_meta,
                    replay_ops: need_uncleaned_current.then_some(trial.prepared_ops),
                    batch_facts: trial.batch_facts,
                    batch_used_pool: trial.batch_used_pool,
                    all_in_place: trial.all_in_place,
                    verified,
                    after,
                    refs,
                    ticket,
                    cross_count,
                    inlined_non_leaf: !callee_is_inline_leaf(callee_func),
                },
            );
            return true;
        }
        if let Some((scope, outcome)) = verified.clean_info {
            probe
                .dce
                .observe_probe(scope, outcome, false, trial.batch_facts);
        }

        // If this batch already evaluated ALL remaining references to a sole-caller callee and
        // violated `try_inline_sole_caller_batch`'s acceptance rule, skip re-probing it at the
        // end of `process_caller`.
        let compact_loop_batch = self.cost.is_speed()
            && first_in_loop
            && !self.recursive.contains(callee)
            && callee_bytes <= SPEED_RECURSIVE_COMPACT_LOOP_LEAF_FOOTPRINT
            && callee_is_inline_leaf(callee_func)
            && callee_loop_shape(callee_func).0 <= 1
            && after <= SPEED_RECURSIVE_LOOP_CALLER_CAP
            && after
                <= current_bytes.saturating_add(
                    (batch_indices.len() as u64).saturating_mul(callee_bytes.saturating_add(96)),
                );
        if is_sole
            && ((!compact_loop_batch
                && (net > 0 || after > current_bytes.saturating_add(callee_bytes)))
                || after > CostModel::shrink_caller_limit(state.limit, current_bytes, true)
                || (self.cost.is_speed()
                    && !first_in_loop
                    && !self.recursive.contains(state.caller)
                    && !(net <= 0
                        && current_bytes <= SPEED_SOLE_WRAPPER_CALLER_CAP
                        && after <= SPEED_CALLER_CAP)
                    && !(is_compact_inline_always_non_loop_helper(callee_func, callee_bytes)
                        && delta
                            <= (batch_indices.len() as i64)
                                .saturating_mul(SPEED_NON_LOOP_INLINE_ALWAYS_DELTA)
                        && after <= SPEED_CALLER_CAP)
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
            let Some(criterion) = site_states[first_idx].take_pending() else {
                return true;
            };
            let need_uncleaned_current = site_states.iter().any(|s| s.is_pending());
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
                    site_states[idx] = SiteState::Done;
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

    fn callee_has_ref_param(
        &self,
        lookup: SiteLookup<'_, '_>,
        callee: &JsName,
        callee_func: &Func,
    ) -> bool {
        self.cost.is_speed()
            && lookup.metadata(callee).is_some_and(|meta| {
                callee_has_ref_or_slot_param(
                    callee_func,
                    self.backend
                        .callee_view(meta, lookup.delta(callee))
                        .base_types(),
                )
            })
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
    ) -> Option<u64> {
        let speed = self.cost.is_speed();
        let current_bytes = state.bytes();
        let f = q.flags;
        let is_sole = f.has(SiteFlags::IS_SOLE);
        let trivial_leaf = f.has(SiteFlags::TRIVIAL_LEAF);
        let caller_recursive = self.recursive.contains(state.caller);
        let eval_flags = f.with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive);
        let facts = self.cost.speed_exempt_facts(&SpeedExemptQuery {
            callee_func: q.callee_func,
            callee_bytes: q.callee_bytes,
            caller_bytes: current_bytes,
            flags: eval_flags,
        });
        let tiny_for_rec = facts.has(SpeedExemptFacts::SPEED_TINY_EXEMPT)
            || is_speed_small_in_loop_leaf(eval_flags, q.callee_func, q.callee_bytes)
            || callee_is_tiny_for_recursive_caller(q.callee_func)
            || (is_sole && callee_is_tiny_sole_mutual_helper(q.callee_func));
        let sole_multi_loop_iter = speed
            && is_speed_sole_multi_loop_iter_callee(
                eval_flags,
                q.callee_func,
                q.callee_bytes,
                current_bytes,
            );
        let fast_exit_closure_helper = speed
            && is_speed_fast_exit_closure_helper(
                eval_flags,
                q.callee_func,
                q.callee_bytes,
                current_bytes,
            );
        let loop_consumed_agg_ctor = speed
            && is_speed_loop_consumed_agg_ctor(
                eval_flags,
                q.callee_func,
                q.callee_bytes,
                current_bytes,
            );
        let const_arg_single_loop_leaf = speed
            && is_speed_const_arg_single_loop_leaf(
                eval_flags,
                q.callee_func,
                q.callee_bytes,
                current_bytes,
            );
        let cold_branch_multi_loop = f.has(SiteFlags::IN_LOOP)
            && (callee_is_heavy_multi_loop_for_site(
                eval_flags,
                q.callee_func,
                q.callee_bytes,
                current_bytes,
            ) || is_blocked_conditional_multi_loop_for_site(
                eval_flags,
                q.callee_func,
                q.callee_bytes,
                current_bytes,
            ));
        let flat_mutator_exempt = speed
            && f.has(SiteFlags::FLAT_MUTATOR)
            && q.callee_bytes <= SPEED_FLAT_MUTATOR_FOOTPRINT
            && current_bytes <= SPEED_SMALL_SOLE_CALLER_CAP;
        let hot_loop_closure = speed
            && f.has(SiteFlags::IN_LOOP)
            && !caller_recursive
            && !cold_branch_multi_loop
            && f.has(SiteFlags::CALLEE_IS_CLOSURE)
            && q.callee_bytes <= SPEED_HOT_LOOP_CLOSURE_FOOTPRINT;
        if speed && caller_recursive && !tiny_for_rec {
            return Some(if fast_exit_closure_helper {
                speed_fast_exit_closure_recursive_cap(is_sole)
            } else {
                speed_recursive_caller_cap(f.has(SiteFlags::IN_LOOP), q.callee_func, q.callee_bytes)
            });
        }
        let small_sole_exempt = speed
            && is_sole
            && !cold_branch_multi_loop
            && q.callee_bytes <= 512
            && current_bytes <= SPEED_SMALL_SOLE_CALLER_CAP;
        if facts.has(SpeedExemptFacts::SPEED_TINY_EXEMPT)
            || small_sole_exempt
            || facts.has(SpeedExemptFacts::REPR_SOLE_EXEMPT)
            || flat_mutator_exempt
        {
            return None;
        }
        Some(if speed {
            if sole_multi_loop_iter {
                return Some(state.limit.max(SPEED_SOLE_ITER_CALLER_CAP));
            }
            let can_shrink_past_speed_cap = current_bytes <= SIZE_CALLER_CAP
                && (is_sole || trivial_leaf || q.callee_bytes <= SPEED_SHARED_CALLEE_FOOTPRINT);
            if loop_consumed_agg_ctor {
                let ctor_limit = state.limit.max(SPEED_CALLER_CAP);
                return Some(if can_shrink_past_speed_cap {
                    ctor_limit.max(CostModel::shrink_caller_limit(
                        state.limit,
                        current_bytes,
                        is_sole,
                    ))
                } else {
                    ctor_limit
                });
            }
            if const_arg_single_loop_leaf {
                let const_limit = state.limit.max(SPEED_CONST_BOUND_SINGLE_LOOP_CALLER_CAP);
                return Some(if can_shrink_past_speed_cap {
                    const_limit.max(CostModel::shrink_caller_limit(
                        state.limit,
                        current_bytes,
                        is_sole,
                    ))
                } else {
                    const_limit
                });
            }
            if is_speed_in_loop_tiny_ref_leaf(
                f.with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive),
                q.callee_func,
                q.callee_bytes,
                current_bytes,
            ) {
                let ref_limit = state.limit.max(SPEED_TINY_REF_LEAF_CALLER_CAP);
                return Some(if can_shrink_past_speed_cap {
                    ref_limit.max(CostModel::shrink_caller_limit(
                        state.limit,
                        current_bytes,
                        is_sole,
                    ))
                } else {
                    ref_limit
                });
            }
            if hot_loop_closure {
                return Some(state.limit.max(SPEED_HOT_LOOP_CLOSURE_CALLER_CAP));
            }
            if facts.has(SpeedExemptFacts::SPEED_BUDGET_FREE) {
                let hot_limit = state.limit.max(SPEED_HOT_LOOP_CALLER_CAP);
                if can_shrink_past_speed_cap {
                    hot_limit.max(CostModel::shrink_caller_limit(
                        state.limit,
                        current_bytes,
                        is_sole,
                    ))
                } else {
                    hot_limit
                }
            } else if can_shrink_past_speed_cap {
                CostModel::shrink_caller_limit(state.limit, current_bytes, is_sole)
            } else if is_sole && !cold_branch_multi_loop {
                state.limit.max(SPEED_CALLER_CAP)
            } else {
                state.limit
            }
        } else if trivial_leaf {
            state.limit.max(current_bytes)
        } else if is_sole {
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
    ) -> bool {
        let speed = self.cost.is_speed();
        let current_bytes = state.bytes();
        let caller_recursive = self.recursive.contains(state.caller);
        let eval_flags = q
            .flags
            .with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive);
        if speed
            && (q.flags.has(SiteFlags::COLD_DIVERGING)
                || (q.flags.has(SiteFlags::IN_LOOP)
                    && callee_is_heavy_multi_loop_for_site(
                        eval_flags,
                        q.callee_func,
                        q.callee_bytes,
                        current_bytes,
                    )))
        {
            return true;
        }
        if speed && caller_recursive {
            let tiny_for_rec =
                is_speed_tiny_exempt(
                    q.callee_func,
                    q.callee_bytes,
                    q.flags.has(SiteFlags::TRIVIAL_LEAF),
                ) || is_speed_small_in_loop_leaf(eval_flags, q.callee_func, q.callee_bytes)
                    || callee_is_tiny_for_recursive_caller(q.callee_func)
                    || (q.flags.has(SiteFlags::IS_SOLE)
                        && callee_is_tiny_sole_mutual_helper(q.callee_func));
            if !tiny_for_rec {
                let fast_exit_closure_helper = is_speed_fast_exit_closure_helper(
                    eval_flags,
                    q.callee_func,
                    q.callee_bytes,
                    current_bytes,
                );
                let max_rec_callee = if fast_exit_closure_helper && q.flags.has(SiteFlags::IS_SOLE)
                {
                    SPEED_SOLE_CLOSURE_HELPER_FOOTPRINT
                } else if q.callee_func.sig.abi.inline.wants_inline()
                    || (q.flags.has(SiteFlags::IS_SOLE)
                        && q.flags.has(SiteFlags::CALLEE_IS_CLOSURE))
                    || fast_exit_closure_helper
                {
                    SPEED_RECURSIVE_HINT_CALLEE_CAP
                } else {
                    SPEED_RECURSIVE_CALLEE_CAP
                };
                if !q.flags.has(SiteFlags::IN_LOOP) && q.callee_bytes > max_rec_callee {
                    return true;
                }
            }
        }
        if speed && q.flags.has(SiteFlags::REPR_SOLE_EXEMPT) {
            return current_bytes > SPEED_REPR_SOLE_CALLER_CAP;
        }
        match self.site_max_size_limit(state, q) {
            None => current_bytes > state.speed_exempt_limit(),
            Some(max_size_limit) => current_bytes > max_size_limit.saturating_add(512),
        }
    }

    fn prescreen_inline_site<'s, 'l>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &CallerProbeCx,
        site: &'s Site,
        criterion: Criterion,
        lookup: SiteLookup<'l, 'm>,
    ) -> Option<ScreenedInlineSite<'s, 'l>> {
        let is_sole = (self.config.sole_referrer)(&site.callee, state.caller);
        if site.host_boundary
            && count_item_refs(
                state.current(),
                self.backend.caller_interns(state.metadata()),
                site.callee.as_str(),
            ) != 1
        {
            self.stats.decline(InlineDecline::HostBoundary);
            return None;
        }
        let callee_func = lookup.func(&site.callee)?;
        let callee_bytes = self.size_of(lookup, &site.callee).unwrap_or(u64::MAX);
        let trivial_leaf = trivial_pure_leaf(callee_func);
        let in_loop = state.is_looping(site.block);
        let conditional_in_loop =
            site_conditional_in_loop(state.current(), site.block, in_loop, callee_func);
        let cold_diverging = Self::site_is_cold_diverging(state, site, callee_func);
        let repr_sole_exempt =
            !cold_diverging && self.site_is_repr_sole_exempt(state, site, lookup);
        let callee_has_multi_ret = self.callee_has_multi_ret(lookup, &site.callee, callee_func);
        let flat_mutator = self.callee_is_flat_mutator(lookup, &site.callee, callee_func);
        let callee_is_closure = self.callee_is_closure_func(lookup, &site.callee, callee_func);
        let callee_takes_closure =
            self.callee_takes_closure_func(lookup, &site.callee, callee_func);
        let callee_has_ref_param = self.callee_has_ref_param(lookup, &site.callee, callee_func);
        let callee_has_mut_struct =
            self.callee_has_mut_struct_param_func(lookup, &site.callee, callee_func);
        let tiny_fanout = self.callee_is_tiny_fanout(&site.callee, is_sole);
        let loop_consumed_agg_ctor = !in_loop
            && !cold_diverging
            && self.site_is_loop_consumed_agg_ctor(
                state.current(),
                site,
                &state.looping,
                &site.callee,
                callee_func,
                callee_bytes,
                is_sole,
                lookup,
            );
        let small_const_int_arg = !in_loop
            && !cold_diverging
            && self.site_is_const_arg_single_loop_leaf(
                state.current(),
                state.metadata(),
                site,
                callee_func,
                callee_bytes,
                state.bytes(),
            );
        let cold_fallback = self.cost.is_speed()
            && !in_loop
            && state.bytes() <= SPEED_V8_SMALL_CALLER_BYTES
            && (is_sole || callee_is_multi_loop(callee_func))
            && is_cold_fallback_site(state.current(), site.block);
        let base_flags = SiteFlags::default()
            .with_if(SiteFlags::IS_SOLE, is_sole)
            .with_if(SiteFlags::IN_LOOP, in_loop)
            .with_if(SiteFlags::CONDITIONAL_IN_LOOP, conditional_in_loop)
            .with_if(SiteFlags::HAS_TRACK_CALLER, site.has_track_caller)
            .with_if(SiteFlags::TRIVIAL_LEAF, trivial_leaf)
            .with_if(SiteFlags::REPR_SOLE_EXEMPT, repr_sole_exempt)
            .with_if(SiteFlags::COLD_DIVERGING, cold_diverging)
            .with_if(SiteFlags::CALLEE_HAS_MULTI_RET, callee_has_multi_ret)
            .with_if(SiteFlags::FLAT_MUTATOR, flat_mutator)
            .with_if(SiteFlags::CALLEE_IS_CLOSURE, callee_is_closure)
            .with_if(SiteFlags::CALLEE_TAKES_CLOSURE, callee_takes_closure)
            .with_if(SiteFlags::COLD_FALLBACK_SITE, cold_fallback)
            .with_if(SiteFlags::CALLEE_HAS_REF_PARAM, callee_has_ref_param)
            .with_if(SiteFlags::CALLEE_MUT_STRUCT_PARAM, callee_has_mut_struct)
            .with_if(SiteFlags::TINY_FANOUT, tiny_fanout)
            .with_if(SiteFlags::LOOP_CONSUMED_AGG_CTOR, loop_consumed_agg_ctor)
            .with_if(SiteFlags::SMALL_CONST_INT_ARG, small_const_int_arg);
        let cap_query = SiteCapQuery {
            callee_func,
            callee_bytes,
            flags: base_flags,
        };
        // Fast pre-splice cap and probe-budget check: if this site is over the exact
        // `size_limit` `evaluate_site` can grant (leaving 512 B headroom in case constant folding
        // shrinks the caller below the cap), or if a large caller exhausted its probe budget
        // (exempting `repr_sole_exempt` sites), reject immediately without cloning, cleaning,
        // lowering, and pretty-printing the caller.
        let over_cap = self.site_blocked_by_cap(state, &cap_query);
        if over_cap || (!repr_sole_exempt && state.probe_budget_exhausted()) {
            self.stats.declined_budget += 1;
            self.stats.decline(InlineDecline::CostRejected);
            return None;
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
            caller_bytes: state.bytes(),
            flags: base_flags.with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive),
        });
        let bounded_loop_virtualization = matches!(criterion, Criterion::LoopVirtualizable)
            && iterator_step
            && callee_bytes <= 560;
        if self.cost.speed_budget_exceeded()
            && !speed_facts.has(SpeedExemptFacts::SPEED_BUDGET_FREE)
            && !bounded_loop_virtualization
        {
            let rej_delta = (self.cost.growth - state.start_growth) + MIN_SITE_CHARGE;
            state.record_rejected_budget_delta(rej_delta);
            self.stats.hit_program_budget = true;
            self.stats.declined_budget += 1;
            self.stats.decline(InlineDecline::CostRejected);
            return None;
        }
        let provider = lookup.metadata(&site.callee)?;
        let call_op = state.current().blocks[site.block].op(site.op)?;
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
            _ => return None,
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
            let eval_flags = base_flags.with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive);
            let flat_mutator_exempt = flat_mutator
                && callee_bytes <= SPEED_FLAT_MUTATOR_FOOTPRINT
                && state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP;
            let compact_inline_always =
                is_compact_inline_always_non_loop_helper(callee_func, callee_bytes);
            let sole_multi_loop_iter = self.cost.is_speed()
                && is_speed_sole_multi_loop_iter_callee(
                    eval_flags,
                    callee_func,
                    callee_bytes,
                    state.bytes(),
                );
            let agg_ctor_exempt = self.cost.is_speed()
                && is_speed_loop_consumed_agg_ctor(
                    eval_flags,
                    callee_func,
                    callee_bytes,
                    state.bytes(),
                );
            let const_arg_loop_exempt = self.cost.is_speed()
                && is_speed_const_arg_single_loop_leaf(
                    eval_flags,
                    callee_func,
                    callee_bytes,
                    state.bytes(),
                );
            let fast_exit_sole_closure = self.cost.is_speed()
                && is_sole
                && is_speed_fast_exit_closure_helper(
                    eval_flags,
                    callee_func,
                    callee_bytes,
                    state.bytes(),
                );
            let non_loop_blocked = self.cost.is_speed()
                && !in_loop
                && !caller_recursive
                && !speed_facts.has(SpeedExemptFacts::SPEED_TINY_EXEMPT)
                && !repr_sole_exempt
                && !flat_mutator_exempt
                && !compact_inline_always
                && !sole_multi_loop_iter
                && !agg_ctor_exempt
                && !const_arg_loop_exempt
                && !fast_exit_sole_closure
                && state.bytes() > SPEED_NON_LOOP_GROWTH_CAP
                && callee_bytes > 384;
            let limit_blocked =
                self.site_max_size_limit(state, &cap_query)
                    .is_some_and(|max_limit| {
                        state.bytes().saturating_add(callee_bytes) > max_limit.saturating_add(512)
                    });
            if non_loop_blocked || limit_blocked {
                self.stats.declined_budget += 1;
                self.stats.decline(InlineDecline::CostRejected);
                return None;
            }
        }
        let site_abi = CallSiteAbi {
            args_len: site_args_len,
            caller_caller_location: state.current().sig.abi.caller_location,
            track_caller: site_track_caller,
        };
        Some(ScreenedInlineSite {
            site,
            callee_func,
            provider,
            callee_bytes,
            flags: base_flags.with_if(SiteFlags::ITERATOR_STEP, iterator_step),
            origin,
            site_abi,
        })
    }

    fn splice_and_clean_site(
        &mut self,
        state: &CallerState<'_, 'm>,
        probe: &mut CallerProbeCx,
        screened: &ScreenedInlineSite<'_, '_>,
        lookup: SiteLookup<'_, 'm>,
        need_uncleaned_current: bool,
    ) -> Option<PreparedSiteCandidate<'m>> {
        let site = screened.site;
        let mut imported = state.metadata().clone();
        let cache_callee = self.multi_site_callees.contains(&site.callee);
        let (prepared_callee, sentinel_assert_origin, cross_universe) =
            match crate::profile::time("inline.prepare_callee", || {
                self.prepare_callee_for_site(
                    &mut imported,
                    PrepareCalleeReq {
                        callee: &site.callee,
                        provider: screened.provider,
                        provider_uk: lookup.universe_key(&site.callee),
                        provider_delta: lookup.delta(&site.callee),
                        callee_func: screened.callee_func,
                        origin: screened.origin,
                        site_abi: screened.site_abi,
                        cache_callee,
                    },
                )
            }) {
                Ok(value) => value,
                Err(reason) => {
                    self.stats.decline(reason);
                    return None;
                }
            };
        let caller_interns = self.backend.caller_interns(&imported);
        let table = &caller_interns.types;
        if !splice_boundary_compatible(
            state.current(),
            site.block,
            site.op,
            &prepared_callee,
            table,
        ) {
            self.stats.decline(InlineDecline::SpliceInvalid);
            return None;
        }
        let merged_policy = union_carrier_policy(
            state.carrier_policy(),
            screened.callee_func.carrier_policy(),
        );
        let mut spliced = state.current().clone();
        let keep_prepared = screened.callee_func.sig.abi.caller_location;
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
            match crate::profile::time("inline.splice_verify", || {
                spliced.into_verified_carriers_with_interns::<PreAbi>(caller_interns, merged_policy)
            }) {
                Ok(candidate) => (candidate, None, current_blocks),
                Err(_) => {
                    self.stats.decline(InlineDecline::SpliceInvalid);
                    return None;
                }
            }
        } else {
            let retain_prepared =
                keep_prepared || need_uncleaned_current || !run_pre_clean_splice_verify();
            let splice_res = if retain_prepared {
                let res = splice(&mut spliced, site.block, site.op, &prepared_callee);
                kept_prepared = Some(prepared_callee);
                res
            } else {
                splice_owned(&mut spliced, site.block, site.op, prepared_callee)
            };
            if splice_res.is_err() {
                self.stats.decline(InlineDecline::SpliceInvalid);
                return None;
            }
            if run_pre_clean_splice_verify()
                && crate::profile::time("inline.splice_verify", || {
                    spliced
                        .verify_carriers_with_interns(caller_interns, merged_policy)
                        .is_err()
                })
            {
                self.stats.decline(InlineDecline::SpliceInvalid);
                return None;
            }
            let current_blocks = spliced.blocks.len();
            let scope = probe.dce.scope_for_probe(spliced_facts);
            // Clean by value (avoiding a full caller clone) and replay `splice_owned` in place
            // onto `state.ir` only when the probe is accepted and more sites remain.
            // In release builds without eager pre-clean verify, lazily re-splice on the rare
            // `CleanupInvalid` error path to preserve exact `SpliceInvalid` attribution.
            match crate::profile::time("inline.clean_candidate", || {
                clean_candidate_scoped(
                    spliced,
                    caller_interns,
                    merged_policy,
                    sentinel_assert_origin,
                    scope,
                    probe.dce.fresh_cache_for(table),
                    self.dce_workspace,
                )
            }) {
                Ok(cleaned) => (cleaned.verified, Some((scope, cleaned.dce)), current_blocks),
                Err(InlineDecline::CleanupInvalid) if !run_pre_clean_splice_verify() => {
                    let splice_err = if let Some(replay) = kept_prepared.as_ref() {
                        let mut check_spliced = state.current().clone();
                        splice(&mut check_spliced, site.block, site.op, replay).is_err()
                            || crate::profile::time("inline.splice_verify", || {
                                check_spliced
                                    .verify_carriers_with_interns(caller_interns, merged_policy)
                                    .is_err()
                            })
                    } else {
                        false
                    };
                    self.stats.decline(if splice_err {
                        InlineDecline::SpliceInvalid
                    } else {
                        InlineDecline::CleanupInvalid
                    });
                    return None;
                }
                Err(reason) => {
                    self.stats.decline(reason);
                    return None;
                }
            }
        };
        Some(PreparedSiteCandidate {
            imported,
            cross_universe,
            candidate,
            clean_info,
            current_blocks,
            kept_prepared,
            used_in_place,
            spliced_facts,
        })
    }

    /// Evaluates, splices, cleans, measures, and cost-checks one candidate call site.
    ///
    /// Leaves `state` untouched on any decline so no manual rollback is needed. Returns `true`
    /// iff the site was accepted and committed.
    fn try_inline_site(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe: &mut CallerProbeCx,
        site: &Site,
        criterion: Criterion,
        lookup: SiteLookup<'_, 'm>,
        need_uncleaned_current: bool,
    ) -> bool {
        let Some(screened) = self.prescreen_inline_site(state, probe, site, criterion, lookup)
        else {
            return false;
        };
        let Some(prepared) =
            self.splice_and_clean_site(state, probe, &screened, lookup, need_uncleaned_current)
        else {
            return false;
        };
        let PreparedSiteCandidate {
            imported,
            cross_universe,
            candidate,
            clean_info,
            current_blocks,
            kept_prepared,
            used_in_place,
            spliced_facts,
        } = prepared;
        let eval_callee = if screened.callee_func.sig.abi.caller_location {
            kept_prepared.as_ref().unwrap_or(screened.callee_func)
        } else {
            screened.callee_func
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
        let removed = if screened.flags.has(SiteFlags::IS_SOLE) && !refs.contains(&site.callee) {
            self.size_of(lookup, &site.callee).unwrap_or_default()
        } else {
            0
        };
        let current_bytes = state.bytes();
        if !self.cost.is_speed() {
            let footprint_limit = if site.has_track_caller {
                super::TRACK_CALLER_SHARED_FOOTPRINT
            } else {
                SHARED_CALLEE_FOOTPRINT
            };
            let const_fast_path_growth = criterion == Criterion::SmallCallee
                && !screened.flags.has(SiteFlags::IS_SOLE)
                && !screened.flags.has(SiteFlags::TRIVIAL_LEAF)
                && screened.callee_bytes > footprint_limit
                && after > current_bytes;
            let mega_caller_growth =
                matches!(self.config.profile, Some(crate::opts::Profile::ReleaseSize))
                    && after > SPEED_CALLER_CAP
                    && after > current_bytes;
            if const_fast_path_growth || mega_caller_growth {
                if let Some((scope, outcome)) = clean_info {
                    probe
                        .dce
                        .observe_probe(scope, outcome, false, spliced_facts);
                }
                self.stats.declined_budget += 1;
                self.stats.decline(InlineDecline::CostRejected);
                return false;
            }
        }
        let ticket = match self.cost.evaluate_site_detailed(&SiteCostInput {
            caller: state.caller,
            site,
            criterion,
            flags: screened
                .flags
                .with_if(
                    SiteFlags::CALLER_RECURSIVE,
                    self.recursive.contains(state.caller),
                )
                .with_if(
                    SiteFlags::REPR_SOLE_EXEMPT,
                    screened.flags.has(SiteFlags::REPR_SOLE_EXEMPT) && !refs.contains(&site.callee),
                ),
            limit: state.limit,
            bytes: current_bytes,
            after,
            callee_bytes: screened.callee_bytes,
            removed,
            callee_func: eval_callee,
        }) {
            Ok(ticket) => ticket,
            Err(reject) => {
                if let Some((scope, outcome)) = clean_info {
                    probe
                        .dce
                        .observe_probe(scope, outcome, false, spliced_facts);
                }
                // `cost.budget`: the whole site is reverted, never a partial inline.
                if let SiteReject::ProgramBudget { charge, .. } = reject {
                    let rej_delta =
                        (self.cost.growth - state.start_growth) + charge.max(MIN_SITE_CHARGE);
                    state.record_rejected_budget_delta(rej_delta);
                    self.stats.hit_program_budget = true;
                }
                self.stats.declined_budget += 1;
                self.stats.decline(reject.decline());
                return false;
            }
        };
        if let Some((scope, outcome)) = clean_info {
            probe.dce.observe_probe(scope, outcome, true, spliced_facts);
        }
        self.commit_ticket(state, ticket);
        if self.recursive.contains(&site.callee)
            && screened.flags.has(SiteFlags::IS_SOLE)
            && !refs.contains(&site.callee)
        {
            self.mutual_inlined.push(site.callee.clone());
        }
        self.stats.cross_object_applied += u32::from(Self::is_cross_object(
            state.metadata().universe,
            lookup,
            &site.callee,
            screened.provider,
        ));
        let caller_uk = state.metadata().universe_key();
        let used_pool = cross_universe || self.committed_universes.contains(&caller_uk);
        let inlined_non_leaf = !callee_is_inline_leaf(eval_callee);
        let next_current = match (
            clean_info.is_some() && need_uncleaned_current,
            kept_prepared,
        ) {
            (true, Some(replay)) => {
                let mut next_current = state.take_working_owned();
                let res = splice_owned(&mut next_current, site.block, site.op, replay);
                assert!(
                    res.is_ok(),
                    "invariant: accepted single-site splice replay must succeed: {res:?}"
                );
                Some(next_current)
            }
            _ => None,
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
        clippy::too_many_lines,
        reason = "splices sole-caller sites, runs trial cleanup, and evaluates all speed/size batch gates atomically"
    )]
    pub(super) fn try_inline_sole_caller_batch(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        dce: &mut ProbeDceState,
        req: SoleCallerBatchReq<'_, 'm>,
    ) -> Result<InlinedBatch<'m>, InlineDecline> {
        let SoleCallerBatchReq {
            callee,
            remaining,
            callee_func,
            provider,
            lookup,
        } = req;
        let callee_bytes = self.size_of(lookup, callee).unwrap_or(u64::MAX);
        let any_in_loop_pre = remaining.iter().any(|site| state.is_looping(site.block));
        let any_cond_in_loop_pre = remaining.iter().any(|site| {
            state.is_looping(site.block) && is_conditional_loop_block(state.current(), site.block)
        });
        let sole_batch_flags = SiteFlags::default()
            .with_if(SiteFlags::IS_SOLE, true)
            .with_if(
                SiteFlags::CALLER_RECURSIVE,
                self.recursive.contains(state.caller),
            )
            .with_if(SiteFlags::IN_LOOP, any_in_loop_pre)
            .with_if(SiteFlags::CONDITIONAL_IN_LOOP, any_cond_in_loop_pre)
            .with_if(
                SiteFlags::CALLEE_MUT_STRUCT_PARAM,
                self.callee_has_mut_struct_param_func(lookup, callee, callee_func),
            )
            .with_if(SiteFlags::TINY_FANOUT, true);
        if self.cost.is_speed()
            && ((any_in_loop_pre
                && callee_is_heavy_multi_loop_for_site(
                    sole_batch_flags,
                    callee_func,
                    callee_bytes,
                    state.bytes(),
                ))
                || (callee_bytes > SPEED_LOOP_CALLEE_FOOTPRINT
                    && is_blocked_conditional_multi_loop_for_site(
                        sole_batch_flags,
                        callee_func,
                        callee_bytes,
                        state.bytes(),
                    )))
        {
            return Err(InlineDecline::CostRejected);
        }
        let current_bytes = state.bytes();
        let caller_universe = state.metadata().universe;
        let mut trial_func = state.current().clone();
        let mut trial_meta = state.metadata().clone();
        let batch_policy =
            union_carrier_policy(state.carrier_policy(), callee_func.carrier_policy());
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
                PrepareCalleeReq {
                    callee,
                    provider,
                    provider_uk: lookup.universe_key(callee),
                    provider_delta: lookup.delta(callee),
                    callee_func,
                    origin,
                    site_abi,
                    cache_callee: remaining.len() >= 2,
                },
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
                splice(&mut trial_func, site.block, site.op, &prepared)
                    .map_err(|_| InlineDecline::SpliceInvalid)?;
                prepared_sites.push((site.block, site.op, prepared));
            } else {
                splice_owned(&mut trial_func, site.block, site.op, prepared)
                    .map_err(|_| InlineDecline::SpliceInvalid)?;
            }
        }

        let caller_interns = self.backend.caller_interns(&trial_meta);
        if run_pre_clean_splice_verify()
            && trial_func
                .verify_carriers_with_interns(caller_interns, batch_policy)
                .is_err()
        {
            return Err(InlineDecline::SpliceInvalid);
        }
        let scope = dce.scope_for_probe(batch_facts);
        let cleaned = match clean_candidate_scoped(
            trial_func,
            caller_interns,
            batch_policy,
            sentinel_origin,
            scope,
            dce.fresh_cache_for(&caller_interns.types),
            self.dce_workspace,
        ) {
            Ok(cleaned) => cleaned,
            Err(InlineDecline::CleanupInvalid) if retain_for_lazy_verify => {
                let mut check_spliced = state.current().clone();
                let mut splice_err = false;
                for (blk, op_idx, prepared) in prepared_sites {
                    if splice_owned(&mut check_spliced, blk, op_idx, prepared).is_err() {
                        splice_err = true;
                        break;
                    }
                }
                if !splice_err {
                    splice_err = crate::profile::time("inline.splice_verify", || {
                        check_spliced
                            .verify_carriers_with_interns(caller_interns, batch_policy)
                            .is_err()
                    });
                }
                return Err(if splice_err {
                    InlineDecline::SpliceInvalid
                } else {
                    InlineDecline::CleanupInvalid
                });
            }
            Err(reason) => return Err(reason),
        };
        let dce_outcome = cleaned.dce;
        let candidate = cleaned.verified;
        state.probes = state.probes.saturating_add(1);
        let Some((after, refs)) = self.measure_with_pool(state.caller, &candidate, &trial_meta)
        else {
            dce.observe_probe(scope, dce_outcome, false, batch_facts);
            return Err(InlineDecline::CostUnavailable);
        };
        let delta = after as i64 - current_bytes as i64;
        if !self.cost.is_speed()
            && matches!(self.config.profile, Some(crate::opts::Profile::ReleaseSize))
            && after > SPEED_CALLER_CAP
            && delta > 0
        {
            return Err(InlineDecline::CostRejected);
        }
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
        let caller_recursive = self.recursive.contains(state.caller);
        let flat_mutator_exempt = self.cost.is_speed()
            && callee_bytes <= SPEED_FLAT_MUTATOR_FOOTPRINT
            && current_bytes <= SPEED_SMALL_SOLE_CALLER_CAP
            && self.callee_is_flat_mutator(lookup, callee, callee_func);
        let sole_wrapper_collapse =
            net <= 0 && current_bytes <= SPEED_SOLE_WRAPPER_CALLER_CAP && after <= SPEED_CALLER_CAP;
        let compact_inline_always =
            is_compact_inline_always_non_loop_helper(callee_func, callee_bytes)
                && delta
                    <= (remaining.len() as i64).saturating_mul(SPEED_NON_LOOP_INLINE_ALWAYS_DELTA)
                && after <= SPEED_CALLER_CAP;
        let any_in_loop = remaining.iter().any(|site| state.is_looping(site.block));
        let speed_tiny_exempt =
            is_speed_tiny_exempt(callee_func, callee_bytes, trivial_pure_leaf(callee_func));
        let any_cold_fallback = !any_in_loop
            && current_bytes <= SPEED_V8_SMALL_CALLER_BYTES
            && remaining
                .iter()
                .any(|site| is_cold_fallback_site(state.current(), site.block));
        let all_loop_consumed_agg_ctor = !any_in_loop
            && remaining.iter().all(|site| {
                self.site_is_loop_consumed_agg_ctor(
                    state.current(),
                    site,
                    &state.looping,
                    callee,
                    callee_func,
                    callee_bytes,
                    true,
                    lookup,
                )
            });
        let all_small_const_int_arg = !any_in_loop
            && remaining.iter().all(|site| {
                self.site_is_const_arg_single_loop_leaf(
                    state.current(),
                    state.metadata(),
                    site,
                    callee_func,
                    callee_bytes,
                    current_bytes,
                )
            });
        let sole_eval_flags = SiteFlags::default()
            .with_if(SiteFlags::IS_SOLE, true)
            .with_if(SiteFlags::IN_LOOP, any_in_loop)
            .with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive)
            .with_if(SiteFlags::COLD_FALLBACK_SITE, any_cold_fallback)
            .with_if(
                SiteFlags::CALLEE_TAKES_CLOSURE,
                self.callee_takes_closure_func(lookup, callee, callee_func),
            )
            .with_if(
                SiteFlags::CALLEE_MUT_STRUCT_PARAM,
                self.callee_has_mut_struct_param_func(lookup, callee, callee_func),
            )
            .with_if(SiteFlags::TINY_FANOUT, true)
            .with_if(
                SiteFlags::LOOP_CONSUMED_AGG_CTOR,
                all_loop_consumed_agg_ctor,
            )
            .with_if(SiteFlags::SMALL_CONST_INT_ARG, all_small_const_int_arg);
        let sole_multi_loop_iter = self.cost.is_speed()
            && is_speed_sole_multi_loop_iter_callee(
                sole_eval_flags,
                callee_func,
                callee_bytes,
                current_bytes,
            );
        let loop_consumed_agg_ctor = self.cost.is_speed()
            && is_speed_loop_consumed_agg_ctor(
                sole_eval_flags,
                callee_func,
                callee_bytes,
                current_bytes,
            );
        let const_arg_single_loop_leaf = self.cost.is_speed()
            && is_speed_const_arg_single_loop_leaf(
                sole_eval_flags,
                callee_func,
                callee_bytes,
                current_bytes,
            );
        let fast_exit_closure_helper = self.cost.is_speed()
            && is_speed_fast_exit_closure_helper(
                sole_eval_flags,
                callee_func,
                callee_bytes,
                current_bytes,
            );
        let v8_cliff_capped = self.cost.v8_hot_helper_cliff_capped(
            sole_eval_flags,
            callee_func,
            speed_tiny_exempt || flat_mutator_exempt,
            current_bytes,
            after,
        );
        let non_loop_growth_capped = v8_cliff_capped
            || (self.cost.is_speed()
                && !caller_recursive
                && !speed_tiny_exempt
                && !flat_mutator_exempt
                && !compact_inline_always
                && !sole_wrapper_collapse
                && !sole_multi_loop_iter
                && !loop_consumed_agg_ctor
                && !const_arg_single_loop_leaf
                && !fast_exit_closure_helper
                && !any_in_loop
                && delta > SPEED_NON_LOOP_TINY_DELTA
                && after > SPEED_NON_LOOP_GROWTH_CAP);
        let tiny_for_rec = speed_tiny_exempt || callee_is_tiny_for_recursive_caller(callee_func);
        let max_rec_callee = if fast_exit_closure_helper {
            SPEED_SOLE_CLOSURE_HELPER_FOOTPRINT
        } else if callee_func.sig.abi.inline.wants_inline()
            || self.callee_is_closure_func(lookup, callee, callee_func)
        {
            SPEED_RECURSIVE_HINT_CALLEE_CAP
        } else {
            SPEED_RECURSIVE_CALLEE_CAP
        };
        let rec_caller_cap = if fast_exit_closure_helper {
            speed_fast_exit_closure_recursive_cap(true)
        } else {
            speed_recursive_caller_cap(any_in_loop, callee_func, callee_bytes)
        };
        let recursive_growth_capped = self.cost.is_speed()
            && caller_recursive
            && !tiny_for_rec
            && delta > 0
            && (after > rec_caller_cap || (!any_in_loop && callee_bytes > max_rec_callee));
        let compact_loop_batch = self.cost.is_speed()
            && any_in_loop
            && !self.recursive.contains(callee)
            && callee_bytes <= SPEED_RECURSIVE_COMPACT_LOOP_LEAF_FOOTPRINT
            && callee_is_inline_leaf(callee_func)
            && callee_loop_shape(callee_func).0 <= 1
            && after <= SPEED_RECURSIVE_LOOP_CALLER_CAP
            && after
                <= current_bytes.saturating_add(
                    (remaining.len() as u64).saturating_mul(callee_bytes.saturating_add(96)),
                );
        if non_loop_growth_capped
            || recursive_growth_capped
            || after > size_limit
            || (!compact_loop_batch
                && (net > 0 || after > current_bytes.saturating_add(callee_bytes)))
        {
            dce.observe_probe(scope, dce_outcome, false, batch_facts);
            return Err(InlineDecline::CostRejected);
        }
        dce.observe_probe(scope, dce_outcome, true, batch_facts);
        let ticket = if compact_loop_batch && net > 0 {
            self.cost.try_batch_ticket(net, false, true)
        } else {
            None
        };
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
            ticket,
        })
    }

    /// Prepares an imported callee for splicing at a call site, resolving any `#[track_caller]`
    /// location substitution, importing panic lang-item dependencies for non-optional `Assert` ops
    /// into the caller's summary when unambiguous, and tagging any still-unresolved callee `Assert`
    /// ops with a sentinel origin so any assert surviving DCE rejects inlining.
    pub(super) fn prepare_callee_for_site(
        &mut self,
        imported: &mut WorkMeta<'m>,
        req: PrepareCalleeReq<'_, 'm>,
    ) -> Result<(Func, Option<OriginId>, bool), InlineDecline> {
        let PrepareCalleeReq {
            callee,
            provider,
            provider_uk,
            provider_delta,
            callee_func,
            origin,
            site_abi,
            cache_callee,
        } = req;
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
                tpl.finalize_non_track_caller(is_optional_assert);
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

    /// Inlines small, drop-free, single-block closures passed to `HostIntrinsic::Try`
    /// (`mires::try_host`) whose body extracts fields/derefs from the closure environment and
    /// performs exactly one `ReturnKind::Plain` `#[js_extern]` call (returning either that extern
    /// call's value directly, or `JsValue::undefined()` / `()` after a `JsOp::Set` /
    /// `JsOp::IndexSet`).
    ///
    /// Replacing the `HostIntrinsic::Try(env)` call with the pure environment-extraction ops
    /// followed by the rewritten `#[js_extern]` op carrying the original `Result<Ok, JsValue>`
    /// return value lets `clean_candidate_scoped` fold the closure aggregate and local borrow
    /// cells away completely, while `lower/js/host.rs::js_extern_value` emits the structured
    /// `try { ... } catch ($te) { ... }` around the extern operation.
    fn try_inline_host_try_extern_closures(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe_dce: &mut ProbeDceState,
        lookup: SiteLookup<'_, 'm>,
    ) {
        const MAX_SITES_PER_CALLER: usize = 16;
        state.switch_to_accepted();
        for _ in 0..MAX_SITES_PER_CALLER {
            let candidate_site = {
                let caller_interns = self.backend.caller_interns(state.metadata());
                find_inlinable_host_try_extern_site(
                    state.caller,
                    state.current(),
                    caller_interns,
                    self.config.items,
                    lookup,
                )
            };
            let Some(site) = candidate_site else {
                break;
            };
            let Some(cl_func) = lookup.func(&site.closure_name) else {
                break;
            };
            let Some(provider) = lookup.metadata(&site.closure_name) else {
                break;
            };
            let mut imported = state.metadata().clone();
            let Ok((imported_cl, cross_universe)) = self.backend.import_in_place(
                &mut imported,
                provider,
                lookup.universe_key(&site.closure_name),
                lookup.delta(&site.closure_name),
                cl_func,
                site.origin,
            ) else {
                break;
            };
            let mut spliced = state.current().clone();
            if !splice_host_try_extern_closure(&mut spliced, &site, &imported_cl) {
                break;
            }
            let merged_policy =
                union_carrier_policy(state.carrier_policy(), cl_func.carrier_policy());
            let caller_interns = self.backend.caller_interns(&imported);
            let Ok(mut cleaned) = clean_candidate_scoped(
                spliced,
                caller_interns,
                merged_policy,
                None,
                DceScope::default(),
                probe_dce.fresh_cache_for(&caller_interns.types),
                self.dce_workspace,
            ) else {
                break;
            };
            // Pass 1 folds `Field(closure_env, i)` and sweeps the dead closure `Aggregate`, which
            // frees captured `&T` `BorrowView(Cell)` roots that were previously seen as escaping
            // into the closure aggregate. Re-cleaning once promotes `Deref(BorrowView(Cell))` to
            // `CellLoad`, unboxes cells, and forwards `CellLoad` straight to the stored SSA values.
            if cleaned.dce.changed && !cleaned.verified.as_func().cells.is_empty() {
                if let Ok(second) = clean_candidate_scoped(
                    cleaned.verified.as_func().clone(),
                    caller_interns,
                    merged_policy,
                    None,
                    DceScope::default(),
                    probe_dce.fresh_cache_for(&caller_interns.types),
                    self.dce_workspace,
                ) {
                    cleaned = second;
                }
            }
            state.probes = state.probes.saturating_add(1);
            let Some((after, refs)) =
                self.measure_with_pool(state.caller, &cleaned.verified, &imported)
            else {
                break;
            };
            let current_bytes = state.bytes();
            let removed = if (self.config.sole_referrer)(&site.closure_name, state.caller)
                && !refs.contains(&site.closure_name)
            {
                self.size_of(lookup, &site.closure_name).unwrap_or_default()
            } else {
                0
            };
            let net_delta = after as i64 - current_bytes as i64 - removed as i64;
            if net_delta > 0 {
                let raw_delta = after as i64 - current_bytes as i64;
                if after > state.limit
                    || self.cost.growth + raw_delta.max(MIN_SITE_CHARGE) > self.cost.budget as i64
                {
                    break;
                }
                self.cost.growth += raw_delta;
            } else {
                self.cost.growth += net_delta;
            }
            let caller_uk = state.metadata().universe_key();
            let used_pool = cross_universe || self.committed_universes.contains(&caller_uk);
            let current_blocks = cleaned.verified.blocks.len();
            state.record_accepted(AcceptedUpdate {
                current: None,
                current_blocks,
                func: cleaned.verified,
                metadata: imported,
                bytes: after,
                refs,
                sites_applied: 1,
                used_pool_interns: used_pool,
                inlined_non_leaf: false,
                trivial_leaf_only: false,
            });
        }
    }

    /// Post-repr SSA inlining of single-shot `HostIntrinsic::BoxRef` (`HostBox::with_ref`) and
    /// `HostIntrinsic::BoxMut` (`HostBox::with_mut`) closures.
    ///
    /// Replaces `BoxRef(cell, closure)` / `BoxMut(cell, closure)` with the exact `$b` validity
    /// check (throwing via `__rt.box_val(cell)` / `__rt.box_mut(cell, undefined)` on invalid or
    /// conflicting borrows, including `NaN`), extracts `cell.$v` directly into `&T` / `&mut T`,
    /// and splices the closure body directly into the caller via `splice_owned` whenever the
    /// closure is `!needs_drop`, statically resolved, and transitively proven non-reentrant
    /// (`SharedSafe` for `BoxRef`, `MutSafe` for `BoxMut`).
    ///
    /// Running inside Phase O2 (`allow_std_post_repr == true`) preserves original `HostBox`
    /// boundaries for pre-repr analyses (`rc_cell`, `heap`), while post-Phase-O `unbox_scalar`
    /// disqualifies any `HostBox<T>` reaching the emitted `__rt.box_val` / `__rt.box_mut`
    /// borrow-error sites. This eliminates nested closure trampolines and temporary array
    /// allocations (such as multi-hop `useSyncExternalStore` snapshot checks).
    fn try_inline_host_box_borrow_closures(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        probe_dce: &mut ProbeDceState,
        lookup: SiteLookup<'_, 'm>,
    ) {
        const MAX_BOX_SITES_PER_CALLER: usize = 16;
        state.switch_to_accepted();
        let mut rejected_closures: BTreeSet<JsName> = BTreeSet::new();
        for _ in 0..MAX_BOX_SITES_PER_CALLER {
            let candidate_site = {
                let caller_interns = self.backend.caller_interns(state.metadata());
                find_inlinable_host_box_borrow_site(
                    state.caller,
                    state.current(),
                    state.metadata(),
                    caller_interns,
                    self.config,
                    &self.backend,
                    lookup,
                    &rejected_closures,
                )
            };
            let Some(site) = candidate_site else {
                break;
            };
            let Some(cl_func) = lookup.func(&site.closure_name) else {
                rejected_closures.insert(site.closure_name);
                continue;
            };
            let Some(provider) = lookup.metadata(&site.closure_name) else {
                rejected_closures.insert(site.closure_name);
                continue;
            };
            let mut imported = state.metadata().clone();
            let Ok((imported_cl, cross_universe)) = self.backend.import_in_place(
                &mut imported,
                provider,
                lookup.universe_key(&site.closure_name),
                lookup.delta(&site.closure_name),
                cl_func,
                site.origin,
            ) else {
                rejected_closures.insert(site.closure_name);
                continue;
            };
            let cell_ty = state.current().ty(site.cell_val);
            let (synth_ids, synth_mark, synth_used_pool) = {
                let (interns_mut, mark, used_pool) =
                    self.backend.caller_interns_mut_with_mark(&mut imported);
                let ids = ensure_host_box_synth_ids(interns_mut, cell_ty);
                (ids, mark, used_pool)
            };
            let mut spliced = state.current().clone();
            let splice_ok = {
                let caller_interns = self.backend.caller_interns(&imported);
                splice_host_box_borrow_closure(
                    &mut spliced,
                    &site,
                    imported_cl,
                    &synth_ids,
                    &caller_interns.types,
                )
            };
            let Some(tracked_tmp_cell) = splice_ok else {
                self.backend
                    .rollback_caller_interns(&mut imported, synth_mark);
                rejected_closures.insert(site.closure_name);
                continue;
            };
            let merged_policy =
                union_carrier_policy(state.carrier_policy(), cl_func.carrier_policy());
            let cleaned_opt = {
                let caller_interns = self.backend.caller_interns(&imported);
                match clean_candidate_scoped(
                    spliced,
                    caller_interns,
                    merged_policy,
                    None,
                    DceScope::default(),
                    probe_dce.fresh_cache_for(&caller_interns.types),
                    self.dce_workspace,
                ) {
                    Ok(mut cleaned) => {
                        // Re-clean once when Pass 1 simplified cells/aggregates so `env_cell`,
                        // `Tuple1Ref`, and direct-Freeze `tmp_cell` fold completely before the
                        // soundness and size checks.
                        if cleaned.dce.changed && !cleaned.verified.as_func().cells.is_empty() {
                            if let Ok(second) = clean_candidate_scoped(
                                cleaned.verified.as_func().clone(),
                                caller_interns,
                                merged_policy,
                                None,
                                DceScope::default(),
                                probe_dce.fresh_cache_for(&caller_interns.types),
                                self.dce_workspace,
                            ) {
                                cleaned = second;
                            }
                        }
                        Some(cleaned)
                    }
                    Err(_) => None,
                }
            };
            let Some(cleaned) = cleaned_opt else {
                self.backend
                    .rollback_caller_interns(&mut imported, synth_mark);
                rejected_closures.insert(site.closure_name);
                continue;
            };
            // Soundness: for direct non-ZST Freeze `BoxRef`, `&T` must NEVER observe the address
            // of our synthetic `tmp_cell` instead of `{ $b: cell, $o: "$v" }`. Fail closed and
            // roll back if `tmp_cell` was not 100% eliminated by `clean_candidate_scoped`.
            if let Some(tc) = tracked_tmp_cell {
                if func_uses_cell(cleaned.verified.as_func(), tc) {
                    self.backend
                        .rollback_caller_interns(&mut imported, synth_mark);
                    rejected_closures.insert(site.closure_name);
                    continue;
                }
            }
            state.probes = state.probes.saturating_add(1);
            let Some((after, refs)) =
                self.measure_with_pool(state.caller, &cleaned.verified, &imported)
            else {
                self.backend
                    .rollback_caller_interns(&mut imported, synth_mark);
                rejected_closures.insert(site.closure_name);
                continue;
            };
            let current_bytes = state.bytes();
            let removed = if (self.config.sole_referrer)(&site.closure_name, state.caller)
                && !refs.contains(&site.closure_name)
            {
                self.size_of(lookup, &site.closure_name).unwrap_or_default()
            } else {
                0
            };
            let net_delta = after as i64 - current_bytes as i64 - removed as i64;
            if net_delta > 0 {
                let raw_delta = after as i64 - current_bytes as i64;
                if after > state.limit
                    || self.cost.growth + raw_delta.max(MIN_SITE_CHARGE) > self.cost.budget as i64
                {
                    self.backend
                        .rollback_caller_interns(&mut imported, synth_mark);
                    rejected_closures.insert(site.closure_name);
                    continue;
                }
                self.cost.growth += raw_delta;
            } else {
                self.cost.growth += net_delta;
            }
            let caller_uk = state.metadata().universe_key();
            let used_pool =
                cross_universe || synth_used_pool || self.committed_universes.contains(&caller_uk);
            let current_blocks = cleaned.verified.blocks.len();
            state.record_accepted(AcceptedUpdate {
                current: None,
                current_blocks,
                func: cleaned.verified,
                metadata: imported,
                bytes: after,
                refs,
                sites_applied: 1,
                used_pool_interns: used_pool,
                inlined_non_leaf: false,
                trivial_leaf_only: false,
            });
        }
    }

    /// The criterion one located site meets, if any (the checks that need the graph and interns
    /// were made when the site was collected). The loop shape is checked first: it is the one that
    /// may grow, so a site meeting it and a size criterion keeps the wider allowance.
    fn qualifies_release_size_shared_callee(
        &self,
        callee: &JsName,
        callee_func: &Func,
        callee_bytes: u64,
        caller_func: &Func,
        site: &Site,
        lookup: SiteLookup<'_, '_>,
    ) -> bool {
        if !matches!(self.config.profile, Some(crate::opts::Profile::ReleaseSize)) {
            return false;
        }
        (callee_func.sig.abi.inline.wants_inline()
            && callee_bytes <= SPEED_FAST_PATH_ACCESSOR_FOOTPRINT
            && !callee_has_loop(callee_func)
            && callee_has_call_free_fast_path(callee_func)
            && site_has_const_or_foldable_arg(caller_func, site))
            || (callee_bytes <= SPEED_SHARED_CALLEE_FOOTPRINT
                && lookup.metadata(callee).is_some_and(|meta| {
                    pure_known_variant_leaf(
                        callee_func,
                        self.backend.callee_view(meta, lookup.delta(callee)),
                    )
                }))
    }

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
            let caller_bytes = self.size_of(lookup, caller).unwrap_or(u64::MAX);
            let is_sole = (self.config.sole_referrer)(callee, caller);
            let caller_recursive = self.recursive.contains(caller);
            let in_loop = looping.get(site.block).copied().unwrap_or(false);
            let tiny_fanout = self.callee_is_tiny_fanout(callee, is_sole);
            // Check loop sites BEFORE `#[inline]` hints so hot-loop helpers (e.g. `Ord::min`,
            // `Vec::len`, `Vec::index`, `Range::into_iter`, `compare$closure_1`) receive the wider
            // `LoopVirtualizable` budget and slack instead of being shadowed by `InlineHint`.
            if in_loop
                && lookup.func(callee).is_none_or(|cf| {
                    let cond_in_loop = site_conditional_in_loop(func, site.block, true, cf);
                    let site_flags = SiteFlags::default()
                        .with_if(SiteFlags::IS_SOLE, is_sole)
                        .with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive)
                        .with_if(SiteFlags::IN_LOOP, true)
                        .with_if(SiteFlags::CONDITIONAL_IN_LOOP, cond_in_loop)
                        .with_if(
                            SiteFlags::CALLEE_IS_CLOSURE,
                            self.callee_is_closure_func(lookup, callee, cf),
                        )
                        .with_if(
                            SiteFlags::CALLEE_MUT_STRUCT_PARAM,
                            self.callee_has_mut_struct_param_func(lookup, callee, cf),
                        )
                        .with_if(SiteFlags::TINY_FANOUT, tiny_fanout);
                    !callee_is_heavy_multi_loop_for_site(site_flags, cf, callee_bytes, caller_bytes)
                })
                && (callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT
                    || lookup.func(callee).is_some_and(|cf| {
                        let cond_in_loop = site_conditional_in_loop(func, site.block, true, cf);
                        let site_flags = SiteFlags::default()
                            .with_if(SiteFlags::IS_SOLE, is_sole)
                            .with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive)
                            .with_if(SiteFlags::IN_LOOP, true)
                            .with_if(SiteFlags::CONDITIONAL_IN_LOOP, cond_in_loop)
                            .with_if(
                                SiteFlags::CALLEE_IS_CLOSURE,
                                self.callee_is_closure_func(lookup, callee, cf),
                            )
                            .with_if(
                                SiteFlags::CALLEE_MUT_STRUCT_PARAM,
                                self.callee_has_mut_struct_param_func(lookup, callee, cf),
                            )
                            .with_if(SiteFlags::TINY_FANOUT, tiny_fanout);
                        (!callee_has_loop(cf)
                            && callee_bytes <= SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT
                            && (is_sole
                                || caller_recursive
                                || self.callee_takes_closure_func(lookup, callee, cf)))
                            || is_speed_sole_multi_loop_iter_callee(
                                site_flags,
                                cf,
                                callee_bytes,
                                caller_bytes,
                            )
                            || is_speed_hot_loop_callee(
                                cf,
                                callee_bytes,
                                self.callee_has_multi_ret(lookup, callee, cf),
                                cond_in_loop,
                            )
                            || (callee_bytes <= SPEED_HOT_LOOP_CLOSURE_FOOTPRINT
                                && !cond_in_loop
                                && self.callee_is_closure_func(lookup, callee, cf))
                    }))
            {
                return Some(Criterion::LoopVirtualizable);
            }
            if let Some(callee_func) = lookup.func(callee) {
                let loop_consumed_agg_ctor = !in_loop
                    && self.site_is_loop_consumed_agg_ctor(
                        func,
                        site,
                        looping,
                        callee,
                        callee_func,
                        callee_bytes,
                        is_sole,
                        lookup,
                    );
                let small_const_int_arg = !in_loop
                    && self.site_is_const_arg_single_loop_leaf(
                        func,
                        metadata,
                        site,
                        callee_func,
                        callee_bytes,
                        caller_bytes,
                    );
                let helper_flags = SiteFlags::default()
                    .with_if(SiteFlags::IS_SOLE, is_sole)
                    .with_if(SiteFlags::CALLER_RECURSIVE, caller_recursive)
                    .with_if(SiteFlags::IN_LOOP, in_loop)
                    .with_if(
                        SiteFlags::CALLEE_TAKES_CLOSURE,
                        self.callee_takes_closure_func(lookup, callee, callee_func),
                    )
                    .with_if(
                        SiteFlags::CALLEE_MUT_STRUCT_PARAM,
                        self.callee_has_mut_struct_param_func(lookup, callee, callee_func),
                    )
                    .with_if(SiteFlags::TINY_FANOUT, tiny_fanout)
                    .with_if(SiteFlags::LOOP_CONSUMED_AGG_CTOR, loop_consumed_agg_ctor)
                    .with_if(SiteFlags::SMALL_CONST_INT_ARG, small_const_int_arg);
                if (callee_func.sig.abi.inline.is_always()
                    && callee_bytes <= SPEED_INLINE_ALWAYS_FOOTPRINT)
                    || (callee_func.sig.abi.inline.is_hint()
                        && callee_bytes <= SPEED_INLINE_HINT_FOOTPRINT)
                    || (!caller_recursive
                        && callee_func.sig.abi.inline.wants_inline()
                        && callee_bytes <= SPEED_SINGLE_LOOP_CLOSURE_HELPER_FOOTPRINT
                        && caller_bytes <= SPEED_SINGLE_LOOP_CLOSURE_CALLER_CAP
                        && callee_loop_shape(callee_func).0 == 1
                        && (self.callee_takes_closure_func(lookup, callee, callee_func)
                            || callee_is_inline_leaf(callee_func)))
                    || is_speed_fast_exit_closure_helper(
                        helper_flags,
                        callee_func,
                        callee_bytes,
                        caller_bytes,
                    )
                    || is_speed_sole_multi_loop_iter_callee(
                        helper_flags,
                        callee_func,
                        callee_bytes,
                        caller_bytes,
                    )
                    || is_speed_loop_consumed_agg_ctor(
                        helper_flags,
                        callee_func,
                        callee_bytes,
                        caller_bytes,
                    )
                    || is_speed_early_exit_single_loop_leaf(
                        helper_flags,
                        callee_func,
                        callee_bytes,
                        caller_bytes,
                    )
                    || is_speed_const_arg_single_loop_leaf(
                        helper_flags,
                        callee_func,
                        callee_bytes,
                        caller_bytes,
                    )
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
            || lookup.func(callee).is_some_and(|f| {
                trivial_pure_leaf(f)
                    || (!speed
                        && self.qualifies_release_size_shared_callee(
                            callee,
                            f,
                            callee_bytes,
                            func,
                            site,
                            lookup,
                        ))
                    || (speed
                        && (is_speed_tiny_exempt(f, callee_bytes, false)
                            || (callee_bytes <= SPEED_FLAT_MUTATOR_FOOTPRINT
                                && self.callee_is_flat_mutator(lookup, callee, f))
                            || (callee_bytes <= SPEED_COMPACT_LEAF_FOOTPRINT
                                && is_compact_acyclic_leaf(f))
                            || (callee_bytes <= SPEED_FAST_PATH_ACCESSOR_FOOTPRINT
                                && !callee_has_loop(f)
                                && (callee_has_call_free_fast_path(f)
                                    || self.callee_is_closure_func(lookup, callee, f)
                                    || self.callee_takes_closure_func(lookup, callee, f)
                                    || (f.blocks.len() <= 6
                                        && callee_total_ops(f)
                                            <= super::SPEED_RECURSIVE_TINY_OPS)))
                            || (callee_bytes <= super::SPEED_INTRA_SCC_SMALL_FOOTPRINT
                                && !callee_has_loop(f)
                                && callee_total_ops(f) <= super::SPEED_INTRA_SCC_SMALL_MAX_OPS
                                && super::sites::in_same_scc(self.config.graph, caller, callee)
                                && self.size_of(lookup, caller).unwrap_or(u64::MAX)
                                    <= super::SPEED_RECURSIVE_CALLER_CAP)))
            })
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

#[derive(Clone, Copy)]
enum HostTryOpLoc {
    Plain(usize),
    Invoke,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum HostTryClosureParamMode {
    /// Closure body takes its environment by value (`FnOnce`).
    ByValue,
    /// Closure body takes `&Closure` (`Fn`), as required by `mires::try_host<F: Fn() -> JsValue>`.
    ByRef,
}

#[derive(Clone, Copy)]
struct LinearClosureOpRef {
    block: RBlockId,
    /// `Some(idx)` for `block.plain_ops[idx]`, or `None` for the block's `RTerm::Invoke` op.
    op_idx: Option<usize>,
}

struct HostTryExternSite {
    block: RBlockId,
    loc: HostTryOpLoc,
    closure_val: ValueId,
    closure_name: JsName,
    origin: OriginId,
    param_mode: HostTryClosureParamMode,
    /// Ordered blocks walked along the straight-line path from entry to the extern call (used to
    /// propagate `Goto` block-parameter bindings during splicing).
    linear_blocks: Vec<RBlockId>,
    /// Pre-extern pure ops in execution order.
    pre_ops: Vec<LinearClosureOpRef>,
    /// The single qualifying `HostPayload::Extern` call op.
    ext_op: LinearClosureOpRef,
}

fn is_host_try_op(op: &Op, interns: &Interns) -> bool {
    let OpKind::Call {
        args,
        semantic:
            crate::jir::semantic::CallSemantic::Host(crate::jir::semantic::HostPayload::Marker {
                section,
                ..
            }),
        ..
    } = &op.kind
    else {
        return false;
    };
    args.len() == 1
        && interns
            .str(*section)
            .and_then(mires_marker_abi::host::HostIntrinsic::from_section)
            == Some(mires_marker_abi::host::HostIntrinsic::Try)
}

fn func_has_host_try_call(func: &Func, interns: &Interns) -> bool {
    func.blocks
        .iter()
        .any(|block| block.all_ops().any(|op| is_host_try_op(op, interns)))
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum BoxBorrowInlineKind {
    Shared,
    Mutable,
}

#[derive(Clone, Copy)]
enum HostBoxOpLoc {
    Plain(usize),
    Invoke,
}

#[derive(Clone, Copy)]
enum BoxClosureEnvMode {
    /// Zero-env `FnDef` (`fn(&T) -> R`).
    None,
    /// Closure body takes its environment by value (`FnOnce`).
    ByValue,
    /// Closure body takes `&Closure` / `&mut Closure` (`Fn` / `FnMut`).
    ByRef {
        mutable: bool,
        ref_ty: crate::jir::semantic::TypeId,
    },
}

#[derive(Clone, Copy)]
enum BoxClosureArgMode {
    DirectRef {
        ref_ty: crate::jir::semantic::TypeId,
    },
    Tuple1Ref {
        tuple_ty: crate::jir::semantic::TypeId,
        ref_ty: crate::jir::semantic::TypeId,
    },
}

#[derive(Clone, Copy)]
enum BoxInnerRefPlan {
    Zst,
    Indirect,
    DirectFreezeTempCell {
        inner_ty: crate::jir::semantic::TypeId,
    },
}

struct HostBoxBorrowSite {
    block: RBlockId,
    loc: HostBoxOpLoc,
    kind: BoxBorrowInlineKind,
    cell_val: ValueId,
    closure_val: ValueId,
    closure_ty: crate::jir::semantic::TypeId,
    closure_name: JsName,
    origin: OriginId,
    env_mode: BoxClosureEnvMode,
    arg_mode: BoxClosureArgMode,
    inner_plan: BoxInnerRefPlan,
}

struct HostBoxSynthIds {
    bool_ty: crate::jir::semantic::TypeId,
    f64_ty: crate::jir::semantic::TypeId,
    ref_str_ty: crate::jir::semantic::TypeId,
    jsval_ty: crate::jir::semantic::TypeId,
    s_truthy: crate::jir::StrId,
    s_prop_get: crate::jir::StrId,
    s_is_number: crate::jir::StrId,
    s_read: crate::jir::StrId,
    s_undefined: crate::jir::StrId,
    s_opaque_from_js: crate::jir::StrId,
    s_key_b: crate::jir::StrId,
    s_key_v: crate::jir::StrId,
    s_box_val: crate::jir::StrId,
    s_box_mut: crate::jir::StrId,
}

fn host_box_borrow_kind<'a>(
    op: &Op,
    interns: impl Into<InternsView<'a>>,
) -> Option<BoxBorrowInlineKind> {
    use crate::jir::semantic::{CallSemantic, HostPayload};
    use mires_marker_abi::host::HostIntrinsic;

    let interns = interns.into();
    let OpKind::Call {
        args,
        semantic:
            CallSemantic::Host(HostPayload::Marker {
                section, helpers, ..
            }),
        ..
    } = &op.kind
    else {
        return None;
    };
    if args.len() != 2
        || !helpers.is_empty()
        || crate::lower::js::host_box::UnboxBoxMarker::from_op(op).is_some()
    {
        return None;
    }
    match interns.str(*section).and_then(HostIntrinsic::from_section) {
        Some(HostIntrinsic::BoxRef) => Some(BoxBorrowInlineKind::Shared),
        Some(HostIntrinsic::BoxMut) => Some(BoxBorrowInlineKind::Mutable),
        _ => None,
    }
}

pub(super) fn func_has_host_box_borrow_call(func: &Func, interns: &Interns) -> bool {
    func.blocks.iter().any(|block| {
        block
            .all_ops()
            .any(|op| host_box_borrow_kind(op, interns).is_some())
    })
}

/// Resolves the static closure / `FnDef` callee name of a `HostIntrinsic::BoxRef` or
/// `HostIntrinsic::BoxMut` call site when its closure argument has `!needs_drop`.
pub(super) fn resolve_host_box_borrow_closure_name<'a>(
    func: &Func,
    op: &Op,
    interns: impl Into<InternsView<'a>>,
    items: &crate::lower::js::host::ItemIndex,
) -> Option<JsName> {
    use crate::jir::semantic::ItemId;
    use mires_object::jir::types::TypeKind;

    let interns = interns.into();
    host_box_borrow_kind(op, interns)?;
    let OpKind::Call { args, .. } = &op.kind else {
        return None;
    };
    let closure_val = *args.get(1)?;
    let closure_ty = func.ty(closure_val)?;
    let desc = interns.ty(closure_ty)?;
    if desc.layout.needs_drop() {
        return None;
    }
    let peeled_cl = desc.js.peeled;
    let def = match interns.ty(peeled_cl)?.kind {
        TypeKind::Closure { def, .. } | TypeKind::FnDef { def, .. } => def,
        _ => return None,
    };
    let item_id = ItemId {
        definition: def,
        instantiation: peeled_cl.0,
    };
    Some(JsName::new(items.get(&item_id)?.name.clone()))
}

fn std_op_is_box_borrow_non_reentrant(op: crate::jir::semantic::StandardOperation) -> bool {
    use crate::jir::semantic::StandardOperation as S;
    matches!(
        op,
        S::VecNew
            | S::VecWithCapacity
            | S::VecLen
            | S::VecCapacity
            | S::VecPush
            | S::VecReserve
            | S::VecAsSlice
            | S::VecAsMutSlice
            | S::VecIsEmpty
            | S::VecIndex
            | S::VecIndexMut
            | S::StringNew
            | S::StringWithCapacity
            | S::StringLen
            | S::StringCapacity
            | S::StringPush
            | S::StringPushStr
            | S::StringClear
            | S::StringAsStr
            | S::StringDrop
            | S::StrLen
            | S::StrIsCharBoundary
            | S::StrStartsWith
            | S::StrEndsWith
            | S::StrFind
            | S::StrRFind
            | S::StrContains
            | S::StrIndex
            | S::StrEq
            | S::StrCmp
            | S::StrStripPrefix
            | S::StrStripSuffix
            | S::StrTrim
            | S::StrTrimStart
            | S::StrTrimEnd
            | S::StrGet
            | S::StrPartialCmp
            | S::StrIsAscii
            | S::SliceIsAscii
            | S::SliceSwap
            | S::SliceCopyFromSlice
            | S::RcNew
            | S::RcClone
            | S::RcDeref
            | S::RcPtrEq
            | S::RcSameAlloc
            | S::RcStrongCount
            | S::RcFromStr
            | S::RcFromString
            | S::RcFromVec
            | S::RcFromSliceCopy
            | S::NativeRcNew
            | S::NativeRcClone
            | S::NativeRcDeref
            | S::NativeRcStrongCount
            | S::NativeRcWeakCount
            | S::NativeRcIsUnique
            | S::NativeRcAsPtr
            | S::NativeRcFromStr
            | S::NativeRcFromString
            | S::NativeRcFromVec
            | S::NativeRcFromSliceCopy
            | S::NativeRcDowncastUnchecked
            | S::CellSwap
            | S::IntToString
            | S::BoolToString
            | S::CharToString
            | S::F64SpecToString
            | S::NoAllocShimMarker
            | S::PanicHasCustomHook
            | S::BoxNew
            | S::TypedAlloc
            | S::TypedRealloc
            | S::TypedDealloc
            | S::TypedDeallocRaw
            | S::ManagedDealloc
            | S::RefCellNew
            | S::RefCellBorrow
            | S::RefCellBorrowMut
            | S::RefCellIntoInner
            | S::RefCellGetMut
            | S::RefCellReplace
            | S::RefCellRefDeref
            | S::RefCellRefMutDeref
            | S::RefCellRefMutDerefMut
    )
}

/// Recognizes the exact monotone `PropGet("$b")` (`typeof x.$b === "number" && x.$b >= 0`) and
/// `PropGet("$v")` (`OpaqueFromJs(x.$v)`) ops synthesized when an inner `HostIntrinsic::BoxRef`
/// was already SSA-inlined bottom-up inside `cur_func`. Rejects any general `PropGet("$b")` (such
/// as `try_with_mut`'s `b == 0` check or unused/escaping reads) so outer `Shared` inlining stays
/// strictly fail-closed.
fn is_inlined_shared_box_prop_get(
    cur_func: &Func,
    cur_interns: InternsView<'_>,
    op: &Op,
    args: &[ValueId],
) -> bool {
    use crate::jir::semantic::{CallSemantic, HostPayload};
    use mires_marker_abi::host::HostIntrinsic;
    use mires_object::jir::types::IntWidth;

    let (Some(res), [_, key_v]) = (op.result, args) else {
        return false;
    };
    let find_def = |target: ValueId| -> Option<&Op> {
        cur_func
            .blocks
            .iter()
            .find_map(|b| b.all_ops().find(|o| o.result == Some(target)))
    };
    let Some(Op {
        kind: OpKind::Const(ConstTree::Str(key_sym)),
        ..
    }) = find_def(*key_v)
    else {
        return false;
    };
    let Some(key) = cur_interns.str(*key_sym) else {
        return false;
    };

    let used_in_any_term = |val: ValueId| -> bool {
        cur_func.blocks.iter().any(|b| {
            let mut found = false;
            b.term.for_each_use(|u| {
                if u == val {
                    found = true;
                }
            });
            found
        })
    };
    let match_marker = |o: &Op| -> Option<(HostIntrinsic, Option<ValueId>)> {
        let OpKind::Call {
            args: a,
            semantic:
                CallSemantic::Host(HostPayload::Marker {
                    section, helpers, ..
                }),
            ..
        } = &o.kind
        else {
            return None;
        };
        if !helpers.is_empty() {
            return None;
        }
        let intr = cur_interns
            .str(*section)
            .and_then(HostIntrinsic::from_section)?;
        let only_arg = (a.len() == 1).then(|| a[0]);
        Some((intr, only_arg))
    };

    match key {
        "$b" => {
            if used_in_any_term(res) {
                return false;
            }
            let mut has_is_num = false;
            let mut has_read_ge_zero = false;
            for b in &cur_func.blocks {
                for use_op in b.all_ops() {
                    let mut uses_res = false;
                    use_op.kind.for_each_use(|u| {
                        if u == res {
                            uses_res = true;
                        }
                    });
                    if !uses_res {
                        continue;
                    }
                    match match_marker(use_op) {
                        Some((HostIntrinsic::IsNumber, Some(u))) if u == res => {
                            has_is_num = true;
                        }
                        Some((HostIntrinsic::Read, Some(u))) if u == res => {
                            let Some(read_v) = use_op.result else {
                                return false;
                            };
                            if used_in_any_term(read_v) {
                                return false;
                            }
                            let mut read_uses = 0usize;
                            for b2 in &cur_func.blocks {
                                for cmp_op in b2.all_ops() {
                                    let mut uses_read = false;
                                    cmp_op.kind.for_each_use(|u| {
                                        if u == read_v {
                                            uses_read = true;
                                        }
                                    });
                                    if !uses_read {
                                        continue;
                                    }
                                    let OpKind::Binary {
                                        op: BinaryOp::Ge,
                                        l,
                                        r,
                                        ..
                                    } = cmp_op.kind
                                    else {
                                        return false;
                                    };
                                    if l != read_v {
                                        return false;
                                    }
                                    let Some(Op {
                                        kind:
                                            OpKind::Const(ConstTree::Scalar {
                                                bits: 0,
                                                width: IntWidth::W64,
                                            }),
                                        ..
                                    }) = find_def(r)
                                    else {
                                        return false;
                                    };
                                    read_uses += 1;
                                }
                            }
                            if read_uses == 0 {
                                return false;
                            }
                            has_read_ge_zero = true;
                        }
                        _ => return false,
                    }
                }
            }
            has_is_num && has_read_ge_zero
        }
        "$v" => {
            if used_in_any_term(res) {
                return false;
            }
            let mut has_opaque = false;
            for b in &cur_func.blocks {
                for use_op in b.all_ops() {
                    let mut uses_res = false;
                    use_op.kind.for_each_use(|u| {
                        if u == res {
                            uses_res = true;
                        }
                    });
                    if !uses_res {
                        continue;
                    }
                    match match_marker(use_op) {
                        Some((HostIntrinsic::OpaqueFromJs, Some(u))) if u == res => {
                            has_opaque = true;
                        }
                        _ => return false,
                    }
                }
            }
            has_opaque
        }
        _ => false,
    }
}

/// Bounded fail-closed transitive non-reentrancy proof for a `HostIntrinsic::BoxRef` (`Shared`)
/// or `HostIntrinsic::BoxMut` (`Mutable`) closure body.
///
/// - For `Shared`: proves no transitive op can mutably borrow/take/drop/replace any `HostBox`,
///   inspect `$b` via `PropGet`/`PropSet` (such as `try_with_mut`), invoke arbitrary JS/callbacks,
///   or call an unknown/indirect/virtual/dynamic-drop target. Nested `BoxRef` calls recurse into
///   their statically resolved `!needs_drop` closure targets.
/// - For `Mutable`: proves the same AND forbids any nested `BoxRef`, `BoxVal`, or `BoxAlive` so
///   the omitted `$b = -1` flag can never be observed.
fn callee_is_box_borrow_safe(
    root_name: &JsName,
    kind: BoxBorrowInlineKind,
    items: &crate::lower::js::host::ItemIndex,
    backend: &ImportBackend<'_, '_, '_, '_>,
    lookup: SiteLookup<'_, '_>,
) -> bool {
    use crate::jir::repr::RCallee;
    use crate::jir::semantic::{CallSemantic, DropGlue, HostPayload};
    use mires_marker_abi::host::HostIntrinsic;

    const MAX_VISITED_FNS: usize = 32;
    let mut visited: BTreeSet<JsName> = BTreeSet::new();
    let mut stack: Vec<JsName> = vec![root_name.clone()];
    visited.insert(root_name.clone());

    while let Some(cur_name) = stack.pop() {
        let (Some(cur_func), Some(cur_meta)) = (lookup.func(&cur_name), lookup.metadata(&cur_name))
        else {
            return false;
        };
        let cur_interns = backend.callee_view(cur_meta, lookup.delta(&cur_name));
        for block in &cur_func.blocks {
            for op in block.all_ops() {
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
                    | OpKind::VtableEq { .. }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                    | OpKind::Intrinsic { .. } => {}
                    OpKind::NativeVec(nv) => {
                        if nv.effects().calls_unknown() {
                            return false;
                        }
                    }
                    OpKind::SoaVec(soa) => {
                        if soa.effects().calls_unknown() {
                            return false;
                        }
                    }
                    OpKind::NativeRc(rc) => {
                        use mires_jir_ssa::repr::NativeRcAction as A;
                        if !matches!(
                            rc.action,
                            A::New { .. }
                                | A::Clone { .. }
                                | A::Deref { .. }
                                | A::StrongCount { .. }
                                | A::WeakCount { .. }
                                | A::IsUnique { .. }
                                | A::PtrEq { .. }
                                | A::AsPtr { .. }
                                | A::FromStr { .. }
                                | A::FromString { .. }
                                | A::FromVec { .. }
                                | A::FromSliceCopy { .. }
                                | A::DowncastUnchecked { .. }
                        ) {
                            return false;
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::Direct(d),
                        ..
                    } => {
                        let Some(sym) = cur_interns.str(d.link_name) else {
                            return false;
                        };
                        let next = JsName::new(sym.to_owned());
                        if visited.insert(next.clone()) {
                            if visited.len() > MAX_VISITED_FNS {
                                return false;
                            }
                            stack.push(next);
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::Dynamic,
                        ..
                    }
                    | OpKind::Host { .. } => return false,
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => match semantic {
                        CallSemantic::Host(HostPayload::Marker {
                            section, helpers, ..
                        }) => {
                            if !helpers.is_empty() {
                                return false;
                            }
                            let Some(intr) = cur_interns
                                .str(*section)
                                .and_then(HostIntrinsic::from_section)
                            else {
                                return false;
                            };
                            match intr {
                                HostIntrinsic::Undefined
                                | HostIntrinsic::Null
                                | HostIntrinsic::IsUndefined
                                | HostIntrinsic::IsNull
                                | HostIntrinsic::Truthy
                                | HostIntrinsic::StrictEq
                                | HostIntrinsic::SameCaptureIdentity
                                | HostIntrinsic::IsBoolean
                                | HostIntrinsic::IsNumber
                                | HostIntrinsic::IsBigInt
                                | HostIntrinsic::IsString
                                | HostIntrinsic::IsFunction
                                | HostIntrinsic::IsObject
                                | HostIntrinsic::IsInteger
                                | HostIntrinsic::BigIntRange
                                | HostIntrinsic::Erase
                                | HostIntrinsic::Read
                                | HostIntrinsic::BadRead
                                | HostIntrinsic::Throw
                                | HostIntrinsic::Abort
                                | HostIntrinsic::Uint8ArrayFromBytes
                                | HostIntrinsic::Uint8ArrayLength
                                | HostIntrinsic::Uint8ArrayIntoBytes
                                | HostIntrinsic::ObjLit
                                | HostIntrinsic::ArrLit
                                | HostIntrinsic::VecArr
                                | HostIntrinsic::RawToJs
                                | HostIntrinsic::RawFromJs
                                | HostIntrinsic::OpaqueToJs
                                | HostIntrinsic::OpaqueFromJs
                                | HostIntrinsic::NoMemo
                                | HostIntrinsic::Map(_) => {}
                                HostIntrinsic::BoxNew if args.len() == 1 => {}
                                HostIntrinsic::BoxVal | HostIntrinsic::BoxAlive
                                    if kind == BoxBorrowInlineKind::Shared => {}
                                HostIntrinsic::BoxRef if kind == BoxBorrowInlineKind::Shared => {
                                    let Some(inner_cl) = resolve_host_box_borrow_closure_name(
                                        cur_func,
                                        op,
                                        cur_interns,
                                        items,
                                    ) else {
                                        return false;
                                    };
                                    if visited.insert(inner_cl.clone()) {
                                        if visited.len() > MAX_VISITED_FNS {
                                            return false;
                                        }
                                        stack.push(inner_cl);
                                    }
                                }
                                HostIntrinsic::PropGet
                                    if kind == BoxBorrowInlineKind::Shared
                                        && is_inlined_shared_box_prop_get(
                                            cur_func,
                                            cur_interns,
                                            op,
                                            args,
                                        ) => {}
                                _ => return false,
                            }
                        }
                        CallSemantic::Host(_) => return false,
                        CallSemantic::GlobalAllocator => {}
                        CallSemantic::Standard(std_op)
                            if std_op_is_box_borrow_non_reentrant(*std_op) => {}
                        CallSemantic::Standard(_)
                        | CallSemantic::Ordinary
                        | CallSemantic::RawParts => match callee {
                            RCallee::Nop => {}
                            RCallee::Runtime {
                                member,
                                sysroot: false,
                            } if kind == BoxBorrowInlineKind::Shared
                                && cur_interns.str(*member) == Some("box_val") => {}
                            RCallee::Direct { link_name, .. } => {
                                let Some(sym) = cur_interns.str(*link_name) else {
                                    return false;
                                };
                                let next = JsName::new(sym.to_owned());
                                if visited.insert(next.clone()) {
                                    if visited.len() > MAX_VISITED_FNS {
                                        return false;
                                    }
                                    stack.push(next);
                                }
                            }
                            RCallee::Indirect { .. }
                            | RCallee::Virtual { .. }
                            | RCallee::Foreign { .. }
                            | RCallee::Runtime { .. } => return false,
                        },
                    },
                }
            }
        }
    }
    true
}

fn classify_box_closure_params_and_inner(
    cl_func: &Func,
    cl_types: &TypeTable,
    is_closure: bool,
    closure_ty: crate::jir::semantic::TypeId,
    kind: BoxBorrowInlineKind,
) -> Option<(BoxClosureEnvMode, BoxClosureArgMode, BoxInnerRefPlan)> {
    use crate::jir::repr::Carrier;
    use mires_object::jir::types::TypeKind;

    let cl_params = cl_func.params();
    if cl_params.iter().any(|&p| {
        cl_func
            .values
            .get(p)
            .is_none_or(|d| d.carrier != Carrier::Baseline)
    }) {
        return None;
    }

    let (env_mode, ref_param) = if is_closure {
        if cl_params.len() != 2 {
            return None;
        }
        let p0 = cl_params[0];
        let p0_ty = cl_func.ty(p0)?;
        let env_mode = if p0_ty == closure_ty {
            BoxClosureEnvMode::ByValue
        } else if let Some(TypeKind::Reference { pointee, mutable }) =
            cl_types.get(cl_types.peeled(p0_ty)).map(|d| &d.kind)
        {
            if *pointee == closure_ty {
                BoxClosureEnvMode::ByRef {
                    mutable: *mutable,
                    ref_ty: p0_ty,
                }
            } else {
                return None;
            }
        } else {
            return None;
        };
        (env_mode, cl_params[1])
    } else {
        if cl_params.len() != 1 {
            return None;
        }
        (BoxClosureEnvMode::None, cl_params[0])
    };

    let expected_mut = kind == BoxBorrowInlineKind::Mutable;
    let ref_param_ty = cl_func.ty(ref_param)?;
    let (arg_mode, inner_ty) = match cl_types.get(cl_types.peeled(ref_param_ty)).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, mutable }) if *mutable == expected_mut => (
            BoxClosureArgMode::DirectRef {
                ref_ty: ref_param_ty,
            },
            *pointee,
        ),
        Some(TypeKind::Tuple(elems)) if elems.len() == 1 => {
            let elem_ty = elems[0];
            let Some(TypeKind::Reference { pointee, mutable }) =
                cl_types.get(cl_types.peeled(elem_ty)).map(|d| &d.kind)
            else {
                return None;
            };
            if *mutable != expected_mut {
                return None;
            }
            (
                BoxClosureArgMode::Tuple1Ref {
                    tuple_ty: ref_param_ty,
                    ref_ty: elem_ty,
                },
                *pointee,
            )
        }
        _ => return None,
    };

    let inner_desc = cl_types.get(inner_ty)?;
    if !inner_desc.layout.is_sized() || cl_types.crosses_transparent_union(inner_ty) {
        return None;
    }
    let inner_plan = if cl_types.is_zst(inner_ty) {
        BoxInnerRefPlan::Zst
    } else if cl_types.is_indirect(inner_ty) {
        BoxInnerRefPlan::Indirect
    } else if kind == BoxBorrowInlineKind::Shared && inner_desc.js.is_freeze {
        BoxInnerRefPlan::DirectFreezeTempCell { inner_ty }
    } else {
        return None;
    };

    Some((env_mode, arg_mode, inner_plan))
}

#[expect(
    clippy::too_many_arguments,
    reason = "host box borrow site finder needs caller state, interns, backend, lookup, and rejection set"
)]
fn find_inlinable_host_box_borrow_site(
    caller: &JsName,
    func: &Func,
    caller_meta: &WorkMeta<'_>,
    interns: &Interns,
    config: &InlineConfig<'_>,
    backend: &ImportBackend<'_, '_, '_, '_>,
    lookup: SiteLookup<'_, '_>,
    rejected_closures: &BTreeSet<JsName>,
) -> Option<HostBoxBorrowSite> {
    use crate::jir::repr::Carrier;
    use crate::jir::semantic::ItemId;
    use mires_object::jir::types::TypeKind;

    const MAX_CLOSURE_BLOCKS: usize = 24;
    const MAX_CLOSURE_OPS: usize = 120;

    let types = &interns.types;
    let check_op = |block: RBlockId, loc: HostBoxOpLoc, op: &Op| -> Option<HostBoxBorrowSite> {
        let kind = host_box_borrow_kind(op, interns)?;
        let OpKind::Call { args, .. } = &op.kind else {
            return None;
        };
        let cell_val = args[0];
        let closure_val = args[1];
        if func.values.get(cell_val)?.carrier != Carrier::Baseline
            || func.values.get(closure_val)?.carrier != Carrier::Baseline
        {
            return None;
        }
        if let Some(res_v) = op.result {
            if func.values.get(res_v)?.carrier != Carrier::Baseline {
                return None;
            }
        }
        if matches!(loc, HostBoxOpLoc::Invoke) {
            if let RTerm::Invoke { unwind, .. } = &func.blocks[block].term {
                if op.result.is_some_and(|r| unwind.args.contains(&r)) {
                    return None;
                }
            }
        }

        let closure_ty = func.ty(closure_val)?;
        if types.get(closure_ty).is_none_or(|d| d.layout.needs_drop()) {
            return None;
        }
        let peeled_cl = types.peeled(closure_ty);
        let (def, is_closure) = match &types.get(peeled_cl)?.kind {
            TypeKind::Closure { def, .. } => (*def, true),
            TypeKind::FnDef { def, .. } => (*def, false),
            _ => return None,
        };
        let item_id = ItemId {
            definition: def,
            instantiation: peeled_cl.0,
        };
        let closure_name = JsName::new(config.items.get(&item_id)?.name.clone());
        if closure_name == *caller
            || rejected_closures.contains(&closure_name)
            || !(config.zombie_free)(&closure_name)
            || config
                .call_retargets
                .and_then(|m| m.get(&closure_name))
                .is_some_and(|r| !r.is_empty())
        {
            return None;
        }

        let cl_func = lookup.func(&closure_name)?;
        let cl_meta = lookup.metadata(&closure_name)?;
        if !caller_meta.compatible(cl_meta)
            || cl_func.blocks.is_empty()
            || cl_func.blocks.len() > MAX_CLOSURE_BLOCKS
            || callee_total_ops(cl_func) > MAX_CLOSURE_OPS
            || cl_func.sig.abi.caller_location
            || cl_func.sig.abi.inline.is_never()
        {
            return None;
        }
        if matches!(loc, HostBoxOpLoc::Plain(_))
            && cl_func.has_invoke()
            && !super::eligibility::callee_has_only_noop_invokes(cl_func)
        {
            return None;
        }

        let cl_view = backend.callee_view(cl_meta, lookup.delta(&closure_name));
        let (env_mode, arg_mode, inner_plan) = classify_box_closure_params_and_inner(
            cl_func,
            cl_view.base_types(),
            is_closure,
            closure_ty,
            kind,
        )?;

        if let Some(res_v) = op.result {
            let res_ty = func.ty(res_v)?;
            for b in &cl_func.blocks {
                if let RTerm::Return(ret_opt) = b.term {
                    let rv = ret_opt?;
                    let rv_def = cl_func.values.get(rv)?;
                    if rv_def.carrier != Carrier::Baseline || rv_def.ty != res_ty {
                        return None;
                    }
                }
            }
        }

        if !callee_is_box_borrow_safe(&closure_name, kind, config.items, backend, lookup) {
            return None;
        }

        Some(HostBoxBorrowSite {
            block,
            loc,
            kind,
            cell_val,
            closure_val,
            closure_ty,
            closure_name,
            origin: op.origin,
            env_mode,
            arg_mode,
            inner_plan,
        })
    };

    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(site) = check_op(bi, HostBoxOpLoc::Plain(oi), op) {
                return Some(site);
            }
        }
        if let RTerm::Invoke { op, .. } = &block.term {
            if let Some(site) = check_op(bi, HostBoxOpLoc::Invoke, op.as_op()) {
                return Some(site);
            }
        }
    }
    None
}

fn alloc_synth_type_id(interns: &Interns, seed: u128) -> crate::jir::semantic::TypeId {
    use crate::jir::semantic::TypeId;
    let mut id = TypeId(0x424f_5849_4e4c_0000u128 ^ seed);
    while interns.types.get(id).is_some() {
        id = TypeId(id.0.wrapping_add(1));
    }
    id
}

fn ensure_host_box_synth_ids(
    interns: &mut Interns,
    cell_ty: Option<crate::jir::semantic::TypeId>,
) -> HostBoxSynthIds {
    use crate::jir::semantic::DefinitionId;
    use mires_marker_abi::host::HostIntrinsic;
    use mires_object::jir::types::{
        AdtKind, BoundaryKind, FloatWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, PointerForm, StructBoundaryKind, StructMeta, TypeDescriptor, TypeKind,
    };

    let nz1 = std::num::NonZeroU64::new(1).expect("1 != 0");
    let nz4 = std::num::NonZeroU64::new(4).expect("4 != 0");
    let nz8 = std::num::NonZeroU64::new(8).expect("8 != 0");

    let bool_ty = interns
        .types
        .iter()
        .find_map(|d| {
            (d.kind == TypeKind::Bool && d.js.transparent.is_none() && d.js.peeled == d.id)
                .then_some(d.id)
        })
        .unwrap_or_else(|| {
            let id = alloc_synth_type_id(interns, 1);
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts::sized(1, nz1),
                js: JsFacts::plain(id),
            });
            id
        });

    let f64_ty = interns
        .types
        .iter()
        .find_map(|d| {
            (d.kind == TypeKind::Float(FloatWidth::F64)
                && d.js.transparent.is_none()
                && d.js.peeled == d.id)
                .then_some(d.id)
        })
        .unwrap_or_else(|| {
            let id = alloc_synth_type_id(interns, 2);
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Float(FloatWidth::F64),
                layout: LayoutFacts::sized(8, nz8),
                js: JsFacts::plain(id),
            });
            id
        });

    let ref_str_ty = interns
        .types
        .iter()
        .find_map(|d| {
            if d.js.transparent.is_some() || d.js.peeled != d.id {
                return None;
            }
            match d.kind {
                TypeKind::Reference {
                    pointee,
                    mutable: false,
                } if interns.types.get(pointee).is_some_and(|p| {
                    p.kind == TypeKind::Str && p.js.transparent.is_none() && p.js.peeled == p.id
                }) =>
                {
                    Some(d.id)
                }
                _ => None,
            }
        })
        .unwrap_or_else(|| {
            let str_ty = interns
                .types
                .iter()
                .find_map(|d| {
                    (d.kind == TypeKind::Str && d.js.transparent.is_none() && d.js.peeled == d.id)
                        .then_some(d.id)
                })
                .unwrap_or_else(|| {
                    let id = alloc_synth_type_id(interns, 3);
                    interns.types.insert(TypeDescriptor {
                        id,
                        name: None,
                        kind: TypeKind::Str,
                        layout: LayoutFacts::unsized_layout(0, nz1),
                        js: JsFacts {
                            is_indirect: true,
                            needs_clone: false,
                            ..JsFacts::plain(id)
                        },
                    });
                    id
                });
            let id = alloc_synth_type_id(interns, 4);
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: str_ty,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, nz4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Str),
                    ..JsFacts::plain(id)
                },
            });
            id
        });

    let jsval_ty = interns
        .types
        .iter()
        .find_map(|d| {
            (d.boundary_kind() == BoundaryKind::HostAny
                && d.js.transparent.is_none()
                && d.js.peeled == d.id)
                .then_some(d.id)
        })
        .or_else(|| {
            cell_ty.filter(|&cty| {
                interns.types.get(cty).is_some_and(|d| {
                    d.boundary() == PinnedBoundary::Host
                        && !d.layout.needs_drop()
                        && !d.layout.is_zst()
                })
            })
        })
        .unwrap_or_else(|| {
            let id = alloc_synth_type_id(interns, 5);
            let s_name = interns.intern_str("JsValue");
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 0x424f_5849_4e4c_0005,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::Host,
                    kind: AdtKind::Struct {
                        name: s_name,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind: StructBoundaryKind::HostAny,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts::plain(id),
            });
            id
        });

    HostBoxSynthIds {
        bool_ty,
        f64_ty,
        ref_str_ty,
        jsval_ty,
        s_truthy: interns.intern_str(HostIntrinsic::Truthy.section_name()),
        s_prop_get: interns.intern_str(HostIntrinsic::PropGet.section_name()),
        s_is_number: interns.intern_str(HostIntrinsic::IsNumber.section_name()),
        s_read: interns.intern_str(HostIntrinsic::Read.section_name()),
        s_undefined: interns.intern_str(HostIntrinsic::Undefined.section_name()),
        s_opaque_from_js: interns.intern_str(HostIntrinsic::OpaqueFromJs.section_name()),
        s_key_b: interns.intern_str("$b"),
        s_key_v: interns.intern_str("$v"),
        s_box_val: interns.intern_str("box_val"),
        s_box_mut: interns.intern_str("box_mut"),
    }
}

fn func_uses_cell(func: &Func, target: crate::jir::repr::CellId) -> bool {
    use crate::jir::repr::Root;
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                op.kind,
                OpKind::CellAlloc(c)
                    | OpKind::CellLoad(c)
                    | OpKind::CellStore { cell: c, .. }
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        ..
                    } if c == target
            )
        })
    })
}

/// Rewrites a verified `HostIntrinsic::BoxRef`/`BoxMut` site into:
/// - Exact `cell` / `typeof cell.$b === "number"` / `(cell.$b >= 0 || cell.$b === 0)` validation
///   blocks branching to `err_bb` (`__rt.box_val(cell)` / `__rt.box_mut(cell, undefined)`),
/// - Direct `cell.$v` reference synthesis in `ok_bb`, and
/// - `splice_owned` grafting of `imported_cl` over the synthetic direct call in `ok_bb`.
///
/// Returns `Some(tracked_tmp_cell)` on success (`Some(Some(cid))` when a temporary cell was
/// allocated for direct Freeze `BoxRef` and must be verified eliminated post-clean), or `None`
/// if splicing failed closed.
#[expect(
    clippy::too_many_lines,
    reason = "constructs validation CFG blocks, reference/env arguments, and splices imported closure cleanly"
)]
fn splice_host_box_borrow_closure(
    func: &mut Func,
    site: &HostBoxBorrowSite,
    imported_cl: Func,
    synth: &HostBoxSynthIds,
    types: &TypeTable,
) -> Option<Option<crate::jir::repr::CellId>> {
    use crate::jir::origin::CallerLocation;
    use crate::jir::repr::{
        BlockTarget, CallLikeThrowingOpKind, Carrier, CellDef, InvokeOp, RBlock, RCallee, Root,
        SwitchCase,
    };
    use crate::jir::semantic::{CallSemantic, HostPayload};
    use mires_object::jir::types::IntWidth;

    let origin = site.origin;
    let mk_host_call = |section: crate::jir::StrId, args: Vec<ValueId>| -> OpKind {
        OpKind::Call {
            callee: RCallee::Nop,
            args,
            track_caller: CallerLocation::NotTracked,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section,
                def: crate::jir::semantic::DefinitionId {
                    crate_id: 0,
                    local_hash: 0,
                },
                helpers: Vec::new(),
            }),
        }
    };

    // Extract original call result, trailing ops, and terminator from `site.block`.
    enum OrigSiteTail {
        Plain {
            result: Option<ValueId>,
            rest_ops: Vec<Op>,
            term: RTerm,
        },
        Invoke {
            result: Option<ValueId>,
            normal: BlockTarget,
            unwind: BlockTarget,
        },
    }

    let orig_tail = match site.loc {
        HostBoxOpLoc::Plain(oi) => {
            if oi >= func.blocks[site.block].plain_ops.len() {
                return None;
            }
            let rest_ops = func.blocks[site.block].plain_ops.split_off(oi + 1);
            let call_op = func.blocks[site.block].plain_ops.pop()?;
            let term = std::mem::replace(&mut func.blocks[site.block].term, RTerm::Unreachable);
            OrigSiteTail::Plain {
                result: call_op.result,
                rest_ops,
                term,
            }
        }
        HostBoxOpLoc::Invoke => {
            let old_term = std::mem::replace(&mut func.blocks[site.block].term, RTerm::Unreachable);
            let RTerm::Invoke { op, normal, unwind } = old_term else {
                func.blocks[site.block].term = old_term;
                return None;
            };
            OrigSiteTail::Invoke {
                result: op.result(),
                normal,
                unwind,
            }
        }
    };

    // Pre-allocate the 4 (or 5 for Invoke) CFG blocks so branch targets are known up front.
    let chk_num_bb = func.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: Vec::new(),
        term: RTerm::Unreachable,
    });
    let chk_val_bb = func.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: Vec::new(),
        term: RTerm::Unreachable,
    });
    let err_bb = func.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: Vec::new(),
        term: RTerm::Unreachable,
    });
    let err_unreach_bb = matches!(orig_tail, OrigSiteTail::Invoke { .. }).then(|| {
        func.blocks.push(RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Unreachable,
        })
    });
    let ok_bb = func.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: Vec::new(),
        term: RTerm::Unreachable,
    });

    // 1. `site.block`: truthy check on `cell`.
    let v_truthy = func.push_value(synth.bool_ty, Carrier::Baseline, origin);
    func.blocks[site.block].plain_ops.push(Op {
        result: Some(v_truthy),
        kind: mk_host_call(synth.s_truthy, vec![site.cell_val]),
        origin,
    });
    func.blocks[site.block].term = RTerm::Switch {
        scrut: v_truthy,
        scrut_ty: synth.bool_ty,
        cases: vec![SwitchCase {
            value: 1,
            target: BlockTarget::new(chk_num_bb, Vec::new()),
        }],
        default: BlockTarget::new(err_bb, Vec::new()),
    };

    // 2. `chk_num_bb`: `b_raw = cell.$b; typeof b_raw === "number"`.
    let v_key_b = func.push_value(synth.ref_str_ty, Carrier::Baseline, origin);
    let v_b_raw = func.push_value(synth.jsval_ty, Carrier::Baseline, origin);
    let v_is_num = func.push_value(synth.bool_ty, Carrier::Baseline, origin);
    func.blocks[chk_num_bb].plain_ops.extend([
        Op {
            result: Some(v_key_b),
            kind: OpKind::Const(ConstTree::Str(synth.s_key_b)),
            origin,
        },
        Op {
            result: Some(v_b_raw),
            kind: mk_host_call(synth.s_prop_get, vec![site.cell_val, v_key_b]),
            origin,
        },
        Op {
            result: Some(v_is_num),
            kind: mk_host_call(synth.s_is_number, vec![v_b_raw]),
            origin,
        },
    ]);
    func.blocks[chk_num_bb].term = RTerm::Switch {
        scrut: v_is_num,
        scrut_ty: synth.bool_ty,
        cases: vec![SwitchCase {
            value: 1,
            target: BlockTarget::new(chk_val_bb, Vec::new()),
        }],
        default: BlockTarget::new(err_bb, Vec::new()),
    };

    // 3. `chk_val_bb`: `Shared` checks `b >= 0.0` (false on NaN and < 0); `Mutable` checks `b == 0.0`.
    let v_b_f64 = func.push_value(synth.f64_ty, Carrier::Baseline, origin);
    let v_zero = func.push_value(synth.f64_ty, Carrier::Baseline, origin);
    let v_ok_cmp = func.push_value(synth.bool_ty, Carrier::Baseline, origin);
    let cmp_op = match site.kind {
        BoxBorrowInlineKind::Shared => BinaryOp::Ge,
        BoxBorrowInlineKind::Mutable => BinaryOp::Eq,
    };
    func.blocks[chk_val_bb].plain_ops.extend([
        Op {
            result: Some(v_b_f64),
            kind: mk_host_call(synth.s_read, vec![v_b_raw]),
            origin,
        },
        Op {
            result: Some(v_zero),
            kind: OpKind::Const(ConstTree::Scalar {
                bits: u128::from(0.0_f64.to_bits()),
                width: IntWidth::W64,
            }),
            origin,
        },
        Op {
            result: Some(v_ok_cmp),
            kind: OpKind::Binary {
                op: cmp_op,
                l: v_b_f64,
                r: v_zero,
                ty: synth.f64_ty,
            },
            origin,
        },
    ]);
    func.blocks[chk_val_bb].term = RTerm::Switch {
        scrut: v_ok_cmp,
        scrut_ty: synth.bool_ty,
        cases: vec![SwitchCase {
            value: 1,
            target: BlockTarget::new(ok_bb, Vec::new()),
        }],
        default: BlockTarget::new(err_bb, Vec::new()),
    };

    // 4. `err_bb`: invoke `__rt.box_val(cell)` or `__rt.box_mut(cell, undefined)` to throw exact
    //    `TypeError` / `Error`, routing to `orig_unwind` if caller site was `Invoke`.
    let (err_member, err_args) = match site.kind {
        BoxBorrowInlineKind::Shared => (synth.s_box_val, vec![site.cell_val]),
        BoxBorrowInlineKind::Mutable => {
            let v_undef = func.push_value(synth.jsval_ty, Carrier::Baseline, origin);
            func.blocks[err_bb].plain_ops.push(Op {
                result: Some(v_undef),
                kind: mk_host_call(synth.s_undefined, Vec::new()),
                origin,
            });
            (synth.s_box_mut, vec![site.cell_val, v_undef])
        }
    };
    let err_callee = RCallee::Runtime {
        member: err_member,
        sysroot: false,
    };
    match &orig_tail {
        OrigSiteTail::Plain { .. } => {
            func.blocks[err_bb].plain_ops.push(Op {
                result: None,
                kind: OpKind::Call {
                    callee: err_callee,
                    args: err_args,
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                origin,
            });
            func.blocks[err_bb].term = RTerm::Unreachable;
        }
        OrigSiteTail::Invoke { unwind, .. } => {
            let unreach = err_unreach_bb?;
            func.blocks[err_bb].term = RTerm::Invoke {
                op: Box::new(InvokeOp::call_like(
                    None,
                    origin,
                    CallLikeThrowingOpKind::Call {
                        callee: err_callee,
                        args: err_args,
                        track_caller: CallerLocation::NotTracked,
                        semantic: CallSemantic::Ordinary,
                    },
                )),
                normal: BlockTarget::new(unreach, Vec::new()),
                unwind: unwind.clone(),
            };
        }
    }

    // 5. `ok_bb`: prepare closure env + `&T`/`&mut T` ref arg + placeholder call, then `splice_owned`.
    let mut call_args: Vec<ValueId> = Vec::with_capacity(2);
    match site.env_mode {
        BoxClosureEnvMode::None => {}
        BoxClosureEnvMode::ByValue => {
            call_args.push(site.closure_val);
        }
        BoxClosureEnvMode::ByRef { mutable, ref_ty } => {
            let v_env_ref = func.push_value(ref_ty, Carrier::Baseline, origin);
            if !mutable
                && types.is_indirect(site.closure_ty)
                && types.get(site.closure_ty).is_some_and(|d| d.js.is_freeze)
            {
                // Immutable borrow of an indirect Freeze closure env needs no synthetic cell.
                func.blocks[ok_bb].plain_ops.push(Op {
                    result: Some(v_env_ref),
                    kind: OpKind::BorrowView {
                        root: Root::Value(site.closure_val),
                        path: Vec::new(),
                        mutable: false,
                    },
                    origin,
                });
            } else {
                let env_cell = func.cells.push(CellDef {
                    ty: site.closure_ty,
                    boxed: !types.is_indirect(site.closure_ty),
                    preserve_identity: false,
                    origin,
                });
                func.blocks[ok_bb].plain_ops.extend([
                    Op {
                        result: None,
                        kind: OpKind::CellAlloc(env_cell),
                        origin,
                    },
                    Op {
                        result: None,
                        kind: OpKind::CellStore {
                            cell: env_cell,
                            v: site.closure_val,
                        },
                        origin,
                    },
                    Op {
                        result: Some(v_env_ref),
                        kind: OpKind::BorrowView {
                            root: Root::Cell(env_cell),
                            path: Vec::new(),
                            mutable,
                        },
                        origin,
                    },
                ]);
            }
            call_args.push(v_env_ref);
        }
    }

    let ref_ty = match site.arg_mode {
        BoxClosureArgMode::DirectRef { ref_ty } | BoxClosureArgMode::Tuple1Ref { ref_ty, .. } => {
            ref_ty
        }
    };
    let mut tracked_tmp_cell: Option<crate::jir::repr::CellId> = None;
    let v_ref = match site.inner_plan {
        BoxInnerRefPlan::Zst => {
            let v_undef = func.push_value(synth.jsval_ty, Carrier::Baseline, origin);
            let v_r = func.push_value(ref_ty, Carrier::Baseline, origin);
            func.blocks[ok_bb].plain_ops.extend([
                Op {
                    result: Some(v_undef),
                    kind: mk_host_call(synth.s_undefined, Vec::new()),
                    origin,
                },
                Op {
                    result: Some(v_r),
                    kind: mk_host_call(synth.s_opaque_from_js, vec![v_undef]),
                    origin,
                },
            ]);
            v_r
        }
        BoxInnerRefPlan::Indirect => {
            let v_key_v = func.push_value(synth.ref_str_ty, Carrier::Baseline, origin);
            let v_raw_v = func.push_value(synth.jsval_ty, Carrier::Baseline, origin);
            let v_r = func.push_value(ref_ty, Carrier::Baseline, origin);
            func.blocks[ok_bb].plain_ops.extend([
                Op {
                    result: Some(v_key_v),
                    kind: OpKind::Const(ConstTree::Str(synth.s_key_v)),
                    origin,
                },
                Op {
                    result: Some(v_raw_v),
                    kind: mk_host_call(synth.s_prop_get, vec![site.cell_val, v_key_v]),
                    origin,
                },
                Op {
                    result: Some(v_r),
                    kind: mk_host_call(synth.s_opaque_from_js, vec![v_raw_v]),
                    origin,
                },
            ]);
            v_r
        }
        BoxInnerRefPlan::DirectFreezeTempCell { inner_ty } => {
            let v_key_v = func.push_value(synth.ref_str_ty, Carrier::Baseline, origin);
            let v_raw_v = func.push_value(synth.jsval_ty, Carrier::Baseline, origin);
            let v_val_t = func.push_value(inner_ty, Carrier::Baseline, origin);
            let tmp_cell = func.cells.push(CellDef {
                ty: inner_ty,
                boxed: true,
                preserve_identity: false,
                origin,
            });
            tracked_tmp_cell = Some(tmp_cell);
            let v_r = func.push_value(ref_ty, Carrier::Baseline, origin);
            func.blocks[ok_bb].plain_ops.extend([
                Op {
                    result: Some(v_key_v),
                    kind: OpKind::Const(ConstTree::Str(synth.s_key_v)),
                    origin,
                },
                Op {
                    result: Some(v_raw_v),
                    kind: mk_host_call(synth.s_prop_get, vec![site.cell_val, v_key_v]),
                    origin,
                },
                Op {
                    result: Some(v_val_t),
                    kind: mk_host_call(synth.s_opaque_from_js, vec![v_raw_v]),
                    origin,
                },
                Op {
                    result: None,
                    kind: OpKind::CellAlloc(tmp_cell),
                    origin,
                },
                Op {
                    result: None,
                    kind: OpKind::CellStore {
                        cell: tmp_cell,
                        v: v_val_t,
                    },
                    origin,
                },
                Op {
                    result: Some(v_r),
                    kind: OpKind::BorrowView {
                        root: Root::Cell(tmp_cell),
                        path: Vec::new(),
                        mutable: false,
                    },
                    origin,
                },
            ]);
            v_r
        }
    };

    let arg1 = match site.arg_mode {
        BoxClosureArgMode::DirectRef { .. } => v_ref,
        BoxClosureArgMode::Tuple1Ref { tuple_ty, .. } => {
            let v_tup = func.push_value(tuple_ty, Carrier::Baseline, origin);
            func.blocks[ok_bb].plain_ops.push(Op {
                result: Some(v_tup),
                kind: OpKind::Aggregate {
                    ty: tuple_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![v_ref],
                },
                origin,
            });
            v_tup
        }
    };
    call_args.push(arg1);

    let splice_at = func.blocks[ok_bb].plain_ops.len();
    match orig_tail {
        OrigSiteTail::Plain {
            result,
            rest_ops,
            term,
        } => {
            func.blocks[ok_bb].plain_ops.push(Op {
                result,
                kind: OpKind::Call {
                    callee: RCallee::Nop,
                    args: call_args,
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                origin,
            });
            func.blocks[ok_bb].plain_ops.extend(rest_ops);
            func.blocks[ok_bb].term = term;
        }
        OrigSiteTail::Invoke {
            result,
            normal,
            unwind,
        } => {
            func.blocks[ok_bb].term = RTerm::Invoke {
                op: Box::new(InvokeOp::call_like(
                    result,
                    origin,
                    CallLikeThrowingOpKind::Call {
                        callee: RCallee::Nop,
                        args: call_args,
                        track_caller: CallerLocation::NotTracked,
                        semantic: CallSemantic::Ordinary,
                    },
                )),
                normal,
                unwind,
            };
        }
    }

    if !splice_boundary_compatible(func, ok_bb, splice_at, &imported_cl, types) {
        return None;
    }
    splice_owned(func, ok_bb, splice_at, imported_cl).ok()?;
    Some(tracked_tmp_cell)
}

fn func_has_live_cell_ops(func: &Func) -> bool {
    use crate::jir::repr::Root;
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                op.kind,
                OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView {
                        root: Root::Cell(_),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(_),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(_),
                        ..
                    }
            )
        })
    })
}

fn closure_param_is_unused(func: &Func, param: ValueId) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            let mut used = false;
            op.kind.for_each_use(|v| {
                if v == param {
                    used = true;
                }
            });
            if used {
                return false;
            }
        }
        let mut term_used = false;
        match &block.term {
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) | RTerm::Switch { scrut: v, .. }
                if *v == param =>
            {
                term_used = true;
            }
            _ => {}
        }
        block.term.for_each_target(|t| {
            if t.args.contains(&param) {
                term_used = true;
            }
        });
        if term_used {
            return false;
        }
    }
    true
}

/// Returns `true` iff `unwind_bb` is a drop-free unwind landing pad that merely resumes or aborts
/// unwinding (`Throw(None)` / `Unreachable`), so replacing the closure's `Invoke` with a direct
/// extern call inside the caller's `try { ... } catch ($te) { ... }` preserves all drops and
/// exception behavior.
fn unwind_block_is_drop_free_resume(func: &Func, start: RBlockId) -> bool {
    use crate::jir::semantic::{CastKind, DropGlue};
    let mut cur = start;
    let mut visited = BTreeSet::new();
    for _ in 0..4 {
        if !visited.insert(cur) {
            return false;
        }
        let Some(block) = func.blocks.get(cur) else {
            return false;
        };
        for op in &block.plain_ops {
            match &op.kind {
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Const(_)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    ..
                }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                _ => return false,
            }
        }
        match &block.term {
            RTerm::Throw(None) | RTerm::Unreachable => return true,
            RTerm::Goto(target) => cur = target.block,
            _ => return false,
        }
    }
    false
}

/// Returns `true` when `op` is either `HostIntrinsic::Undefined` directly or a 0-arg direct call
/// to a single-block helper whose body returns `HostIntrinsic::Undefined` (e.g.
/// `JsValue::undefined()` before inline propagation).
fn is_host_undefined_call(
    op: &Op,
    cl_interns: &Interns,
    items: &crate::lower::js::host::ItemIndex,
    lookup: SiteLookup<'_, '_>,
) -> bool {
    use crate::jir::semantic::{CallSemantic, HostPayload};
    use mires_marker_abi::host::HostIntrinsic;

    let OpKind::Call {
        callee,
        args,
        semantic,
        ..
    } = &op.kind
    else {
        return false;
    };
    if !args.is_empty() {
        return false;
    }
    if let CallSemantic::Host(HostPayload::Marker { section, .. }) = semantic {
        return cl_interns
            .str(*section)
            .and_then(HostIntrinsic::from_section)
            == Some(HostIntrinsic::Undefined);
    }
    if let (CallSemantic::Ordinary, mires_jir_ssa::repr::RCallee::Direct { item, .. }) =
        (semantic, callee)
    {
        let Some(entry) = items.get(item) else {
            return false;
        };
        let helper_name = JsName::new(entry.name.clone());
        let (Some(hf), Some(hm)) = (lookup.func(&helper_name), lookup.metadata(&helper_name))
        else {
            return false;
        };
        if hf.blocks.len() != 1 || !hf.params().is_empty() || hf.has_invoke() {
            return false;
        }
        let hb = &hf.blocks[RBlockId(0)];
        let RTerm::Return(Some(ret_v)) = hb.term else {
            return false;
        };
        return hb.plain_ops.len() <= 4
            && hb.plain_ops.iter().all(|hop| match &hop.kind {
                OpKind::Copy(_) | OpKind::Move(_) => true,
                OpKind::Call {
                    semantic: CallSemantic::Host(HostPayload::Marker { section, .. }),
                    args,
                    ..
                } => {
                    args.is_empty()
                        && hm
                            .interns
                            .str(*section)
                            .and_then(HostIntrinsic::from_section)
                            == Some(HostIntrinsic::Undefined)
                }
                _ => false,
            })
            && hb.plain_ops.iter().any(|hop| hop.result == Some(ret_v));
    }
    false
}

struct LinearClosurePlan {
    linear_blocks: Vec<RBlockId>,
    pre_ops: Vec<LinearClosureOpRef>,
    ext_op: LinearClosureOpRef,
    ext_desc: crate::descriptor::Descriptor,
    post_ops: Vec<LinearClosureOpRef>,
    ret_v: ValueId,
}

fn op_at_ref(func: &Func, r: LinearClosureOpRef) -> Option<&Op> {
    let blk = func.blocks.get(r.block)?;
    match r.op_idx {
        Some(idx) => blk.plain_ops.get(idx),
        None => match &blk.term {
            RTerm::Invoke { op, .. } => Some(op.as_op()),
            _ => None,
        },
    }
}

/// Validates that `cl_func` executes a straight-line path (following `Goto` edges and at most one
/// `Invoke` with a drop-free unwind landing pad) consisting solely of pure pre-ops, one qualifying
/// `ReturnKind::Plain` `#[js_extern]` call, and pure post-ops ending in `Return(Some(ret_v))`.
fn collect_linear_host_try_closure_plan(
    cl_func: &Func,
    cl_interns: &Interns,
    items: &crate::lower::js::host::ItemIndex,
    lookup: SiteLookup<'_, '_>,
) -> Option<LinearClosurePlan> {
    use crate::descriptor::{Descriptor, JsOp, ReturnKind, Root as DescRoot};
    use crate::jir::repr::Proj;
    use crate::jir::semantic::{CallSemantic, CastKind, DropGlue, HostPayload};

    let mut cur = RBlockId(0);
    let mut visited = BTreeSet::new();
    let mut linear_blocks = Vec::new();
    let mut pre_ops = Vec::new();
    let mut ext_op: Option<LinearClosureOpRef> = None;
    let mut ext_desc: Option<Descriptor> = None;
    let mut post_ops = Vec::new();
    let mut total_ops = 0usize;

    let try_decode_extern = |op: &Op| -> Option<Descriptor> {
        let OpKind::Call {
            semantic: CallSemantic::Host(HostPayload::Extern(ext_bytes)),
            track_caller,
            ..
        } = &op.kind
        else {
            return None;
        };
        if track_caller.is_tracked() {
            return None;
        }
        let text = std::str::from_utf8(cl_interns.bytes(*ext_bytes)?).ok()?;
        let desc = Descriptor::decode(text).ok()?;
        if desc.return_kind() != ReturnKind::Plain
            || desc.root() == DescRoot::Module
            || (matches!(desc.op, JsOp::Get { .. }) && desc.name == "length")
            || (matches!(desc.op, JsOp::Method { .. }) && desc.name == "charCodeAt")
        {
            return None;
        }
        Some(desc)
    };

    let check_pre_op = |op: &Op| -> bool {
        match &op.kind {
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Field { .. }
            | OpKind::Deref(_)
            | OpKind::Const(_)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                ..
            }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            OpKind::BorrowView {
                mutable: false,
                path,
                ..
            } => path
                .iter()
                .all(|p| matches!(p, Proj::Deref | Proj::Field { .. } | Proj::Downcast { .. })),
            _ => false,
        }
    };

    let check_post_op = |op: &Op| -> bool {
        matches!(
            &op.kind,
            OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    ..
                }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
                | OpKind::Const(ConstTree::Unit)
        ) || is_host_undefined_call(op, cl_interns, items, lookup)
    };

    for _ in 0..6 {
        if !visited.insert(cur) {
            return None;
        }
        let blk = cl_func.blocks.get(cur)?;
        linear_blocks.push(cur);
        for (oi, op) in blk.plain_ops.iter().enumerate() {
            total_ops += 1;
            if total_ops > 28 {
                return None;
            }
            let oref = LinearClosureOpRef {
                block: cur,
                op_idx: Some(oi),
            };
            if ext_op.is_none() {
                if let Some(desc) = try_decode_extern(op) {
                    ext_op = Some(oref);
                    ext_desc = Some(desc);
                } else if check_pre_op(op) {
                    pre_ops.push(oref);
                } else {
                    return None;
                }
            } else if check_post_op(op) {
                post_ops.push(oref);
            } else {
                return None;
            }
        }
        match &blk.term {
            RTerm::Goto(target) => {
                cur = target.block;
            }
            RTerm::Invoke { op, normal, unwind } => {
                if ext_op.is_some() {
                    return None;
                }
                let desc = try_decode_extern(op.as_op())?;
                if !unwind_block_is_drop_free_resume(cl_func, unwind.block) {
                    return None;
                }
                ext_op = Some(LinearClosureOpRef {
                    block: cur,
                    op_idx: None,
                });
                ext_desc = Some(desc);
                cur = normal.block;
            }
            RTerm::Return(Some(ret_v)) => {
                return Some(LinearClosurePlan {
                    linear_blocks,
                    pre_ops,
                    ext_op: ext_op?,
                    ext_desc: ext_desc?,
                    post_ops,
                    ret_v: *ret_v,
                });
            }
            _ => return None,
        }
    }
    None
}

fn find_inlinable_host_try_extern_site(
    caller: &JsName,
    func: &Func,
    interns: &Interns,
    items: &crate::lower::js::host::ItemIndex,
    lookup: SiteLookup<'_, '_>,
) -> Option<HostTryExternSite> {
    use crate::descriptor::JsOp;
    use crate::jir::semantic::{CastKind, ItemId};
    use mires_object::jir::types::{PinnedBoundary, TypeKind};

    let types = &interns.types;
    let check_op = |block: RBlockId, loc: HostTryOpLoc, op: &Op| -> Option<HostTryExternSite> {
        if !is_host_try_op(op, interns) {
            return None;
        }
        let OpKind::Call { args, .. } = &op.kind else {
            return None;
        };
        let closure_val = *args.first()?;
        let result_v = op.result?;
        let result_ty = func.ty(result_v)?;
        let peeled_res = types.peeled(result_ty);
        types.get(peeled_res)?.result_ok_variant()?;
        let TypeKind::Adt { args: res_args, .. } = &types.get(peeled_res)?.kind else {
            return None;
        };
        if res_args.len() != 2 {
            return None;
        }
        let (ok_ty, err_ty) = (res_args[0], res_args[1]);
        if !types
            .get(err_ty)
            .is_some_and(|d| matches!(d.boundary(), PinnedBoundary::Host))
        {
            return None;
        }

        let closure_ty = func.ty(closure_val)?;
        if types.get(closure_ty).is_none_or(|d| d.layout.needs_drop()) {
            return None;
        }
        let peeled_cl = types.peeled(closure_ty);
        let TypeKind::Closure { def, .. } = &types.get(peeled_cl)?.kind else {
            return None;
        };
        let item_id = ItemId {
            definition: *def,
            instantiation: peeled_cl.0,
        };
        let closure_name = JsName::new(items.get(&item_id)?.name.clone());
        if closure_name == *caller {
            return None;
        }
        let cl_func = lookup.func(&closure_name)?;
        let cl_meta = lookup.metadata(&closure_name)?;
        let cl_interns = cl_meta.interns;
        let cl_types = &cl_interns.types;

        if cl_func.sig.abi.caller_location || func_has_live_cell_ops(cl_func) {
            return None;
        }
        let cl_params = cl_func.params();
        match cl_params.len() {
            1 => {}
            2 => {
                let p1 = cl_params[1];
                let p1_ty = cl_func.ty(p1)?;
                if !cl_types.is_zst(p1_ty) || !closure_param_is_unused(cl_func, p1) {
                    return None;
                }
            }
            _ => return None,
        }
        let cl_p0_ty = cl_func.ty(cl_params[0])?;
        let param_mode = if cl_types.peeled(cl_p0_ty) == peeled_cl {
            HostTryClosureParamMode::ByValue
        } else if matches!(
            cl_types.get(cl_types.peeled(cl_p0_ty)).map(|d| &d.kind),
            Some(TypeKind::Reference {
                pointee,
                mutable: false,
            }) if cl_types.peeled(*pointee) == peeled_cl
        ) {
            HostTryClosureParamMode::ByRef
        } else {
            return None;
        };

        let plan = collect_linear_host_try_closure_plan(cl_func, cl_interns, items, lookup)?;
        let ext_op = op_at_ref(cl_func, plan.ext_op)?;
        let is_void_setter = matches!(plan.ext_desc.op, JsOp::Set { .. } | JsOp::IndexSet { .. });

        // Trace `ret_v` backward through `Goto` block-param args and copy/move/subtype forwarders.
        let mut param_arg_map: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        for &bb in &plan.linear_blocks {
            match &cl_func.blocks[bb].term {
                RTerm::Goto(t) | RTerm::Invoke { normal: t, .. } => {
                    for (&param, &arg) in cl_func.blocks[t.block].params.iter().zip(&t.args) {
                        param_arg_map.insert(param, arg);
                    }
                }
                _ => {}
            }
        }
        let find_post_def = |v: ValueId| -> Option<&Op> {
            plan.post_ops
                .iter()
                .filter_map(|&r| op_at_ref(cl_func, r))
                .find(|o| o.result == Some(v))
        };
        let mut cur = plan.ret_v;
        for _ in 0..12 {
            if let Some(&arg) = param_arg_map.get(&cur) {
                if arg != cur {
                    cur = arg;
                    continue;
                }
            }
            let Some(def_op) = find_post_def(cur) else {
                break;
            };
            match def_op.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if src != cur => cur = src,
                _ => break,
            }
        }

        if is_void_setter {
            let ext_is_void = ext_op
                .result
                .is_none_or(|r| cl_func.ty(r).is_some_and(|t| cl_types.is_zst(t)));
            let ok_is_void_or_jsval = types.is_zst(ok_ty)
                || types
                    .get(ok_ty)
                    .is_some_and(|d| matches!(d.boundary(), PinnedBoundary::Host));
            let ret_is_undef_or_unit = find_post_def(cur).is_some_and(|def_op| {
                matches!(def_op.kind, OpKind::Const(ConstTree::Unit))
                    || is_host_undefined_call(def_op, cl_interns, items, lookup)
            });
            if !ext_is_void || !ok_is_void_or_jsval || !ret_is_undef_or_unit {
                return None;
            }
        } else {
            let ext_res = ext_op.result?;
            if cur != ext_res {
                return None;
            }
            let ext_res_ty = cl_func.ty(ext_res)?;
            if cl_types.peeled(ext_res_ty) != types.peeled(ok_ty) {
                return None;
            }
        }

        Some(HostTryExternSite {
            block,
            loc,
            closure_val,
            closure_name,
            origin: op.origin,
            param_mode,
            linear_blocks: plan.linear_blocks,
            pre_ops: plan.pre_ops,
            ext_op: plan.ext_op,
        })
    };

    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(site) = check_op(bi, HostTryOpLoc::Plain(oi), op) {
                return Some(site);
            }
        }
        if let RTerm::Invoke { op, .. } = &block.term {
            if let Some(site) = check_op(bi, HostTryOpLoc::Invoke, op.as_op()) {
                return Some(site);
            }
        }
    }
    None
}

fn host_try_borrow_only_deref_used(
    imported_cl: &Func,
    site: &HostTryExternSite,
    cl_ext_op: &Op,
    block_param_src: &BTreeMap<ValueId, ValueId>,
    cand: ValueId,
) -> bool {
    let mut saw_deref = false;
    let check_op = |op: &Op| -> Option<bool> {
        let mut uses = false;
        op.kind.for_each_use(|v| {
            if v == cand {
                uses = true;
            }
        });
        if !uses {
            return Some(false);
        }
        if matches!(op.kind, OpKind::Deref(p) if p == cand) {
            Some(true)
        } else {
            None
        }
    };
    for &oref in &site.pre_ops {
        let Some(op) = op_at_ref(imported_cl, oref) else {
            return false;
        };
        match check_op(op) {
            Some(is_d) => saw_deref |= is_d,
            None => return false,
        }
    }
    if !matches!(check_op(cl_ext_op), Some(false)) {
        return false;
    }
    if block_param_src.values().any(|&a| a == cand) {
        return false;
    }
    saw_deref
}

enum ByRefRewrite {
    Handled,
    NotMatched,
    Fail,
}

struct HostTryByRefState<'a> {
    func: &'a mut Func,
    site: &'a HostTryExternSite,
    imported_cl: &'a Func,
    cl_ext_op: &'a Op,
    block_param_src: &'a BTreeMap<ValueId, ValueId>,
    orig_origin: crate::jir::OriginId,
    vmap: &'a mut CalleeMap<ValueId>,
    env_ref_aliases: &'a mut BTreeSet<ValueId>,
    virtual_ref_of: &'a mut BTreeMap<ValueId, ValueId>,
    pre_ops: &'a mut Vec<Op>,
}

fn try_rewrite_host_try_by_ref_op(state: &mut HostTryByRefState<'_>, op: &Op) -> ByRefRewrite {
    use crate::jir::repr::{Carrier, Proj, Root, ValueDef};
    use crate::jir::semantic::CastKind;

    match &op.kind {
        OpKind::Copy(src)
        | OpKind::Move(src)
        | OpKind::Cast {
            kind: CastKind::Subtype,
            v: src,
            ..
        } if state.env_ref_aliases.contains(src) => {
            if let Some(old_r) = op.result {
                state.env_ref_aliases.insert(old_r);
            }
            ByRefRewrite::Handled
        }
        OpKind::BorrowView {
            root: Root::Value(src),
            path,
            mutable: false,
        } if state.env_ref_aliases.contains(src) && path.as_slice() == [Proj::Deref] => {
            if let Some(old_r) = op.result {
                state.env_ref_aliases.insert(old_r);
            }
            ByRefRewrite::Handled
        }
        OpKind::Deref(src) if state.env_ref_aliases.contains(src) => {
            if let Some(old_r) = op.result {
                let new_r = state.func.values.push(state.imported_cl.values[old_r]);
                state.vmap.insert(Callee(old_r), new_r);
                state.pre_ops.push(Op {
                    result: Some(new_r),
                    kind: OpKind::Copy(state.site.closure_val),
                    origin: state.orig_origin,
                });
            }
            ByRefRewrite::Handled
        }
        OpKind::BorrowView {
            root: Root::Value(src),
            path,
            mutable: false,
        } if state.env_ref_aliases.contains(src) => {
            let [Proj::Deref, Proj::Field { field, ty }, rest @ ..] = path.as_slice() else {
                return ByRefRewrite::Fail;
            };
            let Some(old_r) = op.result else {
                return ByRefRewrite::Handled;
            };
            let f_val = state.func.values.push(ValueDef {
                ty: *ty,
                carrier: Carrier::Baseline,
                origin: state.orig_origin,
            });
            state.pre_ops.push(Op {
                result: Some(f_val),
                kind: OpKind::Field {
                    base: state.site.closure_val,
                    variant: None,
                    field: *field,
                },
                origin: state.orig_origin,
            });
            if rest.is_empty()
                && host_try_borrow_only_deref_used(
                    state.imported_cl,
                    state.site,
                    state.cl_ext_op,
                    state.block_param_src,
                    old_r,
                )
            {
                state.virtual_ref_of.insert(old_r, f_val);
            } else {
                let new_r = state.func.values.push(state.imported_cl.values[old_r]);
                state.vmap.insert(Callee(old_r), new_r);
                state.pre_ops.push(Op {
                    result: Some(new_r),
                    kind: OpKind::BorrowView {
                        root: Root::Value(f_val),
                        path: rest.to_vec(),
                        mutable: false,
                    },
                    origin: state.orig_origin,
                });
            }
            ByRefRewrite::Handled
        }
        OpKind::Deref(src) if state.virtual_ref_of.contains_key(src) => {
            let f_val = state.virtual_ref_of[src];
            if let Some(old_r) = op.result {
                let new_r = state.func.values.push(state.imported_cl.values[old_r]);
                state.vmap.insert(Callee(old_r), new_r);
                state.pre_ops.push(Op {
                    result: Some(new_r),
                    kind: OpKind::Copy(f_val),
                    origin: state.orig_origin,
                });
            }
            ByRefRewrite::Handled
        }
        OpKind::Drop {
            root: Root::Value(src),
            ..
        } if state.env_ref_aliases.contains(src) || state.virtual_ref_of.contains_key(src) => {
            ByRefRewrite::Handled
        }
        _ => ByRefRewrite::NotMatched,
    }
}

fn splice_host_try_extern_closure(
    func: &mut Func,
    site: &HostTryExternSite,
    imported_cl: &Func,
) -> bool {
    let Some(&cl_param) = imported_cl.params().first() else {
        return false;
    };
    let Some(cl_ext_op) = op_at_ref(imported_cl, site.ext_op) else {
        return false;
    };
    let (orig_result, orig_origin) = match site.loc {
        HostTryOpLoc::Plain(oi) => {
            let Some(op) = func.blocks[site.block].plain_ops.get(oi) else {
                return false;
            };
            (op.result, op.origin)
        }
        HostTryOpLoc::Invoke => {
            let RTerm::Invoke { op, .. } = &func.blocks[site.block].term else {
                return false;
            };
            (op.as_op().result, op.as_op().origin)
        }
    };

    // Map linear `Goto` block parameters inside `imported_cl` to their incoming block args.
    let mut block_param_src: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for &bb in &site.linear_blocks {
        if bb == site.ext_op.block {
            break;
        }
        if let RTerm::Goto(target) = &imported_cl.blocks[bb].term {
            for (&param, &arg) in imported_cl.blocks[target.block]
                .params
                .iter()
                .zip(&target.args)
            {
                block_param_src.insert(param, arg);
            }
        }
    }

    let mut vmap = CalleeMap::<ValueId>::empty(imported_cl.values.len());
    let mut env_ref_aliases: BTreeSet<ValueId> = BTreeSet::new();
    let mut virtual_ref_of: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    match site.param_mode {
        HostTryClosureParamMode::ByValue => {
            vmap.insert(Callee(cl_param), site.closure_val);
        }
        HostTryClosureParamMode::ByRef => {
            env_ref_aliases.insert(cl_param);
        }
    }

    let mut pre_ops = Vec::with_capacity(site.pre_ops.len());
    let mut cur_bb_idx = 0usize;
    for &oref in &site.pre_ops {
        while cur_bb_idx < site.linear_blocks.len() && site.linear_blocks[cur_bb_idx] != oref.block
        {
            let prev_bb = site.linear_blocks[cur_bb_idx];
            if let RTerm::Goto(target) = &imported_cl.blocks[prev_bb].term {
                for (&param, &arg) in imported_cl.blocks[target.block]
                    .params
                    .iter()
                    .zip(&target.args)
                {
                    if env_ref_aliases.contains(&arg) {
                        env_ref_aliases.insert(param);
                    } else if let Some(&fval) = virtual_ref_of.get(&arg) {
                        virtual_ref_of.insert(param, fval);
                    } else if let Some(mapped) = vmap.get(Callee(arg)) {
                        vmap.insert(Callee(param), mapped);
                    } else {
                        return false;
                    }
                }
            }
            cur_bb_idx += 1;
        }
        let Some(op) = op_at_ref(imported_cl, oref) else {
            return false;
        };

        if site.param_mode == HostTryClosureParamMode::ByRef {
            let mut st = HostTryByRefState {
                func,
                site,
                imported_cl,
                cl_ext_op,
                block_param_src: &block_param_src,
                orig_origin,
                vmap: &mut vmap,
                env_ref_aliases: &mut env_ref_aliases,
                virtual_ref_of: &mut virtual_ref_of,
                pre_ops: &mut pre_ops,
            };
            match try_rewrite_host_try_by_ref_op(&mut st, op) {
                ByRefRewrite::Handled => continue,
                ByRefRewrite::Fail => return false,
                ByRefRewrite::NotMatched => {}
            }
        }

        let mut kind = op.kind.clone();
        if remap_op_kind_values(&mut kind, &vmap).is_err() {
            return false;
        }
        let result = op.result.map(|old_r| {
            let new_r = func.values.push(imported_cl.values[old_r]);
            vmap.insert(Callee(old_r), new_r);
            new_r
        });
        pre_ops.push(Op {
            result,
            kind,
            origin: orig_origin,
        });
    }

    // Flush any remaining `Goto` transitions between the last pre-op block and `ext_op.block`.
    while cur_bb_idx < site.linear_blocks.len()
        && site.linear_blocks[cur_bb_idx] != site.ext_op.block
    {
        let prev_bb = site.linear_blocks[cur_bb_idx];
        if let RTerm::Goto(target) = &imported_cl.blocks[prev_bb].term {
            for (&param, &arg) in imported_cl.blocks[target.block]
                .params
                .iter()
                .zip(&target.args)
            {
                let Some(mapped) = vmap.get(Callee(arg)) else {
                    return false;
                };
                vmap.insert(Callee(param), mapped);
            }
        }
        cur_bb_idx += 1;
    }

    let mut ext_kind = cl_ext_op.kind.clone();
    if remap_op_kind_values(&mut ext_kind, &vmap).is_err() {
        return false;
    }
    let OpKind::Call {
        callee,
        args,
        semantic,
        ..
    } = ext_kind
    else {
        return false;
    };
    let track_caller = crate::jir::origin::CallerLocation::NotTracked;

    match site.loc {
        HostTryOpLoc::Plain(oi) => {
            let ext_op = Op {
                result: orig_result,
                kind: OpKind::Call {
                    callee,
                    args,
                    track_caller,
                    semantic,
                },
                origin: orig_origin,
            };
            func.blocks[site.block]
                .plain_ops
                .splice(oi..=oi, pre_ops.into_iter().chain(std::iter::once(ext_op)));
        }
        HostTryOpLoc::Invoke => {
            let invoke_op = mires_jir_ssa::repr::InvokeOp::call_like(
                orig_result,
                orig_origin,
                mires_jir_ssa::repr::CallLikeThrowingOpKind::Call {
                    callee,
                    args,
                    track_caller,
                    semantic,
                },
            );
            func.blocks[site.block].plain_ops.extend(pre_ops);
            if let RTerm::Invoke { op, .. } = &mut func.blocks[site.block].term {
                **op = invoke_op;
            }
        }
    }
    true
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
                shape: crate::jir::types::JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(I32)
            },
        };
        let bool_desc = TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(BOOL),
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
                width: IntWidth::W32,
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
                f.into_verified::<PreAbi>(&interns.types)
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
                width: IntWidth::W32,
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
                OpKind::Const(ConstTree::Scalar {
                    bits: 9,
                    width: IntWidth::W32,
                }),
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
            OpKind::Const(ConstTree::Scalar {
                bits: 3,
                width: IntWidth::W32,
            }),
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
        caller
            .into_verified::<PreAbi>(&interns.types)
            .expect("in-place inlined leaf must verify cleanly");
    }

    #[test]
    fn size_first_batches_distinct_trivial_leaves_and_speed_prescreens_cold_growth() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut interns = test_interns();
        let verify = |f: Func, interns: &Interns| {
            f.into_verified::<PreAbi>(&interns.types)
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

    #[test]
    fn filtered_partition_preinlines_tiny_leaf_into_imported_callee() {
        use crate::opt::inline::run_with_shared_interns_filtered;

        // Filtered partition mode (`eligible_callers = Some({own_caller})`):
        // `own_caller` (16,957 B, loop) -> `imported_contains` (757 B, #[inline]) ->
        // `imported_le` (72 B, tiny leaf).
        // `expand_eligible_for_imported_preinline` must fold `imported_le` into
        // `imported_contains` FIRST (shrinking it 757 B -> 110 B) so `own_caller` inlines
        // `imported_contains` in the same bottom-up pass!
        let mut interns = test_interns();
        let verify = |f: Func, interns: &Interns| {
            f.into_verified::<PreAbi>(&interns.types)
                .expect("valid test func")
        };
        let s_le = interns.intern_str("imported_le");
        let s_contains = interns.intern_str("imported_contains");
        let n_le = JsName::new("imported_le".to_owned());
        let n_contains = JsName::new("imported_contains".to_owned());
        let n_caller = JsName::new("own_caller".to_owned());

        let fn_le = {
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Hint,
                },
                arguments: vec![I32],
                result: I32,
            };
            let mut b = FuncBuilder::new(item(501), sig);
            let p = b.param(I32, O);
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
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
        };
        let fn_contains = {
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Hint,
                },
                arguments: vec![I32],
                result: I32,
            };
            let mut b = FuncBuilder::new(item(502), sig);
            let p = b.param(I32, O);
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(501),
                        link_name: s_le,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };
        let fn_caller = {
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
            let mut b = FuncBuilder::new(item(503), sig);
            let p = b.param(I32, O);
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: p,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let _r = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(502),
                        link_name: s_contains,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(exit, RTerm::Return(Some(p)));
            b.finish()
        };

        let mut funcs = BTreeMap::from([
            (n_le.clone(), Ok(verify(fn_le, &interns))),
            (n_contains.clone(), Ok(verify(fn_contains, &interns))),
            (n_caller.clone(), Ok(verify(fn_caller, &interns))),
        ]);
        let sizes = BTreeMap::from([
            (n_le.clone(), 72),
            (n_contains.clone(), 757),
            (n_caller.clone(), 16_957), // past SPEED_CALLER_CAP, only <= 160 B tiny leaf inlines
        ]);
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
        let (stats, _) = run_with_shared_interns_filtered(
            &mut funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &ItemIndex::new(),
                measure: &|name, func, _| {
                    let calls = count_calls(func);
                    if name == &n_contains {
                        // Shrunk from 757 B -> 110 B once `imported_le` is inlined!
                        let bytes = if calls == 0 { 110 } else { 757 };
                        let refs = if calls == 0 {
                            BTreeSet::new()
                        } else {
                            BTreeSet::from([n_le.clone()])
                        };
                        Some((bytes, refs))
                    } else if name == &n_caller {
                        let bytes = if calls == 0 { 17_020 } else { 16_957 };
                        let refs = if calls == 0 {
                            BTreeSet::new()
                        } else {
                            BTreeSet::from([n_contains.clone()])
                        };
                        Some((bytes, refs))
                    } else {
                        Some((sizes[name], BTreeSet::new()))
                    }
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
            Some(BTreeSet::from([n_caller.clone()])),
        );
        assert_eq!(
            count_calls(funcs[&n_contains].as_ref().unwrap()),
            0,
            "imported_contains must pre-inline imported_le bottom-up"
        );
        assert_eq!(
            count_calls(funcs[&n_caller].as_ref().unwrap()),
            0,
            "own_caller must inline shrunk imported_contains (110 B <= 120 B) in the same pass"
        );
        assert!(stats.applied >= 2);
    }

    #[test]
    fn compact_single_loop_leaf_batches_into_recursive_speed_caller() {
        // Recursive caller (`5,259 B`, > `SPEED_RECURSIVE_CALLER_CAP = 4,096 B`) with 4 calls
        // (2 in loop, 2 outside loop) to a compact single-loop sole-caller leaf (`379 B`,
        // 4-site batch grows `5,259 -> 6,111 B`, `net = +473 > 0`, `<= 8,192 B`):
        // `try_inline_sole_caller_batch` accepts all 4 sites via `compact_loop_batch`!
        {
            let mut interns = test_interns();
            let verify = |f: Func, interns: &Interns| {
                f.into_verified::<PreAbi>(&interns.types)
                    .expect("valid test func")
            };
            let s_find = interns.intern_str("compact_loop_find");
            let s_self = interns.intern_str("rec_diff_elem");
            let n_find = JsName::new("compact_loop_find".to_owned());
            let n_caller = JsName::new("rec_diff_elem".to_owned());

            // Single-loop leaf callee (1 natural loop, 0 calls).
            let fn_find = {
                let sig = Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Hint,
                    },
                    arguments: vec![I32],
                    result: I32,
                };
                let mut b = FuncBuilder::new(item(510), sig);
                let p = b.param(I32, O);
                let hdr = b.block();
                let body = b.block();
                let exit = b.block();
                b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(hdr)));
                b.terminate(
                    hdr,
                    RTerm::Switch {
                        scrut: p,
                        scrut_ty: I32,
                        cases: vec![SwitchCase::bare(0, exit)],
                        default: BlockTarget::bare(body),
                    },
                );
                b.terminate(body, RTerm::Goto(BlockTarget::bare(hdr)));
                b.terminate(exit, RTerm::Return(Some(p)));
                b.finish()
            };

            // Self-recursive caller with 2 in-loop calls + 2 non-loop calls to `compact_loop_find`.
            let fn_caller = {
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
                let mut b = FuncBuilder::new(item(511), sig);
                let p = b.param(I32, O);
                let hdr = b.block();
                let body = b.block();
                let after_loop = b.block();
                b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(hdr)));
                b.terminate(
                    hdr,
                    RTerm::Switch {
                        scrut: p,
                        scrut_ty: I32,
                        cases: vec![SwitchCase::bare(0, after_loop)],
                        default: BlockTarget::bare(body),
                    },
                );
                let call_find = |b: &mut FuncBuilder, bb: RBlockId, arg: ValueId| {
                    b.op(
                        bb,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item(510),
                                link_name: s_find,
                            },
                            args: vec![arg],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        I32,
                        O,
                    )
                };
                let _c1 = call_find(&mut b, body, p);
                let _c2 = call_find(&mut b, body, p);
                b.terminate(body, RTerm::Goto(BlockTarget::bare(hdr)));
                let c3 = call_find(&mut b, after_loop, p);
                let c4 = call_find(&mut b, after_loop, c3);
                // Direct self-recursion marks `rec_diff_elem` as recursive.
                let rec = b.op(
                    after_loop,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(511),
                            link_name: s_self,
                        },
                        args: vec![c4],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    I32,
                    O,
                );
                b.terminate(after_loop, RTerm::Return(Some(rec)));
                b.finish()
            };

            let mut funcs = BTreeMap::from([
                (n_find.clone(), Ok(verify(fn_find, &interns))),
                (n_caller.clone(), Ok(verify(fn_caller, &interns))),
            ]);
            let sizes = BTreeMap::from([(n_find.clone(), 379), (n_caller.clone(), 5_259)]);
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
            let _stats = run_with_config(
                &mut funcs,
                &mut metadata,
                InlineConfig {
                    graph: &graph,
                    items: &ItemIndex::new(),
                    measure: &|name, func, _| {
                        if name != &n_caller {
                            return Some((sizes[name], BTreeSet::new()));
                        }
                        let mut rem_find = 0u64;
                        for op in func.blocks.iter().flat_map(|b| b.all_ops()) {
                            if let OpKind::Call {
                                callee: RCallee::Direct { link_name, .. },
                                ..
                            } = &op.kind
                            {
                                if *link_name == s_find {
                                    rem_find += 1;
                                }
                            }
                        }
                        let inlined = 4u64.saturating_sub(rem_find);
                        // Exact Wave 2A diff_element profile numbers:
                        // 0 inlined = 5,259 B; 2 inlined = 5,685 B; 4 inlined = 6,111 B.
                        let bytes = 5_259 + inlined * 213;
                        let mut refs = BTreeSet::from([n_caller.clone()]);
                        if rem_find > 0 {
                            refs.insert(n_find.clone());
                        }
                        Some((bytes, refs))
                    },
                    sole_referrer: &|callee, caller| callee == &n_find && caller == &n_caller,
                    zombie_free: &|_| true,
                    program_bytes: 100_000,
                    sizes: &sizes,
                    allow_std_post_repr: true,
                    profile: Some(crate::opts::Profile::ReleaseSpeed),
                    call_retargets: None,
                    fat_str: false,
                },
            );
            // Both hot loop calls MUST be inlined (leaving at most the 2 cold non-loop calls or 0
            // if batched together, never 4 uninlined calls).
            let mut rem_find = 0usize;
            for op in funcs[&n_caller]
                .as_ref()
                .unwrap()
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
            {
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } = &op.kind
                {
                    if *link_name == s_find {
                        rem_find += 1;
                    }
                }
            }
            assert!(
                rem_find <= 2,
                "both hot loop sites of compact_loop_find must inline into recursive caller (remaining={rem_find})"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end SSA fixtures exercising aggregate constructor, by-value iter try_fold, and entry-early-exit single-loop leaf inlining"
    )]
    fn loop_consumed_agg_ctor_by_value_try_fold_and_early_exit_leaf_inline_end_to_end() {
        use crate::jir::repr::Root;
        use crate::jir::types::{AdtKind, FieldDescriptor, FieldKey, NominalAbi, PinnedBoundary};

        const ITER_STRUCT: TypeId = TypeId(3);
        const CLOSURE_TY: TypeId = TypeId(4);
        const REF_MUT_ITER: TypeId = TypeId(5);

        let mut interns = test_interns();
        let f_a = interns.intern_str("iter");
        let f_b = interns.intern_str("front");
        let s_name = interns.intern_str("FlatMapLike");
        interns.intern_type(TypeDescriptor {
            id: ITER_STRUCT,
            name: Some(s_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 201,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_a),
                            ty: I32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_b),
                            ty: I32,
                            offset: 4,
                        },
                    ]),
                    meta: Default::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(ITER_STRUCT)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: CLOSURE_TY,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 202,
                },
                upvars: vec![I32],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(CLOSURE_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_MUT_ITER,
            name: None,
            kind: TypeKind::Reference {
                pointee: ITER_STRUCT,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(REF_MUT_ITER),
        });

        let verify = |f: Func, interns: &Interns| {
            f.into_verified::<PreAbi>(&interns.types)
                .expect("valid test func")
        };

        // --- Case 1: Loop-consumed aggregate constructor (`overlaps`, 437 B, 2 callers, no #[inline])
        //     inlines into `blocker_of` (5_200 B > SPEED_NON_LOOP_GROWTH_CAP) when result flows
        //     through a Cell into a loop, and fails closed in a non-looping 5_200 B caller.
        let s_overlaps = interns.intern_str("overlaps_ctor");
        let n_overlaps = JsName::new("overlaps_ctor".to_owned());
        let n_blocker = JsName::new("blocker_of".to_owned());
        let n_nonloop = JsName::new("nonloop_user".to_owned());

        let fn_overlaps = {
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![I32],
                result: ITER_STRUCT,
            };
            let mut b = FuncBuilder::new(item(701), sig);
            let p = b.param(I32, O);
            let c1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                I32,
                O,
            );
            let p1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p,
                    r: c1,
                    ty: I32,
                },
                I32,
                O,
            );
            let agg = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: ITER_STRUCT,
                    variant: 0,
                    active_field: None,
                    fields: vec![p, p1],
                },
                ITER_STRUCT,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(agg)));
            b.finish()
        };
        assert!(callee_returns_pea_aggregate(&fn_overlaps, &interns.types));

        let fn_blocker = {
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![I32, BOOL],
                result: I32,
            };
            let mut b = FuncBuilder::new(item(702), sig);
            let p_x = b.param(I32, O);
            let p_cond = b.param(BOOL, O);
            let cell = b.cell(ITER_STRUCT, false, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
            let iter_val = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(701),
                        link_name: s_overlaps,
                    },
                    args: vec![p_x],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                ITER_STRUCT,
                O,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell, v: iter_val },
                O,
            );
            let hdr = b.block();
            let exit = b.block();
            b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(hdr)));
            let loaded = b.op(hdr, OpKind::CellLoad(cell), ITER_STRUCT, O);
            let fld = b.op(
                hdr,
                OpKind::Field {
                    base: loaded,
                    variant: None,
                    field: 0,
                },
                I32,
                O,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: p_cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, hdr)],
                    default: BlockTarget::new(exit, vec![fld]),
                },
            );
            let exit_val = b.block_param(exit, I32, O);
            b.terminate(exit, RTerm::Return(Some(exit_val)));
            b.finish()
        };

        let fn_nonloop = {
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
            let mut b = FuncBuilder::new(item(703), sig);
            let p_x = b.param(I32, O);
            let iter_val = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(701),
                        link_name: s_overlaps,
                    },
                    args: vec![p_x],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                ITER_STRUCT,
                O,
            );
            let fld = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: iter_val,
                    variant: None,
                    field: 0,
                },
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(fld)));
            b.finish()
        };

        // --- Case 2: By-value indirect-struct + closure `iter_try_fold` (2 loops, 1_500 B,
        //     tiny-fanout 2 callers) qualifies under `callee_has_mut_struct_param` and inlines.
        let s_try_fold = interns.intern_str("iter_try_fold");
        let n_try_fold = JsName::new("iter_try_fold".to_owned());
        let n_from_iter = JsName::new("from_iter".to_owned());
        let fn_try_fold = {
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 3,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Hint,
                },
                arguments: vec![ITER_STRUCT, I32, CLOSURE_TY],
                result: I32,
            };
            let mut b = FuncBuilder::new(item(710), sig);
            let p_iter = b.param(ITER_STRUCT, O);
            let p_acc = b.param(I32, O);
            let _p_cl = b.param(CLOSURE_TY, O);
            let h1 = b.block();
            let b1 = b.block();
            let h2 = b.block();
            let b2 = b.block();
            let ret = b.block();
            let f0 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: p_iter,
                    variant: None,
                    field: 0,
                },
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(h1)));
            b.terminate(
                h1,
                RTerm::Switch {
                    scrut: f0,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, h2)],
                    default: BlockTarget::bare(b1),
                },
            );
            b.terminate(b1, RTerm::Goto(BlockTarget::bare(h1)));
            b.terminate(
                h2,
                RTerm::Switch {
                    scrut: p_acc,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, ret)],
                    default: BlockTarget::bare(b2),
                },
            );
            b.terminate(b2, RTerm::Goto(BlockTarget::bare(h2)));
            b.terminate(ret, RTerm::Return(Some(p_acc)));
            b.finish()
        };
        assert!(callee_has_mut_struct_param(&fn_try_fold, &interns.types));

        let fn_from_iter = {
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 3,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![ITER_STRUCT, I32, CLOSURE_TY],
                result: I32,
            };
            let mut b = FuncBuilder::new(item(711), sig);
            let p0 = b.param(ITER_STRUCT, O);
            let p1 = b.param(I32, O);
            let p2 = b.param(CLOSURE_TY, O);
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(710),
                        link_name: s_try_fold,
                    },
                    args: vec![p0, p1, p2],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };

        // --- Case 3: Compact entry-early-exit single-loop leaf (`utf16_offset`, 420 B,
        //     InlineHint::None, 3 callers) inlines twice into `digest_span` (300 B) and fails
        //     closed in oversized `big_span_user` (2_500 B > 2_048 B).
        let s_utf16 = interns.intern_str("utf16_offset");
        let n_utf16 = JsName::new("utf16_offset".to_owned());
        let n_digest = JsName::new("digest_span".to_owned());
        let n_big_span = JsName::new("big_span_user".to_owned());
        let fn_utf16 = {
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![I32, I32],
                result: I32,
            };
            let mut b = FuncBuilder::new(item(720), sig);
            let wide_len = b.param(I32, O);
            let byte_off = b.param(I32, O);
            let fast = b.block();
            let hdr = b.block();
            let body = b.block();
            let slow = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: wide_len,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, fast)],
                    default: BlockTarget::bare(hdr),
                },
            );
            b.terminate(fast, RTerm::Return(Some(byte_off)));
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: wide_len,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(1, slow)],
                    default: BlockTarget::bare(body),
                },
            );
            b.terminate(body, RTerm::Goto(BlockTarget::bare(hdr)));
            b.terminate(slow, RTerm::Return(Some(byte_off)));
            b.finish()
        };

        let mk_span_caller = |id: u64| {
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![I32, I32],
                result: I32,
            };
            let mut b = FuncBuilder::new(item(id), sig);
            let p0 = b.param(I32, O);
            let p1 = b.param(I32, O);
            let r1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(720),
                        link_name: s_utf16,
                    },
                    args: vec![p0, p1],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
            let r2 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(720),
                        link_name: s_utf16,
                    },
                    args: vec![p0, r1],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r2)));
            b.finish()
        };
        let fn_digest = mk_span_caller(721);
        let fn_big_span = mk_span_caller(722);

        // Ensure `Root::Cell` borrow-based loop consumption is also exercised.
        let _ = Root::Value(ValueId(0));

        let mut funcs = BTreeMap::from([
            (n_overlaps.clone(), Ok(verify(fn_overlaps, &interns))),
            (n_blocker.clone(), Ok(verify(fn_blocker, &interns))),
            (n_nonloop.clone(), Ok(verify(fn_nonloop, &interns))),
            (n_try_fold.clone(), Ok(verify(fn_try_fold, &interns))),
            (n_from_iter.clone(), Ok(verify(fn_from_iter, &interns))),
            (n_utf16.clone(), Ok(verify(fn_utf16, &interns))),
            (n_digest.clone(), Ok(verify(fn_digest, &interns))),
            (n_big_span.clone(), Ok(verify(fn_big_span, &interns))),
        ]);
        let sizes = BTreeMap::from([
            (n_overlaps, 437),
            (n_blocker.clone(), 5_200),
            (n_nonloop.clone(), 5_200),
            (n_try_fold.clone(), 1_500),
            (n_from_iter.clone(), 2_000),
            (n_utf16, 420),
            (n_digest.clone(), 300),
            (n_big_span.clone(), 2_500),
        ]);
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

        let _stats = run_with_config(
            &mut funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &ItemIndex::new(),
                measure: &|name, func, _| {
                    let calls = count_calls(func) as u64;
                    let base = sizes[name];
                    let bytes = if name == &n_blocker || name == &n_nonloop {
                        base + (1u64.saturating_sub(calls)) * 437
                    } else if name == &n_from_iter {
                        base + (1u64.saturating_sub(calls)) * 1_500
                    } else if name == &n_digest || name == &n_big_span {
                        base + (2u64.saturating_sub(calls)) * 420
                    } else {
                        base
                    };
                    Some((bytes, BTreeSet::new()))
                },
                sole_referrer: &|callee, caller| callee == &n_try_fold && caller == &n_from_iter,
                zombie_free: &|_| true,
                program_bytes: 100_000,
                sizes: &sizes,
                allow_std_post_repr: true,
                profile: Some(crate::opts::Profile::ReleaseSpeed),
                call_retargets: None,
                fat_str: false,
            },
        );

        assert_eq!(
            count_calls(funcs[&n_blocker].as_ref().unwrap()),
            0,
            "loop-consumed aggregate constructor `overlaps_ctor` must inline into `blocker_of` past SPEED_NON_LOOP_GROWTH_CAP"
        );
        assert_eq!(
            count_calls(funcs[&n_nonloop].as_ref().unwrap()),
            1,
            "non-looping caller above SPEED_NON_LOOP_GROWTH_CAP must NOT inline `overlaps_ctor`"
        );
        assert_eq!(
            count_calls(funcs[&n_from_iter].as_ref().unwrap()),
            0,
            "by-value indirect-struct + closure `iter_try_fold` must inline into `from_iter`"
        );
        assert_eq!(
            count_calls(funcs[&n_digest].as_ref().unwrap()),
            0,
            "compact entry-early-exit single-loop leaf `utf16_offset` must inline twice into `digest_span`"
        );
        assert_eq!(
            count_calls(funcs[&n_big_span].as_ref().unwrap()),
            2,
            "oversized caller (> 2_048 B) must fail closed on non-loop `utf16_offset`"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests HostIntrinsic::Try single-block extern closure inlining (IndexSet + Method) and fail-closed negatives"
    )]
    fn inlines_single_block_host_try_extern_closure_and_fails_closed() {
        use crate::descriptor::{
            BindingRoot, Descriptor, IndexedRoot, JsOp, MemberRoot, ModuleSpecifier, ReturnKind,
        };
        use crate::jir::repr::{Proj, Root};
        use crate::jir::semantic::HostPayload;
        use crate::lower::js::host::{ItemEntry, ItemIndex};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::types::{
            AdtKind, DropKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth,
            JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, StructMeta, TypeDescriptor,
            TypeKind, VariantDescriptor, VariantIdx, WireEnumRepr,
        };
        use std::num::NonZeroU64;

        let nz1 = NonZeroU64::new(1).unwrap();
        let nz4 = NonZeroU64::new(4).unwrap();
        let mut interns = Interns::new();
        let s_try = interns.intern_str("mires.host.try");
        let s_undef = interns.intern_str("mires.host.undefined");
        let s_try_link = interns.intern_str("mires$host_try");
        let s_undef_link = interns.intern_str("mires$host_undefined");
        let s_assign_link = interns.intern_str("assign_property");
        let s_method_link = interns.intern_str("call_foo");
        let s_mod_link = interns.intern_str("mod_foo");
        let s_jsval = interns.intern_str("JsValue");
        let s_res = interns.intern_str("Result");
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");

        let encode_body = |d: Descriptor| -> Vec<u8> {
            let s = d.encode();
            s.strip_prefix("mires.ext.")
                .unwrap_or(&s)
                .as_bytes()
                .to_vec()
        };
        let b_index_set = interns.intern_bytes(&encode_body(Descriptor {
            op: JsOp::IndexSet {
                root: IndexedRoot::Argument,
            },
            name: String::new(),
            slots: BTreeMap::new(),
        }));
        let b_method = interns.intern_bytes(&encode_body(Descriptor {
            op: JsOp::Method {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "foo".to_owned(),
            slots: BTreeMap::new(),
        }));
        let b_mod_call = interns.intern_bytes(&encode_body(Descriptor {
            op: JsOp::Call {
                root: BindingRoot::Module(ModuleSpecifier::new("ext").unwrap()),
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "bar".to_owned(),
            slots: BTreeMap::new(),
        }));

        let def_of = |h: u64| DefinitionId {
            crate_id: 9,
            local_hash: h,
        };
        let t_unit = TypeId(10);
        let t_u32 = TypeId(11);
        let t_jsval = TypeId(12);
        let t_ref_jsval = TypeId(13);
        let t_res = TypeId(14);
        let t_cl_set = TypeId(15);
        let t_cl_meth = TypeId(16);
        let t_cl_drop = TypeId(17);
        let t_cl_mod = TypeId(18);
        let t_cl_bin = TypeId(19);
        let t_cl_fn_ref = TypeId(20);
        let t_ref_cl_fn = TypeId(21);
        let t_ref_ref_jsval = TypeId(22);
        let t_cl_bad_unwind = TypeId(23);
        let t_ref_cl_bad_unwind = TypeId(24);

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, nz1),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_jsval,
            name: Some(s_jsval),
            kind: TypeKind::Adt {
                def: def_of(1),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_jsval,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_jsval),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_jsval,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_jsval,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_ref_jsval),
        });
        let mut js_res = JsFacts::plain(t_res);
        js_res.is_indirect = true;
        js_res.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(TypeDescriptor {
            id: t_res,
            name: Some(s_res),
            kind: TypeKind::Adt {
                def: def_of(2),
                args: vec![t_jsval, t_jsval],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_ok,
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: t_jsval,
                                offset: 0,
                            }]),
                        },
                        VariantDescriptor {
                            name: s_err,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: t_jsval,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: Some(VariantIdx(0)),
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: js_res,
        });
        for (tid, h, needs_drop) in [
            (t_cl_set, 10u64, false),
            (t_cl_meth, 11, false),
            (t_cl_drop, 12, true),
            (t_cl_mod, 13, false),
            (t_cl_bin, 14, false),
            (t_cl_fn_ref, 15, false),
            (t_cl_bad_unwind, 16, false),
        ] {
            let mut js = JsFacts::plain(tid);
            js.is_indirect = true;
            js.shape = JsShape::PositionalFields(IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: t_ref_jsval,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: t_jsval,
                    offset: 4,
                },
                FieldDescriptor {
                    key: FieldKey::Index(2),
                    ty: t_ref_jsval,
                    offset: 8,
                },
            ]));
            let layout = if needs_drop {
                LayoutFacts::sized(12, nz4).with_drop(DropKind::Structural)
            } else {
                LayoutFacts::sized(12, nz4)
            };
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Closure {
                    def: def_of(h),
                    upvars: vec![t_ref_jsval, t_jsval, t_ref_jsval],
                    fn_pointer_shim: None,
                },
                layout,
                js,
            });
        }
        for (tid, pt) in [
            (t_ref_cl_fn, t_cl_fn_ref),
            (t_ref_cl_bad_unwind, t_cl_bad_unwind),
            (t_ref_ref_jsval, t_ref_jsval),
        ] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Reference {
                    pointee: pt,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts::plain(tid),
            });
        }

        let cl_specs = [
            (
                "cl_set",
                t_cl_set,
                10u64,
                0u8,
                "caller_set",
                200u64,
                "wrap_set",
                300u64,
            ),
            (
                "cl_meth",
                t_cl_meth,
                11,
                1,
                "caller_meth",
                201,
                "wrap_meth",
                301,
            ),
            (
                "cl_drop",
                t_cl_drop,
                12,
                2,
                "caller_drop",
                202,
                "wrap_drop",
                302,
            ),
            (
                "cl_mod",
                t_cl_mod,
                13,
                3,
                "caller_mod",
                203,
                "wrap_mod",
                303,
            ),
            (
                "cl_bin",
                t_cl_bin,
                14,
                4,
                "caller_bin",
                204,
                "wrap_bin",
                304,
            ),
        ];
        let wrap_links: Vec<_> = cl_specs
            .iter()
            .map(|spec| interns.intern_str(spec.6))
            .collect();
        let s_wrap_fn = interns.intern_str("wrap_fn_ref");
        let s_wrap_bad_uw = interns.intern_str("wrap_bad_uw");
        let s_real_drop = interns.intern_str("real_drop_glue");

        let verify = |f: Func, interns: &Interns| {
            f.into_verified::<PreAbi>(&interns.types)
                .expect("valid test func")
        };
        let mk_closure = |cl_ty: TypeId, def_h: u64, mode: u8| -> VerifiedFunc<PreAbi> {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_of(def_h),
                    instantiation: cl_ty.0,
                },
                Signature {
                    arguments: vec![cl_ty],
                    result: t_jsval,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let env = b.param(cl_ty, OriginId(0));
            let f0 = b.op(
                e,
                OpKind::Field {
                    base: env,
                    variant: None,
                    field: 0,
                },
                t_ref_jsval,
                OriginId(0),
            );
            let n0 = b.op(e, OpKind::Deref(f0), t_jsval, OriginId(0));
            let f1 = b.op(
                e,
                OpKind::Field {
                    base: env,
                    variant: None,
                    field: 1,
                },
                t_jsval,
                OriginId(0),
            );
            let f2 = b.op(
                e,
                OpKind::Field {
                    base: env,
                    variant: None,
                    field: 2,
                },
                t_ref_jsval,
                OriginId(0),
            );
            let v2 = b.op(e, OpKind::Deref(f2), t_jsval, OriginId(0));
            if mode == 4 {
                // Non-pure binary pre-op: must fail closed.
                let c1 = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    t_u32,
                    OriginId(0),
                );
                let _sum = b.op(
                    e,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: c1,
                        r: c1,
                        ty: t_u32,
                    },
                    t_u32,
                    OriginId(0),
                );
            }
            let ret = match mode {
                0 | 2 | 4 => {
                    let _u = b.op(
                        e,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: def_of(90),
                                    instantiation: 0,
                                },
                                link_name: s_assign_link,
                            },
                            args: vec![n0, f1, v2],
                            track_caller: CallerLocation::NotTracked,
                            semantic: CallSemantic::Host(HostPayload::Extern(b_index_set)),
                        },
                        t_unit,
                        OriginId(0),
                    );
                    b.op(
                        e,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: def_of(91),
                                    instantiation: 0,
                                },
                                link_name: s_undef_link,
                            },
                            args: Vec::new(),
                            track_caller: CallerLocation::NotTracked,
                            semantic: CallSemantic::Host(HostPayload::Marker {
                                section: s_undef,
                                def: def_of(91),
                                helpers: Vec::new(),
                            }),
                        },
                        t_jsval,
                        OriginId(0),
                    )
                }
                1 => b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: def_of(92),
                                instantiation: 0,
                            },
                            link_name: s_method_link,
                        },
                        args: vec![n0, f1],
                        track_caller: CallerLocation::NotTracked,
                        semantic: CallSemantic::Host(HostPayload::Extern(b_method)),
                    },
                    t_jsval,
                    OriginId(0),
                ),
                _ => b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: def_of(93),
                                instantiation: 0,
                            },
                            link_name: s_mod_link,
                        },
                        args: vec![n0],
                        track_caller: CallerLocation::NotTracked,
                        semantic: CallSemantic::Host(HostPayload::Extern(b_mod_call)),
                    },
                    t_jsval,
                    OriginId(0),
                ),
            };
            b.terminate(e, RTerm::Return(Some(ret)));
            verify(b.finish(), &interns)
        };

        let mk_try_host_wrapper = |wrap_h: u64, cl_ty: TypeId| -> VerifiedFunc<PreAbi> {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_of(wrap_h),
                    instantiation: cl_ty.0,
                },
                Signature {
                    arguments: vec![cl_ty],
                    result: t_res,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Always,
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let env = b.param(cl_ty, OriginId(0));
            let try_res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_of(99),
                            instantiation: 0,
                        },
                        link_name: s_try_link,
                    },
                    args: vec![env],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_try,
                        def: def_of(99),
                        helpers: Vec::new(),
                    }),
                },
                t_res,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(try_res)));
            verify(b.finish(), &interns)
        };

        let mk_caller = |caller_h: u64,
                         cl_ty: TypeId,
                         wrap_h: u64,
                         wrap_link: mires_object::jir::interns::StrId|
         -> VerifiedFunc<PreAbi> {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def_of(caller_h),
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_jsval, t_jsval, t_jsval],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 3,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let a = b.param(t_jsval, OriginId(0));
            let k = b.param(t_jsval, OriginId(0));
            let v = b.param(t_jsval, OriginId(0));
            let c_a = b.cell(t_jsval, true, OriginId(0));
            let c_v = b.cell(t_jsval, true, OriginId(0));
            b.effect(e, OpKind::CellAlloc(c_a), OriginId(0));
            b.effect(e, OpKind::CellStore { cell: c_a, v: a }, OriginId(0));
            b.effect(e, OpKind::CellAlloc(c_v), OriginId(0));
            b.effect(e, OpKind::CellStore { cell: c_v, v }, OriginId(0));
            let r_a = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c_a),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_jsval,
                OriginId(0),
            );
            let r_v = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c_v),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_jsval,
                OriginId(0),
            );
            let env = b.op(
                e,
                OpKind::Aggregate {
                    ty: cl_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![r_a, k, r_v],
                },
                cl_ty,
                OriginId(0),
            );
            let try_res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def_of(wrap_h),
                            instantiation: cl_ty.0,
                        },
                        link_name: wrap_link,
                    },
                    args: vec![env],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                t_res,
                OriginId(0),
            );
            let disc = b.op(e, OpKind::Discriminant(try_res), t_u32, OriginId(0));
            b.terminate(e, RTerm::Return(Some(disc)));
            verify(b.finish(), &interns)
        };

        let mut items = ItemIndex::new();
        let mut funcs: BTreeMap<
            JsName,
            Result<VerifiedFunc<PreAbi>, crate::jir::decline::Decline>,
        > = BTreeMap::new();
        let mut sizes: BTreeMap<JsName, u64> = BTreeMap::new();

        for (&(cl_name_s, cl_ty, def_h, mode, caller_s, caller_h, wrap_s, wrap_h), &wrap_link) in
            cl_specs.iter().zip(&wrap_links)
        {
            let cl_name = JsName::new(cl_name_s.to_owned());
            let caller_name = JsName::new(caller_s.to_owned());
            let wrap_name = JsName::new(wrap_s.to_owned());
            items.insert(
                ItemId {
                    definition: def_of(def_h),
                    instantiation: cl_ty.0,
                },
                ItemEntry {
                    name: cl_name_s.to_owned(),
                    params: Some(1),
                    result: Some(t_jsval),
                    arguments: vec![cl_ty],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            funcs.insert(cl_name.clone(), Ok(mk_closure(cl_ty, def_h, mode)));
            funcs.insert(wrap_name.clone(), Ok(mk_try_host_wrapper(wrap_h, cl_ty)));
            funcs.insert(
                caller_name.clone(),
                Ok(mk_caller(caller_h, cl_ty, wrap_h, wrap_link)),
            );
            sizes.insert(cl_name, 120);
            sizes.insert(wrap_name, 40);
            sizes.insert(caller_name, 200);
        }

        // Positive 3: Realistic `mires::try_host` `&Closure` (`Fn`) closure with dead cells
        // (`!cl_func.cells.is_empty()`), `BorrowView(Value(env_ref), [Deref, Field(i)])`, and
        // `RTerm::Invoke` extern call + drop-free unwind landing pad inlines & eliminates all
        // closure env / cell allocations; whereas an unwind pad with a real drop fails closed.
        for (
            cl_s,
            cl_ty,
            ref_cl_ty,
            def_h,
            caller_s,
            caller_h,
            wrap_s,
            wrap_h,
            wrap_link,
            real_uw_drop,
        ) in [
            (
                "cl_fn_ref",
                t_cl_fn_ref,
                t_ref_cl_fn,
                15u64,
                "caller_fn_ref",
                205u64,
                "wrap_fn_ref",
                305u64,
                s_wrap_fn,
                false,
            ),
            (
                "cl_bad_uw",
                t_cl_bad_unwind,
                t_ref_cl_bad_unwind,
                16u64,
                "caller_bad_uw",
                206u64,
                "wrap_bad_uw",
                306u64,
                s_wrap_bad_uw,
                true,
            ),
        ] {
            let cl_fn = {
                let mut b = FuncBuilder::new(
                    ItemId {
                        definition: def_of(def_h),
                        instantiation: cl_ty.0,
                    },
                    Signature {
                        arguments: vec![ref_cl_ty, t_unit],
                        result: t_jsval,
                        abi: AbiSignature {
                            parameters: 2,
                            spread: None,
                            caller_location: false,
                            inline: InlineHint::None,
                        },
                    },
                );
                let e = FuncBuilder::ENTRY;
                let bb_ok = b.block();
                let bb_uw = b.block();
                // Add an unused dead cell (`!cl_func.cells.is_empty()`) like post-`unbox_cells` MIR.
                let _dead_cell = b.cell(t_jsval, false, OriginId(0));
                let env_ref = b.param(ref_cl_ty, OriginId(0));
                let _unused_unit = b.param(t_unit, OriginId(0));
                let b0 = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(env_ref),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: t_ref_jsval,
                            },
                        ],
                        mutable: false,
                    },
                    t_ref_ref_jsval,
                    OriginId(0),
                );
                let r0 = b.op(e, OpKind::Deref(b0), t_ref_jsval, OriginId(0));
                let n0 = b.op(e, OpKind::Deref(r0), t_jsval, OriginId(0));
                let b1 = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(env_ref),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: t_jsval,
                            },
                        ],
                        mutable: false,
                    },
                    t_ref_jsval,
                    OriginId(0),
                );
                let f1 = b.op(e, OpKind::Deref(b1), t_jsval, OriginId(0));
                let b2 = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(env_ref),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 2,
                                ty: t_ref_jsval,
                            },
                        ],
                        mutable: false,
                    },
                    t_ref_ref_jsval,
                    OriginId(0),
                );
                let r2 = b.op(e, OpKind::Deref(b2), t_ref_jsval, OriginId(0));
                let v2 = b.op(e, OpKind::Deref(r2), t_jsval, OriginId(0));
                let inv_res = b.value(t_unit, OriginId(0));
                b.terminate(
                    e,
                    RTerm::Invoke {
                        op: Box::new(mires_jir_ssa::repr::InvokeOp::call_like(
                            Some(inv_res),
                            OriginId(0),
                            mires_jir_ssa::repr::CallLikeThrowingOpKind::Call {
                                callee: RCallee::Direct {
                                    item: ItemId {
                                        definition: def_of(90),
                                        instantiation: 0,
                                    },
                                    link_name: s_assign_link,
                                },
                                args: vec![n0, f1, v2],
                                track_caller: CallerLocation::NotTracked,
                                semantic: CallSemantic::Host(HostPayload::Extern(b_index_set)),
                            },
                        )),
                        normal: BlockTarget::new(bb_ok, Vec::new()),
                        unwind: BlockTarget::new(bb_uw, Vec::new()),
                    },
                );
                let undef = b.op(
                    bb_ok,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: def_of(91),
                                instantiation: 0,
                            },
                            link_name: s_undef_link,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::NotTracked,
                        semantic: CallSemantic::Host(HostPayload::Marker {
                            section: s_undef,
                            def: def_of(91),
                            helpers: Vec::new(),
                        }),
                    },
                    t_jsval,
                    OriginId(0),
                );
                b.terminate(bb_ok, RTerm::Return(Some(undef)));
                if real_uw_drop {
                    b.effect(
                        bb_uw,
                        OpKind::Drop {
                            root: Root::Value(env_ref),
                            path: vec![Proj::Deref],
                            glue: mires_object::jir::semantic::DropGlue::Direct(
                                mires_object::jir::semantic::DirectItemRef {
                                    item: ItemId {
                                        definition: def_of(98),
                                        instantiation: 0,
                                    },
                                    link_name: s_real_drop,
                                },
                            ),
                        },
                        OriginId(0),
                    );
                }
                b.terminate(bb_uw, RTerm::Throw(None));
                verify(b.finish(), &interns)
            };
            let cl_name = JsName::new(cl_s.to_owned());
            let caller_name = JsName::new(caller_s.to_owned());
            let wrap_name = JsName::new(wrap_s.to_owned());
            items.insert(
                ItemId {
                    definition: def_of(def_h),
                    instantiation: cl_ty.0,
                },
                ItemEntry {
                    name: cl_s.to_owned(),
                    params: Some(2),
                    result: Some(t_jsval),
                    arguments: vec![ref_cl_ty, t_unit],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            funcs.insert(cl_name.clone(), Ok(cl_fn));
            funcs.insert(wrap_name.clone(), Ok(mk_try_host_wrapper(wrap_h, cl_ty)));
            funcs.insert(
                caller_name.clone(),
                Ok(mk_caller(caller_h, cl_ty, wrap_h, wrap_link)),
            );
            sizes.insert(cl_name, 140);
            sizes.insert(wrap_name, 40);
            sizes.insert(caller_name, 200);
        }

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
        let _ = run_with_config(
            &mut funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &items,
                measure: &|_, func, _| {
                    let ops: u64 = func.blocks.iter().map(|b| b.plain_ops.len() as u64).sum();
                    Some((ops * 20, BTreeSet::new()))
                },
                sole_referrer: &|_, _| true,
                zombie_free: &|_| true,
                program_bytes: 100_000,
                sizes: &sizes,
                allow_std_post_repr: true,
                profile: Some(crate::opts::Profile::ReleaseSpeed),
                call_retargets: None,
                fat_str: false,
            },
        );

        let has_extern_res = |name: &str| {
            let f = funcs[&JsName::new(name.to_owned())].as_ref().unwrap();
            f.blocks.iter().any(|b| {
                b.plain_ops.iter().any(|op| {
                    matches!(
                        op.kind,
                        OpKind::Call {
                            semantic: CallSemantic::Host(HostPayload::Extern(_)),
                            ..
                        }
                    ) && op.result.and_then(|r| f.ty(r)) == Some(t_res)
                })
            })
        };
        let has_agg_or_cell = |name: &str| {
            let f = funcs[&JsName::new(name.to_owned())].as_ref().unwrap();
            f.blocks.iter().any(|b| {
                b.plain_ops.iter().any(|op| {
                    matches!(
                        op.kind,
                        OpKind::Aggregate { .. }
                            | OpKind::CellAlloc(_)
                            | OpKind::CellStore { .. }
                            | OpKind::CellLoad(_)
                            | OpKind::BorrowView { .. }
                    )
                })
            })
        };

        // Positive 1 & 2: IndexSet + Method closures inline directly into callers and eliminate
        // the closure Aggregate and ref cells!
        assert!(
            has_extern_res("caller_set"),
            "IndexSet try_host closure must inline into caller_set: {:?}",
            funcs[&JsName::new("caller_set".to_owned())]
        );
        assert!(
            !has_agg_or_cell("caller_set"),
            "IndexSet try_host inline must eliminate closure env & cells: {:?}",
            funcs[&JsName::new("caller_set".to_owned())]
        );
        assert!(
            has_extern_res("caller_meth") && !has_agg_or_cell("caller_meth"),
            "Method try_host closure must inline into caller_meth and eliminate closure env & cells: {:?}",
            funcs[&JsName::new("caller_meth".to_owned())]
        );

        // Negatives (fail-closed): drop-bearing closure, Root::Module extern, non-pure Binary pre-op.
        assert!(
            !has_extern_res("caller_drop"),
            "drop-bearing try_host closure must fail closed"
        );
        assert!(
            !has_extern_res("caller_mod"),
            "Root::Module extern inside try_host closure must fail closed"
        );
        assert!(
            !has_extern_res("caller_bin"),
            "non-pure Binary pre-op inside try_host closure must fail closed"
        );
        assert!(
            has_extern_res("caller_fn_ref") && !has_agg_or_cell("caller_fn_ref"),
            "&Closure Fn try_host closure with dead cells + Invoke + drop-free unwind must inline and eliminate all cells/env: {:?}",
            funcs[&JsName::new("caller_fn_ref".to_owned())]
        );
        assert!(
            !has_extern_res("caller_bad_uw"),
            "Invoke try_host closure with real drop in unwind landing pad must fail closed"
        );
        let _ = Proj::Deref;
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end ReleaseSize fixture covers const-arg fast-path, no-op invoke, independent host wrappers, and pre-repr fail-closed checks"
    )]
    fn release_size_const_arg_fast_path_noop_invoke_and_host_wrapper_rules() {
        use crate::decline::Decline;
        use crate::jir::interns::StrId;
        use crate::jir::semantic::{DropGlue, HostPayload};
        use crate::opt::inline::InlineConfig;

        let mut interns = test_interns();
        let t_u32 = I32;
        let t_unit = TypeId(3);
        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_unit),
        });

        let def_of = |h: u64| DefinitionId {
            crate_id: 9,
            local_hash: h,
        };
        let item_of = |h: u64| ItemId {
            definition: def_of(h),
            instantiation: 0,
        };
        let sig_of = |args: Vec<TypeId>, result: TypeId, inline: InlineHint| Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                spread: None,
                caller_location: false,
                inline,
            },
            arguments: args,
            result,
        };

        let s_atomic_load = interns.intern_str("atomic_load_like");
        let s_grow_fast = interns.intern_str("growing_fast_path");
        let s_panic = interns.intern_str("panic_cold");
        let s_noop_inv = interns.intern_str("noop_invoke_helper");
        let s_real_inv = interns.intern_str("real_cleanup_invoke_helper");
        let s_inner = interns.intern_str("inner_may_panic");
        let s_drop_real = interns.intern_str("real_drop_glue");
        let s_host_ext = interns.intern_str("host_extern_wrap");
        let s_host_mod = interns.intern_str("host_module_wrap");
        let s_host_boxref = interns.intern_str("host_boxref_wrap");
        let s_boxref_sec = interns.intern_str("mires.host.boxref");
        let b_ext_global = interns.intern_bytes(b"3.c-.-.0,13.Object.assign");
        let b_ext_module = interns.intern_bytes(b"3.cv.-.5,13.reactcreateElement");

        // 1. `atomic_load_like(x, order)`: switch(order) { 1 => panic, 3 => panic, _ => return x }
        //    Unfolded size = 646 B (> 96 B SHARED_CALLEE_FOOTPRINT, <= 768 B); folds to 1 op when
        //    `order` is a constant (`0` / `2`), shrinking the caller (`net < 0`).
        let mk_switch_fast = |h: u64, extra_fast_ops: usize| {
            let mut b = FuncBuilder::new(
                item_of(h),
                sig_of(vec![t_u32, t_u32], t_u32, InlineHint::Hint),
            );
            let e = FuncBuilder::ENTRY;
            let bb_p1 = b.block();
            let bb_p3 = b.block();
            let bb_fast = b.block();
            let x = b.param(t_u32, OriginId(0));
            let order = b.param(t_u32, OriginId(0));
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: order,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::bare(1, bb_p1), SwitchCase::bare(3, bb_p3)],
                    default: BlockTarget::bare(bb_fast),
                },
            );
            for bb_p in [bb_p1, bb_p3] {
                let _ = b.op(
                    bb_p,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item_of(900),
                            link_name: s_panic,
                        },
                        args: vec![],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::NotTracked,
                    },
                    t_unit,
                    OriginId(0),
                );
                b.terminate(bb_p, RTerm::Unreachable);
            }
            let mut acc = x;
            for i in 0..extra_fast_ops {
                let c = b.op(
                    bb_fast,
                    OpKind::Const(ConstTree::Scalar {
                        bits: (i + 1) as u128,
                        width: IntWidth::W32,
                    }),
                    t_u32,
                    OriginId(0),
                );
                acc = b.op(
                    bb_fast,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: acc,
                        r: c,
                        ty: t_u32,
                    },
                    t_u32,
                    OriginId(0),
                );
            }
            b.terminate(bb_fast, RTerm::Return(Some(acc)));
            b.finish()
        };

        let atomic_load_fn = mk_switch_fast(10, 0);
        let growing_fast_fn = mk_switch_fast(11, 8);

        // 2. No-op Invoke callee (`DropGlue::None` + `Throw(None)`) vs real-drop Invoke callee.
        let mk_invoke_callee = |h: u64, real_drop: bool| {
            let mut b = FuncBuilder::new(item_of(h), sig_of(vec![t_u32], t_u32, InlineHint::None));
            let e = FuncBuilder::ENTRY;
            let bb_ok = b.block();
            let bb_uw = b.block();
            let x = b.param(t_u32, OriginId(0));
            let cell = b.cell(t_u32, false, OriginId(0));
            b.effect(e, OpKind::CellAlloc(cell), OriginId(0));
            let r = b.invoke_op(
                e,
                mires_jir_ssa::repr::CallLikeThrowingOpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(901),
                        link_name: s_inner,
                    },
                    args: vec![x],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::NotTracked,
                },
                t_u32,
                OriginId(0),
                BlockTarget::bare(bb_ok),
                BlockTarget::bare(bb_uw),
            );
            b.terminate(bb_ok, RTerm::Return(Some(r)));
            let glue = if real_drop {
                DropGlue::Direct(mires_object::jir::semantic::DirectItemRef {
                    item: item_of(902),
                    link_name: s_drop_real,
                })
            } else {
                DropGlue::None
            };
            b.effect(
                bb_uw,
                OpKind::Drop {
                    root: mires_jir_ssa::repr::Root::Cell(cell),
                    path: Vec::new(),
                    glue,
                },
                OriginId(0),
            );
            b.terminate(bb_uw, RTerm::Throw(None));
            b.finish()
        };
        let noop_inv_fn = mk_invoke_callee(12, false);
        let real_inv_fn = mk_invoke_callee(13, true);

        // 3. Independent host wrappers: non-module Extern, module Extern, and `mires.host.boxref`.
        let mk_host_fn = |h: u64, payload: HostPayload| {
            let mut b = FuncBuilder::new(item_of(h), sig_of(vec![t_u32], t_u32, InlineHint::None));
            let x = b.param(t_u32, OriginId(0));
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Runtime {
                        member: s_host_ext,
                        sysroot: true,
                    },
                    args: vec![x],
                    semantic: CallSemantic::Host(payload),
                    track_caller: CallerLocation::NotTracked,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };
        let host_ext_fn = mk_host_fn(14, HostPayload::Extern(b_ext_global));
        let host_mod_fn = mk_host_fn(15, HostPayload::Extern(b_ext_module));
        let host_boxref_fn = mk_host_fn(
            16,
            HostPayload::Marker {
                section: s_boxref_sec,
                def: def_of(16),
                helpers: Vec::new(),
            },
        );

        let mk_const_caller =
            |h: u64, callee_h: u64, callee_s: StrId, const_order: Option<u128>| {
                let mut b = FuncBuilder::new(
                    item_of(h),
                    sig_of(vec![t_u32, t_u32], t_u32, InlineHint::None),
                );
                let e = FuncBuilder::ENTRY;
                let x = b.param(t_u32, OriginId(0));
                let dyn_ord = b.param(t_u32, OriginId(0));
                let ord = if let Some(bits) = const_order {
                    b.op(
                        e,
                        OpKind::Const(ConstTree::Scalar {
                            bits,
                            width: IntWidth::W32,
                        }),
                        t_u32,
                        OriginId(0),
                    )
                } else {
                    dyn_ord
                };
                let r = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item_of(callee_h),
                            link_name: callee_s,
                        },
                        args: vec![x, ord],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::NotTracked,
                    },
                    t_u32,
                    OriginId(0),
                );
                b.terminate(e, RTerm::Return(Some(r)));
                b.finish()
            };
        let mk_unary_caller = |h: u64, callee_h: u64, callee_s: StrId| {
            let mut b = FuncBuilder::new(item_of(h), sig_of(vec![t_u32], t_u32, InlineHint::None));
            let e = FuncBuilder::ENTRY;
            let x = b.param(t_u32, OriginId(0));
            let r = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(callee_h),
                        link_name: callee_s,
                    },
                    args: vec![x],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::NotTracked,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(r)));
            b.finish()
        };

        let run_case = |allow_std_post_repr: bool| {
            let raw_funcs: Vec<(&str, Func)> = vec![
                ("atomic_load_like", atomic_load_fn.clone()),
                ("growing_fast_path", growing_fast_fn.clone()),
                ("noop_invoke_helper", noop_inv_fn.clone()),
                ("real_cleanup_invoke_helper", real_inv_fn.clone()),
                ("host_extern_wrap", host_ext_fn.clone()),
                ("host_module_wrap", host_mod_fn.clone()),
                ("host_boxref_wrap", host_boxref_fn.clone()),
                // Callers (shared: `sole_referrer` returns false for all callees).
                (
                    "caller_atomic_const",
                    mk_const_caller(100, 10, s_atomic_load, Some(2)),
                ),
                (
                    "caller_atomic_dyn",
                    mk_const_caller(101, 10, s_atomic_load, None),
                ),
                (
                    "caller_growing_const",
                    mk_const_caller(102, 11, s_grow_fast, Some(2)),
                ),
                ("caller_noop_inv", mk_unary_caller(103, 12, s_noop_inv)),
                ("caller_real_inv", mk_unary_caller(104, 13, s_real_inv)),
                ("caller_host_ext", mk_unary_caller(105, 14, s_host_ext)),
                ("caller_host_mod", mk_unary_caller(106, 15, s_host_mod)),
                (
                    "caller_host_boxref",
                    mk_unary_caller(107, 16, s_host_boxref),
                ),
            ];
            let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = raw_funcs
                .into_iter()
                .map(|(n, f)| {
                    (
                        JsName::new(n.to_owned()),
                        Ok(f.into_verified::<PreAbi>(&interns.types)
                            .expect("valid test func")),
                    )
                })
                .collect();
            let interns_map: BTreeMap<JsName, &Interns> =
                funcs.keys().map(|k| (k.clone(), &interns)).collect();
            let graph = callgraph::build(&funcs, &interns_map);
            let sizes: BTreeMap<JsName, u64> = BTreeMap::from([
                (JsName::new("atomic_load_like".to_owned()), 646),
                (JsName::new("growing_fast_path".to_owned()), 646),
                (JsName::new("noop_invoke_helper".to_owned()), 64),
                (JsName::new("real_cleanup_invoke_helper".to_owned()), 64),
                (JsName::new("host_extern_wrap".to_owned()), 64),
                (JsName::new("host_module_wrap".to_owned()), 64),
                (JsName::new("host_boxref_wrap".to_owned()), 64),
                (JsName::new("caller_atomic_const".to_owned()), 200),
                (JsName::new("caller_atomic_dyn".to_owned()), 200),
                (JsName::new("caller_growing_const".to_owned()), 200),
                (JsName::new("caller_noop_inv".to_owned()), 200),
                (JsName::new("caller_real_inv".to_owned()), 200),
                (JsName::new("caller_host_ext".to_owned()), 200),
                (JsName::new("caller_host_mod".to_owned()), 200),
                (JsName::new("caller_host_boxref".to_owned()), 200),
            ]);
            let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
                .keys()
                .map(|k| {
                    (
                        k.clone(),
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
            let items = ItemIndex::new();
            let _ = run_with_config(
                &mut funcs,
                &mut metadata,
                InlineConfig {
                    graph: &graph,
                    items: &items,
                    measure: &|_, func, _| {
                        // Charge 120 B per Direct call and 20 B per other plain/invoke op so
                        // folding a 1-op fast path shrinks (`net < 0`), while folding an 8-op
                        // fast path grows (`net > 0`).
                        let mut bytes = 40u64;
                        for blk in &func.blocks {
                            for op in blk.all_ops() {
                                bytes += match &op.kind {
                                    OpKind::Call {
                                        callee: RCallee::Direct { .. },
                                        ..
                                    } => 120,
                                    _ => 20,
                                };
                            }
                        }
                        Some((bytes, BTreeSet::new()))
                    },
                    sole_referrer: &|_, _| false,
                    zombie_free: &|_| true,
                    program_bytes: 100_000,
                    sizes: &sizes,
                    allow_std_post_repr,
                    profile: Some(crate::opts::Profile::ReleaseSize),
                    call_retargets: None,
                    fat_str: false,
                },
            );
            funcs
        };

        let calls_target = |funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
                            caller: &str,
                            target: StrId| {
            let f = funcs[&JsName::new(caller.to_owned())].as_ref().unwrap();
            f.blocks.iter().any(|b| {
                b.all_ops().any(|op| {
                    matches!(
                        op.kind,
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            ..
                        } if link_name == target
                    )
                })
            })
        };

        // Post-repr ReleaseSize (`SizeFirst`, `allow_std_post_repr = true`):
        let post = run_case(true);
        // 1. Positive: `atomic_load_like(x, 2)` folds switch & shrinks -> inlines in ReleaseSize!
        assert!(
            !calls_target(&post, "caller_atomic_const", s_atomic_load),
            "const-arg fast-path switch callee that shrinks must inline in post-repr ReleaseSize"
        );
        // 2. Fail-closed negative: dynamic-arg call to 646 B callee does not qualify in SizeFirst.
        assert!(
            calls_target(&post, "caller_atomic_dyn", s_atomic_load),
            "dynamic-arg 646 B fast-path callee must not inline in ReleaseSize"
        );
        // 3. Fail-closed negative: growing (`net > 0`) const-arg fast-path callee stays rejected!
        assert!(
            calls_target(&post, "caller_growing_const", s_grow_fast),
            "growing (net > 0) const-arg fast-path callee must still be rejected in ReleaseSize"
        );
        // 4. Positive + negative for no-op Invoke vs real-drop Invoke:
        assert!(
            !calls_target(&post, "caller_noop_inv", s_noop_inv),
            "no-op Invoke callee must inline in post-repr ReleaseSize"
        );
        assert!(
            calls_target(&post, "caller_real_inv", s_real_inv),
            "real-drop Invoke callee must fail closed in ReleaseSize"
        );
        // 5. Positive + negative for independent host wrappers in post-repr ReleaseSize:
        assert!(
            !calls_target(&post, "caller_host_ext", s_host_ext),
            "non-module HostPayload::Extern wrapper must inline in post-repr ReleaseSize"
        );
        assert!(
            !calls_target(&post, "caller_host_boxref", s_host_boxref),
            "empty-helper mires.host.boxref wrapper must inline in post-repr ReleaseSize"
        );
        assert!(
            calls_target(&post, "caller_host_mod", s_host_mod),
            "Root::Module HostPayload::Extern wrapper must fail closed in ReleaseSize"
        );

        // Pre-repr (`allow_std_post_repr = false`): pure const-arg fast-path switches (e.g.
        // `atomic_load(ptr, 0/2)`) inline in `ReleaseSize` before `react_memo` splits entry
        // blocks, while dynamic/growing fast paths, no-op invokes, and host wrappers stay intact
        // so `HostBox`/`rc_cell` see raw boundaries before planning!
        let pre = run_case(false);
        assert!(
            !calls_target(&pre, "caller_atomic_const", s_atomic_load),
            "pre-repr ReleaseSize must fold shrinking const-arg fast-path switches before react_memo"
        );
        assert!(
            calls_target(&pre, "caller_atomic_dyn", s_atomic_load),
            "pre-repr ReleaseSize must reject dynamic-arg 646 B fast-path callees"
        );
        assert!(
            calls_target(&pre, "caller_growing_const", s_grow_fast),
            "pre-repr ReleaseSize must reject growing (net > 0) const-arg fast-path callees"
        );
        assert!(
            calls_target(&pre, "caller_noop_inv", s_noop_inv),
            "pre-repr Phase O must keep no-op Invoke handling unchanged"
        );
        assert!(
            calls_target(&pre, "caller_host_ext", s_host_ext),
            "pre-repr Phase O must keep HostPayload::Extern wrapper intact"
        );
        assert!(
            calls_target(&pre, "caller_host_boxref", s_host_boxref),
            "pre-repr Phase O must keep mires.host.boxref intact for HostBox planning"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end ReleaseSize fixture verifies unhinted const-arg fast-path, strict net <= 0, and mega-caller growth guards"
    )]
    fn release_size_guards_unhinted_const_fast_path_and_mega_caller_growth() {
        use crate::decline::Decline;
        use crate::jir::interns::StrId;
        use crate::opt::inline::InlineConfig;

        let mut interns = test_interns();
        let t_u32 = I32;
        let t_unit = TypeId(3);
        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_unit),
        });

        let item_of = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 10,
                local_hash: h,
            },
            instantiation: 0,
        };
        let sig_of = |args: Vec<TypeId>, result: TypeId, inline: InlineHint| Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                spread: None,
                caller_location: false,
                inline,
            },
            arguments: args,
            result,
        };

        let s_panic = interns.intern_str("panic_cold_g");
        let s_unhinted = interns.intern_str("unhinted_const_fast");
        let s_slight_grow = interns.intern_str("slight_grow_const_fast");
        let s_mega_grow = interns.intern_str("sole_mega_grow");
        let s_mega_shrink = interns.intern_str("sole_mega_shrink");

        let mk_switch = |h: u64, hint: InlineHint, fast_ops: usize| {
            let mut b = FuncBuilder::new(item_of(h), sig_of(vec![t_u32, t_u32], t_u32, hint));
            let e = FuncBuilder::ENTRY;
            let bb_p = b.block();
            let bb_fast = b.block();
            let x = b.param(t_u32, OriginId(0));
            let ord = b.param(t_u32, OriginId(0));
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: ord,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::bare(1, bb_p)],
                    default: BlockTarget::bare(bb_fast),
                },
            );
            let _ = b.op(
                bb_p,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(999),
                        link_name: s_panic,
                    },
                    args: Vec::new(),
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::NotTracked,
                },
                t_unit,
                OriginId(0),
            );
            b.terminate(bb_p, RTerm::Unreachable);
            let mut acc = x;
            for i in 0..fast_ops {
                let c = b.op(
                    bb_fast,
                    OpKind::Const(ConstTree::Scalar {
                        bits: (i + 1) as u128,
                        width: IntWidth::W32,
                    }),
                    t_u32,
                    OriginId(0),
                );
                acc = b.op(
                    bb_fast,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: acc,
                        r: c,
                        ty: t_u32,
                    },
                    t_u32,
                    OriginId(0),
                );
            }
            b.terminate(bb_fast, RTerm::Return(Some(acc)));
            b.finish()
        };

        let mk_leaf = |h: u64, ops: usize| {
            let mut b = FuncBuilder::new(item_of(h), sig_of(vec![t_u32], t_u32, InlineHint::None));
            let mut acc = b.param(t_u32, OriginId(0));
            for i in 0..ops {
                let c = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: (i + 1) as u128,
                        width: IntWidth::W32,
                    }),
                    t_u32,
                    OriginId(0),
                );
                acc = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: acc,
                        r: c,
                        ty: t_u32,
                    },
                    t_u32,
                    OriginId(0),
                );
            }
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(acc)));
            b.finish()
        };

        let mk_const_caller = |h: u64, callee_h: u64, callee_s: StrId| {
            let mut b = FuncBuilder::new(item_of(h), sig_of(vec![t_u32], t_u32, InlineHint::None));
            let x = b.param(t_u32, OriginId(0));
            let ord = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(callee_h),
                        link_name: callee_s,
                    },
                    args: vec![x, ord],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::NotTracked,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };

        let mk_unary_caller = |h: u64, callee_h: u64, callee_s: StrId| {
            let mut b = FuncBuilder::new(item_of(h), sig_of(vec![t_u32], t_u32, InlineHint::None));
            let x = b.param(t_u32, OriginId(0));
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(callee_h),
                        link_name: callee_s,
                    },
                    args: vec![x],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::NotTracked,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };

        let raw_funcs = vec![
            // Unhinted (`InlineHint::None`) shrinking switch -> must NOT inline in ReleaseSize.
            ("unhinted_const_fast", mk_switch(1, InlineHint::None, 0)),
            // Hinted (`InlineHint::Hint`) switch that grows slightly (`+60 B`, << `budget=384`)
            // -> must be rejected by strict non-growing guard!
            ("slight_grow_const_fast", mk_switch(2, InlineHint::Hint, 5)),
            // Sole-caller callees for mega-caller (> SPEED_CALLER_CAP = 16_384 B) checks.
            ("sole_mega_grow", mk_leaf(3, 5)),
            ("sole_mega_shrink", mk_leaf(4, 0)),
            ("caller_unhinted", mk_const_caller(10, 1, s_unhinted)),
            ("caller_slight_grow", mk_const_caller(11, 2, s_slight_grow)),
            ("mega_caller_grow", mk_unary_caller(12, 3, s_mega_grow)),
            ("mega_caller_shrink", mk_unary_caller(13, 4, s_mega_shrink)),
        ];
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = raw_funcs
            .into_iter()
            .map(|(n, f)| {
                (
                    JsName::new(n.to_owned()),
                    Ok(f.into_verified::<PreAbi>(&interns.types)
                        .expect("valid test func")),
                )
            })
            .collect();
        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|k| (k.clone(), &interns)).collect();
        let graph = callgraph::build(&funcs, &interns_map);
        let sizes: BTreeMap<JsName, u64> = BTreeMap::from([
            (JsName::new("unhinted_const_fast".to_owned()), 646),
            (JsName::new("slight_grow_const_fast".to_owned()), 646),
            (JsName::new("sole_mega_grow".to_owned()), 800),
            (JsName::new("sole_mega_shrink".to_owned()), 400),
            (JsName::new("caller_unhinted".to_owned()), 180),
            (JsName::new("caller_slight_grow".to_owned()), 180),
            (JsName::new("mega_caller_grow".to_owned()), 17_200),
            (JsName::new("mega_caller_shrink".to_owned()), 17_200),
        ]);
        let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
            .keys()
            .map(|k| {
                (
                    k.clone(),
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
        let items = ItemIndex::new();
        let _ = run_with_config(
            &mut funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &items,
                measure: &|name, func, _| {
                    let base = if name.as_str().starts_with("mega_caller_") {
                        17_080u64
                    } else {
                        40u64
                    };
                    let mut bytes = base;
                    for blk in &func.blocks {
                        for op in blk.all_ops() {
                            bytes += match &op.kind {
                                OpKind::Call {
                                    callee: RCallee::Direct { .. },
                                    ..
                                } => 120,
                                _ => 20,
                            };
                        }
                    }
                    Some((bytes, BTreeSet::new()))
                },
                sole_referrer: &|callee, _| {
                    matches!(callee.as_str(), "sole_mega_grow" | "sole_mega_shrink")
                },
                zombie_free: &|_| true,
                program_bytes: 100_000,
                sizes: &sizes,
                allow_std_post_repr: true,
                profile: Some(crate::opts::Profile::ReleaseSize),
                call_retargets: None,
                fat_str: false,
            },
        );

        let calls_target = |caller: &str, target: StrId| {
            let f = funcs[&JsName::new(caller.to_owned())].as_ref().unwrap();
            f.blocks.iter().any(|b| {
                b.all_ops().any(|op| {
                    matches!(
                        op.kind,
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            ..
                        } if link_name == target
                    )
                })
            })
        };
        assert!(
            calls_target("caller_unhinted", s_unhinted),
            "unhinted (InlineHint::None) 646 B const-arg fast-path callee must stay outline in ReleaseSize"
        );
        assert!(
            calls_target("caller_slight_grow", s_slight_grow),
            "slightly growing (+60 B) const-arg fast-path callee must be rejected by strict net <= 0 guard"
        );
        assert!(
            calls_target("mega_caller_grow", s_mega_grow),
            "growing SoleCaller pushing caller past SPEED_CALLER_CAP (16 KB) must fail closed in ReleaseSize"
        );
        assert!(
            !calls_target("mega_caller_shrink", s_mega_shrink),
            "shrinking SoleCaller above SPEED_CALLER_CAP must still inline in ReleaseSize"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers Wave 2A HostIntrinsic::BoxRef/BoxMut SSA inlining positives (indirect, nested 2-hop, direct Freeze, BoxMut) and fail-closed negatives"
    )]
    fn wave2a_host_box_borrow_closure_ssa_inlining_positive_and_fail_closed() {
        use crate::decline::Decline;
        use crate::jir::repr::{Proj, Root};
        use crate::jir::semantic::{CastKind, HostPayload};
        use crate::jir::StrId;
        use crate::lower::js::host::{ItemEntry, ItemIndex};
        use mires_marker_abi::host::HostIntrinsic;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::types::{
            AdtKind, DropKind, FieldDescriptor, FieldKey, JsFacts, JsShape, LayoutFacts,
            NominalAbi, PinnedBoundary, PointerForm, StructBoundaryKind, StructMeta,
            TypeDescriptor, TypeKind,
        };
        use std::num::NonZeroU64;

        #[derive(Clone, Copy)]
        enum Case {
            PositiveIndirectBoxRefTupleByRef,
            PositiveNestedTwoHopBoxRef,
            PositiveDirectFreezeScalarBoxRef,
            PositiveIndirectBoxMut,
            NegativePreReprDisabled,
            NegativeNeedsDropClosure,
            NegativeReentrantBoxMutInsideBoxRef,
            NegativePropGetInsideBoxRef,
            NegativeBoxRefInsideBoxMut,
            NegativeDirectNonFreezeBoxRef,
            NegativeDirectFreezeEscapingAddrBoxRef,
            NegativeDirectBoxMut,
        }

        let run_case = |case: Case| -> (bool, bool, bool) {
            let nz4 = NonZeroU64::new(4).unwrap();
            let nz8 = NonZeroU64::new(8).unwrap();
            let mut interns = Interns::new();

            let s_box_ref = interns.intern_str(HostIntrinsic::BoxRef.section_name());
            let s_box_mut = interns.intern_str(HostIntrinsic::BoxMut.section_name());
            let s_prop_get = interns.intern_str(HostIntrinsic::PropGet.section_name());
            let s_jsval = interns.intern_str("JsValue");
            let s_state = interns.intern_str("State");
            let s_x = interns.intern_str("x");
            let s_key_b = interns.intern_str("$b");

            let t_i32 = TypeId(1);
            let t_nonfreeze_i32 = TypeId(2);
            let t_jsval = TypeId(3);
            let t_state = TypeId(4);
            let t_ref_state = TypeId(5);
            let t_mut_state = TypeId(6);
            let t_tup_ref_state = TypeId(7);
            let t_ref_i32 = TypeId(8);
            let t_mut_i32 = TypeId(9);
            let t_raw_i32 = TypeId(10);
            let t_ref_nonfreeze = TypeId(11);
            let t_str = TypeId(12);
            let t_ref_str = TypeId(13);
            let t_cl_outer = TypeId(20);
            let t_ref_cl_outer = TypeId(21);
            let t_cl_inner = TypeId(22);

            let def_jsval = DefinitionId {
                crate_id: 1,
                local_hash: 100,
            };
            let def_state = DefinitionId {
                crate_id: 1,
                local_hash: 101,
            };
            let def_cl_outer = DefinitionId {
                crate_id: 1,
                local_hash: 201,
            };
            let def_cl_inner = DefinitionId {
                crate_id: 1,
                local_hash: 202,
            };

            let mk_i32_desc = |id: TypeId, is_freeze: bool| TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: true,
                        width: IntWidth::W32,
                    }),
                    is_freeze,
                    ..JsFacts::plain(id)
                },
            };
            interns.types.insert(mk_i32_desc(t_i32, true));
            interns.types.insert(mk_i32_desc(t_nonfreeze_i32, false));
            interns.types.insert(TypeDescriptor {
                id: t_jsval,
                name: None,
                kind: TypeKind::Adt {
                    def: def_jsval,
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::Host,
                    kind: AdtKind::Struct {
                        name: s_jsval,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind: StructBoundaryKind::HostAny,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts::plain(t_jsval),
            });
            interns.types.insert(TypeDescriptor {
                id: t_state,
                name: None,
                kind: TypeKind::Adt {
                    def: def_state,
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_state,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_x),
                            ty: t_i32,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    is_freeze: true,
                    ..JsFacts::plain(t_state)
                },
            });
            let mk_ref_desc = |id: TypeId, pointee: TypeId, mutable: bool, raw: bool| {
                let kind = if raw {
                    TypeKind::RawPointer { pointee, mutable }
                } else {
                    TypeKind::Reference { pointee, mutable }
                };
                TypeDescriptor {
                    id,
                    name: None,
                    kind,
                    layout: LayoutFacts::sized(4, nz4),
                    js: JsFacts {
                        shape: JsShape::Pointer(PointerForm::Slot),
                        is_freeze: true,
                        ..JsFacts::plain(id)
                    },
                }
            };
            interns
                .types
                .insert(mk_ref_desc(t_ref_state, t_state, false, false));
            interns
                .types
                .insert(mk_ref_desc(t_mut_state, t_state, true, false));
            interns.types.insert(TypeDescriptor {
                id: t_tup_ref_state,
                name: None,
                kind: TypeKind::Tuple(vec![t_ref_state]),
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    is_freeze: true,
                    shape: JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_ref_state,
                        offset: 0,
                    }])),
                    ..JsFacts::plain(t_tup_ref_state)
                },
            });
            interns
                .types
                .insert(mk_ref_desc(t_ref_i32, t_i32, false, false));
            interns
                .types
                .insert(mk_ref_desc(t_mut_i32, t_i32, true, false));
            interns
                .types
                .insert(mk_ref_desc(t_raw_i32, t_i32, false, true));
            interns
                .types
                .insert(mk_ref_desc(t_ref_nonfreeze, t_nonfreeze_i32, false, false));
            interns.types.insert(TypeDescriptor {
                id: t_str,
                name: None,
                kind: TypeKind::Str,
                layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: false,
                    ..JsFacts::plain(t_str)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: t_ref_str,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_str,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, nz8),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Str),
                    is_freeze: true,
                    ..JsFacts::plain(t_ref_str)
                },
            });

            let cl_outer_cap_ty = match case {
                Case::PositiveNestedTwoHopBoxRef
                | Case::NegativeReentrantBoxMutInsideBoxRef
                | Case::NegativePropGetInsideBoxRef
                | Case::NegativeBoxRefInsideBoxMut => t_jsval,
                _ => t_i32,
            };
            let cl_outer_drop = if matches!(case, Case::NegativeNeedsDropClosure) {
                DropKind::Own
            } else {
                DropKind::None
            };
            interns.types.insert(TypeDescriptor {
                id: t_cl_outer,
                name: None,
                kind: TypeKind::Closure {
                    def: def_cl_outer,
                    upvars: vec![cl_outer_cap_ty],
                    fn_pointer_shim: None,
                },
                layout: LayoutFacts::sized(4, nz4).with_drop(cl_outer_drop),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    is_freeze: true,
                    shape: JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: cl_outer_cap_ty,
                        offset: 0,
                    }])),
                    ..JsFacts::plain(t_cl_outer)
                },
            });
            interns
                .types
                .insert(mk_ref_desc(t_ref_cl_outer, t_cl_outer, false, false));
            interns.types.insert(TypeDescriptor {
                id: t_cl_inner,
                name: None,
                kind: TypeKind::Closure {
                    def: def_cl_inner,
                    upvars: Vec::new(),
                    fn_pointer_shim: None,
                },
                layout: LayoutFacts::sized(0, NonZeroU64::new(1).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: false,
                    is_freeze: true,
                    ..JsFacts::plain(t_cl_inner)
                },
            });

            let mk_host_marker = |sec: StrId, args: Vec<ValueId>| OpKind::Call {
                callee: RCallee::Nop,
                args,
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: sec,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 0,
                    },
                    helpers: Vec::new(),
                }),
            };

            // Inner closure: `(|s: &State| s.x)` (ByValue env, DirectRef `&State`).
            let inner_cl_fn = {
                let sig = Signature {
                    arguments: vec![t_cl_inner, t_ref_state],
                    result: t_i32,
                    abi: AbiSignature {
                        parameters: 2,
                        inline: InlineHint::None,
                        ..AbiSignature::default()
                    },
                };
                let mut b = FuncBuilder::new(
                    ItemId {
                        definition: def_cl_inner,
                        instantiation: t_cl_inner.0,
                    },
                    sig,
                );
                let _p_env = b.param(t_cl_inner, O);
                let p_s = b.param(t_ref_state, O);
                let s_val = b.op(FuncBuilder::ENTRY, OpKind::Deref(p_s), t_state, O);
                let x = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Field {
                        base: s_val,
                        variant: None,
                        field: 0,
                    },
                    t_i32,
                    O,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x)));
                b.finish()
            };

            let is_outer_mut = matches!(
                case,
                Case::PositiveIndirectBoxMut
                    | Case::NegativeBoxRefInsideBoxMut
                    | Case::NegativeDirectBoxMut
            );
            let outer_ret_ty = match case {
                Case::NegativeDirectFreezeEscapingAddrBoxRef => t_raw_i32,
                Case::NegativeDirectNonFreezeBoxRef => t_nonfreeze_i32,
                _ => t_i32,
            };
            let (outer_p0_ty, outer_p1_ty) = match case {
                Case::PositiveIndirectBoxRefTupleByRef | Case::NegativePreReprDisabled => {
                    (t_ref_cl_outer, t_tup_ref_state)
                }
                Case::PositiveDirectFreezeScalarBoxRef
                | Case::NegativeDirectFreezeEscapingAddrBoxRef => (t_cl_outer, t_ref_i32),
                Case::NegativeDirectNonFreezeBoxRef => (t_cl_outer, t_ref_nonfreeze),
                Case::NegativeDirectBoxMut => (t_cl_outer, t_mut_i32),
                Case::PositiveIndirectBoxMut | Case::NegativeBoxRefInsideBoxMut => {
                    (t_cl_outer, t_mut_state)
                }
                Case::PositiveNestedTwoHopBoxRef
                | Case::NegativeNeedsDropClosure
                | Case::NegativeReentrantBoxMutInsideBoxRef
                | Case::NegativePropGetInsideBoxRef => (t_cl_outer, t_ref_state),
            };

            let outer_cl_fn = {
                let sig = Signature {
                    arguments: vec![outer_p0_ty, outer_p1_ty],
                    result: outer_ret_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        inline: InlineHint::None,
                        ..AbiSignature::default()
                    },
                };
                let mut b = FuncBuilder::new(
                    ItemId {
                        definition: def_cl_outer,
                        instantiation: t_cl_outer.0,
                    },
                    sig,
                );
                let e = FuncBuilder::ENTRY;
                let p_env = b.param(outer_p0_ty, O);
                let p_arg = b.param(outer_p1_ty, O);
                match case {
                    Case::PositiveIndirectBoxRefTupleByRef | Case::NegativePreReprDisabled => {
                        let env_val = b.op(e, OpKind::Deref(p_env), t_cl_outer, O);
                        let cap = b.op(
                            e,
                            OpKind::Field {
                                base: env_val,
                                variant: None,
                                field: 0,
                            },
                            t_i32,
                            O,
                        );
                        let ref_s = b.op(
                            e,
                            OpKind::Field {
                                base: p_arg,
                                variant: None,
                                field: 0,
                            },
                            t_ref_state,
                            O,
                        );
                        let s_val = b.op(e, OpKind::Deref(ref_s), t_state, O);
                        let sx = b.op(
                            e,
                            OpKind::Field {
                                base: s_val,
                                variant: None,
                                field: 0,
                            },
                            t_i32,
                            O,
                        );
                        let sum = b.op(
                            e,
                            OpKind::Binary {
                                op: BinaryOp::Add,
                                l: sx,
                                r: cap,
                                ty: t_i32,
                            },
                            t_i32,
                            O,
                        );
                        b.terminate(e, RTerm::Return(Some(sum)));
                    }
                    Case::PositiveNestedTwoHopBoxRef => {
                        let box2 = b.op(
                            e,
                            OpKind::Field {
                                base: p_env,
                                variant: None,
                                field: 0,
                            },
                            t_jsval,
                            O,
                        );
                        let inner_env = b.op(
                            e,
                            OpKind::Aggregate {
                                ty: t_cl_inner,
                                variant: 0,
                                active_field: None,
                                fields: Vec::new(),
                            },
                            t_cl_inner,
                            O,
                        );
                        let v2 = b.op(
                            e,
                            mk_host_marker(s_box_ref, vec![box2, inner_env]),
                            t_i32,
                            O,
                        );
                        let s1 = b.op(e, OpKind::Deref(p_arg), t_state, O);
                        let x1 = b.op(
                            e,
                            OpKind::Field {
                                base: s1,
                                variant: None,
                                field: 0,
                            },
                            t_i32,
                            O,
                        );
                        let sum = b.op(
                            e,
                            OpKind::Binary {
                                op: BinaryOp::Add,
                                l: x1,
                                r: v2,
                                ty: t_i32,
                            },
                            t_i32,
                            O,
                        );
                        b.terminate(e, RTerm::Return(Some(sum)));
                    }
                    Case::PositiveDirectFreezeScalarBoxRef => {
                        let v = b.op(e, OpKind::Deref(p_arg), t_i32, O);
                        let cap = b.op(
                            e,
                            OpKind::Field {
                                base: p_env,
                                variant: None,
                                field: 0,
                            },
                            t_i32,
                            O,
                        );
                        let sum = b.op(
                            e,
                            OpKind::Binary {
                                op: BinaryOp::Add,
                                l: v,
                                r: cap,
                                ty: t_i32,
                            },
                            t_i32,
                            O,
                        );
                        b.terminate(e, RTerm::Return(Some(sum)));
                    }
                    Case::NegativeDirectNonFreezeBoxRef => {
                        let v = b.op(e, OpKind::Deref(p_arg), t_nonfreeze_i32, O);
                        b.terminate(e, RTerm::Return(Some(v)));
                    }
                    Case::NegativeDirectFreezeEscapingAddrBoxRef => {
                        // Takes raw pointer `&i32 as *const i32` and returns it -> `tmp_cell`
                        // cannot be eliminated, so post-clean check must fail closed & roll back!
                        let raw = b.op(
                            e,
                            OpKind::Cast {
                                kind: CastKind::PointerCoercion,
                                v: p_arg,
                                from: t_ref_i32,
                                to: t_raw_i32,
                            },
                            t_raw_i32,
                            O,
                        );
                        b.terminate(e, RTerm::Return(Some(raw)));
                    }
                    Case::PositiveIndirectBoxMut => {
                        let cap = b.op(
                            e,
                            OpKind::Field {
                                base: p_env,
                                variant: None,
                                field: 0,
                            },
                            t_i32,
                            O,
                        );
                        let f_ref = b.op(
                            e,
                            OpKind::BorrowView {
                                root: Root::Value(p_arg),
                                path: vec![
                                    Proj::Deref,
                                    Proj::Field {
                                        field: 0,
                                        ty: t_i32,
                                    },
                                ],
                                mutable: true,
                            },
                            t_mut_i32,
                            O,
                        );
                        b.effect(e, OpKind::StoreThrough { ptr: f_ref, v: cap }, O);
                        b.terminate(e, RTerm::Return(Some(cap)));
                    }
                    Case::NegativeDirectBoxMut => {
                        let cap = b.op(
                            e,
                            OpKind::Field {
                                base: p_env,
                                variant: None,
                                field: 0,
                            },
                            t_i32,
                            O,
                        );
                        b.effect(e, OpKind::StoreThrough { ptr: p_arg, v: cap }, O);
                        b.terminate(e, RTerm::Return(Some(cap)));
                    }
                    Case::NegativeNeedsDropClosure => {
                        let s = b.op(e, OpKind::Deref(p_arg), t_state, O);
                        let x = b.op(
                            e,
                            OpKind::Field {
                                base: s,
                                variant: None,
                                field: 0,
                            },
                            t_i32,
                            O,
                        );
                        b.terminate(e, RTerm::Return(Some(x)));
                    }
                    Case::NegativeReentrantBoxMutInsideBoxRef => {
                        let box2 = b.op(
                            e,
                            OpKind::Field {
                                base: p_env,
                                variant: None,
                                field: 0,
                            },
                            t_jsval,
                            O,
                        );
                        let inner_env = b.op(
                            e,
                            OpKind::Aggregate {
                                ty: t_cl_inner,
                                variant: 0,
                                active_field: None,
                                fields: Vec::new(),
                            },
                            t_cl_inner,
                            O,
                        );
                        let r = b.op(
                            e,
                            mk_host_marker(s_box_mut, vec![box2, inner_env]),
                            t_i32,
                            O,
                        );
                        b.terminate(e, RTerm::Return(Some(r)));
                    }
                    Case::NegativePropGetInsideBoxRef => {
                        let box2 = b.op(
                            e,
                            OpKind::Field {
                                base: p_env,
                                variant: None,
                                field: 0,
                            },
                            t_jsval,
                            O,
                        );
                        let k = b.op(e, OpKind::Const(ConstTree::Str(s_key_b)), t_ref_str, O);
                        let _b = b.op(e, mk_host_marker(s_prop_get, vec![box2, k]), t_jsval, O);
                        let s = b.op(e, OpKind::Deref(p_arg), t_state, O);
                        let x = b.op(
                            e,
                            OpKind::Field {
                                base: s,
                                variant: None,
                                field: 0,
                            },
                            t_i32,
                            O,
                        );
                        b.terminate(e, RTerm::Return(Some(x)));
                    }
                    Case::NegativeBoxRefInsideBoxMut => {
                        let box2 = b.op(
                            e,
                            OpKind::Field {
                                base: p_env,
                                variant: None,
                                field: 0,
                            },
                            t_jsval,
                            O,
                        );
                        let inner_env = b.op(
                            e,
                            OpKind::Aggregate {
                                ty: t_cl_inner,
                                variant: 0,
                                active_field: None,
                                fields: Vec::new(),
                            },
                            t_cl_inner,
                            O,
                        );
                        let r = b.op(
                            e,
                            mk_host_marker(s_box_ref, vec![box2, inner_env]),
                            t_i32,
                            O,
                        );
                        b.terminate(e, RTerm::Return(Some(r)));
                    }
                }
                b.finish()
            };

            let caller_fn = {
                let extra_param_ty = match case {
                    Case::PositiveNestedTwoHopBoxRef
                    | Case::NegativeReentrantBoxMutInsideBoxRef
                    | Case::NegativePropGetInsideBoxRef
                    | Case::NegativeBoxRefInsideBoxMut => t_jsval,
                    _ => t_i32,
                };
                let sig = Signature {
                    arguments: vec![t_jsval, extra_param_ty],
                    result: outer_ret_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        inline: InlineHint::None,
                        ..AbiSignature::default()
                    },
                };
                let mut b = FuncBuilder::new(item(1), sig);
                let e = FuncBuilder::ENTRY;
                let p_box = b.param(t_jsval, O);
                let p_cap = b.param(extra_param_ty, O);
                let env = b.op(
                    e,
                    OpKind::Aggregate {
                        ty: t_cl_outer,
                        variant: 0,
                        active_field: None,
                        fields: vec![p_cap],
                    },
                    t_cl_outer,
                    O,
                );
                let sec = if is_outer_mut { s_box_mut } else { s_box_ref };
                let res = b.op(e, mk_host_marker(sec, vec![p_box, env]), outer_ret_ty, O);
                b.terminate(e, RTerm::Return(Some(res)));
                b.finish()
            };

            let n_caller = JsName::new("caller".to_owned());
            let n_cl_outer = JsName::new("cl_outer".to_owned());
            let n_cl_inner = JsName::new("cl_inner".to_owned());

            let mut items = ItemIndex::new();
            items.insert(
                ItemId {
                    definition: def_cl_outer,
                    instantiation: t_cl_outer.0,
                },
                ItemEntry {
                    name: "cl_outer".to_owned(),
                    params: Some(2),
                    result: Some(outer_ret_ty),
                    arguments: vec![outer_p0_ty, outer_p1_ty],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            items.insert(
                ItemId {
                    definition: def_cl_inner,
                    instantiation: t_cl_inner.0,
                },
                ItemEntry {
                    name: "cl_inner".to_owned(),
                    params: Some(2),
                    result: Some(t_i32),
                    arguments: vec![t_cl_inner, t_ref_state],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );

            let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> =
                BTreeMap::new();
            funcs.insert(
                n_caller.clone(),
                Ok(caller_fn.into_verified(&interns.types).unwrap()),
            );
            funcs.insert(
                n_cl_outer.clone(),
                Ok(outer_cl_fn.into_verified(&interns.types).unwrap()),
            );
            funcs.insert(
                n_cl_inner.clone(),
                Ok(inner_cl_fn.into_verified(&interns.types).unwrap()),
            );

            let interns_map: BTreeMap<JsName, &Interns> =
                funcs.keys().map(|k| (k.clone(), &interns)).collect();
            let graph = callgraph::build(&funcs, &interns_map);
            let sizes: BTreeMap<JsName, u64> =
                BTreeMap::from([(n_caller.clone(), 120), (n_cl_outer, 100), (n_cl_inner, 60)]);
            let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
                .keys()
                .map(|k| {
                    (
                        k.clone(),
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

            let allow_std_post_repr = !matches!(case, Case::NegativePreReprDisabled);
            let _out = run_with_config(
                &mut funcs,
                &mut metadata,
                InlineConfig {
                    graph: &graph,
                    items: &items,
                    measure: &|_, func, _| {
                        let mut bytes = 40u64;
                        for blk in &func.blocks {
                            for _ in blk.all_ops() {
                                bytes += 10;
                            }
                        }
                        Some((bytes, BTreeSet::new()))
                    },
                    sole_referrer: &|callee, _| matches!(callee.as_str(), "cl_outer" | "cl_inner"),
                    zombie_free: &|_| true,
                    program_bytes: 100_000,
                    sizes: &sizes,
                    allow_std_post_repr,
                    profile: Some(crate::opts::Profile::ReleaseSpeed),
                    call_retargets: None,
                    fat_str: false,
                },
            );

            let out_fn = funcs[&n_caller].as_ref().unwrap().as_func();
            let out_interns = metadata[&n_caller].interns.as_ref();
            let still_has_box_borrow = func_has_host_box_borrow_call(out_fn, out_interns);
            let has_rt_err_call = out_fn.blocks.iter().any(|blk| {
                blk.all_ops().any(|op| {
                    matches!(
                        op.kind,
                        OpKind::Call {
                            callee: RCallee::Runtime { member, sysroot: false },
                            ..
                        } if out_interns.str(member) == Some(if is_outer_mut { "box_mut" } else { "box_val" })
                    )
                })
            });
            let has_any_live_cell = func_has_live_cell_ops(out_fn);
            (still_has_box_borrow, has_rt_err_call, has_any_live_cell)
        };

        // Positives:
        let (has_box, has_err, has_cell) = run_case(Case::PositiveIndirectBoxRefTupleByRef);
        assert!(
            !has_box && has_err && !has_cell,
            "indirect BoxRef (Tuple1Ref + ByRef env) must inline cleanly with __rt.box_val fallback and zero live cells (got has_box={has_box}, has_err={has_err}, has_cell={has_cell})"
        );
        let (has_box, has_err, has_cell) = run_case(Case::PositiveNestedTwoHopBoxRef);
        assert!(
            !has_box && has_err && !has_cell,
            "nested 2-hop BoxRef -> BoxRef must inline BOTH closures in one pass (got has_box={has_box}, has_err={has_err}, has_cell={has_cell})"
        );
        let (has_box, has_err, has_cell) = run_case(Case::PositiveDirectFreezeScalarBoxRef);
        assert!(
            !has_box && has_err && !has_cell,
            "direct Freeze scalar BoxRef must inline and eliminate its synthetic tmp_cell completely"
        );
        let (has_box, has_err, has_cell) = run_case(Case::PositiveIndirectBoxMut);
        assert!(
            !has_box && has_err && !has_cell,
            "indirect BoxMut must inline with __rt.box_mut fallback and zero live cells"
        );

        // Negatives (fail closed):
        for (label, case) in [
            ("allow_std_post_repr = false", Case::NegativePreReprDisabled),
            ("needs_drop closure", Case::NegativeNeedsDropClosure),
            (
                "re-entrant BoxMut inside BoxRef",
                Case::NegativeReentrantBoxMutInsideBoxRef,
            ),
            (
                "PropGet(\"$b\") inside BoxRef",
                Case::NegativePropGetInsideBoxRef,
            ),
            ("BoxRef inside BoxMut", Case::NegativeBoxRefInsideBoxMut),
            (
                "direct non-Freeze BoxRef",
                Case::NegativeDirectNonFreezeBoxRef,
            ),
            (
                "direct Freeze address-escaping BoxRef",
                Case::NegativeDirectFreezeEscapingAddrBoxRef,
            ),
            ("direct non-ZST BoxMut", Case::NegativeDirectBoxMut),
        ] {
            let (has_box, _, _) = run_case(case);
            assert!(
                has_box,
                "SOUNDNESS: {label} MUST fail closed and keep HostIntrinsic::BoxRef/BoxMut intact"
            );
        }
    }
}
